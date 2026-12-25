//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Ordering a block by measured register demand.
//
// The input is scheduled, unallocated MIR whose unspillable lifetimes are
// repaired. For each block a dependency graph is built and schedules are
// explored from the bottom with a beam search. The input order stays unless a
// complete legal candidate improves the objective without raising the peak of
// a register bank above the input's and its capacity. The objective predicts
// instructions first: spills, copies on loop edges, separated pairs that the
// target wants adjacent and copies for tied operands; then peaks and the area
// of live values.
//
// No instruction, edge or block membership changes.
//
//===----------------------------------------------------------------------===//

#include "RegAllocParts.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include <array>
#include <numeric>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// The limits of the search.
constexpr unsigned BeamWidth = 4;
// A longer block gets the greedy run alone.
constexpr unsigned BeamMaxOperations = 48;
// The beam for a block that still exceeds capacity.
constexpr unsigned RetryBeamWidth = 16;
// A longer block keeps its order.
constexpr unsigned MaxOperations = 512;
constexpr unsigned ReadyLimit = 32;
// Evaluations of each search of a block.
constexpr unsigned MaxEvaluations = 20000;
constexpr unsigned MaxBanks = 4;
} // namespace

static bool emitsInstruction(const Operation &Op) {
  return !Op.hasTrait(Trait::NoCode | Trait::Unscheduled);
}

// The most pairs of a read and a write that may share a register.
static unsigned matchCount(ArrayRef<uint64_t> Reads,
                           ArrayRef<uint64_t> Writes) {
  SmallVector<int, 8> Owners(Writes.size(), -1);
  SmallVector<bool, 8> Seen;
  auto Augment = [&](auto &&Self, unsigned Read) -> bool {
    for (unsigned Write = 0, E = Writes.size(); Write != E; ++Write) {
      if (Seen[Write] || !(Reads[Read] & Writes[Write]))
        continue;
      Seen[Write] = true;
      if (Owners[Write] < 0 || Self(Self, Owners[Write])) {
        Owners[Write] = Read;
        return true;
      }
    }
    return false;
  };
  unsigned Count = 0;
  for (unsigned Read = 0, E = Reads.size(); Read != E; ++Read) {
    Seen.assign(Writes.size(), false);
    Count += Augment(Augment, Read);
  }
  return Count;
}

// The registers of Bank that Op needs at once besides those of the values
// that live across it: the footprint of its reads, writes and clobbers, in
// which a read that dies may share the register of a write. Crosses says
// which of its operands live across it.
static unsigned footprint(const PressureBank &Bank, const RegisterTable &Regs,
                          const Operation &Op,
                          function_ref<bool(const Value *)> Crosses) {
  // The domain of each result that takes a register of the bank.
  SmallVector<uint64_t, 4> Writes(Op.Results.size(), 0);
  for (unsigned I = 0, E = Op.Results.size(); I != E; ++I)
    if (!isArbitrary(Op.Results[I]))
      Writes[I] = Bank.domain(Regs, Op.Results[I]->Type);
  uint64_t Clobbers = Bank.mask(Regs, getClobberMask(Op));
  uint64_t Destroyed = Clobbers;
  for (uint64_t Domain : Writes)
    if (isPowerOf2_64(Domain))
      Destroyed |= Domain;

  struct Read {
    const Value *V;
    uint64_t Domain;
    int TiedTo;
  };
  SmallVector<Read, 8> Reads;
  for (Operand *O : Op.Operands) {
    const Value *V = O->get();
    if (isArbitrary(V))
      continue;
    uint64_t Domain = Bank.domain(Regs, O->C);
    if (!Domain)
      continue;
    int Tied = O->C.Kind == Constraint::RegClass ? O->C.TiedTo : -1;
    if (Tied >= 0) {
      Domain &= Writes[Tied];
      assert(Domain && "incompatible tied register constraints");
    }
    // A crossing value pays for its read already, unless the read must use a
    // register that the instruction destroys: then the value is kept
    // elsewhere and a transient copy counts as well.
    if (Tied < 0 && (Domain & ~Destroyed) && Crosses(V))
      continue;
    Read *Same = find_if(Reads, [&](const Read &R) {
      return R.V == V && (R.Domain & Domain) &&
             (R.TiedTo < 0 || Tied < 0 || R.TiedTo == Tied);
    });
    if (Same == Reads.end()) {
      Reads.push_back({V, Domain, Tied});
      continue;
    }
    Same->Domain &= Domain;
    if (Tied >= 0)
      Same->TiedTo = Tied;
  }
  // A tie forces a particular reuse, which the matching below cannot take.
  // The write still occupies a register.
  SmallVector<uint64_t, 4> TiedWrites, UntiedReads, ResultWrites, ClobberWrites;
  for (const Read &R : Reads) {
    if (R.TiedTo < 0) {
      UntiedReads.push_back(R.Domain);
      continue;
    }
    TiedWrites.push_back(Writes[R.TiedTo] & R.Domain);
    Writes[R.TiedTo] = 0;
  }
  // Clobbers and results are one footprint of writes: fixed return registers
  // are commonly both, and a flexible result may take a clobbered register.
  for (unsigned I = 0, E = Bank.Registers.size(); I != E; ++I)
    if (Clobbers >> I & 1)
      ClobberWrites.push_back(uint64_t(1) << I);
  ResultWrites = TiedWrites;
  SmallVector<uint64_t, 4> ReuseWrites;
  for (uint64_t Domain : Writes)
    if (Domain) {
      ResultWrites.push_back(Domain);
      ReuseWrites.push_back(Domain);
    }
  unsigned WriteCount = ResultWrites.size() + ClobberWrites.size() -
                        matchCount(ResultWrites, ClobberWrites);
  // For the reuse of an input by an output, only the clobbers count that no
  // fixed result stands for.
  uint64_t FixedResults = 0;
  for (uint64_t Domain : ResultWrites)
    if (isPowerOf2_64(Domain))
      FixedResults |= Domain;
  unsigned FixedClobbers = 0;
  for (uint64_t Domain : ClobberWrites) {
    if (Domain & FixedResults)
      ++FixedClobbers;
    else
      ReuseWrites.push_back(Domain);
  }
  int Footprint = TiedWrites.size() + UntiedReads.size() + ReuseWrites.size() -
                  matchCount(UntiedReads, ReuseWrites);
  // Each flexible result that overlaps a clobber takes one write slot less.
  int FlexibleOverlap =
      ResultWrites.size() + ClobberWrites.size() - FixedClobbers - WriteCount;
  return std::max(
      {int(Reads.size()), int(WriteCount), Footprint - FlexibleOverlap});
}

RegisterPressure
lindwurm::computeRegisterPressure(const MIFunction &F, const Liveness &Live,
                                  const LoopTree &Loops,
                                  ArrayRef<PressureBank> Banks) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  const RegisterTable &Regs = F.Tgt.getRegisters();
  RegisterPressure Result;
  Result.Banks = Banks;
  Result.Blocks.resize(F.getNumBlockNumbers());
  unsigned NumBanks = Banks.size();
  // The values live behind the current operation, and how many of each bank.
  IdSet After(F.getNumValueIds());
  SmallVector<unsigned, MaxBanks> Count;
  auto Add = [&](const Value &V, int N) {
    for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
      if (Banks[Bank].domain(Regs, V.Type))
        Count[Bank] += N;
  };
  for (const Block *B : F.Blocks) {
    if (!Loops.getLoopFor(*B)->Depth)
      continue;
    After.clear();
    Count.assign(NumBanks, 0);
    for (const Value *V : Live.getLiveOut(*B)) {
      After.insert(V);
      Add(*V, 1);
    }
    SmallVector<unsigned, 2> &Peaks = Result.Blocks[B->Number];
    Peaks.assign(Count.begin(), Count.end());
    for (const Operation *Current : reverse(B->Operations)) {
      const Operation &Op = *Current;
      for (const Value *R : Op.Results)
        if (After.erase(R))
          Add(*R, -1);
      if (!Op.hasTrait(Trait::Unscheduled))
        for (unsigned Bank = 0; Bank != NumBanks; ++Bank) {
          unsigned Needed = Count[Bank] + footprint(Banks[Bank], Regs, Op,
                                                    [&](const Value *V) {
                                                      return After.contains(V);
                                                    });
          Peaks[Bank] = std::max(Peaks[Bank], Needed);
        }
      for (Operand *O : Op.Operands)
        if (O->get() && !isArbitrary(O->get()) && After.insert(O->get()))
          Add(*O->get(), 1);
    }
  }
  return Result;
}

//===----------------------------------------------------------------------===//
// The state of a search
//===----------------------------------------------------------------------===//

// Sets of the operations or values of a block, as words.
using Word = uint64_t;
static constexpr unsigned WordBits = 64;
static unsigned numWords(unsigned Bits) {
  return (Bits + WordBits - 1) / WordBits;
}
static bool testBit(const Word *Set, unsigned I) {
  return Set[I / WordBits] >> (I % WordBits) & 1;
}
static void setBit(Word *Set, unsigned I) {
  Set[I / WordBits] |= Word(1) << (I % WordBits);
}
static void resetBit(Word *Set, unsigned I) {
  Set[I / WordBits] &= ~(Word(1) << (I % WordBits));
}
static bool intersects(const Word *A, const Word *B, unsigned N) {
  for (unsigned I = 0; I != N; ++I)
    if (A[I] & B[I])
      return true;
  return false;
}
// The lists are a few numbers long.
static bool containsNumber(ArrayRef<unsigned> List, unsigned N) {
  for (unsigned Other : List)
    if (Other == N)
      return true;
  return false;
}
template <typename Fn>
static void forEachBit(const Word *Set, unsigned N, Fn Visit) {
  for (unsigned W = 0; W != N; ++W)
    for (Word Bits = Set[W]; Bits; Bits &= Bits - 1)
      Visit(W * WordBits + countr_zero(Bits));
}

namespace {
using Key = std::array<uint64_t, 8>;

// What a schedule of a suffix of the block costs.
struct Score {
  // Per bank, the most registers needed at once, and the values live in front
  // of what is placed.
  unsigned Peaks[MaxBanks] = {};
  unsigned Live[MaxBanks] = {};
  uint64_t ExcessArea = 0;
  uint64_t LiveArea = 0;
  uint64_t UnspillableArea = 0;
  unsigned LiveUnspillable = 0;
  // Tied inputs that outlive their instruction.
  unsigned Copies = 0;
  // Requested pairs with an instruction between them.
  unsigned AdjacencyMisses = 0;
  int PendingFirst = -1;
  unsigned CarriedCopies = 0;
};

struct State {
  Score S;
  // The values live in front of what is placed; and per carried value those
  // that may take the register of its old value before it is defined, while
  // the last read of the old value is still to come above, empty once decided.
  SmallVector<Word, 8> Sets;
};

// A complete order of the block, by place in it.
struct Schedule {
  Score S;
  std::vector<unsigned> Order;
};

// A value of the block that an edge passes back as the next value of an
// argument the block reads, the old value.
struct CarriedUpdate {
  unsigned Definition;
  unsigned New, Old;
};

// The places and value numbers of the block looked at, for all problems of a
// function: only one of them is in use at a time.
struct Numbering {
  static constexpr int Unseen = -2, None = -1;
  IdMap<int> Positions;
  IdMap<int> Values;
  explicit Numbering(const MIFunction &F)
      : Positions(F.getNumOperationIds(), None),
        Values(F.getNumValueIds(), Unseen) {}
};

struct PressureContext {
  const MIFunction &F;
  const RegisterTable &Regs;
  ArrayRef<PressureBank> Banks;
  RegUnits UnspillableUnits;
  Numbering Numbers;
  // Up to date but for what Rebase changed since.
  Liveness &Live;

  PressureContext(const MIFunction &F, Liveness &Live,
                  ArrayRef<PressureBank> Banks, ArrayRef<MCPhysReg> Unspillable)
      : F(F), Regs(F.Tgt.getRegisters()), Banks(Banks), Numbers(F), Live(Live) {
    assert(Banks.size() <= MaxBanks);
    for (MCPhysReg Reg : Unspillable)
      UnspillableUnits |= Regs.getUnits(Reg);
  }
  bool isUnspillable(const Value &V) const {
    return V.Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(V.Type.Reg).intersects(UnspillableUnits);
  }
};

// The operations of a block by number, and what an order of them costs.
class BlockProblem {
  // What an operation does, by the numbers of values and operations.
  struct OperationInfo {
    SmallVector<unsigned, 4> Uses;
    SmallVector<unsigned, 2> Definitions;
    // Each tied input and the inputs it can be commuted with.
    SmallVector<std::pair<unsigned, SmallVector<unsigned, 1>>, 1> Ties;
    // The unspillable units it overwrites.
    RegUnits Clobbers;
    bool ClobbersUnspillable = false;
    bool UsesUnspillable = false;
    // The banks it reads, writes or clobbers a register of, one bit each.
    unsigned Banks = 0;
    // Whether it takes an instruction, and whether it is one for the pairs.
    bool Weight = false;
    // The first operation of the requested pair it ends, or -1.
    int AdjacentFirst = -1;
    // The carried values it defines or reads the old one of.
    bool TouchesCarried = false;
    // Where its footprints start in Footprints, one per bank for each subset
    // of its uses; -1 if it has too many of them.
    int Footprints = -1;
  };

  PressureContext &Ctx;
  const Block &B;
  ArrayRef<PressureBank> Banks;
  std::vector<OperationInfo> Infos;
  // Which banks each value takes a register of, one bit each, and what
  // unspillable units.
  std::vector<uint8_t> ValueBanks;
  std::vector<unsigned> UnspillableValues;
  unsigned ValueWords = 0;
  // Whether an operation clobbers registers of a bank.
  bool HasClobbers = false;
  // The footprint of an operation depends on which of its operands cross it,
  // not on the other live values. -1 until asked for.
  static constexpr unsigned MaxCachedUses = 6;
  std::vector<int16_t> Footprints;

public:
  std::vector<Operation *> Operations;
  // The values that take a register of a bank or an unspillable one.
  std::vector<Value *> Values;
  std::vector<CarriedUpdate> Carried;
  // The pairs that the policy wants adjacent.
  SmallVector<std::pair<unsigned, unsigned>, 4> Pairs;
  State Initial;

  BlockProblem(PressureContext &Ctx, const Block &B,
               ShouldScheduleAdjacent Policy, CanCommute Commute);
  // Number the block again after another problem was made.
  void activate();
  unsigned size() const { return Operations.size(); }

  // The number of the operation of the block that defines V, or -1.
  int definition(const Value *V) const {
    const Operation *Def = V ? V->getDefiningOperation() : nullptr;
    return Def && Def->Parent == &B ? Ctx.Numbers.Positions.lookup(Def)
                                    : Numbering::None;
  }
  bool hasClobbers() const { return HasClobbers; }

  unsigned excess(const Score &S) const {
    unsigned Result = 0;
    for (unsigned I = 0, E = Banks.size(); I != E; ++I)
      if (S.Peaks[I] > Banks[I].Registers.size())
        Result += S.Peaks[I] - Banks[I].Registers.size();
    return Result;
  }
  uint64_t peakSum(const Score &S) const {
    uint64_t Result = 0;
    for (unsigned I = 0, E = Banks.size(); I != E; ++I)
      Result += S.Peaks[I];
    return Result;
  }
  // The part of the final key that predicts instructions. A copy on a loop
  // edge executes every iteration, where a separated pair only loses a fused
  // decode.
  Key costKey(const Score &S) const {
    return {excess(S),    S.CarriedCopies, S.AdjacencyMisses,
            S.ExcessArea, S.Copies,        0};
  }
  // Ranks partial schedules: peaks below capacity still predict the excess
  // that the rest of the block may add.
  Key key(const Score &S) const {
    return {excess(S),  S.CarriedCopies, S.AdjacencyMisses, S.ExcessArea,
            peakSum(S), S.LiveArea,      S.UnspillableArea, S.Copies};
  }
  // Ranks complete schedules: a copy is an instruction, a lower peak within
  // capacity is not.
  Key finalKey(const Score &S) const {
    Key Result = costKey(S);
    Result[5] = peakSum(S);
    Result[6] = S.LiveArea;
    Result[7] = S.UnspillableArea;
    return Result;
  }

  // Score what placing operation Index in front of S gives; false if that
  // puts a write of an unspillable register into the life of one of its
  // values.
  bool score(const State &S, unsigned Index, Score &New);
  // Change the sets of S, whose score is that of S with Index in front, to
  // match.
  void place(State &S, unsigned Index);
  // The score of an order of the block; nothing if it is not legal.
  std::optional<Score> evaluate(ArrayRef<Operation *> Order);

private:
  Word *live(State &S) const { return S.Sets.data(); }
  Word *watch(State &S, unsigned K) const {
    return S.Sets.data() + (1 + K) * ValueWords;
  }
  const Word *live(const State &S) const { return S.Sets.data(); }
  const Word *watch(const State &S, unsigned K) const {
    return S.Sets.data() + (1 + K) * ValueWords;
  }
  int valueIndex(const Value &V);
  int getFootprint(unsigned Index, unsigned Bank, uint64_t Crossing);
};
} // namespace

int BlockProblem::valueIndex(const Value &V) {
  int &Index = Ctx.Numbers.Values[&V];
  if (Index != Numbering::Unseen)
    return Index;
  Index = Numbering::None;
  unsigned InBanks = 0;
  for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank)
    if (Banks[Bank].domain(Ctx.Regs, V.Type))
      InBanks |= 1u << Bank;
  bool Unspillable = Ctx.isUnspillable(V);
  if (isArbitrary(&V) || !(InBanks || Unspillable))
    return Index;
  Index = Values.size();
  Values.push_back(const_cast<Value *>(&V));
  ValueBanks.push_back(InBanks);
  if (Unspillable)
    UnspillableValues.push_back(Index);
  return Index;
}

// The pairs of a producer and a reader of its result in the block that Policy
// wants adjacent, each operation in at most one.
static SmallVector<std::pair<Operation *, Operation *>, 4>
requestedPairs(ArrayRef<Operation *> Operations,
               ShouldScheduleAdjacent Policy) {
  SmallVector<std::pair<Operation *, Operation *>, 4> Result;
  SmallPtrSet<const Operation *, 8> Used;
  for (Operation *Second : reverse(Operations)) {
    if (!emitsInstruction(*Second) || Used.count(Second))
      continue;
    for (Operand *O : Second->Operands) {
      Operation *First = O->get() ? O->get()->getDefiningOperation() : nullptr;
      if (First && First->Parent == Second->Parent &&
          emitsInstruction(*First) && Policy(*First, *Second) &&
          !Used.count(First)) {
        Result.push_back({First, Second});
        Used.insert(First);
        Used.insert(Second);
        break;
      }
    }
  }
  return Result;
}

// The place of Op in Operations, close to and in front of End.
static int findBefore(ArrayRef<Operation *> Operations, const Operation *Op,
                      int End) {
  while (--End >= 0 && Operations[End] != Op)
    ;
  return End;
}

// Whether no instruction is between First and the one at End.
static bool areAdjacent(ArrayRef<Operation *> Operations,
                        const Operation *First, unsigned End) {
  while (End--) {
    if (Operations[End] == First)
      return true;
    if (emitsInstruction(*Operations[End]))
      return false;
  }
  return false;
}

// The order with First delayed past the instructions that do not depend on
// it, to Second at End. What depends on it and emits no code travels with it;
// an instruction that reads it in between makes the pair impossible.
static bool clusteredOrder(ArrayRef<Operation *> Operations, Operation *First,
                           unsigned End, std::vector<Operation *> &Result) {
  int Start = findBefore(Operations, First, End);
  if (Start < 0)
    return false;
  SmallVector<Operation *, 4> Cluster = {First};
  SmallVector<Operation *, 8> Earlier;
  for (Operation *Op : Operations.slice(Start + 1, End - Start - 1)) {
    if (none_of(Op->Operands, [&](const Operand *O) {
          return O->get() &&
                 is_contained(Cluster, O->get()->getDefiningOperation());
        })) {
      Earlier.push_back(Op);
      continue;
    }
    if (emitsInstruction(*Op))
      return false;
    Cluster.push_back(Op);
  }
  Result.assign(Operations.begin(), Operations.begin() + Start);
  append_range(Result, Earlier);
  append_range(Result, Cluster);
  Result.insert(Result.end(), Operations.begin() + End, Operations.end());
  return true;
}

void BlockProblem::activate() {
  for (unsigned I = 0, E = Operations.size(); I != E; ++I)
    Ctx.Numbers.Positions[Operations[I]] = I;
}

BlockProblem::BlockProblem(PressureContext &Ctx, const Block &B,
                           ShouldScheduleAdjacent Policy, CanCommute Commute)
    : Ctx(Ctx), B(B), Banks(Ctx.Banks) {
  const RegisterTable &Regs = Ctx.Regs;
  for (Operation *Op : B.Operations)
    if (!Op->hasTrait(Trait::Unscheduled))
      Operations.push_back(Op);
  activate();
  unsigned Size = Operations.size();
  Infos.resize(Size);
  SmallVector<std::pair<unsigned, unsigned>, 2> Commutations;
  for (unsigned I = 0; I != Size; ++I) {
    Operation &Op = *Operations[I];
    OperationInfo &Info = Infos[I];
    for (Operand *O : Op.Operands)
      if (int Index = valueIndex(*O->get());
          Index >= 0 && !containsNumber(Info.Uses, Index)) {
        Info.Uses.push_back(Index);
        Info.Banks |= ValueBanks[Index];
      }
    for (Value *R : Op.Results)
      if (int Index = valueIndex(*R); Index >= 0) {
        Info.Definitions.push_back(Index);
        Info.Banks |= ValueBanks[Index];
      }
    Info.Clobbers = getClobberedUnits(Op, Regs) & Ctx.UnspillableUnits;
    Info.ClobbersUnspillable = Info.Clobbers.any();
    Commutations.clear();
    if (Commute && any_of(Op.Operands, [](const Operand *O) {
          return O->C.Kind == Constraint::RegClass && O->C.TiedTo >= 0;
        }))
      Commute(Op, Commutations);
    for (Operand *O : Op.Operands) {
      if (O->C.Kind != Constraint::RegClass || O->C.TiedTo < 0)
        continue;
      int Tied = valueIndex(*O->get());
      if (Tied < 0)
        continue;
      Info.Ties.emplace_back();
      Info.Ties.back().first = Tied;
      for (auto [Index0, Index1] : Commutations) {
        if (Index0 != O->Number && Index1 != O->Number)
          continue;
        int Partner = valueIndex(
            *Op.Operands[Index0 == O->Number ? Index1 : Index0]->get());
        if (Partner >= 0 && Partner != Tied)
          Info.Ties.back().second.push_back(Partner);
      }
    }
    if (Op.hasTrait(Trait::Clobbers)) {
      RegUnits Clobbers = getClobberMask(Op);
      for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank)
        if (Banks[Bank].mask(Regs, Clobbers)) {
          Info.Banks |= 1u << Bank;
          HasClobbers = true;
        }
    }
    Info.Weight = !Op.hasTrait(Trait::NoCode);
    if (Info.Uses.size() <= MaxCachedUses) {
      Info.Footprints = Footprints.size();
      Footprints.resize(Footprints.size() + (Banks.size() << Info.Uses.size()),
                        -1);
    }
  }
  // A value that only passes through costs the allocator nothing here when it
  // gives up its register: its next read is beyond the block, so it is the
  // first to go. Only unspillable ones stay in the model.
  SmallVector<unsigned, 8> LiveIndices;
  for (Value *V : Ctx.Live.getLiveOut(B))
    if (Ctx.Numbers.Values.lookup(V) != Numbering::Unseen ||
        Ctx.isUnspillable(*V))
      if (int Index = valueIndex(*V); Index >= 0)
        LiveIndices.push_back(Index);

  ValueWords = numWords(Values.size());
  for (OperationInfo &Info : Infos)
    Info.UsesUnspillable = any_of(Info.Uses, [&](unsigned V) {
      return containsNumber(UnspillableValues, V);
    });

  // The values that edges pass as the next value of an argument the block
  // reads and does not pass on. As for the loop-carried order of the normal
  // scheduler, the edges of a successor that only this block reaches count
  // too; so do the edges into the block, for a loop header that computes a
  // next value the rest of the loop carries to its back edge.
  SmallVector<BlockEdge *, 8> Edges(B.Outs.begin(), B.Outs.end());
  for (BlockEdge *Edge : B.Outs)
    if (Edge->Dest->Ins.size() == 1 && Edge->Dest != &B)
      append_range(Edges, Edge->Dest->Outs);
  for (BlockEdge *Edge : B.Ins)
    if (Edge->Source != &B &&
        (Edge->Source->Ins.size() != 1 || Edge->Source->Ins[0]->Source != &B))
      Edges.push_back(Edge);
  for (BlockEdge *Edge : Edges)
    for (Operand *O : Edge->Operands) {
      int Definition = definition(O->get());
      if (Definition < 0)
        continue;
      int New = Ctx.Numbers.Values.lookup(O->get());
      int Old = Ctx.Numbers.Values.lookup(Edge->Dest->Arguments[O->Number]);
      if (New < 0 || Old < 0 || is_contained(LiveIndices, unsigned(Old)))
        continue;
      Carried.push_back({unsigned(Definition), unsigned(New), unsigned(Old)});
      Infos[Definition].TouchesCarried = true;
    }
  // The numbers of the values are not asked for again.
  for (Value *V : Values)
    Ctx.Numbers.Values[V] = Numbering::Unseen;
  for (Operation *Op : Operations) {
    for (Operand *O : Op->Operands)
      Ctx.Numbers.Values[O->get()] = Numbering::Unseen;
    for (Value *R : Op->Results)
      Ctx.Numbers.Values[R] = Numbering::Unseen;
  }

  Initial.Sets.assign((1 + Carried.size()) * ValueWords, 0);
  for (unsigned V : LiveIndices)
    setBit(live(Initial), V);
  for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank) {
    unsigned Count = count_if(
        LiveIndices, [&](unsigned V) { return ValueBanks[V] >> Bank & 1; });
    Initial.S.Live[Bank] = Initial.S.Peaks[Bank] = Count;
  }
  Initial.S.LiveUnspillable = count_if(LiveIndices, [&](unsigned V) {
    return containsNumber(UnspillableValues, V);
  });

  if (Policy)
    for (auto [First, Second] : requestedPairs(Operations, Policy)) {
      Pairs.push_back({unsigned(Ctx.Numbers.Positions.lookup(First)),
                       unsigned(Ctx.Numbers.Positions.lookup(Second))});
      Infos[Pairs.back().second].AdjacentFirst = Pairs.back().first;
    }
}

// The registers of Bank that operation Index needs besides those of the
// values that live across it, where Crossing says which of its uses do.
int BlockProblem::getFootprint(unsigned Index, unsigned Bank,
                               uint64_t Crossing) {
  const OperationInfo &Info = Infos[Index];
  if (!(Info.Banks >> Bank & 1))
    return 0;
  int16_t *Cached = nullptr;
  if (Info.Footprints >= 0) {
    Cached = &Footprints[Info.Footprints + Crossing * Banks.size() + Bank];
    if (*Cached >= 0)
      return *Cached;
  }
  int Result =
      footprint(Banks[Bank], Ctx.Regs, *Operations[Index], [&](const Value *V) {
        for (unsigned I = 0, E = Info.Uses.size(); I != E; ++I)
          if (Values[Info.Uses[I]] == V)
            return bool(Crossing >> I & 1);
        return false;
      });
  if (Cached)
    *Cached = Result;
  return Result;
}

bool BlockProblem::score(const State &Old, unsigned Index, Score &New) {
  const OperationInfo &Info = Infos[Index];
  const Score &S = Old.S;
  const Word *Live = live(Old);
  unsigned NumBanks = Banks.size();
  auto IsDefined = [&](unsigned V) {
    return containsNumber(Info.Definitions, V);
  };
  auto IsThrough = [&](unsigned V) {
    return testBit(Live, V) && !IsDefined(V);
  };

  // Nothing may overwrite an unspillable value that the suffix needs, and two
  // values of one register cannot be live at once.
  New = S;
  if (S.LiveUnspillable || Info.UsesUnspillable) {
    RegUnits LiveUnits;
    unsigned Count = 0;
    for (unsigned V : UnspillableValues) {
      bool Through = IsThrough(V);
      if (!Through && !(Info.UsesUnspillable && containsNumber(Info.Uses, V)))
        continue;
      ++Count;
      if (Count == 1 && !Info.ClobbersUnspillable && !Info.UsesUnspillable) {
        // Only values that were live already: they agree with each other.
        Count = 0;
        for (unsigned Other : UnspillableValues)
          Count += IsThrough(Other);
        break;
      }
      RegUnits Units =
          Ctx.Regs.getUnits(Values[V]->Type.Reg) & Ctx.UnspillableUnits;
      if ((Through && Units.intersects(Info.Clobbers)) ||
          LiveUnits.intersects(Units))
        return false;
      LiveUnits |= Units;
    }
    New.LiveUnspillable = Count;
  }

  // The operands that live on behind the operation, and the live values in
  // front of it and across it.
  uint64_t Crossing = 0;
  unsigned Through[MaxBanks];
  std::copy_n(S.Live, NumBanks, Through);
  for (unsigned V : Info.Definitions)
    if (testBit(Live, V))
      for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
        Through[Bank] -= ValueBanks[V] >> Bank & 1;
  std::copy_n(Through, NumBanks, New.Live);
  for (unsigned I = 0, E = Info.Uses.size(); I != E; ++I) {
    unsigned V = Info.Uses[I];
    if (IsThrough(V)) {
      Crossing |= I < 64 ? uint64_t(1) << I : 0;
      continue;
    }
    for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
      New.Live[Bank] += ValueBanks[V] >> Bank & 1;
  }
  for (unsigned Bank = 0; Bank != NumBanks; ++Bank) {
    unsigned Pressure = Through[Bank] + getFootprint(Index, Bank, Crossing);
    unsigned Capacity = Banks[Bank].Registers.size();
    New.Peaks[Bank] = std::max(S.Peaks[Bank], Pressure);
    if (Info.Weight) {
      New.ExcessArea += Pressure > Capacity ? Pressure - Capacity : 0;
      New.LiveArea += New.Live[Bank];
    }
  }
  if (Info.Weight)
    New.UnspillableArea += New.LiveUnspillable;
  // A tied input that outlives its instruction is copied first, unless the
  // allocator can commute in an input that dies here.
  for (auto &[Tied, Partners] : Info.Ties)
    if (IsThrough(Tied) && all_of(Partners, IsThrough))
      ++New.Copies;

  // Whether the result takes the register of another input that dies here
  // although the old value does as well.
  auto TakesOtherRegister = [&](unsigned Old) {
    return containsNumber(Info.Uses, Old) &&
           any_of(Info.Ties, [&](const auto &Tie) {
             auto Dies = [&](unsigned V) { return V != Old && !IsThrough(V); };
             return Dies(Tie.first) || any_of(Tie.second, Dies);
           });
  };

  // Follow each carried value upwards from its definition to the last read of
  // its old value. The edge needs a copy if the old value is still live where
  // the new one is defined, or if something defined in between lives across
  // that definition: it can take the register of the old value, which the
  // new value then cannot have.
  for (unsigned K = 0, E = Carried.size(); K != E; ++K) {
    const Word *Competitors = watch(Old, K);
    if (any_of(Info.Definitions,
               [&](unsigned V) { return testBit(Competitors, V); }) &&
        !TakesOtherRegister(Carried[K].Old))
      ++New.CarriedCopies;
    if (Info.TouchesCarried && Index == Carried[K].Definition &&
        IsThrough(Carried[K].Old))
      ++New.CarriedCopies;
  }
  if (Info.Weight) {
    if (S.PendingFirst >= 0 && S.PendingFirst != int(Index))
      ++New.AdjacencyMisses;
    New.PendingFirst = Info.AdjacentFirst;
  }
  return true;
}

void BlockProblem::place(State &S, unsigned Index) {
  const OperationInfo &Info = Infos[Index];
  Word *Live = live(S);
  // Live is what crosses the operation from here on, until its uses join.
  for (unsigned V : Info.Definitions)
    resetBit(Live, V);
  for (unsigned K = 0, E = Carried.size(); K != E; ++K) {
    const CarriedUpdate &C = Carried[K];
    Word *Competitors = watch(S, K);
    bool ReadsOld = containsNumber(Info.Uses, C.Old);
    if (ReadsOld || any_of(Info.Definitions,
                           [&](unsigned V) { return testBit(Competitors, V); }))
      std::fill_n(Competitors, ValueWords, 0);
    if (Index != C.Definition || ReadsOld || testBit(Live, C.Old))
      continue;
    forEachBit(Live, ValueWords, [&](unsigned V) {
      if (ValueBanks[V] & ValueBanks[C.New])
        setBit(Competitors, V);
    });
    for (unsigned V : Info.Uses)
      resetBit(Competitors, V);
  }
  for (unsigned V : Info.Uses)
    setBit(Live, V);
}

std::optional<Score> BlockProblem::evaluate(ArrayRef<Operation *> Order) {
  State S = Initial;
  for (Operation *Op : reverse(Order)) {
    if (Op->hasTrait(Trait::Unscheduled))
      continue;
    unsigned Index = Ctx.Numbers.Positions.lookup(Op);
    Score New;
    if (!score(S, Index, New))
      return std::nullopt;
    S.S = New;
    place(S, Index);
  }
  return S.S;
}

//===----------------------------------------------------------------------===//
// Requested pairs and carried values
//===----------------------------------------------------------------------===//

static void setOperations(Block &B, ArrayRef<Operation *> Order) {
  assert(Order.size() == B.Operations.size());
  std::copy(Order.begin(), Order.end(), B.Operations.begin());
}

// A bank that fits may fill up; one beyond capacity keeps its peak.
static SmallVector<unsigned, MaxBanks> getLimits(ArrayRef<PressureBank> Banks,
                                                 const Score &Baseline) {
  SmallVector<unsigned, MaxBanks> Limits;
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    Limits.push_back(
        std::max<unsigned>(Baseline.Peaks[I], Banks[I].Registers.size()));
  return Limits;
}

static bool exceeds(const Score &S, ArrayRef<unsigned> Limits) {
  for (unsigned I = 0, E = Limits.size(); I != E; ++I)
    if (S.Peaks[I] > Limits[I])
      return true;
  return false;
}

static bool isAcceptable(const std::optional<Score> &New, const Score &Baseline,
                         ArrayRef<unsigned> Limits) {
  return New && New->CarriedCopies <= Baseline.CarriedCopies &&
         !exceeds(*New, Limits);
}

// Move the first operation of each pair that Policy requests down to the
// second where no instruction between them reads it and the register demand
// allows: a bank that fits may fill up, one beyond its capacity keeps its peak,
// and no loop edge gets a copy.
static void scheduleAdjacent(MIFunction &F, PressureContext &Ctx,
                             ShouldScheduleAdjacent Policy, RebaseRead Rebase) {
  bool Rebased = false;
  std::vector<Operation *> Candidate;
  for (Block *B : F.Blocks) {
    std::optional<BlockProblem> Problem;
    std::optional<Score> Baseline;
    SmallVector<unsigned, MaxBanks> Limits;
    for (auto [First, Second] : requestedPairs(B->Operations, Policy)) {
      // Most are adjacent already and ask for no model of the block.
      unsigned End = findBefore(B->Operations, Second, B->Operations.size());
      if (areAdjacent(B->Operations, First, End))
        continue;
      if (!Problem) {
        Problem.emplace(Ctx, *B, nullptr, nullptr);
        Baseline = Problem->evaluate(B->Operations);
        if (!Baseline)
          report_fatal_error("adjacency scheduling requires repaired "
                             "unspillable lifetimes");
        Limits = getLimits(Ctx.Banks, *Baseline);
      }
      if (!clusteredOrder(B->Operations, First, End, Candidate))
        continue;
      std::optional<Score> New = Problem->evaluate(Candidate);
      if (isAcceptable(New, *Baseline, Limits)) {
        setOperations(*B, Candidate);
        Baseline = New;
        continue;
      }
      if (!Rebase)
        continue;
      // Let First read the result of an instruction between the pair in place
      // of what that computes it from, and cluster the pair behind it: the
      // first rewrite whose order passes the checks stays.
      std::vector<Operation *> Operations(B->Operations.begin(),
                                          B->Operations.end());
      unsigned Start = findBefore(Operations, First, End);
      for (unsigned I = Start + 1; I < End; ++I) {
        Operation *Mover = Operations[I];
        if (!emitsInstruction(*Mover))
          continue;
        std::function<void()> Undo = Rebase(*First, *Mover);
        if (!Undo)
          continue;
        if (clusteredOrder(Operations, First, End, Candidate)) {
          setOperations(*B, Candidate);
          BlockProblem Other(Ctx, *B, nullptr, nullptr);
          New = Other.evaluate(Candidate);
          if (isAcceptable(New, *Baseline, Limits)) {
            Problem.emplace(std::move(Other));
            Baseline = New;
            Rebased = true;
            break;
          }
          setOperations(*B, Operations);
          Problem->activate();
        }
        Undo();
      }
    }
  }
  if (Rebased)
    Ctx.Live = Liveness(F);
}

// Where a carried update must come in front of readers of the old value, as
// the `inc` of an index in front of the comparison that loads through it, let
// them read the new value: the update then overwrites the old one in place and
// the edge needs no copy. The rewrite stays only where the copy goes and no
// peak rises. Whether any did.
static bool rebaseCarriedReaders(Block &B, PressureContext &Ctx,
                                 RebaseRead Rebase) {
  BlockProblem Problem(Ctx, B, nullptr, nullptr);
  std::optional<Score> Baseline = Problem.evaluate(B.Operations);
  if (!Baseline || !Baseline->CarriedCopies)
    return false;
  SmallVector<unsigned, MaxBanks> Limits = getLimits(Ctx.Banks, *Baseline);
  bool Changed = false;
  for (const CarriedUpdate &C : Problem.Carried) {
    Operation *Update = Problem.Operations[C.Definition];
    Value *Old = Problem.Values[C.Old];
    SmallVector<Operation *, 2> Readers;
    for (Operand &Use : Old->uses()) {
      Operation *Reader = Use.getOperation();
      if (Reader && Reader->Parent == &B && Reader != Update &&
          Ctx.Numbers.Positions.lookup(Reader) > int(C.Definition) &&
          !is_contained(Readers, Reader))
        Readers.push_back(Reader);
    }
    if (Readers.empty())
      continue;
    SmallVector<std::function<void()>, 2> Undos;
    for (Operation *Reader : Readers) {
      std::function<void()> Undo = Rebase(*Reader, *Update);
      if (!Undo)
        break;
      Undos.push_back(std::move(Undo));
    }
    if (Undos.size() == Readers.size()) {
      std::optional<Score> New =
          BlockProblem(Ctx, B, nullptr, nullptr).evaluate(B.Operations);
      if (New && New->CarriedCopies < Baseline->CarriedCopies &&
          isAcceptable(New, *Baseline, Limits)) {
        Baseline = New;
        Changed = true;
        continue;
      }
    }
    for (std::function<void()> &Undo : reverse(Undos))
      Undo();
  }
  return Changed;
}

//===----------------------------------------------------------------------===//
// The search
//===----------------------------------------------------------------------===//

namespace {
class PressureSearch {
  // A schedule of a suffix of the block.
  struct Node {
    State S;
    // The operations still to place, and those of them that nothing still to
    // place comes behind.
    SmallVector<Word, 2> Remaining, Ready;
    // The last operation placed and the node it was placed in, by the index of
    // its step; -1 for none.
    int Trail = -1;
  };
  // An operation placed in front of a node of the beam.
  struct Candidate {
    Key K;
    unsigned Parent;
    unsigned Index;
    Score S;
  };

  BlockProblem &P;
  ArrayRef<PressureBank> Banks;
  unsigned Words;
  // Per operation, those that come behind it and in front of it.
  std::vector<Word> SuccessorSets, PredecessorSets;
  Node Initial;
  std::vector<Node> Beam, NextBeam;
  std::vector<Candidate> Candidates;
  std::vector<std::pair<int, unsigned>> Trails;

  void order(unsigned First, unsigned Second) {
    setBit(&SuccessorSets[First * Words], Second);
    setBit(&PredecessorSets[Second * Words], First);
  }
  void place(Node &N, const Candidate &C);
  bool dominates(const Node &A, const Node &B) const;

public:
  PressureSearch(BlockProblem &P, const Block &B, ArrayRef<PressureBank> Banks,
                 const Score &Baseline);
  std::optional<Schedule> search(const Score &Baseline, unsigned Width);
  void retry(Schedule &Incumbent);
};
} // namespace

PressureSearch::PressureSearch(BlockProblem &P, const Block &B,
                               ArrayRef<PressureBank> Banks,
                               const Score &Baseline)
    : P(P), Banks(Banks), Words(numWords(P.size())) {
  unsigned Size = P.size();
  SuccessorSets.resize(Size * Words);
  PredecessorSets.resize(Size * Words);
  for (unsigned I = 0; I != Size; ++I) {
    for (const Operand *O : P.Operations[I]->Operands)
      if (int Def = P.definition(O->get()); Def >= 0 && Def != int(I))
        order(Def, I);
    // The terminator is last even where it does not depend on an operation
    // whose result is live in another block.
    if (P.Operations[I]->hasTrait(Trait::Terminator))
      for (unsigned J = 0; J != Size; ++J)
        if (J != I)
          order(J, I);
  }
  // Keep the requested pairs that are together while the block is within
  // capacity. An overfull block keeps a soft preference, so that the search may
  // split a pair to lower the demand for spills.
  if (!P.excess(Baseline))
    for (auto [First, Second] : P.Pairs)
      if (areAdjacent(P.Operations, P.Operations[First], Second))
        for (unsigned I = 0; I != Size; ++I)
          if (emitsInstruction(*P.Operations[I])) {
            if (I < First)
              order(I, First);
            else if (I > Second)
              order(Second, I);
          }
  Initial.S = P.Initial;
  Initial.Remaining.resize(Words);
  Initial.Ready.resize(Words);
  for (unsigned I = 0; I != Size; ++I) {
    setBit(Initial.Remaining.data(), I);
    if (all_of(ArrayRef<Word>(&SuccessorSets[I * Words], Words),
               [](Word W) { return W == 0; }))
      setBit(Initial.Ready.data(), I);
  }
}

// Put the operation of C, a candidate for N, in front of N.
void PressureSearch::place(Node &N, const Candidate &C) {
  N.S.S = C.S;
  P.place(N.S, C.Index);
  Word *Remaining = N.Remaining.data(), *Ready = N.Ready.data();
  resetBit(Remaining, C.Index);
  resetBit(Ready, C.Index);
  forEachBit(&PredecessorSets[C.Index * Words], Words, [&](unsigned I) {
    if (testBit(Remaining, I) &&
        !intersects(&SuccessorSets[I * Words], Remaining, Words))
      setBit(Ready, I);
  });
}

// Whether A is at least as good as B in every respect. Only schedules of the
// same suffix compare: what is live above them then agrees.
bool PressureSearch::dominates(const Node &NodeA, const Node &NodeB) const {
  if (NodeA.Remaining != NodeB.Remaining || NodeA.S.Sets != NodeB.S.Sets)
    return false;
  const Score &A = NodeA.S.S, &B = NodeB.S.S;
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    if (A.Peaks[I] > B.Peaks[I])
      return false;
  return A.ExcessArea <= B.ExcessArea && A.Copies <= B.Copies &&
         A.LiveArea <= B.LiveArea && A.UnspillableArea <= B.UnspillableArea &&
         A.AdjacencyMisses <= B.AdjacencyMisses &&
         A.PendingFirst == B.PendingFirst && A.CarriedCopies <= B.CarriedCopies;
}

// A beam search from the bottom of the block for a complete schedule with a
// lower final key than Baseline.
std::optional<Schedule> PressureSearch::search(const Score &Baseline,
                                               unsigned Width) {
  Trails.clear();
  Beam.assign(1, Initial);
  auto AddTrail = [&](Node &N, unsigned Index) {
    Trails.push_back({N.Trail, Index});
    N.Trail = Trails.size() - 1;
  };
  unsigned Evaluations = 0;
  // No peak goes beyond that of the baseline, but for a bank that fits and
  // stays within capacity: such a peak costs nothing.
  SmallVector<unsigned, MaxBanks> Bound = getLimits(Banks, Baseline);
  for (unsigned Round = 0, E = P.size(); Round != E; ++Round) {
    Candidates.clear();
    for (unsigned Parent = 0, N = Beam.size(); Parent != N; ++Parent) {
      // The original suffix first, which wins exact ties.
      unsigned Legal = 0;
      for (unsigned W = Words; W-- != 0 && Legal < ReadyLimit;)
        for (Word Bits = Beam[Parent].Ready[W]; Bits && Legal < ReadyLimit;) {
          unsigned Bit = Log2_64(Bits);
          Bits &= ~(Word(1) << Bit);
          if (++Evaluations > MaxEvaluations)
            return std::nullopt;
          Candidate C;
          C.Parent = Parent;
          C.Index = W * WordBits + Bit;
          if (!P.score(Beam[Parent].S, C.Index, C.S) || exceeds(C.S, Bound))
            continue;
          C.K = P.key(C.S);
          Candidates.push_back(C);
          ++Legal;
        }
    }
    if (Candidates.empty())
      return std::nullopt;
    if (Width == 1) {
      // The first of the lowest key.
      const Candidate *Best = &Candidates.front();
      for (const Candidate &C : Candidates)
        if (C.K < Best->K)
          Best = &C;
      place(Beam[0], *Best);
      AddTrail(Beam[0], Best->Index);
      continue;
    }
    SmallVector<unsigned, 64> Order(Candidates.size());
    std::iota(Order.begin(), Order.end(), 0);
    sort(Order, [&](unsigned A, unsigned B) {
      return std::tie(Candidates[A].K, A) < std::tie(Candidates[B].K, B);
    });
    if (NextBeam.size() < Width)
      NextBeam.resize(Width);
    unsigned Taken = 0;
    for (unsigned I : Order) {
      const Candidate &C = Candidates[I];
      Node &New = NextBeam[Taken];
      New = Beam[C.Parent];
      place(New, C);
      if (any_of(ArrayRef<Node>(NextBeam).take_front(Taken),
                 [&](const Node &Other) { return dominates(Other, New); }))
        continue;
      AddTrail(New, C.Index);
      if (++Taken == Width)
        break;
    }
    Beam.resize(Taken);
    for (unsigned I = 0; I != Taken; ++I)
      std::swap(Beam[I], NextBeam[I]);
  }
  // The beam is in the order of its keys.
  const Node &Best = Beam.front();
  if (!(P.finalKey(Best.S.S) < P.finalKey(Baseline)))
    return std::nullopt;
  Schedule Result;
  Result.S = Best.S.S;
  Result.Order.reserve(P.size());
  for (int I = Best.Trail; I >= 0; I = Trails[I].first)
    Result.Order.push_back(Trails[I].second);
  assert(Result.Order.size() == P.size());
  return Result;
}

// Search a block that still exceeds capacity again with a wider beam. A block
// with clobbers, whose excess may be forced, keeps its result, as does one
// whose excess is that of its exit already, which no order lowers.
void PressureSearch::retry(Schedule &Incumbent) {
  const Score &Old = Incumbent.S;
  if (P.excess(Old) <= P.excess(P.Initial.S) || P.hasClobbers())
    return;
  std::optional<Schedule> New = search(Old, RetryBeamWidth);
  if (New && P.excess(New->S) < P.excess(Old) &&
      New->S.CarriedCopies <= Old.CarriedCopies &&
      New->S.AdjacencyMisses <= Old.AdjacencyMisses &&
      New->S.Copies <= Old.Copies)
    Incumbent = std::move(*New);
}

void lindwurm::schedulePressure(MIFunction &F, Liveness &Live,
                                ArrayRef<PressureBank> Banks,
                                ArrayRef<MCPhysReg> Unspillable,
                                ShouldScheduleAdjacent Policy,
                                CanCommute Commute, RebaseRead Rebase) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  PressureContext Ctx(F, Live, Banks, Unspillable);
  bool Rebased = false;
  for (Block *B : F.Blocks) {
    unsigned Size = count_if(B->Operations, [](const Operation *Op) {
      return !Op->hasTrait(Trait::Unscheduled);
    });
    if (Size < 2 || Size > MaxOperations)
      continue;
    BlockProblem Problem(Ctx, *B, Policy, Commute);
    std::optional<Score> Baseline = Problem.evaluate(Problem.Operations);
    if (!Baseline)
      report_fatal_error("pressure scheduling requires repaired unspillable "
                         "lifetimes");
    // A lower peak within capacity is no instruction less.
    if (Problem.costKey(*Baseline) == Key())
      continue;
    PressureSearch Search(Problem, *B, Banks, *Baseline);
    // The greedy run, then a beam for a short block.
    Schedule Best;
    Best.S = *Baseline;
    if (std::optional<Schedule> New = Search.search(*Baseline, 1))
      Best = std::move(*New);
    if (Size <= BeamMaxOperations)
      if (std::optional<Schedule> New = Search.search(*Baseline, BeamWidth);
          New && Problem.finalKey(New->S) < Problem.finalKey(Best.S))
        Best = std::move(*New);
    if (Best.Order.empty()) {
      Best.Order.resize(Size);
      std::iota(Best.Order.begin(), Best.Order.end(), 0);
    }
    Search.retry(Best);
    if (!is_sorted(Best.Order)) {
      std::vector<Operation *> Order;
      for (Operation *Op : B->Operations)
        if (Op->hasTrait(Trait::Unscheduled))
          Order.push_back(Op);
      for (unsigned Index : Best.Order)
        Order.push_back(Problem.Operations[Index]);
      setOperations(*B, Order);
    }
    if (Rebase && Best.S.CarriedCopies)
      Rebased |= rebaseCarriedReaders(*B, Ctx, Rebase);
  }
  if (Rebased)
    Live = Liveness(F);
  if (Policy)
    scheduleAdjacent(F, Ctx, Policy, Rebase);
}

// The order with the operation at End moved up behind the one at Start, along
// with the operations between them that emit no code and that it depends on.
// False if it depends on an instruction between them.
static bool hoistedOrder(ArrayRef<Operation *> Operations, unsigned Start,
                         unsigned End, std::vector<Operation *> &Result) {
  SmallVector<Operation *, 4> Cluster = {Operations[End]};
  SmallVector<Operation *, 16> Later;
  for (unsigned I = End; --I != Start;) {
    Operation *Op = Operations[I];
    if (none_of(Cluster, [&](const Operation *Reader) {
          return any_of(Reader->Operands, [&](const Operand *O) {
            return O->get() && O->get()->getDefiningOperation() == Op;
          });
        })) {
      Later.push_back(Op);
      continue;
    }
    if (emitsInstruction(*Op))
      return false;
    Cluster.push_back(Op);
  }
  Result.assign(Operations.begin(), Operations.begin() + Start + 1);
  Result.insert(Result.end(), Cluster.rbegin(), Cluster.rend());
  Result.insert(Result.end(), Later.rbegin(), Later.rend());
  Result.insert(Result.end(), Operations.begin() + End + 1, Operations.end());
  return true;
}

// Order the loads of each run of them in Operations. One that depends on
// another, be it by a state, starts a new run.
static void
sortLoadRuns(MutableArrayRef<Operation *> Operations,
             const DenseMap<const Operation *, PairableAccess> &Loads) {
  for (unsigned Start = 0, E = Operations.size(); Start != E;) {
    SmallVector<const Value *, 4> Bases;
    unsigned End = Start;
    for (; End != E; ++End) {
      auto It = Loads.find(Operations[End]);
      if (It == Loads.end() ||
          any_of(Operations[End]->Operands, [&](const Operand *O) {
            return is_contained(Operations.slice(Start, End - Start),
                                O->get()->getDefiningOperation());
          }))
        break;
      if (!is_contained(Bases, It->second.Base))
        Bases.push_back(It->second.Base);
    }
    if (End == Start) {
      ++Start;
      continue;
    }
    auto Key = [&](const Operation *Op) {
      const PairableAccess &Load = Loads.find(Op)->second;
      return std::tuple(find(Bases, Load.Base) - Bases.begin(),
                        Load.Offset >= 0 && Load.Offset < 2 * Load.Bytes,
                        Load.Offset);
    };
    stable_sort(Operations.slice(Start, End - Start),
                [&](const Operation *X, const Operation *Y) {
                  return Key(X) < Key(Y);
                });
    Start = End;
  }
}

// Whether Second is the next access behind First.
static bool readsStateOf(const Operation &Second, const Operation &First) {
  return any_of(Second.Operands, [&](const Operand *O) {
    return O->get() && O->get()->Type.isState() &&
           O->get()->getDefiningOperation() == &First;
  });
}

// The order with First moved down to Second. False if it is there or an
// operation between them reads a result of it.
static bool sunkOrder(ArrayRef<Operation *> Operations, const Operation *First,
                      const Operation *Second,
                      std::vector<Operation *> &Result) {
  auto Start = find(Operations, First),
       End = std::find(Start, Operations.end(), Second);
  assert(End != Operations.end());
  if (Start + 1 == End ||
      any_of(make_range(Start + 1, End), [&](const Operation *Op) {
        return any_of(Op->Operands, [&](const Operand *O) {
          return O->get() && O->get()->getDefiningOperation() == First;
        });
      }))
    return false;
  Result.assign(Operations.begin(), Operations.end());
  auto Begin = Result.begin();
  std::rotate(Begin + (Start - Operations.begin()),
              Begin + (Start - Operations.begin()) + 1,
              Begin + (End - Operations.begin()));
  return true;
}

void lindwurm::pairAccesses(
    MIFunction &F, Liveness &Live, ArrayRef<PressureBank> Banks,
    ArrayRef<MCPhysReg> Unspillable,
    function_ref<std::optional<PairableAccess>(const Operation &)> GetAccess) {
  std::optional<PressureContext> Ctx;
  std::vector<Operation *> Candidate;
  SmallVector<std::pair<PairableAccess, Operation *>, 16> Loads, Stores;
  DenseMap<const Operation *, PairableAccess> LoadOf;
  for (Block *B : F.Blocks) {
    Loads.clear();
    Stores.clear();
    for (Operation *Op : B->Operations)
      if (std::optional<PairableAccess> Access = GetAccess(*Op))
        (Access->IsStore ? Stores : Loads).push_back({*Access, Op});
    if ((Loads.size() < 2 && Stores.size() < 2) ||
        B->Operations.size() > MaxOperations)
      continue;
    std::optional<BlockProblem> Problem;
    std::optional<Score> Baseline;
    SmallVector<unsigned, MaxBanks> Limits;
    auto TakeCandidate = [&] {
      if (!Problem) {
        if (!Ctx)
          Ctx.emplace(F, Live, Banks, Unspillable);
        Problem.emplace(*Ctx, *B, nullptr, nullptr);
        Baseline = Problem->evaluate(B->Operations);
        assert(Baseline && "unspillable lifetimes not repaired");
        Limits = getLimits(Banks, *Baseline);
      }
      std::optional<Score> New = Problem->evaluate(Candidate);
      if (!isAcceptable(New, *Baseline, Limits) ||
          New->ExcessArea > Baseline->ExcessArea)
        return;
      setOperations(*B, Candidate);
      Baseline = New;
    };
    for (unsigned I = 0; I + 1 < Stores.size(); ++I) {
      auto &[X, First] = Stores[I];
      auto &[Y, Second] = Stores[I + 1];
      if (X.Base != Y.Base || X.Kind != Y.Kind ||
          std::abs(X.Offset - Y.Offset) != X.Bytes ||
          !readsStateOf(*Second, *First))
        continue;
      if (sunkOrder(B->Operations, First, Second, Candidate))
        TakeCandidate();
      ++I;
    }
    if (Loads.size() < 2)
      continue;
    SmallPtrSet<const Operation *, 16> Paired;
    // By offset, so that a run of loads falls into pairs from its start.
    stable_sort(Loads, [](const auto &X, const auto &Y) {
      return X.first.Offset < Y.first.Offset;
    });
    for (unsigned I = 0, E = Loads.size(); I != E; ++I) {
      auto [Low, First] = Loads[I];
      if (Paired.contains(First))
        continue;
      auto Next = std::find_if(
          Loads.begin() + I + 1, Loads.end(), [&, &Low = Low](const auto &X) {
            const PairableAccess &High = X.first;
            return High.Base == Low.Base && High.Kind == Low.Kind &&
                   High.Offset == Low.Offset + Low.Bytes &&
                   !Paired.contains(X.second);
          });
      if (Next == Loads.end())
        continue;
      Operation *Second = Next->second;
      Paired.insert(First);
      Paired.insert(Second);
      ArrayRef<Operation *> Operations = B->Operations;
      unsigned Start = find(Operations, First) - Operations.begin();
      unsigned End = find(Operations, Second) - Operations.begin();
      if (Start > End)
        std::swap(Start, End);
      const Operation *Earlier = Operations[Start];
      if (none_of(Operations.slice(Start + 1, End - Start - 1),
                  [&](const Operation *Op) {
                    return any_of(Op->Operands, [&](const Operand *O) {
                      return O->get() && !O->get()->Type.isState() &&
                             O->get()->getDefiningOperation() == Earlier;
                    });
                  }) ||
          !hoistedOrder(Operations, Start, End, Candidate))
        continue;
      TakeCandidate();
    }
    LoadOf.clear();
    for (auto &[Load, Op] : Loads)
      LoadOf[Op] = Load;
    // A load in front of others from its base keeps the register of the base
    // from what it loads, which a loop may carry there.
    Candidate.assign(B->Operations.begin(), B->Operations.end());
    sortLoadRuns(Candidate, LoadOf);
    if (!equal(Candidate, B->Operations))
      TakeCandidate();
  }
}
