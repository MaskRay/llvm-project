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
// target wants adjacent, copies for tied operands and values saved around
// calls; then peaks and the area of live values.
//
// No instruction, edge or block membership changes.
//
//===----------------------------------------------------------------------===//

#include "RegAllocParts.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/Sequence.h"
#include <array>
#include <numeric>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// The limits of the search.
constexpr unsigned BeamWidth = 4;
// A longer block gets the greedy run alone.
constexpr unsigned BeamMaxOperations = 48;
// The beam for a short block that still exceeds capacity, and those tried in
// turn for a longer one.
constexpr unsigned RetryBeamWidth = 16;
constexpr unsigned LargeRetryBeamWidths[] = {4, 16};
// Evaluations of the retries of a block together.
constexpr unsigned RetryMaxEvaluations = 100000;
// A longer block keeps its order.
constexpr unsigned MaxOperations = 512;
constexpr unsigned ReadyLimit = 32;
// Evaluations of each ordinary search of a block.
constexpr unsigned MaxEvaluations = 20000;
// Orders tried per block by moving work in front of a call.
constexpr unsigned MaxCallHoists = 64;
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
                                  ArrayRef<PressureBank> Banks,
                                  const DenseSet<const Block *> &Only) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  RegisterPressure Result;
  Result.Banks = Banks;
  Result.Maximum.assign(Banks.size(), 0);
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
    if (!Only.count(B))
      continue;
    After.clear();
    Count.assign(NumBanks, 0);
    for (const Value *V : Live.getLiveOut(*B)) {
      After.insert(V);
      Add(*V, 1);
    }
    SmallVector<PressurePeak, 2> &Peaks = Result.Blocks[B];
    Peaks.resize(NumBanks);
    for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
      Peaks[Bank].Count = Count[Bank];
    for (unsigned Index = B->Operations.size(); Index-- != 0;) {
      const Operation &Op = *B->Operations[Index];
      for (const Value *R : Op.Results)
        if (After.erase(R))
          Add(*R, -1);
      if (!Op.hasTrait(Trait::Unscheduled))
        for (unsigned Bank = 0; Bank != NumBanks; ++Bank) {
          unsigned Needed =
              Count[Bank] +
              footprint(Banks[Bank], Regs, Op,
                        [&](const Value *V) { return After.contains(V); });
          if (Needed >= Peaks[Bank].Count)
            Peaks[Bank] = {Needed, &Op, Index};
        }
      for (Operand *O : Op.Operands)
        if (O->get() && !isArbitrary(O->get()) && After.insert(O->get()))
          Add(*O->get(), 1);
    }
    for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
      Result.Maximum[Bank] = std::max(Result.Maximum[Bank], Peaks[Bank].Count);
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
  // The values live across an operation that clobbers their bank.
  unsigned Crossed = 0;
  // Requested pairs with an instruction between them.
  unsigned AdjacencyMisses = 0;
  int PendingFirst = -1;
  unsigned CarriedCopies = 0;
};

struct State {
  Score S;
  // The last operation placed and the state it was placed in, by the index of
  // its step; -1 for the initial state.
  int Trail = -1;
  // The operations still to place and those of them that nothing still to
  // place reads; the values live in front of what is placed; those that live
  // across an operation that clobbers their bank; and per carried value those
  // that may take the register of its old value before it is defined, while
  // the last read of the old value is still to come above, empty once
  // decided.
  SmallVector<Word, 24> Sets;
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
  std::optional<Liveness> Live;

  PressureContext(const MIFunction &F, ArrayRef<PressureBank> Banks,
                  ArrayRef<MCPhysReg> Unspillable)
      : F(F), Regs(F.Module->Tgt.getRegisters()), Banks(Banks), Numbers(F) {
    assert(Banks.size() <= MaxBanks);
    for (MCPhysReg Reg : Unspillable)
      UnspillableUnits |= Regs.getUnits(Reg);
  }
  bool isUnspillable(const Value &V) const {
    return V.Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(V.Type.Reg).intersects(UnspillableUnits);
  }
  const Liveness &liveness() {
    if (!Live)
      Live.emplace(F);
    return *Live;
  }
};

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
    // The banks whose registers it clobbers, one bit each.
    unsigned ClobberedBanks = 0;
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
  ArrayRef<PressureBank> Banks;
  std::vector<OperationInfo> Infos;
  // Which banks each value takes a register of, one bit each, and what
  // unspillable units.
  std::vector<uint8_t> ValueBanks;
  std::vector<unsigned> UnspillableValues;
  unsigned OperationWords = 0, ValueWords = 0;
  // Per operation, those that come behind it and in front of it.
  std::vector<Word> SuccessorSets, PredecessorSets;
  // Per set of banks, the values of any of them.
  std::vector<Word> BankSets;
  // The footprint of an operation depends on which of its operands cross it,
  // not on the other live values. -1 until asked for.
  static constexpr unsigned MaxCachedUses = 6;
  std::vector<int16_t> Footprints;
  // The steps of the states kept by a search.
  std::vector<std::pair<int, unsigned>> Trails;

public:
  std::vector<Operation *> Operations;
  // The values that take a register of a bank or an unspillable one.
  std::vector<Value *> Values;
  std::vector<CarriedUpdate> Carried;
  State Initial;

  BlockProblem(PressureContext &Ctx, const Block &B,
               ShouldScheduleAdjacent Policy, CanCommute Commute);
  // Number the block again after another problem was made.
  void activate();
  unsigned size() const { return Operations.size(); }

  Word *remaining(State &S) const { return S.Sets.data(); }
  Word *ready(State &S) const { return S.Sets.data() + OperationWords; }
  Word *live(State &S) const { return S.Sets.data() + 2 * OperationWords; }
  Word *crossed(State &S) const { return live(S) + ValueWords; }
  Word *watch(State &S, unsigned K) const {
    return crossed(S) + (1 + K) * ValueWords;
  }
  const Word *remaining(const State &S) const { return S.Sets.data(); }
  const Word *ready(const State &S) const {
    return S.Sets.data() + OperationWords;
  }
  const Word *live(const State &S) const {
    return S.Sets.data() + 2 * OperationWords;
  }
  const Word *crossed(const State &S) const { return live(S) + ValueWords; }
  const Word *watch(const State &S, unsigned K) const {
    return crossed(S) + (1 + K) * ValueWords;
  }
  unsigned getOperationWords() const { return OperationWords; }
  unsigned getValueWords() const { return ValueWords; }
  const Word *successors(unsigned I) const {
    return &SuccessorSets[I * OperationWords];
  }
  const Word *predecessors(unsigned I) const {
    return &PredecessorSets[I * OperationWords];
  }
  const OperationInfo &info(unsigned I) const { return Infos[I]; }
  bool hasClobbers() const {
    return any_of(Infos,
                  [](const OperationInfo &Op) { return Op.ClobberedBanks; });
  }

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
    return {excess(S),    S.CarriedCopies,      S.AdjacencyMisses,
            S.ExcessArea, S.Copies + S.Crossed, 0};
  }
  // Ranks partial schedules: peaks below capacity still predict the excess
  // that the rest of the block may add.
  Key key(const Score &S) const {
    return {excess(S),
            S.CarriedCopies,
            S.AdjacencyMisses,
            S.ExcessArea,
            peakSum(S),
            S.LiveArea,
            S.UnspillableArea,
            S.Copies + S.Crossed};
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
  void addTrail(State &S, unsigned Index) {
    Trails.push_back({S.Trail, Index});
    S.Trail = Trails.size() - 1;
  }
  void clearTrails() { Trails.clear(); }
  Schedule getSchedule(const State &S) const;
  bool step(State &S, unsigned Index) {
    Score New;
    if (!score(S, Index, New))
      return false;
    S.S = New;
    place(S, Index);
    return true;
  }
  // The score of an order of the block; nothing if it is not legal.
  std::optional<Score> evaluate(ArrayRef<Operation *> Order);

private:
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
    : Ctx(Ctx), Banks(Ctx.Banks) {
  const RegisterTable &Regs = Ctx.Regs;
  for (Operation *Op : B.Operations)
    if (!Op->hasTrait(Trait::Unscheduled))
      Operations.push_back(Op);
  activate();
  auto PositionOf = [&](const Value *V) {
    const Operation *Def = V ? V->getDefiningOperation() : nullptr;
    return Def && Def->Parent == &B ? Ctx.Numbers.Positions.lookup(Def)
                                    : Numbering::None;
  };
  unsigned Size = Operations.size();
  OperationWords = numWords(Size);
  SuccessorSets.resize(Size * OperationWords);
  PredecessorSets.resize(Size * OperationWords);
  auto Order = [&](unsigned First, unsigned Second) {
    setBit(&SuccessorSets[First * OperationWords], Second);
    setBit(&PredecessorSets[Second * OperationWords], First);
  };
  Infos.resize(Size);
  SmallVector<std::pair<unsigned, unsigned>, 2> Commutations;
  for (unsigned I = 0; I != Size; ++I) {
    Operation &Op = *Operations[I];
    OperationInfo &Info = Infos[I];
    auto DependOn = [&](const Value *V) {
      if (int Def = PositionOf(V); Def >= 0 && Def != int(I))
        Order(Def, I);
    };
    for (Operand *O : Op.Operands)
      DependOn(O->get());
    if (Op.hasTrait(Trait::Terminator)) {
      for (BlockEdge *Edge : B.Outs)
        for (Operand *O : Edge->Operands)
          DependOn(O->get());
      // The terminator is last even where it does not depend on an operation
      // whose result is live in another block.
      for (unsigned J = 0; J != Size; ++J)
        if (J != I)
          Order(J, I);
    }
    for (Operand *O : Op.Operands)
      if (int Index = valueIndex(*O->get());
          Index >= 0 && !containsNumber(Info.Uses, Index))
        Info.Uses.push_back(Index);
    for (Value *R : Op.Results)
      if (int Index = valueIndex(*R); Index >= 0)
        Info.Definitions.push_back(Index);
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
        if (Banks[Bank].mask(Regs, Clobbers))
          Info.ClobberedBanks |= 1u << Bank;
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
  for (Value *V : Ctx.liveness().getLiveOut(B))
    if (Ctx.Numbers.Values.lookup(V) != Numbering::Unseen ||
        Ctx.isUnspillable(*V))
      if (int Index = valueIndex(*V); Index >= 0)
        LiveIndices.push_back(Index);

  unsigned NumValues = Values.size();
  ValueWords = numWords(NumValues);
  BankSets.resize(ValueWords << Banks.size());
  for (unsigned V = 0; V != NumValues; ++V)
    for (unsigned Set = 0, E = 1u << Banks.size(); Set != E; ++Set)
      if (ValueBanks[V] & Set)
        setBit(&BankSets[Set * ValueWords], V);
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
    if (Edge->Source != &B && (Edge->Source->Ins.size() != 1 ||
                               Edge->Source->Ins[0]->Source != &B))
      Edges.push_back(Edge);
  for (BlockEdge *Edge : Edges)
    for (Operand *O : Edge->Operands) {
      int Definition = PositionOf(O->get());
      if (Definition < 0)
        continue;
      int New = Ctx.Numbers.Values.lookup(O->get());
      int Old =
          Ctx.Numbers.Values.lookup(Edge->Dest->Arguments[O->Number]);
      if (New < 0 || Old < 0 || is_contained(LiveIndices, unsigned(Old)))
        continue;
      Carried.push_back(
          {unsigned(Definition), unsigned(New), unsigned(Old)});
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

  Initial.Sets.assign(2 * OperationWords + (2 + Carried.size()) * ValueWords,
                      0);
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
  for (unsigned I = 0; I != Size; ++I)
    setBit(remaining(Initial), I);

  if (Policy) {
    auto Pairs = requestedPairs(Operations, Policy);
    for (auto [First, Second] : Pairs)
      Infos[Ctx.Numbers.Positions.lookup(Second)].AdjacentFirst =
          Ctx.Numbers.Positions.lookup(First);
    bool Fits = false;
    if (!Pairs.empty()) {
      std::optional<Score> Baseline = evaluate(Operations);
      Fits = Baseline.has_value();
      for (unsigned Bank = 0, E = Banks.size(); Fits && Bank != E; ++Bank)
        Fits = Baseline->Peaks[Bank] <= Banks[Bank].Registers.size();
    }
    // Keep the accepted pairs together while the block is within capacity. An
    // overfull block keeps a soft preference, so that the search may split a
    // pair to lower the demand for spills.
    for (auto [First, Second] : Pairs) {
      if (!Fits)
        break;
      unsigned A = Ctx.Numbers.Positions.lookup(First),
               C = Ctx.Numbers.Positions.lookup(Second);
      if (!areAdjacent(Operations, First, C))
        continue;
      for (unsigned I = 0; I != Size; ++I) {
        if (!emitsInstruction(*Operations[I]))
          continue;
        if (I < A)
          Order(I, A);
        else if (I > C)
          Order(C, I);
      }
    }
  }
  for (unsigned I = 0; I != Size; ++I) {
    const Word *Successors = successors(I);
    if (all_of(ArrayRef<Word>(Successors, OperationWords),
               [](Word W) { return W == 0; }))
      setBit(ready(Initial), I);
  }
}

// The registers of Bank that operation Index needs besides those of the
// values that live across it, where Crossing says which of its uses do.
int BlockProblem::getFootprint(unsigned Index, unsigned Bank,
                               uint64_t Crossing) {
  const OperationInfo &Info = Infos[Index];
  int16_t *Cached = nullptr;
  if (Info.Footprints >= 0) {
    Cached = &Footprints[Info.Footprints + Crossing * Banks.size() + Bank];
    if (*Cached >= 0)
      return *Cached;
  }
  int Result = footprint(
      Banks[Bank], Ctx.Regs, *Operations[Index], [&](const Value *V) {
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
  auto IsThrough = [&](unsigned V) { return testBit(Live, V) && !IsDefined(V); };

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
  // Every value of a bank a call clobbers that lives past it takes a
  // callee-saved register or a spill, once, however many calls it crosses.
  if (Info.ClobberedBanks) {
    const Word *Bank = &BankSets[Info.ClobberedBanks * ValueWords];
    const Word *Crossed = crossed(Old);
    for (unsigned W = 0; W != ValueWords; ++W)
      New.Crossed += popcount(Live[W] & Bank[W] & ~Crossed[W]);
    for (unsigned V : Info.Definitions)
      if (testBit(Live, V) && testBit(Bank, V) && !testBit(Crossed, V))
        --New.Crossed;
  }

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
  Word *Remaining = remaining(S), *Ready = ready(S), *Live = live(S);
  resetBit(Remaining, Index);
  resetBit(Ready, Index);
  forEachBit(predecessors(Index), OperationWords, [&](unsigned I) {
    if (testBit(Remaining, I) &&
        !intersects(successors(I), Remaining, OperationWords))
      setBit(Ready, I);
  });
  // Live is what crosses the operation from here on, until its uses join.
  for (unsigned V : Info.Definitions)
    resetBit(Live, V);
  if (Info.ClobberedBanks) {
    const Word *Bank = &BankSets[Info.ClobberedBanks * ValueWords];
    Word *Crossed = crossed(S);
    for (unsigned W = 0; W != ValueWords; ++W)
      Crossed[W] |= Live[W] & Bank[W];
  }
  for (unsigned K = 0, E = Carried.size(); K != E; ++K) {
    const CarriedUpdate &C = Carried[K];
    Word *Competitors = watch(S, K);
    bool ReadsOld = containsNumber(Info.Uses, C.Old);
    if (ReadsOld || any_of(Info.Definitions, [&](unsigned V) {
          return testBit(Competitors, V);
        }))
      std::fill_n(Competitors, ValueWords, 0);
    if (Index != C.Definition || ReadsOld || testBit(Live, C.Old))
      continue;
    const Word *Bank = &BankSets[ValueBanks[C.New] * ValueWords];
    for (unsigned W = 0; W != ValueWords; ++W)
      Competitors[W] = Live[W] & Bank[W];
    for (unsigned V : Info.Uses)
      resetBit(Competitors, V);
  }
  for (unsigned V : Info.Uses)
    setBit(Live, V);
}

Schedule BlockProblem::getSchedule(const State &S) const {
  Schedule Result;
  Result.S = S.S;
  Result.Order.reserve(size());
  for (int I = S.Trail; I >= 0; I = Trails[I].first)
    Result.Order.push_back(Trails[I].second);
  assert(Result.Order.size() == size());
  return Result;
}

std::optional<Score> BlockProblem::evaluate(ArrayRef<Operation *> Order) {
  State S = Initial;
  for (Operation *Op : reverse(Order))
    if (!Op->hasTrait(Trait::Unscheduled) &&
        !step(S, Ctx.Numbers.Positions.lookup(Op)))
      return std::nullopt;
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

static bool isAcceptable(const std::optional<Score> &New,
                         const Score &Baseline, ArrayRef<unsigned> Limits) {
  return New && New->CarriedCopies <= Baseline.CarriedCopies &&
         !exceeds(*New, Limits);
}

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
      unsigned End =
          findBefore(B->Operations, Second, B->Operations.size());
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
    Ctx.Live.reset();
}

void lindwurm::scheduleAdjacent(MIFunction &F, ArrayRef<PressureBank> Banks,
                                ArrayRef<MCPhysReg> Unspillable,
                                ShouldScheduleAdjacent Policy,
                                RebaseRead Rebase) {
  PressureContext Ctx(F, Banks, Unspillable);
  ::scheduleAdjacent(F, Ctx, Policy, Rebase);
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
  // An operation placed in front of a state of the beam.
  struct Candidate {
    Key K;
    unsigned Parent;
    unsigned Index;
    Score S;
  };

  BlockProblem &P;
  ArrayRef<PressureBank> Banks;
  // Evaluations of all searches of the block.
  unsigned Evaluations = 0;
  std::vector<State> Beam, NextBeam;
  std::vector<Candidate> Candidates;

  bool dominates(const State &A, const State &B) const;

public:
  PressureSearch(BlockProblem &P, ArrayRef<PressureBank> Banks)
      : P(P), Banks(Banks) {}
  std::optional<Schedule> search(const Score &Baseline, unsigned Width,
                                 unsigned Budget);
  void retry(Schedule &Incumbent);
  void hoistAboveCalls(Schedule &S);
};
} // namespace

// Whether A is at least as good as B in every respect. Only schedules of the
// same suffix compare: what is live above them then agrees.
bool PressureSearch::dominates(const State &A, const State &B) const {
  if (!std::equal(A.Sets.begin(), A.Sets.begin() + P.getOperationWords(),
                  B.Sets.begin()))
    return false;
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    if (A.S.Peaks[I] > B.S.Peaks[I])
      return false;
  if (A.S.ExcessArea > B.S.ExcessArea || A.S.Copies > B.S.Copies ||
      A.S.LiveArea > B.S.LiveArea ||
      A.S.UnspillableArea > B.S.UnspillableArea ||
      A.S.AdjacencyMisses > B.S.AdjacencyMisses ||
      A.S.PendingFirst != B.S.PendingFirst ||
      A.S.CarriedCopies > B.S.CarriedCopies)
    return false;
  const Word *CrossedA = P.crossed(A), *CrossedB = P.crossed(B);
  for (unsigned W = 0, E = P.getValueWords(); W != E; ++W)
    if (CrossedA[W] & ~CrossedB[W])
      return false;
  return std::equal(CrossedA + P.getValueWords(), A.Sets.end(),
                    CrossedB + P.getValueWords());
}

// A beam search from the bottom of the block for a complete schedule with a
// lower final key than Baseline, within Budget evaluations.
std::optional<Schedule> PressureSearch::search(const Score &Baseline,
                                               unsigned Width,
                                               unsigned Budget) {
  P.clearTrails();
  Beam.assign(1, P.Initial);
  unsigned Used = 0;
  scope_exit Done([&] { Evaluations += Used; });
  // No peak goes beyond that of the baseline, but for a bank that fits and
  // stays within capacity: such a peak costs nothing.
  SmallVector<unsigned, MaxBanks> Bound = getLimits(Banks, Baseline);
  unsigned Words = P.getOperationWords();
  for (unsigned Round = 0, E = P.size(); Round != E; ++Round) {
    Candidates.clear();
    for (unsigned Parent = 0, N = Beam.size(); Parent != N; ++Parent) {
      const State &S = Beam[Parent];
      // The original suffix first, which wins exact ties.
      unsigned Legal = 0;
      const Word *Ready = P.ready(S);
      for (unsigned W = Words; W-- != 0 && Legal < ReadyLimit;)
        for (Word Bits = Ready[W]; Bits && Legal < ReadyLimit;) {
          unsigned Bit = Log2_64(Bits);
          Bits &= ~(Word(1) << Bit);
          if (Used >= Budget)
            return std::nullopt;
          ++Used;
          Candidate C;
          C.Parent = Parent;
          C.Index = W * WordBits + Bit;
          if (!P.score(S, C.Index, C.S) || exceeds(C.S, Bound))
            continue;
          C.K = P.key(C.S);
          Candidates.push_back(C);
          ++Legal;
        }
    }
    if (Candidates.empty())
      return std::nullopt;
    auto Take = [&](const Candidate &C, State &New) {
      New.S = C.S;
      P.place(New, C.Index);
    };
    if (Width == 1) {
      // The first of the lowest key.
      const Candidate *Best = &Candidates.front();
      for (const Candidate &C : Candidates)
        if (C.K < Best->K)
          Best = &C;
      Take(*Best, Beam[0]);
      P.addTrail(Beam[0], Best->Index);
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
      State &New = NextBeam[Taken];
      New.Sets = Beam[C.Parent].Sets;
      New.Trail = Beam[C.Parent].Trail;
      Take(C, New);
      if (any_of(ArrayRef<State>(NextBeam).take_front(Taken),
                 [&](const State &Other) { return dominates(Other, New); }))
        continue;
      P.addTrail(New, C.Index);
      if (++Taken == Width)
        break;
    }
    Beam.resize(Taken);
    for (unsigned I = 0; I != Taken; ++I)
      std::swap(Beam[I], NextBeam[I]);
  }
  // The beam is in the order of its keys.
  if (!(P.finalKey(Beam.front().S) < P.finalKey(Baseline)))
    return std::nullopt;
  return P.getSchedule(Beam.front());
}

// Search a block that still exceeds capacity again with wider beams. A block
// with clobbers, whose excess may be forced, keeps its result, as does one
// whose excess is that of its exit already, which no order lowers.
void PressureSearch::retry(Schedule &Incumbent) {
  ArrayRef<unsigned> Widths = RetryBeamWidth;
  if (P.size() > BeamMaxOperations)
    Widths = LargeRetryBeamWidths;
  unsigned Floor = P.excess(P.Initial.S);
  if (P.excess(Incumbent.S) <= Floor || P.hasClobbers())
    return;
  int Budget = RetryMaxEvaluations;
  for (unsigned Width : Widths) {
    if (Budget <= 0 || P.excess(Incumbent.S) <= Floor)
      break;
    unsigned Before = Evaluations;
    std::optional<Schedule> New = search(Incumbent.S, Width, Budget);
    Budget -= Evaluations - Before;
    const Score &Old = Incumbent.S;
    if (New && P.excess(New->S) < P.excess(Old) &&
        New->S.CarriedCopies <= Old.CarriedCopies &&
        New->S.AdjacencyMisses <= Old.AdjacencyMisses &&
        New->S.Copies + New->S.Crossed <= Old.Copies + Old.Crossed)
      Incumbent = std::move(*New);
  }
}

// Move work that follows a call, with what it needs from behind the call, in
// front of it where that lowers the cost. The search places such work below
// the call while the call is still to come and only sees what living across
// the call costs once it gets there: a comparison and the `cmov` reading its
// flags, both behind the call, keep their two inputs live across it where the
// selected value alone would do.
void PressureSearch::hoistAboveCalls(Schedule &S) {
  std::vector<unsigned> &Order = S.Order;
  SmallVector<unsigned, 4> Calls;
  for (unsigned Index : Order)
    if (P.info(Index).ClobberedBanks)
      Calls.push_back(Index);
  if (Calls.empty())
    return;
  unsigned Size = P.size(), Words = P.getOperationWords(),
           ValueWords = P.getValueWords();
  // The states of Order from the bottom, as far as they are known: what a
  // trial leaves in its place below need not be placed again.
  std::vector<State> Suffixes = {P.Initial};
  auto SuffixOf = [&](unsigned Placed) -> const State & {
    while (Suffixes.size() <= Placed) {
      Suffixes.push_back(Suffixes.back());
      [[maybe_unused]] bool Legal =
          P.step(Suffixes.back(), Order[Size - Suffixes.size() + 1]);
      assert(Legal);
    }
    return Suffixes[Placed];
  };
  unsigned Tries = 0;
  SmallVector<Word, 8> After, Group;
  SmallVector<Word, 8> Reads, Other;
  std::vector<unsigned> Trial;
  for (unsigned Call : Calls) {
    unsigned Position = find(Order, Call) - Order.begin();
    After.assign(Words, 0);
    for (unsigned I = Position + 1; I != Size; ++I)
      setBit(After.data(), Order[I]);
    std::vector<unsigned> Behind(Order.begin() + Position + 1, Order.end());
    for (unsigned Candidate : Behind) {
      if (!testBit(After.data(), Candidate))
        continue;
      // What the candidate needs from behind the call moves with it.
      Group.assign(Words, 0);
      SmallVector<unsigned, 8> Pending = {Candidate};
      bool NeedsCall = false;
      while (!Pending.empty()) {
        unsigned Index = Pending.pop_back_val();
        if (testBit(Group.data(), Index))
          continue;
        setBit(Group.data(), Index);
        NeedsCall |= testBit(P.predecessors(Index), Call);
        forEachBit(P.predecessors(Index), Words, [&](unsigned I) {
          if (testBit(After.data(), I))
            Pending.push_back(I);
        });
      }
      if (NeedsCall)
        continue;
      // Only a group in which an input from in front of the call dies can
      // shorten what crosses it.
      Reads.assign(ValueWords, 0);
      Other.assign(P.live(P.Initial), P.live(P.Initial) + ValueWords);
      forEachBit(After.data(), Words, [&](unsigned I) {
        bool Moves = testBit(Group.data(), I);
        for (unsigned V : P.info(I).Uses)
          setBit(Moves ? Reads.data() : Other.data(), V);
        if (Moves)
          for (unsigned V : P.info(I).Definitions)
            setBit(Other.data(), V);
      });
      if (none_of(seq(ValueWords),
                  [&](unsigned W) { return Reads[W] & ~Other[W]; }))
        continue;
      if (Tries == MaxCallHoists)
        return;
      ++Tries;
      Trial.assign(Order.begin(), Order.begin() + Position);
      ArrayRef<unsigned> Rest(Order.data() + Position + 1,
                              Order.size() - Position - 1);
      for (unsigned I : Rest)
        if (testBit(Group.data(), I))
          Trial.push_back(I);
      Trial.push_back(Call);
      for (unsigned I : Rest)
        if (!testBit(Group.data(), I))
          Trial.push_back(I);
      unsigned Common = 0;
      while (Order[Size - 1 - Common] == Trial[Size - 1 - Common])
        ++Common;
      State New = SuffixOf(Common);
      bool Legal = true;
      for (unsigned I = Common; I != Size && Legal; ++I)
        Legal = P.step(New, Trial[Size - 1 - I]);
      // Lower peaks alone do not pay for moving work: what lives across a
      // call is stored and reloaded whatever the peak.
      if (!Legal || !(P.costKey(New.S) < P.costKey(S.S)))
        continue;
      std::swap(Order, Trial);
      S.S = New.S;
      Suffixes.resize(std::min<size_t>(Suffixes.size(), Common + 1));
      Position = find(Order, Call) - Order.begin();
      for (unsigned W = 0; W != Words; ++W)
        After[W] &= ~Group[W];
    }
  }
}

void lindwurm::schedulePressure(MIFunction &F, ArrayRef<PressureBank> Banks,
                                ArrayRef<MCPhysReg> Unspillable,
                                ShouldScheduleAdjacent Policy,
                                CanCommute Commute, RebaseRead Rebase) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  PressureContext Ctx(F, Banks, Unspillable);
  if (Policy)
    ::scheduleAdjacent(F, Ctx, Policy, Rebase);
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
    PressureSearch Search(Problem, Banks);
    // The greedy run, then a beam for a short block.
    Schedule Best;
    Best.S = *Baseline;
    if (std::optional<Schedule> New =
            Search.search(*Baseline, 1, MaxEvaluations))
      Best = std::move(*New);
    if (Size <= BeamMaxOperations)
      if (std::optional<Schedule> New =
              Search.search(*Baseline, BeamWidth, MaxEvaluations);
          New && Problem.finalKey(New->S) < Problem.finalKey(Best.S))
        Best = std::move(*New);
    if (Best.Order.empty()) {
      Best.Order.resize(Size);
      std::iota(Best.Order.begin(), Best.Order.end(), 0);
    }
    Search.retry(Best);
    Search.hoistAboveCalls(Best);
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
    Ctx.Live.reset();
  if (Policy)
    ::scheduleAdjacent(F, Ctx, Policy, Rebase);
}
