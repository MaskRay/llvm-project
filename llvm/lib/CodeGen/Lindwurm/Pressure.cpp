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
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include <memory>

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

// The registers of Bank that Op needs at once, with the values of LiveAfter
// that live across it: what crosses, and the footprint of its reads, writes
// and clobbers, in which a read that dies may share the register of a write.
static unsigned instructionPressure(const PressureBank &Bank,
                                    const RegisterTable &Regs,
                                    const Operation &Op,
                                    ArrayRef<Value *> LiveAfter) {
  SmallPtrSet<const Value *, 8> Through;
  for (Value *V : LiveAfter)
    if (V->getDefiningOperation() != &Op && Bank.domain(Regs, V->Type))
      Through.insert(V);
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
    if (Through.count(V) && Tied < 0 && (Domain & ~Destroyed))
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
  return Through.size() + std::max({int(Reads.size()), int(WriteCount),
                                    Footprint - FlexibleOverlap});
}

RegisterPressure
lindwurm::computeRegisterPressure(const MIFunction &F,
                                  ArrayRef<PressureBank> Banks,
                                  const DenseSet<const Block *> &Only) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  Liveness Live(F);
  RegisterPressure Result;
  Result.Banks = Banks;
  Result.Maximum.assign(Banks.size(), 0);
  for (const Block *B : F.Blocks) {
    if (!Only.count(B))
      continue;
    LiveValues After = Live.getLiveOut(*B);
    SmallVector<PressurePeak, 2> &Peaks = Result.Blocks[B];
    Peaks.resize(Banks.size());
    for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank)
      Peaks[Bank].Count = count_if(After, [&](const Value *V) {
        return Banks[Bank].domain(Regs, V->Type) != 0;
      });
    for (unsigned Index = B->Operations.size(); Index-- != 0;) {
      const Operation &Op = *B->Operations[Index];
      if (!Op.hasTrait(Trait::Unscheduled))
        for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank) {
          unsigned Count =
              instructionPressure(Banks[Bank], Regs, Op, After.getArrayRef());
          if (Count >= Peaks[Bank].Count)
            Peaks[Bank] = {Count, &Op, Index};
        }
      livenessStepBackward(Op, After);
    }
    for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank)
      Result.Maximum[Bank] = std::max(Result.Maximum[Bank], Peaks[Bank].Count);
  }
  return Result;
}

namespace {
using Key = SmallVector<uint64_t, 8>;

// A schedule of a suffix of the block, from the bottom.
struct State {
  // The operations still to place.
  BitVector Remaining;
  // The values live in front of what is placed.
  BitVector Live;
  std::vector<unsigned> ReverseOrder;
  // Per bank, the most registers needed at once.
  SmallVector<unsigned, 3> Peaks;
  uint64_t ExcessArea = 0;
  // Tied inputs that outlive their instruction.
  unsigned Copies = 0;
  // The values live across an operation that clobbers their bank.
  BitVector Crossed;
  uint64_t LiveArea = 0;
  uint64_t UnspillableArea = 0;
  // Requested pairs with an instruction between them.
  unsigned AdjacencyMisses = 0;
  int PendingFirst = -1;
  // Per carried value: the values that may take the register of its old
  // value before it is defined, while the last read of the old value is
  // still to come above; empty once decided.
  std::vector<BitVector> CarriedWatch;
  unsigned CarriedCopies = 0;
};
using StateRef = std::shared_ptr<const State>;

// A value of the block that an edge passes back as the next value of an
// argument the block reads, the old value.
struct CarriedUpdate {
  unsigned Definition;
  unsigned New, Old;
  // The values of its banks, which compete for the register of the old one.
  BitVector Bank;
};

struct BlockProblem {
  const RegisterTable &Regs;
  ArrayRef<PressureBank> Banks;
  RegUnits UnspillableUnits;
  std::vector<Operation *> Operations;
  DenseMap<const Operation *, unsigned> Positions;
  // The values that take a register of a bank or an unspillable one.
  std::vector<Value *> Values;
  DenseMap<const Value *, int> ValueIndices;
  std::vector<BitVector> BankValues;
  std::vector<std::pair<unsigned, RegUnits>> UnspillableValues;
  // Per operation: what it reads and defines, by value; the operations that
  // come behind it; the unspillable units it overwrites.
  std::vector<BitVector> Uses, Definitions, Successors;
  std::vector<RegUnits> Clobbers;
  // Per operation: each tied input and the inputs it can be commuted with.
  std::vector<SmallVector<std::pair<unsigned, BitVector>, 1>> Ties;
  // Per operation: the banks whose registers it clobbers, one bit each.
  std::vector<unsigned> ClobberedBanks;
  // The first operation of the requested pair each second one ends.
  DenseMap<unsigned, unsigned> AdjacencyPredecessors;
  std::vector<CarriedUpdate> Carried;
  // The footprint of an operation depends on which of its operands cross it,
  // not on the other live values.
  std::vector<SmallVector<unsigned, 4>> UseLists;
  DenseMap<std::pair<unsigned, uint64_t>, int> Footprints;
  StateRef Initial;

  BlockProblem(const Block &B, const LiveValues &LiveOut,
               ArrayRef<PressureBank> Banks, const RegUnits &UnspillableUnits,
               ShouldScheduleAdjacent Policy, CanCommute Commute);
  int valueIndex(const Value &V);
  bool isUnspillable(const Value &V) const {
    return V.Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(V.Type.Reg).intersects(UnspillableUnits);
  }
  unsigned excess(const State &S) const {
    unsigned Result = 0;
    for (unsigned I = 0, E = Banks.size(); I != E; ++I)
      if (S.Peaks[I] > Banks[I].Registers.size())
        Result += S.Peaks[I] - Banks[I].Registers.size();
    return Result;
  }
  // The part of the final key that predicts instructions. A copy on a loop
  // edge executes every iteration, where a separated pair only loses a fused
  // decode.
  Key costKey(const State &S) const {
    return {excess(S), S.CarriedCopies, S.AdjacencyMisses, S.ExcessArea,
            S.Copies + S.Crossed.count()};
  }
  // Ranks partial schedules: peaks below capacity still predict the excess
  // that the rest of the block may add.
  Key key(const State &S) const {
    uint64_t Peaks = 0;
    for (unsigned Peak : S.Peaks)
      Peaks += Peak;
    return {excess(S),
            S.CarriedCopies,
            S.AdjacencyMisses,
            S.ExcessArea,
            Peaks,
            S.LiveArea,
            S.UnspillableArea,
            S.Copies + S.Crossed.count()};
  }
  // Ranks complete schedules: a copy is an instruction, a lower peak within
  // capacity is not.
  Key finalKey(const State &S) const {
    Key Result = costKey(S);
    uint64_t Peaks = 0;
    for (unsigned Peak : S.Peaks)
      Peaks += Peak;
    Result.append({Peaks, S.LiveArea, S.UnspillableArea});
    return Result;
  }
  StateRef step(const State &S, unsigned Index);
  StateRef evaluate(ArrayRef<Operation *> Order);
  StateRef evaluateIndices(ArrayRef<unsigned> Order);
};
} // namespace

int BlockProblem::valueIndex(const Value &V) {
  auto [It, New] = ValueIndices.try_emplace(&V, -1);
  if (!New)
    return It->second;
  bool InBank = any_of(Banks, [&](const PressureBank &Bank) {
    return Bank.domain(Regs, V.Type) != 0;
  });
  if (isArbitrary(&V) || !(InBank || isUnspillable(V)))
    return -1;
  int Index = Values.size();
  It->second = Index;
  Values.push_back(const_cast<Value *>(&V));
  if (isUnspillable(V))
    UnspillableValues.push_back(
        {Index, Regs.getUnits(V.Type.Reg) & UnspillableUnits});
  return Index;
}

// The pairs of a producer and a reader of its result in the block that Policy
// wants adjacent, each operation in at most one.
static std::vector<std::pair<Operation *, Operation *>>
requestedPairs(ArrayRef<Operation *> Operations,
               ShouldScheduleAdjacent Policy) {
  std::vector<std::pair<Operation *, Operation *>> Result;
  DenseSet<const Operation *> Used;
  for (Operation *Second : reverse(Operations)) {
    if (Used.count(Second) || !emitsInstruction(*Second))
      continue;
    for (Operand *O : Second->Operands) {
      Operation *First = O->get() ? O->get()->getDefiningOperation() : nullptr;
      if (First && First->Parent == Second->Parent && !Used.count(First) &&
          emitsInstruction(*First) && Policy(*First, *Second)) {
        Result.push_back({First, Second});
        Used.insert(First);
        Used.insert(Second);
        break;
      }
    }
  }
  return Result;
}

static bool areAdjacent(ArrayRef<Operation *> Operations,
                        const Operation *First, const Operation *Second) {
  unsigned Start = find(Operations, First) - Operations.begin();
  unsigned End = find(Operations, Second) - Operations.begin();
  if (Start >= End)
    return false;
  for (unsigned I = Start + 1; I != End; ++I)
    if (emitsInstruction(*Operations[I]))
      return false;
  return true;
}

// The order with First delayed past the instructions that do not depend on
// it, to Second. What depends on it and emits no code travels with it; an
// instruction that reads it in between makes the pair impossible.
static bool clusteredOrder(ArrayRef<Operation *> Operations, Operation *First,
                           Operation *Second,
                           std::vector<Operation *> &Result) {
  unsigned Start = find(Operations, First) - Operations.begin();
  unsigned End = find(Operations, Second) - Operations.begin();
  if (Start >= End)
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

BlockProblem::BlockProblem(const Block &B, const LiveValues &LiveOut,
                           ArrayRef<PressureBank> Banks,
                           const RegUnits &UnspillableUnits,
                           ShouldScheduleAdjacent Policy, CanCommute Commute)
    : Regs(B.getFunction().Module->Tgt.getRegisters()), Banks(Banks),
      UnspillableUnits(UnspillableUnits) {
  for (Operation *Op : B.Operations)
    if (!Op->hasTrait(Trait::Unscheduled)) {
      Positions[Op] = Operations.size();
      Operations.push_back(Op);
    }
  unsigned Size = Operations.size();
  // By value index until all values are known.
  std::vector<SmallVector<unsigned, 2>> Defined(Size);
  std::vector<SmallVector<std::pair<unsigned, SmallVector<unsigned, 2>>, 1>>
      TiedInputs(Size);
  UseLists.resize(Size);
  Successors.assign(Size, BitVector(Size));
  SmallVector<std::pair<unsigned, unsigned>, 2> Commutations;
  for (unsigned I = 0; I != Size; ++I) {
    Operation &Op = *Operations[I];
    auto DependOn = [&](const Value *V) {
      const Operation *Def = V ? V->getDefiningOperation() : nullptr;
      auto It = Def ? Positions.find(Def) : Positions.end();
      if (It != Positions.end() && It->second != I)
        Successors[It->second].set(I);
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
          Successors[J].set(I);
    }
    for (Operand *O : Op.Operands)
      if (int Index = valueIndex(*O->get());
          Index >= 0 && !is_contained(UseLists[I], unsigned(Index)))
        UseLists[I].push_back(Index);
    for (Value *R : Op.Results)
      if (int Index = valueIndex(*R); Index >= 0)
        Defined[I].push_back(Index);
    Clobbers.push_back(getClobberedUnits(Op, Regs) & UnspillableUnits);
    Commutations.clear();
    if (Commute)
      Commute(Op, Commutations);
    for (Operand *O : Op.Operands) {
      if (O->C.Kind != Constraint::RegClass || O->C.TiedTo < 0)
        continue;
      int Tied = valueIndex(*O->get());
      if (Tied < 0)
        continue;
      SmallVector<unsigned, 2> Partners;
      for (auto [Index0, Index1] : Commutations) {
        if (Index0 != O->Number && Index1 != O->Number)
          continue;
        int Partner = valueIndex(
            *Op.Operands[Index0 == O->Number ? Index1 : Index0]->get());
        if (Partner >= 0 && Partner != Tied)
          Partners.push_back(Partner);
      }
      TiedInputs[I].push_back({Tied, Partners});
    }
    unsigned BanksClobbered = 0;
    RegUnits Clobbers = getClobberMask(Op);
    for (unsigned Bank = 0, NumBanks = Banks.size(); Bank != NumBanks; ++Bank)
      if (Banks[Bank].mask(Regs, Clobbers))
        BanksClobbered |= 1u << Bank;
    ClobberedBanks.push_back(BanksClobbered);
  }
  // A value that only passes through costs the allocator nothing here when it
  // gives up its register: its next read is beyond the block, so it is the
  // first to go. Only unspillable ones stay in the model.
  SmallVector<unsigned, 8> LiveIndices;
  for (Value *V : LiveOut)
    if (ValueIndices.count(V) || isUnspillable(*V))
      if (int Index = valueIndex(*V); Index >= 0)
        LiveIndices.push_back(Index);

  unsigned NumValues = Values.size();
  auto ToBits = [&](ArrayRef<unsigned> Indices) {
    BitVector Bits(NumValues);
    for (unsigned Index : Indices)
      Bits.set(Index);
    return Bits;
  };
  BankValues.assign(Banks.size(), BitVector(NumValues));
  for (unsigned V = 0; V != NumValues; ++V)
    for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank)
      if (Banks[Bank].domain(Regs, Values[V]->Type))
        BankValues[Bank].set(V);
  Ties.resize(Size);
  for (unsigned I = 0; I != Size; ++I) {
    Uses.push_back(ToBits(UseLists[I]));
    Definitions.push_back(ToBits(Defined[I]));
    for (auto &[Tied, Partners] : TiedInputs[I])
      Ties[I].push_back({Tied, ToBits(Partners)});
  }
  auto Initial = std::make_shared<State>();
  Initial->Remaining = BitVector(Size, true);
  Initial->Live = ToBits(LiveIndices);
  Initial->Crossed = BitVector(NumValues);
  for (const BitVector &Mask : BankValues) {
    BitVector Common = Initial->Live;
    Common &= Mask;
    Initial->Peaks.push_back(Common.count());
  }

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
    if (!is_contained(Edges, Edge))
      Edges.push_back(Edge);
  for (BlockEdge *Edge : Edges)
    for (Operand *O : Edge->Operands) {
      const Value *V = O->get();
      if (!V || !V->getDefiningOperation() ||
          !Positions.count(V->getDefiningOperation()))
        continue;
      int New = ValueIndices.lookup(V);
      int Old = -1;
      if (auto It = ValueIndices.find(Edge->Dest->Arguments[O->Number]);
          It != ValueIndices.end())
        Old = It->second;
      if (!ValueIndices.count(V) || New < 0 || Old < 0 ||
          Initial->Live.test(Old))
        continue;
      BitVector Bank(NumValues);
      for (const BitVector &Mask : BankValues)
        if (Mask.test(New))
          Bank |= Mask;
      Carried.push_back({Positions.lookup(V->getDefiningOperation()),
                         unsigned(New), unsigned(Old), std::move(Bank)});
    }
  Initial->CarriedWatch.assign(Carried.size(), BitVector(NumValues));
  this->Initial = Initial;

  if (!Policy)
    return;
  std::vector<std::pair<Operation *, Operation *>> Pairs =
      requestedPairs(Operations, Policy);
  for (auto [First, Second] : Pairs)
    AdjacencyPredecessors[Positions.lookup(Second)] = Positions.lookup(First);
  StateRef Baseline = evaluate(Operations);
  bool Fits = Baseline != nullptr;
  for (unsigned Bank = 0, E = Banks.size(); Fits && Bank != E; ++Bank)
    Fits = Baseline->Peaks[Bank] <= Banks[Bank].Registers.size();
  if (!Fits)
    return;
  // Keep the accepted pairs together while the block is within capacity. An
  // overfull block keeps a soft preference, so that the search may split a
  // pair to lower the demand for spills.
  for (auto [First, Second] : Pairs) {
    if (!areAdjacent(Operations, First, Second))
      continue;
    unsigned A = Positions.lookup(First), C = Positions.lookup(Second);
    for (unsigned I = 0; I != Size; ++I) {
      if (!emitsInstruction(*Operations[I]))
        continue;
      if (I < A)
        Successors[I].set(A);
      else if (I > C)
        Successors[C].set(I);
    }
  }
}

// Place operation Index in front of the schedule of S; null if that puts a
// write of an unspillable register into the life of one of its values.
StateRef BlockProblem::step(const State &S, unsigned Index) {
  BitVector Through = S.Live;
  Through.reset(Definitions[Index]);
  // Nothing may overwrite an unspillable value that the suffix needs, and two
  // values of one register cannot be live at once.
  for (auto &[V, Units] : UnspillableValues)
    if (Through.test(V) && Units.intersects(Clobbers[Index]))
      return nullptr;
  BitVector Live = Through;
  Live |= Uses[Index];
  RegUnits LiveUnits;
  unsigned UnspillableCount = 0;
  for (auto &[V, Units] : UnspillableValues) {
    if (!Live.test(V))
      continue;
    if (LiveUnits.intersects(Units))
      return nullptr;
    LiveUnits |= Units;
    ++UnspillableCount;
  }
  // The operands that live on behind the operation.
  const SmallVectorImpl<unsigned> &UseList = UseLists[Index];
  uint64_t CrossingMask = 0;
  SmallVector<Value *, 8> Crossing;
  for (unsigned I = 0, E = UseList.size(); I != E; ++I)
    if (Through.test(UseList[I])) {
      CrossingMask |= I < 64 ? uint64_t(1) << I : 0;
      Crossing.push_back(Values[UseList[I]]);
    }
  bool Cacheable = UseList.size() <= 64;
  unsigned NumBanks = Banks.size();
  SmallVector<unsigned, 3> Pressure;
  for (unsigned Bank = 0; Bank != NumBanks; ++Bank) {
    std::pair<unsigned, uint64_t> CacheKey = {Index * NumBanks + Bank,
                                              CrossingMask};
    auto It = Cacheable ? Footprints.find(CacheKey) : Footprints.end();
    int Footprint;
    if (It != Footprints.end()) {
      Footprint = It->second;
    } else {
      Footprint =
          instructionPressure(Banks[Bank], Regs, *Operations[Index], Crossing);
      for (Value *V : Crossing)
        Footprint -= BankValues[Bank].test(ValueIndices.lookup(V));
      if (Cacheable)
        Footprints[CacheKey] = Footprint;
    }
    BitVector InBank = Through;
    InBank &= BankValues[Bank];
    Pressure.push_back(InBank.count() + Footprint);
  }
  unsigned Weight = !Operations[Index]->hasTrait(Trait::NoCode);

  auto New = std::make_shared<State>();
  New->Remaining = S.Remaining;
  New->Remaining.reset(Index);
  New->ReverseOrder = S.ReverseOrder;
  New->ReverseOrder.push_back(Index);
  New->ExcessArea = S.ExcessArea;
  New->LiveArea = S.LiveArea;
  for (unsigned Bank = 0; Bank != NumBanks; ++Bank) {
    New->Peaks.push_back(std::max(S.Peaks[Bank], Pressure[Bank]));
    if (Pressure[Bank] > Banks[Bank].Registers.size())
      New->ExcessArea +=
          Weight * (Pressure[Bank] - Banks[Bank].Registers.size());
    BitVector InBank = Live;
    InBank &= BankValues[Bank];
    New->LiveArea += Weight * InBank.count();
  }
  // A tied input that outlives its instruction is copied first, unless the
  // allocator can commute in an input that dies here.
  New->Copies = S.Copies;
  for (auto &[Tied, Partners] : Ties[Index])
    if (Through.test(Tied) && !Partners.test(Through))
      ++New->Copies;
  // Every value of a bank a call clobbers that lives past it takes a
  // callee-saved register or a spill, once, however many calls it crosses.
  New->Crossed = S.Crossed;
  for (unsigned Bank = 0; Bank != NumBanks; ++Bank)
    if (ClobberedBanks[Index] >> Bank & 1) {
      BitVector InBank = Through;
      InBank &= BankValues[Bank];
      New->Crossed |= InBank;
    }
  New->UnspillableArea = S.UnspillableArea + Weight * UnspillableCount;

  // Follow each carried value upwards from its definition to the last read of
  // its old value. The edge needs a copy if the old value is still live where
  // the new one is defined, or if something defined in between lives across
  // that definition: it can take the register of the old value, which the
  // new value then cannot have.
  New->CarriedWatch = S.CarriedWatch;
  New->CarriedCopies = S.CarriedCopies;
  for (unsigned K = 0, E = Carried.size(); K != E; ++K) {
    const CarriedUpdate &C = Carried[K];
    BitVector &Competitors = New->CarriedWatch[K];
    if (Competitors.any()) {
      if (Definitions[Index].anyCommon(Competitors)) {
        ++New->CarriedCopies;
        Competitors.reset();
      } else if (Uses[Index].test(C.Old)) {
        Competitors.reset();
      }
    }
    if (Index != C.Definition)
      continue;
    if (Through.test(C.Old)) {
      ++New->CarriedCopies;
    } else if (!Uses[Index].test(C.Old)) {
      Competitors = Through;
      Competitors.reset(Uses[Index]);
      Competitors &= C.Bank;
    }
  }
  New->AdjacencyMisses = S.AdjacencyMisses;
  New->PendingFirst = S.PendingFirst;
  if (Weight) {
    if (S.PendingFirst >= 0 && S.PendingFirst != int(Index))
      ++New->AdjacencyMisses;
    auto It = AdjacencyPredecessors.find(Index);
    New->PendingFirst = It == AdjacencyPredecessors.end() ? -1 : It->second;
  }
  New->Live = std::move(Live);
  return New;
}

StateRef BlockProblem::evaluate(ArrayRef<Operation *> Order) {
  StateRef S = Initial;
  for (Operation *Op : reverse(Order)) {
    if (Op->hasTrait(Trait::Unscheduled))
      continue;
    S = step(*S, Positions.lookup(Op));
    if (!S)
      return nullptr;
  }
  return S;
}

StateRef BlockProblem::evaluateIndices(ArrayRef<unsigned> Order) {
  StateRef S = Initial;
  for (unsigned Index : reverse(Order)) {
    S = step(*S, Index);
    if (!S)
      return nullptr;
  }
  return S;
}

static RegUnits unitsOf(const RegisterTable &Regs, ArrayRef<MCPhysReg> List) {
  RegUnits Units;
  for (MCPhysReg Reg : List)
    Units |= Regs.getUnits(Reg);
  return Units;
}

static void setOperations(Block &B, ArrayRef<Operation *> Order) {
  assert(Order.size() == B.Operations.size());
  std::copy(Order.begin(), Order.end(), B.Operations.begin());
}

static bool isAcceptable(const StateRef &Score, const State &Baseline,
                         ArrayRef<unsigned> Limits) {
  if (!Score || Score->CarriedCopies > Baseline.CarriedCopies)
    return false;
  for (unsigned I = 0, E = Limits.size(); I != E; ++I)
    if (Score->Peaks[I] > Limits[I])
      return false;
  return true;
}

void lindwurm::scheduleAdjacent(MIFunction &F, ArrayRef<PressureBank> Banks,
                                ArrayRef<MCPhysReg> Unspillable,
                                ShouldScheduleAdjacent Policy,
                                RebaseRead Rebase) {
  RegUnits UnspillableUnits =
      unitsOf(F.Module->Tgt.getRegisters(), Unspillable);
  Liveness Live(F);
  for (Block *B : F.Blocks) {
    std::vector<std::pair<Operation *, Operation *>> Pairs =
        requestedPairs(B->Operations, Policy);
    if (Pairs.empty())
      continue;
    const LiveValues &LiveOut = Live.getLiveOut(*B);
    auto Problem = std::make_unique<BlockProblem>(
        *B, LiveOut, Banks, UnspillableUnits, nullptr, nullptr);
    StateRef Baseline = Problem->evaluate(B->Operations);
    if (!Baseline)
      report_fatal_error("adjacency scheduling requires repaired unspillable "
                         "lifetimes");
    // A bank that fits may fill up; one beyond capacity keeps its peak.
    SmallVector<unsigned, 3> Limits;
    for (unsigned I = 0, E = Banks.size(); I != E; ++I)
      Limits.push_back(
          std::max<unsigned>(Baseline->Peaks[I], Banks[I].Registers.size()));
    std::vector<Operation *> Candidate;
    for (auto [First, Second] : Pairs) {
      if (areAdjacent(B->Operations, First, Second) ||
          !clusteredOrder(B->Operations, First, Second, Candidate))
        continue;
      StateRef Score = Problem->evaluate(Candidate);
      if (isAcceptable(Score, *Baseline, Limits)) {
        setOperations(*B, Candidate);
        Baseline = Score;
        continue;
      }
      if (!Rebase)
        continue;
      // Let First read the result of an instruction between the pair in place
      // of what that computes it from, and cluster the pair behind it: the
      // first rewrite whose order passes the checks stays.
      std::vector<Operation *> Operations(B->Operations.begin(),
                                          B->Operations.end());
      unsigned Start = find(Operations, First) - Operations.begin();
      unsigned End = find(Operations, Second) - Operations.begin();
      for (unsigned I = Start + 1; I < End; ++I) {
        Operation *Mover = Operations[I];
        if (!emitsInstruction(*Mover))
          continue;
        std::function<void()> Undo = Rebase(*First, *Mover);
        if (!Undo)
          continue;
        if (clusteredOrder(Operations, First, Second, Candidate)) {
          setOperations(*B, Candidate);
          auto Rebased = std::make_unique<BlockProblem>(
              *B, LiveOut, Banks, UnspillableUnits, nullptr, nullptr);
          StateRef RebasedScore = Rebased->evaluate(Candidate);
          if (isAcceptable(RebasedScore, *Baseline, Limits)) {
            Problem = std::move(Rebased);
            Baseline = RebasedScore;
            break;
          }
          setOperations(*B, Operations);
        }
        Undo();
      }
    }
  }
}

// Where a carried update must come in front of readers of the old value, as
// the `inc` of an index in front of the comparison that loads through it, let
// them read the new value: the update then overwrites the old one in place and
// the edge needs no copy. The rewrite stays only where the copy goes and no
// peak rises.
static void rebaseCarriedReaders(Block &B, const LiveValues &LiveOut,
                                 ArrayRef<PressureBank> Banks,
                                 const RegUnits &UnspillableUnits,
                                 RebaseRead Rebase) {
  BlockProblem Problem(B, LiveOut, Banks, UnspillableUnits, nullptr, nullptr);
  StateRef Baseline = Problem.evaluate(B.Operations);
  if (!Baseline || !Baseline->CarriedCopies)
    return;
  SmallVector<unsigned, 3> Limits;
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    Limits.push_back(
        std::max<unsigned>(Baseline->Peaks[I], Banks[I].Registers.size()));
  SmallVector<std::pair<Operation *, Value *>, 4> Updates;
  for (const CarriedUpdate &C : Problem.Carried)
    Updates.push_back(
        {Problem.Operations[C.Definition], Problem.Values[C.Old]});
  for (auto [Update, Old] : Updates) {
    unsigned At = find(B.Operations, Update) - B.Operations.begin();
    SmallVector<Operation *, 2> Readers;
    for (Operand &Use : Old->uses()) {
      Operation *Reader = Use.getOperation();
      if (Reader && Reader->Parent == &B && Reader != Update &&
          unsigned(find(B.Operations, Reader) - B.Operations.begin()) > At &&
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
      BlockProblem Rebased(B, LiveOut, Banks, UnspillableUnits, nullptr,
                           nullptr);
      StateRef Score = Rebased.evaluate(B.Operations);
      if (Score && Score->CarriedCopies < Baseline->CarriedCopies &&
          isAcceptable(Score, *Baseline, Limits)) {
        Baseline = Score;
        continue;
      }
    }
    for (std::function<void()> &Undo : reverse(Undos))
      Undo();
  }
}

namespace {
class PressureSearch {
  BlockProblem &P;
  // Evaluations of all searches of the block.
  unsigned Evaluations = 0;

  static bool dominates(const State &A, const State &B);
  static bool exceeds(const State &S, ArrayRef<unsigned> Bound) {
    for (unsigned I = 0, E = Bound.size(); I != E; ++I)
      if (S.Peaks[I] > Bound[I])
        return true;
    return false;
  }

public:
  explicit PressureSearch(BlockProblem &P) : P(P) {}
  StateRef search(const StateRef &Baseline, unsigned Width, unsigned Budget);
  StateRef retry(StateRef Incumbent);
  StateRef hoistAboveCalls(StateRef S);
};
} // namespace

// Whether A is at least as good as B in every respect. Only schedules of the
// same suffix compare: what is live above them then agrees.
bool PressureSearch::dominates(const State &A, const State &B) {
  if (A.Remaining != B.Remaining || A.Live != B.Live)
    return false;
  for (unsigned I = 0, E = A.Peaks.size(); I != E; ++I)
    if (A.Peaks[I] > B.Peaks[I])
      return false;
  return A.ExcessArea <= B.ExcessArea && A.Copies <= B.Copies &&
         !A.Crossed.test(B.Crossed) && A.LiveArea <= B.LiveArea &&
         A.UnspillableArea <= B.UnspillableArea &&
         A.AdjacencyMisses <= B.AdjacencyMisses &&
         A.PendingFirst == B.PendingFirst &&
         A.CarriedCopies <= B.CarriedCopies && A.CarriedWatch == B.CarriedWatch;
}

// A beam search from the bottom of the block; Baseline unless it finds a
// complete schedule with a lower final key within Budget evaluations.
StateRef PressureSearch::search(const StateRef &Baseline, unsigned Width,
                                unsigned Budget) {
  std::vector<StateRef> Beam = {P.Initial};
  unsigned Used = 0;
  // No peak goes beyond that of the baseline, but for a bank that fits and
  // stays within capacity: such a peak costs nothing.
  SmallVector<unsigned, 3> Bound;
  for (unsigned I = 0, E = P.Banks.size(); I != E; ++I)
    Bound.push_back(
        std::max<unsigned>(Baseline->Peaks[I], P.Banks[I].Registers.size()));
  for (unsigned Round = 0, E = P.Operations.size(); Round != E; ++Round) {
    std::vector<StateRef> Candidates;
    for (const StateRef &S : Beam) {
      // The original suffix first, which wins exact ties.
      unsigned Legal = 0;
      for (int Index = S->Remaining.find_last();
           Index >= 0 && Legal < ReadyLimit;
           Index = S->Remaining.find_prev(Index)) {
        if (P.Successors[Index].anyCommon(S->Remaining))
          continue;
        if (Used >= Budget) {
          Evaluations += Used;
          return Baseline;
        }
        ++Used;
        StateRef Candidate = P.step(*S, Index);
        if (!Candidate || exceeds(*Candidate, Bound))
          continue;
        Candidates.push_back(std::move(Candidate));
        ++Legal;
      }
    }
    if (Candidates.empty()) {
      Evaluations += Used;
      return Baseline;
    }
    std::vector<Key> Keys;
    for (const StateRef &Candidate : Candidates)
      Keys.push_back(P.key(*Candidate));
    std::vector<unsigned> Order(Candidates.size());
    for (unsigned I = 0, N = Order.size(); I != N; ++I)
      Order[I] = I;
    stable_sort(Order,
                [&](unsigned A, unsigned B) { return Keys[A] < Keys[B]; });
    Beam.clear();
    for (unsigned I : Order) {
      if (any_of(Beam, [&](const StateRef &Other) {
            return dominates(*Other, *Candidates[I]);
          }))
        continue;
      Beam.push_back(Candidates[I]);
      if (Beam.size() == Width)
        break;
    }
  }
  Evaluations += Used;
  // The beam is in the order of its keys.
  const StateRef &Best = Beam.front();
  return P.finalKey(*Best) < P.finalKey(*Baseline) ? Best : Baseline;
}

// Search a block that still exceeds capacity again with wider beams. A block
// with clobbers, whose excess may be forced, keeps its result, as does one
// whose excess is that of its exit already, which no order lowers.
StateRef PressureSearch::retry(StateRef Incumbent) {
  ArrayRef<unsigned> Widths = RetryBeamWidth;
  if (P.Operations.size() > BeamMaxOperations)
    Widths = LargeRetryBeamWidths;
  unsigned Floor = P.excess(*P.Initial);
  if (P.excess(*Incumbent) <= Floor ||
      any_of(P.ClobberedBanks, [](unsigned Banks) { return Banks != 0; }))
    return Incumbent;
  int Budget = RetryMaxEvaluations;
  for (unsigned Width : Widths) {
    if (Budget <= 0 || P.excess(*Incumbent) <= Floor)
      break;
    unsigned Before = Evaluations;
    StateRef Candidate = search(Incumbent, Width, Budget);
    Budget -= Evaluations - Before;
    if (P.excess(*Candidate) >= P.excess(*Incumbent) ||
        Candidate->CarriedCopies > Incumbent->CarriedCopies ||
        Candidate->AdjacencyMisses > Incumbent->AdjacencyMisses ||
        Candidate->Copies + Candidate->Crossed.count() >
            Incumbent->Copies + Incumbent->Crossed.count())
      continue;
    Incumbent = Candidate;
  }
  return Incumbent;
}

// Move work that follows a call, with what it needs from behind the call, in
// front of it where that lowers the cost. The search places such work below
// the call while the call is still to come and only sees what living across
// the call costs once it gets there: a comparison and the `cmov` reading its
// flags, both behind the call, keep their two inputs live across it where the
// selected value alone would do.
StateRef PressureSearch::hoistAboveCalls(StateRef S) {
  std::vector<unsigned> Order(S->ReverseOrder.rbegin(), S->ReverseOrder.rend());
  SmallVector<unsigned, 4> Calls;
  for (unsigned Index : Order)
    if (P.ClobberedBanks[Index])
      Calls.push_back(Index);
  if (Calls.empty())
    return S;
  unsigned Size = P.Operations.size();
  std::vector<BitVector> Predecessors(Size, BitVector(Size));
  for (unsigned I = 0; I != Size; ++I)
    for (unsigned Successor : P.Successors[I].set_bits())
      Predecessors[Successor].set(I);
  StateRef Best = S;
  unsigned Tries = 0;
  for (unsigned Call : Calls) {
    unsigned Position = find(Order, Call) - Order.begin();
    BitVector After(Size);
    for (unsigned I = Position + 1; I != Size; ++I)
      After.set(Order[I]);
    std::vector<unsigned> Behind(Order.begin() + Position + 1, Order.end());
    for (unsigned Candidate : Behind) {
      if (!After.test(Candidate))
        continue;
      // What the candidate needs from behind the call moves with it.
      BitVector Group(Size);
      SmallVector<unsigned, 8> Pending = {Candidate};
      while (!Pending.empty()) {
        unsigned Index = Pending.pop_back_val();
        if (Group.test(Index))
          continue;
        Group.set(Index);
        for (unsigned Predecessor : Predecessors[Index].set_bits())
          if (After.test(Predecessor))
            Pending.push_back(Predecessor);
      }
      if (any_of(Group.set_bits(),
                 [&](unsigned I) { return Predecessors[I].test(Call); }))
        continue;
      // Only a group in which an input from in front of the call dies can
      // shorten what crosses it.
      unsigned NumValues = P.Values.size();
      BitVector Reads(NumValues), Defined(NumValues), Later(NumValues);
      for (unsigned I : Group.set_bits()) {
        Reads |= P.Uses[I];
        Defined |= P.Definitions[I];
      }
      for (unsigned I : After.set_bits())
        if (!Group.test(I))
          Later |= P.Uses[I];
      Reads.reset(Defined);
      Reads.reset(Later);
      Reads.reset(P.Initial->Live);
      if (Reads.none())
        continue;
      if (Tries == MaxCallHoists)
        return Best;
      ++Tries;
      std::vector<unsigned> Trial(Order.begin(), Order.begin() + Position);
      ArrayRef<unsigned> Rest(Order.data() + Position + 1,
                              Order.size() - Position - 1);
      for (unsigned I : Rest)
        if (Group.test(I))
          Trial.push_back(I);
      Trial.push_back(Call);
      for (unsigned I : Rest)
        if (!Group.test(I))
          Trial.push_back(I);
      StateRef Score = P.evaluateIndices(Trial);
      // Lower peaks alone do not pay for moving work: what lives across a
      // call is stored and reloaded whatever the peak.
      if (!Score || !(P.costKey(*Score) < P.costKey(*Best)))
        continue;
      Order = std::move(Trial);
      Best = Score;
      Position = find(Order, Call) - Order.begin();
      After.reset(Group);
    }
  }
  return Best;
}

void lindwurm::schedulePressure(MIFunction &F, ArrayRef<PressureBank> Banks,
                                ArrayRef<MCPhysReg> Unspillable,
                                ShouldScheduleAdjacent Policy,
                                CanCommute Commute, RebaseRead Rebase) {
  assert(F.hasProperty(FunctionProperty::Scheduled) &&
         !F.hasProperty(FunctionProperty::RegistersAssigned));
  if (Policy)
    scheduleAdjacent(F, Banks, Unspillable, Policy, Rebase);
  RegUnits UnspillableUnits =
      unitsOf(F.Module->Tgt.getRegisters(), Unspillable);
  Liveness Live(F);
  for (Block *B : F.Blocks) {
    unsigned Size = count_if(B->Operations, [](const Operation *Op) {
      return !Op->hasTrait(Trait::Unscheduled);
    });
    if (Size < 2 || Size > MaxOperations)
      continue;
    BlockProblem Problem(*B, Live.getLiveOut(*B), Banks, UnspillableUnits,
                         Policy, Commute);
    StateRef Baseline = Problem.evaluate(Problem.Operations);
    if (!Baseline)
      report_fatal_error("pressure scheduling requires repaired unspillable "
                         "lifetimes");
    PressureSearch Search(Problem);
    // The greedy run, then a beam for a short block.
    StateRef Best = Search.search(Baseline, 1, MaxEvaluations);
    if (Size <= BeamMaxOperations) {
      StateRef Alternative = Search.search(Baseline, BeamWidth, MaxEvaluations);
      if (Problem.finalKey(*Alternative) < Problem.finalKey(*Best))
        Best = Alternative;
    }
    Best = Search.retry(Best);
    Best = Search.hoistAboveCalls(Best);
    if (Best != Baseline) {
      std::vector<Operation *> Order;
      for (Operation *Op : B->Operations)
        if (Op->hasTrait(Trait::Unscheduled))
          Order.push_back(Op);
      for (unsigned Index : reverse(Best->ReverseOrder))
        Order.push_back(Problem.Operations[Index]);
      setOperations(*B, Order);
    }
    if (Rebase && Best->CarriedCopies)
      rebaseCarriedReaders(*B, Live.getLiveOut(*B), Banks, UnspillableUnits,
                           Rebase);
  }
  if (Policy)
    scheduleAdjacent(F, Banks, Unspillable, Policy, Rebase);
}
