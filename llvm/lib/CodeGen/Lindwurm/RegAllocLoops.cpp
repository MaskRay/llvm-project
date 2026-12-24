//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: the choices at a loop entry and at a join. Which
// values a loop takes in registers, which register each arrives in, and the
// register of a block argument by where its incoming values are and where
// the loop header behind it wants them.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isTemporary(const RegisterTable &Regs, Block &B,
                        const PressureBank &Bank, Value *V) {
  Operation *Op = V->getDefiningOperation();
  return Op && Op->Parent == &B && Bank.domain(Regs, V->Type) &&
         !isRematerializable(V);
}

// The most registers of Bank that B needs at once for the values it defines
// and the arguments it reads; nothing if the block clobbers registers. An
// argument counts from the start of the block to its last read there, or to
// the end if it lives on, a value the block defines while it is live;
// neither with a recipe. Values that live through the block do not count.
std::optional<int> Allocator::headerDemand(Block &B, const PressureBank &Bank) {
  // An argument that stands in for a value and that value are one.
  SortedValueSet Counted;
  for (Value *Argument : blockArguments(B))
    if (Bank.domain(Regs, Argument->Type) && readInBlock(B, Argument) &&
        !isRematerializable(origin(entering(Argument))))
      Counted.insert(entering(Argument));
  SortedValueSet LiveSet;
  auto Read = [&](Value *V) {
    Value *Entering = entering(V);
    if (Counted.contains(Entering))
      LiveSet.insert(Entering);
    else if (isTemporary(Regs, B, Bank, V))
      LiveSet.insert(V);
  };
  for (Value *V : Live->getLiveOut(B))
    Read(V);
  for (BlockEdge *Edge : B.Outs)
    for (Operand *O : Edge->Operands)
      Read(O->get());
  unsigned Peak = LiveSet.size();
  for (Operation *Op : reverse(B.Operations)) {
    if (Op->hasTrait(Trait::Clobbers))
      return std::nullopt;
    Peak = std::max(Peak, LiveSet.size());
    for (Value *Result : Op->Results)
      LiveSet.erase(Result);
    for (Operand *O : Op->Operands)
      Read(O->get());
  }
  return int(std::max(Peak, LiveSet.size()));
}

// The registers each value the loop uses wants on most rounds: those of its
// uses in fixed registers, and for an argument those that its back edges
// carry the next value in. A register the loop clobbers serves a use on the
// first round only, so it is no claim against a resident value; it counts
// with ClobberedToo, for an argument that chooses among registers it has no
// preference of its own for.
MapVector<Value *, RegUnits>
Allocator::loopEntryClaims(Block &B, ArrayRef<Value *> Entries,
                           const FlowCursor &NextUses,
                           ArrayRef<Block *> Allocated, bool ClobberedToo) {
  MapVector<Value *, RegUnits> Claims;
  double Threshold = 0.5 * weight(B);
  RegUnits Clobbered;
  if (!ClobberedToo)
    Clobbered = loopClobbers(*getLoop(B));
  for (Value *V : Entries) {
    if (nextUseDistance(NextUses, V) >= FlowInfo::LoopExitPenalty)
      continue;
    SmallVector<FlowHint, 4> Hints;
    // With ClobberedToo only what the definition of the next value wants: a
    // use of the entering value itself in a clobbered register is served
    // from wherever the value survives the clobber.
    if (!ClobberedToo)
      append_range(Hints, NextUses.lookahead(*V).Hints);
    if (V->Owner == &B)
      append_range(Hints, carriedPreferences(B, V, Allocated).second);
    RegUnits Units;
    for (const FlowHint &Hint : Hints)
      if (Hint.Weight >= Threshold && !clobbered(Clobbered, Hint.Reg))
        Units |= units(Hint.Reg);
    if (Units.any())
      Claims[V] = Units;
  }
  return Claims;
}

// The registers V arrives in on the allocated edges into B; for an argument,
// those of the values the edges pass it.
RegUnits Allocator::incomingUnits(Block &B, Value *V,
                                  ArrayRef<Block *> Allocated) {
  RegUnits Units;
  for (BlockEdge *Edge : B.Ins) {
    if (!is_contained(Allocated, Edge->Source))
      continue;
    Value *Incoming = V->Owner == &B ? Edge->Operands[V->Number]->get() : V;
    if (unsigned Reg = exitState(*Edge->Source)->getRegister(Incoming))
      Units |= units(Reg);
  }
  return Units;
}

// The register V arrives in on the most frequent allocated edges.
unsigned Allocator::incomingHome(Block &B, Value *V,
                                 ArrayRef<Block *> Allocated) {
  SmallMapVector<unsigned, double, 4> Weights;
  for (BlockEdge *Edge : B.Ins) {
    if (!is_contained(Allocated, Edge->Source))
      continue;
    if (unsigned Reg = exitState(*Edge->Source)->getRegister(V))
      Weights[Reg] += edgeWeight(*Edge);
  }
  unsigned Home = 0;
  double Best = 0;
  for (auto &[Reg, Weight] : Weights)
    if (!Home || Weight > Best) {
      Home = Reg;
      Best = Weight;
    }
  return Home;
}

// For each value, the share of the outgoing edges of B, by frequency, from
// which a path reads it before coming back to B. A successor counts by how
// often its round reads the value: the frequencies of the reading blocks
// relative to its own, and at most one.
const DenseMap<Value *, double> &Allocator::dispatchReads(Block &B) {
  auto Cached = DispatchReads.find(&B);
  if (Cached != DispatchReads.end())
    return Cached->second;
  CompensatedSum TotalSum;
  for (BlockEdge *Edge : B.Outs)
    TotalSum.add(edgeWeight(*Edge));
  double Total = TotalSum.get();
  // The values each block reads, once each, by block number.
  std::vector<std::optional<std::vector<Value *>>> ReadBy(
      F.getNumBlockNumbers());
  IdSet Known;
  auto GetReads = [&](Block &Reader) -> ArrayRef<Value *> {
    auto &Values = ReadBy[Reader.Number];
    if (Values)
      return *Values;
    Values.emplace();
    Known.clear();
    auto Add = [&](ArrayRef<Operand *> Operands) {
      for (Operand *O : Operands)
        if (Value *V = origin(O->get()); V && Known.insert(V))
          Values->push_back(V);
    };
    for (Operation *Op : Reader.Operations)
      Add(Op->Operands);
    for (BlockEdge *Out : Reader.Outs)
      Add(Out->Operands);
    return *Values;
  };
  DenseMap<Value *, double> Shares;
  // What the rounds behind one successor read, and the values with a sum.
  IdMap<double> Read(F.getNumValueIds());
  std::vector<Value *> Summed;
  IdSet Seen;
  std::vector<Block *> Pending;
  for (BlockEdge *Edge : B.Outs) {
    double Entry = weight(*Edge->Dest);
    Seen.clear();
    Seen.insert(&B);
    Pending.push_back(Edge->Dest);
    while (!Pending.empty()) {
      Block *Current = Pending.back();
      Pending.pop_back();
      if (!Seen.insert(Current))
        continue;
      for (BlockEdge *Out : Current->Outs)
        Pending.push_back(Out->Dest);
      double Reads = 1.0;
      if (Entry > 0)
        Reads = std::min(weight(*Current) / Entry, 1.0);
      for (Value *V : GetReads(*Current)) {
        double &Sum = Read[V];
        if (Sum == 0)
          Summed.push_back(V);
        Sum = std::min(Sum + Reads, 1.0);
      }
    }
    double Share = Total ? edgeWeight(*Edge) / Total : 0.0;
    for (Value *V : Summed)
      if (double Reads = std::exchange(Read[V], 0.0))
        Shares[V] += Share * Reads;
    Summed.clear();
  }
  return DispatchReads[&B] = std::move(Shares);
}

// Whether the loop entry B, a dispatch to many successors, does better
// without V in a register: it costs nothing to leave there, having a stack
// copy or a recipe, B does not read it, and fewer than a quarter of the
// successors do before the dispatch runs again.
bool Allocator::rarelyReadAfterDispatch(Block &B, AllocState &State, Value *V) {
  if (B.Outs.size() < DispatchSuccessors)
    return false;
  bool Recipe = isRematerializable(V);
  if (!State.InMemory.contains(V) && !Recipe)
    return false;
  for (Operation *Op : B.Operations)
    for (Operand *O : Op->Operands)
      if (origin(O->get()) == V)
        return false;
  // Made again where it is read, a recipe costs one instruction in the
  // rounds that read it; held here, it costs the register every round.
  if (Recipe)
    return true;
  return 4 * dispatchReads(B).lookup(V) < 1.0;
}

// Place one value that lives through in the order of the loop entry. It
// keeps the register it arrives in when that one is free, survives the
// clobbers of the loop and no other loop value claims it; otherwise it
// chooses like an argument among the unclaimed registers, leaving those that
// other resident values arrive in alone.
void Allocator::placeLoopLiveIn(Block &B, AllocState &State, Value *V,
                                ArrayRef<Block *> Allocated,
                                const FlowCursor &NextUses,
                                LoopEntryBudget &Budgets,
                                const RegUnits &ReservedUnits,
                                const RegUnits &ClaimedUnits,
                                const RegUnits &ReservedHomes) {
  if (rarelyReadAfterDispatch(B, State, V))
    return;
  // Spare registers can carry a value through a loop, but filling them for
  // a value only needed behind it makes work on the entry and back edges.
  int64_t Distance = nextUseDistance(NextUses, V);
  if (Distance >= FlowInfo::LoopExitPenalty &&
      none_of(Allocated,
              [&](Block *P) { return exitState(*P)->Register.contains(V); }))
    return;
  Loop *L = getLoop(B);
  RegUnits Assigned = assignedUnits(State) | UnallocatableUnits;
  if (isRematerializable(V) && ReadsBefore.isReadIn(*V, *L) &&
      !Loops->contains(*L, *V->getBlock())) {
    // Fixed, tied and edge uses need a copy anyway: recreating a cheap
    // constant there costs no more, without a register through the loop.
    auto Remat = LoopRematerialization.find(V);
    if (Remat == LoopRematerialization.end() || !Remat->second.contains(L))
      return;
  }
  // A dormant value that arrives in a register keeps one if any is free,
  // whatever the peak demand of the loop: where pressure does arise,
  // eviction prefers dormant values and places their store where it is
  // cheapest.
  SmallVector<unsigned, 2> Banks;
  for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank)
    if (Target.PressureBanks[Bank].domain(Regs, V->Type))
      Banks.push_back(Bank);
  const Constraint &Type = V->Type;
  unsigned Class =
      Type.Kind == Constraint::RegClass ? Type.Class : Target.getCopyClass(*V);
  SmallVector<unsigned, 16> Candidates;
  if (Class == NoClass) {
    assert(Type.Kind == Constraint::FixedReg);
    if (available(Assigned, Type.Reg))
      Candidates.push_back(Type.Reg);
  } else {
    for (MCPhysReg Reg : Regs.getMembers(Class))
      if (available(Assigned, Reg))
        Candidates.push_back(Reg);
  }
  FlowSummary Ahead = NextUses.lookahead(*V);
  SmallDenseMap<unsigned, double, 4> Votes;
  for (const FlowHint &Hint : Ahead.Hints)
    Votes[Hint.Reg] = Hint.Weight;
  SmallMapVector<unsigned, double, 4> Incoming;
  for (BlockEdge *Edge : B.Ins) {
    if (!is_contained(Allocated, Edge->Source))
      continue;
    if (unsigned Reg = exitState(*Edge->Source)->getRegister(V))
      Incoming[Reg] += edgeWeight(*Edge);
  }
  RegUnits AvoidUnits = loopEntryClobbers(B, Ahead.MayClobber);
  unsigned Home = 0;
  double HomeWeight = 0;
  for (auto &[Reg, Weight] : Incoming)
    if (!Home || Weight > HomeWeight) {
      Home = Reg;
      HomeWeight = Weight;
    }
  unsigned Reg = 0;
  if (Home && is_contained(Candidates, Home) && !clobbered(AvoidUnits, Home) &&
      !clobbered(ClaimedUnits, Home)) {
    Reg = Home;
  } else {
    SmallVector<unsigned, 16> Unclaimed;
    for (unsigned Candidate : Candidates)
      if (!clobbered(ClaimedUnits | ReservedHomes, Candidate))
        Unclaimed.push_back(Candidate);
    if (Unclaimed.empty() && !ReservedHomes.any())
      Unclaimed = Candidates;
    if (!Unclaimed.empty())
      Reg = loopEntryRegister(Unclaimed, AvoidUnits, Votes, Incoming,
                              ReservedUnits);
    // The loop clobbers the register before the next read on every round
    // that runs the clobber, where the slot serves the reads as they are.
    if (Reg && clobbered(AvoidUnits, Reg) &&
        slotServesLoop(State, V, V, L, Reg))
      Reg = 0;
  }
  // A simple inner loop can restore a hot invariant once at its entry by
  // turning out a value that is only needed behind it.
  if (!Reg && Class != NoClass && Distance < FlowInfo::LoopExitPenalty &&
      all_of(
          L->Members,
          [&](Loop::Member M) {
            auto *Member = dyn_cast<Block *>(M);
            if (!Member)
              return false;
            return Member == &B ||
                   (Member->Operations.size() == 1 &&
                    Member->getTerminator()->Name->Shape == ControlFlow::Jump);
          })) {
    if (auto Displaced = displacedLiveIn(
            State, NextUses, Class, Assigned,
            AvoidUnits | ReservedUnits | ClaimedUnits, Distance)) {
      auto [Victim, Freed] = *Displaced;
      if (nextUseDistance(NextUses, Victim) >= FlowInfo::LoopExitPenalty) {
        State.Register.erase(Victim);
        yieldRegister(State, Victim);
        Reg = Freed;
      }
    }
  }
  if (!Reg) {
    if (!State.InMemory.contains(V))
      yieldRegister(State, V);
    return;
  }
  State.Register[V] = Reg;
  Budgets.consume(Banks);
}

// Whether every read of V in L has a memory form, with no edge of the loop
// passing it on, and the slot is filled at the entry of L or filling it is
// cheaper than the reloads behind the clobbers of Reg in the loop: in memory V
// costs the loop nothing. A read in a nested loop does not count as folded. V
// is what lives in or an argument of the header that stands in for Source.
bool Allocator::slotServesLoop(AllocState &State, Value *V, Value *Source,
                               Loop *L, unsigned Reg) {
  if (!State.InMemory.contains(Source)) {
    double Reloads = 0.0;
    for (auto &[B, Units] : BlockClobbers)
      if (B && clobbered(Units, Reg) && Loops->contains(*L, *B))
        Reloads = std::max(Reloads, weight(*B));
    if (Reloads <= weight(*Source->getBlock()))
      return false;
  }
  for (Operand &Use : V->uses()) {
    if (BlockEdge *Edge = Use.getEdge()) {
      if (Loops->contains(*L, *Edge->Source) &&
          Edge->Dest->Arguments[Use.Number] != V)
        return false;
      continue;
    }
    Operation *Reader = Use.getOperation();
    Block *B = Reader->Parent;
    if (Loops->contains(*L, *B) &&
        (getLoop(*B) != L || !Target.foldsReload(*Reader, Use.Number)))
      return false;
  }
  return true;
}

// Survival comes first, then the uses in the body, then where the value
// arrives.
unsigned Allocator::loopEntryRegister(
    ArrayRef<unsigned> Candidates, const RegUnits &AvoidUnits,
    const SmallDenseMap<unsigned, double, 4> &Uses,
    const SmallMapVector<unsigned, double, 4> &Incoming,
    const RegUnits &ReservedUnits) {
  if (Candidates.empty())
    return 0;
  SmallVector<unsigned, 16> Pool;
  for (unsigned Reg : Candidates)
    if (!clobbered(AvoidUnits, Reg))
      Pool.push_back(Reg);
  if (Pool.empty())
    Pool.assign(Candidates.begin(), Candidates.end());
  SmallVector<unsigned, 16> Preferred;
  for (unsigned Reg : Pool)
    if (Uses.lookup(Reg) > 0)
      Preferred.push_back(Reg);
  if (!Preferred.empty()) {
    double BestWeight = 0;
    for (unsigned Reg : Preferred)
      BestWeight = std::max(BestWeight, Uses.lookup(Reg));
    Pool.clear();
    for (unsigned Reg : Preferred)
      if (Uses.lookup(Reg) == BestWeight)
        Pool.push_back(Reg);
  } else {
    // Without a preference of its own, the value leaves the registers that
    // other loop values want every round, even the one it arrives in.
    SmallVector<unsigned, 16> Unwanted;
    for (unsigned Reg : Pool)
      if (!clobbered(ReservedUnits, Reg))
        Unwanted.push_back(Reg);
    if (!Unwanted.empty())
      Pool = Unwanted;
  }
  auto Key = [&](unsigned Reg) {
    auto It = Incoming.find(Reg);
    return std::make_pair(It == Incoming.end() ? 0.0 : It->second,
                          !clobbered(ReservedUnits, Reg));
  };
  unsigned Best = Pool.front();
  for (unsigned Reg : Pool)
    if (Key(Reg) > Key(Best))
      Best = Reg;
  return Best;
}

// A value that lives in and is worth turning out for something needed
// Distance from here: the value used furthest away yields, and only when it
// is used further away than the one that asks for its register. Among
// values not needed before the loop is left, one in a register the asker
// arrives in yields first.
std::optional<std::pair<Value *, unsigned>>
Allocator::displacedLiveIn(AllocState &State, const FlowCursor &NextUses,
                           unsigned Class, const RegUnits &AssignedUnits,
                           const RegUnits &AvoidUnits, int64_t Distance,
                           const RegUnits &PreferredUnits) {
  SmallDenseMap<unsigned, Value *, 16> Occupants;
  for (auto &[V, Reg] : State.Register)
    Occupants[Reg] = V;
  std::optional<std::pair<Value *, unsigned>> Victim;
  std::tuple<bool, int64_t, unsigned> Best;
  for (MCPhysReg Reg : Regs.getMembers(Class)) {
    if (clobbered(AvoidUnits, Reg))
      continue;
    Value *V = Occupants.lookup(Reg);
    if (!V || V->getBlock() == &NextUses.getBlock())
      continue;
    // An aliasing register still holds something else.
    if (!available(AssignedUnits & ~units(Reg), Reg))
      continue;
    int64_t ValueDistance = nextUseDistance(NextUses, V);
    if (ValueDistance <= Distance)
      continue;
    std::tuple<bool, int64_t, unsigned> Key(
        ValueDistance >= FlowInfo::LoopExitPenalty &&
            clobbered(PreferredUnits, Reg),
        ValueDistance, ValueOrder.lookup(V));
    if (!Victim || Key > Best) {
      Best = Key;
      Victim = {V, Reg};
    }
  }
  return Victim;
}

// How often V, passed to Argument on an edge of Weight, has to be stored
// into the slot of the argument were the argument kept in memory. Passing
// the argument itself stores nothing, nor does a value that arrives in the
// slot it shares. A join of the loop that is not allocated yet stores only
// on those of its edges that bring something new.
double Allocator::memoryWrites(Block &B, Value *Argument, Value *V,
                               double Weight, unsigned Depth) {
  if (V == Argument)
    return 0.0;
  auto CarriedIt = Carried.find(Argument);
  if (CarriedIt != Carried.end() && V == CarriedIt->second.V)
    return 0.0;
  auto *Owner = dyn_cast<Block>(V->Owner);
  if (Owner && Owner != &B && !AllocatedBlocks.contains(Owner) && Depth > 0) {
    double Writes = 0.0;
    for (BlockEdge *Edge : Owner->Ins)
      Writes += memoryWrites(B, Argument, Edge->Operands[V->Number]->get(),
                             edgeWeight(*Edge), Depth - 1);
    return std::min(Weight, Writes);
  }
  return Weight;
}

// The stores into the slot of a loop header argument and the reloads at its
// next uses, in weighted instructions, were it kept in memory.
double Allocator::argumentMemoryCost(Block &B, Value *Argument,
                                     const FlowCursor &NextUses,
                                     ArrayRef<Block *> Allocated) {
  double Writes = 0.0;
  for (BlockEdge *Edge : B.Ins) {
    Value *Passed = Edge->Operands[Argument->Number]->get();
    if (isArbitrary(Passed))
      continue;
    if (is_contained(Allocated, Edge->Source)) {
      AllocState &Exit = *exitState(*Edge->Source);
      if (Exit.InMemory.contains(Passed) && !Exit.Register.contains(Passed) &&
          leaderOf(Passed) == leaderOf(Argument))
        continue;
    }
    Writes += memoryWrites(B, Argument, Passed, edgeWeight(*Edge), 4);
  }
  return 2.0 * (Writes + NextUses.lookahead(*Argument).UseWeight);
}

// What turning a dormant value out of its register at a loop entry costs:
// its store, unless it has a stack copy, and its restores behind the loop,
// or the recreation of a constant.
double Allocator::dormantEvictionCost(Block &B, AllocState &State,
                                      const FlowCursor &NextUses, Value *V) {
  FlowSummary Ahead = NextUses.lookahead(*V);
  if (isRematerializable(V))
    return Ahead.UseWeight;
  double Store = State.InMemory.contains(V)
                     ? 0.0
                     : std::min(weight(*V->getBlock()), weight(B));
  return 2.0 * (Store + Ahead.UseWeight);
}

// Give a loop header argument the register of a dormant value that lives in
// where that costs less than keeping the argument in memory. The budget of
// the loop entry leaves no room for another value that is only needed behind
// the loop, but such a value holds a register already: exchanging the two
// does not add to the pressure of the loop. Returns the register, or 0.
unsigned Allocator::exchangeDormantLiveIn(Block &B, AllocState &State,
                                          const FlowCursor &NextUses,
                                          Value *Argument, unsigned Class,
                                          const RegUnits &AssignedUnits,
                                          ArrayRef<Block *> Allocated) {
  double Cost = argumentMemoryCost(B, Argument, NextUses, Allocated);
  // Living through all of the loop, the argument would lose any register
  // the loop overwrites.
  const RegUnits &AvoidUnits = loopClobbers(*getLoop(B));
  SmallDenseMap<unsigned, Value *, 16> Occupants;
  for (auto &[V, Reg] : State.Register)
    Occupants[Reg] = V;
  std::pair<double, unsigned> Best;
  Value *Victim = nullptr;
  unsigned VictimReg = 0;
  for (MCPhysReg Reg : Regs.getMembers(Class)) {
    if (clobbered(AvoidUnits, Reg))
      continue;
    Value *V = Occupants.lookup(Reg);
    if (!V || V->Owner == &B || V->getBlock() == &B ||
        nextUseDistance(NextUses, V) < FlowInfo::LoopExitPenalty)
      continue;
    // An aliasing register still holds something else.
    if (!available(AssignedUnits & ~units(Reg), Reg))
      continue;
    std::pair<double, unsigned> Key(dormantEvictionCost(B, State, NextUses, V),
                                    ValueOrder.lookup(V));
    if (Key.first < Cost && (!Victim || Key < Best)) {
      Best = Key;
      Victim = V;
      VictimReg = Reg;
    }
  }
  if (!Victim)
    return 0;
  State.Register.erase(Victim);
  yieldRegister(State, Victim);
  return VictimReg;
}

// The values of a loop entry are placed one by one, and a value whose register
// is taken takes that of another, which may be free again by the time the
// taker is turned out. Now that all have a place, let values exchange their
// registers, or move to a free one, as long as that saves copies on the
// allocated edges and in front of the uses in fixed registers. No value moves
// to a register that the loop overwrites.
void Allocator::exchangeLoopEntryRegisters(Block &B, AllocState &State,
                                           const FlowCursor &NextUses,
                                           ArrayRef<Block *> Allocated) {
  struct Resident {
    Value *V;
    unsigned Reg;
    unsigned Class;
    RegUnits AvoidUnits;
    SmallMapVector<unsigned, double, 4> Saved;

    double saved(unsigned R) const { return Saved.lookup(R); }
  };
  SmallVector<Resident, 16> Residents;
  SmallDenseMap<unsigned, unsigned, 16> Occupants;
  bool Displaced = false;
  for (auto &[V, Reg] : State.Register) {
    if (V->Type.Kind != Constraint::RegClass)
      continue;
    Resident R{V, Reg, unsigned(V->Type.Class), {}, {}};
    for (BlockEdge *Edge : B.Ins) {
      if (!is_contained(Allocated, Edge->Source))
        continue;
      Value *Incoming = V->Owner == &B ? Edge->Operands[V->Number]->get() : V;
      if (unsigned From = exitState(*Edge->Source)->getRegister(Incoming))
        R.Saved[From] += edgeWeight(*Edge);
    }
    Displaced |= !R.Saved.empty() && !R.Saved.contains(Reg);
    Occupants[Reg] = Residents.size();
    Residents.push_back(std::move(R));
  }
  if (!Displaced)
    return;
  for (Resident &R : Residents) {
    FlowSummary Ahead = NextUses.lookahead(*R.V);
    SmallVector<FlowHint, 8> Hints(Ahead.Hints.begin(), Ahead.Hints.end());
    if (R.V->Owner == &B) {
      auto [Units, Carried] = carriedPreferences(B, R.V, Allocated);
      append_range(Hints, Carried);
      R.AvoidUnits = loopEntryClobbers(B, Ahead.AffinityClobbers | Units);
    } else {
      R.AvoidUnits = loopEntryClobbers(B, Ahead.MayClobber);
    }
    // A use in a register that the loop overwrites is served on the first
    // round only.
    for (const FlowHint &Hint : Hints)
      if (!clobbered(R.AvoidUnits, Hint.Reg))
        R.Saved[Hint.Reg] += Hint.Weight;
  }
  // Whether R may be in Reg, as far as the loop overwrites it.
  auto Survives = [this](const Resident &R, unsigned Reg) {
    return !clobbered(R.AvoidUnits, Reg) || clobbered(R.AvoidUnits, R.Reg);
  };
  double Least = 1e-6 * weight(B);
  // Each exchange saves something, so this ends; the bound is for rounding.
  for (unsigned Round = 0; Round != Residents.size(); ++Round) {
    Resident *BestMover = nullptr, *BestOther = nullptr;
    unsigned BestReg = 0;
    double Best = Least;
    RegUnits Assigned = assignedUnits(State) | UnallocatableUnits;
    for (Resident &R : Residents)
      for (auto &[Reg, Weight] : R.Saved) {
        if (Reg == R.Reg || !Regs.contains(R.Class, Reg) || !Survives(R, Reg))
          continue;
        double Gain = Weight - R.saved(R.Reg);
        Resident *Other = nullptr;
        if (auto It = Occupants.find(Reg); It != Occupants.end()) {
          Other = &Residents[It->second];
          if (!Regs.contains(Other->Class, R.Reg) || !Survives(*Other, R.Reg))
            continue;
          Gain += Other->saved(R.Reg) - Other->saved(Reg);
        } else if (!available(Assigned & ~units(R.Reg), Reg)) {
          continue;
        }
        if (Gain > Best) {
          Best = Gain;
          BestMover = &R;
          BestOther = Other;
          BestReg = Reg;
        }
      }
    if (!BestMover)
      break;
    Occupants.erase(BestMover->Reg);
    if (BestOther) {
      BestOther->Reg = BestMover->Reg;
      State.Register[BestOther->V] = BestOther->Reg;
      Occupants[BestOther->Reg] = BestOther - Residents.data();
    }
    BestMover->Reg = BestReg;
    State.Register[BestMover->V] = BestReg;
    Occupants[BestReg] = BestMover - Residents.data();
  }
}

// Turn V out of its register, with its slot filled from the definition:
// that dominates every edge and runs once, where an edge into a loop header
// runs every round. Nothing is emitted here. A rematerializable value needs
// no slot.
void Allocator::yieldRegister(AllocState &State, Value *V) {
  if (isRematerializable(V))
    return;
  if (waitsForReturn(V))
    noteCallerValueSpill(*CurrentBlock, V);
  State.InMemory.insert(V);
  Displaced.insert(V);
  stackObject(V);
}

// What the values that the edges not allocated yet will carry into Argument
// have to survive, and where they are wanted. Those are the back edges of a
// loop, typically, and the value one carries is best in the register of the
// argument. The register the carried value is defined in counts too, as
// often as the edge runs.
std::pair<RegUnits, SmallVector<FlowHint, 4>>
Allocator::carriedPreferences(Block &B, Value *Argument,
                              ArrayRef<Block *> Allocated) {
  RegUnits Units;
  SmallVector<FlowHint, 4> Hints;
  for (BlockEdge *Edge : B.Ins) {
    if (is_contained(Allocated, Edge->Source))
      continue;
    Value *V = Edge->Operands[Argument->Number]->get();
    double Weight = edgeWeight(*Edge);
    for (auto &[Reg, Share] : definedRegisters(V))
      Hints.push_back({Reg, 0, Weight * Share});
    Operation *Definition = V->getDefiningOperation();
    if (!Definition || !Flow->hasBlock(*Definition->Parent))
      continue;
    FlowCursor Cursor = cursor(*Definition->Parent);
    Cursor.move(*Definition);
    FlowSummary CarriedAhead = Cursor.lookahead(*V);
    Units |= CarriedAhead.MayClobber;
    // A tied result is defined in the register of the operand it overwrites,
    // so where that operand dies, the register has to survive its life too.
    // Across a clobber the operand is copied anyway.
    ArrayRef<Operation *> Operations = Definition->Parent->Operations;
    unsigned Index = indexOf(*Definition);
    for (Value *Result = V; Result->Type.TiedTo >= 0;) {
      Operation &Op = *Operations[Index];
      Value *Source = Op.Operands[Result->Type.TiedTo]->get();
      Operation *SourceDefinition = Source->getDefiningOperation();
      int64_t At = Flow->getPosition(Op);
      if (!SourceDefinition || SourceDefinition->Parent != Op.Parent ||
          At < 0 || any_of(Source->uses(), [&](Operand &Use) {
            Operation *Reader = Use.getOperation();
            if (!Reader || Reader->Parent != Op.Parent)
              return true;
            int64_t ReadAt = Flow->getPosition(*Reader);
            return ReadAt < 0 || ReadAt > At;
          }))
        break;
      while (Operations[--Index] != SourceDefinition &&
             !Operations[Index]->hasTrait(Trait::Clobbers))
        ;
      if (Operations[Index] != SourceDefinition)
        break;
      FlowCursor SourceCursor = cursor(*Op.Parent);
      SourceCursor.move(*SourceDefinition);
      Units |= SourceCursor.lookahead(*Source).MayClobber;
      Result = Source;
    }
    // A register the carried value cannot keep until the back edge is no
    // preference for the argument: the copy happens either way.
    for (const FlowHint &Hint : CarriedAhead.Hints)
      if (!clobbered(CarriedAhead.MayClobber, Hint.Reg))
        Hints.push_back(Hint);
  }
  return {Units, Hints};
}

// How often Edge runs, by block frequency and branch probability.
double Allocator::edgeWeight(BlockEdge &Edge) {
  Block &Source = *Edge.Source;
  unsigned Slot = find(Source.Outs, &Edge) - Source.Outs.begin();
  return weight(Source) * CurrentProbabilities->get(Source)[Slot];
}

// The fixed registers V is defined in, each with the share of V it defines:
// one for the result of a call; for a block argument, the fixed results its
// edges pass it. Definitions that are allocated already are preferences of
// the entry, not evidence about the unknown back edge.
SmallVector<std::pair<unsigned, double>, 2>
Allocator::definedRegisters(Value *V) {
  SmallVector<std::pair<unsigned, double>, 2> Found;
  if (AllocatedBlocks.contains(V->getBlock()))
    return Found;
  if (V->Type.Kind == Constraint::FixedReg) {
    Found.push_back({V->Type.Reg, 1.0});
    return Found;
  }
  // An argument that went to memory is gone from its block.
  auto *Owner = dyn_cast<Block>(V->Owner);
  if (!Owner || V->Number >= Owner->Arguments.size() ||
      Owner->Arguments[V->Number] != V)
    return Found;
  unsigned NumEdges = count_if(Owner->Ins, [&](BlockEdge *Edge) {
    return !AllocatedBlocks.contains(Edge->Source);
  });
  for (BlockEdge *Edge : Owner->Ins) {
    if (AllocatedBlocks.contains(Edge->Source))
      continue;
    const Constraint &Incoming = Edge->Operands[V->Number]->get()->Type;
    if (Incoming.Kind == Constraint::FixedReg)
      Found.push_back({Incoming.Reg, 1.0 / NumEdges});
  }
  return Found;
}

// Whether the join of Argument will give Reg to another of its arguments.
// Moving several join arguments independently to their header homes can turn
// their incoming placement into a permutation, so a register that another
// argument is expected in is not claimed for the hint of a back edge. The
// claims are kept until another block is allocated.
bool Allocator::joinRegisterConflicts(Value *Argument, unsigned Reg) {
  Block &B = *cast<Block>(Argument->Owner);
  unsigned Stamp = ExitStates.size();
  auto &Cached = JoinClaims[&B];
  if (Cached.first != Stamp + 1) {
    Cached.first = Stamp + 1;
    Cached.second = joinClaims(B);
  }
  for (auto &[Other, Units] : Cached.second)
    if (Other != Argument && clobbered(Units, Reg))
      return true;
  return false;
}

// Per argument of B, the units of the registers the join is expected to
// hold it in. An argument that feeds allocated loop headers claims their
// registers, wherever it arrives; any other claims the registers it arrives
// in on the allocated edges with the greatest frequency together.
DenseMap<Value *, RegUnits> Allocator::joinClaims(Block &B) {
  MapVector<Value *, SmallMapVector<unsigned, double, 4>> Arriving;
  for (BlockEdge *Edge : B.Ins) {
    AllocState *Boundary = exitState(*Edge->Source);
    if (!Boundary)
      continue;
    double Weight = edgeWeight(*Edge);
    for (unsigned I = 0, E = B.Arguments.size(); I != E; ++I)
      if (unsigned Home = Boundary->getRegister(Edge->Operands[I]->get()))
        Arriving[B.Arguments[I]][Home] += Weight;
  }
  DenseMap<Value *, RegUnits> Claims;
  for (auto &[Argument, ByRegister] : Arriving) {
    RegUnits Units;
    for (auto &[Home, Weight] : headerRegisters(Argument))
      Units |= units(Home);
    if (!Units.any()) {
      double Most = 0;
      for (auto &[Home, Weight] : ByRegister)
        Most = std::max(Most, Weight);
      for (auto &[Home, Weight] : ByRegister)
        if (Weight == Most)
          Units |= units(Home);
    }
    Claims[Argument] = Units;
  }
  return Claims;
}

// Whether Edge enters a loop header from inside its loop.
bool Allocator::isBackEdge(BlockEdge &Edge) {
  Loop *L = getLoop(*Edge.Dest);
  return L->Depth > 0 && L->getHeader() == Edge.Dest &&
         Loops->contains(*L, *Edge.Source);
}

// The registers of the allocated loop headers that Argument feeds on back
// edges, each with the frequency of its edge.
SmallVector<std::pair<unsigned, double>, 2>
Allocator::headerRegisters(Value *Argument) {
  SmallVector<std::pair<unsigned, double>, 2> Found;
  for (Operand &Use : Argument->uses()) {
    BlockEdge *Edge = Use.getEdge();
    if (!Edge)
      continue;
    AllocState *Boundary = entryState(*Edge->Dest);
    if (!Boundary || !isBackEdge(*Edge))
      continue;
    if (unsigned Reg = Boundary->getRegister(Edge->Dest->Arguments[Use.Number]))
      Found.push_back({Reg, edgeWeight(*Edge)});
  }
  return Found;
}

// The known registers that the value of a join feeds on back edges: the
// header has chosen a location, and the join should keep the value there.
// With Onward, also those of the arguments it is passed to in blocks not
// allocated yet.
SmallVector<FlowHint, 2> Allocator::allocatedHeaderPreferences(Value *Argument,
                                                               bool Onward) {
  unsigned Stamp = EntryStates.size() + 1;
  auto *Cached = Onward ? &OnwardPreferences[Argument] : nullptr;
  if (Cached && Cached->first == Stamp)
    return Cached->second;
  SmallVector<FlowHint, 2> Hints;
  Block &B = *cast<Block>(Argument->Owner);
  Loop *L = getLoop(B);
  // The carried value of a header is no preference for the definition in
  // front of the loop; one that the loop passes round unchanged is.
  if (L->Depth && L->getHeader() == &B && any_of(B.Ins, [&](BlockEdge *Edge) {
        return isBackEdge(*Edge) &&
               Edge->Operands[Argument->Number]->get() != Argument;
      }))
    return Hints;
  for (auto &[Reg, Weight] : headerRegisters(Argument))
    if (!joinRegisterConflicts(Argument, Reg))
      Hints.push_back({Reg, 0, Weight});
  if (!Onward)
    return Hints;
  for (Operand &Use : Argument->uses()) {
    BlockEdge *Edge = Use.getEdge();
    if (!Edge || Edge->Dest == &B || entryState(*Edge->Dest))
      continue;
    for (const FlowHint &Hint :
         allocatedHeaderPreferences(Edge->Dest->Arguments[Use.Number]))
      Hints.push_back({Hint.Reg, 0, std::min(edgeWeight(*Edge), Hint.Weight)});
  }
  *Cached = {Stamp, Hints};
  return Hints;
}

// The register a block argument gets, or 0 to put it in memory. An ordinary
// join chooses among the incoming locations, by edge frequency and by the
// known destinations in loop headers. With an unknown back edge the
// preferences of the body decide first.
unsigned Allocator::argumentRegister(Block &B, Value *Argument,
                                     const RegUnits &AssignedUnits,
                                     ArrayRef<Block *> Allocated,
                                     const RegUnits &ReservedUnits) {
  unsigned Class = Argument->Type.Class;
  SmallMapVector<unsigned, double, 4> Incoming;
  for (BlockEdge *Edge : B.Ins) {
    if (!is_contained(Allocated, Edge->Source))
      continue;
    if (unsigned Reg =
            exitState(*Edge->Source)
                ->getRegister(Edge->Operands[Argument->Number]->get()))
      Incoming[Reg] += edgeWeight(*Edge);
  }
  if (any_of(B.Ins, [&](BlockEdge *Edge) {
        return !AllocatedBlocks.contains(Edge->Source);
      })) {
    FlowSummary Ahead = cursor(B).lookahead(*Argument);
    auto [CarriedUnits, CarriedHints] =
        carriedPreferences(B, Argument, Allocated);
    RegUnits AvoidUnits = Ahead.AffinityClobbers | CarriedUnits;
    SmallDenseMap<unsigned, double, 4> Votes;
    for (const FlowHint &Hint : CarriedHints)
      Votes[Hint.Reg] += Hint.Weight;
    for (const FlowHint &Hint : Ahead.Hints)
      Votes[Hint.Reg] += Hint.Weight;
    SmallVector<unsigned, 16> Candidates;
    for (MCPhysReg Reg : Regs.getMembers(Class))
      if (available(AssignedUnits, Reg))
        Candidates.push_back(Reg);
    return loopEntryRegister(Candidates, loopEntryClobbers(B, AvoidUnits),
                             Votes, Incoming, ReservedUnits);
  }
  // An ordinary boundary reconciles where values are; it does not reload a
  // value because a later use would like it in a register.
  if (Incoming.empty()) {
    // Each edge recreates its constant in a register as cheaply as it would
    // for a store into the slot, which then needs a reload.
    if (rematerializedOnEveryEdge(B, Argument))
      return availableFromClass(AssignedUnits, Class);
    return 0;
  }
  // Each register saves the copies on the edges the argument arrives in it on
  // and those in front of what reads or carries it there, where it stays that
  // long. A header location that is lost before the back edge saves no copy.
  FlowSummary Ahead = cursor(B).lookahead(*Argument);
  SmallMapVector<unsigned, double, 4> Saved = Incoming;
  for (const FlowHint &Hint : allocatedHeaderPreferences(Argument))
    if (Incoming.contains(Hint.Reg) && !clobbered(Ahead.MayClobber, Hint.Reg))
      Saved[Hint.Reg] += Hint.Weight;
  for (const FlowHint &Hint : Ahead.Hints)
    if (Hint.Distance < FlowInfo::LoopExitPenalty &&
        !clobbered(Ahead.MayClobber, Hint.Reg) &&
        (Incoming.contains(Hint.Reg) ||
         !joinRegisterConflicts(Argument, Hint.Reg)))
      Saved[Hint.Reg] += Hint.Weight;
  // On a tie a register it arrives in wins, and of those the home that the
  // arms share.
  unsigned Home = JoinPreferences.lookup(Argument);
  auto Key = [&](unsigned Reg) {
    return std::make_tuple(Saved.lookup(Reg), Incoming.contains(Reg),
                           Reg == Home);
  };
  unsigned Best = 0;
  for (MCPhysReg Reg : Regs.getMembers(Class))
    if (Saved.contains(Reg) && available(AssignedUnits, Reg) &&
        (!Best || Key(Reg) > Key(Best)))
      Best = Reg;
  if (Best)
    return Best;
  // Two arguments may share one incoming value, or different predecessors
  // use one register for different values: a copy keeps the value in a
  // register if a compatible one is free.
  return availableFromClass(AssignedUnits, Class);
}

// Whether every defined value that flows into Argument is rematerializable.
bool Allocator::rematerializedOnEveryEdge(Block &B, Value *Argument) {
  bool Found = false;
  for (BlockEdge *Edge : B.Ins) {
    Value *V = Edge->Operands[Argument->Number]->get();
    if (isArbitrary(V))
      continue;
    if (!isRematerializable(origin(V)))
      return false;
    Found = true;
  }
  return Found;
}

// Whether an allocated edge into B has the value it passes to Argument
// outside memory, and so would store it into the slot of the argument if
// that went to memory.
bool Allocator::storedOnSomeEdge(Block &B, Value *Argument,
                                 ArrayRef<Block *> Allocated) {
  for (BlockEdge *Edge : B.Ins) {
    if (!is_contained(Allocated, Edge->Source))
      continue;
    Value *V = Edge->Operands[Argument->Number]->get();
    if (isArbitrary(V))
      continue;
    if (!exitState(*Edge->Source)->InMemory.contains(V))
      return true;
  }
  return false;
}
