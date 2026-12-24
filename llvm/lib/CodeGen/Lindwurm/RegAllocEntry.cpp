//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: where every live value is when a block starts. A
// block all of whose predecessors are allocated inherits the locations of
// one incoming edge and places its arguments; a loop entry ranks arguments
// and the values that live through together by their next use.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

RegUnits Allocator::assignedUnits(const AllocState &State) {
  RegUnits Units;
  for (auto &[V, Reg] : State.Register)
    Units |= units(Reg);
  return Units;
}

Value *Allocator::leaderOf(Value *V) {
  Value *Leader = SpillLeader.lookup(V);
  return Leader ? Leader : V;
}

namespace {
// The values of a loop entry in the order they are placed: by next use, and
// among equally urgent ones those first that can still have a register a
// use of theirs prefers, which depends on what was placed before.
struct LoopEntryOrder {
  Allocator &A;
  const AllocState &State;
  const FlowCursor &NextUses;
  std::vector<std::vector<Value *>> Groups;
  unsigned Group = 0;

  LoopEntryOrder(Allocator &A, const AllocState &State,
                 const FlowCursor &NextUses)
      : A(A), State(State), NextUses(NextUses) {}

  void add(std::vector<Value *> Values) {
    stable_sort(Values, [&](Value *L, Value *R) {
      return A.nextUseDistance(NextUses, L) < A.nextUseDistance(NextUses, R);
    });
    int64_t Last = -1;
    for (Value *V : Values) {
      int64_t Distance = A.nextUseDistance(NextUses, V);
      if (Distance != Last || Groups.empty() || NewGroup)
        Groups.emplace_back();
      NewGroup = false;
      Last = Distance;
      Groups.back().push_back(V);
    }
    NewGroup = true;
  }

  Value *next() {
    while (Group != Groups.size() && Groups[Group].empty())
      ++Group;
    if (Group == Groups.size())
      return nullptr;
    auto &Pending = Groups[Group];
    RegUnits Assigned = A.assignedUnits(State) | A.UnallocatableUnits;
    unsigned Best = 0;
    auto BestKey = A.loopEntryPriority(NextUses, Assigned, Pending[0]);
    for (unsigned I = 1, E = Pending.size(); I != E; ++I) {
      auto Key = A.loopEntryPriority(NextUses, Assigned, Pending[I]);
      if (Key < BestKey) {
        Best = I;
        BestKey = Key;
      }
    }
    Value *V = Pending[Best];
    Pending.erase(Pending.begin() + Best);
    return V;
  }

private:
  bool NewGroup = false;
};
} // namespace

// Where every live value is when B starts. Values that live in inherit the
// bundle of locations of one incoming edge. Block arguments inherit incoming
// registers where they can, without evicting what lives in. At a join and a
// loop header, a register is not kept for a rare use that would need another
// spill or reload. With an unallocated predecessor, arguments and values
// living through are ranked together by next use.
AllocState Allocator::computeEntryState(Block &B, const FlowCursor &NextUses) {
  AllocState State;
  auto PlaceFixed = [&] {
    for (Value *Argument : blockArguments(B)) {
      assert(Argument->Type.Kind == Constraint::FixedReg);
      State.Register[Argument] = Argument->Type.Reg;
    }
  };
  if (B.Props.AbnormalEntry) {
    // Entered with every register clobbered: what lives in is in memory,
    // stored at its definition.
    for (Value *V : Live->getLiveIn(B))
      if (V->Owner != &B && tracked(V))
        yieldRegister(State, V);
    PlaceFixed();
    return State;
  }
  if (B.Ins.empty()) {
    PlaceFixed();
    return State;
  }

  SmallVector<Block *, 4> Allocated;
  for (BlockEdge *Edge : B.Ins)
    if (AllocatedBlocks.contains(Edge->Source))
      Allocated.push_back(Edge->Source);
  assert(!Allocated.empty() && "block allocated before its predecessors");
  std::vector<Value *> LiveIns;
  for (Value *V : Live->getLiveIn(B))
    if (tracked(V))
      LiveIns.push_back(V);
  BlockEdge &ModelEdge = joinModelEdge(B, LiveIns, NextUses);
  AllocState &Model = *exitState(*ModelEdge.Source);
  bool LoopEntry = Allocated.size() < B.Ins.size();
  for (Value *V : LiveIns) {
    assert(Model.Register.contains(V) || Model.InMemory.contains(V) ||
           isRematerializable(V));
    if (Model.InMemory.contains(V))
      State.InMemory.insert(V);
    if (LoopEntry)
      continue;
    // Reserved before any argument is placed, so that an argument takes a
    // register that is free, or takes one deliberately below.
    unsigned Inherited = Model.getRegister(V);
    if (!Inherited)
      continue;
    if (B.Ins.size() > 1 &&
        lostBeforeUse(B, V, Inherited, NextUses.lookahead(*V))) {
      if (!State.InMemory.contains(V))
        yieldRegister(State, V);
    } else if (exchangedOnEntry(B, Allocated, V)) {
      State.InMemory.insert(V);
    } else {
      State.Register[V] = Inherited;
    }
  }

  SmallVector<Value *, 8> Arguments = blockArguments(B);
  RegUnits AssignedUnits = assignedUnits(State) | UnallocatableUnits;
  std::vector<Value *> Entries(Arguments.begin(), Arguments.end());
  if (LoopEntry)
    Entries.insert(Entries.end(), LiveIns.begin(), LiveIns.end());
  LoopEntryBudget Budgets;
  MapVector<Value *, RegUnits> PendingLocations;
  MapVector<Value *, RegUnits> Claims, Wanted;
  MapVector<Value *, unsigned> Homes;
  LoopEntryOrder Order(*this, State, NextUses);
  std::vector<Value *> Sorted;
  unsigned NextSorted = 0;
  if (LoopEntry) {
    Budgets = loopEntryBudgets(B, Entries);
    PendingLocations = loopEntryLocations(B, Entries, NextUses);
    // Values that arrive in a register are placed before the arguments and
    // what is restored from memory: restoring a loop value into the register
    // of an outer one costs a store and a restore of the outer value around
    // the loop as well. A resident value keeps its register where it can.
    std::vector<Value *> Resident, Others;
    for (Value *V : Entries) {
      bool Resides = V->Owner != &B && any_of(Allocated, [&](Block *P) {
                       return exitState(*P)->Register.contains(V);
                     });
      (Resides ? Resident : Others).push_back(V);
    }
    Claims = loopEntryClaims(B, Entries, NextUses, Allocated, false);
    Wanted = loopEntryClaims(B, Entries, NextUses, Allocated, true);
    for (Value *V : Resident)
      Homes[V] = incomingHome(B, V, Allocated);
    Order.add(std::move(Resident));
    Order.add(std::move(Others));
  } else {
    Sorted = Entries;
    stable_sort(Sorted, [&](Value *L, Value *R) {
      return std::make_pair(nextUseDistance(NextUses, L),
                            ValueOrder.lookup(L)) <
             std::make_pair(nextUseDistance(NextUses, R),
                            ValueOrder.lookup(R));
    });
  }
  auto Next = [&]() -> Value * {
    if (LoopEntry)
      return Order.next();
    return NextSorted == Sorted.size() ? nullptr : Sorted[NextSorted++];
  };
  auto Displace = [&](const std::pair<Value *, unsigned> &Displaced) {
    State.Register.erase(Displaced.first);
    yieldRegister(State, Displaced.first);
    AssignedUnits &= ~units(Displaced.second);
  };
  auto KeepSlot = [&](Value *Argument) {
    stackObject(Argument);
    State.InMemory.insert(Argument);
    FilledOnEntry.insert(Argument);
  };
  while (Value *Argument = Next()) {
    PendingLocations.erase(Argument);
    RegUnits ReservedUnits;
    for (auto &[Other, Units] : PendingLocations)
      ReservedUnits |= Units;
    bool Own = Argument->Owner == &B;
    if (LoopEntry && Own)
      for (auto &[Other, Units] : Wanted)
        if (Other != Argument)
          ReservedUnits |= Units;
    if (LoopEntry && !Own) {
      RegUnits ClaimedUnits;
      for (auto &[Other, Units] : Claims)
        if (Other != Argument)
          ClaimedUnits |= Units;
      // A resident value that cannot keep its own register does not take
      // that of another: that would only move the cost.
      RegUnits ReservedHomes;
      for (auto &[Other, Home] : Homes)
        if (Other != Argument && Home)
          ReservedHomes |= units(Home);
      placeLoopLiveIn(B, State, Argument, Allocated, NextUses, Budgets,
                      ReservedUnits, ClaimedUnits, ReservedHomes);
      AssignedUnits = assignedUnits(State) | UnallocatableUnits;
      continue;
    }
    auto CarriedIt = Carried.find(Argument);
    const CarriedValue *CarriedArgument =
        CarriedIt == Carried.end() ? nullptr : &CarriedIt->second;
    bool ClassArgument = Argument->Type.Kind == Constraint::RegClass;
    // The slot it shares holds its bits already: losing the register inside
    // the loop needs no store.
    if (CarriedArgument && Model.InMemory.contains(CarriedArgument->V) &&
        SpillLeader.lookup(Argument) == leaderOf(CarriedArgument->V))
      KeepSlot(Argument);
    if (!CarriedArgument && ClassArgument) {
      Value *Incoming = origin(ModelEdge.Operands[Argument->Number]->get());
      FlowSummary Ahead = NextUses.lookahead(*Argument);
      // Keep the stack copy where no register avoids a later clobber.
      if (Model.InMemory.contains(Incoming) &&
          leaderOf(Argument) == leaderOf(Incoming) &&
          all_of(Regs.getMembers(Argument->Type.Class), [&](MCPhysReg Reg) {
            return clobbered(Ahead.AffinityClobbers, Reg);
          }))
        KeepSlot(Argument);
    }
    // The edges that bring the argument in its slot outweigh those that
    // store it there, and its bits reach that slot downstream anyway.
    if (!CarriedArgument && !LoopEntry && !State.InMemory.contains(Argument) &&
        ClassArgument && joinKeepsSlot(B, Argument))
      KeepSlot(Argument);
    if (Argument->Type.Kind == Constraint::FixedReg) {
      // Pinned by the calling convention.
      unsigned Reg = Argument->Type.Reg;
      assert(available(AssignedUnits, Reg));
      State.Register[Argument] = Reg;
      AssignedUnits |= units(Reg);
      continue;
    }
    assert(ClassArgument);
    unsigned Class = Argument->Type.Class;
    SmallVector<unsigned, 2> Banks;
    for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank)
      if (Target.PressureBanks[Bank].domain(Regs, Argument->Type))
        Banks.push_back(Bank);
    if (LoopEntry &&
        !(Budgets.fits(*this, Banks, NextUses, Argument) &&
          (Budgets.headerFits(Banks) || !Own || readInBlock(B, Argument)))) {
      // The register of a dormant resident leaves the pressure of the loop
      // as it is: trade it where turning that value out costs less.
      unsigned Exchanged = exchangeDormantLiveIn(
          B, State, NextUses, Argument, Class, AssignedUnits, Allocated);
      if (!Exchanged) {
        demoteArgument(B, Argument);
        State.InMemory.insert(Argument);
        continue;
      }
      State.Register[Argument] = Exchanged;
      AssignedUnits = assignedUnits(State) | UnallocatableUnits;
      continue;
    }
    unsigned Reg =
        argumentRegister(B, Argument, AssignedUnits, Allocated, ReservedUnits);
    RegUnits AvoidUnits;
    if (LoopEntry)
      AvoidUnits = loopEntryClobbers(
          B, NextUses.lookahead(*Argument).AffinityClobbers |
                 carriedPreferences(B, Argument, Allocated).first);
    if (LoopEntry && (!Reg || clobbered(AvoidUnits, Reg))) {
      if (auto Displaced =
              displacedLiveIn(State, NextUses, Class, AssignedUnits, AvoidUnits,
                              nextUseDistance(NextUses, Argument),
                              incomingUnits(B, Argument, Allocated))) {
        Displace(*Displaced);
        Reg = argumentRegister(B, Argument, AssignedUnits, Allocated,
                               ReservedUnits);
      }
    } else if (LoopEntry &&
               takesPendingHome(B, Argument, Reg, PendingLocations, Allocated,
                                NextUses, AssignedUnits)) {
      int64_t Distance = nextUseDistance(NextUses, Argument);
      for (auto &[Other, Units] : PendingLocations)
        if (clobbered(Units, Reg))
          Distance = std::max(Distance, nextUseDistance(NextUses, Other));
      if (auto Displaced = displacedLiveIn(
              State, NextUses, Class, AssignedUnits, AvoidUnits | ReservedUnits,
              Distance, incomingUnits(B, Argument, Allocated))) {
        Displace(*Displaced);
        Reg = Displaced->second;
      }
    }
    if (!Reg && !LoopEntry && !CarriedArgument &&
        nextUseDistance(NextUses, Argument) < FlowInfo::LoopExitPenalty &&
        storedOnSomeEdge(B, Argument, Allocated)) {
      // No edge brings the argument in a register, but it is read before the
      // loop is left: in memory, an edge stores it and the read reloads it.
      // A free register costs at most the reload on the edge. Failing one, a
      // value living through that is read later gives up its register.
      Reg = availableFromClass(AssignedUnits | ReservedUnits, Class);
      if (!Reg)
        if (auto Displaced = displacedLiveIn(
                State, NextUses, Class, AssignedUnits, ReservedUnits,
                nextUseDistance(NextUses, Argument),
                incomingUnits(B, Argument, Allocated))) {
          Displace(*Displaced);
          Reg = Displaced->second;
        }
    }
    // An invariant that only fixed or tied operands read, or whose reads fold,
    // gains nothing from a header register that the loop clobbers.
    if (!Reg ||
        (LoopEntry && CarriedArgument && clobbered(AvoidUnits, Reg) &&
         (!readsInPlace(Argument, CarriedArgument->L) ||
          slotServesLoop(Model, Argument, CarriedArgument->V,
                         CarriedArgument->L, Reg))) ||
        (B.Ins.size() > 1 && !CarriedArgument &&
         lostBeforeUse(B, Argument, Reg, NextUses.lookahead(*Argument)))) {
      // Every predecessor stores into the slot on its way here.
      demoteArgument(B, Argument);
      State.InMemory.insert(Argument);
      continue;
    }
    State.Register[Argument] = Reg;
    AssignedUnits |= units(Reg);
    if (LoopEntry) {
      Budgets.consume(Banks);
      if (Own && !readInBlock(B, Argument))
        Budgets.consumeHeader(Banks);
    }
  }
  if (LoopEntry)
    exchangeLoopEntryRegisters(B, State, NextUses, Allocated);
  return State;
}

// Whether a join argument should keep the stack copy that some of its edges
// bring: the edges whose value is not in the slot then store it, and so do
// those of the joins it feeds in the same slot, and that is cheaper than the
// store due where its bits flow into a slot downstream.
bool Allocator::joinKeepsSlot(Block &B, Value *Argument) {
  Value *Leader = leaderOf(Argument);
  if (!SpillGroups.contains(Leader))
    return false;
  double Filled = 0.0, Unfilled = 0.0;
  for (BlockEdge *Edge : B.Ins) {
    if (!AllocatedBlocks.contains(Edge->Source))
      return false;
    Value *Incoming = origin(Edge->Operands[Argument->Number]->get());
    if (isArbitrary(Incoming))
      continue;
    double Weight = edgeWeight(*Edge);
    if (exitState(*Edge->Source)->InMemory.contains(Incoming) &&
        leaderOf(Incoming) == Leader)
      Filled += Weight;
    else
      Unfilled += storeWeight(*Edge, Weight);
  }
  if (Filled == 0.0)
    return false;
  auto [Need, Downstream] = slotNeededAfter(B, Argument, Leader);
  return Unfilled + Downstream < Need;
}

// What a store on Edge costs, by frequency. A block with only its jump goes
// away in layout while it is empty; a store keeps it.
double Allocator::storeWeight(BlockEdge &Edge, double Weight) {
  return Edge.Source->Operations.size() == 1 ? 2 * Weight : Weight;
}

// How often the bits of Argument are stored into its slot on the back edges
// of the loops around B: the edges that pass it, or a join argument it feeds
// in the same slot, to a header argument that went to that slot. Second,
// what the joins it feeds on the way cost if they keep the copy too.
std::pair<double, double> Allocator::slotNeededAfter(Block &B, Value *Argument,
                                                     Value *Leader) {
  MapVector<Value *, std::vector<BlockEdge *>> Demoted;
  for (auto &[Edge, Transfers] : PendingTransfers) {
    Loop *L = getLoop(*Edge->Dest);
    if (!L || L->Depth == 0 || L->getHeader() != Edge->Dest)
      continue;
    if (!Loops->contains(*L, B) || !Loops->contains(*L, *Edge->Source))
      continue;
    for (const Transfer &T : Transfers)
      if (leaderOf(T.Target) == Leader)
        Demoted[T.Source].push_back(Edge);
  }
  if (Demoted.empty())
    return {0.0, 0.0};
  double Need = 0.0;
  // In walk order: the costs downstream are summed in it.
  SetVector<Value *> Chain;
  Chain.insert(Argument);
  DenseMap<Value *, std::vector<Value *>> Feeders;
  std::vector<Value *> Work = {Argument};
  while (!Work.empty()) {
    Value *V = Work.back();
    Work.pop_back();
    auto It = Demoted.find(V);
    if (It != Demoted.end())
      for (BlockEdge *Edge : It->second)
        Need += edgeWeight(*Edge);
    for (Operand &Use : V->uses()) {
      BlockEdge *Edge = Use.getEdge();
      if (!Edge)
        continue;
      Value *TargetValue = Edge->Dest->Arguments[Use.Number];
      if (leaderOf(TargetValue) != Leader)
        continue;
      Feeders[TargetValue].push_back(V);
      if (Chain.insert(TargetValue))
        Work.push_back(TargetValue);
    }
  }
  if (Need == 0.0)
    return {0.0, 0.0};
  // Only the joins whose bits reach a priced edge have to keep the copy.
  SortedValueSet Reaching;
  for (Value *V : Chain)
    if (Demoted.contains(V) && Reaching.insert(V))
      Work.push_back(V);
  while (!Work.empty()) {
    Value *V = Work.back();
    Work.pop_back();
    auto It = Feeders.find(V);
    if (It != Feeders.end())
      for (Value *Feeder : It->second)
        if (Reaching.insert(Feeder))
          Work.push_back(Feeder);
  }
  double Downstream = 0.0;
  for (Value *TargetValue : Chain)
    if (Reaching.contains(TargetValue) && TargetValue != Argument)
      Downstream += chainJoinCost(TargetValue, Chain, Reaching, Leader);
  return {Need, Downstream};
}

// What the argument TargetValue of a join downstream stores on its edges when
// it keeps the stack copy too: those that bring neither a value of the chain
// nor one that is in the slot already.
double Allocator::chainJoinCost(Value *TargetValue,
                                const SetVector<Value *> &Chain,
                                const SortedValueSet &Reaching, Value *Leader) {
  Block &Join = *cast<Block>(TargetValue->Owner);
  double Cost = 0.0;
  for (BlockEdge *Edge : Join.Ins) {
    Value *Incoming = origin(Edge->Operands[TargetValue->Number]->get());
    if (isArbitrary(Incoming) ||
        (Chain.contains(Incoming) && Reaching.contains(Incoming)))
      continue;
    if (leaderOf(Incoming) == Leader &&
        (is_contained(DemotedArguments, Incoming) ||
         FilledOnEntry.contains(Incoming) ||
         (AllocatedBlocks.contains(Edge->Source) &&
          exitState(*Edge->Source)->InMemory.contains(Incoming))))
      continue;
    Cost += storeWeight(*Edge, edgeWeight(*Edge));
  }
  return Cost;
}

// Whether a join outside loops had better take the caller's value V, which
// waits for the return, in memory, since a predecessor brings it there only:
// an exchange at a call gave its register to a value read after calls, and
// restoring it at the join would undo that for the calls behind it.
bool Allocator::exchangedOnEntry(Block &B, ArrayRef<Block *> Allocated,
                                 Value *V) {
  if (CallsAhead.empty() || Allocated.size() < 2 || getLoop(B)->Depth > 0 ||
      !waitsForReturn(V) || !CallsAhead.contains(&B))
    return false;
  double InMemory = 0.0, InRegister = 0.0;
  for (BlockEdge *Edge : B.Ins) {
    if (!AllocatedBlocks.contains(Edge->Source))
      continue;
    AllocState &Incoming = *exitState(*Edge->Source);
    if (Incoming.Register.contains(V))
      InRegister += edgeWeight(*Edge);
    else if (Incoming.InMemory.contains(V))
      InMemory += edgeWeight(*Edge);
  }
  return InMemory > 0.0 && InRegister <= InMemory;
}

// Whether the register a value comes into a join of a loop in cannot reach
// a use profitably. A clobber in this block before the first read makes it
// useless. Otherwise a register is rejected only when the next reads run
// less than a quarter as often as the join and it may be clobbered, or the
// value arrives mostly in memory.
bool Allocator::lostBeforeUse(Block &B, Value *V, unsigned Reg,
                              const FlowSummary &Ahead) {
  Loop *L = getLoop(B);
  if (!L || L->Depth == 0 || V->Type.Kind != Constraint::RegClass)
    return false;
  if (clobbered(Ahead.LocalBeforeUse, Reg))
    return true;
  double UseWeight = Ahead.UseWeight;
  if (B.Outs.size() >= DispatchSuccessors) {
    // The nearest reader is one successor of many: the share of the rounds
    // that read the value counts.
    double Share = dispatchReads(B).lookup(V);
    UseWeight = std::max(UseWeight, Share * weight(B));
  }
  if (4 * UseWeight >= weight(B))
    return false;
  if (headerKeeps(B, L, V, Reg))
    return false;
  return clobbered(Ahead.MayClobber, Reg) || arrivesInMemory(B, V);
}

// Whether a block of L, nested loops included, calls.
bool Allocator::loopCalls(Loop *L) {
  for (Block *Member : Loops->getBlocks(*L))
    for (Operation *Op : Member->Operations)
      if (Op->hasTrait(Trait::Call))
        return true;
  return false;
}

// Whether the header of L, the innermost loop of the join B, holds V in Reg
// already and nothing between the join and the back edges takes that
// register: for a value with a home in memory, in a loop that calls, where
// some edge into the join has its stack copy; for a rematerializable value,
// where every edge into the join brings it in Reg. Turning it out at the
// join then only moves the restore to the back edges.
bool Allocator::headerKeeps(Block &B, Loop *L, Value *V, unsigned Reg) {
  constexpr unsigned HeaderWalkBlocks = 32;
  Block *Header = L->getHeader();
  AllocState *Boundary = entryState(*Header);
  if (!Boundary || Boundary->getRegister(V) != Reg)
    return false;
  bool Recipe = isRematerializable(V);
  if (!Recipe && !loopCalls(L))
    return false;
  bool EveryEdgeInRegister = true, SomeEdgeInMemory = false;
  for (BlockEdge *Edge : B.Ins) {
    AllocState *Incoming = exitState(*Edge->Source);
    if (!Incoming)
      continue;
    if (Incoming->getRegister(V) != Reg)
      EveryEdgeInRegister = false;
    if (Incoming->InMemory.contains(V))
      SomeEdgeInMemory = true;
  }
  // An edge that lost the register would recreate the value on every round;
  // without a stack copy to fall back on the join rule decides.
  if (Recipe ? !EveryEdgeInRegister : !SomeEdgeInMemory)
    return false;
  DenseSet<Block *> Seen = {&B};
  std::vector<Block *> Work = {&B};
  while (!Work.empty()) {
    Block *Current = Work.back();
    Work.pop_back();
    for (Operation *Op : Current->Operations)
      if (clobbered(operationClobbers(*Op), Reg))
        return false;
    for (BlockEdge *Edge : Current->Outs) {
      Block *Successor = Edge->Dest;
      // Paths that leave the loop take the value along as it is.
      if (Successor == Header || Seen.contains(Successor) ||
          !Loops->contains(*L, *Successor))
        continue;
      if (Seen.size() == HeaderWalkBlocks)
        return false;
      Seen.insert(Successor);
      Work.push_back(Successor);
    }
  }
  return true;
}

// Whether most of what flows into the argument V of B, by how often each
// allocated predecessor runs, comes from memory.
bool Allocator::arrivesInMemory(Block &B, Value *V) {
  if (V->Owner != &B)
    return false;
  double InMemory = 0.0, InRegister = 0.0;
  for (BlockEdge *Edge : B.Ins) {
    AllocState *Exit = exitState(*Edge->Source);
    if (!Exit)
      continue;
    Value *Incoming = Edge->Operands[V->Number]->get();
    double Weight = weight(*Edge->Source);
    if (Exit->Register.contains(Incoming))
      InRegister += Weight;
    else if (Exit->InMemory.contains(Incoming))
      InMemory += Weight;
  }
  return InMemory > InRegister;
}

// Of Clobbers, those in the loop of B: survival counts across the hazards
// in the loop, not behind its exits.
RegUnits Allocator::loopEntryClobbers(Block &B, const RegUnits &Clobbers) {
  return Clobbers & loopClobbers(*getLoop(B));
}

std::tuple<int64_t, bool, unsigned>
Allocator::loopEntryPriority(const FlowCursor &NextUses,
                             const RegUnits &Assigned, Value *V) {
  FlowSummary Ahead = NextUses.lookahead(*V);
  RegUnits Clobbers = loopEntryClobbers(
      const_cast<Block &>(NextUses.getBlock()), Ahead.MayClobber);
  bool Preferred = any_of(Ahead.Hints, [&](const FlowHint &Hint) {
    return available(Assigned, Hint.Reg) && !clobbered(Clobbers, Hint.Reg);
  });
  // Among equally urgent values, those whose preferences can still be met
  // come first.
  return {nextUseDistance(NextUses, V), !Preferred, ValueOrder.lookup(V)};
}

// Whether the loop entry B gives Argument, for want of another, a register
// that another loop value still to be placed arrives in, while the loop
// calls and more of the values that live across its clobbers remain than
// free registers survive them, but no more than survive them at all. With
// registers short some value leaves its register for the loop anyway;
// taking one out now leaves the arriving one where it is.
bool Allocator::takesPendingHome(
    Block &B, Value *Argument, unsigned Reg,
    const MapVector<Value *, RegUnits> &PendingLocations,
    ArrayRef<Block *> Allocated, const FlowCursor &NextUses,
    const RegUnits &AssignedUnits) {
  if (!Reg || clobbered(incomingUnits(B, Argument, Allocated), Reg))
    return false;
  unsigned Class = Argument->Type.Class;
  FlowSummary Ahead = NextUses.lookahead(*Argument);
  auto IsReg = [&](const FlowHint &Hint) { return Hint.Reg == Reg; };
  if (any_of(Ahead.Hints, IsReg) ||
      any_of(carriedPreferences(B, Argument, Allocated).second, IsReg))
    return false;
  unsigned NumPending = 0;
  bool TakesHome = false;
  for (auto &[Other, Units] : PendingLocations) {
    if (Other == Argument || Other->Type.Kind != Constraint::RegClass ||
        none_of(Regs.getMembers(Other->Type.Class),
                [&](MCPhysReg Member) { return Regs.contains(Class, Member); }))
      continue;
    // Only values that live across a clobber of the loop compete for the
    // registers that survive it.
    if (!loopEntryClobbers(B, NextUses.lookahead(*Other).AffinityClobbers)
             .any())
      continue;
    ++NumPending;
    TakesHome |= clobbered(Units, Reg);
  }
  if (!TakesHome)
    return false;
  Loop *L = getLoop(B);
  // Without a call the values the loop has no room for can go to memory.
  if (!loopCalls(L))
    return false;
  RegUnits Clobbers = loopClobbers(*L);
  unsigned Surviving = 0, Room = 0;
  for (MCPhysReg Candidate : Regs.getMembers(Class)) {
    if (available(AssignedUnits, Candidate) && !clobbered(Clobbers, Candidate))
      ++Surviving;
    if (!clobbered(Clobbers | UnallocatableUnits, Candidate))
      ++Room;
  }
  return Surviving < NumPending + 1 && NumPending + 1 <= Room;
}

// Soft reservations of the registers that the loop values still to be placed
// arrive in.
MapVector<Value *, RegUnits>
Allocator::loopEntryLocations(Block &B, ArrayRef<Value *> Entries,
                              const FlowCursor &NextUses) {
  MapVector<Value *, RegUnits> Locations;
  for (Value *V : Entries) {
    // Dormant values may use spare registers, but do not redirect the
    // working values of the loop.
    if (nextUseDistance(NextUses, V) >= FlowInfo::LoopExitPenalty)
      continue;
    RegUnits Units;
    for (BlockEdge *Edge : B.Ins) {
      AllocState *State = exitState(*Edge->Source);
      if (!State)
        continue;
      Value *Incoming = V->Owner == &B ? Edge->Operands[V->Number]->get() : V;
      if (unsigned Reg = State->getRegister(Incoming))
        Units |= units(Reg);
    }
    Locations[V] = Units;
  }
  return Locations;
}

bool LoopEntryBudget::headerFits(ArrayRef<unsigned> Banks) const {
  return all_of(Banks, [&](unsigned Bank) {
    return Bank >= Header.size() || !Header[Bank] || *Header[Bank] > 0;
  });
}

bool LoopEntryBudget::fits(Allocator &A, ArrayRef<unsigned> Banks,
                           const FlowCursor &NextUses, Value *V) const {
  return A.nextUseDistance(NextUses, V) < FlowInfo::LoopExitPenalty ||
         all_of(Banks, [&](unsigned Bank) { return Remaining[Bank] > 0; });
}

void LoopEntryBudget::consume(ArrayRef<unsigned> Banks) {
  for (unsigned Bank : Banks)
    --Remaining[Bank];
}

void LoopEntryBudget::consumeHeader(ArrayRef<unsigned> Banks) {
  for (unsigned Bank : Banks)
    if (Bank < Header.size() && Header[Bank])
      --*Header[Bank];
}

// The value that V holds the bits of where it is a header argument that
// stands in for one through a loop, itself otherwise.
Value *Allocator::entering(Value *V) {
  for (auto It = Carried.find(V); It != Carried.end(); It = Carried.find(V))
    V = It->second.V;
  return V;
}

// Whether an operation of B reads V or the value it stands in for.
bool Allocator::readInBlock(Block &B, Value *V) {
  while (true) {
    for (Operand &Use : V->uses())
      if (Use.getOperation() && Use.getOperation()->Parent == &B)
        return true;
    auto It = Carried.find(V);
    if (It == Carried.end())
      return false;
    V = It->second.V;
  }
}

// Reserve the demand of the loop before values that are only needed behind
// the loop are admitted.
LoopEntryBudget Allocator::loopEntryBudgets(Block &B,
                                            ArrayRef<Value *> Entries) {
  Loop *L = getLoop(B);
  ArrayRef<unsigned> Peak = LoopPressure[L->Number];
  LoopEntryBudget Budgets;
  for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank) {
    const PressureBank &PB = Target.PressureBanks[Bank];
    int Incoming = count_if(Entries, [&](Value *V) {
      return PB.domain(Regs, V->Type) &&
             (V->Owner == &B || !Loops->contains(*L, *V->getBlock()));
    });
    int PeakCount = Peak.empty() ? 0 : int(Peak[Bank]);
    int Internal = std::max(0, PeakCount - Incoming);
    Budgets.Remaining.push_back(
        std::max(0, int(PB.Registers.size()) - Internal));
    std::optional<int> Demand = headerDemand(B, PB);
    Budgets.Header.push_back(
        Demand ? std::optional<int>(int(PB.Registers.size()) - *Demand)
               : std::nullopt);
  }
  return Budgets;
}
