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
  BlockEdge &ModelEdge = joinModelEdge(B, LiveIns);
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
        (lostBeforeUse(B, V, Inherited, NextUses.lookahead(*V)) ||
         recreatesBehindJoin(B, V, Inherited, NextUses.lookahead(*V)))) {
      if (!State.InMemory.contains(V))
        yieldRegister(State, V);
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
    if (LoopEntry && !Own) {
      // A resident value that cannot keep its own register does not take
      // that of another: that would only move the cost.
      RegUnits ReservedHomes;
      for (auto &[Other, Home] : Homes)
        if (Other != Argument && Home)
          ReservedHomes |= units(Home);
      placeLoopLiveIn(B, State, Argument, Allocated, NextUses, Budgets,
                      ReservedUnits, ReservedHomes);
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
    if (LoopEntry && !Budgets.fits(*this, Banks, NextUses, Argument)) {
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
    if (LoopEntry)
      Budgets.consume(Banks);
  }
  if (LoopEntry)
    exchangeLoopEntryRegisters(B, State, NextUses, Allocated);
  return State;
}

// Whether the register a value comes into a join of a loop in cannot reach
// a use profitably. A clobber in this block before the first read makes it
// useless. Otherwise a register is rejected only when the next reads run
// less than a quarter as often as the join and it may be clobbered.
bool Allocator::lostBeforeUse(Block &B, Value *V, unsigned Reg,
                              const FlowSummary &Ahead) {
  const Loop *L = getLoop(B);
  if (L->Depth == 0 || V->Type.Kind != Constraint::RegClass)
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
  return 4 * UseWeight < weight(B) && clobbered(Ahead.MayClobber, Reg) &&
         !headerKeeps(B, L, V, Reg);
}

// Whether it is cheaper to recreate V where it is read behind the join B than
// on the edges that do not bring it in a register. The calls ahead overwrite
// Reg, which it would have.
bool Allocator::recreatesBehindJoin(Block &B, Value *V, unsigned Reg,
                                    const FlowSummary &Ahead) {
  if (!isRematerializable(V) || !CallsAhead.contains(&B) ||
      !clobbered(Ahead.MayClobber, Reg))
    return false;
  double OnEdges = 0.0;
  for (BlockEdge *Edge : B.Ins)
    if (!exitState(*Edge->Source)->getRegister(V))
      OnEdges += edgeWeight(*Edge);
  if (OnEdges == 0.0)
    return false;
  FutureReloads Behind = entryReloads(V).lookup(B.Number);
  return Behind.InMemory - Behind.InRegister < OnEdges;
}

// Whether a block of L, nested loops included, calls.
bool Allocator::loopCalls(const Loop *L) {
  for (Block *Member : Loops.getBlocks(*L))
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
bool Allocator::headerKeeps(Block &B, const Loop *L, Value *V, unsigned Reg) {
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
          !Loops.contains(*L, *Successor))
        continue;
      if (Seen.size() == HeaderWalkBlocks)
        return false;
      Seen.insert(Successor);
      Work.push_back(Successor);
    }
  }
  return true;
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

bool LoopEntryBudget::fits(Allocator &A, ArrayRef<unsigned> Banks,
                           const FlowCursor &NextUses, Value *V) const {
  return A.nextUseDistance(NextUses, V) < FlowInfo::LoopExitPenalty ||
         all_of(Banks, [&](unsigned Bank) { return Remaining[Bank] > 0; });
}

void LoopEntryBudget::consume(ArrayRef<unsigned> Banks) {
  for (unsigned Bank : Banks)
    --Remaining[Bank];
}

// Reserve the demand of the loop before values that are only needed behind
// the loop are admitted.
LoopEntryBudget Allocator::loopEntryBudgets(Block &B,
                                            ArrayRef<Value *> Entries) {
  const Loop *L = getLoop(B);
  ArrayRef<unsigned> Peak = LoopPressure[L->Number];
  LoopEntryBudget Budgets;
  for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank) {
    const PressureBank &PB = Target.PressureBanks[Bank];
    int Incoming = count_if(Entries, [&](Value *V) {
      return PB.domain(Regs, V->Type) &&
             (V->Owner == &B || !Loops.contains(*L, *V->getBlock()));
    });
    int PeakCount = Peak.empty() ? 0 : int(Peak[Bank]);
    int Internal = std::max(0, PeakCount - Incoming);
    Budgets.Remaining.push_back(
        std::max(0, int(PB.Registers.size()) - Internal));
  }
  return Budgets;
}
