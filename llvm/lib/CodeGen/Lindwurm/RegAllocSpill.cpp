//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: copies, spill slots, what an eviction costs and whom
// it turns out, preservation of a value across a clobber, and the exchange
// of a caller's value for one that lives across calls.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

static constexpr int64_t NoNextUse = int64_t(1) << 30;

// Let O, which read a part of a value, read all of Copy where that holds
// just the part.
void Allocator::readCopyWhole(Operand &O, Value *Copy) {
  Constraint &C = O.C;
  const Constraint &CopyType = Copy->Type;
  if (C.Kind == Constraint::RegClass && C.SubReg &&
      CopyType.Kind == Constraint::RegClass &&
      classUnits(CopyType.Class) < classUnits(C.Class)) {
    C.Class = CopyType.Class;
    C.SubReg = 0;
  }
}

Value *Allocator::copyValue(RegAllocState &S, Value *V, Operation &Before,
                            unsigned Class) {
  Value *Copy = duplicateValue(Before, V, Class);
  S.InstructionsInserted = true;
  return Copy;
}

// The slot V spills to, created the first time it is asked for. The store
// that fills it is placed once the function is allocated.
StackObject *Allocator::stackObject(Value *V) {
  if (StackObject *Slot = SpillInfos.lookup(V))
    return Slot;
  auto LeaderIt = SpillLeader.find(V);
  Value *Leader = LeaderIt == SpillLeader.end() ? V : LeaderIt->second;
  StackObject *Slot = SpillInfos.lookup(Leader);
  if (!Slot) {
    // As large as the largest of the values that share it.
    auto Group = SpillGroups.find(Leader);
    auto Consider = [&](Value *Member) {
      StackObject &Made = Target.makeSpillSlot(*Member);
      if (!Slot || Made.Size > Slot->Size)
        Slot = &Made;
    };
    if (Group == SpillGroups.end())
      Consider(V);
    else
      for (Value *Member : Group->second)
        Consider(Member);
    SpillInfos[Leader] = Slot;
  }
  SpillInfos[V] = Slot;
  return Slot;
}

// Give up the register of Original, noting that its slot has to be filled.
// Before records where the value left its register, not where the store
// goes. Only an eviction that finds the slot empty is recorded, and a
// rematerializable value needs no slot.
void Allocator::spillValue(RegAllocState &S, Value *Original,
                           Operation &Before) {
  Value *V = S.Current.find(Original)->second;
  unsigned Reg = S.Register.find(Original)->second;
  if (!isRematerializable(Original)) {
    if (!S.InMemory.contains(Original)) {
      stackObject(Original);
      auto Point = S.PreservationPoints.find(Original);
      Block *B = Before.Parent;
      unsigned Index = indexOf(Before);
      SpillPoints[Original].push_back(
          Point != S.PreservationPoints.end()
              ? Point->second
              : SpillPoint{B, Index ? B->Operations[Index - 1] : nullptr, V});
    }
    S.InMemory.insert(Original);
  }
  freeRegister(S, V, Reg);
}

// Restore Original into Reg as a new value.
Value *Allocator::restoreValue(RegAllocState &S, Value *Original,
                               Operation &Before, unsigned Reg) {
  Value *Reloaded;
  if (isRematerializable(Original)) {
    Reloaded = &Target.rematerialize(Before, *Original);
  } else {
    StackObject *Slot = SpillInfos.find(Original)->second;
    Reloaded = &Target.reload(Before, *Slot);
    LocalReloads[Reloaded] = Slot;
  }
  standIn(Reloaded, Original);
  assignRegister(S, Reloaded, Reg);
  S.InstructionsInserted = true;
  return Reloaded;
}

// The one value whose eviction frees Reg: the only value on any of its
// units, which may hold the whole register, a part of it or more.
Value *Allocator::registerOccupant(RegAllocState &S, unsigned Reg) {
  Value *Occupant = nullptr;
  bool Several = false;
  forEachUnit(units(Reg), [&](unsigned Unit) {
    Value *V = S.RegUnit2Value[Unit];
    if (!V)
      return;
    if (!Occupant)
      Occupant = V;
    else if (Occupant != V)
      Several = true;
  });
  return Several ? nullptr : Occupant;
}

// The values on any unit of Reg.
SmallVector<Value *, 2> Allocator::registerOccupants(RegAllocState &S,
                                                     unsigned Reg) {
  SmallVector<Value *, 2> Occupants;
  forEachUnit(units(Reg), [&](unsigned Unit) {
    Value *V = S.RegUnit2Value[Unit];
    if (V && !is_contained(Occupants, V))
      Occupants.push_back(V);
  });
  return Occupants;
}

int64_t Allocator::nextUseDistance(const FlowCursor &NextUses, Value *V) {
  return NextUses.lookahead(*V).getDistance();
}

// Whether a clobber in this block takes the register of V before its next
// use.
bool Allocator::doomed(RegAllocState &S, Value *V) {
  FlowSummary Ahead = S.NextUses.lookahead(*V);
  return clobbered(Ahead.LocalBeforeUse, S.Register.find(V)->second);
}

// Cache the blocks of each loop, what they read and clobber, their peak
// demand per bank and the cost of rebuilding an invariant at the entry of a
// loop: a spilled invariant that is expected in a register at the header is
// recreated on every back edge, if the loop reads it where it could use the
// register as it is.
void Allocator::prepareLoopCosts(const RegisterPressure *Pressure) {
  std::vector<Loop *> Order;
  std::vector<Loop *> Pending = {&Loops->getRoot()};
  while (!Pending.empty()) {
    Loop *L = Pending.back();
    Pending.pop_back();
    Order.push_back(L);
    for (Loop::Member M : L->Members)
      if (auto *Child = dyn_cast<Loop *>(M))
        Pending.push_back(Child);
  }
  for (Loop *L : reverse(Order)) {
    SetVector<Block *> &Members = LoopMembers[L];
    for (Loop::Member M : L->Members) {
      if (auto *Child = dyn_cast<Loop *>(M)) {
        auto &Inner = LoopMembers.find(Child)->second;
        Members.insert(Inner.begin(), Inner.end());
      } else {
        Members.insert(cast<Block *>(M));
      }
    }
    ValueSet &Uses = LoopUses[L];
    RegUnits Clobbers;
    for (Block *B : Members) {
      for (Operation *Op : B->Operations) {
        for (Operand *O : Op->Operands)
          Uses.insert(O->get());
        Clobbers |= operationClobbers(*Op);
      }
      for (BlockEdge *Edge : B->Outs)
        for (Operand *O : Edge->Operands)
          Uses.insert(O->get());
    }
    LoopClobbers[L] = Clobbers;
    if (L->Depth == 0 || !Pressure)
      continue;
    // The highest of its blocks, those of nested loops included.
    auto &Peak = LoopPressure[L];
    for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E;
         ++Bank) {
      unsigned Highest = 0;
      for (Block *B : Members)
        Highest =
            std::max(Highest, Pressure->Blocks.find(B)->second[Bank].Count);
      Peak.push_back(Highest);
    }
  }
  // Inner loops first: the first loop of a value is the innermost around it.
  for (Loop *L : reverse(Order)) {
    if (L->Depth == 0)
      continue;
    auto &Members = LoopMembers.find(L)->second;
    Block *Header = L->getHeader();
    for (Value *V : Live->getLiveIn(*Header)) {
      if (!isRematerializable(V) || Members.contains(V->getBlock()))
        continue;
      if (readsInPlace(V, L))
        LoopRematerialization[V][L] = weight(*Header);
    }
  }
}

// Whether L reads V where it could use its register as it is. A read in a
// fixed register, a tied one and an edge operand need a copy anyway, but for
// a tied read of a value whose copy is cheaper than its recreation where the
// peak demand of the loop leaves its bank a register.
bool Allocator::readsInPlace(Value *V, Loop *L) {
  bool Cheaper = Target.isCopyCheaper(*V) && hasRoom(V, L);
  auto &Members = LoopMembers.find(L)->second;
  for (Operand &Use : V->uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader || !Members.contains(Reader->Parent))
      continue;
    if (Use.C.Kind == Constraint::RegClass && (Use.C.TiedTo < 0 || Cheaper))
      return true;
  }
  return false;
}

// Whether the registers of the bank of V hold the peak demand of L but for
// the values that live through the outermost loop around it unread.
bool Allocator::hasRoom(Value *V, Loop *L) {
  auto Peak = LoopPressure.find(L);
  if (Peak == LoopPressure.end())
    return false;
  Loop *Outermost = L;
  while (Outermost->Parent && Outermost->Parent->Depth > 0)
    Outermost = Outermost->Parent;
  const ValueSet &Uses = LoopUses.find(Outermost)->second;
  SmallVector<Value *, 16> Passing;
  for (Value *LiveIn : Live->getLiveIn(*L->getHeader()))
    if (!Uses.contains(LiveIn))
      Passing.push_back(LiveIn);
  for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank) {
    const PressureBank &PB = Target.PressureBanks[Bank];
    if (!PB.domain(Regs, V->Type))
      continue;
    int64_t Unread = count_if(Passing, [&](Value *LiveIn) {
      return PB.domain(Regs, LiveIn->Type) != 0;
    });
    if (int64_t(Peak->second[Bank]) - Unread > int64_t(PB.Registers.size()))
      return false;
  }
  return true;
}

double Allocator::rematerializationCost(RegAllocState &S, Value *V) {
  double Cost = S.NextUses.lookahead(*V).UseWeight;
  auto It = LoopRematerialization.find(V);
  if (It != LoopRematerialization.end())
    for (auto &[L, Weight] : It->second)
      if (&S.B == V->getBlock() || LoopMembers.find(L)->second.contains(&S.B))
        Cost = std::max(Cost, Weight);
  return Cost;
}

// The weighted store that spilling V adds: none with a valid stack copy,
// else one at its definition or here, whichever is colder.
double Allocator::spillStoreCost(RegAllocState &S, Value *V) {
  if (S.InMemory.contains(V))
    return 0.0;
  return std::min(weight(*V->getBlock()), weight(S.B));
}

// Free a register of Class by spilling who holds it. An eviction that a
// clobber makes inevitable comes first, then values defined outside the loop
// and unused in it; the rest rank by their store plus their restores per
// instruction of distance to their next use. With FartherThan, only values
// used further away than that go.
unsigned Allocator::evictRegister(RegAllocState &S, unsigned Class,
                                  Operation &Before, const ValueSet &Keep,
                                  const RegUnits &AvoidUnits,
                                  int64_t FartherThan, Loop *L) {
  Value *Victim = nullptr;
  unsigned VictimReg = 0;
  std::tuple<bool, bool, double, int64_t> VictimKey;
  if (!L)
    L = getLoop(S.B);
  for (MCPhysReg Reg : Regs.getMembers(Class)) {
    if (clobbered(AvoidUnits, Reg))
      continue;
    Value *Occupant = registerOccupant(S, Reg);
    if (!Occupant || Keep.contains(Occupant))
      continue;
    int64_t Distance = nextUseDistance(S.NextUses, Occupant);
    bool Doomed = doomed(S, Occupant);
    if (!Doomed && Distance <= FartherThan)
      continue;
    bool Dormant = L && L->Depth > 0 &&
                   !LoopUses.find(L)->second.contains(Occupant) &&
                   !is_contained(DemotedArguments, Occupant) &&
                   !LoopMembers.find(L)->second.contains(Occupant->getBlock());
    double Cost = Doomed ? 0.0 : twoPartCost(S, Occupant, Distance);
    std::tuple<bool, bool, double, int64_t> Key(Doomed, Dormant, -Cost,
                                                Distance);
    if (!Victim || Key > VictimKey) {
      Victim = Occupant;
      VictimReg = Reg;
      VictimKey = Key;
    }
  }
  if (!Victim)
    return 0;
  spillValue(S, Victim, Before);
  return VictimReg;
}

// What an eviction costs: the store in full, since it is paid once whatever
// comes next, and the restores per instruction of distance to the next use.
// The recreation of a constant is divided like a restore. A value that only
// waits for the return pays its store at the entry. The distance divides
// without its loop exit penalties.
double Allocator::twoPartCost(RegAllocState &S, Value *V, int64_t Distance) {
  if (Distance < NoNextUse)
    Distance %= FlowInfo::LoopExitPenalty;
  double Divisor = double(std::max<int64_t>(Distance, 1));
  if (isRematerializable(V))
    return rematerializationCost(S, V) / Divisor;
  FlowSummary Ahead = S.NextUses.lookahead(*V);
  double Store = !S.InMemory.contains(V) && waitsForReturn(V)
                     ? weight(*V->getBlock())
                     : spillStoreCost(S, V);
  return 2.0 * (Store + Ahead.UseWeight / Divisor);
}

// Whether V is an argument of the entry that nothing reads but the edges
// into the exit: the caller's value in a callee-saved register.
bool Allocator::waitsForReturn(Value *V) {
  auto *B = dyn_cast<Block>(V->Owner);
  if (!B || !B->Ins.empty())
    return false;
  return all_of(V->uses(), [](Operand &Use) {
    return Use.getEdge() && Use.getEdge()->Dest->Outs.empty();
  });
}

// A register of Class, spilling someone out of one if needed. Distance is
// how far the next use of what is being placed is.
unsigned Allocator::takeRegister(RegAllocState &S, unsigned Class,
                                 Operation &Before, const ValueSet &Keep,
                                 const RegUnits &AvoidUnits, int64_t Distance,
                                 Loop *L) {
  unsigned Available =
      availableFromClass(S.AssignedUnits, Class, AvoidUnits, getCheaper(Class));
  if (Available && !clobbered(AvoidUnits, Available))
    return Available;
  if (AvoidUnits.any()) {
    // Only registers that are clobbered later are free. Evicting a value that
    // is needed later out of one it may keep pays for itself once and leaves
    // this value in a register throughout.
    if (unsigned Reg =
            evictRegister(S, Class, Before, Keep, AvoidUnits, Distance, L))
      return Reg;
  }
  if (Available)
    return Available;
  unsigned Reg = evictRegister(S, Class, Before, Keep, AvoidUnits);
  if (!Reg && AvoidUnits.any())
    Reg = evictRegister(S, Class, Before, Keep);
  if (!Reg)
    report_fatal_error(Twine("no register in ") + Regs.getClassName(Class) +
                       " can be freed");
  return Reg;
}

// Additional work until the next restore, in weighted instructions: a stack
// copy removes the store, a constant needs only its recreation.
double Allocator::spillRestoreCost(RegAllocState &S, Value *V) {
  FlowSummary Ahead = S.NextUses.lookahead(*V);
  if (isRematerializable(V))
    return rematerializationCost(S, V);
  return 2.0 * (spillStoreCost(S, V) + Ahead.UseWeight);
}

// Move a live value to a register that survives a conflict at Before. Only
// free registers are candidates. The operands of Before keep their
// locations; later uses find the copy through the current value.
bool Allocator::tryPreserve(RegAllocState &S, Value *Original,
                            Operation &Before, unsigned Preferred) {
  if (isRematerializable(Original))
    return false;
  Value *Current = S.Current.find(Original)->second;
  unsigned Class = Target.getCopyClass(*Current);
  if (Class == NoClass || weight(S.B) >= spillRestoreCost(S, Original))
    return false;
  // Dead inputs and unused outputs may have been freed already.
  RegUnits Forbidden = UnallocatableUnits | operationClobbers(Before);
  for (Operand *O : Before.Operands)
    if (unsigned Reg = O->get()->Type.assignedReg())
      Forbidden |= units(Reg);
  for (Value *Result : Before.Results)
    if (unsigned Reg = Result->Type.assignedReg())
      Forbidden |= units(Reg);
  unsigned Reg;
  if (Preferred) {
    Reg = Preferred;
    if (!Regs.contains(Class, Reg) ||
        !available(Forbidden | S.AssignedUnits, Reg))
      return false;
  } else {
    Reg = availableFromClass(Forbidden | S.AssignedUnits, Class,
                             avoidUnits(S, Original), getCheaper(Class));
    if (!Reg && CallPositions.contains(&Before))
      Reg = exchangeEntryValue(S, Original, Before, Class, Forbidden);
  }
  if (!Reg)
    return false;
  // A later store must not read the original register after it was reused:
  // remember the point in front of the copy.
  if (!S.InMemory.contains(Original)) {
    unsigned Index = indexOf(Before);
    S.PreservationPoints.try_emplace(
        Original,
        SpillPoint{Before.Parent,
                   Index ? Before.Parent->Operations[Index - 1] : nullptr,
                   Current});
  }
  Value *Saved = copyValue(S, Current, Before);
  standIn(Saved, Original);
  freeRegister(S, Current, S.Register.find(Original)->second);
  assignRegister(S, Saved, Reg);
  return true;
}

// A surviving register for Original at the call Before, made by spilling the
// caller's value that waits in it for the return, if that is cheaper than
// spilling Original: its store and a reload after this call and each later
// one in this block that it is read after, against the copy, the store of the
// entry value and its restore on the way out. The first register in the
// order of the class that pays goes.
unsigned Allocator::exchangeEntryValue(RegAllocState &S, Value *Original,
                                       Operation &Before, unsigned Class,
                                       const RegUnits &Forbidden) {
  double CopyWeight = weight(S.B);
  double Benefit =
      spillStoreCost(S, Original) + laterCallReloads(S, Original, Before);
  for (MCPhysReg Reg : Regs.getMembers(Class)) {
    if (clobbered(Forbidden, Reg))
      continue;
    Value *Victim = registerOccupant(S, Reg);
    if (!Victim || !waitsForReturn(Victim))
      continue;
    if (!available(S.AssignedUnits & ~units(S.Register.find(Victim)->second),
                   Reg))
      continue;
    double SaveWeight = weight(saveBlock(S, Victim));
    bool Stored = S.InMemory.contains(Victim);
    double Cost = CopyWeight + SaveWeight * (Stored ? 1.0 : 2.0);
    if (Cost <= Benefit) {
      spillValue(S, Victim, Before);
      return Reg;
    }
  }
  return 0;
}

// Where the save of the caller's value Victim lands if it is spilled here:
// the nearest common dominator of this block and its other spill points,
// outside every loop.
Block &Allocator::saveBlock(RegAllocState &S, Value *Victim) {
  Block *B = &S.B;
  auto Points = SpillPoints.find(Victim);
  if (Points != SpillPoints.end())
    for (const SpillPoint &Point : Points->second)
      B = Dominators->findNearestCommonDominator(B, Point.B);
  Loop *L = getLoop(*B);
  if (L->Depth == 0)
    return *B;
  while (L->Parent && L->Parent->Depth > 0)
    L = L->Parent;
  Block *Header = L->getHeader();
  auto *Above = Dominators->getNode(Header)->getIDom();
  return Above ? *Above->getBlock() : *Header;
}

// How often a reload of V runs after the calls from Before on in its block,
// for a read that needs the value in a register.
double Allocator::laterCallReloads(RegAllocState &S, Value *V,
                                   Operation &Before) {
  unsigned Position = CallPositions.find(&Before)->second;
  double Total = 0.0;
  auto It = CallReloads.find(origin(V));
  if (It != CallReloads.end())
    for (const CallReload &Reload : It->second)
      if (Reload.B == &S.B && Reload.Position >= Position)
        Total += Reload.Reloads;
  return Total;
}

using ReloadReads = std::pair<ValueSet, DenseMap<Value *, double>>;

static ReloadReads
successorReloadReads(Allocator &A, Block &B,
                     DenseMap<Block *, ReloadReads> &Entries) {
  ReloadReads Result;
  auto &[Reads, InRegister] = Result;
  double Weight = A.weight(B);
  for (BlockEdge *Edge : B.Outs) {
    auto &[Later, LaterInRegister] = Entries[Edge->Dest];
    Reads.insert(Later.begin(), Later.end());
    double DestWeight = A.weight(*Edge->Dest);
    double Share = DestWeight > 0 ? A.edgeWeight(*Edge) / DestWeight : 0.0;
    for (auto &[V, ReloadWeight] : LaterInRegister)
      InRegister[V] += ReloadWeight * Share;
  }
  for (auto &[V, ReloadWeight] : InRegister)
    ReloadWeight = std::min(ReloadWeight, Weight);
  return Result;
}

// The values read in B, or in a block behind it, before any call, and for
// those with a read that needs the value in a register how often a reload
// for it would run; with Record, note the reloads of each call. A read needs
// the register unless it is an edge operand, a fixed or tied operand, or one
// the target folds a reload into.
ReloadReads Allocator::readsBeforeCall(Block &B,
                                       DenseMap<Block *, ReloadReads> &Entries,
                                       bool Record) {
  ReloadReads Result = successorReloadReads(*this, B, Entries);
  auto &[Reads, InRegister] = Result;
  double Weight = weight(B);
  for (BlockEdge *Edge : B.Outs)
    for (Operand *O : Edge->Operands)
      Reads.insert(O->get());
  for (unsigned Index = B.Operations.size(); Index-- != 0;) {
    Operation *Op = B.Operations[Index];
    for (Value *Result : Op->Results) {
      Reads.erase(Result);
      InRegister.erase(Result);
    }
    if (Op->hasTrait(Trait::Call)) {
      if (Record) {
        CallPositions[Op] = Index;
        for (Value *V : Reads)
          CallReloads[V].push_back({&B, Index, InRegister.lookup(V)});
      }
      Reads.clear();
      InRegister.clear();
    }
    for (Operand *O : Op->Operands) {
      Reads.insert(O->get());
      if (O->C.Kind == Constraint::RegClass && O->C.TiedTo < 0 &&
          !Target.foldsReload(*Op, O->Number))
        InRegister[O->get()] = Weight;
    }
  }
  for (Value *Argument : B.Arguments) {
    Reads.erase(Argument);
    InRegister.erase(Argument);
  }
  return Result;
}

// For the exchange at calls: record for every value the calls it lives
// across and is read after before any other call, and the blocks that a call
// follows.
void Allocator::callReloads() {
  Dominators = std::make_unique<DomTree>();
  computeDominatorTree(*Dominators, F);
  constexpr unsigned Rounds = 16;
  auto HasCall = [](Block *B) {
    return any_of(B->Operations,
                  [](Operation *Op) { return Op->hasTrait(Trait::Call); });
  };
  if (none_of(F.Blocks, HasCall))
    return;
  DenseMap<Block *, ReloadReads> Entries;
  std::vector<Block *> Order = cfgRPO(F);
  std::reverse(Order.begin(), Order.end());
  DenseMap<Block *, ReloadReads> LocalReads;
  for (Block *B : Order)
    LocalReads[B] = readsBeforeCall(*B, Entries, false);
  // A call cuts off every successor read; elsewhere those survive unless a
  // definition in the block shadows them.
  DenseMap<Block *, ValueSet> Definitions;
  for (Block *B : Order) {
    if (HasCall(B))
      continue;
    ValueSet &Defined = Definitions[B];
    Defined.insert(B->Arguments.begin(), B->Arguments.end());
    for (Operation *Op : B->Operations)
      Defined.insert(Op->Results.begin(), Op->Results.end());
  }
  // The weights converge only in the limit around a loop.
  for (unsigned Round = 0; Round != Rounds; ++Round) {
    bool Changed = false;
    for (Block *B : Order) {
      ReloadReads Reads;
      auto &Local = LocalReads[B];
      auto Defined = Definitions.find(B);
      if (Defined == Definitions.end()) {
        Reads = Local;
      } else {
        ReloadReads Incoming = successorReloadReads(*this, *B, Entries);
        for (Value *V : Incoming.first)
          if (!Defined->second.contains(V))
            Reads.first.insert(V);
        Reads.first.insert(Local.first.begin(), Local.first.end());
        for (auto &[V, Weight] : Incoming.second)
          if (!Defined->second.contains(V))
            Reads.second[V] = Weight;
        for (auto &[V, Weight] : Local.second)
          Reads.second[V] = Weight;
      }
      auto &Old = Entries[B];
      if (Reads.first != Old.first ||
          any_of(Reads.second, [&](const auto &Entry) {
            double Weight = Entry.second;
            return std::abs(Weight - Old.second.lookup(Entry.first)) >
                   1e-6 * (1.0 + Weight);
          }))
        Changed = true;
      Old = std::move(Reads);
    }
    if (!Changed)
      break;
  }
  for (Block *B : F.Blocks)
    readsBeforeCall(*B, Entries, true);
  std::vector<Block *> Pending;
  for (auto &[Op, Position] : CallPositions)
    if (CallsAhead.insert(Op->Parent).second)
      Pending.push_back(Op->Parent);
  while (!Pending.empty()) {
    Block *B = Pending.back();
    Pending.pop_back();
    for (BlockEdge *Edge : B->Ins)
      if (CallsAhead.insert(Edge->Source).second)
        Pending.push_back(Edge->Source);
  }
}

// Empty Reg, whatever is in it, because something needs exactly it.
void Allocator::displaceRegister(RegAllocState &S, unsigned Reg,
                                 Operation &Before) {
  forEachUnit(units(Reg), [&](unsigned Unit) {
    Value *V = S.RegUnit2Value[Unit];
    if (V && !tryPreserve(S, V, Before))
      spillValue(S, V, Before);
  });
}

void Allocator::maybeFreeUnusedValue(RegAllocState &S, Value *V) {
  // Without uses the value may still have to reach a successor: the operand
  // that fed a block argument goes when the argument goes to memory.
  if (V->hasUses() || Live->getLiveOut(S.B).contains(V))
    return;
  const Constraint &Type = V->Type;
  if (!Type.isRegister() ||
      (Type.Kind == Constraint::FixedReg && isModeled(Type.Reg)))
    return;
  freeRegister(S, V, Type.Reg);
}

// Get everything that outlives a call out of the registers it overwrites.
void Allocator::spillAcrossCall(RegAllocState &S, Operation &Op) {
  RegUnits Clobbered = getClobberedUnits(Op, Regs);
  SmallVector<Value *, 16> AtRisk;
  for (auto &Entry : S.Register) {
    Value *V = Entry.first;
    if (clobbered(Clobbered, Entry.second) &&
        none_of(Op.Results, [&](Value *Result) { return origin(Result) == V; }))
      AtRisk.push_back(V);
  }
  // The store goes in front of the call, so that an operand of the call
  // still reads the register it was put in.
  for (Value *V : AtRisk)
    if (!tryPreserve(S, V, Op))
      spillValue(S, V, Op);
}

// Point O at the value that holds it in a register right now. The register
// is 0 for a value without one and for one that is only in its slot or has
// to be recreated.
std::pair<Value *, unsigned> Allocator::remapOperand(RegAllocState &S,
                                                     Operand &O) {
  Value *V = O.get();
  const Constraint &Type = V->Type;
  if (!Type.isRegister())
    return {V, 0};
  // Never allocated, so never moved.
  if (Type.Kind == Constraint::FixedReg && isModeled(Type.Reg))
    return {V, Type.Reg};
  Value *Current = currentValue(S, V);
  if (!Current)
    return {V, 0};
  if (Current != V)
    O.set(Current);
  return {Current, Current->Type.Reg};
}
