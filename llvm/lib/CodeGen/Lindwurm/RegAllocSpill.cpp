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
  Value *Leader = leaderOf(V);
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
    if (waitsForReturn(Original))
      noteCallerValueSpill(S.B, Original);
    else if (!CallerValues.empty())
      noteFrameUse(S.B);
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

BlockReads::BlockReads(unsigned NumValues,
                       ArrayRef<std::pair<const Value *, unsigned>> Reads) {
  Begin.assign(NumValues + 1, 0);
  for (auto &[V, Position] : Reads)
    ++Begin[V->Id + 1];
  for (unsigned I = 0; I != NumValues; ++I)
    Begin[I + 1] += Begin[I];
  Positions.resize(Reads.size());
  std::vector<unsigned> Next(Begin.begin(), Begin.end() - 1);
  for (auto &[V, Position] : Reads)
    Positions[Next[V->Id]++] = Position;
}

bool BlockReads::isReadIn(const Value &V, const Loop &L) const {
  if (V.Id + 1 >= Begin.size())
    return false;
  auto Last = Positions.begin() + Begin[V.Id + 1];
  auto First = std::lower_bound(Positions.begin() + Begin[V.Id], Last, L.Begin);
  return First != Last && *First < L.End;
}

void Allocator::collectReads() {
  std::vector<std::pair<const Value *, unsigned>> Reads;
  ArrayRef<Block *> Blocks = Loops.getBlocks(Loops.getRoot());
  for (unsigned I = 0, E = Blocks.size(); I != E; ++I) {
    for (Operation *Op : Blocks[I]->Operations)
      for (Operand *O : Op->Operands)
        Reads.push_back({O->get(), I});
    for (BlockEdge *Edge : Blocks[I]->Outs)
      for (Operand *O : Edge->Operands)
        Reads.push_back({O->get(), I});
  }
  ReadsBefore = BlockReads(F.getNumValueIds(), Reads);
}

// Find out what the blocks of each loop read and clobber, their peak demand
// per bank and the cost of rebuilding an invariant at the entry of a
// loop: a spilled invariant that is expected in a register at the header is
// recreated on every back edge, if the loop reads it where it could use the
// register as it is.
void Allocator::prepareLoopCosts(const RegisterPressure *Pressure) {
  LoopClobbers.assign(Loops.getNumLoops(), RegUnits());
  LoopPressure.assign(Loops.getNumLoops(), {});
  BlockClobbers.assign(F.getNumBlockNumbers(), {});
  // Inner loops first.
  for (unsigned Number = Loops.getNumLoops(); Number--;) {
    const Loop *L = &Loops.getLoop(Number);
    RegUnits &Clobbers = LoopClobbers[L->Number];
    auto &Peak = LoopPressure[L->Number];
    if (L->Depth && Pressure)
      Peak.assign(Target.PressureBanks.size(), 0);
    for (Loop::Member M : L->Members) {
      if (auto *Child = dyn_cast<Loop *>(M)) {
        Clobbers |= loopClobbers(*Child);
        for (unsigned Bank = 0, E = Peak.size(); Bank != E; ++Bank)
          Peak[Bank] = std::max(Peak[Bank], LoopPressure[Child->Number][Bank]);
        continue;
      }
      auto *B = cast<Block *>(M);
      RegUnits &InBlock = BlockClobbers[B->Number];
      for (Operation *Op : B->Operations)
        InBlock |= operationClobbers(*Op);
      Clobbers |= InBlock;
      if (Peak.empty())
        continue;
      ArrayRef<unsigned> Demand = Pressure->Blocks[B->Number];
      for (unsigned Bank = 0, E = Peak.size(); Bank != E; ++Bank)
        Peak[Bank] = std::max(Peak[Bank], Demand[Bank]);
    }
  }
  if (Loops.getNumLoops() == 1)
    return;
  collectReads();
  // Again, so the first loop of a value is the innermost around it.
  for (unsigned Number = Loops.getNumLoops(); --Number;) {
    const Loop *L = &Loops.getLoop(Number);
    Block *Header = L->getHeader();
    for (Value *V : Live->getLiveIn(*Header)) {
      if (!isRematerializable(V) || Loops.contains(*L, *V->getBlock()))
        continue;
      if (readsInPlace(V, L))
        LoopRematerialization[V][L] = weight(*Header);
    }
  }
}

// Whether swapping operands of the reader of Use, which is tied, ties a value
// computed in L instead.
bool Allocator::tiesOtherOperand(const Operand &Use, const Loop *L) {
  Operation &Reader = *Use.getOperation();
  SmallVector<Commutation, 2> Swaps;
  Target.getCommutations(Reader, Swaps);
  return any_of(Swaps, [&](const Commutation &Swap) {
    if (Swap.Index0 != Use.Number && Swap.Index1 != Use.Number)
      return false;
    unsigned Other = Swap.Index0 == Use.Number ? Swap.Index1 : Swap.Index0;
    Value *V = Reader.Operands[Other]->get();
    return V != Use.get() && !isRematerializable(V) &&
           Loops.contains(*L, *V->getBlock());
  });
}

// Whether L reads V where a register that holds it saves something. A read in
// a fixed register, a tied one and an edge operand need a copy anyway, but for
// a tied read that can swap with a value of the loop. A copy still saves
// something where it is cheaper than the recreation and the peak demand of the
// loop leaves the bank of V a register.
bool Allocator::readsInPlace(Value *V, const Loop *L) {
  bool Cheaper = Target.getRecreationCost(*V) > 1.0 && hasRoom(V, L);
  for (Operand &Use : V->uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader || !Loops.contains(*L, *Reader->Parent))
      continue;
    if (Use.C.Kind == Constraint::RegClass
            ? Use.C.TiedTo < 0 || Cheaper || tiesOtherOperand(Use, L)
            : Use.C.Kind == Constraint::FixedReg && Cheaper)
      return true;
  }
  return false;
}

// Whether the registers of the bank of V hold the peak demand of L but for
// the values that live through the outermost loop around it unread.
bool Allocator::hasRoom(Value *V, const Loop *L) {
  ArrayRef<unsigned> Peak = LoopPressure[L->Number];
  if (Peak.empty())
    return false;
  const Loop *Outermost = L;
  while (Outermost->Parent && Outermost->Parent->Depth > 0)
    Outermost = Outermost->Parent;
  SmallVector<Value *, 16> Passing;
  for (Value *LiveIn : Live->getLiveIn(*L->getHeader()))
    if (!ReadsBefore.isReadIn(*LiveIn, *Outermost))
      Passing.push_back(LiveIn);
  for (unsigned Bank = 0, E = Target.PressureBanks.size(); Bank != E; ++Bank) {
    const PressureBank &PB = Target.PressureBanks[Bank];
    if (!PB.domain(Regs, V->Type))
      continue;
    int64_t Unread = count_if(Passing, [&](Value *LiveIn) {
      return PB.domain(Regs, LiveIn->Type) != 0;
    });
    if (int64_t(Peak[Bank]) - Unread > int64_t(PB.Registers.size()))
      return false;
  }
  return true;
}

double Allocator::rematerializationCost(RegAllocState &S, Value *V) {
  double Cost = S.NextUses.lookahead(*V).UseWeight;
  auto It = LoopRematerialization.find(V);
  if (It != LoopRematerialization.end())
    for (auto &[L, Weight] : It->second)
      if (&S.B == V->getBlock() || Loops.contains(*L, S.B))
        Cost = std::max(Cost, Weight);
  return Cost * Target.getRecreationCost(*V);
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
// used further away than that go, and only for a work of MaxCost at most.
unsigned Allocator::evictRegister(RegAllocState &S, unsigned Class,
                                  Operation &Before, const SortedValueSet &Keep,
                                  const RegUnits &AvoidUnits,
                                  int64_t FartherThan, const Loop *L,
                                  double MaxCost) {
  Value *Victim = nullptr, *Waiting = nullptr;
  unsigned VictimReg = 0, WaitingReg = 0;
  double WaitingCost = 0.0;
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
    bool Waits = waitsForReturn(Occupant);
    double SaveCost = Waits ? callerValueCost(S, Occupant) : 0.0;
    if (Waits && (!Waiting || SaveCost < WaitingCost)) {
      Waiting = Occupant;
      WaitingReg = Reg;
      WaitingCost = SaveCost;
    }
    bool Dormant = L && L->Depth > 0 && !ReadsBefore.isReadIn(*Occupant, *L) &&
                   !is_contained(DemotedArguments, Occupant) &&
                   !Loops.contains(*L, *Occupant->getBlock());
    double Cost = Doomed  ? 0.0
                  : Waits ? SaveCost
                          : twoPartCost(S, Occupant, Distance);
    std::tuple<bool, bool, double, int64_t> Key(Doomed, Dormant, -Cost,
                                                Distance);
    if (!Victim || Key > VictimKey) {
      Victim = Occupant;
      VictimReg = Reg;
      VictimKey = Key;
    }
  }
  if (!Victim ||
      (!std::get<0>(VictimKey) && spillRestoreCost(S, Victim) > MaxCost))
    return 0;
  if (Waiting && Victim != Waiting && !std::get<0>(VictimKey) &&
      paysForCallerValue(S, Waiting, spillRestoreCost(S, Victim) / 2.0)) {
    Victim = Waiting;
    VictimReg = WaitingReg;
  }
  // Class may be a small part of its bank. A register that is free in the rest
  // and that the victim can stay in is cheaper than its slot.
  unsigned Bank = Target.getWidestCopyClass(*S.Current.find(Victim)->second);
  RegUnits Avoid = loopLocalClobbers(S, avoidUnits(S, Victim));
  auto IsRefuge = [&](MCPhysReg Reg) {
    return available(S.AssignedUnits, Reg) && !clobbered(Avoid, Reg);
  };
  if (Bank == NoClass || none_of(Regs.getMembers(Bank), IsRefuge) ||
      !tryPreserve(S, Victim, Before, /*Preferred=*/0, Bank))
    spillValue(S, Victim, Before);
  return VictimReg;
}

// What an eviction costs: the store in full, since it is paid once whatever
// comes next, and the restores per instruction of distance to the next use.
// The recreation of a constant is divided like a restore. A value that only
// waits for the return pays for the place where the function saves those. The
// distance divides without its loop exit penalties.
double Allocator::twoPartCost(RegAllocState &S, Value *V, int64_t Distance) {
  if (Distance < NoNextUse)
    Distance %= FlowInfo::LoopExitPenalty;
  double Divisor = double(std::max<int64_t>(Distance, 1));
  if (isRematerializable(V))
    return rematerializationCost(S, V) / Divisor;
  if (waitsForReturn(V))
    return callerValueCost(S, V);
  FlowSummary Ahead = S.NextUses.lookahead(*V);
  return 2.0 * (spillStoreCost(S, V) + Ahead.UseWeight / Divisor);
}

// Whether the function has to have set up its frame before Op.
static bool usesFrame(const Operation &Op) {
  if (Op.hasTrait(Trait::Call))
    return !Op.hasTrait(Trait::Terminator);
  ArrayRef<Property> Props(Op.Props, Op.Name->Fields.size());
  return any_of(Props, [](const Property &P) {
    return P.Address.HasAddress &&
           P.Address.Address.Reloc == Relocation::StackAddress;
  });
}

// Find the arguments of the entry that nothing reads but the edges into the
// exit: the caller's values in callee-saved registers. Before allocation, which
// makes the reads of other arguments read their copies.
void Allocator::findCallerValues() {
  for (Value *V : F.getEntry().Arguments)
    if (V->hasUses() && all_of(V->uses(), [](Operand &Use) {
          return Use.getEdge() && Use.getEdge()->Dest->Outs.empty();
        }))
      CallerValues.insert(V);
  if (CallerValues.empty())
    return;
  for (Block *B : F.Blocks)
    if (any_of(B->Operations,
               [](const Operation *Op) { return usesFrame(*Op); }))
      noteFrameUse(*B);
}

// Whether to turn out Waiting, a caller's value, rather than a value for which
// that costs Cost. Each time the other value may be the cheaper one, but its
// register is free only until its next use, and the caller's for good. So
// once the function has spent as much on others as the store and the reload
// of the caller's value cost, that one goes.
bool Allocator::paysForCallerValue(RegAllocState &S, Value *Waiting,
                                   double Cost) {
  SpentBesideCaller += Cost;
  if (SpentBesideCaller < callerValueCost(S, Waiting))
    return false;
  SpentBesideCaller = 0.0;
  return true;
}

// How often the hottest block that writes Reg while V lives runs: there V has
// to leave the register. Infinite if there is none.
double Allocator::clobberWeight(RegAllocState &S, Value *V, unsigned Reg) {
  auto Clobbers = [&](unsigned Number) {
    return clobbered(BlockClobbers[Number], Reg);
  };
  if (Clobbers(S.B.Number))
    return weight(S.B);
  double Weight = 0.0;
  Live->forEachLiveIn(*V, [&](unsigned Number) {
    if (Clobbers(Number))
      Weight = std::max(Weight, weight(Number));
  });
  // Otherwise a value that V is passed on to meets the write.
  return Weight ? Weight : HUGE_VAL;
}

// A register of Class, spilling someone out of one if needed. Distance is
// how far the next use of Placed, which takes it, is.
unsigned Allocator::takeRegister(RegAllocState &S, unsigned Class,
                                 Operation &Before, const SortedValueSet &Keep,
                                 const RegUnits &AvoidUnits, int64_t Distance,
                                 const Loop *L, Value *Placed) {
  unsigned Available =
      availableFromClass(S.AssignedUnits, Class, AvoidUnits, getCheaper(Class));
  if (Available && !clobbered(AvoidUnits, Available))
    return Available;
  if (AvoidUnits.any()) {
    // Only registers that are clobbered later are free. Evicting a value that
    // is needed later out of one it may keep pays for itself once and leaves
    // this value in a register throughout, unless saving this one where it is
    // clobbered is colder.
    double MaxCost = Available && Placed
                         ? 4.0 * clobberWeight(S, Placed, Available)
                         : HUGE_VAL;
    if (unsigned Reg = evictRegister(S, Class, Before, Keep, AvoidUnits,
                                     Distance, L, MaxCost))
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
// free registers are candidates, those of its class or of Class. The operands
// of Before keep their locations; later uses find the copy through the current
// value.
bool Allocator::tryPreserve(RegAllocState &S, Value *Original,
                            Operation &Before, unsigned Preferred,
                            unsigned Class) {
  // The function saves the caller's values in memory.
  if (isRematerializable(Original) || waitsForReturn(Original))
    return false;
  Value *Current = S.Current.find(Original)->second;
  if (Class == NoClass)
    Class = Target.getCopyClass(*Current);
  if (Class == NoClass ||
      Target.CopyCost * weight(S.B) >= spillRestoreCost(S, Original))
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
    RegUnits AvoidUnits = avoidUnits(S, Original);
    Reg = availableFromClass(Forbidden | S.AssignedUnits, Class, AvoidUnits,
                             getCheaper(Class));
    // A register that a call ahead overwrites would take another copy.
    if (Reg ? clobbered(AvoidUnits, Reg) && CallsAhead.contains(&S.B)
            : Before.hasTrait(Trait::Call))
      if (unsigned Saved = exchangeEntryValue(
              S, Before, Class, Forbidden | (Reg ? AvoidUnits : RegUnits()),
              spillStoreCost(S, Original) + laterReloads(S, Original, Before) -
                  Target.CopyCost * weight(S.B)))
        Reg = Saved;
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

// A register of Class that calls preserve, made by spilling the caller's value
// that waits in it for the return, if the store of that and its restore on the
// way out cost no more than Benefit, what a value saves that lives there: its
// own store and a reload after each call that it is read after. The cheapest
// register goes.
unsigned Allocator::exchangeEntryValue(RegAllocState &S, Operation &Before,
                                       unsigned Class,
                                       const RegUnits &Forbidden,
                                       double Benefit) {
  Value *Cheapest = nullptr;
  unsigned Result = 0;
  for (MCPhysReg Reg : Regs.getMembers(Class)) {
    if (clobbered(Forbidden, Reg))
      continue;
    Value *Victim = registerOccupant(S, Reg);
    if (!Victim || !waitsForReturn(Victim))
      continue;
    if (!available(S.AssignedUnits & ~units(S.Register.find(Victim)->second),
                   Reg))
      continue;
    double Cost = callerValueCost(S, Victim);
    if (Cost < Benefit || (!Cheapest && Cost == Benefit)) {
      Benefit = Cost;
      Cheapest = Victim;
      Result = Reg;
    }
  }
  if (Cheapest)
    spillValue(S, Cheapest, Before);
  return Result;
}

// Where code that is to run once for B goes: in front of every loop.
Block &Allocator::aboveLoops(Block &B) {
  const Loop *L = getLoop(B);
  if (L->Depth == 0)
    return B;
  while (L->Parent && L->Parent->Depth > 0)
    L = L->Parent;
  Block *Header = L->getHeader();
  auto *Above = Dominators.getNode(Header)->getIDom();
  return Above ? *Above->getBlock() : *Header;
}

void Allocator::noteCallerValueSpill(Block &B, Value *V) {
  SavedCallerValues.insert(V);
  noteFrameUse(B);
}

// The function saves the caller's values where it sets up its frame.
void Allocator::noteFrameUse(Block &B) {
  SaveRegion = &aboveLoops(
      SaveRegion ? *Dominators.findNearestCommonDominator(SaveRegion, &B) : B);
}

// The instructions that save the caller's values that were turned out, and
// Added.
unsigned Allocator::countSaves(Value *Added) const {
  if (Target.CallerValuesPerSave == 1)
    return SavedCallerValues.size() +
           (Added && !SavedCallerValues.contains(Added));
  SmallVector<const Value *, 16> Saved(SavedCallerValues.begin(),
                                       SavedCallerValues.end());
  if (Added && !SavedCallerValues.contains(Added))
    Saved.push_back(Added);
  unsigned Count = 0;
  SmallDenseMap<unsigned, unsigned, 4> InBank;
  for (const Value *V : Saved) {
    unsigned Partner = Target.SavedTogether.lookup(V->Type.Reg);
    if (!Partner)
      ++InBank[Target.getWidestCopyClass(*V)];
    else if (V->Type.Reg < Partner || none_of(
                                          Saved,
                                          [&](const Value *Other) {
                                            return Other->Type.Reg == Partner;
                                          }))
      ++Count;
  }
  for (auto &[Bank, Values] : InBank)
    Count += divideCeil(Values, Target.CallerValuesPerSave);
  return Count;
}

// What turning out the caller's value V here costs: its store and its reload.
// Where one instruction saves several, the first pays for its share, and the
// others come free. The function saves all of them in one place, so if that
// has to move up for this one, the others cost more as well.
double Allocator::callerValueCost(RegAllocState &S, Value *V) {
  unsigned Saves = countSaves();
  Block &Region = aboveLoops(
      SaveRegion ? *Dominators.findNearestCommonDominator(SaveRegion, &S.B)
                 : S.B);
  double Cost = 0.0;
  if (SaveRegion)
    Cost = Saves * (weight(Region) - weight(*SaveRegion));
  if (countSaves(V) > Saves)
    Cost += weight(Region) / Target.CallerValuesPerSave;
  return 2.0 * std::max(0.0, Cost);
}

// What reloads of V cost from Op on, which is a call or defines V, if V is only
// in memory behind each call: one serves the reads up to the next call.
double Allocator::laterReloads(RegAllocState &S, Value *V, Operation &Op) {
  V = origin(V);
  int Position = Positions.lookup(&Op);
  if (Position < 0)
    return 0.0;
  ArrayRef<unsigned> Calls = CallsOf[S.B.Number];
  const DenseMap<unsigned, FutureReloads> &Entries = entryReloads(V);
  return Calls.empty() || Calls.back() < unsigned(Position)
             ? successorReloads(S.B, /*InRegister=*/true, Entries)
             : reloadsBehindCalls(S.B, V, Position, Entries);
}

// What the reloads of V cost behind the calls of B at Position or later, of
// which there is at least one, and from there on.
double Allocator::reloadsBehindCalls(
    Block &B, Value *V, unsigned Position,
    const DenseMap<unsigned, FutureReloads> &Entries) {
  ArrayRef<unsigned> Calls = CallsOf[B.Number];
  ArrayRef<Read> ReadsOfV = Reads.lookup(V);
  double Total = 0.0;
  // An operand of the next call is read in front of it.
  for (unsigned I = Calls.size(); I-- != 0 && Calls[I] >= Position;) {
    bool IsLast = I + 1 == Calls.size();
    double Cost = 0.0;
    for (const Read &R : ReadsOfV)
      if (R.B == &B && R.Position > Calls[I] &&
          (IsLast || R.Position <= Calls[I + 1]))
        Cost += R.ReloadCost;
    Total += std::min(Cost, 1.0) * weight(B);
    if (IsLast)
      Total += successorReloads(B, /*InRegister=*/Cost != 0.0, Entries);
  }
  return Total;
}

// What the reloads behind B cost, where the value is in a register at the end
// of B or in memory only.
double
Allocator::successorReloads(Block &B, bool InRegister,
                            const DenseMap<unsigned, FutureReloads> &Entries) {
  double Result = 0.0;
  for (BlockEdge *Edge : B.Outs) {
    FutureReloads Behind = Entries.lookup(Edge->Dest->Number);
    double Reloads = InRegister ? Behind.InRegister : Behind.InMemory;
    double DestWeight = weight(*Edge->Dest);
    if (Reloads != 0 && DestWeight > 0)
      Result += Reloads * (edgeWeight(*Edge) / DestWeight);
  }
  return Result;
}

// What the reloads of V cost from the entry of each block on that it is live
// into. Edges read it in its slot.
const DenseMap<unsigned, Allocator::FutureReloads> &
Allocator::entryReloads(Value *V) {
  auto [It, New] = EntryReloads.try_emplace(V);
  DenseMap<unsigned, FutureReloads> &Entries = It->second;
  if (!New)
    return Entries;
  SmallVector<unsigned, 16> Order;
  Live->forEachLiveIn(*V, [&](unsigned Number) {
    if (PostorderOf[Number] != ~0u)
      Order.push_back(PostorderOf[Number]);
  });
  sort(Order);
  // Of the reads in front of any call.
  DenseMap<Block *, double> First;
  for (const Read &R : Reads.lookup(V)) {
    ArrayRef<unsigned> Calls = CallsOf[R.B->Number];
    if (Calls.empty() || R.Position <= Calls.front())
      First[R.B] += R.ReloadCost;
  }
  // The costs converge only in the limit around a loop; a few rounds are close.
  constexpr unsigned Rounds = 4;
  for (unsigned Round = 0; Round != Rounds; ++Round) {
    bool Changed = false;
    for (unsigned Index : Order) {
      Block &B = *Postorder[Index];
      double Cost = std::min(First.lookup(&B), 1.0) * weight(B);
      FutureReloads New;
      if (!CallsOf[B.Number].empty())
        New.InMemory = New.InRegister = reloadsBehindCalls(B, V, 0, Entries);
      else
        New = {successorReloads(B, /*InRegister=*/Cost != 0.0, Entries),
               successorReloads(B, /*InRegister=*/true, Entries)};
      New.InMemory += Cost;
      FutureReloads &Old = Entries[B.Number];
      Changed |= New.InMemory - Old.InMemory > 1e-2 * New.InMemory ||
                 New.InRegister - Old.InRegister > 1e-2 * New.InRegister;
      Old = New;
    }
    if (!Changed)
      break;
  }
  return Entries;
}

// For the exchange at calls: find the calls, what a reload for each read costs
// and the blocks that a call follows.
void Allocator::findCalls() {
  Positions = IdMap<int>(F.getNumOperationIds(), -1);
  CallsOf.resize(F.getNumBlockNumbers());
  std::vector<Block *> Pending;
  for (Block *B : F.Blocks) {
    for (unsigned I = 0, E = B->Operations.size(); I != E; ++I) {
      Positions[B->Operations[I]] = I;
      if (B->Operations[I]->hasTrait(Trait::Call))
        CallsOf[B->Number].push_back(I);
    }
    if (!CallsOf[B->Number].empty()) {
      CallsAhead.insert(B);
      Pending.push_back(B);
    }
  }
  if (Pending.empty())
    return;
  while (!Pending.empty()) {
    Block *B = Pending.back();
    Pending.pop_back();
    for (BlockEdge *Edge : B->Ins)
      if (CallsAhead.insert(Edge->Source).second)
        Pending.push_back(Edge->Source);
  }
  Reads.reset(F.getNumValueIds());
  for (Block *B : F.Blocks)
    for (unsigned I = 0, E = B->Operations.size(); I != E; ++I) {
      Operation *Op = B->Operations[I];
      for (Operand *O : Op->Operands) {
        if (!O->get()->Type.isRegister())
          continue;
        // The reload for any other read takes the place of a copy or becomes
        // part of the operation, but it is a load all the same.
        bool NeedsRegister = O->C.Kind == Constraint::RegClass &&
                             O->C.TiedTo < 0 &&
                             !Target.foldsReload(*Op, O->Number);
        Reads[O->get()].push_back({B, I, NeedsRegister ? 1.0 : 0.5});
      }
    }
  Postorder.assign(ReversePostOrder.rbegin(), ReversePostOrder.rend());
  PostorderOf.assign(F.getNumBlockNumbers(), ~0u);
  for (unsigned I = 0, E = Postorder.size(); I != E; ++I)
    PostorderOf[Postorder[I]->Number] = I;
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
  if (V->hasUses() || Live->isLiveOut(S.B, *V))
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
