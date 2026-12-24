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
  auto First =
      std::lower_bound(Positions.begin() + Begin[V.Id], Last, L.Begin);
  return First != Last && *First < L.End;
}

bool BlockReads::isReadAt(const Value &V, unsigned Position) const {
  return V.Id + 1 < Begin.size() &&
         std::binary_search(Positions.begin() + Begin[V.Id],
                            Positions.begin() + Begin[V.Id + 1], Position);
}

void Allocator::collectReads() {
  std::vector<std::pair<const Value *, unsigned>> Reads;
  ArrayRef<Block *> Blocks = Loops->getBlocks(Loops->getRoot());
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
  LoopClobbers.assign(Loops->getNumLoops(), RegUnits());
  LoopPressure.assign(Loops->getNumLoops(), {});
  BlockClobbers.assign(F.getNumBlockNumbers(), {});
  for (Loop *L : reverse(Order)) {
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
      auto &[Known, InBlock] = BlockClobbers[B->Number];
      Known = B;
      for (Operation *Op : B->Operations)
        InBlock |= operationClobbers(*Op);
      Clobbers |= InBlock;
      if (Peak.empty())
        continue;
      ArrayRef<PressurePeak> Demand = Pressure->Blocks.find(B)->second;
      for (unsigned Bank = 0, E = Peak.size(); Bank != E; ++Bank)
        Peak[Bank] = std::max(Peak[Bank], Demand[Bank].Count);
    }
  }
  if (Order.size() == 1)
    return;
  collectReads();
  // Inner loops first: the first loop of a value is the innermost around it.
  for (Loop *L : reverse(Order)) {
    if (L->Depth == 0)
      continue;
    Block *Header = L->getHeader();
    for (Value *V : Live->getLiveIn(*Header)) {
      if (!isRematerializable(V) || Loops->contains(*L, *V->getBlock()))
        continue;
      if (readsInPlace(V, L))
        LoopRematerialization[V][L] = weight(*Header);
    }
  }
}

// Whether swapping operands of the reader of Use, which is tied, ties a value
// computed in L instead.
bool Allocator::tiesOtherOperand(const Operand &Use, Loop *L) {
  Operation &Reader = *Use.getOperation();
  SmallVector<Commutation, 2> Swaps;
  Target.getCommutations(Reader, Swaps);
  return any_of(Swaps, [&](const Commutation &Swap) {
    if (Swap.Index0 != Use.Number && Swap.Index1 != Use.Number)
      return false;
    unsigned Other = Swap.Index0 == Use.Number ? Swap.Index1 : Swap.Index0;
    Value *V = Reader.Operands[Other]->get();
    return V != Use.get() && !isRematerializable(V) &&
           Loops->contains(*L, *V->getBlock());
  });
}

// Whether L reads V where it could use its register as it is. A read in a
// fixed register, a tied one and an edge operand need a copy anyway, but for
// a tied read that can swap with a value of the loop, or of a value whose copy
// is cheaper than its recreation where the peak demand of the loop leaves its
// bank a register.
bool Allocator::readsInPlace(Value *V, Loop *L) {
  bool Cheaper = Target.isCopyCheaper(*V) && hasRoom(V, L);
  for (Operand &Use : V->uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader || !Loops->contains(*L, *Reader->Parent))
      continue;
    if (Use.C.Kind == Constraint::RegClass &&
        (Use.C.TiedTo < 0 || Cheaper || tiesOtherOperand(Use, L)))
      return true;
  }
  return false;
}

// Whether the registers of the bank of V hold the peak demand of L but for
// the values that live through the outermost loop around it unread.
bool Allocator::hasRoom(Value *V, Loop *L) {
  ArrayRef<unsigned> Peak = LoopPressure[L->Number];
  if (Peak.empty())
    return false;
  Loop *Outermost = L;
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
      if (&S.B == V->getBlock() || Loops->contains(*L, S.B))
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
// used further away than that go, and only for a work of MaxCost at most.
unsigned Allocator::evictRegister(RegAllocState &S, unsigned Class,
                                  Operation &Before, const SortedValueSet &Keep,
                                  const RegUnits &AvoidUnits,
                                  int64_t FartherThan, Loop *L,
                                  double MaxCost) {
  Value *Victim = nullptr, *Waiting = nullptr;
  unsigned VictimReg = 0, WaitingReg = 0;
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
    if (!Waiting && waitsForReturn(Occupant)) {
      Waiting = Occupant;
      WaitingReg = Reg;
    }
    bool Dormant = L && L->Depth > 0 &&
                   !ReadsBefore.isReadIn(*Occupant, *L) &&
                   !is_contained(DemotedArguments, Occupant) &&
                   !Loops->contains(*L, *Occupant->getBlock());
    double Cost = Doomed ? 0.0 : twoPartCost(S, Occupant, Distance);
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
    return Number < BlockClobbers.size() &&
           clobbered(BlockClobbers[Number].second, Reg);
  };
  if (Clobbers(S.B.Number))
    return weight(S.B);
  double Weight = 0.0;
  Live->forEachLiveIn(*V, [&](unsigned Number) {
    if (Clobbers(Number))
      Weight = std::max(Weight, weight(*BlockClobbers[Number].first));
  });
  // Otherwise a value that V is passed on to meets the write.
  return Weight ? Weight : HUGE_VAL;
}

// A register of Class, spilling someone out of one if needed. Distance is
// how far the next use of Placed, which takes it, is.
unsigned Allocator::takeRegister(RegAllocState &S, unsigned Class,
                                 Operation &Before, const SortedValueSet &Keep,
                                 const RegUnits &AvoidUnits, int64_t Distance,
                                 Loop *L, Value *Placed) {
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
    if (!Reg && CallPositions.lookup(&Before) >= 0)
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
    if (CopyWeight + callerValueCost(S, Victim) <= Benefit) {
      spillValue(S, Victim, Before);
      return Reg;
    }
  }
  return 0;
}

// Where code that is to run once for B goes: in front of every loop.
Block &Allocator::aboveLoops(Block &B) {
  Loop *L = getLoop(B);
  if (L->Depth == 0)
    return B;
  while (L->Parent && L->Parent->Depth > 0)
    L = L->Parent;
  Block *Header = L->getHeader();
  auto *Above = Dominators->getNode(Header)->getIDom();
  return Above ? *Above->getBlock() : *Header;
}

void Allocator::noteCallerValueSpill(Block &B, Value *V) {
  SavedCallerValues.insert(V);
  noteFrameUse(B);
}

// The function saves the caller's values where it sets up its frame.
void Allocator::noteFrameUse(Block &B) {
  SaveRegion = &aboveLoops(
      SaveRegion ? *Dominators->findNearestCommonDominator(SaveRegion, &B) : B);
}

// What turning out the caller's value V here costs: its store and its reload.
// The function saves all of them in one place, so if that has to move up for
// this one, the others cost more as well.
double Allocator::callerValueCost(RegAllocState &S, Value *V) {
  unsigned Count = SavedCallerValues.size();
  double Before = SaveRegion ? Count * weight(*SaveRegion) : 0.0;
  Block &Region = aboveLoops(
      SaveRegion ? *Dominators->findNearestCommonDominator(SaveRegion, &S.B)
                 : S.B);
  Count += !SavedCallerValues.contains(V);
  return 2.0 * std::max(0.0, Count * weight(Region) - Before);
}

// What reloads of V after the calls from Before on in its block cost: each
// serves the reads up to the next call, and the last one those in the blocks
// behind.
double Allocator::laterCallReloads(RegAllocState &S, Value *V,
                                   Operation &Before) {
  unsigned Position = CallPositions.lookup(&Before);
  V = origin(V);
  ArrayRef<unsigned> Calls = CallsOf[S.B.Number];
  double Total = 0.0;
  // From the last call back; an operand of the next call is read in front of
  // it.
  auto &ReadsOfV = Reads.lookup(V);
  for (unsigned I = Calls.size(); I-- != 0 && Calls[I] >= Position;) {
    bool IsLast = I + 1 == Calls.size();
    double Cost = 0.0;
    for (const Read &R : ReadsOfV)
      if (R.B == &S.B && R.Position > Calls[I] &&
          (IsLast || R.Position <= Calls[I + 1]))
        Cost += R.ReloadCost;
    if (Cost != 0.0)
      Total += std::min(Cost, 1.0) * weight(S.B);
    else if (IsLast && Live->isLiveOut(S.B, *V))
      Total += successorReloads(S.B, entryReloads(V));
  }
  return Total;
}

// What reloads at the end of B run for reads behind it, given those at the
// entry of each block.
double
Allocator::successorReloads(Block &B,
                            const DenseMap<unsigned, double> &Entries) {
  double Result = 0.0;
  for (BlockEdge *Edge : B.Outs) {
    double Reloads = Entries.lookup(Edge->Dest->Number);
    double DestWeight = weight(*Edge->Dest);
    if (Reloads != 0 && DestWeight > 0)
      Result += Reloads * (edgeWeight(*Edge) / DestWeight);
  }
  return std::min(Result, weight(B));
}

// What a reload of V at the entry of each block it is live into costs, for the
// reads in front of any call. Edges read it in its slot.
const DenseMap<unsigned, double> &Allocator::entryReloads(Value *V) {
  auto [It, New] = EntryReloads.try_emplace(V);
  DenseMap<unsigned, double> &Entries = It->second;
  if (!New)
    return Entries;
  struct LiveBlock {
    unsigned Order;
    // Of a read in front of any call; without one, of what lies behind.
    std::optional<double> Local;
  };
  SmallVector<LiveBlock, 16> Blocks;
  Live->forEachLiveIn(*V, [&](unsigned Number) {
    if (PostorderOf[Number] != ~0u)
      Blocks.push_back({PostorderOf[Number], std::nullopt});
  });
  sort(Blocks, [](const LiveBlock &A, const LiveBlock &B) {
    return A.Order < B.Order;
  });
  DenseMap<Block *, double> Costs;
  for (const Read &R : Reads.lookup(V)) {
    ArrayRef<unsigned> Calls = CallsOf[R.B->Number];
    if (Calls.empty() || R.Position <= Calls.front())
      Costs[R.B] += R.ReloadCost;
  }
  for (LiveBlock &L : Blocks) {
    Block *B = Postorder[L.Order];
    if (double Cost = Costs.lookup(B))
      L.Local = std::min(Cost, 1.0) * weight(*B);
    else if (!CallsOf[B->Number].empty())
      L.Local = 0.0;
  }
  // The weights converge only in the limit around a loop.
  constexpr unsigned Rounds = 16;
  for (unsigned Round = 0; Round != Rounds; ++Round) {
    bool Changed = false;
    for (const LiveBlock &L : Blocks) {
      Block *B = Postorder[L.Order];
      double Reloads = L.Local ? *L.Local : successorReloads(*B, Entries);
      double &Old = Entries[B->Number];
      Changed |= std::abs(Reloads - Old) > 1e-6 * (1.0 + Reloads);
      Old = Reloads;
    }
    if (!Changed)
      break;
  }
  return Entries;
}

// For the exchange at calls: find the calls, what a reload for each read costs
// and the blocks that a call follows.
void Allocator::findCalls() {
  Dominators = std::make_unique<DomTree>();
  computeDominatorTree(*Dominators, F);
  CallPositions = IdMap<int>(F.getNumOperationIds(), -1);
  CallsOf.resize(F.getNumBlockNumbers());
  std::vector<Block *> Pending;
  for (Block *B : F.Blocks) {
    for (unsigned I = 0, E = B->Operations.size(); I != E; ++I)
      if (B->Operations[I]->hasTrait(Trait::Call)) {
        CallPositions[B->Operations[I]] = I;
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
  Postorder = cfgRPO(F);
  std::reverse(Postorder.begin(), Postorder.end());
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
