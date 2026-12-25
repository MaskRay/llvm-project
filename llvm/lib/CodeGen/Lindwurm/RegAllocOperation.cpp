//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation of one operation: its fixed and tied operands get
// their registers first, then the operands of a class, then the results.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"
#include "llvm/ADT/SmallBitVector.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isRegisterOperand(const Constraint &C) {
  return C.Kind == Constraint::RegClass || C.Kind == Constraint::FixedReg;
}

// Pin the operands in fixed registers and the tied operands.
void Allocator::pinFixedAndTied(
    RegAllocState &S, Operation &Op, unsigned NumConstraints, SortedValueSet &Pinned,
    const SmallMapVector<unsigned, unsigned, 2> &EarlyFixedTies) {
  ArrayRef<Operand *> Operands = Op.Operands;
  RegUnits FixedUnits, ExclusiveUnits;
  SmallVector<unsigned, 8> Indices;
  // The homes of early ties come before the registers of ties of a class
  // that read the same value.
  for (auto &[Index, Reg] : EarlyFixedTies) {
    ExclusiveUnits |= units(Reg);
    Indices.push_back(Index);
  }
  for (unsigned Index = 0; Index != NumConstraints; ++Index)
    if (!EarlyFixedTies.contains(Index))
      Indices.push_back(Index);
  // The operands placed already, which read the copies made for them.
  SmallBitVector Placed(Operands.size());
  for (unsigned Index : Indices) {
    Operand &O = *Operands[Index];
    const Constraint &C = O.C;
    if (!isRegisterOperand(C))
      continue;
    Placed.set(Index);
    Value *OperandValue = O.get();
    // Left to the pass that places a tied result.
    if (isArbitrary(OperandValue))
      continue;
    auto [CurrentValue, CurrentReg] = remapOperand(S, O);

    if (C.Kind == Constraint::FixedReg) {
      unsigned Expected = C.Reg;
      if (CurrentReg == Expected) {
        FixedUnits |= units(Expected);
        continue;
      }
      if (!available(S.AssignedUnits, Expected)) {
        if (isModeled(Expected))
          continue;
        // Fixed inputs form a parallel assignment. Preserve a source that
        // occupies the destination of another input; its operand remaps or
        // reloads it when its turn comes.
        SmallVector<Value *, 2> Occupants;
        for (Value *Occupant : registerOccupants(S, Expected))
          if (Pinned.contains(Occupant))
            Occupants.push_back(Occupant);
        sort(Occupants, [&](Value *A, Value *B) {
          return ValueOrder.lookup(A) < ValueOrder.lookup(B);
        });
        for (Value *Occupant : Occupants)
          if (!tryPreserve(S, Occupant, Op))
            spillValue(S, Occupant, Op);
        displaceRegister(S, Expected, Op);
        assert(available(S.AssignedUnits, Expected));
      }
      if (!CurrentReg) {
        Value *Reloaded = restoreValue(S, origin(OperandValue), Op, Expected);
        O.set(Reloaded);
        FixedUnits |= units(Expected);
        continue;
      }
      Value *Copy = copyValue(S, CurrentValue, Op);
      if (O.LastUse) {
        Operand *Remaining = nullptr;
        for (Operand *Other : Operands)
          if (Other != &O &&
              (Other->get() == CurrentValue ||
               (!Placed.test(Other->Number) && isRegisterOperand(Other->C) &&
                origin(Other->get()) == origin(CurrentValue))))
            Remaining = Other;
        // Another operand may read the original, in place or later: it dies
        // at the instruction, not at this copy.
        if (Remaining)
          Remaining->LastUse = true;
        else
          freeRegister(S, CurrentValue, CurrentReg);
      }
      O.set(Copy);
      assignRegister(S, Copy, Expected);
      // A value of its own, which a later operand's reload must not turn out.
      Pinned.insert(Copy);
      O.LastUse = true;
      FixedUnits |= units(Expected);
      continue;
    }

    if (C.TiedTo < 0)
      continue;
    bool LastUse = O.LastUse;
    Value *TiedResult = Op.Results[C.TiedTo];
    const Constraint &Tied = TiedResult->Type;
    assert(Tied.Kind == Constraint::RegClass);
    // The tied result inherits the register of this operand, so a result
    // living across a call constrains where the operand may be.
    RegUnits TiedAvoidUnits =
        avoidUnits(S, TiedResult) | tiedChainAvoidUnits(S, TiedResult);
    RegUnits LocalAvoidUnits = loopLocalClobbers(S, TiedAvoidUnits);
    auto [DesiredReg, DesiredWeight] = desire(S, TiedResult);
    if (DesiredReg && clobbered(LocalAvoidUnits, DesiredReg))
      DesiredReg = 0;
    // Commute when the register of the other operand suits the tied result
    // better: it holds the desired register, or it dies here and can be
    // overwritten where this operand would need a copy. Also when this
    // operand lives on and the other is a constant in no register, or a
    // value that dies here and is only in its slot: restored into the
    // register of the result, it needs no copy.
    bool Commuted = false, Rebuilt = false;
    for (const Commutation &Swap :
         commutations(S, Op, Index, DesiredReg)) {
      unsigned Other;
      if (Swap.Index0 == Index)
        Other = Swap.Index1;
      else if (Swap.Index1 == Index)
        Other = Swap.Index0;
      else
        continue;
      Operand &OtherOperand = *Operands[Other];
      Value *OtherValue = OtherOperand.get();
      Value *OtherCurrent = currentValue(S, OtherValue);
      unsigned OtherReg = OtherCurrent ? OtherCurrent->Type.Reg : 0;
      // Both operands the same value: there is nothing to swap.
      if (origin(OtherValue) == origin(OperandValue))
        continue;
      bool OtherLastUse = OtherOperand.LastUse;
      if (OtherLastUse &&
          (OtherReg == DesiredReg ||
           (!(LastUse && tieCoalesces(S, Tied, LocalAvoidUnits, CurrentReg,
                                      DesiredReg, DesiredWeight)) &&
            tieCoalesces(S, Tied, LocalAvoidUnits, OtherReg, DesiredReg,
                         DesiredWeight)))) {
        Target.commute(Op, Swap);
        if (!LastUse) {
          OtherOperand.LastUse = false;
          O.LastUse = true;
        }
        Commuted = true;
        break;
      }
      if (!LastUse && CurrentReg && !OtherReg && !isArbitrary(OtherValue) &&
          isRematerializable(origin(OtherValue))) {
        Target.commute(Op, Swap);
        // Last uses mark operands: that of the constant moves with it, and
        // the value now read in place keeps its register while that of the
        // result is chosen.
        if (OtherLastUse) {
          OtherOperand.LastUse = false;
          O.LastUse = true;
        }
        Pinned.insert(CurrentValue);
        Rebuilt = true;
        break;
      }
      if (!LastUse && OtherLastUse && CurrentReg && !OtherCurrent &&
          !isArbitrary(OtherValue) && !isRematerializable(origin(OtherValue))) {
        Target.commute(Op, Swap);
        OtherOperand.LastUse = false;
        O.LastUse = true;
        Pinned.insert(CurrentValue);
        Rebuilt = true;
        break;
      }
    }
    if (Commuted)
      continue;
    // Other operands that read the same value. An early-clobber result
    // overwrites its register before they are read, so they need the value
    // elsewhere: the tied operand takes a copy.
    SmallVector<Operand *, 2> Shared;
    for (Operand *Other : Operands.take_front(NumConstraints))
      if (Other != &O && isRegisterOperand(Other->C) &&
          origin(Other->get()) == origin(OperandValue))
        Shared.push_back(Other);
    if (Tied.EarlyClobber && !Shared.empty() && LastUse) {
      O.LastUse = false;
      Shared.back()->LastUse = true;
      LastUse = false;
    }
    if (Rebuilt) {
      OperandValue = O.get();
      std::tie(CurrentValue, CurrentReg) = remapOperand(S, O);
      assert(!CurrentReg);
    }

    // The result takes the register of the operand over as it is.
    if (LastUse && (!CurrentReg || !clobbered(ExclusiveUnits, CurrentReg)) &&
        tieCoalesces(S, Tied, LocalAvoidUnits, CurrentReg, DesiredReg,
                     DesiredWeight))
      continue;

    if (!CurrentReg && (narrower(origin(OperandValue), Tied.Class) ||
                        (Tied.EarlyClobber && !Shared.empty()))) {
      // The operand reads a part of the value: restored whole first, it
      // gives the tied register a copy of that part. Or other operands read
      // the value too and the result is written before they are read: it is
      // restored for them and copied for the tie.
      Value *Original = origin(OperandValue);
      assert(Original->Type.Kind == Constraint::RegClass);
      unsigned ReloadReg = takeRegister(
          S, reloadClass(Original, Original->Type.Class), Op, Pinned);
      CurrentValue = restoreValue(S, Original, Op, ReloadReg);
      CurrentReg = ReloadReg;
      O.set(CurrentValue);
      Pinned.insert(CurrentValue);
    }

    unsigned CopyToReg = 0;
    // An operand placed already stays in its fixed register.
    if (DesiredReg && !clobbered(FixedUnits, DesiredReg)) {
      SortedValueSet Keep = Pinned;
      for (Operand *Other : Operands)
        Keep.insert(origin(Other->get()));
      claimDesired(S, Op, TiedResult, DesiredReg, Keep);
    }
    // The result is the next round of a loop argument that the loop reads
    // behind Op: one of the two needs a copy. If it is the old value, none is
    // left for the back edge.
    if (DesiredReg && DesiredReg == CurrentReg && !LastUse &&
        !available(S.AssignedUnits, DesiredReg) &&
        carriedBack(S, TiedResult, OperandValue) &&
        isReadBehind(S, OperandValue, Op))
      tryPreserve(S, origin(OperandValue), Op);
    if (DesiredReg && available(S.AssignedUnits, DesiredReg))
      CopyToReg = DesiredReg;
    if (!CopyToReg)
      CopyToReg = takeRegister(S, Tied.Class, Op, Pinned, TiedAvoidUnits,
                               nextUseDistance(S.NextUses, TiedResult),
                               /*L=*/nullptr, TiedResult);

    if (!CurrentReg) {
      // Only in memory: the reload lands in the register the tied result
      // wants, and no copy is needed.
      Value *Reloaded = restoreValue(S, origin(OperandValue), Op, CopyToReg);
      O.set(Reloaded);
      O.LastUse = true;
      continue;
    }
    Value *Copy = copyValue(S, CurrentValue, Op, Tied.Class);
    if (LastUse && !Shared.empty()) {
      // The value dies at the instruction, which still reads it through
      // another operand, not at this copy.
      O.LastUse = false;
      Shared.back()->LastUse = true;
    } else if (LastUse) {
      freeRegister(S, CurrentValue, CurrentReg);
    }
    O.set(Copy);
    readCopyWhole(O, Copy);
    assignRegister(S, Copy, CopyToReg);
    O.LastUse = true;
  }
}

// Place the result tied to an operand that reads an arbitrary value, which
// has no register: as if the operation made the result from nothing.
void Allocator::placeArbitraryTie(RegAllocState &S, Operation &Op,
                                  Value *Result, SortedValueSet &Pinned) {
  RegUnits AvoidUnits = avoidUnits(S, Result);
  unsigned Reg = desiredRegister(S, Result);
  if (!Reg || clobbered(AvoidUnits, Reg) || !available(S.AssignedUnits, Reg))
    Reg = takeRegister(S, Result->Type.Class, Op, Pinned, AvoidUnits,
                       nextUseDistance(S.NextUses, Result));
  assignRegister(S, Result, Reg);
  Pinned.insert(Result);
}

// Resolve the remaining operands. The operation reads all its operands at
// once, so a register that a last use gives up is not free until every
// operand is in place; a tied operand passes its register straight to the
// result. Returns the dying operands with the registers they gave up, in
// operand order, for the results to prefer; with KeepDying the caller frees
// them.
std::vector<std::pair<Value *, unsigned>> Allocator::resolveOperands(
    RegAllocState &S, Operation &Op, unsigned NumConstraints, SortedValueSet &Pinned, bool KeepDying, const RegUnits &ExclusiveUnits) {
  ArrayRef<Operand *> Operands = Op.Operands;
  std::vector<std::pair<Value *, unsigned>> Dying;
  // Values whose register a tied operand at its last use passed to the
  // result, by origin: another operand that reads the same value reads that
  // register before the operation writes it.
  SmallDenseMap<Value *, Value *, 2> HandedOver;
  for (unsigned Index = 0; Index != NumConstraints; ++Index) {
    Operand &O = *Operands[Index];
    const Constraint &C = O.C;
    Value *OperandValue = O.get();
    if (!HandedOver.empty() && C.Kind == Constraint::RegClass) {
      Value *Holder = HandedOver.lookup(origin(OperandValue));
      if (Holder && C.TiedTo < 0) {
        O.set(Holder);
        unsigned Reg = Holder->Type.Reg;
        assert(Reg);
        if (!Regs.contains(C.Class, Reg))
          Dying.push_back(copyIntoClass(S, Op, Operands, O, Holder, Reg,
                                        C.Class, Pinned, Dying));
        continue;
      }
    }
    if (isArbitrary(OperandValue)) {
      if (C.Kind == Constraint::RegClass && C.TiedTo >= 0)
        placeArbitraryTie(S, Op, Op.Results[C.TiedTo], Pinned);
      continue;
    }
    auto [CurrentValue, CurrentReg] = remapOperand(S, O);

    if (C.Kind == Constraint::FixedReg) {
      assert(CurrentReg == C.Reg);
      if (O.LastUse && !isModeled(CurrentReg))
        Dying.push_back({CurrentValue, CurrentReg});
      continue;
    }
    if (C.Kind != Constraint::RegClass)
      continue;

    unsigned Class = C.Class;
    if (!CurrentReg) {
      Value *Original = origin(OperandValue);
      unsigned ReloadReg =
          takeRegister(S, reloadClass(Original, Class), Op, Pinned);
      CurrentValue = restoreValue(S, Original, Op, ReloadReg);
      O.set(CurrentValue);
      CurrentReg = ReloadReg;
    } else if (!Regs.contains(Class, CurrentReg) ||
               clobbered(ExclusiveUnits, CurrentReg)) {
      std::tie(CurrentValue, CurrentReg) = copyIntoClass(
          S, Op, Operands, O, CurrentValue, CurrentReg, Class, Pinned, Dying);
    }

    if (C.TiedTo < 0) {
      if (O.LastUse && !isModeled(CurrentReg))
        Dying.push_back({CurrentValue, CurrentReg});
      continue;
    }
    Value *TiedResult = Op.Results[C.TiedTo];
    assert(TiedResult->Type.Kind == Constraint::RegClass);
    // The operand reads a part of its value: the tied result starts from a
    // copy of that part.
    if (narrower(origin(OperandValue), TiedResult->Type.Class))
      std::tie(CurrentValue, CurrentReg) =
          copyIntoClass(S, Op, Operands, O, CurrentValue, CurrentReg,
                        TiedResult->Type.Class, Pinned, Dying);
    if (O.LastUse) {
      freeRegister(S, CurrentValue, CurrentReg);
      HandedOver[origin(OperandValue)] = CurrentValue;
    }
    assignRegister(S, TiedResult, CurrentReg);
    Pinned.insert(TiedResult);
  }

  if (!KeepDying)
    for (auto &[V, Reg] : Dying)
      freeRegister(S, V, Reg);
  return Dying;
}

// Whether Result flows back into Dying, an argument of the header of the
// loop being allocated, through the block arguments of the loop: then it is
// the argument's next round, and taking its register saves the copy on the
// back edge.
bool Allocator::carriedBack(RegAllocState &S, Value *Result, Value *Dying) {
  const Loop *L = getLoop(S.B);
  Value *Argument = origin(Dying);
  if (L->Depth == 0 || Argument->Owner != L->getHeader())
    return false;
  SmallVector<Value *, 8> Pending = {Result};
  SortedValueSet Seen = {Result};
  while (!Pending.empty()) {
    Value *V = Pending.pop_back_val();
    for (Operand &Use : V->uses()) {
      BlockEdge *Edge = Use.getEdge();
      if (!Edge || !Loops.contains(*L, *Edge->Dest))
        continue;
      Value *TargetValue = Edge->Dest->Arguments[Use.Number];
      if (TargetValue == Argument)
        return true;
      if (!Seen.contains(TargetValue) && Seen.size() < 32) {
        Seen.insert(TargetValue);
        Pending.push_back(TargetValue);
      }
    }
  }
  return false;
}

// Whether an operation of the loop being allocated reads V behind Op, which is
// in the current block, or in another block.
bool Allocator::isReadBehind(RegAllocState &S, Value *V, Operation &Op) {
  const Loop *L = getLoop(S.B);
  return any_of(origin(V)->uses(), [&](Operand &Use) {
    Operation *Reader = Use.getOperation();
    if (!Reader || !Loops.contains(*L, *Reader->Parent))
      return false;
    return Reader->Parent != &S.B ||
           Flow->getPosition(*Reader) > Flow->getPosition(Op);
  });
}

void Allocator::findCarriedHomes(Block &B) {
  CarriedHomes.clear();
  if (getLoop(B)->Depth == 0)
    return;
  for (Operation *Op : B.Operations)
    for (Value *Next : Op->Results) {
      if (Next->Type.Kind != Constraint::RegClass)
        continue;
      for (Operand &Use : Next->uses()) {
        BlockEdge *Edge = Use.getEdge();
        if (!Edge || !isBackEdge(*Edge))
          continue;
        AllocState *Header = entryState(*Edge->Dest);
        if (unsigned Reg =
                Header ? Header->getRegister(Edge->Dest->Arguments[Use.Number])
                       : 0)
          CarriedHomes.push_back(
              {Next, std::max<int64_t>(Flow->getPosition(*Op), 0),
               units(Reg)});
      }
    }
}

// The homes of carried values that Result, which Op defines, would still be in
// where the next value to go there is defined.
RegUnits Allocator::homesTakenOver(RegAllocState &S, Operation &Op,
                                   Value *Result) {
  RegUnits Homes;
  if (CarriedHomes.empty())
    return Homes;
  auto PositionOf = [&](const Operation &At) {
    return std::max<int64_t>(Flow->getPosition(At), 0);
  };
  int64_t Start = PositionOf(Op), End = Start;
  for (const Operand &Use : Result->uses()) {
    const Operation *Reader = Use.getOperation();
    if (!Reader || Reader->Parent != &S.B) {
      End = std::numeric_limits<int64_t>::max();
      break;
    }
    End = std::max(End, PositionOf(*Reader));
  }
  for (const CarriedHome &Home : CarriedHomes)
    if (Home.Next != Result && Home.Position > Start && Home.Position < End)
      Homes |= Home.Units;
  return Homes;
}

// Move Carried, an old carried value that Op may read, to the register that
// Boundary, the entry of the loop that Edge leads back to, expects it in. The
// one that is there may be another such value and moves first: a loop can shift
// several values by a place on each round.
bool Allocator::moveHome(RegAllocState &S, Operation &Op, Value *Carried,
                         BlockEdge &Edge, AllocState &Boundary,
                         unsigned MaxDepth) {
  for (unsigned I = 0, E = Edge.Operands.size(); I != E; ++I) {
    if (origin(Edge.Operands[I]->get()) != Carried)
      continue;
    unsigned Home = Boundary.getRegister(Edge.Dest->Arguments[I]);
    if (!Home || clobbered(S.NextUses.lookahead(*Carried).MayClobber, Home))
      continue;
    if (!available(S.AssignedUnits, Home) && MaxDepth) {
      Value *Occupant = registerOccupant(S, Home);
      if (!Occupant || Occupant == Carried ||
          Occupant->getDefiningOperation() == &Op ||
          !moveHome(S, Op, Occupant, Edge, Boundary, MaxDepth - 1))
        continue;
    }
    if (tryPreserve(S, Carried, Op, Home))
      return true;
  }
  return false;
}

// Move an old carried value to its home before its successor is defined.
bool Allocator::moveCarriedValue(RegAllocState &S, Operation &Op, Value *Result,
                                 unsigned Reg) {
  constexpr unsigned MaxDepth = 3;
  if (getLoop(S.B)->Depth == 0)
    return false;
  Value *Occupant = registerOccupant(S, Reg);
  // Another result of Op is there to stay.
  if (!Occupant || Occupant->getDefiningOperation() == &Op)
    return false;
  for (Operand &Use : Result->uses()) {
    BlockEdge *Edge = Use.getEdge();
    if (!Edge)
      continue;
    Block &Dest = *Edge->Dest;
    const Loop *L = getLoop(Dest);
    if (L->Depth == 0 || L->getHeader() != &Dest ||
        !Loops.contains(*L, *Edge->Source))
      continue;
    AllocState *Boundary = entryState(Dest);
    if (!Boundary || Boundary->getRegister(Dest.Arguments[Use.Number]) != Reg)
      continue;
    if (edgeWeight(*Edge) < 0.5 * weight(S.B))
      continue;
    if (moveHome(S, Op, Occupant, *Edge, *Boundary, MaxDepth))
      return true;
  }
  return false;
}

// Empty the register Result wants where that costs nothing: an old carried
// value in it moves to its own header register, and occupants with a valid
// slot, or that a clobber evicts before their next use anyway, are
// displaced. With OperandsRead, where S.NextUses is behind the reads of Op,
// that goes for its operands as well.
void Allocator::claimDesired(RegAllocState &S, Operation &Op, Value *Result,
                             unsigned Reg, const SortedValueSet &Pinned,
                             bool OperandsRead) {
  if (available(S.AssignedUnits, Reg))
    return;
  moveCarriedValue(S, Op, Result, Reg);
  SmallVector<Value *, 2> Occupants = registerOccupants(S, Reg);
  if (Occupants.empty() || any_of(Occupants, [&](Value *V) {
        return Pinned.contains(V) &&
               !(OperandsRead && any_of(Op.Operands, [&](Operand *O) {
                   return origin(O->get()) == V;
                 }));
      }))
    return;
  if (all_of(Occupants, [&](Value *V) {
        return S.InMemory.contains(V) || doomed(S, V);
      }))
    displaceRegister(S, Reg, Op);
}

// Assign registers to results. A class result takes its wish if that
// register is free, then a register an operand of this operation just died
// in, then whatever is free.
void Allocator::assignResults(RegAllocState &S, Operation &Op,
                              ArrayRef<Value *> Results, SortedValueSet &Pinned,
                              ArrayRef<std::pair<Value *, unsigned>> Vacated) {
  for (Value *Result : Results) {
    const Constraint &Type = Result->Type;
    if (Type.Kind == Constraint::FixedReg) {
      unsigned Reg = Type.Reg;
      if (!available(S.AssignedUnits, Reg)) {
        if (isModeled(Reg))
          continue;
        // The operation overwrites the register anyway: who is in it has
        // to go. The store goes in front of the operation.
        displaceRegister(S, Reg, Op);
      }
      assignRegister(S, Result, Reg);
      // Not to be claimed by a class result of the operation behind it.
      Pinned.insert(Result);
      continue;
    }
    if (Type.Kind != Constraint::RegClass)
      continue;
    if (Type.TiedTo >= 0) {
      assert(Type.Reg && "tied result without a register");
      continue;
    }

    // A desired register that is clobbered while the value lives is ignored.
    RegUnits AvoidUnits =
        avoidUnits(S, Result) | tiedChainAvoidUnits(S, Result);
    unsigned DesiredReg = desiredRegister(S, Result);
    bool CanUseDesired =
        DesiredReg && !clobbered(loopLocalClobbers(S, AvoidUnits), DesiredReg);
    if (CanUseDesired) {
      FlowCursor AtOperation = S.NextUses;
      if (!Type.EarlyClobber)
        S.NextUses.passReads();
      claimDesired(S, Op, Result, DesiredReg, Pinned,
                   /*OperandsRead=*/!Type.EarlyClobber);
      S.NextUses = AtOperation;
    }
    AvoidUnits = fallbackClobbers(S, Result, Type.Class, AvoidUnits);
    unsigned Reg = 0;
    if (CanUseDesired && available(S.AssignedUnits, DesiredReg)) {
      Reg = DesiredReg;
    } else {
      auto Reuse = [&](const RegUnits &Homes) -> unsigned {
        for (auto &[VacatedValue, VacatedReg] : Vacated)
          if (Regs.contains(Type.Class, VacatedReg) &&
              available(S.AssignedUnits, VacatedReg) &&
              !clobbered(Homes, VacatedReg) &&
              !clobbered(carriedBack(S, Result, VacatedValue)
                             ? loopLocalClobbers(S, AvoidUnits)
                             : AvoidUnits,
                         VacatedReg))
            return VacatedReg;
        return 0;
      };
      // Leave the home of a carried value free for it where another register
      // does as well.
      if (RegUnits Homes = homesTakenOver(S, Op, Result); Homes.any()) {
        Reg = Reuse(Homes);
        if (!Reg)
          Reg = availableFromClass(S.AssignedUnits | Homes, Type.Class,
                                   AvoidUnits, getCheaper(Type.Class));
        if (Reg && clobbered(AvoidUnits, Reg))
          Reg = 0;
        // A copy each round costs more than to save one of the caller's
        // values.
        if (!Reg)
          Reg = exchangeEntryValue(S, Op, Type.Class,
                                   UnallocatableUnits | AvoidUnits | Homes,
                                   weight(S.B));
      }
      if (!Reg)
        Reg = Reuse(RegUnits());
    }
    if (!Reg && Target.DefineInCallerRegisters && AvoidUnits.any() &&
        CallsAhead.contains(&S.B) && !isRematerializable(Result)) {
      unsigned Free = availableFromClass(S.AssignedUnits, Type.Class,
                                         AvoidUnits, getCheaper(Type.Class));
      if (!Free || clobbered(AvoidUnits, Free))
        Reg = exchangeEntryValue(
            S, Op, Type.Class, UnallocatableUnits | AvoidUnits,
            spillStoreCost(S, Result) + laterReloads(S, Result, Op));
    }
    if (!Reg) {
      auto Remat = LoopRematerialization.find(Result);
      const Loop *L = Remat == LoopRematerialization.end() || Remat->second.empty()
                    ? nullptr
                    : Remat->second.front().first;
      Reg = takeRegister(S, Type.Class, Op, Pinned, AvoidUnits,
                         nextUseDistance(S.NextUses, Result), L, Result);
    }
    assignRegister(S, Result, Reg);
    Pinned.insert(Result);
  }
}

void Allocator::allocateOperation(RegAllocState &S,
                                  Operation &Op) {
  unsigned NumConstraints = Op.Operands.size();
  // Never live, so it gets no register.
  if (Op.Name == &GenericOp::Arbitrary && isArbitrary(Op.Results[0]))
    return;

  // The values this operation reads or defines, whose registers must survive
  // until it has run: making room for one operand must not evict another.
  SortedValueSet Pinned;
  for (Operand *O : Op.Operands)
    if (O->get()->Type.isRegister())
      Pinned.insert(origin(O->get()));

  SmallVector<Value *, 2> FixedEarly, Early;
  SmallMapVector<unsigned, unsigned, 2> EarlyFixedTies;
  for (Value *Result : Op.Results) {
    const Constraint &Type = Result->Type;
    if (!Type.isRegister() || !Type.EarlyClobber)
      continue;
    if (Type.Kind == Constraint::FixedReg) {
      if (Type.TiedTo >= 0 && !isArbitrary(Op.Operands[Type.TiedTo]->get()))
        EarlyFixedTies[Type.TiedTo] = Type.Reg;
      else
        FixedEarly.push_back(Result);
    } else if (Type.TiedTo < 0) {
      Early.push_back(Result);
    }
  }
  if (!FixedEarly.empty()) {
    // Reserve these registers before any input is placed. An input that
    // holds one is preserved or spilled, and its new location resolved below.
    assignResults(S, Op, FixedEarly, Pinned, {});
    Pinned.insert(FixedEarly.begin(), FixedEarly.end());
  }

  pinFixedAndTied(S, Op, NumConstraints, Pinned, EarlyFixedTies);
  RegUnits ExclusiveUnits;
  for (auto &[Index, Reg] : EarlyFixedTies)
    ExclusiveUnits |= units(Reg);
  std::vector<std::pair<Value *, unsigned>> Vacated = resolveOperands(
      S, Op, NumConstraints, Pinned, !Early.empty(), ExclusiveUnits);
  SmallVector<Value *, 4> Fixed, Others;
  for (Value *Result : Op.Results) {
    if (is_contained(FixedEarly, Result) || is_contained(Early, Result))
      continue;
    (Result->Type.Kind == Constraint::FixedReg ? Fixed : Others)
        .push_back(Result);
    // One that took the register of an operand over keeps it.
    if (Result->Type.Kind == Constraint::RegClass && Result->Type.TiedTo >= 0)
      Pinned.insert(Result);
  }
  if (!Early.empty()) {
    // Written before the operands are read: placed while every operand still
    // holds its register, and none reused; nor in a register that a later
    // fixed result or a clobber of this operation takes.
    reservedAssign(S, Op, Early, Pinned, {}, Fixed);
    for (auto &[V, Reg] : Vacated)
      freeRegister(S, V, Reg);
  }
  // A fixed result writes its register whatever holds it, so it goes first,
  // and the others take neither its register nor a clobbered one.
  assignResults(S, Op, Fixed, Pinned, Vacated);
  reservedAssign(S, Op, Others, Pinned, Vacated, {});

  for (Value *Result : Op.Results)
    maybeFreeUnusedValue(S, Result);

  if (Op.hasTrait(Trait::Clobbers))
    spillAcrossCall(S, Op);
}

// assignResults() in none of the free registers that the clobbers of Op or
// the Fixed results still to be placed write. The results of a call come
// back after its clobbers, in any of their registers.
void Allocator::reservedAssign(RegAllocState &S, Operation &Op,
                               ArrayRef<Value *> Results, SortedValueSet &Pinned,
                               ArrayRef<std::pair<Value *, unsigned>> Vacated,
                               ArrayRef<Value *> Fixed) {
  if (Results.empty())
    return;
  RegUnits Units;
  if (!Op.hasTrait(Trait::Call))
    Units = getClobberedUnits(Op, Regs);
  for (Value *Result : Fixed)
    Units |= units(Result->Type.Reg);
  RegUnits Reserved = Units & ~S.AssignedUnits;
  S.AssignedUnits |= Reserved;
  assignResults(S, Op, Results, Pinned, Vacated);
  S.AssignedUnits &= ~Reserved;
}
