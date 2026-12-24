//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The caller's values of the callee-saved registers, during allocation only.
// As values that wait in their registers for the return, they make such a
// register cost what it does: a store and a reload of the caller's value.
// Without them it would look free, and a value that lives across a call which
// hardly ever runs would take one, for a push and a pop on every path.
//
// The code that saves the registers is LLVM's: prologue insertion finds out
// which of them the function writes. So what allocation did to keep the
// caller's values goes again.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"

using namespace llvm;
using namespace llvm::lindwurm;

void lindwurm::addCallerValues(MIFunction &F, ArrayRef<MCPhysReg> Registers) {
  const RegisterTable &Regs = F.Tgt.getRegisters();
  Block &Entry = F.getEntry(), &Exit = F.getExit();
  // Nothing to keep in a function that does not return.
  if (Exit.Ins.empty())
    return;
  RegUnits Taken;
  for (const Block *B : {&Entry, &Exit})
    for (const Value *V : B->Arguments)
      if (V->Type.Kind == Constraint::FixedReg)
        Taken |= Regs.getUnits(V->Type.Reg);
  for (MCPhysReg Reg : Registers) {
    if (Regs.getUnits(Reg).intersects(Taken))
      continue;
    Value &V = Entry.addArgument(Constraint::fixedReg(Reg));
    Exit.addArgument(Constraint::fixedReg(Reg));
    for (BlockEdge *Edge : Exit.Ins)
      Edge->addOperand(&V);
  }
}

bool lindwurm::removeCallerValues(MIFunction &F, unsigned NumArguments,
                                  RegAllocTarget &Target,
                                  CopyIntoRegister Copy) {
  Block &Entry = F.getEntry();
  // Everything that holds a caller's value: copies, slots, what is reloaded
  // from them and the arguments of joins.
  SetVector<Value *> Held(Entry.Arguments.begin() + NumArguments,
                          Entry.Arguments.end());
  if (Held.empty())
    return true;
  SmallSetVector<const StackObject *, 8> Slots;
  SetVector<Operation *> Moves;
  DenseMap<const StackObject *, SmallVector<Operation *, 2>> Reloads;
  ValueTransfer Transfer;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Op->hasTrait(Trait::MayLoad) && Target.classify(*Op, Transfer) &&
          Transfer.Kind == ValueTransfer::SlotLoad)
        Reloads[Transfer.Slot].push_back(Op);
  for (unsigned I = 0; I != Held.size(); ++I)
    for (Operand &Use : Held[I]->uses()) {
      if (BlockEdge *Edge = Use.getEdge()) {
        Held.insert(Edge->Dest->Arguments[Use.Number]);
        continue;
      }
      Operation &Op = *Use.getOperation();
      if (!Target.classify(Op, Transfer))
        return false;
      auto Move = find_if(Transfer.Moves, [&](std::pair<unsigned, unsigned> M) {
        return M.first == Use.Number;
      });
      if (Move == Transfer.Moves.end())
        return false;
      Moves.insert(&Op);
      if (Transfer.Kind == ValueTransfer::Move)
        Held.insert(Op.Results[Move->second]);
      else if (Slots.insert(Transfer.Slot))
        for (Operation *Reload : Reloads.lookup(Transfer.Slot)) {
          Moves.insert(Reload);
          Held.insert_range(Reload->Results);
        }
    }
  auto IsHeld = [&](const Value &V) {
    return Held.contains(const_cast<Value *>(&V));
  };
  // Of an exchange with another value the move of that one stays.
  for (Operation *Op : Moves) {
    if (!Target.classify(*Op, Transfer) || Transfer.Moves.size() < 2)
      continue;
    for (auto [From, To] : Transfer.Moves) {
      Value &V = *Op->Operands[From]->get(), &Moved = *Op->Results[To];
      if (!IsHeld(V))
        Moved.replaceAllUsesWith(Copy(*Op, V, Moved.Type.Reg));
    }
  }
  for (Block *B : F.Blocks)
    removeBlockArguments(*B, IsHeld);
  for (Operation *Op : reverse(Moves))
    removeOperation(*Op);
  return true;
}
