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

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/ADT/SetVector.h"

using namespace llvm;
using namespace llvm::lindwurm;

void lindwurm::addX86CallerValues(MIFunction &F, const X86Target &Tgt,
                                  const MCPhysReg *CalleeSaved) {
  const RegisterTable &Regs = Tgt.getRegisters();
  Block &Entry = F.getEntry(), &Exit = F.getExit();
  // Nothing to keep in a function that does not return.
  if (Exit.Ins.empty())
    return;
  RegUnits Taken = Regs.getUnits(X86::RSP);
  if (F.hasProperty(FunctionProperty::FramePointer))
    Taken |= Regs.getUnits(X86::RBP);
  for (const Block *B : {&Entry, &Exit})
    for (const Value *V : B->Arguments)
      if (V->Type.Kind == Constraint::FixedReg)
        Taken |= Regs.getUnits(V->Type.Reg);
  for (; *CalleeSaved; ++CalleeSaved) {
    unsigned Reg = *CalleeSaved;
    if (!Regs.contains(X86::GR64RegClassID, Reg) ||
        Regs.getUnits(Reg).intersects(Taken))
      continue;
    Value &V = Entry.addArgument(Constraint::fixedReg(Reg));
    Exit.addArgument(Constraint::fixedReg(Reg));
    for (BlockEdge *Edge : Exit.Ins)
      Edge->addOperand(&V);
  }
}

// The result of the exchange Op that holds what its operand Number did, in the
// register of the other operand.
static lindwurm::Value &getExchanged(const Operation &Op, unsigned Number) {
  bool IsFirst = Number == unsigned(Op.Name->findMCOperand(2)->Index);
  return *Op.Results[Op.Name->findMCOperand(IsFirst ? 1 : 0)->Index];
}

bool lindwurm::removeX86CallerValues(MIFunction &F, const X86Target &Tgt,
                                     unsigned NumArguments) {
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
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Op->Name->MCOpcode == X86::MOV64rm)
        if (const StackObject *Slot = getX86SpillSlot(*Op))
          Reloads[Slot].push_back(Op);
  for (unsigned I = 0; I != Held.size(); ++I)
    for (Operand &Use : Held[I]->uses()) {
      if (BlockEdge *Edge = Use.getEdge()) {
        Held.insert(Edge->Dest->Arguments[Use.Number]);
        continue;
      }
      Operation &Op = *Use.getOperation();
      if (isX86RegisterCopy(Op)) {
        Moves.insert(&Op);
        Held.insert(Op.Results[0]);
        continue;
      }
      if (Op.Name->MCOpcode == X86::XCHG64rr) {
        Moves.insert(&Op);
        Held.insert(&getExchanged(Op, Use.Number));
        continue;
      }
      const StackObject *Slot =
          Op.Name->MCOpcode == X86::MOV64mr ? getX86SpillSlot(Op) : nullptr;
      if (!Slot)
        return false;
      Moves.insert(&Op);
      if (Slots.insert(Slot))
        for (Operation *Reload : Reloads.lookup(Slot)) {
          Moves.insert(Reload);
          Held.insert_range(Reload->Results);
        }
    }
  auto IsHeld = [&](const Value &V) {
    return Held.contains(const_cast<Value *>(&V));
  };
  // Of an exchange with another value the move of that one stays.
  for (Operation *Op : Moves)
    if (Op->Name->MCOpcode == X86::XCHG64rr)
      for (Operand *O : Op->Operands)
        if (!IsHeld(*O->get())) {
          Value &Moved = getExchanged(*Op, O->Number);
          Moved.replaceAllUsesWith(
              makeX86RegisterCopy(F, Tgt, *Op, *O->get(), Moved.Type.Reg));
        }
  for (Block *B : F.Blocks)
    removeBlockArguments(*B, IsHeld);
  for (Operation *Op : reverse(Moves))
    removeOperation(*Op);
  return true;
}
