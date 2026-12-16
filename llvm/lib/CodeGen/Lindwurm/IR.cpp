//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/IR.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"

using namespace llvm;
using namespace llvm::lindwurm;

void Operand::set(Value *New) {
  if (V) {
    (PrevUse ? PrevUse->NextUse : V->UseHead) = NextUse;
    (NextUse ? NextUse->PrevUse : V->UseTail) = PrevUse;
    --V->NumUses;
  }
  V = New;
  PrevUse = NextUse = nullptr;
  if (!New)
    return;
  PrevUse = New->UseTail;
  (PrevUse ? PrevUse->NextUse : New->UseHead) = this;
  New->UseTail = this;
  ++New->NumUses;
}

void Value::replaceAllUsesWith(Value &New) {
  if (&New == this || !UseHead)
    return;
  for (Operand *O = UseHead; O; O = O->NextUse)
    O->V = &New;
  UseHead->PrevUse = New.UseTail;
  (New.UseTail ? New.UseTail->NextUse : New.UseHead) = UseHead;
  New.UseTail = UseTail;
  New.NumUses += NumUses;
  UseHead = UseTail = nullptr;
  NumUses = 0;
}

Operand &BlockEdge::addOperand(Value *V) {
  BumpPtrAllocator &A = Source->getFunction().Alloc;
  auto *O = new (A) Operand(this, Operands.size());
  Operands.push_back(A, O);
  O->set(V);
  return *O;
}

Value &Block::addArgument(Constraint Type) {
  auto *V = new (Fn.Alloc) Value(this, Arguments.size(), Type);
  Arguments.push_back(Fn.Alloc, V);
  return *V;
}

BlockEdge &Block::addSuccessor(Block &Dest) {
  auto *Edge = new (Fn.Alloc) BlockEdge(this, &Dest);
  Outs.push_back(Fn.Alloc, Edge);
  Dest.Ins.push_back(Fn.Alloc, Edge);
  return *Edge;
}

Operand &Operation::addOperand(Constraint C, Value *V) {
  auto *O = new (Fn.Alloc) Operand(this, Operands.size(), C);
  Operands.push_back(Fn.Alloc, O);
  O->set(V);
  return *O;
}

Value &Operation::addResult(Constraint Type) {
  auto *V = new (Fn.Alloc) Value(this, Results.size(), Type);
  Results.push_back(Fn.Alloc, V);
  return *V;
}

void lindwurm::insertBefore(Operation &Before, Operation &New) {
  assert(!New.Parent && "operation is in a block already");
  Block &B = *Before.Parent;
  unsigned Index = find(B.Operations, &Before) - B.Operations.begin();
  B.Operations.insert(B.getFunction().Alloc, Index, &New);
  New.Parent = &B;
}

static void unlink(Operation &Op) {
  ArenaVector<Operation *> &Ops = Op.Parent->Operations;
  Ops.erase(find(Ops, &Op) - Ops.begin());
  Op.Parent = nullptr;
}

void lindwurm::insertAtEnd(Block &B, Operation &New) {
  assert(!New.Parent && "operation is in a block already");
  unsigned Index = B.Operations.size();
  while (Index && B.Operations[Index - 1]->hasTrait(Trait::Terminator))
    --Index;
  B.Operations.insert(B.getFunction().Alloc, Index, &New);
  New.Parent = &B;
}

void lindwurm::moveToEnd(Operation &Op, Block &B) {
  unlink(Op);
  insertAtEnd(B, Op);
}

void lindwurm::removeOperation(Operation &Op) {
  unlink(Op);
  for (Operand *O : Op.Operands)
    O->set(nullptr);
  Op.Operands.clear();
#ifndef NDEBUG
  for (Value *R : Op.Results)
    assert(!R->hasUses() && "removing an operation whose result is read");
#endif
  Op.Results.clear();
}

void lindwurm::removeBlockArgument(Value &Arg) {
  Block &B = *cast<Block>(Arg.Owner);
  unsigned Index = Arg.Number;
  assert(B.Arguments[Index] == &Arg);
  for (BlockEdge *Edge : B.Ins) {
    Edge->Operands[Index]->set(nullptr);
    Edge->Operands.erase(Index);
    for (unsigned I = Index, E = Edge->Operands.size(); I != E; ++I)
      Edge->Operands[I]->Number = I;
  }
  B.Arguments.erase(Index);
  for (unsigned I = Index, E = B.Arguments.size(); I != E; ++I)
    B.Arguments[I]->Number = I;
}
