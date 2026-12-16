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
