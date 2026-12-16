//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

void lindwurm::livenessStepBackward(const Operation &Op, LiveValues &Live) {
  for (Value *Result : Op.Results)
    Live.remove(Result);
  for (Operand *O : Op.Operands)
    if (O->get() && !isArbitrary(O->get()))
      Live.insert(O->get());
}

// A use propagates backwards through the predecessors to the definition; each
// boundary of a value is visited once.
void Liveness::propagate(Value *V, Block *B, bool AtEnd) {
  if (!V || isArbitrary(V))
    return;
  Block *Definition = V->getBlock();
  SmallVector<Block *, 8> Pending;
  auto AddPredecessors = [&](Block *B) {
    for (BlockEdge *Edge : B->Ins)
      Pending.push_back(Edge->Source);
  };
  if (AtEnd) {
    Pending.push_back(B);
  } else {
    if (B == Definition || !Blocks[B].LiveIn.insert(V))
      return;
    AddPredecessors(B);
  }
  while (!Pending.empty()) {
    Block *Current = Pending.pop_back_val();
    BlockLiveness &Info = Blocks[Current];
    if (!Info.LiveOut.insert(V))
      continue;
    if (Current == Definition || !Info.LiveIn.insert(V))
      continue;
    AddPredecessors(Current);
  }
}

Liveness::Liveness(const MIFunction &F) {
  for (Block *B : F.Blocks)
    Blocks[B];
  // Every block: traps, closed cycles and disconnected parts too.
  for (Block *B : reverse(F.Blocks)) {
    for (BlockEdge *Edge : B->Outs)
      for (Operand *O : Edge->Operands)
        propagate(O->get(), B, /*AtEnd=*/true);
    for (Operation *Op : reverse(B->Operations))
      for (Operand *O : Op->Operands)
        propagate(O->get(), B, /*AtEnd=*/false);
  }
}
