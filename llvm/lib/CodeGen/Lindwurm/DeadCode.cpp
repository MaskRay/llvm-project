//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Removing operations and block arguments whose values nothing needs: a mark
// and sweep. What has an effect is live, and so is everything it reads,
// through operands and through the edge operands that feed a live block
// argument. The rest goes, cycles of block arguments that only feed each
// other around a loop included.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseSet.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Whether Op stays whoever reads its results: a terminator, a kept, unscheduled
// or clobbering operation, one without results, and whatever takes part in the
// state chain. That is a state operand other than the arbitrary state and the
// state of frame setup, a state result that is read, or only state results,
// which is a store. A reload, a load from the constant pool and the address of
// a stack slot have no effect; an ordinary load has.
static bool hasEffect(const Operation &Op) {
  if (Op.Results.empty() || Op.hasTrait(Trait::Terminator | Trait::Keep |
                                        Trait::Unscheduled | Trait::Clobbers))
    return true;
  for (const Operand *O : Op.Operands) {
    const Value *V = O->get();
    if (!V || !V->Type.isState() || isArbitrary(V))
      continue;
    if (!isFrameReady(V))
      return true;
  }
  unsigned NumStates = 0;
  for (const Value *Result : Op.Results) {
    if (!Result->Type.isState())
      continue;
    if (Result->hasUses())
      return true;
    ++NumStates;
  }
  return NumStates == Op.Results.size();
}

bool lindwurm::removeDeadCode(MIFunction &F) {
  DenseSet<const Operation *> LiveOperations;
  DenseSet<const Value *> LiveArguments;
  SmallVector<Value *, 32> Pending;
  auto MarkOperation = [&](Operation &Op) {
    if (LiveOperations.insert(&Op).second)
      for (Operand *O : Op.Operands)
        Pending.push_back(O->get());
  };
  // The arguments of the entry and the exit are the interface of the
  // function, and state arguments order blocks.
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      if (B == &F.getEntry() || B == &F.getExit() || Argument->Type.isState())
        Pending.push_back(Argument);
    for (Operation *Op : B->Operations)
      if (hasEffect(*Op))
        MarkOperation(*Op);
  }
  while (!Pending.empty()) {
    Value *V = Pending.pop_back_val();
    if (!V)
      continue;
    if (Operation *Def = V->getDefiningOperation()) {
      MarkOperation(*Def);
      continue;
    }
    if (LiveArguments.insert(V).second)
      for (BlockEdge *Edge : cast<Block>(V->Owner)->Ins)
        Pending.push_back(Edge->Operands[V->Number]->get());
  }

  bool Changed = false;
  std::vector<Operation *> Dead;
  for (Block *B : F.Blocks) {
    for (unsigned I = B->Arguments.size(); I-- != 0;)
      if (!LiveArguments.count(B->Arguments[I])) {
        removeBlockArgument(*B->Arguments[I]);
        Changed = true;
      }
    for (Operation *Op : B->Operations)
      if (!LiveOperations.count(Op))
        Dead.push_back(Op);
  }
  // Their readers are dead too: every operand lets go before any result goes.
  for (Operation *Op : Dead)
    for (Operand *O : Op->Operands)
      O->set(nullptr);
  for (Operation *Op : Dead)
    removeOperation(*Op);
  return Changed || !Dead.empty();
}
