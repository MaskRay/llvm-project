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

bool Liveness::isLive(const Block &B, const Value &V, bool Out) const {
  if (!isKnown(B)) {
    const auto &Sets = Added.find(B.Number)->second;
    return (Out ? Sets.second : Sets.first)
        .contains(const_cast<Value *>(&V));
  }
  if (V.Id + 1 >= BlocksBegin.size())
    return false;
  return std::binary_search(BlocksOf.begin() + BlocksBegin[V.Id],
                            BlocksOf.begin() + BlocksBegin[V.Id + 1],
                            2 * B.Number + Out);
}

// A use propagates backwards through the predecessors to the definition, each
// boundary of a value once. The uses are taken value by value, which needs one
// mark per boundary, and what they find is then put into the order of a walk
// up the function: the live values of a boundary are in the order in which
// that walk meets a use that makes them live there.
Liveness::Liveness(const MIFunction &F) {
  struct Use {
    Value *V;
    Block *B;
    bool AtEnd;
  };
  std::vector<Use> Uses;
  unsigned NumValues = F.getNumValueIds();
  unsigned NumBlocks = F.getNumBlockNumbers();
  std::vector<unsigned> UsesBegin(NumValues + 1);
  auto AddUse = [&](Value *V, Block *B, bool AtEnd) {
    if (!V || (!AtEnd && V->getBlock() == B) || isArbitrary(V))
      return;
    Uses.push_back({V, B, AtEnd});
    ++UsesBegin[V->Id + 1];
  };
  // Every block: traps, closed cycles and disconnected parts too.
  for (Block *B : reverse(F.Blocks)) {
    for (BlockEdge *Edge : B->Outs)
      for (Operand *O : Edge->Operands)
        AddUse(O->get(), B, /*AtEnd=*/true);
    for (Operation *Op : reverse(B->Operations))
      for (Operand *O : Op->Operands)
        AddUse(O->get(), B, /*AtEnd=*/false);
  }
  for (unsigned I = 0; I != NumValues; ++I)
    UsesBegin[I + 1] += UsesBegin[I];
  std::vector<unsigned> ByValue(Uses.size());
  {
    std::vector<unsigned> Next(UsesBegin.begin(), UsesBegin.end() - 1);
    for (unsigned I = 0, E = Uses.size(); I != E; ++I)
      ByValue[Next[Uses[I].V->Id]++] = I;
  }

  // Per use, the boundaries that it makes its value live at, as in Begin.
  std::vector<unsigned> Found;
  std::vector<unsigned> FoundBegin(Uses.size()), FoundEnd(Uses.size());
  // The last value, above 0, found live at each boundary.
  std::vector<unsigned> Marks(2 * NumBlocks);
  Begin.assign(2 * NumBlocks + 1, 0);
  SmallVector<Block *, 16> Pending;
  for (unsigned Id = 0; Id != NumValues; ++Id)
    for (unsigned Index : ArrayRef<unsigned>(ByValue).slice(
             UsesBegin[Id], UsesBegin[Id + 1] - UsesBegin[Id])) {
      const Use &U = Uses[Index];
      Block *Definition = U.V->getBlock();
      auto Mark = [&](Block *B, bool Out) {
        unsigned At = 2 * B->Number + Out;
        if (Marks[At] == Id + 1)
          return false;
        Marks[At] = Id + 1;
        ++Begin[At + 1];
        Found.push_back(At);
        return true;
      };
      auto AddPredecessors = [&](Block *B) {
        for (BlockEdge *Edge : B->Ins)
          Pending.push_back(Edge->Source);
      };
      FoundBegin[Index] = Found.size();
      if (U.AtEnd)
        Pending.push_back(U.B);
      else if (Mark(U.B, false))
        AddPredecessors(U.B);
      while (!Pending.empty()) {
        Block *Current = Pending.pop_back_val();
        if (Mark(Current, true) && Current != Definition &&
            Mark(Current, false))
          AddPredecessors(Current);
      }
      FoundEnd[Index] = Found.size();
    }

  // By boundary, in the order of the uses.
  for (unsigned I = 0; I != 2 * NumBlocks; ++I)
    Begin[I + 1] += Begin[I];
  Values.resize(Found.size());
  std::vector<unsigned> Next(Begin.begin(), Begin.end() - 1);
  for (unsigned I = 0, E = Uses.size(); I != E; ++I)
    for (unsigned At = FoundBegin[I]; At != FoundEnd[I]; ++At)
      Values[Next[Found[At]]++] = Uses[I].V;

  // By value, in the order of the blocks.
  BlocksBegin.assign(NumValues + 1, 0);
  for (const Value *V : Values)
    ++BlocksBegin[V->Id + 1];
  for (unsigned I = 0; I != NumValues; ++I)
    BlocksBegin[I + 1] += BlocksBegin[I];
  BlocksOf.resize(Values.size());
  Next.assign(BlocksBegin.begin(), BlocksBegin.end() - 1);
  for (unsigned I = 0; I != 2 * NumBlocks; ++I)
    for (const Value *V : get(I))
      BlocksOf[Next[V->Id]++] = I;
}
