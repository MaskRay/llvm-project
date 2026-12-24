//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Common subexpression elimination over a function. What is equal, and what
// merging two operations means, is up to a CSEPolicy.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

CSEPolicy::~CSEPolicy() = default;

// The operations of B, each in front of its readers in B: the reverse of a
// depth-first postorder along them, in the order of the list.
static std::vector<Operation *> blockReversePostOrder(const Block &B) {
  auto Readers = [&B](Operation &Op) {
    SmallVector<Operation *, 8> Result;
    for (Value *R : Op.Results)
      for (Operand &Use : R->uses()) {
        // An edge is read by the terminator of its source.
        Operation *Reader = Use.getOperation();
        if (!Reader)
          Reader = Use.getEdge()->Source->getTerminator();
        if (Reader != &Op && Reader->Parent == &B)
          Result.push_back(Reader);
      }
    return Result;
  };
  std::vector<Operation *> Order;
  DenseSet<Operation *> Seen;
  struct Frame {
    Operation *Op;
    SmallVector<Operation *, 8> Readers;
    unsigned Next = 0;
  };
  SmallVector<Frame, 16> Stack;
  for (Operation *Root : B.Operations) {
    if (!Seen.insert(Root).second)
      continue;
    Stack.push_back({Root, Readers(*Root)});
    while (!Stack.empty()) {
      Frame &Top = Stack.back();
      Operation *Found = nullptr;
      while (Top.Next != Top.Readers.size() && !Found) {
        Operation *Reader = Top.Readers[Top.Next++];
        if (Seen.insert(Reader).second)
          Found = Reader;
      }
      if (Found) {
        Stack.push_back({Found, Readers(*Found)});
        continue;
      }
      Order.push_back(Top.Op);
      Stack.pop_back();
    }
  }
  std::reverse(Order.begin(), Order.end());
  return Order;
}

static void addConstraint(CSEKey &Key, const Constraint &C) {
  Key.add(C.Kind | C.EarlyClobber << 8 | C.SubReg << 16);
  Key.add(uint16_t(C.TiedTo) | C.Class << 16 | uint64_t(C.OuterClass) << 32 |
          uint64_t(C.Reg) << 48);
  Key.addPointer(C.Slot);
}

void CSEKey::addOpcodeAndProperties(const Operation &Op) {
  addPointer(Op.Name);
  add(Op.Operands.size());
  for (Operand *O : Op.Operands)
    addConstraint(*this, O->C);
  addProperties(Op);
}

void CSEKey::addProperties(const Operation &Op) {
  for (unsigned I = 0, E = Op.Name->Fields.size(); I != E; ++I) {
    const Property &P = Op.Props[I];
    add(P.Int);
    add(P.IntIsUnsigned | P.IsAddress << 1 | P.Flag << 2 |
        P.Address.HasAddress << 3 | unsigned(P.Address.Seg) << 8 |
        unsigned(P.Address.Address.Reloc) << 16 |
        unsigned(P.Address.Address.SymbolKind) << 24 |
        uint64_t(P.Address.Scale) << 32);
    add(uint32_t(P.Address.Base) | uint64_t(uint32_t(P.Address.Index)) << 32);
    add(P.Address.Address.Offset);
    addString(P.Address.Address.Symbol);
    addPointer(P.Address.Address.Object);
    addPointer(P.Address.Address.TableBlock);
    add(P.ConditionCode | uint64_t(P.RegClass) << 32);
    for (uint64_t Word : P.Units.Words)
      add(Word);
    addString(P.String);
    add(P.Hints.HasProbabilities | P.Hints.Profiled << 1 |
        P.Hints.Unpredictable << 2);
    add(P.Hints.Probabilities[0] | uint64_t(P.Hints.Probabilities[1]) << 32);
    add(P.Slots.size());
    for (auto [Index, Slot] : P.Slots) {
      add(Index);
      addPointer(Slot);
    }
    add(P.AsmOperands.size());
    for (StringRef S : P.AsmOperands)
      addString(S);
    add(P.AsmTies.size());
    for (auto [Index, Result] : P.AsmTies)
      add(Index | uint64_t(Result) << 32);
  }
}

bool StructuralCSE::getKey(const Operation &Op, CSEKey &Key) const {
  // A terminator is the end of its block, and what is kept on purpose is not
  // for CSE to take away.
  if (Op.hasTrait(Trait::Terminator | Trait::Keep | Trait::Distinct))
    return false;
  Key.addOpcodeAndProperties(Op);
  for (Operand *O : Op.Operands)
    Key.addPointer(O->get());
  return true;
}

Operation *StructuralCSE::merge(Operation &Existing, Operation &New) {
  replaceOperation(New, Existing);
  return &Existing;
}

void lindwurm::replaceOperation(Operation &Op, Operation &Replacement) {
  assert(Op.Results.size() == Replacement.Results.size());
  for (unsigned I = 0, E = Op.Results.size(); I != E; ++I)
    Op.Results[I]->replaceAllUsesWith(*Replacement.Results[I]);
  mergeMemRefs(Replacement, Op);
  removeOperation(Op);
}

// Offer the survivor at Index of a merge to the other candidates of its key,
// each once and in the order they were seen: where the survivor goes now can
// make it a partner to those that were declined before.
static void mergeDeclined(const DomTree &DT, CSEPolicy &Policy,
                          std::vector<Operation *> &Candidates,
                          unsigned Index) {
  unsigned Position = 0;
  while (Position < Candidates.size()) {
    if (Position == Index) {
      ++Position;
      continue;
    }
    unsigned Low = std::min(Position, Index), High = std::max(Position, Index);
    Operation *First = Candidates[Low], *Second = Candidates[High];
    Operation *Merged = nullptr;
    if (First->Parent == Second->Parent ||
        DT.dominates(First->Parent, Second->Parent))
      Merged = Policy.merge(*First, *Second);
    if (!Merged) {
      ++Position;
      continue;
    }
    Candidates[Low] = Merged;
    Candidates.erase(Candidates.begin() + High);
    Index = Low;
  }
}

void lindwurm::eliminateCommonSubexpressions(
    const DomTree &DT, ArrayRef<Block *> Preorder, CSEPolicy &Policy,
    function_ref<bool(Operation &Survivor)> Reconsider) {
  StringMap<std::vector<Operation *>> Table;
  CSEKey Key;
  for (Block *B : Preorder) {
    // Definitions first, so that an operation is looked at once its operands
    // have been merged.
    for (Operation *Op : blockReversePostOrder(*B)) {
      // A merge may have removed it since the order was taken.
      if (!Op->Parent)
        continue;
      Key.clear();
      if (!Policy.getKey(*Op, Key))
        continue;
      std::vector<Operation *> &Candidates = Table[Key.str()];
      bool Merged = false;
      for (unsigned I = 0, E = Candidates.size(); I != E && !Merged; ++I) {
        Operation *Existing = Candidates[I];
        if (Existing->Parent != B && !DT.dominates(Existing->Parent, B))
          continue;
        Operation *Survivor = Policy.merge(*Existing, *Op);
        if (!Survivor)
          continue;
        Candidates[I] = Survivor;
        if (Reconsider && Reconsider(*Survivor))
          mergeDeclined(DT, Policy, Candidates, I);
        Merged = true;
      }
      if (!Merged)
        Candidates.push_back(Op);
    }
  }
}
