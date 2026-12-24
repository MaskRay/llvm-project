//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/GenericDomTreeConstruction.h"
#include <cmath>
#include <limits>

using namespace llvm;
using namespace llvm::lindwurm;

template void
llvm::DomTreeBuilder::Calculate<lindwurm::DomTree>(lindwurm::DomTree &DT);

void lindwurm::computeDominatorTree(DomTree &DT, MIFunction &F) {
  DT.recalculate(F);
  DT.updateDFSNumbers();
}

std::vector<Block *> lindwurm::domTreePreorder(const DomTree &DT) {
  std::vector<Block *> Order;
  SmallVector<const DomTreeNodeBase<Block> *, 16> Stack = {DT.getRootNode()};
  while (!Stack.empty()) {
    const DomTreeNodeBase<Block> *Node = Stack.pop_back_val();
    Order.push_back(Node->getBlock());
    unsigned Size = Stack.size();
    append_range(Stack, Node->children());
    std::reverse(Stack.begin() + Size, Stack.end());
  }
  return Order;
}

// A depth-first walk from Roots, each in turn, along the successors that
// Allowed admits. Seen marks the blocks reached, by number.
template <typename AllowedT>
static void walkDepthFirst(ArrayRef<Block *> Roots, AllowedT Allowed,
                           std::vector<bool> &Seen, std::vector<Block *> *Pre,
                           std::vector<Block *> *Post) {
  SmallVector<std::pair<Block *, unsigned>, 16> Stack;
  for (Block *Root : Roots) {
    if (Seen[Root->Number])
      continue;
    Seen[Root->Number] = true;
    if (Pre)
      Pre->push_back(Root);
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      Block *B = Stack.back().first;
      unsigned &Next = Stack.back().second;
      Block *Found = nullptr;
      while (Next != B->Outs.size()) {
        Block *Succ = B->Outs[Next++]->Dest;
        if (!Seen[Succ->Number] && Allowed(*Succ)) {
          Found = Succ;
          break;
        }
      }
      if (!Found) {
        if (Post)
          Post->push_back(B);
        Stack.pop_back();
        continue;
      }
      Seen[Found->Number] = true;
      if (Pre)
        Pre->push_back(Found);
      Stack.push_back({Found, 0});
    }
  }
}

LoopTree::LoopTree(const MIFunction &F) {
  unsigned NumNumbers = F.getNumBlockNumbers();
  std::vector<bool> Seen(NumNumbers);
  std::vector<Block *> Reachable;
  walkDepthFirst(
      &F.getEntry(), [](Block &) { return true; }, Seen, &Reachable, nullptr);

  // The component of each block of the set that is being split.
  constexpr unsigned NoComponent = ~0u;
  std::vector<unsigned> Component(NumNumbers, NoComponent);
  std::vector<bool> Allowed(NumNumbers);
  std::vector<Block *> Post, Stack;
  std::vector<std::pair<Loop *, std::vector<Block *>>> Worklist;
  Loops.emplace_back();
  // What the walk does not reach, the exit, is in no loop.
  BlockLoops.assign(NumNumbers, &Loops.front());
  Worklist.push_back({&Loops.front(), std::move(Reachable)});
  while (!Worklist.empty()) {
    Loop *Parent = Worklist.back().first;
    std::vector<Block *> Remaining = std::move(Worklist.back().second);
    Worklist.pop_back();
    for (Block *B : Remaining) {
      Allowed[B->Number] = true;
      Seen[B->Number] = false;
    }
    Post.clear();
    walkDepthFirst(
        Remaining, [&](Block &B) { return Allowed[B.Number]; }, Seen, nullptr,
        &Post);
    // Kosaraju: against the edges, in reverse postorder. This finds each
    // component behind those that lead to it.
    std::vector<std::vector<Block *>> Components;
    for (Block *Root : reverse(Post)) {
      if (Component[Root->Number] != NoComponent)
        continue;
      Component[Root->Number] = Components.size();
      Stack.push_back(Root);
      while (!Stack.empty()) {
        Block *B = Stack.back();
        Stack.pop_back();
        for (Block *Pred : B->predecessors()) {
          if (!Allowed[Pred->Number] || Component[Pred->Number] != NoComponent)
            continue;
          Component[Pred->Number] = Components.size();
          Stack.push_back(Pred);
        }
      }
      Components.emplace_back();
    }
    for (Block *B : Remaining) {
      Components[Component[B->Number]].push_back(B);
      Allowed[B->Number] = false;
      Component[B->Number] = NoComponent;
    }
    for (std::vector<Block *> &Members : Components) {
      Block *Header = Members.front();
      if (Members.size() == 1 && !is_contained(Header->successors(), Header)) {
        Parent->Members.push_back(Header);
        BlockLoops[Header->Number] = Parent;
        continue;
      }
      Loop &L = Loops.emplace_back();
      L.Depth = Parent->Depth + 1;
      L.Parent = Parent;
      L.Number = Loops.size() - 1;
      L.Members.push_back(Header);
      Parent->Members.push_back(&L);
      BlockLoops[Header->Number] = &L;
      Members.erase(Members.begin());
      Worklist.push_back({&L, std::move(Members)});
    }
  }

  Positions.assign(NumNumbers, ~0u);
  SmallVector<std::pair<Loop *, unsigned>, 8> Around = {{&Loops.front(), 0}};
  while (!Around.empty()) {
    auto &[L, Next] = Around.back();
    if (Next == L->Members.size()) {
      L->End = Nested.size();
      Around.pop_back();
    } else if (auto *Child = dyn_cast<Loop *>(L->Members[Next++])) {
      Child->Begin = Nested.size();
      Around.push_back({Child, 0});
    } else {
      auto *B = cast<Block *>(L->Members[Next - 1]);
      Positions[B->Number] = Nested.size();
      Nested.push_back(B);
    }
  }
}

Loop::Member LoopTree::getMember(const Loop &L, Block &B) const {
  Loop *Inner = getLoopFor(B);
  if (Inner == &L)
    return &B;
  while (Inner && Inner->Parent != &L)
    Inner = Inner->Parent;
  return Inner;
}

BranchProbabilities::BranchProbabilities(const LoopTree &LT) {
  // The weights of LLVM's BranchProbabilityInfo.
  constexpr uint64_t Default = 0xFFFFF, Lowest = 1, TripCount = 124 / 4;
  SmallVector<uint64_t, 8> Weights;
  Probabilities.resize(LT.getRoot().getHeader()->getFunction().getNumBlockNumbers());
  for (Block *B : LT.getBlocks(LT.getRoot())) {
    std::vector<double> &Result = Probabilities[B->Number];
    unsigned NumOuts = B->Outs.size();
    if (NumOuts < 2) {
      Result.assign(NumOuts, 1.0);
      continue;
    }
    Weights.clear();
    if (B->Props.HasProbabilities) {
      Weights.append(B->Props.Probabilities.begin(),
                     B->Props.Probabilities.end());
    } else {
      const Loop &Source = *LT.getLoopFor(*B);
      const Block &Exit = B->getFunction().getExit();
      for (Block *Target : B->successors()) {
        uint64_t Weight = Default;
        // Unwinding, and a block that control does not leave.
        if (Target->Props.LandingPad ||
            (Target->Outs.empty() && Target != &Exit))
          Weight = Lowest;
        if (Source.Depth && !LT.contains(Source, *Target))
          Weight = std::max(Lowest, Weight / TripCount);
        Weights.push_back(Weight);
      }
    }
    uint64_t Total = 0;
    for (uint64_t &Weight : Weights) {
      Weight = std::max(Weight, Lowest);
      Total += Weight;
    }
    for (uint64_t Weight : Weights)
      Result.push_back(double(Weight) / double(Total));
  }
}

BlockFrequencies::BlockFrequencies(const LoopTree &LT,
                                   const BranchProbabilities &BP) {
  // How often a loop that nothing leaves runs, as in LLVM.
  constexpr double ClosedLoopScale = 4096;
  // First per run of the innermost loop around each block, starting at its
  // header, and for each loop per run of the one around it. An entry anywhere
  // else in an irreducible loop counts as one at the header.
  Frequencies.assign(LT.getRoot().getHeader()->getFunction().getNumBlockNumbers(),
                     0.0);
  std::vector<double> LoopFrequencies(LT.getNumLoops(), 0.0);
  std::vector<SmallVector<std::pair<Block *, double>, 2>> Exits(
      LT.getNumLoops());
  auto FrequencyOf = [&](Loop::Member M) -> double & {
    if (auto *L = dyn_cast<Loop *>(M))
      return LoopFrequencies[L->Number];
    return Frequencies[cast<Block *>(M)->Number];
  };
  std::vector<double> Scales(LT.getNumLoops(), 1.0);
  for (unsigned Number = LT.getNumLoops(); Number--;) {
    const Loop &L = LT.getLoop(Number);
    FrequencyOf(L.Members.front()) = 1.0;
    double Escape = 0.0;
    for (Loop::Member M : L.Members) {
      double Frequency = FrequencyOf(M);
      auto Leave = [&](Block *Target, double Probability) {
        if (Loop::Member Owner = LT.getMember(L, *Target)) {
          if (Owner != L.Members.front())
            FrequencyOf(Owner) += Frequency * Probability;
          return;
        }
        Exits[Number].push_back({Target, Frequency * Probability});
        Escape += Frequency * Probability;
      };
      if (auto *Child = dyn_cast<Loop *>(M)) {
        for (auto [Target, Probability] : Exits[Child->Number])
          Leave(Target, Probability);
        continue;
      }
      auto *B = cast<Block *>(M);
      for (auto [Edge, Probability] : zip_equal(B->Outs, BP.get(*B)))
        Leave(Edge->Dest, Probability);
    }
    if (!L.Depth)
      continue;
    // What leaves is 1 minus what comes back; summing it avoids cancellation.
    Scales[Number] = Escape > 0 ? 1 / Escape : ClosedLoopScale;
    for (auto &Exit : Exits[Number])
      Exit.second *= Scales[Number];
  }
  // Then per run of the function, outer loops first.
  LoopFrequencies[0] = 1.0;
  for (unsigned Number = 0; Number != LT.getNumLoops(); ++Number) {
    const Loop &L = LT.getLoop(Number);
    LoopFrequencies[Number] *= Scales[Number];
    for (Loop::Member M : L.Members)
      FrequencyOf(M) *= LoopFrequencies[Number];
  }
}

CFGInfo::CFGInfo(MIFunction &F)
    : Loops(F), Probabilities(Loops), Frequencies(Loops, Probabilities) {
  ReversePostOrderTraversal<MIFunction *> Order(&F);
  ReversePostOrder.assign(Order.begin(), Order.end());
  computeDominatorTree(Dominators, F);
}
