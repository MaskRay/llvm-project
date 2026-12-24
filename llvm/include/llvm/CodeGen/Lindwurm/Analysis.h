//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Analyses of the control-flow graph: the dominator tree, the tree of loops,
// which covers irreducible cycles, and the expected visits of each block per
// call of the function.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_ANALYSIS_H
#define LLVM_CODEGEN_LINDWURM_ANALYSIS_H

#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/Support/GenericDomTree.h"
#include <deque>

namespace llvm {

template <> struct GraphTraits<lindwurm::Block *> {
  using NodeRef = lindwurm::Block *;
  using ChildIteratorType = lindwurm::Block::succ_iterator;
  static NodeRef getEntryNode(NodeRef B) { return B; }
  static ChildIteratorType child_begin(NodeRef B) {
    return B->successors().begin();
  }
  static ChildIteratorType child_end(NodeRef B) {
    return B->successors().end();
  }
  static unsigned getNumber(NodeRef B) { return B->Number; }
};

template <> struct GraphTraits<const lindwurm::Block *> {
  using NodeRef = const lindwurm::Block *;
  using ChildIteratorType = lindwurm::Block::succ_iterator;
  static NodeRef getEntryNode(NodeRef B) { return B; }
  static ChildIteratorType child_begin(NodeRef B) {
    return B->successors().begin();
  }
  static ChildIteratorType child_end(NodeRef B) {
    return B->successors().end();
  }
  static unsigned getNumber(NodeRef B) { return B->Number; }
};

template <> struct GraphTraits<Inverse<lindwurm::Block *>> {
  using NodeRef = lindwurm::Block *;
  using ChildIteratorType = lindwurm::Block::pred_iterator;
  static NodeRef getEntryNode(Inverse<NodeRef> G) { return G.Graph; }
  static ChildIteratorType child_begin(NodeRef B) {
    return B->predecessors().begin();
  }
  static ChildIteratorType child_end(NodeRef B) {
    return B->predecessors().end();
  }
  static unsigned getNumber(NodeRef B) { return B->Number; }
};

template <>
struct GraphTraits<lindwurm::MIFunction *> : GraphTraits<lindwurm::Block *> {
  static NodeRef getEntryNode(lindwurm::MIFunction *F) {
    return &F->getEntry();
  }
  using nodes_iterator = std::vector<lindwurm::Block *>::const_iterator;
  static nodes_iterator nodes_begin(lindwurm::MIFunction *F) {
    return F->Blocks.begin();
  }
  static nodes_iterator nodes_end(lindwurm::MIFunction *F) {
    return F->Blocks.end();
  }
  static unsigned size(lindwurm::MIFunction *F) { return F->Blocks.size(); }
  static unsigned getMaxNumber(lindwurm::MIFunction *F) {
    return F->getNumBlockNumbers();
  }
  // Numbers are never reassigned.
  static unsigned getNumberEpoch(lindwurm::MIFunction *) { return 0; }
};

template <> struct DomTreeNodeTraits<lindwurm::Block> {
  using NodeType = lindwurm::Block;
  using NodePtr = lindwurm::Block *;
  using ParentPtr = lindwurm::MIFunction *;
  using ParentType = lindwurm::MIFunction;
  static NodePtr getEntryNode(ParentPtr F) { return &F->getEntry(); }
  static ParentPtr getParent(NodePtr B) { return &B->getFunction(); }
};

namespace lindwurm {

using DomTree = DominatorTreeBase<Block, false>;

void computeDominatorTree(DomTree &DT, MIFunction &F);
// The reachable blocks, each behind its dominators; the children of a block
// follow in the order a depth-first walk of the graph first reaches them.
std::vector<Block *> domTreePreorder(const DomTree &DT);

// A cycle of the graph, or at depth 0 the whole function. The loops below the
// root are the strongly connected components that have an edge; the header of
// one is its block that a depth-first walk from the entry reaches first, and
// its children are the components that remain without the header.
struct Loop {
  using Member = PointerUnion<Block *, Loop *>;
  unsigned Depth = 0;
  Loop *Parent = nullptr;
  // The blocks outside the child loops and the child loops: the header or
  // entry first, then each behind those with a way to it that avoids the
  // header.
  std::vector<Member> Members;
  // Loops are numbered from 0, the root, each behind those around it.
  unsigned Number = 0;
  // The positions of its blocks, those of the child loops included.
  unsigned Begin = 0;
  unsigned End = 0;

  Block *getHeader() const { return cast<Block *>(Members.front()); }
};

class LoopTree {
  std::deque<Loop> Loops;
  // By block number; null for a block the entry does not reach.
  std::vector<Loop *> BlockLoops;
  // The reachable blocks by position, the blocks of each loop next to each
  // other, and the position of each block by number.
  std::vector<Block *> Nested;
  std::vector<unsigned> Positions;

public:
  explicit LoopTree(const MIFunction &F);
  const Loop &getRoot() const { return Loops.front(); }
  // The innermost loop around B.
  Loop *getLoopFor(const Block &B) const { return BlockLoops[B.Number]; }
  bool isReachable(const Block &B) const { return BlockLoops[B.Number]; }
  unsigned getNumLoops() const { return Loops.size(); }
  const Loop &getLoop(unsigned Number) const { return Loops[Number]; }
  // The member of L that is or contains B, or null.
  Loop::Member getMember(const Loop &L, Block &B) const;
  // The blocks of L and of the loops below it.
  ArrayRef<Block *> getBlocks(const Loop &L) const {
    return ArrayRef<Block *>(Nested).slice(L.Begin, L.End - L.Begin);
  }
  // Where B is among the blocks of the root; ~0 for a block the entry does
  // not reach and for one newer than the tree.
  unsigned getPosition(const Block &B) const {
    return B.Number < Positions.size() ? Positions[B.Number] : ~0u;
  }
  // Whether B is in L or in a loop below it.
  bool contains(const Loop &L, const Block &B) const {
    unsigned Position = getPosition(B);
    return Position >= L.Begin && Position < L.End;
  }
};

// The probability of each outgoing edge of each reachable block: from the
// block's own numerators where it has them, else an estimate from the kind of
// each successor and from which edges leave the block's loop. Never zero.
class BranchProbabilities {
  std::vector<std::vector<double>> Probabilities;

public:
  explicit BranchProbabilities(const LoopTree &LT);
  ArrayRef<double> get(const Block &B) const { return Probabilities[B.Number]; }
};

// Expected visits of each block per call under BranchProbabilities: 0 for a
// block the entry does not reach.
class BlockFrequencies {
  std::vector<double> Frequencies;

public:
  BlockFrequencies(const LoopTree &LT, const BranchProbabilities &BP);
  double get(const Block &B) const { return Frequencies[B.Number]; }
  void set(const Block &B, double Frequency) {
    Frequencies[B.Number] = Frequency;
  }
};

// What the blocks of a function and their edges say by themselves. The passes
// behind the splitting of critical edges move, add and remove operations and
// block arguments only, so they share one.
struct CFGInfo {
  DomTree Dominators;
  LoopTree Loops;
  BranchProbabilities Probabilities;
  BlockFrequencies Frequencies;

  explicit CFGInfo(MIFunction &F)
      : Loops(F), Probabilities(Loops), Frequencies(Loops, Probabilities) {
    computeDominatorTree(Dominators, F);
  }
};

} // namespace lindwurm

namespace DomTreeBuilder {
extern template void Calculate<lindwurm::DomTree>(lindwurm::DomTree &DT);
} // namespace DomTreeBuilder

} // namespace llvm

#endif
