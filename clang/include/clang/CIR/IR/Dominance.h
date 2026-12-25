//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Dominance and post-dominance between blocks, operations and values, including
// those in nested regions.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_DOMINANCE_H
#define CLANG_CIR_IR_DOMINANCE_H

#include "clang/CIR/IR/Operation.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/Support/GenericDomTree.h"

namespace llvm {
template <> struct GraphTraits<cir::Block *> {
  using ChildIteratorType = cir::Block::succ_iterator;
  using Node = cir::Block;
  using NodeRef = cir::Block *;
  static NodeRef getEntryNode(NodeRef block) { return block; }
  static ChildIteratorType child_begin(NodeRef n) { return n->succ_begin(); }
  static ChildIteratorType child_end(NodeRef n) { return n->succ_end(); }
  static unsigned getNumber(const cir::Block *n) { return n->getNumber(); }
};
template <> struct GraphTraits<const cir::Block *> {
  using NodeRef = const cir::Block *;
  static unsigned getNumber(NodeRef n) { return n->getNumber(); }
};
template <> struct GraphTraits<Inverse<cir::Block *>> {
  using ChildIteratorType = cir::Block::pred_iterator;
  using Node = cir::Block;
  using NodeRef = cir::Block *;
  static NodeRef getEntryNode(Inverse<NodeRef> g) { return g.Graph; }
  static ChildIteratorType child_begin(NodeRef n) { return n->pred_begin(); }
  static ChildIteratorType child_end(NodeRef n) { return n->pred_end(); }
};
template <>
struct GraphTraits<cir::Region *> : public GraphTraits<cir::Block *> {
  using GraphType = cir::Region *;
  using nodes_iterator = pointer_iterator<cir::Region::iterator>;
  static NodeRef getEntryNode(GraphType region) { return &region->front(); }
  static nodes_iterator nodes_begin(GraphType region) {
    return nodes_iterator(region->begin());
  }
  static nodes_iterator nodes_end(GraphType region) {
    return nodes_iterator(region->end());
  }
  static unsigned getMaxNumber(GraphType region) {
    return region->getMaxBlockNumber();
  }
  static unsigned getNumberEpoch(GraphType) { return 0; }
};
template <>
struct GraphTraits<Inverse<cir::Region *>>
    : public GraphTraits<Inverse<cir::Block *>> {
  using GraphType = Inverse<cir::Region *>;
  using nodes_iterator = pointer_iterator<cir::Region::iterator>;
  static NodeRef getEntryNode(GraphType g) { return &g.Graph->front(); }
  static nodes_iterator nodes_begin(GraphType g) {
    return nodes_iterator(g.Graph->begin());
  }
  static nodes_iterator nodes_end(GraphType g) {
    return nodes_iterator(g.Graph->end());
  }
};
} // namespace llvm

extern template class llvm::DominatorTreeBase<cir::Block, false>;
extern template class llvm::DominatorTreeBase<cir::Block, true>;
extern template class llvm::DomTreeNodeBase<cir::Block>;

namespace cir {
using DominanceInfoNode = llvm::DomTreeNodeBase<Block>;

namespace detail {
// Trees are built on demand and kept until invalidated. Only regions with more
// than one block have one.
template <bool IsPostDom> class DominanceInfoBase {
public:
  using DomTree = llvm::DominatorTreeBase<Block, IsPostDom>;

  // Call after a change to the control flow graph.
  void invalidate() { trees.clear(); }
  void invalidate(Region *region, bool recursive = true);

  // The nearest block that dominates both, or null if they are not in a common
  // region.
  Block *findNearestCommonDominator(Block *a, Block *b) const;
  template <typename BlockRangeT>
  Block *findNearestCommonDominator(BlockRangeT &&blocks) const {
    Block *dom = nullptr;
    for (auto [i, block] : llvm::enumerate(blocks)) {
      dom = i ? findNearestCommonDominator(dom, block) : block;
      if (!dom)
        break;
    }
    return dom;
  }

  DominanceInfoNode *getRootNode(Region *region) const {
    return getDomTree(region).getRootNode();
  }
  DominanceInfoNode *getNode(Block *block) const {
    return getDomTree(block->getParent()).getNode(block);
  }
  bool isReachableFromEntry(Block *block) const;

  // Whether a use must follow its definition. False for the body of a module.
  bool hasSSADominance(Region *region) const;
  bool hasSSADominance(Block *block) const {
    return hasSSADominance(block->getParent());
  }

  // The region must have more than one block.
  DomTree &getDomTree(Region *region) const;

protected:
  bool properlyDominatesImpl(Block *aBlock, Block::iterator aIt, Block *bBlock,
                             Block::iterator bIt, bool enclosingOk) const;

private:
  mutable DenseMap<Region *, std::unique_ptr<DomTree>> trees;
};
extern template class DominanceInfoBase<false>;
extern template class DominanceInfoBase<true>;
} // namespace detail

class DominanceInfo : public detail::DominanceInfoBase<false> {
public:
  // Unless `enclosingOk`, an op does not dominate those in its regions.
  bool properlyDominates(Operation *a, Operation *b,
                         bool enclosingOk = true) const {
    return properlyDominates(a->getBlock(), a->getIterator(), b->getBlock(),
                             b->getIterator(), enclosingOk);
  }
  bool dominates(Operation *a, Operation *b) const {
    return a == b || properlyDominates(a, b);
  }

  // Whether `b` can use `a`.
  bool properlyDominates(Value a, Operation *b) const;
  bool dominates(Value a, Operation *b) const {
    return a.getDefiningOp() == b || properlyDominates(a, b);
  }

  bool properlyDominates(Block *a, Block *b) const {
    return properlyDominates(a, a->begin(), b, b->begin());
  }
  bool dominates(Block *a, Block *b) const {
    return a == b || properlyDominates(a, b);
  }

  bool properlyDominates(Block *aBlock, Block::iterator aIt, Block *bBlock,
                         Block::iterator bIt, bool enclosingOk = true) const {
    return properlyDominatesImpl(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
  bool dominates(Block *aBlock, Block::iterator aIt, Block *bBlock,
                 Block::iterator bIt, bool enclosingOk = true) const {
    return (aBlock == bBlock && aIt == bIt) ||
           properlyDominates(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
};

class PostDominanceInfo : public detail::DominanceInfoBase<true> {
public:
  bool properlyPostDominates(Operation *a, Operation *b,
                             bool enclosingOk = true) const {
    return properlyPostDominates(a->getBlock(), a->getIterator(), b->getBlock(),
                                 b->getIterator(), enclosingOk);
  }
  bool postDominates(Operation *a, Operation *b) const {
    return a == b || properlyPostDominates(a, b);
  }

  bool properlyPostDominates(Block *a, Block *b) const {
    return properlyPostDominates(a, a->end(), b, b->end());
  }
  bool postDominates(Block *a, Block *b) const {
    return a == b || properlyPostDominates(a, b);
  }

  bool properlyPostDominates(Block *aBlock, Block::iterator aIt, Block *bBlock,
                             Block::iterator bIt,
                             bool enclosingOk = true) const {
    return properlyDominatesImpl(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
  bool postDominates(Block *aBlock, Block::iterator aIt, Block *bBlock,
                     Block::iterator bIt, bool enclosingOk = true) const {
    return (aBlock == bBlock && aIt == bIt) ||
           properlyPostDominates(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
};

} // namespace cir

namespace llvm {
template <> struct GraphTraits<cir::DominanceInfoNode *> {
  using ChildIteratorType = cir::DominanceInfoNode::const_iterator;
  using NodeRef = cir::DominanceInfoNode *;
  static NodeRef getEntryNode(NodeRef n) { return n; }
  static ChildIteratorType child_begin(NodeRef n) { return n->begin(); }
  static ChildIteratorType child_end(NodeRef n) { return n->end(); }
};
} // namespace llvm

#endif // CLANG_CIR_IR_DOMINANCE_H
