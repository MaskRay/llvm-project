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

namespace llvm {
template <typename NodeT, bool IsPostDom> class DominatorTreeBase;

template <> struct GraphTraits<cir::Block> {
  using ChildIteratorType = cir::Block::succ_iterator;
  using NodeRef = cir::Block;
  static NodeRef getEntryNode(NodeRef block) { return block; }
  static ChildIteratorType child_begin(NodeRef n) { return n.succ_begin(); }
  static ChildIteratorType child_end(NodeRef n) { return n.succ_end(); }
  static unsigned getNumber(NodeRef n) { return n.getNumber(); }
};
} // namespace llvm

namespace cir {
namespace detail {
// Trees are built on demand and kept until invalidated. Only regions with more
// than one block have one.
template <bool IsPostDom> class DominanceInfoBase {
public:
  DominanceInfoBase();
  DominanceInfoBase(DominanceInfoBase &&);
  ~DominanceInfoBase();

  // Call after a change to the control flow graph.
  void invalidate();
  void invalidate(Region region, bool recursive = true);

  // The nearest block that dominates both, or null if they are not in a common
  // region.
  Block findNearestCommonDominator(Block a, Block b) const;
  template <typename BlockRangeT>
  Block findNearestCommonDominator(BlockRangeT &&blocks) const {
    Block dom = nullptr;
    for (auto [i, block] : llvm::enumerate(blocks)) {
      dom = i ? findNearestCommonDominator(dom, block) : block;
      if (!dom)
        break;
    }
    return dom;
  }

  bool isReachableFromEntry(Block block) const;

  // Whether a use must follow its definition. False for the body of a module.
  bool hasSSADominance(Region region) const;
  bool hasSSADominance(Block block) const {
    return hasSSADominance(block.getParent());
  }

protected:
  bool properlyDominatesImpl(Block aBlock, Block::iterator aIt, Block bBlock,
                             Block::iterator bIt, bool enclosingOk) const;

private:
  using DomTree = llvm::DominatorTreeBase<BlockImpl, IsPostDom>;
  // The region must have more than one block.
  DomTree &getDomTree(Region region) const;

  mutable DenseMap<Region, std::unique_ptr<DomTree>> trees;
};
extern template class DominanceInfoBase<false>;
extern template class DominanceInfoBase<true>;
} // namespace detail

class DominanceInfo : public detail::DominanceInfoBase<false> {
public:
  // Unless `enclosingOk`, an op does not dominate those in its regions.
  bool properlyDominates(Operation a, Operation b,
                         bool enclosingOk = true) const {
    return properlyDominates(a.getBlock(), a.getIterator(), b.getBlock(),
                             b.getIterator(), enclosingOk);
  }
  bool dominates(Operation a, Operation b) const {
    return a == b || properlyDominates(a, b);
  }

  // Whether `b` can use `a`.
  bool properlyDominates(Value a, Operation b) const;
  bool dominates(Value a, Operation b) const {
    return a.getDefiningOp(b) == b || properlyDominates(a, b);
  }

  bool properlyDominates(Block a, Block b) const {
    return properlyDominates(a, a.begin(), b, b.begin());
  }
  bool dominates(Block a, Block b) const {
    return a == b || properlyDominates(a, b);
  }

  bool properlyDominates(Block aBlock, Block::iterator aIt, Block bBlock,
                         Block::iterator bIt, bool enclosingOk = true) const {
    return properlyDominatesImpl(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
  bool dominates(Block aBlock, Block::iterator aIt, Block bBlock,
                 Block::iterator bIt, bool enclosingOk = true) const {
    return (aBlock == bBlock && aIt == bIt) ||
           properlyDominates(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
};

class PostDominanceInfo : public detail::DominanceInfoBase<true> {
public:
  bool properlyPostDominates(Operation a, Operation b,
                             bool enclosingOk = true) const {
    return properlyPostDominates(a.getBlock(), a.getIterator(), b.getBlock(),
                                 b.getIterator(), enclosingOk);
  }
  bool postDominates(Operation a, Operation b) const {
    return a == b || properlyPostDominates(a, b);
  }

  bool properlyPostDominates(Block a, Block b) const {
    return properlyPostDominates(a, a.end(), b, b.end());
  }
  bool postDominates(Block a, Block b) const {
    return a == b || properlyPostDominates(a, b);
  }

  bool properlyPostDominates(Block aBlock, Block::iterator aIt, Block bBlock,
                             Block::iterator bIt,
                             bool enclosingOk = true) const {
    return properlyDominatesImpl(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
  bool postDominates(Block aBlock, Block::iterator aIt, Block bBlock,
                     Block::iterator bIt, bool enclosingOk = true) const {
    return (aBlock == bBlock && aIt == bIt) ||
           properlyPostDominates(aBlock, aIt, bBlock, bIt, enclosingOk);
  }
};

} // namespace cir

#endif // CLANG_CIR_IR_DOMINANCE_H
