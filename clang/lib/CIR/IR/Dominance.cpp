//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/GenericDomTree.h"
#include "llvm/Support/GenericDomTreeConstruction.h"

using namespace cir;
using namespace cir::detail;

// The dominator trees need pointers to the blocks.
struct ToImpl {
  BlockImpl *operator()(Block block) const { return block.getImpl(); }
};
template <typename IteratorT> struct BlockTraits {
  using ChildIteratorType = llvm::mapped_iterator<IteratorT, ToImpl>;
  using NodeRef = BlockImpl *;
  static unsigned getNumber(const BlockImpl *n) { return n->number; }
};
template <typename BaseT> struct RegionTraits : BaseT {
  using nodes_iterator = llvm::mapped_iterator<Region::iterator, ToImpl>;
  static BlockImpl *getEntryNode(RegionImpl *region) {
    return Region(region).front().getImpl();
  }
  static nodes_iterator nodes_begin(RegionImpl *region) {
    return {Region(region).begin(), ToImpl()};
  }
  static nodes_iterator nodes_end(RegionImpl *region) {
    return {Region(region).end(), ToImpl()};
  }
  static unsigned getMaxNumber(RegionImpl *region) {
    return region->nextBlockNumber;
  }
  static unsigned getNumberEpoch(RegionImpl *) { return 0; }
};

namespace llvm {
template <>
struct GraphTraits<BlockImpl *> : BlockTraits<Block::succ_iterator> {
  static NodeRef getEntryNode(NodeRef n) { return n; }
  static ChildIteratorType child_begin(NodeRef n) {
    return {Block(n).succ_begin(), ToImpl()};
  }
  static ChildIteratorType child_end(NodeRef n) {
    return {Block(n).succ_end(), ToImpl()};
  }
};
template <>
struct GraphTraits<const BlockImpl *> : BlockTraits<Block::succ_iterator> {
  using NodeRef = const BlockImpl *;
};
template <>
struct GraphTraits<Inverse<BlockImpl *>> : BlockTraits<Block::pred_iterator> {
  static NodeRef getEntryNode(Inverse<NodeRef> g) { return g.Graph; }
  static ChildIteratorType child_begin(NodeRef n) {
    return {Block(n).pred_begin(), ToImpl()};
  }
  static ChildIteratorType child_end(NodeRef n) {
    return {Block(n).pred_end(), ToImpl()};
  }
};
template <>
struct GraphTraits<RegionImpl *> : RegionTraits<GraphTraits<BlockImpl *>> {};
template <>
struct GraphTraits<Inverse<RegionImpl *>>
    : RegionTraits<GraphTraits<Inverse<BlockImpl *>>> {
  static NodeRef getEntryNode(Inverse<RegionImpl *> g) {
    return RegionTraits::getEntryNode(g.Graph);
  }
};
} // namespace llvm

template <bool IsPostDom>
DominanceInfoBase<IsPostDom>::DominanceInfoBase() = default;
template <bool IsPostDom>
DominanceInfoBase<IsPostDom>::DominanceInfoBase(DominanceInfoBase &&) = default;
template <bool IsPostDom>
DominanceInfoBase<IsPostDom>::~DominanceInfoBase() = default;

template <bool IsPostDom> void DominanceInfoBase<IsPostDom>::invalidate() {
  trees.clear();
}
template <bool IsPostDom>
void DominanceInfoBase<IsPostDom>::invalidate(Region region, bool recursive) {
  trees.erase(region);
  if (recursive)
    for (Operation op : region.getOps())
      op.walk([&](Region r) { trees.erase(r); });
}

template <bool IsPostDom>
auto DominanceInfoBase<IsPostDom>::getDomTree(Region region) const
    -> DomTree & {
  assert(!region.hasOneBlock() && "a single block has no dominator tree");
  std::unique_ptr<DomTree> &tree = trees[region];
  if (!tree) {
    tree = std::make_unique<DomTree>();
    tree->recalculate(*region.getImpl());
  }
  return *tree;
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::hasSSADominance(Region region) const {
  return !region.hasOneBlock() ||
         !llvm::isa_and_nonnull<Module>(region.getParentOp());
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::isReachableFromEntry(Block block) const {
  return block.isEntryBlock() ||
         getDomTree(block.getParent()).isReachableFromEntry(block.getImpl());
}

static unsigned getDepth(Block block) {
  unsigned depth = 0;
  for (Operation op = block.getParentOp(); op; op = op.getParentOp())
    ++depth;
  return depth;
}

template <bool IsPostDom>
Block DominanceInfoBase<IsPostDom>::findNearestCommonDominator(Block a,
                                                               Block b) const {
  if (!a || !b || a == b)
    return a == b ? a : Block();
  auto getAncestorBlock = [](Block block) {
    Operation op = block.getParentOp();
    return op ? op.getBlock() : Block();
  };
  unsigned aDepth = getDepth(a), bDepth = getDepth(b);
  for (; aDepth > bDepth; --aDepth)
    a = getAncestorBlock(a);
  for (; bDepth > aDepth; --bDepth)
    b = getAncestorBlock(b);
  while (a && b && a.getParent() != b.getParent()) {
    a = getAncestorBlock(a);
    b = getAncestorBlock(b);
  }
  if (!a || !b || a == b)
    return a == b ? a : Block();
  return Block(getDomTree(a.getParent())
                   .findNearestCommonDominator(a.getImpl(), b.getImpl()));
}

static bool isBefore(Block block, Block::iterator a, Block::iterator b) {
  if (a == b || a == block.end())
    return false;
  return b == block.end() || a->isBeforeInBlock(*b);
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::properlyDominatesImpl(
    Block aBlock, Block::iterator aIt, Block bBlock, Block::iterator bIt,
    bool enclosingOk) const {
  assert(aBlock && bBlock && "expected non-null blocks");
  if (aBlock == bBlock && aIt == bIt)
    return !hasSSADominance(aBlock);

  // Compare with the ancestor of b that is in the region of a.
  Region aRegion = aBlock.getParent();
  if (aRegion != bBlock.getParent()) {
    Operation bParent = bBlock.getParentOp();
    Operation b = aRegion && bParent ? aRegion.findAncestorOpInRegion(bParent)
                                     : Operation();
    if (!b)
      return false;
    bBlock = b.getBlock();
    bIt = b.getIterator();
    if (aBlock == bBlock && aIt == bIt && enclosingOk)
      return true;
  }

  if (aBlock == bBlock) {
    if (!hasSSADominance(aBlock))
      return true;
    return IsPostDom ? isBefore(aBlock, bIt, aIt) : isBefore(aBlock, aIt, bIt);
  }
  return getDomTree(aRegion).properlyDominates(aBlock.getImpl(),
                                               bBlock.getImpl());
}

template class detail::DominanceInfoBase<false>;
template class detail::DominanceInfoBase<true>;

bool DominanceInfo::properlyDominates(Value a, Operation b) const {
  if (BlockArgument arg = a.getAsArgument(b))
    return dominates(arg.getOwner(b), b.getBlock());
  return properlyDominates(a.getDefiningOp(b), b, /*enclosingOk=*/false);
}
