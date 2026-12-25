//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/Support/GenericDomTreeConstruction.h"

using namespace cir;
using namespace cir::detail;

template class llvm::DominatorTreeBase<Block, false>;
template class llvm::DominatorTreeBase<Block, true>;
template class llvm::DomTreeNodeBase<Block>;

template <bool IsPostDom>
void DominanceInfoBase<IsPostDom>::invalidate(Region *region, bool recursive) {
  trees.erase(region);
  if (recursive)
    for (Operation &op : region->getOps())
      op.walk([&](Region *r) { trees.erase(r); });
}

template <bool IsPostDom>
auto DominanceInfoBase<IsPostDom>::getDomTree(Region *region) const
    -> DomTree & {
  assert(!region->hasOneBlock() && "a single block has no dominator tree");
  std::unique_ptr<DomTree> &tree = trees[region];
  if (!tree) {
    tree = std::make_unique<DomTree>();
    tree->recalculate(*region);
  }
  return *tree;
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::hasSSADominance(Region *region) const {
  return !region->hasOneBlock() ||
         !llvm::isa_and_nonnull<Module>(region->getParentOp());
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::isReachableFromEntry(Block *block) const {
  return block->isEntryBlock() ||
         getDomTree(block->getParent()).isReachableFromEntry(block);
}

static unsigned getDepth(Block *block) {
  unsigned depth = 0;
  for (Operation *op = block->getParentOp(); op; op = op->getParentOp())
    ++depth;
  return depth;
}

template <bool IsPostDom>
Block *
DominanceInfoBase<IsPostDom>::findNearestCommonDominator(Block *a,
                                                         Block *b) const {
  if (!a || !b || a == b)
    return a == b ? a : nullptr;
  auto getAncestorBlock = [](Block *block) {
    Operation *op = block->getParentOp();
    return op ? op->getBlock() : nullptr;
  };
  unsigned aDepth = getDepth(a), bDepth = getDepth(b);
  for (; aDepth > bDepth; --aDepth)
    a = getAncestorBlock(a);
  for (; bDepth > aDepth; --bDepth)
    b = getAncestorBlock(b);
  while (a && b && a->getParent() != b->getParent()) {
    a = getAncestorBlock(a);
    b = getAncestorBlock(b);
  }
  if (!a || !b || a == b)
    return a == b ? a : nullptr;
  return getDomTree(a->getParent()).findNearestCommonDominator(a, b);
}

static bool isBefore(Block *block, Block::iterator a, Block::iterator b) {
  if (a == b || a == block->end())
    return false;
  return b == block->end() || a->isBeforeInBlock(&*b);
}

template <bool IsPostDom>
bool DominanceInfoBase<IsPostDom>::properlyDominatesImpl(
    Block *aBlock, Block::iterator aIt, Block *bBlock, Block::iterator bIt,
    bool enclosingOk) const {
  assert(aBlock && bBlock && "expected non-null blocks");
  if (aBlock == bBlock && aIt == bIt)
    return !hasSSADominance(aBlock);

  // Compare with the ancestor of b that is in the region of a.
  Region *aRegion = aBlock->getParent();
  if (aRegion != bBlock->getParent()) {
    Operation *bParent = bBlock->getParentOp();
    Operation *b = aRegion && bParent
                       ? aRegion->findAncestorOpInRegion(*bParent)
                       : nullptr;
    if (!b)
      return false;
    bBlock = b->getBlock();
    bIt = b->getIterator();
    if (aBlock == bBlock && aIt == bIt && enclosingOk)
      return true;
  }

  if (aBlock == bBlock) {
    if (!hasSSADominance(aBlock))
      return true;
    return IsPostDom ? isBefore(aBlock, bIt, aIt) : isBefore(aBlock, aIt, bIt);
  }
  return getDomTree(aRegion).properlyDominates(aBlock, bBlock);
}

template class detail::DominanceInfoBase<false>;
template class detail::DominanceInfoBase<true>;

bool DominanceInfo::properlyDominates(Value a, Operation *b) const {
  if (auto arg = llvm::dyn_cast<BlockArgument>(a))
    return dominates(arg.getOwner(), b->getBlock());
  return properlyDominates(a.getDefiningOp(), b, /*enclosingOk=*/false);
}
