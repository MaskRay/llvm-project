//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Rewriter.h"
#include "clang/CIR/IR/Dominance.h"

#include "clang/CIR/IR/SideEffects.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/PostOrderIterator.h"

using namespace cir;

void Rewriter::replaceOp(Operation op, ValueRange newValues) {
  assert(op.getNumResults() == newValues.size() &&
         "wrong number of replacement values");
  if (!listener && newValues.size() == 1 && newValues[0].use_empty(op)) {
    if (getInsertionPoint() == Block::iterator(op))
      setInsertionPointAfter(op);
    op.replaceWith(newValues);
    return;
  }
  if (listener)
    getListener()->notifyOperationReplaced(op, newValues);
  for (auto [from, to] : llvm::zip_equal(op.getResults(), newValues))
    replaceAllUsesWith(from, to);
  eraseOp(op);
}

void Rewriter::replaceAllUsesWith(Value from, Value to) {
  for (OpOperand *use : users.replaceAllUsesWith(from, to))
    notifyModified(use->getOwner());
}

void Rewriter::replaceAllUsesWith(Block from, Block to) {
  SmallVector<Operation> users;
  for (Block pred : from.getPredecessors())
    users.push_back(pred.getTerminator());
  from.replaceAllUsesWith(to);
  for (Operation user : users)
    notifyModified(user);
}

void Rewriter::eraseOp(Operation op) {
  if (getInsertionPoint() == Block::iterator(op))
    setInsertionPointAfter(op);
  if (!listener) {
    op.erase();
    return;
  }
  // Users go before definitions, except in unreachable cycles.
  for (Region region : llvm::reverse(op.getRegions())) {
    while (!region.empty()) {
      SmallVector<Block> blocks =
          llvm::to_vector(llvm::post_order(region.front()));
      for (Block block : blocks)
        for (Operation nested :
             llvm::make_early_inc_range(llvm::reverse(block))) {
          nested.dropAllUses();
          eraseOp(nested);
        }
      for (Block block : blocks) {
        block.dropAllDefinedValueUses();
        for (Block pred : llvm::to_vector(block.getPredecessors()))
          for (BlockOperand &successor :
               pred.getTerminator().getBlockOperands())
            if (successor.get() == block)
              successor.drop();
        eraseBlock(block);
      }
    }
  }
  getListener()->notifyOperationErased(op);
  op.erase();
}

void Rewriter::eraseBlock(Block block) {
  assert(block.use_empty() && "block has uses");
  for (Operation op : llvm::make_early_inc_range(llvm::reverse(block)))
    eraseOp(op);
  if (listener)
    getListener()->notifyBlockErased(block);
  block.erase();
}

void Rewriter::inlineBlockBefore(Block source, Block dest,
                                 Block::iterator before, ValueRange argValues) {
  assert(source.getNumArguments() == argValues.size() &&
         "wrong number of argument values");
  for (auto [arg, value] : llvm::zip_equal(source.getArguments(), argValues))
    replaceAllUsesWith(arg, value);
  if (getInsertionBlock() == source)
    setInsertionPoint(dest, getInsertionPoint() == source.end()
                                ? before
                                : getInsertionPoint());
  if (!listener)
    dest.splice(before, source);
  while (!source.empty())
    moveOpBefore(source.front(), dest, before);
  eraseBlock(source);
}

void Rewriter::inlineRegionBefore(Region region, Region parent,
                                  Region::iterator before) {
  if (!listener) {
    parent.splice(before, region);
    return;
  }
  while (!region.empty()) {
    Block block = region.front();
    auto next = std::next(Region::iterator(block));
    parent.splice(before, region, block.getIterator(), next);
    listener->notifyBlockInserted(block, region, next);
  }
}

Block Rewriter::splitBlock(Block block, Block::iterator before) {
  if (!listener)
    return block.splitBlock(before);
  Block newBlock =
      createBlock(block.getParent(), std::next(Region::iterator(block)));
  while (before != block.end()) {
    Operation op = *before++;
    moveOpBefore(op, newBlock, newBlock.end());
  }
  return newBlock;
}

void Rewriter::moveOpBefore(Operation op, Block block, Block::iterator before) {
  InsertPoint previous(op.getBlock(), std::next(Block::iterator(op)));
  op.moveBefore(block, before);
  if (listener)
    listener->notifyOperationInserted(op, previous);
}

RewritePattern::~RewritePattern() = default;

namespace {
class GreedyDriver final : public Rewriter::Listener {
public:
  GreedyDriver(Region scope, Rewriter::Listener *next)
      : rewriter(scope.getContext(), this), scope(scope), next(next) {}
  void push(Operation op) {
    unsigned &position = getPosition(op);
    if (position)
      return;
    worklist.push_back(op);
    position = worklist.size();
  }
  void run(ArrayRef<const RewritePattern *> patterns);

  void notifyOperationInserted(Operation op,
                               OpBuilder::InsertPoint previous) override {
    if (next)
      next->notifyOperationInserted(op, previous);
    if (!previous.isSet())
      rewriter.getUsers().add(op);
    invalidateReachability(op);
    pushWithParents(op);
  }
  void notifyBlockInserted(Block block, Region previous,
                           Region::iterator previousIt) override {
    if (next)
      next->notifyBlockInserted(block, previous, previousIt);
    clearReachability();
  }
  void notifyOperationModified(Operation op) override {
    if (next)
      next->notifyOperationModified(op);
    invalidateReachability(op);
    pushWithParents(op);
  }
  void notifyOperationReplaced(Operation op, ValueRange values) override {
    if (next)
      next->notifyOperationReplaced(op, values);
  }
  void notifyOperationErased(Operation op) override;
  void notifyBlockErased(Block block) override {
    if (next)
      next->notifyBlockErased(block);
    clearReachability();
  }

private:
  void invalidateReachability(Operation op) {
    if (op.getNumSuccessors())
      clearReachability();
  }
  void clearReachability() {
    reachable.clear();
    lastReachable = nullptr;
  }
  void pushWithParents(Operation op);
  bool isReachable(Operation op);
  unsigned &getPosition(Operation op) {
    unsigned id = op.getId();
    if (id >= positions.size())
      positions.resize(llvm::NextPowerOf2(id));
    return positions[id];
  }

  Rewriter rewriter;
  Region scope;
  Rewriter::Listener *next;
  // An erased operation leaves a null entry.
  std::vector<Operation> worklist;
  // By id, one more than the position in the worklist, or 0.
  std::vector<unsigned> positions;
  // The blocks that the entry of the region reaches.
  DenseMap<Region, llvm::SmallPtrSet<Block, 8>> reachable;
  // The block of the last operation that was found to be reachable.
  Block lastReachable = nullptr;
};
} // namespace

void GreedyDriver::pushWithParents(Operation op) {
  SmallVector<Operation, 8> ops;
  for (; op; op = op.getParentOp()) {
    ops.push_back(op);
    if (op.getParentRegion() == scope) {
      for (Operation o : ops)
        push(o);
      return;
    }
  }
}

void GreedyDriver::notifyOperationErased(Operation op) {
  if (next)
    next->notifyOperationErased(op);
  invalidateReachability(op);
  // A definition with few other users may now be dead or match a pattern.
  for (Value operand : op.getOperands()) {
    Operation def = operand ? operand.getDefiningOp(op) : nullptr;
    if (!def)
      continue;
    if (!operand.hasNUsesOrMore(op, 2 + llvm::count(op.getOperands(), operand)))
      pushWithParents(def);
  }
  // The id may be reused.
  if (unsigned &position = getPosition(op)) {
    worklist[position - 1] = nullptr;
    position = 0;
  }
}

// An operation in an unreachable block may use its own result, so folding it
// need not end.
bool GreedyDriver::isReachable(Operation op) {
  Block opBlock = op.getBlock();
  if (opBlock && opBlock == lastReachable)
    return true;
  for (; op && op.getBlock(); op = op.getParentOp()) {
    Block block = op.getBlock();
    Region region = block.getParent();
    if (block != region.front()) {
      auto [it, isNew] = reachable.try_emplace(region);
      if (isNew)
        it->second.insert_range(llvm::depth_first(region.front()));
      if (!it->second.contains(block))
        return false;
    }
    if (region == scope)
      break;
  }
  lastReachable = opBlock;
  return true;
}

void GreedyDriver::run(ArrayRef<const RewritePattern *> patterns) {
  while (!worklist.empty()) {
    Operation op = worklist.back();
    worklist.pop_back();
    if (!op)
      continue;
    getPosition(op) = 0;
    if (!isReachable(op))
      continue;
    if (isOpTriviallyDead(op)) {
      rewriter.eraseOp(op);
      continue;
    }
    rewriter.setInsertionPoint(op);
    if (!op.hasTrait(OpTrait::ConstantLike)) {
      SmallVector<Value> results;
      if (succeeded(rewriter.tryFold(op, results))) {
        // Without results `op` was changed in place.
        if (results.empty())
          rewriter.getUsers().add(op);
        else
          rewriter.replaceOp(op, results);
        continue;
      }
    }
    for (const RewritePattern *pattern : patterns) {
      rewriter.setInsertionPoint(op);
      if (succeeded(pattern->matchAndRewrite(op, rewriter)))
        break;
    }
  }
}

void cir::applyPatternsGreedily(ArrayRef<Operation> ops, Region scope,
                                ArrayRef<const RewritePattern *> patterns,
                                Rewriter::Listener *listener) {
  if (ops.empty())
    return;
  GreedyDriver driver(scope, listener);
  for (Operation op : ops)
    driver.push(op);
  driver.run(patterns);
}
