//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Rewriting of operations in place, and a worklist driver for patterns.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_REWRITER_H
#define CLANG_CIR_IR_REWRITER_H

#include "clang/CIR/IR/Builder.h"

namespace cir {

// A builder that also replaces and erases, and tells its listener about it.
class Rewriter : public OpBuilder {
public:
  struct Listener : OpBuilder::Listener {
    virtual void notifyOperationModified(Operation) {}
    // Called before the uses are replaced.
    virtual void notifyOperationReplaced(Operation, ValueRange) {}
    virtual void notifyOperationErased(Operation) {}
    virtual void notifyBlockErased(Block) {}
  };

  explicit Rewriter(Context *ctx, Listener *listener = nullptr)
      : OpBuilder(ctx, listener), users(*this) {}
  explicit Rewriter(Operation op, Listener *listener = nullptr)
      : OpBuilder(op, listener), users(*this) {}
  void setListener(Listener *l) { listener = l; }
  Listener *getListener() const { return static_cast<Listener *>(listener); }

  void replaceOp(Operation op, ValueRange newValues);
  void replaceOp(Operation op, Operation newOp) {
    replaceOp(op, newOp.getResults());
  }
  template <typename OpTy, typename... Args>
  OpTy replaceOpWithNewOp(Operation op, Args &&...args) {
    auto newOp = OpTy::create(*this, op.getLoc(), std::forward<Args>(args)...);
    replaceOp(op, newOp);
    return newOp;
  }
  void replaceAllUsesWith(Value from, Value to);
  void replaceAllUsesWith(Block from, Block to);
  void eraseOp(Operation op);
  // `block` has no uses and neither have the results of its operations.
  void eraseBlock(Block block);

  // Moves the operations of `source`, whose arguments become `argValues`, and
  // erases it.
  void inlineBlockBefore(Block source, Block dest, Block::iterator before,
                         ValueRange argValues = {});
  void inlineBlockBefore(Block source, Operation op,
                         ValueRange argValues = {}) {
    inlineBlockBefore(source, op.getBlock(), Block::iterator(op), argValues);
  }
  void mergeBlocks(Block source, Block dest, ValueRange argValues = {}) {
    inlineBlockBefore(source, dest, dest.end(), argValues);
  }
  // Moves the blocks of `region`.
  void inlineRegionBefore(Region region, Region parent,
                          Region::iterator before);
  void inlineRegionBefore(Region region, Block before) {
    inlineRegionBefore(region, before.getParent(), Region::iterator(before));
  }
  // The new block has the operations from `before` on.
  Block splitBlock(Block block, Block::iterator before);
  void moveOpBefore(Operation op, Operation before) {
    moveOpBefore(op, before.getBlock(), Block::iterator(before));
  }
  void moveOpBefore(Operation op, Block block, Block::iterator before);

  Users &getUsers() { return users; }

  template <typename CallableT>
  void modifyOpInPlace(Operation op, CallableT &&callable) {
    callable();
    users.add(op);
    notifyModified(op);
  }

private:
  void notifyModified(Operation op) {
    if (listener)
      getListener()->notifyOperationModified(op);
  }

  Users users;
};

struct RewritePattern {
  virtual ~RewritePattern();
  // Fails without having changed anything if the pattern does not apply.
  virtual LogicalResult matchAndRewrite(Operation op, Rewriter &) const = 0;
};

template <typename OpT> struct OpRewritePattern : RewritePattern {
  LogicalResult matchAndRewrite(Operation op, Rewriter &rewriter) const final {
    if (auto typedOp = llvm::dyn_cast<OpT>(op))
      return matchAndRewrite(typedOp, rewriter);
    return failure();
  }
  virtual LogicalResult matchAndRewrite(OpT op, Rewriter &rewriter) const = 0;
};

// Folds, erases if dead and rewrites `ops` and whatever that adds or changes in
// `scope`, last operation first, until nothing applies.
void applyPatternsGreedily(ArrayRef<Operation> ops, Region scope,
                           ArrayRef<const RewritePattern *> patterns,
                           Rewriter::Listener *listener = nullptr);

} // namespace cir

#endif // CLANG_CIR_IR_REWRITER_H
