//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements pass that canonicalizes CIR operations, eliminating
// redundant branches, empty scopes, and other unnecessary operations.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/Rewriter.h"
#include "clang/CIR/MissingFeatures.h"

using namespace cir;

static bool isTrivial(Region region) {
  assert(!region.empty() && "a cleanup must not be empty");
  return region.hasOneBlock() && llvm::hasSingleElement(region.front()) &&
         isa<YieldOp>(region.front().front());
}

// Whether `dst` is after `src`, with no cleanup from there to the end of `dst`.
static bool isFollowedBy(Block src, Block dst) {
  for (Block block = src.getNextNode(); block; block = block.getNextNode()) {
    if (!block.getOps<CleanupOp>().empty())
      return false;
    if (block == dst)
      return true;
  }
  return false;
}

namespace {
// Merges blocks connected by a unique unconditional branch.
//
//   ^bb0:              ^bb0:
//     ...                ...
//     cir.br ^bb1  =>    ...
//   ^bb1:                cir.return
//     ...
//     cir.return
struct MergeBlocks final : OpRewritePattern<BrOp> {
  LogicalResult matchAndRewrite(BrOp op, Rewriter &rewriter) const override {
    Block src = op->getBlock();
    Block dst = op.getDest();

    // Do not fold self-loops.
    if (src == dst)
      return failure();

    // Only merge when this is the unique edge between the blocks.
    if (src.getNumSuccessors() != 1 || dst.getSinglePredecessor() != src)
      return failure();

    // A cleanup covers what is written after it, so a block cannot move across
    // one.
    if (isa<CleanupScopeOp>(src.getParentOp()) && src.getNextNode() != dst &&
        !isFollowedBy(src, dst))
      return failure();

    // Other predecessors of a block that starts with a label are symbolic.
    if (isa<LabelOp>(dst.front()))
      return failure();

    // The merged block takes the source's place in the region. Keep a region
    // exit in the last block, where the cir.await verifier expects it.
    if (src.getNextNode() != dst && dst == dst.getParent().back() &&
        isa<RegionBranchTerminatorOpInterface>(dst.getTerminator()))
      return failure();

    // An operand that is an argument of the destination itself (possible in an
    // unreachable cycle) would be replaced by itself, leaving its other uses
    // dangling once the destination is erased.
    if (llvm::any_of(op.getDestOperands(), [&](Value operand) {
          BlockArgument arg = operand.getAsArgument(op);
          return arg && arg.getOwner(op) == dst;
        }))
      return failure();

    // Copy the operands out: erasing the branch frees its operand storage.
    SmallVector<Value> operands(op.getDestOperands());
    rewriter.eraseOp(op);
    rewriter.mergeBlocks(dst, src, operands);
    return success();
  }
};

// Removes cleanups that do nothing, or that cannot run, and scopes without
// cleanups.
struct SimplifyCleanupScope final : OpRewritePattern<CleanupScopeOp> {
  LogicalResult matchAndRewrite(CleanupScopeOp op,
                                Rewriter &rewriter) const override {
    Region body = op.getBodyRegion();
    bool hasCleanup = false, changed = false;
    for (Block block : body)
      for (Operation o : llvm::make_early_inc_range(block)) {
        auto cleanup = dyn_cast<CleanupOp>(o);
        if (!cleanup)
          continue;
        // Nothing that could throw follows.
        bool isLast = cleanup.getCleanupKind() == CleanupKind::EH &&
                      isa_and_present<YieldOp>(cleanup.getNextNode()) &&
                      !block.getNextNode();
        if (isLast || isTrivial(cleanup.getCleanupRegion())) {
          rewriter.eraseOp(cleanup);
          changed = true;
        } else {
          hasCleanup = true;
        }
      }
    if (hasCleanup || !body.hasOneBlock())
      return success(changed);
    if (isTrivial(body)) {
      rewriter.eraseOp(op);
      return success();
    }

    Block bodyBlock = body.front();
    Operation yield = bodyBlock.getTerminator();
    if (!isa<YieldOp>(yield))
      return success(changed);

    // A cir.label must start its block, and inlining could put it behind other
    // operations, so keep a body that starts with one.
    if (isa<LabelOp>(bodyBlock.front()))
      return success(changed);

    rewriter.inlineBlockBefore(bodyBlock, op);
    rewriter.eraseOp(yield);
    rewriter.eraseOp(op);
    return success();
  }
};

// Not every operation is rewritten: that would remove operations that static
// analysis can diagnose.
struct CIRCanonicalizePass : Pass {
  CIRCanonicalizePass() : Pass("CIRCanonicalize", "cir-canonicalize") {}
  void runOnModule() override;
};
} // namespace

void CIRCanonicalizePass::runOnModule() {
  SmallVector<Operation, 16> ops;
  getModule().walk([&](Operation op) {
    assert(!MissingFeatures::tryOp());
    assert(!MissingFeatures::callOp());

    // Many operations are here only for the driver to fold them.
    if (isa<BrOp, BrCondOp, BuiltinIntCastOp, CastOp, ScopeOp, SwitchOp,
            SelectOp, IncOp, DecOp, MinusOp, FNegOp, NotOp, AddOp, SubOp, MulOp,
            DivOp, RemOp, AndOp, OrOp, XorOp, ShiftOp, MaxOp, MinOp,
            ComplexCreateOp, ComplexImagOp, ComplexRealOp, VecCmpOp, VecFCmpOp,
            VecCreateOp, VecExtractOp, VecShuffleOp, VecShuffleDynamicOp,
            VecTernaryOp, BitClrsbOp, BitClzOp, BitCtzOp, BitFfsOp, BitParityOp,
            BitPopcountOp, BitReverseOp, ByteSwapOp, RotateOp, ConstantOp,
            CleanupScopeOp>(op))
      ops.push_back(op);
  });

  MergeBlocks mergeBlocks;
  SimplifyCleanupScope simplifyCleanupScope;
  applyPatternsGreedily(ops, getModule().getBodyRegion(),
                        {&mergeBlocks, &simplifyCleanupScope});
}

std::unique_ptr<Pass> cir::createCIRCanonicalizePass() {
  return std::make_unique<CIRCanonicalizePass>();
}
