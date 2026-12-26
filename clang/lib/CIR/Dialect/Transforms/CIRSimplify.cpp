//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Rewriter.h"
#include "clang/CIR/MissingFeatures.h"

using namespace cir;

namespace {
// Dominance information that stays coherent while patterns rewrite the IR.
// DominanceInfo caches per region and never notices IR edits, so this doubles
// as the rewrite listener and drops a region's cached tree whenever its block
// list changes. Successor edits would need notifyOperationModified as well; no
// pattern here makes any.
class RewriteDominanceInfo final : public Rewriter::Listener {
public:
  DominanceInfo &getDominanceInfo() { return domInfo; }

  void notifyBlockInserted(Block block, Region previous,
                           Region::iterator previousIt) override {
    domInfo.invalidate(block.getParent(), /*recursive=*/false);
    if (previous)
      domInfo.invalidate(previous, /*recursive=*/false);
  }

  void notifyBlockErased(Block block) override {
    domInfo.invalidate(block.getParent(), /*recursive=*/false);
  }

private:
  DominanceInfo domInfo;
};

} // namespace

// Find the `cir.store` operation that stores to the given alloca and dominates
// the given load operation. Dominance calculation is done through the given
// DominanceInfo object.
//
// Return null if no such store operation exists or if multiple store
// operations satisfy the criteria.
static StoreOp findDominatingInitOp(AllocaOp alloca, LoadOp load,
                                    const DominanceInfo &domInfo,
                                    Users &users) {
  StoreOp result;

  // Walk through all uses of the alloca and visit the store operations that
  // store to the alloca
  for (OpOperand *use : users.getUses(alloca)) {
    auto store = dyn_cast<StoreOp>(use->getOwner());
    if (!store)
      continue;

    // `cir.store` has two operands, we're only interested if the store is
    // storing into the alloca, not if the store is storing the address of the
    // alloca slot into somewhere else
    if (use != &store.getAddrMutable())
      continue;

    if (domInfo.dominates(store, load)) {
      if (result) {
        // If we have already found a dominating store, then there are multiple
        // dominating stores, we intentionally don't simplify the load.
        return {};
      }
      result = store;
    }
  }

  return result;
}

namespace {
// Simplify `cir.load` that loads from an alloca marked as "constant".
//
// For example:
//
//   %0 = cir.alloca "x" align(4) const : !cir.ptr<!s32i>
//   cir.store %init, %0 : !s32i, !cir.ptr<!s32i>
//   %1 = cir.load %0 : !cir.ptr<!s32i>
//
// All uses of the load above could be replaced with the SSA value `%init`.
struct SimplifyConstantLoad final : OpRewritePattern<LoadOp> {
  SimplifyConstantLoad(RewriteDominanceInfo &domInfo) : domInfo(domInfo) {}

  LogicalResult matchAndRewrite(LoadOp op, Rewriter &rewriter) const override {
    if (op.isVolatileOrAtomic())
      return failure();

    auto allocaOp = op.getAddr().getDefiningOp<AllocaOp>(op);
    if (!allocaOp || !allocaOp.getConstant())
      return failure();

    StoreOp initStoreOp = findDominatingInitOp(
        allocaOp, op, domInfo.getDominanceInfo(), rewriter.getUsers());
    if (!initStoreOp)
      return failure();
    if (initStoreOp.isVolatileOrAtomic()) {
      // We intentionally act conservatively here and we don't want to simplify
      // the load if the corresponding store is either volatile or atomic.
      return failure();
    }

    rewriter.replaceOp(op, initStoreOp.getValue());
    return success();
  }

private:
  RewriteDominanceInfo &domInfo;
};

// Simplify suitable ternary operations into select operations.
//
// For now we only simplify those ternary operations whose true and false
// branches directly yield a value or a constant. That is, both of the true and
// the false branch must either contain a cir.yield operation as the only
// operation in the branch, or contain a cir.const operation followed by a
// cir.yield operation that yields the constant value.
//
// For example, we will simplify the following ternary operation:
//
//   %0 = ...
//   %1 = cir.ternary (%condition, true {
//     %2 = cir.const ...
//     cir.yield %2
//   } false {
//     cir.yield %0
//
// into the following sequence of operations:
//
//   %1 = cir.const ...
//   %0 = cir.select if %condition then %1 else %2
struct SimplifyTernary final : OpRewritePattern<TernaryOp> {
  LogicalResult matchAndRewrite(TernaryOp op,
                                Rewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return failure();

    if (!isSimpleTernaryBranch(op.getTrueRegion()) ||
        !isSimpleTernaryBranch(op.getFalseRegion()))
      return failure();

    YieldOp trueBranchYieldOp =
        cast<YieldOp>(op.getTrueRegion().front().getTerminator());
    YieldOp falseBranchYieldOp =
        cast<YieldOp>(op.getFalseRegion().front().getTerminator());
    Value trueValue = trueBranchYieldOp.getArgs()[0];
    Value falseValue = falseBranchYieldOp.getArgs()[0];

    rewriter.inlineBlockBefore(op.getTrueRegion().front(), op);
    rewriter.inlineBlockBefore(op.getFalseRegion().front(), op);
    rewriter.eraseOp(trueBranchYieldOp);
    rewriter.eraseOp(falseBranchYieldOp);
    rewriter.replaceOpWithNewOp<SelectOp>(op, op.getCond(), trueValue,
                                          falseValue);

    return success();
  }

private:
  bool isSimpleTernaryBranch(Region region) const {
    if (!region.hasOneBlock())
      return false;

    Block onlyBlock = region.front();

    // The region/block could only contain at most 2 operations.
    if (onlyBlock.size() > 2)
      return false;

    if (onlyBlock.size() == 1) {
      // The region/block only contain a cir.yield operation.
      return true;
    }

    // Check whether the region/block contains a cir.const followed by a
    // cir.yield that yields the value.
    auto yieldOp = cast<YieldOp>(onlyBlock.getTerminator());
    auto yieldValueDefOp =
        yieldOp.getArgs()[0].getDefiningOp<ConstantOp>(region);
    return yieldValueDefOp && yieldValueDefOp->getBlock() == onlyBlock;
  }
};

// Simplify select operations with boolean constants into simpler forms.
//
// This pattern simplifies select operations where both true and false values
// are boolean constants. Two specific cases are handled:
//
// 1. When selecting between true and false based on a condition,
//    the operation simplifies to just the condition itself:
//
//    %0 = cir.select if %condition then true else false
//    ->
//    (replaced with %condition directly)
//
// 2. When selecting between false and true based on a condition,
//    the operation simplifies to the logical negation of the condition:
//
//    %0 = cir.select if %condition then false else true
//    ->
//    %0 = cir.not %condition
struct SimplifySelect final : OpRewritePattern<SelectOp> {
  LogicalResult matchAndRewrite(SelectOp op,
                                Rewriter &rewriter) const override {
    auto trueValueOp = op.getTrueValue().getDefiningOp<ConstantOp>(op);
    auto falseValueOp = op.getFalseValue().getDefiningOp<ConstantOp>(op);
    if (!trueValueOp || !falseValueOp)
      return failure();

    auto trueValue = trueValueOp.getValueAttr<BoolAttr>();
    auto falseValue = falseValueOp.getValueAttr<BoolAttr>();
    if (!trueValue || !falseValue)
      return failure();

    // cir.select if %0 then #true else #false -> %0
    if (trueValue.getValue() && !falseValue.getValue()) {
      rewriter.replaceOp(op, op.getCondition());
      return success();
    }

    // cir.select if %0 then #false else #true -> cir.not %0
    if (!trueValue.getValue() && falseValue.getValue()) {
      rewriter.replaceOpWithNewOp<NotOp>(op, op.getCondition());
      return success();
    }

    return failure();
  }
};

// Simplify `cir.switch` operations by folding cascading cases
// into a single `cir.case` with the `anyof` kind.
//
// This pattern identifies cascading cases within a `cir.switch` operation.
// Cascading cases are defined as consecutive `cir.case` operations of kind
// `equal`, each containing a single `cir.yield` operation in their body.
//
// The pattern merges these cascading cases into a single `cir.case` operation
// with kind `anyof`, aggregating all the case values.
//
// The merging process continues until a `cir.case` with a different body
// (e.g., containing `cir.break` or compound stmt) is encountered, which
// breaks the chain.
//
// Example:
//
// Before:
//   cir.case equal, [#cir.int<0> : !s32i] {
//     cir.yield
//   }
//   cir.case equal, [#cir.int<1> : !s32i] {
//     cir.yield
//   }
//   cir.case equal, [#cir.int<2> : !s32i] {
//     cir.break
//   }
//
// After applying SimplifySwitch:
//   cir.case anyof, [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> :
//   !s32i] {
//     cir.break
//   }
struct SimplifySwitch final : OpRewritePattern<SwitchOp> {
  LogicalResult matchAndRewrite(SwitchOp op,
                                Rewriter &rewriter) const override {
    LogicalResult changed = failure();
    SmallVector<CaseOp, 8> cases;
    SmallVector<CaseOp, 4> cascadingCases;
    SmallVector<Attribute, 4> cascadingCaseValues;

    op.collectCases(cases);
    if (cases.empty())
      return failure();

    auto resetMergeState = [&]() {
      cascadingCases.clear();
      cascadingCaseValues.clear();
    };

    auto flushMergedOps = [&]() {
      for (CaseOp &c : cascadingCases)
        rewriter.eraseOp(c);
      resetMergeState();
    };

    auto mergeCascadingInto = [&](CaseOp &target) {
      rewriter.modifyOpInPlace(target, [&]() {
        target.setValueAttr(rewriter.getArrayAttr(cascadingCaseValues));
        target.setKind(CaseOpKind::Anyof);
      });
      changed = success();
    };

    // Merge all pending cascading cases into the last one collected, which
    // survives as a distinct `cir.case`; the rest are erased since their
    // values have been folded into it.
    auto mergeLastCascadingAndFlush = [&]() {
      assert(!MissingFeatures::foldRangeCase());
      CaseOp lastCascadingCase = cascadingCases.back();
      mergeCascadingInto(lastCascadingCase);
      cascadingCases.pop_back();
      flushMergedOps();
    };

    for (CaseOp c : cases) {
      // Cascading cases must be textually adjacent to the previously
      // collected cascading case. This is false when something is in the
      // way (e.g. a goto) or when the previous cascading case was found
      // nested inside a sibling case's body (e.g. a case label that falls
      // through into a compound statement) rather than next to `c`.
      bool isAdjacentToLastCascadingCase =
          !cascadingCases.empty() && c->getPrevNode() == cascadingCases.back();

      if (!cascadingCases.empty() && !isAdjacentToLastCascadingCase) {
        if (cascadingCases.size() > 1)
          mergeLastCascadingAndFlush();
        else
          resetMergeState();
      }

      CaseOpKind kind = c.getKind();
      if (kind == CaseOpKind::Equal &&
          isa<YieldOp>(c.getCaseRegion().front().front())) {
        // If the case contains only a YieldOp, collect it for cascading merge
        cascadingCases.push_back(c);
        cascadingCaseValues.push_back(c.getValue()[0]);
      } else if (kind == CaseOpKind::Equal && !cascadingCases.empty()) {
        // merge previously collected cascading cases
        cascadingCaseValues.push_back(c.getValue()[0]);
        mergeCascadingInto(c);
        flushMergedOps();
      } else if (kind != CaseOpKind::Equal && cascadingCases.size() > 1) {
        // If a Default, Anyof or Range case is found and there are previous
        // cascading cases, merge all of them into the last cascading case.
        // We don't currently fold case range statements with other case
        // statements.
        mergeLastCascadingAndFlush();
      } else {
        resetMergeState();
      }
    }

    // Edge case: all cases are simple cascading cases
    if (cascadingCases.size() == cases.size())
      mergeLastCascadingAndFlush();

    return changed;
  }
};

struct SimplifyVecSplat final : OpRewritePattern<VecSplatOp> {
  LogicalResult matchAndRewrite(VecSplatOp op,
                                Rewriter &rewriter) const override {
    Value splatValue = op.getValue();
    auto constant = splatValue.getDefiningOp<ConstantOp>(op);
    if (!constant)
      return failure();

    auto value = constant.getValue();
    if (!isa_and_present<IntAttr>(value) && !isa_and_present<FPAttr>(value))
      return failure();

    // FIXME(CIR): We should consider making a matrix constant attribute so that
    // we can simplify it here too.
    assert(!MissingFeatures::matrixType());
    auto resultType = dyn_cast<VectorType>(op.getResult().getType(op));
    if (!resultType || resultType.isScalable())
      return failure();
    SmallVector<Attribute, 16> elements(resultType.getFixedSize(), value);
    auto constVecAttr =
        ConstVectorAttr::get(resultType, rewriter.getArrayAttr(elements));

    rewriter.replaceOpWithNewOp<ConstantOp>(op, constVecAttr);
    return success();
  }
};

struct CIRSimplifyPass : Pass {
  CIRSimplifyPass() : Pass("CIRSimplify", "cir-simplify") {}
  void runOnModule() override;
};
} // namespace

void CIRSimplifyPass::runOnModule() {
  SmallVector<Operation, 16> ops;
  getModule().walk([&](Operation op) {
    if (isa<TernaryOp, SelectOp, SwitchOp, VecSplatOp, LoadOp>(op))
      ops.push_back(op);
  });

  RewriteDominanceInfo domInfo;
  SimplifyTernary simplifyTernary;
  SimplifySelect simplifySelect;
  SimplifySwitch simplifySwitch;
  SimplifyVecSplat simplifyVecSplat;
  SimplifyConstantLoad simplifyConstantLoad(domInfo);
  applyPatternsGreedily(ops, getModule().getBodyRegion(),
                        {&simplifyTernary, &simplifySelect, &simplifySwitch,
                         &simplifyVecSplat, &simplifyConstantLoad},
                        &domInfo);
}

std::unique_ptr<Pass> cir::createCIRSimplifyPass() {
  return std::make_unique<CIRSimplifyPass>();
}
