//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements pass that inlines CIR operations regions into the parent
// function region.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/SideEffects.h"
#include "clang/CIR/MissingFeatures.h"

using namespace cir;

// Replaces the terminator `op`.
static void replaceWithBr(Rewriter &rewriter, Operation *op, Block *dest,
                          ValueRange args = {}, DistinctAttr loopId = {},
                          LoopHintAttr loopHints = {}) {
  assert(op->hasTrait(OpTrait::IsTerminator) && "not a terminator");
  rewriter.setInsertionPoint(op);
  rewriter.replaceOpWithNewOp<BrOp>(op, args, loopId, loopHints, dest);
}

// Moves the blocks of `region` in front of `before` and returns its entry. A
// cir.yield that ends the last block becomes a branch to `dest`.
static Block *inlineRegion(Rewriter &rewriter, Region &region, Block *before,
                           Block *dest) {
  Block *entry = &region.front();
  if (auto yield = dyn_cast<YieldOp>(region.back().getTerminator()))
    replaceWithBr(rewriter, yield, dest, yield.getArgs());
  rewriter.inlineRegionBefore(region, before);
  return entry;
}

// Check whether a region contains any nested op with regions (i.e. structured
// CIR ops that must be flattened before their parent). A nested op is visited
// before its parent, but can stay structured for another sweep, as a loop with
// a cleanup does. So each function that flattens an op whose exits or calls
// become branches out of it defers until the nested structured ops are flat.
//
// CaseOps are excluded because they are structural children of SwitchOp and
// are handled when that is flattened.
static bool hasNestedOpsToFlatten(Region &region) {
  return region
      .walk([](Operation *op) {
        return op->getNumRegions() > 0 && !isa<CaseOp>(op)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}
static bool hasNestedOpsToFlatten(Operation *op) {
  return llvm::any_of(op->getRegions(), [](Region &region) {
    return hasNestedOpsToFlatten(region);
  });
}

// Every flatten() returns whether it changed the IR.

//===----------------------------------------------------------------------===//
// cir.if, cir.scope and cir.ternary
//===----------------------------------------------------------------------===//

static bool flatten(IfOp op, Rewriter &rewriter) {
  Block *currentBlock = op->getBlock();
  Block *continueBlock = rewriter.splitBlock(currentBlock, Block::iterator(op));

  Block *thenEntry =
      inlineRegion(rewriter, op.getThenRegion(), continueBlock, continueBlock);
  Block *elseEntry = continueBlock;
  if (!op.getElseRegion().empty())
    elseEntry = inlineRegion(rewriter, op.getElseRegion(), continueBlock,
                             continueBlock);

  rewriter.setInsertionPointToEnd(currentBlock);
  BrCondOp::create(rewriter, op.getLoc(), op.getCondition(), thenEntry,
                   elseEntry);
  rewriter.eraseOp(op);
  return true;
}

static bool flatten(ScopeOp op, Rewriter &rewriter) {
  // Empty scope: just remove it.
  if (op.isEmpty()) {
    rewriter.eraseOp(op);
    return true;
  }

  Location loc = op.getLoc();
  Block *currentBlock = op->getBlock();
  Block *continueBlock = rewriter.splitBlock(currentBlock, Block::iterator(op));
  if (op.getNumResults() > 0)
    continueBlock->addArguments(op.getResultTypes(), loc);

  // Save stack and then branch into the body of the region. Stack restore
  // before leaving the body region.
  assert(!MissingFeatures::stackSaveOp());
  Block *entry =
      inlineRegion(rewriter, op.getScopeRegion(), continueBlock, continueBlock);
  rewriter.setInsertionPointToEnd(currentBlock);
  BrOp::create(rewriter, loc, entry);

  // Replace the op with values return from the body region.
  rewriter.replaceOp(op, continueBlock->getArguments());
  return true;
}

// Whether control can leave `region` by a cir.yield or not at all. Reports an
// error for any other terminator.
static bool checkRegionExit(Region &region, StringRef regionDescription) {
  Operation *terminator = region.back().getTerminator();
  if (isa<YieldOp, UnreachableOp, TrapOp>(terminator))
    return true;
  terminator->emitError("unexpected terminator in ")
      << regionDescription
      << " region, expected yield, unreachable, or trap, got: "
      << terminator->getName();
  return false;
}

static bool flatten(TernaryOp op, Rewriter &rewriter) {
  if (!checkRegionExit(op.getTrueRegion(), "ternary true") ||
      !checkRegionExit(op.getFalseRegion(), "ternary false"))
    return false;

  Location loc = op.getLoc();
  Block *condBlock = op->getBlock();
  Block *remainingOpsBlock =
      rewriter.splitBlock(condBlock, Block::iterator(op));
  // Ternary result is optional, make sure to populate the location only
  // when relevant.
  SmallVector<Location, 1> locs(op.getNumResults(), loc);
  Block *continueBlock =
      rewriter.createBlock(remainingOpsBlock, op.getResultTypes(), locs);
  BrOp::create(rewriter, loc, remainingOpsBlock);

  Block *trueBlock =
      inlineRegion(rewriter, op.getTrueRegion(), continueBlock, continueBlock);
  Block *falseBlock =
      inlineRegion(rewriter, op.getFalseRegion(), continueBlock, continueBlock);

  rewriter.setInsertionPointToEnd(condBlock);
  BrCondOp::create(rewriter, loc, op.getCond(), trueBlock, falseBlock);
  rewriter.replaceOp(op, continueBlock->getArguments());
  return true;
}

//===----------------------------------------------------------------------===//
// cir.switch
//===----------------------------------------------------------------------===//

// Return the new defaultDestination block.
static Block *condBrToRangeDestination(SwitchOp op, Rewriter &rewriter,
                                       Block *rangeDestination,
                                       Block *defaultDestination,
                                       const APInt &lowerBound,
                                       const APInt &upperBound) {
  Location loc = op.getLoc();
  IntType condType = op.getCondition().getType();
  bool isSigned = condType.isSigned();
  assert((isSigned ? lowerBound.sle(upperBound) : lowerBound.ule(upperBound)) &&
         "Invalid range");
  Block *resBlock = rewriter.createBlock(defaultDestination);

  // Build the range check at the switch operand's width.  The classic
  // `sub x, lo; ule (x - lo), (hi - lo)` idiom is a cyclic-distance test that
  // is correct for both signed and unsigned switches, so the comparison is
  // always unsigned.
  auto uIntType = IntType::get(op.getContext(), condType.getWidth(),
                               /*isSigned=*/false);
  auto lowerBoundValue =
      ConstantOp::create(rewriter, loc, IntAttr::get(condType, lowerBound));
  Value diffValue =
      SubOp::create(rewriter, loc, op.getCondition(), lowerBoundValue);

  // cir.cmp takes its signedness from the operand type, so a signed
  // difference needs a same-width integral cast to the unsigned type (a
  // signedness reinterpretation) to make the `le` unsigned; an unsigned
  // difference already has the right type.
  if (isSigned)
    diffValue =
        CastOp::create(rewriter, loc, uIntType, CastKind::integral, diffValue);

  auto rangeLength = ConstantOp::create(
      rewriter, loc, IntAttr::get(uIntType, upperBound - lowerBound));
  auto cmpResult =
      CmpOp::create(rewriter, loc, CmpOpKind::le, diffValue, rangeLength);
  BrCondOp::create(rewriter, loc, cmpResult, rangeDestination,
                   defaultDestination);
  return resBlock;
}

static bool flatten(SwitchOp op, Rewriter &rewriter) {
  if (hasNestedOpsToFlatten(op))
    return false;

  // Empty switch statement: just erase it.
  if (op.getBody().hasOneBlock() &&
      op.getBody().front().without_terminator().empty()) {
    rewriter.eraseOp(op);
    return true;
  }

  SmallVector<CaseOp> cases;
  op.collectCases(cases);

  // Create exit block from the next node of cir.switch op.
  Block *originalBlock = op->getBlock();
  Block *exitBlock =
      rewriter.splitBlock(originalBlock, op->getNextNode()->getIterator());

  // We lower cir.switch op in the following process:
  // 1. Inline the region from the switch op after switch op.
  // 2. Traverse each cir.case op:
  //    a. Record the entry block and condition for every case.
  //    b. Inline the case region after the case op.
  // 3. Replace the empty cir.switch op with the new cir.switch.flat op by the
  //    recorded block and conditions.

  // First we have to handle the rewrite of all of the 'break' ops to make
  // sure they now go to the right place, including the ones in the pre-case
  // blocks. Nested loops and switches are flat, so every break is this op's.
  op.getBody().walk(
      [&](BreakOp breakOp) { replaceWithBr(rewriter, breakOp, exitBlock); });
  for (Block &block : op.getBody())
    if (auto yieldOp = dyn_cast<YieldOp>(block.getTerminator()))
      replaceWithBr(rewriter, yieldOp, exitBlock, yieldOp.getArgs());

  // Inline everything from switch body between the switch op and the exit
  // block.
  Block *switchBlock = rewriter.splitBlock(originalBlock, Block::iterator(op));
  rewriter.inlineRegionBefore(op.getBody(), exitBlock);
  rewriter.setInsertionPointToEnd(originalBlock);
  BrOp::create(rewriter, op.getLoc(), switchBlock);

  // The default case is not in the vectors.
  SmallVector<APInt, 8> caseValues;
  SmallVector<Block *, 8> caseDestinations;
  struct Range {
    APInt lowerBound, upperBound;
    Block *destination;
  };
  SmallVector<Range> ranges;
  Block *defaultDestination = exitBlock;

  // Digest the case statements values and bodies.
  for (CaseOp caseOp : cases) {
    Region &region = caseOp.getCaseRegion();
    Block *entryBlock = &region.front();
    ArrayAttr values = caseOp.getValue();
    assert(entryBlock->args_empty() && "cir.case region with arguments");

    switch (caseOp.getKind()) {
    case CaseOpKind::Default:
      defaultDestination = entryBlock;
      break;
    case CaseOpKind::Range:
      assert(values.size() == 2 && "Case range should have 2 case value");
      ranges.push_back({cast<IntAttr>(values[0]).getValue(),
                        cast<IntAttr>(values[1]).getValue(), entryBlock});
      break;
    case CaseOpKind::Anyof:
    case CaseOpKind::Equal:
      // AnyOf cases kind can have multiple values, hence the loop below.
      for (Attribute value : values) {
        caseValues.push_back(cast<IntAttr>(value).getValue());
        caseDestinations.push_back(entryBlock);
      }
      break;
    }

    // Track fallthrough in cases.
    for (Block &block : region) {
      auto yieldOp = dyn_cast<YieldOp>(block.getTerminator());
      if (!yieldOp)
        continue;
      Operation *nextOp = caseOp->getNextNode();
      assert(nextOp && "caseOp is not expected to be the last op");
      Block *oldBlock = nextOp->getBlock();
      Block *newBlock = rewriter.splitBlock(oldBlock, nextOp->getIterator());
      rewriter.setInsertionPointToEnd(oldBlock);
      BrOp::create(rewriter, nextOp->getLoc(), newBlock);
      replaceWithBr(rewriter, yieldOp, newBlock, yieldOp.getArgs());
    }

    Block *oldBlock = caseOp->getBlock();
    Block *newBlock = rewriter.splitBlock(oldBlock, Block::iterator(caseOp));
    rewriter.inlineRegionBefore(region, newBlock);

    // Create a branch to the entry of the inlined region.
    rewriter.setInsertionPointToEnd(oldBlock);
    BrOp::create(rewriter, caseOp.getLoc(), entryBlock);
  }

  // Remove all cases since we've inlined the regions.
  for (CaseOp caseOp : cases) {
    Block *caseBlock = caseOp->getBlock();
    // Erase the block with no predecessors here to make the generated code
    // simpler a little bit.
    if (caseBlock->hasNoPredecessors())
      rewriter.eraseBlock(caseBlock);
    else
      rewriter.eraseOp(caseOp);
  }

  bool isSigned = op.getCondition().getType().isSigned();
  for (const Range &range : ranges) {
    const auto &[lowerBound, upperBound, destination] = range;
    // An empty range (lo > hi in the switch's signedness) is unreachable.
    if (isSigned ? lowerBound.sgt(upperBound) : lowerBound.ugt(upperBound))
      continue;

    // If range is small, add multiple switch instruction cases.
    // This magical number is from the original CGStmt code.
    constexpr uint64_t kSmallRangeThreshold = 64;
    APInt rangeSize = upperBound - lowerBound;
    if (rangeSize.ult(kSmallRangeThreshold)) {
      // Expand into individual cases.  rangeSize < kSmallRangeThreshold, so
      // the inclusive case count (rangeSize + 1) fits in a uint64_t.  Drive
      // termination by the count rather than by comparing caseValue to
      // upperBound: when upperBound is the type's maximum the final
      // caseValue++ wraps past the top, which is harmless because the
      // wrapped value is never used.
      APInt caseValue = lowerBound;
      for (uint64_t n = rangeSize.getZExtValue() + 1; n != 0; --n) {
        caseValues.push_back(caseValue++);
        caseDestinations.push_back(destination);
      }
      continue;
    }

    defaultDestination = condBrToRangeDestination(
        op, rewriter, destination, defaultDestination, lowerBound, upperBound);
  }

  // Set switch op to branch to the newly created blocks.
  SmallVector<ValueRange, 8> caseOperands(caseValues.size());
  rewriter.setInsertionPoint(op);
  rewriter.replaceOpWithNewOp<SwitchFlatOp>(
      op, op.getCondition(), defaultDestination, ValueRange(), caseValues,
      caseDestinations, caseOperands);
  return true;
}

//===----------------------------------------------------------------------===//
// Loops
//===----------------------------------------------------------------------===//

// Rewrite a loop that has a per-iteration cleanup region into a loop whose
// condition is always 'true' and whose body is a cir.cleanup.scope enclosing
// the original condition, body, and step regions.
//
// The condition test is sunk to the top of the scope body (a false
// result becomes a cir.break out of the loop) and, for a for loop, the step
// is appended to the end of the scope body. The loop's cleanup region becomes
// the cleanup region of a cir.cleanup.scope enclosing the new body.
//
// For example, a while loop:
//
//   cir.while { <cond>; cir.condition(%c) }
//          do { <body> }
//     cleanup all { <cleanup> }
//
// becomes:
//
//   cir.while { cir.condition(%true) } do {
//     cir.cleanup.scope {
//       <cond>
//       cir.brcond %c ^body, ^cond_false
//     ^cond_false:
//       cir.break
//     ^body:
//       <body>
//     } cleanup all { <cleanup> }
//     cir.yield
//   }
//
// A for loop is the same, except the step region is appended to the scope
// body (after the body) and both the body's normal end and any continue are
// redirected into the step so that the step runs before the cleanup. The init
// section of a for loop is already outside the loop op.
static void rewriteLoopWithCleanup(LoopOpInterface op, Rewriter &rewriter) {
  Location loc = op.getLoc();
  Region *stepRegion = op.maybeGetStep();

  CleanupKindAttr cleanupKind = op.maybeGetCleanupKind();
  assert(cleanupKind && "loop cleanup region without a cleanup kind");

  Region &condRegion = op.getCond();
  Region &bodyRegion = op.getBody();
  Region &cleanupRegion = *op.maybeGetCleanup();

  // The cir.condition is the terminator of the condition region's last block
  // (there can be more than one block if a nested scope was already
  // flattened within the condition).
  auto conditionOp = cast<ConditionOp>(condRegion.back().getTerminator());

  // For a for loop the body's normal end and any continue must run the step
  // before the cleanup, so redirect them into the step region, whose own yield
  // remains the normal end of the iteration. For a while loop they are genuine
  // cleanup-scope exits and are left untouched.
  if (stepRegion) {
    Block *stepFront = &stepRegion->front();
    for (Block &block : bodyRegion)
      if (auto yieldOp = dyn_cast<YieldOp>(block.getTerminator()))
        replaceWithBr(rewriter, yieldOp, stepFront);
    bodyRegion.walk([&](ContinueOp continueOp) {
      replaceWithBr(rewriter, continueOp, stepFront);
    });
  }

  // Assemble the per-iteration blocks into the condition region, in
  // execution order: [ cond blocks..., body blocks..., step blocks... ].
  Block *bodyFront = &bodyRegion.front();
  rewriter.inlineRegionBefore(bodyRegion, condRegion, condRegion.end());
  if (stepRegion)
    rewriter.inlineRegionBefore(*stepRegion, condRegion, condRegion.end());

  // Replace cir.condition(%c) with a conditional branch into the body whose
  // false edge breaks out of the loop.
  Block *breakBlock = rewriter.createBlock(&condRegion);
  BreakOp::create(rewriter, conditionOp.getLoc());
  rewriter.setInsertionPoint(conditionOp);
  rewriter.replaceOpWithNewOp<BrCondOp>(conditionOp, conditionOp.getCondition(),
                                        bodyFront, breakBlock);

  // Build the trivial loop body: a single cir.cleanup.scope followed by a
  // yield, in a fresh block (the body region's blocks were moved out above).
  rewriter.createBlock(&bodyRegion);
  auto scope = CleanupScopeOp::create(rewriter, loc, cleanupKind.getValue(),
                                      /*bodyBuilder=*/nullptr,
                                      /*cleanupBuilder=*/nullptr);
  YieldOp::create(rewriter, loc);

  // Move the assembled per-iteration blocks into the scope's body region and
  // the loop's cleanup blocks into the scope's cleanup region, discarding the
  // empty blocks the builder created.
  for (auto [from, to] :
       {std::pair(&condRegion, &scope.getBodyRegion()),
        std::pair(&cleanupRegion, &scope.getCleanupRegion())}) {
    Block *placeholder = &to->front();
    rewriter.inlineRegionBefore(*from, placeholder);
    rewriter.eraseBlock(placeholder);
  }

  // Rebuild the loop condition region with an always-true condition.
  rewriter.createBlock(&condRegion);
  Value trueVal = ConstantOp::create(
      rewriter, loc, BoolAttr::get(rewriter.getContext(), true));
  ConditionOp::create(rewriter, loc, trueVal);

  // For a for loop, rebuild the (now empty) step region with a trivial yield.
  if (stepRegion) {
    rewriter.createBlock(stepRegion);
    YieldOp::create(rewriter, loc);
  }

  // Drop the cleanup kind now that the loop's cleanup region is empty, so that
  // the trivial loop verifies.
  if (auto whileOp = dyn_cast<WhileOp>(op.getOperation()))
    whileOp.setCleanupKind(std::nullopt);
  else if (auto forOp = dyn_cast<ForOp>(op.getOperation()))
    forOp.setCleanupKind(std::nullopt);
}

static bool flatten(LoopOpInterface op, Rewriter &rewriter) {
  if (hasNestedOpsToFlatten(op))
    return false;

  // Loops with a per-iteration cleanup region need every iteration-exit edge
  // routed through that cleanup, including the false-condition exit and any
  // exceptions that might be thrown from the step region. Rather than trying
  // to figure out all of the cleanup routing here, we sink the condition into
  // the body region, hoist the step region (if any) and create a new
  // cir.cleanup.scope enclosing the body region. The next sweep of the pass
  // flattens the cir.cleanup.scope and the loop.
  if (op.maybeGetCleanup()) {
    rewriteLoopWithCleanup(op, rewriter);
    return true;
  }

  // Setup CFG blocks.
  Region *stepRegion = op.maybeGetStep();
  Block *entry = op->getBlock();
  Block *exit = rewriter.splitBlock(entry, Block::iterator(op));
  Block *cond = &op.getCond().front();
  Block *body = &op.getBody().front();

  // Setup loop entry branch.
  Block *firstBlock = &op.getEntry().front();
  rewriter.setInsertionPointToEnd(entry);
  BrOp::create(rewriter, op.getLoc(), firstBlock);

  // We attach the op's loop hints to the ops that break back to the
  // 'beginning' of the operation. For a while/for it is the condition block,
  // for a do-while it is the top of the body. All of those ops also get the
  // loop's id, so that they can be told apart from other loops' hints.
  auto idFor = [&](Block *target) {
    return target == firstBlock ? op.getLoopIdAttr() : DistinctAttr();
  };
  auto hintsFor = [&](Block *target) {
    return target == firstBlock ? op.getLoopHintsAttr() : LoopHintAttr();
  };
  auto branchTo = [&](Operation *terminator, Block *dest) {
    replaceWithBr(rewriter, terminator, dest, {}, idFor(dest), hintsFor(dest));
  };

  // Branch from condition region to body or exit. The ConditionOp may not
  // be in the first block of the condition region if a cleanup scope was
  // already flattened within it, introducing multiple blocks. The
  // ConditionOp is always the terminator of the last block.
  auto conditionOp = cast<ConditionOp>(op.getCond().back().getTerminator());
  rewriter.setInsertionPoint(conditionOp);
  rewriter.replaceOpWithNewOp<BrCondOp>(conditionOp, conditionOp.getCondition(),
                                        ValueRange(), ValueRange(), idFor(body),
                                        hintsFor(body), body, exit);

  // Lower continue and break statements. Nested loops and switches are flat, so
  // all of them are this loop's.
  Block *dest = stepRegion ? &stepRegion->front() : cond;
  op.getBody().walk([&](Operation *nested) {
    if (isa<ContinueOp>(nested))
      branchTo(nested, dest);
    else if (isa<BreakOp>(nested))
      replaceWithBr(rewriter, nested, exit);
  });

  // Lower optional body region yield.
  for (Block &block : op.getBody())
    if (auto bodyYield = dyn_cast<YieldOp>(block.getTerminator()))
      branchTo(bodyYield, dest);

  // Lower mandatory step region yield. Like the condition region, the
  // YieldOp may be in the last block rather than the first if a cleanup
  // scope was already flattened within the step region.
  if (stepRegion)
    branchTo(cast<YieldOp>(stepRegion->back().getTerminator()), cond);

  // Move region contents out of the loop op.
  rewriter.inlineRegionBefore(op.getCond(), exit);
  rewriter.inlineRegionBefore(op.getBody(), exit);
  if (stepRegion)
    rewriter.inlineRegionBefore(*stepRegion, exit);

  rewriter.eraseOp(op);
  return true;
}

//===----------------------------------------------------------------------===//
// Exception handling shared by cir.cleanup.scope and cir.try
//===----------------------------------------------------------------------===//

namespace {
// The operations that need an unwind edge to an enclosing cleanup or handler.
struct ThrowingOps {
  SmallVector<CallOp> calls;
  SmallVector<ThrowOp> throws;

  bool empty() const { return calls.empty() && throws.empty(); }

  void addIfThrowing(Operation *op) {
    if (auto callOp = dyn_cast<CallOp>(op)) {
      // A musttail call is never an invoke. LLVM has no musttail invoke, and
      // the tail call replaces the frame the cleanup would have run in, so
      // there is nothing left to unwind through.
      if (!callOp.getNothrow() &&
          callOp.getTailCallKind() != TailCallKind::MustTail)
        calls.push_back(callOp);
    } else if (auto throwOp = dyn_cast<ThrowOp>(op)) {
      throws.push_back(throwOp);
    }
  }

  // Replaces them with cir.try_call and cir.try_throw.
  void unwindTo(Block *unwindDest, Location loc, Rewriter &rewriter) {
    for (CallOp callOp : calls)
      replaceCallWithTryCall(callOp, unwindDest, loc, rewriter);
    for (ThrowOp throwOp : throws)
      replaceThrowWithTryThrow(throwOp, unwindDest, loc, rewriter);
  }
};
} // namespace

// Collect all cir.resume operations in a region that come from
// already-flattened try or cleanup scope operations. These resume ops need
// to be chained through this scope's EH handler instead of unwinding
// directly to the caller.
static SmallVector<ResumeOp> collectResumeOps(Region &region) {
  SmallVector<ResumeOp> resumeOps;
  region.walk([&](ResumeOp resumeOp) { resumeOps.push_back(resumeOp); });
  return resumeOps;
}

// Create a shared unwind destination block. The block contains a
// cir.eh.initiate operation (optionally with the cleanup attribute) and a
// branch to the given destination block, passing the eh_token.
static Block *buildUnwindBlock(Block *dest, bool isCleanupOnly, Location loc,
                               Block *insertBefore, Rewriter &rewriter) {
  Block *unwindBlock = rewriter.createBlock(insertBefore);
  auto ehInitiate = EhInitiateOp::create(rewriter, loc, isCleanupOnly);
  BrOp::create(rewriter, loc, dest, ehInitiate.getEhToken());
  return unwindBlock;
}

// Create a shared terminate unwind block for throwing calls in EH cleanup
// regions. When an exception is thrown during cleanup (unwinding), the C++
// standard requires that std::terminate() be called.
static Block *buildTerminateUnwindBlock(Location loc, Block *insertBefore,
                                        Rewriter &rewriter) {
  Block *terminateBlock = rewriter.createBlock(insertBefore);
  auto ehInitiate = EhInitiateOp::create(rewriter, loc, /*cleanup=*/false);
  EhTerminateOp::create(rewriter, loc, ehInitiate.getEhToken());
  return terminateBlock;
}

//===----------------------------------------------------------------------===//
// cir.cleanup.scope
//===----------------------------------------------------------------------===//

// Creates an alloca at the start of the entry block of `func`.
static AllocaOp createEntryAlloca(FuncOp func, Type type, StringRef name,
                                  Location loc, Rewriter &rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&func.getBody().front());
  DataLayout dataLayout(func->getParentOfType<Module>());
  auto ptrType = PointerType::get(
      type, dataLayout.getAllocaAddrSpace(rewriter.getContext()));
  return AllocaOp::create(rewriter, loc, ptrType, name,
                          dataLayout.getABITypeAlign(type).value());
}

// Get or create the cleanup destination slot for a function. This slot is
// shared across all cleanup scopes in the function to track which exit path
// to take after running cleanup code when there are multiple exits.
static AllocaOp getOrCreateCleanupDestSlot(FuncOp func, Rewriter &rewriter,
                                           Location loc) {
  for (AllocaOp allocaOp : func.getBody().front().getOps<AllocaOp>())
    if (allocaOp.getCleanupDestSlot())
      return allocaOp;

  auto s32Type = IntType::get(rewriter.getContext(), 32, /*isSigned=*/true);
  AllocaOp allocaOp =
      createEntryAlloca(func, s32Type, "__cleanup_dest_slot", loc, rewriter);
  allocaOp.setCleanupDestSlot(true);
  return allocaOp;
}

// The operations that leave a cleanup scope for the same place. They share one
// path out of the cleanup.
using ExitDestination = SmallVector<Operation *, 2>;

// Group exits by the place they leave the cleanup scope for, so that only a
// cleanup that leaves for more than one place needs a dispatch, as in
// classic CodeGen. All yields continue after the scope, all returns leave
// the function, and a goto reaches its label. All breaks reach the same
// enclosing loop or switch, and so do all continues, because nested loops and
// switches are flat.
static SmallVector<ExitDestination>
groupExitsByDestination(ArrayRef<Operation *> exits) {
  auto sameDestination = [](Operation *a, Operation *b) {
    if (a->getKind() != b->getKind())
      return false;
    auto gotoOp = dyn_cast<GotoOp>(a);
    return !gotoOp || gotoOp.getLabel() == cast<GotoOp>(b).getLabel();
  };
  SmallVector<ExitDestination> destinations;
  for (Operation *exit : exits) {
    auto *it = llvm::find_if(destinations, [&](const ExitDestination &dest) {
      return sameDestination(dest.front(), exit);
    });
    if (it != destinations.end())
      it->push_back(exit);
    else
      destinations.push_back({exit});
  }
  return destinations;
}

// Whether `op` is a goto that leaves `region`. Label names are unique within a
// function, so a goto whose label is in the region stays inside. Any other
// target, even if it is unknown, is outside.
static bool isGotoOutOf(Operation *op, Region &region) {
  auto gotoOp = dyn_cast<GotoOp>(op);
  return gotoOp && !region
                        .walk([&](LabelOp labelOp) {
                          return labelOp.getLabel() == gotoOp.getLabel()
                                     ? WalkResult::interrupt()
                                     : WalkResult::advance();
                        })
                        .wasInterrupted();
}

// Whether `op` is a return that completes a musttail call. LLVM requires the
// two to stay adjacent, so it cannot be rewritten into a store and a branch
// to a cleanup. CIRGen emits the pair adjacently in the same block, and
// the predecessor is only ever a cir.call, never a cir.try_call, since a
// try_call terminates its block and so cannot be followed by a return.
static bool isMustTailReturn(Operation *op) {
  if (!isa<ReturnOp>(op))
    return false;
  auto callOp = dyn_cast_if_present<CallOp>(op->getPrevNode());
  return callOp && callOp.getTailCallKind() == TailCallKind::MustTail;
}

// Collect all operations that exit a cleanup scope body. Nested loops, switches
// and cleanup scopes are flat, so any break or continue leaves the scope.
//
// A goto is only treated as an exit if its target label is not somewhere
// inside the cleanup body region. Gotos whose target label is within the
// cleanup body stay inside the cleanup scope and need no special handling
// during flattening; they are simply inlined along with the rest of the
// body region.
//
// A musttail return is likewise not an exit. It leaves the function
// directly without running any cleanup, which is what the tail call means:
// the frame those cleanups would run in no longer exists. CIRGen only emits
// one when every cleanup it skips is redundant before a return.
static SmallVector<Operation *> collectExits(Region &body) {
  SmallVector<Operation *> exits;
  // The yields of a cir.case in the body do not leave the scope.
  for (Block &block : body)
    if (isa<YieldOp>(block.getTerminator()))
      exits.push_back(block.getTerminator());
  body.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<BreakOp, ContinueOp, CoReturnOp, CoroCleanupOp>(op) ||
        (isa<ReturnOp>(op) && !isMustTailReturn(op)) || isGotoOutOf(op, body))
      exits.push_back(op);
  });
  return exits;
}

// Whether the slot `alloca` read by `loadOp` may change before the end of
// `cleanupRegion`: its address escapes, or a store or lifetime marker on it
// runs after the load, in the load's block or in the cleanup.
static bool slotMayChangeBeforeCleanupEnd(AllocaOp alloca, LoadOp loadOp,
                                          Region &cleanupRegion) {
  return llvm::any_of(alloca.getResult().getUsers(), [&](Operation *user) {
    // Reads never change the slot.
    if (isa<LoadOp>(user))
      return false;

    // Storing the address, or using it in anything but a store to the slot
    // or a lifetime marker, lets it escape.
    if (auto storeOp = dyn_cast<StoreOp>(user)) {
      if (storeOp.getValue() == alloca.getResult())
        return true;
    } else if (!isa<LifetimeStartOp, LifetimeEndOp>(user)) {
      return true;
    }

    // A store or lifetime marker only matters if it runs after the load.
    if (cleanupRegion.isAncestor(user->getParentRegion()))
      return true;
    Operation *userInBlock = loadOp->getBlock()->findAncestorOpInBlock(*user);
    return userInBlock && loadOp->isBeforeInBlock(userInBlock);
  });
}

// Check if an operand's defining op should be moved to the destination block.
// We only sink constants and simple loads. Anything else should be saved
// to a temporary alloca and reloaded at the destination block. This must be
// called before `cleanupRegion` is inlined.
static bool shouldSinkReturnOperand(Value operand, ReturnOp returnOp,
                                    Region &cleanupRegion) {
  // Block arguments can't be moved
  Operation *defOp = operand.getDefiningOp();
  if (!defOp)
    return false;

  // Only move ops that are in the same block as the return, their only user.
  if (!operand.hasOneUse() || defOp->getBlock() != returnOp->getBlock())
    return false;
  if (isa<ConstantOp>(defOp))
    return true;

  // A volatile or atomic load must happen before the cleanup runs.
  auto loadOp = dyn_cast<LoadOp>(defOp);
  if (!loadOp || loadOp.isVolatileOrAtomic())
    return false;

  // Only attempt to move loads of allocas in the function entry block that
  // keep their value until the cleanup is done.
  auto funcOp = returnOp->getParentOfType<FuncOp>();
  assert(funcOp && "Return op has no function parent?");
  auto allocaOp = loadOp.getAddr().getDefiningOp<AllocaOp>();
  return allocaOp && allocaOp->getBlock() == &funcOp.getBody().front() &&
         !slotMayChangeBeforeCleanupEnd(allocaOp, loadOp, cleanupRegion);
}

// For returns with operands in cleanup dispatch blocks, the operands may not
// dominate the dispatch block. This function handles that by either sinking
// the operand's defining op to the dispatch block (for the operands in
// `sinkableOperands`) or by storing to a temporary alloca and reloading it.
// Several returns that share one path out of the cleanup all store to the
// same temporary.
static SmallVector<Value, 2>
getReturnOpOperands(const ExitDestination &exitOps, Location loc,
                    const SmallPtrSetImpl<Operation *> &sinkableOperands,
                    Rewriter &rewriter) {
  Block *destBlock = rewriter.getInsertionBlock();
  auto returnOp = cast<ReturnOp>(exitOps.front());
  auto funcOp = returnOp->getParentOfType<FuncOp>();
  assert(funcOp && "Return op has no function parent?");

  SmallVector<Value, 2> returnValues;
  for (auto [idx, operand] : llvm::enumerate(returnOp.getOperands())) {
    Operation *defOp = operand.getDefiningOp();
    if (exitOps.size() == 1 && defOp && sinkableOperands.contains(defOp)) {
      // Sink the defining op to the dispatch block.
      rewriter.moveOpBefore(defOp, destBlock, destBlock->end());
      returnValues.push_back(operand);
      continue;
    }

    AllocaOp alloca = createEntryAlloca(funcOp, operand.getType(),
                                        "__ret_operand_tmp", loc, rewriter);
    // Store the operand value at each original return location.
    for (Operation *exitOp : exitOps) {
      rewriter.setInsertionPoint(exitOp);
      StoreOp::create(rewriter, loc, exitOp->getOperand(idx), alloca);
    }

    // Reload the value from the temporary alloca in the destination block.
    rewriter.setInsertionPointToEnd(destBlock);
    returnValues.push_back(LoadOp::create(rewriter, loc, alloca));
  }
  return returnValues;
}

// Create the appropriate terminator for exit operations that share a
// destination, in the dispatch block. All but a yield are preserved for later
// lowering or, if nested in another scope, for the cleanup of that.
static void createExitTerminator(
    const ExitDestination &exitOps, Location loc, Block *continueBlock,
    const SmallPtrSetImpl<Operation *> &sinkableOperands, Rewriter &rewriter) {
  Operation *exitOp = exitOps.front();
  if (isa<YieldOp>(exitOp)) {
    BrOp::create(rewriter, loc, continueBlock);
  } else if (isa<BreakOp>(exitOp)) {
    BreakOp::create(rewriter, loc);
  } else if (isa<ContinueOp>(exitOp)) {
    ContinueOp::create(rewriter, loc);
  } else if (isa<CoReturnOp>(exitOp)) {
    // CoReturnOp does not carry a destination operand. The continuation
    // block determines whether execution proceeds to another cleanup or
    // to the coroutine's final suspend path.
    CoReturnOp::create(rewriter, loc);
  } else if (isa<CoroCleanupOp>(exitOp)) {
    // Like cir.co_return, it keeps propagating through the enclosing
    // cleanup scopes until flattening the cir.coroutine rewrites it.
    CoroCleanupOp::create(rewriter, loc);
  } else if (auto returnOp = dyn_cast<ReturnOp>(exitOp)) {
    ReturnOp::create(
        rewriter, loc,
        getReturnOpOperands(exitOps, loc, sinkableOperands, rewriter));
  } else {
    GotoOp::create(rewriter, loc, cast<GotoOp>(exitOp).getLabel());
  }
}

#ifndef NDEBUG
// Check that no block other than the last one in a region exits the region. It
// is theoretically possible to have a cleanup block with such an exit, but we
// won't currently generate any CIR that does that, and being able to assume
// that it doesn't happen simplifies the implementation. A flattened switch or
// a nested try is not expected either.
static bool regionExitsOnlyFromLastBlock(Region &region) {
  return llvm::all_of(llvm::drop_end(region), [&](Block &block) {
    return isa<UnreachableOp, TrapOp, BrOp, BrCondOp>(block.getTerminator()) &&
           llvm::all_of(block.getSuccessors(), [&](Block *successor) {
             return successor->getParent() == &region;
           });
  });
}
#endif

// Build the EH cleanup block structure by cloning the cleanup region. The
// cloned entry block gets an !cir.eh_token argument and a cir.begin_cleanup
// inserted at the top. The cir.yield terminator of the last block is replaced
// with cir.end_cleanup + cir.resume.
//
// For a single-block cleanup region, this produces:
//
//   ^eh_cleanup(%eh_token : !cir.eh_token):
//     %ct = cir.begin_cleanup %eh_token : !cir.eh_token -> !cir.cleanup_token
//     <cloned cleanup operations>
//     cir.end_cleanup %ct : !cir.cleanup_token
//     cir.resume %eh_token : !cir.eh_token
//
// If this cleanup scope is nested within a TryOp, the resume will be updated
// to branch to the catch dispatch block of the enclosing try operation when
// the TryOp is flattened.
static Block *buildEHCleanupBlocks(CleanupScopeOp cleanupOp, Location loc,
                                   Block *insertBefore, Rewriter &rewriter) {
  // The current block of the scope comes before the clone.
  Block *blockBeforeClone = insertBefore->getPrevNode();
  rewriter.cloneRegionBefore(cleanupOp.getCleanupRegion(), insertBefore);
  Block *clonedEntry = blockBeforeClone->getNextNode();

  Value ehToken =
      clonedEntry->addArgument(EhTokenType::get(rewriter.getContext()), loc);
  rewriter.setInsertionPointToStart(clonedEntry);
  auto beginCleanup = BeginCleanupOp::create(rewriter, loc, ehToken);

  auto yieldOp = cast<YieldOp>(insertBefore->getPrevNode()->getTerminator());
  rewriter.setInsertionPoint(yieldOp);
  EndCleanupOp::create(rewriter, loc, beginCleanup.getCleanupToken());
  rewriter.replaceOpWithNewOp<ResumeOp>(yieldOp, ehToken);
  return clonedEntry;
}

// Flatten a cleanup scope. The body region's exits branch to the cleanup
// block, and the cleanup block branches to destination blocks whose contents
// depend on the type of operation that exited the body region. Yield becomes
// a branch to the block after the cleanup scope, break and continue are
// preserved for later lowering by enclosing switch or loop, and return
// is preserved as is.
//
// If there are multiple exits from the cleanup body, a destination slot and
// switch dispatch are used to continue to the correct destination after the
// cleanup is complete. A destination slot alloca is created at the function
// entry block. Each exit operation is replaced by a store of the ID of its
// destination to the slot and a branch to cleanup. The cleanup ends in a branch
// to a dispatch block that loads the destination slot and uses switch.flat to
// branch to the correct destination.
//
// If the cleanup scope requires EH cleanup, any call operations in the body
// that may throw are replaced with cir.try_call operations that unwind to an
// EH cleanup block. The cleanup block(s) will be terminated with a cir.resume
// operation. If this cleanup scope is enclosed by a try operation, the
// flattening of the try operation will replace the cir.resume with
// a branch to a catch dispatch block. Otherwise, the cir.resume operation
// remains in place and will unwind to the caller.
static bool flatten(CleanupScopeOp cleanupOp, Rewriter &rewriter) {
  Region &bodyRegion = cleanupOp.getBodyRegion();
  Region &cleanupRegion = cleanupOp.getCleanupRegion();

  // Erase any trivially dead nested cleanup scopes. These arise from
  // deactivated cleanups (e.g. partial-construction guards for lambda
  // captures).
  SmallVector<CleanupScopeOp> deadNestedOps;
  bodyRegion.walk([&](CleanupScopeOp nested) {
    if (isOpTriviallyDead(nested))
      deadNestedOps.push_back(nested);
  });
  for (CleanupScopeOp nested : deadNestedOps)
    rewriter.eraseOp(nested);
  bool changed = !deadNestedOps.empty();

  if (hasNestedOpsToFlatten(bodyRegion))
    return changed;

  // Erase dead continuation blocks. CIRGen leaves a block holding only a
  // yield after a body that ends in a return or another terminator. Nothing
  // branches to it, and no goto reaches it since it has no label. Counted as
  // an exit, it would give the scope a second destination and a needless
  // dispatch.
  [[maybe_unused]] bool erasedDeadContinuation = false;
  for (Block &block :
       llvm::make_early_inc_range(llvm::drop_begin(bodyRegion))) {
    if (block.hasNoPredecessors() && llvm::hasSingleElement(block) &&
        isa<YieldOp>(block.front())) {
      rewriter.eraseBlock(&block);
      changed = erasedDeadContinuation = true;
    }
  }

  // FIXME: Flatten a scope whose cleanup region ends in another terminator.
  auto cleanupYield = dyn_cast<YieldOp>(cleanupRegion.back().getTerminator());
  if (!cleanupYield)
    return changed;
  assert(regionExitsOnlyFromLastBlock(cleanupRegion) &&
         "cleanup region has exits in non-final blocks");

  SmallVector<Operation *> exits = collectExits(bodyRegion);
  // A body with no exits at all only happens when every path out of it is a
  // musttail return, which leaves the function without running the cleanup,
  // or when its only exit was a dead continuation because the body never
  // completes normally.
  assert((!exits.empty() || erasedDeadContinuation ||
          bodyRegion
              .walk([](CallOp callOp) {
                return callOp.getTailCallKind() == TailCallKind::MustTail
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted()) &&
         "cleanup scope body has no exit");

  Location loc = cleanupOp.getLoc();
  CleanupKindAttr cleanupKind = cleanupOp.getCleanupKindAttr();

  // Collect non-nothrow calls and throws that need to be converted to
  // try_call/try_throw. A marker-only cleanup must not introduce an unwind
  // edge unless an enclosing handler or real EH cleanup requires one.
  ThrowingOps throwingOps;
  if (cleanupKind.isEH() &&
      (!isLifetimeMarkerOnly(cleanupRegion) || getEnclosingEHScope(cleanupOp)))
    bodyRegion.walk([&](Operation *op) { throwingOps.addIfThrowing(op); });

  // Collect resume ops from already-flattened inner cleanup scopes that
  // need to chain through this cleanup's EH handler, including lifetime
  // markers even when they did not introduce any unwind edges themselves.
  SmallVector<ResumeOp> resumeOpsToChain;
  if (cleanupKind.isEH())
    resumeOpsToChain = collectResumeOps(bodyRegion);

  // If every exit from the body is a musttail return, nothing reaches the
  // normal cleanup, so it is dropped rather than emitted as dead code. The
  // EH path is still built. The only cleanup a musttail call may skip and
  // still unwind through is a lifetime marker, which is pushed as an "all"
  // cleanup, and the body can throw before reaching the tail call.
  bool emitNormalCleanup = cleanupKind.isNormal() && !exits.empty();
  SmallVector<ExitDestination> destinations = groupExitsByDestination(exits);
  bool isMultiExit = destinations.size() > 1;

  // For exits to more than one destination, get or create a destination slot
  // at function entry. The slot is shared across all cleanup scopes in the
  // function. This is only needed if the cleanup scope requires normal
  // cleanup.
  AllocaOp destSlot;
  if (isMultiExit && emitNormalCleanup) {
    auto funcOp = cleanupOp->getParentOfType<FuncOp>();
    if (!funcOp) {
      cleanupOp->emitError("cleanup scope not inside a function");
      return changed;
    }
    destSlot = getOrCreateCleanupDestSlot(funcOp, rewriter, loc);
  }

  // Pick the return operands to sink past the cleanup while the cleanup
  // region is still intact.
  SmallPtrSet<Operation *, 4> sinkableOperands;
  if (emitNormalCleanup)
    for (Operation *exit : exits)
      if (auto returnOp = dyn_cast<ReturnOp>(exit))
        for (Value operand : returnOp.getOperands())
          if (shouldSinkReturnOperand(operand, returnOp, cleanupRegion))
            sinkableOperands.insert(operand.getDefiningOp());

  Block *bodyEntry = &bodyRegion.front();
  Block *cleanupEntry = &cleanupRegion.front();
  Block *currentBlock = cleanupOp->getBlock();
  Block *continueBlock =
      rewriter.splitBlock(currentBlock, Block::iterator(cleanupOp));

  // Build EH cleanup blocks if needed. This must be done before inlining
  // the cleanup region since buildEHCleanupBlocks clones from it. The unwind
  // block is inserted before the EH cleanup entry so that the final layout
  // is: body -> normal cleanup -> exit -> unwind -> EH cleanup -> continue.
  // All normal flow blocks are inserted before `normalInsertPt`.
  Block *normalInsertPt = continueBlock;
  Block *unwindBlock = nullptr;
  Block *ehCleanupEntry = nullptr;
  if (!throwingOps.empty() || !resumeOpsToChain.empty()) {
    ehCleanupEntry =
        buildEHCleanupBlocks(cleanupOp, loc, continueBlock, rewriter);
    normalInsertPt = ehCleanupEntry;
    // The unwind block is only needed when there are throwing calls or
    // throws that need a shared unwind destination. Resume ops from inner
    // cleanups branch directly to the EH cleanup entry.
    if (!throwingOps.empty())
      normalInsertPt = unwindBlock =
          buildUnwindBlock(ehCleanupEntry, /*isCleanupOnly=*/true, loc,
                           ehCleanupEntry, rewriter);
  }

  rewriter.inlineRegionBefore(bodyRegion, normalInsertPt);
  if (emitNormalCleanup)
    rewriter.inlineRegionBefore(cleanupRegion, normalInsertPt);

  // Branch from current block to body entry.
  rewriter.setInsertionPointToEnd(currentBlock);
  BrOp::create(rewriter, loc, bodyEntry);

  // Handle normal exits.
  if (emitNormalCleanup) {
    // Create the exit/dispatch block (after cleanup, before continue).
    Block *exitBlock = rewriter.createBlock(normalInsertPt);
    replaceWithBr(rewriter, cleanupYield, exitBlock);
    rewriter.setInsertionPointToEnd(exitBlock);

    if (isMultiExit) {
      // Build the dispatch switch in the exit block.
      auto slotValue = LoadOp::create(rewriter, loc, destSlot);

      SmallVector<APInt, 8> caseValues;
      SmallVector<Block *, 8> caseDestinations;
      auto s32Type = IntType::get(rewriter.getContext(), 32, /*isSigned=*/true);
      for (auto [destId, destination] : llvm::enumerate(destinations)) {
        // Create a block for this destination.
        caseValues.push_back(APInt(32, destId, true));
        caseDestinations.push_back(rewriter.createBlock(normalInsertPt));
        createExitTerminator(destination, loc, continueBlock, sinkableOperands,
                             rewriter);

        // Replace each exit op to this destination with: store dest ID,
        // branch to cleanup.
        for (Operation *exitOp : destination) {
          rewriter.setInsertionPoint(exitOp);
          auto destIdConst =
              ConstantOp::create(rewriter, loc, IntAttr::get(s32Type, destId));
          StoreOp::create(rewriter, loc, destIdConst, destSlot);
          replaceWithBr(rewriter, exitOp, cleanupEntry);
        }
      }

      // Create the default destination (unreachable).
      Block *defaultBlock = rewriter.createBlock(normalInsertPt);
      UnreachableOp::create(rewriter, loc);

      // Build the switch.flat operation in the exit block.
      SmallVector<ValueRange, 8> caseOperands(caseValues.size());
      rewriter.setInsertionPointToEnd(exitBlock);
      SwitchFlatOp::create(rewriter, loc, slotValue, defaultBlock, ValueRange(),
                           caseValues, caseDestinations, caseOperands);
    } else {
      // Single destination: put the appropriate terminator directly in the
      // exit block.
      createExitTerminator(destinations.front(), loc, continueBlock,
                           sinkableOperands, rewriter);
      for (Operation *exitOp : destinations.front())
        replaceWithBr(rewriter, exitOp, cleanupEntry);
    }
  } else {
    // No normal cleanup to run: normal exits skip the cleanup entirely.
    // Non-yield exits (break, continue, return) stay as-is.
    for (Operation *exitOp : exits)
      if (isa<YieldOp>(exitOp))
        replaceWithBr(rewriter, exitOp, continueBlock);
  }

  // All calls and throws within this cleanup scope share the same unwind
  // destination.
  throwingOps.unwindTo(unwindBlock, loc, rewriter);

  if (ehCleanupEntry) {
    // Handle throwing calls and throws in EH cleanup blocks. When an
    // exception is thrown during cleanup code that runs on the exception
    // unwind path, the C++ standard requires that std::terminate() be
    // called. Replace such calls and throws with try_call/try_throw
    // operations that unwind to a terminate block containing
    // cir.eh.initiate + cir.eh.terminate.
    ThrowingOps ehThrowingOps;
    for (Block *block = ehCleanupEntry; block != continueBlock;
         block = block->getNextNode())
      block->walk([&](Operation *op) { ehThrowingOps.addIfThrowing(op); });
    if (!ehThrowingOps.empty())
      ehThrowingOps.unwindTo(
          buildTerminateUnwindBlock(loc, continueBlock, rewriter), loc,
          rewriter);

    // Chain inner EH cleanup resume ops to this cleanup's EH handler.
    // Each cir.resume from an already-flattened inner cleanup is replaced
    // with a branch to the outer EH cleanup entry, passing the eh_token
    // from the inner's begin_cleanup so that the same in-flight exception
    // flows through the outer cleanup before unwinding to the caller.
    for (ResumeOp resumeOp : resumeOpsToChain)
      replaceWithBr(rewriter, resumeOp, ehCleanupEntry, resumeOp.getEhToken());
  }

  rewriter.eraseOp(cleanupOp);
  return true;
}

//===----------------------------------------------------------------------===//
// cir.try
//===----------------------------------------------------------------------===//

// Trace an !cir.eh_token value back through block arguments to find the
// cir.eh.initiate operation that defines it. Returns {} if the defining op
// cannot be found (e.g. multiple predecessors).
static EhInitiateOp traceToEhInitiate(Value ehToken) {
  while (ehToken) {
    if (auto initiate = ehToken.getDefiningOp<EhInitiateOp>())
      return initiate;
    auto blockArg = dyn_cast<BlockArgument>(ehToken);
    if (!blockArg)
      return {};
    Block *pred = blockArg.getOwner()->getSinglePredecessor();
    if (!pred)
      return {};
    auto brOp = dyn_cast<BrOp>(pred->getTerminator());
    if (!brOp)
      return {};
    ehToken = brOp.getDestOperands()[blockArg.getArgNumber()];
  }
  return {};
}

// Build the catch dispatch block with a cir.eh.dispatch operation.
// The dispatch block receives an !cir.eh_token argument and dispatches
// to the appropriate catch handler blocks based on exception types.
static Block *buildCatchDispatchBlock(ArrayAttr handlerTypes,
                                      ArrayRef<Block *> catchHandlerBlocks,
                                      Location loc, Block *insertBefore,
                                      Rewriter &rewriter) {
  Block *dispatchBlock = rewriter.createBlock(insertBefore);
  Value ehToken =
      dispatchBlock->addArgument(EhTokenType::get(rewriter.getContext()), loc);

  // Build the catch types and destinations for the dispatch.
  SmallVector<Attribute> catchTypeAttrs;
  SmallVector<Block *> catchDests;
  Block *defaultDest = nullptr;
  bool defaultIsCatchAll = false;

  // A filter try operation has exactly two handlers. The unexpected region
  // is the destination of the filter clause (taken when the exception is
  // *not* permitted). The filter region is the unwind destination (taken
  // when it is).
  EhFilterAttr filterAttr;
  Block *filterUnwindDest = nullptr;
  Block *filterClauseDest = nullptr;

  for (auto [typeAttr, handlerBlock] :
       llvm::zip(handlerTypes, catchHandlerBlocks)) {
    if (isa<CatchAllAttr, UnwindAttr>(typeAttr)) {
      assert(!defaultDest && "multiple catch_all or unwind handlers");
      defaultDest = handlerBlock;
      defaultIsCatchAll = isa<CatchAllAttr>(typeAttr);
    } else if (auto ehFilter = dyn_cast<EhFilterAttr>(typeAttr)) {
      assert(!filterAttr && "multiple filter handlers");
      filterAttr = ehFilter;
      filterUnwindDest = handlerBlock;
    } else if (isa<EhUnexpectedAttr>(typeAttr)) {
      assert(!filterClauseDest && "multiple unexpected handlers");
      filterClauseDest = handlerBlock;
    } else {
      // Typed catch handler (GlobalViewAttr with type info).
      catchTypeAttrs.push_back(typeAttr);
      catchDests.push_back(handlerBlock);
    }
  }

  if (filterAttr) {
    assert(filterUnwindDest && filterClauseDest &&
           "filter handler requires an unexpected handler");
    assert(!defaultDest &&
           "filter handler cannot share a dispatch with catch_all or unwind");
    catchTypeAttrs.push_back(filterAttr);
    catchDests.push_back(filterClauseDest);
    defaultDest = filterUnwindDest;
  }

  assert(defaultDest && "dispatch must have a catch_all or unwind handler");

  ArrayAttr catchTypes;
  if (!catchTypeAttrs.empty())
    catchTypes = rewriter.getArrayAttr(catchTypeAttrs);
  EhDispatchOp::create(rewriter, loc, ehToken, catchTypes, defaultIsCatchAll,
                       defaultDest, catchDests);
  return dispatchBlock;
}

#ifndef NDEBUG
// Blocks in a region reachable from its entry block, following branch
// successors as well as goto edges (resolved to labels within the region).
static SmallPtrSet<Block *, 8> collectReachableBlocks(Region &region) {
  // Map labels to their blocks for goto edge resolution.
  DenseMap<LabelAttr, Block *> labelBlocks;
  for (Block &block : region)
    for (LabelOp labelOp : block.getOps<LabelOp>())
      labelBlocks[labelOp.getLabel()] = &block;

  SmallPtrSet<Block *, 8> reachable;
  SmallVector<Block *> worklist;
  auto visit = [&](Block *block) {
    if (reachable.insert(block).second)
      worklist.push_back(block);
  };
  visit(&region.front());
  while (!worklist.empty()) {
    Block *block = worklist.pop_back_val();
    for (Block *succ : block->getSuccessors())
      visit(succ);
    Operation *terminator = block->getTerminator();
    // The target of an indirect goto is unknowable; conservatively keep every
    // block.
    if (isa<IndirectGotoOp>(terminator))
      for (Block &other : region)
        visit(&other);
    // A goto whose label is outside the region exits it; otherwise the
    // target block is reachable through the goto edge.
    if (auto gotoOp = dyn_cast<GotoOp>(terminator))
      if (Block *target = labelBlocks.lookup(gotoOp.getLabel()))
        visit(target);
  }
  return reachable;
}

// Verify that end_catch comes before every reachable yield of a catch handler.
// It may be in a predecessor block, separated from the yield by branches (e.g.,
// from flattened cir.if inside the catch body). Yields in blocks unreachable
// from the handler entry are dead (e.g. the handler always returns, leaving the
// region's trailing yield unreachable) and need no end_catch.
static bool yieldsFollowEndCatch(Region &handler) {
  SmallPtrSet<Block *, 8> reachable = collectReachableBlocks(handler);
  return llvm::all_of(handler, [&](Block &block) {
    auto yieldOp = dyn_cast<YieldOp>(block.getTerminator());
    if (!yieldOp || !reachable.contains(&block))
      return true;
    if (Operation *prev = yieldOp->getPrevNode())
      return isa<EndCatchOp>(prev);
    SmallPtrSet<Block *, 8> visited;
    SmallVector<Block *, 4> worklist(block.getPredecessors());
    while (!worklist.empty()) {
      Block *b = worklist.pop_back_val();
      if (!visited.insert(b).second)
        continue;
      if (isa_and_present<EndCatchOp>(b->getTerminator()->getPrevNode()))
        return true;
      llvm::append_range(worklist, b->getPredecessors());
    }
    return false;
  });
}
#endif

// Flatten a single catch handler region. Each handler region has an
// !cir.eh_token argument and starts with cir.begin_catch, followed by
// a cir.cleanup.scope containing the handler body (with cir.end_catch in
// its cleanup region), and ending with cir.yield.
//
// After flattening, the handler region becomes a block that receives the
// eh_token, calls begin_catch, runs the handler body inline, calls
// end_catch, and branches to the continue block.
//
// The cleanup scope inside the catch handler is expected to have been
// flattened before we get here, so what we see in the handler region is
// already flat code with begin_catch at the top and end_catch in any place
// that we would exit the catch handler. We just need to inline the region
// and fix up terminators.
static Block *flattenCatchHandler(Region &handlerRegion, Block *continueBlock,
                                  Rewriter &rewriter) {
  assert(yieldsFollowEndCatch(handlerRegion) &&
         "expected end_catch reachable before yield in catch handler");
  Block *handlerEntry = &handlerRegion.front();
  for (Block &block : handlerRegion)
    if (auto yieldOp = dyn_cast<YieldOp>(block.getTerminator()))
      replaceWithBr(rewriter, yieldOp, continueBlock);
  rewriter.inlineRegionBefore(handlerRegion, continueBlock);
  return handlerEntry;
}

static bool flatten(TryOp tryOp, Rewriter &rewriter) {
  if (hasNestedOpsToFlatten(tryOp))
    return false;

  Location loc = tryOp.getLoc();
  Region &tryRegion = tryOp.getTryRegion();
  ArrayAttr handlerTypes = tryOp.getHandlerTypesAttr();

  // Collect throwing calls and throws in the try body.
  ThrowingOps throwingOps;
  tryRegion.walk([&](Operation *op) { throwingOps.addIfThrowing(op); });

  // Collect resume ops from already-flattened cleanup scopes in the try body.
  SmallVector<ResumeOp> resumeOpsToChain = collectResumeOps(tryRegion);

  // Split the current block and inline the try body.
  Block *currentBlock = tryOp->getBlock();
  Block *continueBlock =
      rewriter.splitBlock(currentBlock, Block::iterator(tryOp));
  Block *bodyEntry = &tryRegion.front();
  if (auto bodyYield = dyn_cast<YieldOp>(tryRegion.back().getTerminator()))
    replaceWithBr(rewriter, bodyYield, continueBlock);
  rewriter.inlineRegionBefore(tryRegion, continueBlock);
  rewriter.setInsertionPointToEnd(currentBlock);
  BrOp::create(rewriter, loc, bodyEntry);

  // If there are no handlers, we're done. If there are no throwing calls, no
  // throws, and no resume ops from inner cleanup scopes, exceptions cannot
  // reach the catch handlers, which go away with the try op.
  if (!handlerTypes || handlerTypes.empty() ||
      (throwingOps.empty() && resumeOpsToChain.empty())) {
    rewriter.eraseOp(tryOp);
    return true;
  }

  // First, flatten all handler regions and collect the entry blocks.
  SmallVector<Block *> catchHandlerBlocks;
  for (auto [typeAttr, handlerRegion] :
       llvm::zip(handlerTypes, tryOp.getHandlerRegions())) {
    if (isa<UnwindAttr, EhFilterAttr, EhUnexpectedAttr>(typeAttr)) {
      // These regions do not catch the exception. They resume, are
      // unreachable, or call cir.eh.unexpected. We inline them and leave the
      // terminator in place. If this try op is nested inside an EH cleanup or
      // another try op, the enclosing op will rewrite a resume as a branch to
      // its cleanup or dispatch block when it is flattened. Otherwise, a resume
      // will unwind to the caller.
      catchHandlerBlocks.push_back(&handlerRegion.front());
      rewriter.inlineRegionBefore(handlerRegion, continueBlock);
    } else {
      catchHandlerBlocks.push_back(
          flattenCatchHandler(handlerRegion, continueBlock, rewriter));
    }
  }

  // Build the catch dispatch block.
  Block *dispatchBlock =
      buildCatchDispatchBlock(handlerTypes, catchHandlerBlocks, loc,
                              catchHandlerBlocks.front(), rewriter);

  // Check whether the try has a catch-all handler. When catch-all is
  // present, the personality function will always stop unwinding at this
  // frame (because catch-all matches every exception type). The LLVM
  // landingpad therefore needs "catch ptr null" rather than "cleanup".
  // The downstream pipeline (EHABILowering + LowerToLLVM) emits
  // "catch ptr null" when the EhInitiateOp has neither cleanup nor typed
  // catch types, so we clear the cleanup flag on every EhInitiateOp that
  // feeds into a dispatch with a catch-all handler.
  bool hasCatchAll = llvm::any_of(
      handlerTypes, [](Attribute attr) { return isa<CatchAllAttr>(attr); });

  // Build a block to be the unwind destination for throwing calls/throws
  // and replace the calls/throws with try_call/try_throw ops. Note that
  // the unwind block created here is something different than the unwind
  // handler that we may have created above. The unwind handler continues
  // unwinding after uncaught exceptions. This is the block that will
  // eventually become the landing pad for invoke instructions.
  if (!throwingOps.empty())
    throwingOps.unwindTo(
        buildUnwindBlock(dispatchBlock,
                         /*isCleanupOnly=*/tryOp.getCleanup() && !hasCatchAll,
                         loc, dispatchBlock, rewriter),
        loc, rewriter);

  // Resume ops from already-flattened cleanup scopes within the try body
  // should branch to the catch dispatch block instead of unwinding directly.
  for (ResumeOp resumeOp : resumeOpsToChain) {
    if (hasCatchAll)
      if (EhInitiateOp ehInitiate = traceToEhInitiate(resumeOp.getEhToken()))
        ehInitiate.setCleanup(false);
    replaceWithBr(rewriter, resumeOp, dispatchBlock, resumeOp.getEhToken());
  }

  rewriter.eraseOp(tryOp);
  return true;
}

//===----------------------------------------------------------------------===//
// Coroutines
//===----------------------------------------------------------------------===//

// Flatten `cir.coroutine`. This runs after every nested op (awaits, cir.scope,
// cleanup scopes, ...) has been flattened. The regions are inlined in order,
// the same layout classic codegen produces:
//
//   initialSuspend ---> body ---> finalSuspend ---> destroy ---> exit
//                        |             ^               ^          ^
//                        +-------------+               |          |
//                         cir.co_return                |          |
//   await destroy case (cir.coro.cleanup) -------------+          |
//   await suspended case (cir.coro.exit) -------------------------+
//
// Completing the final suspend and an await's destroy case both free the frame
// (the destroy region, cir.coro.intrinsic.free) and then continue to the exit
// region. A suspended coroutine (cir.coro.exit) must keep its frame, so it
// branches straight to the exit region.
static bool flatten(CoroutineOp coroOp, Rewriter &rewriter) {
  assert(!MissingFeatures::coroUnwindRegion());
  if (hasNestedOpsToFlatten(coroOp))
    return false;

  // Take the entry blocks before the regions are moved.
  Block *initialEntry = &coroOp.getInitialSuspend().front();
  Block *bodyEntry = &coroOp.getBody().front();
  Block *finalEntry = &coroOp.getFinalSuspend().front();
  Block *destroyEntry = &coroOp.getDestroy().front();
  Block *exitEntry = &coroOp.getExit().front();

  Block *coroBlock = coroOp->getBlock();
  Block *remainingOpsBlock =
      rewriter.splitBlock(coroBlock, Block::iterator(coroOp));

  // cir.coro.exit and cir.coro.cleanup are placeholders produced by flattening
  // a cir.await, which can only appear in the initialSuspend, body and
  // finalSuspend regions.
  // TODO(cir): once the GRO region is supported, cir.coro.exit may need to
  // branch there instead of to the exit region.
  assert(!MissingFeatures::coroGetRetObjManager());
  for (Region *region : {&coroOp.getInitialSuspend(), &coroOp.getBody(),
                         &coroOp.getFinalSuspend()})
    region->walk([&](Operation *op) {
      if (isa<CoroExitOp>(op))
        replaceWithBr(rewriter, op, exitEntry);
      else if (isa<CoroCleanupOp>(op))
        replaceWithBr(rewriter, op, destroyEntry);
    });
  // The body either falls off the end (cir.yield) or ends in a
  // cir.co_return. Both, like every other cir.co_return in the body, branch
  // to the final suspend.
  coroOp.getBody().walk([&](CoReturnOp coReturnOp) {
    replaceWithBr(rewriter, coReturnOp, finalEntry);
  });

  // The other regions end in a cir.yield, but exit in a cir.return.
  inlineRegion(rewriter, coroOp.getInitialSuspend(), remainingOpsBlock,
               bodyEntry);
  inlineRegion(rewriter, coroOp.getBody(), remainingOpsBlock, finalEntry);
  inlineRegion(rewriter, coroOp.getFinalSuspend(), remainingOpsBlock,
               destroyEntry);
  inlineRegion(rewriter, coroOp.getDestroy(), remainingOpsBlock, exitEntry);
  rewriter.inlineRegionBefore(coroOp.getExit(), remainingOpsBlock);

  rewriter.setInsertionPointToEnd(coroBlock);
  BrOp::create(rewriter, coroOp.getLoc(), initialEntry);

  // The coroutine regions have been flattened, so the original coroutine
  // attribute no longer verifies. Preserve the information that this function
  // originated from a coroutine for LLVM lowering.
  coroOp->getParentOfType<FuncOp>().setCoroutineKind(
      CoroutineKind::FlattenedCoroutine);

  rewriter.eraseOp(coroOp);
  return true;
}

// Emit cir.coro.intrinsic.save at the start of the suspend region and
// cir.coro.intrinsic.suspend right before its cir.coro.suspend_point.
static CoroSuspendOp emitCoroSuspend(Rewriter &rewriter, AwaitOp awaitOp,
                                     CoroSuspendPoint suspendPoint) {
  Location loc = awaitOp.getLoc();
  Context *ctx = rewriter.getContext();

  // The save goes first in the suspend region, before await_suspend()
  // runs, so the coroutine is already considered suspended (and can be
  // resumed) from that point.
  rewriter.setInsertionPointToStart(&awaitOp.getSuspend().front());
  auto nullPtr =
      ConstantOp::create(rewriter, loc,
                         ConstPtrAttr::get(PointerType::get(VoidType::get(ctx)),
                                           rewriter.getI64IntegerAttr(0)));
  auto coroSave = CoroSaveOp::create(rewriter, loc, nullPtr);

  if (Value cond = suspendPoint.getCond()) {
    Block *block = suspendPoint->getBlock();
    Block *suspendBlock =
        rewriter.splitBlock(block, Block::iterator(suspendPoint));
    rewriter.setInsertionPointToEnd(block);
    BrCondOp::create(rewriter, loc, cond, suspendBlock,
                     &awaitOp.getResume().front());
  }
  rewriter.setInsertionPoint(suspendPoint);

  // The second argument to `cir.coro.intrinsic.suspend` indicates whether
  // this is the final suspend point. Coroutines suspended at a final suspend
  // point are considered done (`cir.coro.intrinsic.done` returns true) and
  // may only be destroyed; resuming them is undefined behavior.
  bool isFinalSuspend = awaitOp.getKind() == AwaitKind::Final;
  auto isFinalCoroSuspend =
      ConstantOp::create(rewriter, loc, BoolAttr::get(ctx, isFinalSuspend));

  // cir.coro.intrinsic.suspend returns:
  //  -1 : coroutine suspended
  //   0 : coroutine resumed
  //   1 : coroutine destroyed
  return CoroSuspendOp::create(rewriter, loc, coroSave.getResult(),
                               isFinalCoroSuspend);
}

// Flatten `cir.await` into the following control flow:
//
//               awaitBlock
//                   |
//                   v
//                 ready              await_ready()
//            true /     \ false
//                |       v
//                |    suspend        await_suspend(), with
//                |   /   |   \       cir.coro.intrinsic.save/suspend
//                | 0/   1|    \-1 (default)
//                v v     v     v
//              resume  destroy  suspended
//                |     cir.coro   cir.coro.exit
//                |     .cleanup
//                v
//           continuation             ops after the await
//
// `destroy`: classic codegen uses EmitBranchThroughCleanup() so every
// enclosing cleanup runs before the frame is freed. Here the destroy block
// ends in a cir.coro.cleanup which, like cir.co_return, leaves every
// enclosing cir.cleanup.scope (and loop) through its cleanup. Once it reaches
// the coroutine, it becomes a branch to the destroy region, which frees the
// frame (cir.coro.intrinsic.free) and then reaches the exit region.
//
// `suspended` goes straight to the exit region of the coroutine.
static bool flatten(AwaitOp awaitOp, Rewriter &rewriter) {
  if (hasNestedOpsToFlatten(awaitOp))
    return false;

  Location loc = awaitOp.getLoc();
  Block *awaitBlock = awaitOp->getBlock();
  Block *remainingOpsBlock =
      rewriter.splitBlock(awaitBlock, Block::iterator(awaitOp));

  // Take the entry blocks before the regions are inlined.
  Block *readyEntry = &awaitOp.getReady().front();
  Block *suspendEntry = &awaitOp.getSuspend().front();
  Block *resumeEntry = &awaitOp.getResume().front();

  // The ready region ends in a cir.condition that holds the result of
  // `await_ready()`. Replace it with a cir.brcond: if the awaiter is already
  // ready, skip the suspension and go straight to the resume region
  // otherwise go to the suspend region.
  auto conditionOp =
      cast<ConditionOp>(awaitOp.getReady().back().getTerminator());
  rewriter.setInsertionPoint(conditionOp);
  rewriter.replaceOpWithNewOp<BrCondOp>(conditionOp, conditionOp.getCondition(),
                                        resumeEntry, suspendEntry);
  rewriter.inlineRegionBefore(awaitOp.getReady(), remainingOpsBlock);
  rewriter.setInsertionPointToEnd(awaitBlock);
  BrOp::create(rewriter, loc, readyEntry);

  // The suspend region runs `await_suspend()` and ends in a
  // cir.coro.suspend_point, whose block dispatches on the result of
  // cir.coro.intrinsic.suspend: 0 resumes, 1 destroys and the default (-1)
  // stays suspended. The destroy and suspended blocks come right after the
  // region.
  auto suspendPoint =
      cast<CoroSuspendPoint>(awaitOp.getSuspend().back().getTerminator());
  CoroSuspendOp coroSuspend = emitCoroSuspend(rewriter, awaitOp, suspendPoint);
  rewriter.inlineRegionBefore(awaitOp.getSuspend(), remainingOpsBlock);

  Block *cleanupBlock = rewriter.createBlock(remainingOpsBlock);
  CoroCleanupOp::create(rewriter, loc);
  assert(!MissingFeatures::coroGetRetObjManager());
  Block *retBlock = rewriter.createBlock(remainingOpsBlock);
  CoroExitOp::create(rewriter, loc);

  APInt caseValues[] = {APInt(8, 0), APInt(8, 1)};
  Block *caseDestinations[] = {resumeEntry, cleanupBlock};
  ValueRange caseOperands[2];
  rewriter.setInsertionPoint(suspendPoint);
  rewriter.replaceOpWithNewOp<SwitchFlatOp>(
      suspendPoint, coroSuspend.getResult(), retBlock, ValueRange(), caseValues,
      caseDestinations, caseOperands);

  // Once the coroutine resumes, continue with the operations that
  // originally followed the await.
  inlineRegion(rewriter, awaitOp.getResume(), remainingOpsBlock,
               remainingOpsBlock);

  rewriter.eraseOp(awaitOp);
  return true;
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

namespace {
struct CIRFlattenCFGPass : Pass {
  CIRFlattenCFGPass() : Pass("CIRFlattenCFG", "cir-flatten-cfg") {}
  void runOnModule() override;
};
} // namespace

// Flattens the structured control flow in `top`. Returns whether anything
// changed.
static bool flattenRegions(Operation &top, Rewriter &rewriter) {
  // Collect flatten candidates post-order so an inner op is handled before
  // its parent; op pointers stay valid across the block splits / region
  // inlines (flattening an op only erases that op and its descendants, which
  // are visited first), so the list can be iterated directly.
  SmallVector<Operation *, 16> ops;
  top.walk<WalkOrder::PostOrder>([&](Operation *op) {
    if (op->getNumRegions() > 0)
      ops.push_back(op);
  });

  bool changed = false;
  for (Operation *op : ops)
    changed |= TypeSwitch<Operation *, bool>(op)
                   .Case<IfOp, ScopeOp, SwitchOp, LoopOpInterface, TernaryOp,
                         CleanupScopeOp, TryOp, AwaitOp, CoroutineOp>(
                       [&](auto typedOp) { return flatten(typedOp, rewriter); })
                   .Default(false);
  return changed;
}

void CIRFlattenCFGPass::runOnModule() {
  Rewriter rewriter(&getContext());
  // Most functions need no second look, so repeat for each on its own.
  for (Operation &top : *getModule().getBody())
    while (flattenRegions(top, rewriter))
      ;
}

std::unique_ptr<Pass> cir::createCIRFlattenCFGPass() {
  return std::make_unique<CIRFlattenCFGPass>();
}
