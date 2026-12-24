//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"

using namespace cir;

// Find the block that an alloca should be hoisted into: the entry block of the
// enclosing function, or of a nested op that is isolated from above, such as
// cir.register_exit_dtor.
static Block *getHoistDestBlock(AllocaOp alloca) {
  Region *region = alloca->getParentRegion();
  while (!region->getParentOp()->hasTrait(OpTrait::IsIsolatedFromAbove))
    region = region->getParentRegion();
  return &region->front();
}

static void process(FuncOp func) {
  // Keep track of destination so that the order of allocas is preserved.
  DenseMap<Block *, Operation *> insertPoints;

  // Post-order is the default, but the code below requires it, so
  // let's not depend on the default staying that way.
  func.getBody().walk<WalkOrder::PostOrder>([&](AllocaOp alloca) {
    // Don't hoist allocas with dynamic alloca size.
    if (alloca.getDynAllocSize())
      return;
    Block *destBlock = getHoistDestBlock(alloca);
    if (alloca->getBlock() == destBlock) {
      // Already in the right block, but not necessarily ahead of the control
      // flow in it. This pass runs before FlattenCFG, which splits the body at
      // each structured control-flow op, so an alloca that sits after one ends
      // up in a non-entry block and SROA only ever collects allocas from the
      // entry block, so it would never be promoted at all.
      // Only a region-carrying op ahead of the alloca can strand it that way;
      // straight-line code cannot.
      if (std::all_of(
              destBlock->begin(), alloca->getIterator(),
              [](Operation &blockOp) { return blockOp.getNumRegions() == 0; }))
        return;
    }

    hoistAlloca(alloca, *destBlock, insertPoints[destBlock]);
  });
}

namespace {
struct HoistAllocasPass : Pass {
  HoistAllocasPass() : Pass("HoistAllocas", "cir-hoist-allocas") {}
  void runOnModule() override {
    getModule().walk<WalkOrder::PreOrder>([](FuncOp func) {
      process(func);
      return WalkResult::skip();
    });
  }
};
} // namespace

std::unique_ptr<Pass> cir::createHoistAllocasPass() {
  return std::make_unique<HoistAllocasPass>();
}
