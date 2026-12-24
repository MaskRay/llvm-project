//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that returns the value stored to a function's
// return slot directly, when that store reaches the only return or
// immediately precedes the load of the slot.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/MissingFeatures.h"

using namespace cir;

// Returns `op` as a store to `slot` that may be forwarded, or null.
static StoreOp getStoreToSlot(Operation *op, Value slot) {
  auto store = dyn_cast_if_present<StoreOp>(op);
  // Classic codegen also forwards the volatile stores that every memory access
  // in a function with an SEH __try becomes.
  assert(!MissingFeatures::functionUsesSEHTry());
  if (!store || store.getAddr() != slot || store.isVolatileOrAtomic())
    return {};
  return store;
}

// Returns true if `value` is used after `op` in `op`'s block.
static bool isUsedAfter(Value value, Operation *op) {
  Block *block = op->getBlock();
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    return user->getBlock() == block && op->isBeforeInBlock(user);
  });
}

// Returns true if `store` precedes `load` in its block, or if `store`'s block
// reaches `load`'s block through a chain of single predecessors. This is the
// quick dominance check of classic codegen; full dominance would forward
// stores that classic codegen keeps.
static bool reachesThroughSinglePredecessors(StoreOp store, LoadOp load) {
  Block *storeBlock = store->getBlock();
  if (load->getBlock() == storeBlock)
    return store->isBeforeInBlock(load);

  // Walk up from the load's block until the store's block. Stop at a block
  // with no single predecessor, or at a block seen before: an unreachable
  // cycle of single predecessors that never reaches the store.
  SmallPtrSet<Block *, 4> visited;
  for (Block *block = load->getBlock(); block != storeBlock;
       block = block->getSinglePredecessor()) {
    if (!block || !visited.insert(block).second)
      return false;
  }
  return true;
}

// Returns the function's only return, or null if it has several or returns
// nothing. Classic codegen returns through a single return block, so only
// such a function is a candidate.
static ReturnOp getOnlyValueReturn(FuncOp func) {
  if (func.getFunctionType().hasVoidReturn())
    return {};
  ReturnOp ret;
  WalkResult walk = func.walk([&](ReturnOp op) {
    if (ret)
      return WalkResult::interrupt();
    ret = op;
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return {};
  return ret;
}

// Returns the load of a scalar return slot that `ret` returns, or null. The
// load must be in the return's block, only feed the return, and be neither
// volatile nor atomic.
static LoadOp getReturnSlotLoad(ReturnOp ret) {
  // Classic codegen forwards only a return that is not coerced. Call
  // convention lowering has already replaced the operand of a coerced return.
  auto load = ret.getInput().front().getDefiningOp<LoadOp>();
  if (!load || !load.getResult().hasOneUse() ||
      load->getBlock() != ret->getBlock() || load.isVolatileOrAtomic())
    return {};
  // Classic codegen stores only scalars to the slot with a single store;
  // aggregates and complex values are copied or stored by parts.
  auto slot = load.getAddr().getDefiningOp<AllocaOp>();
  if (!slot || !slot.getReturnSlot() ||
      isa<RecordType, ArrayType, ComplexType>(slot.getAllocaType()))
    return {};
  return load;
}

// Finds the store whose value `load`, the return slot load feeding the
// function's only return, can be replaced with. This follows
// findDominatingStoreToReturnValue in clang/lib/CodeGen/CGCall.cpp.
static StoreOp findDominatingStoreToReturnSlot(LoadOp load) {
  Value slot = load.getAddr();

  // If the slot has other uses than one store and the load, only the operation
  // right before the load is considered. The store is erased, so nothing may
  // read the slot after the load.
  if (!slot.hasNUses(2)) {
    if (isUsedAfter(slot, load))
      return {};
    // Classic codegen also looks past lifetime.end markers and fake uses
    // between the store and the load.
    assert(!MissingFeatures::emitLifetimeMarkers());
    assert(!MissingFeatures::fakeUseCleanup());
    return getStoreToSlot(load->getPrevNode(), slot);
  }

  Operation *user = *llvm::find_if(slot.getUsers(), [&](Operation *op) {
    return op != load.getOperation();
  });
  StoreOp store = getStoreToSlot(user, slot);
  if (!store || !reachesThroughSinglePredecessors(store, load))
    return {};
  return store;
}

static void forwardReturnSlot(FuncOp func) {
  ReturnOp ret = getOnlyValueReturn(func);
  if (!ret)
    return;
  LoadOp load = getReturnSlotLoad(ret);
  if (!load)
    return;
  StoreOp store = findDominatingStoreToReturnSlot(load);
  if (!store)
    return;

  auto slot = load.getAddr().getDefiningOp<AllocaOp>();
  ret.getInputMutable().assign(store.getValue());
  load.erase();
  store.erase();
  if (slot->use_empty())
    slot.erase();
}

namespace {
struct CIRForwardReturnSlotPass : Pass {
  CIRForwardReturnSlotPass()
      : Pass("CIRForwardReturnSlot", "cir-forward-return-slot") {}
  void runOnModule() override {
    for (FuncOp func : getModule().getOps<FuncOp>())
      forwardReturnSlot(func);
  }
};
} // namespace

std::unique_ptr<Pass> cir::createCIRForwardReturnSlotPass() {
  return std::make_unique<CIRForwardReturnSlotPass>();
}
