//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Builder.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Folding
//===----------------------------------------------------------------------===//

// Moves constant operands of a commutative op after the others.
static bool moveConstantsLast(Operation op, ArrayRef<Attribute> constants) {
  SmallVector<Value, 4> operands, last;
  for (auto [value, constant] : llvm::zip_equal(op.getOperands(), constants))
    (constant ? last : operands).push_back(value);
  llvm::append_range(operands, last);
  if (op.getOperands() == operands)
    return false;
  op.setOperands(operands);
  return true;
}

// Folds from traits alone. A null result means the op changed in place.
static FailureOr<Value> foldTraits(Operation op,
                                   ArrayRef<Attribute> constants) {
  if (op.hasTrait(OpTrait::Commutative) && moveConstantsLast(op, constants))
    return Value();
  if (op.hasTrait(OpTrait::IsIdempotent) ||
      op.hasTrait(OpTrait::IsInvolution)) {
    Value operand = op.getOperand(0);
    if (op.getNumOperands() == 2) {
      if (operand == op.getOperand(1))
        return operand;
    } else if (Operation inner = operand.getDefiningOp(op);
               inner && &inner.getInfo() == &op.getInfo()) {
      return op.hasTrait(OpTrait::IsIdempotent) ? operand : inner.getOperand(0);
    }
  }
  return failure();
}

LogicalResult Operation::fold(ArrayRef<Attribute> constants,
                              SmallVectorImpl<OpFoldResult> &results) const {
  const OpInfo &info = getInfo();
  bool folded = info.fold && succeeded(info.fold(*this, constants, results));
  // The op itself as the result also means it changed in place.
  if (results.size() == 1 &&
      llvm::dyn_cast_if_present<Value>(results[0]) == Value(getResult(0)))
    results.clear();
  if (!results.empty())
    return success();
  if (FailureOr<Value> result = foldTraits(*this, constants);
      succeeded(result)) {
    if (*result)
      results.push_back(*result);
    return success();
  }
  return success(folded);
}

LogicalResult Operation::fold(SmallVectorImpl<OpFoldResult> &results) const {
  if (!getInfo().canFold())
    return failure();
  SmallVector<Attribute, 4> constants;
  for (Value operand : getOperands()) {
    Operation def = operand.getDefiningOp(*this);
    SmallVector<OpFoldResult, 1> value;
    if (def && def.hasTrait(OpTrait::ConstantLike)) {
      [[maybe_unused]] LogicalResult folded = def.fold({}, value);
      assert(succeeded(folded) && value.size() == 1 && "a constant must fold");
      constants.push_back(llvm::dyn_cast<Attribute>(value[0]));
    } else {
      constants.push_back({});
    }
  }
  return fold(constants, results);
}

LogicalResult OpBuilder::tryFold(Operation op,
                                 SmallVectorImpl<Value> &results) {
  assert(results.empty() && "expected empty results");
  if (op.hasTrait(OpTrait::ConstantLike))
    return failure();
  SmallVector<OpFoldResult, 4> folded;
  if (failed(op.fold(folded)))
    return failure();
  // An op that uses itself could change in place forever.
  constexpr unsigned maxInPlaceFolds = 64;
  for (unsigned i = 1; folded.empty() && succeeded(op.fold(folded));)
    if (++i == maxInPlaceFolds)
      return failure();
  if (folded.empty())
    return success();

  // Insert the constants only if there is one for every attribute.
  OpBuilder detached(context);
  SmallVector<Operation, 1> constants;
  for (auto [result, type] : llvm::zip_equal(folded, op.getResultTypes())) {
    if (auto value = llvm::dyn_cast<Value>(result)) {
      results.push_back(value);
      continue;
    }
    Operation constant = materializeConstant(
        detached, llvm::cast<Attribute>(result), type, op.getLoc());
    if (!constant) {
      for (Operation c : constants)
        c.erase();
      results.clear();
      return failure();
    }
    constants.push_back(constant);
    results.push_back(constant.getResult(0));
  }
  for (Operation constant : constants)
    insert(constant);
  return success();
}

//===----------------------------------------------------------------------===//
// Builder
//===----------------------------------------------------------------------===//

template <typename RangeT, typename FnT>
static ArrayAttr getArray(Context *ctx, RangeT &&values, FnT toAttr) {
  SmallVector<Attribute, 8> attrs;
  for (auto value : values)
    attrs.push_back(toAttr(value));
  return ArrayAttr::get(ctx, attrs);
}
ArrayAttr Builder::getI32ArrayAttr(ArrayRef<int32_t> values) {
  return getArray(context, values,
                  [&](int32_t v) { return getI32IntegerAttr(v); });
}
ArrayAttr Builder::getI64ArrayAttr(ArrayRef<int64_t> values) {
  return getArray(context, values,
                  [&](int64_t v) { return getI64IntegerAttr(v); });
}
ArrayAttr Builder::getStrArrayAttr(ArrayRef<StringRef> values) {
  return getArray(context, values,
                  [&](StringRef v) { return getStringAttr(v); });
}
ArrayAttr Builder::getTypeArrayAttr(TypeRange values) {
  return getArray(context, values, [](Type v) { return TypeAttr::get(v); });
}

//===----------------------------------------------------------------------===//
// OpBuilder
//===----------------------------------------------------------------------===//

OpBuilder::Listener::~Listener() = default;

Block OpBuilder::createBlock(Region parent, Region::iterator insertPt,
                             TypeRange argTypes, ArrayRef<Location> locs) {
  if (insertPt == Region::iterator())
    insertPt = parent.end();
  Block b = Block::create(context);
  b.addArguments(argTypes, locs);
  parent.insert(insertPt, b);
  setInsertionPointToEnd(b);
  if (listener)
    listener->notifyBlockInserted(b, Region(), {});
  return b;
}
Block OpBuilder::createBlock(Block insertBefore, TypeRange argTypes,
                             ArrayRef<Location> locs) {
  return createBlock(insertBefore.getParent(), insertBefore.getIterator(),
                     argTypes, locs);
}

Owning<Region>
OpBuilder::buildRegion(Location loc,
                       function_ref<void(OpBuilder &, Location)> body) {
  Owning region(Region::create(loc.getContext()));
  InsertionGuard guard(*this);
  createBlock(region.get());
  if (body)
    body(*this, loc);
  return region;
}

Operation OpBuilder::insert(Operation op) {
  if (block) {
    block.insert(insertPoint, op);
    if (listener)
      listener->notifyOperationInserted(op, {});
  }
  return op;
}

// Tells the listener about the blocks and operations in new regions or blocks.
static void notifyBlock(OpBuilder::Listener &listener, Block block) {
  listener.notifyBlockInserted(block, nullptr, {});
  for (Operation op : block) {
    listener.notifyOperationInserted(op, {});
    for (Region region : op.getRegions())
      for (Block nested : region)
        notifyBlock(listener, nested);
  }
}

Operation OpBuilder::clone(Operation op, IRMapping &mapper) {
  Operation newOp = insert(op.clone(mapper));
  if (listener)
    for (Region region : newOp.getRegions())
      for (Block nested : region)
        notifyBlock(*listener, nested);
  return newOp;
}
Operation OpBuilder::clone(Operation op) {
  IRMapping mapper;
  return clone(op, mapper);
}

void OpBuilder::cloneRegionBefore(Region region, Region parent,
                                  Region::iterator before, IRMapping &mapping) {
  region.cloneInto(parent, before, mapping);
  if (!listener || region.empty())
    return;
  for (auto it = mapping.lookup(region.front()).getIterator(); it != before;
       ++it)
    notifyBlock(*listener, *it);
}
void OpBuilder::cloneRegionBefore(Region region, Region parent,
                                  Region::iterator before) {
  IRMapping mapping;
  cloneRegionBefore(region, parent, before, mapping);
}
void OpBuilder::cloneRegionBefore(Region region, Block before) {
  cloneRegionBefore(region, before.getParent(), before.getIterator());
}
