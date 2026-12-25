//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/OpDefinition.h"
#include <numeric>

using namespace cir;

std::pair<unsigned, unsigned> cir::detail::getGroup(ArrayRef<ValueInfo> groups,
                                                    unsigned index,
                                                    unsigned total) {
  unsigned rest = total + 1 - groups.size(), start = 0;
  for (const ValueInfo &group : groups.take_front(index))
    start += group.kind == ValueInfo::Single ? 1 : rest;
  return {start, groups[index].kind == ValueInfo::Single ? 1 : rest};
}

static std::pair<unsigned, unsigned> getOperandSegment(Operation *op,
                                                       unsigned index) {
  const OpInfo &info = op->getInfo();
  if (!info.hasOperandSegments())
    return detail::getGroup(info.operands, index, op->getNumOperands());
  const int32_t *sizes = info.getOperandSegments(op->getSlots());
  return {std::accumulate(sizes, sizes + index, 0u), sizes[index]};
}

OperandRange cir::detail::getOperandGroup(Operation *op, unsigned index) {
  auto [start, size] = getOperandSegment(op, index);
  return op->getOperands().slice(start, size);
}
MutableOperandRange cir::detail::getMutableOperandGroup(Operation *op,
                                                        unsigned index) {
  auto [start, size] = getOperandSegment(op, index);
  return {op, start, size,
          op->getInfo().hasOperandSegments() ? int(index) : -1};
}

//===----------------------------------------------------------------------===//
// Building
//===----------------------------------------------------------------------===//

Operation *cir::detail::createOp(OpBuilder &builder, Location loc,
                                 const OpInfo &info,
                                 function_ref<void(OperationState &)> build) {
  OperationState state(loc, info);
  build(state);
  return builder.create(state);
}
Operation *cir::detail::createOp(OpBuilder &builder, Location loc,
                                 const OpInfo &info, TypeRange types,
                                 ValueRange operands,
                                 ArrayRef<NamedAttribute> attrs) {
  OperationState state(loc, info);
  buildOp(state, types, operands, attrs);
  return builder.create(state);
}

void cir::detail::buildOp(OperationState &state, TypeRange types,
                          ValueRange operands, ArrayRef<NamedAttribute> attrs) {
  state.addOperands(operands);
  state.addTypes(types);
  for (NamedAttribute attr : attrs) {
    std::optional<unsigned> field =
        state.info.findField(attr.getName().getValue());
    if (!field)
      state.attributes.append(attr);
    else if (failed(setFieldFromAttr(state.info, *field, state.slots.data(),
                                     attr.getValue())))
      llvm::report_fatal_error("invalid attribute for a field");
  }
  addRegions(state, llvm::count_if(state.info.regions, [](const ValueInfo &r) {
               return r.kind == ValueInfo::Single;
             }));
}

void cir::detail::addRegions(OperationState &state, unsigned count) {
  while (count--)
    state.addRegion();
}

void cir::detail::inferResultTypes(OperationState &state) {
  if (failed(state.info.inferResultTypes(state)))
    llvm::report_fatal_error("failed to infer the result types");
}

size_t cir::detail::addOperandGroups(OperationState &state,
                                     ArrayRef<ValueRange> groups,
                                     unsigned field) {
  size_t before = state.operands.size();
  SmallVector<int32_t> sizes;
  for (ValueRange group : groups) {
    state.addOperands(group);
    sizes.push_back(group.size());
  }
  state.setNodeField(field, DenseI32ArrayAttr::get(state.getContext(), sizes));
  return state.operands.size() - before;
}

void cir::detail::ensureTerminator(const OpInfo &info, Region &region,
                                   Location loc) {
  if (region.empty())
    region.emplaceBlock();
  Block &block = region.back();
  if (!block.empty() && block.back().hasTrait(OpTrait::IsTerminator))
    return;
  OperationState state(loc, *info.implicitTerminator);
  block.push_back(Operation::create(state));
}

void cir::detail::nameResults(Operation *op,
                              function_ref<void(Value, StringRef)> setName) {
  ArrayRef<ValueInfo> groups = op->getInfo().results;
  for (auto [i, group] : llvm::enumerate(groups)) {
    auto [start, size] = getGroup(groups, i, op->getNumResults());
    if (size)
      setName(op->getResult(start), group.name);
  }
}

//===----------------------------------------------------------------------===//
// Verification and folding
//===----------------------------------------------------------------------===//

LogicalResult cir::detail::verifyOperandGroups(Operation *op, unsigned index,
                                               unsigned field) {
  const OpInfo &info = op->getInfo();
  StringRef name = info.fields[field].name;
  ArrayRef<int32_t> sizes =
      op->getNodeField<DenseI32ArrayAttr>(field).asArrayRef();
  if (llvm::any_of(sizes, [](int32_t size) { return size < 0; }))
    return op->emitOpError("'")
           << name << "' attribute cannot have negative elements";
  size_t total = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
  size_t expected = getOperandGroup(op, index).size();
  if (total != expected)
    return op->emitOpError()
           << info.operands[index].name << " count (" << expected
           << ") does not match with the total size (" << total
           << ") specified in attribute '" << name << "'";
  return success();
}

LogicalResult cir::detail::verifyInferredTypes(Operation *op) {
  OperationState state(op->getLoc(), op->getInfo());
  state.addOperands(op->getOperands());
  llvm::copy(ArrayRef(op->getSlots(), op->getInfo().numSlots),
             state.slots.begin());
  if (failed(op->getInfo().inferResultTypes(state)))
    return failure();
  if (op->getResultTypes() == state.types)
    return success();
  return emitError(op->getLoc())
         << "'" << op->getName() << "' op inferred type(s) " << state.types
         << " are incompatible with return type(s) of operation "
         << op->getResultTypes();
}

LogicalResult
cir::detail::addFoldResult(Operation *op, OpFoldResult result,
                           SmallVectorImpl<OpFoldResult> &results) {
  if (!result)
    return failure();
  if (llvm::dyn_cast<Value>(result) != op->getResult(0))
    results.push_back(result);
  return success();
}
