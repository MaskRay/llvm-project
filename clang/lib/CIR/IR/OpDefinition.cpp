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

static std::pair<unsigned, unsigned> getOperandSegment(Operation op,
                                                       unsigned index) {
  const OpInfo &info = op.getInfo();
  if (!info.hasOperandSegments())
    return detail::getGroup(info.operands, index, op.getNumOperands());
  const int32_t *sizes = info.getOperandSegments(op.getFieldData());
  return {std::accumulate(sizes, sizes + index, 0u), sizes[index]};
}

OperandRange cir::detail::getOperandGroup(Operation op, unsigned index) {
  auto [start, size] = getOperandSegment(op, index);
  return op.getOperands().slice(start, size);
}
MutableOperandRange cir::detail::getMutableOperandGroup(Operation op,
                                                        unsigned index) {
  auto [start, size] = getOperandSegment(op, index);
  return {op, start, size, op.getInfo().hasOperandSegments() ? int(index) : -1};
}

//===----------------------------------------------------------------------===//
// Building
//===----------------------------------------------------------------------===//

DenseI32ArrayAttr
cir::detail::addOperandGroups(Context *ctx, SmallVectorImpl<Value> &operands,
                              ArrayRef<ValueRange> groups) {
  SmallVector<int32_t> sizes;
  for (ValueRange group : groups) {
    operands.append(group.begin(), group.end());
    sizes.push_back(group.size());
  }
  return DenseI32ArrayAttr::get(ctx, sizes);
}

void cir::detail::ensureTerminator(const OpInfo &info, Region region,
                                   Location loc) {
  if (region.empty())
    region.emplaceBlock(loc.getContext());
  Block block = region.back();
  if (!block.empty() && block.back().hasTrait(OpTrait::IsTerminator))
    return;
  block.push_back(Operation::create(loc, *info.implicitTerminator, {}, {}));
}

void cir::detail::nameResults(Operation op,
                              function_ref<void(Value, StringRef)> setName) {
  ArrayRef<ValueInfo> groups = op.getInfo().results;
  for (auto [i, group] : llvm::enumerate(groups)) {
    auto [start, size] = getGroup(groups, i, op.getNumResults());
    if (size)
      setName(op.getResult(start), group.name);
  }
}

//===----------------------------------------------------------------------===//
// Verification and folding
//===----------------------------------------------------------------------===//

LogicalResult cir::detail::verifyOperandGroups(Operation op, unsigned index,
                                               unsigned field) {
  const OpInfo &info = op.getInfo();
  StringRef name = info.fields[field].name;
  ArrayRef<int32_t> sizes =
      op.getNodeField<DenseI32ArrayAttr>(field).asArrayRef();
  if (llvm::any_of(sizes, [](int32_t size) { return size < 0; }))
    return op.emitOpError("'")
           << name << "' attribute cannot have negative elements";
  size_t total = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
  size_t expected = getOperandGroup(op, index).size();
  if (total != expected)
    return op.emitOpError()
           << info.operands[index].name << " count (" << expected
           << ") does not match with the total size (" << total
           << ") specified in attribute '" << name << "'";
  return success();
}

LogicalResult cir::detail::verifyInferredTypes(Operation op) {
  const OpInfo &info = op.getInfo();
  SmallVector<Value, 4> operands(op.getOperands().begin(),
                                 op.getOperands().end());
  SmallVector<Type, 2> types(info.results.size());
  info.inferResultTypes(op, operands, op.getFieldData(), types.data());
  if (op.getResultTypes() == types)
    return success();
  return emitError(op.getLoc())
         << "'" << op.getName() << "' op inferred type(s) " << types
         << " are incompatible with return type(s) of operation "
         << op.getResultTypes();
}

LogicalResult
cir::detail::addFoldResult(Operation op, OpFoldResult result,
                           SmallVectorImpl<OpFoldResult> &results) {
  if (!result)
    return failure();
  if (llvm::dyn_cast<Value>(result) != op.getResult(0))
    results.push_back(result);
  return success();
}
