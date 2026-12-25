//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RecordTypeConverter.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Rewriter.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace cir;

RecordRewritingTypeConverter::RecordRewritingTypeConverter() {
  // convertType() converts nested types, so don't walk into the result.
  attrReplacer.addReplacement(
      [this](Type type) -> std::optional<std::pair<Type, WalkResult>> {
        return std::make_pair(convertType(type), WalkResult::skip());
      });
}

Type RecordRewritingTypeConverter::convertType(Type type) {
  if (Type converted = convertedTypes.lookup(type))
    return converted;
  Type converted = convertTypeImpl(type);
  convertedTypes[type] = converted;
  return converted;
}

Type RecordRewritingTypeConverter::convertTypeImpl(Type type) {
  if (typeMayChange(type))
    return convertChangingType(type);
  return llvm::TypeSwitch<Type, Type>(type)
      .Case<PointerType>([&](PointerType ptr) {
        return PointerType::get(convertType(ptr.getPointee()),
                                ptr.getAddrSpace());
      })
      .Case<ArrayType>([&](ArrayType array) {
        return ArrayType::get(convertType(array.getElementType()),
                              array.getSize());
      })
      .Case<FuncType>([&](FuncType func) {
        return FuncType::get(convertTypes(func.getInputs()),
                             convertType(func.getReturnType()),
                             /*isVarArg=*/func.getVarArg());
      })
      .Case<StructType, UnionType>(
          [&](auto record) { return convertRecordType(record); })
      .Default([](Type other) { return other; });
}

Attribute RecordRewritingTypeConverter::convertAttr(Attribute attr) {
  return attrReplacer.replace(attr);
}

llvm::SmallVector<Type>
RecordRewritingTypeConverter::convertTypes(llvm::ArrayRef<Type> types) {
  return llvm::map_to_vector(types,
                             [this](Type type) { return convertType(type); });
}

bool RecordRewritingTypeConverter::hasChangingType(Operation *op) {
  auto changes = [this](Type type) { return convertType(type) != type; };
  return llvm::any_of(op->getOperandTypes(), changes) ||
         llvm::any_of(op->getResultTypes(), changes);
}

// Whether `op`, one of whose types changes, may be replaced by its fold.
static bool isFoldable(Operation *op, RecordRewritingTypeConverter &tc) {
  if (auto select = llvm::dyn_cast<SelectOp>(op))
    return bool(select.getCondition().getDefiningOp<ConstantOp>());
  if (auto cast = llvm::dyn_cast<CastOp>(op)) {
    Value src = cast.getSrc();
    auto constant = src.getDefiningOp<ConstantOp>();
    return constant && tc.convertType(src.getType()) == src.getType() &&
           llvm::isa<UndefAttr, PoisonAttr>(constant.getValue());
  }
  return llvm::isa<ScopeOp>(op);
}

void RecordRewritingTypeConverter::foldChangingOps(Module module) {
  Rewriter rewriter(module->getContext());
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!llvm::isa<SelectOp, CastOp, ScopeOp>(op) || !hasChangingType(op) ||
        !isFoldable(op, *this))
      return WalkResult::advance();
    rewriter.setInsertionPoint(op);
    llvm::SmallVector<Value, 1> results;
    if (failed(rewriter.tryFold(op, results)) || results.empty())
      return WalkResult::advance();
    rewriter.replaceOp(op, results);
    return WalkResult::skip();
  });
}

void RecordRewritingTypeConverter::convertModuleTypes(Module module) {
  module->walk([&](Operation *op) {
    if (op == module.getOperation())
      return;
    for (Value result : op->getResults())
      result.setType(convertType(result.getType()));
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          arg.setType(convertType(arg.getType()));
    for (auto [i, field] : llvm::enumerate(op->getInfo().fields))
      if (field.kind == FieldInfo::Node)
        if (auto attr = op->getNodeField<Attribute>(i))
          op->setNodeField(i, convertAttr(attr));
  });
}

void RecordRewritingTypeConverter::restoreRecordTypeNames() {
  for (RecordType type : convertedRecordTypes)
    type.removeABIConversionNamePrefix();
}

bool RecordRewritingTypeConverter::reachesChangingType(
    Type type, llvm::SmallPtrSetImpl<Type> &visiting) const {
  if (typeMayChange(type))
    return true;

  // Only records can be cyclic.
  if (llvm::isa<RecordType>(type) && !visiting.insert(type).second)
    return false;

  bool found = false;
  if (auto walk = type.getInfo().walk)
    walk(
        type.getImpl(), [](Attribute) {},
        [&](Type sub) { found = found || reachesChangingType(sub, visiting); });
  return found;
}

bool RecordRewritingTypeConverter::recordNeedsConversion(RecordType type) {
  auto it = recordNeedsConversionCache.find(type);
  if (it != recordNeedsConversionCache.end())
    return it->second;

  // Nested results may be partial inside a cycle, so cache only this one.
  llvm::SmallPtrSet<Type, 8> visiting;
  bool result = reachesChangingType(type, visiting);
  recordNeedsConversionCache[type] = result;
  return result;
}

RecordType RecordRewritingTypeConverter::convertRecordType(RecordType type) {
  // Keep records that reach no changing type, including through nested ones.
  if (!recordNeedsConversion(type))
    return type;

  auto convertPadding = [&]() -> Type {
    if (auto u = llvm::dyn_cast<UnionType>(type))
      if (Type pad = u.getPadding())
        return convertType(pad);
    return {};
  };

  // Unnamed record types can't be referred to recursively, so we can just
  // convert this one. It also doesn't have uniqueness problems, so we can
  // just do a conversion on it.
  if (!type.getName()) {
    llvm::SmallVector<Type> members = convertTypes(type.getMembers());
    if (llvm::isa<UnionType>(type))
      return UnionType::get(type.getContext(), members, type.getPacked(),
                            convertPadding(), type.getMemberKinds());
    return StructType::get(type.getContext(), members, type.getPacked(),
                           llvm::cast<StructType>(type).getIsClass(),
                           type.getMemberKinds());
  }

  assert(!type.isIncomplete() || type.getMembers().empty());

  // If the type has already been converted, we can just return, since there
  // is nothing to do. Also, if it is incomplete, it can't have invalid
  // members! So we can skip transforming it.
  if (type.isIncomplete() || type.isABIConvertedRecord())
    return type;

  RecordType convertedType;
  if (llvm::isa<UnionType>(type))
    convertedType =
        UnionType::get(type.getContext(), type.getABIConvertedName());
  else
    convertedType =
        StructType::get(type.getContext(), type.getABIConvertedName(),
                        llvm::cast<StructType>(type).getIsClass());

  // Return the type if it is already converted, or the incomplete version if
  // `type` is being converted: the outer call completes it.
  if (convertedType.isComplete() || llvm::is_contained(recordStack, type))
    return convertedType;

  recordStack.push_back(type);
  llvm::SmallVector<Type> members = convertTypes(type.getMembers());
  Type padding = convertPadding();
  recordStack.pop_back();

  convertedType.complete(members, type.getPacked(), padding,
                         type.getMemberKinds());
  convertedRecordTypes.push_back(convertedType);
  return convertedType;
}
