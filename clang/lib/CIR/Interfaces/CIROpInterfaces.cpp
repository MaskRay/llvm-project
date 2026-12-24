//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the interface to CIR operations.
//
//===----------------------------------------------------------------------===//
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/MissingFeatures.h"

using namespace cir;

#define GET_OP_INTERFACE_DEFS
#include "clang/CIR/Interfaces/CIROpInterfaces.inc"

//===----------------------------------------------------------------------===//
// Branches
//===----------------------------------------------------------------------===//

LogicalResult cir::detail::verifyBranchOpInterface(BranchOpInterface op) {
  for (auto [i, dest] : llvm::enumerate(op.getSuccessors())) {
    SuccessorOperands operands = op.getSuccessorOperands(i);
    if (operands.size() != dest->getNumArguments())
      return op.emitError()
             << "branch has " << operands.size() << " operands for successor #"
             << i << ", but target block has " << dest->getNumArguments();
    for (unsigned j = operands.getProducedOperandCount(), e = operands.size();
         j != e; ++j)
      if (operands[j].getType() != dest->getArgument(j).getType())
        return op.emitError() << "type mismatch for bb argument #" << j
                              << " of successor #" << i;
  }
  return success();
}

void cir::detail::getTerminatorSuccessorRegions(
    Operation *terminator, SmallVectorImpl<RegionSuccessor> &regions) {
  if (auto parent =
          dyn_cast_or_null<RegionBranchOpInterface>(terminator->getParentOp()))
    parent.getSuccessorRegions(terminator, regions);
}

OperandRange
RegionBranchOpInterface::getSuccessorOperands(RegionBranchPoint src,
                                              RegionSuccessor dest) {
  if (src.isParent())
    return getEntrySuccessorOperands(dest);
  return cast<RegionBranchTerminatorOpInterface>(
             src.getTerminatorPredecessorOrNull())
      .getSuccessorOperands(dest);
}

SmallVector<RegionBranchPoint>
RegionBranchOpInterface::getAllRegionBranchPoints() {
  SmallVector<RegionBranchPoint> points = {RegionBranchPoint::parent()};
  for (Region &region : getRegions())
    for (Block &block : region)
      if (!block.empty() &&
          isa<RegionBranchTerminatorOpInterface>(block.back()))
        points.push_back(&block.back());
  return points;
}

void RegionBranchOpInterface::getPredecessors(
    RegionSuccessor successor,
    SmallVectorImpl<RegionBranchPoint> &predecessors) {
  for (RegionBranchPoint point : getAllRegionBranchPoints()) {
    SmallVector<RegionSuccessor> successors;
    getSuccessorRegions(point, successors);
    if (llvm::is_contained(successors, successor))
      predecessors.push_back(point);
  }
}

LogicalResult
cir::detail::verifyRegionBranchOpInterface(RegionBranchOpInterface op) {
  for (RegionBranchPoint point : op.getAllRegionBranchPoints()) {
    SmallVector<RegionSuccessor> successors;
    op.getSuccessorRegions(point, successors);
    for (RegionSuccessor successor : successors) {
      auto emitEdgeError = [&] {
        InFlightDiagnostic diag =
            op.emitOpError("along control flow edge from ");
        if (Operation *terminator = point.getTerminatorPredecessorOrNull()) {
          diag << "Operation " << terminator->getName();
          diag.attachNote(terminator->getLoc()) << "region branch point";
        } else {
          diag << "parent";
          diag.attachNote(op.getLoc()) << "region branch point";
        }
        diag << " to ";
        if (Region *region = successor.getSuccessor())
          diag << "Region #" << region->getRegionNumber();
        else
          diag << "Operation " << op->getName();
        return diag;
      };

      OperandRange operands = op.getSuccessorOperands(point, successor);
      ValueRange inputs = op.getSuccessorInputs(successor);
      if (operands.size() != inputs.size())
        return emitEdgeError()
               << ": region branch point has " << operands.size()
               << " operands, but region successor needs " << inputs.size()
               << " inputs";
      for (auto [i, operand, input] : llvm::enumerate(operands, inputs))
        if (operand.getType() != input.getType())
          return emitEdgeError()
                 << ": successor operand type #" << i << " "
                 << operand.getType() << " should match successor input type #"
                 << i << " " << input.getType();
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Functions
//===----------------------------------------------------------------------===//

// `plural` is "arguments" or "results".
static LogicalResult verifyAttrDicts(FunctionOpInterface op, ArrayAttr dicts,
                                     unsigned count, StringRef singular,
                                     StringRef plural) {
  if (!dicts)
    return success();
  if (dicts.size() != count)
    return op.emitOpError()
           << "expects " << singular
           << " attribute array to have the same number of elements as the "
              "number of function "
           << plural << ", got " << dicts.size() << ", but expected " << count;
  for (Attribute attr : dicts) {
    auto dict = dyn_cast_or_null<DictionaryAttr>(attr);
    if (!dict)
      return op.emitOpError()
             << "expects " << singular
             << " attribute dictionary to be a DictionaryAttr, but got `"
             << attr << "`";
    for (NamedAttribute named : dict)
      if (!named.getName().getValue().contains('.'))
        return op.emitOpError()
               << plural << " may only have dialect attributes";
  }
  return success();
}

LogicalResult cir::detail::verifyFunctionOpInterface(FunctionOpInterface op) {
  ArrayRef<Type> argTypes = op.getArgumentTypes();
  if (failed(op.verifyType()) ||
      failed(verifyAttrDicts(op, op.getArgAttrsAttr(), argTypes.size(),
                             "argument", "arguments")) ||
      failed(verifyAttrDicts(op, op.getResAttrsAttr(),
                             op.getResultTypes().size(), "result", "results")))
    return failure();
  if (op.isExternal())
    return success();

  Block &entry = op.front();
  if (entry.getNumArguments() != argTypes.size())
    return op.emitOpError("entry block must have ")
           << argTypes.size() << " arguments to match function signature";
  for (auto [i, type, arg] : llvm::enumerate(argTypes, entry.getArguments()))
    if (type != arg.getType())
      return op.emitOpError("type of entry block argument #")
             << i << '(' << arg.getType()
             << ") must match the type of the corresponding argument in "
             << "function signature(" << type << ')';
  return success();
}

Block *cir::function_interface_impl::addEntryBlock(Operation *func,
                                                   ArrayRef<Type> argTypes) {
  Region &body = func->getRegion(0);
  assert(body.empty() && "the function already has a body");
  Block &entry = body.emplaceBlock();
  // The arguments get the location of the function.
  for (Type type : argTypes)
    entry.addArgument(type, func->getLoc());
  return &entry;
}

DictionaryAttr cir::function_interface_impl::getAttrDict(ArrayAttr dicts,
                                                         unsigned index) {
  return dicts ? cast<DictionaryAttr>(dicts[index]) : DictionaryAttr();
}

ArrayRef<NamedAttribute>
cir::function_interface_impl::getAttrs(ArrayAttr dicts, unsigned index) {
  DictionaryAttr dict = getAttrDict(dicts, index);
  return dict ? dict.getValue() : ArrayRef<NamedAttribute>();
}

void cir::function_interface_impl::getAllAttrDicts(
    ArrayAttr dicts, unsigned count, Context *ctx,
    SmallVectorImpl<DictionaryAttr> &result) {
  if (!dicts)
    result.append(count, DictionaryAttr::get(ctx));
  else
    for (Attribute dict : dicts)
      result.push_back(cast<DictionaryAttr>(dict));
}

ArrayAttr
cir::function_interface_impl::getAttrDictArray(Context *ctx,
                                               ArrayRef<DictionaryAttr> dicts) {
  if (llvm::all_of(dicts, [](DictionaryAttr d) { return !d || d.empty(); }))
    return {};
  SmallVector<Attribute> attrs;
  for (DictionaryAttr dict : dicts)
    attrs.push_back(dict ? dict : DictionaryAttr::get(ctx));
  return ArrayAttr::get(ctx, attrs);
}

ArrayAttr cir::function_interface_impl::replaceAttrDict(ArrayAttr dicts,
                                                        unsigned count,
                                                        unsigned index,
                                                        DictionaryAttr dict) {
  SmallVector<DictionaryAttr> all;
  getAllAttrDicts(dicts, count, dict.getContext(), all);
  all[index] = dict;
  return getAttrDictArray(dict.getContext(), all);
}

DictionaryAttr cir::function_interface_impl::setAttr(Context *ctx,
                                                     DictionaryAttr dict,
                                                     StringRef name,
                                                     Attribute value) {
  NamedAttrList attrs;
  if (dict)
    attrs.append(dict.begin(), dict.end());
  if (value)
    attrs.set(name, value);
  else
    attrs.erase(name);
  return attrs.getDictionary(ctx);
}

//===----------------------------------------------------------------------===//
// Global values
//===----------------------------------------------------------------------===//

bool CIRGlobalValueInterface::hasDefaultVisibility() {
  return getGlobalVisibility() == cir::VisibilityKind::Default;
}

bool CIRGlobalValueInterface::canBenefitFromLocalAlias() {
  assert(!cir::MissingFeatures::supportIFuncAttr());
  // hasComdat here should be isDeduplicateComdat, but as far as clang codegen
  // is concerned, there is no case for Comdat::NoDeduplicate as all comdat
  // would be Comdat::Any or Comdat::Largest (in the case of MS ABI). And CIRGen
  // wouldn't even generate Comdat::Largest comdat as it tries to leave ABI
  // specifics to LLVM lowering stage, thus here we don't need test Comdat
  // selectionKind.
  return hasDefaultVisibility() && hasExternalLinkage() && !isDeclaration() &&
         !hasComdat();
}
