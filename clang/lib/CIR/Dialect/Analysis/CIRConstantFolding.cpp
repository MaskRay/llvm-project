//===- CIRConstantFolding.cpp - Fold CIR values without rewriting ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRConstantFolding.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/ControlFlow.h"
#include "clang/CIR/IR/SideEffects.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace cir;

// Fold result `index` of `branch` to the constant every value flowing into it
// agrees on, given its operands folded to `operands`.
cir::Attribute ConstantFolder::foldRegionBranchResult(
    cir::RegionBranchOpInterface branch, unsigned index,
    llvm::ArrayRef<cir::Attribute> operands, unsigned depth) {
  // The regions control may reach: those the operands let it enter, and those
  // reached from them.
  llvm::SmallVector<cir::RegionSuccessor> worklist;
  branch.getEntrySuccessorRegions(operands, worklist);
  llvm::SmallPtrSet<cir::Region *, 4> reachable;
  bool mayEnterNoRegion = false;
  while (!worklist.empty()) {
    cir::RegionSuccessor successor = worklist.pop_back_val();
    if (successor.isParent()) {
      mayEnterNoRegion = true;
      continue;
    }
    cir::Region *region = successor.getSuccessor();
    if (!reachable.insert(region).second)
      continue;
    for (cir::Block &block : *region) {
      if (!block.mightHaveTerminator())
        continue;
      if (auto terminator =
              cir::dyn_cast<cir::RegionBranchTerminatorOpInterface>(
                  block.getTerminator()))
        branch.getSuccessorRegions(terminator.getOperation(), worklist);
    }
  }

  auto parent = cir::RegionSuccessor::parent();
  llvm::SmallVector<cir::RegionBranchPoint> predecessors;
  branch.getPredecessors(parent, predecessors);
  cir::Attribute folded;
  for (cir::RegionBranchPoint predecessor : predecessors) {
    std::optional<cir::OperandRange> values;
    if (predecessor.isParent()) {
      if (mayEnterNoRegion)
        values = branch.getEntrySuccessorOperands(parent);
    } else {
      auto terminator = cir::cast<cir::RegionBranchTerminatorOpInterface>(
          predecessor.getTerminatorPredecessorOrNull());
      if (reachable.contains(terminator->getParentRegion()))
        values = terminator.getSuccessorOperands(parent);
    }
    if (!values)
      continue;
    if (index >= values->size())
      return {};
    cir::Attribute attr = fold((*values)[index], depth + 1);
    if (!attr || (folded && attr != folded))
      return {};
    folded = attr;
  }
  return folded;
}

cir::Attribute ConstantFolder::fold(cir::Value value, unsigned depth) {
  if (auto constant = value.getDefiningOp<ConstantOp>())
    return constant.getValue();

  constexpr unsigned maxDepth = 8;
  auto result = cir::dyn_cast<cir::OpResult>(value);
  if (!result || depth >= maxDepth)
    return {};

  // Shared operands and repeated queries fold once.
  if (auto it = cache.find(value);
      it != cache.end() && (it->second.attr || it->second.depth <= depth))
    return it->second.attr;
  cir::Attribute attr = foldResult(result, depth);
  cache[value] = {attr, depth};
  return attr;
}

cir::Attribute ConstantFolder::foldResult(cir::OpResult result,
                                          unsigned depth) {
  cir::Operation *def = result.getOwner();
  // A region branch folds through whichever operands fold. Any other op needs
  // all of them, and no effects, so reject it before folding any.
  auto branch = cir::dyn_cast<cir::RegionBranchOpInterface>(def);
  if (!branch && (def->getNumRegions() != 0 || !cir::isMemoryEffectFree(def)))
    return {};

  llvm::SmallVector<cir::Attribute> operands;
  for (cir::Value operand : def->getOperands()) {
    operands.push_back(fold(operand, depth + 1));
    if (!branch && !operands.back())
      return {};
  }

  if (branch)
    return foldRegionBranchResult(branch, result.getResultNumber(), operands,
                                  depth);

  // TODO: Drop this once cir.cmp has a folder.
  if (auto cmp = cir::dyn_cast<CmpOp>(def))
    return cmp.foldConstantOperands(operands[0], operands[1]);

  // CIR folders never update their operation in place, so this leaves the IR
  // unchanged.
  llvm::SmallVector<cir::OpFoldResult> results;
  if (cir::failed(def->fold(operands, results)) || results.empty())
    return {};
  cir::OpFoldResult folded = results[result.getResultNumber()];
  if (auto foldedValue = cir::dyn_cast<cir::Value>(folded))
    return foldedValue == result ? cir::Attribute()
                                 : fold(foldedValue, depth + 1);
  return cir::cast<cir::Attribute>(folded);
}

std::optional<bool> ConstantFolder::foldBool(cir::Value value) {
  if (auto boolAttr = cir::dyn_cast_if_present<BoolAttr>(fold(value)))
    return boolAttr.getValue();
  return std::nullopt;
}
