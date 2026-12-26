//===- CIRTransformUtils.cpp - Shared helpers for CIR transforms ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/MissingFeatures.h"

bool cir::isLifetimeMarkerOnly(cir::Region region) {
  if (!llvm::hasSingleElement(region))
    return false;

  bool hasLifetimeEnd = false;
  for (cir::Operation op : region.front()) {
    if (cir::isa<cir::LifetimeEndOp>(op))
      hasLifetimeEnd = true;
    else if (!cir::isa<cir::YieldOp>(op))
      return false;
  }
  return hasLifetimeEnd;
}

cir::Operation cir::getEnclosingEHScope(cir::Operation op) {
  for (cir::Region region = op.getParentRegion(); region;
       region = region.getParentRegion()) {
    cir::Operation parent = region.getParentOp();
    if (!parent || cir::isa<cir::FuncOp>(parent))
      break;
    if (auto tryOp = cir::dyn_cast<cir::TryOp>(parent)) {
      cir::ArrayAttr handlers = tryOp.getHandlerTypesAttr();
      if (region == tryOp.getTryRegion() && handlers &&
          llvm::any_of(handlers, [](cir::Attribute handler) {
            return !cir::isa<cir::UnwindAttr>(handler);
          }))
        return tryOp;
    } else if (cir::isa<cir::CleanupScopeOp>(parent)) {
      cir::Operation child = region.findAncestorOpInRegion(op);
      cir::Operation prev = child.getPrevNode();
      for (cir::Block block = child.getBlock(); block;) {
        for (; prev; prev = prev.getPrevNode())
          if (auto cleanup = cir::dyn_cast<cir::CleanupOp>(prev);
              cleanup && cleanup.getCleanupKindAttr().isEH() &&
              !isLifetimeMarkerOnly(cleanup.getCleanupRegion()))
            return cleanup;
        block = block.getPrevNode();
        if (block && !block.empty())
          prev = block.back();
      }
    } else if (auto loopOp = cir::dyn_cast<cir::LoopOpInterface>(parent)) {
      cir::Region cleanup = loopOp.maybeGetCleanup();
      if (cleanup && region != cleanup && loopOp.maybeGetCleanupKind().isEH() &&
          !isLifetimeMarkerOnly(cleanup))
        return loopOp;
    }
  }
  return nullptr;
}

bool cir::isTerminateScope(cir::TryOp tryOp) {
  cir::ArrayAttr handlers = tryOp.getHandlerTypesAttr();
  if (!handlers || handlers.size() != 1 ||
      !cir::isa<cir::CatchAllAttr>(handlers[0]))
    return false;
  cir::Region handler = tryOp.getHandlerRegions().front();
  return !handler.empty() && !handler.front().empty() &&
         cir::isa<cir::EhTerminateOp>(handler.front().front());
}

void cir::copyFields(cir::Operation from, cir::Operation to,
                     llvm::ArrayRef<llvm::StringRef> excluded) {
  for (auto [i, field] : llvm::enumerate(from.getInfo().fields)) {
    if (field.kind == cir::FieldInfo::Segments ||
        llvm::is_contained(excluded, field.name))
      continue;
    for (auto [j, other] : llvm::enumerate(to.getInfo().fields))
      if (other.name == field.name)
        to.setFieldValue(j, from.getFieldValue(i));
  }
}
