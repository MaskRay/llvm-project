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

#include "llvm/ADT/DepthFirstIterator.h"

void cir::hoistAlloca(cir::AllocaOp alloca, cir::Block &destBlock,
                      cir::Operation *&insertPoint) {
  assert(!alloca.getDynAllocSize() && "cannot hoist a dynamic alloca");

  // Preserving the `const` attribute on hoisted allocas can cause LLVM to
  // incorrectly introduce invariant group metadata in some circumstances.
  // The incubator performs some analysis to determine whether the attribute
  // can be preserved, but it only runs this analysis when optimizations are
  // enabled. Until we start tracking the optimization level, we can just
  // always remove the `const` attribute.
  assert(!cir::MissingFeatures::optInfoAttr());
  if (alloca.getConstant())
    alloca.setConstant(false);

  // Hoisted allocas go after the allocas already at the start of the
  // destination block, so the return value and parameter allocas stay first.
  if (!insertPoint)
    insertPoint = &*llvm::find_if(destBlock, [](cir::Operation &blockOp) {
      return !cir::isa<cir::AllocaOp>(blockOp);
    });
  alloca->moveBefore(insertPoint);
}

bool cir::isLifetimeMarkerOnly(cir::Region &region) {
  if (!llvm::hasSingleElement(region))
    return false;

  bool hasLifetimeEnd = false;
  for (cir::Operation &op : region.front()) {
    if (cir::isa<cir::LifetimeEndOp>(op))
      hasLifetimeEnd = true;
    else if (!cir::isa<cir::YieldOp>(op))
      return false;
  }
  return hasLifetimeEnd;
}

cir::Operation *cir::getEnclosingEHScope(cir::Operation *op) {
  for (cir::Region *region = op->getParentRegion(); region;
       region = region->getParentRegion()) {
    cir::Operation *parent = region->getParentOp();
    if (!parent || cir::isa<cir::FuncOp>(parent))
      break;
    if (auto tryOp = cir::dyn_cast<cir::TryOp>(parent)) {
      cir::ArrayAttr handlers = tryOp.getHandlerTypesAttr();
      if (region == &tryOp.getTryRegion() && handlers &&
          llvm::any_of(handlers, [](cir::Attribute handler) {
            return !cir::isa<cir::UnwindAttr>(handler);
          }))
        return tryOp;
    } else if (auto cleanupOp = cir::dyn_cast<cir::CleanupScopeOp>(parent)) {
      if (region == &cleanupOp.getBodyRegion() &&
          cleanupOp.getCleanupKindAttr().isEH() &&
          !isLifetimeMarkerOnly(cleanupOp.getCleanupRegion()))
        return cleanupOp;
    } else if (auto loopOp = cir::dyn_cast<cir::LoopOpInterface>(parent)) {
      cir::Region *cleanup = loopOp.maybeGetCleanup();
      if (cleanup && region != cleanup && loopOp.maybeGetCleanupKind().isEH() &&
          !isLifetimeMarkerOnly(*cleanup))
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
  cir::Region &handler = tryOp.getHandlerRegions().front();
  return !handler.empty() && !handler.front().empty() &&
         cir::isa<cir::EhTerminateOp>(handler.front().front());
}

void cir::copyFields(cir::Operation *from, cir::Operation *to,
                     llvm::ArrayRef<llvm::StringRef> excluded) {
  for (auto [i, field] : llvm::enumerate(from->getInfo().fields)) {
    if (field.kind == cir::FieldInfo::Segments ||
        llvm::is_contained(excluded, field.name))
      continue;
    for (auto [j, other] : llvm::enumerate(to->getInfo().fields))
      if (other.name == field.name)
        to->getSlots()[j] = from->getSlots()[i];
  }
}

cir::Block *cir::replaceCallWithTryCall(cir::CallOp callOp,
                                        cir::Block *unwindDest,
                                        cir::Location loc,
                                        cir::Rewriter &rewriter) {
  cir::Block *callBlock = callOp->getBlock();

  assert(!callOp.getNothrow() && "call is not expected to throw");

  // Split the block after the call - remaining ops become the normal
  // destination.
  cir::Block *normalDest =
      rewriter.splitBlock(callBlock, std::next(callOp->getIterator()));

  // Build the try_call to replace the original call.
  rewriter.setInsertionPoint(callOp);
  cir::TryCallOp tryCallOp;
  if (callOp.isIndirect()) {
    cir::Value indTarget = callOp.getIndirectCall();
    auto ptrTy = cir::cast<cir::PointerType>(indTarget.getType());
    auto resTy = cir::cast<cir::FuncType>(ptrTy.getPointee());
    tryCallOp =
        cir::TryCallOp::create(rewriter, loc, indTarget, resTy, normalDest,
                               unwindDest, callOp.getArgOperands());
  } else {
    cir::Type resType = callOp->getNumResults() > 0
                            ? callOp->getResult(0).getType()
                            : cir::Type();
    tryCallOp =
        cir::TryCallOp::create(rewriter, loc, callOp.getCalleeAttr(), resType,
                               normalDest, unwindDest, callOp.getArgOperands());
  }

  // Keep the other fields. A throwing call cannot be nothrow. nounwind
  // describes the callee, so it survives even though this site gains an unwind
  // edge.
  copyFields(callOp, tryCallOp,
             {cir::AttrName::Callee, cir::AttrName::NoThrow});
  tryCallOp->setAttrs(callOp->getAttrs());

  // Replace uses of the call result with the try_call result. Use the
  // rewriter API so any listener (e.g. the pattern rewriter in
  // FlattenCFG) is notified of the in-place modifications to each user.
  if (callOp->getNumResults() > 0)
    rewriter.replaceAllUsesWith(callOp->getResult(0), tryCallOp.getResult());

  rewriter.eraseOp(callOp);
  return normalDest;
}

cir::Block *cir::replaceThrowWithTryThrow(cir::ThrowOp throwOp,
                                          cir::Block *unwindDest,
                                          cir::Location loc,
                                          cir::Rewriter &rewriter) {
  // The throw never returns, so the try_throw's normal destination is
  // literally unreachable. Place it after the throw block in the same region.
  cir::Block *throwBlock = throwOp->getBlock();
  cir::Block *normalDest;
  {
    cir::OpBuilder::InsertionGuard guard(rewriter);
    normalDest = rewriter.createBlock(throwBlock->getParent(),
                                      std::next(throwBlock->getIterator()));
    cir::UnreachableOp::create(rewriter, loc);
  }

  // Build the try_throw to replace the original throw.
  rewriter.setInsertionPoint(throwOp);
  auto tryThrowOp = cir::TryThrowOp::create(
      rewriter, loc, throwOp.getExceptionPtr(), throwOp.getTypeInfoAttr(),
      throwOp.getDtorAttr(), normalDest, unwindDest);

  tryThrowOp->setAttrs(throwOp->getAttrs());

  // Erase the throw along with any operations that followed it in its
  // parent block (typically a cir.unreachable left over from CIR codegen).
  // They must be removed because try_throw is a terminator and a block
  // can have only one terminator.
  while (&throwBlock->back() != tryThrowOp)
    rewriter.eraseOp(&throwBlock->back());

  return normalDest;
}
