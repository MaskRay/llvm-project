//===---- NVPTX.cpp - NVPTX-specific CIR CodeGen --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides NVPTX-specific CIR CodeGen logic.
//
//===----------------------------------------------------------------------===//

#include "../ABIInfo.h"
#include "../CIRGenFunction.h"
#include "../CIRGenModule.h"
#include "../TargetInfo.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/NVVMAttributes.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {

// Handle the launch_bounds attribute, which maps onto the nvvm.maxntid,
// nvvm.minctasm and nvvm.maxclusterrank function attributes.
static void handleCUDALaunchBoundsAttr(const CUDALaunchBoundsAttr *attr,
                                       cir::FuncOp func, CIRGenModule &cgm,
                                       CIRGenBuilderTy &builder) {
  auto setNVVMAttr = [&](llvm::StringRef name, const llvm::APSInt &value) {
    func->setAttr(builder.getStringAttr("cir." + name),
                  builder.getStringAttr(llvm::utostr(value.getExtValue())));
  };

  llvm::APSInt maxThreads(32);
  maxThreads =
      attr->getMaxThreads()->EvaluateKnownConstInt(cgm.getASTContext());
  if (maxThreads > 0)
    setNVVMAttr(llvm::NVVMAttr::MaxNTID, maxThreads);

  // min and max blocks is an optional argument for CUDALaunchBoundsAttr. If it
  // was not specified in __launch_bounds__ or if the user specified a 0 value,
  // we don't have to add a PTX directive.
  if (attr->getMinBlocks()) {
    llvm::APSInt minBlocks(32);
    minBlocks =
        attr->getMinBlocks()->EvaluateKnownConstInt(cgm.getASTContext());
    if (minBlocks > 0)
      setNVVMAttr(llvm::NVVMAttr::MinCTASm, minBlocks);
  }

  if (attr->getMaxBlocks()) {
    llvm::APSInt maxBlocks(32);
    maxBlocks =
        attr->getMaxBlocks()->EvaluateKnownConstInt(cgm.getASTContext());
    if (maxBlocks > 0)
      setNVVMAttr(llvm::NVVMAttr::MaxClusterRank, maxBlocks);
  }
}

class NVPTXABIInfo : public ABIInfo {
public:
  NVPTXABIInfo(CIRGenTypes &cgt) : ABIInfo(cgt) {}
};

static bool isGlobalSurfaceAddress(const cir::Tables &t, cir::Value ptr) {
  if (ptr.getDefiningOp<cir::GetGlobalOp>(t))
    return true;

  if (auto castOp = ptr.getDefiningOp<cir::CastOp>(t)) {
    if (castOp.getKind() == cir::CastKind::address_space)
      return isGlobalSurfaceAddress(t, castOp.getSrc());
  }

  if (auto ternaryOp = ptr.getDefiningOp<cir::TernaryOp>(t)) {
    for (cir::Region region :
         {ternaryOp.getTrueRegion(), ternaryOp.getFalseRegion()}) {
      for (cir::Block block : region) {
        if (auto yieldOp = cir::dyn_cast<cir::YieldOp>(block.getTerminator())) {
          for (cir::Value value : yieldOp.getArgs()) {
            if (isGlobalSurfaceAddress(t, value))
              return true;
          }
        }
      }
    }
  }

  return false;
}

class NVPTXTargetCIRGenInfo : public TargetCIRGenInfo {
public:
  NVPTXTargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<NVPTXABIInfo>(cgt)) {}

  void setTargetAttributes(const clang::Decl *decl, cir::Operation global,
                           CIRGenModule &cgm) const override {
    auto globalValue = cir::dyn_cast<cir::CIRGlobalValueInterface>(global);
    if (globalValue && globalValue.isDeclaration())
      return;

    const auto *vd = dyn_cast_or_null<VarDecl>(decl);
    if (vd) {
      if (cgm.getLangOpts().CUDA) {
        if (vd->getType()->isCUDADeviceBuiltinSurfaceType() ||
            vd->getType()->isCUDADeviceBuiltinTextureType())
          assert(!cir::MissingFeatures::emitNVVMMetadata());
        return;
      }
    }

    const auto *fd = dyn_cast_or_null<FunctionDecl>(decl);
    if (!fd)
      return;

    auto func = cir::cast<cir::FuncOp>(global);

    // Perform special handling in OpenCL/CUDA mode.
    if (cgm.getLangOpts().OpenCL || cgm.getLangOpts().CUDA) {
      // Use function attributes to check for kernel functions. By default, all
      // functions are device functions.
      if (fd->hasAttr<DeviceKernelAttr>() || fd->hasAttr<CUDAGlobalAttr>()) {
        // OpenCL/CUDA kernel functions get kernel metadata. Kernel functions
        // are also not subject to inlining.
        func.setInlineKind(cir::InlineKind::NoInline);
        if (fd->hasAttr<CUDAGlobalAttr>()) {
          func.setCallingConv(getDeviceKernelCallingConv());
          assert(!cir::MissingFeatures::opFuncParameterAttributes());
        }
        if (const auto *attr = fd->getAttr<CUDALaunchBoundsAttr>())
          handleCUDALaunchBoundsAttr(attr, func, cgm, cgm.getBuilder());
      }
    }
  }

  cir::CallingConv getDeviceKernelCallingConv() const override {
    return cir::CallingConv::PTXKernel;
  }

  cir::Type getCUDADeviceBuiltinSurfaceDeviceType() const override {
    return cir::CUDADeviceSurfaceType::get(&getABIInfo().cgt.getCIRContext());
  }

  bool
  emitCUDADeviceBuiltinSurfaceDeviceCopy(CIRGenFunction &cgf,
                                         const LValue &dest,
                                         const LValue &src) const override {
    Address destPtr = dest.getAddress();
    Address srcPtr = src.getAddress();

    if (!cir::isa<cir::CUDADeviceSurfaceType>(srcPtr.getElementType()))
      return false;

    cir::Location loc = srcPtr.getPointer().getLoc(cgf.getBuilder());

    // Global surfaces require target-specific handle extraction.
    if (isGlobalSurfaceAddress(cgf.getBuilder(), srcPtr.getPointer())) {
      cgf.cgm.errorNYI(loc, "CUDA device global surface copy");
      return true;
    }

    CIRGenBuilderTy &builder = cgf.cgm.getBuilder();
    cir::Value handle = builder.createLoad(loc, srcPtr, src.isVolatile());
    builder.createStore(loc, handle, destPtr, dest.isVolatile());
    return true;
  }

  cir::Type getCUDADeviceBuiltinTextureDeviceType() const override {
    return cir::CUDADeviceTextureType::get(&getABIInfo().cgt.getCIRContext());
  }

  // A null pointer in the local address space is materialized via an address
  // space cast from null in the generic address space, so that it converts
  // back to a generic null pointer.
  cir::Value getNullPointer(CIRGenModule &cgm, cir::PointerType ptrTy,
                            QualType qt, cir::Location loc) const override {
    CIRGenBuilderTy &builder = cgm.getBuilder();
    // The local address space is either a language address space or an
    // explicit target address space at this point.
    cir::ptr::MemorySpaceAttrInterface addrSpace = ptrTy.getAddrSpace();
    auto targetAS =
        cir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(addrSpace);
    bool isLocal =
        cir::isMatchingAddressSpace(addrSpace, LangAS::opencl_local) ||
        (targetAS &&
         targetAS.getValue() ==
             cgm.getASTContext().getTargetAddressSpace(LangAS::opencl_local));
    if (!isLocal)
      return builder.getNullPtr(ptrTy, loc);

    cir::PointerType genericPtrTy =
        builder.getPointerTo(ptrTy.getPointee(), LangAS::opencl_generic);
    return builder.createAddrSpaceCast(
        loc, builder.getNullPtr(genericPtrTy, loc), ptrTy);
  }
};

} // namespace

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createNVPTXTargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<NVPTXTargetCIRGenInfo>(cgt);
}
