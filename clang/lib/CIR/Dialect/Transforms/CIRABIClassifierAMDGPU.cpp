//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the AMDGPU classifier, which classifies with the LLVM
// ABI Lowering Library's AMDGPU target.
//
//===----------------------------------------------------------------------===//

#include "CIRABIClassifier.h"
#include "TargetLowering/LowerModule.h"

#include "llvm/TargetParser/Triple.h"

using namespace cir;

namespace {

class AMDGPUABIClassifier final : public CIRABIClassifierCommon {
public:
  AMDGPUABIClassifier(const DataLayout &dl, Module modOp)
      : CIRABIClassifierCommon(dl, modOp) {}

  // Each variadic argument is read in place from its own 4-byte slot.
  FailureOr<ArgClassification> classifyVAArg(VAArgOp) override {
    return ArgClassification::getDirect(/*coerced=*/nullptr, /*offset=*/0,
                                        llvm::Align(4));
  }

protected:
  // AMDGPU has no per-function feature that changes its ABI rules.
  const llvm::abi::TargetInfo &getTargetInfo(FuncOp) override;

private:
  std::unique_ptr<llvm::abi::TargetInfo> target;
};

const llvm::abi::TargetInfo &AMDGPUABIClassifier::getTargetInfo(FuncOp) {
  if (!target) {
    std::unique_ptr<LowerModule> lowerModule = createLowerModule(modOp);
    const clang::LangOptions &langOpts = lowerModule->getLangOpts();
    llvm::abi::AMDGPUABIOptions opts;
    bool isSPIRV = false;
    if (lowerModule->hasTarget()) {
      const clang::TargetInfo &ti = lowerModule->getTarget();
      isSPIRV = ti.getTriple().isSPIRV();
      opts.PrivateAddrSpace =
          ti.getTargetAddressSpace(clang::LangAS::opencl_private);
      opts.ConstantAddrSpace =
          ti.getTargetAddressSpace(clang::LangAS::opencl_constant);
      opts.GenericAddrSpace = ti.getTargetAddressSpace(clang::LangAS::Default);
    }
    // A generic pointer kernel argument is passed as a global one in HIP, and
    // in any device compile for SPIR-V.
    opts.CoerceGenericPtrArgToGlobal =
        isSPIRV ? langOpts.isTargetDevice() : langOpts.HIP;
    target = llvm::abi::createAMDGPUTargetInfo(typeBuilder, opts);
  }
  return *target;
}

} // namespace

std::unique_ptr<CIRABIClassifier>
cir::createAMDGPUABIClassifier(const DataLayout &dl, Module modOp) {
  return std::make_unique<AMDGPUABIClassifier>(dl, modOp);
}
