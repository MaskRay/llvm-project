//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the SPIR-V classifier, which classifies with the LLVM
// ABI Lowering Library's SPIR-V target.
//
//===----------------------------------------------------------------------===//

#include "CIRABIClassifier.h"
#include "TargetLowering/LowerModule.h"

using namespace cir;

namespace {

class SPIRVABIClassifier final : public CIRABIClassifierCommon {
public:
  SPIRVABIClassifier(const DataLayout &dl, Module modOp)
      : CIRABIClassifierCommon(dl, modOp) {}

  FailureOr<ArgClassification> classifyVAArg(VAArgOp vaArg) override {
    return vaArg->emitOpError()
           << "not yet implemented in CallConvLowering for SPIR-V";
  }

protected:
  // SPIR-V has no per-function feature that changes its ABI rules.
  const llvm::abi::TargetInfo &getTargetInfo(FuncOp) override;

private:
  std::unique_ptr<llvm::abi::TargetInfo> target;
};

const llvm::abi::TargetInfo &SPIRVABIClassifier::getTargetInfo(FuncOp) {
  if (!target) {
    // Without cir.triple there is no target, so use 0 as default address space.
    std::unique_ptr<LowerModule> lowerModule = createLowerModule(modOp);
    assert(lowerModule && "LowerModule shouldn't be null");
    unsigned defaultAddrSpace =
        lowerModule->hasTarget()
            ? lowerModule->getTarget().getTargetAddressSpace(
                  clang::LangAS::Default)
            : 0;

    target = llvm::abi::createSPIRVTargetInfo(
        typeBuilder, defaultAddrSpace,
        /*KernelPassAggregatesIndirect=*/
        lowerModule->getLangOpts().isTargetDevice());
  }
  return *target;
}

} // namespace

std::unique_ptr<CIRABIClassifier>
cir::createSPIRVABIClassifier(const DataLayout &dl, Module modOp) {
  return std::make_unique<SPIRVABIClassifier>(dl, modOp);
}
