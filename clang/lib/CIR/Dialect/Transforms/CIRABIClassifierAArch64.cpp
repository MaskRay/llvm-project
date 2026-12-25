//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the AArch64 classifier, which classifies with the LLVM
// ABI Lowering Library's AArch64 target.
//
//===----------------------------------------------------------------------===//

#include "CIRABIClassifier.h"

#include "clang/Basic/LangOptions.h"
#include "clang/Basic/TargetCXXABI.h"
#include "llvm/TargetParser/Triple.h"

using namespace cir;

llvm::abi::AArch64ABIOptions cir::getAArch64ABIOptions(Module modOp) {
  llvm::Triple triple("aarch64-unknown-linux-gnu");
  if (auto tripleAttr = modOp->getAttrOfType<StringAttr>(AttrName::Triple))
    triple = llvm::Triple(tripleAttr.getValue());

  llvm::StringRef abi;
  if (auto abiAttr = modOp->getAttrOfType<StringAttr>(AttrName::TargetABI))
    abi = abiAttr.getValue();

  llvm::abi::AArch64ABIOptions opts;
  if (abi == "darwinpcs")
    opts.Kind = llvm::abi::AArch64ABIKind::DarwinPCS;
  else if (triple.isOSWindows())
    opts.Kind = llvm::abi::AArch64ABIKind::Win64;
  else if (abi == "aapcs-soft")
    opts.Kind = llvm::abi::AArch64ABIKind::AAPCSSoft;
  else
    opts.Kind = llvm::abi::AArch64ABIKind::AAPCS;

  auto lang =
      modOp->getAttrOfType<SourceLanguageAttr>(AttrName::SourceLanguage);
  opts.IsCXX = lang && (lang.isCXX() || lang.isOpenCLCXX());

  opts.IsILP32 = triple.getArch() == llvm::Triple::aarch64_32;
  opts.IsMachO = triple.isOSBinFormatMachO();
  opts.IsAndroidOrOHOS = triple.isAndroid() || triple.isOHOSFamily();
  opts.IsWindowsArm64EC = triple.isWindowsArm64EC();
  if (auto cxxABIAttr = modOp->getAttrOfType<StringAttr>(AttrName::CXXABI))
    opts.IsMicrosoftCXXABI =
        clang::TargetCXXABI::getKind(cxxABIAttr.getValue()) ==
        clang::TargetCXXABI::Microsoft;
  else
    opts.IsMicrosoftCXXABI = triple.isWindowsMSVCEnvironment();
  opts.IsBigEndian = !triple.isLittleEndian();

  auto compat = clang::LangOptions::ClangABI::Latest;
  if (auto loweringOpts =
          modOp->getAttrOfType<LoweringOptionsAttr>(AttrName::LoweringOptions))
    compat = static_cast<clang::LangOptions::ClangABI>(
        loweringOpts.getClangAbiCompat());
  opts.CompatInfo.IsMatrixHA = compat > clang::LangOptions::ClangABI::Ver23;
  return opts;
}

namespace {

class AArch64ABIClassifier final : public CIRABIClassifierCommon {
public:
  AArch64ABIClassifier(const DataLayout &dl, Module modOp,
                       const llvm::abi::AArch64ABIOptions &opts)
      : CIRABIClassifierCommon(dl, modOp), abiKind(opts.Kind),
        targetInfo(llvm::abi::createAArch64TargetInfo(typeBuilder, opts)) {}

  // Classify the type fetched by \p vaArg as an unnamed argument with a full
  // register budget.
  FailureOr<ArgClassification> classifyVAArg(VAArgOp vaArg) override {
    switch (abiKind) {
    case llvm::abi::AArch64ABIKind::DarwinPCS:
      return vaArg->emitOpError()
             << "not yet implemented in CallConvLowering for Darwin AArch64";
    case llvm::abi::AArch64ABIKind::Win64:
      return vaArg->emitOpError()
             << "not yet implemented in CallConvLowering for Windows AArch64";
    case llvm::abi::AArch64ABIKind::AAPCS:
    case llvm::abi::AArch64ABIKind::AAPCSSoft:
      break;
    }
    auto vecTy = dyn_cast<VectorType>(vaArg.getType());
    if ((vecTy && vecTy.isScalable()) ||
        isa<SveCountType, SveTupleType>(vaArg.getType())) {
      return vaArg->emitOpError()
             << "passing SVE types to variadic functions is not supported";
    }
    return classifyVarArgType(vaArg.getType(), *targetInfo,
                              [&]() { return vaArg->emitOpError(); });
  }

protected:
  // AArch64 has no per-function features that change the classification,
  // so every function shares the module's classifier.
  const llvm::abi::TargetInfo &getTargetInfo(FuncOp) override {
    return *targetInfo;
  }

  bool targetSupportsScalableVectors() const override { return true; }

private:
  llvm::abi::AArch64ABIKind abiKind;
  std::unique_ptr<llvm::abi::TargetInfo> targetInfo;
};

} // namespace

std::unique_ptr<CIRABIClassifier>
cir::createAArch64ABIClassifier(const DataLayout &dl, Module modOp,
                                const llvm::abi::AArch64ABIOptions &opts) {
  return std::make_unique<AArch64ABIClassifier>(dl, modOp, opts);
}
