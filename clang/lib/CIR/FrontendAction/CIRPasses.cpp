//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/CIRToCIRPasses.h"

#include "clang/Basic/LangOptions.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/TargetParser/Triple.h"

using namespace cir;

// Map a target triple to the ABI target that drives CallConvLowering.
// Returns None for targets whose calling convention is not yet implemented.
static CallConvTarget getCallConvTarget(const llvm::Triple &triple,
                                        LoweringOptionsAttr loweringLangOpts) {
  // Windows is not supported.  UEFI shares its convention.
  if (triple.getArch() == llvm::Triple::x86_64 && !triple.isOSWindowsOrUEFI())
    return CallConvTarget::X86_64;
  if (triple.isAMDGPU())
    return CallConvTarget::AMDGPU;
  if (triple.isAArch64() && !triple.isOSWindows() &&
      triple.getArch() != llvm::Triple::aarch64_32)
    return CallConvTarget::AArch64;
  bool isHLSL = loweringLangOpts && loweringLangOpts.getHlsl();
  bool isOpenMPDevice =
      loweringLangOpts && loweringLangOpts.getOpenmpIsTargetDevice();
  if (triple.isSPIRV()) {
    // AMDGCN-flavored SPIR-V follows the AMDGPU ABI.
    if (triple.getVendor() == llvm::Triple::AMD)
      return CallConvTarget::AMDGPU;
    // HLSL's integer promotion rules and resource types are not modeled yet.
    // FIXME: Lower OpenMP device code once it can be translated afterwards.
    if (!isHLSL && !isOpenMPDevice)
      return CallConvTarget::SPIRV;
  }
  return CallConvTarget::None;
}

// The AVX level the classifier uses to size a native vector, read from the
// target ABI name.
static llvm::abi::X86AVXABILevel getX86AVXABILevel(llvm::StringRef abi) {
  if (abi == "avx512")
    return llvm::abi::X86AVXABILevel::AVX512;
  if (abi == "avx")
    return llvm::abi::X86AVXABILevel::AVX;
  return llvm::abi::X86AVXABILevel::None;
}

// Whether `__attribute__((target(...)))` on a function may raise its AVX ABI
// level above the command line's.  A target that opts out, and any ABI older
// than the rule, stay at the module level.
static bool allowsX86TargetAttrAvx(const llvm::Triple &triple,
                                   clang::LangOptions::ClangABI compat) {
  return !triple.isPS() && compat > clang::LangOptions::ClangABI::Ver23;
}

// The x86_64 ABI-compatibility flags, derived from the target and the
// requested compatibility version.  Every flag defaults to true in the ABI
// library, which is not what any target computes: Clang11Compat is false for a
// modern Linux target, so leaving it at the default classifies a union larger
// than an eightbyte as though every member spanned its size.
static llvm::abi::X86ABICompatInfo
getX86ABICompatInfo(const llvm::Triple &triple,
                    clang::LangOptions::ClangABI compat) {
  llvm::abi::X86ABICompatInfo abiCompat;
  abiCompat.HonorsRevision98 = !triple.isOSDarwin();
  abiCompat.ClassifyIntegerMMXAsSSE =
      compat > clang::LangOptions::ClangABI::Ver3_8 && !triple.isOSDarwin() &&
      !triple.isPS() && !triple.isOSFreeBSD();
  abiCompat.PassInt128VectorsInMem =
      compat > clang::LangOptions::ClangABI::Ver9 &&
      (triple.isOSLinux() || triple.isOSNetBSD());
  abiCompat.ReturnCXXRecordGreaterThan128InMem =
      compat > clang::LangOptions::ClangABI::Ver20 && !triple.isPS();
  abiCompat.Clang11Compat =
      compat <= clang::LangOptions::ClangABI::Ver11 || triple.isPS();
  // Match the classic CodeGen default of -msmall-int-abi-compat.
  assert(!cir::MissingFeatures::smallIntABICompatOption());
  abiCompat.SmallIntABICompat = triple.isOSDarwin() || triple.isPS()
                                    ? llvm::abi::SmallIntABICompatKind::Clang23
                                    : llvm::abi::SmallIntABICompatKind::Both;
  return abiCompat;
}

LogicalResult cir::runCIRToCIRPasses(Module module, bool enableVerifier,
                                     bool enableCanonicalize,
                                     bool enableIdiomRecognizer,
                                     bool enableCIRSimplify, bool enableLibOpt,
                                     StringRef libOptOptions,
                                     bool enableCallConvLowering) {
  llvm::TimeTraceScope scope("CIR To CIR Passes");

  std::optional<llvm::Triple> triple = getTripleFromModule(module);
  if (!triple)
    return module.emitError()
           << "missing '" << AttrName::Triple << "' attribute";
  auto abi = module->getAttrOfType<StringAttr>(AttrName::TargetABI);
  if (!abi)
    return module.emitError()
           << "missing '" << AttrName::TargetABI << "' attribute";

  PassList passes;
  if (enableCanonicalize)
    passes.push_back(createCIRCanonicalizePass());
  if (enableCIRSimplify)
    passes.push_back(createCIRSimplifyPass());
  if (enableIdiomRecognizer)
    passes.push_back(createIdiomRecognizerPass());
  if (enableLibOpt)
    passes.push_back(createLibOptPass(libOptOptions));
  passes.push_back(createTargetLoweringPass());
  passes.push_back(createCXXABILoweringPass());
  // LoweringPrepare creates calls to runtime helpers such as __divsc3 and
  // functions for dynamic initializers, whose signatures CallConvLowering must
  // see.
  passes.push_back(createLoweringPreparePass());

  if (enableCallConvLowering) {
    // C++ ABI types have been lowered to plain records, which are what the
    // classifier can handle.
    auto options =
        module->getAttrOfType<LoweringOptionsAttr>(AttrName::LoweringOptions);
    CallConvTarget target = getCallConvTarget(*triple, options);
    if (target != CallConvTarget::None) {
      auto compat = clang::LangOptions::ClangABI::Latest;
      if (options)
        compat = static_cast<clang::LangOptions::ClangABI>(
            options.getClangAbiCompat());
      passes.push_back(
          createCallConvLoweringPass(target, getX86AVXABILevel(abi.getValue()),
                                     allowsX86TargetAttrAvx(*triple, compat),
                                     getX86ABICompatInfo(*triple, compat)));
    }
  }
  return runPasses(module, passes, enableVerifier);
}
