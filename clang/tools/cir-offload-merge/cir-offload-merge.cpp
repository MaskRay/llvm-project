//===-- cir-offload-merge/cir-offload-merge.cpp ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// This tool combines a host CIR module and its device CIR modules into a
// single module marked as an offload container (carrying the
// `cir.offload.container` unit attribute), and splits such a module back into
// its nested modules.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Option/OptionsStruct.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"

#include <optional>
#include <string>

#define OPTIONS_STRUCT_DECL
#define OPTIONS_STRUCT_DEFS
#include "Opts.inc"

// The host/device role and language of a module come from the LangOptions
// that CIRGen records in cir.lowering_options.
static cir::FailureOr<cir::LoweringOptionsAttr>
getLoweringOptions(cir::Module moduleOp) {
  auto loweringOpts = moduleOp->getAttrOfType<cir::LoweringOptionsAttr>(
      cir::AttrName::LoweringOptions);
  if (!loweringOpts) {
    cir::emitError(moduleOp.getLoc())
        << "expected '" << cir::AttrName::LoweringOptions << "' attribute";
    return cir::failure();
  }
  if (loweringOpts.getSyclIsDevice()) {
    cir::emitError(moduleOp.getLoc(),
                   "SYCL compilations are not supported yet");
    return cir::failure();
  }
  if (!loweringOpts.getCuda()) {
    cir::emitError(moduleOp.getLoc(), "expected a CUDA or HIP compilation");
    return cir::failure();
  }
  return loweringOpts;
}

static void setOffloadAttrs(cir::Module moduleOp, llvm::StringRef name,
                            cir::OffloadKind offloadKind) {
  // LoweringPrepare names global initializers after the module, so keep the
  // name CIRGen gave it for split to restore.
  if (std::optional<llvm::StringRef> sourceName = moduleOp.getSymName())
    moduleOp->setAttr(cir::AttrName::OffloadSourceName,
                      cir::StringAttr::get(moduleOp.getContext(), *sourceName));
  moduleOp.setSymName(name);
  moduleOp->setAttr(
      cir::AttrName::OffloadKind,
      cir::OffloadKindAttr::get(moduleOp.getContext(), offloadKind));
}

static cir::Module parseFile(llvm::StringRef fileName, cir::Context &context) {
  auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(fileName);
  if (std::error_code ec = buffer.getError()) {
    cir::emitError(cir::UnknownLoc::get(&context))
        << "cannot open input file '" << fileName << "': " << ec.message();
    return {};
  }
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*buffer), llvm::SMLoc());
  cir::SourceMgrDiagnosticHandler handler(sourceMgr, &context);
  return cir::Module(cir::parseModule(sourceMgr, &context));
}

static cir::OwningOpRef<cir::Module>
combineInputs(cir::Context &context,
              llvm::ArrayRef<llvm::StringRef> InputFileNames) {
  cir::Location unknownLoc = cir::UnknownLoc::get(&context);
  cir::OwningOpRef<cir::Module> hostModule;
  llvm::SmallVector<cir::OwningOpRef<cir::Module>> deviceModules;
  std::optional<bool> isHIP;

  for (llvm::StringRef fileName : InputFileNames) {
    cir::OwningOpRef<cir::Module> moduleOp = parseFile(fileName, context);
    if (!moduleOp) {
      cir::emitError(unknownLoc)
          << "failed to parse input file '" << fileName << "'";
      return {};
    }

    cir::FailureOr<cir::LoweringOptionsAttr> loweringOpts =
        getLoweringOptions(*moduleOp);
    if (cir::failed(loweringOpts))
      return {};

    // A CUDA host cannot be combined with HIP devices, or the other way round.
    if (!isHIP)
      isHIP = loweringOpts->getHip();
    if (loweringOpts->getHip() != *isHIP) {
      cir::emitError(moduleOp->getLoc(),
                     "expected all inputs to be CUDA or all to be HIP");
      return {};
    }

    if (!loweringOpts->getCudaIsDevice()) {
      if (hostModule) {
        cir::emitError(moduleOp->getLoc(), "expected exactly one host module");
        return {};
      }
      setOffloadAttrs(*moduleOp, "host", cir::OffloadKind::Host);
      hostModule = std::move(moduleOp);
      continue;
    }

    std::string deviceName =
        ("device_" + llvm::Twine(deviceModules.size())).str();
    setOffloadAttrs(*moduleOp, deviceName, cir::OffloadKind::Device);
    deviceModules.push_back(std::move(moduleOp));
  }

  if (!hostModule) {
    cir::emitError(unknownLoc, "expected exactly one host module");
    return {};
  }
  if (deviceModules.empty()) {
    cir::emitError(unknownLoc, "expected at least one device module");
    return {};
  }

  // The container verifier expects the host module first, followed by the
  // device modules.
  cir::Module container = cir::Module::create(unknownLoc);
  container->setAttr(cir::AttrName::OffloadContainer,
                     cir::UnitAttr::get(&context));
  container.getBody()->push_back(hostModule.release());
  for (cir::OwningOpRef<cir::Module> &deviceModule : deviceModules)
    container.getBody()->push_back(deviceModule.release());
  return container;
}

static int writeModuleToOutput(cir::Module moduleOp,
                               llvm::StringRef outputFileName) {
  // Type aliases are only printed for an operation without a parent.
  assert(!moduleOp->getParentOp() && "expected a top-level module");
  std::error_code ec;
  llvm::ToolOutputFile outputFile(outputFileName, ec, llvm::sys::fs::OF_Text);
  if (ec) {
    cir::emitError(moduleOp.getLoc())
        << "cannot open output file '" << outputFileName
        << "': " << ec.message();
    return 1;
  }

  moduleOp->print(outputFile.os());
  outputFile.os() << '\n';
  outputFile.keep();
  return 0;
}

// Undoes setOffloadAttrs.
static void restoreModule(cir::Module moduleOp) {
  moduleOp->removeAttr(cir::AttrName::OffloadKind);
  auto sourceName = moduleOp->getAttrOfType<cir::StringAttr>(
      cir::AttrName::OffloadSourceName);
  if (!sourceName) {
    moduleOp.setSymNameAttr({});
    return;
  }
  moduleOp.setSymNameAttr(sourceName);
  moduleOp->removeAttr(cir::AttrName::OffloadSourceName);
}

// Follows the driver's naming of offload files: <stem>-<kind>-<triple>. The
// stem comes from the source file the module was compiled from.
static std::string getOutputBaseName(cir::Module moduleOp, bool isHost,
                                     llvm::StringRef inputFileName,
                                     llvm::StringRef outputPrefix) {
  llvm::SmallString<128> baseName(outputPrefix);
  if (baseName.empty()) {
    auto sourceName = moduleOp->getAttrOfType<cir::StringAttr>(
        cir::AttrName::OffloadSourceName);
    baseName = llvm::sys::path::parent_path(inputFileName);
    llvm::sys::path::append(
        baseName, llvm::sys::path::stem(sourceName ? sourceName.getValue()
                                                   : inputFileName));
  }

  auto loweringOpts = moduleOp->getAttrOfType<cir::LoweringOptionsAttr>(
      cir::AttrName::LoweringOptions);
  if (isHost)
    baseName += "-host";
  else if (!loweringOpts)
    baseName += "-device";
  else
    baseName += loweringOpts.getHip() ? "-hip" : "-cuda";

  if (auto triple =
          moduleOp->getAttrOfType<cir::StringAttr>(cir::AttrName::Triple)) {
    baseName += "-";
    baseName += triple.getValue();
  }
  return baseName.str().str();
}

// Writes each nested module of the container to its own file. Modules that
// would get the same name, e.g. devices that only differ in their arch, get
// their index among those modules appended.
static int splitInput(llvm::StringRef inputFileName,
                      llvm::StringRef outputPrefix, cir::Context &context) {
  cir::OwningOpRef<cir::Module> container = parseFile(inputFileName, context);
  if (!container) {
    cir::emitError(cir::UnknownLoc::get(&context))
        << "failed to parse input file '" << inputFileName << "'";
    return 1;
  }
  if (!(*container)->hasAttr(cir::AttrName::OffloadContainer)) {
    cir::emitError(container->getLoc(),
                   "expected input to be an offload container");
    return 1;
  }

  // The container verifier guarantees the host module comes first.
  llvm::SmallVector<std::pair<cir::Module, std::string>> outputs;
  llvm::StringMap<unsigned> numUses;
  for (cir::Module nestedModule : container->getOps<cir::Module>()) {
    std::string baseName = getOutputBaseName(nestedModule, outputs.empty(),
                                             inputFileName, outputPrefix);
    ++numUses[baseName];
    outputs.emplace_back(nestedModule, std::move(baseName));
  }

  llvm::StringMap<unsigned> nextIndex;
  for (auto &[nestedModule, baseName] : outputs) {
    std::string outputFileName = baseName;
    if (numUses[baseName] > 1)
      outputFileName += "-" + std::to_string(nextIndex[baseName]++);
    outputFileName += ".cir";

    nestedModule->remove();
    cir::OwningOpRef<cir::Module> detachedModule(nestedModule);
    restoreModule(*detachedModule);
    if (int errorCode = writeModuleToOutput(*detachedModule, outputFileName))
      return errorCode;
  }
  return 0;
}

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  llvm::BumpPtrAllocator Alloc;
  CIROffloadMergeOptions Opts;
  llvm::SmallVector<llvm::StringRef> InputFileNames;
  if (llvm::Error E =
          llvm::opt::parseToolArgs(Opts, argc, argv, Alloc, InputFileNames)) {
    llvm::WithColor::error(llvm::errs(), "cir-offload-merge")
        << llvm::toString(std::move(E)) << '\n';
    return 1;
  }
  if (Opts.help) {
    CIROffloadMergeOptions::optTable().printHelp(
        llvm::outs(), "cir-offload-merge [options] <input files>",
        "CIR host-device offload merge");
    return 0;
  }

  cir::Context context;
  cir::Location unknownLoc = cir::UnknownLoc::get(&context);

  if (Opts.combine == Opts.split) {
    cir::emitError(unknownLoc, "expected exactly one of -combine or -split");
    return 1;
  }
  if (InputFileNames.empty()) {
    cir::emitError(unknownLoc, "no input files");
    return 1;
  }

  if (Opts.split) {
    if (InputFileNames.size() != 1) {
      cir::emitError(unknownLoc, "split mode expects exactly one input");
      return 1;
    }
    return splitInput(InputFileNames.front(), Opts.o, context);
  }

  cir::OwningOpRef<cir::Module> container =
      combineInputs(context, InputFileNames);
  if (!container)
    return 1;
  if (cir::failed(cir::verify(*container))) {
    cir::emitError(container->getLoc(), "failed to verify combined module");
    return 1;
  }

  return writeModuleToOutput(*container, Opts.o.empty() ? "-" : Opts.o);
}
