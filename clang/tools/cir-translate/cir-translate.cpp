//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//
// Translates a CIR module to LLVM IR.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticIDs.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/CIR/CIRDataLayoutSpec.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/LowerToLLVM.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"
#include "llvm/TargetParser/Host.h"

using namespace cir;

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional,
                                                llvm::cl::init("-"),
                                                llvm::cl::desc("<input file>"));
static llvm::cl::opt<std::string> outputFilename("o", llvm::cl::init("-"),
                                                 llvm::cl::desc("Output file"));
// The only translation. The option remains to leave room for others.
static llvm::cl::opt<bool> splitInputFile(
    "split-input-file",
    llvm::cl::desc("Process each chunk between '// -----' lines on its own"));
static llvm::cl::opt<bool> verifyDiagnostics(
    "verify-diagnostics",
    llvm::cl::desc("Check diagnostics against expected-* comments"));
static llvm::cl::opt<bool> cirToLLVMIR("cir-to-llvmir", llvm::cl::Required,
                                       llvm::cl::desc("Translate to LLVM IR"));
static llvm::cl::opt<bool> disableCCLowering(
    "disable-cc-lowering",
    llvm::cl::desc("Disable calling convention lowering pass"));

// The goal of this option is to ensure that the triple and data layout specs
// are always available in the ClangIR module. With this requirement met, the
// behavior of this option is designed to be as intuitive as possible, as shown
// in the table below:
//
// +--------+--------+-------------+-----------------+-----------------------+
// | Option | Triple | Data Layout | Behavior Triple | Behavior Data Layout  |
// +========+========+=============+=================+=======================+
// | T      | T      | T           | Overwrite       | Derive from triple    |
// | T      | T      | F           | Overwrite       | Derive from triple    |
// | T      | F      | T           | Overwrite       | Derive from triple    |
// | T      | F      | F           | Overwrite       | Derive from triple    |
// | F      | T      | T           |                 |                       |
// | F      | T      | F           |                 | Derive from triple    |
// | F      | F      | T           | Set default     | Derive from triple    |
// | F      | F      | F           | Set default     | Derive from triple    |
// +--------+--------+-------------+-----------------+-----------------------+
static llvm::cl::opt<std::string>
    targetTripleOption("target",
                       llvm::cl::desc("Specify a default target triple when "
                                      "it's not available in the module"),
                       llvm::cl::init(""));

static std::string prepareCIRModuleTriple(Module mod) {
  std::string triple = targetTripleOption;

  // Treat "" as the default target machine.
  if (triple.empty()) {
    triple = llvm::sys::getDefaultTargetTriple();

    mod.emitWarning() << "no target triple provided, assuming " << triple;
  }

  mod->setAttr(AttrName::Triple, StringAttr::get(mod.getContext(), triple));
  return triple;
}

static LogicalResult prepareCIRModuleDataLayout(Module mod,
                                                llvm::StringRef rawTriple) {
  // Data layout is fully determined by the target triple. Here we only pass the
  // triple to get the data layout.
  llvm::IntrusiveRefCntPtr<clang::DiagnosticIDs> diagID(
      new clang::DiagnosticIDs);
  clang::DiagnosticOptions diagOpts;
  llvm::IntrusiveRefCntPtr<clang::DiagnosticsEngine> diagnostics =
      new clang::DiagnosticsEngine(diagID, diagOpts,
                                   new clang::IgnoringDiagConsumer());
  // TODO: Need to set various target options later to populate
  // 'TargetInfo' properly.
  clang::TargetOptions targetOptions;
  targetOptions.Triple = rawTriple;
  llvm::IntrusiveRefCntPtr<clang::TargetInfo> targetInfo =
      clang::TargetInfo::CreateTargetInfo(*diagnostics, targetOptions);
  if (!targetInfo) {
    mod.emitError() << "error: invalid target triple '" << rawTriple << "'\n";
    return failure();
  }
  std::string layoutString = targetInfo->getDataLayoutString();

  setDataLayout(mod, llvm::DataLayout(layoutString),
                targetInfo->getBitIntMaxAlign(),
                targetInfo->getMaxVectorAlign(), cir::usesRelativeVTables(mod));

  return success();
}

// Prepare requirements like cir.triple and data layout.
static LogicalResult prepareCIRModuleForTranslation(Module mod) {
  auto modTriple = mod->getAttrOfType<StringAttr>(AttrName::Triple);
  auto modDataLayout = mod.getDataLayoutSpec();
  bool hasTargetOption = targetTripleOption.getNumOccurrences() > 0;

  // Skip the situation where nothing should be done.
  if (!hasTargetOption && modTriple && modDataLayout)
    return success();

  std::string triple;

  if (!hasTargetOption && modTriple) {
    // Do nothing if it's already set.
    triple = modTriple.getValue();
  } else {
    // Otherwise, overwrite or set default.
    triple = prepareCIRModuleTriple(mod);
  }

  // If the data layout is not set, derive it from the triple.
  return prepareCIRModuleDataLayout(mod, triple);
}

static LogicalResult translate(llvm::SourceMgr &sourceMgr, Context &context,
                               raw_ostream &os) {
  OwningOpRef<Module> module(Module(parseModule(sourceMgr, &context)));
  if (!module || failed(prepareCIRModuleForTranslation(*module)))
    return failure();
  llvm::LLVMContext llvmContext;
  std::unique_ptr<llvm::Module> llvmModule =
      direct::lowerDirectlyFromCIRToLLVMIR(*module, llvmContext);
  if (!llvmModule)
    return failure();
  llvmModule->renumberMetadataForAssembly();
  llvmModule->print(os, nullptr);
  return success();
}

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  registerPassPrintingOptions();
  llvm::cl::ParseCommandLineOptions(argc, argv, "CIR translation tool\n");

  auto input = llvm::MemoryBuffer::getFileOrSTDIN(inputFilename);
  if (std::error_code ec = input.getError()) {
    llvm::WithColor::error() << inputFilename << ": " << ec.message() << '\n';
    return 1;
  }
  std::error_code ec;
  llvm::ToolOutputFile output(outputFilename, ec, llvm::sys::fs::OF_Text);
  if (ec) {
    llvm::WithColor::error() << outputFilename << ": " << ec.message() << '\n';
    return 1;
  }
  if (failed(processInput(**input, splitInputFile, verifyDiagnostics,
                          output.os(),
                          [&](llvm::SourceMgr &sourceMgr, Context &context) {
                            return translate(sourceMgr, context, output.os());
                          })))
    return 1;
  output.keep();
  return 0;
}
