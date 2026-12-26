//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Passes.h"

#include "clang/CIR/IR/Hooks.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/TimeProfiler.h"

using namespace cir;

namespace {
struct PrintingOptions {
  llvm::cl::list<std::string> before{
      "mlir-print-ir-before", llvm::cl::CommaSeparated,
      llvm::cl::desc("Print the IR before these passes")};
  llvm::cl::list<std::string> after{
      "mlir-print-ir-after", llvm::cl::CommaSeparated,
      llvm::cl::desc("Print the IR after these passes")};
  llvm::cl::opt<bool> beforeAll{
      "mlir-print-ir-before-all",
      llvm::cl::desc("Print the IR before each pass")};
  llvm::cl::opt<bool> afterAll{"mlir-print-ir-after-all",
                               llvm::cl::desc("Print the IR after each pass")};
  // Accepted for compatibility: passes run on one thread.
  llvm::cl::opt<bool> disableThreading{
      "mlir-disable-threading", llvm::cl::desc("Do not run on many threads")};
};
} // namespace

static PrintingOptions *printingOptions;

void cir::registerPassPrintingOptions() {
  static PrintingOptions options;
  printingOptions = &options;
  registerPrinterOptions();
}

static void dump(StringRef when, Pass &pass, Module module, bool failed) {
  raw_ostream &os = llvm::errs();
  os << "// -----// IR Dump " << when << ' ' << pass.getName();
  if (failed)
    os << " Failed";
  os << ": " << pass.getArgument();
  pass.printOptions(os);
  os << " //----- //\n";
  module->print(os);
  os << "\n\n";
}

Pass::~Pass() = default;

LogicalResult Pass::setOption(StringRef key, StringRef value) {
  return failure();
}

LogicalResult Pass::run(Module m) {
  module = m;
  failed = false;
  runOnModule();
  return failure(failed);
}

LogicalResult cir::runPasses(Module module, const PassList &passes,
                             bool verifyEach) {
  for (const std::unique_ptr<Pass> &pass : passes) {
    llvm::TimeTraceScope scope(pass->getName());
    std::string argument = pass->getArgument().str();
    if (printingOptions &&
        (printingOptions->beforeAll ||
         llvm::is_contained(printingOptions->before, argument)))
      dump("Before", *pass, module, /*failed=*/false);
    LogicalResult result = pass->run(module);
#ifndef NDEBUG
    if (succeeded(result))
      checkConsistency(module);
#endif
    if (succeeded(result) && verifyEach)
      result = verify(module);
    if (printingOptions &&
        (printingOptions->afterAll ||
         llvm::is_contained(printingOptions->after, argument)))
      dump("After", *pass, module, failed(result));
    if (failed(result))
      return failure();
  }
  return success();
}

static constexpr PassInfo passInfos[] = {
    {"cir-canonicalize", "Performs CIR canonicalization",
     createCIRCanonicalizePass},
    {"cir-simplify", "Performs CIR simplification and code optimization",
     createCIRSimplifyPass},
    {"cir-definite-init",
     "Remove automatic initializations whose value is never read",
     createDefiniteInitPass},
    {"cir-cxxabi-lowering", "Lower CIR according to C++ ABI requirements",
     createCXXABILoweringPass},
    {"cir-target-lowering", "Lower CIR to a target-specific form",
     createTargetLoweringPass},
    {"cir-lowering-prepare",
     "Lower to more fine-grained CIR operations before lowering to other "
     "dialects",
     createLoweringPreparePass},
    {"cir-idiom-recognizer", "Raise calls to C/C++ libraries to CIR operations",
     createIdiomRecognizerPass},
    {"cir-lib-opt", "Optimize C/C++ library calls",
     []() { return createLibOptPass(); }},
    {"cir-call-conv-lowering",
     "Lower CIR function signatures and call sites to match target ABI",
     []() { return createCallConvLoweringPass(); }},
};

ArrayRef<PassInfo> cir::getPassInfos() { return passInfos; }
