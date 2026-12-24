//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Transformations of a CIR module, and how to run a sequence of them.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_PASSES_H
#define CLANG_CIR_DIALECT_PASSES_H

#include "clang/CIR/IR/Module.h"
#include "llvm/ABI/TargetInfo.h"

namespace cir {

class Pass {
public:
  // `name` is the C++ name in dumps, `argument` the command line option.
  Pass(StringLiteral name, StringLiteral argument)
      : name(name), argument(argument) {}
  virtual ~Pass();
  StringRef getName() const { return name; }
  StringRef getArgument() const { return argument; }

  // Sets the option `key=value` of the command line form. The default knows no
  // option.
  virtual LogicalResult setOption(StringRef key, StringRef value);
  virtual void printOptions(raw_ostream &os) const {}
  LogicalResult run(Module module);

protected:
  virtual void runOnModule() = 0;
  Module getModule() { return module; }
  Context &getContext() { return *module->getContext(); }
  void signalPassFailure() { failed = true; }

private:
  StringLiteral name, argument;
  Module module;
  bool failed = false;
};

using PassList = std::vector<std::unique_ptr<Pass>>;

// Stops at the first pass that fails, or whose result does not verify if
// `verifyEach`.
LogicalResult runPasses(Module module, const PassList &passes, bool verifyEach);

// Defines the options that print the IR before and after passes.
void registerPassPrintingOptions();

struct PassInfo {
  StringLiteral argument;
  StringLiteral summary;
  std::unique_ptr<Pass> (*create)();
};
// The passes of the library, for the command line of tools.
ArrayRef<PassInfo> getPassInfos();

// The ABI whose calling convention CallConvLowering applies. None if the
// classification comes from an attribute.
enum class CallConvTarget { None, Test, X86_64, AMDGPU, SPIRV, AArch64 };

std::unique_ptr<Pass> createCIRCanonicalizePass();
std::unique_ptr<Pass> createCIRFoldEmptyBranchesPass();
std::unique_ptr<Pass> createCIRFlattenCFGPass();
std::unique_ptr<Pass> createCIRForwardReturnSlotPass();
std::unique_ptr<Pass> createCIRSimplifyPass();
std::unique_ptr<Pass> createCIREHABILoweringPass();
std::unique_ptr<Pass> createCXXABILoweringPass();
std::unique_ptr<Pass> createTargetLoweringPass();
std::unique_ptr<Pass> createCallConvLoweringPass();
std::unique_ptr<Pass>
createCallConvLoweringPass(CallConvTarget target,
                           llvm::abi::X86AVXABILevel x86AvxAbiLevel,
                           bool allowsX86TargetAttrAvx,
                           const llvm::abi::X86ABICompatInfo &x86AbiCompat);
std::unique_ptr<Pass> createHoistAllocasPass();
std::unique_ptr<Pass> createLoweringPreparePass();
std::unique_ptr<Pass> createGotoSolverPass();
std::unique_ptr<Pass> createIdiomRecognizerPass();
std::unique_ptr<Pass> createLibOptPass(StringRef options = "");

// The passes that lowering to LLVM IR requires.
void addPreLoweringPasses(PassList &passes);

} // namespace cir

#endif // CLANG_CIR_DIALECT_PASSES_H
