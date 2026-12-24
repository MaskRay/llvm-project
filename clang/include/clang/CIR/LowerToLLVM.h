//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_LOWERTOLLVM_H
#define CLANG_CIR_LOWERTOLLVM_H

#include "clang/CIR/IR/Module.h"
#include "llvm/Support/VirtualFileSystemFwd.h"

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace cir::direct {

// Runs the pre-lowering passes on `module` and translates it. Returns null
// after an error, which has been reported. `fs` is where the offloading and
// inline assembly support reads files.
std::unique_ptr<llvm::Module>
lowerDirectlyFromCIRToLLVMIR(Module module, llvm::LLVMContext &llvmCtx,
                             llvm::vfs::FileSystem *fs = nullptr,
                             bool enableOptimizations = false,
                             bool disableVerification = false);

// Translates a module that the pre-lowering passes have been run on.
std::unique_ptr<llvm::Module>
translateToLLVMIR(Module module, llvm::LLVMContext &llvmCtx,
                  llvm::vfs::FileSystem *fs = nullptr,
                  bool disableVerification = false);

} // namespace cir::direct

#endif // CLANG_CIR_LOWERTOLLVM_H
