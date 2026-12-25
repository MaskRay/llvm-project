//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_CIRTOCIRPASSES_H
#define CLANG_CIR_CIRTOCIRPASSES_H

#include "clang/CIR/IR/Module.h"

namespace cir {

// Runs the passes between CIRGen and lowering to LLVM IR.
LogicalResult runCIRToCIRPasses(Module module, bool enableVerifier,
                                bool enableCanonicalize,
                                bool enableIdiomRecognizer,
                                bool enableCIRSimplify, bool enableLibOpt,
                                StringRef libOptOptions,
                                bool enableCallConvLowering);

} // namespace cir

#endif // CLANG_CIR_CIRTOCIRPASSES_H
