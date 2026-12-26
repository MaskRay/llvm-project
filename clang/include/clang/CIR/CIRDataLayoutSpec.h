//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_CIRDATALAYOUTSPEC_H
#define CLANG_CIR_CIRDATALAYOUTSPEC_H

namespace llvm {
class DataLayout;
} // namespace llvm

namespace cir {
class Module;

// Sets the data layout of `mod` to `dl` and what clang::TargetInfo adds to it:
// getBitIntMaxAlign(), getMaxVectorAlign(), 0 if there is no limit, and whether
// the entries of C++ vtables are 32-bit offsets.
void setDataLayout(Module mod, const llvm::DataLayout &dl,
                   unsigned bitIntMaxAlign, unsigned maxVectorAlign,
                   bool relativeVTables);

} // namespace cir

#endif // CLANG_CIR_CIRDATALAYOUTSPEC_H
