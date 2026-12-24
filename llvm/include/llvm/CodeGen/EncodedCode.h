//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The instructions of a function that an instruction selector has encoded
// itself. ENCODED_CODE machine instructions refer to ranges of it.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_ENCODEDCODE_H
#define LLVM_CODEGEN_ENCODEDCODE_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCInst.h"
#include <utility>

namespace llvm {
class MCSymbol;

struct EncodedCode {
  SmallVector<char, 0> Code;
  // Sorted by offset.
  SmallVector<MCFixup, 0> Fixups;

  // The instructions and the labels of branch targets with their offsets in
  // Code, both sorted by offset. They are needed for text output, and for a
  // function with inline asm, whose size is not known. If Insts is not empty,
  // they are emitted instead of Code.
  SmallVector<std::pair<uint32_t, MCInst>, 0> Insts;
  SmallVector<std::pair<uint32_t, MCSymbol *>, 0> Labels;

  void clear() {
    Code.clear();
    Fixups.clear();
    Insts.clear();
    Labels.clear();
  }
};

} // namespace llvm

#endif
