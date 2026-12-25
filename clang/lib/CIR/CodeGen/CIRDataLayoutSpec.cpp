//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/CIRDataLayoutSpec.h"

#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/IR/DataLayout.h"

void cir::setDataLayout(Module mod, const llvm::DataLayout &dl,
                        unsigned bitIntMaxAlign, unsigned maxVectorAlign,
                        bool relativeVTables) {
  // TODO(cir): only the default address space is recorded.
  assert(!cir::MissingFeatures::dataLayoutPtrHandlingBasedOnLangAS());
  TargetLayout target;
  target.pointerSize = dl.getPointerSizeInBits(/*AS=*/0);
  target.pointerABIAlign = dl.getPointerABIAlignment(/*AS=*/0).value() * 8;
  target.pointerPreferredAlign =
      dl.getPointerPrefAlignment(/*AS=*/0).value() * 8;
  target.pointerIndexSize = dl.getIndexSizeInBits(/*AS=*/0);
  target.bitIntMaxAlign = bitIntMaxAlign;
  target.vectorMaxAlign = maxVectorAlign;
  target.relativeVTables = relativeVTables;
  mod.setDataLayoutSpec(getDataLayoutSpec(mod.getContext(), dl, target));
}
