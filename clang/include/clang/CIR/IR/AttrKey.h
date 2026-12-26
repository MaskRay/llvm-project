//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_ATTRKEY_H
#define CLANG_CIR_IR_ATTRKEY_H

#include "llvm/ADT/StringRef.h"

namespace cir {

template <typename T> class DenseArrayAttrImpl;
using DenseI32ArrayAttr = DenseArrayAttrImpl<int32_t>;

// The name of an attribute in a dictionary whose value is an AttrT.
template <typename AttrT> struct AttrKey {
  llvm::StringLiteral name;
  constexpr operator llvm::StringLiteral() const { return name; }
};

} // namespace cir

#endif // CLANG_CIR_IR_ATTRKEY_H
