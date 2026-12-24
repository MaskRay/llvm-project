//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Names of the LLVM attributes in `arg_attrs` and `res_attrs`.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_PARAMATTRS_H
#define CLANG_CIR_IR_PARAMATTRS_H

#include "llvm/ADT/StringRef.h"

namespace cir {

struct ParamAttrName {
  static constexpr llvm::StringLiteral Align = "llvm.align";
  static constexpr llvm::StringLiteral AllocAlign = "llvm.allocalign";
  static constexpr llvm::StringLiteral AllocatedPointer = "llvm.allocptr";
  static constexpr llvm::StringLiteral ByRef = "llvm.byref";
  static constexpr llvm::StringLiteral ByVal = "llvm.byval";
  static constexpr llvm::StringLiteral DeadOnReturn = "llvm.dead_on_return";
  static constexpr llvm::StringLiteral DeadOnUnwind = "llvm.dead_on_unwind";
  static constexpr llvm::StringLiteral Dereferenceable = "llvm.dereferenceable";
  static constexpr llvm::StringLiteral DereferenceableOrNull =
      "llvm.dereferenceable_or_null";
  static constexpr llvm::StringLiteral InReg = "llvm.inreg";
  static constexpr llvm::StringLiteral NoAlias = "llvm.noalias";
  static constexpr llvm::StringLiteral NoFPClass = "llvm.nofpclass";
  static constexpr llvm::StringLiteral NoFreeObj = "llvm.nofreeobj";
  static constexpr llvm::StringLiteral NonNull = "llvm.nonnull";
  static constexpr llvm::StringLiteral NoUndef = "llvm.noundef";
  static constexpr llvm::StringLiteral Returned = "llvm.returned";
  static constexpr llvm::StringLiteral SExt = "llvm.signext";
  static constexpr llvm::StringLiteral StackAlignment = "llvm.alignstack";
  static constexpr llvm::StringLiteral StructRet = "llvm.sret";
  static constexpr llvm::StringLiteral Writable = "llvm.writable";
  static constexpr llvm::StringLiteral ZExt = "llvm.zeroext";
};

} // namespace cir

#endif // CLANG_CIR_IR_PARAMATTRS_H
