//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The LLVM attributes in `arg_attrs` and `res_attrs`.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_PARAMATTRS_H
#define CLANG_CIR_IR_PARAMATTRS_H

#include "clang/CIR/IR/AttrKey.h"

namespace cir {
class IntegerAttr;
class TypeAttr;
class UnitAttr;

struct ParamAttrName {
  static constexpr AttrKey<IntegerAttr> Align = {"llvm.align"};
  static constexpr AttrKey<UnitAttr> AllocAlign = {"llvm.allocalign"};
  static constexpr AttrKey<UnitAttr> AllocatedPointer = {"llvm.allocptr"};
  static constexpr AttrKey<TypeAttr> ByRef = {"llvm.byref"};
  static constexpr AttrKey<TypeAttr> ByVal = {"llvm.byval"};
  static constexpr AttrKey<IntegerAttr> DeadOnReturn = {"llvm.dead_on_return"};
  static constexpr AttrKey<UnitAttr> DeadOnUnwind = {"llvm.dead_on_unwind"};
  static constexpr AttrKey<IntegerAttr> Dereferenceable = {
      "llvm.dereferenceable"};
  static constexpr AttrKey<IntegerAttr> DereferenceableOrNull = {
      "llvm.dereferenceable_or_null"};
  static constexpr AttrKey<UnitAttr> InReg = {"llvm.inreg"};
  static constexpr AttrKey<UnitAttr> NoAlias = {"llvm.noalias"};
  static constexpr AttrKey<IntegerAttr> NoFPClass = {"llvm.nofpclass"};
  static constexpr AttrKey<UnitAttr> NoFreeObj = {"llvm.nofreeobj"};
  static constexpr AttrKey<UnitAttr> NonNull = {"llvm.nonnull"};
  static constexpr AttrKey<UnitAttr> NoUndef = {"llvm.noundef"};
  static constexpr AttrKey<UnitAttr> Returned = {"llvm.returned"};
  static constexpr AttrKey<UnitAttr> SExt = {"llvm.signext"};
  static constexpr AttrKey<IntegerAttr> StackAlignment = {"llvm.alignstack"};
  static constexpr AttrKey<TypeAttr> StructRet = {"llvm.sret"};
  static constexpr AttrKey<UnitAttr> Writable = {"llvm.writable"};
  static constexpr AttrKey<UnitAttr> ZExt = {"llvm.zeroext"};
};

} // namespace cir

#endif // CLANG_CIR_IR_PARAMATTRS_H
