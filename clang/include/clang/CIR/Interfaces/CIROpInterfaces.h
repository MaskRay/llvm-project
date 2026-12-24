//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the interface to CIR operations.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_INTERFACES_CIR_OP_H
#define CLANG_CIR_INTERFACES_CIR_OP_H

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/ControlFlow.h"
#include "clang/CIR/IR/SideEffects.h"
#include "clang/CIR/IR/SymbolTable.h"

namespace cir {
class BranchOpInterface;
class FunctionOpInterface;
class RegionBranchOpInterface;

namespace detail {
// Where the parent op says that control goes from `terminator`.
void getTerminatorSuccessorRegions(Operation *terminator,
                                   SmallVectorImpl<RegionSuccessor> &regions);
LogicalResult verifyBranchOpInterface(BranchOpInterface op);
LogicalResult verifyRegionBranchOpInterface(RegionBranchOpInterface op);
LogicalResult verifyFunctionOpInterface(FunctionOpInterface op);
} // namespace detail

// An array with the attribute dictionary of each argument or result, or null if
// none has attributes.
namespace function_interface_impl {
Block *addEntryBlock(Operation *func, ArrayRef<Type> argTypes);
// Null if there are no attributes.
DictionaryAttr getAttrDict(ArrayAttr dicts, unsigned index);
ArrayRef<NamedAttribute> getAttrs(ArrayAttr dicts, unsigned index);
void getAllAttrDicts(ArrayAttr dicts, unsigned count, Context *ctx,
                     SmallVectorImpl<DictionaryAttr> &result);
ArrayAttr getAttrDictArray(Context *ctx, ArrayRef<DictionaryAttr> dicts);
ArrayAttr replaceAttrDict(ArrayAttr dicts, unsigned count, unsigned index,
                          DictionaryAttr dict);
// Removes the attribute if `value` is null.
DictionaryAttr setAttr(Context *ctx, DictionaryAttr dict, StringRef name,
                       Attribute value);
} // namespace function_interface_impl
} // namespace cir

#define GET_OP_INTERFACE_DECLS
#include "clang/CIR/Interfaces/CIROpInterfaces.inc"

#endif // CLANG_CIR_INTERFACES_CIR_OP_H
