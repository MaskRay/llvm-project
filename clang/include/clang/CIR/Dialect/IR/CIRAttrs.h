//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the attributes in the CIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRATTRS_H
#define CLANG_CIR_DIALECT_IR_CIRATTRS_H

#include "clang/Basic/AddressSpaces.h"

#include "clang/CIR/Dialect/IR/CIROpsEnums.h"

#include "clang/CIR/Interfaces/ASTAttrInterfaces.h"
#include "clang/CIR/Interfaces/CIRTypeInterfaces.h"

//===----------------------------------------------------------------------===//
// CIR Dialect Attrs
//===----------------------------------------------------------------------===//

namespace clang {
class FunctionDecl;
class RecordDecl;
class VarDecl;
} // namespace clang

namespace cir {
class AsmParser;
struct EnumInfo;
class Module;
class ArrayType;
class BoolType;
class ComplexType;
class DataMemberType;
class IntType;
class MethodType;
class PointerType;
class RecordType;
class VTableEntryType;
class VectorType;
} // namespace cir

namespace cir {
// Base class of the TBAA type descriptor attributes.
class TBAATypeDescriptorAttr : public cir::Attribute {
public:
  using Attribute::Attribute;

  static bool classof(cir::Attribute attr);
};
} // namespace cir

#define GET_ATTR_KINDS
#define GET_ATTR_DECLS
#include "clang/CIR/Dialect/IR/CIRAttrs.inc"

namespace cir {
// Looks up a named record in the module's cir.record_layouts dictionary.
// Asserts if the entry is missing.
RecordLayoutAttr getRecordLayout(Module mod, StringAttr name);
// Null if the record has no layout entry.
RecordLayoutAttr tryGetRecordLayout(Module mod, StringAttr name);
} // namespace cir

#endif // CLANG_CIR_DIALECT_IR_CIRATTRS_H
