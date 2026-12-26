//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the types in the CIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRTYPES_H
#define CLANG_CIR_DIALECT_IR_CIRTYPES_H

#include "clang/Basic/AddressSpaces.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/Interfaces/CIRTypeInterfaces.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/TypeSize.h"

namespace llvm {
struct fltSemantics;
} // namespace llvm

namespace cir {

namespace detail {
struct StructLayout;
struct StructTypeStorage;
struct UnionLayout;
struct UnionTypeStorage;
} // namespace detail

bool isValidFundamentalIntWidth(unsigned width);

// Whether a member of this kind holds data for argument passing.  An `empty`
// member can hold data all the same, since an access unit of unnamed
// bit-fields takes that mark and is storage the classifier reads; use
// RecordType::isEmptyForABI to ask about a whole record.
inline bool holdsDataForABI(RecordMemberKind kind) {
  return kind == RecordMemberKind::Data || kind == RecordMemberKind::BitField;
}

// Whether any member holds data for argument passing on its mark alone.
inline bool anyMemberHoldsDataForABI(llvm::ArrayRef<RecordMemberKind> kinds) {
  return llvm::any_of(
      kinds, [](RecordMemberKind kind) { return holdsDataForABI(kind); });
}

// Whether a member of this kind is an access unit the source can read a
// bit-field of.  A unit can be narrower than the type a bit-field in it was
// declared with, so its extent does not answer what the source declared;
// `!cir.bitfield` carries that.  A true answer does not mean the member is an
// access unit: a union's base subobject takes this mark when any variant is
// one, whatever its own storage type came from.  A unit of nothing but
// unnamed bit-fields is `empty` instead.
inline bool isNamedBitField(RecordMemberKind kind) {
  return kind == RecordMemberKind::BitField;
}

// Returns true if the type is a CIR sized type.
//
// Types are sized if they implement SizedTypeInterface and
// return true from its method isSized.
//
// Unsized types are those that do not have a size, such as
// void, or abstract types.
bool isSized(cir::Type ty);

// Returns true if the type is a `cir::IntType` representing a _BitInt.
bool isBitIntType(cir::Type ty);

// Returns the CIR floating-point type for the given semantics, or a null
// type if CIR has no type for it (e.g. PPCDoubleDouble or a Float8 format).
// Mirrors llvm::Type::getFloatingPointTy.
cir::FPTypeInterface getFloatingPointType(const llvm::fltSemantics &sem,
                                          cir::Context *ctx);

//===----------------------------------------------------------------------===//
// AddressSpace helpers
//===----------------------------------------------------------------------===//

cir::LangAddressSpace toCIRLangAddressSpace(clang::LangAS langAS);

// Compare a CIR memory space attribute with a Clang LangAS.
bool isMatchingAddressSpace(cir::ptr::MemorySpaceAttrInterface cirAS,
                            clang::LangAS as);

// Convert an AST LangAS to the appropriate CIR address space attribute
// interface.
cir::ptr::MemorySpaceAttrInterface toCIRAddressSpaceAttr(cir::Context &ctx,
                                                         clang::LangAS langAS);

// Normalize LangAddressSpace::Default to null (empty attribute).
cir::ptr::MemorySpaceAttrInterface
normalizeDefaultAddressSpace(cir::ptr::MemorySpaceAttrInterface addrSpace);

bool isSupportedCIRMemorySpaceAttr(
    cir::ptr::MemorySpaceAttrInterface memorySpace);

// Spells the address space of `!cir.ptr` and `cir.global` as either
// `lang_address_space(x)` or `target_address_space(n)`.
ParseResult parseMemorySpace(AsmParser &p, ptr::MemorySpaceAttrInterface &attr);
void printMemorySpace(AsmPrinter &printer, ptr::MemorySpaceAttrInterface attr);

} // namespace cir

//===----------------------------------------------------------------------===//
// CIR Dialect Tablegen'd Types
//===----------------------------------------------------------------------===//

#define GET_TYPE_KINDS
#define GET_TYPE_DECLS
#include "clang/CIR/Dialect/IR/CIRTypes.inc"

namespace cir {

// Whether a record member occupies bytes of its record.  Every member does
// except a zero-width bit-field, which contributes neither size nor alignment
// to the record and is left out of the lowered LLVM struct body.
inline bool memberOwnsBytes(cir::Type memberTy) {
  if (auto bfTy = cir::dyn_cast<cir::BitFieldType>(memberTy))
    return bfTy.ownsBytes();
  return true;
}

// The storage a member is stored as: the access unit for a bit-field member,
// and the member type itself for anything else.  Null for a zero-width
// bit-field, which has no storage.
inline cir::Type memberStorageType(cir::Type memberTy) {
  if (auto bfTy = cir::dyn_cast<cir::BitFieldType>(memberTy))
    return bfTy.getStorageType();
  return memberTy;
}

} // namespace cir

#endif // CLANG_CIR_DIALECT_IR_CIRTYPES_H
