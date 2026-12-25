//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file partially mimics the CodeGen/CGCXXABI.h class. The main difference
// is that this is adapted to operate on the CIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRCXXABI_H
#define CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRCXXABI_H

#include "clang/AST/CharUnits.h"
#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"

namespace cir {

// Forward declarations.
class LowerModule;

class CIRCXXABI {
  friend class LowerModule;

protected:
  LowerModule &lm;

  CIRCXXABI(LowerModule &lm) : lm(lm) {}

  unsigned getPtrSizeInBits() const;

public:
  virtual ~CIRCXXABI();

  // Lower the given data member pointer type to its ABI type. The returned
  // type is also a CIR type.
  virtual cir::Type lowerDataMemberType(cir::DataMemberType type) const = 0;

  // Lower the given member function pointer type to its ABI type. The returned
  // type is also a CIR type.
  virtual cir::Type lowerMethodType(cir::MethodType type) const = 0;

  // Lower the given data member pointer constant to a constant of the ABI
  // type. The returned constant is represented as an attribute as well.
  virtual cir::TypedAttr
  lowerDataMemberConstant(cir::DataMemberAttr attr,
                          const cir::DataLayout &layout) const = 0;

  // Lower the given by-offset data member pointer constant (used for members
  // with no CIR field index, e.g. no_unique_address empty fields) to a
  // constant of the ABI type.
  virtual cir::TypedAttr
  lowerDataMemberOffsetConstant(cir::DataMemberOffsetAttr attr,
                                const cir::DataLayout &layout) const = 0;

  // Lower the given member function pointer constant to a constant of the ABI
  // type. The returned constant is represented as an attribute as well.
  virtual cir::TypedAttr
  lowerMethodConstant(cir::MethodAttr attr,
                      const cir::DataLayout &layout) const = 0;

  // Lower the given cir.get_runtime_member op to a sequence of more
  // "primitive" CIR operations that act on the ABI types.
  virtual cir::Value lowerGetRuntimeMember(cir::GetRuntimeMemberOp op,
                                           cir::Value loweredMember,
                                           cir::OpBuilder &builder) const = 0;

  // Lower the given cir.get_method op to a sequence of more "primitive" CIR
  // operations that act on the ABI types. The lowered result values will be
  // stored in callee and thisArg.
  virtual void lowerGetMethod(cir::GetMethodOp op, cir::Value &callee,
                              cir::Value &thisArg, cir::Value loweredMethod,
                              cir::Value loweredObjectPtr,
                              cir::OpBuilder &builder) const = 0;

  // Lower the given cir.base_data_member op to a sequence of more "primitive"
  // CIR operations that act on the ABI types.
  virtual cir::Value lowerBaseDataMember(cir::BaseDataMemberOp op,
                                         cir::Value loweredSrc,
                                         cir::OpBuilder &builder) const = 0;

  // Lower the given cir.derived_data_member op to a sequence of more
  // "primitive" CIR operations that act on the ABI types.
  virtual cir::Value lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                            cir::Value loweredSrc,
                                            cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerBaseMethod(cir::BaseMethodOp op,
                                     cir::Value loweredSrc,
                                     cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerDerivedMethod(cir::DerivedMethodOp op,
                                        cir::Value loweredSrc,
                                        cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerDataMemberCmp(cir::CmpOp op, cir::Value loweredLhs,
                                        cir::Value loweredRhs,
                                        cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerMethodCmp(cir::CmpOp op, cir::Value loweredLhs,
                                    cir::Value loweredRhs,
                                    cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerDataMemberBitcast(cir::CastOp op,
                                            cir::Type loweredDstTy,
                                            cir::Value loweredSrc,
                                            cir::OpBuilder &builder) const = 0;

  virtual cir::Value
  lowerDataMemberToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                            cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerMethodBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                        cir::Value loweredSrc,
                                        cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerMethodToBoolCast(cir::CastOp op,
                                           cir::Value loweredSrc,
                                           cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerDynamicCast(cir::DynamicCastOp op,
                                      cir::OpBuilder &builder) const = 0;

  virtual cir::Value lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                            cir::OpBuilder &builder) const = 0;

  // Read the array cookie for a dynamically-allocated array whose first
  // element is at \p elementPtr. \p elementAlign is the element type's
  // preferred alignment in bytes. Returns the number of elements, the original
  // allocation pointer (before the cookie) as a void*, and the cookie size in
  // bytes. Delegates to getArrayCookieSizeImpl and readArrayCookieImpl.
  void readArrayCookie(cir::Location loc, cir::Value elementPtr,
                       clang::CharUnits elementAlign,
                       const cir::DataLayout &dataLayout,
                       CIRBaseBuilderTy &builder, cir::Value &numElements,
                       cir::Value &allocPtr,
                       clang::CharUnits &cookieSize) const;

protected:
  // Returns the cookie size in bytes for a dynamically-allocated array of
  // elements with the given preferred alignment. Only called when a cookie
  // is required.
  virtual clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const = 0;

  // Reads the element count from an array cookie. \p allocPtr is a byte
  // pointer to the start of the allocation (the beginning of the cookie).
  // \p cookieSize is the value returned by getArrayCookieSizeImpl.
  // \p cookieAlignment is the alignment at the cookie start, derived from
  // the element type's ABI alignment.
  virtual cir::Value readArrayCookieImpl(cir::Location loc, cir::Value allocPtr,
                                         clang::CharUnits cookieSize,
                                         clang::CharUnits cookieAlignment,
                                         const cir::DataLayout &dataLayout,
                                         CIRBaseBuilderTy &builder) const = 0;
};

// Creates an Itanium-family ABI.
std::unique_ptr<CIRCXXABI> createItaniumCXXABI(LowerModule &lm);

// Creates a Microsoft-family ABI.
std::unique_ptr<CIRCXXABI> createMicrosoftCXXABI(LowerModule &lm);

} // namespace cir

#endif // CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRCXXABI_H
