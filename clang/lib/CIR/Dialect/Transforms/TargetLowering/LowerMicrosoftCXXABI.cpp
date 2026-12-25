//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides CIR lowering logic targeting the Microsoft C++ ABI.
//
//===----------------------------------------------------------------------===//

#include "CIRCXXABI.h"
#include "LowerModule.h"
#include "llvm/Support/ErrorHandling.h"

namespace cir {

namespace {

class LowerMicrosoftCXXABI : public CIRCXXABI {
public:
  LowerMicrosoftCXXABI(LowerModule &lm) : CIRCXXABI(lm) {}

  cir::Type lowerDataMemberType(cir::DataMemberType type) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Type lowerMethodType(cir::MethodType type) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::TypedAttr
  lowerDataMemberConstant(cir::DataMemberAttr attr,
                          const cir::DataLayout &layout) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::TypedAttr
  lowerDataMemberOffsetConstant(cir::DataMemberOffsetAttr attr,
                                const cir::DataLayout &layout) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::TypedAttr
  lowerMethodConstant(cir::MethodAttr attr,
                      const cir::DataLayout &layout) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerGetRuntimeMember(cir::GetRuntimeMemberOp op,
                                   cir::Value loweredMember,
                                   cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  void lowerGetMethod(cir::GetMethodOp op, cir::Value &callee,
                      cir::Value &thisArg, cir::Value loweredMethod,
                      cir::Value loweredObjectPtr,
                      cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerBaseDataMember(cir::BaseDataMemberOp op,
                                 cir::Value loweredSrc,
                                 cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Value lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                    cir::Value loweredSrc,
                                    cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Value lowerBaseMethod(cir::BaseMethodOp op, cir::Value loweredSrc,
                             cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerDerivedMethod(cir::DerivedMethodOp op, cir::Value loweredSrc,
                                cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerDataMemberCmp(cir::CmpOp op, cir::Value loweredLhs,
                                cir::Value loweredRhs,
                                cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Value lowerMethodCmp(cir::CmpOp op, cir::Value loweredLhs,
                            cir::Value loweredRhs,
                            cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerDataMemberBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                    cir::Value loweredSrc,
                                    cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Value lowerDataMemberToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                                       cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI member pointer lowering NYI");
  }

  cir::Value lowerMethodBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                cir::Value loweredSrc,
                                cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerMethodToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                                   cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI method pointer lowering NYI");
  }

  cir::Value lowerDynamicCast(cir::DynamicCastOp op,
                              cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI dynamic cast lowering NYI");
  }

  cir::Value lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                    cir::OpBuilder &builder) const override {
    llvm_unreachable("Microsoft ABI vtable get type info lowering NYI");
  }

  clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const override {
    llvm_unreachable("Microsoft ABI array cookie lowering NYI");
  }

  cir::Value readArrayCookieImpl(cir::Location loc, cir::Value allocPtr,
                                 clang::CharUnits cookieSize,
                                 clang::CharUnits cookieAlignment,
                                 const cir::DataLayout &dataLayout,
                                 CIRBaseBuilderTy &builder) const override {
    llvm_unreachable("Microsoft ABI array cookie lowering NYI");
  }
};

} // namespace

std::unique_ptr<CIRCXXABI> createMicrosoftCXXABI(LowerModule &lm) {
  return std::make_unique<LowerMicrosoftCXXABI>(lm);
}

} // namespace cir
