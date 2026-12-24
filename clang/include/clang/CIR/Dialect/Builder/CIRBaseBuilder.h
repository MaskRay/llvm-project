//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_CIR_DIALECT_BUILDER_CIRBASEBUILDER_H
#define LLVM_CLANG_CIR_DIALECT_BUILDER_CIRBASEBUILDER_H

#include "clang/AST/CharUnits.h"
#include "clang/Basic/AddressSpaces.h"
#include "clang/Basic/LangOptions.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/IR/FPEnv.h"
#include "llvm/Support/ErrorHandling.h"

#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/Operation.h"

namespace cir {

LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

// No-wrap flags of a pointer offset computation: the subset of
// llvm::GEPNoWrapFlags that `cir.get_element` and `cir.ptr_stride` carry as
// their `in_bounds` and `no_unsigned_wrap` properties.
enum class PtrOffsetFlags {
  None = 0,
  InBounds = 1 << 0,
  NoUnsignedWrap = 1 << 1,
  LLVM_MARK_AS_BITMASK_ENUM(/*LargestValue=*/NoUnsignedWrap)
};

class CIRBaseBuilderTy : public cir::OpBuilder {

public:
  CIRBaseBuilderTy(cir::Context &cirContext) : cir::OpBuilder(&cirContext) {}
  CIRBaseBuilderTy(cir::OpBuilder &builder) : cir::OpBuilder(builder) {}

  // Add the unit attribute \p attr to \p attrs.
  void setUnitAttr(cir::NamedAttrList &attrs, cir::UnitAttrKind attr) {
    cir::setUnitAttr(attrs, getContext(), attr);
  }

  bool isFPConstrained = false;
  clang::LangOptions::FPExceptionModeKind defaultConstrainedExcept =
      clang::LangOptions::FPE_Ignore;
  llvm::RoundingMode defaultConstrainedRounding =
      llvm::RoundingMode::NearestTiesToEven;
  cir::FastMathFlags fastMathFlags = cir::FastMathFlags::none;

  cir::Value getConstAPInt(cir::Location loc, cir::Type typ,
                           const llvm::APInt &val) {
    return cir::ConstantOp::create(*this, loc, cir::IntAttr::get(typ, val));
  }

  cir::ConstantOp getConstant(cir::Location loc, cir::TypedAttr attr) {
    return cir::ConstantOp::create(*this, loc, attr);
  }

  cir::ConstantOp getConstantInt(cir::Location loc, cir::Type ty,
                                 int64_t value) {
    return getConstant(loc, cir::IntAttr::get(ty, value));
  }

  cir::Value getSignedInt(cir::Location loc, int64_t val, unsigned numBits) {
    auto type = cir::IntType::get(getContext(), numBits, /*isSigned=*/true);
    return getConstAPInt(loc, type,
                         llvm::APInt(numBits, val, /*isSigned=*/true));
  }

  cir::Value getUnsignedInt(cir::Location loc, uint64_t val, unsigned numBits) {
    auto type = cir::IntType::get(getContext(), numBits, /*isSigned=*/false);
    return getConstAPInt(loc, type, llvm::APInt(numBits, val));
  }

  // Creates constant null value for integral type ty.
  cir::ConstantOp getNullValue(cir::Type ty, cir::Location loc) {
    return getConstant(loc, getZeroInitAttr(ty));
  }

  cir::TypedAttr getConstNullPtrAttr(cir::Type t) {
    assert(cir::isa<cir::PointerType>(t) && "expected cir.ptr");
    return getConstPtrAttr(t, 0);
  }

  cir::TypedAttr getNullDataMemberAttr(cir::DataMemberType ty) {
    return cir::DataMemberAttr::get(ty);
  }

  cir::TypedAttr getZeroInitAttr(cir::Type ty) {
    if (auto bitFieldTy = cir::dyn_cast<cir::BitFieldType>(ty)) {
      assert(bitFieldTy.ownsBytes() &&
             "a zero-width bit-field takes no initializer");
      return getZeroInitAttr(bitFieldTy.getStorageType());
    }
    if (cir::isa<cir::IntType>(ty))
      return cir::IntAttr::get(ty, 0);
    if (cir::isAnyFloatingPointType(ty))
      return cir::FPAttr::getZero(ty);
    if (cir::isAnyOpaqueFloatingPointType(ty))
      return cir::ZeroAttr::get(ty);
    if (auto complexType = cir::dyn_cast<cir::ComplexType>(ty))
      return cir::ZeroAttr::get(complexType);
    if (auto arrTy = cir::dyn_cast<cir::ArrayType>(ty))
      return cir::ZeroAttr::get(arrTy);
    if (auto vecTy = cir::dyn_cast<cir::VectorType>(ty))
      return cir::ZeroAttr::get(vecTy);
    if (auto tupleTy = cir::dyn_cast<cir::SveTupleType>(ty))
      return cir::ZeroAttr::get(tupleTy);
    if (auto matrixTy = cir::dyn_cast<cir::MatrixType>(ty))
      return cir::ZeroAttr::get(matrixTy);
    if (auto ptrTy = cir::dyn_cast<cir::PointerType>(ty))
      return getConstNullPtrAttr(ptrTy);
    if (auto recordTy = cir::dyn_cast<cir::RecordType>(ty))
      return cir::ZeroAttr::get(recordTy);
    if (auto dataMemberTy = cir::dyn_cast<cir::DataMemberType>(ty))
      return getNullDataMemberAttr(dataMemberTy);
    if (auto methodTy = cir::dyn_cast<cir::MethodType>(ty))
      return getNullMethodAttr(methodTy);
    if (auto vptrTy = cir::dyn_cast<cir::VPtrType>(ty))
      return cir::ZeroAttr::get(vptrTy);
    if (cir::isa<cir::BoolType>(ty)) {
      return getFalseAttr();
    }

    llvm_unreachable("Zero initializer for given type is NYI");
  }

  cir::ConstantOp getBool(bool state, cir::Location loc) {
    return cir::ConstantOp::create(*this, loc, getCIRBoolAttr(state));
  }
  cir::ConstantOp getFalse(cir::Location loc) { return getBool(false, loc); }
  cir::ConstantOp getTrue(cir::Location loc) { return getBool(true, loc); }

  cir::BoolType getBoolTy() { return cir::BoolType::get(getContext()); }
  cir::VoidType getVoidTy() { return cir::VoidType::get(getContext()); }

  cir::IntType getUIntNTy(int n) {
    return cir::IntType::get(getContext(), n, false);
  }

  static unsigned getCIRIntOrFloatBitWidth(cir::Type eltTy) {
    if (auto intType = cir::dyn_cast<cir::IntTypeInterface>(eltTy))
      return intType.getWidth();
    if (auto floatType = cir::dyn_cast<cir::FPTypeInterface>(eltTy))
      return floatType.getWidth();

    llvm_unreachable("Unsupported type in getCIRIntOrFloatBitWidth");
  }
  cir::IntType getSIntNTy(int n) {
    return cir::IntType::get(getContext(), n, true);
  }

  cir::PointerType getPointerTo(cir::Type ty) {
    return cir::PointerType::get(ty);
  }

  cir::PointerType getPointerTo(cir::Type ty,
                                cir::ptr::MemorySpaceAttrInterface as) {
    return cir::PointerType::get(ty, as);
  }

  cir::PointerType getPointerTo(cir::Type ty, clang::LangAS langAS) {
    if (langAS == clang::LangAS::Default)
      return getPointerTo(ty);

    cir::ptr::MemorySpaceAttrInterface addrSpaceAttr =
        cir::toCIRAddressSpaceAttr(*getContext(), langAS);
    return getPointerTo(ty, addrSpaceAttr);
  }

  cir::PointerType getVoidPtrTy(clang::LangAS langAS = clang::LangAS::Default) {
    return getPointerTo(cir::VoidType::get(getContext()), langAS);
  }

  cir::PointerType getVoidPtrTy(cir::ptr::MemorySpaceAttrInterface as) {
    return getPointerTo(cir::VoidType::get(getContext()), as);
  }

  cir::MethodAttr getMethodAttr(cir::MethodType ty, cir::FuncOp methodFuncOp) {
    auto methodFuncSymbolRef = cir::SymbolRefAttr::get(methodFuncOp);
    return cir::MethodAttr::get(ty, methodFuncSymbolRef);
  }

  cir::MethodAttr getNullMethodAttr(cir::MethodType ty) {
    return cir::MethodAttr::get(ty);
  }

  cir::BoolAttr getCIRBoolAttr(bool state) {
    return cir::BoolAttr::get(getContext(), state);
  }

  cir::BoolAttr getTrueAttr() { return getCIRBoolAttr(true); }
  cir::BoolAttr getFalseAttr() { return getCIRBoolAttr(false); }

  //
  // Floating point specific helpers
  // -------------------------------
  //

  // Enable/Disable use of constrained floating point math. When enabled the
  // CreateF<op>() calls instead create constrained floating point intrinsic
  // calls. Fast math flags are unaffected by this setting.
  void setIsFPConstrained(bool isCon) { isFPConstrained = isCon; }

  // Query for the use of constrained floating point math
  bool getIsFPConstrained() const { return isFPConstrained; }

  // Set the exception handling to be used with constrained floating point
  void setDefaultConstrainedExcept(
      clang::LangOptions::FPExceptionModeKind newExcept) {
    defaultConstrainedExcept = newExcept;
  }

  // Get the exception handling used with constrained floating point
  clang::LangOptions::FPExceptionModeKind getDefaultConstrainedExcept() const {
    return defaultConstrainedExcept;
  }

  // Set the rounding mode handling to be used with constrained floating point
  void setDefaultConstrainedRounding(llvm::RoundingMode newRounding) {
    defaultConstrainedRounding = newRounding;
  }

  // Get the rounding mode handling used with constrained floating point
  llvm::RoundingMode getDefaultConstrainedRounding() const {
    return defaultConstrainedRounding;
  }

  // Set the fast-math flags attached to floating-point operations.
  void setFastMathFlags(cir::FastMathFlags flags) { fastMathFlags = flags; }

  // Get the fast-math flags attached to floating-point operations.
  cir::FastMathFlags getFastMathFlags() const { return fastMathFlags; }

  static std::optional<cir::FastMathFlags>
  fastMathFlagsOrNone(cir::FastMathFlags flags) {
    if (flags == cir::FastMathFlags::none)
      return std::nullopt;
    return flags;
  }
  std::optional<cir::FastMathFlags> getFastMathFlagsOrNone() const {
    return fastMathFlagsOrNone(fastMathFlags);
  }

  // Build the `#cir.fenv` attribute describing the constrained floating-point
  // environment currently in effect. This is attached to floating-point
  // operations that support it to capture the rounding and exception
  // behavior. Returns a null attribute when constrained floating-point is not
  // enabled, in which case no attribute should be attached.
  cir::FenvAttr getConstrainedFPAttr() {
    if (!isFPConstrained)
      return {};

    cir::FPDynamicRoundingMode roundingMode;
    switch (defaultConstrainedRounding) {
    case llvm::RoundingMode::NearestTiesToEven:
      roundingMode = cir::FPDynamicRoundingMode::ToNearest;
      break;
    case llvm::RoundingMode::TowardNegative:
      roundingMode = cir::FPDynamicRoundingMode::Downward;
      break;
    case llvm::RoundingMode::TowardPositive:
      roundingMode = cir::FPDynamicRoundingMode::Upward;
      break;
    case llvm::RoundingMode::TowardZero:
      roundingMode = cir::FPDynamicRoundingMode::UpwardZero;
      break;
    case llvm::RoundingMode::NearestTiesToAway:
      roundingMode = cir::FPDynamicRoundingMode::ToNearestAway;
      break;
    case llvm::RoundingMode::Dynamic:
      roundingMode = cir::FPDynamicRoundingMode::Unknown;
      break;
    default:
      llvm_unreachable("unexpected constrained rounding mode");
    }

    cir::FPExceptionMode exceptMode;
    bool strictExcept;
    switch (defaultConstrainedExcept) {
    case clang::LangOptions::FPE_Ignore:
      exceptMode = cir::FPExceptionMode::Masked;
      strictExcept = false;
      break;
    case clang::LangOptions::FPE_MayTrap:
      exceptMode = cir::FPExceptionMode::Unknown;
      strictExcept = false;
      break;
    case clang::LangOptions::FPE_Strict:
      exceptMode = cir::FPExceptionMode::Unknown;
      strictExcept = true;
      break;
    default:
      llvm_unreachable("unexpected constrained exception mode");
    }

    return cir::FenvAttr::get(getContext(), roundingMode, exceptMode,
                              strictExcept);
  }

  cir::Value createComplexCreate(cir::Location loc, cir::Value real,
                                 cir::Value imag) {
    auto resultComplexTy = cir::ComplexType::get(real.getType());
    return cir::ComplexCreateOp::create(*this, loc, resultComplexTy, real,
                                        imag);
  }

  cir::Value createComplexReal(cir::Location loc, cir::Value operand) {
    auto resultType = operand.getType();
    if (auto complexResultType = cir::dyn_cast<cir::ComplexType>(resultType))
      resultType = complexResultType.getElementType();
    return cir::ComplexRealOp::create(*this, loc, resultType, operand);
  }

  cir::Value createComplexImag(cir::Location loc, cir::Value operand) {
    auto resultType = operand.getType();
    if (auto complexResultType = cir::dyn_cast<cir::ComplexType>(resultType))
      resultType = complexResultType.getElementType();
    return cir::ComplexImagOp::create(*this, loc, resultType, operand);
  }

  cir::Value createComplexAdd(cir::Location loc, cir::Value lhs,
                              cir::Value rhs) {
    auto complexTy = cir::cast<cir::ComplexType>(lhs.getType());
    if (cir::isAnyFloatingPointType(complexTy.getElementType())) {
      cir::FenvAttr fenv = getConstrainedFPAttr();
      return cir::ComplexFAddOp::create(*this, loc, lhs, rhs, fenv);
    }
    return cir::ComplexAddOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createComplexSub(cir::Location loc, cir::Value lhs,
                              cir::Value rhs) {
    auto complexTy = cir::cast<cir::ComplexType>(lhs.getType());
    if (cir::isAnyFloatingPointType(complexTy.getElementType())) {
      cir::FenvAttr fenv = getConstrainedFPAttr();
      return cir::ComplexFSubOp::create(*this, loc, lhs, rhs, fenv);
    }
    return cir::ComplexSubOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createComplexMul(cir::Location loc, cir::Value lhs, cir::Value rhs,
                              cir::ComplexRangeKind rangeKind) {
    auto complexTy = cir::cast<cir::ComplexType>(lhs.getType());
    if (cir::isAnyFloatingPointType(complexTy.getElementType()))
      return cir::ComplexFMulOp::create(*this, loc, lhs, rhs, rangeKind);
    return cir::ComplexMulOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createComplexDiv(cir::Location loc, cir::Value lhs, cir::Value rhs,
                              cir::ComplexRangeKind rangeKind) {
    auto complexTy = cir::cast<cir::ComplexType>(lhs.getType());
    if (cir::isAnyFloatingPointType(complexTy.getElementType()))
      return cir::ComplexFDivOp::create(*this, loc, lhs, rhs, rangeKind);
    return cir::ComplexDivOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createComplexConj(cir::Location loc, cir::Value operand) {
    return cir::ComplexConjOp::create(*this, loc, operand.getType(), operand);
  }

  cir::LoadOp createLoad(cir::Location loc, cir::Value ptr,
                         bool isVolatile = false, uint64_t alignment = 0,
                         bool isNontemporal = false) {
    return cir::LoadOp::create(*this, loc, ptr, /*isDeref=*/false, isVolatile,
                               isNontemporal, alignmentOrNone(alignment));
  }

  cir::Value createAlignedLoad(cir::Location loc, cir::Value ptr,
                               uint64_t alignment) {
    return createLoad(loc, ptr, /*isVolatile=*/false, alignment);
  }

  cir::Value createNot(cir::Location loc, cir::Value value) {
    return cir::NotOp::create(*this, loc, value);
  }

  cir::Value createNot(cir::Value value) {
    return createNot(value.getLoc(), value);
  }

  // Create a do-while operation.
  cir::DoWhileOp createDoWhile(
      cir::Location loc,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> condBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> bodyBuilder) {
    return cir::DoWhileOp::create(*this, loc, condBuilder, bodyBuilder);
  }

  // Create a while operation.
  cir::WhileOp createWhile(
      cir::Location loc,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> condBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> bodyBuilder) {
    return cir::WhileOp::create(*this, loc, condBuilder, bodyBuilder);
  }

  // Create a while operation with a per-iteration cleanup region.
  cir::WhileOp createWhile(
      cir::Location loc,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> condBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> bodyBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> cleanupBuilder,
      cir::CleanupKind cleanupKind) {
    return cir::WhileOp::create(*this, loc, condBuilder, bodyBuilder,
                                cleanupBuilder, cleanupKind);
  }

  // Create a for operation.
  cir::ForOp createFor(
      cir::Location loc,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> condBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> bodyBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> stepBuilder) {
    return cir::ForOp::create(*this, loc, condBuilder, bodyBuilder,
                              stepBuilder);
  }

  // Create a for operation with a per-iteration cleanup region.
  cir::ForOp createFor(
      cir::Location loc,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> condBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> bodyBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> stepBuilder,
      llvm::function_ref<void(cir::OpBuilder &, cir::Location)> cleanupBuilder,
      cir::CleanupKind cleanupKind) {
    return cir::ForOp::create(*this, loc, condBuilder, bodyBuilder, stepBuilder,
                              cleanupBuilder, cleanupKind);
  }

  // Create a break operation.
  cir::BreakOp createBreak(cir::Location loc) {
    return cir::BreakOp::create(*this, loc);
  }

  // Create a continue operation.
  cir::ContinueOp createContinue(cir::Location loc) {
    return cir::ContinueOp::create(*this, loc);
  }

  cir::Value createInc(cir::Location loc, cir::Value input, bool nsw = false) {
    return cir::IncOp::create(*this, loc, input, nsw);
  }

  cir::Value createDec(cir::Location loc, cir::Value input, bool nsw = false) {
    return cir::DecOp::create(*this, loc, input, nsw);
  }

  cir::Value createMinus(cir::Location loc, cir::Value input,
                         bool nsw = false) {
    return cir::MinusOp::create(*this, loc, input, nsw);
  }

  cir::TypedAttr getConstPtrAttr(cir::Type type, int64_t value) {
    return cir::ConstPtrAttr::get(type, getI64IntegerAttr(value));
  }

  cir::Value createAlloca(cir::Location loc, cir::PointerType addrType,
                          llvm::StringRef name, uint64_t alignment,
                          cir::Value dynAllocSize) {
    return cir::AllocaOp::create(*this, loc, addrType, name, alignment,
                                 dynAllocSize);
  }

  cir::Value createAlloca(cir::Location loc, cir::PointerType addrType,
                          cir::Type type, llvm::StringRef name,
                          clang::CharUnits alignment, cir::Value dynAllocSize) {
    return createAlloca(loc, addrType, name, alignment.getQuantity(),
                        dynAllocSize);
  }

  cir::Value createAlloca(cir::Location loc, cir::PointerType addrType,
                          llvm::StringRef name, uint64_t alignment) {
    return cir::AllocaOp::create(*this, loc, addrType, name, alignment);
  }

  cir::Value createAlloca(cir::Location loc, cir::PointerType addrType,
                          llvm::StringRef name, clang::CharUnits alignment) {
    return createAlloca(loc, addrType, name, alignment.getQuantity());
  }

  // Get constant address of a global variable as an attribute.
  // This wrapper infers the attribute type through the global op.
  cir::GlobalViewAttr getGlobalViewAttr(cir::GlobalOp globalOp,
                                        cir::ArrayAttr indices = {}) {
    cir::PointerType type = getPointerTo(globalOp.getSymType());
    return getGlobalViewAttr(type, globalOp, indices);
  }

  // Get constant address of a global variable as an attribute.
  cir::GlobalViewAttr getGlobalViewAttr(cir::PointerType type,
                                        cir::GlobalOp globalOp,
                                        cir::ArrayAttr indices = {},
                                        bool addressPoint = false) {
    auto symbol = cir::SymbolRefAttr::get(globalOp.getSymNameAttr());
    return cir::GlobalViewAttr::get(type, symbol, indices, addressPoint);
  }

  // Get constant address of a global variable as an attribute.
  // This overload converts raw int64_t indices to an ArrayAttr.
  cir::GlobalViewAttr getGlobalViewAttr(cir::PointerType type,
                                        cir::GlobalOp globalOp,
                                        llvm::ArrayRef<int64_t> indices,
                                        bool addressPoint = false) {
    llvm::SmallVector<cir::Attribute> attrs;
    for (int64_t ind : indices)
      attrs.push_back(getI64IntegerAttr(ind));
    cir::ArrayAttr arAttr = cir::ArrayAttr::get(getContext(), attrs);
    return getGlobalViewAttr(type, globalOp, arAttr, addressPoint);
  }

  cir::GetGlobalOp createGetGlobal(cir::Location loc, cir::GlobalOp global,
                                   bool threadLocal = false) {
    return cir::GetGlobalOp::create(
        *this, loc,
        getPointerTo(global.getSymType(), global.getAddrSpaceAttr()),
        cir::SymbolRefAttr::get(global.getSymNameAttr()), threadLocal);
  }

  cir::GetGlobalOp createGetGlobal(cir::GlobalOp global,
                                   bool threadLocal = false) {
    return createGetGlobal(global.getLoc(), global, threadLocal);
  }

  // Create a copy with inferred length.
  cir::CopyOp createCopy(cir::Value dst, cir::Value src,
                         bool isVolatile = false,
                         bool skipTailPadding = false) {
    return cir::CopyOp::create(*this, dst.getLoc(), dst, src,
                               /*dst_alignment=*/{}, /*src_alignment=*/{},
                               isVolatile, skipTailPadding);
  }

  cir::StoreOp createStore(cir::Location loc, cir::Value val, cir::Value dst,
                           bool isVolatile = false, bool isNontemporal = false,
                           std::optional<uint64_t> align = {},
                           std::optional<cir::SyncScopeKind> scope = {},
                           std::optional<cir::MemOrder> order = {},
                           cir::TBAATagAttr tbaa = {}) {
    if (cir::cast<cir::PointerType>(dst.getType()).getPointee() !=
        val.getType())
      dst = createPtrBitcast(dst, val.getType());
    return cir::StoreOp::create(*this, loc, val, dst, isVolatile, isNontemporal,
                                align, scope, order, tbaa);
  }

  // Emit a load from an boolean flag variable.
  cir::LoadOp createFlagLoad(cir::Location loc, cir::Value addr) {
    cir::Type boolTy = getBoolTy();
    if (boolTy != cir::cast<cir::PointerType>(addr.getType()).getPointee())
      addr = createPtrBitcast(addr, boolTy);
    return createLoad(loc, addr, /*isVolatile=*/false, /*alignment=*/1);
  }

  cir::StoreOp createFlagStore(cir::Location loc, bool val, cir::Value dst) {
    cir::Value flag = getBool(val, loc);
    return CIRBaseBuilderTy::createStore(loc, flag, dst);
  }

  [[nodiscard]] cir::GlobalOp
  createGlobal(cir::Module module, cir::Location loc, cir::StringRef name,
               cir::Type type, bool isConstant, cir::GlobalLinkageKind linkage,
               cir::ptr::MemorySpaceAttrInterface addrSpace) {
    cir::OpBuilder::InsertionGuard guard(*this);
    setInsertionPointToStart(module.getBody());
    return cir::GlobalOp::create(*this, loc, name, type, isConstant, addrSpace,
                                 linkage);
  }

  cir::GetMemberOp createGetMember(cir::Location loc, cir::Type resultTy,
                                   cir::Value base, llvm::StringRef name,
                                   unsigned index) {
    return cir::GetMemberOp::create(*this, loc, resultTy, base, name, index);
  }

  cir::Value createDummyValue(cir::Location loc, cir::Type type,
                              clang::CharUnits alignment) {
    cir::Value addr = createAlloca(loc, getPointerTo(type), {}, alignment);
    return createLoad(loc, addr, /*isVolatile=*/false, alignment.getQuantity());
  }

  cir::PtrStrideOp
  createPtrStride(cir::Location loc, cir::Value base, cir::Value stride,
                  cir::PtrOffsetFlags flags = cir::PtrOffsetFlags::None) {
    return cir::PtrStrideOp::create(
        *this, loc, base.getType(), base, stride,
        any(flags & cir::PtrOffsetFlags::InBounds),
        any(flags & cir::PtrOffsetFlags::NoUnsignedWrap));
  }

  //===--------------------------------------------------------------------===//
  // Call operators
  //===--------------------------------------------------------------------===//

  // Set the attributes of a call to a function on \p op, which is a call or
  // something that is lowered to one.
  template <typename OpTy>
  void setCallAttrs(OpTy op, llvm::ArrayRef<cir::NamedAttribute> attrs,
                    llvm::ArrayRef<cir::NamedAttrList> argAttrs,
                    llvm::ArrayRef<cir::NamedAttribute> resAttrs,
                    cir::CallingConv callingConv) {
    for (cir::NamedAttribute attr : attrs)
      op->setAttr(attr.getName(), attr.getValue());
    if (callingConv != cir::CallingConv::C)
      op.setCallingConv(callingConv);

    if (!argAttrs.empty()) {
      llvm::SmallVector<cir::Attribute> argDictAttrs;
      argDictAttrs.reserve(argAttrs.size());

      llvm::transform(argAttrs, std::back_inserter(argDictAttrs),
                      [this](const cir::NamedAttrList &singleArgAttrs) {
                        return cir::DictionaryAttr::get(
                            getContext(), singleArgAttrs.getAttrs());
                      });

      op.setArgAttrsAttr(cir::ArrayAttr::get(getContext(), argDictAttrs));
    }

    if (!resAttrs.empty()) {
      auto resultDictAttr = cir::DictionaryAttr::get(getContext(), resAttrs);
      op.setResAttrsAttr(cir::ArrayAttr::get(getContext(), resultDictAttr));
    }
  }

  cir::CallOp createCallOp(cir::Location loc, cir::SymbolRefAttr callee,
                           cir::Type returnType, cir::ValueRange operands,
                           llvm::ArrayRef<cir::NamedAttribute> attrs = {},
                           llvm::ArrayRef<cir::NamedAttrList> argAttrs = {},
                           llvm::ArrayRef<cir::NamedAttribute> resAttrs = {},
                           cir::CallingConv callingConv = cir::CallingConv::C) {
    auto op = cir::CallOp::create(*this, loc, callee, returnType, operands);
    setCallAttrs(op, attrs, argAttrs, resAttrs, callingConv);
    return op;
  }

  // Create the allocation of an array, which is made by a call to the
  // allocation function \p callee.
  cir::NewArrayOp
  createNewArrayOp(cir::Location loc, cir::FuncOp callee,
                   cir::ValueRange operands,
                   llvm::ArrayRef<cir::NamedAttribute> attrs = {},
                   llvm::ArrayRef<cir::NamedAttrList> argAttrs = {},
                   llvm::ArrayRef<cir::NamedAttribute> resAttrs = {},
                   cir::CallingConv callingConv = cir::CallingConv::C) {
    auto op = cir::NewArrayOp::create(
        *this, loc, callee.getFunctionType().getReturnType(),
        cir::SymbolRefAttr::get(callee), operands);
    setCallAttrs(op, attrs, argAttrs, resAttrs, callingConv);
    return op;
  }

  cir::CallOp createCallOp(cir::Location loc, cir::FuncOp callee,
                           cir::ValueRange operands,
                           llvm::ArrayRef<cir::NamedAttribute> attrs = {},
                           llvm::ArrayRef<cir::NamedAttrList> argAttrs = {},
                           llvm::ArrayRef<cir::NamedAttribute> resAttrs = {},
                           cir::CallingConv callingConv = cir::CallingConv::C) {
    return createCallOp(loc, cir::SymbolRefAttr::get(callee),
                        callee.getFunctionType().getReturnType(), operands,
                        attrs, argAttrs, resAttrs, callingConv);
  }

  cir::CallOp
  createIndirectCallOp(cir::Location loc, cir::Value indirectTarget,
                       cir::FuncType funcType, cir::ValueRange operands,
                       llvm::ArrayRef<cir::NamedAttribute> attrs = {},
                       llvm::ArrayRef<cir::NamedAttrList> argAttrs = {},
                       llvm::ArrayRef<cir::NamedAttribute> resAttrs = {},
                       cir::CallingConv callingConv = cir::CallingConv::C) {
    llvm::SmallVector<cir::Value> resOperands{indirectTarget};
    resOperands.append(operands.begin(), operands.end());

    return createCallOp(loc, cir::SymbolRefAttr(), funcType.getReturnType(),
                        resOperands, attrs, argAttrs, resAttrs, callingConv);
  }

  cir::CallOp createCallOp(cir::Location loc, cir::SymbolRefAttr callee,
                           cir::ValueRange operands = cir::ValueRange(),
                           llvm::ArrayRef<cir::NamedAttribute> attrs = {},
                           llvm::ArrayRef<cir::NamedAttrList> argAttrs = {},
                           llvm::ArrayRef<cir::NamedAttribute> resAttrs = {}) {
    return createCallOp(loc, callee, cir::VoidType(), operands, attrs, argAttrs,
                        resAttrs);
  }

  //===--------------------------------------------------------------------===//
  // Cast/Conversion Operators
  //===--------------------------------------------------------------------===//

  cir::Value createCast(cir::Location loc, cir::CastKind kind, cir::Value src,
                        cir::Type newTy) {
    if (newTy == src.getType())
      return src;
    return cir::CastOp::create(*this, loc, newTy, kind, src);
  }

  cir::Value createCast(cir::CastKind kind, cir::Value src, cir::Type newTy) {
    if (newTy == src.getType())
      return src;
    return createCast(src.getLoc(), kind, src, newTy);
  }

  // Creates a cast from bool or int to an integer type.
  cir::Value createBoolIntToIntCast(cir::Value src, cir::Type newTy) {
    if (newTy == src.getType())
      return src;
    if (src.getType() == getBoolTy())
      return createBoolToInt(src, newTy);
    return createIntCast(src, newTy);
  }

  cir::Value createIntCast(cir::Value src, cir::Type newTy) {
    return createCast(cir::CastKind::integral, src, newTy);
  }

  cir::Value createBuiltinIntCast(cir::Location loc, cir::Value src,
                                  cir::Type newTy) {
    return cir::BuiltinIntCastOp::create(*this, loc, newTy, src);
  }

  cir::Value createBuiltinIntCast(cir::Value src, cir::Type newTy) {
    return createBuiltinIntCast(src.getLoc(), src, newTy);
  }

  // Casts \p src to the builtin integer type with the same width as
  // its own CIR integer type.
  cir::Value createBuiltinIntCast(cir::Location loc, cir::Value src) {
    auto cirIntTy = cir::cast<cir::IntType>(src.getType());
    return createBuiltinIntCast(loc, src, getIntegerType(cirIntTy.getWidth()));
  }

  cir::Value createIntToPtr(cir::Value src, cir::Type newTy) {
    return createCast(cir::CastKind::int_to_ptr, src, newTy);
  }

  cir::Value createPtrToInt(cir::Value src, cir::Type newTy) {
    return createCast(cir::CastKind::ptr_to_int, src, newTy);
  }

  cir::Value createPtrToBoolCast(cir::Value v) {
    return createCast(cir::CastKind::ptr_to_bool, v, getBoolTy());
  }

  cir::Value createBoolToInt(cir::Value src, cir::Type newTy) {
    return createCast(cir::CastKind::bool_to_int, src, newTy);
  }

  cir::Value createBitcast(cir::Value src, cir::Type newTy) {
    return createCast(cir::CastKind::bitcast, src, newTy);
  }

  cir::Value createBitcast(cir::Location loc, cir::Value src, cir::Type newTy) {
    return createCast(loc, cir::CastKind::bitcast, src, newTy);
  }

  cir::Value createPtrBitcast(cir::Value src, cir::Type newPointeeTy) {
    assert(cir::isa<cir::PointerType>(src.getType()) && "expected ptr src");
    cir::PointerType srcPtrTy = cir::cast<cir::PointerType>(src.getType());
    return createBitcast(src,
                         getPointerTo(newPointeeTy, srcPtrTy.getAddrSpace()));
  }

  cir::Value createPtrIsNull(cir::Value ptr) {
    cir::Value nullPtr = getNullPtr(ptr.getType(), ptr.getLoc());
    return createCompare(ptr.getLoc(), cir::CmpOpKind::eq, ptr, nullPtr);
  }

  cir::Value createPtrIsNotNull(cir::Value ptr) {
    cir::Value nullPtr = getNullPtr(ptr.getType(), ptr.getLoc());
    return createCompare(ptr.getLoc(), cir::CmpOpKind::ne, ptr, nullPtr);
  }

  cir::Value createAddrSpaceCast(cir::Location loc, cir::Value src,
                                 cir::Type newTy) {
    return createCast(loc, cir::CastKind::address_space, src, newTy);
  }

  cir::Value createAddrSpaceCast(cir::Value src, cir::Type newTy) {
    return createAddrSpaceCast(src.getLoc(), src, newTy);
  }

  //===--------------------------------------------------------------------===//
  // Other Instructions
  //===--------------------------------------------------------------------===//

  cir::Value createExtractElement(cir::Location loc, cir::Value vec,
                                  cir::IntType idxTy, uint64_t idx) {
    assert(idxTy.isFundamental() &&
           "vector index must have a fundamental integer type");
    cir::Value idxVal =
        getConstAPInt(loc, idxTy, llvm::APInt(idxTy.getWidth(), idx));
    return cir::VecExtractOp::create(*this, loc, vec, idxVal);
  }

  cir::Value createExtractElement(cir::Location loc, cir::Value vec,
                                  cir::Value idx) {
    return cir::VecExtractOp::create(*this, loc, vec, idx);
  }

  cir::Value createInsertElement(cir::Location loc, cir::Value vec,
                                 cir::Value newElt, cir::IntType idxTy,
                                 uint64_t idx) {
    assert(idxTy.isFundamental() &&
           "vector index must have a fundamental integer type");
    cir::Value idxVal =
        getConstAPInt(loc, idxTy, llvm::APInt(idxTy.getWidth(), idx));
    return cir::VecInsertOp::create(*this, loc, vec, newElt, idxVal);
  }

  cir::Value createInsertElement(cir::Location loc, cir::Value vec,
                                 cir::Value newElt, cir::Value idx) {
    return cir::VecInsertOp::create(*this, loc, vec, newElt, idx);
  }

  cir::SignBitOp createSignBit(cir::Location loc, cir::Value val) {
    auto resTy = cir::BoolType::get(getContext());
    return cir::SignBitOp::create(*this, loc, resTy, val);
  }

  //===--------------------------------------------------------------------===//
  // Binary Operators
  //===--------------------------------------------------------------------===//

  cir::Value createLowBitsSet(cir::Location loc, unsigned size, unsigned bits) {
    llvm::APInt val = llvm::APInt::getLowBitsSet(size, bits);
    auto type = cir::IntType::get(getContext(), size, /*isSigned=*/false);
    return getConstAPInt(loc, type, val);
  }

  cir::Value createAnd(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::AndOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createOr(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::OrOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createSelect(cir::Location loc, cir::Value condition,
                          cir::Value trueValue, cir::Value falseValue) {
    assert(trueValue.getType() == falseValue.getType() &&
           "trueValue and falseValue should have the same type");
    return cir::SelectOp::create(*this, loc, trueValue.getType(), condition,
                                 trueValue, falseValue);
  }

  cir::Value createLogicalAnd(cir::Location loc, cir::Value lhs,
                              cir::Value rhs) {
    return createSelect(loc, lhs, rhs, getBool(false, loc));
  }

  cir::Value createLogicalOr(cir::Location loc, cir::Value lhs,
                             cir::Value rhs) {
    return createSelect(loc, lhs, getBool(true, loc), rhs);
  }

  cir::Value createMul(cir::Location loc, cir::Value lhs, cir::Value rhs,
                       OverflowFlags flags = OverflowFlags::None) {
    return cir::MulOp::create(*this, loc, lhs, rhs, flags);
  }
  cir::Value createNSWMul(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createMul(loc, lhs, rhs, OverflowFlags::NoSignedWrap);
  }
  cir::Value createNUWAMul(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createMul(loc, lhs, rhs, OverflowFlags::NoUnsignedWrap);
  }

  cir::Value createAddSat(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::AddSatOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createSubSat(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::SubSatOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createSub(cir::Location loc, cir::Value lhs, cir::Value rhs,
                       OverflowFlags flags = OverflowFlags::None) {
    return cir::SubOp::create(*this, loc, lhs, rhs, flags);
  }

  cir::Value createNSWSub(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createSub(loc, lhs, rhs, OverflowFlags::NoSignedWrap);
  }

  cir::Value createNUWSub(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createSub(loc, lhs, rhs, OverflowFlags::NoUnsignedWrap);
  }

  cir::Value createAdd(cir::Location loc, cir::Value lhs, cir::Value rhs,
                       OverflowFlags flags = OverflowFlags::None) {
    return cir::AddOp::create(*this, loc, lhs, rhs, flags);
  }

  cir::Value createNSWAdd(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createAdd(loc, lhs, rhs, OverflowFlags::NoSignedWrap);
  }

  cir::Value createNUWAdd(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createAdd(loc, lhs, rhs, OverflowFlags::NoUnsignedWrap);
  }

  cir::Value createDiv(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::DivOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createRem(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::RemOp::create(*this, loc, lhs, rhs);
  }

  template <typename OpTy>
  cir::Value createFPBinOp(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    assert(!cir::MissingFeatures::metaDataNode());
    return OpTy::create(*this, loc, lhs, rhs, getConstrainedFPAttr(),
                        getFastMathFlagsOrNone());
  }

  cir::Value createFAdd(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createFPBinOp<cir::FAddOp>(loc, lhs, rhs);
  }

  cir::Value createFSub(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createFPBinOp<cir::FSubOp>(loc, lhs, rhs);
  }

  cir::Value createFMul(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createFPBinOp<cir::FMulOp>(loc, lhs, rhs);
  }

  cir::Value createFDiv(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createFPBinOp<cir::FDivOp>(loc, lhs, rhs);
  }

  cir::Value createFRem(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return createFPBinOp<cir::FRemOp>(loc, lhs, rhs);
  }

  cir::Value createFNeg(cir::Location loc, cir::Value operand) {
    assert(cir::isFPOrVectorOfFPType(operand.getType()) &&
           "expected floating-point or vector-of-float type");
    assert(!cir::MissingFeatures::metaDataNode());
    // fneg does not raise FP exceptions or depend on the rounding mode, so it
    // never carries an fenv attribute.
    return cir::FNegOp::create(*this, loc, operand, getFastMathFlagsOrNone());
  }

  cir::Value createXor(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::XorOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createMax(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::MaxOp::create(*this, loc, lhs, rhs);
  }

  cir::Value createMin(cir::Location loc, cir::Value lhs, cir::Value rhs) {
    return cir::MinOp::create(*this, loc, lhs, rhs);
  }

  cir::CmpOp createCompare(cir::Location loc, cir::CmpOpKind kind,
                           cir::Value lhs, cir::Value rhs) {
    cir::FenvAttr fenv;
    if (cir::isAnyFloatingPointType(lhs.getType()))
      fenv = getConstrainedFPAttr();
    return cir::CmpOp::create(*this, loc, kind, lhs, rhs, fenv);
  }

  cir::FCmpOp createFCompare(cir::Location loc, cir::FCmpOpKind kind,
                             cir::Value lhs, cir::Value rhs,
                             bool signaling = false) {
    cir::FenvAttr fenv;
    fenv = getConstrainedFPAttr();
    return cir::FCmpOp::create(*this, loc, kind, lhs, rhs, signaling, fenv);
  }

  // Compares \p lhs and \p rhs element-wise.  Each result element is a
  // signed integer of the operand element's bit width.
  cir::VecCmpOp createVecCompare(cir::Location loc, cir::CmpOpKind kind,
                                 cir::Value lhs, cir::Value rhs) {
    VectorType vecCast = cir::cast<VectorType>(lhs.getType());
    cir::Type elemTy = vecCast.getElementType();
    IntType integralTy = getSIntNTy(getCIRIntOrFloatBitWidth(elemTy));
    return createVecCompare(
        loc,
        cir::VectorType::get(integralTy, vecCast.getSize(), vecCast.getKind()),
        kind, lhs, rhs);
  }

  // Compares \p lhs and \p rhs element-wise, producing \p resultTy, which
  // must be a vector of integers or bools with as many elements as \p lhs.
  // The result element width can then differ from the operand element's
  // bit width.
  cir::VecCmpOp createVecCompare(cir::Location loc, VectorType resultTy,
                                 cir::CmpOpKind kind, cir::Value lhs,
                                 cir::Value rhs) {
    assert(cir::cast<VectorType>(lhs.getType()).getSize() ==
               resultTy.getSize() &&
           cir::isIntOrBoolType(resultTy.getElementType()) &&
           "vector compare result must be an int or bool vector of the "
           "operand length");
    return cir::VecCmpOp::create(*this, loc, resultTy, kind, lhs, rhs);
  }

  // Compares \p lhs and \p rhs element-wise.  Each result element is a
  // signed integer of the operand element's bit width.  That is not the
  // result an FP80 element needs, so an FP80 compare names its result type
  // with the overload below.
  cir::VecFCmpOp createVecFCompare(cir::Location loc, cir::FCmpOpKind kind,
                                   cir::Value lhs, cir::Value rhs,
                                   bool signaling = false) {
    VectorType vecCast = cir::cast<VectorType>(lhs.getType());
    cir::Type elemTy = vecCast.getElementType();
    assert(!(cir::isa<cir::FPTypeInterface>(elemTy) &&
             &cir::cast<cir::FPTypeInterface>(elemTy).getFloatSemantics() ==
                 &llvm::APFloat::x87DoubleExtended()) &&
           "an FP80 vector compare must name its result type");
    IntType integralTy = getSIntNTy(getCIRIntOrFloatBitWidth(elemTy));
    auto resTy =
        cir::VectorType::get(integralTy, vecCast.getSize(), vecCast.getKind());
    return cir::VecFCmpOp::create(*this, loc, resTy, kind, lhs, rhs, signaling,
                                  getConstrainedFPAttr());
  }

  // Compares \p lhs and \p rhs element-wise, producing \p resultTy, which
  // must be a vector of integers or bools with as many elements as \p lhs.
  // The result element width can then differ from the operand element's
  // bit width, as for FP80, whose result elements are 128 bits.
  cir::VecFCmpOp createVecFCompare(cir::Location loc, VectorType resultTy,
                                   cir::FCmpOpKind kind, cir::Value lhs,
                                   cir::Value rhs, bool signaling = false) {
    assert(cir::cast<VectorType>(lhs.getType()).getSize() ==
               resultTy.getSize() &&
           cir::isIntOrBoolType(resultTy.getElementType()) &&
           "vector compare result must be an int or bool vector of the "
           "operand length");
    return cir::VecFCmpOp::create(*this, loc, resultTy, kind, lhs, rhs,
                                  signaling, getConstrainedFPAttr());
  }

  cir::Value createIsNaN(cir::Location loc, cir::Value operand) {
    return createFCompare(loc, cir::FCmpOpKind::uno, operand, operand);
  }

  cir::Value createShift(cir::Location loc, cir::Value lhs, cir::Value rhs,
                         bool isShiftLeft) {
    return cir::ShiftOp::create(*this, loc, lhs.getType(), lhs, rhs,
                                isShiftLeft);
  }

  cir::Value createShift(cir::Location loc, cir::Value lhs,
                         const llvm::APInt &rhs, bool isShiftLeft) {
    return createShift(loc, lhs, getConstAPInt(loc, lhs.getType(), rhs),
                       isShiftLeft);
  }

  cir::Value createShift(cir::Location loc, cir::Value lhs, unsigned bits,
                         bool isShiftLeft) {
    auto width = cir::dyn_cast<cir::IntType>(lhs.getType()).getWidth();
    auto shift = llvm::APInt(width, bits);
    return createShift(loc, lhs, shift, isShiftLeft);
  }

  cir::Value createShiftLeft(cir::Location loc, cir::Value lhs, unsigned bits) {
    return createShift(loc, lhs, bits, true);
  }

  cir::Value createShiftRight(cir::Location loc, cir::Value lhs,
                              unsigned bits) {
    return createShift(loc, lhs, bits, false);
  }

  cir::Value createShiftLeft(cir::Location loc, cir::Value lhs,
                             cir::Value rhs) {
    return createShift(loc, lhs, rhs, true);
  }

  cir::Value createShiftRight(cir::Location loc, cir::Value lhs,
                              cir::Value rhs) {
    return createShift(loc, lhs, rhs, false);
  }

  // Returns `void (T...)` as a cir::FuncType.
  cir::FuncType getVoidFnTy(cir::TypeRange argTypes = {}) {
    return cir::FuncType::get(llvm::to_vector(argTypes), getVoidTy());
  }

  // Returns `void (*)(T...)` as a cir::PointerType.
  cir::PointerType getVoidFnPtrTy(cir::TypeRange argTypes = {}) {
    return getPointerTo(getVoidFnTy(argTypes));
  }

  //
  // Block handling helpers
  // ----------------------
  //
  static OpBuilder::InsertPoint getBestAllocaInsertPoint(cir::Block *block) {
    auto last =
        std::find_if(block->rbegin(), block->rend(), [](cir::Operation &op) {
          return cir::isa<cir::AllocaOp, cir::LabelOp>(&op);
        });

    if (last != block->rend())
      return OpBuilder::InsertPoint(block, ++cir::Block::iterator(&*last));
    return OpBuilder::InsertPoint(block, block->begin());
  };

  //
  // Alignment and size helpers
  //

  // Note that cir::IntegerType is used instead of cir::IntType here because we
  // don't need sign information for these to be useful, so keep it simple.

  static std::optional<uint64_t> alignmentOrNone(uint64_t alignment) {
    return alignment ? std::optional(alignment) : std::nullopt;
  }
  static std::optional<uint64_t> alignmentOrNone(clang::CharUnits alignment) {
    return alignmentOrNone(alignment.getQuantity());
  }
  static std::optional<uint64_t> alignmentOrNone(llvm::Align alignment) {
    return alignment.value();
  }

  // Materialize an alignment value as a CIR integer constant of the given
  // integer type.
  cir::ConstantOp getAlignment(cir::Location loc, cir::Type t,
                               clang::CharUnits alignment) {
    return getConstantInt(loc, t, alignment.getQuantity());
  }

  cir::IntegerAttr getSizeFromCharUnits(clang::CharUnits size) {
    return getI64IntegerAttr(size.getQuantity());
  }

  // Creates constant nullptr for pointer type ty.
  cir::ConstantOp getNullPtr(cir::Type ty, cir::Location loc) {
    assert(!cir::MissingFeatures::targetCodeGenInfoGetNullPointer());
    return cir::ConstantOp::create(*this, loc, getConstPtrAttr(ty, 0));
  }

  // Create a loop condition.
  cir::ConditionOp createCondition(cir::Value condition) {
    return cir::ConditionOp::create(*this, condition.getLoc(), condition);
  }

  // Create a yield operation.
  cir::YieldOp createYield(cir::Location loc, cir::ValueRange value = {}) {
    return cir::YieldOp::create(*this, loc, value);
  }

  struct GetMethodResults {
    cir::Value callee;
    cir::Value adjustedThis;
  };

  GetMethodResults createGetMethod(cir::Location loc, cir::Value method,
                                   cir::Value objectPtr) {
    // Build the callee function type.
    auto methodFuncTy =
        cir::cast<cir::MethodType>(method.getType()).getMemberFuncTy();
    auto methodFuncInputTypes = methodFuncTy.getInputs();

    auto objectPtrTy = cir::cast<cir::PointerType>(objectPtr.getType());
    cir::Type adjustedThisTy = getVoidPtrTy(objectPtrTy.getAddrSpace());

    llvm::SmallVector<cir::Type> calleeFuncInputTypes{adjustedThisTy};
    // The member function type's first parameter is the implicit 'this'
    // pointer.  The callee takes an adjusted void* receiver instead.
    if (methodFuncInputTypes.size() > 1)
      calleeFuncInputTypes.insert(calleeFuncInputTypes.end(),
                                  methodFuncInputTypes.begin() + 1,
                                  methodFuncInputTypes.end());
    cir::FuncType calleeFuncTy =
        methodFuncTy.clone(calleeFuncInputTypes, methodFuncTy.getReturnType());
    // TODO(cir): consider the address space of the callee.
    assert(!cir::MissingFeatures::addressSpace());
    cir::PointerType calleeTy = getPointerTo(calleeFuncTy);

    auto op = cir::GetMethodOp::create(*this, loc, calleeTy, adjustedThisTy,
                                       method, objectPtr,
                                       /*tbaa=*/cir::TBAATagAttr());
    return {op.getCallee(), op.getAdjustedThis()};
  }
};

} // namespace cir

#endif
