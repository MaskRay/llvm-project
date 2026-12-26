//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_CIR_CODEGEN_CIRGENBUILDER_H
#define LLVM_CLANG_LIB_CIR_CODEGEN_CIRGENBUILDER_H

#include "Address.h"
#include "CIRGenRecordLayout.h"
#include "CIRGenTypeCache.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/Support.h"
#include "clang/CIR/MissingFeatures.h"

#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/FPEnv.h"

namespace clang::CIRGen {

class CIRGenBuilderTy : public cir::CIRBaseBuilderTy {
  const CIRGenTypeCache &typeCache;

  llvm::StringMap<unsigned> recordNames;
  llvm::StringMap<unsigned> globalsVersioning;

public:
  CIRGenBuilderTy(cir::Context &cirContext, const CIRGenTypeCache &tc)
      : CIRBaseBuilderTy(cirContext), typeCache(tc) {}

  // Get a cir::ConstArrayAttr for a string literal.
  // Note: This is different from what is returned by
  // cir::Builder::getStringAttr() which is an cir::StringAttr.
  cir::Attribute getString(llvm::StringRef str, cir::Type eltTy,
                           std::optional<size_t> size,
                           bool ensureNullTerm = true) {
    size_t finalSize = size.value_or(str.size());

    size_t lastNonZeroPos = str.find_last_not_of('\0');
    // If the string is full of null bytes, emit a #cir.zero rather than
    // a #cir.const_array.
    if (lastNonZeroPos == llvm::StringRef::npos) {
      auto arrayTy = cir::ArrayType::get(eltTy, finalSize);
      return cir::ZeroAttr::get(arrayTy);
    }

    // We emit trailing zeros for all trailing zeros, so the null-terminator in
    // a constant is always in trailing zeros, and the null-terminator is
    // skipped in the CIR representation.
    size_t trailingZerosNum = finalSize - lastNonZeroPos - 1;
    auto truncatedArrayTy =
        cir::ArrayType::get(eltTy, finalSize - trailingZerosNum);
    auto strAttr =
        cir::StringAttr::get(str.drop_back(trailingZerosNum), truncatedArrayTy);

    // Most C strings are null terminated, so if we are ensuring there is one,
    // grow the array size by 1 to add a trailing zero if necessary. The 'auto'
    // calculation of trailing zeros (the difference between the provided string
    // and the type) will ensure we get the count correct.
    finalSize += (ensureNullTerm && trailingZerosNum == 0);

    auto fullArrayTy = cir::ArrayType::get(eltTy, finalSize);
    return cir::ConstArrayAttr::get(fullArrayTy, strAttr);
  }

  cir::ConstArrayAttr getConstArray(cir::Attribute attrs,
                                    cir::ArrayType arrayTy) const {
    return cir::ConstArrayAttr::get(arrayTy, attrs);
  }

  cir::Attribute getConstRecordOrZeroAttr(cir::ArrayAttr arrayAttr,
                                          cir::RecordType recordTy);

  cir::ConstRecordAttr getAnonConstRecord(cir::ArrayAttr arrayAttr) {
    llvm::SmallVector<cir::Type> members;
    for (auto &f : arrayAttr) {
      auto ta = cir::cast<cir::TypedAttr>(f);
      members.push_back(ta.getType());
    }

    auto sTy = getAnonRecordTy(members, /*packed=*/false,
                               cir::RecordType::getAllDataKinds(members));
    return cir::ConstRecordAttr::get(sTy, arrayAttr);
  }

  cir::TypeInfoAttr getTypeInfo(cir::ArrayAttr fieldsAttr) {
    cir::ConstRecordAttr anonRecord = getAnonConstRecord(fieldsAttr);
    return cir::TypeInfoAttr::get(anonRecord.getType(), fieldsAttr);
  }

  std::string getUniqueAnonRecordName() { return getUniqueRecordName("anon"); }

  std::string getUniqueRecordName(const std::string &baseName) {
    auto it = recordNames.find(baseName);
    if (it == recordNames.end()) {
      recordNames[baseName] = 0;
      return baseName;
    }

    return baseName + "." + std::to_string(recordNames[baseName]++);
  }

  cir::LongDoubleType getLongDoubleTy(const llvm::fltSemantics &format) const {
    if (&format == &llvm::APFloat::IEEEdouble())
      return cir::LongDoubleType::get(getContext(), typeCache.doubleTy);
    if (&format == &llvm::APFloat::x87DoubleExtended())
      return cir::LongDoubleType::get(getContext(), typeCache.fP80Ty);
    if (&format == &llvm::APFloat::IEEEquad())
      return cir::LongDoubleType::get(getContext(), typeCache.fP128Ty);
    if (&format == &llvm::APFloat::PPCDoubleDouble())
      llvm_unreachable("NYI: PPC double-double format for long double");
    llvm_unreachable("Unsupported format for long double");
  }

  cir::Type getPtrToVPtrType() {
    return getPointerTo(cir::VPtrType::get(getContext()));
  }

  cir::FuncType getFuncType(llvm::ArrayRef<cir::Type> params, cir::Type retTy,
                            bool isVarArg = false) {
    return cir::FuncType::get(params, retTy, isVarArg);
  }

  // Get a CIR record kind from a AST declaration tag.
  // Returns true if the tag kind represents a C++ class (as opposed to a
  // plain struct).
  static bool tagKindIsClass(const clang::TagTypeKind kind) {
    return kind == clang::TagTypeKind::Class;
  }

  // Returns true if the tag kind is a union.
  static bool tagKindIsUnion(const clang::TagTypeKind kind) {
    return kind == clang::TagTypeKind::Union;
  }

  // Get a CIR named record type.
  //
  // If a record already exists and is complete, but the client tries to fetch
  // it with a different set of attributes, this method will crash.
  cir::RecordType getCompleteNamedRecordType(
      llvm::ArrayRef<cir::Type> members, bool packed, llvm::StringRef name,
      llvm::ArrayRef<cir::RecordMemberKind> memberKinds) {
    const auto nameAttr = getStringAttr(name);
    assert(!cir::MissingFeatures::astRecordDeclAttr());

    // Always a struct at this call site, never a class or a union.
    auto type = cir::StructType::get(getContext(), members, nameAttr, packed,
                                     /*is_class=*/false, memberKinds);

    // If we found an existing type, verify that either it is incomplete or
    // it matches the requested attributes.
    assert(!type.isIncomplete() ||
           (type.getMembers() == members && type.getPacked() == packed));

    // Complete an incomplete record or ensure the existing complete record
    // matches the requested attributes.
    type.complete(members, packed, memberKinds);

    return type;
  }

  // Get an incomplete CIR record type. If we have a complete record
  // declaration, we may create an incomplete type and then add the
  // members, so \p rd here may be complete.
  cir::RecordType getIncompleteRecordTy(llvm::StringRef name,
                                        const clang::RecordDecl *rd) {
    const cir::StringAttr nameAttr = getStringAttr(name);
    if (rd && tagKindIsUnion(rd->getTagKind()))
      return cir::UnionType::get(getContext(), nameAttr);
    bool is_class = rd && tagKindIsClass(rd->getTagKind());
    return cir::StructType::get(getContext(), nameAttr, is_class);
  }

  //
  // Operation creation helpers
  // --------------------------
  //
  using CIRBaseBuilderTy::createCopy;
  using CIRBaseBuilderTy::createLoad;
  cir::CopyOp createCopy(Address dst, Address src, bool isVolatile = false,
                         bool skipTailPadding = false) {
    cir::CopyOp op = createCopy(dst.getPointer(), src.getPointer(), isVolatile,
                                skipTailPadding);
    op.setDstAlignment(alignmentOrNone(dst.getAlignment()));
    op.setSrcAlignment(alignmentOrNone(src.getAlignment()));
    return op;
  }

  cir::MemCpyOp createMemCpy(cir::Location loc, Address dst, Address src,
                             cir::Value len) {
    return cir::MemCpyOp::create(*this, loc, dst.getPointer(), src.getPointer(),
                                 len, alignmentOrNone(dst.getAlignment()),
                                 alignmentOrNone(src.getAlignment()));
  }

  cir::MemMoveOp createMemMove(cir::Location loc, Address dst, Address src,
                               cir::Value len) {
    return cir::MemMoveOp::create(*this, loc, dst.getPointer(),
                                  src.getPointer(), len,
                                  alignmentOrNone(dst.getAlignment()),
                                  alignmentOrNone(src.getAlignment()));
  }

  cir::MemSetOp createMemSet(cir::Location loc, cir::Value dst, cir::Value val,
                             cir::Value len) {
    assert(val.getType(*this) == getUInt8Ty());
    return cir::MemSetOp::create(*this, loc, dst, {}, val, len);
  }

  cir::MemSetOp createMemSet(cir::Location loc, Address dst, cir::Value val,
                             cir::Value len) {
    assert(val.getType(*this) == getUInt8Ty());
    return cir::MemSetOp::create(*this, loc, dst.getPointer(),
                                 alignmentOrNone(dst.getAlignment()), val, len);
  }
  // ---------------------------

  cir::DataMemberAttr getDataMemberAttr(cir::DataMemberType ty,
                                        llvm::ArrayRef<int32_t> path) {
    return cir::DataMemberAttr::get(ty, path);
  }

  cir::DataMemberAttr getNullDataMemberAttr(cir::DataMemberType ty) {
    return cir::DataMemberAttr::get(ty);
  }

  // Return true if the value is a null constant such as null pointer, (+0.0)
  // for floating-point or zero initializer
  bool isNullValue(cir::Attribute attr) const {
    if (cir::isa<cir::ZeroAttr>(attr))
      return true;

    if (const auto ptrVal = cir::dyn_cast<cir::ConstPtrAttr>(attr))
      return ptrVal.isNullValue();

    if (const auto intVal = cir::dyn_cast<cir::IntAttr>(attr))
      return intVal.isNullValue();

    if (const auto boolVal = cir::dyn_cast<cir::BoolAttr>(attr))
      return !boolVal.getValue();

    if (auto fpAttr = cir::dyn_cast<cir::FPAttr>(attr)) {
      auto fpVal = fpAttr.getValue();
      bool ignored;
      llvm::APFloat fv(+0.0);
      fv.convert(fpVal.getSemantics(), llvm::APFloat::rmNearestTiesToEven,
                 &ignored);
      return fv.bitwiseIsEqual(fpVal);
    }
    if (const auto recordVal = cir::dyn_cast<cir::ConstRecordAttr>(attr)) {
      for (const auto elt : recordVal.getMembers()) {
        // FIXME(cir): the record's ID should not be considered a member.
        if (cir::isa<cir::StringAttr>(elt))
          continue;
        if (!isNullValue(elt))
          return false;
      }
      return true;
    }

    if (const auto arrayVal = cir::dyn_cast<cir::ConstArrayAttr>(attr)) {
      if (cir::isa<cir::StringAttr>(arrayVal.getElts()))
        return false;

      return llvm::all_of(
          cir::cast<cir::ArrayAttr>(arrayVal.getElts()),
          [&](const cir::Attribute &elt) { return isNullValue(elt); });
    }
    return false;
  }

  //
  // Type helpers
  // ------------
  //
  cir::IntType getUIntNTy(int n) {
    switch (n) {
    case 8:
      return getUInt8Ty();
    case 16:
      return getUInt16Ty();
    case 32:
      return getUInt32Ty();
    case 64:
      return getUInt64Ty();
    default:
      return cir::IntType::get(getContext(), n, false);
    }
  }

  cir::IntType getSIntNTy(int n) {
    switch (n) {
    case 8:
      return getSInt8Ty();
    case 16:
      return getSInt16Ty();
    case 32:
      return getSInt32Ty();
    case 64:
      return getSInt64Ty();
    default:
      return cir::IntType::get(getContext(), n, true);
    }
  }

  cir::VoidType getVoidTy() { return typeCache.voidTy; }

  cir::IntType getBoolMemoryTy() { return getUInt8Ty(); }

  cir::IntType getSInt8Ty() { return typeCache.sInt8Ty; }
  cir::IntType getSInt16Ty() { return typeCache.sInt16Ty; }
  cir::IntType getSInt32Ty() { return typeCache.sInt32Ty; }
  cir::IntType getSInt64Ty() { return typeCache.sInt64Ty; }

  cir::IntType getUInt8Ty() { return typeCache.uInt8Ty; }
  cir::IntType getUInt16Ty() { return typeCache.uInt16Ty; }
  cir::IntType getUInt32Ty() { return typeCache.uInt32Ty; }
  cir::IntType getUInt64Ty() { return typeCache.uInt64Ty; }

  cir::FP16Type getFp16Ty() { return typeCache.fP16Ty; }
  cir::BF16Type getBfloat16Ty() { return typeCache.bFloat16Ty; }
  cir::SingleType getSingleTy() { return typeCache.floatTy; }
  cir::DoubleType getDoubleTy() { return typeCache.doubleTy; }
  cir::MFloat8Type getMFloat8Ty() { return typeCache.mFloat8Ty; }

  cir::ConstantOp getConstInt(cir::Location loc, llvm::APSInt intVal);

  cir::ConstantOp getConstInt(cir::Location loc, llvm::APInt intVal,
                              bool isUnsigned = true);

  cir::ConstantOp getConstInt(cir::Location loc, cir::Type t, uint64_t c);

  cir::ConstantOp getConstFP(cir::Location loc, cir::Type t,
                             llvm::APFloat fpVal);

  bool isInt8Ty(cir::Type i) {
    return i == typeCache.uInt8Ty || i == typeCache.sInt8Ty;
  }
  bool isInt16Ty(cir::Type i) {
    return i == typeCache.uInt16Ty || i == typeCache.sInt16Ty;
  }
  bool isInt32Ty(cir::Type i) {
    return i == typeCache.uInt32Ty || i == typeCache.sInt32Ty;
  }
  bool isInt64Ty(cir::Type i) {
    return i == typeCache.uInt64Ty || i == typeCache.sInt64Ty;
  }
  bool isInt(cir::Type i) { return cir::isa<cir::IntType>(i); }

  cir::IntType getExtendedIntTy(cir::IntType ty, bool isSigned) {
    switch (ty.getWidth()) {
    case 8:
      return isSigned ? typeCache.sInt16Ty : typeCache.uInt16Ty;
    case 16:
      return isSigned ? typeCache.sInt32Ty : typeCache.uInt32Ty;
    case 32:
      return isSigned ? typeCache.sInt64Ty : typeCache.uInt64Ty;
    default:
      llvm_unreachable("NYI");
    }
  }

  cir::IntType getTruncatedIntTy(cir::IntType ty, bool isSigned) {
    switch (ty.getWidth()) {
    case 16:
      return isSigned ? typeCache.sInt8Ty : typeCache.uInt8Ty;
    case 32:
      return isSigned ? typeCache.sInt16Ty : typeCache.uInt16Ty;
    case 64:
      return isSigned ? typeCache.sInt32Ty : typeCache.uInt32Ty;
    default:
      llvm_unreachable("NYI");
    }
  }

  cir::VectorType
  getExtendedOrTruncatedElementVectorType(cir::VectorType vt, bool isExtended,
                                          bool isSigned = false) {
    auto elementTy = cir::dyn_cast_or_null<cir::IntType>(vt.getElementType());
    assert(elementTy && "expected int vector");
    return cir::VectorType::get(isExtended
                                    ? getExtendedIntTy(elementTy, isSigned)
                                    : getTruncatedIntTy(elementTy, isSigned),
                                vt.getSize(), vt.getKind());
  }

  // Fetch the type representing a pointer to unsigned int8 values.
  cir::PointerType getUInt8PtrTy() { return typeCache.uInt8PtrTy; }

  // Get a CIR anonymous struct type.
  cir::StructType
  getAnonRecordTy(llvm::ArrayRef<cir::Type> members, bool packed,
                  llvm::ArrayRef<cir::RecordMemberKind> memberKinds) {
    assert(!cir::MissingFeatures::astRecordDeclAttr());
    return cir::StructType::get(getContext(), members, packed,
                                /*is_class=*/false, memberKinds);
  }

  //===--------------------------------------------------------------------===//
  // Constant creation helpers
  //===--------------------------------------------------------------------===//
  cir::ConstantOp getSInt32(int32_t c, cir::Location loc) {
    return getConstantInt(loc, getSInt32Ty(), c);
  }
  cir::ConstantOp getUInt32(uint32_t c, cir::Location loc) {
    return getConstantInt(loc, getUInt32Ty(), c);
  }
  cir::ConstantOp getSInt64(uint64_t c, cir::Location loc) {
    return getConstantInt(loc, getSInt64Ty(), c);
  }
  cir::ConstantOp getUInt64(uint64_t c, cir::Location loc) {
    return getConstantInt(loc, getUInt64Ty(), c);
  }

  cir::ConstantOp getZero(cir::Location loc, cir::Type ty) {
    // TODO: dispatch creation for primitive types.
    assert((cir::isa<cir::RecordType>(ty) || cir::isa<cir::ArrayType>(ty) ||
            cir::isa<cir::VectorType>(ty)) &&
           "NYI for other types");
    return cir::ConstantOp::create(*this, loc, cir::ZeroAttr::get(ty));
  }

  //===--------------------------------------------------------------------===//
  // UnaryOp creation helpers
  //===--------------------------------------------------------------------===//
  cir::Value createNeg(cir::Location loc, cir::Value value, bool nsw = false) {

    if (auto intTy = cir::dyn_cast<cir::IntType>(value.getType(*this))) {
      // Source is a unsigned integer: first cast it to signed.
      if (intTy.isUnsigned())
        value = createIntCast(value, getSIntNTy(intTy.getWidth()));
      return createMinus(loc, value, nsw);
    }

    llvm_unreachable("negation for the given type is NYI");
  }

  //===--------------------------------------------------------------------===//
  // CastOp creation helpers
  //===--------------------------------------------------------------------===//

  // TODO: split this to createFPExt/createFPTrunc when we have dedicated cast
  // operations.
  cir::Value createFloatingCast(cir::Value v, cir::Type destType) {
    return cir::CastOp::create(*this, v.getLoc(*this), destType,
                               cir::CastKind::floating, v,
                               getConstrainedFPAttr());
  }

  cir::Value createDynCast(cir::Location loc, cir::Value src,
                           cir::PointerType destType, bool isRefCast,
                           cir::DynamicCastInfoAttr info) {
    auto castKind =
        isRefCast ? cir::DynamicCastKind::Ref : cir::DynamicCastKind::Ptr;
    return cir::DynamicCastOp::create(*this, loc, destType, castKind, src, info,
                                      /*tbaa=*/cir::TBAATagAttr());
  }

  cir::Value createDynCastToVoid(cir::Location loc, cir::Value src) {
    auto srcPtrTy = cir::cast<cir::PointerType>(src.getType(*this));
    cir::PointerType destTy = getVoidPtrTy(srcPtrTy.getAddrSpace());
    return cir::DynamicCastOp::create(*this, loc, destTy,
                                      cir::DynamicCastKind::Ptr, src,
                                      cir::DynamicCastInfoAttr{},
                                      /*tbaa=*/cir::TBAATagAttr());
  }

  //===--------------------------------------------------------------------===//
  // Address creation helpers
  //===--------------------------------------------------------------------===//
  Address createBaseClassAddr(cir::Location loc, Address addr,
                              cir::Type destType, unsigned offset,
                              bool assumeNotNull) {
    if (destType == addr.getElementType())
      return addr;

    auto ptrTy = getPointerTo(destType, addr.getAddressSpace(*this));
    auto baseAddr = cir::BaseClassAddrOp::create(
        *this, loc, ptrTy, addr.getPointer(), offset, assumeNotNull);
    return Address(baseAddr, destType, addr.getAlignment());
  }

  Address createDerivedClassAddr(cir::Location loc, Address addr,
                                 cir::Type destType, unsigned offset,
                                 bool assumeNotNull) {
    if (destType == addr.getElementType())
      return addr;

    cir::PointerType ptrTy =
        getPointerTo(destType, addr.getAddressSpace(*this));
    auto derivedAddr = cir::DerivedClassAddrOp::create(
        *this, loc, ptrTy, addr.getPointer(), offset, assumeNotNull);
    return Address(derivedAddr, destType, addr.getAlignment());
  }

  //===--------------------------------------------------------------------===//
  // Virtual Address creation helpers
  //===--------------------------------------------------------------------===//
  cir::Value createVTTAddrPoint(cir::Location loc, cir::Type retTy,
                                cir::Value addr, uint64_t offset) {
    return cir::VTTAddrPointOp::create(*this, loc, retTy, cir::SymbolRefAttr{},
                                       addr, offset);
  }

  cir::Value createVTTAddrPoint(cir::Location loc, cir::Type retTy,
                                cir::SymbolRefAttr sym, uint64_t offset) {
    return cir::VTTAddrPointOp::create(*this, loc, retTy, sym, cir::Value{},
                                       offset);
  }

  //===--------------------------------------------------------------------===//
  // Other creation helpers
  //===--------------------------------------------------------------------===//
  cir::IsFPClassOp createIsFPClass(cir::Location loc, cir::Value src,
                                   cir::FPClassTest flags) {
    // FPClassTest occupies bits 0-9 (fcAllFlags).  Sema rejects an
    // out-of-range __builtin_isfpclass mask, so any extra bit here is an
    // internal error; assert and mask it off so lowering stays well-formed.
    uint32_t raw = static_cast<uint32_t>(flags);
    uint32_t all = static_cast<uint32_t>(cir::FPClassTest::All);
    assert((raw & ~all) == 0 && "FPClassTest mask has bits outside 0-9");
    flags = static_cast<cir::FPClassTest>(raw & all);
    return cir::IsFPClassOp::create(*this, loc, src, flags);
  }

  // Cast the element type of the given address to a different type,
  // preserving information like the alignment.
  Address createElementBitCast(cir::Location loc, Address addr,
                               cir::Type destType) {
    if (destType == addr.getElementType())
      return addr;

    auto srcPtrTy =
        cir::cast<cir::PointerType>(addr.getPointer().getType(*this));
    auto ptrTy = getPointerTo(destType, srcPtrTy.getAddrSpace());
    return Address(createBitcast(loc, addr.getPointer(), ptrTy), destType,
                   addr.getAlignment());
  }

  cir::LoadOp createLoad(cir::Location loc, Address addr,
                         bool isVolatile = false, bool isNontemporal = false) {
    return CIRBaseBuilderTy::createLoad(loc, addr.getPointer(), isVolatile,
                                        addr.getAlignment().getQuantity(),
                                        isNontemporal);
  }

  cir::LoadOp createAlignedLoad(cir::Location loc, cir::Type ty, cir::Value ptr,
                                llvm::MaybeAlign align) {
    if (ty != cir::cast<cir::PointerType>(ptr.getType(*this)).getPointee())
      ptr = createPtrBitcast(ptr, ty);
    return CIRBaseBuilderTy::createLoad(loc, ptr, /*isVolatile=*/false,
                                        align ? align->value() : 0);
  }

  cir::LoadOp
  createAlignedLoad(cir::Location loc, cir::Type ty, cir::Value ptr,
                    clang::CharUnits align = clang::CharUnits::One()) {
    return createAlignedLoad(loc, ty, ptr, align.getAsAlign());
  }

  cir::StoreOp createStore(cir::Location loc, cir::Value val, Address dst,
                           bool isVolatile = false, bool isNontemporal = false,
                           std::optional<uint64_t> align = {},
                           std::optional<cir::SyncScopeKind> scope = {},
                           std::optional<cir::MemOrder> order = {}) {
    if (!align)
      align = alignmentOrNone(dst.getAlignment());
    return CIRBaseBuilderTy::createStore(loc, val, dst.getPointer(), isVolatile,
                                         isNontemporal, align, scope, order);
  }

  // Create a cir.complex.real_ptr operation that derives a pointer to the real
  // part of the complex value pointed to by the specified pointer value.
  cir::Value createComplexRealPtr(cir::Location loc, cir::Value value) {
    auto srcPtrTy = cir::cast<cir::PointerType>(value.getType(*this));
    auto srcComplexTy = cir::cast<cir::ComplexType>(srcPtrTy.getPointee());
    return cir::ComplexRealPtrOp::create(
        *this, loc, getPointerTo(srcComplexTy.getElementType()), value);
  }

  Address createComplexRealPtr(cir::Location loc, Address addr) {
    return Address{*this, createComplexRealPtr(loc, addr.getPointer()),
                   addr.getAlignment()};
  }

  // Create a cir.complex.imag_ptr operation that derives a pointer to the
  // imaginary part of the complex value pointed to by the specified pointer
  // value.
  cir::Value createComplexImagPtr(cir::Location loc, cir::Value value) {
    auto srcPtrTy = cir::cast<cir::PointerType>(value.getType(*this));
    auto srcComplexTy = cir::cast<cir::ComplexType>(srcPtrTy.getPointee());
    return cir::ComplexImagPtrOp::create(
        *this, loc, getPointerTo(srcComplexTy.getElementType()), value);
  }

  Address createComplexImagPtr(cir::Location loc, Address addr) {
    return Address{*this, createComplexImagPtr(loc, addr.getPointer()),
                   addr.getAlignment()};
  }

  using CIRBaseBuilderTy::createGetMember;
  Address createGetMember(cir::Location loc, Address base, llvm::StringRef name,
                          unsigned index, const cir::DataLayout &layout) {
    auto recordTy = cir::cast<cir::RecordType>(base.getElementType());

    assert(index < recordTy.getMembers().size() &&
           "member index out of bounds");
    cir::Type memberTy = recordTy.getMembers()[index];
    cir::Type memberPtrTy = getPointerTo(memberTy, base.getAddressSpace(*this));

    auto memberOffset =
        CharUnits::fromQuantity(recordTy.getElementOffset(layout, index));

    cir::Value memberPtr =
        createGetMember(loc, memberPtrTy, base.getBasePointer(), name, index);
    return Address(memberPtr, memberTy,
                   base.getAlignment().alignmentAtOffset(memberOffset),
                   base.isKnownNonNull());
  }

  cir::GetRuntimeMemberOp createGetIndirectMember(cir::Location loc,
                                                  cir::Value objectPtr,
                                                  cir::Value memberPtr) {
    auto memberPtrTy = cir::cast<cir::DataMemberType>(memberPtr.getType(*this));
    auto objectPtrTy = cir::cast<cir::PointerType>(objectPtr.getType(*this));

    // The member lives in the same address space as the object.
    cir::PointerType resultTy =
        getPointerTo(memberPtrTy.getMemberTy(), objectPtrTy.getAddrSpace());

    return cir::GetRuntimeMemberOp::create(*this, loc, resultTy, objectPtr,
                                           memberPtr);
  }

  // Create a cir.get_element or cir.ptr_stride operation to get access to an
  // array element.  \p idx is the index of the element to access,
  // \p shouldDecay is true if the result should decay to a pointer to the
  // element type.  \p flags are set on the emitted operation.
  cir::Value
  getArrayElement(cir::Location arrayLocBegin, cir::Location arrayLocEnd,
                  cir::Value arrayPtr, cir::Type eltTy, cir::Value idx,
                  bool shouldDecay,
                  cir::PtrOffsetFlags flags = cir::PtrOffsetFlags::None);

  // Returns a decayed pointer to the first element of the array
  // pointed to by \p arrayPtr.
  cir::Value maybeBuildArrayDecay(cir::Location loc, cir::Value arrayPtr,
                                  cir::Type eltTy);

  // Convert byte offset to sequence of high-level indices suitable for
  // GlobalViewAttr. Ideally we shouldn't deal with low-level offsets at all
  // but currently some parts of Clang AST, which we don't want to touch just
  // yet, return them.
  //
  // Returns false if the offset doesn't designate a subelement of \p ty, which
  // happens when it lands outside of the object or in the middle of a scalar
  // member. In that case \p indices is left in an unspecified state and the
  // caller must describe the address with a byte offset, using a
  // GlobalOffsetAttr, instead.
  [[nodiscard]] bool computeGlobalViewIndicesFromFlatOffset(
      int64_t offset, cir::Type ty, const cir::DataLayout &layout,
      llvm::SmallVectorImpl<int64_t> &indices);

  // Convert high-level indices (e.g. from GlobalViewAttr) to byte offset.
  uint64_t computeOffsetFromGlobalViewIndices(const cir::DataLayout &layout,
                                              cir::Type ty,
                                              llvm::ArrayRef<int64_t> indices);

  // Creates a versioned global variable. If the symbol is already taken, an ID
  // will be appended to the symbol. The returned global must always be queried
  // for its name so it can be referenced correctly.
  [[nodiscard]] cir::GlobalOp
  createVersionedGlobal(cir::Module module, cir::Location loc,
                        cir::StringRef name, cir::Type type, bool isConstant,
                        cir::GlobalLinkageKind linkage,
                        cir::ptr::MemorySpaceAttrInterface addrSpace = {}) {
    // Create a unique name if the given name is already taken.
    std::string uniqueName;
    if (unsigned version = globalsVersioning[name.str()]++)
      uniqueName = name.str() + "." + std::to_string(version);
    else
      uniqueName = name.str();

    return createGlobal(module, loc, uniqueName, type, isConstant, linkage,
                        addrSpace);
  }

  cir::StackSaveOp createStackSave(cir::Location loc, cir::Type ty) {
    return cir::StackSaveOp::create(*this, loc, ty);
  }

  cir::StackRestoreOp createStackRestore(cir::Location loc, cir::Value v) {
    return cir::StackRestoreOp::create(*this, loc, v);
  }

  cir::CmpThreeWayOp createThreeWayCmpTotalOrdering(
      cir::Location loc, cir::Value lhs, cir::Value rhs,
      const llvm::APSInt &ltRes, const llvm::APSInt &eqRes,
      const llvm::APSInt &gtRes, cir::CmpOrdering ordering) {
    assert(ltRes.getBitWidth() == eqRes.getBitWidth() &&
           ltRes.getBitWidth() == gtRes.getBitWidth() &&
           "the three comparison results must have the same bit width");
    assert((ordering == cir::CmpOrdering::Strong ||
            ordering == cir::CmpOrdering::Weak) &&
           "total ordering must be strong or weak");
    cir::IntType cmpResultTy = getSIntNTy(ltRes.getBitWidth());
    auto infoAttr = cir::CmpThreeWayInfoAttr::get(
        getContext(), ordering, ltRes.getSExtValue(), eqRes.getSExtValue(),
        gtRes.getSExtValue());
    return cir::CmpThreeWayOp::create(*this, loc, cmpResultTy, lhs, rhs,
                                      infoAttr);
  }

  cir::CmpThreeWayOp createThreeWayCmpPartialOrdering(
      cir::Location loc, cir::Value lhs, cir::Value rhs,
      const llvm::APSInt &ltRes, const llvm::APSInt &eqRes,
      const llvm::APSInt &gtRes, const llvm::APSInt &unorderedRes) {
    assert(ltRes.getBitWidth() == eqRes.getBitWidth() &&
           ltRes.getBitWidth() == gtRes.getBitWidth() &&
           ltRes.getBitWidth() == unorderedRes.getBitWidth() &&
           "the four comparison results must have the same bit width");
    cir::IntType cmpResultTy = getSIntNTy(ltRes.getBitWidth());
    auto infoAttr = cir::CmpThreeWayInfoAttr::get(
        getContext(), ltRes.getSExtValue(), eqRes.getSExtValue(),
        gtRes.getSExtValue(), unorderedRes.getSExtValue());
    return cir::CmpThreeWayOp::create(*this, loc, cmpResultTy, lhs, rhs,
                                      infoAttr);
  }

  cir::Value createSetBitfield(cir::Location loc, cir::Type resultType,
                               Address dstAddr, cir::Type storageType,
                               cir::Value src, const CIRGenBitFieldInfo &info,
                               bool isLvalueVolatile, bool useVolatile) {
    unsigned offset = useVolatile ? info.volatileOffset : info.offset;

    // If using AAPCS and the field is volatile, load with the size of the
    // declared field
    storageType =
        useVolatile ? cir::IntType::get(storageType.getContext(),
                                        info.volatileStorageSize, info.isSigned)
                    : storageType;
    return cir::SetBitfieldOp::create(
        *this, loc, resultType, dstAddr.getPointer(), storageType, src,
        info.name, info.size, offset, info.isSigned, isLvalueVolatile,
        dstAddr.getAlignment().getAsAlign().value());
  }

  cir::Value createGetBitfield(cir::Location loc, cir::Type resultType,
                               Address addr, cir::Type storageType,
                               const CIRGenBitFieldInfo &info,
                               bool isLvalueVolatile, bool useVolatile) {
    unsigned offset = useVolatile ? info.volatileOffset : info.offset;

    // If using AAPCS and the field is volatile, load with the size of the
    // declared field
    storageType =
        useVolatile ? cir::IntType::get(storageType.getContext(),
                                        info.volatileStorageSize, info.isSigned)
                    : storageType;
    return cir::GetBitfieldOp::create(*this, loc, resultType, addr.getPointer(),
                                      storageType, info.name, info.size, offset,
                                      info.isSigned, isLvalueVolatile,
                                      addr.getAlignment().getAsAlign().value());
  }

  cir::Value createMaskedLoad(cir::Location loc, cir::Type ty, cir::Value ptr,
                              llvm::Align alignment, cir::Value mask,
                              cir::Value passThru) {
    assert(cir::isa<cir::VectorType>(ty) && "Type should be vector");
    assert(mask && "Mask should not be all-ones (null)");

    if (!passThru)
      passThru = this->getConstant(loc, cir::PoisonAttr::get(ty));

    return cir::VecMaskedLoadOp::create(*this, loc, ty, ptr, mask, passThru,
                                        alignment.value());
  }

  cir::VecShuffleOp createVecShuffle(cir::Location loc, cir::Value vec1,
                                     cir::Value vec2,
                                     llvm::ArrayRef<cir::Attribute> maskAttrs) {
    auto vecType = cir::cast<cir::VectorType>(vec1.getType(*this));
    auto resultTy =
        cir::VectorType::getFixed(vecType.getElementType(), maskAttrs.size());
    return cir::VecShuffleOp::create(*this, loc, resultTy, vec1, vec2,
                                     getArrayAttr(maskAttrs));
  }

  cir::VecShuffleOp createVecShuffle(cir::Location loc, cir::Value vec1,
                                     cir::Type resultTy,
                                     llvm::ArrayRef<int64_t> mask) {
    cir::ConstantOp poison =
        getConstant(loc, cir::PoisonAttr::get(vec1.getType(*this)));
    auto maskAttrs = llvm::to_vector_of<cir::Attribute>(
        llvm::map_range(mask, [&](int32_t idx) {
          return cir::IntAttr::get(getSInt32Ty(), idx);
        }));
    return cir::VecShuffleOp::create(*this, loc, resultTy, vec1, poison,
                                     getArrayAttr(maskAttrs));
  }

  cir::VecShuffleOp createVecShuffle(cir::Location loc, cir::Value vec1,
                                     cir::Value vec2,
                                     llvm::ArrayRef<int64_t> mask) {
    auto maskAttrs = llvm::to_vector_of<cir::Attribute>(
        llvm::map_range(mask, [&](int32_t idx) {
          return cir::IntAttr::get(getSInt32Ty(), idx);
        }));
    return createVecShuffle(loc, vec1, vec2, maskAttrs);
  }

  cir::VecShuffleOp createVecShuffle(cir::Location loc, cir::Value vec1,
                                     llvm::ArrayRef<int64_t> mask) {
    // Create a unary shuffle. The second vector operand of the IR instruction
    // is poison.
    cir::ConstantOp poison =
        getConstant(loc, cir::PoisonAttr::get(vec1.getType(*this)));
    return createVecShuffle(loc, vec1, poison, mask);
  }

  cir::MatrixExtractOp createMatrixExtract(cir::Location loc, cir::Value matrix,
                                           cir::Value rowIdx,
                                           cir::Value columnIdx) {
    return cir::MatrixExtractOp::create(*this, loc, matrix, rowIdx, columnIdx);
  }

  cir::MatrixExtractRowOp createMatrixExtractRow(cir::Location loc,
                                                 cir::Value matrix,
                                                 cir::Value rowIdx) {
    return cir::MatrixExtractRowOp::create(*this, loc, matrix, rowIdx);
  }

  cir::MatrixInsertOp createMatrixInsert(cir::Location loc, cir::Value value,
                                         cir::Value matrix, cir::Value rowIdx,
                                         cir::Value columnIdx) {
    return cir::MatrixInsertOp::create(*this, loc, value, matrix, rowIdx,
                                       columnIdx);
  }

  cir::MatrixColumnMajorLoadOp createMatrixColumnMajorLoad(cir::Location loc,
                                                           cir::Type resultTy,
                                                           cir::Value value,
                                                           cir::Value stride,
                                                           bool isVolatile) {
    return cir::MatrixColumnMajorLoadOp::create(*this, loc, resultTy, value,
                                                stride, isVolatile);
  }

  // Multiply an MxK matrix by a KxN matrix, producing an MxN matrix.
  cir::MatrixMultiplyOp createMatrixMultiply(cir::Location loc, cir::Value lhs,
                                             cir::Value rhs) {
    auto lhsTy = cir::cast<cir::MatrixType>(lhs.getType(*this));
    auto rhsTy = cir::cast<cir::MatrixType>(rhs.getType(*this));
    auto resultTy = cir::MatrixType::get(
        lhsTy.getElementType(), lhsTy.getNumRows(), rhsTy.getNumColumns());
    return cir::MatrixMultiplyOp::create(*this, loc, resultTy, lhs, rhs);
  }

  cir::MatrixTransposeOp createMatrixTranspose(cir::Location loc,
                                               cir::Value matrix) {
    auto inputTy = cir::cast<cir::MatrixType>(matrix.getType(*this));
    auto resultTy =
        cir::MatrixType::get(inputTy.getElementType(), inputTy.getNumColumns(),
                             inputTy.getNumRows());
    return cir::MatrixTransposeOp::create(*this, loc, resultTy, matrix);
  }

  cir::MatrixColumnMajorStoreOp createMatrixColumnMajorStore(cir::Location loc,
                                                             cir::Value matrix,
                                                             cir::Value data,
                                                             cir::Value stride,
                                                             bool isVolatile) {
    return cir::MatrixColumnMajorStoreOp::create(*this, loc, matrix, data,
                                                 stride, isVolatile);
  }

  std::pair<cir::Value, cir::Value>
  splatMatrixOpOperandsIfNecessary(cir::Location loc, cir::Value lhs,
                                   cir::Value rhs) {
    assert(cir::isa<cir::MatrixType>(lhs.getType(*this)) ||
           cir::isa<cir::MatrixType>(rhs.getType(*this)));

    if (!cir::isa<cir::MatrixType>(lhs.getType(*this)))
      lhs = cir::VecSplatOp::create(*this, loc, rhs.getType(*this), lhs);
    else if (!cir::isa<cir::MatrixType>(rhs.getType(*this)))
      rhs = cir::VecSplatOp::create(*this, loc, lhs.getType(*this), rhs);

    return {lhs, rhs};
  }

  template <typename... Operands>
  cir::Value emitIntrinsicCallOp(cir::Location loc, const llvm::StringRef str,
                                 const cir::Type &resTy, Operands &&...op) {
    return cir::LLVMIntrinsicCallOp::create(*this, loc,
                                            this->getStringAttr(str), resTy,
                                            std::forward<Operands>(op)...)
        .getResult();
  }

  template <typename... Operands>
  cir::Value emitIntrinsicCallOp(cir::Location loc, const llvm::StringRef str,
                                 const cir::Type &resTy,
                                 std::optional<cir::FastMathFlags> fastmath,
                                 Operands &&...op) {
    return cir::LLVMIntrinsicCallOp::create(
               *this, loc, this->getStringAttr(str), resTy,
               std::forward<Operands>(op)..., fastmath)
        .getResult();
  }

  // Converts \p src to \p dstTy, saturating at its bounds. The signedness of
  // \p dstTy selects between fptosi.sat and fptoui.sat.
  cir::Value createFPToIntSat(cir::Location loc, cir::Value src,
                              cir::IntType dstTy) {
    return emitIntrinsicCallOp(
        loc, dstTy.isSigned() ? "fptosi.sat" : "fptoui.sat", dstTy, src);
  }
};

} // namespace clang::CIRGen

#endif
