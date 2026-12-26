//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides CIR lowering logic targeting the Itanium C++ ABI. The class in
// this file generates records that follow the Itanium C++ ABI, which is
// documented at:
//  https://itanium-cxx-abi.github.io/cxx-abi/abi.html
//  https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html
//
// It also supports the closely-related ARM ABI, documented at:
// https://developer.arm.com/documentation/ihi0041/g/
//
// This file partially mimics clang/lib/CodeGen/ItaniumCXXABI.cpp. The queries
// are adapted to operate on the CIR dialect, however.
//
//===----------------------------------------------------------------------===//

#include "CIRCXXABI.h"
#include "LowerModule.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Builder.h"
#include "llvm/Support/ErrorHandling.h"

namespace cir {

namespace {

class LowerItaniumCXXABI : public CIRCXXABI {
protected:
  bool useARMMethodPtrABI;
  bool use32BitVTableOffsetABI;

public:
  LowerItaniumCXXABI(LowerModule &lm, bool useARMMethodPtrABI = false,
                     bool use32BitVTableOffsetABI = false)
      : CIRCXXABI(lm), useARMMethodPtrABI(useARMMethodPtrABI),
        use32BitVTableOffsetABI(use32BitVTableOffsetABI) {}

  // Lower the given data member pointer type to its ABI type. The returned
  // type is also a CIR type.
  virtual cir::Type
  lowerDataMemberType(cir::DataMemberType type) const override;

  cir::Type lowerMethodType(cir::MethodType type) const override;

  cir::TypedAttr
  lowerDataMemberConstant(cir::DataMemberAttr attr,
                          const cir::DataLayout &layout) const override;

  cir::TypedAttr
  lowerDataMemberOffsetConstant(cir::DataMemberOffsetAttr attr,
                                const cir::DataLayout &layout) const override;

  cir::TypedAttr
  lowerMethodConstant(cir::MethodAttr attr,
                      const cir::DataLayout &layout) const override;

  cir::Value lowerGetRuntimeMember(cir::GetRuntimeMemberOp op,
                                   cir::Value loweredMember,
                                   cir::OpBuilder &builder) const override;

  void lowerGetMethod(cir::GetMethodOp op, cir::Value &callee,
                      cir::Value &thisArg, cir::Value loweredMethod,
                      cir::Value loweredObjectPtr,
                      cir::OpBuilder &builder) const override;

  cir::Value lowerBaseDataMember(cir::BaseDataMemberOp op,
                                 cir::Value loweredSrc,
                                 cir::OpBuilder &builder) const override;

  cir::Value lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                    cir::Value loweredSrc,
                                    cir::OpBuilder &builder) const override;

  cir::Value lowerBaseMethod(cir::BaseMethodOp op, cir::Value loweredSrc,
                             cir::OpBuilder &builder) const override;

  cir::Value lowerDerivedMethod(cir::DerivedMethodOp op, cir::Value loweredSrc,
                                cir::OpBuilder &builder) const override;

  cir::Value lowerDataMemberCmp(cir::CmpOp op, cir::Value loweredLhs,
                                cir::Value loweredRhs,
                                cir::OpBuilder &builder) const override;

  cir::Value lowerMethodCmp(cir::CmpOp op, cir::Value loweredLhs,
                            cir::Value loweredRhs,
                            cir::OpBuilder &builder) const override;

  cir::Value lowerDataMemberBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                    cir::Value loweredSrc,
                                    cir::OpBuilder &builder) const override;

  cir::Value lowerDataMemberToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                                       cir::OpBuilder &builder) const override;

  cir::Value lowerMethodBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                cir::Value loweredSrc,
                                cir::OpBuilder &builder) const override;

  cir::Value lowerMethodToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                                   cir::OpBuilder &builder) const override;

  cir::Value lowerDynamicCast(cir::DynamicCastOp op,
                              cir::OpBuilder &builder) const override;
  cir::Value lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                    cir::OpBuilder &builder) const override;

  clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const override;

  cir::Value readArrayCookieImpl(cir::Location loc, cir::Value allocPtr,
                                 clang::CharUnits cookieSize,
                                 clang::CharUnits cookieAlignment,
                                 const cir::DataLayout &dataLayout,
                                 CIRBaseBuilderTy &builder) const override;
};

// The ARM ABI differs from the Itanium one in its array cookie, which
// is always two size_t's at the start of the allocation (the element size,
// then the element count). It always uses the ARM member pointer ABI.
class LowerARMCXXABI : public LowerItaniumCXXABI {
public:
  explicit LowerARMCXXABI(LowerModule &lm, bool use32BitVTableOffsetABI = false)
      : LowerItaniumCXXABI(lm, /*useARMMethodPtrABI=*/true,
                           use32BitVTableOffsetABI) {}

  clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const override;

  cir::Value readArrayCookieImpl(cir::Location loc, cir::Value allocPtr,
                                 clang::CharUnits cookieSize,
                                 clang::CharUnits cookieAlignment,
                                 const cir::DataLayout &dataLayout,
                                 CIRBaseBuilderTy &builder) const override;
};

} // namespace

std::unique_ptr<CIRCXXABI> createItaniumCXXABI(LowerModule &lm) {
  switch (lm.getCXXABIKind()) {
  // Note that AArch64 uses the generic ItaniumCXXABI class since it doesn't
  // include the other 32-bit ARM oddities: constructor/destructor return values
  // and array cookies.
  case clang::TargetCXXABI::GenericAArch64:
    return std::make_unique<LowerItaniumCXXABI>(
        lm,
        /*useARMMethodPtrABI=*/true,
        /*use32BitVTableOffsetABI=*/false);
  case clang::TargetCXXABI::AppleARM64:
    return std::make_unique<LowerARMCXXABI>(lm,
                                            /*use32BitVTableOffsetABI=*/true);

  case clang::TargetCXXABI::GenericItanium:
  case clang::TargetCXXABI::Fuchsia:
    return std::make_unique<LowerItaniumCXXABI>(lm);

  // For IR-generation purposes, there's no significant difference between the
  // ARM and iOS ABIs.
  case clang::TargetCXXABI::GenericARM:
  case clang::TargetCXXABI::iOS:
  case clang::TargetCXXABI::WatchOS:
    return std::make_unique<LowerARMCXXABI>(lm);

  case clang::TargetCXXABI::GenericMIPS:
    return std::make_unique<LowerItaniumCXXABI>(
        lm,
        /*useARMMethodPtrABI=*/true,
        /*use32BitVTableOffsetABI=*/false);

  case clang::TargetCXXABI::WebAssembly:
  case clang::TargetCXXABI::XL:
    // FIXME: these ABIS are not yet implemented by CIR. The error is reported
    // by consumers of LowerModule/CIRCXXABI when missing CIRCXXABI is
    // encountered.
    return nullptr;
  case clang::TargetCXXABI::Microsoft:
    llvm_unreachable("Microsoft ABI is not Itanium-based");
  }
  llvm_unreachable("bad ABI kind");
}

static cir::IntType getPtrDiffCIRTy(LowerModule &lm) {
  const clang::TargetInfo &target = lm.getTarget();
  clang::TargetInfo::IntType ptrdiffTy =
      target.getPtrDiffType(clang::LangAS::Default);
  return cir::IntType::get(lm.getCIRContext(), target.getTypeWidth(ptrdiffTy),
                           target.isTypeSigned(ptrdiffTy));
}

cir::Type
LowerItaniumCXXABI::lowerDataMemberType(cir::DataMemberType type) const {
  // Itanium C++ ABI 2.3.1:
  //   A data member pointer is represented as the data member's offset in bytes
  //   from the address point of an object of the base type, as a ptrdiff_t.
  return getPtrDiffCIRTy(lm);
}

cir::Type LowerItaniumCXXABI::lowerMethodType(cir::MethodType type) const {
  // Itanium C++ ABI 2.3.2:
  //    In all representations, the basic ABI properties of member function
  //    pointer types are those of the following class, where fnptr_t is the
  //    appropriate function-pointer type for a member function of this type:
  //
  //    struct {
  //      fnptr_t ptr;
  //      ptrdiff_t adj;
  //    };

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);

  // Note that clang CodeGen emits struct{ptrdiff_t, ptrdiff_t} for member
  // function pointers. Let's follow this approach.
  cir::Type members[] = {ptrdiffCIRTy, ptrdiffCIRTy};
  return cir::StructType::get(type.getContext(), members, /*packed=*/false,
                              /*is_class=*/false,
                              cir::RecordType::getAllDataKinds(members));
}

cir::TypedAttr LowerItaniumCXXABI::lowerDataMemberConstant(
    cir::DataMemberAttr attr, const cir::DataLayout &layout) const {
  int64_t memberOffset;
  if (attr.isNullPtr()) {
    // Itanium C++ ABI 2.3:
    //   A NULL pointer is represented as -1.
    memberOffset = -1;
  } else {
    // Itanium C++ ABI 2.3:
    //   A pointer to data member is an offset from the base address of
    //   the class object containing it, represented as a ptrdiff_t.
    // Walk the GEP-style path, accumulating the byte offset at each step.
    memberOffset = 0;
    cir::Type currentTy = attr.getType().getClassTy();
    for (int32_t idx : attr.getPath()) {
      auto recTy = cir::cast<cir::RecordType>(currentTy);
      memberOffset += static_cast<int64_t>(recTy.getElementOffset(layout, idx));
      currentTy = recTy.getMembers()[idx];
    }
  }

  cir::Type abiTy = lowerDataMemberType(attr.getType());
  return cir::IntAttr::get(abiTy, memberOffset);
}

cir::TypedAttr LowerItaniumCXXABI::lowerDataMemberOffsetConstant(
    cir::DataMemberOffsetAttr attr, const cir::DataLayout &layout) const {
  // Itanium C++ ABI 2.3:
  //   A pointer to data member is an offset from the base address of the class
  //   object containing it, represented as a ptrdiff_t.
  // The offset is already known (the member has no CIR field index).
  cir::Type abiTy = lowerDataMemberType(attr.getType());
  return cir::IntAttr::get(abiTy, static_cast<int64_t>(attr.getOffset()));
}

cir::TypedAttr
LowerItaniumCXXABI::lowerMethodConstant(cir::MethodAttr attr,
                                        const cir::DataLayout &layout) const {
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);

  auto loweredMethodTy =
      cir::cast<cir::StructType>(lowerMethodType(attr.getType()));

  auto zero = cir::IntAttr::get(ptrdiffCIRTy, 0);

  // Itanium C++ ABI 2.3.2:
  //   In all representations, the basic ABI properties of member function
  //   pointer types are those of the following class, where fnptr_t is the
  //   appropriate function-pointer type for a member function of this type:
  //
  //   struct {
  //     fnptr_t ptr;
  //     ptrdiff_t adj;
  //   };

  if (attr.isNull()) {
    // Itanium C++ ABI 2.3.2:
    //
    //   In the standard representation, a null member function pointer is
    //   represented with ptr set to a null pointer. The value of adj is
    //   unspecified for null member function pointers.
    //
    // clang CodeGen emits struct{null, null} for null member function pointers.
    // Let's do the same here.
    return cir::ConstRecordAttr::get(
        loweredMethodTy, cir::ArrayAttr::get(attr.getContext(), {zero, zero}));
  }

  if (attr.isVirtual()) {
    // The member pointer holds the offset in bytes of the vtable entry from the
    // address point.
    uint64_t vtableOffset = attr.getVtableIndex().value() *
                            cir::getVTableEntrySize(attr.getContext(), layout);

    if (useARMMethodPtrABI) {
      // ARM C++ ABI 3.2.1:
      //   This ABI specifies that adj contains twice the this
      //   adjustment, plus 1 if the member function is virtual. The
      //   least significant bit of adj then makes exactly the same
      //   discrimination as the least significant bit of ptr does for
      //   Itanium.
      assert(!cir::MissingFeatures::pointerAuthentication());
      auto ptr = cir::IntAttr::get(ptrdiffCIRTy, vtableOffset);
      auto one = cir::IntAttr::get(ptrdiffCIRTy, 1);
      return cir::ConstRecordAttr::get(
          loweredMethodTy, cir::ArrayAttr::get(attr.getContext(), {ptr, one}));
    }

    // Itanium C++ ABI 2.3.2:
    //
    //   In the standard representation, a member function pointer for a
    //   virtual function is represented with ptr set to 1 plus the function's
    //   v-table entry offset (in bytes), converted to a function pointer as if
    //   by reinterpret_cast<fnptr_t>(uintfnptr_t(1 + offset)), where
    //   uintfnptr_t is an unsigned integer of the same size as fnptr_t.
    auto ptr = cir::IntAttr::get(ptrdiffCIRTy, 1 + vtableOffset);
    return cir::ConstRecordAttr::get(
        loweredMethodTy, cir::ArrayAttr::get(attr.getContext(), {ptr, zero}));
  }

  // Itanium C++ ABI 2.3.2:
  //
  //   A member function pointer for a non-virtual member function is
  //   represented with ptr set to a pointer to the function, using the base
  //   ABI's representation of function pointers.
  auto ptr = cir::GlobalViewAttr::get(ptrdiffCIRTy, attr.getSymbol().value());
  return cir::ConstRecordAttr::get(
      loweredMethodTy, cir::ArrayAttr::get(attr.getContext(), {ptr, zero}));
}

cir::Value
LowerItaniumCXXABI::lowerGetRuntimeMember(cir::GetRuntimeMemberOp op,
                                          cir::Value loweredMember,
                                          cir::OpBuilder &builder) const {
  auto byteTy = cir::IntType::get(op.getContext(), 8, true);
  auto bytePtrTy = cir::PointerType::get(
      byteTy,
      cir::cast<cir::PointerType>(op.getAddr().getType(op)).getAddrSpace());
  auto objectBytesPtr = cir::CastOp::create(
      builder, op.getLoc(), bytePtrTy, cir::CastKind::bitcast, op.getAddr());
  auto memberBytesPtr = cir::PtrStrideOp::create(
      builder, op.getLoc(), bytePtrTy, objectBytesPtr, loweredMember);
  return cir::CastOp::create(builder, op.getLoc(), op.getType(),
                             cir::CastKind::bitcast, memberBytesPtr);
}

void LowerItaniumCXXABI::lowerGetMethod(cir::GetMethodOp op, cir::Value &callee,
                                        cir::Value &thisArg,
                                        cir::Value loweredMethod,
                                        cir::Value loweredObjectPtr,
                                        cir::OpBuilder &builder) const {
  // In the Itanium and ARM ABIs, method pointers have the form:
  //   struct { ptrdiff_t ptr; ptrdiff_t adj; } memptr;
  //
  // In the Itanium ABI:
  //  - method pointers are virtual if (memptr.ptr & 1) is nonzero
  //  - the this-adjustment is (memptr.adj)
  //  - the virtual offset is (memptr.ptr - 1)
  //
  // In the ARM ABI:
  //  - method pointers are virtual if (memptr.adj & 1) is nonzero
  //  - the this-adjustment is (memptr.adj >> 1)
  //  - the virtual offset is (memptr.ptr)
  // ARM uses 'adj' for the virtual flag because Thumb functions
  // may be only single-byte aligned.
  //
  // If the member is virtual, the adjusted 'this' pointer points
  // to a vtable pointer from which the virtual offset is applied.
  //
  // If the member is non-virtual, memptr.ptr is the address of
  // the function to call.

  cir::Location loc = op.getLoc();
  cir::Type calleePtrTy = op.getCallee().getType(op);

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  cir::Value ptrdiffOne =
      cir::ConstantOp::create(builder, loc, cir::IntAttr::get(ptrdiffCIRTy, 1));

  cir::Value rawAdj = cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy,
                                                   loweredMethod, 1);
  cir::Value adj = rawAdj;
  if (useARMMethodPtrABI)
    adj = cir::ShiftOp::create(builder, loc, ptrdiffCIRTy, adj, ptrdiffOne,
                               /*isLeftShift=*/false);

  // Apply the adjustment to the 'this' pointer.
  cir::Type thisVoidPtrTy =
      cir::PointerType::get(cir::VoidType::get(builder.getContext()),
                            op.getObject().getType(op).getAddrSpace());
  cir::Value thisVoidPtr = cir::CastOp::create(
      builder, loc, thisVoidPtrTy, cir::CastKind::bitcast, loweredObjectPtr);
  thisArg = cir::PtrStrideOp::create(builder, loc, thisVoidPtrTy, thisVoidPtr,
                                     adj, /*in_bounds=*/true);

  // Load the "ptr" field of the member function pointer and determine if it
  // points to a virtual function.
  cir::Value methodPtrField = cir::ExtractMemberOp::create(
      builder, loc, ptrdiffCIRTy, loweredMethod, 0);
  cir::Value virtualBit;
  if (useARMMethodPtrABI)
    virtualBit = cir::AndOp::create(builder, loc, rawAdj, ptrdiffOne);
  else
    virtualBit = cir::AndOp::create(builder, loc, methodPtrField, ptrdiffOne);
  cir::Value isVirtual = cir::CmpOp::create(builder, loc, cir::CmpOpKind::eq,
                                            virtualBit, ptrdiffOne);

  assert(!cir::MissingFeatures::emitCFICheck());
  assert(!cir::MissingFeatures::emitVFEInfo());
  assert(!cir::MissingFeatures::emitWPDInfo());

  auto buildVirtualCallee = [&](cir::OpBuilder &b, cir::Location loc) {
    // Load vtable pointer.
    auto vtablePtrPtr = cir::VTableGetVPtrOp::create(b, loc, thisArg);
    auto vtablePtr = cir::LoadOp::create(b, loc, vtablePtrPtr);
    vtablePtr.setTbaaAttr(op.getTbaaAttr());

    // Apply the offset.
    // On ARM64, to reserve extra space in virtual member function pointers,
    // we only pay attention to the low 32 bits of the offset.
    cir::Value vtableOffset = methodPtrField;
    if (!useARMMethodPtrABI)
      vtableOffset = cir::SubOp::create(b, loc, vtableOffset.getType(op),
                                        vtableOffset, ptrdiffOne);
    if (use32BitVTableOffsetABI) {
      auto u32Ty = cir::IntType::get(b.getContext(), 32, /*isSigned=*/false);
      vtableOffset = cir::CastOp::create(b, loc, u32Ty, cir::CastKind::integral,
                                         vtableOffset);
      vtableOffset = cir::CastOp::create(b, loc, ptrdiffCIRTy,
                                         cir::CastKind::integral, vtableOffset);
    }

    assert(!cir::MissingFeatures::emitCFICheck());
    assert(!cir::MissingFeatures::emitVFEInfo());
    assert(!cir::MissingFeatures::emitWPDInfo());

    // Get the pointer to the target virtual function from the entry at that
    // offset of the vtable.
    cir::Value fnPtr = cir::VTableGetVirtualFnByOffsetOp::create(
        b, loc, calleePtrTy, vtablePtr, vtableOffset);

    cir::YieldOp::create(b, loc, fnPtr);
    assert(!cir::MissingFeatures::emitCFICheck());
  };

  callee = cir::TernaryOp::create(
               builder, loc, isVirtual, /*thenBuilder=*/buildVirtualCallee,
               /*elseBuilder=*/
               [&](cir::OpBuilder &b, cir::Location loc) {
                 auto fnPtr = cir::CastOp::create(b, loc, calleePtrTy,
                                                  cir::CastKind::int_to_ptr,
                                                  methodPtrField);
                 cir::YieldOp::create(b, loc, fnPtr.getResult());
               })
               .getResult();
}

static cir::Value lowerDataMemberCast(cir::Operation op, cir::Value loweredSrc,
                                      std::int64_t offset, bool isDerivedToBase,
                                      cir::OpBuilder &builder) {
  if (offset == 0)
    return loweredSrc;
  cir::Location loc = op.getLoc();
  cir::Type ty = loweredSrc.getType(op);

  auto getConstantInt = [&](int64_t value) -> cir::ConstantOp {
    return cir::ConstantOp::create(builder, loc, cir::IntAttr::get(ty, value));
  };

  cir::ConstantOp nullValue = getConstantInt(-1);
  auto isNull = cir::CmpOp::create(builder, loc, cir::CmpOpKind::eq, loweredSrc,
                                   nullValue);

  cir::ConstantOp offsetValue = getConstantInt(offset);
  cir::Value adjustedPtr;
  if (isDerivedToBase)
    adjustedPtr = cir::SubOp::create(builder, loc, loweredSrc, offsetValue,
                                     cir::OverflowFlags::NoSignedWrap);
  else
    adjustedPtr = cir::AddOp::create(builder, loc, loweredSrc, offsetValue,
                                     cir::OverflowFlags::NoSignedWrap);

  return cir::SelectOp::create(builder, loc, ty, isNull, loweredSrc,
                               adjustedPtr);
}

cir::Value
LowerItaniumCXXABI::lowerBaseDataMember(cir::BaseDataMemberOp op,
                                        cir::Value loweredSrc,
                                        cir::OpBuilder &builder) const {
  return lowerDataMemberCast(op, loweredSrc, op.getOffset(),
                             /*isDerivedToBase=*/true, builder);
}

cir::Value
LowerItaniumCXXABI::lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                           cir::Value loweredSrc,
                                           cir::OpBuilder &builder) const {
  return lowerDataMemberCast(op, loweredSrc, op.getOffset(),
                             /*isDerivedToBase=*/false, builder);
}

static cir::Value lowerMethodCast(cir::Operation op, cir::Value loweredSrc,
                                  std::int64_t offset, bool isDerivedToBase,
                                  bool useARMMethodPtrABI,
                                  LowerModule &lowerMod,
                                  cir::OpBuilder &builder) {
  if (offset == 0)
    return loweredSrc;

  // The this-adjustment is left-shifted by 1 on ARM, since the low bit of the
  // adjustment field is used to encode whether the member function is virtual.
  if (useARMMethodPtrABI)
    offset <<= 1;

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lowerMod);
  auto adjField = cir::ExtractMemberOp::create(builder, op.getLoc(),
                                               ptrdiffCIRTy, loweredSrc, 1);

  auto offsetValue = cir::ConstantOp::create(
      builder, op.getLoc(), cir::IntAttr::get(ptrdiffCIRTy, offset));
  cir::Value adjustedAdjField;
  if (isDerivedToBase)
    adjustedAdjField =
        cir::SubOp::create(builder, op.getLoc(), adjField, offsetValue,
                           cir::OverflowFlags::NoSignedWrap);
  else
    adjustedAdjField =
        cir::AddOp::create(builder, op.getLoc(), adjField, offsetValue,
                           cir::OverflowFlags::NoSignedWrap);

  return cir::InsertMemberOp::create(builder, op.getLoc(), loweredSrc, 1,
                                     adjustedAdjField);
}

cir::Value LowerItaniumCXXABI::lowerBaseMethod(cir::BaseMethodOp op,
                                               cir::Value loweredSrc,
                                               cir::OpBuilder &builder) const {
  return lowerMethodCast(op, loweredSrc, op.getOffset(),
                         /*isDerivedToBase=*/true, useARMMethodPtrABI, lm,
                         builder);
}

cir::Value
LowerItaniumCXXABI::lowerDerivedMethod(cir::DerivedMethodOp op,
                                       cir::Value loweredSrc,
                                       cir::OpBuilder &builder) const {
  return lowerMethodCast(op, loweredSrc, op.getOffset(),
                         /*isDerivedToBase=*/false, useARMMethodPtrABI, lm,
                         builder);
}

cir::Value
LowerItaniumCXXABI::lowerDataMemberCmp(cir::CmpOp op, cir::Value loweredLhs,
                                       cir::Value loweredRhs,
                                       cir::OpBuilder &builder) const {
  return cir::CmpOp::create(builder, op.getLoc(), op.getKind(), loweredLhs,
                            loweredRhs);
}

cir::Value LowerItaniumCXXABI::lowerMethodCmp(cir::CmpOp op,
                                              cir::Value loweredLhs,
                                              cir::Value loweredRhs,
                                              cir::OpBuilder &builder) const {
  assert(op.getKind() == cir::CmpOpKind::eq ||
         op.getKind() == cir::CmpOpKind::ne);

  cir::Location loc = op.getLoc();
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  cir::Value ptrdiffZero =
      cir::ConstantOp::create(builder, loc, cir::IntAttr::get(ptrdiffCIRTy, 0));

  cir::Value lhsPtrField =
      cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredLhs, 0);
  cir::Value rhsPtrField =
      cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredRhs, 0);
  cir::Value ptrCmp =
      cir::CmpOp::create(builder, loc, op.getKind(), lhsPtrField, rhsPtrField);
  cir::Value ptrCmpToNull =
      cir::CmpOp::create(builder, loc, op.getKind(), lhsPtrField, ptrdiffZero);

  cir::Value lhsAdjField =
      cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredLhs, 1);
  cir::Value rhsAdjField =
      cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredRhs, 1);
  cir::Value adjCmp =
      cir::CmpOp::create(builder, loc, op.getKind(), lhsAdjField, rhsAdjField);

  auto create_and = [&](cir::Value lhs, cir::Value rhs) {
    return cir::AndOp::create(builder, loc, lhs.getType(op), lhs, rhs);
  };
  auto create_or = [&](cir::Value lhs, cir::Value rhs) {
    return cir::OrOp::create(builder, loc, lhs.getType(op), lhs, rhs);
  };

  // Null member function pointers on ARM clear the low bit of Adj,
  // so the zero condition has to check that neither low bit is set.
  if (useARMMethodPtrABI) {
    cir::Value one = cir::ConstantOp::create(
        builder, loc, cir::IntAttr::get(ptrdiffCIRTy, 1));

    // The low bit of the adjustment field is used to encode whether the member
    // function is virtual, but the ARM ABI specifies that for null pointers
    // this bit must be clear. Therefore, to test whether the member pointer is
    // null, we need to check that bit.
    //
    // If we are performing an equality check, ptrCmpToNull indicates that both
    // pointers are null (if they are equal -- we only actually test lhs).
    // If we are performing an inequality check, ptrCmpToNull indicates that
    // one of the pointers is not null.
    //
    // To apply the ARM-specific logic, if either virtual bit is set, they
    // cannot both be null (equality case -- ptrCmpToNull &= orAdjAnd1CmpZero),
    // and if either virtual bit is set, one of the pointers is not null
    // (inequality case -- ptrCmpToNull |= orAdjAnd1CmpZero).
    cir::Value orAdj = create_or(lhsAdjField, rhsAdjField);
    cir::Value orAdjAnd1 = create_and(orAdj, one);
    cir::Value orAdjAnd1CmpZero =
        cir::CmpOp::create(builder, loc, op.getKind(), orAdjAnd1, ptrdiffZero);

    if (op.getKind() == cir::CmpOpKind::eq)
      ptrCmpToNull = create_and(ptrCmpToNull, orAdjAnd1CmpZero);
    else
      ptrCmpToNull = create_or(ptrCmpToNull, orAdjAnd1CmpZero);
  }

  cir::Value result;
  if (op.getKind() == cir::CmpOpKind::eq) {
    // (lhs.ptr == null || lhs.adj == rhs.adj) && lhs.ptr == rhs.ptr
    result = create_and(ptrCmp, create_or(ptrCmpToNull, adjCmp));
  } else {
    // lhs.ptr == rhs.ptr && (lhs.ptr == null || lhs.adj == rhs.adj)
    result = create_or(ptrCmp, create_and(ptrCmpToNull, adjCmp));
  }

  return result;
}

cir::Value LowerItaniumCXXABI::lowerDataMemberBitcast(
    cir::CastOp op, cir::Type loweredDstTy, cir::Value loweredSrc,
    cir::OpBuilder &builder) const {
  if (loweredSrc.getType(op) == loweredDstTy)
    return loweredSrc;

  return cir::CastOp::create(builder, op.getLoc(), loweredDstTy,
                             cir::CastKind::bitcast, loweredSrc);
}

cir::Value LowerItaniumCXXABI::lowerDataMemberToBoolCast(
    cir::CastOp op, cir::Value loweredSrc, cir::OpBuilder &builder) const {
  // Itanium C++ ABI 2.3:
  //   A NULL pointer is represented as -1.
  auto nullAttr = cir::IntAttr::get(getPtrDiffCIRTy(lm), -1);
  auto nullValue = cir::ConstantOp::create(builder, op.getLoc(), nullAttr);
  return cir::CmpOp::create(builder, op.getLoc(), cir::CmpOpKind::ne,
                            loweredSrc, nullValue);
}

cir::Value
LowerItaniumCXXABI::lowerMethodBitcast(cir::CastOp op, cir::Type loweredDstTy,
                                       cir::Value loweredSrc,
                                       cir::OpBuilder &builder) const {
  if (loweredSrc.getType(op) == loweredDstTy)
    return loweredSrc;

  return loweredSrc;
}

cir::Value
LowerItaniumCXXABI::lowerMethodToBoolCast(cir::CastOp op, cir::Value loweredSrc,
                                          cir::OpBuilder &builder) const {
  cir::Location loc = op.getLoc();

  // Itanium C++ ABI 2.3.2:
  //
  //   In the standard representation, a null member function pointer is
  //   represented with ptr set to a null pointer. The value of adj is
  //   unspecified for null member function pointers.
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  cir::Value ptrdiffZero =
      cir::ConstantOp::create(builder, loc, cir::IntAttr::get(ptrdiffCIRTy, 0));
  cir::Value ptrField =
      cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredSrc, 0);

  cir::Value result = cir::CmpOp::create(builder, loc, cir::CmpOpKind::ne,
                                         ptrField, ptrdiffZero);

  // On ARM, a member function pointer is also non-null if the low bit of 'adj'
  // (the virtual bit) is set.
  if (useARMMethodPtrABI) {
    cir::Value one = cir::ConstantOp::create(
        builder, loc, cir::IntAttr::get(ptrdiffCIRTy, 1));
    cir::Value adj =
        cir::ExtractMemberOp::create(builder, loc, ptrdiffCIRTy, loweredSrc, 1);
    cir::Value virtualBit =
        cir::AndOp::create(builder, loc, ptrdiffCIRTy, adj, one);
    cir::Value isVirtual = cir::CmpOp::create(builder, loc, cir::CmpOpKind::ne,
                                              virtualBit, ptrdiffZero);
    result = cir::OrOp::create(builder, loc, result, isVirtual);
  }

  return result;
}

static void buildBadCastCall(cir::OpBuilder &builder, cir::Location loc,
                             cir::SymbolRefAttr badCastFuncRef) {
  // TODO(cir): set the runtime calling convention to this call.
  assert(!cir::MissingFeatures::opFuncCallingConv());
  auto callOp = cir::CallOp::create(builder, loc, badCastFuncRef,
                                    /*resType=*/cir::VoidType(),
                                    /*operands=*/cir::ValueRange{});
  callOp->setAttr(cir::AttrName::NoReturn);

  cir::UnreachableOp::create(builder, loc);
  builder.clearInsertionPoint();
}

static cir::Value buildDynamicCastAfterNullCheck(cir::DynamicCastOp op,
                                                 cir::OpBuilder &builder) {
  cir::Location loc = op->getLoc();
  cir::Value srcValue = op.getSrc();
  cir::DynamicCastInfoAttr castInfo = op.getInfo().value();

  // TODO(cir): consider address space
  assert(!cir::MissingFeatures::addressSpace());

  auto voidPtrTy =
      cir::PointerType::get(cir::VoidType::get(builder.getContext()));

  cir::Value srcPtr = cir::CastOp::create(builder, loc, voidPtrTy,
                                          cir::CastKind::bitcast, srcValue);
  cir::Value srcRtti =
      cir::ConstantOp::create(builder, loc, castInfo.getSrcRtti());
  cir::Value destRtti =
      cir::ConstantOp::create(builder, loc, castInfo.getDestRtti());
  cir::Value offsetHint =
      cir::ConstantOp::create(builder, loc, castInfo.getOffsetHint());

  cir::SymbolRefAttr dynCastFuncRef = castInfo.getRuntimeFunc();
  cir::Value dynCastFuncArgs[4] = {srcPtr, srcRtti, destRtti, offsetHint};

  // TODO(cir): set the runtime calling convention to this call.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  cir::CallOp dynCastCall = cir::CallOp::create(builder, loc, dynCastFuncRef,
                                                voidPtrTy, dynCastFuncArgs);
  // Like classic codegen, which emits a nounwind runtime call.
  dynCastCall.setNounwind(true);
  cir::Value castedPtr = dynCastCall.getResult();

  assert(cir::isa<cir::PointerType>(castedPtr.getType(op)) &&
         "the return value of __dynamic_cast should be a ptr");

  // C++ [expr.dynamic.cast]p9:
  //   A failed cast to reference type throws std::bad_cast
  if (op.isRefCast()) {
    // Emit a cir.if that checks the casted value.
    cir::Value null = cir::ConstantOp::create(
        builder, loc,
        cir::ConstPtrAttr::get(castedPtr.getType(op),
                               builder.getI64IntegerAttr(0)));
    cir::Value castedPtrIsNull =
        cir::CmpOp::create(builder, loc, cir::CmpOpKind::eq, castedPtr, null);
    cir::IfOp::create(builder, loc, castedPtrIsNull, false,
                      [&](cir::OpBuilder &, cir::Location) {
                        buildBadCastCall(builder, loc,
                                         castInfo.getBadCastFunc());
                      });
  }

  // Note that castedPtr is a void*. Cast it to a pointer to the destination
  // type before return.
  return cir::CastOp::create(builder, loc, op.getType(), cir::CastKind::bitcast,
                             castedPtr);
}

static cir::Value buildDynamicCastToVoidAfterNullCheck(
    cir::DynamicCastOp op, cir::LowerModule &lm, cir::OpBuilder &builder) {
  cir::Location loc = op.getLoc();

  // TODO(cir): consider address space of the vtable pointer.
  assert(!cir::MissingFeatures::addressSpace());

  // Access vtable to get the offset from the given object to its containing
  // complete object.
  uint64_t vptrAlign = llvm::divideCeil(
      lm.getTarget().getPointerAlign(clang::LangAS::Default), 8);
  auto vptrPtr = cir::VTableGetVPtrOp::create(builder, loc, op.getSrc());
  cir::Value vptr = cir::LoadOp::create(builder, loc, vptrPtr,
                                        /*isDeref=*/false,
                                        /*is_volatile=*/false,
                                        /*isNontemporal=*/false,
                                        /*alignment=*/vptrAlign,
                                        /*sync_scope=*/{}, /*mem_order=*/{},
                                        /*invariant=*/false, op.getTbaaAttr());
  // The Itanium ABI always places an offset to the complete object at entry -2
  // in the vtable.
  cir::Value offsetToTop = cir::VTableGetOffsetOp::create(
      builder, loc, getPtrDiffCIRTy(lm), vptr, /*index=*/-2,
      /*in_bounds=*/true);

  // Add the offset to the given pointer to get the cast result.
  // Cast the input pointer to a uint8_t* to allow pointer arithmetic.
  cir::Type u8PtrTy =
      cir::PointerType::get(cir::IntType::get(builder.getContext(), /*width=*/8,
                                              /*isSigned=*/false),
                            op.getSrc().getType(op).getAddrSpace());
  cir::Value srcBytePtr = cir::CastOp::create(
      builder, loc, u8PtrTy, cir::CastKind::bitcast, op.getSrc());
  auto dstBytePtr = cir::PtrStrideOp::create(builder, loc, u8PtrTy, srcBytePtr,
                                             offsetToTop, /*in_bounds=*/true);
  // Cast the result to a void*.
  return cir::CastOp::create(builder, loc, op.getType(), cir::CastKind::bitcast,
                             dstBytePtr);
}

cir::Value LowerItaniumCXXABI::lowerDynamicCast(cir::DynamicCastOp op,
                                                cir::OpBuilder &builder) const {
  cir::Location loc = op->getLoc();
  cir::Value srcValue = op.getSrc();

  assert(!cir::MissingFeatures::emitTypeCheck());

  if (op.isRefCast())
    return buildDynamicCastAfterNullCheck(op, builder);

  cir::Value srcValueIsNotNull = cir::CastOp::create(
      builder, loc, cir::BoolType::get(builder.getContext()),
      cir::CastKind::ptr_to_bool, srcValue);
  return cir::TernaryOp::create(
             builder, loc, srcValueIsNotNull,
             [&](cir::OpBuilder &, cir::Location) {
               cir::Value castedValue =
                   op.isCastToVoid()
                       ? buildDynamicCastToVoidAfterNullCheck(op, lm, builder)
                       : buildDynamicCastAfterNullCheck(op, builder);
               cir::YieldOp::create(builder, loc, castedValue);
             },
             [&](cir::OpBuilder &, cir::Location) {
               cir::Value null = cir::ConstantOp::create(
                   builder, loc,
                   cir::ConstPtrAttr::get(op.getType(),
                                          builder.getI64IntegerAttr(0)));
               cir::YieldOp::create(builder, loc, null);
             })
      .getResult();
}
cir::Value
LowerItaniumCXXABI::lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                           cir::OpBuilder &builder) const {
  // The Itanium ABI always places the pointer to the type_info at entry -1 in
  // the vtable.
  cir::Location loc = op->getLoc();
  if (!cir::usesRelativeVTables(op->getParentOfType<cir::Module>()))
    return cir::VTableGetEntryOp::create(builder, loc, op.getType(),
                                         op.getVptr(), /*index=*/-1);

  // In the relative layout the entry refers to a hidden proxy of the type_info
  // pointer, which has to be loaded.
  auto proxyPtrTy = cir::PointerType::get(op.getType());
  cir::Value proxy = cir::VTableGetEntryOp::create(builder, loc, proxyPtrTy,
                                                   op.getVptr(), /*index=*/-1);
  unsigned ptrAlign =
      lm.getTarget().getPointerAlign(clang::LangAS::Default) / 8;
  return cir::LoadOp::create(builder, loc, proxy, /*isDeref=*/false,
                             /*isVolatile=*/false,
                             /*isNontemporal=*/false, /*alignment=*/ptrAlign);
}

clang::CharUnits LowerItaniumCXXABI::getArrayCookieSizeImpl(
    clang::CharUnits elementAlign) const {
  // The array cookie is a size_t; pad that up to the element alignment.
  // The cookie is actually right-justified in that space.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(getPtrSizeInBits() / 8);
  return std::max(sizeOfSizeT, elementAlign);
}

cir::Value LowerItaniumCXXABI::readArrayCookieImpl(
    cir::Location loc, cir::Value allocPtr, clang::CharUnits cookieSize,
    clang::CharUnits cookieAlignment, const cir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  cir::ptr::MemorySpaceAttrInterface addrSpace =
      cir::cast<cir::PointerType>(allocPtr.getType(builder)).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);
  auto sizeTy = builder.getUIntNTy(ptrSizeInBits);

  // The element count is right-justified in the cookie.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  clang::CharUnits countOffset = cookieSize - sizeOfSizeT;

  cir::Value countBytePtr = allocPtr;
  clang::CharUnits countAlignment = cookieAlignment;
  if (!countOffset.isZero()) {
    cir::Value offsetVal = cir::ConstantOp::create(
        builder, loc, cir::IntAttr::get(ptrDiffTy, countOffset.getQuantity()));
    countBytePtr = cir::PtrStrideOp::create(builder, loc, u8PtrTy, allocPtr,
                                            offsetVal, /*in_bounds=*/true);
    countAlignment = cookieAlignment.alignmentAtOffset(countOffset);
  }

  auto countPtrTy = cir::PointerType::get(sizeTy, addrSpace);
  cir::Value countPtr = cir::CastOp::create(
      builder, loc, countPtrTy, cir::CastKind::bitcast, countBytePtr);
  return cir::LoadOp::create(
      builder, loc, countPtr, /*isDeref=*/false, /*isVolatile=*/false,
      /*isNontemporal=*/false, countAlignment.getQuantity());
}

clang::CharUnits
LowerARMCXXABI::getArrayCookieSizeImpl(clang::CharUnits elementAlign) const {
  // ARM says that the cookie is always:
  //   struct array_cookie {
  //     std::size_t element_size; // element_size != 0
  //     std::size_t element_count;
  //   };
  // But the base ABI doesn't give anything an alignment greater than
  // 8, so we can dismiss this as typical ABI-author blindness to
  // actual language complexity and round up to the element alignment.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(getPtrSizeInBits() / 8);
  return std::max(2 * sizeOfSizeT, elementAlign);
}

cir::Value LowerARMCXXABI::readArrayCookieImpl(
    cir::Location loc, cir::Value allocPtr, clang::CharUnits cookieSize,
    clang::CharUnits cookieAlignment, const cir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  cir::ptr::MemorySpaceAttrInterface addrSpace =
      cir::cast<cir::PointerType>(allocPtr.getType(builder)).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);
  auto sizeTy = builder.getUIntNTy(ptrSizeInBits);

  // The number of elements is at offset sizeof(size_t) relative to the
  // allocated pointer.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  cir::Value offsetVal = cir::ConstantOp::create(
      builder, loc, cir::IntAttr::get(ptrDiffTy, sizeOfSizeT.getQuantity()));
  cir::Value countBytePtr = cir::PtrStrideOp::create(
      builder, loc, u8PtrTy, allocPtr, offsetVal, /*in_bounds=*/true);
  clang::CharUnits countAlignment =
      cookieAlignment.alignmentAtOffset(sizeOfSizeT);

  auto countPtrTy = cir::PointerType::get(sizeTy, addrSpace);
  cir::Value countPtr = cir::CastOp::create(
      builder, loc, countPtrTy, cir::CastKind::bitcast, countBytePtr);
  return cir::LoadOp::create(
      builder, loc, countPtr, /*isDeref=*/false, /*isVolatile=*/false,
      /*isNontemporal=*/false, countAlignment.getQuantity());
}

} // namespace cir
