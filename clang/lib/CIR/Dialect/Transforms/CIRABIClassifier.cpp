//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the classification shared by the targets that classify
// through the LLVM ABI Lowering Library, and the two test drivers that stand
// in for a target.
//
//===----------------------------------------------------------------------===//

#include "CIRABIClassifier.h"
#include "TargetLowering/CIRABIRewriteContext.h"

#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// LLVM ABI Lowering Library classifier bridge
//
// Maps CIR types to llvm::abi::Type, runs the target's classifier from the
// LLVM ABI Lowering Library, and converts the result back into the
// FunctionClassification that CIRABIRewriteContext consumes.
//
// isSupportedType says which CIR types the bridge handles, and a signature
// naming any other fails the pass instead of being misclassified.
//===----------------------------------------------------------------------===//

// Whether a struct's declared argument-passing kind (from the module's
// record-layout metadata) allows it to be passed in registers.  A record with
// no layout entry (e.g. an anonymous struct) has no C++ non-trivial reason to
// be forced to memory, so it defaults to can-pass-in-registers.
static bool recordCanPassInRegs(Module modOp, RecordType recTy) {
  auto layout = tryGetRecordLayout(modOp, recTy.getName());
  if (!layout)
    return true;
  return layout.getArgPassingKind() == ArgPassingKind::CanPassInRegs;
}

static bool recordIsTransparentUnion(Module modOp, RecordType recTy) {
  auto layout = tryGetRecordLayout(modOp, recTy.getName());
  return layout && layout.getTransparentUnion();
}

// Read from the layout, which also covers a last field that has one.
static bool recordHasFlexibleArrayMember(Module modOp, RecordType recTy) {
  auto layout = tryGetRecordLayout(modOp, recTy.getName());
  return layout && layout.getFlexibleArrayMember();
}

// Whether the classifier could give this type the SSEUP class, looking
// through arrays and records at the types they hold.
static bool mayReachSseUp(Type ty, const DataLayout &dl) {
  // The classifier sizes a vector with its width rounded up to a power of two.
  if (isa<VectorType>(ty))
    return llvm::PowerOf2Ceil(dl.getTypeSizeInBits(ty).getFixedValue()) >= 128;
  if (auto fpTy = dyn_cast<FPTypeInterface>(ty))
    return &fpTy.getFloatSemantics() == &llvm::APFloat::IEEEquad();
  if (auto arrTy = dyn_cast<ArrayType>(ty))
    return mayReachSseUp(arrTy.getElementType(), dl);
  if (auto recTy = dyn_cast<RecordType>(ty))
    return recTy.isComplete() && llvm::any_of(recTy.getMembers(), [&](Type m) {
             return mayReachSseUp(m, dl);
           });
  // The rest classify integer, SSE or memory.  A complex is SSE at float and
  // double width and memory above that, so it needs no walk of its own.
  assert((isa<IntType, BoolType, PointerType, VPtrType, VoidType, ComplexType,
              BitFieldType>(ty)) &&
         "unhandled type in the SSEUP walk");
  return false;
}

// Whether the record's size has no SSEUP coerce.  That coerce is a vector as
// wide as the record, so only 128, 256 and 512 bits have one.  A record past
// 512 bits classifies memory before any coerce is asked for.
static bool sseUpCoerceSizeUnsupported(uint64_t recordBits,
                                       llvm::ArrayRef<Type> members,
                                       const DataLayout &dl) {
  if (recordBits == 128 || recordBits == 256 || recordBits == 512)
    return false;
  if (recordBits < 128 || recordBits > 512)
    return false;
  return llvm::any_of(members, [&](Type m) { return mayReachSseUp(m, dl); });
}

// Whether a member is an empty record, looking through arrays, since an array
// of empty records supplies no bytes either.
static bool memberIsEmptyRecord(Type ty) {
  while (auto arrTy = dyn_cast<ArrayType>(ty))
    ty = arrTy.getElementType();
  auto recTy = dyn_cast<RecordType>(ty);
  return recTy && recTy.isEmptyForABI();
}

// A record's unadjusted alignment, the alignment its members give it before
// an alignment attribute on the record raises it.  It comes from the module's
// record-layout metadata, and the computed fallback only serves hand-written
// CIR.
static llvm::Align recordUnadjustedAlign(Module modOp, RecordType recTy,
                                         const DataLayout &dl) {
  auto layout = tryGetRecordLayout(modOp, recTy.getName());
  if (!layout)
    return llvm::Align(dl.getTypeLanguageAlignment(recTy));
  return llvm::Align(layout.getUnadjustedAlign());
}

// Whether the bridge implements classification of \p ty.  This tracks the
// types that are not yet implemented, which classifySignature reports as NYI,
// and goes away once every type is handled.  \p hasSseUp is whether the
// target's classifier has the SSEUP register class.
static bool isSupportedType(Type ty, const DataLayout &dl, bool hasSseUp) {
  // A pointer is only handled in the default address space (null) or an
  // already-lowered target address space.  A LangAddressSpaceAttr must be
  // lowered before this pass, so reject it rather than silently dropping it.
  if (auto ptrTy = dyn_cast<PointerType>(ty))
    return !ptrTy.getAddrSpace() ||
           isa<TargetAddressSpaceAttr>(ptrTy.getAddrSpace());
  // VPtrType carries no address-space parameter yet, so its target
  // address space cannot be checked here even though it is not always the
  // default one.
  if (isa<VPtrType>(ty)) {
    assert(!MissingFeatures::addressSpace());
    return true;
  }
  if (isa<VoidType, BoolType, MFloat8Type, SveCountType, SveTupleType>(ty))
    return true;
  // Every CIR floating-point type carries the semantics the classifier
  // switches on, so all of them are handled.
  if (isa<FPTypeInterface>(ty))
    return true;
  if (auto intTy = dyn_cast<IntType>(ty)) {
    // Integers up to 64 bits, __int128, and _BitInt of any width are
    // handled: the classifier extends a width below 32, widens 33 through 63
    // to i64, coerces 65 through 127 to a {i64, i64} pair, and passes 32, 64,
    // and 128 in the natural type.  A _BitInt wider than 128 bits classifies
    // Indirect, the same path an oversized aggregate already takes.
    // Non-_BitInt intermediate widths (65..127) do not arise from C and stay
    // rejected.
    if (intTy.getIsBitInt())
      return true;
    return intTy.getWidth() <= 64 || intTy.getWidth() == 128;
  }
  if (auto complexTy = dyn_cast<ComplexType>(ty))
    return isSupportedType(complexTy.getElementType(), dl, hasSseUp);
  if (auto vecTy = dyn_cast<VectorType>(ty)) {
    if (vecTy.isScalable())
      return true;
    // mapType maps a bool as a one-bit integer, so a bool vector is sized
    // one bit per element, as clang packs it.  Vectors of a _BitInt whose
    // width is not a whole number of bytes are not handled yet.
    Type elemTy = vecTy.getElementType();
    if (auto elemInt = dyn_cast<IntType>(elemTy)) {
      if (elemInt.getWidth() % 8)
        return false;
    } else if (!isa<FPTypeInterface, BoolType, MFloat8Type>(elemTy)) {
      return false;
    }
    return isSupportedType(elemTy, dl, hasSseUp);
  }
  if (auto arrTy = dyn_cast<ArrayType>(ty))
    return isSupportedType(arrTy.getElementType(), dl, hasSseUp);
  // A bit-field is classified from the type it was declared with and the bits
  // it holds, and is loaded through its access unit, so both types have to be
  // ones the bridge handles.  A zero-width bit-field has no unit of its own.
  if (auto bfTy = dyn_cast<BitFieldType>(ty)) {
    if (Type storageTy = bfTy.getStorageType())
      if (!isSupportedType(storageTy, dl, hasSseUp))
        return false;
    return llvm::all_of(bfTy.getFields(), [&](BitFieldDeclAttr decl) {
      return isSupportedType(decl.getDeclaredType(), dl, hasSseUp);
    });
  }
  if (auto recTy = dyn_cast<RecordType>(ty)) {
    // An incomplete record has no layout to classify.
    if (!recTy.isComplete())
      return false;
    // The members are checked first so that everything below reasons only
    // about types the bridge handles.
    if (!llvm::all_of(recTy.getMembers(),
                      [&](Type m) { return isSupportedType(m, dl, hasSseUp); }))
      return false;
    if (recTy.isUnion()) {
      llvm::ArrayRef<Type> members = recTy.getMembers();
      uint64_t recordBits = dl.getTypeSizeInBits(recTy).getFixedValue();
      // Refuse a union that could reach SSEUP at a size no coerce exists for.
      // The classifier asserts on those rather than returning a coerce.
      if (hasSseUp && sseUpCoerceSizeUnsupported(recordBits, members, dl))
        return false;
      // A member-less union is all padding, which classifies Ignore up to two
      // eightbytes.  Past that SysV says MEMORY regardless of content, and
      // there is no member here to build the Indirect coercion from.
      if (members.empty() && recordBits > 128)
        return false;
      // A `_BitInt` access unit past an eightbyte has byte-array storage in
      // CIR and integer storage in classic CodeGen, so the narrowing walk
      // finds an i8 in the second eightbyte where classic keeps an i64.
      if (llvm::any_of(members, [&](Type m) {
            auto bfTy = dyn_cast<BitFieldType>(m);
            if (!bfTy || dl.getTypeSizeInBits(bfTy).getFixedValue() <= 64)
              return false;
            return llvm::any_of(bfTy.getFields(), [](BitFieldDeclAttr d) {
              return isBitIntType(d.getDeclaredType());
            });
          }))
        return false;
    } else {
      // A struct's `empty` member that occupies bytes is later read as an
      // unnamed bit-field.  An empty-for-ABI record occupies its own padding,
      // and reading that as a unit would hand the classifier storage classic
      // CodeGen ignores.  A zero-sized one is dropped before classification,
      // so a misaligned one never reaches the rule that sends its record to
      // memory.  A union needs neither rule: mapType skips such a variant
      // instead of reading it as a unit, and every variant sits at offset
      // zero.
      for (auto [idx, memberTy, kind] :
           llvm::enumerate(recTy.getMembers(), recTy.getMemberKinds())) {
        if (kind != RecordMemberKind::Empty)
          continue;
        if (dl.getTypeSizeInBits(memberTy).getFixedValue()) {
          if (memberIsEmptyRecord(memberTy))
            return false;
        } else if (recTy.getElementOffset(dl, idx) %
                   dl.getTypeABIAlignment(memberTy)) {
          return false;
        }
      }
    }
    return true;
  }
  return false;
}

static VectorAbiKind abiVectorKindToCIR(llvm::abi::VectorKind kind) {
  switch (kind) {
  case llvm::abi::VectorKind::Generic:
    return VectorAbiKind::Generic;
  case llvm::abi::VectorKind::SVEData:
    return VectorAbiKind::SVEData;
  case llvm::abi::VectorKind::SVEPredicate:
    return VectorAbiKind::SVEPredicate;
  }
  llvm_unreachable("unknown ABI vector kind");
}

static llvm::abi::VectorKind cirVectorKindToABI(VectorAbiKind kind) {
  switch (kind) {
  case VectorAbiKind::Generic:
    return llvm::abi::VectorKind::Generic;
  case VectorAbiKind::SVEData:
    return llvm::abi::VectorKind::SVEData;
  case VectorAbiKind::SVEPredicate:
    return llvm::abi::VectorKind::SVEPredicate;
  }
  llvm_unreachable("unknown CIR vector ABI kind");
}

// Convert an llvm::abi::Type coercion type back to a CIR type.
static Type abiTypeToCIR(const llvm::abi::Type *ty, Context *ctx) {
  if (!ty)
    return nullptr;
  return llvm::TypeSwitch<const llvm::abi::Type *, Type>(ty)
      .Case([&](const llvm::abi::VoidType *) { return VoidType::get(ctx); })
      .Case([&](const llvm::abi::IntegerType *intTy) -> Type {
        // mapType maps a bool as a one-bit integer.
        if (intTy->isBool())
          return BoolType::get(ctx);
        return IntType::get(ctx, intTy->getSizeInBits().getFixedValue(),
                            intTy->isSigned(), intTy->isBitInt());
      })
      .Case([&](const llvm::abi::FloatType *fltTy) {
        return getFloatingPointType(*fltTy->getSemantics(), ctx);
      })
      .Case([&](const llvm::abi::SveCountType *) {
        return SveCountType::get(ctx);
      })
      .Case([&](const llvm::abi::PointerType *ptrTy) {
        auto voidTy = VoidType::get(ctx);
        if (unsigned as = ptrTy->getAddrSpace())
          return PointerType::get(voidTy, TargetAddressSpaceAttr::get(ctx, as));
        return PointerType::get(voidTy);
      })
      .Case([&](const llvm::abi::VectorType *vecTy) -> Type {
        // An SVE predicate's one-bit element is the unsigned integer CIRGen
        // gives svbool_t, not the bool a one-bit integer otherwise maps to.
        Type elemCIR = vecTy->isSVEPredicate()
                           ? IntType::get(ctx, 1, /*isSigned=*/false)
                           : abiTypeToCIR(vecTy->getElementType(), ctx);
        if (!elemCIR)
          return nullptr;
        return VectorType::get(elemCIR, vecTy->getNumElements(),
                               abiVectorKindToCIR(vecTy->getVectorKind()));
      })
      .Case([&](const llvm::abi::ArrayType *arrTy) -> Type {
        Type elemCIR = abiTypeToCIR(arrTy->getElementType(), ctx);
        if (!elemCIR)
          return nullptr;
        return ArrayType::get(elemCIR, arrTy->getNumElements());
      })
      .Case([&](const llvm::abi::RecordType *recTy) -> Type {
        SmallVector<Type> fieldTypes;
        fieldTypes.reserve(recTy->getFields().size());
        for (const auto &field : recTy->getFields()) {
          Type fieldCIR = abiTypeToCIR(field.FieldType, ctx);
          if (!fieldCIR)
            return nullptr;
          fieldTypes.push_back(fieldCIR);
        }
        // Coercion types are plain register tuples, not the source record.
        return StructType::get(ctx, fieldTypes, /*packed=*/false,
                               /*is_class=*/false,
                               RecordType::getAllDataKinds(fieldTypes));
      })
      .Default([](const llvm::abi::Type *) -> Type { return nullptr; });
}

// Returns \p ty with its vector element replaced by the element abiTypeToCIR
// builds for the same vector.  A LongDoubleType element becomes its
// underlying format, and an mfp8 element becomes an unsigned 8-bit integer,
// which is how mapType maps it.
static Type getABIVectorElementForm(Type ty) {
  auto vecTy = dyn_cast<VectorType>(ty);
  if (!vecTy)
    return ty;
  Type elemTy = vecTy.getElementType();
  if (auto longDoubleTy = dyn_cast<LongDoubleType>(elemTy))
    return VectorType::get(longDoubleTy.getUnderlying(), vecTy.getSize(),
                           vecTy.getKind());
  if (isa<MFloat8Type>(elemTy))
    return VectorType::get(IntType::get(ty.getContext(), 8, /*isSigned=*/false),
                           vecTy.getSize(), vecTy.getKind());
  return ty;
}

const llvm::abi::Type *CIRABIClassifierCommon::mapType(Type type) {
  llvm::abi::TypeBuilder &tb = typeBuilder;
  auto align = [&] { return llvm::Align(dl.getTypeLanguageAlignment(type)); };
  return llvm::TypeSwitch<Type, const llvm::abi::Type *>(type)
      .Case([&](IntType intTy) {
        return tb.getIntegerType(intTy.getWidth(), align(), intTy.isSigned(),
                                 intTy.getIsBitInt());
      })
      .Case([&](PointerType ptrTy) {
        unsigned addrSpace = 0;
        if (auto targetAsAttr = dyn_cast_if_present<TargetAddressSpaceAttr>(
                ptrTy.getAddrSpace()))
          addrSpace = targetAsAttr.getValue();
        // Any address-space attribute is a qualifier.
        bool hasAddressSpaceQualifier = ptrTy.getAddrSpace() != nullptr;
        return tb.getPointerType(dl.getTypeSizeInBits(type), align(), addrSpace,
                                 hasAddressSpaceQualifier);
      })
      .Case([&](VPtrType) {
        // VPtrType carries no address-space parameter yet, so this
        // always maps into the default one until that gap closes.
        assert(!MissingFeatures::addressSpace());
        return tb.getPointerType(dl.getTypeSizeInBits(type), align());
      })
      .Case([&](BoolType) {
        // A bool is a one-bit integer to the classifier, as QualTypeMapper
        // maps it, so a bool vector is sized one bit per element.
        return tb.getIntegerType(1, align(),
                                 /*Signed=*/false);
      })
      .Case([&](VoidType) { return tb.getVoidType(); })
      .Case([&](FPTypeInterface fpTy) {
        // LongDoubleType reports its underlying format's semantics, so the
        // classifier sees x87 or IEEE quad rather than the wrapper.
        return tb.getFloatType(fpTy.getFloatSemantics(), align());
      })
      .Case([&](MFloat8Type) { return tb.getOpaqueFloat8Type(align()); })
      .Case([&](SveCountType) { return tb.getSveCountType(align()); })
      .Case([&](ComplexType complexTy) {
        return tb.getComplexType(mapType(complexTy.getElementType()), align());
      })
      .Case([&](VectorType vecTy) {
        // An mfp8 element is mapped as an unsigned 8-bit integer, since the
        // classifier's opaque 8-bit float is a scalar only.
        Type elemTy = vecTy.getElementType();
        auto mapElement = [&] {
          return isa<MFloat8Type>(elemTy)
                     ? tb.getIntegerType(8, llvm::Align(1), /*Signed=*/false)
                     : mapType(elemTy);
        };
        if (vecTy.isScalable()) {
          switch (vecTy.getKind()) {
          case VectorAbiKind::Generic:
            llvm_unreachable("scalable vector must have an ABI kind");
          case VectorAbiKind::SVEPredicate:
            return tb.getScalablePredicateVectorType(llvm::Align(2));
          case VectorAbiKind::SVEData:
            return tb.getVectorType(mapElement(), vecTy.getSize(),
                                    llvm::Align(16),
                                    llvm::abi::VectorKind::SVEData);
          }
          llvm_unreachable("unknown vector ABI kind");
        }
        const llvm::abi::Type *elemAbi = mapElement();
        return tb.getVectorType(elemAbi, vecTy.getSize(), align(),
                                cirVectorKindToABI(vecTy.getKind()));
      })
      .Case([&](SveTupleType tupleTy) {
        const auto *vecAbi =
            cast<llvm::abi::VectorType>(mapType(tupleTy.getVectorType()));
        return tb.getTupleType(vecAbi, tupleTy.getNumVectors());
      })
      .Case([&](ArrayType arrTy) {
        const llvm::abi::Type *elemAbi = mapType(arrTy.getElementType());
        return tb.getArrayType(elemAbi, arrTy.getSize(),
                               dl.getTypeSizeInBits(type).getFixedValue());
      })
      .Case([&](RecordType recTy) { return mapRecordType(recTy); })
      .Default([](Type) -> const llvm::abi::Type * {
        llvm_unreachable("mapType: type not pre-filtered by classifySignature");
      });
}

const llvm::abi::Type *CIRABIClassifierCommon::mapRecordType(RecordType recTy) {
  llvm::abi::TypeBuilder &tb = typeBuilder;
  llvm::abi::RecordFlags flags = llvm::abi::RecordFlags::None;
  if (recordCanPassInRegs(modOp, recTy))
    flags = flags | llvm::abi::RecordFlags::CanPassInRegisters;
  if (recordIsTransparentUnion(modOp, recTy))
    flags = flags | llvm::abi::RecordFlags::IsTransparent;
  if (recordHasFlexibleArrayMember(modOp, recTy))
    flags = flags | llvm::abi::RecordFlags::HasFlexibleArrayMember;
  llvm::TypeSize sizeBits =
      llvm::TypeSize::getFixed(dl.getTypeSizeInBits(recTy).getFixedValue());
  llvm::Align align(dl.getTypeLanguageAlignment(recTy));
  llvm::Align unadjustedAlign = recordUnadjustedAlign(modOp, recTy, dl);

  // Mapped with no fields, an empty record reaches Ignore on its own.
  // The size still matters, since a target may pass a large empty
  // record in memory whatever its content.
  if (recTy.isEmptyForABI())
    return tb.getRecordType(
        /*Fields=*/{}, sizeBits, align, unadjustedAlign,
        llvm::abi::StructPacking::Default,
        /*BaseClasses=*/{}, /*VirtualBaseClasses=*/{}, flags);

  SmallVector<llvm::abi::FieldInfo> fields;
  fields.reserve(recTy.getMembers().size());

  // The classifier reads one entry per source bit-field, so a unit is
  // spread back out into the fields it holds.  The targets classified
  // here are little-endian, so the unit's first byte holds the first of
  // them, and the rest follow at the widths ahead of them.
  //
  // A coercion for a register is built from the type at the first byte
  // the register holds, where the unit's first field sits, so that
  // field's entry carries the unit rather than its own declared type.
  // The bits holding user data are a separate question, and the answer
  // is the extent of the type each field was declared with, which the
  // classifier reads through to decide whether a narrower coercion
  // would drop something.  One entry cannot answer both, so a unit
  // narrower than its first field's declaration takes an extra entry for
  // that declaration, holding no bits of its own.  A zero-width
  // bit-field has no unit and so contributes only the declaration.
  //
  // A width of zero is how the classifier recognizes the entries that
  // take no part in assigning register classes, so the width goes
  // through as declared.
  auto addAccessUnit = [&](BitFieldType bfTy, uint64_t unitOffsetBits) {
    Type unitTy = bfTy.getStorageType();
    uint64_t unitBits =
        unitTy ? dl.getTypeSizeInBits(unitTy).getFixedValue() : 0;
    for (auto [idx, decl] : llvm::enumerate(bfTy.getFields())) {
      const uint64_t offsetBits = unitOffsetBits + bfTy.getFieldBitOffset(idx);
      const bool holdsUnit = idx == 0 && unitTy;
      if (holdsUnit)
        fields.push_back(
            llvm::abi::FieldInfo(mapType(unitTy), offsetBits,
                                 /*IsBitField=*/true, decl.getWidth(),
                                 /*IsUnnamedBitField=*/decl.getIsUnnamed()));
      Type declaredTy = decl.getDeclaredType();
      if (!holdsUnit ||
          dl.getTypeSizeInBits(declaredTy).getFixedValue() > unitBits)
        fields.push_back(llvm::abi::FieldInfo(
            mapType(declaredTy), offsetBits,
            /*IsBitField=*/true, holdsUnit ? 0 : decl.getWidth(),
            /*IsUnnamedBitField=*/holdsUnit || decl.getIsUnnamed()));
    }
  };

  // The size passed here spans the tail padding, so the classifier
  // covers the whole union rather than just the member it reduces the
  // union to.
  if (recTy.isUnion()) {
    // Classify only the variants that supply data, judged by each
    // variant's own storage rather than by its mark.  One supplying
    // none is skipped so it does not appear as a spurious argument.
    // Whether the record is empty at all is settled from the marks
    // before this.  Every variant starts at offset zero, so a
    // bit-field variant needs no offset of its own.
    assert(!llvm::is_contained(recTy.getMemberKinds(), RecordMemberKind::Pad) &&
           "a union member cannot be marked pad");
    for (Type variantTy : recTy.getMembers()) {
      if (auto bfTy = dyn_cast<BitFieldType>(variantTy)) {
        // A variant that is an unnamed bit-field holds data all the
        // same, so it is flagged rather than skipped, as in the struct
        // path below.
        addAccessUnit(bfTy, /*unitOffsetBits=*/0);
        continue;
      }
      if (dl.getTypeSizeInBits(variantTy).getFixedValue() == 0 ||
          memberIsEmptyRecord(variantTy))
        continue;
      fields.push_back(llvm::abi::FieldInfo(mapType(variantTy)));
    }
    return tb.getUnionType(fields, sizeBits, align, unadjustedAlign,
                           llvm::abi::StructPacking::Default, flags);
  }

  // Padding is dropped, so the classifier sees its bytes as holding
  // nothing, while the record's full size set above still spans them.  An
  // unnamed bit-field is flagged rather than dropped, since classic
  // CodeGen ignores it when assigning register classes but counts it
  // when choosing the coerce type, and a member's presence alone cannot
  // say both.
  for (auto [idx, fieldTy, kind] :
       llvm::enumerate(recTy.getMembers(), recTy.getMemberKinds())) {
    if (kind == RecordMemberKind::Pad)
      continue;
    if (auto bfTy = dyn_cast<BitFieldType>(fieldTy)) {
      addAccessUnit(bfTy, recTy.getElementOffset(dl, idx) * 8);
      continue;
    }
    // An `empty` member that is not a bit-field still stands for bytes
    // no field of the source reads, so it is flagged the same way.
    bool isUnnamed = kind == RecordMemberKind::Empty;
    uint64_t widthBits = dl.getTypeSizeInBits(fieldTy).getFixedValue();
    if (isUnnamed && widthBits == 0)
      continue;
    assert((!isUnnamed || !memberIsEmptyRecord(fieldTy)) &&
           "an empty-for-ABI member must not reach the classifier as an "
           "unnamed bit-field");
    fields.push_back(llvm::abi::FieldInfo(
        mapType(fieldTy), recTy.getElementOffset(dl, idx) * 8,
        /*IsBitField=*/isUnnamed, isUnnamed ? widthBits : 0,
        /*IsUnnamedBitField=*/isUnnamed));
  }

  return tb.getRecordType(fields, sizeBits, align, unadjustedAlign,
                          llvm::abi::StructPacking::Default,
                          /*BaseClasses=*/{}, /*VirtualBaseClasses=*/{}, flags);
}

#ifndef NDEBUG
// Whether \p coercedAbiTy holds the same value as the scalar \p origTy: an
// integer of the same width, a float with the same semantics, a pointer, or
// an opaque 8-bit float for an mfp8.  Used only in an assert in
// convertDirectArgInfo.
static bool coerceKeepsScalarValue(Type origTy,
                                   const llvm::abi::Type *coercedAbiTy) {
  if (auto intTy = dyn_cast<IntType>(origTy)) {
    const auto *abiInt = dyn_cast<llvm::abi::IntegerType>(coercedAbiTy);
    return abiInt &&
           abiInt->getSizeInBits().getFixedValue() == intTy.getWidth();
  }
  if (isa<BoolType>(origTy))
    return isa<llvm::abi::IntegerType>(coercedAbiTy);
  if (auto fpTy = dyn_cast<FPTypeInterface>(origTy)) {
    const auto *abiFloat = dyn_cast<llvm::abi::FloatType>(coercedAbiTy);
    return abiFloat && abiFloat->getSemantics() == &fpTy.getFloatSemantics();
  }
  if (isa<PointerType, VPtrType>(origTy))
    return isa<llvm::abi::PointerType>(coercedAbiTy);
  if (isa<MFloat8Type>(origTy))
    return isa<llvm::abi::OpaqueFloat8Type>(coercedAbiTy);
  return false;
}
#endif

// Convert a Direct llvm::abi::ArgInfo.  A null coercedType in the result
// means the value is passed unchanged in its own type.  Otherwise the
// rewriter converts the value to coercedType. When that is a struct and
// canFlatten is set, passes each field of the struct as a separate argument.
// When the classifier names no coerce type, a record that can be flattened is
// coerced to its own type, a _Complex to its {real, imag} pair, and any other
// value, including an SVE tuple, passes unchanged.
static FailureOr<ArgClassification>
convertDirectArgInfo(const llvm::abi::ArgInfo &info, Context *ctx,
                     Type origTy) {
  assert(origTy && "a Direct value must have a type");
  unsigned offset = info.getDirectOffset();
  llvm::MaybeAlign align = info.getDirectAlign();
  auto passUnchanged = [&] {
    return ArgClassification::getDirect(/*coerced=*/nullptr, /*offset=*/0,
                                        align);
  };
  auto passCoerced = [&](Type coerced, unsigned coercedOffset) {
    ArgClassification classified =
        ArgClassification::getDirect(coerced, coercedOffset, align);
    classified.setCanFlatten(info.getCanBeFlattened());
    return classified;
  };

  const llvm::abi::Type *coercedAbiTy = info.getCoerceToType();
  if (!coercedAbiTy) {
    // A record the classifier allows to be flattened is coerced to its own
    // type, so that its fields are passed as separate arguments.  A union is
    // flattened as its LLVM type, the storage member and the tail padding.
    if (isa<RecordType>(origTy) && info.getCanBeFlattened())
      return passCoerced(origTy, /*offset=*/0);
    // A _Complex is flattened the same way, as its {real, imag} pair.
    if (auto complexTy = dyn_cast<ComplexType>(origTy);
        complexTy && info.getCanBeFlattened()) {
      SmallVector<Type, 2> parts(2, complexTy.getElementType());
      return passCoerced(StructType::get(ctx, parts, /*packed=*/false,
                                         /*is_class=*/false,
                                         RecordType::getAllDataKinds(parts)),
                         /*offset=*/0);
    }
    // An SVE tuple passes unchanged here. For a Direct SVE tuple argument,
    // classifySignature sets the tuple as its own coerce type with canFlatten,
    // so that the rewriter passes each vector as a separate argument.
    return passUnchanged();
  }

  // A nonzero offset means the value's data starts that many bytes into its
  // storage.  The rewriter has no implementation of an offset for a coerced
  // struct, either when it passes the struct's fields as separate arguments
  // or when it fetches the struct in va_arg, so this is reported as NYI.
  bool coercedIsStruct = isa<llvm::abi::RecordType>(coercedAbiTy);
  if (offset && coercedIsStruct)
    return failure();

  // A scalar at byte 0 that is not split into a struct is coerced when the
  // classifier names a wider integer or a pointer in another address space.
  // Otherwise the classifier names a type of the same kind and width, and the
  // scalar passes unchanged.  The coerce type is not compared with the
  // scalar's own in CIR, since converting it to CIR loses a long double's
  // wrapper and a pointer's pointee.
  bool isScalar = !isa<VectorType, RecordType, ArrayType, ComplexType>(origTy);
  if (isScalar && !offset && !coercedIsStruct) {
    auto origPtr = dyn_cast<PointerType>(origTy);
    const auto *coercedAbiPtr = dyn_cast<llvm::abi::PointerType>(coercedAbiTy);
    if (origPtr && coercedAbiPtr) {
      // Compare numbers, since an explicit address_space(0) keeps a
      // target_address_space(0) attribute that a plain pointer lacks.
      auto origAS =
          dyn_cast_if_present<TargetAddressSpaceAttr>(origPtr.getAddrSpace());
      if (coercedAbiPtr->getAddrSpace() == (origAS ? origAS.getValue() : 0))
        return passUnchanged();
      auto coercedPtr = cast<PointerType>(abiTypeToCIR(coercedAbiTy, ctx));
      return passCoerced(
          PointerType::get(origPtr.getPointee(), coercedPtr.getAddrSpace()),
          /*offset=*/0);
    }
    auto origInt = dyn_cast<IntType>(origTy);
    const auto *coercedAbiInt = dyn_cast<llvm::abi::IntegerType>(coercedAbiTy);
    bool widensInt =
        origInt && coercedAbiInt &&
        coercedAbiInt->getSizeInBits().getFixedValue() > origInt.getWidth();
    if (!widensInt) {
      // FIXME: A coerce type that changes the scalar's kind or width should
      // be handled like a wider integer.  The scalar is coerced to
      // abiTypeToCIR(coercedAbiTy), which the rewriter emits as a store of
      // the scalar and a load of the coerce type from the same memory.
      assert(coerceKeepsScalarValue(origTy, coercedAbiTy) &&
             "the classifier changed a scalar's kind or width");
      return passUnchanged();
    }
  }

  Type coerced = abiTypeToCIR(coercedAbiTy, ctx);
  if (!coerced)
    return failure();
  // A fixed-length vector coerced to a scalable vector of the ABI form of its
  // element, such as u8 for mfp8, is coerced to a scalable vector of its own
  // element type.
  auto origVecTy = dyn_cast<VectorType>(origTy);
  auto coercedVecTy = dyn_cast<VectorType>(coerced);
  if (origVecTy && coercedVecTy && !origVecTy.isScalable() &&
      coercedVecTy.isScalable() &&
      coercedVecTy.getElementType() ==
          cast<VectorType>(getABIVectorElementForm(origTy)).getElementType())
    coerced = VectorType::get(origVecTy.getElementType(),
                              coercedVecTy.getSize(), coercedVecTy.getKind());
  if (coerced == getABIVectorElementForm(origTy)) {
    // ArgClassification has no way to represent a coercion to the value's own
    // type at an offset, since a coerced type equal to the value's own type
    // is treated as no coercion.  This is reported as NYI.
    if (offset)
      return failure();
    // A vector the classifier passes as itself needs no rewrite.
    if (isa<VectorType>(origTy))
      return passUnchanged();
  }
  // An aggregate or _Complex is unpacked into the registers the coerced type
  // describes.  A vector or scalar is reinterpreted as the coerced type.
  return passCoerced(coerced, offset);
}

// Convert an llvm::abi::ArgInfo into the ArgClassification consumed by
// CIRABIRewriteContext.  Returns failure when the classifier picks a
// coercion this bridge cannot represent, which the caller reports as NYI.
static FailureOr<ArgClassification>
convertABIArgInfo(const llvm::abi::ArgInfo &info, Context *ctx, Type origTy) {
  if (info.isDirect())
    return convertDirectArgInfo(info, ctx, origTy);
  // An extended value is always read from byte 0 of its own storage, so
  // there is no offset to honor here.
  if (info.isExtend()) {
    assert(origTy && "an extended value must have a type");
    if (isa<BoolType>(origTy))
      return ArgClassification::getExtend(nullptr, info.isSignExt(),
                                          info.isConservative());
    assert((isa<IntType, RecordType>(origTy)) &&
           "Extend is only expected for integers, bool, and transparent "
           "unions");
    Type extendedTy = abiTypeToCIR(info.getCoerceToType(), ctx);
    return ArgClassification::getExtend(extendedTy, info.isSignExt(),
                                        info.isConservative());
  }
  if (info.isIndirect())
    return ArgClassification::getIndirect(info.getIndirectAlign(),
                                          info.getIndirectByVal(),
                                          info.getIndirectAddrSpace());
  if (info.isIndirectAliased())
    return ArgClassification::getIndirectAliased(info.getIndirectAlign(),
                                                 info.getIndirectAddrSpace());
  // AArch64 passes a pure scalable aggregate as CoerceAndExpand, which
  // ArgClassification has no kind for.
  if (info.isCoerceAndExpand())
    return failure();
  assert(info.isIgnore() && "Unexpected classification");
  return ArgClassification::getIgnore();
}

// Where \p fnTy's declared parameters end and its ellipsis arguments begin.
static llvm::abi::RequiredArgs requiredArgs(FuncType fnTy) {
  if (!fnTy.isVarArg())
    return llvm::abi::RequiredArgs::All;
  return llvm::abi::RequiredArgs(fnTy.getNumInputs());
}

// Classify a signature (return type + argument types) using the LLVM ABI
// library.  Shared by the cir.func path, the variadic-call path and the
// indirect-call path (the latter classifies from the callee function
// pointer's pointee FuncType).  \p required marks where the declared
// parameters in \p inputs end.  The classifier treats every argument past that
// point as passed through an ellipsis.  \p callConv is the calling convention
// the signature is classified under.  Returns failure and emits an NYI
// error via \p emitError if the signature uses a type the bridge does not
// handle yet.
FailureOr<FunctionClassification> CIRABIClassifierCommon::classifySignature(
    Type retCIR, TypeRange inputs, llvm::abi::RequiredArgs required,
    const llvm::abi::TargetInfo &targetInfo, llvm::CallingConv::ID callConv,
    llvm::function_ref<InFlightDiagnostic()> emitError) {
  assert(retCIR && "signature return type must be non-null");
  assert((!required.allowsOptionalArgs() ||
          required.getNumRequiredArgs() <= inputs.size()) &&
         "declared parameters cannot outnumber the classified arguments");
  Context *ctx = modOp->getContext();
  bool voidRet = isa<VoidType>(retCIR);

  auto reject = [&](Type t) -> bool {
    auto vecTy = dyn_cast<VectorType>(t);
    if (((vecTy && vecTy.isScalable()) || isa<SveCountType, SveTupleType>(t)) &&
        !targetSupportsScalableVectors()) {
      emitError() << "scalable vector type " << t
                  << " is not supported by the target";
      return true;
    }
    if (isSupportedType(t, dl, hasSseUpClass()))
      return false;
    emitError() << "calling-convention lowering not yet implemented for type "
                << t;
    return true;
  };
  if (!voidRet && reject(retCIR))
    return failure();
  for (Type a : inputs)
    if (reject(a))
      return failure();

  const llvm::abi::Type *retAbi =
      voidRet ? typeBuilder.getVoidType() : mapType(retCIR);
  SmallVector<const llvm::abi::Type *> argAbi;
  for (Type a : inputs)
    argAbi.push_back(mapType(a));

  std::unique_ptr<llvm::abi::FunctionInfo> fi =
      llvm::abi::FunctionInfo::create(callConv, retAbi, argAbi, required);
  targetInfo.computeInfo(*fi);

  // convertABIArgInfo returns failure when the classifier picks a coercion this
  // bridge cannot represent.
  auto nyiCoercion = [&](Type t) {
    emitError() << "calling-convention lowering not yet "
                   "implemented for the ABI coercion of type "
                << t;
  };

  FunctionClassification fc;
  fc.returnsVoid = voidRet;
  Type origRet = voidRet ? Type() : retCIR;
  FailureOr<ArgClassification> retAc =
      convertABIArgInfo(fi->getReturnInfo(), ctx, origRet);
  if (failed(retAc)) {
    nyiCoercion(retCIR);
    return failure();
  }
  fc.returnInfo = *retAc;
  for (unsigned i = 0, e = fi->arg_size(); i < e; ++i) {
    Type origArg = inputs[i];
    const llvm::abi::ArgInfo &argInfo = fi->getArgInfo(i).Info;
    FailureOr<ArgClassification> ac = convertABIArgInfo(argInfo, ctx, origArg);
    if (failed(ac)) {
      nyiCoercion(origArg);
      return failure();
    }
    // The classifier passes a transparent union as its first member, and
    // names no coerce type when it passes that member as its own type.  The
    // union is then left unchanged or coerced to itself above.
    auto recTy = dyn_cast<RecordType>(origArg);
    if (ac->getKind() == ArgKind::Direct && recTy &&
        (!ac->getCoercedType() || ac->getCoercedType() == recTy) &&
        recordIsTransparentUnion(modOp, recTy))
      ac->setCoercedType(recTy.getMembers().front());
    // A Direct SVE tuple argument is passed as one argument per vector, which
    // the rewriter does when the tuple is coerced to itself with canFlatten
    // set.
    auto tupleTy = dyn_cast<SveTupleType>(origArg);
    if (ac->getKind() == ArgKind::Direct && tupleTy &&
        argInfo.getCanBeFlattened()) {
      assert(!ac->getCoercedType() && "an SVE tuple has no coerce type");
      ac->setCoercedType(tupleTy);
      ac->setCanFlatten(true);
    }
    ac->setNeededRegs(argInfo.getNeededIntRegs(), argInfo.getNeededSseRegs());
    fc.argInfos.push_back(*ac);
  }
  return fc;
}

// The llvm::CallingConv the classifier uses for \p cc.  Conventions it does not
// distinguish fall back to C.
// FIXME: Implement proper support for other calling conventions.
static llvm::CallingConv::ID convertCallingConv(CallingConv cc) {
  if (cc == CallingConv::PreserveNone)
    return llvm::CallingConv::PreserveNone;
  if (cc == CallingConv::AMDGPUKernel)
    return llvm::CallingConv::AMDGPU_KERNEL;
  if (cc == CallingConv::SpirKernel)
    return llvm::CallingConv::SPIR_KERNEL;
  if (cc == CallingConv::AArch64VectorCall)
    return llvm::CallingConv::AArch64_VectorCall;
  return llvm::CallingConv::C;
}

// Classify a cir.func using the LLVM ABI library.  Returns failure and
// emits an NYI error if the signature uses a type the bridge does not handle
// yet.
FailureOr<FunctionClassification>
CIRABIClassifierCommon::classifyFunction(FuncOp func) {
  FuncType fnTy = func.getFunctionType();
  return classifySignature(fnTy.getReturnType(), fnTy.getInputs(),
                           requiredArgs(fnTy), getTargetInfo(func),
                           convertCallingConv(func.getCallingConv()),
                           [&]() { return func.emitOpError(); });
}

// Classify the single type fetched by a `cir.va_arg` as an unnamed argument
// (RequiredArgs(0)) with a full register budget.  Returns failure and
// emits an NYI error if the type is not one this bridge handles.
FailureOr<ArgClassification> CIRABIClassifierCommon::classifyVarArgType(
    Type ty, const llvm::abi::TargetInfo &targetInfo,
    llvm::function_ref<InFlightDiagnostic()> emitError) {
  Context *ctx = modOp->getContext();
  FailureOr<FunctionClassification> fc = classifySignature(
      VoidType::get(ctx), TypeRange(ty), llvm::abi::RequiredArgs(0), targetInfo,
      llvm::CallingConv::C, emitError);
  if (failed(fc))
    return failure();
  return fc->argInfos[0];
}

// Classify a call that passes arguments through an ellipsis.  The callee's
// own classification covers only its declared parameters, but an ellipsis
// argument competes for the same argument registers as a declared one, so
// what the ABI does with it depends on the whole argument list: the same
// small struct is passed in registers early in the list and in memory once
// the integer registers are gone.  Classifying from the call's operands
// rather than the callee's signature is what makes that accounting right.
FailureOr<FunctionClassification> CIRABIClassifierCommon::classifyVariadicCall(
    CIRCallOpInterface call, FuncType calleeTy,
    const llvm::abi::TargetInfo &targetInfo, llvm::CallingConv::ID callConv) {
  assert(calleeTy.isVarArg() &&
         "only a variadic callee can take more operands than it declares");
  Operation op = call;
  return classifySignature(calleeTy.getReturnType(),
                           call.getArgOperands().getTypes(op),
                           requiredArgs(calleeTy), targetInfo, callConv,
                           [&]() { return op.emitOpError(); });
}

FailureOr<FunctionClassification>
CIRABIClassifierCommon::classifyVariadicCall(CIRCallOpInterface call,
                                             FuncOp callee) {
  return classifyVariadicCall(call, callee.getFunctionType(),
                              getTargetInfo(callee),
                              convertCallingConv(callee.getCallingConv()));
}

FailureOr<FunctionClassification>
CIRABIClassifierCommon::classifyIndirectCall(CIRCallOpInterface call) {
  FuncType funcTy = getIndirectCalleeType(call);
  const llvm::abi::TargetInfo &targetInfo =
      getTargetInfo(call->getParentOfType<FuncOp>());
  llvm::CallingConv::ID callConv = convertCallingConv(call.getCallingConv());
  if (call.getNumArgOperands() > funcTy.getNumInputs())
    return classifyVariadicCall(call, funcTy, targetInfo, callConv);
  return classifySignature(funcTy.getReturnType(), funcTy.getInputs(),
                           requiredArgs(funcTy), targetInfo, callConv,
                           [&]() { return call->emitOpError(); });
}

//===----------------------------------------------------------------------===//
// Test drivers
//===----------------------------------------------------------------------===//

// Classify with the test ABI target's predictable rules, whose limits
// approximate x86_64 SysV.
static ArgClassification classifyForTest(Type type, const DataLayout &dl) {
  constexpr unsigned extendBelowBits = 32;
  constexpr uint64_t indirectCutoffBytes = 16;

  if (auto intTy = dyn_cast<IntegerType>(type)) {
    unsigned width = intTy.isIndex()
                         ? dl.getTypeSizeInBits(intTy).getFixedValue()
                         : intTy.getWidth();
    if (width >= extendBelowBits)
      return ArgClassification::getDirect();
    return ArgClassification::getExtend(
        IntegerType::get(type.getContext(), extendBelowBits),
        /*signExt=*/intTy.isIndex() || intTy.isSigned());
  }

  // A type without a layout, such as void, marks the absence of a value.
  if (!isa<DataLayoutTypeInterface>(type))
    return ArgClassification::getIgnore();
  llvm::TypeSize size = dl.getTypeSize(type);
  if (size.isZero())
    return ArgClassification::getIgnore();
  if (size.getFixedValue() <= indirectCutoffBytes)
    return ArgClassification::getDirect();
  return ArgClassification::getIndirect(
      llvm::Align(dl.getTypeABIAlignment(type)), /*byVal=*/true,
      /*addrSpace=*/0);
}

static FunctionClassification classifyForTest(FuncType fnTy,
                                              const DataLayout &dl) {
  FunctionClassification fc;
  fc.returnInfo = classifyForTest(fnTy.getReturnType(), dl);
  for (Type input : fnTy.getInputs())
    fc.argInfos.push_back(classifyForTest(input, dl));
  fc.returnsVoid = isa<VoidType>(fnTy.getReturnType());
  return fc;
}

// The boolean \p key of \p dict, or \p defaultValue if it is absent or not a
// boolean.
static bool getBoolEntry(DictionaryAttr dict, StringRef key,
                         bool defaultValue) {
  auto attr = dict.getAs<IntegerAttr>(key);
  if (!attr || attr.getValue().getBitWidth() != 1)
    return defaultValue;
  return !attr.getValue().isZero();
}

// Parse the classification of one argument or return.  Any key or kind that is
// not known is an error.
static FailureOr<ArgClassification>
parseArgClassification(DictionaryAttr dict,
                       function_ref<InFlightDiagnostic()> emitError) {
  auto kindAttr = dict.getAs<StringAttr>("kind");
  if (!kindAttr)
    return emitError() << "missing required 'kind' StringAttr";

  static constexpr StringLiteral knownKeys[] = {
      "kind",         "coerced_type",   "sign_extend", "can_flatten",
      "direct_align", "indirect_align", "byval",       "indirect_addr_space",
      "inreg",        "sret_after_this"};
  for (NamedAttribute entry : dict)
    if (!llvm::is_contained(knownKeys, entry.getName().getValue()))
      return emitError() << "unknown key '" << entry.getName().getValue()
                         << "' in classification dictionary; allowed keys are "
                         << llvm::join(ArrayRef(knownKeys), ", ");

  StringRef kind = kindAttr.getValue();
  auto coerced = dict.getAs<TypeAttr>("coerced_type");
  bool inReg = getBoolEntry(dict, "inreg", false);

  if (kind == "direct") {
    llvm::MaybeAlign align;
    if (auto alignAttr = dict.getAs<IntegerAttr>("direct_align")) {
      int64_t value = alignAttr.getInt();
      if (value <= 0 || !llvm::isPowerOf2_64(value))
        return emitError()
               << "'direct_align' must be a positive power of 2; got " << value;
      align = llvm::Align(value);
    }
    auto ac = ArgClassification::getDirect(
        coerced ? coerced.getValue() : Type(), /*offset=*/0, align);
    ac.setCanFlatten(getBoolEntry(dict, "can_flatten", true));
    ac.setInReg(inReg);
    return ac;
  }

  if (kind == "extend") {
    if (!coerced)
      return emitError() << "kind='extend' requires 'coerced_type' TypeAttr";
    auto ac = ArgClassification::getExtend(
        coerced.getValue(), getBoolEntry(dict, "sign_extend", false));
    ac.setInReg(inReg);
    return ac;
  }

  if (kind == "indirect" || kind == "indirect_aliased") {
    auto alignAttr = dict.getAs<IntegerAttr>("indirect_align");
    if (!alignAttr)
      return emitError() << "kind='" << kind
                         << "' requires 'indirect_align' IntegerAttr";
    int64_t value = alignAttr.getInt();
    if (value <= 0 || !llvm::isPowerOf2_64(value))
      return emitError()
             << "'indirect_align' must be a positive power of 2; got " << value;
    llvm::Align align(value);
    unsigned addrSpace = 0;
    if (auto asAttr = dict.getAs<IntegerAttr>("indirect_addr_space")) {
      if (asAttr.getInt() < 0)
        return emitError() << "'indirect_addr_space' must be non-negative; got "
                           << asAttr.getInt();
      addrSpace = asAttr.getInt();
    }
    if (kind == "indirect_aliased") {
      if (dict.get("byval"))
        return emitError() << "kind='indirect_aliased' does not take 'byval'";
      return ArgClassification::getIndirectAliased(align, addrSpace);
    }
    auto ac = ArgClassification::getIndirect(
        align, getBoolEntry(dict, "byval", true), addrSpace);
    ac.setInReg(inReg);
    ac.setSRetAfterThis(getBoolEntry(dict, "sret_after_this", false));
    return ac;
  }

  if (kind == "ignore")
    return ArgClassification::getIgnore();
  if (kind == "expand")
    return ArgClassification::getExpand();
  return emitError() << "unknown kind='" << kind
                     << "'; expected one of direct, extend, indirect, "
                        "indirect_aliased, ignore, expand";
}

// Parse a `{return = {...}, args = [{...}, ...]}` classification.
static FailureOr<FunctionClassification>
parseFunctionClassification(DictionaryAttr attr,
                            function_ref<InFlightDiagnostic()> emitError) {
  auto returnDict = attr.getAs<DictionaryAttr>("return");
  if (!returnDict)
    return emitError() << "missing required 'return' DictionaryAttr";
  auto args = attr.getAs<ArrayAttr>("args");
  if (!args)
    return emitError() << "missing required 'args' ArrayAttr";
  for (NamedAttribute entry : attr) {
    StringRef key = entry.getName().getValue();
    if (key != "return" && key != "args")
      return emitError() << "unknown top-level key '" << key
                         << "'; only 'return' and 'args' are allowed";
  }

  FunctionClassification fc;
  FailureOr<ArgClassification> ret =
      parseArgClassification(returnDict, emitError);
  if (failed(ret))
    return failure();
  fc.returnInfo = *ret;
  for (Attribute arg : args) {
    auto dict = dyn_cast<DictionaryAttr>(arg);
    if (!dict)
      return emitError() << "'args' entries must be DictionaryAttrs";
    FailureOr<ArgClassification> ac = parseArgClassification(dict, emitError);
    if (failed(ac))
      return failure();
    fc.argInfos.push_back(*ac);
  }
  return fc;
}

namespace {

// Both test drivers classify only declared parameters, so neither can describe
// an operand passed through an ellipsis.
class TestClassifier : public CIRABIClassifier {
public:
  FailureOr<FunctionClassification>
  classifyVariadicCall(CIRCallOpInterface call, FuncOp) final {
    return call->emitOpError()
           << "variadic arguments not yet implemented in CallConvLowering";
  }
};

// Classifies with classifyForTest, for tests that need a target-independent
// driver.
class TestTargetClassifier final : public TestClassifier {
public:
  explicit TestTargetClassifier(const DataLayout &dl) : dl(dl) {}

  FailureOr<FunctionClassification> classifyFunction(FuncOp func) final {
    return classifyForTest(func.getFunctionType(), dl);
  }

  FailureOr<FunctionClassification>
  classifyIndirectCall(CIRCallOpInterface call) final {
    FuncType funcTy = getIndirectCalleeType(call);
    if (call.getNumArgOperands() > funcTy.getNumInputs())
      return classifyVariadicCall(call, {});
    return classifyForTest(funcTy, dl);
  }

  FailureOr<ArgClassification> classifyVAArg(VAArgOp vaArg) final {
    return vaArg->emitOpError()
           << "not yet implemented in CallConvLowering for the test target";
  }

private:
  const DataLayout &dl;
};

// Reads a pre-built classification from a function attribute, so a test can
// inject any classification (including shapes no target produces) without
// depending on a real ABI target.
class InjectedClassifier final : public TestClassifier {
public:
  explicit InjectedClassifier(StringRef attrName) : attrName(attrName) {}

  FailureOr<FunctionClassification> classifyFunction(FuncOp func) final {
    auto attr = llvm::dyn_cast_if_present<DictionaryAttr>(
        func->getAttrs().get(attrName));
    if (!attr)
      return func.emitOpError()
             << "missing classification attribute '" << attrName
             << "' (CallConvLowering driver mode 'classification-attr')";
    FailureOr<FunctionClassification> fc =
        parseFunctionClassification(attr, [&]() { return func.emitOpError(); });
    // The attribute carries no return type.
    if (succeeded(fc))
      fc->returnsVoid = isa<VoidType>(func.getFunctionType().getReturnType());
    return fc;
  }

  // The attribute is on the callee, which an indirect call does not name.
  FailureOr<FunctionClassification>
  classifyIndirectCall(CIRCallOpInterface call) final {
    return call->emitOpError() << "indirect call cannot be classified in the "
                                  "'classification-attr' driver mode";
  }

  FailureOr<ArgClassification> classifyVAArg(VAArgOp vaArg) final {
    return vaArg->emitOpError() << "cannot be classified in the "
                                   "'classification-attr' driver mode";
  }

private:
  std::string attrName;
};

} // namespace

std::unique_ptr<CIRABIClassifier>
cir::createTestTargetABIClassifier(const DataLayout &dl) {
  return std::make_unique<TestTargetClassifier>(dl);
}

std::unique_ptr<CIRABIClassifier>
cir::createInjectedABIClassifier(StringRef attrName) {
  return std::make_unique<InjectedClassifier>(attrName);
}
