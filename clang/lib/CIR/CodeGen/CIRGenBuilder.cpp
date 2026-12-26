//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRGenBuilder.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace clang::CIRGen;

cir::Value CIRGenBuilderTy::maybeBuildArrayDecay(cir::Location loc,
                                                 cir::Value arrayPtr,
                                                 cir::Type eltTy) {
  const auto arrayPtrTy = cir::cast<cir::PointerType>(arrayPtr.getType(*this));
  const auto arrayTy = cir::dyn_cast<cir::ArrayType>(arrayPtrTy.getPointee());

  if (arrayTy) {
    const cir::PointerType flatPtrTy =
        getPointerTo(arrayTy.getElementType(), arrayPtrTy.getAddrSpace());
    return cir::CastOp::create(*this, loc, flatPtrTy,
                               cir::CastKind::array_to_ptrdecay, arrayPtr);
  }

  assert(arrayPtrTy.getPointee() == eltTy &&
         "flat pointee type must match original array element type");
  return arrayPtr;
}

cir::Value CIRGenBuilderTy::getArrayElement(cir::Location arrayLocBegin,
                                            cir::Location arrayLocEnd,
                                            cir::Value arrayPtr,
                                            cir::Type eltTy, cir::Value idx,
                                            bool shouldDecay,
                                            cir::PtrOffsetFlags flags) {
  auto arrayPtrTy = cir::dyn_cast<cir::PointerType>(arrayPtr.getType(*this));
  assert(arrayPtrTy && "expected pointer type");
  // If the array pointer is not decayed, emit a GetElementOp.
  auto arrayTy = cir::dyn_cast<cir::ArrayType>(arrayPtrTy.getPointee());

  assert(cir::isa<cir::IntType>(idx.getType(*this)) &&
         cir::isValidFundamentalIntWidth(
             cir::cast<cir::IntType>(idx.getType(*this)).getWidth()));

  if (shouldDecay && arrayTy && arrayTy == eltTy) {
    auto eltPtrTy =
        getPointerTo(arrayTy.getElementType(), arrayPtrTy.getAddrSpace());
    return cir::GetElementOp::create(
        *this, arrayLocEnd, eltPtrTy, arrayPtr, idx,
        any(flags & cir::PtrOffsetFlags::InBounds),
        any(flags & cir::PtrOffsetFlags::NoUnsignedWrap));
  }

  // If we don't have sufficient type information, emit a PtrStrideOp.
  cir::Value basePtr = arrayPtr;
  if (shouldDecay)
    basePtr = maybeBuildArrayDecay(arrayLocBegin, arrayPtr, eltTy);
  return createPtrStride(arrayLocEnd, basePtr, idx, flags);
}

cir::ConstantOp CIRGenBuilderTy::getConstInt(cir::Location loc,
                                             llvm::APSInt intVal) {
  bool isSigned = intVal.isSigned();
  unsigned width = intVal.getBitWidth();
  cir::IntType t = isSigned ? getSIntNTy(width) : getUIntNTy(width);
  return getConstInt(loc, t,
                     isSigned ? intVal.getSExtValue() : intVal.getZExtValue());
}

cir::ConstantOp CIRGenBuilderTy::getConstInt(cir::Location loc,
                                             llvm::APInt intVal,
                                             bool isUnsigned) {
  return getConstInt(loc, llvm::APSInt(intVal, isUnsigned));
}

cir::ConstantOp CIRGenBuilderTy::getConstInt(cir::Location loc, cir::Type t,
                                             uint64_t c) {
  assert(cir::isa<cir::IntType>(t) && "expected cir::IntType");
  return cir::ConstantOp::create(*this, loc, cir::IntAttr::get(t, c));
}

cir::ConstantOp
clang::CIRGen::CIRGenBuilderTy::getConstFP(cir::Location loc, cir::Type t,
                                           llvm::APFloat fpVal) {
  assert(cir::isa<cir::FPTypeInterface>(t) && "expected floating point type");
  return cir::ConstantOp::create(*this, loc, cir::FPAttr::get(t, fpVal));
}

bool CIRGenBuilderTy::computeGlobalViewIndicesFromFlatOffset(
    int64_t offset, cir::Type ty, const cir::DataLayout &layout,
    llvm::SmallVectorImpl<int64_t> &indices) {
  if (!offset)
    return true;

  // Compute floor-division and a non-negative remainder. A negative flat
  // offset (e.g. from a pointer one element before the start of an array)
  // must translate to a negative array index with a non-negative remainder
  // so that the recursive call can descend into the element type without
  // a negative offset flowing into the record case below.
  auto getIndexAndNewOffset =
      [](int64_t offset, int64_t eltSize) -> std::pair<int64_t, int64_t> {
    int64_t divRet = offset / eltSize;
    int64_t modRet = offset % eltSize;
    if (modRet < 0) {
      divRet -= 1;
      modRet += eltSize;
    }
    return {divRet, modRet};
  };

  cir::Type subType =
      llvm::TypeSwitch<cir::Type, cir::Type>(ty)
          .Case<cir::ArrayType>([&](auto arrayTy) {
            int64_t eltSize = layout.getTypeAllocSize(arrayTy.getElementType());
            const auto [index, newOffset] =
                getIndexAndNewOffset(offset, eltSize);
            indices.push_back(index);
            offset = newOffset;
            return arrayTy.getElementType();
          })
          .Case<cir::RecordType>([&](auto recordTy) -> cir::Type {
            // A record can only be entered from its start. An offset before
            // the record, or at or past its end, designates an address outside
            // of the object, which no member index can reach.
            if (offset < 0)
              return {};
            ArrayRef<cir::Type> elts = recordTy.getMembers();
            int64_t pos = 0;
            for (size_t i = 0; i < elts.size(); ++i) {
              int64_t eltSize =
                  (int64_t)layout.getTypeAllocSize(elts[i]).getFixedValue();
              unsigned alignMask = layout.getABITypeAlign(elts[i]).value() - 1;
              if (recordTy.getPacked())
                alignMask = 0;
              // Union's fields have the same offset, so no need to change pos
              // here, we just need to find eltSize that is greater then the
              // required offset. The same is true for the similar union type
              // check below
              if (!recordTy.isUnion())
                pos = (pos + alignMask) & ~alignMask;
              if (offset < pos + eltSize) {
                indices.push_back(i);
                offset -= pos;
                return elts[i];
              }
              // No need to update pos here, see the comment above.
              if (!recordTy.isUnion())
                pos += eltSize;
            }
            return {};
          })
          .Case<cir::IntType>([&](cir::IntType intTy) -> cir::Type {
            // Integer element type: the offset is a flat element count.
            // This covers pointer arithmetic through a plain integer base,
            // e.g. a char* GlobalViewAttr whose pointee type is !s8i rather
            // than an array — the GEP is getelementptr i8, ptr @sym, i64 N.
            int64_t eltSize =
                (int64_t)layout.getTypeAllocSize(intTy).getFixedValue();
            assert(eltSize > 0 && "element size must be positive");
            const auto [index, newOffset] =
                getIndexAndNewOffset(offset, eltSize);
            // An integer has no subelements, so an offset into the middle of
            // one can't be indexed.
            if (newOffset)
              return {};
            indices.push_back(index);
            offset = newOffset;
            return intTy;
          })
          .Default([](cir::Type) -> cir::Type { return {}; });

  if (!subType)
    return false;

  return computeGlobalViewIndicesFromFlatOffset(offset, subType, layout,
                                                indices);
}

uint64_t CIRGenBuilderTy::computeOffsetFromGlobalViewIndices(
    const cir::DataLayout &layout, cir::Type ty,
    llvm::ArrayRef<int64_t> indices) {
  int64_t offset = 0;
  for (int64_t idx : indices) {
    if (auto recordTy = dyn_cast<cir::RecordType>(ty)) {
      offset += recordTy.getElementOffset(layout, idx);
      assert(idx < (int64_t)recordTy.getMembers().size());
      ty = recordTy.getMembers()[idx];
    } else if (auto arrayTy = dyn_cast<cir::ArrayType>(ty)) {
      ty = arrayTy.getElementType();
      offset += layout.getTypeAllocSize(ty) * idx;
    } else if (cir::isa<cir::IntType>(ty)) {
      // Integer element type: the index is a flat element count.
      offset += (int64_t)layout.getTypeAllocSize(ty).getFixedValue() * idx;
    } else if (cir::isa<cir::PointerType>(ty)) {
      // A global declared as a pointer, such as the vtable of a runtime class,
      // is viewed as an array of pointers.
      offset += (int64_t)layout.getTypeAllocSize(ty).getFixedValue() * idx;
    } else {
      llvm_unreachable("unexpected type");
    }
  }
  return offset;
}

cir::Attribute clang::CIRGen::CIRGenBuilderTy::getConstRecordOrZeroAttr(
    cir::ArrayAttr arrayAttr, cir::RecordType recordTy) {
  // Return zero or anonymous constant record.
  const bool isZero =
      llvm::all_of(arrayAttr, [&](cir::Attribute a) { return isNullValue(a); });
  if (isZero)
    return cir::ZeroAttr::get(recordTy);
  return cir::ConstRecordAttr::get(recordTy, arrayAttr);
}

// This can't be defined in Address.h because that file is included by
// CIRGenBuilder.h
Address Address::withElementType(CIRGenBuilderTy &builder,
                                 cir::Type elemTy) const {
  assert(!cir::MissingFeatures::addressOffset());
  assert(!cir::MissingFeatures::addressIsKnownNonNull());
  assert(!cir::MissingFeatures::addressPointerAuthInfo());

  return Address(builder.createPtrBitcast(getBasePointer(), elemTy), elemTy,
                 getAlignment());
}
