//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace cir;

DataLayout::DataLayout(Module module)
    : target(TargetLayout::get(module.getDataLayoutSpec())),
      module(module.getOperation()) {}

// The entry of iN, `dense<[abi, preferred]>` or `dense<n>` in bits, also covers
// narrower integers without an entry. The widest one covers wider integers.
uint64_t DataLayout::getIntegerAlignment(unsigned width, bool abi) const {
  const TargetLayout::IntegerAlign *best = nullptr;
  for (const TargetLayout::IntegerAlign &entry : target.integers)
    if (!best || (best->width < width
                      ? entry.width > best->width
                      : entry.width >= width && entry.width < best->width))
      best = &entry;
  if (uint64_t align = best ? (abi ? best->abi : best->preferred) : 0)
    return align;
  if (abi && width >= 64)
    return 4;
  return llvm::PowerOf2Ceil(llvm::divideCeil(width, 8));
}

llvm::TypeSize DataLayout::getTypeSizeInBits(Type ty) const {
  if (auto intTy = dyn_cast<IntegerType>(ty))
    return llvm::TypeSize::getFixed(intTy.getWidth());
  assert(isSized(ty) && "Cannot getTypeInfo() on a type that is unsized!");

  // FIXME(cir): This does not account for different address spaces, and relies
  // on CIR's data layout to give the proper ABI-specific type width.
  assert(!MissingFeatures::addressSpace());
  return cast<DataLayoutTypeInterface>(ty).getTypeSizeInBits(*this);
}

uint64_t DataLayout::getTypeABIAlignment(Type ty) const {
  if (auto intTy = dyn_cast<IntegerType>(ty))
    return getIntegerAlignment(intTy.getWidth(), /*abi=*/true);
  return cast<DataLayoutTypeInterface>(ty).getABIAlignment(*this);
}

uint64_t DataLayout::getTypePreferredAlignment(Type ty) const {
  if (auto intTy = dyn_cast<IntegerType>(ty))
    return getIntegerAlignment(intTy.getWidth(), /*abi=*/false);
  return cast<DataLayoutTypeInterface>(ty).getPreferredAlignment(*this);
}

uint64_t DataLayout::getTypeLanguageAlignment(Type ty) const {
  auto maxMemberAlignment = [&](ArrayRef<Type> members) {
    uint64_t align = 1;
    for (Type member : members)
      align = std::max(align, getTypeLanguageAlignment(member));
    return align;
  };
  return llvm::TypeSwitch<Type, uint64_t>(ty)
      .Case([&](IntType intTy) -> uint64_t {
        if (intTy.isBitInt())
          return intTy.getBitIntAlignRequirement(target.bitIntMaxAlign);
        return getTypeABIAlignment(intTy);
      })
      .Case([&](RecordType recTy) -> uint64_t {
        if (RecordLayoutAttr recLayout =
                tryGetRecordLayout(Module(module), recTy.getName()))
          return recLayout.getRecordAlign();
        // A record without a layout entry, such as one in hand-written CIR.
        assert(recTy.isComplete() && "Cannot get layout of incomplete records");
        if (recTy.getPacked())
          return 1;
        return maxMemberAlignment(recTy.getMembers());
      })
      .Case([&](VectorType vecTy) -> uint64_t {
        // An SVE data vector is 16-byte aligned and an SVE predicate is
        // 2-byte aligned, regardless of its length.
        if (vecTy.getKind() == VectorAbiKind::SVEData)
          return 16;
        if (vecTy.getKind() == VectorAbiKind::SVEPredicate)
          return 2;
        uint64_t align = getTypeABIAlignment(vecTy);
        if (target.vectorMaxAlign)
          return std::min(align, target.vectorMaxAlign / 8);
        return align;
      })
      .Case<ArrayType, ComplexType, MatrixType>(
          [&](auto elementsTy) -> uint64_t {
            return getTypeLanguageAlignment(elementsTy.getElementType());
          })
      .Case([&](SveTupleType tupleTy) -> uint64_t {
        return getTypeLanguageAlignment(tupleTy.getVectorType());
      })
      .Case([&](BitFieldType bitFieldTy) -> uint64_t {
        if (Type storage = bitFieldTy.getStorageType())
          return getTypeLanguageAlignment(storage);
        return 1;
      })
      .Default([&](Type ty) { return getTypeABIAlignment(ty); });
}

uint64_t DataLayout::getTypeIndexBitwidth(Type ty) const {
  assert(isa<PointerType>(ty) && "Expected pointer type");
  return target.pointerIndexSize;
}

Type DataLayout::getIntPtrType(Type ty) const {
  assert(isa<PointerType>(ty) && "Expected pointer type");
  return IntType::get(ty.getContext(), getTypeSizeInBits(ty), false);
}

static ptr::MemorySpaceAttrInterface getAddrSpace(Context *ctx, unsigned n) {
  if (!n)
    return {};
  return TargetAddressSpaceAttr::get(ctx, n);
}

ptr::MemorySpaceAttrInterface
DataLayout::getAllocaAddrSpace(Context *ctx) const {
  return getAddrSpace(ctx, target.allocaAddrSpace);
}

ptr::MemorySpaceAttrInterface
DataLayout::getDefaultGlobalsAddrSpace(Context *ctx) const {
  return getAddrSpace(ctx, target.globalsAddrSpace);
}

ptr::MemorySpaceAttrInterface
DataLayout::getProgramAddrSpace(Context *ctx) const {
  return getAddrSpace(ctx, target.programAddrSpace);
}
