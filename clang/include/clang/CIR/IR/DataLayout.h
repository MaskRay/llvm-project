//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Sizes and alignments of types on the target.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_DATALAYOUT_H
#define CLANG_CIR_IR_DATALAYOUT_H

#include "clang/CIR/IR/Operation.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/TypeSize.h"

namespace cir {
class DataLayoutSpecAttr;
class Module;
namespace ptr {
class MemorySpaceAttrInterface;
}

// What a data layout says about the target. Sizes and alignments are in bits.
struct TargetLayout {
  bool bigEndian = false;
  // The entries of C++ vtables are 32-bit offsets.
  bool relativeVTables = false;
  unsigned allocaAddrSpace = 0, globalsAddrSpace = 0, programAddrSpace = 0;
  // TargetInfo::getBitIntMaxAlign().
  uint64_t bitIntMaxAlign = 64;
  // TargetInfo::getMaxVectorAlign(), 0 if there is no limit.
  uint64_t vectorMaxAlign = 0;
  // Pointers of every address space, from the default one's #cir.ptr_spec.
  uint64_t pointerSize = 64, pointerABIAlign = 64, pointerPreferredAlign = 64,
           pointerIndexSize = 64;
  // The entries of iN, with alignments in bytes.
  struct IntegerAlign {
    unsigned width;
    uint64_t abi, preferred;
  };
  SmallVector<IntegerAlign, 8> integers;

  // The inverse of what CIRGen attaches to a module. Null gives the defaults.
  static const TargetLayout &get(DataLayoutSpecAttr spec);
};

class DataLayout {
public:
  const TargetLayout &target;

  explicit DataLayout(Module module);

  bool isBigEndian() const { return target.bigEndian; }
  unsigned getProgramAddressSpace() const { return target.programAddrSpace; }

  llvm::TypeSize getTypeSizeInBits(Type ty) const;
  // In bytes, rounded up.
  llvm::TypeSize getTypeSize(Type ty) const {
    llvm::TypeSize bits = getTypeSizeInBits(ty);
    return {llvm::divideCeil(bits.getKnownMinValue(), 8), bits.isScalable()};
  }
  // In bytes.
  uint64_t getTypeABIAlignment(Type ty) const;
  uint64_t getTypePreferredAlignment(Type ty) const;
  llvm::Align getAlignment(Type ty, bool useABIAlign) const {
    return llvm::Align(useABIAlign ? getTypeABIAlignment(ty)
                                   : getTypePreferredAlignment(ty));
  }
  llvm::Align getABITypeAlign(Type ty) const { return getAlignment(ty, true); }

  // The alignment in bytes that the source language requires of an object. ABI
  // classification, coercion temporaries and accesses with no explicit
  // alignment use it; record layout and array strides use the ABI alignment.
  uint64_t getTypeLanguageAlignment(Type ty) const;

  // The most bytes that a store of the type overwrites.
  llvm::TypeSize getTypeStoreSize(Type ty) const { return getTypeSize(ty); }
  llvm::TypeSize getTypeStoreSizeInBits(Type ty) const {
    return getTypeStoreSize(ty) * 8;
  }
  // The distance in bytes between consecutive objects.
  llvm::TypeSize getTypeAllocSize(Type ty) const {
    return llvm::alignTo(getTypeStoreSize(ty), getTypeABIAlignment(ty));
  }
  llvm::TypeSize getTypeAllocSizeInBits(Type ty) const {
    return getTypeAllocSize(ty) * 8;
  }
  bool typeSizeEqualsStoreSize(Type ty) const {
    return getTypeSizeInBits(ty) == getTypeStoreSizeInBits(ty);
  }

  // `ty` is a PointerType.
  uint64_t getTypeIndexBitwidth(Type ty) const;
  Type getIntPtrType(Type ty) const;

  // Null for address space 0.
  ptr::MemorySpaceAttrInterface getAllocaAddrSpace(Context *ctx) const;
  ptr::MemorySpaceAttrInterface getDefaultGlobalsAddrSpace(Context *ctx) const;
  ptr::MemorySpaceAttrInterface getProgramAddrSpace(Context *ctx) const;

private:
  // In bytes, for the builtin integer types.
  uint64_t getIntegerAlignment(unsigned width, bool abi) const;

  // Its cir.record_layouts give the alignment of records.
  Operation *module;
};

} // namespace cir

#endif // CLANG_CIR_IR_DATALAYOUT_H
