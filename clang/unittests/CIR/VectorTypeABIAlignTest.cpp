//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Unit tests for VectorType::getABIAlignment and the language alignment of
// vectors.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "gtest/gtest.h"
#include <optional>

using namespace cir;

namespace {

class VectorTypeABIAlignTest : public ::testing::Test {
protected:
  Context context;

  struct Alignments {
    uint64_t abi;
    uint64_t language;
  };

  // Adds the entry that caps vector alignment at `maxAlignBits`.
  void setMaxAlign(Module module, uint32_t maxAlignBits) {
    module.setDataLayoutSpec(DataLayoutSpecAttr::get(
        &context,
        "!cir.vector<1 x !cir.int<u, 8>> = #cir.vector_spec<max_align = " +
            std::to_string(maxAlignBits) + ">"));
  }

  // The ABI and language alignments of a vector of `size` elements of
  // `elementType`, in a module whose #cir.vector_spec entry caps vector
  // alignment at `maxAlignBits`, if given.
  Alignments alignments(Type elementType, uint64_t size,
                        std::optional<uint32_t> maxAlignBits = std::nullopt) {
    VectorType ty = VectorType::getFixed(elementType, size);
    auto module = Module::create(UnknownLoc::get(&context));
    if (maxAlignBits)
      setMaxAlign(module, *maxAlignBits);
    DataLayout dl(module);
    Alignments result{dl.getTypeABIAlignment(ty),
                      dl.getTypeLanguageAlignment(ty)};
    module->erase();
    return result;
  }

  uint64_t abiAlign(Type elementType, uint64_t size) {
    return alignments(elementType, size).abi;
  }

  Type f32() { return SingleType::get(&context); }
  Type f64() { return DoubleType::get(&context); }
  Type u8() { return IntType::get(&context, 8, /*isSigned=*/false); }
};

// The hook answers in bytes, so a vector holding one double aligns to 8 and
// not to its 64-bit size.
TEST_F(VectorTypeABIAlignTest, AlignmentIsInBytes) {
  EXPECT_EQ(abiAlign(f64(), 1), 8u);
  EXPECT_EQ(abiAlign(f32(), 1), 4u);
}

// A size that is already a power of two keeps it rather than rounding to the
// next one up.
TEST_F(VectorTypeABIAlignTest, ExactPowerOfTwoSizeIsUnchanged) {
  EXPECT_EQ(abiAlign(f32(), 4), 16u);
  EXPECT_EQ(abiAlign(f32(), 8), 32u);
  EXPECT_EQ(abiAlign(f32(), 16), 64u);
}

// An element count that is not a power of two rounds the byte size up.
TEST_F(VectorTypeABIAlignTest, NonPowerOfTwoElementCountRoundsUp) {
  EXPECT_EQ(abiAlign(f32(), 3), 16u);
  EXPECT_EQ(abiAlign(f64(), 3), 32u);
}

// AArch64's MaxVectorAlign is 128 bits. The language alignment of a vector
// wider than 16 bytes is 16. The ABI alignment is not capped.
TEST_F(VectorTypeABIAlignTest, MaxAlignCapsLanguageAlignment) {
  Alignments v8f32 = alignments(f32(), 8, 128);
  EXPECT_EQ(v8f32.abi, 32u);
  EXPECT_EQ(v8f32.language, 16u);

  Alignments v4f32 = alignments(f32(), 4, 128);
  EXPECT_EQ(v4f32.abi, 16u);
  EXPECT_EQ(v4f32.language, 16u);

  Alignments v1f32 = alignments(f32(), 1, 128);
  EXPECT_EQ(v1f32.abi, 4u);
  EXPECT_EQ(v1f32.language, 4u);

  // 17 x i8 occupies 17 bytes. Its ABI alignment is 32 bytes.
  Alignments v17u8 = alignments(u8(), 17, 128);
  EXPECT_EQ(v17u8.abi, 32u);
  EXPECT_EQ(v17u8.language, 16u);
}

// A cap above the ABI alignment leaves the language alignment equal to it.
TEST_F(VectorTypeABIAlignTest, MaxAlignAboveABIAlignIsUnused) {
  Alignments v8f32 = alignments(f32(), 8, 512);
  EXPECT_EQ(v8f32.abi, 32u);
  EXPECT_EQ(v8f32.language, 32u);
}

// Without a #cir.vector_spec entry the language alignment equals the ABI
// alignment.
TEST_F(VectorTypeABIAlignTest, NoMaxAlignEntry) {
  Alignments v8f32 = alignments(f32(), 8);
  EXPECT_EQ(v8f32.abi, 32u);
  EXPECT_EQ(v8f32.language, 32u);
}

// The cap applies to the language alignment only. A 36-byte v9f32 keeps an
// ABI alignment of 64, which sets its allocation size, the stride of an array
// of it, and its placement in a record, as for the LLVM type <9 x float>.
TEST_F(VectorTypeABIAlignTest, MaxAlignLeavesABIAlignment) {
  auto module = Module::create(UnknownLoc::get(&context));
  setMaxAlign(module, 128);
  DataLayout dl(module);

  VectorType v9f32 = VectorType::getFixed(f32(), 9);
  EXPECT_EQ(dl.getTypeABIAlignment(v9f32), 64u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(v9f32), 16u);
  EXPECT_EQ(dl.getTypeSize(v9f32), 36u);
  EXPECT_EQ(dl.getTypeAllocSize(v9f32), 64u);

  auto arrayTy = ArrayType::get(v9f32, 2);
  EXPECT_EQ(dl.getTypeSize(arrayTy), 128u);
  EXPECT_EQ(dl.getTypeABIAlignment(arrayTy), 64u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(arrayTy), 16u);

  auto structTy = StructType::get(&context, StringAttr::get(&context, "T"),
                                  /*is_class=*/false);
  Type members[] = {v9f32, IntType::get(&context, 32, /*isSigned=*/true)};
  structTy.complete(members, /*packed=*/false,
                    RecordType::getAllDataKinds(members));
  EXPECT_EQ(structTy.getElementOffset(dl, 1), 64u);
  EXPECT_EQ(dl.getTypeSize(structTy), 128u);
  EXPECT_EQ(dl.getTypeABIAlignment(structTy), 64u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(structTy), 16u);

  module->erase();
}

// The language alignment of an SVE vector is 16 bytes for data and 2 bytes for
// a predicate, whether it is scalable or fixed-length. The ABI alignment
// follows the vector's size, as for a generic vector.
TEST_F(VectorTypeABIAlignTest, SVEVectorLanguageAlignment) {
  auto module = Module::create(UnknownLoc::get(&context));
  DataLayout dl(module);
  Type u1 = IntType::get(&context, 1, /*isSigned=*/false);

  auto svfloat32 = VectorType::getScalable(f32(), 4, VectorAbiKind::SVEData);
  EXPECT_EQ(dl.getTypeABIAlignment(svfloat32), 16u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(svfloat32), 16u);

  auto svbool = VectorType::getScalable(u1, 16, VectorAbiKind::SVEPredicate);
  EXPECT_EQ(dl.getTypeABIAlignment(svbool), 2u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(svbool), 2u);

  // A 512-bit fixed_float32_t.
  auto fixedFloat32 = VectorType::getFixed(f32(), 16, VectorAbiKind::SVEData);
  EXPECT_EQ(dl.getTypeABIAlignment(fixedFloat32), 64u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(fixedFloat32), 16u);

  // A 512-bit fixed_bool_t.
  auto fixedBool = VectorType::getFixed(u8(), 8, VectorAbiKind::SVEPredicate);
  EXPECT_EQ(dl.getTypeABIAlignment(fixedBool), 8u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(fixedBool), 2u);

  module->erase();
}

// An SVE count has the size of an svbool_t, a scalable 16 bits, and is 2-byte
// aligned.
TEST_F(VectorTypeABIAlignTest, SveCountLayout) {
  auto module = Module::create(UnknownLoc::get(&context));
  DataLayout dl(module);

  auto svcount = SveCountType::get(&context);
  EXPECT_TRUE(isSized(svcount));
  EXPECT_EQ(dl.getTypeSizeInBits(svcount), llvm::TypeSize::getScalable(16));
  EXPECT_EQ(dl.getTypeABIAlignment(svcount), 2u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(svcount), 2u);

  module->erase();
}

// An SVE tuple is the number of vectors times the size of its vector, and has
// the alignment of its vector.
TEST_F(VectorTypeABIAlignTest, SveTupleLayout) {
  auto module = Module::create(UnknownLoc::get(&context));
  DataLayout dl(module);
  Type u1 = IntType::get(&context, 1, /*isSigned=*/false);

  auto svfloat32 = VectorType::getScalable(f32(), 4, VectorAbiKind::SVEData);
  auto svfloat32x3 = SveTupleType::get(svfloat32, 3);
  EXPECT_TRUE(isSized(svfloat32x3));
  EXPECT_EQ(dl.getTypeSizeInBits(svfloat32x3),
            llvm::TypeSize::getScalable(384));
  EXPECT_EQ(dl.getTypeABIAlignment(svfloat32x3), 16u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(svfloat32x3), 16u);

  auto svbool = VectorType::getScalable(u1, 16, VectorAbiKind::SVEPredicate);
  auto svboolx4 = SveTupleType::get(svbool, 4);
  EXPECT_EQ(dl.getTypeSizeInBits(svboolx4), llvm::TypeSize::getScalable(64));
  EXPECT_EQ(dl.getTypeABIAlignment(svboolx4), 2u);
  EXPECT_EQ(dl.getTypeLanguageAlignment(svboolx4), 2u);

  module->erase();
}

} // namespace
