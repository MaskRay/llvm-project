//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lld/Common/Memory.h"
#include "gtest/gtest.h"
#include <cstdint>

using namespace lld;

namespace {
TEST(ArenaTest, AllocateAndAlign) {
  Arena a;
  void *p1 = a.allocate(1, 1);
  void *p2 = a.allocate(8, 16);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p2) % 16, 0u);
  EXPECT_NE(p1, p2);

  // Allocation larger than the initial 64 KiB slab.
  void *big = a.allocate(128 << 10, 64);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(big) % 64, 0u);
  memset(big, 0xab, 128 << 10);
}

TEST(ArenaTest, ResizeInPlace) {
  Arena a;
  void *p1 = a.allocate(3, 1);
#if !LLVM_ADDRESS_SANITIZER_BUILD && !defined(EXPENSIVE_CHECKS)
  // Sizes round up to 8, so 3 -> 5 stays in the same granule.
  EXPECT_TRUE(a.resizeInPlace(p1, 3, 5));
  EXPECT_TRUE(a.resizeInPlace(p1, 5, 64));
  EXPECT_TRUE(a.resizeInPlace(p1, 64, 32));
  // Non-top allocation cannot resize in place.
  void *p2 = a.allocate(16, 8);
  EXPECT_FALSE(a.resizeInPlace(p1, 32, 48));
  EXPECT_TRUE(a.resizeInPlace(p2, 16, 32));
#else
  EXPECT_FALSE(a.resizeInPlace(p1, 3, 64));
#endif
}

TEST(ArenaVectorTest, Basic) {
  Arena a;
  ArenaVector<uint64_t> v;
  EXPECT_TRUE(v.empty());
  v.reserve(a, 8);
  for (uint64_t i = 0; i != 8; ++i)
    v.pushBackAssumeCapacity(i * 3);
  EXPECT_TRUE(v.full());
  v.grow(a);
  v.pushBackAssumeCapacity(24);
  EXPECT_EQ(v.size(), 9u);
  for (uint64_t i = 0; i != 9; ++i)
    EXPECT_EQ(v.begin()[i], i * 3);

  v.shrinkToFit(a);
  EXPECT_TRUE(v.full());

  ArenaVector<uint64_t> moved = std::move(v);
  EXPECT_TRUE(v.empty());
  EXPECT_EQ(llvm::ArrayRef<uint64_t>(moved).back(), 24u);
  moved.clear();
  EXPECT_TRUE(moved.empty());
}

#if GTEST_HAS_DEATH_TEST && LLVM_ADDRESS_SANITIZER_BUILD
TEST(ArenaVectorTest, ShrinkToFitPoisonsExcess) {
  Arena a;
  ArenaVector<uint64_t> v;
  v.reserve(a, 4);
  v.pushBackAssumeCapacity(1);
  v.shrinkToFit(a);
  EXPECT_DEATH((void)*static_cast<volatile uint64_t *>(v.begin() + 1),
               "use-after-poison");
}
#endif

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG)
TEST(ArenaVectorTest, FreezeDeath) {
  Arena a;
  ArenaVector<int> v, w;
  v.reserve(a, 2);
  w.reserve(a, 1);
  v.pushBackAssumeCapacity(1);
  v.freeze();
  w.freeze();
  EXPECT_DEATH(v.grow(a), "grown while frozen");
  EXPECT_DEATH(w.pushBackAssumeCapacity(1), "modified while frozen");
  w.unfreeze();
  v.unfreeze();
  v.pushBackAssumeCapacity(2);
  EXPECT_EQ(v.size(), 2u);
}
#endif
} // namespace
