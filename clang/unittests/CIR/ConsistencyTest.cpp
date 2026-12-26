//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Hooks.h"

#include <gtest/gtest.h>

using namespace cir;

namespace {

#if GTEST_HAS_DEATH_TEST
TEST(CIRConsistencyTest, UseInOtherFunction) {
  Context context;
  Owning<Module> module = parseModule(R"CIR(
!s32i = !cir.int<s, 32>
module {
  cir.func @f(%arg0: !s32i) {
    %0 = cir.not %arg0 : !s32i
    cir.return
  }
  cir.func @g(%arg0: !s32i) {
    cir.return
  }
}
)CIR",
                                      &context);
  ASSERT_TRUE(module);
  checkConsistency(*module);

  SmallVector<FuncOp> funcs(module->getOps<FuncOp>());
  Operation use = funcs[0].getBody().front().front();
  Value old = use.getOperand(0);
  use.setOperand(0, funcs[1].getBody().getArgument(0));
  EXPECT_DEATH(checkConsistency(*module), "uses a value that is defined "
                                          "elsewhere");
  use.setOperand(0, old);
  checkConsistency(*module);
}
#endif

TEST(CIROperationTest, ManyRegionsAndSuccessors) {
  constexpr unsigned n = 70000;
  Context context;
  Owning<Block> block(Block::create(&context));
  SmallVector<Block> successors(n, block.get());
  SmallVector<Owning<Region>> regions(n);
  regions.back() = Owning<Region>(Region::create(&context));
  regions.back().get().push_back(Block::create(&context));
  SmallVector<Type> types(300, IntType::get(&context, 32, true));

  Operation op =
      Operation::create(UnknownLoc::get(&context), TryOp::info, types, {},
                        /*fieldData=*/nullptr, successors, regions);
  EXPECT_EQ(op.getNumRegions(), n);
  EXPECT_EQ(op.getNumSuccessors(), n);
  EXPECT_EQ(op.getNumResults(), 300u);
  EXPECT_TRUE(op.getRegion(n - 2).empty());
  EXPECT_EQ(op.getRegion(n - 1).getParentOp(), op);
  EXPECT_FALSE(op.getRegion(n - 1).empty());
  EXPECT_EQ(op.getSuccessor(n - 1), block.get());
  op.destroy();
  EXPECT_TRUE(block.get().hasNoPredecessors());
}

// The dominator trees index blocks by number.
TEST(CIRRegionTest, MoveBlocks) {
  Context context;
  Location loc = UnknownLoc::get(&context);
  Owning<Region> from(Region::create(&context)), to(Region::create(&context));
  SmallVector<Block> a, b;
  for (unsigned i = 0; i != 4; ++i) {
    a.push_back(from.get().emplaceBlock(&context));
    b.push_back(to.get().emplaceBlock(&context));
  }
  OpBuilder builder(&context);
  auto branch = [&](Block src, Block dst) {
    builder.setInsertionPointToEnd(src);
    BrOp::create(builder, loc, dst);
  };
  branch(b[0], a[1]);
  branch(a[1], a[2]);
  branch(a[2], b[1]);

  // An empty range, then a[1] and a[2], and a move in one region.
  to.get().splice(b[1].getIterator(), from.get(), a[1].getIterator(),
                  a[1].getIterator());
  to.get().splice(b[1].getIterator(), from.get(), a[1].getIterator(),
                  a[3].getIterator());
  b[3].moveBefore(b[2]);
  b[2].moveBefore(b[2]);
  EXPECT_TRUE(llvm::equal(from.get(), ArrayRef({a[0], a[3]})));
  EXPECT_TRUE(
      llvm::equal(to.get(), ArrayRef({b[0], a[1], a[2], b[1], b[3], b[2]})));
  EXPECT_EQ(a[1].getParent(), to.get());
  EXPECT_EQ(a[3].getPrevNode(), a[0]);
  EXPECT_FALSE(a[3].getNextNode());
  llvm::SmallDenseSet<unsigned> numbers;
  for (Block block : to.get()) {
    EXPECT_TRUE(numbers.insert(block.getNumber()).second);
    EXPECT_LT(block.getNumber(), to.get().getMaxBlockNumber());
  }

  DominanceInfo dom;
  EXPECT_TRUE(dom.dominates(a[1], b[1]));
  EXPECT_FALSE(dom.dominates(b[1], a[2]));

  b[3].erase();
  EXPECT_EQ(b[1].getNextNode(), b[2]);
  to.get().takeBody(from.get());
  EXPECT_TRUE(from.get().empty());
  EXPECT_EQ(to.get().front(), a[0]);
  EXPECT_EQ(to.get().back(), a[3]);
}

} // namespace
