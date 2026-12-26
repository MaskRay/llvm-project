//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/BodyMemory.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Hooks.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <gtest/gtest.h>
#include <sys/mman.h>

using namespace cir;

namespace {

bool isResident(Operation op) {
  size_t pageSize = llvm::sys::Process::getPageSizeEstimate();
  auto page =
      reinterpret_cast<uintptr_t>(op.getAsOpaquePointer()) & ~(pageSize - 1);
  unsigned char resident = 0;
  EXPECT_EQ(mincore(reinterpret_cast<void *>(page), pageSize, &resident), 0);
  return resident & 1;
}

std::string print(Operation op) {
  std::string text;
  llvm::raw_string_ostream(text) << op;
  return text;
}

TEST(CIRBodyMemoryTest, Release) {
  // Large enough for a batch each.
  std::string ir = "!s32i = !cir.int<s, 32>\nmodule {\n";
  for (const char *name : {"a", "kept", "b", "c"}) {
    ir += std::string("  cir.func @") + name + "() {\n";
    ir += "    %0 = cir.const #cir.int<1> : !s32i\n";
    for (unsigned i = 1; i != 10000; ++i)
      ir += "    %" + std::to_string(i) + " = cir.not %" +
            std::to_string(i - 1) + " : !s32i\n";
    ir += "    cir.return\n  }\n";
  }
  ir += "  cir.func private @declared()\n}\n";

  Context context;
  Module module = parseModule(ir, &context).release();
  ASSERT_TRUE(module);
  SmallVector<FuncOp> funcs(module.getOps<FuncOp>());
  ASSERT_EQ(funcs.size(), 5u);
  SmallVector<Operation> middles;
  for (FuncOp func : ArrayRef(funcs).drop_back())
    middles.push_back(*std::next(func.getBody().front().begin(), 5000));
  std::string kept = print(funcs[1]), c = print(funcs[3]);

  BodyMemory bodies(module, [&](Operation op) { return op == funcs[1]; });
  for (Operation op : middles)
    EXPECT_TRUE(isResident(op));

  bodies.releaseUpTo(funcs[0]);
  EXPECT_FALSE(isResident(middles[0]));
  EXPECT_TRUE(isResident(middles[2]));

  bodies.releaseUpTo(funcs[2]);
  EXPECT_FALSE(isResident(middles[2]));
  // A lookup does not touch the bodies that are released.
  Users users(context);
  EXPECT_EQ(users.getOnlyUser(middles[3].getResult(0)),
            middles[3].getNextNode());
  EXPECT_EQ(print(funcs[1]), kept);
  EXPECT_EQ(print(funcs[3]), c);

  // The functions themselves are still valid.
  EXPECT_EQ(funcs[0].getSymName(), "a");
  EXPECT_FALSE(funcs[0].isDeclaration());
  EXPECT_TRUE(funcs[4].isDeclaration());
}

} // namespace
