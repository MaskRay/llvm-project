//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/SymbolTable.h"

#include <gtest/gtest.h>

using namespace cir;

namespace {

class CIRCallOpTest : public ::testing::Test {
protected:
  OwningOpRef<Module> parse(StringRef ir) {
    OwningOpRef<Module> module =
        cast_or_null<Module>(parseModule(ir, &context));
    EXPECT_TRUE(module) << "failed to parse IR";
    return module;
  }

  Context context;
};

// A callee that carries func_info, a callee that carries none, an indirect
// call with no callee symbol at all, and a cir.try_call to the marked callee.
constexpr const char *moduleText = R"CIR(
!s32i = !cir.int<s, 32>
!rec_S = !cir.struct<"S" {data !s32i}>

module {
  cir.func @marked() func_info<#cir.cxx_ctor<!rec_S, default>> {
    cir.return
  }
  cir.func @plain() {
    cir.return
  }
  cir.func @caller(%arg0: !cir.ptr<!cir.func<()>>) {
    cir.call @marked() : () -> ()
    cir.call @plain() : () -> ()
    cir.call %arg0() : (!cir.ptr<!cir.func<()>>) -> ()
    cir.return
  }
  cir.func @try_caller() {
    cir.try_call @marked() ^bb1, ^bb2 : () -> ()
  ^bb1:
    cir.return
  ^bb2:
    cir.return
  }
}
)CIR";

TEST_F(CIRCallOpTest, ResolveCallee) {
  OwningOpRef<Module> module = parse(moduleText);
  ASSERT_TRUE(module);

  SmallVector<CallOp> calls;
  module->walk([&](CallOp op) { calls.push_back(op); });
  ASSERT_EQ(calls.size(), 3u);

  SymbolTableCache symbolTables;

  // A direct call resolves to its callee, and the caller can then read the
  // facts recorded on it, such as the func_info attribute.
  FuncOp marked = calls[0].resolveCallee(symbolTables);
  ASSERT_TRUE(marked);
  auto ctor = dyn_cast_or_null<CXXCtorAttr>(marked.getFuncInfoAttr());
  ASSERT_TRUE(ctor);
  EXPECT_EQ(ctor.getCtorKind(), CtorKind::Default);

  // A callee without func_info still resolves, and the attribute reads null.
  FuncOp plain = calls[1].resolveCallee(symbolTables);
  ASSERT_TRUE(plain);
  EXPECT_FALSE(plain.getFuncInfoAttr());

  // An indirect call has no callee symbol to resolve.
  EXPECT_FALSE(calls[2].resolveCallee(symbolTables));

  // cir.try_call resolves through the same implementation.
  SmallVector<TryCallOp> tryCalls;
  module->walk([&](TryCallOp op) { tryCalls.push_back(op); });
  ASSERT_EQ(tryCalls.size(), 1u);
  EXPECT_EQ(tryCalls[0].resolveCallee(symbolTables), marked);
}

// One direct and one indirect call that each pass a single argument carrying
// arg_attrs, and the same two forms of cir.try_call.
constexpr const char *argModuleText = R"CIR(
!s32i = !cir.int<s, 32>
!fty = !cir.func<(!s32i)>

module {
  cir.func @target(%a: !s32i) {
    cir.return
  }
  cir.func @caller(%fp: !cir.ptr<!fty>, %x: !s32i, %y: !s32i) {
    cir.call @target(%x) : (!s32i {cir.test = "arg0"}) -> ()
    cir.call %fp(%x) : (!cir.ptr<!fty>, !s32i {cir.test = "arg0"}) -> ()
    cir.return
  }
  cir.func @try_caller(%fp: !cir.ptr<!fty>, %x: !s32i, %y: !s32i) {
    cir.try_call @target(%x) ^bb1, ^bb3 : (!s32i) -> ()
  ^bb1:
    cir.try_call %fp(%x) ^bb2, ^bb3 : (!cir.ptr<!fty>, !s32i) -> ()
  ^bb2:
    cir.return
  ^bb3:
    cir.return
  }
}
)CIR";

// The callee of an indirect call is an operand but not an argument.
template <typename CallTy> static void checkArgAccessors(CallTy call) {
  auto caller = call->template getParentOfType<FuncOp>();
  Value fp = caller.getArgument(0);
  Value x = caller.getArgument(1), y = caller.getArgument(2);
  bool indirect = !call.getCalleeAttr();

  EXPECT_EQ(call.isIndirect(), indirect);
  ASSERT_EQ(call->getNumOperands(), indirect ? 2u : 1u);
  if (indirect) {
    EXPECT_EQ(call.getIndirectCall(), fp);
  }
  ASSERT_EQ(call.getNumArgOperands(), 1u);
  EXPECT_EQ(call.getArgOperand(0), x);
  ASSERT_EQ(call.getArgOperands().size(), 1u);
  EXPECT_EQ(call.getArgOperands()[0], x);

  call.setArg(0, y);
  EXPECT_EQ(call.getArgOperand(0), y);
  EXPECT_EQ(call->getOperand(indirect ? 1 : 0), y);
  if (indirect) {
    EXPECT_EQ(call.getIndirectCall(), fp);
  }
}

TEST_F(CIRCallOpTest, ArgOperands) {
  OwningOpRef<Module> module = parse(argModuleText);
  ASSERT_TRUE(module);

  SmallVector<CallOp> calls;
  module->walk([&](CallOp op) { calls.push_back(op); });
  ASSERT_EQ(calls.size(), 2u);
  EXPECT_FALSE(calls[0].isIndirect());
  EXPECT_TRUE(calls[1].isIndirect());
  for (CallOp call : calls) {
    checkArgAccessors(call);
    // arg_attrs describe the arguments, so they leave out the callee.
    ArrayAttr argAttrs = call.getArgAttrsAttr();
    ASSERT_TRUE(argAttrs);
    ASSERT_EQ(argAttrs.size(), 1u);
    EXPECT_EQ(cast<DictionaryAttr>(argAttrs[0]).get("cir.test"),
              StringAttr::get(&context, "arg0"));
  }

  SmallVector<TryCallOp> tryCalls;
  module->walk([&](TryCallOp op) { tryCalls.push_back(op); });
  ASSERT_EQ(tryCalls.size(), 2u);
  EXPECT_FALSE(tryCalls[0].isIndirect());
  EXPECT_TRUE(tryCalls[1].isIndirect());
  for (TryCallOp call : tryCalls)
    checkArgAccessors(call);

  EXPECT_TRUE(succeeded(verify(module->getOperation())));
}

} // namespace
