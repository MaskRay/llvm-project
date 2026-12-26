//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRAliasAnalysis.h"
#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"
#include "clang/CIR/Dialect/Analysis/CIRPointsToAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Alias analysis
//===----------------------------------------------------------------------===//

static StringRef getTestName(Operation op) {
  return llvm::cast<StringAttr>(op.getAttrs().get("test.ptr")).getValue();
}

static void printValue(const Tables &t, Value value) {
  raw_ostream &os = llvm::errs();
  if (Operation op = value.getDefiningOp(t)) {
    os << getTestName(op) << '#' << OpResult(value).getResultNumber(t);
    return;
  }
  BlockArgument arg(value);
  Block block = arg.getOwner(t);
  Region region = block.getParent();
  os << getTestName(region.getParentOp()) << ".region"
     << region.getRegionNumber();
  if (!block.isEntryBlock())
    os << ".block" << std::distance(region.begin(), block.getIterator());
  os << '#' << arg.getArgNumber(t);
}

// Queries the results and region arguments of the operations of each function
// that have a `test.ptr` attribute, against each other or, if `modRef`,
// against those operations.
static void printAliasQueries(Module module, bool modRef) {
  raw_ostream &os = llvm::errs();
  AliasAnalysis aliasAnalysis(module);
  for (FuncOp func : module.getOps<FuncOp>()) {
    os << "Testing : " << func.getSymNameAttr() << '\n';

    SmallVector<Operation> ops;
    SmallVector<Value, 32> values;
    func->walk([&](Operation op) {
      if (!op.getAttrs().get("test.ptr"))
        return;
      ops.push_back(op);
      llvm::append_range(values, op.getResults());
      for (Region region : op.getRegions())
        for (Block block : region)
          llvm::append_range(values, block.getArguments());
    });

    for (auto [i, value] : llvm::enumerate(values)) {
      if (modRef) {
        for (Operation op : ops) {
          os << getTestName(op) << " -> ";
          printValue(module, value);
          os << ": " << aliasAnalysis.getModRef(op, value) << '\n';
        }
        continue;
      }
      for (Value other : ArrayRef(values).take_front(i)) {
        printValue(module, other);
        os << " <-> ";
        printValue(module, value);
        os << ": " << aliasAnalysis.alias(other, value) << '\n';
      }
    }
  }
}

namespace {
struct TestAliasAnalysisPass : Pass {
  TestAliasAnalysisPass()
      : Pass("TestCIRAliasAnalysisPass", "test-cir-alias-analysis") {}
  void runOnModule() override {
    printAliasQueries(getModule(), /*modRef=*/false);
  }
};

struct TestAliasAnalysisModRefPass : Pass {
  TestAliasAnalysisModRefPass()
      : Pass("TestCIRAliasAnalysisModRefPass",
             "test-cir-alias-analysis-modref") {}
  void runOnModule() override {
    printAliasQueries(getModule(), /*modRef=*/true);
  }
};

//===----------------------------------------------------------------------===//
// Function exit analysis
//===----------------------------------------------------------------------===//

struct TestFunctionExitAnalysisPass : Pass {
  TestFunctionExitAnalysisPass()
      : Pass("TestCIRFunctionExitAnalysisPass",
             "test-cir-function-exit-analysis") {}
  void runOnModule() override {
    for (const FunctionExitResult &result : analyzeFunctionExits(getModule()))
      result.emitRemark();
  }
};

//===----------------------------------------------------------------------===//
// Points-to analysis
//===----------------------------------------------------------------------===//

// Reports the results as remarks, which the tests check.
struct TestPointsToAnalysisPass : Pass {
  TestPointsToAnalysisPass()
      : Pass("TestCIRPointsToAnalysisPass", "test-cir-points-to") {}

  // The limits of the analysis can be overridden.
  LogicalResult setOption(StringRef key, StringRef value) override {
    unsigned *limit = llvm::StringSwitch<unsigned *>(key)
                          .Case("max-operations", &limits.maxOperations)
                          .Case("min-work", &limits.minWork)
                          .Case("work-per-operation", &limits.workPerOperation)
                          .Case("max-set-size", &limits.maxSetSize)
                          .Default(nullptr);
    return failure(!limit || value.getAsInteger(0, *limit));
  }
  void printOptions(raw_ostream &os) const override {
    os << "{max-operations=" << limits.maxOperations
       << " max-set-size=" << limits.maxSetSize
       << " min-work=" << limits.minWork
       << " work-per-operation=" << limits.workPerOperation << '}';
  }

  void runOnModule() override {
    for (FuncOp func : getModule().getOps<FuncOp>())
      PointsToAnalysis(func, limits).emitRemarks();
  }

  PointsToLimits limits;
};
} // namespace

template <typename PassT> static std::unique_ptr<Pass> createPass() {
  return std::make_unique<PassT>();
}

namespace cir::test {
ArrayRef<PassInfo> getTestPassInfos();
} // namespace cir::test

ArrayRef<PassInfo> cir::test::getTestPassInfos() {
  static constexpr PassInfo passInfos[] = {
      {"test-cir-alias-analysis", "Test CIR alias analysis results.",
       createPass<TestAliasAnalysisPass>},
      {"test-cir-alias-analysis-modref",
       "Test CIR alias analysis ModRef results.",
       createPass<TestAliasAnalysisModRefPass>},
      {"test-cir-function-exit-analysis",
       "Test CIR function exit analysis results.",
       createPass<TestFunctionExitAnalysisPass>},
      {"test-cir-points-to", "Test CIR points-to analysis results.",
       createPass<TestPointsToAnalysisPass>},
  };
  return passInfos;
}
