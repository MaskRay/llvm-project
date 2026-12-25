//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass optimizes C/C++ standard library idioms in Clang IR.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Passes.h"

using namespace cir;

namespace {
// TODO(cir): Parse the options to select the active transformations.
struct LibOptPass : Pass {
  LibOptPass() : Pass("LibOpt", "cir-lib-opt") {}
  LogicalResult setOption(StringRef key, StringRef value) override {
    return success();
  }
  void runOnModule() override {}
};
} // namespace

std::unique_ptr<Pass> cir::createLibOptPass(StringRef options) {
  return std::make_unique<LibOptPass>();
}
