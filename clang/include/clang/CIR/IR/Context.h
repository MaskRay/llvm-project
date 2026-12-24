//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_CONTEXT_H
#define CLANG_CIR_IR_CONTEXT_H

#include "clang/CIR/IR/Node.h"

namespace cir {
class DiagnosticEngine;

// Owns the uniqued types and attributes. A context and the modules in it are
// used by one thread.
class Context {
public:
  Context();
  ~Context();
  Context(const Context &) = delete;

  DiagnosticEngine &getDiagEngine();

  struct Impl;
  Impl &getImpl() { return *impl; }

private:
  std::unique_ptr<Impl> impl;
};

} // namespace cir

#endif // CLANG_CIR_IR_CONTEXT_H
