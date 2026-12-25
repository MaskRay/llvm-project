//===- CIRTransformUtils.h - Shared helpers for CIR transforms -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H
#define LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Rewriter.h"

#include "llvm/ADT/SmallVector.h"

namespace cir {
// Helper type for lowering global ctor/dtors, that contain all the values
// needed for transforming the values between IRs.
struct GlobalCtorDtorEntry {
  GlobalCtorDtorEntry(llvm::StringRef name, uint32_t priority,
                      llvm::StringRef associated = "")
      : name(name), priority(priority), associated(associated) {}
  std::string name;
  uint32_t priority;
  std::string associated;
};

// Returns true if \p region holds only cir.lifetime.end operations and its
// terminator. Such a cleanup participates in existing EH paths but does not
// require an unwind edge of its own.
bool isLifetimeMarkerOnly(cir::Region &region);

// Returns the innermost operation that an exception escaping \p op reaches
// within its function, or null if there is none. The result is one of:
//   - a cir.try whose try region contains \p op and that has a handler other
//     than `unwind`,
//   - a cir.cleanup.scope whose body region contains \p op and whose cleanup
//     runs on the EH path and does more than end lifetimes, or
//   - a loop whose cleanup has not yet been rewritten to a cir.cleanup.scope,
//     where \p op is outside that cleanup and the cleanup meets the same
//     condition.
// A cir.try does not catch exceptions from its own handlers, and a cleanup
// does not protect itself, so the search follows regions rather than parent
// operations.
cir::Operation *getEnclosingEHScope(cir::Operation *op);

// Returns true if \p tryOp is a terminate scope, which has a single catch-all
// handler whose region begins with cir.eh.terminate.
bool isTerminateScope(cir::TryOp tryOp);

// Copies the fields that both operations have to `to`, except the segment sizes
// and those in `excluded`.
void copyFields(cir::Operation *from, cir::Operation *to,
                llvm::ArrayRef<llvm::StringRef> excluded = {});

} // namespace cir

#endif // LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H
