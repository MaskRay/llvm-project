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
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemAlloc.h"

namespace cir {
class DiagnosticEngine;
class Operation;
class StringAttr;
struct OpInfo;

// Owns the uniqued types and attributes. A context and the modules in it are
// used by one thread.
class Context {
public:
  Context();
  ~Context();
  Context(const Context &) = delete;

  DiagnosticEngine &getDiagEngine();

  // Whether an op, type or attribute of one of the classes was ever created in
  // this context. A pass skips the walk that looks for them if not.
  template <typename... Ts> bool hasCreated() const {
    return (hasCreated(Ts::info) || ...);
  }
  // Whether a type or attribute was ever created with an immediate parameter of
  // the class `T`.
  template <typename T> bool hasNested() const { return hasNested(T::info); }
  bool hasNested(const NodeInfo &info) const;
  bool hasCreated(const NodeInfo &info) const;
  bool hasCreated(const OpInfo &info) const;
  void noteCreated(const OpInfo &info);

  // Counts the changes to operations, blocks and types, so that IR that did not
  // change since it was verified is not verified again.
  uint64_t numChanges = 1;
  uint64_t numChangesAtVerify = 0;
  Operation *verifiedOp = nullptr;

  // The attribute of a string that is a literal, found by its address.
  StringAttr getLiteral(StringRef literal);

  // Maps the raw encoding of a clang::SourceLocation to a file location.
  std::function<Location(unsigned)> sourceLocResolver;

  // Memory of operations. Blocks of one size are reused.
  void *allocateOp(size_t bytes) {
    size_t units = llvm::divideCeil(bytes, opUnit);
    if (units >= std::size(freeOps))
      return llvm::safe_malloc(bytes);
    if (FreeOp *op = freeOps[units]) {
      __asan_unpoison_memory_region(op, units * opUnit);
      freeOps[units] = op->next;
      return op;
    }
    return opAllocator.Allocate(units * opUnit, llvm::Align(8));
  }
  void deallocateOp(void *ptr, size_t bytes) {
    size_t units = llvm::divideCeil(bytes, opUnit);
    if (units >= std::size(freeOps)) {
      free(ptr);
      return;
    }
    freeOps[units] = new (ptr) FreeOp{freeOps[units]};
    __asan_poison_memory_region(ptr, units * opUnit);
  }

  struct Impl;
  Impl &getImpl() { return *impl; }

private:
  friend class DictionaryAttr;

  struct FreeOp {
    FreeOp *next;
  };
  static constexpr size_t opUnit = 16;
  FreeOp *freeOps[64] = {};
  llvm::BumpPtrAllocator opAllocator;
  Attribute emptyDictionary;
  std::pair<const char *, Attribute> literals[256] = {};
  std::unique_ptr<Impl> impl;
};

} // namespace cir

#endif // CLANG_CIR_IR_CONTEXT_H
