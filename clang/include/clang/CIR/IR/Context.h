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
namespace detail {
struct BlockImpl;
struct OperationImpl;
} // namespace detail
class LocationAttr;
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
  void noteCreated(unsigned kind) {
    createdOps[kind / 64] |= uint64_t(1) << kind % 64;
  }

  // Counts the changes to operations, blocks and types, so that IR that did not
  // change since it was verified is not verified again.
  uint64_t numChanges = 1;
  uint64_t numChangesAtVerify = 0;
  detail::OperationImpl *verifiedOp = nullptr;

  // The attribute of a string that is a literal, found by its address.
  StringAttr getLiteral(StringRef literal);

  // Maps the raw encoding of a clang::SourceLocation to a file location.
  std::function<LocationAttr(unsigned)> sourceLocResolver;

  // Memory for the objects of the IR, a multiple of 8 bytes. That of one size
  // class is reused.
  Arena arena;
  // Set by BodyMemory. The IR may not change anymore.
  bool releasesBodies = false;
  // Reuse would hide uses of what is erased.
#if defined(EXPENSIVE_CHECKS) || LLVM_ADDRESS_SANITIZER_BUILD
  static constexpr bool reusesMemory = false;
#else
  static constexpr bool reusesMemory = true;
#endif
  void startReleasingBodies();
  operator const Tables &() const { return arena.getTables(); }
  void *allocate(size_t bytes) {
    assert(!releasesBodies && "new IR while bodies are released");
    unsigned sizeClass = getSizeClass(bytes);
    if (FreeObject *object = freeObjects[sizeClass]) {
      __asan_unpoison_memory_region(object, getClassSize(sizeClass));
      freeObjects[sizeClass] = object->next;
      return object;
    }
    return arena.allocate(getClassSize(sizeClass), 8, Arena::Data);
  }
  // For the symbols, which outlive the bodies of functions.
  void *allocateForSymbol(size_t bytes) {
    return arena.allocate(getClassSize(getSizeClass(bytes)), 8);
  }
  void *allocateSymbol();
  void deallocate(void *ptr, size_t bytes) {
    deallocateClass(ptr, getSizeClass(bytes));
  }
  void deallocateClass(void *ptr, unsigned sizeClass) {
    if (reusesMemory)
      freeObjects[sizeClass] = new (ptr) FreeObject{freeObjects[sizeClass]};
    else
      std::memset(ptr, 0xcd, getClassSize(sizeClass));
    __asan_poison_memory_region(ptr, getClassSize(sizeClass));
  }
  // `n` consecutive elements of a table. Freed elements are reused by requests
  // for the same number.
  template <typename T> T *allocateIn(Arena::Table table, unsigned n) {
    assert(!releasesBodies && "new IR while bodies are released");
    if (n < numExactCounts)
      if (uint32_t &list = freeElements[table][n]) {
        auto *object = static_cast<char *>(arena.getBegin(Arena::Nodes)) + list;
        if (table != Arena::Values)
          __asan_unpoison_memory_region(object, n * sizeof(T));
        list = *reinterpret_cast<uint32_t *>(object);
        return reinterpret_cast<T *>(object);
      }
    return static_cast<T *>(arena.allocate(n * sizeof(T), alignof(T), table));
  }
  // The start of a free element is the offset of the next one. The end says of
  // an operation that it is free, and of a value that it has no uses.
  template <typename T>
  void deallocateIn(Arena::Table table, T *ptr, unsigned n) {
    if (reusesMemory && n && n < numExactCounts) {
      *reinterpret_cast<uint32_t *>(ptr) = freeElements[table][n];
      freeElements[table][n] = Arena::getOffset(ptr);
    }
    if (table != Arena::Values)
      __asan_poison_memory_region(ptr, sizeof(T) - 8);
  }
  // The classes are the multiples of 8 bytes, then the powers of two.
  static unsigned getSizeClass(size_t bytes) {
    assert(bytes % 8 == 0 && "unexpected size");
    return bytes < numExactClasses * 8
               ? bytes / 8
               : numExactClasses + llvm::Log2_64_Ceil(bytes);
  }

  struct Impl;
  Impl &getImpl() { return *impl; }

private:
  friend class DictionaryAttr;

  struct FreeObject {
    FreeObject *next;
  };
  static constexpr unsigned numExactClasses = 128;
  static size_t getClassSize(unsigned sizeClass) {
    return sizeClass < numExactClasses
               ? sizeClass * 8
               : size_t(1) << (sizeClass - numExactClasses);
  }
  static constexpr unsigned numExactCounts = 8;
  // Unused elements of the table of operations, for symbols.
  MutableArrayRef<char> freeSymbols;
  // By Operation::getKind(), which has 11 bits.
  uint64_t createdOps[(1 << 11) / 64] = {};
  FreeObject *freeObjects[numExactClasses + 64] = {};
  uint32_t freeElements[Arena::NumTables][numExactCounts] = {};
  friend class Operation;
  friend struct detail::BlockImpl;
  friend struct detail::OperationImpl;
  // By number of operands, uses to reuse.
  SmallVector<void *, 0> freeUses[8];
  // The named attributes of the operations that have any.
  llvm::DenseMap<const detail::OperationImpl *, Attribute> namedAttrs;
  Attribute emptyDictionary;
  std::pair<const char *, Attribute> literals[256] = {};
  std::unique_ptr<Impl> impl;
};

// Allocated with `new (ctx) T`.
struct ArenaObject {
  void *operator new(size_t bytes, Context *ctx) {
    return ctx->allocate(bytes);
  }
  void operator delete(void *ptr, size_t bytes) {
    getContextOf(ptr)->deallocate(ptr, bytes);
  }
};

} // namespace cir

#endif // CLANG_CIR_IR_CONTEXT_H
