//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The memory of a context, and the 32-bit references between objects in it.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_ARENA_H
#define CLANG_CIR_IR_ARENA_H

#include "clang/CIR/IR/ReservedMemory.h"
#include "clang/CIR/IR/Support.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Process.h"
#include <numeric>

namespace cir {
class Block;
class BlockArgument;
class Context;
class Value;
namespace detail {
struct ValueImpl;
}

// The arrays that hold the operations, values and uses. A handle such as Value
// is only a position in them, so whoever looks into it has to pass the tables.
//
// All tables are those of the context for now. Pass the tables of the body that
// the value is in, so that a body can get its own: an operation, a block and a
// region convert to the tables they are in, and a builder to those of its
// insertion point. For a value in the body of a function, pass the region and
// not the function.
class Tables {
public:
  explicit Tables(Context *ctx) : ctx(ctx) {}
  Tables(const Tables &) = delete;
  Context *getContext() const { return ctx; }

private:
  // Only the IR itself knows how objects are stored.
  template <typename T> friend class Ref;
  friend class BodyMemory;
  friend class Block;
  friend class BlockArgument;
  friend class Value;
  friend struct detail::ValueImpl;

  // The object at `offset`.
  template <typename T> T *get(uint32_t offset) const {
    return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(this) + offset);
  }

  Context *ctx;
};

// Allocates from a reserved range that is aligned to its size, so that the
// address of an object gives the start of the range. The range starts with the
// Tables, and is as large as 32-bit offsets and the address space allow.
//
// Operations, values and uses have a part of the range each, which makes it an
// array of them: the address of an element and its index convert to each other.
// Nodes has what outlives the bodies of functions, Data the rest.
class Arena {
public:
  enum Table { Nodes, Data, Ops, Values, Uses, NumTables };
  static constexpr uint64_t size = uint64_t(1)
                                   << (sizeof(void *) == 8 ? 32 : 29);

  explicit Arena(Context *ctx);

  void *allocate(size_t bytes, size_t alignment, Table table = Nodes) {
    Part &p = parts[table];
    uintptr_t result = llvm::alignToPowerOf2(p.cur, alignment);
    // `bytes` may be close to SIZE_MAX.
    if (LLVM_UNLIKELY(result > p.committed || bytes > p.committed - result))
      commit(p, result, bytes);
    p.cur = result + bytes;
    return reinterpret_cast<void *>(result);
  }
  template <typename T> T *allocate(size_t n = 1, Table table = Nodes) {
    return static_cast<T *>(allocate(n * sizeof(T), alignof(T), table));
  }

  // Elements of a table that have their pages for themselves.
  template <typename T> MutableArrayRef<T> allocatePages(Table table) {
    size_t pageSize = llvm::sys::Process::getPageSizeEstimate();
    size_t n = pageSize / std::gcd(pageSize, sizeof(T));
    Part &p = parts[table];
    uintptr_t begin = reinterpret_cast<uintptr_t>(getBegin(table));
    p.cur = begin + llvm::alignTo(p.cur - begin, n * sizeof(T));
    return {static_cast<T *>(allocate(n * sizeof(T), alignof(T), table)), n};
  }

  static uintptr_t getStart(const void *object) {
    return reinterpret_cast<uintptr_t>(object) & ~(size - 1);
  }

  static uint32_t getOffset(const void *object) {
    return reinterpret_cast<uintptr_t>(object) & (size - 1);
  }

  const Tables &getTables() const {
    return *reinterpret_cast<const Tables *>(memory.getStart());
  }

  // The offset of a table in the range. NumTables gives the end.
  static constexpr uint64_t getTableOffset(unsigned table) {
    constexpr uint64_t offsets[] = {
        0, size / 4, size / 4 * 2, size / 4 * 3, size / 8 * 7, size};
    return offsets[table];
  }
  // Whether the object at `offset` is in `table`.
  static constexpr bool contains(Table table, uint32_t offset) {
    return offset >= getTableOffset(table) &&
           offset < getTableOffset(table + 1);
  }
  void *getBegin(Table table) const {
    return reinterpret_cast<void *>(memory.getStart() + getTableOffset(table));
  }
  void *getEnd(Table table) const {
    return reinterpret_cast<void *>(parts[table].cur);
  }
  template <typename T> static uint32_t getIndex(const T *object, Table table) {
    return (getOffset(object) - uint32_t(getTableOffset(table))) / sizeof(T);
  }

private:
  struct Part {
    uintptr_t cur, committed, end;
  };
  // Makes the `bytes` from `begin` on accessible.
  void commit(Part &part, uintptr_t begin, size_t bytes);

  ReservedMemory memory;
  Part parts[NumTables];
};

// The tables and the context of an object in an arena.
inline const Tables &getTablesOf(const void *object) {
  return *reinterpret_cast<const Tables *>(Arena::getStart(object));
}
inline Context *getContextOf(const void *object) {
  return getTablesOf(object).getContext();
}

// A nullable reference from one object in an arena to another one there.
template <typename T> class Ref {
public:
  constexpr Ref() = default;
  Ref(T *p) { *this = p; }
  // A copy that is not in the arena would refer to something else.
  Ref(const Ref &) = delete;
  Ref &operator=(const Ref &o) {
    offset = o.offset;
    return *this;
  }
  Ref &operator=(T *p) {
    assert((!p || Arena::getStart(p) == Arena::getStart(this)) &&
           "reference to an object that is not in the arena");
    offset = Arena::getOffset(p);
    return *this;
  }

  // As getNonNull(), but does not have to find the tables.
  T *getIn(const Tables &t) const {
    assert(offset && "null reference");
    return t.get<T>(offset);
  }
  T *get() const { return offset ? getNonNull() : nullptr; }
  T *getNonNull() const {
    assert(offset && "null reference");
    return reinterpret_cast<T *>(Arena::getStart(this) | offset);
  }
  operator T *() const { return get(); }
  T *operator->() const { return getNonNull(); }
  explicit operator bool() const { return offset; }

private:
  uint32_t offset = 0;
};

} // namespace cir

#endif // CLANG_CIR_IR_ARENA_H
