//===- Memory.h -------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines arena allocators.
//
// Almost all large objects, such as files, sections or symbols, are
// used for the entire lifetime of the linker once they are created.
// This usage characteristic makes arena allocator an attractive choice
// where the entire linker is one arena. With an arena, newly created
// objects belong to the arena and freed all at once when everything is done.
// Arena allocators are efficient and easy to understand.
// Most objects are allocated using the arena allocators defined by this file.
//
//===----------------------------------------------------------------------===//

#ifndef LLD_COMMON_MEMORY_H
#define LLD_COMMON_MEMORY_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <type_traits>
#include <utility>
#ifdef EXPENSIVE_CHECKS
#include <random>
#endif

namespace lld {
// Several functions in this file use thread_local allocators. The use cases
// assume that the return value outlives the containing parallelForEach (if
// one exists), which is currently guaranteed: when parallelForEach returns, the
// threads allocating the TLS are not destroyed.
//
// Note: Some ports (e.g. ELF) have lots of global states which are currently
// infeasible to remove, and context() just adds overhead with no benefit.
// Allocation performance is more important, so this file uses thread_local
// allocators instead of doing context indirection and pthread_getspecific.

inline llvm::BumpPtrAllocator &bAllocThreadLocal() {
  thread_local llvm::BumpPtrAllocator alloc;
  return alloc;
}

// A base class only used by the CommonLinkerContext to keep track of the
// SpecificAlloc<> instances.
struct SpecificAllocBase {
  virtual ~SpecificAllocBase() = default;
  static SpecificAllocBase *getOrCreate(void *tag, size_t size, size_t align,
                                        SpecificAllocBase *(&creator)(void *));
};

// An arena of specific types T, created on-demand.
template <class T> struct SpecificAlloc : public SpecificAllocBase {
  static SpecificAllocBase *create(void *storage) {
    return new (storage) SpecificAlloc<T>();
  }
  llvm::SpecificBumpPtrAllocator<T> alloc;
  static int tag;
};

// The address of this static member is only used as a key in
// CommonLinkerContext::instances. Its value does not matter.
template <class T> int SpecificAlloc<T>::tag = 0;

// Creates the arena on-demand on the first call; or returns it, if it was
// already created.
template <typename T>
inline llvm::SpecificBumpPtrAllocator<T> &getSpecificAllocSingleton() {
  SpecificAllocBase *instance = SpecificAllocBase::getOrCreate(
      &SpecificAlloc<T>::tag, sizeof(SpecificAlloc<T>),
      alignof(SpecificAlloc<T>), SpecificAlloc<T>::create);
  return ((SpecificAlloc<T> *)instance)->alloc;
}

// Creates new instances of T off a (almost) contiguous arena/object pool. The
// instances are destroyed whenever lldMain() goes out of scope.
template <typename T, typename... U> T *make(U &&... args) {
  return new (getSpecificAllocSingleton<T>().Allocate())
      T(std::forward<U>(args)...);
}

template <typename T>
inline llvm::SpecificBumpPtrAllocator<T> &
getSpecificAllocSingletonThreadLocal() {
  thread_local SpecificAlloc<T> instance;
  return instance.alloc;
}

// Create a new instance of T off a thread-local SpecificAlloc, used by code
// like parallel input section initialization.
template <typename T, typename... U> T *makeThreadLocal(U &&...args) {
  return new (getSpecificAllocSingletonThreadLocal<T>().Allocate())
      T(std::forward<U>(args)...);
}

template <typename T> T *makeThreadLocalN(size_t n) {
  return new (getSpecificAllocSingletonThreadLocal<T>().Allocate(n)) T[n];
}

// A bump allocator that frees all its memory at once when destroyed. The most
// recent allocation can be resized in place, so a vector at the top of the
// arena grows and shrinks without copying.
//
// Under ASan, unallocated memory is poisoned, each allocation is
// followed by a poisoned redzone. ASan and EXPENSIVE_CHECKS enable random
// redzone so that output depending on pointer order shows up as nondeterminism.
// Aligned so that adjacent arenas in an array do not share a cache line.
class alignas(64) Arena {
public:
  Arena() = default;
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;
  ~Arena();

  void *allocate(size_t size, size_t align) {
    // A nonzero size also sends an empty arena (cur == end == nullptr) to the
    // slow path. Compare as integers: aligning cur may move it past end.
    assert(size);
    // Sizes are rounded up to minAlign, so cur stays minAlign-aligned and only
    // a stricter alignment realigns it.
    size_t n = llvm::alignToPowerOf2(size + redzone, minAlign);
    uintptr_t p = reinterpret_cast<uintptr_t>(cur);
    if (align > minAlign)
      p = llvm::alignToPowerOf2(p, align);
    if (LLVM_UNLIKELY(p + n > reinterpret_cast<uintptr_t>(end)))
      return allocateSlow(size, align);
    cur = reinterpret_cast<char *>(p + n);
    __asan_unpoison_memory_region(reinterpret_cast<void *>(p), size);
    return reinterpret_cast<void *>(p);
  }

  // If [p, p+oldSize) is the most recent allocation, resize it to newSize and
  // return true.
  bool resizeInPlace(void *p, size_t oldSize, size_t newSize) {
#if LLVM_ADDRESS_SANITIZER_BUILD || defined(EXPENSIVE_CHECKS)
    return false;
#endif
    oldSize = llvm::alignToPowerOf2(oldSize, minAlign);
    newSize = llvm::alignToPowerOf2(newSize, minAlign);
    uintptr_t q = reinterpret_cast<uintptr_t>(p);
    if (q + oldSize != uintptr_t(cur) || newSize > uintptr_t(end) - q)
      return false;
    cur = static_cast<char *>(p) + newSize;
    return true;
  }

private:
  void *allocateSlow(size_t size, size_t align);

  // 8, the ASan shadow granule, on mainstream hosts.
  static constexpr size_t minAlign =
      std::min<size_t>(8, alignof(std::max_align_t));

#ifdef EXPENSIVE_CHECKS
  // A random gap between allocations perturbs addresses from run to run, so
  // that output depending on pointer order shows up as nondeterminism.
  const size_t redzone = (LLVM_ADDRESS_SANITIZER_BUILD ? 16 : 0) +
                         (([] {
                            static const uint64_t seed = std::random_device{}();
                            return seed;
                          }() ^
                           (reinterpret_cast<uintptr_t>(this) >> 6)) &
                          48);
#else
  static constexpr size_t redzone = LLVM_ADDRESS_SANITIZER_BUILD ? 16 : 0;
#endif

  char *cur = nullptr, *end = nullptr;
  size_t nextSlabSize = 64 << 10;
  llvm::SmallVector<std::pair<char *, size_t>, 0> slabs;
};

// A vector of trivially copyable elements whose storage comes from an Arena
// passed to each allocating call. It does not remember the arena, and its
// destructor is trivial: the storage lives as long as the arena.
template <class T> class ArenaVector {
  static_assert(std::is_trivially_copyable_v<T>);
  T *ptr = nullptr;
  uint32_t sz = 0, cap = 0;
#ifndef NDEBUG
  // While frozen, cap has this bit set.
  static constexpr uint32_t frozenBit = 1u << 31;
  bool frozen() const { return cap & frozenBit; }
#endif

  void grow(Arena &a, size_t n) {
    assert(!frozen() && "ArenaVector grown while frozen");
    assert(n < frozenBit);
    if (!a.resizeInPlace(ptr, cap * sizeof(T), n * sizeof(T))) {
      T *p = static_cast<T *>(a.allocate(n * sizeof(T), alignof(T)));
      if (sz)
        memcpy(static_cast<void *>(p), ptr, sz * sizeof(T));
      // Make stale references to the old storage fail loudly.
#if LLVM_ADDRESS_SANITIZER_BUILD
      __asan_poison_memory_region(ptr, cap * sizeof(T));
#elif defined(EXPENSIVE_CHECKS)
      if (ptr)
        memset(static_cast<void *>(ptr), 0xcd, cap * sizeof(T));
#endif
      ptr = p;
    }
    cap = n;
  }

public:
  using value_type = T;
  using iterator = T *;
  using const_iterator = const T *;

  ArenaVector() = default;
  ArenaVector(ArenaVector &&o) noexcept
      : ptr(std::exchange(o.ptr, nullptr)), sz(std::exchange(o.sz, 0)),
        cap(std::exchange(o.cap, 0)) {}
  ArenaVector &operator=(ArenaVector &&o) noexcept {
    ptr = std::exchange(o.ptr, nullptr);
    sz = std::exchange(o.sz, 0);
    cap = std::exchange(o.cap, 0);
    return *this;
  }
  // Copying a non-empty ArenaVector would alias storage. lld only copies empty
  // ones (RISC-V and LoongArch relaxation copy a relocation section).
  ArenaVector(const ArenaVector &o) {
    assert(o.empty() && "copying non-empty ArenaVector aliases storage");
  }
  ArenaVector &operator=(const ArenaVector &o) {
    assert(o.empty() && "copying non-empty ArenaVector aliases storage");
    ptr = nullptr;
    sz = cap = 0;
    return *this;
  }

  void reserve(Arena &a, size_t n) {
    assert(!frozen() && "ArenaVector grown while frozen");
    if (n > cap)
      grow(a, n);
  }
  // Return unused capacity to the arena if this is its most recent
  // allocation.
  void shrinkToFit(Arena &a) {
    assert(!frozen() && "ArenaVector modified while frozen");
    // resizeInPlace always fails under ASan and EXPENSIVE_CHECKS. Drop the
    // excess anyway, so that the next append moves the storage.
    if (!a.resizeInPlace(ptr, cap * sizeof(T), sz * sizeof(T))) {
#if !LLVM_ADDRESS_SANITIZER_BUILD && !defined(EXPENSIVE_CHECKS)
      return;
#endif
      __asan_poison_memory_region(ptr + sz, (cap - sz) * sizeof(T));
    }
    cap = sz;
    if (sz == 0)
      ptr = nullptr;
  }
  bool full() const { return sz == cap; }
  // Double the capacity, to at least 4.
  void grow(Arena &a) { grow(a, std::max<size_t>(4, size_t(cap) * 2)); }
  void pushBackAssumeCapacity(const T &x) {
    assert(!frozen() && "ArenaVector modified while frozen");
    assert(sz < cap);
    ptr[sz++] = x;
  }
  void clear() {
    assert(!frozen() && "ArenaVector modified while frozen");
    sz = 0;
  }
  // Between freeze() and unfreeze(), the vector's size must not change, so
  // that pointers and references to elements stay valid whether or not
  // capacity happens to suffice. Checked only with assertions.
  void freeze() {
#ifndef NDEBUG
    assert(!frozen());
    cap |= frozenBit;
#endif
  }
  void unfreeze() {
#ifndef NDEBUG
    assert(frozen());
    cap &= ~frozenBit;
#endif
  }

  size_t size() const { return sz; }
  bool empty() const { return sz == 0; }
  T *begin() { return ptr; }
  T *end() { return ptr + sz; }
  const T *begin() const { return ptr; }
  const T *end() const { return ptr + sz; }
  operator llvm::ArrayRef<T>() const { return {ptr, sz}; }
  operator llvm::MutableArrayRef<T>() { return {ptr, sz}; }
};
} // namespace lld

#endif
