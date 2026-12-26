//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/ReservedMemory.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Errno.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include <sys/mman.h>

using namespace cir;

[[noreturn]] static void reportError(const char *what) {
  llvm::report_fatal_error(llvm::Twine(what) + ": " + llvm::sys::StrError());
}

static void unmap(uintptr_t begin, size_t bytes) {
  munmap(reinterpret_cast<void *>(begin), bytes);
}

// The kernel takes `hint` if the range there is free.
static uintptr_t map(uintptr_t hint, size_t bytes) {
  void *p = mmap(reinterpret_cast<void *>(hint), bytes, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED)
    reportError("cannot reserve memory");
  return reinterpret_cast<uintptr_t>(p);
}

ReservedMemory::ReservedMemory(size_t size) : size(size) {
  // Where a range of this size is free, the aligned one that contains its start
  // is likely to be. Unlike the last resort, this never reserves more than
  // `size`, which matters under `ulimit -v`.
  start = map(0, size);
  if (llvm::isAligned(llvm::Align(size), start))
    return;
  unmap(start, size);
  start = map(llvm::alignDown(start, size), size);
  if (llvm::isAligned(llvm::Align(size), start))
    return;
  unmap(start, size);

  uintptr_t begin = map(0, 2 * size);
  start = llvm::alignTo(begin, size);
  if (start != begin)
    unmap(begin, start - begin);
  unmap(start + size, begin + size - start);
}

ReservedMemory::~ReservedMemory() { unmap(start, size); }

void ReservedMemory::commit(uintptr_t begin, size_t bytes) {
  if (mprotect(reinterpret_cast<void *>(begin), bytes, PROT_READ | PROT_WRITE))
    reportError("cannot allocate memory");
}

void ReservedMemory::decommit(uintptr_t begin, size_t bytes) {
  madvise(reinterpret_cast<void *>(begin), bytes, MADV_DONTNEED);
#ifndef NDEBUG
  mprotect(reinterpret_cast<void *>(begin), bytes, PROT_NONE);
#endif
}
