//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_RESERVEDMEMORY_H
#define CLANG_CIR_IR_RESERVEDMEMORY_H

#include <cstddef>
#include <cstdint>

namespace cir {

// A range of address space that is aligned to its size, a power of two. A page
// of it may only be used between commit() and decommit(), and is zero at first.
class ReservedMemory {
public:
  explicit ReservedMemory(size_t size);
  ~ReservedMemory();
  ReservedMemory(const ReservedMemory &) = delete;

  uintptr_t getStart() const { return start; }

  // These take whole pages.
  static void commit(uintptr_t begin, size_t bytes);
  static void decommit(uintptr_t begin, size_t bytes);

private:
  uintptr_t start;
  size_t size;
};

} // namespace cir

#endif // CLANG_CIR_IR_RESERVEDMEMORY_H
