//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Returns the memory of function bodies to the system one after another, while
// the module is lowered.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_BODYMEMORY_H
#define CLANG_CIR_IR_BODYMEMORY_H

#include "clang/CIR/IR/Module.h"
#include "llvm/Support/MemAlloc.h"

namespace cir {

class BodyMemory {
public:
  // Finds the pages that each body needs. The bodies of the operations in
  // `module` that `isKept` returns true for are not released. From now on, the
  // IR may not change, and the module may not be destroyed before its context.
  BodyMemory(Module module, function_ref<bool(Operation)> isKept);

  // Releases the bodies of the operations of the module up to `op`. The
  // operations themselves stay valid.
  void releaseUpTo(Operation op);

private:
  void mark(const void *object, size_t bytes);
  void mark(Operation op);
  void mark(Region region);
  void flush();

  Arena &arena;
  const unsigned pageShift;
  // The position of an operation in the module, from 1.
  unsigned owner = 0;
  // By page of the arena, the last operation whose body needs it. Only the
  // parts for pages in use are touched.
  std::unique_ptr<unsigned[], llvm::FreeDeleter> lastOwners;

  // The pages by last owner, and those of them that are released.
  SmallVector<std::pair<unsigned, uintptr_t>, 0> pages;
  size_t numReleased = 0, numDead = 0;
  Block::iterator next;
};

} // namespace cir

#endif // CLANG_CIR_IR_BODYMEMORY_H
