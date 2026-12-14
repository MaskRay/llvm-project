//===- Memory.cpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lld/Common/Memory.h"
#include "lld/Common/CommonLinkerContext.h"

using namespace llvm;
using namespace lld;

SpecificAllocBase *
lld::SpecificAllocBase::getOrCreate(void *tag, size_t size, size_t align,
                                    SpecificAllocBase *(&creator)(void *)) {
  auto &instances = context().instances;
  auto &instance = instances[tag];
  if (instance == nullptr) {
    void *storage = context().bAlloc.Allocate(size, align);
    instance = creator(storage);
  }
  return instance;
}

Arena::~Arena() {
  for (auto [p, size] : slabs)
    deallocate_buffer(p, size, alignof(std::max_align_t));
}

void *Arena::allocateSlow(size_t size, size_t align) {
  // Slabs double up to 64 MiB; a larger request gets a slab of its own size.
  size_t need = llvm::alignToPowerOf2(size + redzone, minAlign) + align;
  size_t slabSize = std::max(nextSlabSize, need);
  nextSlabSize = std::min<size_t>(nextSlabSize * 2, 64 << 20);
  auto *p =
      static_cast<char *>(allocate_buffer(slabSize, alignof(std::max_align_t)));
  __asan_poison_memory_region(p, slabSize);
  slabs.push_back({p, slabSize});
  cur = p;
  end = p + slabSize;
  return allocate(size, align);
}
