//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_PARALLEL_H
#define LLD_PARALLEL_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <cstddef>
#include <memory>

namespace lld {
// Call fn(i) for each i in [0, end) in parallel, claiming one index at a time.
// This balances load when per-item cost varies widely.
void parallelForFineGrained(size_t end, llvm::function_ref<void(size_t)> fn);

// Like llvm::parallelForEach, but claim one element at a time.
template <class Range, class Fn>
void parallelForEachFineGrained(Range &&range, Fn fn) {
  parallelForFineGrained(range.size(), [&](size_t i) { fn(range[i]); });
}

// Like parallelForFineGrained, but run up to numShards workers and pass the
// worker's shard index, which is less than numShards, as the first argument for
// fn.
void parallelForSharded(size_t numShards, size_t end,
                        llvm::function_ref<void(size_t, size_t)> fn);

// Call fn(e, out) for each element e of range, where fn appends any number of
// T's to out, and return all of them in the order of range. chunkSize elements
// run as one task.
template <class T, class Range, class Fn>
llvm::SmallVector<T, 0> parallelFlatMap(Range &&range, size_t chunkSize,
                                        Fn fn) {
  const size_t n = range.size(), numChunks = llvm::divideCeil(n, chunkSize);
  auto chunks = std::make_unique<llvm::SmallVector<T, 0>[]>(numChunks);
  parallelForFineGrained(numChunks, [&](size_t c) {
    llvm::SmallVector<T, 0> out;
    for (size_t i = c * chunkSize, e = std::min(n, i + chunkSize); i != e; ++i)
      fn(range[i], out);
    chunks[c] = std::move(out);
  });

  auto offsets = std::make_unique<size_t[]>(numChunks);
  size_t size = 0;
  for (size_t c = 0; c != numChunks; ++c) {
    offsets[c] = size;
    size += chunks[c].size();
  }
  llvm::SmallVector<T, 0> ret;
  ret.resize_for_overwrite(size);
  parallelForFineGrained(numChunks, [&](size_t c) {
    llvm::copy(chunks[c], ret.begin() + offsets[c]);
  });
  return ret;
}
} // namespace lld

#endif
