//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_PARALLEL_H
#define LLD_PARALLEL_H

#include "lld/Common/ErrorHandler.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Parallel.h"
#include <cstddef>
#include <functional>
#include <optional>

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
// fn. Diagnostics from fn are reported in index order after the loop.
void parallelForSharded(size_t numShards, size_t end,
                        llvm::function_ref<void(size_t, size_t)> fn);

// A TaskGroup whose destructor reports the diagnostics of the tasks in spawn
// order.
class OrderedTaskGroup {
  DeferredDiags diags;
  size_t numTasks = 0;
  std::optional<llvm::parallel::TaskGroup> tg{std::in_place};

public:
  ~OrderedTaskGroup() {
    tg.reset();
    diags.flush();
  }
  void spawn(std::function<void()> fn) {
    tg->spawn([this, i = numTasks++, fn = std::move(fn)] { diags.run(i, fn); });
  }
  // Run fn on the current thread.
  void run(llvm::function_ref<void()> fn) { diags.run(numTasks++, fn); }
};
} // namespace lld

#endif
