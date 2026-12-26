//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/BodyMemory.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Context.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Process.h"

using namespace cir;

// Not the last owner of any page.
static constexpr unsigned forever = ~0u;

BodyMemory::BodyMemory(Module module, function_ref<bool(Operation)> isKept)
    : arena(module->getContext()->arena),
      pageShift(llvm::Log2_32(llvm::sys::Process::getPageSizeEstimate())),
      lastOwners(static_cast<unsigned *>(
          llvm::safe_calloc(Arena::size >> pageShift, sizeof(unsigned)))),
      next(module.getBody().begin()) {
  Context *ctx = module->getContext();
  SmallVector<Operation> kept;
  for (Operation op : module.getBody()) {
    ++owner;
    if (isKept(op))
      kept.push_back(op);
    else
      for (Region region : op.getRegions())
        mark(region);
  }
  owner = forever;
  for (Operation op : kept)
    for (Region region : op.getRegions())
      mark(region);
  for (Operation op : module.getBody())
    mark(op);
  mark(module);
  for (Block block : module->getRegion(0))
    mark(block.getImpl(), sizeof(detail::BlockImpl));

  // The nodes stay, also what a body has where a symbol was.
  for (unsigned i = Arena::Data; i != Arena::NumTables; ++i) {
    auto begin = reinterpret_cast<uintptr_t>(arena.getBegin(Arena::Table(i)));
    auto end = reinterpret_cast<uintptr_t>(arena.getEnd(Arena::Table(i)));
    for (; begin < end; begin += uintptr_t(1) << pageShift)
      if (unsigned last = lastOwners[(begin & (Arena::size - 1)) >> pageShift];
          last && last != forever)
        pages.push_back({last, begin});
  }
  llvm::sort(pages);
  owner = 0;
  ctx->startReleasingBodies();
}

void BodyMemory::mark(const void *object, size_t bytes) {
  uint32_t begin = Arena::getOffset(object);
  uint32_t page = begin >> pageShift, last = (begin + bytes - 1) >> pageShift;
  lastOwners[page] = lastOwners[last] = owner;
  if (LLVM_UNLIKELY(last - page > 1))
    std::fill(&lastOwners[page], &lastOwners[last], owner);
}
void BodyMemory::mark(Operation op) {
  detail::OperationImpl *impl = op.getImpl();
  mark(impl, sizeof(*impl));
  if (impl->numResults)
    mark(impl->results.getNonNull(),
         impl->numResults * sizeof(detail::ValueImpl));
  if (impl->numOperands)
    mark(impl->operands.getNonNull() - 1,
         (impl->numOperands + 1) * sizeof(OpOperand));
  if (impl->fields) {
    size_t before = impl->getCounts().getBytes();
    mark(reinterpret_cast<char *>(op.getFieldData()) - before,
         before + op.getInfo().numFieldWords * sizeof(uint64_t));
  }
}
void BodyMemory::mark(Region region) {
  for (Block block : region) {
    detail::BlockImpl *impl = block.getImpl();
    mark(impl, sizeof(*impl));
    if (impl->argumentCapacity)
      mark(impl->arguments.getNonNull(),
           impl->getArgumentBytes(impl->argumentCapacity));
    for (BlockArgument arg : block.getArguments())
      mark(&arg.getImpl(block), sizeof(detail::ValueImpl));
    for (Operation op : block) {
      mark(op);
      for (Region nested : op.getRegions())
        mark(nested);
    }
  }
}

void BodyMemory::releaseUpTo(Operation op) {
  while (op != *next) {
    ++next;
    ++owner;
  }
  while (numDead != pages.size() && pages[numDead].first <= owner + 1)
    ++numDead;
  // Batch the system calls. With assertions, release at once to find the uses
  // of a released body.
#ifdef NDEBUG
  constexpr size_t minBytes = 256 << 10;
#else
  constexpr size_t minBytes = 1;
#endif
  if ((numDead - numReleased) << pageShift >= minBytes)
    flush();
}
void BodyMemory::flush() {
  SmallVector<uintptr_t> addresses;
  for (; numReleased != numDead; ++numReleased)
    addresses.push_back(pages[numReleased].second);
  llvm::sort(addresses);
  const size_t pageSize = size_t(1) << pageShift;
  for (size_t i = 0, e = addresses.size(); i != e;) {
    size_t n = 1;
    while (i + n != e && addresses[i + n] == addresses[i] + n * pageSize)
      ++n;
    ReservedMemory::decommit(addresses[i], n * pageSize);
    i += n;
  }
}
