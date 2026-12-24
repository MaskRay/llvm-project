//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "llvm/ADT/DenseMap.h"

using namespace cir;

struct Context::Impl {
  llvm::BumpPtrAllocator allocator;
  // Storages by hash; the chain holds those whose hashes are equal.
  DenseMap<unsigned, SmallVector<detail::StorageBase *, 1>> storages;
  std::vector<std::pair<detail::StorageBase *, void (*)(detail::StorageBase *)>>
      dtors;
  DiagnosticEngine diagEngine;
};

Context::Context() : impl(std::make_unique<Impl>()) {}
DiagnosticEngine &Context::getDiagEngine() { return impl->diagEngine; }
Context::~Context() {
  for (auto [storage, dtor] : impl->dtors)
    dtor(storage);
}

detail::StorageBase *detail::getOrCreateStorage(
    Context *ctx, const NodeInfo *info, unsigned hash,
    function_ref<bool(const StorageBase *)> isEqual,
    function_ref<StorageBase *(StorageAllocator &)> ctor) {
  Context::Impl &impl = ctx->getImpl();
  for (StorageBase *s : impl.storages.lookup(hash))
    if (s->info == info && isEqual(s))
      return s;
  StorageAllocator alloc(impl.allocator);
  StorageBase *s = ctor(alloc);
  s->info = info;
  s->context = ctx;
  impl.storages[hash].push_back(s);
  return s;
}

StorageAllocator detail::getStorageAllocator(Context *ctx) {
  return StorageAllocator(ctx->getImpl().allocator);
}

void detail::registerStorageDtor(Context *ctx, StorageBase *storage,
                                 void (*dtor)(StorageBase *)) {
  ctx->getImpl().dtors.push_back({storage, dtor});
}
