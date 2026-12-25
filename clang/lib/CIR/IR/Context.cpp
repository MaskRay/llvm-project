//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "clang/CIR/IR/Operation.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace cir;

namespace {
struct UniquedStorage {
  unsigned hash;
  detail::StorageBase *storage;
};
struct StorageKey {
  unsigned hash;
  const NodeInfo *info;
  function_ref<bool(const detail::StorageBase *)> isEqual;
};
struct UniquedStorageInfo {
  static unsigned getHashValue(const UniquedStorage &s) { return s.hash; }
  static unsigned getHashValue(const StorageKey &key) { return key.hash; }
  static bool isEqual(const UniquedStorage &a, const UniquedStorage &b) {
    return a.storage == b.storage;
  }
  static bool isEqual(const StorageKey &key, const UniquedStorage &s) {
    return key.hash == s.hash && key.info == s.storage->info &&
           key.isEqual(s.storage);
  }
};
} // namespace

struct Context::Impl {
  llvm::BumpPtrAllocator allocator;
  DenseSet<UniquedStorage, UniquedStorageInfo> storages;
  llvm::SmallPtrSet<const NodeInfo *, 32> createdNodes, nestedNodes;
  // By OpKind.
  llvm::BitVector createdOps;
  std::vector<std::pair<detail::StorageBase *, void (*)(detail::StorageBase *)>>
      dtors;
  DiagnosticEngine diagEngine;
};

Context::Context() : impl(std::make_unique<Impl>()) {}
DiagnosticEngine &Context::getDiagEngine() { return impl->diagEngine; }
bool Context::hasCreated(const NodeInfo &info) const {
  return impl->createdNodes.contains(&info);
}
bool Context::hasNested(const NodeInfo &info) const {
  return impl->nestedNodes.contains(&info);
}
bool Context::hasCreated(const OpInfo &info) const {
  return info.kind < impl->createdOps.size() && impl->createdOps[info.kind];
}
void Context::noteCreated(const OpInfo &info) {
  // The module has no OpKind.
  if (info.kind == ~0u)
    return;
  if (info.kind >= impl->createdOps.size())
    impl->createdOps.resize(info.kind + 1);
  impl->createdOps.set(info.kind);
}
StringAttr Context::getLiteral(StringRef name) {
  auto &[data, attr] =
      literals[llvm::densemap::detail::mix(uintptr_t(name.data())) %
               std::size(literals)];
  // Literals can share their tails, so the length may differ.
  if (data != name.data() ||
      llvm::cast<StringAttr>(attr).getValue().size() != name.size()) {
    data = name.data();
    attr = StringAttr::get(this, name);
  }
  return llvm::cast<StringAttr>(attr);
}
Context::~Context() {
  for (auto [storage, dtor] : impl->dtors)
    dtor(storage);
}

detail::StorageBase *detail::getOrCreateStorage(
    Context *ctx, const NodeInfo *info, unsigned hash,
    function_ref<bool(const StorageBase *)> isEqual,
    function_ref<StorageBase *(StorageAllocator &)> ctor) {
  Context::Impl &impl = ctx->getImpl();
  if (auto it = impl.storages.find_as(StorageKey{hash, info, isEqual});
      it != impl.storages.end())
    return it->storage;
  StorageAllocator alloc(impl.allocator);
  StorageBase *s = ctor(alloc);
  s->info = info;
  s->context = ctx;
  impl.storages.insert({hash, s});
  impl.createdNodes.insert(info);
  s->hasSymbolRef = info == &SymbolRefAttr::info;
  if (info->walk)
    info->walk(
        s,
        [&](Attribute a) {
          impl.nestedNodes.insert(&a.getInfo());
          s->hasSymbolRef |= a.getImpl()->hasSymbolRef;
        },
        [&](Type t) {
          impl.nestedNodes.insert(&t.getInfo());
          s->hasSymbolRef |= t.getImpl()->hasSymbolRef;
        });
  return s;
}

StorageAllocator detail::getStorageAllocator(Context *ctx) {
  return StorageAllocator(ctx->getImpl().allocator);
}

void detail::registerStorageDtor(Context *ctx, StorageBase *storage,
                                 void (*dtor)(StorageBase *)) {
  ctx->getImpl().dtors.push_back({storage, dtor});
}
