//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Node.h"

using namespace cir;

WalkResult AttrTypeWalker::walkSub(const detail::StorageBase *s,
                                   WalkOrder order) {
  WalkResult result = WalkResult::advance();
  if (!s->info->walk)
    return result;
  s->info->walk(
      s,
      [&](Attribute a) {
        if (!result.wasInterrupted() && walkAttr(a, order).wasInterrupted())
          result = WalkResult::interrupt();
      },
      [&](Type t) {
        if (!result.wasInterrupted() && walkType(t, order).wasInterrupted())
          result = WalkResult::interrupt();
      });
  return result;
}

template <typename T, typename Fns, typename SubFn>
static WalkResult walkNode(T node, WalkOrder order, const Fns &fns,
                           DenseMap<const void *, bool> &visited,
                           SubFn walkSub) {
  if (!visited.try_emplace(node.getAsOpaquePointer(), true).second)
    return WalkResult::advance();
  if (order == WalkOrder::PostOrder && walkSub().wasInterrupted())
    return WalkResult::interrupt();
  for (const auto &fn : llvm::reverse(fns)) {
    WalkResult r = fn(node);
    if (r.wasInterrupted())
      return r;
    if (r.wasSkipped())
      return WalkResult::advance();
  }
  return order == WalkOrder::PreOrder ? walkSub() : WalkResult::advance();
}

WalkResult AttrTypeWalker::walkAttr(Attribute a, WalkOrder order) {
  return walkNode(a, order, attrFns, visited,
                  [&] { return walkSub(a.getImpl(), order); });
}
WalkResult AttrTypeWalker::walkType(Type t, WalkOrder order) {
  return walkNode(t, order, typeFns, visited,
                  [&] { return walkSub(t.getImpl(), order); });
}

template <typename T, typename Fns>
static T replaceNode(T node, const Fns &fns,
                     DenseMap<const void *, const void *> &cache,
                     AttrTypeReplacer &replacer) {
  const void *key = node.getAsOpaquePointer();
  if (auto it = cache.find(key); it != cache.end())
    return T::getFromOpaquePointer(it->second);
  T result = node;
  WalkResult walk = WalkResult::advance();
  for (const auto &fn : llvm::reverse(fns)) {
    if (auto r = fn(node)) {
      std::tie(result, walk) = *r;
      break;
    }
  }
  if (result && walk == WalkResult::advance())
    if (auto *replace = result.getInfo().replace)
      result = T(static_cast<const typename T::ImplType *>(replace(
          result.getImpl(), [&](Attribute a) { return replacer.replace(a); },
          [&](Type t) { return replacer.replace(t); })));
  cache[key] = result.getAsOpaquePointer();
  return result;
}

Attribute AttrTypeReplacer::replace(Attribute a) {
  return replaceNode(a, attrFns, cache, *this);
}
Type AttrTypeReplacer::replace(Type t) {
  return replaceNode(t, typeFns, cache, *this);
}
