//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/SideEffects.h"
#include "clang/CIR/IR/SymbolTable.h"

using namespace cir;
using MemoryEffects::EffectInstance;

template <typename T> static const T *getResource() {
  static constexpr T resource;
  return &resource;
}
const SideEffects::DefaultResource *SideEffects::DefaultResource::get() {
  return getResource<DefaultResource>();
}
const SideEffects::AutomaticAllocationScopeResource *
SideEffects::AutomaticAllocationScopeResource::get() {
  return getResource<AutomaticAllocationScopeResource>();
}
const SideEffects::FloatingPointEnvironmentResource *
SideEffects::FloatingPointEnvironmentResource::get() {
  return getResource<FloatingPointEnvironmentResource>();
}

static bool isRecursive(Operation *op) {
  return op->hasTrait(OpTrait::HasRecursiveMemoryEffects);
}
static bool allNested(Operation *op, function_ref<bool(Operation *)> pred) {
  return llvm::all_of(op->getRegions(), [&](Region &region) {
    return llvm::all_of(region.getOps(),
                        [&](Operation &nested) { return pred(&nested); });
  });
}

std::optional<SmallVector<EffectInstance>>
cir::getEffectsRecursively(Operation *op) {
  SmallVector<EffectInstance> effects;
  auto visit = [&](auto &visit, Operation *op) -> bool {
    bool recursive = isRecursive(op);
    if (!getMemoryEffects(op, effects) && !recursive)
      return false;
    return !recursive || allNested(op, [&](Operation *nested) {
      return visit(visit, nested);
    });
  };
  if (!visit(visit, op))
    return std::nullopt;
  return effects;
}

bool cir::isMemoryEffectFree(Operation *op) {
  SmallVector<EffectInstance, 1> effects;
  bool recursive = isRecursive(op);
  if (!getMemoryEffects(op, effects) && !recursive)
    return false;
  return effects.empty() && (!recursive || allNested(op, isMemoryEffectFree));
}

// Ignores uses and terminators, so that a region does not keep its op alive.
static bool hasOnlyRemovableEffects(Operation *op) {
  SmallVector<EffectInstance, 1> effects;
  bool recursive = isRecursive(op);
  if (!getMemoryEffects(op, effects) && !recursive)
    return false;
  // Any effect on memory that the op allocates and returns goes away with it.
  SmallPtrSet<const void *, 4> allocated;
  for (const EffectInstance &effect : effects)
    if (llvm::isa<MemoryEffects::Allocate>(effect.getEffect()) &&
        effect.getValue() && effect.getValue().getDefiningOp() == op)
      allocated.insert(effect.getValue().getAsOpaquePointer());
  return llvm::all_of(effects,
                      [&](const EffectInstance &effect) {
                        return llvm::isa<MemoryEffects::Read>(
                                   effect.getEffect()) ||
                               allocated.contains(
                                   effect.getValue().getAsOpaquePointer());
                      }) &&
         (!recursive || allNested(op, hasOnlyRemovableEffects));
}
bool cir::wouldOpBeTriviallyDead(Operation *op) {
  return !op->hasTrait(OpTrait::IsTerminator) &&
         !op->getInfo().findField(SymbolTable::getSymbolAttrName()) &&
         hasOnlyRemovableEffects(op);
}
bool cir::isOpTriviallyDead(Operation *op) {
  return op->use_empty() && wouldOpBeTriviallyDead(op);
}

bool cir::isSpeculatable(Operation *op) {
  switch (getSpeculatability(op)) {
  case Speculation::NotSpeculatable:
    return false;
  case Speculation::Speculatable:
    return true;
  case Speculation::RecursivelySpeculatable:
    return allNested(op, isSpeculatable);
  }
  llvm_unreachable("unknown speculatability");
}
bool cir::isPure(Operation *op) {
  return isSpeculatable(op) && isMemoryEffectFree(op);
}
