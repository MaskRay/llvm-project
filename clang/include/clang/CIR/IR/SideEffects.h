//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The effects of operations on memory, and whether operations can be erased or
// speculated.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_SIDEEFFECTS_H
#define CLANG_CIR_IR_SIDEEFFECTS_H

#include "clang/CIR/IR/Operation.h"

namespace cir {

namespace SideEffects {
// What an effect applies to. Each resource is one object, `T::get()`.
class Resource {
  StringLiteral name;
  bool addressable;

protected:
  constexpr Resource(StringLiteral name, bool addressable)
      : name(name), addressable(addressable) {}

public:
  StringRef getName() const { return name; }
  // Whether an access through a pointer can touch the resource.
  bool isAddressable() const { return addressable; }
};

struct DefaultResource : Resource {
  constexpr DefaultResource() : Resource("<Default>", true) {}
  static const DefaultResource *get();
};
// Allocations that an op with the AutomaticAllocationScope trait frees.
struct AutomaticAllocationScopeResource : Resource {
  constexpr AutomaticAllocationScopeResource()
      : Resource("AutomaticAllocationScope", true) {}
  static const AutomaticAllocationScopeResource *get();
};
// The rounding mode and exception state.
struct FloatingPointEnvironmentResource : Resource {
  constexpr FloatingPointEnvironmentResource()
      : Resource("FloatingPointEnvironment", false) {}
  static const FloatingPointEnvironmentResource *get();
};
} // namespace SideEffects

namespace MemoryEffects {
class Effect {
public:
  enum Kind { AllocateKind, FreeKind, ReadKind, WriteKind };
  Kind getKind() const { return kind; }

protected:
  constexpr explicit Effect(Kind kind) : kind(kind) {}

private:
  Kind kind;
};
template <typename T, Effect::Kind K> struct EffectBase : Effect {
  constexpr EffectBase() : Effect(K) {}
  static bool classof(const Effect *effect) { return effect->getKind() == K; }
  static const T *get() {
    static constexpr T instance;
    return &instance;
  }
};
struct Allocate : EffectBase<Allocate, Effect::AllocateKind> {};
struct Free : EffectBase<Free, Effect::FreeKind> {};
struct Read : EffectBase<Read, Effect::ReadKind> {};
struct Write : EffectBase<Write, Effect::WriteKind> {};

// An effect, what it applies to and optionally through which value.
class EffectInstance {
  using Resource = SideEffects::Resource;
  const Effect *effect;
  const Resource *resource;
  Value value;

public:
  EffectInstance(const Effect *effect,
                 const Resource *resource = SideEffects::DefaultResource::get())
      : effect(effect), resource(resource) {}
  EffectInstance(const Effect *effect, Value value,
                 const Resource *resource = SideEffects::DefaultResource::get())
      : effect(effect), resource(resource), value(value) {}
  EffectInstance(const Effect *effect, OpOperand *operand,
                 const Resource *resource = SideEffects::DefaultResource::get())
      : EffectInstance(effect, operand->get(), resource) {}

  const Effect *getEffect() const { return effect; }
  const Resource *getResource() const { return resource; }
  // Null if the effect is not on a value.
  Value getValue() const { return value; }
};
} // namespace MemoryEffects

namespace Speculation {
enum Speculatability {
  NotSpeculatable,
  Speculatable,
  RecursivelySpeculatable, // If all nested operations are.
};
} // namespace Speculation

// Implemented next to the ops. Appends the effects that `op` has itself, or
// returns false if they are unknown.
bool getMemoryEffects(Operation *op,
                      SmallVectorImpl<MemoryEffects::EffectInstance> &effects);
// Implemented next to the ops. NotSpeculatable if unknown.
Speculation::Speculatability getSpeculatability(Operation *op);

// The effects of `op` and, if it has the HasRecursiveMemoryEffects trait, of
// the operations in it. Unset if some are unknown.
std::optional<SmallVector<MemoryEffects::EffectInstance>>
getEffectsRecursively(Operation *op);
// Whether `op` has no effects, including those in its regions.
bool isMemoryEffectFree(Operation *op);

// Whether erasing `op` would not be noticed if it had no uses. Terminators and
// symbols are never dead.
bool wouldOpBeTriviallyDead(Operation *op);
// The same, and `op` has no uses.
bool isOpTriviallyDead(Operation *op);

// Whether `op` can run where it would not have, without undefined behavior.
bool isSpeculatable(Operation *op);
// Speculatable and free of effects.
bool isPure(Operation *op);

} // namespace cir

#endif // CLANG_CIR_IR_SIDEEFFECTS_H
