//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Uniqued types and attributes. Every class has one static NodeInfo; the
// identity of that object is the class's kind, so `isa` is a pointer compare.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_NODE_H
#define CLANG_CIR_IR_NODE_H

#include "clang/CIR/IR/Arena.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/PointerLikeTypeTraits.h"
#include <functional>
#include <vector>

namespace cir {
class AsmPrinter;
class Attribute;
class InFlightDiagnostic;
class Location;
class Context;
class Type;

struct NodeInfo;

namespace detail {
// Header of every uniqued attribute and type.
struct StorageBase {
  const NodeInfo *info = nullptr;
  // Whether this is or contains a SymbolRefAttr.
  bool hasSymbolRef = false;
};
// Folds the words of a key into a hash.
inline uint64_t hashWord(uint64_t hash, uint64_t word) {
  return llvm::densemap::detail::mix(llvm::rotl(hash, 23) ^ word);
}
} // namespace detail

struct AttributeStorage : detail::StorageBase {};
struct TypeStorage : detail::StorageBase {};

// Per-class data of an attribute or type class.
struct NodeInfo {
  // The mnemonic, e.g. "int". Builtin entities have their own syntax.
  StringLiteral mnemonic;
  // The TypeKind or AttrKind.
  unsigned kind;
  // The TypeInterface or AttrInterface bits of the class.
  uint32_t interfaces;
  void (*print)(const detail::StorageBase *, AsmPrinter &);
  void (*walk)(const detail::StorageBase *, function_ref<void(Attribute)>,
               function_ref<void(Type)>);
  // Rebuilds the entity from its immediate sub-elements, mapped by the
  // callbacks. Null if the entity has none.
  const detail::StorageBase *(*replace)(const detail::StorageBase *,
                                        function_ref<Attribute(Attribute)>,
                                        function_ref<Type(Type)>);
  // The type of a typed attribute, null for the others.
  Type (*getType)(const detail::StorageBase *);
};

// Allocates the payload of storages.
class StorageAllocator {
  Arena &alloc;
  Arena::Table table;

public:
  explicit StorageAllocator(Arena &alloc, Arena::Table table = Arena::Nodes)
      : alloc(alloc), table(table) {}
  template <typename T> ArrayRef<T> copyInto(ArrayRef<T> elements) {
    if (elements.empty())
      return {};
    T *result = alloc.allocate<T>(elements.size(), table);
    std::uninitialized_copy(elements.begin(), elements.end(), result);
    return ArrayRef<T>(result, elements.size());
  }
  StringRef copyInto(StringRef str) {
    if (str.empty())
      return {};
    char *result = alloc.allocate<char>(str.size() + 1, table);
    std::uninitialized_copy(str.begin(), str.end(), result);
    result[str.size()] = 0;
    return StringRef(result, str.size());
  }
  std::string copyInto(const std::string &str) { return str; }
  template <typename T> T *allocate() { return alloc.allocate<T>(1, table); }
};
using TypeStorageAllocator = StorageAllocator;
using AttributeStorageAllocator = StorageAllocator;

namespace detail {
// Find the storage with the given hash and key, or construct it.
StorageBase *
getOrCreateStorage(Context *ctx, const NodeInfo *info, unsigned hash,
                   function_ref<bool(const StorageBase *)> isEqual,
                   function_ref<StorageBase *(StorageAllocator &)> ctor);
StorageAllocator getStorageAllocator(Context *ctx);
// Run `dtor(storage)` when the context is destroyed.
void registerStorageDtor(Context *ctx, StorageBase *storage,
                         void (*dtor)(StorageBase *));

// Unique a `Storage` keyed by `args`. Storage provides KeyTy, operator==,
// hashKey and construct.
template <typename Storage, typename... Args>
Storage *getUniqued(Context *ctx, const NodeInfo *info, Args &&...args) {
  typename Storage::KeyTy key(std::forward<Args>(args)...);
  unsigned hash =
      hashWord(reinterpret_cast<uintptr_t>(info), Storage::hashKey(key));
  return static_cast<Storage *>(getOrCreateStorage(
      ctx, info, hash,
      [&](const StorageBase *s) {
        return static_cast<const Storage &>(*s) == key;
      },
      [&](StorageAllocator &alloc) -> StorageBase * {
        Storage *s = Storage::construct(alloc, std::move(key));
        if constexpr (!std::is_trivially_destructible_v<Storage>)
          registerStorageDtor(ctx, s, [](StorageBase *s) {
            static_cast<Storage *>(s)->~Storage();
          });
        return s;
      }));
}

} // namespace detail

//===----------------------------------------------------------------------===//
// Type
//===----------------------------------------------------------------------===//

class Type {
public:
  using ImplType = TypeStorage;
  using RootT = Type;

  constexpr Type() = default;
  Type(const ImplType *impl) : impl(const_cast<ImplType *>(impl)) {}

  bool operator==(Type other) const { return impl == other.impl; }
  bool operator!=(Type other) const { return impl != other.impl; }
  explicit operator bool() const { return impl; }
  bool operator!() const { return !impl; }

  const NodeInfo &getInfo() const { return *impl->info; }
  Context *getContext() const { return getContextOf(impl); }

  unsigned getKind() const { return impl->info->kind; }

  void print(raw_ostream &os) const;
  void dump() const;

  ImplType *getImpl() const { return impl; }
  const void *getAsOpaquePointer() const { return impl; }
  static Type getFromOpaquePointer(const void *p) {
    return Type(static_cast<const ImplType *>(p));
  }
  friend llvm::hash_code hash_value(Type t) { return llvm::hash_value(t.impl); }

protected:
  ImplType *impl = nullptr;
};

raw_ostream &operator<<(raw_ostream &os, Type type);

//===----------------------------------------------------------------------===//
// Attribute
//===----------------------------------------------------------------------===//

class Attribute {
public:
  using ImplType = AttributeStorage;
  using RootT = Attribute;
  using ValueType = void;

  constexpr Attribute() = default;
  Attribute(const ImplType *impl) : impl(const_cast<ImplType *>(impl)) {}

  bool operator==(Attribute other) const { return impl == other.impl; }
  bool operator!=(Attribute other) const { return impl != other.impl; }
  explicit operator bool() const { return impl; }
  bool operator!() const { return !impl; }

  const NodeInfo &getInfo() const {
    assert(impl && "null attribute or type");
    return *impl->info;
  }
  unsigned getKind() const { return getInfo().kind; }
  Context *getContext() const { return getContextOf(impl); }

  void print(raw_ostream &os, bool elideType = false) const;
  void dump() const;

  ImplType *getImpl() const { return impl; }
  const void *getAsOpaquePointer() const { return impl; }
  static Attribute getFromOpaquePointer(const void *p) {
    return Attribute(static_cast<const ImplType *>(p));
  }
  friend llvm::hash_code hash_value(Attribute a) {
    return llvm::hash_value(a.impl);
  }

protected:
  ImplType *impl = nullptr;
};

raw_ostream &operator<<(raw_ostream &os, Attribute attr);

// A constant: an attribute that has the type of the value it stands for.
class TypedAttr : public Attribute {
public:
  using Attribute::Attribute;
  static bool classof(Attribute a) { return a.getInfo().getType; }
  Type getType() const { return impl->info->getType(impl); }
};

//===----------------------------------------------------------------------===//
// Sub-element traversal
//===----------------------------------------------------------------------===//

namespace detail {
using AttrFn = function_ref<void(Attribute)>;
using TypeFn = function_ref<void(Type)>;
using MapAttrFn = function_ref<Attribute(Attribute)>;
using MapTypeFn = function_ref<Type(Type)>;

template <typename T>
void walkParam(const T &param, AttrFn attrFn, TypeFn typeFn) {
  if constexpr (std::is_convertible_v<T, Attribute>) {
    if (param)
      attrFn(param);
  } else if constexpr (std::is_convertible_v<T, Type>) {
    if (param)
      typeFn(param);
  }
}
template <typename T>
void walkParam(const std::optional<T> &param, AttrFn attrFn, TypeFn typeFn) {
  if (param)
    walkParam(*param, attrFn, typeFn);
}
template <typename T>
void walkParam(const ArrayRef<T> &param, AttrFn attrFn, TypeFn typeFn) {
  for (const T &t : param)
    walkParam(t, attrFn, typeFn);
}

// Parameters after substitution. Arrays need storage, hence the vector.
template <typename T> struct MappedParam {
  T value;
  MappedParam(const T &param, MapAttrFn attrFn, MapTypeFn typeFn)
      : value(param) {
    if constexpr (std::is_convertible_v<T, Attribute>) {
      if (param)
        value = llvm::cast<T>(attrFn(param));
    } else if constexpr (std::is_convertible_v<T, Type>) {
      if (param)
        value = llvm::cast<T>(typeFn(param));
    }
  }
  operator T() const { return value; }
};
template <typename T> struct MappedParam<std::optional<T>> {
  std::optional<T> value;
  MappedParam(const std::optional<T> &param, MapAttrFn attrFn,
              MapTypeFn typeFn) {
    if (param)
      value = MappedParam<T>(*param, attrFn, typeFn).value;
  }
  operator std::optional<T>() const { return value; }
};
template <typename T> struct MappedParam<ArrayRef<T>> {
  SmallVector<T> value;
  MappedParam(ArrayRef<T> param, MapAttrFn attrFn, MapTypeFn typeFn) {
    for (const T &t : param)
      value.push_back(MappedParam<T>(t, attrFn, typeFn).value);
  }
  operator ArrayRef<T>() const { return value; }
};
} // namespace detail

// Visits every attribute and type nested in an attribute or type, once,
// sub-elements first in post-order mode.
class AttrTypeWalker {
public:
  template <typename Fn> void addWalk(Fn fn);
  template <WalkOrder Order = WalkOrder::PostOrder>
  WalkResult walk(Attribute a) {
    return walkAttr(a, Order);
  }
  template <WalkOrder Order = WalkOrder::PostOrder> WalkResult walk(Type t) {
    return walkType(t, Order);
  }

private:
  WalkResult walkAttr(Attribute a, WalkOrder order);
  WalkResult walkType(Type t, WalkOrder order);
  WalkResult walkSub(const detail::StorageBase *s, WalkOrder order);
  std::vector<std::function<WalkResult(Attribute)>> attrFns;
  std::vector<std::function<WalkResult(Type)>> typeFns;
  DenseMap<const void *, bool> visited;
};

// Rewrites every attribute and type nested in an attribute or type. Later
// replacement functions take precedence.
class AttrTypeReplacer {
public:
  template <typename Fn> void addReplacement(Fn fn);
  Attribute replace(Attribute a);
  Type replace(Type t);

private:
  using AttrResult = std::optional<std::pair<Attribute, WalkResult>>;
  using TypeResult = std::optional<std::pair<Type, WalkResult>>;
  std::vector<std::function<AttrResult(Attribute)>> attrFns;
  std::vector<std::function<TypeResult(Type)>> typeFns;
  DenseMap<const void *, const void *> cache;
};

template <typename Fn> void AttrTypeWalker::addWalk(Fn fn) {
  using ArgT =
      std::decay_t<typename llvm::function_traits<Fn>::template arg_t<0>>;
  using RetT = std::invoke_result_t<Fn, ArgT>;
  auto call = [fn](auto entity) -> WalkResult {
    if (auto derived = llvm::dyn_cast<ArgT>(entity)) {
      if constexpr (std::is_convertible_v<RetT, WalkResult>)
        return fn(derived);
      else
        fn(derived);
    }
    return WalkResult::advance();
  };
  if constexpr (std::is_convertible_v<ArgT, Attribute>)
    attrFns.push_back([call](Attribute a) { return call(a); });
  else
    typeFns.push_back([call](Type t) { return call(t); });
}

template <typename Fn> void AttrTypeReplacer::addReplacement(Fn fn) {
  using ArgT =
      std::decay_t<typename llvm::function_traits<Fn>::template arg_t<0>>;
  using RetT = std::invoke_result_t<Fn, ArgT>;
  auto call = [fn](auto entity)
      -> std::optional<std::pair<decltype(entity), WalkResult>> {
    auto derived = llvm::dyn_cast<ArgT>(entity);
    if (!derived)
      return std::nullopt;
    if constexpr (std::is_convertible_v<RetT, decltype(entity)>) {
      auto result = fn(derived);
      return std::make_pair(decltype(entity)(result), WalkResult::advance());
    } else {
      auto result = fn(derived);
      if (!result)
        return std::nullopt;
      if constexpr (std::is_convertible_v<decltype(*result), decltype(entity)>)
        return std::make_pair(decltype(entity)(*result), WalkResult::advance());
      else
        return std::make_pair(decltype(entity)(result->first), result->second);
    }
  };
  if constexpr (std::is_convertible_v<ArgT, Attribute>)
    attrFns.push_back([call](Attribute a) { return call(a); });
  else
    typeFns.push_back([call](Type t) { return call(t); });
}

} // namespace cir

namespace llvm {
template <typename T>
struct DenseMapInfo<T,
                    std::enable_if_t<(std::is_base_of_v<cir::Type, T> ||
                                      std::is_base_of_v<cir::Attribute, T>)>> {
  static unsigned getHashValue(T val) {
    return DenseMapInfo<const void *>::getHashValue(val.getAsOpaquePointer());
  }
  static bool isEqual(T lhs, T rhs) { return lhs == rhs; }
};

// The base of the traits of a node class. Each class used in a PointerUnion
// needs a specialization.
template <typename T> struct CIRNodePointerTraits {
  static void *getAsVoidPointer(T v) {
    return const_cast<void *>(v.getAsOpaquePointer());
  }
  static T getFromVoidPointer(void *p) {
    return T(static_cast<typename T::ImplType *>(p));
  }
  static constexpr int NumLowBitsAvailable = 3;
};
template <>
struct PointerLikeTypeTraits<cir::Type> : CIRNodePointerTraits<cir::Type> {};
template <>
struct PointerLikeTypeTraits<cir::Attribute>
    : CIRNodePointerTraits<cir::Attribute> {};

template <typename To, typename From>
struct CastInfo<
    To, From,
    std::enable_if_t<
        std::is_base_of_v<cir::Type, std::remove_const_t<From>> ||
        std::is_base_of_v<cir::Attribute, std::remove_const_t<From>>>>
    : NullableValueCastFailed<To>,
      DefaultDoCastIfPossible<To, From, CastInfo<To, From>> {
  static bool isPossible(From v) {
    if constexpr (std::is_base_of_v<To, std::remove_const_t<From>>)
      return true;
    else
      return To::classof(v);
  }
  static To doCast(From v) { return To(v.getImpl()); }
};
} // namespace llvm

#endif // CLANG_CIR_IR_NODE_H
