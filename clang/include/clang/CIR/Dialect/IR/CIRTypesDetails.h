//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains implementation details, such as storage structures, of
// CIR dialect types.
//
//===----------------------------------------------------------------------===//
#ifndef CIR_DIALECT_IR_CIRTYPESDETAILS_H
#define CIR_DIALECT_IR_CIRTYPESDETAILS_H

#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "llvm/ADT/Hashing.h"
#include <tuple>

namespace cir {
namespace detail {

//===----------------------------------------------------------------------===//
// Construction
//===----------------------------------------------------------------------===//

template <typename T> using VerifyInvariantsOf = decltype(&T::verifyInvariants);

// Uniques a `T` whose parameters are known to be valid.
template <typename T, typename... Args>
T getNode(Context *context, const Args &...args) {
  if constexpr (llvm::is_detected<VerifyInvariantsOf, T>::value)
    assert(succeeded(
        T::verifyInvariants(getDefaultDiagnosticEmitFn(context), args...)));
  return T::getUniqued(context, args...);
}

// Returns null if the parameters are not valid.
template <typename T, typename... Args>
T getNodeChecked(function_ref<InFlightDiagnostic()> emitError, Context *context,
                 const Args &...args) {
  if (failed(T::verifyInvariants(emitError, args...)))
    return T();
  return T::getUniqued(context, args...);
}

//===----------------------------------------------------------------------===//
// ParamStorage
//===----------------------------------------------------------------------===//

template <typename T>
inline constexpr bool isNode =
    std::is_convertible_v<T, Attribute> || std::is_convertible_v<T, Type>;
template <typename T>
inline constexpr bool isNode<std::optional<T>> = isNode<T>;
template <typename T>
inline constexpr bool isNode<llvm::ArrayRef<T>> = isNode<T>;

template <typename T> bool isEqualParam(const T &a, const T &b) {
  if constexpr (std::is_same_v<T, llvm::APInt>)
    return a.getBitWidth() == b.getBitWidth() && a == b;
  else if constexpr (std::is_same_v<T, llvm::APFloat>)
    return a.bitwiseIsEqual(b);
  else
    return a == b;
}
template <typename T> uint64_t hashParam(const T &param) {
  if constexpr (std::is_convertible_v<T, Attribute> ||
                std::is_convertible_v<T, Type>)
    return uintptr_t(param.getAsOpaquePointer());
  else if constexpr (std::is_enum_v<T> || std::is_integral_v<T>)
    return uint64_t(param);
  else if constexpr (std::is_same_v<T, llvm::APInt>)
    return param.isSingleWord()
               ? hashWord(param.getBitWidth(), param.getZExtValue())
               : uint64_t(hash_value(param));
  else
    return size_t(llvm::hash_combine(param));
}
template <typename T> T copyParam(StorageAllocator &, const T &param) {
  return param;
}
template <typename T>
llvm::ArrayRef<T> copyParam(StorageAllocator &alloc,
                            const llvm::ArrayRef<T> &param) {
  return alloc.copyInto(param);
}
inline llvm::StringRef copyParam(StorageAllocator &alloc,
                                 const llvm::StringRef &param) {
  return alloc.copyInto(param);
}

// The storage of a type or attribute that is its parameters.
template <typename DerivedT, typename BaseT, typename... Params>
struct ParamStorage : BaseT {
  using KeyTy = std::tuple<Params...>;
  static constexpr bool hasNodes = (isNode<Params> || ...);

  KeyTy key;

  template <typename... Args>
  explicit ParamStorage(std::in_place_t, Args &&...args)
      : key(std::forward<Args>(args)...) {}

  bool operator==(const KeyTy &other) const {
    return isEqual(other, std::index_sequence_for<Params...>());
  }
  static llvm::hash_code hashKey(const KeyTy &key) {
    return std::apply(
        [](const Params &...params) {
          uint64_t hash = 0;
          ((hash = hashWord(hash, hashParam(params))), ...);
          return llvm::hash_code(hash);
        },
        key);
  }
  static DerivedT *construct(StorageAllocator &alloc, KeyTy &&key) {
    return std::apply(
        [&](const Params &...params) {
          return new (alloc.allocate<DerivedT>())
              DerivedT(std::in_place, copyParam(alloc, params)...);
        },
        key);
  }

  void walk(AttrFn attrFn, TypeFn typeFn) const {
    std::apply(
        [&](const Params &...params) {
          (walkParam(params, attrFn, typeFn), ...);
        },
        key);
  }
  template <typename T> T replace(MapAttrFn attrFn, MapTypeFn typeFn) const {
    return std::apply(
        [&](const Params &...params) {
          return getNode<T>(
              getContextOf(this),
              Params(MappedParam<Params>(params, attrFn, typeFn))...);
        },
        key);
  }

private:
  template <size_t... I>
  bool isEqual(const KeyTy &other, std::index_sequence<I...>) const {
    return (isEqualParam(std::get<I>(key), std::get<I>(other)) && ...);
  }
};

//===----------------------------------------------------------------------===//
// NodeInfo
//===----------------------------------------------------------------------===//

template <typename T>
using SyntaxPrinterOf =
    decltype(std::declval<const T &>().print(std::declval<AsmPrinter &>()));

template <typename T>
constexpr NodeInfo makeNodeInfo(llvm::StringLiteral mnemonic, unsigned kind) {
  using Storage = typename T::Storage;
  using ImplType = typename T::ImplType;
  NodeInfo info{mnemonic, kind,    T::interfaceMask, nullptr,
                nullptr,  nullptr, nullptr};
  if constexpr (llvm::is_detected<SyntaxPrinterOf, T>::value)
    info.print = [](const StorageBase *s, AsmPrinter &printer) {
      T(static_cast<const ImplType *>(s)).print(printer);
    };
  if constexpr (Storage::hasNodes) {
    info.walk = [](const StorageBase *s, AttrFn attrFn, TypeFn typeFn) {
      static_cast<const Storage *>(s)->walk(attrFn, typeFn);
    };
    info.replace = [](const StorageBase *s, MapAttrFn attrFn,
                      MapTypeFn typeFn) -> const StorageBase * {
      return static_cast<const Storage *>(s)
          ->template replace<T>(attrFn, typeFn)
          .getImpl();
    };
  }
  if constexpr (std::is_base_of_v<TypedAttr, T>)
    info.getType = [](const StorageBase *s) -> Type {
      return T(static_cast<const ImplType *>(s)).getType();
    };
  return info;
}

//===----------------------------------------------------------------------===//
// Enums
//===----------------------------------------------------------------------===//

// `AttrT` is void if there is no attribute class for the enum, which then is
// an integer in the generic form.
template <typename EnumT, typename AttrT>
constexpr EnumInfo makeEnumInfo(llvm::ArrayRef<llvm::StringLiteral> cases,
                                bool isBitEnum) {
  using IntT = std::underlying_type_t<EnumT>;
  return EnumInfo{
      [](uint64_t value) {
        return std::string(stringifyEnum(static_cast<EnumT>(value)));
      },
      [](llvm::StringRef str) -> std::optional<uint64_t> {
        if (std::optional<EnumT> value = symbolizeEnum<EnumT>(str))
          return static_cast<uint64_t>(*value);
        return std::nullopt;
      },
      cases,
      isBitEnum,
      [](uint64_t value, Context *context) -> Attribute {
        if constexpr (std::is_void_v<AttrT>)
          return IntegerAttr::get(
              IntegerType::get(context, sizeof(IntT) * CHAR_BIT), value);
        else
          return AttrT::get(context, static_cast<EnumT>(value));
      },
      [](Attribute attr) -> std::optional<uint64_t> {
        if constexpr (std::is_void_v<AttrT>) {
          if (auto value = llvm::dyn_cast<IntegerAttr>(attr);
              value &&
              value.getValue().getActiveBits() <= sizeof(IntT) * CHAR_BIT)
            if (uint64_t v = value.getValue().getZExtValue();
                symbolizeEnum<EnumT>(v))
              return v;
        } else {
          if (auto value = llvm::dyn_cast<AttrT>(attr))
            return static_cast<uint64_t>(value.getValue());
        }
        return std::nullopt;
      }};
}

using SeparatorParser = ParseResult (AsmParser::*)();

// Parses one enumerator or, given a separator, a list of bits. `summary` says
// in the diagnostics what the enum is.
FailureOr<uint64_t> parseEnumValue(AsmParser &parser, const EnumInfo &info,
                                   llvm::StringRef summary,
                                   SeparatorParser separator);
// Absent if the next token is not an enumerator.
FailureOr<std::optional<uint64_t>>
parseOptionalEnumValue(AsmParser &parser, const EnumInfo &info,
                       llvm::StringRef summary);

// `true`, `false` or an i1 integer.
FailureOr<bool> parseBool(AsmParser &parser);

template <typename EnumT>
FailureOr<EnumT> parseEnum(AsmParser &parser, const EnumInfo &info,
                           llvm::StringRef summary,
                           SeparatorParser separator = nullptr) {
  FailureOr<uint64_t> value = parseEnumValue(parser, info, summary, separator);
  if (failed(value))
    return failure();
  return static_cast<EnumT>(*value);
}
template <typename EnumT>
FailureOr<std::optional<EnumT>> parseOptionalEnum(AsmParser &parser,
                                                  const EnumInfo &info,
                                                  llvm::StringRef summary) {
  FailureOr<std::optional<uint64_t>> value =
      parseOptionalEnumValue(parser, info, summary);
  if (failed(value))
    return failure();
  if (!*value)
    return std::optional<EnumT>();
  return std::optional<EnumT>(static_cast<EnumT>(**value));
}

//===----------------------------------------------------------------------===//
// CIR StructTypeStorage
//===----------------------------------------------------------------------===//

// The layout of a complete struct for `target`.
struct StructLayout {
  const TargetLayout *target;
  unsigned size;
  uint64_t align;
  llvm::ArrayRef<unsigned> offsets;
};

// Type storage for CIR struct/class types.
struct StructTypeStorage : public cir::TypeStorage {
  static constexpr bool hasNodes = true;

  struct KeyTy {
    llvm::ArrayRef<cir::Type> members;
    cir::StringAttr name;
    bool incomplete;
    bool packed;
    llvm::ArrayRef<RecordMemberKind> member_kinds;
    bool is_class;

    KeyTy(llvm::ArrayRef<cir::Type> members, cir::StringAttr name,
          bool incomplete, bool packed,
          llvm::ArrayRef<RecordMemberKind> member_kinds, bool is_class)
        : members(members), name(name), incomplete(incomplete), packed(packed),
          member_kinds(member_kinds), is_class(is_class) {}
  };

  llvm::ArrayRef<cir::Type> members;
  cir::StringAttr name;
  bool incomplete;
  bool packed;
  llvm::ArrayRef<RecordMemberKind> member_kinds;
  bool is_class;
  mutable const StructLayout *layout = nullptr;

  StructTypeStorage(llvm::ArrayRef<cir::Type> members, cir::StringAttr name,
                    bool incomplete, bool packed,
                    llvm::ArrayRef<RecordMemberKind> member_kinds,
                    bool is_class)
      : members(members), name(name), incomplete(incomplete), packed(packed),
        member_kinds(member_kinds), is_class(is_class) {
    assert((name || !incomplete) && "Incomplete records must have a name");
    assert(member_kinds.size() == members.size() &&
           "every member must say what it holds");
  }

  bool operator==(const KeyTy &key) const {
    if (name)
      return (name == key.name) && (is_class == key.is_class);
    return std::tie(members, name, incomplete, packed, member_kinds,
                    is_class) == std::tie(key.members, key.name, key.incomplete,
                                          key.packed, key.member_kinds,
                                          key.is_class);
  }

  static llvm::hash_code hashKey(const KeyTy &key) {
    if (key.name)
      return hashWord(hashParam(key.name), key.is_class);
    return llvm::hash_combine(key.members, key.incomplete, key.packed,
                              key.member_kinds, key.is_class);
  }

  static StructTypeStorage *construct(cir::TypeStorageAllocator &allocator,
                                      const KeyTy &key) {
    return new (allocator.allocate<StructTypeStorage>()) StructTypeStorage(
        allocator.copyInto(key.members), key.name, key.incomplete, key.packed,
        allocator.copyInto(key.member_kinds), key.is_class);
  }

  void walk(AttrFn attrFn, TypeFn typeFn) const {
    walkParam(members, attrFn, typeFn);
  }
  // The sub-elements of an identified record are not replaced.
  template <typename T> T replace(MapAttrFn attrFn, MapTypeFn typeFn) const {
    if (name)
      return T(this);
    return getNode<T>(
        getContextOf(this),
        llvm::ArrayRef<cir::Type>(
            MappedParam<llvm::ArrayRef<cir::Type>>(members, attrFn, typeFn)),
        name, incomplete, packed, member_kinds, is_class);
  }

  // Mutates the members and attributes of an identified struct/class.
  llvm::LogicalResult mutate(cir::TypeStorageAllocator &allocator,
                             llvm::ArrayRef<cir::Type> members, bool packed,
                             llvm::ArrayRef<RecordMemberKind> memberKinds) {
    if (!name)
      return llvm::failure();

    // A second completion must agree with the first in every parameter,
    // including the kinds: otherwise it silently keeps the kinds it was given
    // the first time.
    if (!incomplete)
      return cir::success((this->members == members) &&
                          (this->packed == packed) &&
                          (this->member_kinds == memberKinds));

    // mutate is the one entrance verify() never sees, so check the length here
    // rather than leave it to an assert.
    if (memberKinds.size() != members.size())
      return llvm::failure();

    this->members = allocator.copyInto(members);
    this->packed = packed;
    this->member_kinds = allocator.copyInto(memberKinds);
    incomplete = false;
    return llvm::success();
  }
};

//===----------------------------------------------------------------------===//
// CIR UnionTypeStorage
//===----------------------------------------------------------------------===//

// The layout of a complete union for `target`.
struct UnionLayout {
  const TargetLayout *target;
  cir::Type storage;
  uint64_t size, align;
};

// Type storage for CIR union types.
struct UnionTypeStorage : public cir::TypeStorage {
  static constexpr bool hasNodes = true;

  struct KeyTy {
    llvm::ArrayRef<cir::Type> members;
    cir::StringAttr name;
    bool incomplete;
    bool packed;
    cir::Type padding;
    llvm::ArrayRef<RecordMemberKind> member_kinds;

    KeyTy(llvm::ArrayRef<cir::Type> members, cir::StringAttr name,
          bool incomplete, bool packed, cir::Type padding,
          llvm::ArrayRef<RecordMemberKind> member_kinds)
        : members(members), name(name), incomplete(incomplete), packed(packed),
          padding(padding), member_kinds(member_kinds) {}
  };

  llvm::ArrayRef<cir::Type> members;
  cir::StringAttr name;
  bool incomplete;
  bool packed;
  cir::Type padding;
  llvm::ArrayRef<RecordMemberKind> member_kinds;
  mutable const UnionLayout *layout = nullptr;

  UnionTypeStorage(llvm::ArrayRef<cir::Type> members, cir::StringAttr name,
                   bool incomplete, bool packed, cir::Type padding,
                   llvm::ArrayRef<RecordMemberKind> member_kinds)
      : members(members), name(name), incomplete(incomplete), packed(packed),
        padding(padding), member_kinds(member_kinds) {
    assert((name || !incomplete) && "Incomplete records must have a name");
    assert(member_kinds.size() == members.size() &&
           "every member must say what it holds");
  }

  bool operator==(const KeyTy &key) const {
    if (name)
      return name == key.name;
    return std::tie(members, name, incomplete, packed, padding, member_kinds) ==
           std::tie(key.members, key.name, key.incomplete, key.packed,
                    key.padding, key.member_kinds);
  }

  static llvm::hash_code hashKey(const KeyTy &key) {
    if (key.name)
      return hashParam(key.name);
    return llvm::hash_combine(key.members, key.incomplete, key.packed,
                              key.padding, key.member_kinds);
  }

  static UnionTypeStorage *construct(cir::TypeStorageAllocator &allocator,
                                     const KeyTy &key) {
    return new (allocator.allocate<UnionTypeStorage>()) UnionTypeStorage(
        allocator.copyInto(key.members), key.name, key.incomplete, key.packed,
        key.padding, allocator.copyInto(key.member_kinds));
  }

  void walk(AttrFn attrFn, TypeFn typeFn) const {
    walkParam(members, attrFn, typeFn);
    walkParam(padding, attrFn, typeFn);
  }
  // The sub-elements of an identified record are not replaced.
  template <typename T> T replace(MapAttrFn attrFn, MapTypeFn typeFn) const {
    if (name)
      return T(this);
    return getNode<T>(
        getContextOf(this),
        llvm::ArrayRef<cir::Type>(
            MappedParam<llvm::ArrayRef<cir::Type>>(members, attrFn, typeFn)),
        name, incomplete, packed,
        Type(MappedParam<Type>(padding, attrFn, typeFn)), member_kinds);
  }

  // Mutates the members and attributes of an identified union.
  llvm::LogicalResult mutate(cir::TypeStorageAllocator &allocator,
                             llvm::ArrayRef<cir::Type> members, bool packed,
                             cir::Type padding,
                             llvm::ArrayRef<RecordMemberKind> memberKinds) {
    if (!name)
      return llvm::failure();

    // A second completion must agree with the first in every parameter,
    // including the kinds: otherwise it silently keeps the kinds it was given
    // the first time.
    if (!incomplete)
      return cir::success(
          (this->members == members) && (this->packed == packed) &&
          (this->padding == padding) && (this->member_kinds == memberKinds));

    // mutate is the one entrance verify() never sees, so check the length here
    // rather than leave it to an assert.
    if (memberKinds.size() != members.size())
      return llvm::failure();

    this->members = allocator.copyInto(members);
    this->packed = packed;
    this->padding = padding;
    this->member_kinds = allocator.copyInto(memberKinds);
    incomplete = false;
    return llvm::success();
  }
};

//===----------------------------------------------------------------------===//
// custom<> directives
//===----------------------------------------------------------------------===//

// A parameter that a custom parser sets, as a `T &` or as a `FailureOr<T> &`.
template <typename T> struct BoundParam {
  FailureOr<T> &value;
  operator T &() {
    value = T();
    return *value;
  }
  operator FailureOr<T> &() { return value; }
};
template <typename T> BoundParam<T> bindParam(FailureOr<T> &value) {
  return {value};
}

} // namespace detail
} // namespace cir

#endif // CIR_DIALECT_IR_CIRTYPESDETAILS_H
