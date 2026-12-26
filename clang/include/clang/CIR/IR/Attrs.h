//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The builtin types, attributes and locations that CIR uses.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_ATTRS_H
#define CLANG_CIR_IR_ATTRS_H

#include "clang/CIR/IR/AttrKey.h"
#include "clang/CIR/IR/Node.h"

namespace cir {
class Operation;

// Kinds of the attributes and types below. The generated ones follow.
enum class BuiltinKind : unsigned {
  String,
  Unit,
  TypeAttr,
  Array,
  Dictionary,
  SymbolRef,
  DenseBool,
  DenseI8,
  DenseI32,
  DenseI64,
  Distinct,
  Integer,
  F64,
  UnknownLoc,
  FileLineColLoc,
  NameLoc,
  CallSiteLoc,
  FusedLoc,
  IntegerType,
  TokenType,
  NumKinds
};
class TypeRange;

InFlightDiagnostic emitError(Location loc);

namespace detail {
// The CRTP base of concrete attribute and type classes.
template <typename ConcreteT, typename BaseT, typename StorageT>
class StorageUser : public BaseT {
public:
  using BaseT::BaseT;
  using Base = StorageUser;
  using Storage = StorageT;

  static bool classof(typename BaseT::RootT v) {
    return &v.getInfo() == &ConcreteT::info;
  }
  StorageT *getStorage() const { return static_cast<StorageT *>(this->impl); }

  template <typename... Args>
  static ConcreteT getUniqued(Context *ctx, Args &&...args) {
    return ConcreteT(detail::getUniqued<StorageT>(ctx, &ConcreteT::info,
                                                  std::forward<Args>(args)...));
  }
  template <typename... Args> LogicalResult mutate(Args &&...args) {
    StorageAllocator alloc = getStorageAllocator(this->getContext());
    return getStorage()->mutate(alloc, std::forward<Args>(args)...);
  }
};
} // namespace detail

//===----------------------------------------------------------------------===//
// Attributes and locations
//===----------------------------------------------------------------------===//

// Storage of an attribute whose key is one value.
template <typename T> struct SimpleAttrStorage : AttributeStorage {
  using KeyTy = T;
  T value;
  explicit SimpleAttrStorage(T value) : value(std::move(value)) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) {
    using llvm::hash_value;
    return hash_value(k);
  }
  static SimpleAttrStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    if constexpr (std::is_same_v<T, StringRef>)
      return new (alloc.allocate<SimpleAttrStorage>())
          SimpleAttrStorage(alloc.copyInto(k));
    else
      return new (alloc.allocate<SimpleAttrStorage>())
          SimpleAttrStorage(std::move(k));
  }
};
template <typename T> struct ArrayAttrStorage : AttributeStorage {
  using KeyTy = ArrayRef<T>;
  ArrayRef<T> value;
  explicit ArrayAttrStorage(ArrayRef<T> value) : value(value) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) {
    if constexpr (std::is_convertible_v<T, Attribute>) {
      uint64_t hash = k.size();
      for (Attribute a : k)
        hash = detail::hashWord(hash, uintptr_t(a.getAsOpaquePointer()));
      return hash;
    } else {
      return llvm::hash_value(k);
    }
  }
  static ArrayAttrStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<ArrayAttrStorage>())
        ArrayAttrStorage(alloc.copyInto(k));
  }
};

struct StringAttrStorage : AttributeStorage {
  using KeyTy = std::pair<StringRef, Type>;
  KeyTy value;
  // The first eight bytes as a big-endian number, which decides most
  // comparisons.
  uint64_t prefix = 0;
  explicit StringAttrStorage(KeyTy value) : value(value) {
    for (unsigned i = 0; i != 8; ++i)
      prefix =
          prefix << 8 | (i < value.first.size() ? uint8_t(value.first[i]) : 0);
  }
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) {
    return llvm::hash_value(k.first);
  }
  static StringAttrStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<StringAttrStorage>())
        StringAttrStorage({alloc.copyInto(k.first), k.second});
  }
};
class StringAttr
    : public detail::StorageUser<StringAttr, Attribute, StringAttrStorage> {
public:
  using Base::Base;
  using ValueType = StringRef;
  static const NodeInfo info;
  static StringAttr get(Context *ctx, const Twine &value);
  static StringAttr get(Context *ctx) { return get(ctx, ""); }
  static StringAttr get(const Twine &value, Type type);
  StringRef getValue() const { return getStorage()->value.first; }
  // The type of `"..." : type`, null if there is none.
  Type getType() const { return getStorage()->value.second; }
  StringRef strref() const { return getValue(); }
  bool isLess(StringAttr other) const {
    uint64_t prefix = getStorage()->prefix, rhs = other.getStorage()->prefix;
    return prefix != rhs ? prefix < rhs : getValue() < other.getValue();
  }
  std::string str() const { return getValue().str(); }
  const char *data() const { return getValue().data(); }
  size_t size() const { return getValue().size(); }
  bool empty() const { return getValue().empty(); }
  operator StringRef() const { return getValue(); }
  int compare(StringAttr rhs) const {
    return getValue().compare(rhs.getValue());
  }
};

class UnitAttr
    : public detail::StorageUser<UnitAttr, Attribute, SimpleAttrStorage<char>> {
public:
  using Base::Base;
  static const NodeInfo info;
  static UnitAttr get(Context *ctx) { return getUniqued(ctx, char(0)); }
};

class TypeAttr
    : public detail::StorageUser<TypeAttr, Attribute, SimpleAttrStorage<Type>> {
public:
  using Base::Base;
  using ValueType = Type;
  static const NodeInfo info;
  static TypeAttr get(Type type) { return getUniqued(type.getContext(), type); }
  Type getValue() const { return getStorage()->value; }
};

// A named attribute. Ordered by name.
class NamedAttribute {
  StringAttr name;
  Attribute value;

public:
  NamedAttribute(StringAttr name, Attribute value) : name(name), value(value) {}
  NamedAttribute(StringRef name, Attribute value);
  StringAttr getName() const { return name; }
  Attribute getValue() const { return value; }
  // Return the value if this is the attribute `key`.
  template <typename T> T getAs(AttrKey<T> key) const {
    return name.getValue() == key.name ? llvm::cast<T>(value) : T();
  }
  void setName(StringAttr n) { name = n; }
  void setValue(Attribute v) { value = v; }
  bool operator<(const NamedAttribute &rhs) const {
    return name.isLess(rhs.name);
  }
  bool operator<(StringRef rhs) const { return name.getValue() < rhs; }
  bool operator==(const NamedAttribute &rhs) const {
    return name == rhs.name && value == rhs.value;
  }
  bool operator!=(const NamedAttribute &rhs) const { return !(*this == rhs); }
  friend llvm::hash_code hash_value(const NamedAttribute &a) {
    return llvm::hash_combine(a.name, a.value);
  }
};

class ArrayAttr : public detail::StorageUser<ArrayAttr, Attribute,
                                             ArrayAttrStorage<Attribute>> {
public:
  using Base::Base;
  using ValueType = ArrayRef<Attribute>;
  using iterator = ArrayRef<Attribute>::iterator;
  static const NodeInfo info;
  static ArrayAttr get(Context *ctx, ArrayRef<Attribute> value) {
    return getUniqued(ctx, value);
  }
  ArrayRef<Attribute> getValue() const { return getStorage()->value; }
  Attribute operator[](unsigned idx) const { return getValue()[idx]; }
  iterator begin() const { return getValue().begin(); }
  iterator end() const { return getValue().end(); }
  size_t size() const { return getValue().size(); }
  bool empty() const { return getValue().empty(); }
  template <typename AttrTy> auto getAsRange() const {
    return llvm::map_range(getValue(),
                           [](Attribute a) { return llvm::cast<AttrTy>(a); });
  }
  template <typename AttrTy, typename UnderlyingTy = typename AttrTy::ValueType>
  auto getAsValueRange() const {
    return llvm::map_range(getValue(), [](Attribute a) -> UnderlyingTy {
      return llvm::cast<AttrTy>(a).getValue();
    });
  }
};

class DictionaryAttr
    : public detail::StorageUser<DictionaryAttr, Attribute,
                                 ArrayAttrStorage<NamedAttribute>> {
public:
  using Base::Base;
  using ValueType = ArrayRef<NamedAttribute>;
  using iterator = ArrayRef<NamedAttribute>::iterator;
  static const NodeInfo info;
  static DictionaryAttr get(Context *ctx, ArrayRef<NamedAttribute> value = {});
  static DictionaryAttr getWithSorted(Context *ctx,
                                      ArrayRef<NamedAttribute> value) {
    return getUniqued(ctx, value);
  }
  ArrayRef<NamedAttribute> getValue() const { return getStorage()->value; }
  Attribute get(StringRef name) const;
  Attribute get(StringAttr name) const;
  std::optional<NamedAttribute> getNamed(StringRef name) const;
  template <typename AttrClass, typename NameClass>
  AttrClass getAs(NameClass &&name) const {
    return llvm::dyn_cast_or_null<AttrClass>(
        get(std::forward<NameClass>(name)));
  }
  bool contains(StringRef name) const { return bool(get(name)); }
  bool contains(StringAttr name) const { return bool(get(name)); }
  iterator begin() const { return getValue().begin(); }
  iterator end() const { return getValue().end(); }
  size_t size() const { return getValue().size(); }
  bool empty() const { return getValue().empty(); }
};

// A reference to a symbol of the module, printed as `@name`.
class SymbolRefAttr
    : public detail::StorageUser<SymbolRefAttr, Attribute,
                                 SimpleAttrStorage<StringAttr>> {
public:
  using Base::Base;
  using ValueType = StringRef;
  static const NodeInfo info;
  static SymbolRefAttr get(StringAttr name) {
    return getUniqued(name.getContext(), name);
  }
  static SymbolRefAttr get(Context *ctx, StringRef name) {
    return get(StringAttr::get(ctx, name));
  }
  static SymbolRefAttr get(Operation symbol);
  StringAttr getAttr() const { return getStorage()->value; }
  StringRef getValue() const { return getAttr().getValue(); }
};

// The base of the dense scalar array attributes.
template <typename T>
class DenseArrayAttrImpl
    : public detail::StorageUser<DenseArrayAttrImpl<T>, Attribute,
                                 ArrayAttrStorage<T>> {
  using Super = detail::StorageUser<DenseArrayAttrImpl<T>, Attribute,
                                    ArrayAttrStorage<T>>;

public:
  using Super::Super;
  using ValueType = ArrayRef<T>;
  static const NodeInfo info;
  static DenseArrayAttrImpl get(Context *ctx, ArrayRef<T> value) {
    return Super::getUniqued(ctx, value);
  }
  ArrayRef<T> asArrayRef() const { return this->getStorage()->value; }
  operator ArrayRef<T>() const { return asArrayRef(); }
  T operator[](std::size_t i) const { return asArrayRef()[i]; }
  int64_t size() const { return asArrayRef().size(); }
  bool empty() const { return asArrayRef().empty(); }
};
template <> const NodeInfo DenseArrayAttrImpl<bool>::info;
template <> const NodeInfo DenseArrayAttrImpl<int8_t>::info;
template <> const NodeInfo DenseArrayAttrImpl<int32_t>::info;
template <> const NodeInfo DenseArrayAttrImpl<int64_t>::info;
using DenseBoolArrayAttr = DenseArrayAttrImpl<bool>;
using DenseI8ArrayAttr = DenseArrayAttrImpl<int8_t>;
using DenseI32ArrayAttr = DenseArrayAttrImpl<int32_t>;
using DenseI64ArrayAttr = DenseArrayAttrImpl<int64_t>;

// A unique identity attached to an attribute. Never equal to another
// DistinctAttr.
struct DistinctAttrStorage : AttributeStorage {
  Attribute referenced;
};
class DistinctAttr
    : public detail::StorageUser<DistinctAttr, Attribute, DistinctAttrStorage> {
public:
  using Base::Base;
  static const NodeInfo info;
  static DistinctAttr create(Attribute referenced);
  Attribute getReferencedAttr() const { return getStorage()->referenced; }
};

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

template <typename T> struct SimpleTypeStorage : TypeStorage {
  using KeyTy = T;
  T value;
  explicit SimpleTypeStorage(T value) : value(std::move(value)) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) {
    using llvm::hash_value;
    return hash_value(k);
  }
  static SimpleTypeStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    if constexpr (std::is_same_v<T, StringRef>)
      k = alloc.copyInto(k);
    return new (alloc.allocate<SimpleTypeStorage>())
        SimpleTypeStorage(std::move(k));
  }
};

class IntegerType
    : public detail::StorageUser<IntegerType, Type,
                                 SimpleTypeStorage<std::pair<unsigned, int>>> {
public:
  using Base::Base;
  enum SignednessSemantics { Signless, Signed, Unsigned };
  static const NodeInfo info;
  static IntegerType get(Context *ctx, unsigned width,
                         SignednessSemantics signedness = Signless) {
    return getUniqued(ctx, width, int(signedness));
  }
  // `index`, whose attributes are 64 bits wide.
  static IntegerType getIndex(Context *ctx) { return get(ctx, 0); }
  bool isIndex() const { return getWidth() == 0; }
  unsigned getWidth() const { return getStorage()->value.first; }
  SignednessSemantics getSignedness() const {
    return SignednessSemantics(getStorage()->value.second);
  }
  bool isSignless() const { return getSignedness() == Signless; }
  bool isSigned() const { return getSignedness() == Signed; }
  bool isUnsigned() const { return getSignedness() == Unsigned; }
};

// Connects the coroutine intrinsics.
class TokenType
    : public detail::StorageUser<TokenType, Type, SimpleTypeStorage<char>> {
public:
  using Base::Base;
  static const NodeInfo info;
  static TokenType get(Context *ctx) { return getUniqued(ctx, char(0)); }
};

//===----------------------------------------------------------------------===//
// Typed attributes
//===----------------------------------------------------------------------===//

struct IntegerAttrStorage : AttributeStorage {
  using KeyTy = std::pair<Type, APInt>;
  KeyTy value;
  explicit IntegerAttrStorage(KeyTy value) : value(std::move(value)) {}
  bool operator==(const KeyTy &k) const {
    return value.first == k.first &&
           value.second.getBitWidth() == k.second.getBitWidth() &&
           value.second == k.second;
  }
  static llvm::hash_code hashKey(const KeyTy &k) {
    return llvm::hash_combine(k.first, k.second);
  }
  static IntegerAttrStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<IntegerAttrStorage>())
        IntegerAttrStorage(std::move(k));
  }
};
class IntegerAttr
    : public detail::StorageUser<IntegerAttr, TypedAttr, IntegerAttrStorage> {
public:
  using Base::Base;
  using ValueType = APInt;
  static const NodeInfo info;
  static IntegerAttr get(Type type, const APInt &value) {
    return getUniqued(type.getContext(), type, value);
  }
  static IntegerAttr get(Type type, int64_t value);
  static IntegerAttr get(Context *ctx, const APSInt &value);
  Type getType() const { return getStorage()->value.first; }
  APInt getValue() const { return getStorage()->value.second; }
  // The value of a signless or index attribute, sign-extended.
  int64_t getInt() const { return getValue().getSExtValue(); }
  int64_t getSInt() const { return getValue().getSExtValue(); }
  uint64_t getUInt() const { return getValue().getZExtValue(); }
  APSInt getAPSInt() const;
};

// A `f64` constant.
class F64Attr : public detail::StorageUser<F64Attr, Attribute,
                                           SimpleAttrStorage<uint64_t>> {
public:
  using Base::Base;
  static const NodeInfo info;
  static F64Attr get(Context *ctx, double value) {
    return getUniqued(ctx, llvm::bit_cast<uint64_t>(value));
  }
  double getValue() const {
    return llvm::bit_cast<double>(getStorage()->value);
  }
};

//===----------------------------------------------------------------------===//
// Locations
//===----------------------------------------------------------------------===//

class LocationAttr : public Attribute {
public:
  using Attribute::Attribute;
  static bool classof(Attribute attr);
  // Visit this location and the ones nested in it, parents first.
  WalkResult walk(function_ref<WalkResult(LocationAttr)> walkFn);
  template <typename T> T findInstanceOf();
};

namespace detail {
// A Location in the IR. For an attribute, `begin` is 0 and `end` its offset.
struct RawLocation {
  uint32_t begin, end;
  bool operator==(RawLocation o) const {
    return begin == o.begin && end == o.end;
  }
};
} // namespace detail

// Where an operation or a block argument comes from: a range of the source that
// clang compiles, or an attribute. A value and not an attribute, because nearly
// every expression has its own range.
class Location {
public:
  Location(LocationAttr attr)
      : ctx(attr.getContext()), raw{0, Arena::getOffset(attr.getImpl())} {}
  // The raw encodings of the ends of a clang::SourceRange, which must be valid.
  Location(Context *ctx, unsigned begin, unsigned end)
      : ctx(ctx), raw{begin, end} {
    assert(begin && end && "invalid source range");
  }
  // Drops unknown and duplicate locations.
  static Location getFused(Context *ctx, ArrayRef<Location> locs);

  bool operator==(Location o) const { return raw == o.raw; }
  bool operator!=(Location o) const { return !(*this == o); }
  Context *getContext() const { return ctx; }
  // The attribute, null for a range.
  LocationAttr getAttr() const;
  // An attribute with the file locations that a range stands for. Only text
  // output and diagnostics need them.
  LocationAttr resolve() const;
  // The ends of a range or fused location, else the location.
  Location getBegin() const;
  Location getEnd() const;

  // For the IR library.
  Location(Context *ctx, detail::RawLocation raw) : ctx(ctx), raw(raw) {}
  detail::RawLocation getRaw() const { return raw; }

private:
  Context *ctx;
  detail::RawLocation raw;
};

template <typename T> T LocationAttr::findInstanceOf() {
  T result = {};
  walk([&](LocationAttr loc) {
    if (auto typed = llvm::dyn_cast<T>(loc)) {
      result = typed;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result;
}

class UnknownLoc : public detail::StorageUser<UnknownLoc, LocationAttr,
                                              SimpleAttrStorage<char>> {
public:
  using Base::Base;
  static const NodeInfo info;
  static UnknownLoc get(Context *ctx) { return getUniqued(ctx, char(0)); }
};

struct FileLineColLocStorage : AttributeStorage {
  using KeyTy = std::tuple<StringAttr, unsigned, unsigned>;
  KeyTy value;
  explicit FileLineColLocStorage(KeyTy value) : value(value) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) { return llvm::hash_value(k); }
  static FileLineColLocStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<FileLineColLocStorage>())
        FileLineColLocStorage(k);
  }
};
class FileLineColLoc : public detail::StorageUser<FileLineColLoc, LocationAttr,
                                                  FileLineColLocStorage> {
public:
  using Base::Base;
  static const NodeInfo info;
  static FileLineColLoc get(StringAttr filename, unsigned line,
                            unsigned column) {
    return getUniqued(filename.getContext(), filename, line, column);
  }
  static FileLineColLoc get(Context *ctx, StringRef filename, unsigned line,
                            unsigned column) {
    return get(StringAttr::get(ctx, filename), line, column);
  }
  StringAttr getFilename() const { return std::get<0>(getStorage()->value); }
  unsigned getLine() const { return std::get<1>(getStorage()->value); }
  unsigned getColumn() const { return std::get<2>(getStorage()->value); }
};

// Storage of NameLoc and CallSiteLoc.
struct AttrPairStorage : AttributeStorage {
  using KeyTy = std::pair<Attribute, Attribute>;
  KeyTy value;
  explicit AttrPairStorage(KeyTy value) : value(value) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) { return llvm::hash_value(k); }
  static AttrPairStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<AttrPairStorage>()) AttrPairStorage(k);
  }
};
class NameLoc
    : public detail::StorageUser<NameLoc, LocationAttr, AttrPairStorage> {
public:
  using Base::Base;
  static const NodeInfo info;
  static NameLoc get(StringAttr name, LocationAttr child) {
    return getUniqued(name.getContext(), name, child);
  }
  static NameLoc get(StringAttr name) {
    return get(name, UnknownLoc::get(name.getContext()));
  }
  StringAttr getName() const {
    return llvm::cast<StringAttr>(getStorage()->value.first);
  }
  LocationAttr getChildLoc() const {
    return llvm::cast<LocationAttr>(getStorage()->value.second);
  }
};
class CallSiteLoc
    : public detail::StorageUser<CallSiteLoc, LocationAttr, AttrPairStorage> {
public:
  using Base::Base;
  static const NodeInfo info;
  static CallSiteLoc get(LocationAttr callee, LocationAttr caller) {
    return getUniqued(callee.getContext(), callee, caller);
  }
  LocationAttr getCallee() const {
    return llvm::cast<LocationAttr>(getStorage()->value.first);
  }
  LocationAttr getCaller() const {
    return llvm::cast<LocationAttr>(getStorage()->value.second);
  }
};

struct FusedLocStorage : AttributeStorage {
  using KeyTy = std::pair<ArrayRef<LocationAttr>, Attribute>;
  KeyTy value;
  explicit FusedLocStorage(KeyTy value) : value(value) {}
  bool operator==(const KeyTy &k) const { return value == k; }
  static llvm::hash_code hashKey(const KeyTy &k) {
    return llvm::hash_combine(k.first, k.second);
  }
  static FusedLocStorage *construct(StorageAllocator &alloc, KeyTy &&k) {
    return new (alloc.allocate<FusedLocStorage>())
        FusedLocStorage({alloc.copyInto(k.first), k.second});
  }
};
class FusedLoc
    : public detail::StorageUser<FusedLoc, LocationAttr, FusedLocStorage> {
public:
  using Base::Base;
  static const NodeInfo info;
  // Drops unknown and duplicate locations. A single location without metadata
  // is returned as is.
  static LocationAttr get(Context *ctx, ArrayRef<LocationAttr> locs,
                          Attribute metadata = {});
  // Uniques exactly the given parameters.
  static FusedLoc getRaw(Context *ctx, ArrayRef<LocationAttr> locs,
                         Attribute metadata) {
    return getUniqued(ctx, locs, metadata);
  }
  ArrayRef<LocationAttr> getLocations() const {
    return getStorage()->value.first;
  }
  Attribute getMetadata() const { return getStorage()->value.second; }
};

//===----------------------------------------------------------------------===//
// NamedAttrList
//===----------------------------------------------------------------------===//

// A mutable list of named attributes that uniques a dictionary on demand.
class NamedAttrList {
public:
  using iterator = SmallVectorImpl<NamedAttribute>::iterator;
  using const_iterator = SmallVectorImpl<NamedAttribute>::const_iterator;

  NamedAttrList() = default;
  NamedAttrList(std::nullopt_t) {}
  NamedAttrList(ArrayRef<NamedAttribute> attributes) { assign(attributes); }
  NamedAttrList(DictionaryAttr attributes) {
    if (attributes)
      append(attributes.getValue());
  }
  template <typename It> NamedAttrList(It begin, It end) { append(begin, end); }

  bool operator!=(const NamedAttrList &o) const { return attrs != o.attrs; }
  bool operator==(const NamedAttrList &o) const { return attrs == o.attrs; }

  void append(StringRef name, Attribute attr);
  void append(StringAttr name, Attribute attr) {
    attrs.emplace_back(name, attr);
  }
  void append(NamedAttribute attr) { attrs.push_back(attr); }
  template <typename R> void append(R &&range) {
    append(std::begin(range), std::end(range));
  }
  template <typename It> void append(It begin, It end) {
    attrs.append(begin, end);
  }
  void assign(ArrayRef<NamedAttribute> range) {
    attrs.assign(range.begin(), range.end());
  }
  void push_back(NamedAttribute attr) { attrs.push_back(attr); }
  void clear() { attrs.clear(); }
  void reserve(size_t n) { attrs.reserve(n); }
  bool empty() const { return attrs.empty(); }
  size_t size() const { return attrs.size(); }

  DictionaryAttr getDictionary(Context *ctx) const {
    return DictionaryAttr::get(ctx, attrs);
  }
  ArrayRef<NamedAttribute> getAttrs() const { return attrs; }

  template <typename T> T get(AttrKey<T> key) const {
    return llvm::cast_or_null<T>(lookup(key.name));
  }
  Attribute get(StringAttr name) const { return lookup(name.getValue()); }
  // Return the previous value.
  Attribute set(StringAttr name, Attribute value);
  template <typename T>
  Attribute set(AttrKey<T> key, llvm::type_identity_t<T> value) {
    return set(value.getContext()->getLiteral(key.name), value);
  }
  template <typename T> void erase(AttrKey<T> key) { eraseName(key.name); }
  void erase(StringAttr name) { eraseName(name.getValue()); }

  iterator begin() { return attrs.begin(); }
  iterator end() { return attrs.end(); }
  const_iterator begin() const { return attrs.begin(); }
  const_iterator end() const { return attrs.end(); }
  operator ArrayRef<NamedAttribute>() const { return attrs; }

private:
  Attribute lookup(StringRef name) const;
  void eraseName(StringRef name);

  SmallVector<NamedAttribute, 4> attrs;
};

} // namespace cir

namespace llvm {
template <> struct DenseMapInfo<cir::NamedAttribute> {
  static unsigned getHashValue(const cir::NamedAttribute &a) {
    return hash_value(a);
  }
  static bool isEqual(const cir::NamedAttribute &a,
                      const cir::NamedAttribute &b) {
    return a == b;
  }
};
} // namespace llvm

#endif // CLANG_CIR_IR_ATTRS_H
