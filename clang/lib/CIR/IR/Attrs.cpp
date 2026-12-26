//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Context.h"

using namespace cir;
using detail::StorageBase;

using AttrFn = detail::AttrFn;
using TypeFn = detail::TypeFn;
using MapAttrFn = detail::MapAttrFn;
using MapTypeFn = detail::MapTypeFn;

// The printer has the syntax of these, so they have no mnemonic.
static constexpr NodeInfo leaf(BuiltinKind kind) {
  return {"", unsigned(kind), 0, nullptr, nullptr, nullptr, nullptr};
}
template <typename T> static T wrap(const StorageBase *s) {
  return T(static_cast<const typename T::ImplType *>(s));
}

const NodeInfo UnitAttr::info = leaf(BuiltinKind::Unit);
const NodeInfo SymbolRefAttr::info = leaf(BuiltinKind::SymbolRef);
template <>
const NodeInfo DenseArrayAttrImpl<bool>::info = leaf(BuiltinKind::DenseBool);
template <>
const NodeInfo DenseArrayAttrImpl<int8_t>::info = leaf(BuiltinKind::DenseI8);
template <>
const NodeInfo DenseArrayAttrImpl<int32_t>::info = leaf(BuiltinKind::DenseI32);
template <>
const NodeInfo DenseArrayAttrImpl<int64_t>::info = leaf(BuiltinKind::DenseI64);
const NodeInfo F64Attr::info = leaf(BuiltinKind::F64);
const NodeInfo DistinctAttr::info = leaf(BuiltinKind::Distinct);
const NodeInfo UnknownLoc::info = leaf(BuiltinKind::UnknownLoc);
const NodeInfo FileLineColLoc::info = leaf(BuiltinKind::FileLineColLoc);
const NodeInfo IntegerType::info = leaf(BuiltinKind::IntegerType);
const NodeInfo TokenType::info = leaf(BuiltinKind::TokenType);

const NodeInfo StringAttr::info = {
    "",
    unsigned(BuiltinKind::String),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn, TypeFn typeFn) {
      if (Type type = wrap<StringAttr>(s).getType())
        typeFn(type);
    },
    [](const StorageBase *s, MapAttrFn,
       MapTypeFn typeFn) -> const StorageBase * {
      auto a = wrap<StringAttr>(s);
      return a.getType()
                 ? StringAttr::get(a.getValue(), typeFn(a.getType())).getImpl()
                 : s;
    },
    nullptr};

const NodeInfo IntegerAttr::info = {
    "",
    unsigned(BuiltinKind::Integer),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn, TypeFn typeFn) {
      typeFn(wrap<IntegerAttr>(s).getType());
    },
    [](const StorageBase *s, MapAttrFn,
       MapTypeFn typeFn) -> const StorageBase * {
      auto a = wrap<IntegerAttr>(s);
      return IntegerAttr::get(typeFn(a.getType()), a.getValue()).getImpl();
    },
    [](const StorageBase *s) {
      return static_cast<const IntegerAttrStorage *>(s)->value.first;
    }};

const NodeInfo TypeAttr::info = {
    "",
    unsigned(BuiltinKind::TypeAttr),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn, TypeFn typeFn) {
      typeFn(wrap<TypeAttr>(s).getValue());
    },
    [](const StorageBase *s, MapAttrFn,
       MapTypeFn typeFn) -> const StorageBase * {
      return TypeAttr::get(typeFn(wrap<TypeAttr>(s).getValue())).getImpl();
    },
    nullptr};

const NodeInfo ArrayAttr::info = {
    "",
    unsigned(BuiltinKind::Array),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn attrFn, TypeFn typeFn) {
      detail::walkParam(wrap<ArrayAttr>(s).getValue(), attrFn, typeFn);
    },
    [](const StorageBase *s, MapAttrFn attrFn,
       MapTypeFn) -> const StorageBase * {
      SmallVector<Attribute> elts;
      for (Attribute a : wrap<ArrayAttr>(s).getValue())
        elts.push_back(a ? attrFn(a) : a);
      return ArrayAttr::get(getContextOf(s), elts).getImpl();
    },
    nullptr};

const NodeInfo DictionaryAttr::info = {
    "",
    unsigned(BuiltinKind::Dictionary),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn attrFn, TypeFn) {
      for (NamedAttribute a : wrap<DictionaryAttr>(s).getValue())
        attrFn(a.getValue());
    },
    [](const StorageBase *s, MapAttrFn attrFn,
       MapTypeFn) -> const StorageBase * {
      SmallVector<NamedAttribute> elts;
      for (NamedAttribute a : wrap<DictionaryAttr>(s).getValue())
        elts.emplace_back(a.getName(), attrFn(a.getValue()));
      return DictionaryAttr::getWithSorted(getContextOf(s), elts).getImpl();
    },
    nullptr};

// Substitution does not look into locations.
const NodeInfo NameLoc::info = {
    "",
    unsigned(BuiltinKind::NameLoc),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn attrFn, TypeFn) {
      attrFn(wrap<NameLoc>(s).getChildLoc());
    },
    nullptr,
    nullptr};
const NodeInfo CallSiteLoc::info = {
    "",
    unsigned(BuiltinKind::CallSiteLoc),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn attrFn, TypeFn) {
      attrFn(wrap<CallSiteLoc>(s).getCallee());
      attrFn(wrap<CallSiteLoc>(s).getCaller());
    },
    nullptr,
    nullptr};
const NodeInfo FusedLoc::info = {
    "",
    unsigned(BuiltinKind::FusedLoc),
    0,
    nullptr,
    [](const StorageBase *s, AttrFn attrFn, TypeFn) {
      auto loc = wrap<FusedLoc>(s);
      if (loc.getMetadata())
        attrFn(loc.getMetadata());
      for (LocationAttr l : loc.getLocations())
        attrFn(l);
    },
    nullptr,
    nullptr};

StringAttr StringAttr::get(Context *ctx, const Twine &value) {
  SmallString<64> buf;
  return getUniqued(ctx, value.toStringRef(buf), Type());
}
StringAttr StringAttr::get(const Twine &value, Type type) {
  SmallString<64> buf;
  return getUniqued(type.getContext(), value.toStringRef(buf), type);
}

NamedAttribute::NamedAttribute(StringRef name, Attribute value)
    : name(StringAttr::get(value.getContext(), name)), value(value) {}

DictionaryAttr DictionaryAttr::get(Context *ctx,
                                   ArrayRef<NamedAttribute> value) {
  if (value.empty()) {
    if (!ctx->emptyDictionary)
      ctx->emptyDictionary = getWithSorted(ctx, value);
    return llvm::cast<DictionaryAttr>(ctx->emptyDictionary);
  }
  if (llvm::is_sorted(value))
    return getWithSorted(ctx, value);
  SmallVector<NamedAttribute> sorted(value);
  llvm::sort(sorted);
  return getWithSorted(ctx, sorted);
}

Attribute DictionaryAttr::get(StringRef name) const {
  auto it = llvm::lower_bound(getValue(), name);
  return it != getValue().end() && it->getName().getValue() == name
             ? it->getValue()
             : Attribute();
}
Attribute DictionaryAttr::get(StringAttr name) const {
  return get(name.getValue());
}

DistinctAttr DistinctAttr::create(Attribute referenced) {
  Context *ctx = referenced.getContext();
  StorageAllocator alloc = detail::getStorageAllocator(ctx);
  auto *s = new (alloc.allocate<Storage>()) Storage;
  s->referenced = referenced;
  s->info = &info;
  s->hasSymbolRef = referenced.getImpl()->hasSymbolRef;
  return DistinctAttr(s);
}

IntegerAttr IntegerAttr::get(Type type, int64_t value) {
  auto intTy = llvm::cast<IntegerType>(type);
  return get(type, APInt(intTy.isIndex() ? 64 : intTy.getWidth(), value,
                         !intTy.isUnsigned(),
                         /*implicitTrunc=*/true));
}
IntegerAttr IntegerAttr::get(Context *ctx, const APSInt &value) {
  return get(IntegerType::get(ctx, value.getBitWidth(),
                              value.isUnsigned() ? IntegerType::Unsigned
                                                 : IntegerType::Signed),
             value);
}
APSInt IntegerAttr::getAPSInt() const {
  return APSInt(getValue(), llvm::cast<IntegerType>(getType()).isUnsigned());
}

bool LocationAttr::classof(Attribute attr) {
  return llvm::isa<UnknownLoc, FileLineColLoc, NameLoc, CallSiteLoc, FusedLoc>(
      attr);
}

LocationAttr Location::getAttr() const {
  if (raw.begin)
    return {};
  return LocationAttr(reinterpret_cast<const AttributeStorage *>(
      Arena::getStart(&ctx->arena.getTables()) + raw.end));
}
LocationAttr Location::resolve() const {
  if (LocationAttr attr = getAttr())
    return attr;
  LocationAttr begin = ctx->sourceLocResolver(raw.begin);
  if (raw.begin == raw.end)
    return begin;
  return FusedLoc::get(ctx, {begin, ctx->sourceLocResolver(raw.end)});
}
Location Location::getFused(Context *ctx, ArrayRef<Location> locs) {
  llvm::SmallSetVector<unsigned, 4> points;
  bool hasAttr = false;
  for (Location loc : locs) {
    if (LocationAttr attr = loc.getAttr()) {
      hasAttr |= !llvm::isa<UnknownLoc>(attr);
    } else {
      points.insert(loc.raw.begin);
      points.insert(loc.raw.end);
    }
  }
  if (!hasAttr && (points.size() == 1 || points.size() == 2))
    return Location(ctx, points.front(), points.back());
  SmallVector<LocationAttr> attrs;
  for (Location loc : locs)
    attrs.push_back(loc.resolve());
  return FusedLoc::get(ctx, attrs);
}
Location Location::getBegin() const {
  if (raw.begin)
    return Location(ctx, raw.begin, raw.begin);
  auto fused = llvm::dyn_cast<FusedLoc>(getAttr());
  return fused ? Location(fused.getLocations().front()) : *this;
}
Location Location::getEnd() const {
  if (raw.begin)
    return Location(ctx, raw.end, raw.end);
  auto fused = llvm::dyn_cast<FusedLoc>(getAttr());
  return fused ? Location(fused.getLocations().back()) : *this;
}

WalkResult LocationAttr::walk(function_ref<WalkResult(LocationAttr)> walkFn) {
  AttrTypeWalker walker;
  walker.addWalk([&](Attribute a) {
    if (auto loc = llvm::dyn_cast<LocationAttr>(a))
      return walkFn(loc);
    return WalkResult::advance();
  });
  return walker.walk<WalkOrder::PreOrder>(*this);
}

LocationAttr FusedLoc::get(Context *ctx, ArrayRef<LocationAttr> locs,
                           Attribute metadata) {
  llvm::SmallSetVector<LocationAttr, 4> unique;
  for (LocationAttr loc : locs) {
    // Flatten fused locations with the same metadata.
    if (auto fused = llvm::dyn_cast<FusedLoc>(loc);
        fused && fused.getMetadata() == metadata)
      unique.insert_range(fused.getLocations());
    else if (!llvm::isa<UnknownLoc>(loc))
      unique.insert(loc);
  }
  if (unique.empty())
    unique.insert(UnknownLoc::get(ctx));
  if (unique.size() == 1 && !metadata)
    return unique.front();
  return getRaw(ctx, unique.getArrayRef(), metadata);
}

void NamedAttrList::append(StringRef name, Attribute attr) {
  attrs.emplace_back(name, attr);
}
Attribute NamedAttrList::lookup(StringRef name) const {
  for (NamedAttribute a : attrs)
    if (a.getName().getValue() == name)
      return a.getValue();
  return {};
}
Attribute NamedAttrList::set(StringAttr name, Attribute value) {
  assert(value && "attributes may never be null");
  for (NamedAttribute &a : attrs)
    if (a.getName() == name) {
      Attribute old = a.getValue();
      a.setValue(value);
      return old;
    }
  attrs.emplace_back(name, value);
  return {};
}
void NamedAttrList::eraseName(StringRef name) {
  llvm::erase_if(attrs, [&](NamedAttribute a) { return a.getName() == name; });
}
