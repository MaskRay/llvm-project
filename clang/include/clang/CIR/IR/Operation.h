//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Values, operations, blocks and regions.
//
// An operation is one allocation: the header, then results, fields,
// successors and regions. Its class is described by a
// static OpInfo; `isa` on an operation compares OpInfo pointers and trait or
// interface queries test a bit.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_OPERATION_H
#define CLANG_CIR_IR_OPERATION_H

#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/ilist.h"
#include "llvm/ADT/ilist_node.h"

namespace cir {
class Block;
class BlockArgument;
class IRMapping;
class AsmState;
class OpAsmParser;
class OpAsmPrinter;
class OpFoldResult;
class OpOperand;
class OpPrintingFlags;
class OpResult;
class Operation;
class Region;
struct OperationState;
struct OpInfo;

//===----------------------------------------------------------------------===//
// Traits
//===----------------------------------------------------------------------===//

// Traits known to the generic code. The order is the bit number.
enum class OpTrait : unsigned {
  IsTerminator,
  IsIsolatedFromAbove,
  SymbolTable,
  ConstantLike,
  ReturnLike,
  NoTerminator,
  SingleBlock,
  NoRegionArguments,
  AutomaticAllocationScope,
  HasRecursiveMemoryEffects,
  RecursivelySpeculatable,
  AlwaysSpeculatable,
  AttrSizedOperandSegments,
  SameOperandsAndResultType,
  SameTypeOperands,
  SameOperandsElementType,
  Commutative,
  IsIdempotent,
  IsInvolution,
};

//===----------------------------------------------------------------------===//
// OpInfo
//===----------------------------------------------------------------------===//

// The enumerators of an enum, for the printer and parser.
struct EnumInfo {
  std::string (*stringify)(uint64_t);
  std::optional<uint64_t> (*symbolize)(StringRef);
  // The spellings, in declaration order.
  ArrayRef<StringLiteral> cases;
  bool isBitEnum;
  // The enum as an attribute, for the generic form.
  Attribute (*toAttr)(uint64_t, Context *);
  std::optional<uint64_t> (*fromAttr)(Attribute);
};

// A field of an op. Every field is one 8-byte slot after the results.
struct FieldInfo {
  enum Kind : uint8_t {
    Bool,
    Int,
    Enum,
    F64,      // The bits of a double.
    Node,     // A uniqued attribute or type.
    Segments, // int32_t per operand group. Always the last field.
  };
  // The value of an absent optional Int, Enum or F64, which no op needs as an
  // integer. An absent Node is 0.
  static constexpr uint64_t Absent = (uint64_t(1) << 63) | 1;

  StringLiteral name;
  Kind kind;
  bool optional;
  // The value of a new op.
  uint64_t init;
  // Checks the constraint of a Node, null if any is accepted.
  bool (*check)(uint64_t);
  // What the constraint is, for diagnostics.
  StringLiteral summary;
  // Int: the type of the attribute form, 0 for `index`. Signedness is an
  // IntegerType::SignednessSemantics.
  uint8_t width = 0;
  uint8_t signedness = 0;
  // Enum only.
  const EnumInfo *enumInfo = nullptr;
  // Node: set if the declared class is one CIR class, whose text can drop the
  // `#cir.mnemonic` prefix.
  StringLiteral mnemonic = "";
  // Node: the declared class, null if it is an interface or any attribute.
  const NodeInfo *node = nullptr;

  // Whether an optional group anchored on the field prints.
  bool isPresent(uint64_t value) const {
    if (kind == Node)
      return value;
    return value != (optional ? Absent : init);
  }
};

// An operand, result, region or successor of an op.
struct ValueInfo {
  enum Kind : uint8_t { Single, Optional, Variadic };
  StringLiteral name;
  Kind kind;
  // Checks the type constraint, null if any type is accepted.
  bool (*check)(Type);
  StringLiteral summary;
  // As FieldInfo::mnemonic, for `!cir.mnemonic`.
  StringLiteral mnemonic = "";
  // Regions only: checks the constraint, null if any region is accepted.
  bool (*checkRegion)(Region &) = nullptr;
};

// The groups of one kind, with the number of those that are not variable.
struct ValueGroups : ArrayRef<ValueInfo> {
  unsigned numSingle = 0;
  constexpr ValueGroups() = default;
  template <size_t N>
  constexpr ValueGroups(const ValueInfo (&groups)[N])
      : ArrayRef<ValueInfo>(groups) {
    for (const ValueInfo &group : groups)
      numSingle += group.kind == ValueInfo::Single;
  }
  // Whether the groups can have `n` elements in total.
  bool accepts(size_t n) const {
    return isVariable() ? n >= numSingle : n == numSingle;
  }
  bool isVariable() const { return numSingle != size(); }
};

// Per-class data of an operation class.
struct OpInfo {
  // The full name, e.g. "cir.load".
  StringLiteral name;
  // The OpKind.
  unsigned kind;
  uint64_t traits;
  uint64_t interfaces;
  unsigned numSlots;
  ArrayRef<FieldInfo> fields;
  ValueGroups operands;
  ValueGroups results;
  ValueGroups regions;
  ValueGroups successors;
  // Null if the op has its own `print` and `parse`.
  const struct FormatInfo *format;

  // The constraints between operands, results and fields. The verifiers of
  // interfaces and of the op. The same after nested operations are verified.
  LogicalResult (*verifyInvariants)(Operation *);
  LogicalResult (*verify)(Operation *);
  LogicalResult (*verifyRegions)(Operation *);
  ParseResult (*parse)(OpAsmParser &, OperationState &);
  void (*print)(Operation *, OpAsmPrinter &);
  LogicalResult (*fold)(Operation *, ArrayRef<Attribute>,
                        SmallVectorImpl<OpFoldResult> &);
  void (*getAsmResultNames)(Operation *, function_ref<void(Value, StringRef)>);
  // Appends the result types that follow from the rest of the state.
  LogicalResult (*inferResultTypes)(OperationState &);
  // One of these must be the parent, or an ancestor if `anyAncestor`. Any
  // parent is accepted if empty.
  ArrayRef<const OpInfo *> parents = {};
  bool anyAncestor = false;
  // The terminator that may be omitted in the text.
  const OpInfo *implicitTerminator = nullptr;

  std::optional<unsigned> findField(StringRef fieldName) const {
    for (auto [i, f] : llvm::enumerate(fields))
      if (f.name == fieldName)
        return i;
    return std::nullopt;
  }
  bool hasTrait(OpTrait t) const { return traits >> unsigned(t) & 1; }
  bool canFold() const {
    return fold || hasTrait(OpTrait::Commutative) ||
           hasTrait(OpTrait::IsIdempotent) || hasTrait(OpTrait::IsInvolution);
  }
  bool hasInterface(unsigned bit) const { return interfaces >> bit & 1; }
  bool hasOperandSegments() const {
    return !fields.empty() && fields.back().kind == FieldInfo::Segments;
  }
  int32_t *getOperandSegments(uint64_t *slots) const {
    return reinterpret_cast<int32_t *>(slots + fields.size() - 1);
  }
  void initSlots(uint64_t *slots) const {
    std::fill_n(slots, numSlots, 0);
    for (auto [i, f] : llvm::enumerate(fields))
      if (f.kind != FieldInfo::Segments)
        slots[i] = f.init;
  }
};

// The attribute form of a field, which the generic syntax, `prop-dict` and
// diagnostics use. Null if the field is absent. `slots` are those of an op or
// of an OperationState.
Attribute getFieldAsAttr(const OpInfo &info, unsigned field,
                         const uint64_t *slots, Context *ctx);
// The inverse. Fails without a diagnostic if `attr` has the wrong kind.
LogicalResult setFieldFromAttr(const OpInfo &info, unsigned field,
                               uint64_t *slots, Attribute attr);

// The info of every op, indexed by OpKind.
ArrayRef<const OpInfo *> getAllOpInfos();
const OpInfo *lookupOpInfo(StringRef name);

//===----------------------------------------------------------------------===//
// Value
//===----------------------------------------------------------------------===//

namespace detail {
struct ValueImpl {
  OpOperand *firstUse = nullptr;
  Type type;
  // The defining Operation, or the Block of an argument if the bit is set.
  llvm::PointerIntPair<void *, 1, bool> owner;
  unsigned index = 0;
  // For the user of a ValueMap.
  unsigned number = 0;
};
struct BlockArgumentImpl : ValueImpl {
  Location loc;
  explicit BlockArgumentImpl(Location loc) : loc(loc) {}
};
// The type of a use as seen by a walk over uses.
class UseIterator
    : public llvm::iterator_facade_base<UseIterator, std::forward_iterator_tag,
                                        OpOperand> {
  OpOperand *use;

public:
  UseIterator(OpOperand *use = nullptr) : use(use) {}
  OpOperand &operator*() const { return *use; }
  inline UseIterator &operator++();
  using UseIterator::iterator_facade_base::operator++;
  bool operator==(const UseIterator &o) const { return use == o.use; }
  OpOperand *getOperand() const { return use; }
  inline Operation *getUser() const;
};
struct GetUser {
  inline Operation *operator()(OpOperand &use) const;
};
} // namespace detail

template <typename UseIteratorT = detail::UseIterator>
using ValueUserIterator = llvm::mapped_iterator<UseIteratorT, detail::GetUser>;

class Value {
public:
  constexpr Value(detail::ValueImpl *impl = nullptr) : impl(impl) {}
  explicit operator bool() const { return impl; }
  bool operator==(const Value &o) const { return impl == o.impl; }
  bool operator!=(const Value &o) const { return impl != o.impl; }

  Type getType() const {
    assert(impl && "null value");
    return impl->type;
  }
  void setType(Type t) {
    ++t.getContext()->numChanges;
    impl->type = t;
  }
  Context *getContext() const { return getType().getContext(); }
  Operation *getDefiningOp() const {
    assert(impl && "null value");
    return !impl->owner.getInt()
               ? static_cast<Operation *>(impl->owner.getPointer())
               : nullptr;
  }
  template <typename OpTy> OpTy getDefiningOp() const {
    return llvm::dyn_cast_or_null<OpTy>(getDefiningOp());
  }
  Location getLoc() const;
  void setLoc(Location loc);
  Region *getParentRegion();
  Block *getParentBlock();

  using use_iterator = detail::UseIterator;
  using use_range = iterator_range<use_iterator>;
  using user_iterator = ValueUserIterator<>;
  using user_range = iterator_range<user_iterator>;
  use_iterator use_begin() const { return use_iterator(impl->firstUse); }
  use_iterator use_end() const { return use_iterator(); }
  use_range getUses() const { return {use_begin(), use_end()}; }
  user_iterator user_begin() const {
    return user_iterator(use_begin(), detail::GetUser());
  }
  user_iterator user_end() const {
    return user_iterator(use_end(), detail::GetUser());
  }
  user_range getUsers() const { return {user_begin(), user_end()}; }
  bool use_empty() const { return !impl->firstUse; }
  inline bool hasOneUse() const;
  bool hasNUses(unsigned n) const { return llvm::hasNItems(getUses(), n); }
  bool hasNUsesOrMore(unsigned n) const {
    return llvm::hasNItemsOrMore(getUses(), n);
  }

  void dropAllUses();
  void replaceAllUsesWith(Value newValue);
  void replaceAllUsesExcept(Value newValue, Operation *exceptedUser);
  void replaceAllUsesExcept(Value newValue,
                            const SmallPtrSetImpl<Operation *> &exceptions);
  void replaceUsesWithIf(Value newValue,
                         function_ref<bool(OpOperand &)> shouldReplace);
  bool isUsedOutsideOfBlock(Block *block) const;

  void print(raw_ostream &os) const;
  void printAsOperand(raw_ostream &os, AsmState &state) const;
  void dump() const;

  detail::ValueImpl *getImpl() const { return impl; }
  const void *getAsOpaquePointer() const { return impl; }
  static Value getFromOpaquePointer(const void *p) {
    return const_cast<detail::ValueImpl *>(
        static_cast<const detail::ValueImpl *>(p));
  }
  friend llvm::hash_code hash_value(Value v) {
    return llvm::hash_value(v.impl);
  }

protected:
  detail::ValueImpl *impl;
};
raw_ostream &operator<<(raw_ostream &os, Value value);

// A use of a value by an operation.
class OpOperand {
public:
  OpOperand(Operation *owner, Value value) : owner(owner) { insert(value); }
  OpOperand(OpOperand &&o) : owner(o.owner) { takeFrom(o); }
  OpOperand &operator=(OpOperand &&o) {
    removeFromList();
    takeFrom(o);
    return *this;
  }
  OpOperand(const OpOperand &) = delete;
  ~OpOperand() { removeFromList(); }

  Value get() const { return value; }
  void set(Value v) {
    noteChange();
    removeFromList();
    insert(v);
  }
  void assign(Value v) { set(v); }
  void drop() {
    noteChange();
    removeFromList();
    value = nullptr;
    back = nullptr;
    next = nullptr;
  }
  bool is(Value v) const { return value == v; }
  Operation *getOwner() const { return owner; }
  inline unsigned getOperandNumber();
  OpOperand *getNextOperandUsingThisValue() const { return next; }

private:
  inline void noteChange();
  void insert(Value v) {
    value = v;
    if (!v) {
      next = nullptr;
      back = nullptr;
      return;
    }
    back = &v.getImpl()->firstUse;
    next = *back;
    if (next)
      next->back = &next;
    *back = this;
  }
  void removeFromList() {
    if (!back)
      return;
    *back = next;
    if (next)
      next->back = back;
  }
  // Take the place of `o` in its use list.
  void takeFrom(OpOperand &o) {
    value = o.value;
    next = o.next;
    back = o.back;
    if (back)
      *back = this;
    if (next)
      next->back = &next;
    o.value = nullptr;
    o.next = nullptr;
    o.back = nullptr;
  }
  OpOperand *next = nullptr;
  OpOperand **back = nullptr;
  Value value;
  Operation *owner;
};

namespace detail {
inline UseIterator &UseIterator::operator++() {
  use = use->getNextOperandUsingThisValue();
  return *this;
}
inline Operation *UseIterator::getUser() const { return use->getOwner(); }
inline Operation *GetUser::operator()(OpOperand &use) const {
  return use.getOwner();
}
} // namespace detail

inline bool Value::hasOneUse() const {
  return impl->firstUse && !impl->firstUse->getNextOperandUsingThisValue();
}

class OpResult : public Value {
public:
  using Value::Value;
  static bool classof(Value v) { return !v.getImpl()->owner.getInt(); }
  Operation *getOwner() const { return getDefiningOp(); }
  unsigned getResultNumber() const { return impl->index; }
};

class BlockArgument : public Value {
public:
  using Value::Value;
  static bool classof(Value v) { return v.getImpl()->owner.getInt(); }
  Block *getOwner() const {
    return static_cast<Block *>(impl->owner.getPointer());
  }
  unsigned getArgNumber() const { return impl->index; }
  Location getLoc() const {
    return static_cast<detail::BlockArgumentImpl *>(impl)->loc;
  }
  void setLoc(Location loc) {
    static_cast<detail::BlockArgumentImpl *>(impl)->loc = loc;
  }
};

// A value whose type is statically known to be Ty.
template <typename Ty> struct TypedValue : Value {
  using Value::Value;
  using ValueType = Ty;
  static bool classof(Value v) { return llvm::isa<Ty>(v.getType()); }
  Ty getType() const { return llvm::cast<Ty>(Value::getType()); }
  void setType(Ty t) { Value::setType(t); }
};

//===----------------------------------------------------------------------===//
// Ranges
//===----------------------------------------------------------------------===//

namespace detail {
// A random access range defined by `DerivedT::get(index)`.
template <typename DerivedT, typename T> class IndexedRange {
public:
  class iterator
      : public llvm::iterator_facade_base<iterator,
                                          std::random_access_iterator_tag, T,
                                          std::ptrdiff_t, T *, T> {
    // By value: ranges are cheap and often temporaries.
    std::optional<DerivedT> range;
    std::ptrdiff_t index = 0;

  public:
    iterator() = default;
    iterator(const DerivedT &range, std::ptrdiff_t index)
        : range(range), index(index) {}
    iterator &operator=(const iterator &o) {
      range.reset();
      if (o.range)
        range.emplace(*o.range);
      index = o.index;
      return *this;
    }
    iterator(const iterator &) = default;
    T operator*() const { return range->get(index); }
    iterator &operator+=(std::ptrdiff_t n) {
      index += n;
      return *this;
    }
    iterator &operator-=(std::ptrdiff_t n) {
      index -= n;
      return *this;
    }
    std::ptrdiff_t operator-(const iterator &o) const {
      return index - o.index;
    }
    bool operator==(const iterator &o) const { return index == o.index; }
    bool operator<(const iterator &o) const { return index < o.index; }
    std::ptrdiff_t getIndex() const { return index; }
    const std::optional<DerivedT> &getRange() const { return range; }
  };
  using const_iterator = iterator;
  using value_type = T;
  using reference = T;

  size_t size() const { return count; }
  bool empty() const { return count == 0; }
  iterator begin() const { return iterator(derived(), 0); }
  iterator end() const { return iterator(derived(), count); }
  auto rbegin() const { return std::make_reverse_iterator(end()); }
  auto rend() const { return std::make_reverse_iterator(begin()); }
  T operator[](size_t i) const {
    assert(i < count && "invalid index for value range");
    return derived().get(i);
  }
  T front() const { return (*this)[0]; }
  T back() const { return (*this)[count - 1]; }
  DerivedT slice(size_t n, size_t m) const {
    assert(n + m <= count && "invalid size specifiers");
    DerivedT result = derived().offset(n);
    result.count = m;
    return result;
  }
  DerivedT drop_front(size_t n = 1) const { return slice(n, count - n); }
  DerivedT drop_back(size_t n = 1) const { return slice(0, count - n); }
  DerivedT take_front(size_t n = 1) const {
    return n < count ? slice(0, n) : derived();
  }
  DerivedT take_back(size_t n = 1) const {
    return n < count ? drop_front(count - n) : derived();
  }
  template <typename OtherT> bool equals(const OtherT &o) const {
    return size() == static_cast<size_t>(std::distance(o.begin(), o.end())) &&
           std::equal(begin(), end(), o.begin());
  }
  template <typename U, unsigned N,
            typename = std::enable_if_t<std::is_convertible_v<T, U>>>
  operator SmallVector<U, N>() const {
    return SmallVector<U, N>(begin(), end());
  }

protected:
  explicit IndexedRange(size_t count) : count(count) {}
  const DerivedT &derived() const {
    return static_cast<const DerivedT &>(*this);
  }
  size_t count;
};
template <typename D, typename T, typename OtherT>
bool operator==(const IndexedRange<D, T> &lhs, const OtherT &rhs) {
  return lhs.equals(rhs);
}
template <typename D, typename T, typename OtherT>
bool operator!=(const IndexedRange<D, T> &lhs, const OtherT &rhs) {
  return !lhs.equals(rhs);
}
} // namespace detail

class OperandRange;
class ResultRange;
class MutableOperandRange;

// The types of a sequence of values, or an array of types.
class TypeRange : public detail::IndexedRange<TypeRange, Type> {
  friend class detail::IndexedRange<TypeRange, Type>;
  enum Kind { Types, Values, Operands, Impls } kind = Types;
  const void *base = nullptr;

  Type get(size_t i) const {
    switch (kind) {
    case Types:
      return static_cast<const Type *>(base)[i];
    case Values:
      return static_cast<const Value *>(base)[i].getType();
    case Operands:
      return static_cast<const OpOperand *>(base)[i].get().getType();
    case Impls:
      return static_cast<const detail::ValueImpl *>(base)[i].type;
    }
    llvm_unreachable("bad kind");
  }
  TypeRange offset(size_t n) const {
    TypeRange r = *this;
    static constexpr size_t strides[] = {sizeof(Type), sizeof(Value),
                                         sizeof(OpOperand),
                                         sizeof(detail::ValueImpl)};
    r.base = static_cast<const char *>(base) + n * strides[kind];
    return r;
  }

public:
  TypeRange() : IndexedRange(0) {}
  TypeRange(const Type *base, size_t n) : IndexedRange(n), base(base) {}
  TypeRange(ArrayRef<Type> types) : TypeRange(types.data(), types.size()) {}
  TypeRange(const SmallVectorImpl<Type> &types)
      : TypeRange(types.data(), types.size()) {}
  template <size_t N> TypeRange(const Type (&types)[N]) : TypeRange(types, N) {}
  TypeRange(std::initializer_list<Type> types LLVM_LIFETIME_BOUND)
      : TypeRange(types.begin(), types.size()) {}
  TypeRange(const Type &type LLVM_LIFETIME_BOUND) : TypeRange(&type, 1) {}
  explicit TypeRange(ArrayRef<Value> values)
      : IndexedRange(values.size()), kind(Values), base(values.data()) {}
  explicit TypeRange(class ValueRange values);
  TypeRange(OpOperand *base, size_t n)
      : IndexedRange(n), kind(Operands), base(base) {}
  TypeRange(const detail::ValueImpl *base, size_t n)
      : IndexedRange(n), kind(Impls), base(base) {}
};
using OperandTypeRange = TypeRange;
using ResultTypeRange = TypeRange;
template <typename> using ValueTypeRange = TypeRange;
raw_ostream &operator<<(raw_ostream &os, const TypeRange &types);

// The operands of an operation.
class OperandRange : public detail::IndexedRange<OperandRange, Value> {
  friend class detail::IndexedRange<OperandRange, Value>;
  OpOperand *base;
  Value get(size_t i) const { return base[i].get(); }
  OperandRange offset(size_t n) const { return {base + n, count - n}; }

public:
  using type_range = TypeRange;
  OperandRange(OpOperand *base, size_t n) : IndexedRange(n), base(base) {}
  OperandRange(iterator b, iterator e)
      : OperandRange(b.getRange()->base + b.getIndex(), e - b) {}
  OpOperand *getBase() const { return base; }
  TypeRange getTypes() const { return TypeRange(base, count); }
  TypeRange getType() const { return getTypes(); }
  // The index of the first operand. The range must not be empty.
  inline unsigned getBeginOperandIndex() const;
  // Split into groups with the given sizes.
  class OperandRangeRange split(DenseI32ArrayAttr segmentSizes) const;
};

// A sequence of operand groups.
class OperandRangeRange
    : public detail::IndexedRange<OperandRangeRange, OperandRange> {
  friend class detail::IndexedRange<OperandRangeRange, OperandRange>;
  OpOperand *base;
  ArrayRef<int32_t> sizes;
  size_t first = 0;
  OperandRange get(size_t i) const {
    unsigned start = 0;
    for (int32_t s : sizes.take_front(first + i))
      start += s;
    return {base + start, size_t(sizes[first + i])};
  }
  OperandRangeRange offset(size_t n) const {
    OperandRangeRange r = *this;
    r.first += n;
    return r;
  }

public:
  OperandRangeRange(OperandRange operands, ArrayRef<int32_t> sizes)
      : IndexedRange(sizes.size()), base(operands.getBase()), sizes(sizes) {}
  OperandRange join() const {
    size_t n = 0;
    for (int32_t s : sizes)
      n += s;
    return {base, n};
  }
  class TypeRangeRange getTypes() const;
};
class TypeRangeRange : public detail::IndexedRange<TypeRangeRange, TypeRange> {
  friend class detail::IndexedRange<TypeRangeRange, TypeRange>;
  OperandRangeRange ranges;
  TypeRange get(size_t i) const { return ranges[i].getTypes(); }
  TypeRangeRange offset(size_t n) const { return ranges.drop_front(n); }

public:
  TypeRangeRange(OperandRangeRange r) : IndexedRange(r.size()), ranges(r) {}
};
inline TypeRangeRange OperandRangeRange::getTypes() const { return *this; }
inline OperandRangeRange
OperandRange::split(DenseI32ArrayAttr segmentSizes) const {
  return OperandRangeRange(*this, segmentSizes.asArrayRef());
}

// The results of an operation.
class ResultRange : public detail::IndexedRange<ResultRange, OpResult> {
  friend class detail::IndexedRange<ResultRange, OpResult>;
  detail::ValueImpl *base;
  OpResult get(size_t i) const { return OpResult(base + i); }
  ResultRange offset(size_t n) const { return {base + n, count - n}; }

public:
  ResultRange(detail::ValueImpl *base, size_t n)
      : IndexedRange(n), base(base) {}
  ResultRange(OpResult result) : ResultRange(result.getImpl(), 1) {}
  detail::ValueImpl *getBase() const { return base; }
  TypeRange getTypes() const { return TypeRange(base, count); }
  TypeRange getType() const { return getTypes(); }
  bool use_empty() const {
    return llvm::all_of(*this, [](OpResult r) { return r.use_empty(); });
  }
  void replaceAllUsesWith(class ValueRange values);
  void replaceAllUsesWith(Operation *op);
};

// A sequence of values of any provenance.
class ValueRange : public detail::IndexedRange<ValueRange, Value> {
  friend class detail::IndexedRange<ValueRange, Value>;
  friend class TypeRange;
  enum Kind { Values, Operands, Impls } kind = Values;
  const void *base = nullptr;

  Value get(size_t i) const {
    switch (kind) {
    case Values:
      return static_cast<const Value *>(base)[i];
    case Operands:
      return static_cast<const OpOperand *>(base)[i].get();
    case Impls:
      return const_cast<detail::ValueImpl *>(
          static_cast<const detail::ValueImpl *>(base) + i);
    }
    llvm_unreachable("bad kind");
  }
  ValueRange offset(size_t n) const {
    ValueRange r = *this;
    static constexpr size_t strides[] = {sizeof(Value), sizeof(OpOperand),
                                         sizeof(detail::ValueImpl)};
    r.base = static_cast<const char *>(base) + n * strides[kind];
    return r;
  }

public:
  ValueRange() : IndexedRange(0) {}
  ValueRange(const Value *base, size_t n) : IndexedRange(n), base(base) {}
  ValueRange(ArrayRef<Value> values)
      : ValueRange(values.data(), values.size()) {}
  ValueRange(const SmallVectorImpl<Value> &values)
      : ValueRange(values.data(), values.size()) {}
  template <size_t N>
  ValueRange(const Value (&values LLVM_LIFETIME_BOUND)[N])
      : ValueRange(values, N) {}
  ValueRange(ArrayRef<BlockArgument> values)
      : ValueRange(static_cast<const Value *>(values.data()), values.size()) {}
  ValueRange(MutableArrayRef<BlockArgument> values)
      : ValueRange(ArrayRef<BlockArgument>(values)) {}
  ValueRange(std::initializer_list<Value> values LLVM_LIFETIME_BOUND)
      : ValueRange(values.begin(), values.size()) {}
  ValueRange(const Value &value LLVM_LIFETIME_BOUND) : ValueRange(&value, 1) {}
  ValueRange(OperandRange r)
      : IndexedRange(r.size()), kind(Operands), base(r.getBase()) {}
  ValueRange(ResultRange r)
      : IndexedRange(r.size()), kind(Impls), base(r.getBase()) {}
  ValueRange(iterator b, iterator e)
      : ValueRange(b.getRange() ? b.getRange()->offset(b.getIndex())
                                : ValueRange()) {
    count = e - b;
  }
  TypeRange getTypes() const { return TypeRange(*this); }
  TypeRange getType() const { return getTypes(); }
};
inline TypeRange::TypeRange(ValueRange values)
    : IndexedRange(values.size()), kind(Kind(unsigned(values.kind) + 1)),
      base(values.base) {
  static_assert(Values == unsigned(ValueRange::Values) + 1 &&
                Operands == unsigned(ValueRange::Operands) + 1 &&
                Impls == unsigned(ValueRange::Impls) + 1);
}

//===----------------------------------------------------------------------===//
// Block
//===----------------------------------------------------------------------===//

// A use of a block as a successor of a terminator.
class BlockOperand {
public:
  BlockOperand(Operation *owner, Block *block) : owner(owner) { insert(block); }
  ~BlockOperand() { remove(); }
  BlockOperand(const BlockOperand &) = delete;
  Block *get() const { return block; }
  void set(Block *b) {
    noteChange();
    remove();
    insert(b);
  }
  void drop() {
    noteChange();
    remove();
    block = nullptr;
    back = nullptr;
  }
  Operation *getOwner() const { return owner; }
  BlockOperand *getNextOperandUsingThisValue() const { return next; }
  inline unsigned getOperandNumber();

private:
  inline void noteChange();
  inline void insert(Block *b);
  void remove() {
    if (!back)
      return;
    *back = next;
    if (next)
      next->back = back;
  }
  BlockOperand *next = nullptr;
  BlockOperand **back = nullptr;
  Block *block = nullptr;
  Operation *owner;
};

class PredecessorIterator
    : public llvm::iterator_facade_base<PredecessorIterator,
                                        std::forward_iterator_tag, Block *,
                                        std::ptrdiff_t, Block **, Block *> {
  BlockOperand *use;

public:
  PredecessorIterator(BlockOperand *use = nullptr) : use(use) {}
  inline Block *operator*() const;
  PredecessorIterator &operator++() {
    use = use->getNextOperandUsingThisValue();
    return *this;
  }
  using PredecessorIterator::iterator_facade_base::operator++;
  bool operator==(const PredecessorIterator &o) const { return use == o.use; }
  unsigned getSuccessorIndex() const { return use->getOperandNumber(); }
};

class SuccessorRange : public detail::IndexedRange<SuccessorRange, Block *> {
  friend class detail::IndexedRange<SuccessorRange, Block *>;
  const BlockOperand *base = nullptr;
  Block *get(size_t i) const { return base[i].get(); }
  SuccessorRange offset(size_t n) const {
    SuccessorRange r = *this;
    r.base += n;
    return r;
  }

public:
  SuccessorRange() : IndexedRange(0) {}
  explicit SuccessorRange(Block *block);
  explicit SuccessorRange(Operation *term);
  SuccessorRange(const BlockOperand *base, size_t n)
      : IndexedRange(n), base(base) {}
};

// Successor blocks to build an operation with.
class BlockRange : public ArrayRef<Block *> {
public:
  using ArrayRef<Block *>::ArrayRef;
  BlockRange(ArrayRef<Block *> blocks) : ArrayRef(blocks) {}
};

namespace detail {
template <typename OpT> struct CastToOp {
  OpT operator()(Operation &op) const;
};
template <typename OpT> struct IsOp {
  bool operator()(Operation &op) const;
};
template <typename OpT, typename It>
using OpFilterIterator =
    llvm::mapped_iterator<llvm::filter_iterator<It, IsOp<OpT>>, CastToOp<OpT>,
                          OpT>;
} // namespace detail

class Operation;

} // namespace cir

namespace llvm {
template <> struct ilist_traits<cir::Operation> {
  using Operation = cir::Operation;
  using op_iterator = simple_ilist<Operation>::iterator;
  static void deleteNode(Operation *op);
  void addNodeToList(Operation *op);
  void removeNodeFromList(Operation *op);
  void transferNodesFromList(ilist_traits<Operation> &other, op_iterator first,
                             op_iterator last);

private:
  cir::Block *getContainingBlock();
};
template <>
struct ilist_traits<cir::Block> : public ilist_alloc_traits<cir::Block> {
  using Block = cir::Block;
  using block_iterator = simple_ilist<Block>::iterator;
  void addNodeToList(Block *block);
  void removeNodeFromList(Block *block);
  void transferNodesFromList(ilist_traits<Block> &other, block_iterator first,
                             block_iterator last);

private:
  cir::Region *getParentRegion();
};
} // namespace llvm

namespace cir {

class Block : public llvm::ilist_node_with_parent<Block, Region> {
public:
  Block() = default;
  ~Block();
  Block(const Block &) = delete;

  void clear() {
    dropAllReferences();
    while (!operations.empty())
      operations.pop_back();
  }

  Region *getParent() const { return parent; }
  Operation *getParentOp();
  bool isEntryBlock();
  void insertBefore(Block *block);
  void insertAfter(Block *block);
  void moveBefore(Block *block);
  void moveBefore(Region *region, llvm::simple_ilist<Block>::iterator iterator);
  void erase();

  // Unique among the blocks of the region, which assigns it.
  unsigned getNumber() const { return number; }

  using BlockArgListType = MutableArrayRef<BlockArgument>;
  using args_iterator = BlockArgListType::iterator;
  BlockArgListType getArguments() { return arguments; }
  TypeRange getArgumentTypes() {
    return TypeRange(ArrayRef<Value>(arguments.data(), arguments.size()));
  }
  args_iterator args_begin() { return getArguments().begin(); }
  args_iterator args_end() { return getArguments().end(); }
  bool args_empty() { return arguments.empty(); }
  BlockArgument addArgument(Type type, Location loc);
  iterator_range<args_iterator> addArguments(TypeRange types,
                                             ArrayRef<Location> locs);
  BlockArgument insertArgument(unsigned index, Type type, Location loc);
  void eraseArgument(unsigned index);
  void eraseArguments(unsigned start, unsigned num);
  void eraseArguments(const BitVector &eraseIndices);
  void eraseArguments(function_ref<bool(BlockArgument)> shouldEraseFn);
  unsigned getNumArguments() { return arguments.size(); }
  BlockArgument getArgument(unsigned i) { return arguments[i]; }

  using OpListType = llvm::iplist<Operation>;
  using iterator = OpListType::iterator;
  using reverse_iterator = OpListType::reverse_iterator;
  OpListType &getOperations() { return operations; }
  iterator begin() { return operations.begin(); }
  iterator end() { return operations.end(); }
  reverse_iterator rbegin() { return operations.rbegin(); }
  reverse_iterator rend() { return operations.rend(); }
  bool empty() { return operations.empty(); }
  void push_back(Operation *op) { operations.push_back(op); }
  void push_front(Operation *op) { operations.push_front(op); }
  Operation &back() { return operations.back(); }
  Operation &front() { return operations.front(); }
  // The ancestor of `op` that is directly in this block, or null.
  Operation *findAncestorOpInBlock(Operation &op);
  void dropAllReferences();
  void dropAllDefinedValueUses();

  bool isOpOrderValid() const { return parentValidOpOrder; }
  void invalidateOpOrder() { parentValidOpOrder = false; }
  void recomputeOpOrder();

  template <typename OpT>
  using op_iterator = detail::OpFilterIterator<OpT, iterator>;
  template <typename OpT> iterator_range<op_iterator<OpT>> getOps() {
    auto r = llvm::make_filter_range(llvm::make_range(begin(), end()),
                                     detail::IsOp<OpT>());
    return {op_iterator<OpT>(r.begin(), detail::CastToOp<OpT>()),
            op_iterator<OpT>(r.end(), detail::CastToOp<OpT>())};
  }
  template <typename OpT> op_iterator<OpT> op_begin() {
    return getOps<OpT>().begin();
  }
  template <typename OpT> op_iterator<OpT> op_end() {
    return getOps<OpT>().end();
  }
  iterator_range<iterator> without_terminator() {
    if (begin() == end())
      return {begin(), end()};
    return {begin(), mightHaveTerminator() ? std::prev(end()) : end()};
  }

  Operation *getTerminator();
  bool mightHaveTerminator();

  using pred_iterator = PredecessorIterator;
  pred_iterator pred_begin() { return pred_iterator(firstPred); }
  pred_iterator pred_end() { return pred_iterator(); }
  iterator_range<pred_iterator> getPredecessors() {
    return {pred_begin(), pred_end()};
  }
  bool hasNoPredecessors() { return !firstPred; }
  bool hasNoSuccessors() { return succ_empty(); }
  bool use_empty() { return !firstPred; }
  // The predecessor if there is exactly one CFG edge to this block.
  Block *getSinglePredecessor();
  // The predecessor if all CFG edges to this block come from it.
  Block *getUniquePredecessor();
  void replaceAllUsesWith(Block *newBlock);

  unsigned getNumSuccessors();
  Block *getSuccessor(unsigned i);
  using succ_iterator = SuccessorRange::iterator;
  succ_iterator succ_begin() { return getSuccessors().begin(); }
  succ_iterator succ_end() { return getSuccessors().end(); }
  bool succ_empty() { return getSuccessors().empty(); }
  SuccessorRange getSuccessors() { return SuccessorRange(this); }

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback);

  Block *splitBlock(iterator splitBefore);
  Block *splitBlock(Operation *splitBefore);

  static OpListType Block::*getSublistAccess(Operation *) {
    return &Block::operations;
  }

  void print(raw_ostream &os);
  void dump();
  void printAsOperand(raw_ostream &os, bool printType = true);

private:
  friend class BlockOperand;
  friend struct llvm::ilist_traits<Block>;
  friend struct llvm::ilist_traits<Operation>;
  void renumberArguments(unsigned from);
  Region *parent = nullptr;
  bool parentValidOpOrder = true;
  unsigned number = 0;
  BlockOperand *firstPred = nullptr;
  OpListType operations;
  std::vector<BlockArgument> arguments;
};
raw_ostream &operator<<(raw_ostream &os, Block &block);

inline void BlockOperand::insert(Block *b) {
  block = b;
  if (!b) {
    next = nullptr;
    back = nullptr;
    return;
  }
  back = &b->firstPred;
  next = *back;
  if (next)
    next->back = &next;
  *back = this;
}

//===----------------------------------------------------------------------===//
// Region
//===----------------------------------------------------------------------===//

class Region {
public:
  Region() = default;
  explicit Region(Operation *container) : container(container) {}
  ~Region() {
    dropAllReferences();
    blocks.clear();
  }

  Context *getContext();
  Location getLoc();

  using BlockListType = llvm::iplist<Block>;
  using iterator = BlockListType::iterator;
  using reverse_iterator = BlockListType::reverse_iterator;
  BlockListType &getBlocks() { return blocks; }
  Block &emplaceBlock() {
    push_back(new Block);
    return back();
  }
  iterator begin() { return blocks.begin(); }
  iterator end() { return blocks.end(); }
  reverse_iterator rbegin() { return blocks.rbegin(); }
  reverse_iterator rend() { return blocks.rend(); }
  bool empty() { return blocks.empty(); }
  void push_back(Block *block) { blocks.push_back(block); }
  void push_front(Block *block) { blocks.push_front(block); }
  Block &back() { return blocks.back(); }
  Block &front() { return blocks.front(); }
  bool hasOneBlock() { return !empty() && std::next(begin()) == end(); }
  // The block numbers are less than this.
  unsigned getMaxBlockNumber() const { return nextBlockNumber; }
  static BlockListType Region::*getSublistAccess(Block *) {
    return &Region::blocks;
  }

  using BlockArgListType = MutableArrayRef<BlockArgument>;
  using args_iterator = BlockArgListType::iterator;
  BlockArgListType getArguments() {
    return empty() ? BlockArgListType() : front().getArguments();
  }
  TypeRange getArgumentTypes() {
    return empty() ? TypeRange() : front().getArgumentTypes();
  }
  args_iterator args_begin() { return getArguments().begin(); }
  args_iterator args_end() { return getArguments().end(); }
  bool args_empty() { return getArguments().empty(); }
  BlockArgument addArgument(Type type, Location loc) {
    return front().addArgument(type, loc);
  }
  auto addArguments(TypeRange types, ArrayRef<Location> locs) {
    return front().addArguments(types, locs);
  }
  BlockArgument insertArgument(unsigned index, Type type, Location loc) {
    return front().insertArgument(index, type, loc);
  }
  void eraseArgument(unsigned index) { front().eraseArgument(index); }
  unsigned getNumArguments() { return getArguments().size(); }
  BlockArgument getArgument(unsigned i) { return getArguments()[i]; }

  // The operations directly in the blocks of this region.
  class OpIterator
      : public llvm::iterator_facade_base<OpIterator, std::forward_iterator_tag,
                                          Operation> {
    Region::BlockListType::iterator block, blockEnd;
    Block::iterator op;
    void skipOverBlocksWithNoOps() {
      while (block != blockEnd && op == block->end())
        if (++block != blockEnd)
          op = block->begin();
    }

  public:
    OpIterator(BlockListType::iterator block, BlockListType::iterator blockEnd)
        : block(block), blockEnd(blockEnd) {
      if (block != blockEnd) {
        op = block->begin();
        skipOverBlocksWithNoOps();
      }
    }
    Operation &operator*() const { return *op; }
    OpIterator &operator++() {
      ++op;
      skipOverBlocksWithNoOps();
      return *this;
    }
    using OpIterator::iterator_facade_base::operator++;
    bool operator==(const OpIterator &o) const {
      return block == o.block && (block == blockEnd || op == o.op);
    }
  };
  iterator_range<OpIterator> getOps() {
    return {OpIterator(begin(), end()), OpIterator(end(), end())};
  }
  template <typename OpT>
  using op_iterator = detail::OpFilterIterator<OpT, OpIterator>;
  template <typename OpT> iterator_range<op_iterator<OpT>> getOps() {
    auto r = llvm::make_filter_range(getOps(), detail::IsOp<OpT>());
    return {op_iterator<OpT>(r.begin(), detail::CastToOp<OpT>()),
            op_iterator<OpT>(r.end(), detail::CastToOp<OpT>())};
  }
  template <typename OpT> op_iterator<OpT> op_begin() {
    return getOps<OpT>().begin();
  }

  Region *getParentRegion();
  Operation *getParentOp() { return container; }
  template <typename ParentT> ParentT getParentOfType();
  unsigned getRegionNumber();
  bool isProperAncestor(Region *other);
  bool isAncestor(Region *other) {
    return this == other || isProperAncestor(other);
  }
  Block *findAncestorBlockInRegion(Block &block);
  Operation *findAncestorOpInRegion(Operation &op);

  void cloneInto(Region *dest, IRMapping &mapper);
  void cloneInto(Region *dest, iterator destPos, IRMapping &mapper);
  void takeBody(Region &other) {
    dropAllReferences();
    blocks.clear();
    blocks.splice(blocks.end(), other.getBlocks());
  }
  void dropAllReferences();

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback);

private:
  friend struct llvm::ilist_traits<Block>;
  unsigned nextBlockNumber = 0;
  BlockListType blocks;
  Operation *container = nullptr;
};

// The regions of an operation, or regions to build one with.
class RegionRange : public detail::IndexedRange<RegionRange, Region *> {
  friend class detail::IndexedRange<RegionRange, Region *>;
  enum Kind { Regions, Uniques, Ptrs } kind = Regions;
  const void *base = nullptr;
  Region *get(size_t i) const {
    switch (kind) {
    case Regions:
      return const_cast<Region *>(static_cast<const Region *>(base) + i);
    case Uniques:
      return static_cast<const std::unique_ptr<Region> *>(base)[i].get();
    case Ptrs:
      return static_cast<Region *const *>(base)[i];
    }
    llvm_unreachable("bad kind");
  }
  RegionRange offset(size_t n) const {
    RegionRange r = *this;
    static constexpr size_t strides[] = {
        sizeof(Region), sizeof(std::unique_ptr<Region>), sizeof(Region *)};
    r.base = static_cast<const char *>(base) + n * strides[kind];
    return r;
  }

public:
  RegionRange() : IndexedRange(0) {}
  RegionRange(MutableArrayRef<Region> r)
      : IndexedRange(r.size()), base(r.data()) {}
  RegionRange(ArrayRef<std::unique_ptr<Region>> r)
      : IndexedRange(r.size()), kind(Uniques), base(r.data()) {}
  RegionRange(ArrayRef<Region *> r)
      : IndexedRange(r.size()), kind(Ptrs), base(r.data()) {}
};

//===----------------------------------------------------------------------===//
// OperationState
//===----------------------------------------------------------------------===//

// What an operation is built from.
struct OperationState {
  Location location;
  const OpInfo &info;
  SmallVector<Value, 4> operands;
  SmallVector<Type, 4> types;
  // Named attributes that are not fields of the op.
  NamedAttrList attributes;
  SmallVector<Block *, 1> successors;
  SmallVector<std::unique_ptr<Region>, 1> regions;
  SmallVector<uint64_t, 8> slots;

  OperationState(Location location, const OpInfo &info)
      : location(location), info(info), slots(info.numSlots) {
    info.initSlots(slots.data());
  }
  OperationState(OperationState &&) = default;

  Context *getContext() const { return location.getContext(); }
  void setField(unsigned i, uint64_t value) { slots[i] = value; }
  void setNodeField(unsigned i, Attribute value) {
    slots[i] = reinterpret_cast<uintptr_t>(value.getAsOpaquePointer());
  }
  void addOperands(ValueRange newOperands) {
    operands.append(newOperands.begin(), newOperands.end());
  }
  void addTypes(ArrayRef<Type> newTypes) {
    types.append(newTypes.begin(), newTypes.end());
  }
  void addTypes(TypeRange newTypes) {
    types.append(newTypes.begin(), newTypes.end());
  }
  void addTypes(Type t) { types.push_back(t); }
  template <typename RangeT>
  std::enable_if_t<!std::is_convertible_v<RangeT, ArrayRef<Type>> &&
                   !std::is_convertible_v<RangeT, TypeRange>>
  addTypes(RangeT &&newTypes) {
    types.append(newTypes.begin(), newTypes.end());
  }
  void addAttribute(StringRef attrName, Attribute attr) {
    assert(!info.findField(attrName) && "use setField");
    attributes.append(StringAttr::get(getContext(), attrName), attr);
  }
  void addAttribute(StringAttr attrName, Attribute attr) {
    assert(!info.findField(attrName.getValue()) && "use setField");
    attributes.append(attrName, attr);
  }
  void addAttributes(ArrayRef<NamedAttribute> newAttributes) {
    attributes.append(newAttributes.begin(), newAttributes.end());
  }
  void addSuccessors(Block *successor) { successors.push_back(successor); }
  void addSuccessors(ArrayRef<Block *> newSuccessors) {
    successors.append(newSuccessors.begin(), newSuccessors.end());
  }
  Region *addRegion() {
    regions.push_back(std::make_unique<Region>());
    return regions.back().get();
  }
  void addRegion(std::unique_ptr<Region> &&region) {
    regions.push_back(std::move(region));
  }
  void addRegions(MutableArrayRef<std::unique_ptr<Region>> newRegions) {
    for (std::unique_ptr<Region> &r : newRegions)
      regions.push_back(std::move(r));
  }
};

//===----------------------------------------------------------------------===//
// Operation
//===----------------------------------------------------------------------===//

namespace detail {
// Walks everything nested in `op` and, unless `skipSelf`, `op`.
WalkResult walkOps(Operation *op, function_ref<WalkResult(Operation *)> fn,
                   WalkOrder order);
WalkResult walkOps(Region &region, function_ref<WalkResult(Operation *)> fn,
                   WalkOrder order);
WalkResult walkOps(Block &block, function_ref<WalkResult(Operation *)> fn,
                   WalkOrder order);
WalkResult walkBlocks(Operation *op, function_ref<WalkResult(Block *)> fn,
                      WalkOrder order);
WalkResult walkRegions(Operation *op, function_ref<WalkResult(Region *)> fn,
                       WalkOrder order);

template <typename RetT, typename Fn, typename Arg>
WalkResult invokeWalk(Fn &fn, Arg arg) {
  if constexpr (std::is_same_v<RetT, void>) {
    fn(arg);
    return WalkResult::advance();
  } else {
    return fn(arg);
  }
}
template <WalkOrder Order, typename RootT, typename FnT>
auto walk(RootT &&root, FnT &&callback) {
  using ArgT = std::decay_t<
      typename llvm::function_traits<std::decay_t<FnT>>::template arg_t<0>>;
  using RetT = std::invoke_result_t<FnT, ArgT>;
  auto run = [&]() -> WalkResult {
    if constexpr (std::is_same_v<ArgT, Block *>)
      return walkBlocks(
          root, [&](Block *b) { return invokeWalk<RetT>(callback, b); }, Order);
    else if constexpr (std::is_same_v<ArgT, Region *>)
      return walkRegions(
          root, [&](Region *r) { return invokeWalk<RetT>(callback, r); },
          Order);
    else if constexpr (std::is_same_v<ArgT, Operation *>)
      return walkOps(
          root, [&](Operation *op) { return invokeWalk<RetT>(callback, op); },
          Order);
    else
      return walkOps(
          root,
          [&](Operation *op) -> WalkResult {
            if (auto derived = llvm::dyn_cast<ArgT>(op))
              return invokeWalk<RetT>(callback, derived);
            return WalkResult::advance();
          },
          Order);
  };
  if constexpr (std::is_same_v<RetT, void>)
    (void)run();
  else
    return run();
}
} // namespace detail

class alignas(8) Operation final
    : public llvm::ilist_node_with_parent<Operation, Block> {
public:
  static Operation *create(Location location, const OpInfo &info,
                           TypeRange resultTypes, ValueRange operands,
                           DictionaryAttr attributes, const uint64_t *slots,
                           BlockRange successors, unsigned numRegions,
                           unsigned reservedOperands = 0);
  // Moves the regions out of the state.
  static Operation *create(OperationState &state);

  StringRef getName() const { return info->name; }
  const OpInfo &getInfo() const { return *info; }
  unsigned getKind() const { return info->kind; }

  void erase();
  void remove();
  void destroy();

  class CloneOptions {
    bool regions = false, operands = false;

  public:
    static CloneOptions all() {
      return CloneOptions().cloneRegions().cloneOperands();
    }
    CloneOptions &cloneRegions(bool enable = true) {
      regions = enable;
      return *this;
    }
    CloneOptions &cloneOperands(bool enable = true) {
      operands = enable;
      return *this;
    }
    bool shouldCloneRegions() const { return regions; }
    bool shouldCloneOperands() const { return operands; }
  };
  Operation *clone(IRMapping &mapper,
                   CloneOptions options = CloneOptions::all());
  Operation *clone(CloneOptions options = CloneOptions::all());
  Operation *cloneWithoutRegions(IRMapping &mapper);
  Operation *cloneWithoutRegions();

  Block *getBlock() { return block; }
  Block *getParent() const { return block; }
  Context *getContext() { return location.getContext(); }
  Location getLoc() { return location; }
  void setLoc(Location loc) { location = loc; }
  Region *getParentRegion() { return block ? block->getParent() : nullptr; }
  Operation *getParentOp() { return block ? block->getParentOp() : nullptr; }
  template <typename... OpTys> auto getParentOfType() {
    using ResultT =
        std::conditional_t<sizeof...(OpTys) == 1,
                           std::tuple_element_t<0, std::tuple<OpTys...>>,
                           Operation *>;
    Operation *op = this;
    while ((op = op->getParentOp()))
      if (llvm::isa<OpTys...>(op))
        return llvm::cast<ResultT>(op);
    return ResultT();
  }
  bool isProperAncestor(Operation *other);
  bool isAncestor(Operation *other) {
    return this == other || isProperAncestor(other);
  }

  void replaceUsesOfWith(Value from, Value to);
  template <typename ValuesT> void replaceAllUsesWith(ValuesT &&values) {
    getResults().replaceAllUsesWith(std::forward<ValuesT>(values));
  }
  void dropAllReferences();
  void dropAllDefinedValueUses() {
    dropAllUses();
    for (Region &region : getRegions())
      for (Block &b : region)
        b.dropAllDefinedValueUses();
  }
  void dropAllUses() {
    for (OpResult r : getResults())
      r.dropAllUses();
  }

  void moveBefore(Operation *existingOp);
  void moveBefore(Block *block, Block::iterator iterator);
  void moveAfter(Operation *existingOp);
  void moveAfter(Block *block, Block::iterator iterator);
  bool isBeforeInBlock(Operation *other);

  void print(raw_ostream &os, const OpPrintingFlags &flags);
  void print(raw_ostream &os);
  void print(raw_ostream &os, AsmState &state);
  void dump();

  unsigned getNumOperands() const { return numOperands; }
  Value getOperand(unsigned idx) { return getOpOperand(idx).get(); }
  void setOperand(unsigned idx, Value value) { getOpOperand(idx).set(value); }
  void setOperands(ValueRange operands);
  void setOperands(unsigned start, unsigned length, ValueRange operands);
  void insertOperands(unsigned index, ValueRange operands) {
    setOperands(index, 0, operands);
  }
  void eraseOperand(unsigned idx) { eraseOperands(idx); }
  void eraseOperands(unsigned idx, unsigned length = 1) {
    setOperands(idx, length, {});
  }
  using operand_range = OperandRange;
  using operand_iterator = OperandRange::iterator;
  operand_iterator operand_begin() { return getOperands().begin(); }
  operand_iterator operand_end() { return getOperands().end(); }
  OperandRange getOperands() { return {operands, numOperands}; }
  MutableArrayRef<OpOperand> getOpOperands() { return {operands, numOperands}; }
  OpOperand &getOpOperand(unsigned idx) {
    assert(idx < numOperands && "invalid operand index");
    return operands[idx];
  }
  TypeRange getOperandTypes() { return getOperands().getTypes(); }

  unsigned getNumResults() const { return numResults; }
  OpResult getResult(unsigned idx) {
    assert(idx < numResults && "invalid result index");
    return OpResult(getResultImpls() + idx);
  }
  OpResult getOpResult(unsigned idx) { return getResult(idx); }
  using result_range = ResultRange;
  using result_iterator = ResultRange::iterator;
  ResultRange getResults() { return {getResultImpls(), numResults}; }
  ResultRange getOpResults() { return getResults(); }
  result_iterator result_begin() { return getResults().begin(); }
  result_iterator result_end() { return getResults().end(); }
  TypeRange getResultTypes() { return getResults().getTypes(); }

  // Named attributes that are not fields of the op. The accessors that take a
  // name also reach the fields.
  DictionaryAttr getAttrs() { return attrs; }
  void setAttrs(DictionaryAttr newAttrs) {
    noteChange();
    attrs = newAttrs;
  }
  Attribute getAttr(StringRef name);
  template <typename T> T getAttrOfType(StringRef name) {
    return llvm::dyn_cast_or_null<T>(getAttr(name));
  }
  bool hasAttr(StringRef name) { return bool(getAttr(name)); }
  void setAttr(StringRef name, Attribute value);
  // Sets each of `newAttrs`, but uniques only the resulting dictionary.
  void addAttrs(ArrayRef<NamedAttribute> newAttrs);
  Attribute removeAttr(StringRef name);

  // Needed after a change that is not made by a member function.
  void noteChange() { ++getContext()->numChanges; }

  // The fields, one slot each. Use the setters to change one.
  uint64_t *getSlots() {
    return reinterpret_cast<uint64_t *>(getResultImpls() + numResults);
  }
  template <typename T> T getNodeField(unsigned i) {
    return T(reinterpret_cast<const typename T::ImplType *>(getSlots()[i]));
  }
  template <typename T> void setNodeField(unsigned i, T node) {
    noteChange();
    getSlots()[i] = reinterpret_cast<uint64_t>(node.getAsOpaquePointer());
  }
  template <typename T> T getField(unsigned i) { return T(getSlots()[i]); }
  template <typename T> void setField(unsigned i, T value) {
    noteChange();
    getSlots()[i] = uint64_t(value);
  }
  template <typename T> std::optional<T> getOptionalField(unsigned i) {
    uint64_t v = getSlots()[i];
    return v == FieldInfo::Absent ? std::nullopt : std::optional<T>(T(v));
  }
  template <typename T> void setOptionalField(unsigned i, std::optional<T> v) {
    noteChange();
    getSlots()[i] = v ? uint64_t(*v) : FieldInfo::Absent;
  }

  unsigned getNumRegions() const { return numRegions; }
  MutableArrayRef<Region> getRegions() {
    return {reinterpret_cast<Region *>(successorsBegin() + numSuccs),
            numRegions};
  }
  Region &getRegion(unsigned index) { return getRegions()[index]; }

  MutableArrayRef<BlockOperand> getBlockOperands() {
    return {successorsBegin(), numSuccs};
  }
  using succ_iterator = SuccessorRange::iterator;
  succ_iterator successor_begin() { return getSuccessors().begin(); }
  succ_iterator successor_end() { return getSuccessors().end(); }
  SuccessorRange getSuccessors() { return {successorsBegin(), numSuccs}; }
  bool hasSuccessors() const { return numSuccs != 0; }
  unsigned getNumSuccessors() const { return numSuccs; }
  Block *getSuccessor(unsigned index) {
    return getBlockOperands()[index].get();
  }
  void setSuccessor(Block *b, unsigned index) {
    getBlockOperands()[index].set(b);
  }

  LogicalResult fold(ArrayRef<Attribute> operands,
                     SmallVectorImpl<OpFoldResult> &results);
  // Uses the constant operands as attributes.
  LogicalResult fold(SmallVectorImpl<OpFoldResult> &results);

  bool hasTrait(OpTrait t) const { return info->hasTrait(t); }

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback) {
    return detail::walk<Order>(this, std::forward<FnT>(callback));
  }

  bool use_empty() { return getResults().use_empty(); }
  Value::user_iterator user_begin() { return getResult(0).user_begin(); }
  bool isUsedOutsideOfBlock(Block *b) {
    return llvm::any_of(getResults(),
                        [b](OpResult r) { return r.isUsedOutsideOfBlock(b); });
  }

  InFlightDiagnostic emitOpError(const Twine &message = {});
  InFlightDiagnostic emitError(const Twine &message = {});
  InFlightDiagnostic emitWarning(const Twine &message = {});
  InFlightDiagnostic emitRemark(const Twine &message = {});

private:
  friend struct llvm::ilist_traits<Operation>;
  friend class Block;
  Operation(Location location, const OpInfo *info, DictionaryAttr attrs)
      : location(location), info(info), attrs(attrs) {}
  ~Operation();

  detail::ValueImpl *getResultImpls() {
    return reinterpret_cast<detail::ValueImpl *>(this + 1);
  }
  BlockOperand *successorsBegin() {
    return reinterpret_cast<BlockOperand *>(getSlots() + info->numSlots);
  }
  // Operands that fit the initial capacity are after the regions.
  OpOperand *inlineOperands() {
    return reinterpret_cast<OpOperand *>(getRegions().end());
  }
  void updateOrderIfNecessary();
  static constexpr unsigned kInvalidOrderIdx = -1;
  static constexpr unsigned kOrderStride = 5;

  Block *block = nullptr;
  Location location;
  const OpInfo *info;
  DictionaryAttr attrs;
  OpOperand *operands = nullptr;
  unsigned numOperands = 0;
  unsigned operandCapacity = 0;
  unsigned numSuccs = 0;
  unsigned orderIndex = 0;

public:
  // For the user of a worklist of operations, which must reset it to 0.
  unsigned worklistIndex = 0;

private:
  unsigned numResults : 8;
  unsigned numRegions : 8;
  // The size of the allocation in 8-byte units, 0 if it does not fit.
  unsigned allocUnits : 16;
};
static_assert(sizeof(detail::ValueImpl) % 8 == 0 &&
              alignof(BlockOperand) <= 8 && alignof(Region) <= 8);

raw_ostream &operator<<(raw_ostream &os, Operation &op);
inline raw_ostream &operator<<(raw_ostream &os, const Operation &op) {
  return os << const_cast<Operation &>(op);
}

inline void OpOperand::noteChange() { owner->noteChange(); }
inline void BlockOperand::noteChange() { owner->noteChange(); }
inline unsigned OpOperand::getOperandNumber() {
  return this - owner->getOpOperands().data();
}
inline unsigned BlockOperand::getOperandNumber() {
  return this - owner->getBlockOperands().data();
}
inline unsigned OperandRange::getBeginOperandIndex() const {
  return base->getOperandNumber();
}
inline Block *PredecessorIterator::operator*() const {
  return use->getOwner()->getBlock();
}
namespace detail {
template <typename OpT> OpT CastToOp<OpT>::operator()(Operation &op) const {
  return llvm::cast<OpT>(&op);
}
template <typename OpT> bool IsOp<OpT>::operator()(Operation &op) const {
  return llvm::isa<OpT>(&op);
}
} // namespace detail
template <WalkOrder Order, typename FnT> auto Block::walk(FnT &&callback) {
  return detail::walk<Order>(*this, std::forward<FnT>(callback));
}
template <WalkOrder Order, typename FnT> auto Region::walk(FnT &&callback) {
  return detail::walk<Order>(*this, std::forward<FnT>(callback));
}
template <typename ParentT> ParentT Region::getParentOfType() {
  Region *region = this;
  do {
    if (auto parent = llvm::dyn_cast_or_null<ParentT>(region->container))
      return parent;
  } while ((region = region->getParentRegion()));
  return ParentT();
}

// A segment of the operands of an operation that can be replaced. Keeps the
// operand segment sizes up to date.
class MutableOperandRange {
public:
  MutableOperandRange(Operation *owner, unsigned start, unsigned length,
                      int segment = -1)
      : owner(owner), start(start), length(length), segment(segment) {}
  MutableOperandRange(Operation *owner)
      : MutableOperandRange(owner, 0, owner->getNumOperands()) {}
  MutableOperandRange(OpOperand &opOperand)
      : MutableOperandRange(opOperand.getOwner(), opOperand.getOperandNumber(),
                            1) {}

  MutableOperandRange slice(unsigned subStart, unsigned subLen) const {
    MutableOperandRange r = *this;
    r.start += subStart;
    r.length = subLen;
    return r;
  }
  void append(ValueRange values);
  void assign(ValueRange values);
  void assign(Value value) { assign(ValueRange(value)); }
  void erase(unsigned subStart, unsigned subLen = 1);
  void clear() { assign(ValueRange()); }
  unsigned size() const { return length; }
  bool empty() const { return !length; }
  operator OperandRange() const { return getAsOperandRange(); }
  OperandRange getAsOperandRange() const {
    return owner->getOperands().slice(start, length);
  }
  operator MutableArrayRef<OpOperand>() const {
    return owner->getOpOperands().slice(start, length);
  }
  Operation *getOwner() const { return owner; }
  OpOperand &operator[](unsigned i) const {
    return owner->getOpOperand(start + i);
  }
  OpOperand *begin() const { return owner->getOpOperands().data() + start; }
  OpOperand *end() const { return begin() + length; }

private:
  void updateLength(unsigned newLength);
  friend class MutableOperandRangeRange;
  Operation *owner;
  unsigned start, length;
  int segment;
  // The DenseI32ArrayAttr field and its element with the size of this range.
  int groupField = -1;
  unsigned group = 0;
};

// An operand group made of several, whose sizes are in a field.
class MutableOperandRangeRange {
public:
  MutableOperandRangeRange(MutableOperandRange operands, unsigned field)
      : operands(operands), field(field) {}
  unsigned size() const { return getSizes().size(); }
  MutableOperandRange operator[](unsigned i) const;

private:
  ArrayRef<int32_t> getSizes() const {
    return operands.owner->getNodeField<DenseI32ArrayAttr>(field).asArrayRef();
  }
  MutableOperandRange operands;
  unsigned field;
};

//===----------------------------------------------------------------------===//
// OpFoldResult
//===----------------------------------------------------------------------===//

// Either a constant attribute or an SSA value.
class OpFoldResult : public PointerUnion<Attribute, Value> {
  using PointerUnion<Attribute, Value>::PointerUnion;

public:
  void dump() const;
  Context *getContext() const {
    PointerUnion<Attribute, Value> pu = *this;
    return llvm::isa<Attribute>(pu) ? llvm::cast<Attribute>(pu).getContext()
                                    : llvm::cast<Value>(pu).getContext();
  }
};

//===----------------------------------------------------------------------===//
// OpState and interfaces
//===----------------------------------------------------------------------===//

// The base of op classes: a typed pointer to an Operation.
class OpState {
public:
  OpState(std::nullptr_t = nullptr) : state(nullptr) {}
  explicit OpState(Operation *state) : state(state) {}
  explicit operator bool() const { return state; }
  operator Operation *() const { return state; }
  Operation *operator->() const { return state; }
  Operation *getOperation() const { return state; }
  Operation &operator*() const { return *state; }
  bool operator==(const OpState &o) const { return state == o.state; }
  bool operator!=(const OpState &o) const { return state != o.state; }

  Context *getContext() { return state->getContext(); }
  Location getLoc() { return state->getLoc(); }
  Region *getParentRegion() { return state->getParentRegion(); }
  Operation *getParentOp() { return state->getParentOp(); }
  template <typename... OpTys> auto getParentOfType() {
    return state->getParentOfType<OpTys...>();
  }
  void print(raw_ostream &os) { state->print(os); }
  void print(raw_ostream &os, const OpPrintingFlags &flags) {
    state->print(os, flags);
  }
  void dump() { state->dump(); }
  void erase() { state->erase(); }

  OperandRange getOperands() { return state->getOperands(); }
  Value getOperand(unsigned i = 0) { return state->getOperand(i); }
  void setOperand(unsigned i, Value v) { state->setOperand(i, v); }
  unsigned getNumOperands() { return state->getNumOperands(); }
  TypeRange getOperandTypes() { return state->getOperandTypes(); }
  ResultRange getResults() { return state->getResults(); }
  OpResult getResult(unsigned i = 0) { return state->getResult(i); }
  unsigned getNumResults() { return state->getNumResults(); }
  TypeRange getResultTypes() { return state->getResultTypes(); }
  SuccessorRange getSuccessors() { return state->getSuccessors(); }
  Block *getSuccessor(unsigned i) { return state->getSuccessor(i); }
  void setSuccessor(Block *b, unsigned i) { state->setSuccessor(b, i); }
  unsigned getNumSuccessors() { return state->getNumSuccessors(); }
  MutableArrayRef<Region> getRegions() { return state->getRegions(); }
  Region &getRegion(unsigned i = 0) { return state->getRegion(i); }
  unsigned getNumRegions() { return state->getNumRegions(); }

  InFlightDiagnostic emitOpError(const Twine &message = {});
  InFlightDiagnostic emitError(const Twine &message = {});
  InFlightDiagnostic emitWarning(const Twine &message = {});
  InFlightDiagnostic emitRemark(const Twine &message = {});

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback) {
    return state->walk<Order>(std::forward<FnT>(callback));
  }

  const void *getAsOpaquePointer() const { return state; }
  friend llvm::hash_code hash_value(OpState op) {
    return llvm::hash_value(op.state);
  }

protected:
  Operation *state;
};
inline raw_ostream &operator<<(raw_ostream &os, OpState op) {
  return os << *op.getOperation();
}

// The base of op interface classes. `ConcreteT::interfaceBit` numbers it.
template <typename ConcreteT> class OpInterface : public OpState {
public:
  OpInterface(std::nullptr_t = nullptr) {}
  explicit OpInterface(Operation *op) : OpState(op) {}
  // Implicit from an op class that implements the interface. `T` delays the
  // lookup of interfaceBit until ConcreteT is complete.
  template <
      typename OpT, typename T = ConcreteT,
      std::enable_if_t<std::is_base_of_v<OpState, OpT> &&
                       (OpT::interfaceMask >> T::interfaceBit & 1)> * = nullptr>
  OpInterface(OpT op) : OpState(op.getOperation()) {}
  static bool classof(const Operation *op) {
    return op->getInfo().hasInterface(ConcreteT::interfaceBit);
  }
};

//===----------------------------------------------------------------------===//
// OwningOpRef
//===----------------------------------------------------------------------===//

template <typename OpTy> class OwningOpRef {
public:
  OwningOpRef(std::nullptr_t = nullptr) : op(nullptr) {}
  OwningOpRef(OpTy op) : op(op) {}
  OwningOpRef(OwningOpRef &&o) : op(o.release()) {}
  ~OwningOpRef() {
    if (op)
      op->erase();
  }
  OwningOpRef &operator=(OwningOpRef &&o) {
    if (op)
      op->erase();
    op = o.release();
    return *this;
  }
  OpTy get() const { return op; }
  OpTy operator*() const { return op; }
  OpTy *operator->() { return &op; }
  explicit operator bool() const { return bool(op); }
  OpTy release() {
    OpTy released(nullptr);
    std::swap(released, op);
    return released;
  }

private:
  OpTy op;
};

} // namespace cir

//===----------------------------------------------------------------------===//
// Casting and hashing
//===----------------------------------------------------------------------===//

namespace llvm {
template <typename T>
struct CastInfo<T, cir::Operation *,
                std::enable_if_t<!std::is_same_v<T, cir::Operation *>>>
    : NullableValueCastFailed<T>,
      DefaultDoCastIfPossible<T, cir::Operation *,
                              CastInfo<T, cir::Operation *>> {
  static bool isPossible(cir::Operation *op) { return T::classof(op); }
  static T doCast(cir::Operation *op) { return T(op); }
};
template <typename T>
struct CastInfo<T, cir::Operation>
    : NullableValueCastFailed<T>,
      DefaultDoCastIfPossible<T, cir::Operation &,
                              CastInfo<T, cir::Operation>> {
  static bool isPossible(cir::Operation &op) { return T::classof(&op); }
  static T doCast(cir::Operation &op) { return T(&op); }
};
// From an op class or interface.
template <typename To, typename From>
struct CastInfo<To, From,
                std::enable_if_t<
                    std::is_base_of_v<cir::OpState, std::remove_const_t<From>>>>
    : NullableValueCastFailed<To>,
      DefaultDoCastIfPossible<To, From, CastInfo<To, From>> {
  static bool isPossible(From op) {
    if constexpr (std::is_same_v<To, std::remove_const_t<From>>)
      return true;
    else
      return To::classof(op.getOperation());
  }
  static To doCast(From op) { return To(op.getOperation()); }
};
template <typename To, typename From>
struct CastInfo<
    To, From,
    std::enable_if_t<std::is_base_of_v<cir::Value, std::remove_const_t<From>>>>
    : NullableValueCastFailed<To>,
      DefaultDoCastIfPossible<To, From, CastInfo<To, From>> {
  static bool isPossible(cir::Value v) {
    if constexpr (std::is_base_of_v<To, std::remove_const_t<From>>)
      return true;
    else
      return To::classof(v);
  }
  static To doCast(cir::Value v) { return To(v.getImpl()); }
};

template <typename T>
struct DenseMapInfo<T, std::enable_if_t<std::is_base_of_v<cir::Value, T> ||
                                        std::is_base_of_v<cir::OpState, T>>> {
  static unsigned getHashValue(T v) {
    return DenseMapInfo<const void *>::getHashValue(v.getAsOpaquePointer());
  }
  static bool isEqual(T a, T b) { return a == b; }
};
template <> struct PointerLikeTypeTraits<cir::Value> {
  static void *getAsVoidPointer(cir::Value v) { return v.getImpl(); }
  static cir::Value getFromVoidPointer(void *p) {
    return cir::Value::getFromOpaquePointer(p);
  }
  static constexpr int NumLowBitsAvailable = 3;
};
template <>
struct CastInfo<cir::Attribute, cir::OpFoldResult>
    : CastInfo<cir::Attribute, PointerUnion<cir::Attribute, cir::Value>> {};
template <>
struct CastInfo<cir::Value, cir::OpFoldResult>
    : CastInfo<cir::Value, PointerUnion<cir::Attribute, cir::Value>> {};
template <typename To>
struct CastInfo<To, const cir::OpFoldResult>
    : CastInfo<To, const PointerUnion<cir::Attribute, cir::Value>> {};
} // namespace llvm

#endif // CLANG_CIR_IR_OPERATION_H
