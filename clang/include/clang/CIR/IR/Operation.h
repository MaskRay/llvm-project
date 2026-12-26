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
// All are handles that are passed by value. What they refer to is private to
// the IR library, so that its layout and address can change.
//
// An operation refers to its operands, results and fields. Its regions and
// successors are before the fields. Its class is described by a static OpInfo;
// `isa` on an operation compares kinds and trait or interface queries test a
// bit.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_OPERATION_H
#define CLANG_CIR_IR_OPERATION_H

#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"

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
// Successor blocks to build an operation with.
using BlockRange = ArrayRef<Block>;

namespace detail {
struct BlockImpl;
struct OperationImpl;
struct RegionImpl;

// The base of the handles of operations, blocks and regions, which are passed
// by value and can be null. An erased one leaves its handles dangling.
template <typename ImplT> class Handle {
public:
  using ImplType = ImplT;
  constexpr Handle(std::nullptr_t = nullptr) {}
  explicit Handle(ImplT *impl) : impl(impl) {}
  explicit operator bool() const { return impl; }
  bool operator==(const Handle &o) const { return impl == o.impl; }
  bool operator!=(const Handle &o) const { return impl != o.impl; }
  // For the IR library.
  ImplT *getImpl() const { return impl; }
  const void *getAsOpaquePointer() const { return impl; }
  friend llvm::hash_code hash_value(const Handle &h) {
    return llvm::hash_value(h.impl);
  }

protected:
  ImplT *impl = nullptr;
};

// What `->` gives for an iterator that makes its elements.
template <typename T> struct ArrowProxy {
  T value;
  const T *operator->() const { return &value; }
};
} // namespace detail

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

// Where a field is in the words that hold the fields of an op.
struct FieldPos {
  uint16_t offset; // In bits.
  uint8_t bits;
  bool isNode;

  // The value of an absent optional Int, Enum or F64, which attributes cannot
  // set. An absent Node is 0.
  static constexpr uint64_t Absent = (uint64_t(1) << 63) | 1;

  // `arenaStart` is that of the arena with the node.
  constexpr uint64_t get(const uint64_t *data, uintptr_t arenaStart) const {
    uint64_t word = data[offset / 64];
    if (bits == 64)
      return word;
    uint64_t value = word >> offset % 64 & getMask();
    if (isNode)
      return value ? arenaStart | value : 0;
    return bits != 1 && value == getMask() ? Absent : value;
  }
  constexpr void set(uint64_t *data, uint64_t value) const {
    assert(offset % 64 + bits <= 64 && "the field crosses a word");
    uint64_t &word = data[offset / 64];
    if (bits == 64) {
      word = value;
      return;
    }
    if (isNode || bits == 1)
      value &= getMask();
    else if (value == Absent)
      value = getMask();
    else
      assert(value < getMask() && "the field is too narrow");
    word = (word & ~(getMask() << offset % 64)) | value << offset % 64;
  }

private:
  constexpr uint64_t getMask() const { return (uint64_t(1) << bits) - 1; }
};

struct FieldInfo {
  enum Kind : uint8_t {
    Bool,
    Int,
    Enum,
    F64,      // The bits of a double.
    Node,     // A uniqued attribute or type.
    Segments, // int32_t per operand group. Always the last field.
  };
  static constexpr uint64_t Absent = FieldPos::Absent;

  StringLiteral name;
  FieldPos pos;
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
  bool (*checkRegion)(Region) = nullptr;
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
  // ModuleKind or an OpKind.
  unsigned kind;
  uint64_t traits;
  uint64_t interfaces;
  // The size of the fields, and their values in a new op.
  unsigned numFieldWords;
  const uint64_t *initialFields;
  ArrayRef<FieldInfo> fields;
  ValueGroups operands;
  ValueGroups results;
  ValueGroups regions;
  ValueGroups successors;
  // Null if the op has its own `print` and `parse`.
  const struct FormatInfo *format;

  // The constraints between operands, results and fields. The verifiers of
  // interfaces and of the op. The same after nested operations are verified.
  LogicalResult (*verifyInvariants)(Operation);
  LogicalResult (*verify)(Operation);
  LogicalResult (*verifyRegions)(Operation);
  ParseResult (*parse)(OpAsmParser &, OperationState &);
  void (*print)(Operation, OpAsmPrinter &);
  LogicalResult (*fold)(Operation, ArrayRef<Attribute>,
                        SmallVectorImpl<OpFoldResult> &);
  void (*getAsmResultNames)(Operation, function_ref<void(Value, StringRef)>);
  // Sets the types of all results, which follow from the operands and fields.
  void (*inferResultTypes)(const Tables &t, ArrayRef<Value> operands,
                           const uint64_t *fieldData, Type *types);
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
  int32_t *getOperandSegments(uint64_t *fieldData) const {
    return reinterpret_cast<int32_t *>(fieldData) +
           fields.back().pos.offset / 32;
  }
};

namespace detail {
template <size_t numWords, size_t numFields>
constexpr std::array<uint64_t, numWords>
getInitialFields(const FieldInfo (&fields)[numFields]) {
  std::array<uint64_t, numWords> result = {};
  for (const FieldInfo &f : fields)
    if (f.kind != FieldInfo::Segments)
      f.pos.set(&result[0], f.init);
  return result;
}
} // namespace detail

// The attribute form of a field, which the generic syntax, `prop-dict` and
// diagnostics use. Null if the field is absent.
Attribute getFieldAsAttr(Operation op, unsigned field);
// The inverse. Fails without a diagnostic if `attr` has the wrong kind.
// `fieldData` is that of an op, or of one that is to be created.
LogicalResult setFieldFromAttr(const OpInfo &info, unsigned field,
                               uint64_t *fieldData, Attribute attr);

// The module is not in OpKind. FreeKind is that of a free element of the table
// of operations.
enum : unsigned { FreeKind, ModuleKind, FirstOpKind };
// The info of every op, indexed by kind and ordered by name.
extern const OpInfo *const opInfos[];
const OpInfo *lookupOpInfo(StringRef name);

//===----------------------------------------------------------------------===//
// Value
//===----------------------------------------------------------------------===//

namespace detail {
// An element of the table of values. The results of an operation are adjacent.
struct ValueImpl {
  // `def` is the operation that has the value as a result, or the block that
  // has it as an argument.
  ValueImpl(Type type, const void *def)
      : type(type.getImpl()), def(Arena::getOffset(def)) {}
  bool isArgument() const { return def < Arena::getTableOffset(Arena::Ops); }
  Ref<TypeStorage> type;
  // The offset from the tables.
  uint32_t def;
  uint32_t numUses = 0;
};
} // namespace detail

// The position of a value in the tables.
class Value {
public:
  constexpr Value(std::nullptr_t = nullptr) {}
  explicit operator bool() const { return offset; }
  bool operator==(const Value &o) const { return offset == o.offset; }
  bool operator!=(const Value &o) const { return offset != o.offset; }

  Type getType(const Tables &t) const { return getImpl(t).type.getIn(t); }
  void setType(const Tables &t, Type type) {
    ++t.getContext()->numChanges;
    getImpl(t).type = type.getImpl();
  }
  bool isArgument(const Tables &t) const { return getImpl(t).isArgument(); }
  // Null if this is the result of an operation.
  inline BlockArgument getAsArgument(const Tables &t) const;
  // Null for a block argument.
  inline Operation getDefiningOp(const Tables &t) const;
  template <typename OpTy> OpTy getDefiningOp(const Tables &t) const;
  Location getLoc(const Tables &t) const;
  void setLoc(const Tables &t, Location loc);
  Region getParentRegion(const Tables &t) const;
  Block getParentBlock(const Tables &t) const;

  // The index in the table of values.
  unsigned getId() const {
    return (offset - Arena::getTableOffset(Arena::Values)) /
           sizeof(detail::ValueImpl);
  }
  // There are only counts of uses. `Users` finds the uses.
  bool use_empty(const Tables &t) const { return hasNUses(t, 0); }
  bool hasOneUse(const Tables &t) const { return hasNUses(t, 1); }
  bool hasNUses(const Tables &t, unsigned n) const {
    return getImpl(t).numUses == n;
  }
  bool hasNUsesOrMore(const Tables &t, unsigned n) const {
    return getImpl(t).numUses >= n;
  }

  // These search the table of uses until they have found all.
  void dropAllUses(const Tables &t);
  void replaceAllUsesWith(const Tables &t, Value newValue);

  // Replaces the uses by `to`. If that has no uses yet, the two values trade
  // their definitions instead, which changes no use: this handle then names
  // the result of the new definition, and `to` that of the old one.
  void moveUsesTo(const Tables &t, Value to);
  // Like `moveUsesTo`, but operations in `exceptions` go on using the result of
  // the old definition.
  void moveUsesTo(const Tables &t, Value to, ArrayRef<Operation> exceptions);

  void print(const Tables &t, raw_ostream &os) const;
  void dump(const Tables &t) const;

  friend llvm::hash_code hash_value(Value v) {
    return llvm::hash_value(v.offset);
  }

protected:
  friend class Block;
  friend class BodyMemory;
  friend class Operation;
  friend struct detail::BlockImpl;
  friend struct detail::OperationImpl;
  friend class OpOperand;
  friend class ResultRange;
  friend class TypeRange;
  friend class Users;
  friend class ValueRange;
  template <typename T, typename Enable> friend struct llvm::DenseMapInfo;
  friend struct llvm::PointerLikeTypeTraits<Value>;

  // Nothing else depends on what `offset` is.
  explicit Value(const detail::ValueImpl *impl)
      : offset(Arena::getOffset(impl)) {}
  // The value that is `n` elements after this one, such as the next result of
  // an operation.
  Value getAdjacent(size_t n) const {
    return getFromRawEncoding(offset + n * sizeof(detail::ValueImpl));
  }
  // For what stores a value in another form. 0 is null, and the offsets of
  // operations are left to OpOperand::isHeader().
  uint32_t getRawEncoding() const { return offset; }
  static Value getFromRawEncoding(uint32_t encoding) {
    Value v;
    v.offset = encoding;
    return v;
  }
  detail::ValueImpl &getImpl(const Tables &t) const {
    assert(offset && "null value");
    auto &impl = *t.get<detail::ValueImpl>(offset);
    assert(impl.def && "the value is erased");
    return impl;
  }
  uint32_t offset = 0;
};

// A use of a value by an operation. The uses of an operation are adjacent in
// the table of uses, after an element that refers to the operation.
class OpOperand {
public:
  OpOperand(const OpOperand &) = delete;

  Value get() const { return Value::getFromRawEncoding(raw); }
  inline void set(Value v);
  void assign(Value v) { set(v); }
  void drop() { set(Value()); }
  bool is(Value v) const { return get() == v; }
  inline Operation getOwner() const;
  unsigned getOperandNumber() const { return this - getHeader() - 1; }

private:
  friend class Operation;
  friend struct detail::OperationImpl;
  friend class Users;
  OpOperand() = default;
  bool isHeader() const { return Arena::contains(Arena::Ops, raw); }
  const OpOperand *getHeader() const {
    const OpOperand *p = this;
    do
      --p;
    while (!p->isHeader());
    return p;
  }
  // `raw` is the encoding of the value.
  union {
    Ref<detail::OperationImpl> owner;
    uint32_t raw = 0;
  };
};

class OpResult : public Value {
public:
  using Value::Value;
  explicit OpResult(Value v) : Value(v) {}
  inline Operation getOwner(const Tables &t) const;
  inline unsigned getResultNumber(const Tables &t) const;
};

// Finds the uses of values. The first lookup in a body, which is an operation
// of a module with all that is nested in it, collects the uses there. Changes
// to the IR do not update them, but a lookup can tell if it misses one: a value
// counts its uses, and an operand that has changed does not hold the value any
// more. The uses in the body are then collected again. The value and its users
// must be in one body, and not detached from it.
class Users {
public:
  explicit Users(const Tables &tables) : tables(tables) {}
  const Tables &getTables() const { return tables; }

  // The uses, without those by `exceptions`.
  SmallVector<OpOperand *, 4> getUses(Value value,
                                      ArrayRef<Operation> exceptions = {});
  // The user of a value that has one use.
  Operation getOnlyUser(Value value);
  // Replaces the uses of `from`, which are returned, and keeps up with that.
  SmallVector<OpOperand *, 4> replaceAllUsesWith(Value from, Value to);
  // Keeps up with the creation of `op` or a change of its operands.
  void add(Operation op);
  // Calls `fn`, which may change the use, for each use of `value`. Without a
  // list this searches the table of uses, from those of the operation that
  // defines the value on, until it has seen as many as there are.
  static void forEachUse(const Tables &t, Value value,
                         function_ref<void(OpOperand &)> fn);

private:
  // By value, the values that it has replaced since, and uses added since.
  struct Changes {
    SmallVector<uint32_t, 1> replaced;
    SmallVector<OpOperand *, 1> added;
  };
  struct Body {
    // The uses with the id of the value, sorted.
    SmallVector<std::pair<uint32_t, OpOperand *>, 0> uses;
    llvm::DenseMap<uint32_t, Changes> changes;
  };

  const Tables &tables;
  llvm::DenseMap<detail::OperationImpl *, Body> bodies;
};

class BlockArgument : public Value {
public:
  using Value::Value;
  explicit BlockArgument(Value v) : Value(v) {}
  inline Block getOwner(const Tables &t) const;
  // Searches the arguments of the block.
  inline unsigned getArgNumber(const Tables &t) const;
  inline Location getLoc(const Tables &t) const;
  inline void setLoc(const Tables &t, Location loc);
};
inline BlockArgument Value::getAsArgument(const Tables &t) const {
  return isArgument(t) ? BlockArgument(*this) : BlockArgument();
}

// A value whose type is statically known to be Ty.
template <typename Ty> struct TypedValue : Value {
  using Value::Value;
  using ValueType = Ty;
  explicit TypedValue(Value v) : Value(v) {}
  Ty getType(const Tables &t) const {
    return llvm::cast<Ty>(Value::getType(t));
  }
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
  // Null for an array of types.
  const Tables *tables = nullptr;

  Type get(size_t i) const {
    switch (kind) {
    case Types:
      return static_cast<const Type *>(base)[i];
    case Values:
      return static_cast<const Value *>(base)[i].getType(*tables);
    case Operands:
      return static_cast<const OpOperand *>(base)[i].get().getType(*tables);
    case Impls:
      return static_cast<const detail::ValueImpl *>(base)[i].type.getIn(
          *tables);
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
  TypeRange(const Tables &t, class ValueRange values);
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
  inline TypeRange getTypes(const Tables &t) const;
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
  class TypeRangeRange getTypes(const Tables &t) const;
};
class TypeRangeRange : public detail::IndexedRange<TypeRangeRange, TypeRange> {
  friend class detail::IndexedRange<TypeRangeRange, TypeRange>;
  const Tables *tables;
  OperandRangeRange ranges;
  TypeRange get(size_t i) const { return ranges[i].getTypes(*tables); }
  TypeRangeRange offset(size_t n) const {
    return {*tables, ranges.drop_front(n)};
  }

public:
  TypeRangeRange(const Tables &t, OperandRangeRange r)
      : IndexedRange(r.size()), tables(&t), ranges(r) {}
};
inline TypeRangeRange OperandRangeRange::getTypes(const Tables &t) const {
  return {t, *this};
}
inline OperandRangeRange
OperandRange::split(DenseI32ArrayAttr segmentSizes) const {
  return OperandRangeRange(*this, segmentSizes.asArrayRef());
}

// The results of an operation.
class ResultRange : public detail::IndexedRange<ResultRange, OpResult> {
  friend class detail::IndexedRange<ResultRange, OpResult>;
  OpResult first;
  OpResult get(size_t i) const { return OpResult(first.getAdjacent(i)); }
  ResultRange offset(size_t n) const { return {get(n), count - n}; }

public:
  ResultRange(OpResult first, size_t n) : IndexedRange(n), first(first) {}
  ResultRange(OpResult result) : ResultRange(result, 1) {}
  inline TypeRange getTypes(const Tables &t) const;
  bool use_empty(const Tables &t) const {
    return llvm::all_of(*this, [&](OpResult r) { return r.use_empty(t); });
  }
  void replaceAllUsesWith(const Tables &t, class ValueRange values);
  void replaceAllUsesWith(const Tables &t, Operation op);
};

// A sequence of values of any provenance.
class ValueRange : public detail::IndexedRange<ValueRange, Value> {
  friend class detail::IndexedRange<ValueRange, Value>;
  friend class TypeRange;
  enum Kind { Values, Operands, Results } kind = Values;
  union {
    const void *base = nullptr;
    Value first;
  };

  Value get(size_t i) const {
    switch (kind) {
    case Values:
      return static_cast<const Value *>(base)[i];
    case Operands:
      return static_cast<const OpOperand *>(base)[i].get();
    case Results:
      return first.getAdjacent(i);
    }
    llvm_unreachable("bad kind");
  }
  ValueRange offset(size_t n) const {
    ValueRange r = *this;
    if (kind == Results)
      r.first = first.getAdjacent(n);
    else
      r.base = static_cast<const char *>(base) +
               n * (kind == Values ? sizeof(Value) : sizeof(OpOperand));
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
      : IndexedRange(r.size()), kind(Results),
        first(r.empty() ? Value() : r.front()) {}
  ValueRange(iterator b, iterator e)
      : ValueRange(b.getRange() ? b.getRange()->offset(b.getIndex())
                                : ValueRange()) {
    count = e - b;
  }
  TypeRange getTypes(const Tables &t) const { return TypeRange(t, *this); }
};
inline TypeRange::TypeRange(const Tables &t, ValueRange values)
    : IndexedRange(values.size()), kind(Kind(unsigned(values.kind) + 1)),
      base(values.kind == ValueRange::Results
               ? (values.empty() ? nullptr : &values.first.getImpl(t))
               : values.base),
      tables(&t) {
  static_assert(Values == unsigned(ValueRange::Values) + 1 &&
                Operands == unsigned(ValueRange::Operands) + 1 &&
                Impls == unsigned(ValueRange::Results) + 1);
}
inline TypeRange OperandRange::getTypes(const Tables &t) const {
  return {t, *this};
}
inline TypeRange ResultRange::getTypes(const Tables &t) const {
  return {t, *this};
}

//===----------------------------------------------------------------------===//
// Storage
//===----------------------------------------------------------------------===//

// A use of a block as a successor of a terminator.
class BlockOperand {
public:
  BlockOperand(detail::OperationImpl *owner, detail::BlockImpl *block)
      : owner(owner) {
    insert(block);
  }
  ~BlockOperand() { remove(); }
  BlockOperand(const BlockOperand &) = delete;
  inline Block get() const;
  inline void set(Block b);
  void drop() {
    noteChange();
    remove();
    block = nullptr;
    back = nullptr;
  }
  inline Operation getOwner() const;
  BlockOperand *getNextOperandUsingThisValue() const { return next; }
  inline unsigned getOperandNumber() const;

private:
  inline void noteChange();
  inline void insert(detail::BlockImpl *b);
  void remove() {
    if (!back)
      return;
    *back = next;
    if (next)
      next->back = back;
  }
  Ref<BlockOperand> next;
  Ref<Ref<BlockOperand>> back;
  Ref<detail::BlockImpl> block;
  Ref<detail::OperationImpl> owner;
};

// What the handles refer to. Only the IR library uses this.
namespace detail {
// A link of a circular list of `T`, which has a node for the end.
template <typename T> struct ListNode {
  Ref<ListNode> prev, next;

  // These two are for the end of a list.
  void makeEmpty() { prev = next = this; }
  bool isEmpty() const { return next.getNonNull() == this; }
  // Inserts a node that is not in a list before this one.
  void insert(ListNode *node) {
    node->prev = prev;
    node->next = this;
    prev->next = node;
    prev = node;
  }
  void unlink() {
    prev->next = next;
    next->prev = prev;
  }
  // Moves the nodes from `first` to the one before `last` before this one,
  // which may be in another list.
  void splice(ListNode *first, ListNode *last) {
    if (first == last || this == first || this == last)
      return;
    ListNode *tail = last->prev;
    first->prev->next = last;
    last->prev = first->prev;
    first->prev = prev;
    prev->next = first;
    tail->next = this;
    prev = tail;
  }
};

struct RegionImpl : ArenaObject, ListNode<BlockImpl> {
  explicit RegionImpl(OperationImpl *container) : container(container) {
    makeEmpty();
  }
  ~RegionImpl();
  RegionImpl(const RegionImpl &) = delete;
  // For the dominator tree.
  inline BlockImpl &front();

  unsigned nextBlockNumber = 0;
  Ref<OperationImpl> container;
};

// The second list is that of the operations in the block.
struct BlockImpl : ArenaObject, ListNode<BlockImpl>, ListNode<OperationImpl> {
  BlockImpl() : number(0), parentValidOpOrder(true) {
    ListNode<OperationImpl>::makeEmpty();
  }
  ~BlockImpl();
  BlockImpl(const BlockImpl &) = delete;

  // For the dominator tree.
  RegionImpl *getParent() const { return parent; }
  void printAsOperand(raw_ostream &os, bool printType);

  MutableArrayRef<BlockArgument> getArguments() const {
    return {arguments.get(), numArguments};
  }
  // The locations of the arguments, which follow the capacity for them.
  RawLocation *getArgumentLocs() const {
    return reinterpret_cast<RawLocation *>(arguments.get() + argumentCapacity);
  }
  static size_t getArgumentBytes(size_t capacity) {
    return llvm::alignTo<8>(capacity *
                            (sizeof(BlockArgument) + sizeof(RawLocation)));
  }

  Ref<RegionImpl> parent;
  Ref<BlockOperand> firstPred;
  unsigned number : 31;
  unsigned parentValidOpOrder : 1;
  unsigned numArguments = 0;
  unsigned argumentCapacity = 0;
  Ref<BlockArgument> arguments;
};
inline BlockImpl &RegionImpl::front() {
  return static_cast<BlockImpl &>(*next.getNonNull());
}

struct OperationImpl : ListNode<OperationImpl> {
  explicit OperationImpl(Location location) : location(location.getRaw()) {}
  ~OperationImpl();

  // The regions, the successors and their numbers are before the fields.
  struct Counts {
    uint32_t regions = 0, successors = 0;
    size_t getBytes() const {
      return regions || successors
                 ? regions * sizeof(RegionImpl) +
                       successors * sizeof(BlockOperand) + sizeof(Counts)
                 : 0;
    }
  };
  Counts *getCountsPtr() const {
    return reinterpret_cast<Counts *>(fields.getNonNull()) - 1;
  }
  Counts getCounts() const { return hasCounts ? *getCountsPtr() : Counts(); }
  MutableArrayRef<BlockOperand> getSuccessors() const {
    if (!hasCounts)
      return {};
    size_t n = getCountsPtr()->successors;
    return {reinterpret_cast<BlockOperand *>(getCountsPtr()) - n, n};
  }
  MutableArrayRef<RegionImpl> getRegions() const {
    if (!hasCounts)
      return {};
    size_t n = getCountsPtr()->regions;
    return {reinterpret_cast<RegionImpl *>(getSuccessors().data()) - n, n};
  }
  // Makes room for operands, which are null.
  void allocateOperands(size_t n);
  void deallocateOperands();
  void updateOrderIfNecessary();
  static constexpr unsigned kInvalidOrderIdx = -1;
  static constexpr unsigned kOrderStride = 5;

  Ref<BlockImpl> block;
  RawLocation location;
  // Null if there are none.
  Ref<OpOperand> operands;
  Ref<ValueImpl> results;
  // Null without regions, successors and fields.
  Ref<uint64_t> fields;
  unsigned orderIndex = 0;
  unsigned numOperands;
  unsigned kind : 11;
  // Whether Context::namedAttrs has an entry.
  unsigned hasNamedAttrs : 1;
  // Whether there are regions or successors.
  unsigned hasCounts : 1;
  unsigned numResults : 19;
};
static_assert(sizeof(OperationImpl) == 44 && sizeof(ValueImpl) == 12 &&
              sizeof(OpOperand) == 4 && sizeof(BlockOperand) == 16 &&
              sizeof(BlockImpl) == 40 && sizeof(RegionImpl) == 16);
} // namespace detail

//===----------------------------------------------------------------------===//
// Block
//===----------------------------------------------------------------------===//

class PredecessorIterator
    : public llvm::iterator_facade_base<
          PredecessorIterator, std::forward_iterator_tag, Block, std::ptrdiff_t,
          detail::ArrowProxy<Block>, Block> {
  BlockOperand *use;

public:
  PredecessorIterator(BlockOperand *use = nullptr) : use(use) {}
  inline Block operator*() const;
  PredecessorIterator &operator++() {
    use = use->getNextOperandUsingThisValue();
    return *this;
  }
  using PredecessorIterator::iterator_facade_base::operator++;
  bool operator==(const PredecessorIterator &o) const { return use == o.use; }
  unsigned getSuccessorIndex() const { return use->getOperandNumber(); }
};

class SuccessorRange : public detail::IndexedRange<SuccessorRange, Block> {
  friend class detail::IndexedRange<SuccessorRange, Block>;
  const BlockOperand *base = nullptr;
  inline Block get(size_t i) const;
  SuccessorRange offset(size_t n) const {
    SuccessorRange r = *this;
    r.base += n;
    return r;
  }

public:
  SuccessorRange() : IndexedRange(0) {}
  explicit SuccessorRange(Block block);
  explicit SuccessorRange(Operation term);
  SuccessorRange(const BlockOperand *base, size_t n)
      : IndexedRange(n), base(base) {}
};

namespace detail {
template <typename OpT> struct CastToOp {
  OpT operator()(Operation op) const;
};
template <typename OpT> struct IsOp {
  bool operator()(Operation op) const;
};
template <typename OpT, typename It>
using OpFilterIterator =
    llvm::mapped_iterator<llvm::filter_iterator<It, IsOp<OpT>>, CastToOp<OpT>,
                          OpT>;

// Iterates over the operations of a block or the blocks of a region.
template <typename T, typename ImplT, bool IsReverse>
class ListIterator
    : public llvm::iterator_facade_base<ListIterator<T, ImplT, IsReverse>,
                                        std::bidirectional_iterator_tag, T,
                                        std::ptrdiff_t, ArrowProxy<T>, T> {
  friend class cir::Block;
  friend class cir::Region;
  using Node = ListNode<ImplT>;
  Node *node = nullptr;
  void move(bool forward) {
    node = (forward ? node->next : node->prev).getNonNull();
  }
  explicit ListIterator(Node *node) : node(node) {}

public:
  ListIterator() = default;
  explicit ListIterator(T element) : node(element.getImpl()) {}
  T operator*() const { return T(static_cast<ImplT *>(node)); }
  ArrowProxy<T> operator->() const { return {**this}; }
  ListIterator &operator++() {
    move(!IsReverse);
    return *this;
  }
  ListIterator &operator--() {
    move(IsReverse);
    return *this;
  }
  using ListIterator::iterator_facade_base::operator++;
  using ListIterator::iterator_facade_base::operator--;
  bool operator==(const ListIterator &o) const { return node == o.node; }
};
template <bool IsReverse>
using OpIterator = ListIterator<Operation, OperationImpl, IsReverse>;
using BlockIterator = ListIterator<Block, BlockImpl, false>;
} // namespace detail

// A list of operations, which it owns, and arguments.
class Block : public detail::Handle<detail::BlockImpl> {
public:
  using Handle::Handle;
  // Not in a region.
  static Block create(Context *ctx) {
    return Block(new (ctx) detail::BlockImpl);
  }

  operator const Tables &() const { return getTablesOf(impl); }
  inline Region getParent() const;
  Operation getParentOp() const;
  detail::BlockIterator getIterator() const {
    return detail::BlockIterator(*this);
  }
  // Null at the end of the region.
  Block getPrevNode() const;
  Block getNextNode() const;
  bool isEntryBlock() const;
  void insertBefore(Block block) const;
  void insertAfter(Block block) const;
  void moveBefore(Block block) const;
  void moveBefore(Region region, detail::BlockIterator where) const;
  void erase() const;
  void destroy() const { delete impl; }

  // Unique among the blocks of the region, which assigns it.
  unsigned getNumber() const { return impl->number; }

  using BlockArgListType = MutableArrayRef<BlockArgument>;
  using args_iterator = BlockArgListType::iterator;
  BlockArgListType getArguments() const { return impl->getArguments(); }
  TypeRange getArgumentTypes() const { return {*this, getArguments()}; }
  args_iterator args_begin() const { return getArguments().begin(); }
  args_iterator args_end() const { return getArguments().end(); }
  bool args_empty() const { return getArguments().empty(); }
  BlockArgument addArgument(Type type, Location loc) const;
  iterator_range<args_iterator> addArguments(TypeRange types,
                                             ArrayRef<Location> locs) const;
  BlockArgument insertArgument(unsigned index, Type type, Location loc) const;
  void eraseArgument(unsigned index) const;
  void eraseArguments(unsigned start, unsigned num) const;
  void eraseArguments(const BitVector &eraseIndices) const;
  void eraseArguments(function_ref<bool(BlockArgument)> shouldEraseFn) const;
  unsigned getNumArguments() const { return getArguments().size(); }
  BlockArgument getArgument(unsigned i) const { return getArguments()[i]; }

  using iterator = detail::OpIterator<false>;
  using reverse_iterator = detail::OpIterator<true>;
  iterator begin() const { return ++end(); }
  iterator end() const { return iterator(getOpList()); }
  reverse_iterator rbegin() const { return ++rend(); }
  reverse_iterator rend() const { return reverse_iterator(getOpList()); }
  bool empty() const { return getOpList()->isEmpty(); }
  // Linear.
  size_t size() const { return std::distance(begin(), end()); }
  inline Operation front() const;
  inline Operation back() const;

  iterator insert(iterator where, Operation op) const;
  inline void push_back(Operation op) const;
  void remove(Operation op) const;
  iterator erase(iterator where) const;
  iterator erase(iterator first, iterator last) const {
    while (first != last)
      first = erase(first);
    return last;
  }
  void clear() const;
  // Moves operations of `other` before `where`.
  void splice(iterator where, Block other, iterator first, iterator last) const;
  void splice(iterator where, Block other, iterator op) const {
    splice(where, other, op, std::next(op));
  }
  void splice(iterator where, Block other) const {
    splice(where, other, other.begin(), other.end());
  }

  // The ancestor of `op` that is directly in this block, or null.
  Operation findAncestorOpInBlock(Operation op) const;
  void dropAllReferences() const;
  void dropAllDefinedValueUses() const;

  bool isOpOrderValid() const { return impl->parentValidOpOrder; }
  void invalidateOpOrder() const { impl->parentValidOpOrder = false; }
  void recomputeOpOrder() const;

  template <typename OpT>
  using op_iterator = detail::OpFilterIterator<OpT, iterator>;
  template <typename OpT> iterator_range<op_iterator<OpT>> getOps() const {
    auto r = llvm::make_filter_range(llvm::make_range(begin(), end()),
                                     detail::IsOp<OpT>());
    return {op_iterator<OpT>(r.begin(), detail::CastToOp<OpT>()),
            op_iterator<OpT>(r.end(), detail::CastToOp<OpT>())};
  }
  template <typename OpT> op_iterator<OpT> op_begin() const {
    return getOps<OpT>().begin();
  }
  template <typename OpT> op_iterator<OpT> op_end() const {
    return getOps<OpT>().end();
  }
  iterator_range<iterator> without_terminator() const {
    if (begin() == end())
      return {begin(), end()};
    return {begin(), mightHaveTerminator() ? std::prev(end()) : end()};
  }

  Operation getTerminator() const;
  bool mightHaveTerminator() const;

  using pred_iterator = PredecessorIterator;
  pred_iterator pred_begin() const { return pred_iterator(impl->firstPred); }
  pred_iterator pred_end() const { return pred_iterator(); }
  iterator_range<pred_iterator> getPredecessors() const {
    return {pred_begin(), pred_end()};
  }
  bool hasNoPredecessors() const { return !impl->firstPred; }
  bool hasNoSuccessors() const { return succ_empty(); }
  bool use_empty() const { return !impl->firstPred; }
  // The predecessor if there is exactly one CFG edge to this block.
  Block getSinglePredecessor() const;
  // The predecessor if all CFG edges to this block come from it.
  Block getUniquePredecessor() const;
  void replaceAllUsesWith(Block newBlock) const;

  unsigned getNumSuccessors() const;
  Block getSuccessor(unsigned i) const;
  using succ_iterator = SuccessorRange::iterator;
  succ_iterator succ_begin() const { return getSuccessors().begin(); }
  succ_iterator succ_end() const { return getSuccessors().end(); }
  bool succ_empty() const { return getSuccessors().empty(); }
  SuccessorRange getSuccessors() const { return SuccessorRange(*this); }

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback) const;

  Block splitBlock(iterator splitBefore) const;
  Block splitBlock(Operation splitBefore) const;

  void print(raw_ostream &os) const;
  void dump() const;
  void printAsOperand(raw_ostream &os, bool printType = true) const;

private:
  detail::ListNode<detail::OperationImpl> *getOpList() const { return impl; }
};

inline Block BlockOperand::get() const { return Block(block.get()); }
inline Block SuccessorRange::get(size_t i) const { return base[i].get(); }
inline Block BlockArgument::getOwner(const Tables &t) const {
  assert(isArgument(t) && "not a block argument");
  return Block(t.get<detail::BlockImpl>(getImpl(t).def));
}
inline unsigned BlockArgument::getArgNumber(const Tables &t) const {
  return llvm::find(getOwner(t).getArguments(), *this) -
         getOwner(t).args_begin();
}
inline Location BlockArgument::getLoc(const Tables &t) const {
  return Location(t.getContext(),
                  getOwner(t).getImpl()->getArgumentLocs()[getArgNumber(t)]);
}
inline void BlockArgument::setLoc(const Tables &t, Location loc) {
  getOwner(t).getImpl()->getArgumentLocs()[getArgNumber(t)] = loc.getRaw();
}
raw_ostream &operator<<(raw_ostream &os, Block block);

inline void BlockOperand::insert(detail::BlockImpl *b) {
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
inline void BlockOperand::set(Block b) {
  noteChange();
  remove();
  insert(b.getImpl());
}

//===----------------------------------------------------------------------===//
// Region
//===----------------------------------------------------------------------===//

// A list of blocks, which it owns.
class Region : public detail::Handle<detail::RegionImpl> {
public:
  using Handle::Handle;
  // Not in an operation, but the second one looks to be in `parent`.
  static Region create(Context *ctx);
  static Region create(Operation parent);
  void destroy() const { delete impl; }

  inline operator const Tables &() const;
  Context *getContext() const;
  Location getLoc() const;

  using iterator = detail::BlockIterator;
  Block emplaceBlock(Context *ctx) const {
    push_back(Block::create(ctx));
    return back();
  }
  iterator begin() const { return ++end(); }
  iterator end() const { return iterator(impl); }
  bool empty() const { return impl->isEmpty(); }
  // Linear.
  size_t size() const { return std::distance(begin(), end()); }
  void insert(iterator where, Block block) const;
  void push_back(Block block) const { insert(end(), block); }
  void push_front(Block block) const { insert(begin(), block); }
  Block back() const { return *--end(); }
  Block front() const { return *begin(); }
  bool hasOneBlock() const { return !empty() && std::next(begin()) == end(); }
  void erase(iterator first, iterator last) const;
  void clear() const { erase(begin(), end()); }
  // Moves blocks of `other` before `where`.
  void splice(iterator where, Region other, iterator first,
              iterator last) const;
  void splice(iterator where, Region other) const {
    splice(where, other, other.begin(), other.end());
  }
  // The block numbers are less than this.
  unsigned getMaxBlockNumber() const { return impl->nextBlockNumber; }

  using BlockArgListType = MutableArrayRef<BlockArgument>;
  using args_iterator = BlockArgListType::iterator;
  BlockArgListType getArguments() const {
    return empty() ? BlockArgListType() : front().getArguments();
  }
  TypeRange getArgumentTypes() const {
    return empty() ? TypeRange() : front().getArgumentTypes();
  }
  args_iterator args_begin() const { return getArguments().begin(); }
  args_iterator args_end() const { return getArguments().end(); }
  bool args_empty() const { return getArguments().empty(); }
  BlockArgument addArgument(Type type, Location loc) const {
    return front().addArgument(type, loc);
  }
  auto addArguments(TypeRange types, ArrayRef<Location> locs) const {
    return front().addArguments(types, locs);
  }
  BlockArgument insertArgument(unsigned index, Type type, Location loc) const {
    return front().insertArgument(index, type, loc);
  }
  void eraseArgument(unsigned index) const { front().eraseArgument(index); }
  unsigned getNumArguments() const { return getArguments().size(); }
  BlockArgument getArgument(unsigned i) const { return getArguments()[i]; }

  // The operations directly in the blocks of this region.
  class OpIterator
      : public llvm::iterator_facade_base<
            OpIterator, std::forward_iterator_tag, Operation, std::ptrdiff_t,
            detail::ArrowProxy<Operation>, Operation> {
    Region::iterator block, blockEnd;
    Block::iterator op;
    void skipOverBlocksWithNoOps() {
      while (block != blockEnd && op == (*block).end())
        if (++block != blockEnd)
          op = (*block).begin();
    }

  public:
    OpIterator(Region::iterator block, Region::iterator blockEnd)
        : block(block), blockEnd(blockEnd) {
      if (block != blockEnd) {
        op = (*block).begin();
        skipOverBlocksWithNoOps();
      }
    }
    inline Operation operator*() const;
    inline detail::ArrowProxy<Operation> operator->() const;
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
  iterator_range<OpIterator> getOps() const {
    return {OpIterator(begin(), end()), OpIterator(end(), end())};
  }
  template <typename OpT>
  using op_iterator = detail::OpFilterIterator<OpT, OpIterator>;
  template <typename OpT> iterator_range<op_iterator<OpT>> getOps() const {
    auto r = llvm::make_filter_range(getOps(), detail::IsOp<OpT>());
    return {op_iterator<OpT>(r.begin(), detail::CastToOp<OpT>()),
            op_iterator<OpT>(r.end(), detail::CastToOp<OpT>())};
  }
  template <typename OpT> op_iterator<OpT> op_begin() const {
    return getOps<OpT>().begin();
  }

  Region getParentRegion() const;
  inline Operation getParentOp() const;
  template <typename ParentT> ParentT getParentOfType() const;
  unsigned getRegionNumber() const;
  bool isProperAncestor(Region other) const;
  bool isAncestor(Region other) const {
    return *this == other || isProperAncestor(other);
  }
  Block findAncestorBlockInRegion(Block block) const;
  Operation findAncestorOpInRegion(Operation op) const;

  void cloneInto(Region dest, IRMapping &mapper) const;
  void cloneInto(Region dest, iterator destPos, IRMapping &mapper) const;
  void takeBody(Region other) const {
    dropAllReferences();
    clear();
    splice(end(), other);
  }
  void dropAllReferences() const;

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback) const;
};
inline Region Block::getParent() const { return Region(impl->parent); }

// The regions of an operation.
class RegionRange : public detail::IndexedRange<RegionRange, Region> {
  friend class detail::IndexedRange<RegionRange, Region>;
  detail::RegionImpl *base;
  Region get(size_t i) const { return Region(base + i); }
  RegionRange offset(size_t n) const { return {base + n, count - n}; }

public:
  RegionRange(detail::RegionImpl *base, size_t n)
      : IndexedRange(n), base(base) {}
};

// Owns an operation, block or region that is not in the IR.
template <typename T> class Owning {
public:
  Owning() = default;
  explicit Owning(T t) : t(t) {}
  Owning(Owning &&o) : t(o.release()) {}
  Owning &operator=(Owning &&o) {
    std::swap(t, o.t);
    return *this;
  }
  ~Owning() {
    if (t)
      t.destroy();
  }
  explicit operator bool() const { return bool(t); }
  T get() const { return t; }
  T operator*() const { return t; }
  T *operator->() { return &t; }
  T release() { return std::exchange(t, T()); }

private:
  T t;
};
template <typename T> Owning(T) -> Owning<T>;

//===----------------------------------------------------------------------===//
// Operation
//===----------------------------------------------------------------------===//

namespace detail {
// Walks everything nested in `op` and, unless `skipSelf`, `op`.
WalkResult walkOps(Operation op, function_ref<WalkResult(Operation)> fn,
                   WalkOrder order);
WalkResult walkOps(Region region, function_ref<WalkResult(Operation)> fn,
                   WalkOrder order);
WalkResult walkOps(Block block, function_ref<WalkResult(Operation)> fn,
                   WalkOrder order);
WalkResult walkBlocks(Operation op, function_ref<WalkResult(Block)> fn,
                      WalkOrder order);
WalkResult walkRegions(Operation op, function_ref<WalkResult(Region)> fn,
                       WalkOrder order);

template <WalkOrder Order, typename RootT, typename FnT>
auto walk(RootT root, FnT &&callback);
} // namespace detail

class Operation : public detail::Handle<detail::OperationImpl> {
public:
  using Handle::Handle;
  // Creates a detached operation. Null `fieldData` stands for the default
  // values of the fields, and a null region for an empty one.
  static Operation create(Location location, const OpInfo &info,
                          ArrayRef<Type> resultTypes, ArrayRef<Value> operands,
                          const uint64_t *fieldData = nullptr,
                          BlockRange successors = {},
                          MutableArrayRef<Owning<Region>> regions = {},
                          DictionaryAttr attributes = {});

  operator const Tables &() const { return getTablesOf(impl); }
  // The position in the table of operations.
  unsigned getId() const { return Arena::getIndex(impl, Arena::Ops); }
  // Calls `fn` for the operations of `ctx`, attached or not, in no particular
  // order. This is much faster than a walk. `fn` may not create operations.
  template <typename FnT> static void forEachIn(Context *ctx, FnT fn) {
    using Impl = detail::OperationImpl;
    auto *end = static_cast<Impl *>(ctx->arena.getEnd(Arena::Ops));
    for (auto *op = static_cast<Impl *>(ctx->arena.getBegin(Arena::Ops));
         op != end; ++op)
      if (op->kind != FreeKind)
        fn(Operation(op));
  }
  StringRef getName() const { return getInfo().name; }
  const OpInfo &getInfo() const {
    assert(impl->kind != FreeKind && "the operation is erased");
    return *opInfos[impl->kind];
  }
  unsigned getKind() const { return impl->kind; }

  Block::iterator getIterator() const { return Block::iterator(*this); }
  // Null at the end of the block.
  Operation getPrevNode() const {
    return *this == getBlock().front() ? Operation()
                                       : *std::prev(getIterator());
  }
  Operation getNextNode() const {
    return *this == getBlock().back() ? Operation() : *std::next(getIterator());
  }

  void erase() const;
  void remove() const;
  void destroy() const;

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
  Operation clone(IRMapping &mapper,
                  CloneOptions options = CloneOptions::all()) const;
  Operation clone(CloneOptions options = CloneOptions::all()) const;
  Operation cloneWithoutRegions(IRMapping &mapper) const;
  Operation cloneWithoutRegions() const;

  Block getBlock() const { return Block(impl->block.get()); }
  Block getParent() const { return getBlock(); }
  Context *getContext() const { return getContextOf(impl); }
  Location getLoc() const { return Location(getContext(), impl->location); }
  void setLoc(Location loc) const { impl->location = loc.getRaw(); }
  Region getParentRegion() const {
    Block block = getBlock();
    return block ? block.getParent() : Region();
  }
  Operation getParentOp() const {
    Block block = getBlock();
    return block ? block.getParentOp() : Operation();
  }
  template <typename... OpTys> auto getParentOfType() const {
    using ResultT =
        std::conditional_t<sizeof...(OpTys) == 1,
                           std::tuple_element_t<0, std::tuple<OpTys...>>,
                           Operation>;
    Operation op = *this;
    while ((op = op.getParentOp()))
      if (llvm::isa<OpTys...>(op))
        return llvm::cast<ResultT>(op);
    return ResultT();
  }
  bool isProperAncestor(Operation other) const;
  bool isAncestor(Operation other) const {
    return *this == other || isProperAncestor(other);
  }

  void replaceUsesOfWith(Value from, Value to) const;
  // Replaces the uses of the results with `moveUsesTo`, and erases the
  // operation.
  void replaceWith(ValueRange values) const;
  template <typename ValuesT> void replaceAllUsesWith(ValuesT &&values) const {
    getResults().replaceAllUsesWith(*this, std::forward<ValuesT>(values));
  }
  void dropAllReferences() const;
  void dropAllDefinedValueUses() const {
    dropAllUses();
    for (Region region : getRegions())
      for (Block b : region)
        b.dropAllDefinedValueUses();
  }
  void dropAllUses() const {
    for (OpResult r : getResults())
      r.dropAllUses(*this);
  }

  void moveBefore(Operation existingOp) const;
  void moveBefore(Block block, Block::iterator iterator) const;
  void moveAfter(Operation existingOp) const;
  void moveAfter(Block block, Block::iterator iterator) const;
  bool isBeforeInBlock(Operation other) const;

  void print(raw_ostream &os, const OpPrintingFlags &flags) const;
  void print(raw_ostream &os) const;
  void print(raw_ostream &os, AsmState &state) const;
  void dump() const;

  unsigned getNumOperands() const { return impl->numOperands; }
  Value getOperand(unsigned idx = 0) const { return getOpOperand(idx).get(); }
  void setOperand(unsigned idx, Value value) const {
    getOpOperand(idx).set(value);
  }
  void setOperands(ValueRange operands) const;
  void setOperands(unsigned start, unsigned length, ValueRange operands) const;
  void insertOperands(unsigned index, ValueRange operands) const {
    setOperands(index, 0, operands);
  }
  void eraseOperand(unsigned idx) const { eraseOperands(idx); }
  void eraseOperands(unsigned idx, unsigned length = 1) const {
    setOperands(idx, length, {});
  }
  using operand_range = OperandRange;
  using operand_iterator = OperandRange::iterator;
  operand_iterator operand_begin() const { return getOperands().begin(); }
  operand_iterator operand_end() const { return getOperands().end(); }
  OperandRange getOperands() const {
    return {impl->operands.get(), impl->numOperands};
  }
  MutableArrayRef<OpOperand> getOpOperands() const {
    return {impl->operands.get(), impl->numOperands};
  }
  OpOperand &getOpOperand(unsigned idx) const {
    assert(idx < impl->numOperands && "invalid operand index");
    return impl->operands.getNonNull()[idx];
  }
  TypeRange getOperandTypes() const { return getOperands().getTypes(*this); }

  unsigned getNumResults() const { return impl->numResults; }
  OpResult getResult(unsigned idx = 0) const {
    assert(idx < impl->numResults && "invalid result index");
    return getResults()[idx];
  }
  OpResult getOpResult(unsigned idx) const { return getResult(idx); }
  using result_range = ResultRange;
  using result_iterator = ResultRange::iterator;
  ResultRange getResults() const {
    return {OpResult(impl->results.get()), impl->numResults};
  }
  ResultRange getOpResults() const { return getResults(); }
  result_iterator result_begin() const { return getResults().begin(); }
  result_iterator result_end() const { return getResults().end(); }
  TypeRange getResultTypes() const { return getResults().getTypes(*this); }

  // Named attributes that are not fields of the op. The accessors that take a
  // key or a name also reach the fields.
  DictionaryAttr getAttrs() const;
  void setAttrs(DictionaryAttr newAttrs) const;
  template <typename T> T getAttr(AttrKey<T> key) const {
    return llvm::cast_or_null<T>(lookupAttr(key.name));
  }
  template <typename T> bool hasAttr(AttrKey<T> key) const {
    return bool(lookupAttr(key.name));
  }
  template <typename T>
  void setAttr(AttrKey<T> key, llvm::type_identity_t<T> value) const {
    setAttr(getContext()->getLiteral(key.name), value);
  }
  void setAttr(AttrKey<UnitAttr> key) const {
    setAttr(key, UnitAttr::get(getContext()));
  }
  template <typename T> T removeAttr(AttrKey<T> key) const {
    return llvm::cast_or_null<T>(eraseAttr(key.name));
  }
  // For a name that is not known at compile time.
  Attribute getAttr(StringAttr name) const {
    return lookupAttr(name.getValue());
  }
  bool hasAttr(StringAttr name) const { return bool(getAttr(name)); }
  void setAttr(StringAttr name, Attribute value) const;
  Attribute removeAttr(StringAttr name) const {
    return eraseAttr(name.getValue());
  }
  // Sets each of `newAttrs`, but uniques only the resulting dictionary.
  void addAttrs(ArrayRef<NamedAttribute> newAttrs) const;

  // Needed after a change that is not made by a member function.
  void noteChange() const { ++getContext()->numChanges; }

  // The packed fields. Use the setters to change one.
  uint64_t *getFieldData() const { return impl->fields.get(); }
  // The value of any field as FieldInfo describes it.
  uint64_t getFieldValue(FieldPos pos) const {
    return pos.get(getFieldData(), Arena::getStart(impl));
  }
  uint64_t getFieldValue(unsigned i) const {
    return getFieldValue(getInfo().fields[i].pos);
  }
  void setFieldValue(FieldPos pos, uint64_t value) const {
    noteChange();
    pos.set(getFieldData(), value);
  }
  void setFieldValue(unsigned i, uint64_t value) const {
    setFieldValue(getInfo().fields[i].pos, value);
  }
  // `other` must be of the same kind.
  void copyFieldsFrom(Operation other) const {
    assert(getKind() == other.getKind() && "the fields differ");
    noteChange();
    std::copy_n(other.getFieldData(), getInfo().numFieldWords, getFieldData());
  }

  template <typename T> T getNodeField(FieldPos pos) const {
    return T(
        reinterpret_cast<const typename T::ImplType *>(getFieldValue(pos)));
  }
  template <typename T> T getNodeField(unsigned i) const {
    return getNodeField<T>(getInfo().fields[i].pos);
  }
  void setNodeField(FieldPos pos, Attribute node) const {
    setFieldValue(pos, reinterpret_cast<uint64_t>(node.getAsOpaquePointer()));
  }
  void setNodeField(unsigned i, Attribute node) const {
    setNodeField(getInfo().fields[i].pos, node);
  }
  template <typename T> T getField(FieldPos pos) const {
    return T(getFieldValue(pos));
  }
  template <typename T> void setField(FieldPos pos, T value) const {
    setFieldValue(pos, uint64_t(value));
  }
  template <typename T> std::optional<T> getOptionalField(FieldPos pos) const {
    uint64_t v = getFieldValue(pos);
    return v == FieldInfo::Absent ? std::nullopt : std::optional<T>(T(v));
  }
  template <typename T>
  void setOptionalField(FieldPos pos, std::optional<T> v) const {
    setFieldValue(pos, v ? uint64_t(*v) : FieldInfo::Absent);
  }

  unsigned getNumRegions() const { return impl->getCounts().regions; }
  RegionRange getRegions() const {
    MutableArrayRef<detail::RegionImpl> regions = impl->getRegions();
    return {regions.data(), regions.size()};
  }
  Region getRegion(unsigned index = 0) const { return getRegions()[index]; }

  MutableArrayRef<BlockOperand> getBlockOperands() const {
    return impl->getSuccessors();
  }
  using succ_iterator = SuccessorRange::iterator;
  succ_iterator successor_begin() const { return getSuccessors().begin(); }
  succ_iterator successor_end() const { return getSuccessors().end(); }
  SuccessorRange getSuccessors() const {
    MutableArrayRef<BlockOperand> successors = impl->getSuccessors();
    return {successors.data(), successors.size()};
  }
  bool hasSuccessors() const { return getNumSuccessors() != 0; }
  unsigned getNumSuccessors() const { return impl->getCounts().successors; }
  Block getSuccessor(unsigned index) const {
    return getBlockOperands()[index].get();
  }
  void setSuccessor(Block b, unsigned index) const {
    getBlockOperands()[index].set(b);
  }

  LogicalResult fold(ArrayRef<Attribute> operands,
                     SmallVectorImpl<OpFoldResult> &results) const;
  // Uses the constant operands as attributes.
  LogicalResult fold(SmallVectorImpl<OpFoldResult> &results) const;

  bool hasTrait(OpTrait t) const { return getInfo().hasTrait(t); }

  template <WalkOrder Order = WalkOrder::PostOrder, typename FnT>
  auto walk(FnT &&callback) const {
    return detail::walk<Order>(*this, std::forward<FnT>(callback));
  }

  bool use_empty() const { return getResults().use_empty(*this); }

  InFlightDiagnostic emitOpError(const Twine &message = {}) const;
  InFlightDiagnostic emitError(const Twine &message = {}) const;
  InFlightDiagnostic emitWarning(const Twine &message = {}) const;
  InFlightDiagnostic emitRemark(const Twine &message = {}) const;

private:
  Attribute lookupAttr(StringRef name) const;
  Attribute eraseAttr(StringRef name) const;
};
raw_ostream &operator<<(raw_ostream &os, Operation op);

inline Operation Region::OpIterator::operator*() const { return *op; }
inline detail::ArrowProxy<Operation> Region::OpIterator::operator->() const {
  return {*op};
}
inline Operation Block::front() const { return *begin(); }
inline Operation Block::back() const { return *rbegin(); }
inline void Block::push_back(Operation op) const { insert(end(), op); }
inline Operation Region::getParentOp() const {
  return Operation(impl->container);
}
inline Region::operator const Tables &() const { return getParentOp(); }

inline Operation Value::getDefiningOp(const Tables &t) const {
  const detail::ValueImpl &impl = getImpl(t);
  return Operation(impl.isArgument() ? nullptr
                                     : t.get<detail::OperationImpl>(impl.def));
}
template <typename OpTy> OpTy Value::getDefiningOp(const Tables &t) const {
  return llvm::dyn_cast_or_null<OpTy>(getDefiningOp(t));
}
inline Operation OpResult::getOwner(const Tables &t) const {
  return getDefiningOp(t);
}
inline unsigned OpResult::getResultNumber(const Tables &t) const {
  return &getImpl(t) - getOwner(t).getImpl()->results.get();
}

inline Operation OpOperand::getOwner() const {
  return Operation(getHeader()->owner.getNonNull());
}
inline void OpOperand::set(Value v) {
  const Tables &t = getTablesOf(this);
  ++t.getContext()->numChanges;
  if (Value old = get())
    --old.getImpl(t).numUses;
  raw = v.getRawEncoding();
  if (v)
    ++v.getImpl(t).numUses;
}
inline Operation BlockOperand::getOwner() const {
  return Operation(owner.getNonNull());
}
inline void BlockOperand::noteChange() { getOwner().noteChange(); }
inline unsigned BlockOperand::getOperandNumber() const {
  return this - getOwner().getBlockOperands().data();
}
inline unsigned OperandRange::getBeginOperandIndex() const {
  return base->getOperandNumber();
}
inline Block PredecessorIterator::operator*() const {
  return use->getOwner().getBlock();
}
namespace detail {
template <typename OpT> OpT CastToOp<OpT>::operator()(Operation op) const {
  return llvm::cast<OpT>(op);
}
template <typename OpT> bool IsOp<OpT>::operator()(Operation op) const {
  return llvm::isa<OpT>(op);
}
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
auto walk(RootT root, FnT &&callback) {
  using ArgT = std::decay_t<
      typename llvm::function_traits<std::decay_t<FnT>>::template arg_t<0>>;
  using RetT = std::invoke_result_t<FnT, ArgT>;
  auto run = [&]() -> WalkResult {
    if constexpr (std::is_same_v<ArgT, Block>)
      return walkBlocks(
          root, [&](Block b) { return invokeWalk<RetT>(callback, b); }, Order);
    else if constexpr (std::is_same_v<ArgT, Region>)
      return walkRegions(
          root, [&](Region r) { return invokeWalk<RetT>(callback, r); }, Order);
    else if constexpr (std::is_same_v<ArgT, Operation>)
      return walkOps(
          root, [&](Operation op) { return invokeWalk<RetT>(callback, op); },
          Order);
    else
      return walkOps(
          root,
          [&](Operation op) -> WalkResult {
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
template <WalkOrder Order, typename FnT>
auto Block::walk(FnT &&callback) const {
  return detail::walk<Order>(*this, std::forward<FnT>(callback));
}
template <WalkOrder Order, typename FnT>
auto Region::walk(FnT &&callback) const {
  return detail::walk<Order>(*this, std::forward<FnT>(callback));
}
template <typename ParentT> ParentT Region::getParentOfType() const {
  Region region = *this;
  do {
    if (auto parent = llvm::dyn_cast_or_null<ParentT>(region.getParentOp()))
      return parent;
  } while ((region = region.getParentRegion()));
  return ParentT();
}

// A segment of the operands of an operation that can be replaced. Keeps the
// operand segment sizes up to date.
class MutableOperandRange {
public:
  MutableOperandRange(Operation owner, unsigned start, unsigned length,
                      int segment = -1)
      : owner(owner), start(start), length(length), segment(segment) {}
  MutableOperandRange(Operation owner)
      : MutableOperandRange(owner, 0, owner.getNumOperands()) {}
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
    return owner.getOperands().slice(start, length);
  }
  operator MutableArrayRef<OpOperand>() const {
    return owner.getOpOperands().slice(start, length);
  }
  Operation getOwner() const { return owner; }
  OpOperand &operator[](unsigned i) const {
    return owner.getOpOperand(start + i);
  }
  OpOperand *begin() const { return owner.getOpOperands().data() + start; }
  OpOperand *end() const { return begin() + length; }

private:
  void updateLength(unsigned newLength);
  friend class MutableOperandRangeRange;
  Operation owner;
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
    return operands.owner.getNodeField<DenseI32ArrayAttr>(field).asArrayRef();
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
  void dump(const Tables &t) const;
};

//===----------------------------------------------------------------------===//
// OpState and interfaces
//===----------------------------------------------------------------------===//

// The base of op classes.
class OpState : public Operation {
public:
  OpState(std::nullptr_t = nullptr) {}
  explicit OpState(Operation op) : Operation(op) {}
  // For the members of Operation that those of the op class hide.
  const Operation *operator->() const { return this; }
};

// The base of op interface classes. `ConcreteT::interfaceBit` numbers it.
template <typename ConcreteT> class OpInterface : public OpState {
public:
  OpInterface(std::nullptr_t = nullptr) {}
  explicit OpInterface(Operation op) : OpState(op) {}
  // Implicit from an op class that implements the interface. `T` delays the
  // lookup of interfaceBit until ConcreteT is complete.
  template <
      typename OpT, typename T = ConcreteT,
      std::enable_if_t<std::is_base_of_v<OpState, OpT> &&
                       (OpT::interfaceMask >> T::interfaceBit & 1)> * = nullptr>
  OpInterface(OpT op) : OpState(op) {}
  static bool classof(Operation op) {
    return op.getInfo().hasInterface(ConcreteT::interfaceBit);
  }
};

} // namespace cir

//===----------------------------------------------------------------------===//
// Casting and hashing
//===----------------------------------------------------------------------===//

namespace llvm {
// From an operation, op class or interface.
template <typename To, typename From>
struct CastInfo<To, From,
                std::enable_if_t<std::is_base_of_v<cir::Operation,
                                                   std::remove_const_t<From>>>>
    : NullableValueCastFailed<To>,
      DefaultDoCastIfPossible<To, From, CastInfo<To, From>> {
  static bool isPossible(cir::Operation op) {
    if constexpr (std::is_base_of_v<To, std::remove_const_t<From>>)
      return true;
    else
      return To::classof(op);
  }
  static To doCast(cir::Operation op) { return To(op); }
};
template <typename To, typename From>
struct CastInfo<
    To, From,
    std::enable_if_t<std::is_base_of_v<cir::Value, std::remove_const_t<From>>>>
    : NullableValueCastFailed<To>,
      DefaultDoCastIfPossible<To, From, CastInfo<To, From>> {
  // Other casts need the tables: Value::getAsArgument().
  static_assert(std::is_base_of_v<To, std::remove_const_t<From>>);
  static bool isPossible(cir::Value) { return true; }
  static To doCast(cir::Value v) { return To(v); }
};

template <typename T>
struct DenseMapInfo<T, std::enable_if_t<std::is_base_of_v<cir::Value, T> ||
                                        std::is_base_of_v<cir::Operation, T> ||
                                        std::is_same_v<cir::Block, T> ||
                                        std::is_same_v<cir::Region, T>>> {
  static unsigned getHashValue(T v) {
    if constexpr (std::is_base_of_v<cir::Value, T>)
      return DenseMapInfo<uint32_t>::getHashValue(v.getRawEncoding());
    else
      return DenseMapInfo<const void *>::getHashValue(v.getAsOpaquePointer());
  }
  static bool isEqual(T a, T b) { return a == b; }
};
template <typename T> struct HandlePointerTraits {
  static constexpr int NumLowBitsAvailable =
      ConstantLog2<alignof(typename T::ImplType)>();
  static void *getAsVoidPointer(T t) { return t.getImpl(); }
  static T getFromVoidPointer(const void *p) {
    return T(const_cast<typename T::ImplType *>(
        static_cast<const typename T::ImplType *>(p)));
  }
};
template <>
struct PointerLikeTypeTraits<cir::Operation>
    : HandlePointerTraits<cir::Operation> {};
template <>
struct PointerLikeTypeTraits<cir::Block> : HandlePointerTraits<cir::Block> {};
template <>
struct PointerLikeTypeTraits<cir::Region> : HandlePointerTraits<cir::Region> {};
template <> struct PointerLikeTypeTraits<cir::Value> {
  static constexpr int NumLowBitsAvailable = 3;
  static void *getAsVoidPointer(cir::Value v) {
    return reinterpret_cast<void *>(uintptr_t(v.getRawEncoding())
                                    << NumLowBitsAvailable);
  }
  static cir::Value getFromVoidPointer(void *p) {
    return cir::Value::getFromRawEncoding(reinterpret_cast<uintptr_t>(p) >>
                                          NumLowBitsAvailable);
  }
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
