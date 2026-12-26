//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Operation.h"
#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/IRMapping.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/Interfaces/CIROpInterfaces.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Fields
//===----------------------------------------------------------------------===//

Attribute cir::getFieldAsAttr(Operation op, unsigned field) {
  const FieldInfo &f = op.getInfo().fields[field];
  Context *ctx = op.getContext();
  uint64_t value = op.getFieldValue(f.pos);
  switch (f.kind) {
  case FieldInfo::Bool:
    return value ? UnitAttr::get(ctx) : UnitAttr();
  case FieldInfo::Node:
    return Attribute(reinterpret_cast<const AttributeStorage *>(value));
  case FieldInfo::Segments:
    return DenseI32ArrayAttr::get(
        ctx, ArrayRef(op.getInfo().getOperandSegments(op.getFieldData()),
                      op.getInfo().operands.size()));
  default:
    break;
  }
  if (f.optional && value == FieldInfo::Absent)
    return {};
  if (f.kind == FieldInfo::Enum)
    return f.enumInfo->toAttr(value, ctx);
  if (f.kind == FieldInfo::F64)
    return F64Attr::get(ctx, llvm::bit_cast<double>(value));
  auto type = IntegerType::get(ctx, f.width,
                               IntegerType::SignednessSemantics(f.signedness));
  return IntegerAttr::get(type, int64_t(value));
}

LogicalResult cir::setFieldFromAttr(const OpInfo &info, unsigned field,
                                    uint64_t *fieldData, Attribute attr) {
  const FieldInfo &f = info.fields[field];
  auto set = [&](uint64_t value) { f.pos.set(fieldData, value); };
  switch (f.kind) {
  case FieldInfo::Bool: {
    auto value = llvm::dyn_cast<IntegerAttr>(attr);
    bool isBool =
        value && value.getType() == IntegerType::get(attr.getContext(), 1);
    set(!isBool || !value.getValue().isZero());
    return success(isBool || llvm::isa<UnitAttr>(attr));
  }
  case FieldInfo::Int: {
    auto i = llvm::dyn_cast<IntegerAttr>(attr);
    if (!i || i.getType() != IntegerType::get(attr.getContext(), f.width,
                                              IntegerType::SignednessSemantics(
                                                  f.signedness)))
      return failure();
    uint64_t value =
        f.signedness == IntegerType::Unsigned ? i.getUInt() : i.getInt();
    set(value);
    return success(value != FieldInfo::Absent);
  }
  case FieldInfo::Enum: {
    std::optional<uint64_t> value = f.enumInfo->fromAttr(attr);
    set(value.value_or(FieldInfo::Absent));
    return success(value.has_value());
  }
  case FieldInfo::F64: {
    auto d = llvm::dyn_cast<F64Attr>(attr);
    if (!d)
      return failure();
    uint64_t value = llvm::bit_cast<uint64_t>(d.getValue());
    set(value);
    return success(value != FieldInfo::Absent);
  }
  case FieldInfo::Node: {
    auto value = reinterpret_cast<uintptr_t>(attr.getAsOpaquePointer());
    set(value);
    return success(!f.check || f.check(value));
  }
  case FieldInfo::Segments: {
    auto sizes = llvm::dyn_cast<DenseI32ArrayAttr>(attr);
    if (!sizes || sizes.size() != int64_t(info.operands.size()))
      return failure();
    llvm::copy(sizes.asArrayRef(), info.getOperandSegments(fieldData));
    return success();
  }
  }
  llvm_unreachable("unknown field kind");
}

//===----------------------------------------------------------------------===//
// Value
//===----------------------------------------------------------------------===//

Location Value::getLoc(const Tables &t) const {
  if (Operation op = getDefiningOp(t))
    return op.getLoc();
  return BlockArgument(*this).getLoc(t);
}
void Value::setLoc(const Tables &t, Location loc) {
  if (Operation op = getDefiningOp(t))
    return op.setLoc(loc);
  BlockArgument(*this).setLoc(t, loc);
}
Block Value::getParentBlock(const Tables &t) const {
  if (Operation op = getDefiningOp(t))
    return op.getBlock();
  return BlockArgument(*this).getOwner(t);
}
Region Value::getParentRegion(const Tables &t) const {
  Block block = getParentBlock(t);
  return block ? block.getParent() : nullptr;
}

void Users::forEachUse(const Tables &t, Value value,
                       function_ref<void(OpOperand &)> fn) {
  unsigned remaining = value.getImpl(t).numUses;
  if (!remaining)
    return;
  Arena &arena = t.getContext()->arena;
  auto *begin = static_cast<OpOperand *>(arena.getBegin(Arena::Uses)),
       *end = static_cast<OpOperand *>(arena.getEnd(Arena::Uses));
  uint32_t key = value.getRawEncoding();
  auto search = [&](OpOperand *p, OpOperand *e) {
    constexpr unsigned width = 16;
    while (p != e) {
      unsigned n = std::min<size_t>(width, e - p), found = 0;
      for (unsigned i = 0; i != n; ++i)
        found |= p[i].raw == key;
      for (unsigned i = 0; found && i != n; ++i)
        if (p[i].raw == key) {
          fn(p[i]);
          if (!--remaining)
            return;
        }
      p += n;
    }
  };
  // The operations and their uses are mostly created in the same order.
  Operation def = value.getDefiningOp(t);
  OpOperand *start = def && def.getNumOperands() ? &def.getOpOperand(0) : begin;
  search(start, end);
  if (remaining)
    search(begin, start);
  assert(!remaining && "the number of uses is wrong");
}

void Value::dropAllUses(const Tables &t) {
  Users::forEachUse(t, *this, [](OpOperand &use) { use.drop(); });
}
void Value::replaceAllUsesWith(const Tables &t, Value newValue) {
  assert(newValue != *this && "cannot replace a value with itself");
  Users::forEachUse(t, *this, [&](OpOperand &use) { use.set(newValue); });
}

void Value::moveUsesTo(const Tables &t, Value to) { moveUsesTo(t, to, {}); }
void Value::moveUsesTo(const Tables &t, Value to,
                       ArrayRef<Operation> exceptions) {
  assert(to != *this && "cannot replace a value with itself");
  Operation op = getDefiningOp(t), toOp = to.getDefiningOp(t);
  if (!to.use_empty(t) || (op && op.getNumResults() != 1) ||
      (toOp && toOp.getNumResults() != 1)) {
    Users::forEachUse(t, *this, [&](OpOperand &use) {
      if (exceptions.empty() || !llvm::is_contained(exceptions, use.getOwner()))
        use.set(to);
    });
    return;
  }
  auto getArgument = [&](Value v) -> BlockArgument * {
    BlockArgument arg = v.getAsArgument(t);
    return arg ? &arg.getOwner(t).getArguments()[arg.getArgNumber(t)] : nullptr;
  };
  BlockArgument *arg = getArgument(*this), *toArg = getArgument(to);
  detail::ValueImpl &impl = getImpl(t), &toImpl = to.getImpl(t);
  if (op)
    op.getImpl()->results = &toImpl;
  else
    *arg = BlockArgument(to);
  if (toOp)
    toOp.getImpl()->results = &impl;
  else
    *toArg = BlockArgument(*this);
  std::swap(impl.def, toImpl.def);
  Type type = getType(t);
  setType(t, to.getType(t));
  to.setType(t, type);
  for (Operation exception : exceptions)
    exception.replaceUsesOfWith(*this, to);
}

//===----------------------------------------------------------------------===//
// Users
//===----------------------------------------------------------------------===//

static Operation getBody(Operation op) {
  while (Operation parent = op.getParentOp()) {
    if (isa<Module>(parent))
      break;
    op = parent;
  }
  return op;
}

SmallVector<OpOperand *, 4> Users::getUses(Value value,
                                           ArrayRef<Operation> exceptions) {
  SmallVector<OpOperand *, 4> result;
  unsigned expected = value.getImpl(tables).numUses;
  for (Operation op : exceptions)
    expected -= llvm::count(op.getOperands(), value);
  if (!expected)
    return result;
  Operation root = getBody(value.getParentBlock(tables).getParentOp());
  Body &body = bodies[root.getImpl()];
  auto add = [&](OpOperand *use) {
    if (use->get() == value && !llvm::is_contained(exceptions, use->getOwner()))
      result.push_back(use);
  };
  auto collect = [&] {
    result.clear();
    llvm::SmallSetVector<uint32_t, 4> ids;
    ids.insert(value.getId());
    for (unsigned i = 0; i != ids.size(); ++i) {
      uint32_t id = ids[i];
      for (auto *it = llvm::partition_point(
               body.uses, [&](auto &use) { return use.first < id; });
           it != body.uses.end() && it->first == id; ++it)
        add(it->second);
      if (auto it = body.changes.find(id); it != body.changes.end()) {
        ids.insert_range(it->second.replaced);
        llvm::for_each(it->second.added, add);
      }
    }
    // An added use may take the place of an old one.
    llvm::sort(result);
    result.erase(llvm::unique(result), result.end());
    return result.size() == expected;
  };
  if (!collect()) {
    body.uses.clear();
    body.changes.clear();
    root.walk([&](Operation op) {
      for (OpOperand &use : op.getOpOperands())
        if (use.get())
          body.uses.push_back({use.get().getId(), &use});
    });
    llvm::sort(body.uses);
    [[maybe_unused]] bool isComplete = collect();
    assert(isComplete && "the value has uses outside of its body");
  }
  return result;
}
SmallVector<OpOperand *, 4> Users::replaceAllUsesWith(Value from, Value to) {
  SmallVector<OpOperand *, 4> result = getUses(from);
  for (OpOperand *use : result)
    use->set(to);
  if (!result.empty())
    bodies[getBody(result.front()->getOwner()).getImpl()]
        .changes[to.getId()]
        .replaced.push_back(from.getId());
  return result;
}
void Users::add(Operation op) {
  if (!op.getNumOperands())
    return;
  auto body = bodies.find(getBody(op).getImpl());
  if (body == bodies.end())
    return;
  for (OpOperand &use : op.getOpOperands())
    if (use.get())
      body->second.changes[use.get().getId()].added.push_back(&use);
}
Operation Users::getOnlyUser(Value value) {
  assert(value.hasOneUse(tables) && "value does not have one use");
  return getUses(value).front()->getOwner();
}

void ResultRange::replaceAllUsesWith(const Tables &t, ValueRange values) {
  for (auto [from, to] : llvm::zip_equal(*this, values))
    from.replaceAllUsesWith(t, to);
}

void ResultRange::replaceAllUsesWith(const Tables &t, Operation op) {
  replaceAllUsesWith(t, ValueRange(op.getResults()));
}

SuccessorRange::SuccessorRange(Block block) : IndexedRange(0) {
  if (!block.empty() && block.getParent())
    *this = block.back().getSuccessors();
}
SuccessorRange::SuccessorRange(Operation term)
    : SuccessorRange(term.getSuccessors()) {}

//===----------------------------------------------------------------------===//
// Operation
//===----------------------------------------------------------------------===//

Operation Operation::create(Location location, const OpInfo &info,
                            ArrayRef<Type> resultTypes,
                            ArrayRef<Value> operands, const uint64_t *fieldData,
                            BlockRange successors,
                            MutableArrayRef<Owning<Region>> regions,
                            DictionaryAttr attributes) {
  assert(opInfos[info.kind] == &info && "op is not in the table");
  Context *ctx = location.getContext();
  ctx->noteCreated(info.kind);
  ++ctx->numChanges;
  bool isSymbol = info.hasInterface(SymbolOpInterface::interfaceBit);
  void *memory = isSymbol
                     ? ctx->allocateSymbol()
                     : ctx->allocateIn<detail::OperationImpl>(Arena::Ops, 1);
  auto *op = new (memory) detail::OperationImpl(location);
  size_t numResults = resultTypes.size(), numOperands = operands.size();
  op->kind = info.kind;
  op->hasNamedAttrs = false;
  op->numResults = numResults;
  op->hasCounts = !regions.empty() || !successors.empty();
  op->numOperands = numOperands;
  if (LLVM_UNLIKELY(op->numResults != numResults))
    llvm::report_fatal_error("too many results");
  if (attributes && !attributes.empty())
    Operation(op).setAttrs(attributes);

  if (numResults) {
    auto *result =
        ctx->allocateIn<detail::ValueImpl>(Arena::Values, numResults);
    op->results = result;
    for (Type type : resultTypes) {
      assert(type && "unexpected null result type");
      new (result++) detail::ValueImpl(type, op);
    }
  }

  detail::OperationImpl::Counts counts{uint32_t(regions.size()),
                                       uint32_t(successors.size())};
  size_t before = counts.getBytes();
  if (size_t bytes = before + info.numFieldWords * sizeof(uint64_t)) {
    auto *fields = reinterpret_cast<uint64_t *>(
        static_cast<char *>(isSymbol ? ctx->allocateForSymbol(bytes)
                                     : ctx->allocate(bytes)) +
        before);
    op->fields = fields;
    if (!fieldData)
      fieldData = info.initialFields;
    for (unsigned i = 0, e = info.numFieldWords; i != e; ++i)
      fields[i] = fieldData[i];
  }
  if (before) {
    *op->getCountsPtr() = counts;
    BlockOperand *successor = op->getSuccessors().data();
    for (Block block : successors)
      new (successor++) BlockOperand(op, block.getImpl());
    detail::RegionImpl *impl = op->getRegions().data();
    for (Owning<Region> &region : regions) {
      ::new (impl) detail::RegionImpl(op);
      if (region)
        Region(impl).takeBody(region.get());
      ++impl;
    }
  }

  if (numOperands) {
    op->allocateOperands(numOperands);
    OpOperand *operand = op->operands.getNonNull();
    for (Value value : operands) {
      if (value) {
        operand->raw = value.getRawEncoding();
        ++value.getImpl(ctx->arena.getTables()).numUses;
      }
      ++operand;
    }
  }
  return Operation(op);
}
void *Context::allocateSymbol() {
  using Impl = detail::OperationImpl;
  if (freeSymbols.empty()) {
    MutableArrayRef<Impl> ops = arena.allocatePages<Impl>(Arena::Ops);
    freeSymbols = {reinterpret_cast<char *>(ops.data()),
                   ops.size() * sizeof(Impl)};
  }
  void *op = freeSymbols.data();
  freeSymbols = freeSymbols.drop_front(sizeof(Impl));
  return op;
}

void detail::OperationImpl::allocateOperands(size_t n) {
  Context *ctx = getContextOf(this);
  OpOperand *header = nullptr;
  if (n < std::size(ctx->freeUses) && !ctx->freeUses[n].empty())
    header = static_cast<OpOperand *>(ctx->freeUses[n].pop_back_val());
  else // The memory is zero.
    header = static_cast<OpOperand *>(ctx->arena.allocate(
        (n + 1) * sizeof(OpOperand), alignof(OpOperand), Arena::Uses));
  header->owner = this;
  operands = header + 1;
}
// Free elements are null, so that a search for uses passes over them.
void detail::OperationImpl::deallocateOperands() {
  if (!operands)
    return;
  for (OpOperand &operand : Operation(this).getOpOperands())
    operand.set(Value());
  OpOperand *header = operands.get() - 1;
  Context *ctx = getContextOf(this);
  if (ctx->reusesMemory && numOperands < std::size(ctx->freeUses))
    ctx->freeUses[numOperands].push_back(header);
  operands = nullptr;
}

detail::OperationImpl::~OperationImpl() {
  assert(!block && "operation destroyed but still in a block");
  Operation op(this);
  for (Region region : op.getRegions())
    region.getImpl()->~RegionImpl();
  for (BlockOperand &successor : op.getBlockOperands())
    successor.~BlockOperand();
  deallocateOperands();
#ifndef NDEBUG
  for (OpResult r : op.getResults()) {
    assert(r.use_empty(op) && "operation destroyed but still has uses");
    r.getImpl(op).def = 0;
  }
#endif
  Context *ctx = op.getContext();
  if (hasNamedAttrs)
    ctx->namedAttrs.erase(this);
  ctx->deallocateIn(Arena::Values, results.get(), numResults);
  if (fields) {
    size_t before = getCounts().getBytes();
    ctx->deallocate(reinterpret_cast<char *>(fields.get()) - before,
                    before + op.getInfo().numFieldWords * sizeof(uint64_t));
  }
}

void Operation::destroy() const {
  Context *ctx = getContext();
  impl->~OperationImpl();
  impl->kind = FreeKind;
  ctx->deallocateIn(Arena::Ops, impl, 1);
}
void Operation::erase() const {
  if (Block block = getBlock())
    block.erase(getIterator());
  else
    destroy();
}
void Operation::remove() const {
  if (Block block = getBlock())
    block.remove(*this);
}

void Operation::setOperands(ValueRange newOperands) const {
  setOperands(0, impl->numOperands, newOperands);
}

void Operation::setOperands(unsigned start, unsigned length,
                            ValueRange newOperands) const {
  assert(start + length <= impl->numOperands && "invalid operand range");
  noteChange();
  // `newOperands` may refer to the operands being replaced.
  OperandRange old = getOperands();
  SmallVector<Value, 8> values(old.begin(), old.begin() + start);
  values.append(newOperands.begin(), newOperands.end());
  values.append(old.begin() + start + length, old.end());
  if (values.size() > impl->numOperands) {
    impl->deallocateOperands();
    impl->numOperands = values.size();
    impl->allocateOperands(impl->numOperands);
  }
  for (OpOperand &operand : getOpOperands().drop_front(values.size()))
    operand.drop();
  impl->numOperands = values.size();
  for (auto [operand, value] : llvm::zip_equal(getOpOperands(), values))
    operand.set(value);
}

bool Operation::isProperAncestor(Operation other) const {
  while ((other = other.getParentOp()))
    if (*this == other)
      return true;
  return false;
}
void Operation::replaceWith(ValueRange values) const {
  for (auto [from, to] : llvm::zip_equal(getResults(), values))
    from.moveUsesTo(*this, to);
  erase();
}
void Operation::replaceUsesOfWith(Value from, Value to) const {
  if (from == to)
    return;
  for (OpOperand &operand : getOpOperands())
    if (operand.get() == from)
      operand.set(to);
}
void Operation::dropAllReferences() const {
  for (OpOperand &operand : getOpOperands())
    operand.drop();
  for (Region region : getRegions())
    region.dropAllReferences();
  for (BlockOperand &successor : getBlockOperands())
    successor.drop();
}

void Operation::moveBefore(Operation existingOp) const {
  moveBefore(existingOp.getBlock(), existingOp.getIterator());
}
void Operation::moveBefore(Block dest, Block::iterator iterator) const {
  dest.splice(iterator, getBlock(), getIterator());
}
void Operation::moveAfter(Operation existingOp) const {
  moveAfter(existingOp.getBlock(), existingOp.getIterator());
}
void Operation::moveAfter(Block dest, Block::iterator iterator) const {
  assert(iterator != dest.end() && "cannot move after the end of a block");
  moveBefore(dest, std::next(iterator));
}

bool Operation::isBeforeInBlock(Operation other) const {
  Block block = getBlock();
  assert(block && block == other.getBlock() &&
         "expected both operations to be in one block");
  if (!block.isOpOrderValid()) {
    block.recomputeOpOrder();
  } else {
    impl->updateOrderIfNecessary();
    other.impl->updateOrderIfNecessary();
  }
  return impl->orderIndex < other.impl->orderIndex;
}
void detail::OperationImpl::updateOrderIfNecessary() {
  Operation op(this);
  Block parent = op.getBlock();
  if (orderIndex != kInvalidOrderIdx || parent.front() == parent.back())
    return;
  OperationImpl *before = op.getPrevNode().getImpl();
  OperationImpl *after = op.getNextNode().getImpl();
  if ((before && before->orderIndex == kInvalidOrderIdx) ||
      (after && after->orderIndex == kInvalidOrderIdx))
    return parent.recomputeOpOrder();
  if (!after) {
    orderIndex = before->orderIndex + kOrderStride;
    return;
  }
  unsigned low = before ? before->orderIndex : 0;
  if (after->orderIndex <= low + 1)
    return parent.recomputeOpOrder();
  orderIndex = low + (after->orderIndex - low) / 2;
}

DictionaryAttr Operation::getAttrs() const {
  Context *ctx = getContext();
  return impl->hasNamedAttrs
             ? llvm::cast<DictionaryAttr>(ctx->namedAttrs.lookup(impl))
             : DictionaryAttr::get(ctx);
}
void Operation::setAttrs(DictionaryAttr newAttrs) const {
  noteChange();
  if (newAttrs.empty() && !impl->hasNamedAttrs)
    return;
  impl->hasNamedAttrs = true;
  getContext()->namedAttrs[impl] = newAttrs;
}

Attribute Operation::lookupAttr(StringRef name) const {
  if (std::optional<unsigned> field = getInfo().findField(name))
    return getFieldAsAttr(*this, *field);
  return getAttrs().get(name);
}
void Operation::setAttr(StringAttr name, Attribute value) const {
  noteChange();
  if (std::optional<unsigned> field = getInfo().findField(name)) {
    if (failed(setFieldFromAttr(getInfo(), *field, getFieldData(), value)))
      llvm::report_fatal_error("invalid attribute for a field");
    return;
  }
  NamedAttrList list(getAttrs());
  if (list.set(name, value) != value)
    setAttrs(list.getDictionary(getContext()));
}
void Operation::addAttrs(ArrayRef<NamedAttribute> newAttrs) const {
  NamedAttrList list;
  for (NamedAttribute attr : newAttrs)
    if (getInfo().findField(attr.getName()))
      setAttr(attr.getName(), attr.getValue());
    else
      list.set(attr.getName(), attr.getValue());
  if (list.empty())
    return;
  for (NamedAttribute attr : getAttrs())
    if (!list.get(attr.getName()))
      list.append(attr);
  setAttrs(list.getDictionary(getContext()));
}
Attribute Operation::eraseAttr(StringRef name) const {
  noteChange();
  Attribute old = lookupAttr(name);
  if (std::optional<unsigned> field = getInfo().findField(name)) {
    const FieldInfo &f = getInfo().fields[*field];
    setFieldValue(
        f.pos, f.optional && f.kind != FieldInfo::Node ? FieldInfo::Absent : 0);
  } else if (old) {
    NamedAttrList list;
    for (NamedAttribute attr : getAttrs())
      if (attr.getName() != name)
        list.append(attr);
    setAttrs(list.getDictionary(getContext()));
  }
  return old;
}

Operation Operation::clone(IRMapping &mapper, CloneOptions options) const {
  SmallVector<Value, 8> operandValues;
  if (options.shouldCloneOperands())
    for (Value v : getOperands())
      operandValues.push_back(v ? mapper.lookupOrDefault(v) : v);
  SmallVector<Block, 2> successors;
  for (Block b : getSuccessors())
    successors.push_back(mapper.lookupOrDefault(b));
  SmallVector<Type, 4> types(getResultTypes().begin(), getResultTypes().end());
  SmallVector<Owning<Region>, 2> regions(getNumRegions());
  Operation op = create(getLoc(), getInfo(), types, operandValues,
                        getFieldData(), successors, regions, getAttrs());
  mapper.map(*this, op);
  for (auto [from, to] : llvm::zip_equal(getResults(), op.getResults()))
    mapper.map(from, to);
  if (options.shouldCloneRegions())
    for (auto [from, to] : llvm::zip_equal(getRegions(), op.getRegions()))
      from.cloneInto(to, mapper);
  return op;
}
Operation Operation::clone(CloneOptions options) const {
  IRMapping mapper;
  return clone(mapper, options);
}
Operation Operation::cloneWithoutRegions(IRMapping &mapper) const {
  return clone(mapper, CloneOptions::all().cloneRegions(false));
}
Operation Operation::cloneWithoutRegions() const {
  IRMapping mapper;
  return cloneWithoutRegions(mapper);
}

static InFlightDiagnostic showOperation(InFlightDiagnostic diag, Operation op,
                                        bool generic) {
  if (op.getContext()->getDiagEngine().showOperation) {
    std::string text;
    llvm::raw_string_ostream os(text);
    op.print(os, OpPrintingFlags().useLocalScope().printGenericOpForm(generic));
    diag.attachNote(op.getLoc()) << "see current operation: " << text;
  }
  return diag;
}
InFlightDiagnostic Operation::emitError(const Twine &message) const {
  // The operation may be too broken for its own printer.
  return showOperation(cir::emitError(getLoc(), message), *this,
                       /*generic=*/true);
}
InFlightDiagnostic Operation::emitWarning(const Twine &message) const {
  return showOperation(cir::emitWarning(getLoc(), message), *this,
                       /*generic=*/false);
}
InFlightDiagnostic Operation::emitRemark(const Twine &message) const {
  return showOperation(cir::emitRemark(getLoc(), message), *this,
                       /*generic=*/false);
}
InFlightDiagnostic Operation::emitOpError(const Twine &message) const {
  return emitError() << "'" << getName() << "' op " << message;
}

void MutableOperandRange::updateLength(unsigned newLength) {
  if (segment >= 0)
    owner.getInfo().getOperandSegments(owner.getFieldData())[segment] +=
        int32_t(newLength) - int32_t(length);
  if (groupField >= 0) {
    SmallVector<int32_t> sizes(
        owner.getNodeField<DenseI32ArrayAttr>(groupField).asArrayRef());
    sizes[group] = newLength;
    owner.setNodeField(groupField,
                       DenseI32ArrayAttr::get(owner.getContext(), sizes));
  }
  length = newLength;
}
MutableOperandRange MutableOperandRangeRange::operator[](unsigned i) const {
  ArrayRef<int32_t> sizes = getSizes();
  unsigned start = 0;
  for (int32_t size : sizes.take_front(i))
    start += size;
  MutableOperandRange r = operands.slice(start, sizes[i]);
  r.groupField = field;
  r.group = i;
  return r;
}
void MutableOperandRange::assign(ValueRange values) {
  unsigned n = values.size();
  owner.setOperands(start, length, values);
  updateLength(n);
}
void MutableOperandRange::append(ValueRange values) {
  unsigned n = values.size();
  owner.insertOperands(start + length, values);
  updateLength(length + n);
}
void MutableOperandRange::erase(unsigned subStart, unsigned subLen) {
  assert(subStart + subLen <= length && "invalid sub-range");
  owner.eraseOperands(start + subStart, subLen);
  updateLength(length - subLen);
}

//===----------------------------------------------------------------------===//
// Lists of operations
//===----------------------------------------------------------------------===//

Block::iterator Block::insert(iterator where, Operation op) const {
  assert(!op.getBlock() && "already in an operation block");
  op.noteChange();
  detail::OperationImpl *node = op.getImpl();
  node->block = impl;
  node->orderIndex = detail::OperationImpl::kInvalidOrderIdx;
  where.node->insert(node);
  return iterator(op);
}
void Block::remove(Operation op) const {
  op.noteChange();
  detail::OperationImpl *node = op.getImpl();
  node->block = nullptr;
  node->unlink();
}
Block::iterator Block::erase(iterator where) const {
  Operation op = *where++;
  remove(op);
  op.destroy();
  return where;
}
void Block::clear() const {
  dropAllReferences();
  erase(begin(), end());
}
void Block::splice(iterator where, Block other, iterator first,
                   iterator last) const {
  invalidateOpOrder();
  if (first == last)
    return;
  first->noteChange();
  if (*this != other)
    for (Operation op : llvm::make_range(first, last))
      op.getImpl()->block = impl;
  where.node->splice(first.node, last.node);
}

//===----------------------------------------------------------------------===//
// Block
//===----------------------------------------------------------------------===//

static void destroyArgument(const Tables &t, detail::ValueImpl &impl) {
#ifndef NDEBUG
  impl.def = 0;
#endif
  t.getContext()->deallocateIn(Arena::Values, &impl, 1);
}
detail::BlockImpl::~BlockImpl() {
  assert(!parent && "block destroyed but still in a region");
  Block block(this);
  block.clear();
  for (BlockArgument arg : getArguments())
    destroyArgument(block, arg.getImpl(block));
  if (argumentCapacity)
    getContextOf(this)->deallocate(arguments.get(),
                                   getArgumentBytes(argumentCapacity));
}
Operation Block::getParentOp() const {
  Region parent = getParent();
  return parent ? parent.getParentOp() : Operation();
}
Block Block::getPrevNode() const {
  return isEntryBlock() ? Block() : *std::prev(getIterator());
}
Block Block::getNextNode() const {
  return *this == getParent().back() ? Block() : *std::next(getIterator());
}
bool Block::isEntryBlock() const { return *this == getParent().front(); }
void Block::insertBefore(Block block) const {
  block.getParent().insert(block.getIterator(), *this);
}
void Block::insertAfter(Block block) const {
  block.getParent().insert(std::next(block.getIterator()), *this);
}
void Block::moveBefore(Block block) const {
  moveBefore(block.getParent(), block.getIterator());
}
void Block::moveBefore(Region region, Region::iterator where) const {
  region.splice(where, getParent(), getIterator(), std::next(getIterator()));
}
void Block::erase() const {
  getParent().erase(getIterator(), std::next(getIterator()));
}

BlockArgument Block::insertArgument(unsigned index, Type type,
                                    Location loc) const {
  Context *ctx = type.getContext();
  ++ctx->numChanges;
  auto *value = new (ctx->allocateIn<detail::ValueImpl>(Arena::Values, 1))
      detail::ValueImpl(type, impl);
  size_t size = impl->numArguments;
  if (size == impl->argumentCapacity) {
    unsigned capacity = std::max(2u, impl->argumentCapacity * 2);
    BlockArgument *old = impl->arguments;
    detail::RawLocation *oldLocs = impl->getArgumentLocs();
    impl->arguments = static_cast<BlockArgument *>(
        ctx->allocate(impl->getArgumentBytes(capacity)));
    impl->argumentCapacity = capacity;
    std::copy_n(old, size, impl->arguments.getNonNull());
    std::copy_n(oldLocs, size, impl->getArgumentLocs());
    if (size)
      ctx->deallocate(old, impl->getArgumentBytes(size));
  }
  BlockArgument *data = impl->arguments;
  detail::RawLocation *locs = impl->getArgumentLocs();
  std::copy_backward(data + index, data + size, data + size + 1);
  std::copy_backward(locs + index, locs + size, locs + size + 1);
  data[index] = BlockArgument(value);
  locs[index] = loc.getRaw();
  ++impl->numArguments;
  return data[index];
}
BlockArgument Block::addArgument(Type type, Location loc) const {
  return insertArgument(getNumArguments(), type, loc);
}
iterator_range<Block::args_iterator>
Block::addArguments(TypeRange types, ArrayRef<Location> locs) const {
  size_t first = getNumArguments();
  for (auto [type, loc] : llvm::zip_equal(types, locs))
    addArgument(type, loc);
  return {args_begin() + first, args_end()};
}
void Block::eraseArguments(
    function_ref<bool(BlockArgument)> shouldEraseFn) const {
  BlockArgListType arguments = getArguments();
  BitVector erased(arguments.size());
  for (auto [i, arg] : llvm::enumerate(arguments))
    erased[i] = shouldEraseFn(arg);
  Context *ctx = getContextOf(impl);
  detail::RawLocation *locs = impl->getArgumentLocs();
  unsigned kept = 0;
  for (auto [i, arg] : llvm::enumerate(arguments)) {
    if (erased[i]) {
      assert(arg.use_empty(*this) && "erasing a block argument that has uses");
      ++ctx->numChanges;
      destroyArgument(*this, arg.getImpl(*this));
      continue;
    }
    arguments[kept] = arg;
    locs[kept++] = locs[i];
  }
  impl->numArguments = kept;
}
void Block::eraseArguments(unsigned start, unsigned num) const {
  eraseArguments([&](BlockArgument arg) {
    unsigned i = arg.getArgNumber(*this);
    return i >= start && i < start + num;
  });
}
void Block::eraseArgument(unsigned index) const { eraseArguments(index, 1); }
void Block::eraseArguments(const BitVector &eraseIndices) const {
  eraseArguments([&](BlockArgument arg) {
    return eraseIndices.test(arg.getArgNumber(*this));
  });
}

Operation Block::findAncestorOpInBlock(Operation op) const {
  Operation current = op;
  while (current && current.getBlock() != *this)
    current = current.getParentOp();
  return current;
}
void Block::dropAllReferences() const {
  for (Operation op : *this)
    op.dropAllReferences();
}
void Block::dropAllDefinedValueUses() const {
  for (BlockArgument arg : getArguments())
    arg.dropAllUses(*this);
  for (Operation op : *this)
    op.dropAllDefinedValueUses();
  while (impl->firstPred)
    impl->firstPred->drop();
}
void Block::recomputeOpOrder() const {
  impl->parentValidOpOrder = true;
  unsigned index = 0;
  for (Operation op : *this)
    op.getImpl()->orderIndex = index += detail::OperationImpl::kOrderStride;
}
bool Block::mightHaveTerminator() const {
  return !empty() && back().hasTrait(OpTrait::IsTerminator);
}
Operation Block::getTerminator() const {
  assert(mightHaveTerminator() && "the block has no terminator");
  return back();
}
Block Block::getUniquePredecessor() const {
  if (!impl->firstPred)
    return nullptr;
  Block pred = *pred_begin();
  return llvm::all_of(getPredecessors(), [&](Block b) { return b == pred; })
             ? pred
             : nullptr;
}
Block Block::getSinglePredecessor() const {
  return llvm::hasSingleElement(getPredecessors()) ? *pred_begin() : nullptr;
}
void Block::replaceAllUsesWith(Block newBlock) const {
  while (impl->firstPred)
    impl->firstPred->set(newBlock);
}
unsigned Block::getNumSuccessors() const {
  return empty() ? 0 : back().getNumSuccessors();
}
Block Block::getSuccessor(unsigned i) const { return back().getSuccessor(i); }
Block Block::splitBlock(iterator splitBefore) const {
  Block newBlock = create(getContextOf(impl));
  newBlock.insertAfter(*this);
  newBlock.splice(newBlock.end(), *this, splitBefore, end());
  return newBlock;
}
Block Block::splitBlock(Operation splitBefore) const {
  return splitBlock(splitBefore.getIterator());
}

//===----------------------------------------------------------------------===//
// Region
//===----------------------------------------------------------------------===//

Region Region::create(Context *ctx) {
  return Region(new (ctx) detail::RegionImpl(nullptr));
}
Region Region::create(Operation parent) {
  return Region(new (parent.getContext()) detail::RegionImpl(parent.getImpl()));
}
detail::RegionImpl::~RegionImpl() {
  Region region(this);
  region.dropAllReferences();
  region.clear();
}
// A region without a parent is not in verified IR.
static void noteChange(Region region) {
  if (Operation op = region.getParentOp())
    op.noteChange();
}
void Region::insert(iterator where, Block block) const {
  assert(!block.getParent() && "already in a region");
  noteChange(*this);
  block.getImpl()->parent = impl;
  block.getImpl()->number = impl->nextBlockNumber++;
  where.node->insert(block.getImpl());
}
void Region::erase(iterator first, iterator last) const {
  while (first != last) {
    detail::BlockImpl *block = (*first++).getImpl();
    noteChange(*this);
    block->parent = nullptr;
    block->detail::ListNode<detail::BlockImpl>::unlink();
    delete block;
  }
}
void Region::splice(iterator where, Region other, iterator first,
                    iterator last) const {
  if (first == last)
    return;
  noteChange(*this);
  if (*this != other) {
    noteChange(other);
    for (Block block : llvm::make_range(first, last)) {
      block.getImpl()->parent = impl;
      block.getImpl()->number = impl->nextBlockNumber++;
    }
  }
  where.node->splice(first.node, last.node);
}
Context *Region::getContext() const { return getParentOp().getContext(); }
Location Region::getLoc() const { return getParentOp().getLoc(); }
Region Region::getParentRegion() const {
  return getParentOp().getParentRegion();
}
unsigned Region::getRegionNumber() const {
  return impl - getParentOp().getRegions().front().getImpl();
}
bool Region::isProperAncestor(Region other) const {
  while ((other = other.getParentRegion()))
    if (*this == other)
      return true;
  return false;
}
Block Region::findAncestorBlockInRegion(Block block) const {
  Block current = block;
  while (current && current.getParent() != *this) {
    Operation op = current.getParentOp();
    current = op ? op.getBlock() : Block();
  }
  return current;
}
Operation Region::findAncestorOpInRegion(Operation op) const {
  Operation current = op;
  while (current && current.getParentRegion() != *this)
    current = current.getParentOp();
  return current;
}
void Region::dropAllReferences() const {
  for (Block b : *this)
    b.dropAllReferences();
}
void Region::cloneInto(Region dest, IRMapping &mapper) const {
  cloneInto(dest, dest.end(), mapper);
}
void Region::cloneInto(Region dest, iterator destPos, IRMapping &mapper) const {
  assert(*this != dest && "cannot clone a region into itself");
  for (Block block : *this) {
    Block newBlock = Block::create(getContext());
    mapper.map(block, newBlock);
    for (BlockArgument arg : block.getArguments())
      if (!mapper.contains(Value(arg)))
        mapper.map(arg,
                   newBlock.addArgument(arg.getType(block), arg.getLoc(block)));
    dest.insert(destPos, newBlock);
  }
  // An operand may be defined in a block that is cloned later, so set operands
  // and nested regions once every result is mapped.
  auto shell = Operation::CloneOptions();
  SmallVector<std::pair<Operation, Operation>> cloned;
  for (Block block : *this)
    for (Operation op : block) {
      Operation newOp = op.clone(mapper, shell);
      mapper.lookup(block).push_back(newOp);
      cloned.push_back({op, newOp});
    }
  for (auto [op, newOp] : cloned) {
    SmallVector<Value, 8> operands;
    for (Value v : op.getOperands())
      operands.push_back(v ? mapper.lookupOrDefault(v) : v);
    newOp.setOperands(operands);
    for (auto [from, to] : llvm::zip_equal(op.getRegions(), newOp.getRegions()))
      from.cloneInto(to, mapper);
  }
}

//===----------------------------------------------------------------------===//
// Walks
//===----------------------------------------------------------------------===//

// The callback may erase what it is given in post-order. In pre-order it may do
// so if it returns skip.
WalkResult detail::walkOps(Block block, function_ref<WalkResult(Operation)> fn,
                           WalkOrder order) {
  for (Operation op : llvm::make_early_inc_range(block)) {
    WalkResult r = op.getNumRegions() ? walkOps(op, fn, order) : fn(op);
    if (r.wasInterrupted())
      return r;
  }
  return WalkResult::advance();
}
WalkResult detail::walkOps(Region region,
                           function_ref<WalkResult(Operation)> fn,
                           WalkOrder order) {
  for (Block block : llvm::make_early_inc_range(region))
    if (walkOps(block, fn, order).wasInterrupted())
      return WalkResult::interrupt();
  return WalkResult::advance();
}
WalkResult detail::walkOps(Operation op, function_ref<WalkResult(Operation)> fn,
                           WalkOrder order) {
  if (order == WalkOrder::PreOrder) {
    WalkResult r = fn(op);
    if (r.wasSkipped())
      return WalkResult::advance();
    if (r.wasInterrupted())
      return r;
  }
  for (Region region : op.getRegions())
    if (walkOps(region, fn, order).wasInterrupted())
      return WalkResult::interrupt();
  return order == WalkOrder::PostOrder ? fn(op) : WalkResult::advance();
}
WalkResult detail::walkRegions(Operation op,
                               function_ref<WalkResult(Region)> fn,
                               WalkOrder order) {
  for (Region region : op.getRegions()) {
    if (order == WalkOrder::PreOrder) {
      WalkResult r = fn(region);
      if (r.wasSkipped())
        continue;
      if (r.wasInterrupted())
        return r;
    }
    for (Operation nested : region.getOps())
      if (walkRegions(nested, fn, order).wasInterrupted())
        return WalkResult::interrupt();
    if (order == WalkOrder::PostOrder && fn(region).wasInterrupted())
      return WalkResult::interrupt();
  }
  return WalkResult::advance();
}
WalkResult detail::walkBlocks(Operation op, function_ref<WalkResult(Block)> fn,
                              WalkOrder order) {
  for (Region region : op.getRegions())
    for (Block block : llvm::make_early_inc_range(region)) {
      if (order == WalkOrder::PreOrder) {
        WalkResult r = fn(block);
        if (r.wasSkipped())
          continue;
        if (r.wasInterrupted())
          return r;
      }
      for (Operation nested : block)
        if (walkBlocks(nested, fn, order).wasInterrupted())
          return WalkResult::interrupt();
      if (order == WalkOrder::PostOrder && fn(block).wasInterrupted())
        return WalkResult::interrupt();
    }
  return WalkResult::advance();
}
