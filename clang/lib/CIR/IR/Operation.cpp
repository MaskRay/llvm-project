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

using namespace cir;

//===----------------------------------------------------------------------===//
// Fields
//===----------------------------------------------------------------------===//

Attribute cir::getFieldAsAttr(const OpInfo &info, unsigned field,
                              const uint64_t *slots, Context *ctx) {
  const FieldInfo &f = info.fields[field];
  uint64_t value = slots[field];
  switch (f.kind) {
  case FieldInfo::Bool:
    return value ? UnitAttr::get(ctx) : UnitAttr();
  case FieldInfo::Node:
    return Attribute(reinterpret_cast<const AttributeStorage *>(value));
  case FieldInfo::Segments:
    return DenseI32ArrayAttr::get(
        ctx, ArrayRef(reinterpret_cast<const int32_t *>(slots + field),
                      info.operands.size()));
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
                                    uint64_t *slots, Attribute attr) {
  const FieldInfo &f = info.fields[field];
  switch (f.kind) {
  case FieldInfo::Bool: {
    auto value = llvm::dyn_cast<IntegerAttr>(attr);
    bool isBool =
        value && value.getType() == IntegerType::get(attr.getContext(), 1);
    slots[field] = !isBool || !value.getValue().isZero();
    return success(isBool || llvm::isa<UnitAttr>(attr));
  }
  case FieldInfo::Int: {
    auto i = llvm::dyn_cast<IntegerAttr>(attr);
    if (!i || i.getType() != IntegerType::get(attr.getContext(), f.width,
                                              IntegerType::SignednessSemantics(
                                                  f.signedness)))
      return failure();
    slots[field] =
        f.signedness == IntegerType::Unsigned ? i.getUInt() : i.getInt();
    return success();
  }
  case FieldInfo::Enum: {
    std::optional<uint64_t> value = f.enumInfo->fromAttr(attr);
    slots[field] = value.value_or(FieldInfo::Absent);
    return success(value.has_value());
  }
  case FieldInfo::F64: {
    auto d = llvm::dyn_cast<F64Attr>(attr);
    if (d)
      slots[field] = llvm::bit_cast<uint64_t>(d.getValue());
    return success(bool(d));
  }
  case FieldInfo::Node:
    slots[field] = reinterpret_cast<uintptr_t>(attr.getAsOpaquePointer());
    return success(!f.check || f.check(slots[field]));
  case FieldInfo::Segments: {
    auto sizes = llvm::dyn_cast<DenseI32ArrayAttr>(attr);
    if (!sizes || sizes.size() != int64_t(info.operands.size()))
      return failure();
    llvm::copy(sizes.asArrayRef(), info.getOperandSegments(slots));
    return success();
  }
  }
  llvm_unreachable("unknown field kind");
}

//===----------------------------------------------------------------------===//
// Value
//===----------------------------------------------------------------------===//

Location Value::getLoc() const {
  if (Operation *op = getDefiningOp())
    return op->getLoc();
  return llvm::cast<BlockArgument>(*this).getLoc();
}
void Value::setLoc(Location loc) {
  if (Operation *op = getDefiningOp())
    return op->setLoc(loc);
  llvm::cast<BlockArgument>(*this).setLoc(loc);
}
Block *Value::getParentBlock() {
  if (Operation *op = getDefiningOp())
    return op->getBlock();
  return llvm::cast<BlockArgument>(*this).getOwner();
}
Region *Value::getParentRegion() {
  Block *block = getParentBlock();
  return block ? block->getParent() : nullptr;
}
void Value::dropAllUses() {
  while (impl->firstUse)
    impl->firstUse->drop();
}
void Value::replaceAllUsesWith(Value newValue) {
  assert(newValue != *this && "cannot replace a value with itself");
  while (impl->firstUse)
    impl->firstUse->set(newValue);
}
void Value::replaceUsesWithIf(Value newValue,
                              function_ref<bool(OpOperand &)> shouldReplace) {
  for (OpOperand &use : llvm::make_early_inc_range(getUses()))
    if (shouldReplace(use))
      use.set(newValue);
}
void Value::replaceAllUsesExcept(Value newValue, Operation *exceptedUser) {
  replaceUsesWithIf(
      newValue, [&](OpOperand &use) { return use.getOwner() != exceptedUser; });
}
void Value::replaceAllUsesExcept(
    Value newValue, const SmallPtrSetImpl<Operation *> &exceptions) {
  replaceUsesWithIf(newValue, [&](OpOperand &use) {
    return !exceptions.contains(use.getOwner());
  });
}
bool Value::isUsedOutsideOfBlock(Block *block) const {
  return llvm::any_of(
      getUsers(), [&](Operation *user) { return user->getBlock() != block; });
}

void ResultRange::replaceAllUsesWith(ValueRange values) {
  for (auto [from, to] : llvm::zip_equal(*this, values))
    from.replaceAllUsesWith(to);
}
void ResultRange::replaceAllUsesWith(Operation *op) {
  replaceAllUsesWith(ValueRange(op->getResults()));
}

SuccessorRange::SuccessorRange(Block *block) : IndexedRange(0) {
  if (!block->empty() && block->getParent())
    *this = block->back().getSuccessors();
}
SuccessorRange::SuccessorRange(Operation *term)
    : SuccessorRange(term->getSuccessors()) {}

//===----------------------------------------------------------------------===//
// Operation
//===----------------------------------------------------------------------===//

Operation *Operation::create(Location location, const OpInfo &info,
                             TypeRange resultTypes, ValueRange operands,
                             DictionaryAttr attributes, const uint64_t *slots,
                             BlockRange successors, unsigned numRegions,
                             unsigned reservedOperands) {
  size_t capacity = std::max<size_t>(operands.size(), reservedOperands);
  size_t bytes = sizeof(Operation) +
                 resultTypes.size() * sizeof(detail::ValueImpl) +
                 info.numSlots * sizeof(uint64_t) +
                 successors.size() * sizeof(BlockOperand) +
                 numRegions * sizeof(Region) + capacity * sizeof(OpOperand);
  Context *ctx = location.getContext();
  ctx->noteCreated(info);
  ++ctx->numChanges;
  if (!attributes)
    attributes = DictionaryAttr::get(ctx);
  auto *op =
      new (ctx->allocateOp(bytes)) Operation(location, &info, attributes);
  op->numResults = resultTypes.size();
  op->numRegions = numRegions;
  if (op->numResults != resultTypes.size() || op->numRegions != numRegions)
    llvm::report_fatal_error("too many results or regions");
  op->allocUnits = llvm::isUInt<16>(bytes / 8) ? bytes / 8 : 0;
  op->numSuccs = successors.size();
  for (auto [i, type] : llvm::enumerate(resultTypes)) {
    assert(type && "unexpected null result type");
    auto *r = new (op->getResultImpls() + i) detail::ValueImpl;
    r->type = type;
    r->owner.setPointer(op);
    r->index = i;
  }
  if (slots)
    std::copy_n(slots, info.numSlots, op->getSlots());
  else
    info.initSlots(op->getSlots());
  for (auto [i, block] : llvm::enumerate(successors))
    new (op->successorsBegin() + i) BlockOperand(op, block);
  for (Region &region : op->getRegions())
    new (&region) Region(op);
  op->operands = op->inlineOperands();
  op->numOperands = operands.size();
  op->operandCapacity = capacity;
  for (auto [i, value] : llvm::enumerate(operands))
    new (op->operands + i) OpOperand(op, value);
  return op;
}

Operation *Operation::create(OperationState &state) {
  Operation *op =
      create(state.location, state.info, state.types, state.operands,
             state.attributes.getDictionary(state.getContext()),
             state.slots.data(), state.successors, state.regions.size());
  for (auto [i, region] : llvm::enumerate(state.regions))
    if (region)
      op->getRegion(i).takeBody(*region);
  return op;
}

Operation::~Operation() {
  assert(!block && "operation destroyed but still in a block");
  for (Region &region : getRegions())
    region.~Region();
  for (BlockOperand &successor : getBlockOperands())
    successor.~BlockOperand();
  for (OpOperand &operand : getOpOperands())
    operand.~OpOperand();
  if (operands != inlineOperands())
    free(operands);
#ifndef NDEBUG
  for (OpResult r : getResults())
    assert(r.use_empty() && "operation destroyed but still has uses");
#endif
}

void Operation::destroy() {
  Context *ctx = getContext();
  size_t bytes = allocUnits ? allocUnits * 8 : SIZE_MAX;
  this->~Operation();
  ctx->deallocateOp(this, bytes);
}
void Operation::erase() {
  if (block)
    block->getOperations().erase(this);
  else
    destroy();
}
void Operation::remove() {
  if (block)
    block->getOperations().remove(this);
}

void Operation::setOperands(ValueRange newOperands) {
  setOperands(0, numOperands, newOperands);
}

void Operation::setOperands(unsigned start, unsigned length,
                            ValueRange newOperands) {
  assert(start + length <= numOperands && "invalid operand range");
  noteChange();
  // `newOperands` may refer to the operands being replaced.
  SmallVector<Value, 8> values(newOperands.begin(), newOperands.end());
  unsigned newLength = values.size(),
           newCount = numOperands - length + newLength;
  unsigned tail = numOperands - start - length;
  if (newCount > operandCapacity) {
    unsigned capacity = std::max(newCount, operandCapacity * 2);
    auto *storage = static_cast<OpOperand *>(
        llvm::safe_malloc(capacity * sizeof(OpOperand)));
    for (unsigned i = 0; i != numOperands; ++i) {
      new (storage + i) OpOperand(std::move(operands[i]));
      operands[i].~OpOperand();
    }
    if (operands != inlineOperands())
      free(operands);
    operands = storage;
    operandCapacity = capacity;
  }
  if (newLength > length) {
    unsigned grow = newLength - length;
    for (unsigned i = numOperands; i != newCount; ++i)
      new (operands + i) OpOperand(this, Value());
    for (unsigned i = tail; i-- != 0;)
      operands[start + length + i + grow] =
          std::move(operands[start + length + i]);
  } else if (newLength < length) {
    unsigned shrink = length - newLength;
    for (unsigned i = 0; i != tail; ++i)
      operands[start + newLength + i] = std::move(operands[start + length + i]);
    for (unsigned i = 0; i != shrink; ++i)
      operands[newCount + i].~OpOperand();
  }
  numOperands = newCount;
  for (auto [i, v] : llvm::enumerate(values))
    operands[start + i].set(v);
}

bool Operation::isProperAncestor(Operation *other) {
  while ((other = other->getParentOp()))
    if (this == other)
      return true;
  return false;
}
void Operation::replaceUsesOfWith(Value from, Value to) {
  if (from == to)
    return;
  for (OpOperand &operand : getOpOperands())
    if (operand.get() == from)
      operand.set(to);
}
void Operation::dropAllReferences() {
  for (OpOperand &operand : getOpOperands())
    operand.drop();
  for (Region &region : getRegions())
    region.dropAllReferences();
  for (BlockOperand &successor : getBlockOperands())
    successor.drop();
}

void Operation::moveBefore(Operation *existingOp) {
  moveBefore(existingOp->getBlock(), existingOp->getIterator());
}
void Operation::moveBefore(Block *dest, Block::iterator iterator) {
  dest->getOperations().splice(iterator, getBlock()->getOperations(),
                               getIterator());
}
void Operation::moveAfter(Operation *existingOp) {
  moveAfter(existingOp->getBlock(), existingOp->getIterator());
}
void Operation::moveAfter(Block *dest, Block::iterator iterator) {
  assert(iterator != dest->end() && "cannot move after the end of a block");
  moveBefore(dest, std::next(iterator));
}

bool Operation::isBeforeInBlock(Operation *other) {
  assert(block && block == other->block &&
         "expected both operations to be in one block");
  if (!block->isOpOrderValid()) {
    block->recomputeOpOrder();
  } else {
    updateOrderIfNecessary();
    other->updateOrderIfNecessary();
  }
  return orderIndex < other->orderIndex;
}
void Operation::updateOrderIfNecessary() {
  if (orderIndex != kInvalidOrderIdx || &block->front() == &block->back())
    return;
  Operation *prev = this == &block->front() ? nullptr : getPrevNode();
  Operation *next = this == &block->back() ? nullptr : getNextNode();
  if ((prev && prev->orderIndex == kInvalidOrderIdx) ||
      (next && next->orderIndex == kInvalidOrderIdx))
    return block->recomputeOpOrder();
  if (!next) {
    orderIndex = prev->orderIndex + kOrderStride;
    return;
  }
  unsigned low = prev ? prev->orderIndex : 0;
  if (next->orderIndex <= low + 1)
    return block->recomputeOpOrder();
  orderIndex = low + (next->orderIndex - low) / 2;
}

Attribute Operation::getAttr(StringRef name) {
  if (std::optional<unsigned> field = info->findField(name))
    return getFieldAsAttr(*info, *field, getSlots(), getContext());
  return attrs ? attrs.get(name) : Attribute();
}
void Operation::setAttr(StringRef name, Attribute value) {
  noteChange();
  if (std::optional<unsigned> field = info->findField(name)) {
    if (failed(setFieldFromAttr(*info, *field, getSlots(), value)))
      llvm::report_fatal_error("invalid attribute for a field");
    return;
  }
  NamedAttrList list(attrs);
  if (list.set(name, value) != value)
    attrs = list.getDictionary(getContext());
}
void Operation::addAttrs(ArrayRef<NamedAttribute> newAttrs) {
  NamedAttrList list;
  for (NamedAttribute attr : newAttrs)
    if (info->findField(attr.getName()))
      setAttr(attr.getName(), attr.getValue());
    else
      list.set(attr.getName(), attr.getValue());
  if (list.empty())
    return;
  for (NamedAttribute attr : attrs)
    if (!list.get(attr.getName()))
      list.append(attr);
  setAttrs(list.getDictionary(getContext()));
}
Attribute Operation::removeAttr(StringRef name) {
  noteChange();
  if (std::optional<unsigned> field = info->findField(name)) {
    Attribute old = getAttr(name);
    const FieldInfo &f = info->fields[*field];
    getSlots()[*field] =
        f.optional && f.kind != FieldInfo::Node ? FieldInfo::Absent : 0;
    return old;
  }
  NamedAttrList list(attrs);
  Attribute old = list.erase(name);
  if (old)
    attrs = list.getDictionary(getContext());
  return old;
}

Operation *Operation::clone(IRMapping &mapper, CloneOptions options) {
  SmallVector<Value, 8> operandValues;
  if (options.shouldCloneOperands())
    for (Value v : getOperands())
      operandValues.push_back(v ? mapper.lookupOrDefault(v) : v);
  SmallVector<Block *, 2> successors;
  for (Block *b : getSuccessors())
    successors.push_back(mapper.lookupOrDefault(b));
  Operation *op = create(location, *info, getResultTypes(), operandValues,
                         attrs, getSlots(), successors, numRegions,
                         /*reservedOperands=*/numOperands);
  mapper.map(this, op);
  for (auto [from, to] : llvm::zip_equal(getResults(), op->getResults()))
    mapper.map(from, to);
  if (options.shouldCloneRegions())
    for (auto [from, to] : llvm::zip_equal(getRegions(), op->getRegions()))
      from.cloneInto(&to, mapper);
  return op;
}
Operation *Operation::clone(CloneOptions options) {
  IRMapping mapper;
  return clone(mapper, options);
}
Operation *Operation::cloneWithoutRegions(IRMapping &mapper) {
  return clone(mapper, CloneOptions::all().cloneRegions(false));
}
Operation *Operation::cloneWithoutRegions() {
  IRMapping mapper;
  return cloneWithoutRegions(mapper);
}

static InFlightDiagnostic showOperation(InFlightDiagnostic diag, Operation &op,
                                        bool generic) {
  if (op.getContext()->getDiagEngine().showOperation) {
    std::string text;
    llvm::raw_string_ostream os(text);
    op.print(os, OpPrintingFlags().useLocalScope().printGenericOpForm(generic));
    diag.attachNote(op.getLoc()) << "see current operation: " << text;
  }
  return diag;
}
InFlightDiagnostic Operation::emitError(const Twine &message) {
  // The operation may be too broken for its own printer.
  return showOperation(cir::emitError(location, message), *this,
                       /*generic=*/true);
}
InFlightDiagnostic Operation::emitWarning(const Twine &message) {
  return showOperation(cir::emitWarning(location, message), *this,
                       /*generic=*/false);
}
InFlightDiagnostic Operation::emitRemark(const Twine &message) {
  return showOperation(cir::emitRemark(location, message), *this,
                       /*generic=*/false);
}
InFlightDiagnostic Operation::emitOpError(const Twine &message) {
  return emitError() << "'" << getName() << "' op " << message;
}
InFlightDiagnostic OpState::emitError(const Twine &message) {
  return state->emitError(message);
}
InFlightDiagnostic OpState::emitWarning(const Twine &message) {
  return state->emitWarning(message);
}
InFlightDiagnostic OpState::emitRemark(const Twine &message) {
  return state->emitRemark(message);
}
InFlightDiagnostic OpState::emitOpError(const Twine &message) {
  return state->emitOpError(message);
}

void MutableOperandRange::updateLength(unsigned newLength) {
  if (segment >= 0)
    owner->getInfo().getOperandSegments(owner->getSlots())[segment] +=
        int32_t(newLength) - int32_t(length);
  if (groupField >= 0) {
    SmallVector<int32_t> sizes(
        owner->getNodeField<DenseI32ArrayAttr>(groupField).asArrayRef());
    sizes[group] = newLength;
    owner->setNodeField(groupField,
                        DenseI32ArrayAttr::get(owner->getContext(), sizes));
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
  owner->setOperands(start, length, values);
  updateLength(n);
}
void MutableOperandRange::append(ValueRange values) {
  unsigned n = values.size();
  owner->insertOperands(start + length, values);
  updateLength(length + n);
}
void MutableOperandRange::erase(unsigned subStart, unsigned subLen) {
  assert(subStart + subLen <= length && "invalid sub-range");
  owner->eraseOperands(start + subStart, subLen);
  updateLength(length - subLen);
}

//===----------------------------------------------------------------------===//
// Intrusive list callbacks
//===----------------------------------------------------------------------===//

Block *llvm::ilist_traits<Operation>::getContainingBlock() {
  size_t offset(size_t(&((Block *)nullptr->*Block::getSublistAccess(nullptr))));
  iplist<Operation> *anchor(static_cast<iplist<Operation> *>(this));
  return reinterpret_cast<Block *>(reinterpret_cast<char *>(anchor) - offset);
}
void llvm::ilist_traits<Operation>::deleteNode(Operation *op) { op->destroy(); }
void llvm::ilist_traits<Operation>::addNodeToList(Operation *op) {
  assert(!op->getBlock() && "already in an operation block");
  op->noteChange();
  op->block = getContainingBlock();
  op->orderIndex = Operation::kInvalidOrderIdx;
}
void llvm::ilist_traits<Operation>::removeNodeFromList(Operation *op) {
  op->noteChange();
  op->block = nullptr;
}
void llvm::ilist_traits<Operation>::transferNodesFromList(
    ilist_traits<Operation> &other, op_iterator first, op_iterator last) {
  Block *parent = getContainingBlock();
  parent->invalidateOpOrder();
  if (first != last)
    first->noteChange();
  if (parent == other.getContainingBlock())
    return;
  for (; first != last; ++first)
    first->block = parent;
}

Region *llvm::ilist_traits<Block>::getParentRegion() {
  size_t offset(
      size_t(&((Region *)nullptr->*Region::getSublistAccess(nullptr))));
  iplist<Block> *anchor(static_cast<iplist<Block> *>(this));
  return reinterpret_cast<Region *>(reinterpret_cast<char *>(anchor) - offset);
}
// A region without a parent is not in verified IR.
static void noteChange(Region *region) {
  if (Operation *op = region->getParentOp())
    op->noteChange();
}
void llvm::ilist_traits<Block>::addNodeToList(Block *block) {
  assert(!block->getParent() && "already in a region");
  block->parent = getParentRegion();
  block->number = block->parent->nextBlockNumber++;
  noteChange(block->parent);
}
void llvm::ilist_traits<Block>::removeNodeFromList(Block *block) {
  noteChange(block->parent);
  block->parent = nullptr;
}
void llvm::ilist_traits<Block>::transferNodesFromList(
    ilist_traits<Block> &other, block_iterator first, block_iterator last) {
  Region *parent = getParentRegion();
  noteChange(parent);
  if (this == &other)
    return;
  noteChange(other.getParentRegion());
  for (; first != last; ++first) {
    first->parent = parent;
    first->number = parent->nextBlockNumber++;
  }
}

//===----------------------------------------------------------------------===//
// Block
//===----------------------------------------------------------------------===//

Block::~Block() {
  clear();
  for (BlockArgument arg : arguments)
    delete static_cast<detail::BlockArgumentImpl *>(arg.getImpl());
}
Operation *Block::getParentOp() {
  return parent ? parent->getParentOp() : nullptr;
}
bool Block::isEntryBlock() { return this == &parent->front(); }
void Block::insertBefore(Block *block) {
  block->getParent()->getBlocks().insert(block->getIterator(), this);
}
void Block::insertAfter(Block *block) {
  block->getParent()->getBlocks().insertAfter(block->getIterator(), this);
}
void Block::moveBefore(Block *block) {
  moveBefore(block->getParent(), block->getIterator());
}
void Block::moveBefore(Region *region,
                       llvm::simple_ilist<Block>::iterator iterator) {
  region->getBlocks().splice(iterator, parent->getBlocks(), getIterator());
}
void Block::erase() { parent->getBlocks().erase(this); }

BlockArgument Block::insertArgument(unsigned index, Type type, Location loc) {
  ++type.getContext()->numChanges;
  auto *impl = new detail::BlockArgumentImpl(loc);
  impl->type = type;
  impl->owner.setPointerAndInt(this, true);
  arguments.insert(arguments.begin() + index, BlockArgument(impl));
  renumberArguments(index);
  return arguments[index];
}
BlockArgument Block::addArgument(Type type, Location loc) {
  return insertArgument(arguments.size(), type, loc);
}
iterator_range<Block::args_iterator>
Block::addArguments(TypeRange types, ArrayRef<Location> locs) {
  size_t first = arguments.size();
  for (auto [type, loc] : llvm::zip_equal(types, locs))
    addArgument(type, loc);
  return {args_begin() + first, args_end()};
}
void Block::renumberArguments(unsigned from) {
  for (unsigned i = from, e = arguments.size(); i != e; ++i)
    arguments[i].getImpl()->index = i;
}
void Block::eraseArguments(function_ref<bool(BlockArgument)> shouldEraseFn) {
  llvm::erase_if(arguments, [&](BlockArgument arg) {
    if (!shouldEraseFn(arg))
      return false;
    assert(arg.use_empty() && "erasing a block argument that has uses");
    ++arg.getContext()->numChanges;
    delete static_cast<detail::BlockArgumentImpl *>(arg.getImpl());
    return true;
  });
  renumberArguments(0);
}
void Block::eraseArguments(unsigned start, unsigned num) {
  eraseArguments([&](BlockArgument arg) {
    return arg.getArgNumber() >= start && arg.getArgNumber() < start + num;
  });
}
void Block::eraseArgument(unsigned index) { eraseArguments(index, 1); }
void Block::eraseArguments(const BitVector &eraseIndices) {
  eraseArguments(
      [&](BlockArgument arg) { return eraseIndices.test(arg.getArgNumber()); });
}

Operation *Block::findAncestorOpInBlock(Operation &op) {
  Operation *current = &op;
  while (current && current->getBlock() != this)
    current = current->getParentOp();
  return current;
}
void Block::dropAllReferences() {
  for (Operation &op : *this)
    op.dropAllReferences();
}
void Block::dropAllDefinedValueUses() {
  for (BlockArgument arg : arguments)
    arg.dropAllUses();
  for (Operation &op : *this)
    op.dropAllDefinedValueUses();
  while (firstPred)
    firstPred->drop();
}
void Block::recomputeOpOrder() {
  parentValidOpOrder = true;
  unsigned index = 0;
  for (Operation &op : *this)
    op.orderIndex = index += Operation::kOrderStride;
}
bool Block::mightHaveTerminator() {
  return !empty() && back().hasTrait(OpTrait::IsTerminator);
}
Operation *Block::getTerminator() {
  assert(mightHaveTerminator() && "the block has no terminator");
  return &back();
}
Block *Block::getUniquePredecessor() {
  if (!firstPred)
    return nullptr;
  Block *pred = *pred_begin();
  return llvm::all_of(getPredecessors(), [&](Block *b) { return b == pred; })
             ? pred
             : nullptr;
}
Block *Block::getSinglePredecessor() {
  return llvm::hasSingleElement(getPredecessors()) ? *pred_begin() : nullptr;
}
void Block::replaceAllUsesWith(Block *newBlock) {
  while (firstPred)
    firstPred->set(newBlock);
}
unsigned Block::getNumSuccessors() {
  return empty() ? 0 : back().getNumSuccessors();
}
Block *Block::getSuccessor(unsigned i) { return back().getSuccessor(i); }
Block *Block::splitBlock(iterator splitBefore) {
  auto *newBlock = new Block;
  parent->getBlocks().insert(std::next(getIterator()), newBlock);
  newBlock->getOperations().splice(newBlock->end(), operations, splitBefore,
                                   end());
  return newBlock;
}
Block *Block::splitBlock(Operation *splitBefore) {
  return splitBlock(splitBefore->getIterator());
}

//===----------------------------------------------------------------------===//
// Region
//===----------------------------------------------------------------------===//

Context *Region::getContext() { return container->getContext(); }
Location Region::getLoc() { return container->getLoc(); }
Region *Region::getParentRegion() { return container->getParentRegion(); }
unsigned Region::getRegionNumber() {
  return this - container->getRegions().data();
}
bool Region::isProperAncestor(Region *other) {
  while ((other = other->getParentRegion()))
    if (this == other)
      return true;
  return false;
}
Block *Region::findAncestorBlockInRegion(Block &block) {
  Block *current = &block;
  while (current && current->getParent() != this) {
    Operation *op = current->getParentOp();
    current = op ? op->getBlock() : nullptr;
  }
  return current;
}
Operation *Region::findAncestorOpInRegion(Operation &op) {
  Operation *current = &op;
  while (current && current->getParentRegion() != this)
    current = current->getParentOp();
  return current;
}
void Region::dropAllReferences() {
  for (Block &b : *this)
    b.dropAllReferences();
}
void Region::cloneInto(Region *dest, IRMapping &mapper) {
  cloneInto(dest, dest->end(), mapper);
}
void Region::cloneInto(Region *dest, iterator destPos, IRMapping &mapper) {
  assert(this != dest && "cannot clone a region into itself");
  for (Block &block : *this) {
    auto *newBlock = new Block;
    mapper.map(&block, newBlock);
    for (BlockArgument arg : block.getArguments())
      if (!mapper.contains(Value(arg)))
        mapper.map(arg, newBlock->addArgument(arg.getType(), arg.getLoc()));
    dest->getBlocks().insert(destPos, newBlock);
  }
  // An operand may be defined in a block that is cloned later, so set operands
  // and nested regions once every result is mapped.
  auto shell = Operation::CloneOptions();
  SmallVector<std::pair<Operation *, Operation *>> cloned;
  for (Block &block : *this)
    for (Operation &op : block) {
      Operation *newOp = op.clone(mapper, shell);
      mapper.lookup(&block)->push_back(newOp);
      cloned.push_back({&op, newOp});
    }
  for (auto [op, newOp] : cloned) {
    SmallVector<Value, 8> operands;
    for (Value v : op->getOperands())
      operands.push_back(v ? mapper.lookupOrDefault(v) : v);
    newOp->setOperands(operands);
    for (auto [from, to] :
         llvm::zip_equal(op->getRegions(), newOp->getRegions()))
      from.cloneInto(&to, mapper);
  }
}

//===----------------------------------------------------------------------===//
// Walks
//===----------------------------------------------------------------------===//

// The callback may erase what it is given in post-order. In pre-order it may do
// so if it returns skip.
WalkResult detail::walkOps(Block &block,
                           function_ref<WalkResult(Operation *)> fn,
                           WalkOrder order) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    WalkResult r = op.getNumRegions() ? walkOps(&op, fn, order) : fn(&op);
    if (r.wasInterrupted())
      return r;
  }
  return WalkResult::advance();
}
WalkResult detail::walkOps(Region &region,
                           function_ref<WalkResult(Operation *)> fn,
                           WalkOrder order) {
  for (Block &block : llvm::make_early_inc_range(region))
    if (walkOps(block, fn, order).wasInterrupted())
      return WalkResult::interrupt();
  return WalkResult::advance();
}
WalkResult detail::walkOps(Operation *op,
                           function_ref<WalkResult(Operation *)> fn,
                           WalkOrder order) {
  if (order == WalkOrder::PreOrder) {
    WalkResult r = fn(op);
    if (r.wasSkipped())
      return WalkResult::advance();
    if (r.wasInterrupted())
      return r;
  }
  for (Region &region : op->getRegions())
    if (walkOps(region, fn, order).wasInterrupted())
      return WalkResult::interrupt();
  return order == WalkOrder::PostOrder ? fn(op) : WalkResult::advance();
}
WalkResult detail::walkRegions(Operation *op,
                               function_ref<WalkResult(Region *)> fn,
                               WalkOrder order) {
  for (Region &region : op->getRegions()) {
    if (order == WalkOrder::PreOrder) {
      WalkResult r = fn(&region);
      if (r.wasSkipped())
        continue;
      if (r.wasInterrupted())
        return r;
    }
    for (Operation &nested : region.getOps())
      if (walkRegions(&nested, fn, order).wasInterrupted())
        return WalkResult::interrupt();
    if (order == WalkOrder::PostOrder && fn(&region).wasInterrupted())
      return WalkResult::interrupt();
  }
  return WalkResult::advance();
}
WalkResult detail::walkBlocks(Operation *op,
                              function_ref<WalkResult(Block *)> fn,
                              WalkOrder order) {
  for (Region &region : op->getRegions())
    for (Block &block : llvm::make_early_inc_range(region)) {
      if (order == WalkOrder::PreOrder) {
        WalkResult r = fn(&block);
        if (r.wasSkipped())
          continue;
        if (r.wasInterrupted())
          return r;
      }
      for (Operation &nested : block)
        if (walkBlocks(&nested, fn, order).wasInterrupted())
          return WalkResult::interrupt();
      if (order == WalkOrder::PostOrder && fn(&block).wasInterrupted())
        return WalkResult::interrupt();
    }
  return WalkResult::advance();
}
