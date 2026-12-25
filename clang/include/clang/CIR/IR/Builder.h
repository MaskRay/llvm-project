//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Builders of attributes, types and operations.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_BUILDER_H
#define CLANG_CIR_IR_BUILDER_H

#include "clang/CIR/IR/IRMapping.h"

namespace cir {
class OpBuilder;

//===----------------------------------------------------------------------===//
// Builder
//===----------------------------------------------------------------------===//

// Creates common attributes, types and locations.
class Builder {
public:
  explicit Builder(Context *context) : context(context) {}
  explicit Builder(Operation *op) : Builder(op->getContext()) {}
  Context *getContext() const { return context; }

  Location getUnknownLoc() { return UnknownLoc::get(context); }
  Location getFusedLoc(ArrayRef<Location> locs, Attribute metadata = {}) {
    return FusedLoc::get(context, locs, metadata);
  }

  template <typename Ty, typename... Args> Ty getType(Args &&...args) {
    return Ty::get(context, std::forward<Args>(args)...);
  }
  template <typename AttrT, typename... Args> AttrT getAttr(Args &&...args) {
    return AttrT::get(context, std::forward<Args>(args)...);
  }

  IntegerType getI1Type() { return getIntegerType(1); }
  IntegerType getI8Type() { return getIntegerType(8); }
  IntegerType getI16Type() { return getIntegerType(16); }
  IntegerType getI32Type() { return getIntegerType(32); }
  IntegerType getI64Type() { return getIntegerType(64); }
  IntegerType getIntegerType(unsigned width) {
    return IntegerType::get(context, width);
  }
  IntegerType getIntegerType(unsigned width, bool isSigned) {
    return IntegerType::get(
        context, width, isSigned ? IntegerType::Signed : IntegerType::Unsigned);
  }

  NamedAttribute getNamedAttr(StringRef name, Attribute val) {
    return NamedAttribute(StringAttr::get(context, name), val);
  }
  UnitAttr getUnitAttr() { return UnitAttr::get(context); }
  DictionaryAttr getDictionaryAttr(ArrayRef<NamedAttribute> value) {
    return DictionaryAttr::get(context, value);
  }
  IntegerAttr getIntegerAttr(Type type, int64_t value) {
    return IntegerAttr::get(type, value);
  }
  IntegerAttr getIntegerAttr(Type type, const APInt &value) {
    return IntegerAttr::get(type, value);
  }
  StringAttr getStringAttr(const Twine &bytes) {
    return StringAttr::get(context, bytes);
  }
  ArrayAttr getArrayAttr(ArrayRef<Attribute> value) {
    return ArrayAttr::get(context, value);
  }
  IntegerAttr getI8IntegerAttr(int8_t v) {
    return getIntegerAttr(getI8Type(), v);
  }
  IntegerAttr getI16IntegerAttr(int16_t v) {
    return getIntegerAttr(getI16Type(), v);
  }
  IntegerAttr getI32IntegerAttr(int32_t v) {
    return getIntegerAttr(getI32Type(), v);
  }
  IntegerAttr getI64IntegerAttr(int64_t v) {
    return getIntegerAttr(getI64Type(), v);
  }
  IntegerAttr getSI32IntegerAttr(int32_t v) {
    return getIntegerAttr(getIntegerType(32, true), v);
  }
  IntegerAttr getUI32IntegerAttr(uint32_t v) {
    return getIntegerAttr(getIntegerType(32, false), uint64_t(v));
  }
  DenseBoolArrayAttr getDenseBoolArrayAttr(ArrayRef<bool> v) {
    return DenseBoolArrayAttr::get(context, v);
  }
  DenseI32ArrayAttr getDenseI32ArrayAttr(ArrayRef<int32_t> v) {
    return DenseI32ArrayAttr::get(context, v);
  }
  DenseI64ArrayAttr getDenseI64ArrayAttr(ArrayRef<int64_t> v) {
    return DenseI64ArrayAttr::get(context, v);
  }
  ArrayAttr getI32ArrayAttr(ArrayRef<int32_t> values);
  ArrayAttr getI64ArrayAttr(ArrayRef<int64_t> values);
  ArrayAttr getStrArrayAttr(ArrayRef<StringRef> values);
  ArrayAttr getTypeArrayAttr(TypeRange values);

protected:
  Context *context;
};

//===----------------------------------------------------------------------===//
// OpBuilder
//===----------------------------------------------------------------------===//

// A new constant operation, or null if `value` cannot be one.
Operation *materializeConstant(OpBuilder &builder, Attribute value, Type type,
                               Location loc);

// Creates operations at an insertion point.
class OpBuilder : public Builder {
public:
  class InsertPoint {
    Block *block = nullptr;
    Block::iterator point;

  public:
    InsertPoint() = default;
    InsertPoint(Block *block, Block::iterator point)
        : block(block), point(point) {}
    bool isSet() const { return block; }
    Block *getBlock() const { return block; }
    Block::iterator getPoint() const { return point; }
  };

  struct Listener {
    virtual ~Listener();
    // `previous` is unset if the operation is new.
    virtual void notifyOperationInserted(Operation *, InsertPoint) {}
    virtual void notifyBlockInserted(Block *, Region *, Region::iterator) {}
  };

  explicit OpBuilder(Context *ctx, Listener *listener = nullptr)
      : Builder(ctx), listener(listener) {}
  explicit OpBuilder(Region *region, Listener *listener = nullptr)
      : OpBuilder(region->getContext(), listener) {
    if (!region->empty())
      setInsertionPointToStart(&region->front());
  }
  explicit OpBuilder(Region &region, Listener *listener = nullptr)
      : OpBuilder(&region, listener) {}
  explicit OpBuilder(Operation *op, Listener *listener = nullptr)
      : OpBuilder(op->getContext(), listener) {
    setInsertionPoint(op);
  }
  OpBuilder(Block *b, Block::iterator insertPoint, Listener *listener = nullptr)
      : OpBuilder(b->getParent()->getContext(), listener) {
    setInsertionPoint(b, insertPoint);
  }
  static OpBuilder atBlockBegin(Block *b, Listener *listener = nullptr) {
    return OpBuilder(b, b->begin(), listener);
  }
  static OpBuilder atBlockEnd(Block *b, Listener *listener = nullptr) {
    return OpBuilder(b, b->end(), listener);
  }
  static OpBuilder atBlockTerminator(Block *b, Listener *listener = nullptr) {
    return OpBuilder(b, Block::iterator(b->getTerminator()), listener);
  }

  void setListener(Listener *l) { listener = l; }
  Listener *getListener() const { return listener; }

  // Restores the insertion point when destroyed.
  class InsertionGuard {
  public:
    InsertionGuard(OpBuilder &builder)
        : builder(&builder), ip(builder.saveInsertionPoint()) {}
    InsertionGuard(InsertionGuard &&o) : builder(o.builder), ip(o.ip) {
      o.builder = nullptr;
    }
    InsertionGuard(const InsertionGuard &) = delete;
    ~InsertionGuard() {
      if (builder)
        builder->restoreInsertionPoint(ip);
    }

  private:
    OpBuilder *builder;
    InsertPoint ip;
  };

  void clearInsertionPoint() {
    block = nullptr;
    insertPoint = Block::iterator();
  }
  InsertPoint saveInsertionPoint() const { return {block, insertPoint}; }
  void restoreInsertionPoint(InsertPoint ip) {
    if (ip.isSet())
      setInsertionPoint(ip.getBlock(), ip.getPoint());
    else
      clearInsertionPoint();
  }
  void setInsertionPoint(Block *b, Block::iterator point) {
    block = b;
    insertPoint = point;
  }
  void setInsertionPoint(Operation *op) {
    setInsertionPoint(op->getBlock(), Block::iterator(op));
  }
  void setInsertionPointAfter(Operation *op) {
    setInsertionPoint(op->getBlock(), ++Block::iterator(op));
  }
  void setInsertionPointAfterValue(Value val) {
    if (Operation *op = val.getDefiningOp())
      setInsertionPointAfter(op);
    else
      setInsertionPointToStart(llvm::cast<BlockArgument>(val).getOwner());
  }
  void setInsertionPointToStart(Block *b) { setInsertionPoint(b, b->begin()); }
  void setInsertionPointToEnd(Block *b) { setInsertionPoint(b, b->end()); }
  Block *getInsertionBlock() const { return block; }
  Block::iterator getInsertionPoint() const { return insertPoint; }
  Block *getBlock() const { return block; }

  Block *createBlock(Region *parent, Region::iterator insertPt = {},
                     TypeRange argTypes = {}, ArrayRef<Location> locs = {});
  Block *createBlock(Block *insertBefore, TypeRange argTypes = {},
                     ArrayRef<Location> locs = {});

  Operation *insert(Operation *op);
  Operation *create(OperationState &state) {
    return insert(Operation::create(state));
  }
  Operation *create(OperationState &&state) { return create(state); }
  template <typename OpTy, typename... Args>
  OpTy create(Location loc, Args &&...args) {
    return OpTy::create(*this, loc, std::forward<Args>(args)...);
  }

  // Create an op and fold it. Returns the folded value if that succeeded.
  template <typename OpTy, typename... Args>
  Value createOrFold(Location loc, Args &&...args) {
    OperationState state(loc, OpTy::info);
    OpTy::build(*this, state, std::forward<Args>(args)...);
    Operation *op = Operation::create(state);
    if (block)
      block->getOperations().insert(insertPoint, op);
    SmallVector<Value, 1> results;
    if (succeeded(tryFold(op, results)) && !results.empty()) {
      op->erase();
      return results.front();
    }
    if (block && listener)
      listener->notifyOperationInserted(op, {});
    return op->getResult(0);
  }
  // Folds to existing values or constants, which are created if needed.
  LogicalResult tryFold(Operation *op, SmallVectorImpl<Value> &results);

  Operation *clone(Operation &op, IRMapping &mapper);
  Operation *clone(Operation &op);
  Operation *cloneWithoutRegions(Operation &op, IRMapping &mapper) {
    return insert(op.cloneWithoutRegions(mapper));
  }
  Operation *cloneWithoutRegions(Operation &op) {
    return insert(op.cloneWithoutRegions());
  }
  template <typename OpT> OpT cloneWithoutRegions(OpT op) {
    return llvm::cast<OpT>(cloneWithoutRegions(*op.getOperation()));
  }
  void cloneRegionBefore(Region &region, Region &parent,
                         Region::iterator before, IRMapping &mapping);
  void cloneRegionBefore(Region &region, Region &parent,
                         Region::iterator before);
  void cloneRegionBefore(Region &region, Block *before);

protected:
  Listener *listener;

private:
  Block *block = nullptr;
  Block::iterator insertPoint;
};

// An OpBuilder that carries the location of the operations it creates.
class ImplicitLocOpBuilder : public OpBuilder {
public:
  template <typename... T>
  ImplicitLocOpBuilder(Location loc, T &&...operands)
      : OpBuilder(std::forward<T>(operands)...), curLoc(loc) {}
  Location getLoc() const { return curLoc; }
  void setLoc(Location loc) { curLoc = loc; }
  using OpBuilder::create;
  template <typename OpTy, typename... Args> OpTy create(Args &&...args) {
    return OpBuilder::create<OpTy>(curLoc, std::forward<Args>(args)...);
  }

private:
  Location curLoc;
};

} // namespace cir

#endif // CLANG_CIR_IR_BUILDER_H
