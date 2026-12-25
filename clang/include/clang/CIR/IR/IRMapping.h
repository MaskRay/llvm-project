//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_IRMAPPING_H
#define CLANG_CIR_IR_IRMAPPING_H

#include "clang/CIR/IR/Operation.h"

namespace cir {

// What the values, blocks and operations of cloned IR map to.
class IRMapping {
public:
  void map(Value from, Value to) { values[from] = to; }
  void map(Block *from, Block *to) { blocks[from] = to; }
  void map(Operation *from, Operation *to) { ops[from] = to; }
  void map(ValueRange from, ValueRange to) {
    for (auto [f, t] : llvm::zip_equal(from, to))
      map(f, t);
  }
  Value lookupOrNull(Value v) const { return values.lookup(v); }
  Block *lookupOrNull(Block *b) const { return blocks.lookup(b); }
  Operation *lookupOrNull(Operation *op) const { return ops.lookup(op); }
  template <typename T> auto lookupOrDefault(T from) const {
    auto to = lookupOrNull(from);
    return to ? to : from;
  }
  template <typename T> auto lookup(T from) const {
    auto to = lookupOrNull(from);
    assert(to && "expected the entity to be mapped");
    return to;
  }
  template <typename T> bool contains(T from) const {
    return bool(lookupOrNull(from));
  }
  void erase(Value v) { values.erase(v); }

private:
  DenseMap<Value, Value> values;
  DenseMap<Block *, Block *> blocks;
  DenseMap<Operation *, Operation *> ops;
};

} // namespace cir

#endif // CLANG_CIR_IR_IRMAPPING_H
