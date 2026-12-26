//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Applies random changes to a function and to a model of it that has no use
// counts, lists or reused memory, and compares the two.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Hooks.h"
#include "llvm/Support/raw_ostream.h"

#include <gtest/gtest.h>
#include <list>
#include <random>

using namespace cir;

namespace {

struct ModelOp;
// Arguments are the results of an operation that is not in a block.
struct ModelValue {
  ModelOp *def;
  unsigned index;
  bool operator==(ModelValue o) const {
    return def == o.def && index == o.index;
  }
};
struct ModelOp {
  Operation op;
  unsigned block;
  unsigned numResults;
  std::vector<ModelValue> operands;
};

class MutationTest : public testing::TestWithParam<unsigned> {
protected:
  static constexpr unsigned numBlocks = 3;

  Context context;
  Owning<Module> module;
  FuncOp func;
  std::optional<Users> users;
  Type type = IntType::get(&context, 32, true);
  Location loc = UnknownLoc::get(&context);
  std::mt19937 random{GetParam()};

  std::vector<Block> blocks;
  ModelOp arguments[numBlocks];
  std::vector<ModelOp *> order[numBlocks];
  std::list<ModelOp> storage;

  void SetUp() override {
    module = parseModule(
        "module {\n  cir.func @f() {\n    cir.return\n  }\n}\n", &context);
    ASSERT_TRUE(module);
    func = *module->getOps<FuncOp>().begin();
    blocks.push_back(func.getBody().front());
    blocks[0].clear();
    while (blocks.size() != numBlocks)
      blocks.push_back(func.getBody().emplaceBlock(&context));
    for (unsigned i = 0; i != numBlocks; ++i)
      arguments[i] = {Operation(), i, 0, {}};
    users.emplace(context);
  }

  // Less than `n`.
  unsigned pick(unsigned n) { return random() % n; }

  Value getValue(ModelValue v) {
    return v.def->op ? Value(v.def->op.getResult(v.index))
                     : Value(blocks[v.def->block].getArgument(v.index));
  }
  std::optional<ModelValue> pickValue() {
    unsigned b = pick(numBlocks), i = pick(order[b].size() + 1);
    ModelOp *def = i ? order[b][i - 1] : &arguments[b];
    if (!def->numResults)
      return std::nullopt;
    return ModelValue{def, pick(def->numResults)};
  }
  std::vector<ModelValue> pickValues(unsigned max) {
    std::vector<ModelValue> values;
    for (unsigned n = pick(max + 1); n; --n)
      if (auto v = pickValue())
        values.push_back(*v);
    return values;
  }
  SmallVector<Value> getValues(ArrayRef<ModelValue> values) {
    SmallVector<Value> result;
    for (ModelValue v : values)
      result.push_back(getValue(v));
    return result;
  }
  ModelOp *pickOp() {
    unsigned b = pick(numBlocks);
    return order[b].empty() ? nullptr : order[b][pick(order[b].size())];
  }
  Block::iterator getPosition(unsigned block, unsigned index) {
    return index == order[block].size() ? blocks[block].end()
                                        : order[block][index]->op.getIterator();
  }
  unsigned getIndex(ModelOp *op) {
    return llvm::find(order[op->block], op) - order[op->block].begin();
  }

  template <typename FnT> void forEachModelUse(ModelValue v, FnT fn) {
    for (auto &ops : order)
      for (ModelOp *op : ops)
        for (auto [i, operand] : llvm::enumerate(op->operands))
          if (operand == v)
            fn(op, i, operand);
  }
  std::vector<std::pair<Operation, unsigned>> getModelUses(ModelValue v) {
    std::vector<std::pair<Operation, unsigned>> uses;
    forEachModelUse(v, [&](ModelOp *op, unsigned i, ModelValue &) {
      uses.emplace_back(op->op, i);
    });
    return uses;
  }

  void insertModel(Operation op, unsigned block, unsigned index,
                   std::vector<ModelValue> operands) {
    storage.push_back({op, block, op.getNumResults(), std::move(operands)});
    order[block].insert(order[block].begin() + index, &storage.back());
  }
  void create() {
    // Enough operands for sizes that are and that are not reused.
    std::vector<ModelValue> operands = pickValues(pick(8) ? 4 : 12);
    SmallVector<Type> types(pick(pick(8) ? 3 : 12), type);
    Operation op =
        Operation::create(loc, YieldOp::info, types, getValues(operands));
    unsigned block = pick(numBlocks), index = pick(order[block].size() + 1);
    blocks[block].insert(getPosition(block, index), op);
    if (pick(2))
      users->add(op);
    insertModel(op, block, index, std::move(operands));
  }
  void clone() {
    ModelOp *from = pickOp();
    if (!from)
      return;
    Operation op = from->op.clone();
    unsigned block = pick(numBlocks), index = pick(order[block].size() + 1);
    blocks[block].insert(getPosition(block, index), op);
    insertModel(op, block, index, from->operands);
  }
  void erase() {
    ModelOp *op = pickOp();
    if (!op)
      return;
    for (unsigned i = 0; i != op->numResults; ++i)
      if (!getModelUses({op, i}).empty())
        return;
    order[op->block].erase(order[op->block].begin() + getIndex(op));
    op->op.erase();
    storage.remove_if([&](ModelOp &o) { return &o == op; });
  }
  void setOperands() {
    ModelOp *op = pickOp();
    if (!op)
      return;
    unsigned size = op->operands.size(), start = pick(size + 1),
             length = pick(size - start + 1);
    std::vector<ModelValue> values = pickValues(3);
    if (length && values.size() == 1 && pick(2)) {
      op->op.setOperand(start, getValue(values[0]));
      length = 1;
    } else {
      op->op.setOperands(start, length, getValues(values));
    }
    auto it = op->operands.erase(op->operands.begin() + start,
                                 op->operands.begin() + start + length);
    op->operands.insert(it, values.begin(), values.end());
  }
  void replaceUses() {
    auto from = pickValue(), to = pickValue();
    if (!from || !to || *from == *to)
      return;
    switch (pick(3)) {
    case 0:
      getValue(*from).replaceAllUsesWith(context, getValue(*to));
      break;
    case 1:
      users->replaceAllUsesWith(getValue(*from), getValue(*to));
      break;
    case 2:
      getValue(*from).moveUsesTo(context, getValue(*to));
      break;
    }
    forEachModelUse(*from, [&](ModelOp *, unsigned, ModelValue &operand) {
      operand = *to;
    });
  }
  // Moves some operations that are next to each other.
  void move() {
    unsigned from = pick(numBlocks), to = pick(numBlocks);
    unsigned first = pick(order[from].size() + 1),
             last = first + pick(order[from].size() - first + 1),
             where = pick(order[to].size() + 1);
    if (from == to && first <= where && where < last)
      return;
    if (last - first == 1 && pick(2))
      order[from][first]->op.moveBefore(blocks[to], getPosition(to, where));
    else
      blocks[to].splice(getPosition(to, where), blocks[from],
                        getPosition(from, first), getPosition(from, last));
    std::vector<ModelOp *> moved(order[from].begin() + first,
                                 order[from].begin() + last);
    order[from].erase(order[from].begin() + first, order[from].begin() + last);
    if (from == to && where >= last)
      where -= last - first;
    order[to].insert(order[to].begin() + where, moved.begin(), moved.end());
    for (ModelOp *op : moved)
      op->block = to;
  }
  // Makes the uses of the arguments from `index` on refer to ones `by` later.
  void shiftArguments(ModelOp &args, unsigned index, int by) {
    for (auto &ops : order)
      for (ModelOp *op : ops)
        for (ModelValue &operand : op->operands)
          if (operand.def == &args && operand.index >= index)
            operand.index += by;
    args.numResults += by;
  }
  void changeArguments() {
    unsigned b = pick(numBlocks);
    ModelOp &args = arguments[b];
    unsigned index = pick(args.numResults + 1);
    if (args.numResults < 12 && pick(2)) {
      blocks[b].insertArgument(index, type, loc);
      shiftArguments(args, index, 1);
    } else if (index != args.numResults &&
               getModelUses({&args, index}).empty()) {
      blocks[b].eraseArgument(index);
      shiftArguments(args, index, -1);
    }
  }

  void checkUses(ModelValue v) {
    auto expected = getModelUses(v);
    ASSERT_TRUE(getValue(v).hasNUses(context, expected.size()));
    std::vector<std::pair<Operation, unsigned>> actual;
    for (OpOperand *use : users->getUses(getValue(v)))
      actual.emplace_back(use->getOwner(), use->getOperandNumber());
    ASSERT_TRUE(std::is_permutation(actual.begin(), actual.end(),
                                    expected.begin(), expected.end()));
  }
  void checkAll() {
    checkConsistency(*module);
    for (unsigned b = 0; b != numBlocks; ++b) {
      ASSERT_EQ(blocks[b].getNumArguments(), arguments[b].numResults);
      ASSERT_TRUE(llvm::equal(
          blocks[b],
          llvm::map_range(order[b], [](ModelOp *o) { return o->op; })));
      ASSERT_TRUE(
          llvm::equal(llvm::make_range(blocks[b].rbegin(), blocks[b].rend()),
                      llvm::map_range(llvm::reverse(order[b]),
                                      [](ModelOp *o) { return o->op; })));
      for (ModelOp *op : order[b]) {
        ASSERT_EQ(op->op.getBlock(), blocks[b]);
        ASSERT_EQ(op->op.getNumResults(), op->numResults);
        ASSERT_TRUE(llvm::equal(op->op.getOperands(), getValues(op->operands)));
        for (unsigned i = 0; i != op->numResults; ++i) {
          ASSERT_EQ(getValue({op, i}).getDefiningOp(context), op->op);
          checkUses({op, i});
        }
      }
    }
  }
};

TEST_P(MutationTest, Model) {
  for (unsigned step = 0; step != 3000; ++step) {
    switch (pick(12)) {
    case 0:
    case 1:
      create();
      break;
    case 2:
      clone();
      break;
    case 3:
    case 4:
    case 5:
      erase();
      break;
    case 6:
    case 7:
      setOperands();
      break;
    case 8:
      replaceUses();
      break;
    case 9:
    case 10:
      move();
      break;
    case 11:
      changeArguments();
      break;
    }
    if (auto v = pickValue())
      ASSERT_NO_FATAL_FAILURE(checkUses(*v)) << "step " << step;
    ModelOp *a = pickOp(), *b = pickOp();
    if (a && b && a != b && a->block == b->block)
      ASSERT_EQ(a->op.isBeforeInBlock(b->op), getIndex(a) < getIndex(b))
          << "step " << step;
    if (step % 50 == 0)
      ASSERT_NO_FATAL_FAILURE(checkAll()) << "step " << step;
  }
  ASSERT_NO_FATAL_FAILURE(checkAll());

  // A clone has the same operations with its own values.
  Owning<Operation> copy(func.clone());
  std::string text, copyText;
  llvm::raw_string_ostream(text) << func;
  llvm::raw_string_ostream(copyText) << copy.get();
  EXPECT_EQ(text, copyText);
  ASSERT_NO_FATAL_FAILURE(checkAll());
}

INSTANTIATE_TEST_SUITE_P(Seeds, MutationTest, testing::Range(0u, 4u));

} // namespace
