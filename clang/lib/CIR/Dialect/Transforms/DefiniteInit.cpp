//===- DefiniteInit.cpp - Remove needless automatic initializations -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CIRGen marks where a variable without an initializer is declared with
// cir.auto_init. This pass finds the reads that may see the uninitialized
// value. It erases the markers of variables without such a read, and adds one
// to each jump that may bypass the declaration on the way to such a read.
//
// A variable is uninitialized from its marker, which precedes its other uses
// in the source, so one walk over the structured operations suffices: a jump
// back adds nothing to the state at its target. If one would, all markers of
// the function are kept.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRConstantFolding.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/DataLayout.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace cir;

namespace {
// The state of the variables, one bit for each part of one: a scalar, an array
// or the padding of a record.
struct State {
  // Not reached the marker since the function was entered.
  llvm::BitVector unmarked;
  // Not written since the marker.
  llvm::BitVector uninit;
  bool reachable = false;

  void merge(const State &other) {
    if (!other.reachable)
      return;
    if (!reachable) {
      *this = other;
      return;
    }
    unmarked |= other.unmarked;
    uninit |= other.uninit;
  }
};

struct Variable {
  AllocaOp alloca;
  llvm::SmallVector<AutoInitOp, 1> markers;
  unsigned begin = 0, end = 0;
  // The position of the first marker.
  unsigned position = UINT_MAX;
  // Whether a read may see the value left by a marker, or by the alloca.
  bool readsMarked = false, readsUnmarked = false;
};

// What an operation does to the parts [begin, end) of a variable.
struct Access {
  enum Kind { Read, Write, Mark } kind;
  unsigned variable, begin, end;
};

// An address in a variable: that of an object of `size` bytes that consists of
// the parts [begin, end) if `atStart`, or else somewhere in it.
struct Place {
  Value address;
  unsigned variable, begin, end;
  uint64_t size;
  bool atStart;
};

class DefiniteInit {
public:
  DefiniteInit(FuncOp func, const DataLayout &layout, Users &users)
      : func(func), layout(layout), users(users), folder(func.getBody()) {}
  void run();

private:
  struct BoolSplit {
    State ifTrue, ifFalse;
  };

  unsigned getNumParts(Type type);
  void collectAccesses(unsigned variable);
  void addUses(const Place &place, llvm::SmallVectorImpl<Place> &worklist);
  void addAccess(Operation op, Access::Kind kind, unsigned variable,
                 unsigned begin, unsigned end) {
    accesses[op].push_back({kind, variable, begin, end});
  }

  void apply(Operation op);
  void visit(Operation op);
  // Leaves `cur` in the state in which control falls out of the region, and
  // adds it to `value` by the boolean that the region yields.
  void visitRegion(Region region, BoolSplit *value = nullptr);
  void visitTerminator(Operation op);
  void visitLoop(LoopOpInterface loop);
  void visitSwitch(SwitchOp op);
  void visitTernary(TernaryOp op);
  // Visits a region that is entered from anywhere in what was visited since
  // `entry`, when there were `numMarks` marks.
  void visitExceptional(Region region, const State &entry, size_t numMarks);
  void visitUnknown(Operation op);
  BoolSplit split(Value condition);
  bool bypasses(Operation jump, unsigned jumpPosition, const Variable &var);
  void addMarker(Operation op, Variable &var);
  void jumpBack(const State &from, const State &to);

  FuncOp func;
  const DataLayout &layout;
  Users &users;
  ConstantFolder folder;
  llvm::SmallVector<Variable, 0> variables;
  llvm::DenseMap<Operation, llvm::SmallVector<Access, 1>> accesses;
  llvm::DenseMap<Type, unsigned> numParts;

  State cur;
  // The cleanups that cover what is being visited, with the state and the
  // number of marks where each one starts.
  struct Cleanup {
    CleanupOp op;
    State entry;
    size_t numMarks;
  };
  llvm::SmallVector<Cleanup, 0> cleanups;
  State *yielded = nullptr, *breaks = nullptr, *continues = nullptr;
  BoolSplit *yieldedBool = nullptr;
  // The state after `lastBool` was computed, by its value.
  Value lastBool;
  BoolSplit lastSplit;
  struct SwitchScope {
    State entry;
    bool hasDefault = false;
  };
  SwitchScope *switchScope = nullptr;
  llvm::DenseMap<Block, State> blockEntry, visitedBlocks;
  llvm::DenseMap<LabelAttr, State> gotos, labels;
  // The variables marked so far, in order.
  llvm::SmallVector<unsigned> marks;
  // How many operations were visited.
  unsigned position = 0;
  llvm::SmallVector<std::pair<Operation, unsigned>, 0> jumps;
  llvm::DenseMap<LabelAttr, std::pair<Operation, unsigned>> labelPositions;
  bool hasJumps = false, gaveUp = false;
};
} // namespace

// Larger records are one part.
static constexpr unsigned maxParts = 64;

// Only an access of the same kind covers an object of unknown size.
static constexpr uint64_t unknownSize = UINT64_MAX;

static uint64_t getSize(const DataLayout &layout, Type type) {
  llvm::TypeSize size = layout.getTypeAllocSize(type);
  return size.isScalable() ? unknownSize : size.getFixedValue();
}

// Whether `type` is stored as x86_fp80, which is 10 of its 16 bytes.
static bool storeLeavesPadding(Type type) {
  if (auto complex = dyn_cast<ComplexType>(type))
    type = complex.getElementType();
  auto fp = dyn_cast<FPTypeInterface>(type);
  return fp && &fp.getFloatSemantics() == &llvm::APFloat::x87DoubleExtended();
}

unsigned DefiniteInit::getNumParts(Type type) {
  auto record = dyn_cast<StructType>(type);
  if (!record || !record.isComplete())
    return 1;
  if (auto it = numParts.find(type); it != numParts.end())
    return it->second;
  unsigned parts = 0;
  uint64_t size = 0;
  bool hasPadding = record.getPadded();
  for (Type member : record.getMembers()) {
    parts += getNumParts(member);
    size += getSize(layout, member);
    hasPadding |= storeLeavesPadding(member);
  }
  // The last part is the padding.
  if (size != getSize(layout, type) || hasPadding || !parts)
    ++parts;
  if (parts > maxParts)
    parts = 1;
  return numParts[type] = parts;
}

void DefiniteInit::addUses(const Place &place,
                           llvm::SmallVectorImpl<Place> &worklist) {
  Value address = place.address;
  unsigned var = place.variable, begin = place.begin, end = place.end;
  uint64_t size = place.size;
  bool atStart = place.atStart;
  uint64_t objectSize = 0;
  Type object = cast<PointerType>(address.getType(func.getBody())).getPointee();
  if (isSized(object))
    objectSize = getSize(layout, object);
  // An access of `accessSize` bytes at the address.
  auto access = [&](Operation op, Access::Kind kind, uint64_t accessSize) {
    bool covers =
        accessSize == unknownSize ? size == unknownSize : accessSize >= size;
    if (kind == Access::Read && accessSize > (atStart ? size : objectSize))
      // It goes on in the parts that follow.
      addAccess(op, kind, var, variables[var].begin, variables[var].end);
    else if (kind != Access::Write || (atStart && covers))
      addAccess(op, kind, var, begin, end);
  };
  auto constantSize = [&](Value length, uint64_t otherwise) -> uint64_t {
    auto constant = length.getDefiningOp<ConstantOp>(func.getBody());
    auto value = constant ? dyn_cast<IntAttr>(constant.getValue()) : IntAttr();
    return value ? value.getValue().getLimitedValue() : otherwise;
  };
  auto derive = [&](Value result, bool resultAtStart) {
    worklist.push_back({result, var, begin, end, size, resultAtStart});
  };

  for (OpOperand *use : users.getUses(address)) {
    Operation op = use->getOwner();
    llvm::TypeSwitch<Operation>(op)
        .Case([&](AutoInitOp) {
          access(op, Access::Mark, 0);
          variables[var].markers.push_back(cast<AutoInitOp>(op));
        })
        .Case<LifetimeStartOp, LifetimeEndOp>([](auto) {})
        .Case([&](LoadOp) { access(op, Access::Read, objectSize); })
        .Case([&](StoreOp store) {
          if (store.getValue() == address)
            access(op, Access::Read, unknownSize);
          else
            access(op, Access::Write, objectSize);
        })
        .Case([&](CopyOp copy) {
          if (copy.getSrc() == address)
            access(op, Access::Read, objectSize);
          else if (!copy.getSkipTailPadding())
            access(op, Access::Write, objectSize);
        })
        .Case([&](MemSetOp memset) {
          access(op, Access::Write, constantSize(memset.getLen(), 0));
        })
        .Case<MemCpyOp, MemMoveOp>([&](auto memcpy) {
          if (memcpy.getSrc() == address)
            access(op, Access::Read,
                   constantSize(memcpy.getLen(), unknownSize));
          else
            access(op, Access::Write, constantSize(memcpy.getLen(), 0));
        })
        .Case([&](GetMemberOp member) {
          auto record = dyn_cast<StructType>(object);
          if (!record || !atStart || objectSize != size ||
              getNumParts(record) != end - begin || getNumParts(record) == 1) {
            // The size tells whether an access to the member covers the object.
            derive(member.getResult(),
                   atStart && (isa<UnionType>(object) || !member.getIndex()));
            return;
          }
          unsigned first = begin;
          for (unsigned i = 0; i != member.getIndex(); ++i)
            first += getNumParts(record.getMembers()[i]);
          Type type = record.getMembers()[member.getIndex()];
          worklist.push_back({member.getResult(), var, first,
                              first + getNumParts(type), getSize(layout, type),
                              true});
        })
        .Case([&](GetElementOp element) { derive(element.getResult(), false); })
        .Case([&](PtrStrideOp stride) {
          // Unless this is an element of an array, the result is past the part.
          if (size > objectSize)
            derive(stride.getResult(), false);
          else
            worklist.push_back({stride.getResult(), var, variables[var].begin,
                                variables[var].end, unknownSize, false});
        })
        .Case([&](CastOp cast) {
          if (cast.getKind() == CastKind::bitcast ||
              cast.getKind() == CastKind::array_to_ptrdecay ||
              cast.getKind() == CastKind::address_space)
            derive(cast.getResult(), atStart);
          else
            addAccess(op, Access::Read, var, variables[var].begin,
                      variables[var].end);
        })
        .Case([&](GetBitfieldOp) { access(op, Access::Read, 0); })
        // The other bits of the storage keep their value.
        .Case([&](SetBitfieldOp set) {
          if (set.getSrc() == address)
            access(op, Access::Read, 0);
        })
        // The address escapes, and any part of the variable may be read.
        .Default([&](Operation) {
          addAccess(op, Access::Read, var, variables[var].begin,
                    variables[var].end);
        });
  }
}

void DefiniteInit::collectAccesses(unsigned index) {
  Variable &var = variables[index];
  llvm::SmallVector<Place> worklist;
  Type type = var.alloca.getAllocaType();
  uint64_t size = var.alloca.isDynamic() ? unknownSize : getSize(layout, type);
  worklist.push_back(
      {var.alloca.getResult(), index, var.begin, var.end, size, true});
  while (!worklist.empty())
    addUses(worklist.pop_back_val(), worklist);
}

void DefiniteInit::apply(Operation op) {
  auto it = accesses.find(op);
  if (it == accesses.end())
    return;
  for (const Access &access : it->second)
    if (access.kind == Access::Mark) {
      marks.push_back(access.variable);
      Variable &var = variables[access.variable];
      var.position = std::min(var.position, position);
    }
  if (!cur.reachable)
    return;
  // The operation reads before it writes.
  for (const Access &access : it->second) {
    if (access.kind != Access::Read)
      continue;
    Variable &var = variables[access.variable];
    auto anyOf = [&](const llvm::BitVector &bits) {
      return bits.find_first_in(access.begin, access.end) != -1;
    };
    var.readsMarked |= anyOf(cur.uninit);
    var.readsUnmarked |= anyOf(cur.unmarked);
  }
  for (const Access &access : it->second) {
    if (access.kind == Access::Read)
      continue;
    lastBool = {};
    cur.unmarked.reset(access.begin, access.end);
    if (access.kind == Access::Mark)
      cur.uninit.set(access.begin, access.end);
    else
      cur.uninit.reset(access.begin, access.end);
  }
}

// `to` was visited without knowing about the jump `from`.
void DefiniteInit::jumpBack(const State &from, const State &to) {
  if (!from.reachable)
    return;
  if (!to.reachable) {
    gaveUp = true;
    return;
  }
  // A variable that was not marked at `to` is marked before its uses there, or
  // a use has been found to need the value the alloca has.
  llvm::BitVector uninit = from.uninit;
  uninit.reset(to.unmarked);
  gaveUp |= uninit.test(to.uninit) || from.unmarked.test(to.unmarked);
}

DefiniteInit::BoolSplit DefiniteInit::split(Value condition) {
  if (std::optional<bool> value = folder.foldBool(condition))
    return *value ? BoolSplit{cur, {}} : BoolSplit{{}, cur};
  if (lastBool && condition == lastBool)
    return lastSplit;
  if (auto notOp = condition.getDefiningOp<NotOp>(func.getBody())) {
    BoolSplit result = split(notOp.getInput());
    std::swap(result.ifTrue, result.ifFalse);
    return result;
  }
  return {cur, cur};
}

void DefiniteInit::visitTerminator(Operation op) {
  auto branchTo = [&](Block block) {
    if (auto it = visitedBlocks.find(block); it != visitedBlocks.end())
      jumpBack(cur, it->second);
    else
      blockEntry[block].merge(cur);
  };
  llvm::TypeSwitch<Operation>(op)
      .Case([&](YieldOp yield) {
        if (yieldedBool && yield.getNumOperands() == 1) {
          BoolSplit value = split(yield.getOperand(0));
          yieldedBool->ifTrue.merge(value.ifTrue);
          yieldedBool->ifFalse.merge(value.ifFalse);
        }
        yielded->merge(cur);
      })
      .Case([&](ConditionOp condition) {
        BoolSplit value = split(condition.getCondition());
        yieldedBool->ifTrue.merge(value.ifTrue);
        yieldedBool->ifFalse.merge(value.ifFalse);
      })
      .Case([&](BreakOp) { breaks->merge(cur); })
      .Case([&](ContinueOp) { continues->merge(cur); })
      .Case([&](GotoOp jump) {
        LabelAttr label = jump.getLabelAttr();
        jumps.push_back({jump, position});
        if (auto it = labels.find(label); it != labels.end())
          jumpBack(cur, it->second);
        else
          gotos[label].merge(cur);
      })
      .Case([&](IndirectGotoOp) { gaveUp = true; })
      // These have no successor, or an unknown one that is a terminator of a
      // region.
      .Default([&](Operation op) {
        for (Block block : op.getSuccessors())
          branchTo(block);
      });
  cur.reachable = false;
}

void DefiniteInit::visitRegion(Region region, BoolSplit *value) {
  State exit;
  {
    llvm::SaveAndRestore savedYielded(yielded, &exit);
    llvm::SaveAndRestore savedBool(yieldedBool, value);
    for (Block block : region) {
      if (block != region.front()) {
        cur = blockEntry.lookup(block);
        lastBool = {};
      }
      if (!region.hasOneBlock())
        visitedBlocks.try_emplace(block, cur);
      for (Operation op : block)
        visit(op);
      // An implicit cir.yield.
      exit.merge(cur);
    }
  }
  cur = std::move(exit);
}

void DefiniteInit::visitLoop(LoopOpInterface loop) {
  const State head = cur;
  State exit, next;
  BoolSplit condition;
  auto visitCondition = [&] { visitRegion(loop.getCond(), &condition); };
  auto visitBody = [&] {
    llvm::SaveAndRestore savedBreaks(breaks, &exit);
    llvm::SaveAndRestore savedContinues(continues, &next);
    visitRegion(loop.getBody());
    cur.merge(next);
  };

  const size_t numMarks = marks.size();
  if (isa<DoWhileOp>(loop)) {
    visitBody();
    visitCondition();
    cur = std::move(condition.ifTrue);
  } else {
    visitCondition();
    cur = std::move(condition.ifTrue);
    visitBody();
    if (Region step = loop.maybeGetStep())
      visitRegion(step);
  }
  jumpBack(cur, head);
  if (Region cleanup = loop.maybeGetCleanup())
    visitExceptional(cleanup, head, numMarks);
  cur = std::move(condition.ifFalse);
  cur.merge(exit);
}

void DefiniteInit::visitSwitch(SwitchOp op) {
  SwitchScope scope{cur};
  State exit;
  jumps.push_back({op, position});
  cur.reachable = false;
  {
    llvm::SaveAndRestore savedBreaks(breaks, &exit);
    llvm::SaveAndRestore savedSwitch(switchScope, &scope);
    visitRegion(op.getBody());
  }
  cur.merge(exit);
  if (!scope.hasDefault)
    cur.merge(scope.entry);
}

void DefiniteInit::visitTernary(TernaryOp op) {
  BoolSplit condition = split(op.getCond()), result;
  State exit;
  bool isBool = op.getResult() && isa<BoolType>(op.getResult().getType(op));
  BoolSplit *value = isBool ? &result : nullptr;
  cur = std::move(condition.ifTrue);
  lastBool = {};
  visitRegion(op.getTrueRegion(), value);
  exit = std::move(cur);
  cur = std::move(condition.ifFalse);
  lastBool = {};
  visitRegion(op.getFalseRegion(), value);
  cur.merge(exit);
  lastBool = isBool ? op.getResult() : Value();
  lastSplit = std::move(result);
}

void DefiniteInit::visitExceptional(Region region, const State &entry,
                                    size_t numMarks) {
  if (region.empty())
    return;
  State after = std::move(cur);
  cur = entry;
  if (!cur.reachable) {
    // A jump or a case may have entered the code before.
    gaveUp |= after.reachable || hasJumps;
  } else {
    for (unsigned index : llvm::drop_begin(marks, numMarks)) {
      cur.unmarked.reset(variables[index].begin, variables[index].end);
      cur.uninit.set(variables[index].begin, variables[index].end);
    }
  }
  lastBool = {};
  visitRegion(region);
  std::swap(cur, after);
  // What the region wrote is ignored. The caller wants its end after a try.
  if (isa<TryOp>(region.getParentOp()))
    cur.merge(after);
  lastBool = {};
}

// Keeps the markers of the variables used in `op`.
void DefiniteInit::visitUnknown(Operation op) {
  op.walk([&](Operation nested) {
    gaveUp |= isa<GotoOp, IndirectGotoOp, LabelOp>(nested);
    auto it = accesses.find(nested);
    if (it == accesses.end())
      return;
    for (const Access &access : it->second) {
      variables[access.variable].readsMarked = true;
      variables[access.variable].readsUnmarked |= hasJumps;
    }
  });
}

void DefiniteInit::visit(Operation op) {
  ++position;
  if (op.getNumRegions() != 0) {
    apply(op);
    const size_t numMarks = marks.size();
    llvm::TypeSwitch<Operation>(op)
        .Case([&](ScopeOp scope) { visitRegion(scope.getScopeRegion()); })
        .Case([&](IfOp ifOp) {
          BoolSplit condition = split(ifOp.getCondition());
          cur = std::move(condition.ifTrue);
          lastBool = {};
          visitRegion(ifOp.getThenRegion());
          std::swap(cur, condition.ifFalse);
          if (!ifOp.getElseRegion().empty())
            visitRegion(ifOp.getElseRegion());
          cur.merge(condition.ifFalse);
        })
        .Case([&](LoopOpInterface loop) { visitLoop(loop); })
        .Case([&](SwitchOp switchOp) { visitSwitch(switchOp); })
        .Case([&](CaseOp caseOp) {
          cur.merge(switchScope->entry);
          switchScope->hasDefault |= caseOp.getKind() == CaseOpKind::Default;
          visitRegion(caseOp.getCaseRegion());
        })
        .Case([&](CleanupScopeOp scope) {
          const size_t numCleanups = cleanups.size();
          visitRegion(scope.getBodyRegion());
          while (cleanups.size() != numCleanups) {
            auto [cleanup, entry, numMarks] = cleanups.pop_back_val();
            visitExceptional(cleanup.getCleanupRegion(), entry, numMarks);
          }
        })
        .Case([&](CleanupOp cleanup) {
          cleanups.push_back({cleanup, cur, numMarks});
        })
        .Case([&](TryOp tryOp) {
          const State entry = cur;
          visitRegion(tryOp.getTryRegion());
          const size_t tryMarks = marks.size();
          for (Region handler : tryOp.getHandlerRegions()) {
            // A handler does not enter another one.
            llvm::SmallVector<unsigned> later(marks.begin() + tryMarks,
                                              marks.end());
            marks.truncate(tryMarks);
            visitExceptional(handler, entry, numMarks);
            marks.append(later);
          }
        })
        .Case([&](TernaryOp ternary) { visitTernary(ternary); })
        .Default([&](Operation) { visitUnknown(op); });
    if (!isa<TernaryOp>(op))
      lastBool = {};
    return;
  }

  if (auto label = dyn_cast<LabelOp>(op)) {
    cur.merge(gotos.lookup(label.getLabelAttr()));
    labels.try_emplace(label.getLabelAttr(), cur);
    labelPositions.try_emplace(label.getLabelAttr(), op, position);
    lastBool = {};
    return;
  }
  apply(op);
  if (op.hasTrait(OpTrait::IsTerminator))
    visitTerminator(op);
  else if (auto call = dyn_cast<CIRCallOpInterface>(op);
           call && call.isNoReturn())
    cur.reachable = false;
}

// Whether `jump` enters the scope of `var` after its declaration.
bool DefiniteInit::bypasses(Operation jump, unsigned jumpPosition,
                            const Variable &var) {
  if (isa<SwitchOp>(jump))
    return llvm::any_of(var.markers, [&](AutoInitOp marker) {
      return jump.isProperAncestor(marker);
    });
  auto [label, position] =
      labelPositions.lookup(cast<GotoOp>(jump).getLabelAttr());
  Region scope = var.alloca->getParentRegion();
  auto inScope = [&](Operation op) {
    return scope.isAncestor(op.getParentRegion());
  };
  return label && inScope(label) && var.position < position &&
         (jumpPosition < var.position || !inScope(jump));
}

// Marks `var` before `op`, or where it is allocated if null.
void DefiniteInit::addMarker(Operation op, Variable &var) {
  // A jump into a scope skips its allocas.
  Block entry = func.getBody().front();
  if (var.alloca->getBlock() != entry)
    var.alloca->moveBefore(entry.front());
  OpBuilder builder(op ? op : var.alloca->getNextNode());
  AutoInitOp::create(builder, var.alloca.getLoc(),
                     var.markers.front().getKind(), var.alloca.getResult());
}

void DefiniteInit::run() {
  llvm::SmallMapVector<Value, unsigned, 8> allocas;
  func.getBody().walk([&](Operation op) {
    if (auto marker = dyn_cast<AutoInitOp>(op)) {
      Value address = marker.getPtr();
      while (auto cast = address.getDefiningOp<CastOp>(op))
        address = cast.getSrc();
      auto alloca = address.getDefiningOp<AllocaOp>(op);
      if (alloca && allocas.insert({address, 0}).second)
        variables.push_back({alloca, {}});
    }
    hasJumps |= isa<GotoOp, IndirectGotoOp, CaseOp>(op);
  });
  if (variables.empty())
    return;

  unsigned numBits = 0;
  for (auto [index, var] : llvm::enumerate(variables)) {
    var.begin = numBits;
    numBits +=
        var.alloca.isDynamic() ? 1 : getNumParts(var.alloca.getAllocaType());
    var.end = numBits;
    collectAccesses(index);
  }
  cur.unmarked.resize(numBits, true);
  cur.uninit.resize(numBits);
  cur.reachable = true;
  visitRegion(func.getBody());

  for (Variable &var : variables) {
    llvm::SmallVector<Operation> bypassing;
    for (auto [jump, jumpPosition] : jumps) {
      // A dynamic alloca dominates its uses.
      if (var.alloca.isDynamic() || !bypasses(jump, jumpPosition, var))
        continue;
      bypassing.push_back(jump);
      // Jumping back into the scope, which the state does not show.
      var.readsUnmarked |= jumpPosition > var.position;
    }
    if (gaveUp || var.readsUnmarked)
      for (Operation jump : bypassing)
        addMarker(jump, var);
    if (gaveUp && hasJumps && !var.alloca.isDynamic())
      addMarker(nullptr, var);
    if (!gaveUp && !var.readsMarked)
      for (AutoInitOp marker : var.markers)
        marker.erase();
  }
}

namespace {
struct DefiniteInitPass : Pass {
  DefiniteInitPass() : Pass("DefiniteInit", "cir-definite-init") {}
  void runOnModule() override {
    DataLayout layout(getModule());
    Users users(getModule());
    getModule().walk([&](FuncOp func) {
      if (!func.getBody().empty())
        DefiniteInit(func, layout, users).run();
    });
  }
};
} // namespace

std::unique_ptr<Pass> cir::createDefiniteInitPass() {
  return std::make_unique<DefiniteInitPass>();
}
