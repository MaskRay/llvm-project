//===- CIRPointsToAnalysis.cpp - Points-to analysis for CIR ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRPointsToAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Remark.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>

#define DEBUG_TYPE "cir-points-to-analysis"

using namespace cir;

// The name used to print `object`: the name of the cir.alloca allocating it.
static llvm::StringRef getObjectName(const Tables &t, Value object) {
  llvm::StringRef name = object.getDefiningOp<AllocaOp>(t).getName();
  return name.empty() ? "<unnamed>" : name;
}

// Walk the operations nested in `op`, without `op` itself.
static WalkResult
walkNested(Operation op, llvm::function_ref<WalkResult(Operation)> callback) {
  for (Region region : op.getRegions())
    if (region.walk(callback).wasInterrupted())
      return WalkResult::interrupt();
  return WalkResult::advance();
}

//===----------------------------------------------------------------------===//
// PointsToSet
//===----------------------------------------------------------------------===//

bool PointsToSet::merge(const PointsToSet &other) {
  assert(!sizeLimitHit && "merging into a set that hit the size limit");
  bool changed = objects.set_union(other.objects);
  if (other.unknown)
    changed |= insertUnknown();
  return changed;
}

void PointsToSet::replaceWithUnknown() {
  objects.clear();
  unknown = true;
  sizeLimitHit = true;
}

void PointsToSet::print(const Tables &t, llvm::raw_ostream &os) const {
  llvm::SmallVector<llvm::StringRef> names = llvm::map_to_vector(
      objects, [&](Value v) { return getObjectName(t, v); });
  llvm::sort(names);
  if (unknown)
    names.push_back("unknown");
  os << '[';
  llvm::interleaveComma(names, os);
  os << ']';
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
void PointsToSet::dump(const Tables &t) const {
  print(t, llvm::errs());
  llvm::errs() << '\n';
}
#endif

//===----------------------------------------------------------------------===//
// PointsToAnalysis
//===----------------------------------------------------------------------===//

PointsToAnalysis::PointsToAnalysis(Operation op, const PointsToLimits &limits)
    : root(op), limits(limits) {
  unknownSet.insertUnknown();
  compute(op);
}

void PointsToAnalysis::compute(Operation op) {
  // Create the sets of the values the analysis computes before solving, so a
  // value never changes from "not analyzed", which reads as "unknown", to a set
  // with fewer members. Each cir.alloca result points to the object it
  // allocates, each cir.load result starts out pointing to nothing, and a null
  // pointer constant points to nothing.
  uint64_t numOperations = 0;
  WalkResult tooLarge = walkNested(op, [&](Operation nested) {
    if (++numOperations > limits.maxOperations)
      return WalkResult::interrupt();
    llvm::TypeSwitch<Operation>(nested)
        .Case([&](AllocaOp alloca) {
          valuePointsTo[alloca.getResult()].insert(alloca.getResult());
        })
        .Case([&](LoadOp load) { valuePointsTo.try_emplace(load.getResult()); })
        .Case([&](ConstantOp constant) {
          if (constant.isNullPtr())
            valuePointsTo.try_emplace(constant.getResult());
        });
    return WalkResult::advance();
  });
  if (tooLarge.wasInterrupted()) {
    dropAllSets();
    operationLimitHit = true;
    return;
  }

  // Sets only grow, so revisiting every operation until nothing changes
  // terminates. The work limit bounds how long that may take.
  uint64_t budget = std::max<uint64_t>(
      limits.minWork, uint64_t(limits.workPerOperation) * numOperations);
  uint64_t work = 0;
  unsigned iterations = 0;
  bool changed;
  do {
    changed = false;
    WalkResult result = walkNested(op, [&](Operation nested) {
      if (++work > budget)
        return WalkResult::interrupt();
      changed |= visit(nested);
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      dropAllSets();
      workLimitHit = budget;
      return;
    }
    ++iterations;
  } while (changed);
  LDBG() << "Solved in " << iterations << " iterations";
}

void PointsToAnalysis::emitRemarks(llvm::StringRef subCategory) const {
  constexpr llvm::StringLiteral category = "points-to";
  llvm::StringRef function;
  if (auto func = llvm::dyn_cast<FuncOp>(root))
    function = func.getSymName();
  auto emit = [&](Location loc, RemarkKind kind, llvm::StringRef name,
                  auto &&message) {
    emitRemark(loc, kind, {name, category, subCategory, function},
               {{"Remark", message.str()}});
  };

  if (isRemarkEnabled(RemarkKind::Missed, category)) {
    if (operationLimitHit)
      emit(root.getLoc(), RemarkKind::Missed, "OperationLimit",
           llvm::formatv("gave up: more than {0} operations",
                         limits.maxOperations));
    if (workLimitHit)
      emit(root.getLoc(), RemarkKind::Missed, "WorkLimit",
           llvm::formatv("gave up: more than {0} operation visits",
                         workLimitHit));
    for (auto [object, op] : escaped)
      emit(op.getLoc(), RemarkKind::Missed, "Escaped",
           llvm::formatv("the address of {0} escapes",
                         getObjectName(op, object)));
    for (auto [op, size] : sizeLimitHits)
      emit(op.getLoc(), RemarkKind::Missed, "SizeLimit",
           llvm::formatv("a set of {0} objects is replaced by unknown, the "
                         "limit is {1}",
                         size, limits.maxSetSize));
  }
  if (isRemarkEnabled(RemarkKind::Analysis, category))
    root.walk([&](LoadOp load) {
      if (!llvm::isa<PointerType>(load.getType()))
        return;
      std::string set;
      llvm::raw_string_ostream os(set);
      getPointsTo(load.getResult()).print(load, os);
      emit(load.getLoc(), RemarkKind::Analysis, "PointsTo",
           llvm::formatv("points to {0}", set));
    });
}

const PointsToSet &PointsToAnalysis::getPointsTo(Value value) const {
  auto it = valuePointsTo.find(value);
  if (it == valuePointsTo.end())
    return unknownSet;
  return it->second;
}

void PointsToAnalysis::dropAllSets() {
  // Values without a set point to "unknown", so dropping every set is enough
  // to make every answer conservative.
  valuePointsTo.clear();
  memoryPointsTo.clear();
  escaped.clear();
  sizeLimitHits.clear();
}

bool PointsToAnalysis::addTo(PointsToSet &to, const PointsToSet &from,
                             Operation op) {
  // A set that hit the size limit no longer names its objects, so the objects
  // added to it are lost. Make them escape, so that dropping them is
  // conservative.
  if (to.hitSizeLimit())
    return markEscaped(from.getObjects(), op);

  bool changed = to.merge(from);
  if (to.getObjects().size() <= limits.maxSetSize)
    return changed;

  // The objects the set held are lost too. They would escape when the
  // operations that added them are visited again, but making them escape here
  // doesn't depend on the order operations are visited in.
  llvm::SmallVector<Value> objects(to.getObjects());
  sizeLimitHits.emplace_back(op, objects.size());
  to.replaceWithUnknown();
  // `to` may be an element of memoryPointsTo, which markEscaped() can grow, so
  // it must not be used after this point.
  markEscaped(objects, op);
  return true;
}

bool PointsToAnalysis::markEscaped(llvm::ArrayRef<Value> objects,
                                   Operation op) {
  bool changed = false;
  llvm::SmallVector<Value> worklist;
  for (Value object : objects)
    if (escaped.insert({object, op}).second)
      worklist.push_back(object);

  while (!worklist.empty()) {
    Value object = worklist.pop_back_val();
    changed = true;

    // Code the analysis cannot see may store any address it can reach into an
    // escaped object, and may follow the addresses already stored there.
    PointsToSet &memory = memoryPointsTo[object];
    memory.insertUnknown();
    for (Value inner : memory.getObjects())
      if (escaped.insert({inner, op}).second)
        worklist.push_back(inner);
  }
  return changed;
}

bool PointsToAnalysis::visit(Operation op) {
  // The analysis does not know what any other operation does with an address
  // it receives, so the objects it points to escape. The results of such an
  // operation have no set, and so point to "unknown".
  auto escapeOperands = [&] {
    bool changed = false;
    for (Value operand : op.getOperands())
      changed |= markEscaped(getPointsTo(operand).getObjects(), op);
    return changed;
  };

  return llvm::TypeSwitch<Operation, bool>(op)
      .Case([&](StoreOp store) {
        const PointsToSet &addr = getPointsTo(store.getAddr());
        const PointsToSet &value = getPointsTo(store.getValue());
        bool changed = false;
        for (Value object : addr.getObjects()) {
          changed |= addTo(memoryPointsTo[object], value, op);
          if (escaped.contains(object))
            changed |= markEscaped(value.getObjects(), op);
        }
        // A store through an address the analysis does not know may write to
        // an escaped object or to memory it does not track at all.
        if (addr.containsUnknown())
          changed |= markEscaped(value.getObjects(), op);
        return changed;
      })
      .Case([&](LoadOp load) {
        const PointsToSet &addr = getPointsTo(load.getAddr());
        PointsToSet loaded;
        for (Value object : addr.getObjects()) {
          auto it = memoryPointsTo.find(object);
          if (it != memoryPointsTo.end())
            loaded.merge(it->second);
        }
        if (addr.containsUnknown())
          loaded.insertUnknown();
        return addTo(valuePointsTo[load.getResult()], loaded, op);
      })
      // Comparing addresses or testing one for null gives a boolean, from
      // which no code can get back to an object, so nothing escapes.
      .Case([&](CmpOp) { return false; })
      .Case([&](CastOp cast) {
        if (cast.getKind() == CastKind::ptr_to_bool)
          return false;
        return escapeOperands();
      })
      // Lifetime markers only say when the storage of an object is live, and
      // give its address to no code.
      .Case<LifetimeStartOp, LifetimeEndOp>([&](auto) { return false; })
      .Default([&](Operation) { return escapeOperands(); });
}
