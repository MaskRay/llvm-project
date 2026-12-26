//===- CIRFunctionExitAnalysis.cpp - How control leaves a function --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A reachability walk over structured CIR. Each region reports how control
// leaves it (falling through, break, continue, explicit return, or reaching an
// `implicit` terminator). Operations implementing RegionBranchOpInterface are
// walked through their region successors, narrowed by constant operands;
// break, continue, switches and cleanup scopes are handled on their own.
// Reachable noreturn calls, user traps and throws no catch-all handler catches
// are one more kind of exit, the edges CheckFallThrough uses to tell
// MaybeFallThrough from AlwaysFallThrough. Constructs not classified the way
// the CFG does yet make the result Unknown.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"

#include "clang/CIR/Dialect/Analysis/CIRConstantFolding.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Remark.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/TimeProfiler.h"

using namespace cir;

namespace {

LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

// How control can leave a region or a structured operation.
enum class Exits : uint8_t {
  None = 0,
  // Falls through to the next operation.
  Normal = 1 << 0,
  // `cir.break` out of the enclosing loop or switch.
  Break = 1 << 1,
  // `cir.continue` to the next loop iteration.
  Continue = 1 << 2,
  // `cir.return` from a return statement, or `cir.co_return`.
  ExplicitReturn = 1 << 3,
  // Reaches the implicit `cir.return` at the end of the body.
  ImplicitReturn = 1 << 4,
  // Noreturn call, trap, throw or `__builtin_unreachable`.
  NoReturn = 1 << 5,
  LLVM_MARK_AS_BITMASK_ENUM(/*LargestValue=*/NoReturn)
};

} // namespace

// The exits that leave the whole function.
static constexpr Exits functionExits =
    Exits::ExplicitReturn | Exits::ImplicitReturn | Exits::NoReturn;

// The exits that leave an enclosing operation too, not just the region.
static constexpr Exits escapingExits =
    Exits::Break | Exits::Continue | functionExits;

// Whether control may leave through any of `kinds`.
static bool mayExitVia(Exits exits, Exits kinds) {
  return (exits & kinds) != Exits::None;
}

namespace {

// The labels whose address a global takes, by function. Collected once per
// module, when an analysis first reaches an indirect goto.
class GlobalBlockAddresses {
public:
  explicit GlobalBlockAddresses(Module module) : module(module) {}

  llvm::ArrayRef<LabelAttr> lookup(StringAttr func) {
    if (!std::exchange(collected, true))
      collect();
    auto it = labels.find(func);
    return it == labels.end() ? llvm::ArrayRef<LabelAttr>() : it->second;
  }

private:
  void collect() {
    for (GlobalOp global : module.getOps<GlobalOp>())
      global->walk([&](Operation op) {
        walkBlockAddressLabels(op, [&](StringAttr func, LabelAttr label) {
          labels[func].push_back(label);
        });
      });
  }

  Module module;
  bool collected = false;
  llvm::DenseMap<StringAttr, llvm::SmallVector<LabelAttr>> labels;
};

// The labels gotos can reach. A reached goto may target a label in a region
// a walk saw as dead, so the function is walked again until no new label
// becomes a target.
class GotoTargets {
public:
  GotoTargets(FuncOp func, GlobalBlockAddresses &globalAddresses)
      : func(func), globalAddresses(globalAddresses) {}

  // Forget the gotos the previous walk reached.
  void startWalk() {
    reachedGotos.clear();
    reachedIndirectGoto = false;
  }
  void addReachedGoto(GotoOp op) { reachedGotos.insert(op.getLabelAttr()); }
  // A cir.indirect_goto can reach every label whose address is taken.
  void addReachedIndirectGoto() { reachedIndirectGoto = true; }
  // Add the labels the walk's gotos target; whether any of them is new.
  bool finishWalk();

  bool empty() const { return targets.empty(); }
  bool isTarget(Operation op) const {
    auto label = dyn_cast<LabelOp>(op);
    return label && targets.contains(label.getLabelAttr());
  }
  // Whether a target is nested in `op`, so a dead `op` still needs a visit.
  bool enclosesTarget(Operation op) const {
    return targetAncestors.contains(op);
  }

private:
  void addAddressTakenLabels();
  void updateTargetAncestors();

  FuncOp func;
  GlobalBlockAddresses &globalAddresses;
  llvm::DenseSet<LabelAttr> targets;
  llvm::DenseSet<Operation> targetAncestors;
  llvm::DenseSet<LabelAttr> reachedGotos;
  bool reachedIndirectGoto = false;
  bool addedAddressTakenLabels = false;
  // The function's labels, collected once a goto makes them matter. Never
  // empty after that, since a goto only targets a label of this function.
  llvm::SmallVector<LabelOp> labels;
};

class FunctionExitAnalyzer {
public:
  FunctionExitAnalyzer(FuncOp func, GlobalBlockAddresses &globalAddresses,
                       Users &users)
      : func(func), gotoTargets(func, globalAddresses), users(users),
        folder(func.getBody()) {}

  void run(FunctionExitResult &result);

private:
  using BranchTerminators =
      llvm::SmallVectorImpl<RegionBranchTerminatorOpInterface>;

  // The body of a cir.cleanup.scope, divided by its cir.cleanup operations into
  // parts that different cleanups cover.
  struct CleanupBody {
    struct Part {
      // What starts the part, null for the first one.
      CleanupOp cleanup;
      // The size of noReturnFlags in the part.
      size_t numFlags;
      Exits exits = Exits::None;
    };
    llvm::SmallVector<Part, 4> parts;
    // The flags of the enclosing scopes and then of each part.
    llvm::SmallVector<Value> flags;
    llvm::SmallVector<Value> getFlags(unsigned part) const {
      return llvm::to_vector(
          llvm::ArrayRef(flags).take_front(parts[part].numFlags));
    }
    // The part in which each block but the first one starts.
    llvm::SmallDenseMap<Block, unsigned, 4> firstPart;
  };

  // With `branchTerms`, the reached region branch terminators are collected
  // there; otherwise reaching one is a Normal exit.
  Exits visitRegion(Region region, bool entered,
                    BranchTerminators *branchTerms = nullptr,
                    CleanupBody *cleanupBody = nullptr);
  Exits visitStructured(Operation op, bool entered);
  Exits visitRegionBranch(RegionBranchOpInterface op, bool entered);
  Exits visitSwitch(SwitchOp op, bool entered);
  Exits visitCleanupScope(CleanupScopeOp op, bool entered);
  void visitTerminator(Operation op, Exits &exits,
                       llvm::SmallVectorImpl<Block> &liveSuccessors,
                       BranchTerminators *branchTerms);
  bool isCaughtByCatchAll(ThrowOp op) const;
  bool setsNoReturnFlag(Operation op) const;

  // Records an operation the analysis does not support, once.
  void markUnsupported(Operation op, llvm::StringRef reason) {
    unsupported.try_emplace(op, reason);
  }

  FuncOp func;
  // The region analyzed: the function's body, or a coroutine's user body.
  Region body = nullptr;
  GotoTargets gotoTargets;
  Users &users;
  ConstantFolder folder;
  // The unsupported operations reached, in the order they were reached.
  llvm::SmallMapVector<Operation, llvm::StringRef, 1> unsupported;
  // Flags that guard a noreturn call in the cleanups that cover the code.
  llvm::SmallVector<Value> noReturnFlags;
  // The enclosing switches, innermost last. A reachable switch dispatches to
  // all of its cases, wherever they are nested in its body.
  struct SwitchState {
    bool entered = false;
    bool hasDefault = false;
  };
  llvm::SmallVector<SwitchState> switches;

  // Makes a switch the innermost one while it is in scope.
  class SwitchScope {
  public:
    SwitchScope(FunctionExitAnalyzer &analyzer, bool entered)
        : switches(analyzer.switches) {
      switches.push_back({entered, /*hasDefault=*/false});
    }
    SwitchScope(const SwitchScope &) = delete;
    SwitchScope &operator=(const SwitchScope &) = delete;
    ~SwitchScope() { switches.pop_back(); }

    // Whether a default case was dispatched to so far.
    bool hasDefault() const { return switches.back().hasDefault; }

  private:
    llvm::SmallVector<SwitchState> &switches;
  };

  bool inEnteredSwitch() const {
    return !switches.empty() && switches.back().entered;
  }
};

} // namespace

// The constant values of `op`'s operands, null where unknown, as the region
// branch interfaces take them. Only conditions select successors, so only
// `!cir.bool` operands are folded.
static llvm::SmallVector<Attribute> getConstantOperands(ConstantFolder &folder,
                                                        Operation op) {
  return llvm::map_to_vector(op.getOperands(), [&](Value value) {
    return isa<BoolType>(value.getType(op)) ? folder.fold(value) : Attribute();
  });
}

// Where a `cir.continue` in `loop`'s body goes: where the end of the body
// goes.
static Region getLatch(LoopOpInterface loop) {
  if (Region step = loop.maybeGetStep())
    return step;
  if (Region cleanup = loop.maybeGetCleanup())
    return cleanup;
  return loop.getCond();
}

// Whether `op` is a call known not to return, e.g. to a [[noreturn]]
// function.
static bool isNoReturnCall(Operation op) {
  auto call = dyn_cast<CIRCallOpInterface>(op);
  return call && call.isNoReturn();
}

// Whether `value` is the address of a noreturn function.
static bool isNoReturnFunctionAddress(const Tables &t, Value value) {
  SymbolRefAttr symbol;
  if (auto getGlobal = value.getDefiningOp<GetGlobalOp>(t)) {
    symbol = getGlobal.getNameAttr();
  } else if (auto constant = value.getDefiningOp<ConstantOp>(t)) {
    auto view = dyn_cast<GlobalViewAttr>(constant.getValue());
    if (view && !view.getIndices())
      symbol = view.getSymbol();
  }
  if (!symbol)
    return false;
  auto callee = SymbolTable::lookupNearestSymbolFrom<FuncOp>(
      value.getParentRegion(t).getParentOp(), symbol);
  return callee && callee->hasAttr(AttrName::NoReturn);
}

// Whether the indirect `call` may call a noreturn function: its callee is a
// constant address of one, or is loaded from a variable one is stored into.
// Sema then treats a call right before the end of the body as noreturn.
// TODO: Mirror Sema's areAllValuesNoReturn.
static bool mayCallNoReturnFunctionPointer(CIRCallOpInterface call,
                                           Users &users) {
  if (!call.isIndirect())
    return false;
  Value callee = call.getIndirectCall();
  if (isNoReturnFunctionAddress(call, callee))
    return true;
  auto load = callee.getDefiningOp<LoadOp>(call);
  auto alloca =
      load ? load.getAddr().getDefiningOp<AllocaOp>(call) : AllocaOp();
  return alloca && llvm::any_of(users.getUses(alloca), [&](OpOperand *use) {
           auto store = dyn_cast<StoreOp>(use->getOwner());
           return store && store.getAddr() == alloca.getResult() &&
                  isNoReturnFunctionAddress(store, store.getValue());
         });
}

// Adds to `flags` the variables guarding a noreturn call in the `cleanup`
// region of a cleanup scope, e.g. destroying a temporary with a noreturn
// destructor made in one arm of a conditional operator.
static void collectNoReturnFlags(Region cleanup,
                                 llvm::SmallVectorImpl<Value> &flags) {
  if (!cleanup.hasOneBlock())
    return;
  for (IfOp ifOp : cleanup.front().getOps<IfOp>()) {
    auto load = ifOp.getCondition().getDefiningOp<LoadOp>(ifOp);
    // The call is in the entry block, which runs whole.
    if (load && load.getAddr().getDefiningOp<AllocaOp>(ifOp) &&
        llvm::any_of(ifOp.getThenRegion().front(),
                     [](Operation op) { return isNoReturnCall(op); }))
      flags.push_back(load.getAddr());
  }
}

// `__builtin_assume(0)` is noreturn for the CFG check.
static bool isAssumeFalse(ConstantFolder &folder, Operation op) {
  auto assume = dyn_cast<AssumeOp>(op);
  return assume && folder.foldBool(assume.getPredicate()) == false;
}

// The only operation with regions in a single-block `region`, if any.
static Operation getOnlyRegionOp(Region region) {
  if (!region.hasOneBlock())
    return nullptr;
  Operation found = nullptr;
  for (Operation op : region.front()) {
    if (op.getNumRegions() == 0)
      continue;
    if (found)
      return nullptr;
    found = op;
  }
  return found;
}

// The code written in a coroutine's body, without the implicit `try` (and the
// `if` around it) CIRGen adds with exceptions: leaving those is not reaching
// the end of the body.
// TODO: Drop this once CIRGen emits that handling in the coroutine's planned
// `unwind` region, leaving only the user's code in `body`.
static Region getCoroutineUserBody(CoroutineOp coro) {
  Operation op = getOnlyRegionOp(coro.getBody());
  if (auto ifOp = dyn_cast_if_present<IfOp>(op);
      ifOp && ifOp.getElseRegion().empty())
    op = getOnlyRegionOp(ifOp.getThenRegion());
  if (auto scope = dyn_cast_if_present<ScopeOp>(op))
    op = getOnlyRegionOp(scope.getScopeRegion());
  if (auto tryOp = dyn_cast_if_present<TryOp>(op))
    return tryOp.getTryRegion();
  return coro.getBody();
}

void FunctionExitAnalyzer::run(FunctionExitResult &result) {
  // For a coroutine, the end is that of the code written in its body, and
  // co_return is its return.
  body = func.getBody();
  if (func.getCoroutine()) {
    CoroutineOp coro;
    func.walk<WalkOrder::PreOrder>([&](CoroutineOp op) {
      coro = op;
      return WalkResult::interrupt();
    });
    if (!coro) {
      result.unsupported.push_back({func, "coroutine without a cir.coroutine"});
      return;
    }
    body = getCoroutineUserBody(coro);
  }

  // Without gotos, one walk.
  Exits exits;
  do {
    gotoTargets.startWalk();
    exits = visitRegion(body, /*entered=*/true);
  } while (gotoTargets.finishWalk());

  if (!unsupported.empty()) {
    for (auto [op, reason] : unsupported)
      result.unsupported.push_back({op, reason});
    return;
  }
  bool explicitReturn = mayExitVia(exits, Exits::ExplicitReturn);
  if (!mayExitVia(exits, Exits::Normal | Exits::ImplicitReturn))
    result.kind = explicitReturn ? FunctionExitKind::ReturnOnly
                                 : FunctionExitKind::NoReturn;
  else if (explicitReturn || mayExitVia(exits, Exits::NoReturn))
    result.kind = FunctionExitKind::MayReachEnd;
  else
    result.kind = FunctionExitKind::MustReachEnd;
}

bool GotoTargets::finishWalk() {
  size_t numTargets = targets.size();
  targets.insert_range(reachedGotos);
  if (reachedIndirectGoto)
    addAddressTakenLabels();
  if (targets.size() == numTargets)
    return false;
  updateTargetAncestors();
  return true;
}

void GotoTargets::addAddressTakenLabels() {
  if (addedAddressTakenLabels)
    return;
  addedAddressTakenLabels = true;
  StringAttr funcName = func.getSymNameAttr();
  auto addFromOp = [&](Operation op) {
    walkBlockAddressLabels(op, [&](StringAttr labelFunc, LabelAttr label) {
      if (labelFunc == funcName)
        targets.insert(label);
    });
  };
  func.getBody().walk(addFromOp);
  // As in the CFG, addresses taken in static initializers count too.
  targets.insert_range(globalAddresses.lookup(funcName));
}

void GotoTargets::updateTargetAncestors() {
  if (labels.empty())
    func.getBody().walk([&](LabelOp label) { labels.push_back(label); });
  targetAncestors.clear();
  for (LabelOp label : labels) {
    if (!targets.contains(label.getLabelAttr()))
      continue;
    for (Operation parent = label->getParentOp(); parent != func;
         parent = parent.getParentOp())
      if (!targetAncestors.insert(parent).second)
        break;
  }
}

Exits FunctionExitAnalyzer::visitRegion(Region region, bool entered,
                                        BranchTerminators *branchTerms,
                                        CleanupBody *cleanupBody) {
  if (region.empty())
    return entered ? Exits::Normal : Exits::None;

  // Dead code is still walked when a goto or a switch dispatch may enter it,
  // and walked again if it turns out live.
  bool mayHideCase = inEnteredSwitch();
  auto mustVisitDead = [&](Operation op) {
    return (mayHideCase && op.getNumRegions() != 0) ||
           gotoTargets.enclosesTarget(op);
  };
  // Most regions have a single block, which an inline map holds without
  // allocating.
  Exits regionExits = Exits::None;
  llvm::SmallDenseMap<Block, bool, 4> visited;
  llvm::SmallVector<std::pair<Block, bool>> worklist;
  worklist.push_back({region.front(), entered});
  if (!region.hasOneBlock() && (mayHideCase || !gotoTargets.empty()))
    for (Block block : llvm::drop_begin(region))
      if (llvm::any_of(block, [&](Operation op) {
            return gotoTargets.isTarget(op) || mustVisitDead(op);
          }))
        worklist.push_back({block, false});

  while (!worklist.empty()) {
    auto [block, live] = worklist.pop_back_val();
    auto [it, inserted] = visited.try_emplace(block, live);
    if (!inserted) {
      if (it->second || !live)
        continue;
      it->second = true;
    }

    // Querying the terminator trait once per block rather than per operation
    // is measurably faster.
    Operation terminator = block.mightHaveTerminator() ? block.back() : nullptr;
    llvm::SmallVector<Block> liveSuccessors;
    unsigned part = cleanupBody ? cleanupBody->firstPart.lookup(block) : 0;
    auto enterPart = [&] { noReturnFlags = cleanupBody->getFlags(part); };
    if (cleanupBody)
      enterPart();
    for (Operation op : block) {
      Exits &exits = cleanupBody ? cleanupBody->parts[part].exits : regionExits;
      if (isa<CleanupOp>(op)) {
        ++part;
        enterPart();
        continue;
      }
      if (!live) {
        if (gotoTargets.isTarget(op)) {
          live = true;
          continue;
        }
        if (!mustVisitDead(op))
          continue;
      }

      if (op.getNumRegions() != 0) {
        Exits opExits = visitStructured(op, live);
        exits |= opExits & escapingExits;
        live = mayExitVia(opExits, Exits::Normal);
        continue;
      }

      if (!live)
        continue;

      auto call = dyn_cast<CIRCallOpInterface>(op);
      if (call && mayCallNoReturnFunctionPointer(call, users))
        markUnsupported(op, "call through a pointer to a noreturn function");

      if (auto throwOp = dyn_cast<ThrowOp>(op);
          throwOp && isCaughtByCatchAll(throwOp)) {
        // The handlers are entered with the try.
        live = false;
      } else if ((call && call.isNoReturn()) || isAssumeFalse(folder, op) ||
                 isa<ThrowOp>(op) || setsNoReturnFlag(op)) {
        exits |= Exits::NoReturn;
        live = false;
      } else if (op == terminator) {
        visitTerminator(op, exits, liveSuccessors, branchTerms);
        live = false;
      }
    }

    // A block without a terminator falls through to the region's parent.
    if (live)
      (cleanupBody ? cleanupBody->parts[part].exits : regionExits) |=
          Exits::Normal;

    for (Block succ : liveSuccessors)
      worklist.push_back({succ, true});
  }
  return regionExits;
}

void FunctionExitAnalyzer::visitTerminator(
    Operation op, Exits &exits, llvm::SmallVectorImpl<Block> &liveSuccessors,
    BranchTerminators *branchTerms) {
  llvm::TypeSwitch<Operation>(op)
      // cir.resume unwinds: its edge to the parent is not a normal exit.
      .Case<ResumeOp>([](ResumeOp) {})
      // Check the terminators leaving the function first: some are
      // ReturnLike, and so region branch terminators too.
      .Case<CoReturnOp>([&](CoReturnOp) { exits |= Exits::ExplicitReturn; })
      .Case<ReturnOp>([&](ReturnOp ret) {
        exits |=
            ret.getImplicit() ? Exits::ImplicitReturn : Exits::ExplicitReturn;
      })
      // User traps and __builtin_unreachable are noreturn, like in the CFG.
      .Case<TrapOp, UnreachableOp>([&](auto term) {
        exits |= term.getImplicit() ? Exits::ImplicitReturn : Exits::NoReturn;
      })
      .Case<RegionBranchTerminatorOpInterface>([&](auto branchTerm) {
        if (branchTerms)
          branchTerms->push_back(branchTerm);
        else
          exits |= Exits::Normal;
      })
      .Case<BreakOp>([&](BreakOp) { exits |= Exits::Break; })
      .Case<ContinueOp>([&](ContinueOp) { exits |= Exits::Continue; })
      .Case<BrCondOp>([&](BrCondOp brCond) {
        std::optional<bool> value = folder.foldBool(brCond.getCond());
        if (value != false)
          liveSuccessors.push_back(brCond.getDestTrue());
        if (value != true)
          liveSuccessors.push_back(brCond.getDestFalse());
      })
      .Case<GotoOp>([&](GotoOp gotoOp) { gotoTargets.addReachedGoto(gotoOp); })
      .Case<IndirectGotoOp>(
          [&](IndirectGotoOp) { gotoTargets.addReachedIndirectGoto(); })
      // Everything else with successors (cir.br, cir.switch.flat, ...)
      // reaches all of them.
      .Default([&](Operation op) {
        llvm::append_range(liveSuccessors, op.getSuccessors());
      });
}

// Whether a catch-all handler catches `op`. As in the CFG, a try without one
// passes the exception on to the enclosing try.
bool FunctionExitAnalyzer::isCaughtByCatchAll(ThrowOp op) const {
  for (Region region = op->getParentRegion(); region != body;
       region = region.getParentOp().getParentRegion()) {
    auto tryOp = dyn_cast<TryOp>(region.getParentOp());
    if (!tryOp || region != tryOp.getTryRegion())
      continue;
    ArrayAttr handlers = tryOp.getHandlerTypesAttr();
    if (handlers && llvm::any_of(handlers, llvm::IsaPred<CatchAllAttr>))
      return true;
  }
  return false;
}

// Whether `op` sets a flag guarding a noreturn call in the cleanup of an
// enclosing cleanup scope: leaving the scope then does not return.
bool FunctionExitAnalyzer::setsNoReturnFlag(Operation op) const {
  if (noReturnFlags.empty())
    return false;
  auto store = dyn_cast<StoreOp>(op);
  if (!store || !llvm::is_contained(noReturnFlags, store.getAddr()))
    return false;
  auto value = store.getValue().getDefiningOp<ConstantOp>(op);
  auto set = value ? dyn_cast<BoolAttr>(value.getValue()) : BoolAttr();
  return set && set.getValue();
}

Exits FunctionExitAnalyzer::visitStructured(Operation op, bool entered) {
  if (auto switchOp = dyn_cast<SwitchOp>(op))
    return visitSwitch(switchOp, entered);
  if (auto cleanupScope = dyn_cast<CleanupScopeOp>(op))
    return visitCleanupScope(cleanupScope, entered);

  if (auto caseOp = dyn_cast<CaseOp>(op)) {
    // A case is entered by falling through from the previous one or by the
    // switch dispatching to it.
    bool dispatched = inEnteredSwitch();
    if (dispatched && caseOp.getKind() == CaseOpKind::Default)
      switches.back().hasDefault = true;
    return visitRegion(caseOp.getCaseRegion(), entered || dispatched);
  }

  if (auto regionBranch = dyn_cast<RegionBranchOpInterface>(op))
    return visitRegionBranch(regionBranch, entered);

  // Anything else completes whenever reached.
  Exits exits = entered ? Exits::Normal : Exits::None;
  for (Region region : op.getRegions())
    exits |= visitRegion(region, entered) & escapingExits;
  return exits;
}

Exits FunctionExitAnalyzer::visitRegionBranch(RegionBranchOpInterface op,
                                              bool entered) {
  enum class Visit : uint8_t { None, Dead, Live };
  llvm::SmallVector<Visit, 4> visits(op->getNumRegions(), Visit::None);
  llvm::SmallVector<std::pair<Region, bool>, 4> worklist;
  bool completes = false;
  auto addSuccessors = [&](llvm::ArrayRef<RegionSuccessor> successors) {
    for (const RegionSuccessor &successor : successors) {
      if (successor.isParent())
        completes = true;
      else if (visits[successor.getSuccessor().getRegionNumber()] !=
               Visit::Live)
        worklist.push_back({successor.getSuccessor(), true});
    }
  };

  llvm::SmallVector<RegionSuccessor> successors;
  if (entered) {
    op.getEntrySuccessorRegions(getConstantOperands(folder, op), successors);
    addSuccessors(successors);
  }

  // Regions control does not enter are still walked when a goto or a switch
  // dispatch may enter them.
  bool mayVisitDead = inEnteredSwitch() || gotoTargets.enclosesTarget(op);
  auto loop = dyn_cast<LoopOpInterface>(op);
  Exits exits = Exits::None;
  while (true) {
    while (!worklist.empty()) {
      auto [region, live] = worklist.pop_back_val();
      Visit &visit = visits[region.getRegionNumber()];
      if (visit == Visit::Live || (visit == Visit::Dead && !live))
        continue;
      visit = live ? Visit::Live : Visit::Dead;

      llvm::SmallVector<RegionBranchTerminatorOpInterface> branchTerms;
      Exits regionExits = visitRegion(region, live, &branchTerms);
      exits |= regionExits & escapingExits;
      // Falling off the end of a region returns to the operation.
      if (mayExitVia(regionExits, Exits::Normal))
        completes = true;
      for (RegionBranchTerminatorOpInterface term : branchTerms) {
        llvm::SmallVector<Attribute> operands =
            getConstantOperands(folder, term);
        successors.clear();
        term.getSuccessorRegions(operands, successors);
        // A loop condition keeps its exit for any cir.break in the body, but
        // the reached breaks are already Break exits.
        auto cond = isa<ConditionOp>(term)
                        ? dyn_cast_if_present<BoolAttr>(operands.front())
                        : BoolAttr();
        if (loop && cond && cond.getValue())
          llvm::erase_if(successors, [&](const RegionSuccessor &succ) {
            return succ.getSuccessor() != loop.getBody();
          });
        addSuccessors(successors);
      }
      if (loop && mayExitVia(regionExits, Exits::Continue))
        addSuccessors(RegionSuccessor(getLatch(loop)));
    }

    if (!entered || mayVisitDead) {
      for (Region region : op->getRegions())
        if (visits[region.getRegionNumber()] == Visit::None)
          worklist.push_back({region, false});
    }
    if (worklist.empty())
      break;
  }

  // Breaks and continues stop at a loop; what leaves the function leaves it.
  if (loop) {
    completes |= mayExitVia(exits, Exits::Break);
    exits &= functionExits;
  }
  return completes ? exits | Exits::Normal : exits;
}

Exits FunctionExitAnalyzer::visitSwitch(SwitchOp op, bool entered) {
  // TODO: Dispatch only to the matching case, as the CFG does.
  if (entered && folder.fold(op.getCondition()))
    markUnsupported(op, "switch on a constant condition");

  // The switch body is entered through its cases only, so code ahead of the
  // first case is dead.
  SwitchScope scope(*this, entered);
  Exits bodyExits = visitRegion(op.getBody(), /*entered=*/false);

  // Breaks stop at the switch; continues and what leaves the function leave
  // it.
  Exits exits = bodyExits & (Exits::Continue | functionExits);
  // As in the CFG check, a switch listing every enumerator has no implicit
  // default edge.
  if (mayExitVia(bodyExits, Exits::Normal | Exits::Break) ||
      (entered && !scope.hasDefault() && !op.getAllEnumCasesCovered()))
    exits |= Exits::Normal;
  return exits;
}

Exits FunctionExitAnalyzer::visitCleanupScope(CleanupScopeOp op, bool entered) {
  // Leaving the body with a flag set that guards a noreturn call in a cleanup
  // does not return.
  CleanupBody body;
  body.flags = noReturnFlags;
  body.parts.push_back({nullptr, body.flags.size()});
  for (Block block : op.getBodyRegion()) {
    if (!block.isEntryBlock())
      body.firstPart[block] = body.parts.size() - 1;
    for (Operation o : block) {
      auto cleanup = dyn_cast<CleanupOp>(o);
      if (!cleanup)
        continue;
      if (cleanup.getCleanupKind() != CleanupKind::EH)
        collectNoReturnFlags(cleanup.getCleanupRegion(), body.flags);
      body.parts.push_back({cleanup, body.flags.size()});
    }
  }
  visitRegion(op.getBodyRegion(), entered, /*branchTerms=*/nullptr, &body);

  // The exits from the last part run all cleanups.
  Exits exits = Exits::None;
  for (size_t i = body.parts.size(); i--;) {
    CleanupBody::Part &part = body.parts[i];
    exits |= part.exits;
    // The cleanup is covered by the ones before it.
    noReturnFlags = body.getFlags(i ? i - 1 : 0);
    if (!part.cleanup || part.cleanup.getCleanupKind() == CleanupKind::EH)
      continue;
    // A cleanup that cannot complete (e.g. a noreturn destructor) stops every
    // path that it is on.
    bool leaves = mayExitVia(exits, Exits::Normal | escapingExits);
    Exits cleanupExits = visitRegion(part.cleanup.getCleanupRegion(), leaves);
    if (!leaves)
      continue;
    // The cleanup's own ways of leaving the function add to the body's.
    exits = mayExitVia(cleanupExits, Exits::Normal)
                ? exits | (cleanupExits & functionExits)
                : Exits::NoReturn;
  }
  return exits;
}

// The remark tag for `kind`.
static llvm::StringRef stringifyFunctionExitKind(FunctionExitKind kind) {
  switch (kind) {
  case FunctionExitKind::Unknown:
    return "unknown";
  case FunctionExitKind::ReturnOnly:
    return "return_only";
  case FunctionExitKind::NoReturn:
    return "no_return";
  case FunctionExitKind::MayReachEnd:
    return "may_reach_end";
  case FunctionExitKind::MustReachEnd:
    return "must_reach_end";
  }
  llvm_unreachable("unknown FunctionExitKind");
}

// A plain description of `kind`.
static llvm::StringRef describeFunctionExitKind(FunctionExitKind kind) {
  switch (kind) {
  case FunctionExitKind::Unknown:
    return "the body could not be analyzed";
  case FunctionExitKind::ReturnOnly:
    return "control returns but never reaches the end of the body";
  case FunctionExitKind::NoReturn:
    return "control never returns or reaches the end of the body";
  case FunctionExitKind::MayReachEnd:
    return "control reaches the end of the body on some paths";
  case FunctionExitKind::MustReachEnd:
    return "control leaves only by reaching the end of the body";
  }
  llvm_unreachable("unknown FunctionExitKind");
}

bool cir::mustReturnValue(FuncOp func) {
  // Reaching the end of a coroutine whose promise has return_void() is a
  // co_return, which the analysis classifies as a return.
  if (func.getFunctionType().hasVoidReturn() && !func.getCoroutine())
    return false;
  return !func->hasAttr(AttrName::NoReturn) && !func->hasAttr(AttrName::Naked);
}

bool FunctionExitResult::mayReachEndWithoutValue() const {
  return (kind == FunctionExitKind::MayReachEnd ||
          kind == FunctionExitKind::MustReachEnd) &&
         mustReturnValue(func);
}

void FunctionExitResult::emitRemark(llvm::StringRef subCategory) const {
  RemarkInfo info = {"function-exit", "function-exit", subCategory};
  cir::emitRemark(func->getLoc(), RemarkKind::Analysis, info,
                  {{"Kind", stringifyFunctionExitKind(kind).str()},
                   {"Remark", describeFunctionExitKind(kind).str()}});
  for (const Unsupported &entry : unsupported)
    cir::emitRemark(entry.op.getLoc(), RemarkKind::Missed, info,
                    {{"Reason", entry.reason.str()}});
}

llvm::SmallVector<FunctionExitResult> cir::analyzeFunctionExits(Module module) {
  // Declarations and aliases have no body to analyze.
  llvm::SmallVector<FuncOp> funcs;
  for (FuncOp func : module.getOps<FuncOp>())
    if (!func.getBody().empty())
      funcs.push_back(func);
  return analyzeFunctionExits(module, funcs);
}

llvm::SmallVector<FunctionExitResult>
cir::analyzeFunctionExits(Module module, llvm::ArrayRef<FuncOp> funcs) {
  llvm::TimeTraceScope timeScope("CIRFunctionExitAnalysis");
  llvm::SmallVector<FunctionExitResult> results;
  results.reserve(funcs.size());
  for (FuncOp func : funcs) {
    assert(!func.getBody().empty() && func->getParentOp() == module &&
           "expected a function defined in the module");
    results.emplace_back().func = func;
  }

  GlobalBlockAddresses globalAddresses(module);
  Users users(module);
  for (FunctionExitResult &result : results)
    FunctionExitAnalyzer(result.func, globalAddresses, users).run(result);
  return results;
}
