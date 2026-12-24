//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that lowers ABI-agnostic flattened CIR exception
// handling operations into an ABI-specific form. Currently only the Itanium
// C++ ABI is supported.
//
// The Itanium ABI lowering performs these transformations:
//   - cir.eh.initiate            → cir.eh.inflight_exception (landing pad)
//   - cir.eh.dispatch            → cir.eh.typeid + cir.cmp + cir.brcond chains
//   - cir.begin_cleanup          → (removed)
//   - cir.end_cleanup            → (removed)
//   - cir.begin_catch            → call to __cxa_begin_catch
//   - cir.end_catch              → call to __cxa_end_catch
//   - cir.eh.terminate           → call to __clang_call_terminate + unreachable
//   - cir.eh.unexpected          → call to __cxa_call_unexpected + unreachable
//   - cir.resume                 → cir.resume.flat
//   - !cir.eh_token values       → (!cir.ptr<!void>, !u32i) value pairs
//   - cir.construct_catch_param  → __cxa_get_exception_ptr + inlined
//                                  catch-copy thunk body, or a store of the
//                                  exception object address for
//                                  reference_to_pointer
//   - personality function set on functions requiring EH and removed from
//     functions without landing pads
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/IR/DataLayout.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Shared utilities
//===----------------------------------------------------------------------===//

// Ensure a function with the given name and type exists in the module. If it
// does not exist, create a private external declaration.
static FuncOp getOrCreateRuntimeFuncDecl(Module mod, Location loc,
                                         StringRef name, FuncType funcTy) {
  if (auto existing = mod.lookupSymbol<FuncOp>(name))
    return existing;

  OpBuilder builder(mod.getContext());
  builder.setInsertionPointToEnd(mod.getBody());
  auto funcOp = FuncOp::create(builder, loc, name, funcTy);
  funcOp.setLinkage(GlobalLinkageKind::ExternalLinkage);
  funcOp.setPrivate();
  setUnitAttr(funcOp, UnitAttrKind::RuntimeFunc);
  // This pass runs after CallConvLowering and builds the declaration in its
  // target ABI form already.
  funcOp.setRequiresCallConvLowering(false);
  return funcOp;
}

//===----------------------------------------------------------------------===//
// Itanium EH ABI Lowering
//===----------------------------------------------------------------------===//

// Lowers flattened CIR EH operations to the Itanium C++ ABI form.
//
// The entry point is run(), which iterates over all functions and
// calls lowerFunc() for each. lowerFunc() drives all lowering from
// cir.eh.initiate operations: every other EH op (begin/end_cleanup,
// eh.dispatch, begin/end_catch, resume) is reachable by tracing the
// eh_token produced by the initiate through its users.
namespace {
class ItaniumEHLowering {
public:
  explicit ItaniumEHLowering(Module mod)
      : mod(mod), ctx(mod.getContext()), builder(ctx) {}
  LogicalResult run();

private:
  Module mod;
  Context *ctx;
  OpBuilder builder;

  // Maps a !cir.eh_token value to its Itanium ABI replacement pair:
  // an exception pointer (!cir.ptr<!void>) and a type id (!u32i).
  using EhTokenMap = DenseMap<Value, std::pair<Value, Value>>;

  VoidType voidType;
  PointerType voidPtrType;
  PointerType programVoidPtrType;
  PointerType u8PtrType;
  IntType u32Type;
  IntType s32Type;

  // Cached runtime function declarations, initialized when needed by
  // ensureRuntimeDecls().
  FuncOp personalityFunc;
  FuncOp beginCatchFunc;
  FuncOp endCatchFunc;
  FuncOp getExceptionPtrFunc;
  FuncOp clangCallTerminateFunc;
  FuncOp cxaThrowFunc;
  FuncOp cxaRethrowFunc;
  FuncOp cxaCallUnexpectedFunc;

  DenseMap<StringAttr, FuncOp> catchCopyThunks;

  llvm::SmallSetVector<StringAttr, 1> droppedPersonalities;

  constexpr const static StringLiteral kGxxPersonality = "__gxx_personality_v0";

  CallOp createCall(Location loc, FuncOp callee, Type resultType,
                    ValueRange args) {
    return CallOp::create(builder, loc, SymbolRefAttr::get(callee), resultType,
                          args);
  }

  void ensureRuntimeDecls(Location loc);
  void ensureClangCallTerminate(Location loc);
  void ensureCxaThrowDecl(Location loc);
  void ensureCxaRethrowDecl(Location loc);
  void ensureCxaCallUnexpectedDecl(Location loc);
  Block *buildTerminateBlock(FuncOp funcOp, Location loc);
  FailureOr<FuncOp> resolveCatchCopyThunk(ConstructCatchParamOp op);
  LogicalResult lowerFunc(FuncOp funcOp);
  LogicalResult lowerEhInitiate(EhInitiateOp initiateOp,
                                ArrayRef<EhDispatchOp> reachedDispatches,
                                bool reachesCleanup, bool reachesTerminate,
                                EhTokenMap &ehTokenMap);
  void lowerDispatch(EhDispatchOp dispatch, Value exnPtr, Value typeId);
  LogicalResult lowerConstructCatchParam(ConstructCatchParamOp op,
                                         Value exnPtr);
  void lowerInitCatchParam(InitCatchParamOp op);
  LogicalResult lowerTryThrow(TryThrowOp op);
};
} // namespace

// Lower all EH operations in the module to the Itanium-specific form.
LogicalResult ItaniumEHLowering::run() {
  // Pre-compute the common types used throughout all function lowerings.
  voidType = VoidType::get(ctx);
  voidPtrType = PointerType::get(voidType);
  programVoidPtrType =
      PointerType::get(voidType, DataLayout(mod).getProgramAddrSpace(ctx));
  auto u8Type = IntType::get(ctx, 8, /*isSigned=*/false);
  u8PtrType = PointerType::get(u8Type);
  u32Type = IntType::get(ctx, 32, /*isSigned=*/false);
  s32Type = IntType::get(ctx, 32, /*isSigned=*/true);

  for (FuncOp funcOp : mod.getOps<FuncOp>()) {
    // Skip catch-copy thunks so they stay in their pre-lowering form while
    // callers inline them. eraseCatchCopyThunks removes them after lowering.
    if (hasUnitAttr(funcOp, UnitAttrKind::CatchCopyThunk))
      continue;
    if (failed(lowerFunc(funcOp)))
      return failure();
  }

  for (StringAttr name : droppedPersonalities) {
    auto personalityDecl = mod.lookupSymbol<FuncOp>(name);
    if (personalityDecl && personalityDecl.isDeclaration() &&
        SymbolTable::symbolKnownUseEmpty(personalityDecl, mod))
      personalityDecl.erase();
  }
  return success();
}

// Ensure the necessary Itanium runtime function declarations exist in the
// module.
void ItaniumEHLowering::ensureRuntimeDecls(Location loc) {
  // TODO(cir): Handle other personality functions. This probably isn't needed
  // here if we fix codegen to always set the personality function.
  if (!personalityFunc) {
    auto personalityFuncTy = FuncType::get({}, s32Type, /*isVarArg=*/true);
    personalityFunc = getOrCreateRuntimeFuncDecl(mod, loc, kGxxPersonality,
                                                 personalityFuncTy);
  }

  if (!beginCatchFunc) {
    auto beginCatchFuncTy =
        FuncType::get({voidPtrType}, u8PtrType, /*isVarArg=*/false);
    beginCatchFunc = getOrCreateRuntimeFuncDecl(mod, loc, "__cxa_begin_catch",
                                                beginCatchFuncTy);
  }

  if (!endCatchFunc) {
    auto endCatchFuncTy = FuncType::get({}, voidType, /*isVarArg=*/false);
    endCatchFunc =
        getOrCreateRuntimeFuncDecl(mod, loc, "__cxa_end_catch", endCatchFuncTy);
  }

  if (!getExceptionPtrFunc) {
    auto getExceptionPtrFuncTy =
        FuncType::get({voidPtrType}, u8PtrType, /*isVarArg=*/false);
    getExceptionPtrFunc = getOrCreateRuntimeFuncDecl(
        mod, loc, "__cxa_get_exception_ptr", getExceptionPtrFuncTy);
  }
}

// Ensure the __clang_call_terminate function exists in the module. This
// function is defined with a body that calls __cxa_begin_catch followed by
// std::terminate, matching the behavior of Clang's LLVM IR codegen.
//
//   void __clang_call_terminate(void *exn) nounwind noreturn {
//     __cxa_begin_catch(exn);
//     std::terminate();
//     unreachable;
//   }
void ItaniumEHLowering::ensureClangCallTerminate(Location loc) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  if (clangCallTerminateFunc)
    return;

  ensureRuntimeDecls(loc);

  if (auto existing = mod.lookupSymbol<FuncOp>("__clang_call_terminate")) {
    clangCallTerminateFunc = existing;
    return;
  }

  auto funcTy = FuncType::get({voidPtrType}, voidType, /*isVarArg=*/false);
  builder.setInsertionPointToEnd(mod.getBody());
  auto funcOp = FuncOp::create(builder, loc, "__clang_call_terminate", funcTy);
  funcOp.setLinkage(GlobalLinkageKind::LinkOnceODRLinkage);
  funcOp.setGlobalVisibility(VisibilityKind::Hidden);
  // This pass runs after CallConvLowering and builds the function in its
  // target ABI form already.
  funcOp.setRequiresCallConvLowering(false);

  Block *entryBlock = funcOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);
  Value exnArg = entryBlock->getArgument(0);

  auto catchCall = createCall(loc, beginCatchFunc, u8PtrType, {exnArg});
  catchCall.setNothrow(true);

  auto terminateFuncDecl = getOrCreateRuntimeFuncDecl(
      mod, loc, "_ZSt9terminatev",
      FuncType::get({}, voidType, /*isVarArg=*/false));
  setUnitAttr(terminateFuncDecl, UnitAttrKind::NoReturn);
  auto terminateCall = createCall(loc, terminateFuncDecl, voidType, {});
  terminateCall.setNothrow(true);
  setUnitAttr(terminateCall, UnitAttrKind::NoReturn);

  UnreachableOp::create(builder, loc);

  setUnitAttr(funcOp, UnitAttrKind::NoReturn);
  clangCallTerminateFunc = funcOp;
}

// Ensure the __cxa_throw runtime function is declared in the module.
//
//   void __cxa_throw(void *exception, void *type_info, void *dtor);
//
// The destructor pointer uses the program address space.
void ItaniumEHLowering::ensureCxaThrowDecl(Location loc) {
  if (cxaThrowFunc)
    return;
  auto throwFuncTy =
      FuncType::get({voidPtrType, voidPtrType, programVoidPtrType}, voidType,
                    /*isVarArg=*/false);
  cxaThrowFunc =
      getOrCreateRuntimeFuncDecl(mod, loc, "__cxa_throw", throwFuncTy);
}

// Ensure the __cxa_rethrow runtime function is declared in the module.
//
//   void __cxa_rethrow();
void ItaniumEHLowering::ensureCxaRethrowDecl(Location loc) {
  if (cxaRethrowFunc)
    return;
  auto rethrowFuncTy = FuncType::get({}, voidType, /*isVarArg=*/false);
  cxaRethrowFunc =
      getOrCreateRuntimeFuncDecl(mod, loc, "__cxa_rethrow", rethrowFuncTy);
}

//   void __cxa_call_unexpected(void *exn);
void ItaniumEHLowering::ensureCxaCallUnexpectedDecl(Location loc) {
  if (cxaCallUnexpectedFunc)
    return;
  auto unexpectedFuncTy =
      FuncType::get({voidPtrType}, voidType, /*isVarArg=*/false);
  cxaCallUnexpectedFunc = getOrCreateRuntimeFuncDecl(
      mod, loc, "__cxa_call_unexpected", unexpectedFuncTy);
}

// Create a terminate landing pad block at the end of the specified function.
Block *ItaniumEHLowering::buildTerminateBlock(FuncOp funcOp, Location loc) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  assert(clangCallTerminateFunc &&
         "ensureClangCallTerminate must run before buildTerminateBlock");
  Region &body = funcOp.getRegion();
  Block *terminateBlock = builder.createBlock(&body, body.end());
  auto inflight =
      EhInflightOp::create(builder, loc, /*cleanup=*/false, /*catch_all=*/true,
                           /*catch_type_list=*/ArrayAttr{},
                           /*filter_type_list=*/ArrayAttr{});
  auto terminateCall = createCall(loc, clangCallTerminateFunc, voidType,
                                  {inflight.getExceptionPtr()});
  terminateCall.setNothrow(true);
  setUnitAttr(terminateCall, UnitAttrKind::NoReturn);
  UnreachableOp::create(builder, loc);
  return terminateBlock;
}

// Read-only walk of the eh_token graph from an initiate's root token,
// collecting every cir.eh.dispatch its exception can reach, innermost first.
// The token flows through cleanups to the innermost dispatch and then, via
// that dispatch's continue-unwind edge, on to each enclosing dispatch (nested
// try/catch).  The walk follows the token into catch-handler blocks too, but
// it dead-ends there because cir.begin_catch consumes the eh_token (producing
// a catch_token), so only the unwind chain yields further dispatches.
//
// This is computed before any destructive lowering so a landing pad's catch
// types -- which are a property of the EH graph -- do not depend on the order
// in which the destructive per-initiate traversal tears down shared
// token-graph edges.  `dispatches` is left empty for a cleanup-only initiate
// that reaches no dispatch (e.g. a path that only resumes).
static void
collectReachableDispatches(Value rootToken,
                           llvm::SmallSetVector<EhDispatchOp, 4> &dispatches,
                           bool &reachesCleanup, bool &reachesTerminate) {
  SmallVector<Value> worklist;
  SmallPtrSet<Value, 8> visited;
  worklist.push_back(rootToken);
  // Breadth-first (process in insertion order) so dispatches are discovered
  // innermost first, matching the order catch clauses must appear in the
  // landing pad.
  for (unsigned i = 0; i < worklist.size(); ++i) {
    Value current = worklist[i];
    if (!visited.insert(current).second)
      continue;
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      // A cleanup anywhere on the unwind path (this initiate's own cleanup or
      // an enclosing scope's) means the landing pad must carry the cleanup
      // clause so destructors still run when a foreign exception unwinds
      // through this frame.
      if (isa<BeginCleanupOp>(user))
        reachesCleanup = true;
      if (isa<EhTerminateOp>(user))
        reachesTerminate = true;
      if (auto dispatch = dyn_cast<EhDispatchOp>(user))
        dispatches.insert(dispatch);
      // Follow the token into eh_token block arguments of successor blocks.
      for (unsigned s = 0, e = user->getNumSuccessors(); s < e; ++s)
        for (BlockArgument arg : user->getSuccessor(s)->getArguments())
          if (isa<EhTokenType>(arg.getType()))
            worklist.push_back(arg);
    }
  }
}

// Lower all EH operations in a single function.
LogicalResult ItaniumEHLowering::lowerFunc(FuncOp funcOp) {
  if (funcOp.isDeclaration())
    return success();

  // All EH lowering follows from cir.eh.initiate operations. The token each
  // initiate produces connects it to every other EH op in the function
  // (begin/end_cleanup, eh.dispatch, begin/end_catch, resume) through the
  // token graph. A single walk to collect initiates is therefore sufficient.
  SmallVector<EhInitiateOp> initiateOps;
  bool hasLandingPad = false;
  if (ctx->hasCreated<EhInitiateOp, EhInflightOp>())
    funcOp.walk([&](Operation *op) {
      if (auto initiateOp = dyn_cast<EhInitiateOp>(op))
        initiateOps.push_back(initiateOp);
      else if (isa<EhInflightOp>(op))
        hasLandingPad = true;
    });
  if (initiateOps.empty()) {
    // Without a landing pad the personality is dead, as in classic codegen.
    SymbolRefAttr personality = funcOp.getPersonalityAttr();
    if (personality && !hasLandingPad) {
      droppedPersonalities.insert(personality.getAttr());
      funcOp.removePersonalityAttr();
    }
    return success();
  }

  ensureRuntimeDecls(funcOp.getLoc());

  // Set the personality function if it is not already set.
  // TODO(cir): The personality function should already have been set by this
  // point. If we've seen a try operation, it will have been set by
  // emitCXXTryStmt. If we only have cleanups, it may not have been set. We
  // need to fix that in CodeGen. This is a placeholder until that is done.
  if (!funcOp.getPersonality())
    funcOp.setPersonality(kGxxPersonality);

  // Compute, read-only and before any destructive lowering, the dispatches each
  // initiate's exception can reach (innermost first; more than one for nested
  // try/catch).  A landing pad's catch types are a property of the EH graph, so
  // deriving them here keeps them independent of the order in which the
  // destructive per-initiate traversal in lowerEhInitiate tears down shared
  // token-graph edges.  The verifier rejects cir.eh.initiate in catch-copy
  // thunks, so inlining them adds no initiates and this single pass lowers
  // every initiate in the function.
  struct InitiateEHInfo {
    llvm::SmallSetVector<EhDispatchOp, 4> reachedDispatches;
    bool reachesCleanup = false;
    bool reachesTerminate = false;
  };
  DenseMap<Operation *, InitiateEHInfo> initiateInfo;
  llvm::SmallSetVector<EhDispatchOp, 4> dispatchesToLower;
  for (EhInitiateOp initiateOp : initiateOps) {
    InitiateEHInfo &info = initiateInfo[initiateOp.getOperation()];
    collectReachableDispatches(initiateOp.getEhToken(), info.reachedDispatches,
                               info.reachesCleanup, info.reachesTerminate);
    dispatchesToLower.insert(info.reachedDispatches.begin(),
                             info.reachedDispatches.end());
  }

  EhTokenMap ehTokenMap;
  for (EhInitiateOp initiateOp : initiateOps) {
    const InitiateEHInfo &info = initiateInfo[initiateOp.getOperation()];
    if (failed(lowerEhInitiate(initiateOp, info.reachedDispatches.getArrayRef(),
                               info.reachesCleanup, info.reachesTerminate,
                               ehTokenMap)))
      return failure();
  }

  // Lower each dispatch exactly once.  Every initiate's token block-argument
  // (ptr, u32) replacements are registered in ehTokenMap by now, so each
  // dispatch's own (exnPtr, typeId) pair is available.  lowerDispatch erases
  // the dispatch after building its comparison chain.
  for (EhDispatchOp dispatch : dispatchesToLower) {
    auto [exnPtr, typeId] = ehTokenMap.lookup(dispatch.getEhToken());
    assert(exnPtr && typeId &&
           "dispatch eh_token must be registered in ehTokenMap");
    lowerDispatch(dispatch, exnPtr, typeId);
  }

  // Remove the !cir.eh_token block arguments that were replaced by (ptr, u32)
  // pairs.
  for (Block &block : funcOp.getBody())
    block.eraseArguments(
        [](BlockArgument arg) { return isa<EhTokenType>(arg.getType()); });

  // Lower any cir.init_catch_param ops in this function. These materialize
  // the catch parameter local from the (already lowered) begin_catch result,
  // and are independent of the eh_token graph traversal above.
  SmallVector<InitCatchParamOp> initCatchOps;
  funcOp.walk([&](InitCatchParamOp op) { initCatchOps.push_back(op); });
  for (InitCatchParamOp op : initCatchOps)
    lowerInitCatchParam(op);

  // Lower any cir.try_throw ops in this function to cir.try_call of
  // __cxa_throw / __cxa_rethrow. These are produced by FlattenCFG when a
  // cir.throw appears inside a cleanup scope or try region.
  SmallVector<TryThrowOp> tryThrowOps;
  funcOp.walk([&](TryThrowOp op) { tryThrowOps.push_back(op); });
  for (TryThrowOp op : tryThrowOps)
    if (failed(lowerTryThrow(op)))
      return failure();

  return success();
}

// Lower all EH operations connected to a single cir.eh.initiate.
//
// The cir.eh.initiate is the root of a token graph. The token it produces
// flows through branch edges to consuming operations:
//
//   cir.eh.initiate → (via cir.br) → cir.begin_cleanup
//                                     → cir.end_cleanup (via cleanup_token)
//                                   → (via cir.br) → cir.eh.dispatch
//                                                     → (successors) →
//                                                       cir.begin_catch
//                                                       → cir.end_catch
//                                                         (via catch_token)
//                                   → cir.resume
//
// A single traversal of the token graph discovers and processes every
// connected op inline. The inflight_exception is created up-front without
// a catch_type_list; when the dispatch is encountered during traversal,
// the catch types are read and set on the inflight op.
//
// Dispatch ops are not lowered here; they are lowered once by the caller after
// every initiate has been processed (a dispatch can be shared by sibling
// initiates), so this traversal only registers the catch-handler block
// arguments reachable through them.
//
// `ehTokenMap` is shared across all initiates in the function so that block
// arguments reachable from multiple sibling initiates are registered once.
LogicalResult ItaniumEHLowering::lowerEhInitiate(
    EhInitiateOp initiateOp, ArrayRef<EhDispatchOp> reachedDispatches,
    bool reachesCleanup, bool reachesTerminate, EhTokenMap &ehTokenMap) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  Value rootToken = initiateOp.getEhToken();

  // The catch clauses for this landing pad come from the dispatches its
  // exception reaches (computed read-only by the caller before any destructive
  // lowering).  For nested try/catch the exception can reach several dispatches
  // innermost first, so the landing pad lists their catch types in that order
  // (matching classic CodeGen), stopping at a catch-all since nothing escapes
  // it.  Deriving this from the original EH graph -- rather than during the
  // destructive token-graph traversal below -- keeps it correct regardless of
  // the order in which sibling/nested initiates are lowered.
  ArrayAttr catchTypeList;
  ArrayAttr filterTypeList;
  bool catchAll = false;
  SmallVector<Attribute> typeSymbols;
  for (EhDispatchOp dispatch : reachedDispatches) {
    if (ArrayAttr catchTypes = dispatch.getCatchTypesAttr()) {
      for (Attribute attr : catchTypes) {
        if (auto filter = dyn_cast<EhFilterAttr>(attr)) {
          SmallVector<Attribute> filterSymbols;
          // A filter terminates the landing-pad clause list the same way a
          // catch-all does. Nothing outside the specification is reachable.
          for (Attribute typeAttr : filter.getPermittedTypes()) {
            auto globalView = cast<GlobalViewAttr>(typeAttr);
            filterSymbols.push_back(globalView.getSymbol());
          }
          filterTypeList = builder.getArrayAttr(filterSymbols);
          continue;
        }
        typeSymbols.push_back(cast<GlobalViewAttr>(attr).getSymbol());
      }
    }
    if (dispatch.getDefaultIsCatchAll() || filterTypeList) {
      catchAll = dispatch.getDefaultIsCatchAll();
      // A catch-all or filter handles the remaining exceptions, so it
      // stops the unwind. No enclosing dispatch is reachable past it.
      assert(dispatch == reachedDispatches.back() &&
             "catch-all or filter must be the last reachable dispatch");
      break;
    }
  }
  if (reachesTerminate && !filterTypeList)
    catchAll = true;
  if (!typeSymbols.empty())
    catchTypeList = builder.getArrayAttr(typeSymbols);

  builder.setInsertionPoint(initiateOp);
  auto inflightOp = EhInflightOp::create(
      builder, initiateOp.getLoc(), initiateOp.getCleanup() || reachesCleanup,
      catchAll, catchTypeList, filterTypeList);

  ehTokenMap[rootToken] = {inflightOp.getExceptionPtr(),
                           inflightOp.getTypeId()};

  // Single traversal of the token graph. For each token value (the root token
  // or a block argument that carries it), we snapshot its users, register
  // (ptr, u32) replacement arguments on successor blocks, then process every
  // user inline. This avoids collecting ops into separate vectors.
  SmallVector<Value> worklist;
  SmallPtrSet<Value, 8> visited;
  worklist.push_back(rootToken);

  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second)
      continue;

    // Snapshot users before modifying any of them (erasing ops during
    // iteration would invalidate the use-list iterator).
    SmallVector<Operation *> users;
    for (OpOperand &use : current.getUses())
      users.push_back(use.getOwner());

    // Register replacement block arguments on successor blocks (extending the
    // worklist), then lower the op itself.
    for (Operation *user : users) {
      // Trace into successor blocks to register (ptr, u32) replacement
      // arguments for any !cir.eh_token block arguments found there.  Even
      // if a block arg was already registered by a sibling initiate, it is
      // still added to the worklist so that the traversal can reach the
      // shared dispatch to read catch types.
      for (unsigned s = 0; s < user->getNumSuccessors(); ++s) {
        Block *succ = user->getSuccessor(s);
        for (BlockArgument arg : succ->getArguments()) {
          if (!isa<EhTokenType>(arg.getType()))
            continue;
          if (!ehTokenMap.count(arg)) {
            Value ptrArg = succ->addArgument(voidPtrType, arg.getLoc());
            Value u32Arg = succ->addArgument(u32Type, arg.getLoc());
            ehTokenMap[arg] = {ptrArg, u32Arg};
          }
          worklist.push_back(arg);
        }
      }

      if (auto op = dyn_cast<BeginCleanupOp>(user)) {
        // begin_cleanup / end_cleanup are no-ops for Itanium.  Erase the
        // end_cleanup first (drops the cleanup_token use) then the begin.
        for (auto &tokenUsers :
             llvm::make_early_inc_range(op.getCleanupToken().getUses())) {
          if (auto endOp = dyn_cast<EndCleanupOp>(tokenUsers.getOwner()))
            endOp.erase();
        }
        op.erase();
      } else if (auto op = dyn_cast<BeginCatchOp>(user)) {
        // Replace end_catch → __cxa_end_catch (drops the catch_token use),
        // then replace begin_catch → __cxa_begin_catch.
        for (auto &tokenUsers :
             llvm::make_early_inc_range(op.getCatchToken().getUses())) {
          if (auto endOp = dyn_cast<EndCatchOp>(tokenUsers.getOwner())) {
            builder.setInsertionPoint(endOp);
            createCall(endOp.getLoc(), endCatchFunc, voidType, {});
            endOp.erase();
          }
        }

        auto [exnPtr, typeId] = ehTokenMap.lookup(op.getEhToken());
        builder.setInsertionPoint(op);
        auto callOp =
            createCall(op.getLoc(), beginCatchFunc, u8PtrType, {exnPtr});
        Value castResult = callOp.getResult();
        Type expectedPtrType = op.getExnPtr().getType();
        if (castResult.getType() != expectedPtrType)
          castResult = CastOp::create(builder, op.getLoc(), expectedPtrType,
                                      CastKind::bitcast, callOp.getResult());
        op.getExnPtr().replaceAllUsesWith(castResult);
        op.erase();
      } else if (auto op = dyn_cast<ConstructCatchParamOp>(user)) {
        auto [exnPtr, typeId] = ehTokenMap.lookup(op.getEhToken());
        if (failed(lowerConstructCatchParam(op, exnPtr)))
          return failure();
      } else if (isa<EhDispatchOp>(user)) {
        // The dispatch's catch types were already read into every reaching
        // landing pad (read-only, before this traversal).  The dispatch op
        // itself is lowered once by the caller after all initiates are
        // processed, so nothing is done here; the successor catch-handler
        // blocks are still reached via the block-argument registration above.
      } else if (auto op = dyn_cast<EhTerminateOp>(user)) {
        auto [exnPtr, typeId] = ehTokenMap.lookup(op.getEhToken());
        ensureClangCallTerminate(op.getLoc());
        builder.setInsertionPoint(op);
        auto call =
            createCall(op.getLoc(), clangCallTerminateFunc, voidType, {exnPtr});
        call.setNothrow(true);
        setUnitAttr(call, UnitAttrKind::NoReturn);
        UnreachableOp::create(builder, op.getLoc());
        op.erase();
      } else if (auto op = dyn_cast<EhUnexpectedOp>(user)) {
        auto [exnPtr, typeId] = ehTokenMap.lookup(op.getEhToken());
        ensureCxaCallUnexpectedDecl(op.getLoc());
        builder.setInsertionPoint(op);
        auto call =
            createCall(op.getLoc(), cxaCallUnexpectedFunc, voidType, {exnPtr});
        setUnitAttr(call, UnitAttrKind::NoReturn);
        UnreachableOp::create(builder, op.getLoc());
        op.erase();
      } else if (auto op = dyn_cast<ResumeOp>(user)) {
        auto [exnPtr, typeId] = ehTokenMap.lookup(op.getEhToken());
        builder.setInsertionPoint(op);
        ResumeFlatOp::create(builder, op.getLoc(), exnPtr, typeId);
        op.erase();
      } else if (auto op = dyn_cast<BrOp>(user)) {
        // Replace eh_token operands with the (ptr, u32) pair.
        SmallVector<Value> newOperands;
        bool changed = false;
        for (Value operand : op.getDestOperands()) {
          auto it = ehTokenMap.find(operand);
          if (it != ehTokenMap.end()) {
            newOperands.push_back(it->second.first);
            newOperands.push_back(it->second.second);
            changed = true;
          } else {
            newOperands.push_back(operand);
          }
        }
        if (changed) {
          builder.setInsertionPoint(op);
          // We shouldn't get any loop information here.
          assert(!op.getLoopIdAttr() && !op.getLoopHintsAttr());
          BrOp::create(builder, op.getLoc(), op.getDest(), newOperands);
          op.erase();
        }
      }
    }
  }

  initiateOp.erase();
  return success();
}

// Lower a cir.eh.dispatch by creating a comparison chain in new blocks.
// The dispatch itself is replaced with a branch to the first comparison
// block and then erased.
void ItaniumEHLowering::lowerDispatch(EhDispatchOp dispatch, Value exnPtr,
                                      Value typeId) {
  Location dispLoc = dispatch.getLoc();
  Block *defaultDest = dispatch.getDefaultDestination();
  Block *dispatchBlock = dispatch->getBlock();

  SmallVector<Attribute> catchAttrs;
  SmallVector<Block *> catchDests;
  EhFilterAttr filterAttr;
  Block *filterDest = nullptr;
  if (ArrayAttr catchTypes = dispatch.getCatchTypesAttr()) {
    for (auto [attr, dest] :
         llvm::zip(catchTypes, dispatch.getCatchDestinations())) {
      if (auto filter = dyn_cast<EhFilterAttr>(attr)) {
        assert(!filterAttr && "at most one filter handler");
        filterAttr = filter;
        filterDest = dest;
        continue;
      }
      catchAttrs.push_back(attr);
      catchDests.push_back(dest);
    }
  }

  // Build the comparison chain in new blocks inserted after the dispatch's
  // block. The dispatch itself is replaced with a branch to the first
  // comparison block and erased below.
  Block *insertBefore = dispatchBlock->getNextNode();
  Block *falseDest = defaultDest;
  if (filterAttr) {
    assert(filterDest && "filter handler requires a destination");
    // An empty permitted-type list means that every exception violates the
    // specification, so the filter destination is taken unconditionally.
    if (filterAttr.getPermittedTypes().empty()) {
      falseDest = filterDest;
    } else {
      // The personality reports a filter failure with a negative selector.
      // Type ids are still !u32i on the eh_token replacement pair, so recast
      // to !s32i for the signed comparison. TODO: produce !s32i throughout.
      auto *cmpBlock = builder.createBlock(insertBefore, {voidPtrType, u32Type},
                                           {dispLoc, dispLoc});
      Value cmpExnPtr = cmpBlock->getArgument(0);
      Value cmpTypeId = cmpBlock->getArgument(1);
      Value signedTypeId = CastOp::create(builder, dispLoc, s32Type,
                                          CastKind::integral, cmpTypeId);
      Value zero =
          ConstantOp::create(builder, dispLoc, IntAttr::get(s32Type, 0));
      auto cmpOp =
          CmpOp::create(builder, dispLoc, CmpOpKind::lt, signedTypeId, zero);
      BrCondOp::create(builder, dispLoc, cmpOp, filterDest, defaultDest,
                       ValueRange{cmpExnPtr, cmpTypeId},
                       ValueRange{cmpExnPtr, cmpTypeId});
      insertBefore = cmpBlock;
      falseDest = cmpBlock;
    }
  }

  Block *firstCmpBlock = nullptr;
  if (!catchAttrs.empty()) {
    unsigned numCatches = catchAttrs.size();
    for (int i = numCatches - 1; i >= 0; --i) {
      auto *cmpBlock = builder.createBlock(insertBefore, {voidPtrType, u32Type},
                                           {dispLoc, dispLoc});

      Value cmpExnPtr = cmpBlock->getArgument(0);
      Value cmpTypeId = cmpBlock->getArgument(1);

      auto globalView = cast<GlobalViewAttr>(catchAttrs[i]);
      auto ehTypeIdOp =
          EhTypeIdOp::create(builder, dispLoc, globalView.getSymbol());
      auto cmpOp = CmpOp::create(builder, dispLoc, CmpOpKind::eq, cmpTypeId,
                                 ehTypeIdOp.getTypeId());

      BrCondOp::create(builder, dispLoc, cmpOp, catchDests[i], falseDest,
                       ValueRange{cmpExnPtr, cmpTypeId},
                       ValueRange{cmpExnPtr, cmpTypeId});

      insertBefore = cmpBlock;
      falseDest = cmpBlock;
      firstCmpBlock = cmpBlock;
    }
  } else {
    firstCmpBlock = falseDest;
  }

  builder.setInsertionPoint(dispatch);
  BrOp::create(builder, dispLoc, firstCmpBlock, ValueRange{exnPtr, typeId});

  // The caller lowers each dispatch exactly once after every initiate has been
  // processed, so no sibling still needs it; erase it now.
  dispatch.erase();
}

FailureOr<FuncOp>
ItaniumEHLowering::resolveCatchCopyThunk(ConstructCatchParamOp op) {
  SymbolRefAttr thunkRef = op.getCopyFnAttr();
  StringAttr thunkName = thunkRef.getAttr();
  auto cached = catchCopyThunks.find(thunkName);
  if (cached != catchCopyThunks.end())
    return cached->second;

  FuncOp thunk = mod.lookupSymbol<FuncOp>(thunkRef);
  if (!thunk)
    return op.emitError("could not resolve catch-copy thunk symbol");
  assert(hasUnitAttr(thunk, UnitAttrKind::CatchCopyThunk) &&
         "verifier should have rejected non-thunk catch-copy reference");
  if (thunk.isDeclaration())
    return op.emitError("catch-copy thunk has no body to inline");

#ifndef NDEBUG
  Region &thunkRegion = thunk.getRegion();
  Block &thunkEntry = thunkRegion.front();
  assert(thunkEntry.getNumArguments() == 2 &&
         "catch-copy thunk must have exactly two parameters");

  // Every block in the thunk must be flat and end with an internal CFG
  // terminator, cir.return, or a terminating op so every path through the
  // inlined thunk either returns to the catch handler or terminates. The
  // verifier for the catch-copy thunk attribute rejects unwind edges in the
  // thunk.
  for (Block &block : thunkRegion) {
    for (Operation &blockOp : block)
      assert(blockOp.getNumRegions() == 0 &&
             "catch-copy thunk must be flattened before EHABI lowering");
    Operation *term = block.getTerminator();
    assert((isa<BrOp, BrCondOp, SwitchFlatOp, ReturnOp, UnreachableOp, TrapOp>(
               term)) &&
           "unsupported terminator in catch-copy thunk");
  }
#endif

  catchCopyThunks[thunkName] = thunk;
  return thunk;
}

// Lower a cir.construct_catch_param into the Itanium-specific sequence
// that runs before `__cxa_begin_catch` to bind the catch parameter to the
// in-flight exception.
LogicalResult
ItaniumEHLowering::lowerConstructCatchParam(ConstructCatchParamOp op,
                                            Value exnPtr) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  Location loc = op.getLoc();
  Value paramAddr = op.getParamAddr();
  PointerType paramAddrType = cast<PointerType>(paramAddr.getType());

  if (op.getKind() == InitCatchKind::ReferenceToPointer) {
    assert(!MissingFeatures::sizeOfUnwindException());
    constexpr unsigned headerSize = 32;

    builder.setInsertionPoint(op);
    auto index =
        ConstantOp::create(builder, loc, IntAttr::get(u32Type, headerSize));
    assert((exnPtr.getType() == voidPtrType || exnPtr.getType() == u8PtrType) &&
           "lowerConstructCatchParam exn ptr not void* or i8*");
    auto exnObj =
        PtrStrideOp::create(builder, loc, exnPtr.getType(), exnPtr, index);
    Value casted = CastOp::create(builder, loc, paramAddrType.getPointee(),
                                  CastKind::bitcast, exnObj);
    StoreOp::create(builder, loc, casted, paramAddr);
    op.erase();
    return success();
  }

  if (op.getKind() != InitCatchKind::NonTrivialCopy)
    return op.emitOpError("only reference_to_pointer and non_trivial_copy "
                          "kinds are supported");

  ensureRuntimeDecls(loc);
  ensureClangCallTerminate(loc);

  // Call __cxa_get_exception_ptr to get the in-flight exception.
  builder.setInsertionPoint(op);
  CallOp getExnCall = createCall(loc, getExceptionPtrFunc, u8PtrType, {exnPtr});
  getExnCall.setNothrow(true);
  Value adjusted = CastOp::create(builder, loc, paramAddrType,
                                  CastKind::bitcast, getExnCall.getResult());

  // Get the thunk function definition.
  FailureOr<FuncOp> thunkOr = resolveCatchCopyThunk(op);
  if (failed(thunkOr))
    return failure();
  FuncOp thunk = *thunkOr;

  // Split the caller block after the op so the cloned thunk blocks can be
  // spliced in between origBlock and contBlock.
  FuncOp callerFunc = op->getParentOfType<FuncOp>();
  Block *origBlock = op->getBlock();
  Block *contBlock = origBlock->splitBlock(std::next(op->getIterator()));
  op.erase();

  // Clone the thunk's region before contBlock, mapping the entry block
  // arguments to the catch parameter address and the adjusted exception
  // pointer. The entry block of a function has no predecessors, so the cloned
  // entry block is later spliced into origBlock.
  Region &thunkRegion = thunk.getRegion();
  Block &thunkEntry = thunkRegion.front();
  IRMapping mapping;
  mapping.map(thunkEntry.getArgument(0), paramAddr);
  mapping.map(thunkEntry.getArgument(1), adjusted);
  thunkRegion.cloneInto(&callerFunc.getBody(), contBlock->getIterator(),
                        mapping);

  // Collect operations in the cloned blocks [clonedEntry, contBlock) that need
  // adjustment before any block-splitting rewrites mutate the range.
  Block *clonedEntry = mapping.lookup(&thunkEntry);
  SmallVector<AllocaOp> allocasToHoist;
  SmallVector<ReturnOp> returnsToReplace;
  SmallVector<CallOp> throwingCalls;
  SmallVector<ThrowOp> throwsToRewrite;
  for (auto it = clonedEntry->getIterator(), end = contBlock->getIterator();
       it != end; ++it) {
    for (Operation &clonedOp : *it) {
      if (auto allocaOp = dyn_cast<AllocaOp>(&clonedOp)) {
        if (!allocaOp.isDynamic())
          allocasToHoist.push_back(allocaOp);
      } else if (auto retOp = dyn_cast<ReturnOp>(&clonedOp)) {
        returnsToReplace.push_back(retOp);
      } else if (auto callOp = dyn_cast<CallOp>(&clonedOp)) {
        if (!callOp.getNothrow())
          throwingCalls.push_back(callOp);
      } else if (auto throwOp = dyn_cast<ThrowOp>(&clonedOp)) {
        throwsToRewrite.push_back(throwOp);
        // Operations after cir.throw in the same block are unreachable and
        // erased by replaceThrowWithTryThrow.
        break;
      }
    }
  }

  // Hoist static allocas from the thunk into the caller's entry block, after
  // any existing leading allocas.
  Block &callerEntry = callerFunc.getBody().front();
  Operation *allocaInsertPoint = nullptr;
  for (AllocaOp allocaOp : allocasToHoist)
    hoistAlloca(allocaOp, callerEntry, allocaInsertPoint);

  // Redirect thunk returns to the continuation of the catch handler.
  for (ReturnOp retOp : returnsToReplace) {
    builder.setInsertionPoint(retOp);
    BrOp::create(builder, retOp.getLoc(), contBlock);
    retOp.erase();
  }

  // Throwing calls and throws in the thunk unwind to a terminate block.
  if (!throwingCalls.empty() || !throwsToRewrite.empty()) {
    Rewriter rewriter(ctx);
    Block *terminateBlock = nullptr;
    auto getTerminateBlock = [&](Location termLoc) {
      if (!terminateBlock)
        terminateBlock = buildTerminateBlock(callerFunc, termLoc);
      return terminateBlock;
    };
    for (CallOp call : throwingCalls)
      replaceCallWithTryCall(call, getTerminateBlock(call.getLoc()),
                             call.getLoc(), rewriter);
    for (ThrowOp throwOp : throwsToRewrite)
      replaceThrowWithTryThrow(throwOp, getTerminateBlock(throwOp.getLoc()),
                               throwOp.getLoc(), rewriter);
  }

  // Splice the cloned entry block into origBlock.
  origBlock->getOperations().splice(origBlock->end(),
                                    clonedEntry->getOperations());
  clonedEntry->erase();

  // The only edges into contBlock are the branches that replaced the thunk's
  // returns. When there is exactly one, merge contBlock into its predecessor.
  if (Block *pred = contBlock->getSinglePredecessor()) {
    cast<BrOp>(pred->getTerminator()).erase();
    pred->getOperations().splice(pred->end(), contBlock->getOperations());
    contBlock->erase();
  }

  return success();
}

// Lower a cir.try_throw to a cir.try_call of __cxa_throw (or
// __cxa_rethrow for the no-operand rethrow form). Materializes the
// type_info and dtor pointers from their symbol attributes, bitcasting
// each to !cir.ptr<!void> as required by the runtime function signature.
LogicalResult ItaniumEHLowering::lowerTryThrow(TryThrowOp op) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  Location loc = op.getLoc();
  Block *normalDest = op.getNormalDest();
  Block *unwindDest = op.getUnwindDest();
  builder.setInsertionPoint(op);

  if (op.rethrows()) {
    ensureCxaRethrowDecl(loc);
    TryCallOp::create(builder, loc, SymbolRefAttr::get(cxaRethrowFunc),
                      voidType, normalDest, unwindDest, ValueRange{});
    op.erase();
    return success();
  }

  ensureCxaThrowDecl(loc);

  // Bitcast the exception pointer to void* if necessary.
  Value exnPtr = op.getExceptionPtr();
  if (exnPtr.getType() != voidPtrType)
    exnPtr =
        CastOp::create(builder, loc, voidPtrType, CastKind::bitcast, exnPtr);

  // Materialize the type_info pointer, looking up the typed symbol in the
  // module so we get the correct pointer type for cir.get_global, then
  // bitcasting to void* to match the runtime signature.
  SymbolRefAttr typeInfoAttr = op.getTypeInfoAttr();
  auto typeInfoGlobal = mod.lookupSymbol<GlobalOp>(typeInfoAttr);
  if (!typeInfoGlobal)
    return op.emitError("type_info symbol not found in module");
  auto typeInfoPtrTy = PointerType::get(typeInfoGlobal.getSymType());
  Value typeInfo =
      GetGlobalOp::create(builder, loc, typeInfoPtrTy, typeInfoAttr.getValue());
  if (typeInfo.getType() != voidPtrType)
    typeInfo =
        CastOp::create(builder, loc, voidPtrType, CastKind::bitcast, typeInfo);

  // Materialize the dtor pointer (or null if no dtor).
  Value dtor;
  if (SymbolRefAttr dtorAttr = op.getDtorAttr()) {
    auto dtorFunc = mod.lookupSymbol<FuncOp>(dtorAttr);
    if (!dtorFunc)
      return op.emitError("dtor symbol not found in module");
    auto dtorPtrTy = PointerType::get(dtorFunc.getFunctionType(),
                                      programVoidPtrType.getAddrSpace());
    dtor = GetGlobalOp::create(builder, loc, dtorPtrTy, dtorAttr.getValue());
    if (dtor.getType() != programVoidPtrType)
      dtor = CastOp::create(builder, loc, programVoidPtrType, CastKind::bitcast,
                            dtor);
  } else {
    dtor = ConstantOp::create(
        builder, loc,
        ConstPtrAttr::get(programVoidPtrType, builder.getI64IntegerAttr(0)));
  }

  TryCallOp::create(builder, loc, SymbolRefAttr::get(cxaThrowFunc), voidType,
                    normalDest, unwindDest, ValueRange{exnPtr, typeInfo, dtor});
  op.erase();
  return success();
}

// Lower a cir.init_catch_param into the Itanium-specific sequence that
// materializes the catch parameter's local variable from the exception
// pointer returned by __cxa_begin_catch. The shape of the lowering
// depends on the init catch kind:
//
//   - Reference: the begin_catch result is the adjusted exception object
//     pointer, so just bitcast and store it into the alloca.
//   - ReferenceToPointer: the companion `cir.construct_catch_param`
//     already bound the reference to the exception object, so this lowering
//     is a no-op.
//   - ReferenceToRecordPointer: the begin_catch result is the adjusted
//     pointer value itself, so store it into a temporary and bind the
//     reference to the temporary.
//   - Pointer: the begin_catch result is
//     the pointer value itself, so just bitcast and store it into the
//     alloca.
//   - Scalar (any other by-value catch): treat the begin_catch result as a
//     pointer to the value, load it, and store it into the alloca.
//   - Objc: Handle pointer representation with ObjCLifetime.
//   - TrivialCopy: copy the exception
//     object's bytes into the alloca via cir.copy.
//   - NonTrivialCopy: the construction was already performed by the
//     companion `cir.construct_catch_param` before `cir.begin_catch`, so
//     this lowering is a no-op.
//
void ItaniumEHLowering::lowerInitCatchParam(InitCatchParamOp op) {
  builder.setInsertionPoint(op);
  Location loc = op.getLoc();
  Value exnPtr = op.getExnPtr();
  Value paramAddr = op.getParamAddr();
  auto paramAddrType = cast<PointerType>(paramAddr.getType());
  Type elementType = paramAddrType.getPointee();
  InitCatchKind kind = op.getKind();

  switch (kind) {
  case InitCatchKind::Reference: {
    Value casted =
        CastOp::create(builder, loc, elementType, CastKind::bitcast, exnPtr);
    StoreOp::create(builder, loc, casted, paramAddr);
    break;
  }
  case InitCatchKind::ReferenceToPointer:
    // The reference was bound to the exception object by the matching
    // cir.construct_catch_param before cir.begin_catch.
    break;
  case InitCatchKind::ReferenceToRecordPointer: {
    // __cxa_begin_catch returns the caught pointer by value, and the
    // personality function may have adjusted it.  Store the adjusted pointer
    // into a temporary and bind the reference to it.  Assigning to the catch
    // parameter then changes the temporary, not the exception object, which
    // departs from the language semantics.
    auto caughtType =
        cast<PointerType>(cast<PointerType>(elementType).getPointee());
    AllocaOp byRefTmp;
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(
          &op->getParentOfType<FuncOp>().getBody().front());
      DataLayout dataLayout(mod);
      uint64_t alignment =
          dataLayout.getAlignment(caughtType, /*useABIAlign=*/true).value();
      byRefTmp = AllocaOp::create(builder, loc, elementType, "exn.byref.tmp",
                                  alignment);
    }
    Value casted =
        CastOp::create(builder, loc, caughtType, CastKind::bitcast, exnPtr);
    StoreOp::create(builder, loc, casted, byRefTmp);
    StoreOp::create(builder, loc, byRefTmp, paramAddr);
    break;
  }
  case InitCatchKind::TrivialCopy: {
    Value srcPtr =
        CastOp::create(builder, loc, paramAddrType, CastKind::bitcast, exnPtr);
    CopyOp::create(builder, loc, paramAddr, srcPtr, {}, {});
    break;
  }
  case InitCatchKind::NonTrivialCopy:
    // The non-trivial copy was performed by the matching
    // cir.construct_catch_param before cir.begin_catch.
    break;
  case InitCatchKind::Scalar: {
    // Scalar by-value catch (integer, float, complex, etc.). The begin_catch
    // result points into the exception object; load the value through a
    // typed pointer and store it into the alloca.
    Value srcPtr =
        CastOp::create(builder, loc, paramAddrType, CastKind::bitcast, exnPtr);
    auto loadOp = LoadOp::create(builder, loc, elementType, srcPtr);
    StoreOp::create(builder, loc, loadOp.getResult(), paramAddr);
    break;
  }
  case InitCatchKind::Pointer: {
    Value casted =
        CastOp::create(builder, loc, elementType, CastKind::bitcast, exnPtr);
    StoreOp::create(builder, loc, casted, paramAddr);
    break;
  }
  case InitCatchKind::Objc:
    llvm_unreachable("InitCatchParam: ObjCLifetime is NYI");
    break;
  }

  op.erase();
}

//===----------------------------------------------------------------------===//
// The Pass
//===----------------------------------------------------------------------===//

// Erase all catch-init thunks after the EHABI lowering. CIRGen emits a thunk
// for every `cir.construct_catch_param` op, but those uses should all have
// been replaced during the lowering.
static void eraseCatchCopyThunks(Module mod) {
  for (FuncOp f : llvm::make_early_inc_range(mod.getOps<FuncOp>())) {
    if (!hasUnitAttr(f, UnitAttrKind::CatchCopyThunk))
      continue;
    // This is an expensive check, so we need to rely on the implementation
    // to have done the right thing.
    assert(SymbolTable::symbolKnownUseEmpty(f, mod) &&
           "catch-init helper has remaining users");
    f.erase();
  }
}

// Return an op that needs ABI-specific lowering, or null if there is none.
static Operation *findEHOpToLower(Module mod) {
  Operation *ehOp = nullptr;
  mod.walk([&](Operation *op) {
    if (!isa<EhInitiateOp, InitCatchParamOp, TryThrowOp>(op))
      return WalkResult::advance();
    ehOp = op;
    return WalkResult::interrupt();
  });
  return ehOp;
}

static LogicalResult lowerEHABI(Module mod) {
  // The triple selects the ABI, so it is only needed if there is EH to lower.
  std::optional<llvm::Triple> triple = getTripleFromModule(mod);
  if (!triple) {
    if (Operation *ehOp = findEHOpToLower(mod))
      return ehOp->emitOpError()
             << "requires a '" << AttrName::Triple << "' module attribute";
    return success();
  }

  // The Microsoft C++ ABI targets a Windows MSVC environment; everything else
  // uses Itanium.
  if (triple->isWindowsMSVCEnvironment()) {
    if (Operation *ehOp = findEHOpToLower(mod))
      return ehOp->emitError(
          "EH ABI lowering is not yet implemented for the Microsoft ABI");
    return success();
  }

  if (failed(ItaniumEHLowering(mod).run()))
    return failure();

  // The thunks have been inlined into all users.
  eraseCatchCopyThunks(mod);
  return success();
}

namespace {
struct CIREHABILoweringPass : Pass {
  CIREHABILoweringPass() : Pass("CIREHABILowering", "cir-eh-abi-lowering") {}

  void runOnModule() override {
    if (!lowerEHABI(getModule()).succeeded())
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> cir::createCIREHABILoweringPass() {
  return std::make_unique<CIREHABILoweringPass>();
}
