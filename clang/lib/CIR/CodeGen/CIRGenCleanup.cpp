//===--- CIRGenCleanup.cpp - Bookkeeping and code emission for cleanups ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains code dealing with the IR generation for cleanups
// and related information.
//
// A "cleanup" is a piece of code which needs to be executed whenever
// control transfers out of a particular scope.  This can be
// conditionalized to occur only on exceptional control flow, only on
// normal control flow, or both.
//
//===----------------------------------------------------------------------===//

#include "CIRGenCleanup.h"
#include "CIRGenFunction.h"

#include "clang/AST/RecursiveASTVisitor.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {
// Return true if the expression tree contains a construct that causes cleanups
// to be deferred via pushFullExprCleanup.
class ConditionalEvaluationFinder
    : public RecursiveASTVisitor<ConditionalEvaluationFinder> {
  bool foundConditional = false;
  bool inResumeExpr = false;

  bool traverseSuspendExpr(CoroutineSuspendExpr *e) {
    return TraverseStmt(e->getCommonExpr()) && traverseResumeExpr(e);
  }

  // Traverse the resume expression of \p e, except for the binding of its
  // result, which emitSuspendExpression destroys after the cir.await.
  bool traverseResumeExpr(CoroutineSuspendExpr *e) {
    Expr *resume = e->getResumeExpr();
    if (auto *bind = dyn_cast_if_present<CXXBindTemporaryExpr>(resume))
      resume = bind->getSubExpr();
    llvm::SaveAndRestore inResume(inResumeExpr, true);
    return TraverseStmt(resume);
  }

public:
  static bool needsCleanupScope(const Stmt *s) {
    ConditionalEvaluationFinder finder;
    finder.TraverseStmt(const_cast<Stmt *>(s));
    return finder.foundConditional;
  }

  static bool resumeExprDefersCleanups(const CoroutineSuspendExpr &s) {
    ConditionalEvaluationFinder finder;
    finder.traverseResumeExpr(const_cast<CoroutineSuspendExpr *>(&s));
    return finder.foundConditional;
  }

  // Default arguments and default member initializers can contain conditional
  // temporaries whose cleanups belong to the enclosing full-expression.
  bool shouldVisitImplicitCode() const { return true; }

  bool VisitAbstractConditionalOperator(AbstractConditionalOperator *) {
    foundConditional = true;
    return false;
  }

  bool VisitBinaryOperator(BinaryOperator *e) {
    if (e->isLogicalOp()) {
      foundConditional = true;
      return false;
    }
    return true;
  }

  bool VisitCXXNewExpr(CXXNewExpr *e) {
    // If the new expression has an initializer, the initializer may contain a
    // a temporary expression that requires deferred cleanup. If we're emitting
    // a null check, we need to make this cleanup conditional.
    if (e->hasInitializer() && e->shouldNullCheckAllocation()) {
      foundConditional = true;
      return false;
    }
    return true;
  }

  // Don't cross evaluation-context boundaries. Only the initializers of a
  // lambda's captures are part of the enclosing full-expression.
  bool TraverseLambdaExpr(LambdaExpr *e) {
    for (Expr *init : e->capture_inits())
      if (init && !TraverseStmt(init))
        return false;
    return true;
  }
  bool TraverseBlockExpr(BlockExpr *) { return true; }
  bool TraverseStmtExpr(StmtExpr *) { return true; }

  bool TraverseGCCAsmStmt(GCCAsmStmt *s) {
    for (Stmt *operand : s->children())
      if (!TraverseStmt(operand))
        return false;
    return true;
  }

  // Traverse the common and resume expressions, whose temporaries belong to
  // the enclosing full-expression. Ready and suspend have their own cleanup
  // boundaries. The resume result's cleanup is handled separately.
  bool TraverseCoawaitExpr(CoawaitExpr *e) { return traverseSuspendExpr(e); }
  bool TraverseCoyieldExpr(CoyieldExpr *e) { return traverseSuspendExpr(e); }

  bool VisitCXXBindTemporaryExpr(CXXBindTemporaryExpr *) {
    if (!inResumeExpr)
      return true;
    foundConditional = true;
    return false;
  }

  bool VisitMaterializeTemporaryExpr(MaterializeTemporaryExpr *e) {
    if (!inResumeExpr || !e->getType().isDestructedType())
      return true;
    foundConditional = true;
    return false;
  }
};

// Owns a copy of a cleanup and its metadata so they remain valid after the EH
// stack entry is popped.
//
// Every popped cleanup is copied, so the copy must not allocate memory in the
// common case. It goes into \c data, which holds cleanups of up to 8 pointers
// on the stack. A SavedCleanup is normally a local variable, so its inline
// storage, and with it the copy, lives on the stack. Only a larger cleanup
// falls back to the heap. SavedCleanups are trivially copyable, meaning a
// bitwise copy will be performed.
class SavedCleanup {
  struct alignas(EHScopeStack::ScopeStackAlignment) StorageUnit {
    char bytes[EHScopeStack::ScopeStackAlignment];
  };
  llvm::SmallVector<StorageUnit, 8 * sizeof(void *) / sizeof(StorageUnit)> data;
  size_t size;
  CleanupKind kind;
  Address activeFlag;

public:
  explicit SavedCleanup(EHCleanupScope &scope)
      : size(scope.getCleanupSize()), activeFlag(scope.getActiveFlag()) {
    unsigned cleanupKind = 0;
    if (scope.isNormalCleanup())
      cleanupKind |= NormalCleanup;
    if (scope.isEHCleanup())
      cleanupKind |= EHCleanup;
    if (scope.isLifetimeMarker())
      cleanupKind |= LifetimeMarker;
    kind = static_cast<CleanupKind>(cleanupKind);

    data.resize_for_overwrite(llvm::divideCeil(size, sizeof(StorageUnit)));
    memcpy(data.data(), scope.getCleanupBuffer(), size);
  }

  const void *getData() const { return data.data(); }
  size_t getSize() const { return size; }
  CleanupKind getKind() const { return kind; }
  Address getActiveFlag() const { return activeFlag; }

  EHScopeStack::Cleanup *getCleanup() {
    return reinterpret_cast<EHScopeStack::Cleanup *>(data.data());
  }

  EHScopeStack::Cleanup::Flags getFlags() const {
    EHScopeStack::Cleanup::Flags flags;
    if (kind & NormalCleanup)
      flags.setIsNormalCleanupKind();
    if (kind & EHCleanup)
      flags.setIsEHCleanupKind();
    return flags;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// CIRGenFunction cleanup related
//===----------------------------------------------------------------------===//

bool CIRGenFunction::resumeExprDefersCleanups(const CoroutineSuspendExpr &s) {
  return ConditionalEvaluationFinder::resumeExprDefersCleanups(s);
}

// Emits all the code to cause the given temporary to be cleaned up.
void CIRGenFunction::emitCXXTemporary(const CXXTemporary *temporary,
                                      QualType tempType, Address ptr) {
  pushDestroy(NormalAndEHCleanup, ptr, tempType, destroyCXXObject);
}

Address CIRGenFunction::createCleanupActiveFlag() {
  assert(isInConditionalBranch());
  cir::Location loc = builder.getUnknownLoc();

  // Place the alloca in the function entry block so it dominates everything,
  // including the cleanups of any enclosing cir.cleanup.scope.  We can't rely
  // on the default curLexScope path because we may be inside a ternary branch
  // whose LexicalScope would capture the alloca.
  Address active = createTempAllocaWithoutCast(
      builder.getBoolTy(), CharUnits::One(), loc, "cleanup.cond",
      /*arraySize=*/nullptr, getAllocaInsertPoint(getCurFunctionEntryBlock()));

  // Initialize to false before the outermost conditional.
  {
    cir::OpBuilder::InsertionGuard guard(builder);
    builder.restoreInsertionPoint(outermostConditional->getInsertPoint());
    cir::StoreOp store =
        builder.createFlagStore(loc, false, active.getPointer());
    outermostConditional->advanceInsertPoint(store);
  }

  // Set to true at the current location (inside the conditional branch).
  builder.createFlagStore(loc, true, active.getPointer());

  return active;
}

void CIRGenFunction::initFullExprCleanup() {
  initFullExprCleanupWithFlag(createCleanupActiveFlag());
}

void CIRGenFunction::initFullExprCleanupWithFlag(Address activeFlag) {
  EHCleanupScope &cleanup = cast<EHCleanupScope>(*ehStack.begin());
  assert(!cleanup.hasActiveFlag() && "cleanup already has active flag?");
  cleanup.setActiveFlag(activeFlag);

  cleanup.setTestFlagInNormalCleanup(cleanup.isNormalCleanup());
  cleanup.setTestFlagInEHCleanup(cleanup.isEHCleanup());
}

// Creates a cir.cleanup.scope that has no cleanups yet.
static cir::CleanupScopeOp createCleanupScope(cir::OpBuilder &builder,
                                              cir::Location loc) {
  return cir::CleanupScopeOp::create(
      builder, loc,
      builder.buildRegion(loc, [](cir::OpBuilder &, cir::Location) {}));
}

CIRGenFunction::FullExprCleanupScope::FullExprCleanupScope(CIRGenFunction &cgf,
                                                           const Stmt *s)
    : cgf(cgf), cleanups(cgf), scope(nullptr),
      oldFullExprCleanupScope(cgf.currentFullExprCleanupScope),
      oldOutermostConditional(cgf.outermostConditional),
      oldHiddenOutermostConditional(cgf.hiddenOutermostConditional),
      deferredCleanupStackSize(cgf.deferredConditionalCleanupStack.size()),
      conditionalScopeDepth(cgf.conditionalCleanupScopes.size()) {

  assert(s && "expected an AST root for a cleanup boundary");
  if (ConditionalEvaluationFinder::needsCleanupScope(s)) {
    cir::Location loc = cgf.builder.getUnknownLoc();
    scope = createCleanupScope(cgf.builder, loc);
    cgf.builder.setInsertionPointToEnd(scope.getBodyRegion().front());
  }

  // Conditional cleanup scopes are only opened while a full-expression scope
  // is active to close them.
  cgf.currentFullExprCleanupScope = scope;

  // This full-expression owns its cleanups, even inside a conditional branch.
  // Hide the outer conditional to keep those cleanups here, but remember it
  // for lifetime-extended temporaries whose cleanups belong to an outer scope.
  if (cgf.outermostConditional)
    cgf.hiddenOutermostConditional = cgf.outermostConditional;
  cgf.outermostConditional = nullptr;
}

// If the alloca that backs \p addr is currently nested inside the body
// region of \p scope, hoist it, and any cast chain leading to it, out of the
// scope so the alloca dominates the cleanup at the start of the scope.
static void hoistAllocaOutOfCleanupScope(CIRGenFunction &cgf, Address addr,
                                         cir::CleanupScopeOp scope) {
  cir::AllocaOp alloca = addr.getUnderlyingAllocaOp(cgf.getBuilder());
  if (!alloca)
    return;

  // If the alloca is not contained within the cleanup scope we're currently
  // proccessing we don't need to hoist it.
  auto cur = alloca->getParentOfType<cir::CleanupScopeOp>();
  while (cur && cur != scope)
    cur = cur->getParentOfType<cir::CleanupScopeOp>();
  if (cur != scope)
    return;

  // Place the alloca at the canonical alloca insertion point of the block
  // containing the cleanup scope op, so it groups with any preceding
  // allocas / labels and dominates the whole scope.
  cir::Block parentBlock = scope->getBlock();
  cir::OpBuilder::InsertPoint ip = cgf.getAllocaInsertPoint(parentBlock);
  alloca->moveBefore(parentBlock, ip.getPoint());

  // Move any cast chain that consumes the alloca's result to immediately after
  // the alloca, so the address used by the deferred cleanup also dominates the
  // cleanup region. We walk down the chain starting from the alloca's user
  // that the Address was built from. This is very conservative. In practice,
  // we should only ever see alloca or address_space(alloca) operations here.
  cir::Value ptr = addr.getPointer();
  llvm::SmallVector<cir::CastOp> casts;
  for (cir::Operation cur = ptr.getDefiningOp(cgf.getBuilder());
       cur && cur != alloca;) {
    auto cast = cir::dyn_cast<cir::CastOp>(cur);
    if (!cast)
      break;
    casts.push_back(cast);
    cur = cast.getSrc().getDefiningOp(cgf.getBuilder());
  }
  // Move casts in source order (closest to the alloca first).
  cir::Operation prev = alloca;
  for (cir::CastOp cast : llvm::reverse(casts)) {
    cast->moveAfter(prev);
    prev = cast;
  }
}

// Close a cleanup scope opened by a ConditionalEvaluation. Terminate its body
// region and emit this scope's slice of deferredConditionalCleanupStack into
// its cleanup, in reverse of push order. An insertion point that was
// inside the scope's body is moved to immediately after the scope op.
static void closeConditionalCleanupScope(
    CIRGenFunction &cgf,
    const CIRGenFunction::ConditionalCleanupScope &condScope) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  cir::CleanupScopeOp scope = condScope.scope;
  cir::CleanupOp cleanup = condScope.cleanup;
  size_t base = condScope.deferredCleanupStackSize;
  auto &stack = cgf.deferredConditionalCleanupStack;
  bool hasDeferredCleanups = stack.size() > base;

  // Make sure the body region has a terminator.
  {
    cir::OpBuilder::InsertionGuard guard(builder);
    cir::Block lastBodyBlock = scope.getBodyRegion().back();
    builder.setInsertionPointToEnd(lastBodyBlock);
    if (lastBodyBlock.empty() ||
        !lastBodyBlock.back().hasTrait(cir::OpTrait::IsTerminator))
      builder.createYield(scope.getLoc());
  }

  // Each deferred cleanup references its addr from the cleanup region
  // we are about to fill. If the alloca that backs that addr was created
  // inside this scope's body region, hoist it out so it dominates the cleanup
  // region.
  if (hasDeferredCleanups) {
    for (const CIRGenFunction::PendingCleanupEntry &entry :
         llvm::make_range(stack.begin() + base, stack.end()))
      hoistAllocaOutOfCleanupScope(cgf, entry.addr, scope);
  }

  {
    cir::OpBuilder::InsertionGuard guard(builder);
    cir::Block cleanupBlock = cleanup.getCleanupRegion().front();
    builder.setInsertionPointToEnd(cleanupBlock);

    for (const CIRGenFunction::PendingCleanupEntry &entry :
         llvm::reverse(llvm::make_range(stack.begin() + base, stack.end()))) {
      if (entry.activeFlag.isValid()) {
        // We may have hoisted this alloca out of the cleanup scope. If so, we
        // will have also hoisted any casts between it and the address that we
        // stored in the deferredConditionalCleanupStack. While I can't find a
        // case where this actually happens, there is a theoretical
        // possibility that we could have a second address that uses an alloca
        // that has already been hoisted but a different cast chain. This
        // assert guards against that possibility.
        assert(entry.addr.getUnderlyingAllocaOp(builder) &&
               (entry.addr.getUnderlyingAllocaOp(builder)->getBlock() ==
                entry.addr.getPointer().getDefiningOp(builder).getBlock()) &&
               "alloca and cast are in different blocks");
        cir::Value flag = builder.createLoad(scope.getLoc(), entry.activeFlag);
        cir::IfOp::create(builder, scope.getLoc(), flag,
                          /*withElseRegion=*/false,
                          [&](cir::OpBuilder &b, cir::Location loc) {
                            cgf.emitDestroy(entry.addr, entry.type,
                                            entry.destroyer);
                            builder.createYield(loc);
                          });
      } else {
        cgf.emitDestroy(entry.addr, entry.type, entry.destroyer);
      }
    }
    builder.createYield(scope.getLoc());
  }

  stack.truncate(base);

  // Move the insertion point out of the scope just closed, but only if it was
  // inside it. Moving it unconditionally can strand it outside the region it
  // belonged to, leaving an enclosing scope unterminated. popCleanup guards
  // this the same way.
  cir::Block insertBlock = builder.getInsertionBlock();
  if (insertBlock &&
      scope.getBodyRegion().findAncestorBlockInRegion(insertBlock))
    builder.setInsertionPointAfter(scope);
}

void CIRGenFunction::FullExprCleanupScope::exit(
    ArrayRef<cir::Value *> valuesToReload) {
  assert(!exited && "FullExprCleanupScope::exit called twice");
  exited = true;

  cgf.currentFullExprCleanupScope = oldFullExprCleanupScope;
  cgf.outermostConditional = oldOutermostConditional;
  cgf.hiddenOutermostConditional = oldHiddenOutermostConditional;

  size_t oldSize = deferredCleanupStackSize;

  if (!scope) {
    assert(cgf.conditionalCleanupScopes.size() == conditionalScopeDepth &&
           "conditional cleanup scope opened without one to close it");
    cgf.deferredConditionalCleanupStack.truncate(oldSize);
    cleanups.forceCleanup(valuesToReload);
    return;
  }

  // Spill any values that callers need after the scope is closed.
  SmallVector<Address> tempAllocas;
  for (cir::Value *valPtr : valuesToReload) {
    cir::Value val = *valPtr;
    if (!val) {
      tempAllocas.push_back(Address::invalid());
      continue;
    }
    Address temp = cgf.createDefaultAlignTempAlloca(
        val.getType(cgf.getBuilder()), val.getLoc(cgf.getBuilder()),
        "tmp.exprcleanup");
    tempAllocas.push_back(temp);
    cgf.builder.createStore(val.getLoc(cgf.getBuilder()), val, temp);
  }

  // Close the cleanup scopes opened by conditionals in this full expression,
  // innermost first. The EH cleanups popped below own the scopes enclosing
  // these, so they are closed after.
  while (cgf.conditionalCleanupScopes.size() > conditionalScopeDepth)
    closeConditionalCleanupScope(cgf,
                                 cgf.conditionalCleanupScopes.pop_back_val());

  // Pop any EH cleanups that were pushed during the expression but leave
  // any lifetime-extended cleanups so that they can be promoted to the EH
  // stack after we've finished emitting any deferred cleanups.
  cleanups.forceCleanupExceptLifetimeExtended();

  // Make sure the cleanup scope body region has a terminator.
  {
    cir::OpBuilder::InsertionGuard guard(cgf.builder);
    cir::Block lastBodyBlock = scope.getBodyRegion().back();
    cgf.builder.setInsertionPointToEnd(lastBodyBlock);
    if (lastBodyBlock.empty() ||
        !lastBodyBlock.back().hasTrait(cir::OpTrait::IsTerminator))
      cgf.builder.createYield(scope.getLoc());
  }

  // Deferred cleanups are emitted into the conditional scopes closed above, so
  // this scope has no cleanups and canonicalization will inline it.
  assert(cgf.deferredConditionalCleanupStack.size() == oldSize &&
         "deferred cleanups were not consumed by a conditional scope");
  cgf.builder.setInsertionPointAfter(scope);

  // Promote any lifetime-extended cleanups onto the EH scope stack. The new
  // cir.cleanup.scope ops created here will wrap any code in the enclosing
  // scope, including reloads of any spilled values below, so the
  // lifetime-extended destructors run at the correct point.
  cleanups.forceLifetimeExtendedCleanups();

  // Reload spilled values now that the builder is after the closed scope.
  for (auto [addr, valPtr] : llvm::zip(tempAllocas, valuesToReload)) {
    if (!addr.isValid())
      continue;
    *valPtr = cgf.builder.createLoad(valPtr->getLoc(cgf.getBuilder()), addr);
  }
}

//===----------------------------------------------------------------------===//
// EHScopeStack
//===----------------------------------------------------------------------===//

void EHScopeStack::Cleanup::anchor() {}

EHScopeStack::stable_iterator
EHScopeStack::getInnermostActiveNormalCleanup() const {
  stable_iterator si = getInnermostNormalCleanup();
  stable_iterator se = stable_end();
  while (si != se) {
    EHCleanupScope &cleanup = llvm::cast<EHCleanupScope>(*find(si));
    if (cleanup.isActive())
      return si;
    si = cleanup.getEnclosingNormalCleanup();
  }
  return stable_end();
}

// Push an entry of the given size onto this protected-scope stack.
char *EHScopeStack::allocate(size_t size) {
  size = llvm::alignTo(size, ScopeStackAlignment);
  if (!startOfBuffer) {
    unsigned capacity = llvm::PowerOf2Ceil(std::max<size_t>(size, 1024ul));
    startOfBuffer = std::make_unique<char[]>(capacity);
    startOfData = endOfBuffer = startOfBuffer.get() + capacity;
  } else if (static_cast<size_t>(startOfData - startOfBuffer.get()) < size) {
    unsigned currentCapacity = endOfBuffer - startOfBuffer.get();
    unsigned usedCapacity =
        currentCapacity - (startOfData - startOfBuffer.get());
    unsigned requiredCapacity = usedCapacity + size;
    // We know from the 'else if' condition that requiredCapacity is greater
    // than currentCapacity.
    unsigned newCapacity = llvm::PowerOf2Ceil(requiredCapacity);

    std::unique_ptr<char[]> newStartOfBuffer =
        std::make_unique<char[]>(newCapacity);
    char *newEndOfBuffer = newStartOfBuffer.get() + newCapacity;
    char *newStartOfData = newEndOfBuffer - usedCapacity;
    memcpy(newStartOfData, startOfData, usedCapacity);
    startOfBuffer.swap(newStartOfBuffer);
    endOfBuffer = newEndOfBuffer;
    startOfData = newStartOfData;
  }

  assert(startOfBuffer.get() + size <= startOfData);
  startOfData -= size;
  return startOfData;
}

void EHScopeStack::deallocate(size_t size) {
  startOfData += llvm::alignTo(size, ScopeStackAlignment);
}

// Returns the cir.cleanup.scope of the innermost cleanup if the current
// RunCleanupsScope has pushed it and it still extends to the insertion point.
cir::CleanupScopeOp EHScopeStack::getSharedCleanupScope() const {
  if (!cgf->currentCleanupStackDepth.strictlyEncloses(stable_begin()))
    return {};
  auto *innermost = dyn_cast<EHCleanupScope>(&*begin());
  cir::CleanupScopeOp scope =
      innermost ? innermost->getCleanupScopeOp() : cir::CleanupScopeOp();
  const CIRGenBuilderTy &builder = cgf->getBuilder();
  cir::Block block = builder.getInsertionBlock();
  if (!scope || block != scope.getBodyRegion().back() ||
      builder.getInsertionPoint() != block.end())
    return {};
  return scope;
}

void *EHScopeStack::pushCleanup(CleanupKind kind, size_t size) {
  bool opensScope = !(kind & UntilScopeEnd) || !getSharedCleanupScope();
  char *buffer = allocate(EHCleanupScope::getSizeForCleanupSize(size));
  bool isNormalCleanup = kind & NormalCleanup;
  bool isEHCleanup = kind & EHCleanup;
  bool isLifetimeMarker = kind & LifetimeMarker;
  bool skipCleanupScope = false;

  // Per C++ [except.terminate], it is implementation-defined whether none,
  // some, or all cleanups are called before std::terminate. When terminate is
  // the innermost EH scope, omit the EH cleanup.
  if (inTerminateScope())
    isEHCleanup = false;

  cir::CleanupKind cleanupKind = cir::CleanupKind::All;
  if (isEHCleanup && cgf->getLangOpts().Exceptions) {
    cleanupKind =
        isNormalCleanup ? cir::CleanupKind::All : cir::CleanupKind::EH;
  } else {
    // Exceptions are disabled, terminate is the innermost EH scope, or no EH
    // flag was requested. Drop the EH flag so the scope entry stays consistent
    // with the op's cleanup kind.
    isEHCleanup = false;
    if (isNormalCleanup)
      cleanupKind = cir::CleanupKind::Normal;
    else
      skipCleanupScope = true;
  }

  // While emitting a variable with captured cleanups, suppress
  // cir.cleanup.scope creation. The variable's cleanups are captured on the EH
  // stack and later emitted into the cleanup region of the op that owns them.
  if (capturingCleanups)
    skipCleanupScope = true;

  cir::CleanupOp cleanupOp;
  if (skipCleanupScope) {
    opensScope = false;
  } else {
    CIRGenBuilderTy &builder = cgf->getBuilder();
    cir::Location loc = builder.getUnknownLoc();
    // popCleanup() adds the terminator of the body, and emitCleanup() that of
    // the cleanup.
    if (opensScope)
      builder.setInsertionPointToEnd(
          createCleanupScope(builder, loc).getBodyRegion().back());
    cleanupOp = cir::CleanupOp::create(
        builder, loc, cleanupKind,
        builder.buildRegion(loc, [](cir::OpBuilder &, cir::Location) {}));
  }

  EHCleanupScope *scope = new (buffer)
      EHCleanupScope(isNormalCleanup, isEHCleanup, size, cleanupOp, opensScope,
                     innermostNormalCleanup, innermostEHScope);

  if (isNormalCleanup)
    innermostNormalCleanup = stable_begin();

  if (isEHCleanup)
    innermostEHScope = stable_begin();

  if (isLifetimeMarker)
    scope->setLifetimeMarker();

  // With Windows -EHa, Invoke llvm.seh.scope.begin() for EHCleanup
  if (cgf->getLangOpts().EHAsynch && isEHCleanup && !isLifetimeMarker &&
      cgf->getTarget().getCXXABI().isMicrosoft())
    cgf->cgm.errorNYI("push seh cleanup");

  return scope->getCleanupBuffer();
}

void EHScopeStack::popCleanup() {
  assert(!empty() && "popping exception stack when not empty");

  assert(isa<EHCleanupScope>(*begin()));
  EHCleanupScope &cleanup = cast<EHCleanupScope>(*begin());
  innermostNormalCleanup = cleanup.getEnclosingNormalCleanup();
  innermostEHScope = cleanup.getEnclosingEHScope();
  deallocate(cleanup.getAllocatedSize());

  if (cleanup.getOpensScope()) {
    cir::CleanupScopeOp cleanupScope = cleanup.getCleanupScopeOp();
    auto block = cleanupScope.getBodyRegion().back();
    if (!block.mightHaveTerminator()) {
      cir::OpBuilder::InsertionGuard guard(cgf->getBuilder());
      cgf->getBuilder().setInsertionPointToEnd(block);
      cir::YieldOp::create(cgf->getBuilder(),
                           cgf->getBuilder().getUnknownLoc());
    }
    // If the insertion point was inside the cleanup scope we just closed, move
    // it to immediate after the scope.
    cir::Block insertBlock = cgf->getBuilder().getInsertionBlock();
    if (insertBlock &&
        cleanupScope.getBodyRegion().findAncestorBlockInRegion(insertBlock))
      cgf->getBuilder().setInsertionPointAfter(cleanupScope);
  }

  // Destroy the cleanup.
  cleanup.destroy();
}

void EHScopeStack::pushTerminate() {
  char *buffer = allocate(EHTerminateScope::getSize());
  new (buffer) EHTerminateScope(innermostEHScope);
  innermostEHScope = stable_begin();
}

void EHScopeStack::popTerminate() {
  assert(!empty() && "popping exception stack when not empty");
  assert(isa<EHTerminateScope>(*begin()));
  EHTerminateScope &scope = cast<EHTerminateScope>(*begin());
  innermostEHScope = scope.getEnclosingEHScope();
  deallocate(EHTerminateScope::getSize());
}

void EHScopeStack::pushCatch() {
  char *buffer = allocate(EHCatchScope::getSize());
  new (buffer) EHCatchScope(innermostEHScope);
  innermostEHScope = stable_begin();
}

void EHScopeStack::popCatch() {
  assert(!empty() && "popping exception stack when not empty");
  assert(isa<EHCatchScope>(*begin()));
  EHCatchScope &scope = cast<EHCatchScope>(*begin());
  innermostEHScope = scope.getEnclosingEHScope();
  deallocate(EHCatchScope::getSize());
}

bool EHScopeStack::inTerminateScope() const {
  return innermostEHScope != stable_end() &&
         find(innermostEHScope)->getKind() == EHScope::Terminate;
}

bool EHScopeStack::requiresCatchOrCleanup() const {
  for (stable_iterator si = getInnermostEHScope(); si != stable_end();) {
    if (auto *cleanup = dyn_cast<EHCleanupScope>(&*find(si))) {
      if (cleanup->isLifetimeMarker()) {
        // Skip lifetime markers and continue from the enclosing EH scope
        si = cleanup->getEnclosingEHScope();
        continue;
      }
    }
    return true;
  }
  return false;
}

// The given cleanup block is being deactivated. Configure a cleanup variable
// if necessary.
static void setupCleanupBlockDeactivation(CIRGenFunction &cgf,
                                          EHScopeStack::stable_iterator c,
                                          cir::Operation dominatingIP) {
  EHCleanupScope &scope = cast<EHCleanupScope>(*cgf.ehStack.find(c));

  // An EH-only cleanup has both flags clear when pushCleanup dropped
  // the EH flag. That happens when exceptions are disabled, and when
  // the innermost EH scope is a terminate scope. The cleanup never
  // runs, so there is no active flag to clear.
  if (!scope.isNormalCleanup() && !scope.isEHCleanup())
    return;

  scope.setTestFlagInNormalCleanup(scope.isNormalCleanup());
  scope.setTestFlagInEHCleanup(scope.isEHCleanup());

  CIRGenBuilderTy &builder = cgf.getBuilder();

  // If the cleanup block doesn't exist yet, create it and set its initial
  // value to `true`. If we are inside a conditional branch, the value must be
  // initialized before the conditional branch begins.
  Address var = scope.getActiveFlag();
  if (!var.isValid()) {
    cir::Location loc = builder.getUnknownLoc();

    var = cgf.createTempAllocaWithoutCast(builder.getBoolTy(), CharUnits::One(),
                                          loc, "cleanup.isactive");
    scope.setActiveFlag(var);

    assert(dominatingIP && "no existing variable and no dominating IP!");

    if (cgf.isInConditionalBranch()) {
      cir::Value val = builder.getBool(true, loc);
      cgf.setBeforeOutermostConditional(val, var);
    } else {
      cir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(dominatingIP);
      builder.createFlagStore(loc, true, var.getPointer());
    }
  }

  // The code above sets the `isActive` flag to `true` as its initial state
  // at the point where the variable is created. The code below sets it to
  // `false` at the point where the cleanup is deactivated.
  cir::Location loc = builder.getUnknownLoc();
  builder.createFlagStore(loc, false, var.getPointer());
}

static bool enclosesOpenConditionalCleanupScope(CIRGenFunction &cgf,
                                                EHCleanupScope &scope) {
  cir::CleanupScopeOp op = scope.getCleanupScopeOp();
  return op &&
         llvm::any_of(cgf.conditionalCleanupScopes, [&](const auto &condScope) {
           return op->isProperAncestor(condScope.scope);
         });
}

// Deactivate a cleanup that was created in an active state.
void CIRGenFunction::deactivateCleanupBlock(EHScopeStack::stable_iterator c,
                                            cir::Operation dominatingIP) {
  assert(c != ehStack.stable_end() && "deactivating bottom of stack?");
  EHCleanupScope &scope = cast<EHCleanupScope>(*ehStack.find(c));
  assert(scope.isActive() && "double deactivation");

  // If it's the top of the stack, just pop it, but do so only if it belongs
  // to the current RunCleanupsScope. If a conditional opened a cleanup scope
  // keep it open till the end of the full-expression.
  if (c == ehStack.stable_begin() &&
      currentCleanupStackDepth.strictlyEncloses(c) &&
      !enclosesOpenConditionalCleanupScope(*this, scope)) {
    popCleanupBlock(/*forDeactivation=*/true);
    return;
  }

  // Otherwise, follow the general case.
  setupCleanupBlockDeactivation(*this, c, dominatingIP);

  scope.setActive(false);
}

static void emitCleanupBody(CIRGenFunction &cgf, EHScopeStack::Cleanup *cleanup,
                            EHScopeStack::Cleanup::Flags flags,
                            Address activeFlag, cir::Location loc) {
  CIRGenBuilderTy &builder = cgf.getBuilder();

  // Ask the cleanup to emit itself.
  assert(cgf.haveInsertPoint() && "expected insertion point");

  if (activeFlag.isValid()) {
    cir::Value isActive = builder.createFlagLoad(loc, activeFlag.getPointer());
    cir::IfOp::create(builder, loc, isActive,
                      /*withElseRegion=*/false,
                      /*thenBuilder=*/
                      [&](cir::OpBuilder &, cir::Location) {
                        cleanup->emit(cgf, flags);
                        assert(cgf.haveInsertPoint() &&
                               "cleanup ended with no insertion point?");
                        builder.createYield(loc);
                      });
  } else {
    cleanup->emit(cgf, flags);
    assert(cgf.haveInsertPoint() && "cleanup ended with no insertion point?");
  }
}

static void emitCleanup(CIRGenFunction &cgf, cir::CleanupOp cleanupOp,
                        EHScopeStack::Cleanup *cleanup,
                        EHScopeStack::Cleanup::Flags flags,
                        Address activeFlag) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  cir::Block block = cleanupOp.getCleanupRegion().back();

  cir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(block);

  emitCleanupBody(cgf, cleanup, flags, activeFlag, cleanupOp.getLoc());

  cir::Block cleanupRegionLastBlock = cleanupOp.getCleanupRegion().back();
  if (cleanupRegionLastBlock.empty() ||
      !cleanupRegionLastBlock.back().hasTrait(cir::OpTrait::IsTerminator)) {
    cir::OpBuilder::InsertionGuard guardCase(builder);
    builder.setInsertionPointToEnd(cleanupRegionLastBlock);
    builder.createYield(cleanupOp.getLoc());
  }
}

// Check whether a cleanup scope body contains any non-yield exits that branch
// through the cleanup. These exits branch through the cleanup and require
// the normal cleanup to be executed even when the cleanup has been
// deactivated.
static bool bodyHasBranchThroughExits(cir::Region bodyRegion) {
  return bodyRegion
      .walk([&](cir::Operation op) {
        if (isa<cir::ReturnOp, cir::GotoOp>(op))
          return cir::WalkResult::interrupt();
        return cir::WalkResult::advance();
      })
      .wasInterrupted();
}

// Pop a cleanup block from the stack.
//
// \param forDeactivation - When true, this indicates that the cleanup block
// is being popped because it was deactivated while at the top of the stack.
void CIRGenFunction::popCleanupBlock(bool forDeactivation) {
  assert(!ehStack.empty() && "cleanup stack is empty!");
  assert(isa<EHCleanupScope>(*ehStack.begin()) && "top not a cleanup!");
  EHCleanupScope &scope = cast<EHCleanupScope>(*ehStack.begin());

  // If we pushed an EH-only cleanup but exceptions are disabled, it will leave
  // an effectively empty cleanup on the EH stack. In that case, there is
  // nothing to do here except pop the cleanup.
  cir::CleanupOp cleanupOp = scope.getCleanupOp();
  if (!cleanupOp) {
    assert(!scope.isNormalCleanup() && !scope.isEHCleanup() &&
           "missing cir.cleanup for active cleanup");
    ehStack.popCleanup();
    return;
  }

  bool requiresNormalCleanup = scope.isNormalCleanup();
  bool requiresEHCleanup = scope.isEHCleanup();

  // When we're popping a cleanup to deactivate it, we need to know if anything
  // in the cleanup scope body region branches through the cleanup handler
  // before the entire cleanup scope body has executed. If the cleanup scope
  // body falls through, we don't want to emit normal cleanup code. However,
  // if the cleanup body region contains early exits (return or goto), we do
  // need to execute the normal cleanup when the early exit is taken. To handle
  // that case, we guard the cleanup with an "active" flag so that it executes
  // conditionally and set the flag to false when the cleanup body falls
  // through. Classic codegen tracks this state with "hasBranches" and
  // "getFixupDepth" on the cleanup scope, but because CIR uses structured
  // control flow, we need to check for early exits and insert the active
  // flag handling here. Note that when a cleanup is deactivated while not at
  // the top of the stack, the active flag gets created in
  // setupCleanupBlockDeactivation.
  if (forDeactivation && requiresNormalCleanup) {
    assert(scope.getOpensScope() && "cleanup was pushed as UntilScopeEnd");
    cir::CleanupScopeOp cleanupScope = scope.getCleanupScopeOp();
    if (bodyHasBranchThroughExits(cleanupScope.getBodyRegion())) {
      // The active flag shouldn't exist if the scope was at the top of the
      // stack when it was deactivated.
      assert(!scope.getActiveFlag().isValid() && "active flag already set");

      // Create the flag.
      cir::Location loc = builder.getUnknownLoc();
      Address activeFlag = createTempAllocaWithoutCast(
          builder.getBoolTy(), CharUnits::One(), loc, "cleanup.isactive");

      // Initialize the flag to true before the cleanup scope (the point where
      // the cleanup becomes active).
      {
        cir::OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(cleanupScope);
        builder.createFlagStore(loc, true, activeFlag.getPointer());
      }

      // Set the flag to false at the end of the cleanup scope body region.
      assert(builder.getInsertionBlock() ==
                 cleanupScope.getBodyRegion().back() &&
             "expected insertion point in cleanup body");
      builder.createFlagStore(loc, false, activeFlag.getPointer());

      scope.setActiveFlag(activeFlag);
      scope.setTestFlagInNormalCleanup(true);
    } else {
      // If the cleanup was pushed on the stack as normal+eh, downgrade it to
      // eh-only.
      if (requiresEHCleanup)
        cleanupOp.setCleanupKind(cir::CleanupKind::EH);
      requiresNormalCleanup = false;
    }
  }

  Address normalActiveFlag = scope.shouldTestFlagInNormalCleanup()
                                 ? scope.getActiveFlag()
                                 : Address::invalid();
  Address ehActiveFlag = scope.shouldTestFlagInEHCleanup()
                             ? scope.getActiveFlag()
                             : Address::invalid();

  // If we don't need the cleanup at all, we're done.
  if (!requiresNormalCleanup && !requiresEHCleanup) {
    // Canonicalization removes the scope if it has no other cleanup.
    ehStack.popCleanup();
    cleanupOp.erase();
    return;
  }

  SavedCleanup cleanup(scope);

  // Determine the active flag for the cleanup handler.
  Address cleanupActiveFlag = normalActiveFlag.isValid() ? normalActiveFlag
                              : ehActiveFlag.isValid()   ? ehActiveFlag
                                                         : Address::invalid();

  // In CIR, the cleanup code is emitted into the region of the cir.cleanup op.
  // There is no CFG threading needed: the lowering to
  // LLVM IR routes the exits of the scope through the cleanup.
  ehStack.popCleanup();
  bool emitInTerminateScope = !requiresNormalCleanup && requiresEHCleanup &&
                              !getEHPersonality(*this).isMSVCPersonality();
  EHScopeStack::TerminateScope terminateScope(ehStack, emitInTerminateScope);
  emitCleanup(*this, cleanupOp, cleanup.getCleanup(), cleanup.getFlags(),
              cleanupActiveFlag);
}

void CIRGenFunction::emitCapturedCleanups(EHScopeStack::stable_iterator depth,
                                          cir::Location loc) {
  // The captured cleanups were pushed while EHScopeStack was capturing
  // cleanups, so they own no cir.cleanup.scope. Emit them directly into the
  // owning op's cleanup region (the current insertion point), popping each off
  // the EH stack.
  while (ehStack.stable_begin() != depth) {
    assert(isa<EHCleanupScope>(*ehStack.begin()) && "top not a cleanup!");
    EHCleanupScope &scope = cast<EHCleanupScope>(*ehStack.begin());
    assert(!scope.getCleanupScopeOp() &&
           "captured cleanup should not own a cleanup scope");

    // A captured cleanup may be guarded by an active flag. The destructor
    // cleanups of a loop condition variable and of the temporaries that its
    // initializer lifetime-extends have one that is false while its
    // initializer runs, so a throwing initializer does not destroy the
    // not-yet-constructed variables. The lifetime-end cleanup has no flag
    // because its lifetime starts before initialization. For a loop, each
    // emission serves both the normal per-iteration exit and the EH unwind
    // path.
    SavedCleanup cleanup(scope);
    ehStack.popCleanup();
    emitCleanupBody(*this, cleanup.getCleanup(), cleanup.getFlags(),
                    cleanup.getActiveFlag(), loc);
  }
}

void CIRGenFunction::emitCapturedCleanupsAsScopes(
    EHScopeStack::stable_iterator depth, cir::Location loc) {
  // Copy the captured cleanups off the EH stack, the last captured one first.
  // Unlike popCleanupBlock, this is not on a hot path, so the copies may live
  // on the heap.
  llvm::SmallVector<SavedCleanup> captured;
  while (ehStack.stable_begin() != depth) {
    assert(isa<EHCleanupScope>(*ehStack.begin()) && "top not a cleanup!");
    EHCleanupScope &scope = cast<EHCleanupScope>(*ehStack.begin());
    assert(!scope.getCleanupScopeOp() &&
           "captured cleanup should not own a cleanup scope");
    assert(!scope.hasActiveFlag() && "captured cleanup with an active flag");
    captured.emplace_back(scope);
    ehStack.popCleanup();
  }

  // Push them again in the order in which they were captured, each one
  // opening a cir.cleanup.scope, and emit them.
  for (const SavedCleanup &cleanup : llvm::reverse(captured)) {
    ehStack.pushCopyOfCleanup(cleanup.getKind(), cleanup.getData(),
                              cleanup.getSize());
    auto &pushed = cast<EHCleanupScope>(*ehStack.begin());
    if (cir::CleanupOp op = pushed.getCleanupOp()) {
      op->setLoc(loc);
      pushed.getCleanupScopeOp()->setLoc(loc);
    }
  }
  popCleanupBlocks(depth);
}

// Pops cleanup blocks until the given savepoint is reached.
void CIRGenFunction::popCleanupBlocks(
    EHScopeStack::stable_iterator oldCleanupStackDepth,
    ArrayRef<cir::Value *> valuesToReload) {
  // If the current stack depth is the same as the cleanup stack depth,
  // we won't be exiting any cleanup scopes, so we don't need to reload
  // any values.
  bool requiresCleanup = false;
  for (auto it = ehStack.begin(), ie = ehStack.find(oldCleanupStackDepth);
       it != ie; ++it) {
    if (isa<EHCleanupScope>(&*it)) {
      requiresCleanup = true;
      break;
    }
  }

  // If there are values that we need to keep live, spill them now before
  // we pop the cleanup blocks. These are passed as pointers to cir::Value
  // because we're going to replace them with the reloaded value.
  SmallVector<Address> tempAllocas;
  if (requiresCleanup) {
    for (cir::Value *valPtr : valuesToReload) {
      cir::Value val = *valPtr;
      if (!val)
        continue;

      // TODO(cir): Check for static allocas.

      Address temp = createDefaultAlignTempAlloca(
          val.getType(builder), val.getLoc(builder), "tmp.exprcleanup");
      tempAllocas.push_back(temp);
      builder.createStore(val.getLoc(builder), val, temp);
    }
  }

  // Pop cleanup blocks until we reach the base stack depth for the
  // current scope.
  bool closesScope = true;
  while (ehStack.stable_begin() != oldCleanupStackDepth) {
    auto &cleanup = cast<EHCleanupScope>(*ehStack.begin());
    closesScope = !cleanup.getCleanupOp() || cleanup.getOpensScope();
    popCleanupBlock();
  }
  assert(closesScope && "a cir.cleanup.scope outlives its RunCleanupsScope");
  (void)closesScope;

  // Reload the values that we spilled, if necessary.
  if (requiresCleanup) {
    for (auto [addr, valPtr] : llvm::zip(tempAllocas, valuesToReload)) {
      cir::Location loc = valPtr->getLoc(builder);
      *valPtr = builder.createLoad(loc, addr);
    }
  }
}

// Pops cleanup blocks until the given savepoint is reached, then add the
// cleanups from the given savepoint in the lifetime-extended cleanups stack.
void CIRGenFunction::popCleanupBlocks(
    EHScopeStack::stable_iterator oldCleanupStackDepth,
    size_t oldLifetimeExtendedSize, ArrayRef<cir::Value *> valuesToReload) {
  popCleanupBlocks(oldCleanupStackDepth, valuesToReload);

  // Promote deferred lifetime-extended cleanups onto the EH scope stack.
  for (const PendingCleanupEntry &cleanup : llvm::make_range(
           lifetimeExtendedCleanupStack.begin() + oldLifetimeExtendedSize,
           lifetimeExtendedCleanupStack.end()))
    pushPendingCleanupToEHStack(cleanup);
  lifetimeExtendedCleanupStack.truncate(oldLifetimeExtendedSize);
}
