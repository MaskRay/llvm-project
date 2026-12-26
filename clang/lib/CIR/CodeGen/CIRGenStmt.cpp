//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emit Stmt nodes as CIR code.
//
//===----------------------------------------------------------------------===//

#include "CIRGenBuilder.h"
#include "CIRGenFunction.h"

#include "clang/AST/ExprCXX.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtOpenACC.h"
#include "clang/AST/StmtOpenMP.h"
#include "clang/AST/StmtSYCL.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/Support.h"
#include "clang/CIR/MissingFeatures.h"
#include "clang/CodeGenUtils/LoopAttributes.h"
#include "clang/CodeGenUtils/StmtUtils.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::CIRGen;
using namespace cir;

// Compute the atomic options that apply for the extent of a clang::atomic
// attributed statement, starting from the enclosing options adjustments on top
// of them.
static clang::AtomicOptions getAdjustedAtomicOptions(clang::AtomicOptions ao,
                                                     const AtomicAttr *aa) {
  if (!aa)
    return ao;
  for (auto option : aa->atomicOptions()) {
    switch (option) {
    case AtomicAttr::remote_memory:
      ao.remote_memory = true;
      break;
    case AtomicAttr::no_remote_memory:
      ao.remote_memory = false;
      break;
    case AtomicAttr::fine_grained_memory:
      ao.fine_grained_memory = true;
      break;
    case AtomicAttr::no_fine_grained_memory:
      ao.fine_grained_memory = false;
      break;
    case AtomicAttr::ignore_denormal_mode:
      ao.ignore_denormal_mode = true;
      break;
    case AtomicAttr::no_ignore_denormal_mode:
      ao.ignore_denormal_mode = false;
      break;
    }
  }
  return ao;
}

static cir::LogicalResult emitStmtWithResult(CIRGenFunction &cgf,
                                             const Stmt *exprResult,
                                             AggValueSlot slot,
                                             Address *lastValue) {
  // We have to special case labels here. They are statements, but when put
  // at the end of a statement expression, they yield the value of their
  // subexpression. Handle this by walking through all labels we encounter,
  // emitting them before we evaluate the subexpr.
  // Similar issues arise for attributed statements.
  while (!isa<Expr>(exprResult)) {
    if (const auto *ls = dyn_cast<LabelStmt>(exprResult)) {
      if (cgf.emitLabel(*ls->getDecl()).failed())
        return cir::failure();
      exprResult = ls->getSubStmt();
    } else if (const auto *as = dyn_cast<AttributedStmt>(exprResult)) {
      // FIXME: Update this if we ever have attributes that affect the
      // semantics of an expression.
      exprResult = as->getSubStmt();
    } else {
      llvm_unreachable("Unknown value statement");
    }
  }

  const Expr *e = cast<Expr>(exprResult);
  QualType exprTy = e->getType();
  if (cgf.hasAggregateEvaluationKind(exprTy)) {
    cgf.emitAggExpr(e, slot);
  } else {
    // We can't return an RValue here because there might be cleanups at
    // the end of the StmtExpr.  Because of that, we have to emit the result
    // here into a temporary alloca.
    cgf.emitAnyExprToMem(e, *lastValue, Qualifiers(),
                         /*IsInit*/ false);
  }

  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitCompoundStmtWithoutScope(
    const CompoundStmt &s, Address *lastValue, AggValueSlot slot) {
  cir::LogicalResult result = cir::success();
  const Stmt *exprResult = s.body_back();
  assert((!lastValue || (lastValue && exprResult)) &&
         "If lastValue is not null then the CompoundStmt must have a "
         "StmtExprResult");

  for (const Stmt *curStmt : s.body()) {
    const bool saveResult = lastValue && exprResult == curStmt;
    if (saveResult) {
      if (emitStmtWithResult(*this, exprResult, slot, lastValue).failed())
        result = cir::failure();
    } else {
      if (emitStmt(curStmt, /*useCurrentScope=*/false).failed())
        result = cir::failure();
    }
  }
  return result;
}

cir::LogicalResult CIRGenFunction::emitAttributedStmt(const AttributedStmt &s) {

  bool noinline = inNoInlineAttributedStmt;
  bool alwaysinline = inAlwaysInlineAttributedStmt;
  const CallExpr *musttail = mustTailCall;
  const AtomicAttr *atomicAttr = nullptr;

  for (const Attr *attr : s.getAttrs()) {
    switch (attr->getKind()) {
    default:
      break;
    case attr::Atomic:
      atomicAttr = cast<AtomicAttr>(attr);
      break;
    case attr::NoMerge:
    case attr::NoConvergent:
    case attr::AMDGPUAvailableVisible:
    case attr::HLSLControlFlowHint:
      cgm.errorNYI(s.getSourceRange(),
                   "Unimplemented statement attribute: ", attr->getKind());
      break;
    case attr::NoInline:
      noinline = true;
      alwaysinline = false;
      break;
    case attr::AlwaysInline:
      alwaysinline = true;
      noinline = false;
      break;
    case attr::MustTail: {
      const Stmt *sub = s.getSubStmt();
      const ReturnStmt *ret = cast<ReturnStmt>(sub);
      musttail = cast<CallExpr>(ret->getRetValue()->IgnoreParens());
      break;
    }
    case attr::CXXAssume: {
      const Expr *assumptionExpr = cast<CXXAssumeAttr>(attr)->getAssumption();
      if (getLangOpts().CXXAssumptions && builder.getInsertionBlock() &&
          !assumptionExpr->HasSideEffects(getContext())) {
        cir::Value assumptionValue = emitCheckedArgForAssume(assumptionExpr);
        cir::AssumeOp::create(builder, getLoc(s.getSourceRange()),
                              assumptionValue, cir::AssumeBundleKind::None,
                              cir::ValueRange{});
      }
    } break;
    }
  }

  assert(!(alwaysinline && noinline) &&
         "alwaysinline and noinline are mutually exclusive");

  SaveAndRestore save_noinline(inNoInlineAttributedStmt, noinline);
  SaveAndRestore save_alwaysinline(inAlwaysInlineAttributedStmt, alwaysinline);

  SaveAndRestore save_musttail(mustTailCall, musttail);

  // clang::atomic adjusts the atomic options for the extent of the statement it
  // is attached to, so they are saved and restored around it.
  clang::AtomicOptions savedAtomicOpts = cgm.getAtomicOpts();
  cgm.setAtomicOpts(getAdjustedAtomicOptions(savedAtomicOpts, atomicAttr));

  cir::LogicalResult result =
      emitStmt(s.getSubStmt(), /*useCurrentScope=*/false, s.getAttrs());

  cgm.setAtomicOpts(savedAtomicOpts);
  return result;
}

cir::LogicalResult CIRGenFunction::emitCompoundStmt(const CompoundStmt &s,
                                                    Address *lastValue,
                                                    AggValueSlot slot) {
  // Add local scope to track new declared variables.
  SymTableScopeTy varScope(symbolTable);
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::OpBuilder::InsertPoint scopeInsPt;
  cir::ScopeOp::create(
      builder, scopeLoc,
      [&](cir::OpBuilder &b, cir::Type &type, cir::Location loc) {
        scopeInsPt = b.saveInsertionPoint();
      });
  cir::OpBuilder::InsertionGuard guard(builder);
  builder.restoreInsertionPoint(scopeInsPt);
  LexicalScope lexScope(*this, scopeLoc, builder.getInsertionBlock());
  return emitCompoundStmtWithoutScope(s, lastValue, slot);
}

void CIRGenFunction::emitStopPoint(const Stmt *s) {
  assert(!cir::MissingFeatures::generateDebugInfo());
}

// Build CIR for a statement. useCurrentScope should be true if no new scopes
// need to be created when finding a compound statement.
cir::LogicalResult CIRGenFunction::emitStmt(const Stmt *s, bool useCurrentScope,
                                            ArrayRef<const Attr *> attr) {
  if (cir::succeeded(emitSimpleStmt(s, useCurrentScope)))
    return cir::success();

  switch (s->getStmtClass()) {
  case Stmt::NoStmtClass:
  case Stmt::CXXCatchStmtClass:
  case Stmt::SEHExceptStmtClass:
  case Stmt::SEHFinallyStmtClass:
  case Stmt::MSDependentExistsStmtClass:
  case Stmt::UnresolvedSYCLKernelCallStmtClass:
    llvm_unreachable("invalid statement class to emit generically");
  case Stmt::BreakStmtClass:
  case Stmt::NullStmtClass:
  case Stmt::CompoundStmtClass:
  case Stmt::ContinueStmtClass:
  case Stmt::DeclStmtClass:
  case Stmt::ReturnStmtClass:
    // The error has been reported.
    return cir::failure();

#define STMT(Type, Base)
#define ABSTRACT_STMT(Op)
#define EXPR(Type, Base) case Stmt::Type##Class:
#include "clang/AST/StmtNodes.inc"
    {
      assert(builder.getInsertionBlock() &&
             "expression emission must have an insertion point");

      emitIgnoredExpr(cast<Expr>(s));

      // Classic codegen has a check here to see if the emitter created a new
      // block that isn't used (comparing the incoming and outgoing insertion
      // points) and deletes the outgoing block if it's not used. In CIR, we
      // will handle that during the cir.canonicalize pass.
      return cir::success();
    }
  case Stmt::IfStmtClass:
    return emitIfStmt(cast<IfStmt>(*s));
  case Stmt::SwitchStmtClass:
    return emitSwitchStmt(cast<SwitchStmt>(*s));
  case Stmt::ForStmtClass:
    return emitForStmt(cast<ForStmt>(*s), attr);
  case Stmt::WhileStmtClass:
    return emitWhileStmt(cast<WhileStmt>(*s), attr);
  case Stmt::DoStmtClass:
    return emitDoStmt(cast<DoStmt>(*s), attr);
  case Stmt::CXXTryStmtClass:
    return emitCXXTryStmt(cast<CXXTryStmt>(*s));
  case Stmt::CXXForRangeStmtClass:
    return emitCXXForRangeStmt(cast<CXXForRangeStmt>(*s), attr);
  case Stmt::CoroutineBodyStmtClass:
    return emitCoroutineBody(cast<CoroutineBodyStmt>(*s));
  case Stmt::IndirectGotoStmtClass:
    return emitIndirectGotoStmt(cast<IndirectGotoStmt>(*s));
  case Stmt::CoreturnStmtClass:
    return emitCoreturnStmt(cast<CoreturnStmt>(*s));
  case Stmt::SYCLKernelCallStmtClass:
    return emitSYCLKernelCallStmt(cast<SYCLKernelCallStmt>(*s));
  case Stmt::GCCAsmStmtClass:
  case Stmt::MSAsmStmtClass:
    return emitAsmStmt(cast<AsmStmt>(*s));
  case Stmt::LabelStmtClass:
  case Stmt::AttributedStmtClass:
  case Stmt::GotoStmtClass:
  case Stmt::DefaultStmtClass:
  case Stmt::CaseStmtClass:
  case Stmt::SEHLeaveStmtClass:
  case Stmt::ObjCAtTryStmtClass:
  case Stmt::ObjCAtThrowStmtClass:
  case Stmt::ObjCAtSynchronizedStmtClass:
  case Stmt::ObjCForCollectionStmtClass:
  case Stmt::ObjCAutoreleasePoolStmtClass:
  case Stmt::SEHTryStmtClass:
  case Stmt::ObjCAtCatchStmtClass:
  case Stmt::ObjCAtFinallyStmtClass:
  case Stmt::DeferStmtClass:
  case Stmt::CXXExpansionStmtPatternClass:
  case Stmt::CXXExpansionStmtInstantiationClass:
  case Stmt::OpenACCComputeConstructClass:
  case Stmt::OpenACCLoopConstructClass:
  case Stmt::OpenACCCombinedConstructClass:
  case Stmt::OpenACCDataConstructClass:
  case Stmt::OpenACCEnterDataConstructClass:
  case Stmt::OpenACCExitDataConstructClass:
  case Stmt::OpenACCHostDataConstructClass:
  case Stmt::OpenACCWaitConstructClass:
  case Stmt::OpenACCInitConstructClass:
  case Stmt::OpenACCShutdownConstructClass:
  case Stmt::OpenACCSetConstructClass:
  case Stmt::OpenACCUpdateConstructClass:
  case Stmt::OpenACCCacheConstructClass:
  case Stmt::OpenACCAtomicConstructClass:
    cgm.errorNYI(s->getSourceRange(),
                 std::string("emitStmt: ") + s->getStmtClassName());
    return cir::failure();
  case Stmt::OMPCanonicalLoopClass:
    return emitStmt(cast<OMPCanonicalLoop>(s)->getLoopStmt(), useCurrentScope,
                    attr);
  case Stmt::OMPScopeDirectiveClass:
  case Stmt::OMPErrorDirectiveClass:
  case Stmt::OMPParallelDirectiveClass:
  case Stmt::OMPTaskwaitDirectiveClass:
  case Stmt::OMPTaskyieldDirectiveClass:
  case Stmt::OMPBarrierDirectiveClass:
  case Stmt::OMPMetaDirectiveClass:
  case Stmt::OMPSimdDirectiveClass:
  case Stmt::OMPTileDirectiveClass:
  case Stmt::OMPUnrollDirectiveClass:
  case Stmt::OMPFuseDirectiveClass:
  case Stmt::OMPForDirectiveClass:
  case Stmt::OMPForSimdDirectiveClass:
  case Stmt::OMPSectionsDirectiveClass:
  case Stmt::OMPSectionDirectiveClass:
  case Stmt::OMPSingleDirectiveClass:
  case Stmt::OMPMasterDirectiveClass:
  case Stmt::OMPCriticalDirectiveClass:
  case Stmt::OMPParallelForDirectiveClass:
  case Stmt::OMPParallelForSimdDirectiveClass:
  case Stmt::OMPParallelMasterDirectiveClass:
  case Stmt::OMPParallelSectionsDirectiveClass:
  case Stmt::OMPTaskDirectiveClass:
  case Stmt::OMPTaskgroupDirectiveClass:
  case Stmt::OMPTaskgraphDirectiveClass:
  case Stmt::OMPFlushDirectiveClass:
  case Stmt::OMPDepobjDirectiveClass:
  case Stmt::OMPScanDirectiveClass:
  case Stmt::OMPOrderedStandaloneDirectiveClass:
  case Stmt::OMPOrderedBlockAssocDirectiveClass:
  case Stmt::OMPAtomicDirectiveClass:
  case Stmt::OMPTargetDirectiveClass:
  case Stmt::OMPTeamsDirectiveClass:
  case Stmt::OMPCancellationPointDirectiveClass:
  case Stmt::OMPCancelDirectiveClass:
  case Stmt::OMPTargetDataDirectiveClass:
  case Stmt::OMPTargetEnterDataDirectiveClass:
  case Stmt::OMPTargetExitDataDirectiveClass:
  case Stmt::OMPTargetParallelDirectiveClass:
  case Stmt::OMPTargetParallelForDirectiveClass:
  case Stmt::OMPTaskLoopDirectiveClass:
  case Stmt::OMPTaskLoopSimdDirectiveClass:
  case Stmt::OMPMaskedTaskLoopDirectiveClass:
  case Stmt::OMPMaskedTaskLoopSimdDirectiveClass:
  case Stmt::OMPMasterTaskLoopDirectiveClass:
  case Stmt::OMPMasterTaskLoopSimdDirectiveClass:
  case Stmt::OMPParallelGenericLoopDirectiveClass:
  case Stmt::OMPParallelMaskedDirectiveClass:
  case Stmt::OMPParallelMaskedTaskLoopDirectiveClass:
  case Stmt::OMPParallelMaskedTaskLoopSimdDirectiveClass:
  case Stmt::OMPParallelMasterTaskLoopDirectiveClass:
  case Stmt::OMPParallelMasterTaskLoopSimdDirectiveClass:
  case Stmt::OMPDistributeDirectiveClass:
  case Stmt::OMPDistributeParallelForDirectiveClass:
  case Stmt::OMPDistributeParallelForSimdDirectiveClass:
  case Stmt::OMPDistributeSimdDirectiveClass:
  case Stmt::OMPTargetParallelGenericLoopDirectiveClass:
  case Stmt::OMPTargetGenericLoopDirectiveClass:
  case Stmt::OMPTargetParallelForSimdDirectiveClass:
  case Stmt::OMPTargetSimdDirectiveClass:
  case Stmt::OMPTargetTeamsGenericLoopDirectiveClass:
  case Stmt::OMPTargetUpdateDirectiveClass:
  case Stmt::OMPTeamsDistributeDirectiveClass:
  case Stmt::OMPTeamsDistributeSimdDirectiveClass:
  case Stmt::OMPTeamsDistributeParallelForSimdDirectiveClass:
  case Stmt::OMPTeamsDistributeParallelForDirectiveClass:
  case Stmt::OMPTeamsGenericLoopDirectiveClass:
  case Stmt::OMPTargetTeamsDirectiveClass:
  case Stmt::OMPTargetTeamsDistributeDirectiveClass:
  case Stmt::OMPTargetTeamsDistributeParallelForDirectiveClass:
  case Stmt::OMPTargetTeamsDistributeParallelForSimdDirectiveClass:
  case Stmt::OMPTargetTeamsDistributeSimdDirectiveClass:
  case Stmt::OMPInteropDirectiveClass:
  case Stmt::OMPDispatchDirectiveClass:
  case Stmt::OMPGenericLoopDirectiveClass:
  case Stmt::OMPReverseDirectiveClass:
  case Stmt::OMPSplitDirectiveClass:
  case Stmt::OMPInterchangeDirectiveClass:
  case Stmt::OMPFlattenDirectiveClass:
  case Stmt::OMPAssumeDirectiveClass:
  case Stmt::OMPMaskedDirectiveClass:
  case Stmt::OMPStripeDirectiveClass:
    return emitOMPDirective(cast<OMPExecutableDirective>(*s));
  case Stmt::CapturedStmtClass:
    llvm_unreachable("CapturedStmt must be handled by the parent directive");
  }

  llvm_unreachable("Unexpected statement class");
}

cir::LogicalResult CIRGenFunction::emitSimpleStmt(const Stmt *s,
                                                  bool useCurrentScope) {
  switch (s->getStmtClass()) {
  default:
    return cir::failure();
  case Stmt::DeclStmtClass:
    return emitDeclStmt(cast<DeclStmt>(*s));
  case Stmt::CompoundStmtClass:
    if (useCurrentScope)
      return emitCompoundStmtWithoutScope(cast<CompoundStmt>(*s));
    return emitCompoundStmt(cast<CompoundStmt>(*s));
  case Stmt::GotoStmtClass:
    return emitGotoStmt(cast<GotoStmt>(*s));
  case Stmt::ContinueStmtClass:
    return emitContinueStmt(cast<ContinueStmt>(*s));

  // NullStmt doesn't need any handling, but we need to say we handled it.
  case Stmt::NullStmtClass:
    break;

  case Stmt::LabelStmtClass:
    return emitLabelStmt(cast<LabelStmt>(*s));
  case Stmt::CaseStmtClass:
  case Stmt::DefaultStmtClass:
    // If we reached here, we must not handling a switch case in the top level.
    return emitSwitchCase(cast<SwitchCase>(*s),
                          /*buildingTopLevelCase=*/false);
    break;

  case Stmt::BreakStmtClass:
    return emitBreakStmt(cast<BreakStmt>(*s));
  case Stmt::ReturnStmtClass:
    return emitReturnStmt(cast<ReturnStmt>(*s));
  case Stmt::AttributedStmtClass:
    return emitAttributedStmt(cast<AttributedStmt>(*s));
  }

  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitLabelStmt(const clang::LabelStmt &s) {

  if (emitLabel(*s.getDecl()).failed())
    return cir::failure();

  if (getContext().getLangOpts().EHAsynch && s.isSideEntry())
    getCIRGenModule().errorNYI(s.getSourceRange(), "IsEHa: not implemented.");

  return emitStmt(s.getSubStmt(), /*useCurrentScope=*/false);
}

// Add a terminating yield on a body region if no other terminators are used.
void CIRGenFunction::terminateStructuredRegionBody(cir::Region r,
                                                   cir::Location loc) {
  if (r.empty())
    return;

  SmallVector<cir::Block, 4> eraseBlocks;
  unsigned numBlocks = r.size();
  for (cir::Block block : r) {
    // Already cleanup after return operations, which might create
    // empty blocks if emitted as last stmt.
    if (numBlocks != 1 && block.empty() && block.hasNoPredecessors() &&
        block.hasNoSuccessors())
      eraseBlocks.push_back(block);

    if (block.empty() || !block.back().hasTrait(cir::OpTrait::IsTerminator)) {
      cir::OpBuilder::InsertionGuard guardCase(builder);
      builder.setInsertionPointToEnd(block);
      builder.createYield(loc);
    }
  }

  for (auto b : eraseBlocks)
    b.erase();
}

cir::LogicalResult CIRGenFunction::emitIfStmt(const IfStmt &s) {
  cir::LogicalResult res = cir::success();
  // The else branch of a consteval if statement is always the only branch
  // that can be runtime evaluated.
  const Stmt *constevalExecuted;
  if (s.isConsteval()) {
    constevalExecuted = s.isNegatedConsteval() ? s.getThen() : s.getElse();
    if (!constevalExecuted) {
      // No runtime code execution required
      return res;
    }
  }

  // C99 6.8.4.1: The first substatement is executed if the expression
  // compares unequal to 0.  The condition must be a scalar type.
  auto ifStmtBuilder = [&]() -> cir::LogicalResult {
    if (s.isConsteval())
      return emitStmt(constevalExecuted, /*useCurrentScope=*/true);

    if (s.getInit())
      if (emitStmt(s.getInit(), /*useCurrentScope=*/true).failed())
        return cir::failure();

    if (s.getConditionVariable())
      emitDecl(*s.getConditionVariable());

    // If the condition constant folds and can be elided, try to avoid
    // emitting the condition and the dead arm of the if/else.
    bool condConstant;
    if (constantFoldsToBool(s.getCond(), condConstant, s.isConstexpr())) {
      // Figure out which block (then or else) is executed.
      const Stmt *executed = s.getThen();
      const Stmt *skipped = s.getElse();
      if (!condConstant) // Condition false?
        std::swap(executed, skipped);

      // If the skipped block has no labels in it, just emit the executed block.
      // This avoids emitting dead code and simplifies the CFG substantially.
      if (s.isConstexpr() || !containsLabel(skipped)) {
        if (executed)
          return emitStmt(executed, /*useCurrentScope=*/true);
        // There is nothing to execute at runtime.
        // TODO(cir): there is still an empty cir.scope generated by the caller.
        return cir::success();
      }
    }

    assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
    assert(!cir::MissingFeatures::incrementProfileCounter());
    return emitIfOnBoolExpr(s.getCond(), s.getThen(), s.getElse());
  };

  // TODO: Add a new scoped symbol table.
  // LexicalScope ConditionScope(*this, S.getCond()->getSourceRange());
  // The if scope contains the full source range for IfStmt.
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         LexicalScope lexScope{*this, scopeLoc,
                                               builder.getInsertionBlock()};
                         res = ifStmtBuilder();
                       });

  return res;
}

cir::LogicalResult CIRGenFunction::emitDeclStmt(const DeclStmt &s) {
  assert(builder.getInsertionBlock() && "expected valid insertion point");

  for (const Decl *i : s.decls())
    emitDecl(*i, /*evaluateConditionDecl=*/true);

  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitReturnStmt(const ReturnStmt &s) {
  cir::Location loc = getLoc(s.getSourceRange());
  const Expr *rv = s.getRetValue();

  RunCleanupsScope cleanupScope(*this);
  bool createNewScope = false;
  if (const auto *ewc = dyn_cast_or_null<ExprWithCleanups>(rv)) {
    rv = ewc->getSubExpr();
    createNewScope = true;
  }

  auto handleReturnVal = [&]() {
    if (getContext().getLangOpts().ElideConstructors && s.getNRVOCandidate() &&
        s.getNRVOCandidate()->isNRVOVariable()) {
      assert(!cir::MissingFeatures::openMP());
      // Apply the named return value optimization for this return statement,
      // which means doing nothing: the appropriate result has already been
      // constructed into the NRVO variable.

      // If there is an NRVO flag for this variable, set it to 1 into indicate
      // that the cleanup code should not destroy the variable.
      if (auto nrvoFlag = nrvoFlags[s.getNRVOCandidate()])
        builder.createFlagStore(loc, true, nrvoFlag);
    } else if (!rv) {
      // No return expression. Do nothing.
    } else if (rv->getType()->isVoidType()) {
      // Make sure not to return anything, but evaluate the expression
      // for side effects.
      if (rv) {
        emitAnyExpr(rv);
      }
    } else if (cast<FunctionDecl>(curGD.getDecl())
                   ->getReturnType()
                   ->isReferenceType()) {
      // If this function returns a reference, take the address of the
      // expression rather than the value.
      RValue result = emitReferenceBindingToExpr(rv);
      builder.CIRBaseBuilderTy::createStore(loc, result.getValue(),
                                            *fnRetAlloca);
    } else {
      cir::Value value = nullptr;
      switch (CIRGenFunction::getEvaluationKind(rv->getType())) {
      case cir::TEK_Scalar:
        value = emitScalarExpr(rv);
        if (value) { // Change this to an assert once emitScalarExpr is complete
          builder.CIRBaseBuilderTy::createStore(loc, value, *fnRetAlloca);
        }
        break;
      case cir::TEK_Complex:
        emitComplexExprIntoLValue(rv,
                                  makeAddrLValue(returnValue, rv->getType()),
                                  /*isInit=*/true);
        break;
      case cir::TEK_Aggregate:
        assert(!cir::MissingFeatures::aggValueSlotGC());
        emitAggExpr(rv, AggValueSlot::forAddr(returnValue, Qualifiers(),
                                              AggValueSlot::IsDestructed,
                                              AggValueSlot::IsNotAliased,
                                              getOverlapForReturnValue()));
        break;
      }
    }
  };

  if (!createNewScope) {
    handleReturnVal();
  } else {
    FullExprCleanupScope fullExprScope(*this, rv);
    handleReturnVal();
  }

  cleanupScope.forceCleanup();

  // Classic codegen emits a branch through any cleanups before continuing to
  // a shared return block. Because the lowering to LLVM IR handles branching
  // through cleanups, we can just emit the return statement directly.
  if (fnRetAlloca) {
    // Load the value from the return slot and return it. Like classic
    // codegen's EmitFunctionEpilog, the cir-forward-return-slot pass later
    // returns the stored value directly and drops the slot.
    cir::AllocaOp retAlloca =
        cir::cast<cir::AllocaOp>(fnRetAlloca->getDefiningOp(builder));
    auto value =
        cir::isa<cir::CUDADeviceSurfaceType>(retAlloca.getAllocaType())
            ? builder.createLoad(loc, Address(builder, *fnRetAlloca,
                                              returnValue.getAlignment()))
            : cir::LoadOp::create(builder, loc, retAlloca.getAllocaType(),
                                  *fnRetAlloca);

    cir::ReturnOp::create(builder, loc, {value});
  } else {
    cir::ReturnOp::create(builder, loc);
  }

  // Insert the new block to continue codegen after the return statement.
  // This will get deleted if we don't populate it. This handles the case of
  // unreachable statements below a return.
  builder.createBlock(builder.getBlock().getParent());
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitGotoStmt(const clang::GotoStmt &s) {
  // FIXME: LLVM codegen inserts emit a stop point here for debug info
  // sake when the insertion point is available, but doesn't do
  // anything special when there isn't. We haven't implemented debug
  // info support just yet, look at this again once we have it.
  assert(!cir::MissingFeatures::generateDebugInfo());

  cir::GotoOp::create(builder, getLoc(s.getSourceRange()),
                      getLabelAttr(s.getLabel()));

  // A goto marks the end of a block, create a new one for codegen after
  // emitGotoStmt can resume building in that block.
  // Insert the new block to continue codegen after goto.
  builder.createBlock(builder.getBlock().getParent());

  return cir::success();
}

cir::LogicalResult
CIRGenFunction::emitIndirectGotoStmt(const IndirectGotoStmt &s) {
  // An indirect goto with an active cleanup may leave its scope.  Determining
  // whether its dynamic destination requires cleanup is not implemented.
  if (ehStack.hasNormalCleanups()) {
    cgm.errorNYI(s.getSourceRange(), "indirect goto with active cleanup");
    return cir::success();
  }

  cir::Value val = emitScalarExpr(s.getTarget());
  // Emit a symbolic indirect goto, which is valid even inside a nested scope.
  cir::IndirectGotoOp::create(builder, getLoc(s.getSourceRange()), val);

  // The indirect goto ends the block; open a fresh one so codegen can resume.
  builder.createBlock(builder.getBlock().getParent());
  return cir::success();
}

cir::LogicalResult
CIRGenFunction::emitContinueStmt(const clang::ContinueStmt &s) {
  builder.createContinue(getLoc(s.getKwLoc()));

  // Insert the new block to continue codegen after the continue statement.
  builder.createBlock(builder.getBlock().getParent());

  return cir::success();
}

cir::LabelAttr
CIRGenFunction::getLabelAttr(const clang::LabelDecl *label) const {
  auto [it, inserted] = labelAttrs.try_emplace(label);
  if (!inserted)
    return it->second;

  cir::Context *ctx = &cgm.getCIRContext();
  auto name = cir::StringAttr::get(ctx, label->getName());
  // No identifier contains a '.', so a suffixed name never collides.
  if (unsigned count = labelNameCounts[name]++)
    name =
        cir::StringAttr::get(ctx, name.getValue() + "." + llvm::Twine(count));
  it->second = cir::LabelAttr::get(ctx, name);
  return it->second;
}

cir::LogicalResult CIRGenFunction::emitLabel(const clang::LabelDecl &d) {
  // Create a new block to tag with a label and add a branch from
  // the current one to it. If the block is empty just call attach it
  // to this label.
  cir::Block currBlock = builder.getBlock();
  cir::Block labelBlock = currBlock;

  if (!currBlock.empty() || currBlock.isEntryBlock()) {
    {
      cir::OpBuilder::InsertionGuard guard(builder);
      labelBlock = builder.createBlock(builder.getBlock().getParent());
    }
    cir::BrOp::create(builder, getLoc(d.getSourceRange()), labelBlock);
  }

  builder.setInsertionPointToEnd(labelBlock);
  cir::LabelOp::create(builder, getLoc(d.getSourceRange()), getLabelAttr(&d));
  // In a coroutine, the label makes the end of the body reachable again even
  // after a co_return, so the implicit `co_return;` must not be left out.
  if (curLexScope)
    curLexScope->clearCoreturnInEnclosingScopes();
  //  FIXME: emit debug info for labels, incrementProfileCounter
  assert(!cir::MissingFeatures::incrementProfileCounter());
  assert(!cir::MissingFeatures::generateDebugInfo());
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitBreakStmt(const clang::BreakStmt &s) {
  builder.createBreak(getLoc(s.getKwLoc()));

  // Insert the new block to continue codegen after the break statement.
  builder.createBlock(builder.getBlock().getParent());

  return cir::success();
}

template <typename T>
cir::LogicalResult
CIRGenFunction::emitCaseDefaultCascade(const T *stmt, cir::Type condType,
                                       cir::ArrayAttr value, CaseOpKind kind,
                                       bool buildingTopLevelCase) {

  assert((isa<CaseStmt, DefaultStmt>(stmt)) &&
         "only case or default stmt go here");

  cir::LogicalResult result = cir::success();

  cir::Location loc = getLoc(stmt->getBeginLoc());

  enum class SubStmtKind { Case, Default, Other };
  SubStmtKind subStmtKind = SubStmtKind::Other;
  const Stmt *sub = stmt->getSubStmt();

  cir::OpBuilder::InsertPoint insertPoint;
  CaseOp::create(builder, loc, value, kind, insertPoint);

  {
    cir::OpBuilder::InsertionGuard guardSwitch(builder);
    builder.restoreInsertionPoint(insertPoint);

    if (isa<DefaultStmt>(sub) && isa<CaseStmt>(stmt)) {
      subStmtKind = SubStmtKind::Default;
      builder.createYield(loc);
    } else if (isa<CaseStmt>(sub) && isa<DefaultStmt, CaseStmt>(stmt)) {
      subStmtKind = SubStmtKind::Case;
      builder.createYield(loc);
    } else {
      result = emitStmt(sub, /*useCurrentScope=*/!isa<CompoundStmt>(sub));
    }

    insertPoint = builder.saveInsertionPoint();
  }

  // If the substmt is default stmt or case stmt, try to handle the special case
  // to make it into the simple form. e.g.
  //
  //  switch () {
  //    case 1:
  //    default:
  //      ...
  //  }
  //
  // we prefer generating
  //
  //  cir.switch() {
  //     cir.case(equal, 1) {
  //        cir.yield
  //     }
  //     cir.case(default) {
  //        ...
  //     }
  //  }
  //
  // than
  //
  //  cir.switch() {
  //     cir.case(equal, 1) {
  //       cir.case(default) {
  //         ...
  //       }
  //     }
  //  }
  //
  // We don't need to revert this if we find the current switch can't be in
  // simple form later since the conversion itself should be harmless.
  if (subStmtKind == SubStmtKind::Case) {
    result = emitCaseStmt(*cast<CaseStmt>(sub), condType, buildingTopLevelCase);
  } else if (subStmtKind == SubStmtKind::Default) {
    result = emitDefaultStmt(*cast<DefaultStmt>(sub), condType,
                             buildingTopLevelCase);
  } else if (buildingTopLevelCase) {
    // If we're building a top level case, try to restore the insert point to
    // the case we're building, then we can attach more random stmts to the
    // case to make generating `cir.switch` operation to be a simple form.
    builder.restoreInsertionPoint(insertPoint);
  }

  return result;
}

cir::LogicalResult CIRGenFunction::emitCaseStmt(const CaseStmt &s,
                                                cir::Type condType,
                                                bool buildingTopLevelCase) {
  cir::CaseOpKind kind;
  cir::ArrayAttr value;
  llvm::APSInt intVal = s.getLHS()->EvaluateKnownConstInt(getContext());

  // Coerce a bool to an i1 for a switch, so we can just treat all its elements
  // as an int later on.
  if (isa<cir::BoolType>(condType))
    condType = builder.getUIntNTy(1);

  // If the case statement has an RHS value, it is representing a GNU
  // case range statement, where LHS is the beginning of the range
  // and RHS is the end of the range.
  if (const Expr *rhs = s.getRHS()) {
    llvm::APSInt endVal = rhs->EvaluateKnownConstInt(getContext());
    value = builder.getArrayAttr({cir::IntAttr::get(condType, intVal),
                                  cir::IntAttr::get(condType, endVal)});
    kind = cir::CaseOpKind::Range;
  } else {
    value = builder.getArrayAttr({cir::IntAttr::get(condType, intVal)});
    kind = cir::CaseOpKind::Equal;
  }

  return emitCaseDefaultCascade(&s, condType, value, kind,
                                buildingTopLevelCase);
}

cir::LogicalResult CIRGenFunction::emitDefaultStmt(const clang::DefaultStmt &s,
                                                   cir::Type condType,
                                                   bool buildingTopLevelCase) {
  return emitCaseDefaultCascade(&s, condType, builder.getArrayAttr({}),
                                cir::CaseOpKind::Default, buildingTopLevelCase);
}

cir::LogicalResult CIRGenFunction::emitSwitchCase(const SwitchCase &s,
                                                  bool buildingTopLevelCase) {
  assert(!condTypeStack.empty() &&
         "build switch case without specifying the type of the condition");

  if (s.getStmtClass() == Stmt::CaseStmtClass)
    return emitCaseStmt(cast<CaseStmt>(s), condTypeStack.back(),
                        buildingTopLevelCase);

  if (s.getStmtClass() == Stmt::DefaultStmtClass)
    return emitDefaultStmt(cast<DefaultStmt>(s), condTypeStack.back(),
                           buildingTopLevelCase);

  llvm_unreachable("expect case or default stmt");
}

cir::LoopHintAttr CIRGenFunction::getLoopHints(ArrayRef<const Attr *> attrs,
                                               bool mustProgress) {
  // Determine the state of the hints, the same way classic codegen does.
  CodeGenUtils::LoopAttributes loopAttrs;
  CodeGenUtils::updateLoopAttributes(loopAttrs, getContext(),
                                     cgm.getCodeGenOpts(), attrs, mustProgress);

  // Memory accesses in a `parallel` loop are tagged as parallel accesses when
  // CIR is lowered.
  assert(!cir::MissingFeatures::loopInfoStack());
  cir::Context *ctx = &getCIRContext();

  auto convertStateToBool =
      [](CodeGenUtils::LoopAttributes::LVEnableState state)
      -> std::optional<bool> {
    switch (state) {
    case CodeGenUtils::LoopAttributes::LVEnableState::Unspecified:
      return std::nullopt;
    case CodeGenUtils::LoopAttributes::LVEnableState::Enable:
      return true;
    case CodeGenUtils::LoopAttributes::LVEnableState::Disable:
      return false;
    case CodeGenUtils::LoopAttributes::LVEnableState::Full:
      llvm_unreachable("'full' only applies to unrolling");
    }
    llvm_unreachable("unknown bool state");
  };

  auto convertUnrollMode = [](CodeGenUtils::LoopAttributes::LVEnableState state)
      -> std::optional<cir::LoopUnrollMode> {
    switch (state) {
    case CodeGenUtils::LoopAttributes::LVEnableState::Unspecified:
      return std::nullopt;
    case CodeGenUtils::LoopAttributes::LVEnableState::Enable:
      return cir::LoopUnrollMode::Enable;
    case CodeGenUtils::LoopAttributes::LVEnableState::Disable:
      return cir::LoopUnrollMode::Disable;
    case CodeGenUtils::LoopAttributes::LVEnableState::Full:
      return cir::LoopUnrollMode::Full;
    }

    llvm_unreachable("unknown unroll state");
  };

  // Only OMP seems to generate this, so leave as an NYI for now. The dialect
  // can comprehend this/it will work correctly, but no tests exist. Once we get
  // good OMP tests for this, we should be able to remove this NYI.
  if (loopAttrs.VectorizeEnable ==
          CodeGenUtils::LoopAttributes::LVEnableState::Disable ||
      loopAttrs.VectorizeEnable ==
          CodeGenUtils::LoopAttributes::LVEnableState::Full)
    cgm.errorNYI(SourceLocation{}, "unsupported vector-enable loop state");

  auto hints = cir::LoopHintAttr::get(
      ctx, loopAttrs.MustProgress,
      convertStateToBool(loopAttrs.VectorizeEnable), loopAttrs.VectorizeWidth,
      convertStateToBool(loopAttrs.VectorizeScalable),
      convertStateToBool(loopAttrs.VectorizePredicateEnable),
      loopAttrs.InterleaveCount, convertUnrollMode(loopAttrs.UnrollEnable),
      loopAttrs.UnrollCount, convertUnrollMode(loopAttrs.UnrollAndJamEnable),
      loopAttrs.UnrollAndJamCount,
      convertStateToBool(loopAttrs.DistributeEnable),
      loopAttrs.PipelineDisabled, loopAttrs.PipelineInitiationInterval,
      loopAttrs.LICMDisabled, loopAttrs.IsParallel, loopAttrs.CodeAlign,
      /*vectorized=*/false, /*unroll_and_jam_inner=*/nullptr);

  if (hints.isEmpty())
    return {};
  return hints;
}

// The hints of a loop that is unrolled and jammed by the loop around it are
// split in the ones for before and for after the jam. Mirrors the split in
// classic codegen's LoopInfo::finish().
static cir::LoopHintAttr getHintsBeforeJam(cir::LoopHintAttr hints) {
  // Unrolling happens before the jam only if it is full, or disabled.
  std::optional<cir::LoopUnrollMode> unroll = hints.getUnroll();
  if (unroll == cir::LoopUnrollMode::Enable)
    unroll = std::nullopt;

  return cir::LoopHintAttr::get(
      hints.getContext(), /*must_progress=*/false, hints.getVectorizeEnable(),
      hints.getVectorizeWidth(), hints.getVectorizeScalable(),
      hints.getVectorizePredicate(), hints.getInterleaveCount(), unroll,
      /*unroll_count=*/0, hints.getUnrollAndJam(), hints.getUnrollAndJamCount(),
      hints.getDistribute(), /*pipeline_disabled=*/false,
      /*pipeline_initiation_interval=*/0, hints.getLicmDisabled(),
      hints.getParallel(), /*code_align=*/0, /*vectorized=*/false,
      /*unroll_and_jam_inner=*/nullptr);
}

static cir::LoopHintAttr getHintsAfterJam(cir::LoopHintAttr hints,
                                          bool vectorizedBeforeJam) {
  // Unrolling happens after the jam unless it is full.
  std::optional<cir::LoopUnrollMode> unroll = hints.getUnroll();
  if (unroll == cir::LoopUnrollMode::Full)
    unroll = std::nullopt;

  cir::Context *ctx = hints.getContext();
  return cir::LoopHintAttr::get(
      ctx, /*must_progress=*/false,
      /*vectorize_enable=*/std::nullopt, /*vectorize_width=*/0,
      /*vectorize_scalable=*/std::nullopt, hints.getVectorizePredicate(),
      /*interleave_count=*/0, unroll, hints.getUnrollCount(),
      /*unroll_and_jam=*/std::nullopt, /*unroll_and_jam_count=*/0,
      /*distribute=*/std::nullopt, hints.getPipelineDisabled(),
      hints.getPipelineInitiationInterval(), /*licm_disabled=*/false,
      hints.getParallel(), /*code_align=*/0,
      // Splitting the hints stops the vectorization that happens before the
      // jam from being known after it, so it has to be recorded.
      /*vectorized=*/
      vectorizedBeforeJam,
      /*unroll_and_jam_inner=*/nullptr);
}

// Whether the loop is vectorized by the hints.
static bool vectorizes(cir::LoopHintAttr hints) {
  return hints.getVectorizeEnable() || hints.getVectorizePredicate() ||
         hints.getInterleaveCount() || hints.getVectorizeWidth() ||
         hints.getVectorizeScalable().value_or(false);
}

// Whether there is something to do to a loop with the hints (which would be
// the hints from getHintsAfterJam).
static bool hasTransformsAfterJam(cir::LoopHintAttr hints) {
  std::optional<cir::LoopUnrollMode> unroll = hints.getUnroll();
  bool unrolls = unroll == cir::LoopUnrollMode::Enable ||
                 (!unroll && hints.getUnrollCount());
  bool pipelines =
      !hints.getPipelineDisabled() && hints.getPipelineInitiationInterval();
  return hints.getVectorizePredicate() || unrolls || pipelines;
}

CIRGenFunction::LoopHintsScope::LoopHintsScope(CIRGenFunction &cgf,
                                               ArrayRef<const Attr *> attrs,
                                               bool mustProgress)
    : cgf(cgf), parent(cgf.currentLoopHintsScope) {
  cgf.currentLoopHintsScope = this;

  hints = cgf.getLoopHints(attrs, mustProgress);
  if (!hints)
    return;

  loopId = cir::DistinctAttr::create(cir::UnitAttr::get(&cgf.getCIRContext()));

  // The parent being unrolled and jammed applies to the hints as they were
  // before they were split.
  unrollAndJams = hints.getUnrollAndJam() || hints.getUnrollAndJamCount();

  // Only the hints of a loop that is unrolled and jammed by its parent are
  // split.
  if (!parent || !parent->unrollAndJams)
    return;

  // Only the first loop that has something to do after the jam is kept.
  if (!parent->unrollAndJamInnerHints) {
    cir::LoopHintAttr afterJam = getHintsAfterJam(hints, vectorizes(hints));
    if (hasTransformsAfterJam(afterJam))
      parent->unrollAndJamInnerHints = afterJam;
  }
  hints = getHintsBeforeJam(hints);
}

void CIRGenFunction::LoopHintsScope::setLoopHints(
    cir::LoopOpInterface loopOp) const {
  if (!hints)
    return;

  loopOp.setLoopIdAttr(loopId);
  if (!unrollAndJamInnerHints) {
    loopOp.setLoopHintsAttr(hints);
    return;
  }

  loopOp.setLoopHintsAttr(cir::LoopHintAttr::get(
      hints.getContext(), hints.getMustProgress(), hints.getVectorizeEnable(),
      hints.getVectorizeWidth(), hints.getVectorizeScalable(),
      hints.getVectorizePredicate(), hints.getInterleaveCount(),
      hints.getUnroll(), hints.getUnrollCount(), hints.getUnrollAndJam(),
      hints.getUnrollAndJamCount(), hints.getDistribute(),
      hints.getPipelineDisabled(), hints.getPipelineInitiationInterval(),
      hints.getLicmDisabled(), hints.getParallel(), hints.getCodeAlign(),
      hints.getVectorized(), unrollAndJamInnerHints));
}

cir::LogicalResult
CIRGenFunction::emitCXXForRangeStmt(const CXXForRangeStmt &s,
                                    ArrayRef<const Attr *> forAttrs) {
  cir::ForOp forOp;

  auto forStmtBuilder = [&]() -> cir::LogicalResult {
    cir::LogicalResult loopRes = cir::success();
    // Evaluate the first pieces before the loop.
    if (s.getInit())
      if (emitStmt(s.getInit(), /*useCurrentScope=*/true).failed())
        return cir::failure();
    if (emitStmt(s.getRangeStmt(), /*useCurrentScope=*/true).failed())
      return cir::failure();
    if (emitStmt(s.getBeginStmt(), /*useCurrentScope=*/true).failed())
      return cir::failure();
    if (emitStmt(s.getEndStmt(), /*useCurrentScope=*/true).failed())
      return cir::failure();

    // FIXME: Classic codegen never sets 'must progress' on these loops, but
    // probably could?
    LoopHintsScope loopHintsScope(*this, forAttrs, /*mustProgress=*/false);

    forOp = builder.createFor(
        getLoc(s.getSourceRange()),
        /*condBuilder=*/
        [&](cir::OpBuilder &b, cir::Location loc) {
          assert(!cir::MissingFeatures::createProfileWeightsForLoop());
          assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
          cir::Value condVal = evaluateExprAsBool(s.getCond());
          builder.createCondition(condVal);
        },
        /*bodyBuilder=*/
        [&](cir::OpBuilder &b, cir::Location loc) {
          // https://en.cppreference.com/w/cpp/language/for
          // In C++ the scope of the init-statement and the scope of
          // statement are one and the same.
          RunCleanupsScope bodyScope(*this);
          bool useCurrentScope = true;
          if (emitStmt(s.getLoopVarStmt(), useCurrentScope).failed())
            loopRes = cir::failure();
          if (emitStmt(s.getBody(), useCurrentScope).failed())
            loopRes = cir::failure();
          emitStopPoint(&s);
        },
        /*stepBuilder=*/
        [&](cir::OpBuilder &b, cir::Location loc) {
          if (s.getInc())
            if (emitStmt(s.getInc(), /*useCurrentScope=*/true).failed())
              loopRes = cir::failure();
          builder.createYield(loc);
        });
    loopHintsScope.setLoopHints(forOp);
    return loopRes;
  };

  cir::LogicalResult res = cir::success();
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         // Create a cleanup scope for the condition
                         // variable cleanups. Logical equivalent from
                         // LLVM codegn for LexicalScope
                         // ConditionScope(*this, S.getSourceRange())...
                         LexicalScope lexScope{*this, loc,
                                               builder.getInsertionBlock()};
                         res = forStmtBuilder();
                       });

  if (res.failed())
    return res;

  terminateStructuredRegionBody(forOp.getBody(), getLoc(s.getEndLoc()));
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitForStmt(const ForStmt &s,
                                               ArrayRef<const Attr *> attrs) {
  cir::ForOp forOp;

  auto forStmtBuilder = [&]() -> cir::LogicalResult {
    cir::LogicalResult loopRes = cir::success();
    // Evaluate the first part before the loop.
    if (s.getInit())
      if (emitStmt(s.getInit(), /*useCurrentScope=*/true).failed())
        return cir::failure();
    bool mustProgress =
        checkIfLoopMustProgress(s.getCond(), CodeGenUtils::hasEmptyLoopBody(s));
    LoopHintsScope loopHintsScope(*this, attrs, mustProgress);

    // A condition variable's lifetime is a single iteration, so capture its
    // destructor and lifetime-end cleanups, and those of the temporaries that
    // its initializer lifetime-extends, and emit them into the loop's
    // per-iteration cleanup region. This scope is constructed after the
    // init-statement so the init-statement's cleanups are not captured.
    const VarDecl *condVar = s.getConditionVariable();
    SmallVector<QualType, 2> condVarExtendedTemporaries;
    if (condVar)
      condVarExtendedTemporaries =
          getLifetimeExtendedTemporariesWithDestructor(*condVar);
    bool needsCondCleanup =
        condVar &&
        (condVar->needsDestruction(getContext()) != QualType::DK_none ||
         shouldEmitLifetimeMarkersForAutoVar() ||
         !condVarExtendedTemporaries.empty());
    CapturedCleanups loopCondScope(*this, needsCondCleanup);

    auto condBuilder = [&](cir::OpBuilder &b, cir::Location loc) {
      assert(!cir::MissingFeatures::createProfileWeightsForLoop());
      assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
      cir::Value condVal;
      if (s.getCond()) {
        // If the for statement declares a condition variable, emit that here.
        if (condVar)
          emitLoopConditionVariable(*condVar, loopCondScope,
                                    condVarExtendedTemporaries);
        // C99 6.8.5p2/p4: The first substatement is executed if the
        // expression compares unequal to 0. The condition must be a
        // scalar type.
        // OpenMP variables may extend the lifetime of its temporaries.
        RunCleanupsScope condScope(*this);
        condVal = evaluateExprAsBool(s.getCond());
        condScope.forceCleanup({&condVal});
      } else {
        condVal = cir::ConstantOp::create(b, loc, builder.getTrueAttr());
      }
      builder.createCondition(condVal);
    };
    auto bodyBuilder = [&](cir::OpBuilder &b, cir::Location loc) {
      // The scope of the for loop body is nested within the scope of the
      // for loop's init-statement and condition.
      RunCleanupsScope bodyScope(*this);
      if (emitStmt(s.getBody(), /*useCurrentScope=*/false).failed())
        loopRes = cir::failure();
      emitStopPoint(&s);
    };
    auto stepBuilder = [&](cir::OpBuilder &b, cir::Location loc) {
      if (s.getInc())
        if (emitStmt(s.getInc(), /*useCurrentScope=*/true).failed())
          loopRes = cir::failure();
      builder.createYield(loc);
    };

    if (needsCondCleanup) {
      forOp = builder.createFor(
          getLoc(s.getSourceRange()), condBuilder, bodyBuilder, stepBuilder,
          /*cleanupBuilder=*/
          [&](cir::OpBuilder &b, cir::Location loc) {
            loopCondScope.emitIntoCleanupRegion(loc);
            builder.createYield(loc);
          },
          getNormalAndEHCleanupKind());
    } else {
      forOp = builder.createFor(getLoc(s.getSourceRange()), condBuilder,
                                bodyBuilder, stepBuilder);
    }

    loopHintsScope.setLoopHints(forOp);
    return loopRes;
  };

  auto res = cir::success();
  auto scopeLoc = getLoc(s.getSourceRange());
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         LexicalScope lexScope{*this, loc,
                                               builder.getInsertionBlock()};
                         res = forStmtBuilder();
                       });

  if (res.failed())
    return res;

  terminateStructuredRegionBody(forOp.getBody(), getLoc(s.getEndLoc()));
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitDoStmt(const DoStmt &s,
                                              ArrayRef<const Attr *> attrs) {
  cir::DoWhileOp doWhileOp;

  auto doStmtBuilder = [&]() -> cir::LogicalResult {
    cir::LogicalResult loopRes = cir::success();
    bool mustProgress =
        checkIfLoopMustProgress(s.getCond(), CodeGenUtils::hasEmptyLoopBody(s));
    LoopHintsScope loopHintsScope(*this, attrs, mustProgress);

    doWhileOp = builder.createDoWhile(
        getLoc(s.getSourceRange()),
        /*condBuilder=*/
        [&](cir::OpBuilder &b, cir::Location loc) {
          assert(!cir::MissingFeatures::createProfileWeightsForLoop());
          assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
          // C99 6.8.5p2/p4: The first substatement is executed if the
          // expression compares unequal to 0. The condition must be a
          // scalar type.
          cir::Value condVal = evaluateExprAsBool(s.getCond());
          builder.createCondition(condVal);
        },
        /*bodyBuilder=*/
        [&](cir::OpBuilder &b, cir::Location loc) {
          // The scope of the do-while loop body is a nested scope.
          RunCleanupsScope bodyScope(*this);
          if (emitStmt(s.getBody(), /*useCurrentScope=*/false).failed())
            loopRes = cir::failure();
          emitStopPoint(&s);
        });
    loopHintsScope.setLoopHints(doWhileOp);
    return loopRes;
  };

  cir::LogicalResult res = cir::success();
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         LexicalScope lexScope{*this, loc,
                                               builder.getInsertionBlock()};
                         res = doStmtBuilder();
                       });

  if (res.failed())
    return res;

  terminateStructuredRegionBody(doWhileOp.getBody(), getLoc(s.getEndLoc()));
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitWhileStmt(const WhileStmt &s,
                                                 ArrayRef<const Attr *> attrs) {
  cir::WhileOp whileOp;

  auto whileStmtBuilder = [&]() -> cir::LogicalResult {
    cir::LogicalResult loopRes = cir::success();
    bool mustProgress =
        checkIfLoopMustProgress(s.getCond(), CodeGenUtils::hasEmptyLoopBody(s));
    LoopHintsScope loopHintsScope(*this, attrs, mustProgress);

    // A condition variable's lifetime is a single iteration, so capture its
    // destructor and lifetime-end cleanups, and those of the temporaries that
    // its initializer lifetime-extends, and emit them into the loop's
    // per-iteration cleanup region.
    const VarDecl *condVar = s.getConditionVariable();
    SmallVector<QualType, 2> condVarExtendedTemporaries;
    if (condVar)
      condVarExtendedTemporaries =
          getLifetimeExtendedTemporariesWithDestructor(*condVar);
    bool needsCondCleanup =
        condVar &&
        (condVar->needsDestruction(getContext()) != QualType::DK_none ||
         shouldEmitLifetimeMarkersForAutoVar() ||
         !condVarExtendedTemporaries.empty());
    CapturedCleanups loopCondScope(*this, needsCondCleanup);

    auto condBuilder = [&](cir::OpBuilder &b, cir::Location loc) {
      assert(!cir::MissingFeatures::createProfileWeightsForLoop());
      assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
      // If the while statement declares a condition variable, emit that here.
      if (condVar)
        emitLoopConditionVariable(*condVar, loopCondScope,
                                  condVarExtendedTemporaries);
      // C99 6.8.5p2/p4: The first substatement is executed if the
      // expression compares unequal to 0. The condition must be a
      // scalar type.
      cir::Value condVal = evaluateExprAsBool(s.getCond());
      builder.createCondition(condVal);
    };
    auto bodyBuilder = [&](cir::OpBuilder &b, cir::Location loc) {
      // The scope of the while loop body is a nested scope.
      RunCleanupsScope bodyScope(*this);
      if (emitStmt(s.getBody(), /*useCurrentScope=*/false).failed())
        loopRes = cir::failure();
      emitStopPoint(&s);
    };

    if (needsCondCleanup) {
      whileOp = builder.createWhile(
          getLoc(s.getSourceRange()), condBuilder, bodyBuilder,
          /*cleanupBuilder=*/
          [&](cir::OpBuilder &b, cir::Location loc) {
            loopCondScope.emitIntoCleanupRegion(loc);
            builder.createYield(loc);
          },
          getNormalAndEHCleanupKind());
    } else {
      whileOp = builder.createWhile(getLoc(s.getSourceRange()), condBuilder,
                                    bodyBuilder);
    }
    loopHintsScope.setLoopHints(whileOp);
    return loopRes;
  };

  cir::LogicalResult res = cir::success();
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         LexicalScope lexScope{*this, loc,
                                               builder.getInsertionBlock()};
                         res = whileStmtBuilder();
                       });

  if (res.failed())
    return res;

  terminateStructuredRegionBody(whileOp.getBody(), getLoc(s.getEndLoc()));
  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitSwitchBody(const Stmt *s) {
  // It is rare but legal if the switch body is not a compound stmt. e.g.,
  //
  //  switch(a)
  //    while(...) {
  //      case1
  //      ...
  //      case2
  //      ...
  //    }
  if (!isa<CompoundStmt>(s))
    return emitStmt(s, /*useCurrentScope=*/true);

  auto *compoundStmt = cast<CompoundStmt>(s);

  ArrayRef<Stmt *> body{compoundStmt->body_begin(), compoundStmt->body_end()};

  cir::Block switchBlock = builder.getBlock();

  // Any statements appearing before the first case statement are 'unassociated'
  // with anything. So we have to create them FIRST in their own block. After
  // that, the 'case' regions will take care of future ones.
  if (!body.empty() && !isa<SwitchCase>(body.front())) {
    builder.setInsertionPointToEnd(switchBlock);
    {
      // This is needed to handle cleanups in a compound statement before the
      // first case statement.
      RunCleanupsScope preCaseScope(*this);
      while (!body.empty() && !isa<SwitchCase>(body.front())) {

        auto *c = body.front();
        if (cir::failed(emitStmt(c, /*useCurrentScope=*/!isa<CompoundStmt>(c))))
          return cir::failure();

        body = body.drop_front();
      }
    }

    // Now that we've emitted ALL of the statements, we can create a new block
    // for the actual case statements/etc to appear.
    cir::Block lastBlock = builder.getBlock();
    switchBlock = builder.createBlock(switchBlock.getParent());
    builder.setInsertionPointToEnd(lastBlock);
    cir::BrOp::create(builder, getLoc(s->getSourceRange()), switchBlock);
  }

  for (auto *c : body) {
    if (auto *switchCase = dyn_cast<SwitchCase>(c)) {
      builder.setInsertionPointToEnd(switchBlock);
      // Reset insert point automatically, so that we can attach following
      // random stmt to the region of previous built case op to try to make
      // the being generated `cir.switch` to be in simple form.
      if (cir::failed(
              emitSwitchCase(*switchCase, /*buildingTopLevelCase=*/true)))
        return cir::failure();

      continue;
    }

    // Otherwise, just build the statements in the nearest case region.
    if (cir::failed(emitStmt(c, /*useCurrentScope=*/!isa<CompoundStmt>(c))))
      return cir::failure();
  }

  return cir::success();
}

cir::LogicalResult CIRGenFunction::emitSwitchStmt(const clang::SwitchStmt &s) {
  // TODO: LLVM codegen does some early optimization to fold the condition and
  // only emit live cases. CIR leaves that to its passes.
  // if (ConstantFoldsToSimpleInteger(S.getCond(), ConstantCondValue))...
  assert(!cir::MissingFeatures::constantFoldSwitchStatement());

  SwitchOp swop;
  auto switchStmtBuilder = [&]() -> cir::LogicalResult {
    if (s.getInit())
      if (emitStmt(s.getInit(), /*useCurrentScope=*/true).failed())
        return cir::failure();

    if (s.getConditionVariable())
      emitDecl(*s.getConditionVariable(), /*evaluateConditionDecl=*/true);

    cir::Value condV = emitScalarExpr(s.getCond());

    // Coerce bool values to an i1. There is no real sensible reason we need to
    // represent a 'switch' of scoped-enum-with-bool-backing-type specially
    // here.  It is a rarely used thing, and would result in a lot of work to
    // properly handle this everywhere.
    if (isa<cir::BoolType>(condV.getType(builder)))
      condV = builder.createBoolToInt(condV, builder.getUIntNTy(1));

    // TODO: PGO and likelihood (e.g. PGO.haveRegionCounts())
    assert(!cir::MissingFeatures::pgoUse());
    assert(!cir::MissingFeatures::emitCondLikelihoodViaExpectIntrinsic());
    // TODO: if the switch has a condition wrapped by __builtin_unpredictable?
    assert(!cir::MissingFeatures::insertBuiltinUnpredictable());

    cir::LogicalResult res = cir::success();
    swop = SwitchOp::create(builder, getLoc(s.getBeginLoc()), condV,
                            /*switchBuilder=*/
                            [&](cir::OpBuilder &b, cir::Location loc) {
                              curLexScope->setAsSwitch();

                              condTypeStack.push_back(condV.getType(builder));

                              res = emitSwitchBody(s.getBody());

                              condTypeStack.pop_back();
                            });

    return res;
  };

  // The switch scope contains the full source range for SwitchStmt.
  cir::Location scopeLoc = getLoc(s.getSourceRange());
  cir::LogicalResult res = cir::success();
  cir::ScopeOp::create(builder, scopeLoc, /*scopeBuilder=*/
                       [&](cir::OpBuilder &b, cir::Location loc) {
                         LexicalScope lexScope{*this, loc,
                                               builder.getInsertionBlock()};
                         res = switchStmtBuilder();
                       });

  llvm::SmallVector<CaseOp> cases;
  swop.collectCases(cases);
  for (auto caseOp : cases)
    terminateStructuredRegionBody(caseOp.getCaseRegion(), caseOp.getLoc());
  terminateStructuredRegionBody(swop.getBody(), swop.getLoc());

  swop.setAllEnumCasesCovered(s.isAllEnumCasesCovered());

  return res;
}

void CIRGenFunction::emitReturnOfRValue(cir::Location loc, RValue rv,
                                        QualType ty) {
  if (rv.isScalar()) {
    builder.createStore(loc, rv.getValue(), returnValue);
  } else if (rv.isAggregate()) {
    Address rvAddr = rv.getAggregateAddress();
    // If the aggregate is already in the return slot (e.g. a callee was
    // invoked through a ReturnValueSlot bound to returnValue), the copy is
    // a no-op.  Calling emitAggregateCopy here would also incorrectly
    // require the type to have a trivial copy/move.
    if (rvAddr.getPointer() != returnValue.getPointer()) {
      LValue dest = makeAddrLValue(returnValue, ty);
      LValue src = makeAddrLValue(rvAddr, ty);
      emitAggregateCopy(dest, src, ty, getOverlapForReturnValue());
    }
  } else {
    assert(rv.isComplex() && "Unknown rvalue kind?");
    builder.createStore(loc, rv.getComplexValue(), returnValue);
  }

  // Classic codegen emits a branch through any cleanups before continuing to
  // a shared return block. Because the lowering to LLVM IR handles branching
  // through cleanups, we can just emit the return statement directly.
  // Load the value from the return slot and return it. Like classic
  // codegen's EmitFunctionEpilog, the lowering to LLVM IR returns the stored
  // value directly and drops the slot.
  cir::AllocaOp retAlloca =
      cir::cast<cir::AllocaOp>(fnRetAlloca->getDefiningOp(builder));
  auto value =
      cir::isa<cir::CUDADeviceSurfaceType>(retAlloca.getAllocaType())
          ? builder.createLoad(
                loc, Address(builder, *fnRetAlloca, returnValue.getAlignment()))
          : cir::LoadOp::create(builder, loc, retAlloca.getAllocaType(),
                                *fnRetAlloca);

  cir::ReturnOp::create(builder, loc, {value});
}
