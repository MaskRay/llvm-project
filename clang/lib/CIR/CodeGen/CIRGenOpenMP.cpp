//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// OpenMP executable directives. The body of a construct is emitted in a region
// of a cir.omp operation, in the function that contains the directive. A
// variable that the construct makes private is a new variable in the region
// that replaces the original one in localDeclMap.
//
//===----------------------------------------------------------------------===//

#include "CIRGenModule.h"
#include "CIRGenOpenMPTarget.h"

#include "clang/AST/DeclOpenMP.h"
#include "clang/AST/ExprOpenMP.h"
#include "clang/AST/StmtOpenMP.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "llvm/Frontend/OpenMP/OMP.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::CIRGen;
using llvm::omp::Directive;
using llvm::omp::RTLDependenceKindTy;

static const VarDecl *getVar(const Expr *e) {
  return cast<VarDecl>(cast<DeclRefExpr>(e->IgnoreParenImpCasts())->getDecl());
}

// Runs `body` for the numbers from 0 up to `size`, not included.
static void emitCountingLoop(CIRGenFunction &cgf, cir::Value size,
                             cir::Location loc,
                             llvm::function_ref<void(cir::Value)> body) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  Address index = cgf.createTempAlloca(size.getType(builder),
                                       cgf.getPointerAlign(), loc, "index");
  builder.createStore(loc, builder.getConstInt(loc, size.getType(builder), 0),
                      index);
  builder.createFor(
      loc,
      [&](cir::OpBuilder &, cir::Location) {
        builder.createCondition(builder.createCompare(
            loc, cir::CmpOpKind::lt, builder.createLoad(loc, index), size));
      },
      [&](cir::OpBuilder &, cir::Location) {
        {
          CIRGenFunction::RunCleanupsScope scope(cgf);
          body(builder.createLoad(loc, index));
        }
        builder.createYield(loc);
      },
      [&](cir::OpBuilder &, cir::Location) {
        builder.createStore(
            loc, builder.createInc(loc, builder.createLoad(loc, index)), index);
        builder.createYield(loc);
      });
}

// Whether `s` or a statement in it satisfies `pred`.
static bool contains(const Stmt *s,
                     llvm::function_ref<bool(const Stmt *)> pred) {
  if (!s || pred(s))
    return s;
  if (const auto *captured = dyn_cast<CapturedStmt>(s))
    return contains(captured->getCapturedStmt(), pred);
  return llvm::any_of(s->children(),
                      [&](const Stmt *child) { return contains(child, pred); });
}

// The region of a `cancel` or a `cancellation point`, if `s` is one.
static Directive getCancelRegion(const Stmt *s) {
  if (const auto *cancel = dyn_cast<OMPCancelDirective>(s))
    return cancel->getCancelRegion();
  if (const auto *point = dyn_cast<OMPCancellationPointDirective>(s))
    return point->getCancelRegion();
  return llvm::omp::OMPD_unknown;
}

struct CIRGenFunction::OMPCancelRegion {
  Directive kind;
  OMPCancelRegion *parent;
  // Whether the region has a `cancel` or a `cancellation point`.
  bool canCancel;
  // Set when the remaining iterations of a loop are to be skipped.
  Address flag;
  cir::LabelAttr end = nullptr;
};

namespace {
// Changes the addresses of variables until the end of the scope.
class DeclMapScope {
  CIRGenFunction &cgf;
  SmallVector<std::pair<const VarDecl *, Address>> saved;

public:
  explicit DeclMapScope(CIRGenFunction &cgf) : cgf(cgf) {}
  DeclMapScope(const DeclMapScope &) = delete;
  ~DeclMapScope() {
    for (auto &[vd, addr] : llvm::reverse(saved)) {
      cgf.localDeclMap.erase(vd);
      if (addr.isValid())
        cgf.localDeclMap.insert({vd, addr});
    }
  }

  void forget(const VarDecl *vd) {
    auto it = cgf.localDeclMap.find(vd);
    bool found = it != cgf.localDeclMap.end();
    saved.push_back({vd, found ? it->second : Address::invalid()});
    if (found)
      cgf.localDeclMap.erase(it);
  }

  void set(const VarDecl *vd, Address addr) {
    vd = vd->getCanonicalDecl();
    forget(vd);
    if (vd->getType()->isReferenceType()) {
      cir::Location loc = cgf.getLoc(vd->getLocation());
      Address ref = cgf.createMemTemp(vd->getType(), loc, "ref.tmp");
      cgf.getBuilder().createStore(loc, addr.getPointer(), ref);
      addr = ref;
    }
    cgf.localDeclMap.insert({vd, addr});
  }

  // Emits `vd`, a variable that Sema made for the construct.
  Address emit(const VarDecl *vd) {
    forget(vd);
    cgf.emitVarDecl(*vd);
    return cgf.getAddrOfLocalVar(vd);
  }

  // As above, without the initializer.
  Address emitUninitialized(const VarDecl *vd) {
    forget(vd);
    CIRGenFunction::AutoVarEmission emission = cgf.emitAutoVarAlloca(*vd);
    cgf.emitAutoVarCleanups(emission);
    return emission.getAllocatedAddress();
  }
};

struct Reduction {
  // Sema's private variable, whose initializer is that of a copy.
  const VarDecl *copyVar;
  const VarDecl *lhs, *rhs;
  const Expr *op;
  QualType type;
  Address original;
  Address copy = Address::invalid();
  // The variable that the list item is a part of. Its address if it is not the
  // whole.
  const VarDecl *var = nullptr;
  Address base = Address::invalid();
  // Whether tasks take part in it.
  bool isTask = false;
  // For `inscan`, assigns one variable to another.
  const Expr *assign = nullptr;
};

// The private variables of a construct.
struct PrivateVars {
  DeclMapScope map;
  SmallVector<Reduction> reductions;
  struct Lastprivate {
    const OMPLastprivateClause *clause;
    unsigned index;
    Address original;
  };
  SmallVector<Lastprivate> lastprivates;
  // The original variables of the loop counters and of `linear`.
  llvm::DenseMap<const VarDecl *, Address> originals;
  // Whether a thread may update an original variable that another one has not
  // read yet.
  bool needsBarrier = false;

  explicit PrivateVars(CIRGenFunction &cgf) : map(cgf) {}
};

class OpenMPEmitter {
  CIRGenFunction &cgf;
  CIRGenModule &cgm;
  CIRGenBuilderTy &builder;
  const OMPExecutableDirective &dir;
  cir::Location loc;
  ArrayRef<Directive> allLeaves;
  cir::LogicalResult result = cir::success();
  SmallVector<Reduction> scanReductions;

public:
  OpenMPEmitter(CIRGenFunction &cgf, const OMPExecutableDirective &dir)
      : cgf(cgf), cgm(cgf.cgm), builder(cgf.getBuilder()), dir(dir),
        loc(cgf.getLoc(dir.getSourceRange())),
        allLeaves(llvm::omp::getLeafConstructsOrSelf(dir.getDirectiveKind())) {}

  cir::LogicalResult emit();
  void emitKernelBody(ArrayRef<Address> args);

private:
  using Emitter = llvm::function_ref<void()>;

  void nyi(SourceLocation where, const Twine &what) {
    cgm.errorNYI(where, ("OpenMP " + what).str());
    result = cir::failure();
  }
  void emitStmt(const Stmt *s, bool useCurrentScope = true) {
    if (cir::failed(cgf.emitStmt(s, useCurrentScope)))
      result = cir::failure();
  }

  void emitDirective();
  bool checkClauses();
  void emitPreInits(const Stmt *preInits);
  void emitClausePreInits(bool inKernel = false);
  void emitScope(Emitter body);
  // Emits `body` under `cond`, which is null if there is no condition.
  void emitIf(cir::Value cond, Emitter body);
  void emitFor(cir::Value size, llvm::function_ref<void(cir::Value)> body) {
    emitCountingLoop(cgf, size, loc, body);
  }
  void emitRegion(cir::Region region, bool outlined, Emitter body);
  cir::Value addArgument(cir::Region region, cir::Type type) {
    cir::OpBuilder::InsertionGuard guard(builder);
    return builder.createBlock(region, {}, {type}, {loc}).getArgument(0);
  }

  // Clauses.
  cir::Value emitInt(const Expr *e, cir::Type type);
  cir::Value emitInt32(const Expr *e) { return emitInt(e, cgf.sInt32Ty); }
  const OMPIfClause *getIfClause(Directive leaf);
  cir::Value emitIfClause(Directive leaf);
  // The variable of a list item, or null after an error.
  const VarDecl *getListVar(const Expr *e);

  // Runtime calls.
  cir::Value callRuntime(StringRef name, cir::Type result,
                         ArrayRef<cir::Value> args);
  cir::Value emitThreadId() {
    return callRuntime("__kmpc_global_thread_num", cgf.sInt32Ty, {getNull()});
  }
  cir::Value getNull() {
    return builder.getNullPtr(builder.getVoidPtrTy(), loc);
  }
  uint64_t getPointerSize() {
    const ASTContext &ctx = cgm.getASTContext();
    return ctx.getTypeSizeInChars(ctx.VoidPtrTy).getQuantity();
  }
  cir::Value getSize(uint64_t n) {
    return builder.getConstInt(loc, cgf.sizeTy, n);
  }
  Address getByte(Address base, cir::Value offset) {
    base = base.withElementType(builder, cgf.uInt8Ty);
    return Address(builder.createPtrStride(loc, base.getPointer(), offset),
                   cgf.uInt8Ty, cgf.getPointerAlign());
  }
  // Whether the reductions are of a worksharing construct, for the runtime.
  cir::Value sharesWork() {
    return builder.getSInt32(allLeaves.back() != llvm::omp::OMPD_parallel, loc);
  }
  void storeAt(Address base, uint64_t offset, cir::Value value) {
    Address addr = getByte(base, getSize(offset));
    builder.createStore(loc, value,
                        addr.withElementType(builder, value.getType(builder)));
  }

  // Dependences.
  struct Dependences {
    cir::Value array, count;
    bool onHeap = false;
  };
  void emitIterators(const Expr *iterators, Emitter body);
  Dependences emitDependences(bool isObject = false);
  void freeDependences(const Dependences &dependences);
  void emitDepobj();
  void emitInterop();
  void emitDoacross();
  void emitDoacrossInit();

  // Data sharing.
  static bool hasData(Directive leaf);
  void emitFirstprivate(PrivateVars &vars);
  template <typename Clause> SmallVector<Reduction> getReductions();
  void setReductionCopy(DeclMapScope &map, const Reduction &r, Address copy);
  cir::Value emitTaskReductions(ArrayRef<Reduction> reductions);
  template <typename Clause> void emitInReductions(DeclMapScope &map);
  void emitReductionInit(PrivateVars &vars);
  void emitPrivateVars(PrivateVars &vars);
  void emitReductions(PrivateVars &vars);
  void emitLastprivates(PrivateVars &vars, const OMPLoopDirective *loop);
  void emitWithPrivateVars(ArrayRef<Directive> leaves, Emitter body);
  cir::Value emitPointerList(ArrayRef<Address> addrs);

  // Constructs.
  void emitLeaves(ArrayRef<Directive> leaves);
  void emitBody() { emitStmt(dir.getRawStmt()); }
  void emitParallel(Emitter body);
  void emitTeams(Emitter body);
  void emitSingle();
  void emitSections();
  struct TaskOptions {
    cir::Value ifCond, final, priority;
    bool untied, mergeable;
    const Expr *event = nullptr;
    Dependences dependences;
  };
  TaskOptions emitTaskOptions();
  void emitTaskRegion(const TaskOptions &options, Emitter body);
  void emitTask();
  void emitTaskgroup(Emitter body);
  void emitAtomic();
  void emitTaskloop(bool simd);
  bool hasCancel(Directive kind) {
    return contains(dir.getAssociatedStmt(),
                    [&](const Stmt *s) { return getCancelRegion(s) == kind; });
  }
  void emitCancellable(Directive kind, Address flag, Emitter body);
  Address createCancelFlag(Directive kind);
  void leave(CIRGenFunction::OMPCancelRegion &region);
  void emitCancel(Directive kind, bool point);
  void emitBarrier(cir::OmpBarrierKind kind);
  void emitImplicitBarrier(cir::OmpBarrierKind kind);
  void emitUnroll();
  void emitTarget();
  void emitTargetData();
  void emitInTask(bool isDeferred, Emitter body);
  cir::Value emitDevice();
  void emitSplit(const OMPLoopTransformationDirective &split);

  // Loops.
  struct Loop {
    cir::OmpLoopKind kind;
    cir::Value numIterations;
    bool simd = false;
    // The body runs the iteration `offset` + n of the directive.
    cir::Value offset = nullptr;
    // Whether the last iteration is one of the directive.
    cir::Value isLast = nullptr;
  };
  const OMPLoopDirective &getLoop() { return cast<OMPLoopDirective>(dir); }
  void emitLoopConstruct(ArrayRef<Directive> leaves);
  cir::Value emitNumIterations();
  void emitPrivateCounters(DeclMapScope &map,
                           llvm::DenseMap<const VarDecl *, Address> *originals);
  void emitLinearInit(PrivateVars &vars);
  void emitLoop(const Loop &loop);
  void
  emitLoopWithPrivateVars(const Loop &loop,
                          llvm::function_ref<void(Address isLast)> emitLoopOp);
  void emitIteration(cir::Value iv);
  void emitScanIteration(cir::Value iv, bool ordered);
  void emitLoopNest(const Stmt *s, const Stmt *nextLoop, unsigned level);
  void emitDistributeParallelFor(bool simd);
};
} // namespace

//===----------------------------------------------------------------------===//
// Regions
//===----------------------------------------------------------------------===//

void OpenMPEmitter::emitScope(Emitter body) {
  cir::ScopeOp::create(builder, loc, [&](cir::OpBuilder &, cir::Location) {
    CIRGenFunction::LexicalScope scope(cgf, loc, builder.getInsertionBlock());
    body();
  });
}

void OpenMPEmitter::emitIf(cir::Value cond, Emitter body) {
  if (!cond)
    return body();
  cir::IfOp::create(builder, loc, cond, /*withElseRegion=*/false,
                    [&](cir::OpBuilder &, cir::Location) {
                      CIRGenFunction::LexicalScope scope(
                          cgf, loc, builder.getInsertionBlock());
                      body();
                    });
}

// Emits the body of a construct. If it is `outlined`, it becomes a function and
// has its own temporaries. An exception that leaves the body terminates the
// program.
void OpenMPEmitter::emitRegion(cir::Region region, bool outlined,
                               Emitter body) {
  cir::OpBuilder::InsertionGuard guard(builder);
  cir::Block entry =
      region.empty() ? builder.createBlock(region) : region.front();
  builder.setInsertionPointToStart(entry);
  llvm::SaveAndRestore entryBlock(cgf.outlinedEntryBlock,
                                  outlined ? entry : cgf.outlinedEntryBlock);
  CIRGenFunction::LexicalScope scope(cgf, loc, entry);
  // A region that becomes a function cannot use the handler around it.
  if (outlined || !cgf.ehStack.inTerminateScope())
    cgf.emitWithTerminateHandler(loc, body);
  else
    body();
}

void OpenMPEmitter::emitPreInits(const Stmt *preInits) {
  if (!preInits)
    return;
  if (const auto *compound = dyn_cast<CompoundStmt>(preInits)) {
    for (const Stmt *s : compound->body())
      emitPreInits(s);
    return;
  }
  const auto *decls = dyn_cast<DeclStmt>(preInits);
  if (!decls)
    return emitStmt(preInits);
  for (const Decl *d : decls->decls()) {
    const auto *vd = cast<VarDecl>(d);
    // A kernel may have captured it.
    if (cgf.localDeclMap.count(vd))
      continue;
    CIRGenFunction::AutoVarEmission var = cgf.emitAutoVarAlloca(*vd);
    if (!vd->hasAttr<OMPCaptureNoInitAttr>()) {
      // Temporaries bound to a reference live as long as it.
      CIRGenFunction::RunCleanupsScope scope(cgf);
      cgf.emitAutoVarInit(var);
    }
    cgf.emitAutoVarCleanups(var);
  }
}

// Emits the variables that Sema made for the clauses. A kernel captures those
// of the target construct.
void OpenMPEmitter::emitClausePreInits(bool inKernel) {
  for (const OMPClause *c : dir.clauses())
    if (const auto *preInit = OMPClauseWithPreInit::get(c);
        preInit &&
        !(inKernel &&
          llvm::is_contained({llvm::omp::OMPD_target, llvm::omp::OMPD_task},
                             preInit->getCaptureRegion())))
      emitPreInits(preInit->getPreInitStmt());
}

//===----------------------------------------------------------------------===//
// Clauses
//===----------------------------------------------------------------------===//

bool OpenMPEmitter::checkClauses() {
  for (const OMPClause *c : dir.clauses()) {
    switch (c->getClauseKind()) {
    case llvm::omp::OMPC_bind:
    case llvm::omp::OMPC_collapse:
    case llvm::omp::OMPC_copyin:
    case llvm::omp::OMPC_defaultmap:
    case llvm::omp::OMPC_from:
    case llvm::omp::OMPC_has_device_addr:
    case llvm::omp::OMPC_is_device_ptr:
    case llvm::omp::OMPC_map:
    case llvm::omp::OMPC_to:
    case llvm::omp::OMPC_use_device_addr:
    case llvm::omp::OMPC_use_device_ptr:
    case llvm::omp::OMPC_copyprivate:
    case llvm::omp::OMPC_default:
    case llvm::omp::OMPC_detach:
    case llvm::omp::OMPC_dist_schedule:
    case llvm::omp::OMPC_final:
    case llvm::omp::OMPC_firstprivate:
    case llvm::omp::OMPC_hint:
    case llvm::omp::OMPC_if:
    case llvm::omp::OMPC_filter:
    case llvm::omp::OMPC_linear:
    case llvm::omp::OMPC_mergeable:
    case llvm::omp::OMPC_nogroup:
    case llvm::omp::OMPC_nowait:
      continue;
    case llvm::omp::OMPC_device:
      if (cast<OMPDeviceClause>(c)->getModifier() != OMPC_DEVICE_ancestor)
        continue;
      break;
    case llvm::omp::OMPC_num_tasks:
      if (cast<OMPNumTasksClause>(c)->getModifier() == OMPC_NUMTASKS_unknown)
        continue;
      break;
    case llvm::omp::OMPC_priority:
    case llvm::omp::OMPC_private:
    case llvm::omp::OMPC_proc_bind:
    case llvm::omp::OMPC_safelen:
    case llvm::omp::OMPC_schedule:
    case llvm::omp::OMPC_shared:
    case llvm::omp::OMPC_simd:
    case llvm::omp::OMPC_simdlen:
    case llvm::omp::OMPC_threads:
    case llvm::omp::OMPC_task_reduction:
    case llvm::omp::OMPC_ordered:
    case llvm::omp::OMPC_depend:
    case llvm::omp::OMPC_untied:
    // These only help to optimize.
    case llvm::omp::OMPC_affinity:
    case llvm::omp::OMPC_aligned:
    case llvm::omp::OMPC_nontemporal:
    case llvm::omp::OMPC_order:
      continue;
    case llvm::omp::OMPC_grainsize:
      if (cast<OMPGrainsizeClause>(c)->getModifier() == OMPC_GRAINSIZE_unknown)
        continue;
      break;
    case llvm::omp::OMPC_lastprivate:
      if (cast<OMPLastprivateClause>(c)->getKind() !=
          OMPC_LASTPRIVATE_conditional)
        continue;
      break;
    case llvm::omp::OMPC_num_teams:
      if (cast<OMPNumTeamsClause>(c)->getModifier() != OMPC_NUMTEAMS_dims &&
          cast<OMPNumTeamsClause>(c)->varlist_size() == 1)
        continue;
      break;
    case llvm::omp::OMPC_in_reduction:
      if (allLeaves.front() != llvm::omp::OMPD_target)
        continue;
      break;
    case llvm::omp::OMPC_num_threads: {
      const auto *numThreads = cast<OMPNumThreadsClause>(c);
      if (numThreads->getPrescriptivenessModifier() ==
              OMPC_NUMTHREADS_unknown &&
          numThreads->varlist_size() == 1)
        continue;
      break;
    }
    case llvm::omp::OMPC_reduction: {
      const auto *reduction = cast<OMPReductionClause>(c);
      OpenMPReductionClauseModifier modifier = reduction->getModifier();
      if ((modifier != OMPC_REDUCTION_inscan || isa<OMPLoopDirective>(dir)) &&
          !llvm::is_contained(reduction->private_var_reduction_flags(), true) &&
          !reduction->getPostUpdateExpr())
        continue;
      break;
    }
    case llvm::omp::OMPC_thread_limit:
      if (cast<OMPThreadLimitClause>(c)->varlist_size() == 1)
        continue;
      break;
    default:
      break;
    }
    nyi(c->getBeginLoc(),
        "clause " + llvm::omp::getOpenMPClauseName(c->getClauseKind()));
  }
  return cir::succeeded(result);
}

cir::Value OpenMPEmitter::emitInt(const Expr *e, cir::Type type) {
  CIRGenFunction::RunCleanupsScope scope(cgf);
  cir::Value value = builder.createIntCast(cgf.emitScalarExpr(e), type);
  scope.forceCleanup({&value});
  return value;
}

const VarDecl *OpenMPEmitter::getListVar(const Expr *e) {
  if (isa<VarDecl>(cast<DeclRefExpr>(e)->getDecl()))
    return getVar(e)->getCanonicalDecl();
  nyi(e->getExprLoc(), "structured binding in a clause");
  return nullptr;
}

const OMPIfClause *OpenMPEmitter::getIfClause(Directive leaf) {
  if (leaf == llvm::omp::OMPD_teams && cgf.getLangOpts().OpenMP < 52)
    return nullptr;
  for (const auto *c : dir.getClausesOfKind<OMPIfClause>())
    if (c->getNameModifier() == llvm::omp::OMPD_unknown ||
        c->getNameModifier() == leaf)
      return c;
  return nullptr;
}

cir::Value OpenMPEmitter::emitIfClause(Directive leaf) {
  const OMPIfClause *c = getIfClause(leaf);
  return c ? cgf.evaluateExprAsBool(c->getCondition()) : nullptr;
}

// `result` is null for void.
cir::Value OpenMPEmitter::callRuntime(StringRef name, cir::Type result,
                                      ArrayRef<cir::Value> args) {
  SmallVector<cir::Value> operands;
  SmallVector<cir::Type> types;
  for (cir::Value arg : args) {
    if (cir::isa<cir::PointerType>(arg.getType(builder)))
      arg = builder.createPtrBitcast(arg, builder.getVoidTy());
    operands.push_back(arg);
    types.push_back(arg.getType(builder));
  }
  cir::FuncOp fn = cgm.createRuntimeFunction(
      result ? builder.getFuncType(types, result) : builder.getVoidFnTy(types),
      name);
  return cgf.emitRuntimeCall(loc, fn, operands);
}

static uint8_t getDependenceFlags(OpenMPDependClauseKind kind) {
  switch (kind) {
  case OMPC_DEPEND_in:
    return llvm::to_underlying(RTLDependenceKindTy::DepIn);
  case OMPC_DEPEND_out:
  case OMPC_DEPEND_inout:
    return llvm::to_underlying(RTLDependenceKindTy::DepInOut);
  case OMPC_DEPEND_mutexinoutset:
    return llvm::to_underlying(RTLDependenceKindTy::DepMutexInOutSet);
  case OMPC_DEPEND_inoutset:
    return llvm::to_underlying(RTLDependenceKindTy::DepInOutSet);
  case OMPC_DEPEND_outallmemory:
  case OMPC_DEPEND_inoutallmemory:
    return llvm::to_underlying(RTLDependenceKindTy::DepOmpAllMem);
  default:
    llvm_unreachable("unexpected dependence type");
  }
}

// Runs `body` for each combination of the values of the iterators, if any.
void OpenMPEmitter::emitIterators(const Expr *iterators, Emitter body) {
  if (!iterators)
    return body();
  const auto *e = cast<OMPIteratorExpr>(iterators->IgnoreParenImpCasts());
  DeclMapScope map(cgf);
  SmallVector<cir::Value> sizes;
  for (unsigned i = 0, n = e->numOfIterators(); i != n; ++i)
    sizes.push_back(cgf.emitScalarExpr(e->getHelper(i).Upper));
  auto emitLevel = [&](auto &emitLevel, unsigned i) -> void {
    if (i == sizes.size())
      return body();
    const OMPIteratorHelperData &helper = e->getHelper(i);
    Address counter = map.emitUninitialized(helper.CounterVD);
    map.emitUninitialized(cast<VarDecl>(e->getIteratorDecl(i)));
    emitFor(sizes[i], [&](cir::Value value) {
      builder.createStore(
          loc, builder.createIntCast(value, counter.getElementType()), counter);
      cgf.emitIgnoredExpr(helper.Update);
      emitLevel(emitLevel, i + 1);
    });
  };
  emitLevel(emitLevel, 0);
}

// Creates the array of
//   struct kmp_depend_info { intptr_t base_addr; size_t len; uint8_t flags; };
// For `depobj`, an element with the size in `base_addr` precedes it.
OpenMPEmitter::Dependences OpenMPEmitter::emitDependences(bool isObject) {
  const uint64_t ptrSize = getPointerSize();
  const uint64_t entrySize = 3 * ptrSize;
  bool isStatic = true;
  unsigned size = 0;
  for (const auto *c : dir.getClausesOfKind<OMPDependClause>()) {
    isStatic &=
        !c->getModifier() && c->getDependencyKind() != OMPC_DEPEND_depobj;
    size += c->varlist_empty() ? 1 : c->varlist_size();
  }
  if (!size)
    return {};

  // Calls `f` with each list item, or null for omp_all_memory.
  auto forEach =
      [&](llvm::function_ref<void(const OMPDependClause *, const Expr *)> f) {
        for (const auto *c : dir.getClausesOfKind<OMPDependClause>())
          emitIterators(c->getModifier(), [&] {
            if (c->varlist_empty())
              return f(c, nullptr);
            for (const Expr *e : c->varlist())
              f(c, e);
          });
      };
  // The array and the size of a `depobj`.
  auto loadObject = [&](const Expr *e) {
    Address array(
        cgf.emitLoadOfLValue(cgf.emitLValue(e), e->getExprLoc()).getValue(),
        builder.getVoidTy(), cgf.getPointerAlign());
    Address header = getByte(array, builder.getSignedInt(loc, -entrySize, 64));
    return std::pair(array, builder.createLoad(loc, header.withElementType(
                                                        builder, cgf.sizeTy)));
  };
  Address index = Address::invalid();
  auto advance = [&](cir::Value n) {
    builder.createStore(
        loc, builder.createAdd(loc, builder.createLoad(loc, index), n), index);
  };
  auto createIndex = [&] {
    index =
        cgf.createTempAlloca(cgf.sizeTy, cgf.getSizeAlign(), loc, "omp.index");
    builder.createStore(loc, getSize(0), index);
  };
  cir::Value count = getSize(size);
  if (!isStatic) {
    createIndex();
    forEach([&](const OMPDependClause *c, const Expr *e) {
      advance(c->getDependencyKind() == OMPC_DEPEND_depobj
                  ? loadObject(e).second
                  : getSize(1));
    });
    count = builder.createLoad(loc, index);
  }

  cir::Value numBytes = builder.createMul(
      loc, isObject ? builder.createAdd(loc, count, getSize(1)) : count,
      getSize(entrySize));
  cir::Value memory;
  if (isObject)
    memory = callRuntime("__kmpc_alloc", builder.getVoidPtrTy(),
                         {emitThreadId(), numBytes, getNull()});
  else if (!isStatic)
    memory = callRuntime("malloc", builder.getVoidPtrTy(), {numBytes});
  else
    memory = builder.createPtrBitcast(
        cgf.createTempAlloca(cir::ArrayType::get(cgf.uInt8Ty, size * entrySize),
                             cgf.getPointerAlign(), loc, "omp.depend")
            .getPointer(),
        builder.getVoidTy());
  Address array(memory, builder.getVoidTy(), cgf.getPointerAlign());
  if (isObject) {
    storeAt(array, 0, count);
    array = getByte(array, getSize(entrySize));
  }

  if (!isStatic)
    createIndex();
  unsigned next = 0;
  forEach([&](const OMPDependClause *c, const Expr *e) {
    cir::Value i =
        isStatic ? getSize(next++) : builder.createLoad(loc, index).getResult();
    Address entry =
        getByte(array, builder.createMul(loc, i, getSize(entrySize)));
    if (c->getDependencyKind() == OMPC_DEPEND_depobj) {
      auto [object, objectSize] = loadObject(e);
      cir::Type voidTy = builder.getVoidTy();
      builder.createMemCpy(
          loc, entry.withElementType(builder, voidTy),
          getByte(object, getSize(0)).withElementType(builder, voidTy),
          builder.createMul(loc, objectSize, getSize(entrySize)));
      return advance(objectSize);
    }
    cir::Value addr = getNull();
    uint64_t length = 0;
    if (e) {
      Address item = cgf.emitOMPListItem(e);
      addr = builder.createPtrBitcast(item.getPointer(), builder.getVoidTy());
      length = cgm.getDataLayout().getTypeStoreSize(item.getElementType());
    }
    storeAt(entry, 0, addr);
    storeAt(entry, ptrSize, getSize(length));
    storeAt(entry, 2 * ptrSize,
            builder.getConstInt(loc, cgf.uInt8Ty,
                                getDependenceFlags(c->getDependencyKind())));
    if (!isStatic)
      advance(getSize(1));
  });
  return {builder.createPtrBitcast(array.getPointer(), builder.getVoidTy()),
          builder.createIntCast(count, cgf.sInt32Ty), !isStatic};
}

void OpenMPEmitter::freeDependences(const Dependences &dependences) {
  if (dependences.onHeap)
    callRuntime("free", nullptr, {dependences.array});
}

void OpenMPEmitter::emitInterop() {
  Dependences dependences = emitDependences();
  const auto *deviceClause = dir.getSingleClause<OMPDeviceClause>();
  cir::Value device = deviceClause
                          ? emitInt(deviceClause->getDevice(), cgf.sInt32Ty)
                          : builder.getSignedInt(loc, -1, 32);
  auto call = [&](StringRef name, const Expr *object,
                  std::optional<llvm::omp::OMPInteropType> type = {}) {
    SmallVector<cir::Value> args = {getNull(), emitThreadId(),
                                    cgf.emitLValue(object).getPointer()};
    if (type)
      args.push_back(builder.getSignedInt(loc, llvm::to_underlying(*type), 32));
    args.push_back(device);
    args.push_back(dependences.count ? dependences.count
                                     : builder.getSignedInt(loc, 0, 32));
    args.push_back(dependences.array ? dependences.array : getNull());
    args.push_back(
        builder.getSignedInt(loc, dir.hasClausesOfKind<OMPNowaitClause>(), 32));
    callRuntime(name, nullptr, args);
  };
  for (const auto *c : dir.getClausesOfKind<OMPInitClause>())
    call("__tgt_interop_init", c->getInteropVar(),
         c->getIsTarget() ? llvm::omp::OMPInteropType::Target
                          : llvm::omp::OMPInteropType::TargetSync);
  for (const auto *c : dir.getClausesOfKind<OMPDestroyClause>())
    call("__tgt_interop_destroy", c->getInteropVar());
  for (const auto *c : dir.getClausesOfKind<OMPUseClause>())
    call("__tgt_interop_use", c->getInteropVar());
  freeDependences(dependences);
}

void OpenMPEmitter::emitDepobj() {
  LValue object =
      cgf.emitLValue(dir.getSingleClause<OMPDepobjClause>()->getDepobj());
  if (dir.getSingleClause<OMPDependClause>())
    return cgf.emitStoreOfScalar(emitDependences(/*isObject=*/true).array,
                                 object, /*isInit=*/false);

  const uint64_t ptrSize = getPointerSize();
  const uint64_t entrySize = 3 * ptrSize;
  Address array(cgf.emitLoadOfScalar(object, dir.getBeginLoc()),
                builder.getVoidTy(), cgf.getPointerAlign());
  Address header = getByte(array, builder.getSignedInt(loc, -entrySize, 64));
  if (dir.getSingleClause<OMPDestroyClause>()) {
    callRuntime("__kmpc_free", nullptr,
                {emitThreadId(), header.getPointer(), getNull()});
    return;
  }
  const auto *update = dir.getSingleClause<OMPUpdateDependObjectsClause>();
  emitFor(builder.createLoad(loc, header.withElementType(builder, cgf.sizeTy)),
          [&](cir::Value i) {
            storeAt(
                getByte(array, builder.createMul(loc, i, getSize(entrySize))),
                2 * ptrSize,
                builder.getConstInt(
                    loc, cgf.uInt8Ty,
                    getDependenceFlags(update->getDependencyKind())));
          });
}

// Posts that an iteration of an `ordered(n)` loop is done, or waits for one.
void OpenMPEmitter::emitDoacross() {
  auto emit = [&](const auto *c, bool isPost) {
    unsigned n = c->getNumLoops();
    Address counters =
        cgf.createTempAlloca(cir::ArrayType::get(cgf.sInt64Ty, n),
                             CharUnits::fromQuantity(8), loc, "omp.counters");
    for (unsigned i = 0; i != n; ++i)
      storeAt(counters, 8 * i, emitInt(c->getLoopData(i), cgf.sInt64Ty));
    callRuntime(isPost ? "__kmpc_doacross_post" : "__kmpc_doacross_wait",
                nullptr, {getNull(), emitThreadId(), counters.getPointer()});
  };
  for (const auto *c : dir.getClausesOfKind<OMPDependClause>())
    emit(c, c->getDependencyKind() == OMPC_DEPEND_source);
  for (const auto *c : dir.getClausesOfKind<OMPDoacrossClause>())
    emit(c,
         c->getDependenceType() == OMPC_DOACROSS_source ||
             c->getDependenceType() == OMPC_DOACROSS_source_omp_cur_iteration);
}

void OpenMPEmitter::emitDoacrossInit() {
  ArrayRef<Expr *> sizes =
      dir.getSingleClause<OMPOrderedClause>()->getLoopNumIterations();
  // struct kmp_dim { int64_t lo, up, st; };
  Address dims =
      cgf.createTempAlloca(cir::ArrayType::get(cgf.sInt64Ty, 3 * sizes.size()),
                           CharUnits::fromQuantity(8), loc, "omp.dims");
  for (auto [i, size] : llvm::enumerate(sizes)) {
    storeAt(dims, 24 * i, builder.getSInt64(0, loc));
    storeAt(dims, 24 * i + 8, emitInt(size, cgf.sInt64Ty));
    storeAt(dims, 24 * i + 16, builder.getSInt64(1, loc));
  }
  callRuntime("__kmpc_doacross_init", nullptr,
              {getNull(), emitThreadId(), builder.getSInt32(sizes.size(), loc),
               dims.getPointer()});
}

//===----------------------------------------------------------------------===//
// Copies of variables
//===----------------------------------------------------------------------===//

// Runs `body` for the elements with the same index if `a` and `b` are arrays,
// or else for them.
static void
emitForEachElement(CIRGenFunction &cgf, QualType type, Address a, Address b,
                   cir::Location loc,
                   llvm::function_ref<void(Address, Address)> body) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  const ArrayType *array = cgf.getContext().getAsArrayType(type);
  if (!array)
    return body(a, b);
  QualType elementType;
  cir::Value size = cgf.emitArrayLength(array, elementType, a);
  cir::Type cirElementType = cgf.convertTypeForMem(elementType);
  a = a.withElementType(builder, cirElementType);
  b = b.withElementType(builder, cirElementType);
  auto getElement = [&](Address base, cir::Value i) {
    CharUnits align = base.getAlignment().alignmentOfArrayElement(
        cgf.getContext().getTypeSizeInChars(elementType));
    return Address(builder.createPtrStride(loc, base.getPointer(), i),
                   base.getElementType(), align);
  };
  emitCountingLoop(cgf, size, loc, [&](cir::Value i) {
    body(getElement(a, i), getElement(b, i));
  });
}

static void emitCopyBytes(CIRGenFunction &cgf, QualType type, Address dest,
                          Address src) {
  if (type->isVariableArrayType())
    cgf.cgm.errorNYI("OpenMP copy of a variable length array");
  else
    cgf.emitAggregateCopy(cgf.makeAddrLValue(dest, type),
                          cgf.makeAddrLValue(src, type), type,
                          AggValueSlot::DoesNotOverlap);
}

// Emits `assign`, the assignment of `srcVar` to `destVar`.
static void emitAssign(CIRGenFunction &cgf, QualType type, Address dest,
                       Address src, const VarDecl *destVar,
                       const VarDecl *srcVar, const Expr *assign,
                       cir::Location loc) {
  auto emit = [&](Address dest, Address src) {
    DeclMapScope map(cgf);
    map.set(srcVar, src);
    map.set(destVar, dest);
    cgf.emitIgnoredExpr(assign);
  };
  const auto *bo = dyn_cast<BinaryOperator>(assign);
  if (type->isArrayType() && bo && bo->getOpcode() == BO_Assign)
    emitCopyBytes(cgf, type, dest, src);
  else
    emitForEachElement(cgf, type, dest, src, loc, emit);
}

// Initializes `dest`, a copy of `original`. The initializer of `copy` refers to
// the original variable as `init`.
static void emitCopyInit(CIRGenFunction &cgf, const VarDecl *copy,
                         const VarDecl *init, Address dest, Address original,
                         cir::Location loc) {
  QualType type = copy->getType();
  const Expr *e = copy->getInit();
  auto emit = [&](Address dest, Address src) {
    DeclMapScope map(cgf);
    map.set(init, src);
    cgf.emitAnyExprToMem(e, dest, e->getType().getQualifiers(),
                         /*isInitializer=*/true);
  };
  if (type->isArrayType() &&
      (!isa_and_nonnull<CXXConstructExpr>(e) || cgf.isTrivialInitializer(e)))
    emitCopyBytes(cgf, type, dest, original);
  else
    emitForEachElement(cgf, type, dest, original, loc, emit);
}

using GetListItem =
    llvm::function_ref<Address(unsigned arg, unsigned i, QualType type)>;

// Creates a function with `numParams` parameters, which are lists of pointers
// or with `isList` false pointers, and lets `body` emit it.
static cir::FuncOp createListFunction(
    CIRGenFunction &parent, StringRef suffix, SourceLocation sloc,
    llvm::function_ref<void(CIRGenFunction &cgf, GetListItem getItem)> body,
    unsigned numParams = 2, bool isList = true) {
  CIRGenModule &cgm = parent.cgm;
  CIRGenBuilderTy &builder = parent.getBuilder();
  cir::Location loc = parent.getLoc(sloc);
  cir::PointerType listType = isList
                                  ? builder.getPointerTo(builder.getVoidPtrTy())
                                  : builder.getVoidPtrTy();
  std::string name = cgm.getUniqueGlobalName(
      (cir::cast<cir::FuncOp>(parent.curFn).getSymName() + suffix).str());

  cir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(cgm.getModule().getBody());
  cir::FuncOp fn = cir::FuncOp::create(
      builder, loc, name,
      builder.getVoidFnTy(SmallVector<cir::Type>(numParams, listType)));
  cgm.insertGlobalSymbol(fn);
  fn.setLinkage(cir::GlobalLinkageKind::InternalLinkage);
  cgm.setCIRFunctionAttributesForDefinition(/*decl=*/nullptr, fn);
  cir::Block entry = fn.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  CIRGenFunction cgf(cgm, builder);
  cgf.curFn = fn;
  CIRGenFunction::SourceLocRAIIObject fnLoc(cgf, sloc);
  CIRGenFunction::LexicalScope scope(cgf, loc, entry);
  cgf.emitWithTerminateHandler(loc, [&] {
    body(cgf, [&](unsigned arg, unsigned i, QualType type) {
      cir::Value ptr = entry.getArgument(arg);
      if (isList)
        ptr = builder.createLoad(
            loc, Address(builder.createPtrStride(
                             loc, ptr, builder.getUnsignedInt(loc, i, 64)),
                         listType.getPointee(), cgf.getPointerAlign()));
      cir::Type elementType = cgf.convertTypeForMem(type);
      ptr = builder.createPtrBitcast(ptr, elementType);
      return Address(ptr, elementType,
                     cgm.getASTContext().getTypeAlignInChars(type));
    });
  });
  cir::ReturnOp::create(builder, loc);
  return fn;
}

// An array of pointers to the variables at `addrs`.
cir::Value OpenMPEmitter::emitPointerList(ArrayRef<Address> addrs) {
  cir::PointerType ptrType = builder.getVoidPtrTy();
  CharUnits align = cgf.getPointerAlign();
  Address list = cgf.createTempAlloca(
      cir::ArrayType::get(ptrType, addrs.size()), align, loc, "omp.list");
  cir::Value first = builder.createPtrBitcast(list.getPointer(), ptrType);
  for (auto [i, addr] : llvm::enumerate(addrs)) {
    cir::Value slot =
        builder.createPtrStride(loc, first, builder.getUnsignedInt(loc, i, 64));
    builder.createStore(
        loc, builder.createPtrBitcast(addr.getPointer(), builder.getVoidTy()),
        Address(slot, ptrType, align));
  }
  return first;
}

//===----------------------------------------------------------------------===//
// Data sharing
//===----------------------------------------------------------------------===//

// Whether the data sharing clauses of a directive may apply to this part of it.
// They do to the last one.
bool OpenMPEmitter::hasData(Directive leaf) {
  switch (leaf) {
  case llvm::omp::OMPD_distribute:
  case llvm::omp::OMPD_for:
  case llvm::omp::OMPD_loop:
  case llvm::omp::OMPD_parallel:
  case llvm::omp::OMPD_scope:
  case llvm::omp::OMPD_sections:
  case llvm::omp::OMPD_simd:
  case llvm::omp::OMPD_single:
  case llvm::omp::OMPD_target:
  case llvm::omp::OMPD_task:
  case llvm::omp::OMPD_taskloop:
  case llvm::omp::OMPD_teams:
    return true;
  default:
    return false;
  }
}

QualType CIRGen::getOMPSectionBaseType(const Expr *base) {
  base = base->IgnoreParenImpCasts();
  // getBaseOriginalType returns the array type that a parameter is written
  // with.
  if (base->getType()->isAnyPointerType())
    return base->getType();
  return ArraySectionExpr::getBaseOriginalType(base).getNonReferenceType();
}

QualType CIRGen::emitOMPSectionBaseType(CIRGenFunction &cgf, const Expr *base) {
  QualType type = getOMPSectionBaseType(base);
  if (type->isVariablyModifiedType())
    cgf.emitVariablyModifiedType(type);
  return type;
}

Address CIRGenFunction::emitOMPListItem(const Expr *e) {
  const Expr *item = e->IgnoreParenImpCasts();
  const ASTContext &ctx = getContext();
  if (const auto *shaping = dyn_cast<OMPArrayShapingExpr>(item)) {
    QualType type = shaping->getBase()->getType()->getPointeeType();
    return Address(emitScalarExpr(shaping->getBase()), convertTypeForMem(type),
                   ctx.getTypeAlignInChars(type));
  }
  const auto *section = dyn_cast<ArraySectionExpr>(item);
  if (!section)
    return emitLValue(e).getAddress();
  cir::Location loc = getLoc(e->getSourceRange());
  const Expr *base = section->getBase()->IgnoreParenImpCasts();
  QualType baseType = emitOMPSectionBaseType(*this, base);
  QualType elementType;
  Address addr = emitOMPListItem(base);
  if (const ArrayType *array = ctx.getAsArrayType(baseType)) {
    elementType = array->getElementType();
    addr = addr.withElementType(builder, convertTypeForMem(elementType));
  } else {
    elementType = baseType->getPointeeType();
    addr =
        Address(builder.createLoad(loc, addr), convertTypeForMem(elementType),
                ctx.getTypeAlignInChars(elementType));
  }
  if (!section->getLowerBound())
    return addr;
  if (elementType->isVariablyModifiedType())
    cgm.errorNYI(e->getExprLoc(), "OpenMP section of a variable length array");
  cir::Value first;
  {
    RunCleanupsScope scope(*this);
    first = builder.createIntCast(emitScalarExpr(section->getLowerBound()),
                                  ptrDiffTy);
  }
  return Address(builder.createPtrStride(loc, addr.getPointer(), first),
                 addr.getElementType(),
                 addr.getAlignment().alignmentOfArrayElement(
                     ctx.getTypeSizeInChars(elementType)));
}

void OpenMPEmitter::emitFirstprivate(PrivateVars &vars) {
  // The copies of a task exist before it runs.
  if (allLeaves.front() == llvm::omp::OMPD_task ||
      llvm::is_contained(allLeaves, llvm::omp::OMPD_taskloop))
    return;
  llvm::SmallPtrSet<const VarDecl *, 8> seen, lastprivates;
  for (const auto *c : dir.getClausesOfKind<OMPLastprivateClause>())
    for (const Expr *e : c->varlist())
      if (isa<VarDecl>(cast<DeclRefExpr>(e)->getDecl()))
        lastprivates.insert(getVar(e)->getCanonicalDecl());
  for (const auto *c : dir.getClausesOfKind<OMPFirstprivateClause>())
    for (auto [e, copy, init] :
         llvm::zip(c->varlist(), c->private_copies(), c->inits())) {
      const VarDecl *vd = getListVar(e);
      if (!vd || !seen.insert(vd).second)
        continue;
      vars.needsBarrier |= lastprivates.contains(vd);
      // Uses of a constant do not refer to the variable.
      if (!cgf.localDeclMap.count(vd) &&
          cgf.tryEmitAsConstant(cast<DeclRefExpr>(e)))
        continue;
      const VarDecl *copyVar = getVar(copy);
      Address original = cgf.emitOMPListItem(e);
      vars.map.forget(copyVar);
      CIRGenFunction::AutoVarEmission emission =
          cgf.emitAutoVarAlloca(*copyVar);
      emitCopyInit(cgf, copyVar, getVar(init), emission.getAllocatedAddress(),
                   original, loc);
      cgf.emitAutoVarCleanups(emission);
      vars.map.set(vd, emission.getAllocatedAddress());
    }
}

static const OMPDeclareReductionDecl *getDeclaredReduction(const Expr *op) {
  if (const auto *call = dyn_cast<CallExpr>(op))
    if (const auto *callee = dyn_cast<OpaqueValueExpr>(call->getCallee()))
      if (const auto *ref =
              dyn_cast<DeclRefExpr>(callee->getSourceExpr()->IgnoreImpCasts()))
        return dyn_cast<OMPDeclareReductionDecl>(ref->getDecl());
  return nullptr;
}

// Emits the initializer of `copy` or of the user-defined reduction to `addr`.
static void emitReductionInitializer(CIRGenFunction &cgf, const VarDecl *copy,
                                     const OMPDeclareReductionDecl *reduction,
                                     QualType type, Address addr,
                                     Address original, cir::Location loc) {
  const Expr *init = copy->getInit();
  DeclMapScope map(cgf);
  if (reduction && reduction->getInitializer()) {
    const VarDecl *priv = getVar(reduction->getInitPriv());
    map.set(priv, addr);
    map.set(getVar(reduction->getInitOrig()), original);
    if (reduction->getInitializerKind() == OMPDeclareReductionInitKind::Call) {
      if (init && !cgf.isTrivialInitializer(init))
        cgf.emitAnyExprToMem(init, addr, Qualifiers(), /*isInitializer=*/true);
      cgf.emitIgnoredExpr(reduction->getInitializer());
      return;
    }
    init = priv->getInit();
  }
  if (init)
    cgf.emitAnyExprToMem(init, addr, Qualifiers(), /*isInitializer=*/true);
  else if (reduction)
    cgf.emitNullInitialization(loc, addr, type);
}

static void emitCombiner(CIRGenFunction &cgf, const Reduction &r, Address lhs,
                         Address rhs, cir::Location loc) {
  auto emit = [&](Address lhs, Address rhs) {
    DeclMapScope map(cgf);
    if (const OMPDeclareReductionDecl *declared = getDeclaredReduction(r.op)) {
      map.set(getVar(declared->getCombinerIn()), rhs);
      map.set(getVar(declared->getCombinerOut()), lhs);
      cgf.emitIgnoredExpr(declared->getCombiner());
      return;
    }
    map.set(r.lhs, lhs);
    map.set(r.rhs, rhs);
    cgf.emitIgnoredExpr(r.op);
  };
  emitForEachElement(cgf, r.type, lhs, rhs, loc, emit);
}

// Initializes the copy at `addr`.
static void emitReductionCopy(CIRGenFunction &cgf, const Reduction &r,
                              Address addr, Address original,
                              cir::Location loc) {
  const OMPDeclareReductionDecl *declared = getDeclaredReduction(r.op);
  emitForEachElement(
      cgf, r.type, addr, original, loc, [&](Address addr, Address original) {
        emitReductionInitializer(cgf, r.copyVar, declared,
                                 cgf.getContext().getBaseElementType(r.type),
                                 addr, original, loc);
      });
}

// The list items of the clauses, evaluated.
template <typename Clause>
SmallVector<Reduction> OpenMPEmitter::getReductions() {
  SmallVector<Reduction> result;
  for (const auto *c : dir.getClausesOfKind<Clause>())
    for (auto [i, e, copy, lhs, rhs, op] :
         llvm::enumerate(c->varlist(), c->privates(), c->lhs_exprs(),
                         c->rhs_exprs(), c->reduction_ops())) {
      const VarDecl *copyVar = getVar(copy);
      QualType type = copyVar->getType();
      const Expr *base = e->IgnoreParenImpCasts();
      unsigned levels = 0;
      while (true) {
        if (const auto *section = dyn_cast<ArraySectionExpr>(base))
          base = section->getBase()->IgnoreParenImpCasts();
        else if (const auto *element = dyn_cast<ArraySubscriptExpr>(base))
          base = element->getBase()->IgnoreParenImpCasts();
        else
          break;
        levels += base->getType()->isPointerType();
      }
      const auto *ref = dyn_cast<DeclRefExpr>(base);
      if (!ref || !isa<VarDecl>(ref->getDecl()) || levels > 1 ||
          type->isVariablyModifiedType()) {
        nyi(e->getExprLoc(), "reduction of this expression");
        continue;
      }
      Reduction r{copyVar,
                  getVar(lhs),
                  getVar(rhs),
                  op,
                  type,
                  cgf.emitOMPListItem(e).withElementType(
                      builder, cgf.convertTypeForMem(type))};
      r.var = getVar(base);
      if (base != e->IgnoreParenImpCasts())
        r.base = cgf.emitOMPListItem(base);
      if constexpr (std::is_same_v<Clause, OMPReductionClause>) {
        r.isTask = c->getModifier() == OMPC_REDUCTION_task;
        if (c->getModifier() == OMPC_REDUCTION_inscan)
          r.assign = c->copy_ops().begin()[i];
      }
      result.push_back(r);
    }
  return result;
}

// Makes the name of the variable refer to `copy`.
void OpenMPEmitter::setReductionCopy(DeclMapScope &map, const Reduction &r,
                                     Address copy) {
  if (!r.base.isValid())
    return map.set(r.var, copy);
  // The base of the copy is as far from it as that of the original.
  auto getBytes = [&](cir::Value ptr) {
    return builder.createPtrBitcast(ptr, cgf.uInt8Ty);
  };
  bool isPointer = r.var->getType().getNonReferenceType()->isPointerType();
  cir::Value origin = isPointer ? builder.createLoad(loc, r.base).getResult()
                                : r.base.getPointer();
  cir::Value distance =
      cir::PtrDiffOp::create(builder, loc, cgf.ptrDiffTy, getBytes(origin),
                             getBytes(r.original.getPointer()));
  cir::Value copyBase = builder.createBitcast(
      builder.createPtrStride(loc, getBytes(copy.getPointer()), distance),
      origin.getType(builder));
  if (!isPointer)
    return map.set(r.var, Address(copyBase, r.base.getElementType(),
                                  r.base.getAlignment()));
  Address addr = cgf.createTempAlloca(r.base.getElementType(),
                                      r.base.getAlignment(), loc, "omp.base");
  builder.createStore(loc, copyBase, addr);
  map.set(r.var, addr);
}

// Creates the array of
//   struct kmp_taskred_input {
//     void *shared, *original;
//     size_t size;
//     void (*init)(void *copy, void *original);
//     void (*fini)(void *copy);
//     void (*combine)(void *shared, void *copy);
//     uint32_t flags;
//   };
cir::Value OpenMPEmitter::emitTaskReductions(ArrayRef<Reduction> reductions) {
  const uint64_t ptrSize = getPointerSize();
  Address array = cgf.createTempAlloca(
      cir::ArrayType::get(cgf.uInt8Ty, reductions.size() * 7 * ptrSize),
      cgf.getPointerAlign(), loc, "omp.task_reductions");
  for (auto [i, reduction] : llvm::enumerate(reductions)) {
    const Reduction &r = reduction;
    Address entry = getByte(array, getSize(i * 7 * ptrSize));
    auto storePointer = [&](unsigned field, cir::Value value) {
      storeAt(entry, field * ptrSize,
              builder.createPtrBitcast(value, builder.getVoidTy()));
    };
    auto storeFunction =
        [&](unsigned field, StringRef suffix, unsigned numParams,
            llvm::function_ref<void(CIRGenFunction &, GetListItem)> body) {
          cir::FuncOp fn = createListFunction(cgf, suffix, dir.getBeginLoc(),
                                              body, numParams,
                                              /*isList=*/false);
          storePointer(field, cir::GetGlobalOp::create(
                                  builder, loc,
                                  builder.getPointerTo(fn.getFunctionType()),
                                  fn.getSymName()));
        };
    storePointer(0, (r.copy.isValid() ? r.copy : r.original).getPointer());
    storePointer(1, r.original.getPointer());
    storeAt(
        entry, 2 * ptrSize,
        getSize(cgm.getASTContext().getTypeSizeInChars(r.type).getQuantity()));
    storeFunction(3, ".omp.init", 2,
                  [&](CIRGenFunction &cgf, GetListItem getParam) {
                    emitReductionCopy(cgf, r, getParam(0, 0, r.type),
                                      getParam(1, 0, r.type), loc);
                  });
    if (QualType::DestructionKind kind = r.type.isDestructedType())
      storeFunction(4, ".omp.fini", 1,
                    [&](CIRGenFunction &cgf, GetListItem getParam) {
                      cgf.emitDestroy(getParam(0, 0, r.type), r.type,
                                      cgf.getDestroyer(kind));
                    });
    else
      storePointer(4, getNull());
    storeFunction(5, ".omp.combine", 2,
                  [&](CIRGenFunction &cgf, GetListItem getParam) {
                    emitCombiner(cgf, r, getParam(0, 0, r.type),
                                 getParam(1, 0, r.type), loc);
                  });
    storeAt(entry, 6 * ptrSize, builder.getUInt32(0, loc));
  }
  return array.getPointer();
}

// In a task, uses the copies of the thread that runs it.
template <typename Clause>
void OpenMPEmitter::emitInReductions(DeclMapScope &map) {
  for (const Reduction &r : getReductions<Clause>()) {
    cir::Value copy =
        callRuntime("__kmpc_task_reduction_get_th_data", builder.getVoidPtrTy(),
                    {emitThreadId(), getNull(), r.original.getPointer()});
    cir::Type type = r.original.getElementType();
    setReductionCopy(map, r,
                     Address(builder.createPtrBitcast(copy, type), type,
                             r.original.getAlignment()));
  }
}

void OpenMPEmitter::emitReductionInit(PrivateVars &vars) {
  // The tasks use the copies of their threads.
  if (llvm::is_contained(allLeaves, llvm::omp::OMPD_taskloop))
    return;
  // The original variables have to be evaluated before their names change.
  vars.reductions = getReductions<OMPReductionClause>();
  for (Reduction &r : vars.reductions) {
    vars.map.forget(r.copyVar);
    CIRGenFunction::AutoVarEmission emission =
        cgf.emitAutoVarAlloca(*r.copyVar);
    r.copy = emission.getAllocatedAddress();
    emitReductionCopy(cgf, r, r.copy, r.original, loc);
    cgf.emitAutoVarCleanups(emission);
    setReductionCopy(vars.map, r, r.copy);
  }
  SmallVector<Reduction> taskReductions;
  for (const Reduction &r : vars.reductions)
    if (r.isTask)
      taskReductions.push_back(r);
    else if (r.assign)
      scanReductions.push_back(r);
  llvm::erase_if(vars.reductions, [](const Reduction &r) { return r.assign; });
  if (!taskReductions.empty())
    callRuntime("__kmpc_taskred_modifier_init", builder.getVoidPtrTy(),
                {getNull(), emitThreadId(), sharesWork(),
                 builder.getSInt32(taskReductions.size(), loc),
                 emitTaskReductions(taskReductions)});
}

void OpenMPEmitter::emitPrivateVars(PrivateVars &vars) {
  emitFirstprivate(vars);
  llvm::SmallPtrSet<const VarDecl *, 8> seen;
  for (const auto *c : dir.getClausesOfKind<OMPPrivateClause>())
    for (auto [e, copy] : llvm::zip(c->varlist(), c->private_copies())) {
      const VarDecl *vd = getListVar(e);
      if (vd && seen.insert(vd).second)
        vars.map.set(vd, vars.map.emit(getVar(copy)));
    }
  for (const auto *c : dir.getClausesOfKind<OMPLastprivateClause>())
    for (auto [i, e, copy] :
         llvm::enumerate(c->varlist(), c->private_copies())) {
      const VarDecl *vd = getListVar(e);
      if (!vd || !seen.insert(vd).second)
        continue;
      // A variable that is also firstprivate has been replaced.
      DeclMapScope original(cgf);
      if (!copy)
        if (auto it = vars.originals.find(vd); it != vars.originals.end())
          original.set(vd, it->second);
      vars.lastprivates.push_back({c, unsigned(i), cgf.emitOMPListItem(e)});
      if (copy)
        vars.map.set(vd, vars.map.emit(getVar(copy)));
    }
  emitReductionInit(vars);
}

void OpenMPEmitter::emitReductions(PrivateVars &vars) {
  if (vars.reductions.empty())
    return;
  if (llvm::any_of(vars.reductions,
                   [](const Reduction &r) { return r.isTask; }))
    callRuntime("__kmpc_task_reduction_modifier_fini", nullptr,
                {getNull(), emitThreadId(), sharesWork()});
  // No other thread updates the variables.
  if (allLeaves.size() == 1 && allLeaves[0] == llvm::omp::OMPD_simd) {
    for (const Reduction &r : vars.reductions)
      emitCombiner(cgf, r, r.original, r.copy, loc);
    return;
  }
  SmallVector<Address> originals, copies;
  for (const Reduction &r : vars.reductions) {
    originals.push_back(r.original);
    copies.push_back(r.copy);
  }
  cir::FuncOp combine = createListFunction(
      cgf, ".omp.combine", dir.getBeginLoc(),
      [&](CIRGenFunction &cgf, GetListItem getItem) {
        for (auto [i, r] : llvm::enumerate(vars.reductions))
          emitCombiner(cgf, r, getItem(0, i, r.type), getItem(1, i, r.type),
                       cgf.getLoc(dir.getSourceRange()));
      });
  cir::OmpReduceOp::create(builder, loc, emitPointerList(originals),
                           emitPointerList(copies), vars.reductions.size(),
                           cir::SymbolRefAttr::get(combine.getSymNameAttr()));
}

// Copies the private variables of the last iteration to the original ones.
void OpenMPEmitter::emitLastprivates(PrivateVars &vars,
                                     const OMPLoopDirective *loop) {
  for (const PrivateVars::Lastprivate &item : vars.lastprivates) {
    const OMPLastprivateClause *c = item.clause;
    unsigned i = item.index;
    const Expr *e = c->varlist_begin()[i];
    const VarDecl *vd = getVar(e);
    if (loop)
      for (auto [counter, final] : llvm::zip(loop->counters(), loop->finals()))
        if (getVar(counter)->getCanonicalDecl() == vd->getCanonicalDecl())
          cgf.emitIgnoredExpr(final);
    emitAssign(cgf, vd->getType().getNonReferenceType(), item.original,
               cgf.emitOMPListItem(e),
               getVar(*(c->destination_exprs().begin() + i)),
               getVar(*(c->source_exprs().begin() + i)),
               *(c->assignment_ops().begin() + i), loc);
  }
}

// Emits `body` with the private variables of the first one of `leaves`. The
// loop constructs have their own ones.
void OpenMPEmitter::emitWithPrivateVars(ArrayRef<Directive> leaves,
                                        Emitter body) {
  PrivateVars vars(cgf);
  if (llvm::none_of(leaves.drop_front(), hasData))
    emitPrivateVars(vars);
  else if (leaves.front() == llvm::omp::OMPD_teams)
    emitReductionInit(vars);
  body();
  emitReductions(vars);
}

//===----------------------------------------------------------------------===//
// Constructs
//===----------------------------------------------------------------------===//

// Emits `body` in a region that `cancel` leaves.
void OpenMPEmitter::emitCancellable(Directive kind, Address flag,
                                    Emitter body) {
  // Only the barriers of a `parallel` need to know.
  bool canCancel = kind == llvm::omp::OMPD_parallel && hasCancel(kind);
  CIRGenFunction::OMPCancelRegion region{kind, cgf.ompCancelRegion, canCancel,
                                         flag};
  llvm::SaveAndRestore current(cgf.ompCancelRegion, &region);
  if (flag.isValid())
    emitIf(builder.createNot(builder.createFlagLoad(loc, flag.getPointer())),
           body);
  else
    body();
  if (!region.end)
    return;
  cir::Block block;
  {
    cir::OpBuilder::InsertionGuard guard(builder);
    block = builder.createBlock(builder.getBlock().getParent());
  }
  cir::BrOp::create(builder, loc, block);
  builder.setInsertionPointToEnd(block);
  cir::LabelOp::create(builder, loc, region.end);
}

// The flag of a loop, if it has a `cancel`.
Address OpenMPEmitter::createCancelFlag(Directive kind) {
  if (!hasCancel(kind))
    return Address::invalid();
  Address flag = cgf.createTempAlloca(builder.getBoolTy(), CharUnits::One(),
                                      loc, "omp.cancelled");
  builder.createStore(loc, builder.getFalse(loc), flag);
  return flag;
}

void OpenMPEmitter::leave(CIRGenFunction::OMPCancelRegion &region) {
  if (region.flag.isValid())
    builder.createStore(loc, builder.getTrue(loc), region.flag);
  if (!region.end)
    region.end = cir::LabelAttr::get(
        builder.getContext(),
        ("omp.cancel." + Twine(cgf.numOMPCancelRegions++)).str());
  cir::GotoOp::create(builder, loc, region.end);
  builder.createBlock(builder.getBlock().getParent());
}

void OpenMPEmitter::emitCancel(Directive kind, bool point) {
  CIRGenFunction::OMPCancelRegion *region = cgf.ompCancelRegion;
  while (region && region->kind != kind)
    region = region->parent;
  if (!region)
    return nyi(dir.getBeginLoc(), "cancellation of this region");
  cir::OmpCancelRegion cirRegion;
  switch (kind) {
  case llvm::omp::OMPD_parallel:
    cirRegion = cir::OmpCancelRegion::Parallel;
    break;
  case llvm::omp::OMPD_for:
    cirRegion = cir::OmpCancelRegion::For;
    break;
  case llvm::omp::OMPD_sections:
    cirRegion = cir::OmpCancelRegion::Sections;
    break;
  default:
    cirRegion = cir::OmpCancelRegion::Taskgroup;
    break;
  }
  emitIf(emitIfClause(llvm::omp::OMPD_cancel), [&] {
    auto op = cir::OmpCancelOp::create(builder, loc, builder.getBoolTy(), point,
                                       cirRegion);
    emitIf(op.getCancelled(), [&] {
      // The other threads leave at a barrier.
      if (kind == llvm::omp::OMPD_parallel)
        cir::OmpCancelBarrierOp::create(builder, loc, builder.getBoolTy(),
                                        cir::OmpBarrierKind::Implicit);
      leave(*region);
    });
  });
}

void OpenMPEmitter::emitBarrier(cir::OmpBarrierKind kind) {
  CIRGenFunction::OMPCancelRegion *region = cgf.ompCancelRegion;
  while (region && region->kind != llvm::omp::OMPD_parallel)
    region = region->parent;
  if (!region || !region->canCancel) {
    cir::OmpBarrierOp::create(builder, loc, kind);
    return;
  }
  auto op =
      cir::OmpCancelBarrierOp::create(builder, loc, builder.getBoolTy(), kind);
  emitIf(op.getCancelled(), [&] { leave(*region); });
}

void OpenMPEmitter::emitImplicitBarrier(cir::OmpBarrierKind kind) {
  if (!dir.getSingleClause<OMPNowaitClause>() &&
      !llvm::is_contained(allLeaves, llvm::omp::OMPD_parallel))
    emitBarrier(kind);
}

void OpenMPEmitter::emitParallel(Emitter body) {
  cir::Value ifCond = emitIfClause(llvm::omp::OMPD_parallel);
  cir::Value numThreads;
  if (const auto *c = dir.getSingleClause<OMPNumThreadsClause>())
    numThreads = emitInt32(c->getNumThreads().front());
  auto procBind = cir::OmpProcBind::Default;
  if (const auto *c = dir.getSingleClause<OMPProcBindClause>())
    procBind = cir::OmpProcBind(llvm::to_underlying(c->getProcBindKind()));

  // The thread-local variables of this thread.
  SmallVector<Address> masterVars;
  for (const auto *c : dir.getClausesOfKind<OMPCopyinClause>())
    for (const Expr *e : c->varlist())
      masterVars.push_back(cgf.emitOMPListItem(e));

  auto op =
      cir::OmpParallelOp::create(builder, loc, ifCond, numThreads, procBind);
  emitRegion(op.getBody(), /*outlined=*/true, [&] {
    unsigned i = 0;
    for (const auto *c : dir.getClausesOfKind<OMPCopyinClause>())
      for (auto [e, src, dest, assign] :
           llvm::zip(c->varlist(), c->source_exprs(), c->destination_exprs(),
                     c->assignment_ops())) {
        Address var = cgf.emitOMPListItem(e), masterVar = masterVars[i++];
        emitIf(builder.createCompare(loc, cir::CmpOpKind::ne, var.getPointer(),
                                     masterVar.getPointer()),
               [&, e = e, src = src, dest = dest, assign = assign] {
                 emitAssign(cgf, e->getType(), var, masterVar, getVar(dest),
                            getVar(src), assign, loc);
               });
      }
    if (i)
      emitBarrier(cir::OmpBarrierKind::Implicit);
    emitCancellable(llvm::omp::OMPD_parallel, Address::invalid(), body);
  });
}

void OpenMPEmitter::emitTeams(Emitter body) {
  cir::Value ifCond = emitIfClause(llvm::omp::OMPD_teams);
  cir::Value lower, upper, threadLimit;
  if (const auto *c = dir.getSingleClause<OMPNumTeamsClause>()) {
    upper = emitInt32(c->getNumTeams().front());
    if (c->getModifier() == OMPC_NUMTEAMS_lower_bound)
      lower = emitInt32(c->getModifierExpr());
  }
  if (const auto *c = dir.getSingleClause<OMPThreadLimitClause>())
    threadLimit = emitInt32(c->getThreadLimit().front());
  auto op =
      cir::OmpTeamsOp::create(builder, loc, ifCond, lower, upper, threadLimit);
  emitRegion(op.getBody(), /*outlined=*/true, body);
}

void OpenMPEmitter::emitSingle() {
  SmallVector<Address> addrs;
  for (const auto *c : dir.getClausesOfKind<OMPCopyprivateClause>())
    for (const Expr *e : c->varlist())
      addrs.push_back(cgf.emitOMPListItem(e));
  cir::Value list;
  cir::SymbolRefAttr copyFn;
  if (!addrs.empty()) {
    list = emitPointerList(addrs);
    cir::FuncOp fn = createListFunction(
        cgf, ".omp.copyprivate", dir.getBeginLoc(),
        [&](CIRGenFunction &cgf, GetListItem getItem) {
          unsigned i = 0;
          for (const auto *c : dir.getClausesOfKind<OMPCopyprivateClause>())
            for (auto [e, src, dest, assign] :
                 llvm::zip(c->varlist(), c->source_exprs(),
                           c->destination_exprs(), c->assignment_ops())) {
              emitAssign(cgf, e->getType(), getItem(0, i, e->getType()),
                         getItem(1, i, e->getType()), getVar(dest), getVar(src),
                         assign, cgf.getLoc(dir.getSourceRange()));
              ++i;
            }
        });
    copyFn = cir::SymbolRefAttr::get(fn.getSymNameAttr());
  }
  auto op = cir::OmpSingleOp::create(builder, loc, list, copyFn);
  emitRegion(op.getBody(), /*outlined=*/false,
             [&] { emitWithPrivateVars(allLeaves, [&] { emitBody(); }); });
  if (!list)
    emitImplicitBarrier(cir::OmpBarrierKind::Single);
}

// The threads share the iterations of a loop over the sections.
void OpenMPEmitter::emitSections() {
  const Stmt *body = dir.getRawStmt();
  SmallVector<const Stmt *> sections;
  if (const auto *compound = dyn_cast<CompoundStmt>(body))
    llvm::append_range(sections, compound->body());
  else
    sections.push_back(body);
  if (sections.empty())
    return emitImplicitBarrier(cir::OmpBarrierKind::Sections);

  emitScope([&] {
    Loop loop{cir::OmpLoopKind::For,
              builder.getUnsignedInt(loc, sections.size(), 32)};
    emitLoopWithPrivateVars(loop, [&](Address isLast) {
      Address cancelled = createCancelFlag(llvm::omp::OMPD_sections);
      auto op = cir::OmpLoopOp::create(
          builder, loc, loop.kind, loop.numIterations, cir::OmpSchedule::Static,
          /*chunk=*/nullptr, /*monotonic=*/false, /*nonmonotonic=*/false,
          /*ordered=*/false, /*simd=*/false, /*simdlen=*/{}, /*safelen=*/{},
          isLast.isValid() ? isLast.getPointer() : nullptr);
      cir::Value n =
          addArgument(op.getBody(), loop.numIterations.getType(builder));
      emitRegion(op.getBody(), /*outlined=*/false, [&] {
        emitCancellable(llvm::omp::OMPD_sections, cancelled, [&] {
          for (auto [i, section] : llvm::enumerate(sections))
            emitIf(builder.createCompare(loc, cir::CmpOpKind::eq, n,
                                         builder.getUnsignedInt(loc, i, 32)),
                   [&, section = section] { emitStmt(section); });
        });
      });
    });
  });
  emitImplicitBarrier(cir::OmpBarrierKind::Sections);
}

void OpenMPEmitter::emitLeaves(ArrayRef<Directive> leaves) {
  if (leaves.empty())
    return emitBody();
  ArrayRef<Directive> rest = leaves.drop_front();
  auto emitRest = [&] {
    emitWithPrivateVars(leaves, [&] { emitLeaves(rest); });
  };
  auto emitNested = [&](cir::Region region) {
    emitRegion(region, /*outlined=*/false, [&] { emitLeaves(rest); });
  };
  switch (leaves.front()) {
  case llvm::omp::OMPD_target:
    return emitRest();
  case llvm::omp::OMPD_parallel:
    return emitParallel(emitRest);
  case llvm::omp::OMPD_teams:
    return emitTeams(emitRest);
  case llvm::omp::OMPD_distribute:
  case llvm::omp::OMPD_for:
  case llvm::omp::OMPD_loop:
  case llvm::omp::OMPD_simd:
    return emitLoopConstruct(leaves);
  case llvm::omp::OMPD_sections:
    return emitSections();
  case llvm::omp::OMPD_single:
    return emitSingle();
  case llvm::omp::OMPD_scope:
    emitScope(emitRest);
    return emitImplicitBarrier(cir::OmpBarrierKind::Implicit);
  case llvm::omp::OMPD_master: {
    auto op = cir::OmpMasterOp::create(builder, loc);
    return emitNested(op.getBody());
  }
  case llvm::omp::OMPD_masked: {
    const auto *c = dir.getSingleClause<OMPFilterClause>();
    auto op = cir::OmpMaskedOp::create(builder, loc,
                                       c ? emitInt32(c->getThreadID())
                                         : builder.getSignedInt(loc, 0, 32));
    return emitNested(op.getBody());
  }
  case llvm::omp::OMPD_critical: {
    DeclarationName name =
        cast<OMPCriticalDirective>(dir).getDirectiveName().getName();
    unsigned hint = 0;
    if (const auto *c = dir.getSingleClause<OMPHintClause>())
      hint = c->getHint()
                 ->EvaluateKnownConstInt(cgm.getASTContext())
                 .getZExtValue();
    auto op = cir::OmpCriticalOp::create(
        builder, loc,
        name ? builder.getStringAttr(name.getAsString()) : cir::StringAttr(),
        hint);
    return emitNested(op.getBody());
  }
  case llvm::omp::OMPD_ordered_blockassoc: {
    auto op = cir::OmpOrderedOp::create(
        builder, loc, dir.getSingleClause<OMPSIMDClause>() != nullptr);
    return emitNested(op.getBody());
  }
  case llvm::omp::OMPD_taskgroup:
    return emitTaskgroup([&] { emitLeaves(rest); });
  case llvm::omp::OMPD_task:
    return emitTask();
  case llvm::omp::OMPD_taskloop:
    return emitScope([&] { emitTaskloop(/*simd=*/!rest.empty()); });
  default:
    nyi(dir.getBeginLoc(),
        "directive " +
            llvm::omp::getOpenMPDirectiveName(
                dir.getDirectiveKind(), cgf.getLangOpts().getOpenMPVersion()));
  }
}

// Another construct that uses the unrolled loop has a statement for it. Here
// `unroll` is a hint.
void OpenMPEmitter::emitUnroll() {
  ASTContext &ctx = cgm.getASTContext();
  auto state = LoopHintAttr::Enable;
  if (dir.getSingleClause<OMPFullClause>())
    state = LoopHintAttr::Full;
  SmallVector<const Attr *> hints{LoopHintAttr::CreateImplicit(
      ctx, LoopHintAttr::Unroll, state, /*Value=*/nullptr)};
  if (const auto *c = dir.getSingleClause<OMPPartialClause>())
    if (Expr *factor = c->getFactor())
      hints.push_back(LoopHintAttr::CreateImplicit(
          ctx, LoopHintAttr::UnrollCount, LoopHintAttr::Numeric, factor));
  if (cgf.emitStmt(dir.getAssociatedStmt(), /*useCurrentScope=*/false, hints)
          .failed())
    result = cir::failure();
}

void OpenMPEmitter::emitSplit(const OMPLoopTransformationDirective &split) {
  // Sema assigns to the variable of the first loop in the other ones.
  const Stmt *loop = dir.getAssociatedStmt()->IgnoreContainers();
  if (isa<CXXForRangeStmt>(loop))
    return nyi(loop->getBeginLoc(), "split range-based for");
  for (const Stmt *s : cast<CompoundStmt>(split.getTransformedStmt())->body()) {
    // The loops share the body and thus its variables.
    std::optional<CIRGenFunction::DeclMapTy> saved;
    if (isa<ForStmt>(s))
      saved = cgf.localDeclMap;
    emitStmt(s);
    if (saved)
      cgf.localDeclMap = std::move(*saved);
  }
}

void OpenMPEmitter::emitDirective() {
  // -fopenmp-simd keeps only the simd part of a construct.
  if (cgf.getLangOpts().OpenMPSimd) {
    allLeaves =
        allLeaves.take_back(allLeaves.back() == llvm::omp::OMPD_simd ? 1 : 0);
    if (allLeaves.empty() &&
        !isOpenMPLoopTransformationDirective(dir.getDirectiveKind())) {
      if (dir.hasAssociatedStmt() && dir.getAssociatedStmt())
        emitBody();
      return;
    }
  }
  switch (dir.getDirectiveKind()) {
  case llvm::omp::OMPD_barrier:
    return emitBarrier(cir::OmpBarrierKind::Explicit);
  case llvm::omp::OMPD_taskyield:
    cir::OmpTaskyieldOp::create(builder, loc);
    return;
  case llvm::omp::OMPD_flush:
    cir::OmpFlushOp::create(builder, loc);
    return;
  case llvm::omp::OMPD_atomic:
    return emitScope([&] { emitAtomic(); });
  case llvm::omp::OMPD_section:
    return emitBody();
  case llvm::omp::OMPD_scan:
    if (cgf.emitOMPScan)
      (*cgf.emitOMPScan)();
    else
      nyi(dir.getBeginLoc(), "directive scan here");
    return;
  case llvm::omp::OMPD_cancel:
  case llvm::omp::OMPD_cancellation_point:
    return emitCancel(getCancelRegion(&dir),
                      dir.getDirectiveKind() ==
                          llvm::omp::OMPD_cancellation_point);
  case llvm::omp::OMPD_depobj:
    return emitScope([&] { emitDepobj(); });
  case llvm::omp::OMPD_interop:
    return emitScope([&] { emitInterop(); });
  case llvm::omp::OMPD_ordered_standalone:
    return emitScope([&] { emitDoacross(); });
  case llvm::omp::OMPD_assume:
    return emitStmt(dir.getAssociatedStmt());
  case llvm::omp::OMPD_unroll:
    return emitUnroll();
  default:
    break;
  }
  if (const auto *transformation = dyn_cast<OMPLoopTransformationDirective>(
          static_cast<const Stmt *>(&dir)))
    return emitScope([&] {
      emitPreInits(transformation->getPreInits());
      if (dir.getDirectiveKind() == llvm::omp::OMPD_split)
        emitSplit(*transformation);
      else
        emitStmt(transformation->getTransformedStmt());
      if (const Stmt *finals = transformation->getFinals())
        emitStmt(finals);
    });
  if (!checkClauses())
    return;
  if (dir.getDirectiveKind() == llvm::omp::OMPD_taskwait)
    return emitScope([&] {
      Dependences dependences = emitDependences();
      cir::OmpTaskwaitOp::create(
          builder, loc, dir.getSingleClause<OMPNowaitClause>() != nullptr,
          dependences.array, dependences.count);
      freeDependences(dependences);
    });
  if (allLeaves.front() == llvm::omp::OMPD_target)
    return emitTarget();
  if (isOpenMPTargetDataManagementDirective(dir.getDirectiveKind()))
    return emitTargetData();

  bool hasPreInits = llvm::any_of(dir.clauses(), [](const OMPClause *c) {
    const auto *preInit = OMPClauseWithPreInit::get(c);
    return preInit && preInit->getPreInitStmt();
  });
  if (!hasPreInits)
    return emitLeaves(allLeaves);
  return emitScope([&] {
    emitClausePreInits();
    emitLeaves(allLeaves);
  });
}

cir::LogicalResult OpenMPEmitter::emit() {
  emitDirective();
  return result;
}

//===----------------------------------------------------------------------===//
// Offloading
//===----------------------------------------------------------------------===//

void OpenMPEmitter::emitKernelBody(ArrayRef<Address> args) {
  // The host has checked them before.
  if (cgf.getLangOpts().OpenMPIsTargetDevice && !checkClauses())
    return;
  const CapturedStmt &cs = *dir.getCapturedStmt(llvm::omp::OMPD_target);
  const ASTContext &ctx = cgm.getASTContext();
  DeclMapScope map(cgf);
  for (auto [capture, field, arg] :
       llvm::zip(cs.captures(), cs.getCapturedRecordDecl()->fields(), args)) {
    Address addr = arg;
    if (capture.capturesVariableArrayType()) {
      cgf.vlaSizeMap[field->getCapturedVLAType()->getSizeExpr()] =
          builder.createIntCast(builder.createLoad(loc, addr), cgf.sizeTy);
      continue;
    }
    if (capture.capturesThis()) {
      cgf.cxxThisValue = cgf.cxxabiThisValue = builder.createLoad(loc, addr);
      cgf.cxxThisAlignment = cgf.cxxabiThisAlignment =
          ctx.getTypeAlignInChars(field->getType()->getPointeeType());
      continue;
    }
    const VarDecl *vd = capture.getCapturedVar();
    cir::Type type = cgf.convertTypeForMem(vd->getType().getNonReferenceType());
    if (capture.capturesVariableByCopy())
      addr = addr.withElementType(builder, type);
    else
      addr =
          Address(builder.createPtrBitcast(builder.createLoad(loc, addr), type),
                  type, ctx.getDeclAlign(vd));
    map.set(vd, addr);
  }
  emitClausePreInits(/*inKernel=*/true);
  emitLeaves(allLeaves);
}

void CIRGen::emitOMPKernelBody(CIRGenFunction &cgf,
                               const OMPExecutableDirective &dir,
                               ArrayRef<Address> args) {
  OpenMPEmitter(cgf, dir).emitKernelBody(args);
}

cir::Value OpenMPEmitter::emitDevice() {
  const auto *c = dir.getSingleClause<OMPDeviceClause>();
  return c ? emitInt(c->getDevice(), cgf.sInt64Ty) : nullptr;
}

// Emits `body` in a task that has the dependences of the directive.
void OpenMPEmitter::emitInTask(bool isDeferred, Emitter body) {
  Dependences dependences = emitDependences();
  auto op = cir::OmpTaskOp::create(
      builder, loc, isDeferred ? cir::Value() : builder.getFalse(loc),
      /*final=*/{}, /*priority=*/{}, /*untied=*/false, /*mergeable=*/false,
      /*detach=*/{}, dependences.array, dependences.count);
  emitRegion(op.getBody(), /*outlined=*/true, body);
  freeDependences(dependences);
}

void OpenMPEmitter::emitTarget() {
  const LangOptions &langOpts = cgf.getLangOpts();
  if (langOpts.OpenMPIsTargetDevice)
    return emitBody();
  const OMPIfClause *ifClause = getIfClause(llvm::omp::OMPD_target);
  bool ifValue;
  bool isEntry =
      !langOpts.OMPTargetTriples.empty() &&
      !(ifClause &&
        cgf.constantFoldsToBool(ifClause->getCondition(), ifValue) && !ifValue);
  if (langOpts.OpenMPOffloadMandatory && !isEntry)
    cgm.getDiags().Report(dir.getBeginLoc(),
                          diag::err_missing_mandatory_offloading);

  bool hasTeams = llvm::is_contained(allLeaves, llvm::omp::OMPD_teams);
  const auto *limit = dir.getSingleClause<OMPThreadLimitClause>();
  bool limitsTask = limit && !hasTeams && langOpts.OpenMP >= 51;
  bool isDeferred = dir.getSingleClause<OMPNowaitClause>() != nullptr;
  bool needsTask =
      isDeferred || limitsTask || dir.hasClausesOfKind<OMPDependClause>();
  if (!isEntry && !needsTask)
    return emitScope([&] {
      emitClausePreInits();
      emitLeaves(allLeaves);
    });

  const Decl *parent = cgf.curFuncDecl ? cgf.curFuncDecl : cgf.curCodeDecl;
  const auto *parentFn = dyn_cast_or_null<FunctionDecl>(parent);
  cir::FuncOp kernel = cgm.emitOMPKernel(
      dir,
      parentFn ? cgm.getOMPKernelParentName(parentFn)
               : cir::cast<cir::FuncOp>(cgf.curFn).getSymName().str(),
      isEntry);

  const CapturedStmt &cs = *dir.getCapturedStmt(llvm::omp::OMPD_target);
  // The memory of a firstprivate variable is only copied by the launch.
  if (isDeferred)
    for (const auto *c : dir.getClausesOfKind<OMPFirstprivateClause>())
      for (const Expr *e : c->varlist())
        if (llvm::any_of(cs.captures(), [&](const auto &capture) {
              return capture.capturesVariable() &&
                     capture.getCapturedVar()->getCanonicalDecl() ==
                         cast<DeclRefExpr>(e)->getDecl()->getCanonicalDecl();
            }))
          isDeferred = false;

  emitScope([&] {
    emitClausePreInits();
    // The device also needs the clauses of `teams` in the region.
    std::optional<OpenMPEmitter> nested;
    OpenMPEmitter *teams = hasTeams ? this : nullptr;
    const OMPExecutableDirective *child = getOMPNestedDirective(dir);
    if (child && isOpenMPTeamsDirective(child->getDirectiveKind())) {
      nested.emplace(cgf, *child);
      nested->emitClausePreInits();
      teams = &*nested;
      if (const auto *c = child->getSingleClause<OMPThreadLimitClause>())
        limit = c;
    }

    OMPMaps maps = emitOMPKernelMaps(cgf, dir);
    cir::Value ifCond = isEntry ? emitIfClause(llvm::omp::OMPD_target)
                                : cir::Value(builder.getFalse(loc));
    cir::Value device = emitDevice(), numTeams, numThreads, numIterations;
    if (teams) {
      const auto *c = teams->dir.getSingleClause<OMPNumTeamsClause>();
      numTeams = c ? emitInt32(c->getNumTeams().front())
                   : cir::Value(builder.getSInt32(0, loc));
    } else if (allLeaves.size() > 1 || child) {
      numTeams = builder.getSInt32(1, loc);
    }
    if (limit)
      numThreads = emitInt32(limit->getThreadLimit().front());
    if (const auto *c = dir.getSingleClause<OMPNumThreadsClause>()) {
      cir::Value n = emitInt32(c->getNumThreads().front());
      numThreads = numThreads ? builder.createSelect(
                                    loc,
                                    builder.createCompare(
                                        loc, cir::CmpOpKind::lt, n, numThreads),
                                    n, numThreads)
                              : n;
    }
    if (isEntry && hasTeams && isa<OMPLoopDirective>(dir))
      numIterations = builder.createIntCast(emitNumIterations(), cgf.sInt64Ty);

    auto launch = [&] {
      if (limitsTask)
        callRuntime("__kmpc_set_thread_limit", builder.getVoidTy(),
                    {getNull(), emitThreadId(), numThreads});
      cir::OmpTargetOp::create(
          builder, loc, cir::SymbolRefAttr::get(kernel.getSymNameAttr()),
          ifCond, numTeams, numThreads, numIterations, isDeferred, device,
          maps.bases, maps.pointers, maps.sizes,
          builder.getDenseI64ArrayAttr(maps.types), maps.getMappers(builder));
    };
    if (needsTask)
      emitInTask(isDeferred, launch);
    else
      launch();
  });
}

void OpenMPEmitter::emitTargetData() {
  const LangOptions &langOpts = cgf.getLangOpts();
  Directive kind = dir.getDirectiveKind();
  bool hasRegion = kind == llvm::omp::OMPD_target_data;
  if (langOpts.OpenMPIsTargetDevice || langOpts.OMPTargetTriples.empty()) {
    if (hasRegion)
      emitScope([&] {
        emitClausePreInits();
        // The region names members of `this` through captured variables.
        DeclMapScope map(cgf);
        auto emitMembers = [&](const auto *c) {
          for (const Expr *e : c->varlist())
            if (const auto *ref = dyn_cast<DeclRefExpr>(getOMPSectionBase(e)))
              if (const auto *vd =
                      dyn_cast<OMPCapturedExprDecl>(ref->getDecl());
                  vd && !cgf.localDeclMap.count(vd))
                map.emit(vd);
        };
        llvm::for_each(dir.getClausesOfKind<OMPUseDevicePtrClause>(),
                       emitMembers);
        llvm::for_each(dir.getClausesOfKind<OMPUseDeviceAddrClause>(),
                       emitMembers);
        emitBody();
      });
    return;
  }

  emitScope([&] {
    emitClausePreInits();
    OMPMaps maps = emitOMPDataMaps(cgf, dir);
    cir::Value ifCond = emitIfClause(kind), device = emitDevice();
    auto countReturned = [](ArrayRef<int64_t> types) {
      return llvm::count_if(types, [](int64_t type) {
        return type & static_cast<int64_t>(MapFlags::OMP_MAP_RETURN_PARAM);
      });
    };
    auto emitOp = [&](cir::OmpDataKind kind) {
      // The data must be present only at the start of the region.
      if (hasRegion && kind == cir::OmpDataKind::End)
        for (int64_t &type : maps.types)
          type &= ~static_cast<int64_t>(MapFlags::OMP_MAP_PRESENT);
      SmallVector<cir::Type> results(countReturned(maps.types),
                                     builder.getVoidPtrTy());
      return cir::OmpTargetDataOp::create(
          builder, loc, results, kind, device, maps.bases, maps.pointers,
          maps.sizes, builder.getDenseI64ArrayAttr(maps.types),
          maps.getMappers(builder));
    };
    if (!hasRegion) {
      cir::OmpDataKind dataKind =
          kind == llvm::omp::OMPD_target_update       ? cir::OmpDataKind::Update
          : kind == llvm::omp::OMPD_target_enter_data ? cir::OmpDataKind::Begin
                                                      : cir::OmpDataKind::End;
      bool isDeferred = dir.getSingleClause<OMPNowaitClause>() != nullptr;
      if (isDeferred || dir.hasClausesOfKind<OMPDependClause>())
        emitInTask(isDeferred,
                   [&] { emitIf(ifCond, [&] { emitOp(dataKind); }); });
      else
        emitIf(ifCond, [&] { emitOp(dataKind); });
      return;
    }

    // Without the mapping, the device address is that of the host.
    SmallVector<Address> addrs;
    for (const OMPMaps::DeviceVar &var : maps.deviceVars) {
      addrs.push_back(
          cgf.createTempAlloca(builder.getVoidPtrTy(), cgf.getPointerAlign(),
                               loc, "device." + var.vd->getName().str()));
      builder.createStore(loc, maps.bases[var.entry], addrs.back());
    }
    emitIf(ifCond, [&] {
      cir::OmpTargetDataOp op = emitOp(cir::OmpDataKind::Begin);
      for (auto [var, addr] : llvm::zip(maps.deviceVars, addrs)) {
        unsigned index =
            countReturned(ArrayRef(maps.types).take_front(var.entry));
        builder.createStore(loc, op.getDevicePointers()[index], addr);
      }
    });
    {
      DeclMapScope map(cgf);
      for (auto [var, addr] : llvm::zip(maps.deviceVars, addrs)) {
        QualType type = var.vd->getType().getNonReferenceType();
        cir::Type memType = cgf.convertTypeForMem(type);
        map.set(var.vd,
                var.isPointer
                    ? addr.withElementType(builder, memType)
                    : Address(builder.createPtrBitcast(
                                  builder.createLoad(loc, addr), memType),
                              memType,
                              cgm.getASTContext().getDeclAlign(var.vd)));
      }
      emitBody();
    }
    emitIf(ifCond, [&] { emitOp(cir::OmpDataKind::End); });
  });
}

cir::LogicalResult
CIRGenFunction::emitOMPDirective(const OMPExecutableDirective &s) {
  return OpenMPEmitter(*this, s).emit();
}

//===----------------------------------------------------------------------===//
// Loops
//===----------------------------------------------------------------------===//

// Emits what the directive has to evaluate before the loop. Sema has described
// the collapsed loops as one loop.
cir::Value OpenMPEmitter::emitNumIterations() {
  const OMPLoopDirective &loop = getLoop();
  {
    DeclMapScope map(cgf);
    unsigned numLoops = loop.getLoopsNumber(), numBounds = numLoops;
    if (const auto *c = loop.getSingleClause<OMPOrderedClause>())
      numBounds =
          std::max<unsigned>(numBounds, c->getLoopNumIterations().size());
    // The body declares the variables of the loops that only `ordered` counts.
    SmallVector<const VarDecl *> bodyVars;
    OMPLoopBasedDirective::doForAllLoops(
        loop.getRawStmt(),
        /*TryImperfectlyNestedLoops=*/true, numBounds,
        [&](unsigned i, const Stmt *s) {
          const auto *range = dyn_cast<CXXForRangeStmt>(s);
          if (!range)
            return false;
          for (const Stmt *part : std::initializer_list<const Stmt *>{
                   range->getInit(), range->getRangeStmt(),
                   range->getBeginStmt(), range->getEndStmt()}) {
            if (!part)
              continue;
            emitStmt(part);
            if (const auto *decls = dyn_cast<DeclStmt>(part);
                decls && i >= numLoops)
              for (const Decl *d : decls->decls())
                if (const auto *vd = dyn_cast<VarDecl>(d))
                  bodyVars.push_back(vd);
          }
          return false;
        });
    for (const Expr *counter : loop.counters()) {
      const VarDecl *vd = getVar(counter);
      map.set(vd, cgf.createMemTemp(vd->getType().getNonReferenceType(), loc));
    }
    emitPreInits(loop.getPreInits());
    for (const VarDecl *vd : bodyVars)
      cgf.localDeclMap.erase(vd);
  }

  DeclMapScope counts(cgf);
  QualType ivType = loop.getIterationVariable()->getType();
  cir::Type type = builder.getUIntNTy(cgm.getASTContext().getTypeSize(ivType));
  cir::Value zero = builder.getConstInt(loc, type, 0);
  const Expr *precondition = loop.getPreCond();
  bool isConstant;
  llvm::APSInt value;
  isConstant = cgf.constantFoldsToSimpleInteger(precondition, value);
  if (isConstant && value.isZero())
    return zero;
  // Only the number of the last iteration is known for every directive.
  if (const auto *e = dyn_cast<DeclRefExpr>(loop.getLastIteration())) {
    counts.emitUninitialized(cast<VarDecl>(e->getDecl()));
    cgf.emitIgnoredExpr(loop.getCalcLastIteration());
  }
  cir::Value n = builder.createAdd(loc, emitInt(loop.getLastIteration(), type),
                                   builder.getConstInt(loc, type, 1));
  if (isConstant)
    return n;

  {
    DeclMapScope map(cgf);
    CIRGenFunction::RunCleanupsScope scope(cgf);
    emitPrivateCounters(map, /*originals=*/nullptr);
    for (const Expr *init : loop.inits())
      cgf.emitIgnoredExpr(init);
  }
  DeclMapScope map(cgf);
  for (const Expr *counter : loop.dependent_counters())
    if (counter) {
      const VarDecl *vd = getVar(counter);
      map.set(vd, cgf.createMemTemp(vd->getType().getNonReferenceType(), loc));
    }
  for (const Expr *init : loop.dependent_inits())
    if (init)
      cgf.emitIgnoredExpr(init);
  return builder.createSelect(loc, cgf.evaluateExprAsBool(precondition), n,
                              zero);
}

void OpenMPEmitter::emitPrivateCounters(
    DeclMapScope &map, llvm::DenseMap<const VarDecl *, Address> *originals) {
  const OMPLoopDirective &loop = getLoop();
  for (auto [counter, copy] :
       llvm::zip(loop.counters(), loop.private_counters())) {
    const VarDecl *vd = getVar(counter)->getCanonicalDecl();
    const VarDecl *copyVar = getVar(copy);
    // The counter of a `for` with a declaration has no original variable.
    bool hasOriginal = cgf.localDeclMap.count(vd) || vd->hasGlobalStorage() ||
                       cgf.lambdaCaptureFields.count(vd);
    Address original =
        hasOriginal ? cgf.emitOMPListItem(counter) : Address::invalid();
    if (originals && hasOriginal)
      originals->try_emplace(vd, original);
    Address addr = map.emitUninitialized(copyVar);
    map.set(vd, addr);
    map.set(copyVar, hasOriginal ? original : addr);
  }
  // `ordered(n)` may name counters of loops in the body.
  if (const auto *c = dir.getSingleClause<OMPOrderedClause>())
    for (unsigned i = loop.getLoopsNumber(),
                  n = c->getLoopNumIterations().size();
         i < n; ++i) {
      const auto *counter = cast<DeclRefExpr>(c->getLoopCounter(i));
      if (counter->refersToEnclosingVariableOrCapture()) {
        const VarDecl *vd = getVar(counter)->getCanonicalDecl();
        map.set(vd, cgf.createMemTemp(vd->getType().getNonReferenceType(), loc,
                                      vd->getName()));
      }
    }
}

void OpenMPEmitter::emitLinearInit(PrivateVars &vars) {
  const OMPLoopDirective &loop = getLoop();
  llvm::SmallPtrSet<const VarDecl *, 4> counters;
  for (const Expr *counter : loop.counters())
    counters.insert(getVar(counter)->getCanonicalDecl());
  for (const auto *c : dir.getClausesOfKind<OMPLinearClause>()) {
    for (const Expr *init : c->inits())
      vars.map.emit(getVar(init));
    if (const auto *step = cast_or_null<BinaryOperator>(c->getCalcStep())) {
      vars.map.emit(getVar(step->getLHS()));
      cgf.emitIgnoredExpr(step);
    }
    for (auto [e, copy] : llvm::zip(c->varlist(), c->privates())) {
      const VarDecl *vd = getVar(e)->getCanonicalDecl();
      vars.needsBarrier = true;
      vars.originals.try_emplace(vd, cgf.emitOMPListItem(e));
      Address addr = vars.map.emit(getVar(copy));
      if (!counters.contains(vd))
        vars.map.set(vd, addr);
    }
  }
}

// Emits the private variables of a loop, the loop with `emitLoopOp`, and what
// follows the last iteration.
void OpenMPEmitter::emitLoopWithPrivateVars(
    const Loop &loop, llvm::function_ref<void(Address isLast)> emitLoopOp) {
  const auto *ld = dyn_cast<OMPLoopDirective>(&dir);
  bool sharesIterations = loop.kind != cir::OmpLoopKind::Simd;
  PrivateVars vars(cgf);
  for (const auto *c : dir.getClausesOfKind<OMPLastprivateClause>())
    for (auto [e, copy] : llvm::zip(c->varlist(), c->private_copies()))
      if (!copy && isa<VarDecl>(cast<DeclRefExpr>(e)->getDecl()))
        vars.originals.try_emplace(getVar(e)->getCanonicalDecl(),
                                   cgf.emitOMPListItem(e));
  if (ld && loop.kind != cir::OmpLoopKind::Distribute)
    emitLinearInit(vars);
  emitPrivateVars(vars);
  if (vars.needsBarrier && loop.kind == cir::OmpLoopKind::For)
    emitBarrier(cir::OmpBarrierKind::Implicit);
  if (ld)
    emitPrivateCounters(vars.map, &vars.originals);

  // After `simd`, a counter from outside of the loop has its final value.
  SmallVector<std::pair<const VarDecl *, const Expr *>> finals;
  if (ld && loop.simd)
    for (auto [counter, final] : llvm::zip(ld->counters(), ld->finals()))
      finals.push_back({getVar(counter)->getCanonicalDecl(), final});
  if (ld && loop.kind != cir::OmpLoopKind::Distribute)
    for (const auto *c : dir.getClausesOfKind<OMPLinearClause>())
      for (auto [e, final] : llvm::zip(c->varlist(), c->finals()))
        finals.push_back({getVar(e)->getCanonicalDecl(), final});
  llvm::erase_if(finals,
                 [&](auto &p) { return !vars.originals.count(p.first); });

  bool needsLast = !finals.empty() || !vars.lastprivates.empty();
  Address isLast = Address::invalid();
  if (needsLast && sharesIterations)
    isLast = cgf.createTempAlloca(builder.getBoolTy(), CharUnits::One(), loc,
                                  "omp.is_last");
  emitLoopOp(isLast);
  emitReductions(vars);
  if (!needsLast)
    return;
  cir::Value cond =
      sharesIterations
          ? builder.createFlagLoad(loc, isLast.getPointer()).getResult()
          : builder.createCompare(
                loc, cir::CmpOpKind::ne, loop.numIterations,
                builder.getConstInt(loc, loop.numIterations.getType(builder),
                                    0));
  if (loop.isLast)
    cond = builder.createLogicalAnd(loc, cond, loop.isLast);
  emitIf(cond, [&] {
    emitLastprivates(vars, ld);
    for (auto [vd, final] : finals) {
      DeclMapScope map(cgf);
      map.set(vd, vars.originals.find(vd)->second);
      cgf.emitIgnoredExpr(final);
    }
  });
}

static cir::OmpSchedule getSchedule(OpenMPScheduleClauseKind kind) {
  switch (kind) {
  case OMPC_SCHEDULE_static:
    return cir::OmpSchedule::Static;
  case OMPC_SCHEDULE_dynamic:
    return cir::OmpSchedule::Dynamic;
  case OMPC_SCHEDULE_guided:
    return cir::OmpSchedule::Guided;
  case OMPC_SCHEDULE_auto:
    return cir::OmpSchedule::Auto;
  case OMPC_SCHEDULE_runtime:
    return cir::OmpSchedule::Runtime;
  case OMPC_SCHEDULE_unknown:
    return cir::OmpSchedule::Default;
  }
  llvm_unreachable("unknown schedule");
}

// The original variables have the sum of the iterations that are done.
void OpenMPEmitter::emitScanIteration(cir::Value iv, bool ordered) {
  auto inOrder = [&](Emitter body) {
    if (!ordered)
      return body();
    auto op = cir::OmpOrderedOp::create(builder, loc, /*simd=*/false);
    emitRegion(op.getBody(), /*outlined=*/false, body);
  };
  auto accumulate = [&] {
    for (const Reduction &r : scanReductions)
      emitCombiner(cgf, r, r.original, r.copy, loc);
  };
  auto load = [&] {
    for (const Reduction &r : scanReductions)
      emitAssign(cgf, r.type, r.copy, r.original, r.lhs, r.rhs, r.assign, loc);
  };
  auto reset = [&] {
    for (const Reduction &r : scanReductions)
      emitReductionCopy(cgf, r, r.copy, r.original, loc);
  };
  auto emit = [&](llvm::function_ref<void()> scan) {
    llvm::SaveAndRestore<const llvm::function_ref<void()> *> current(
        cgf.emitOMPScan, &scan);
    emitIteration(iv);
  };
  bool isExclusive = contains(dir.getAssociatedStmt(), [](const Stmt *s) {
    const auto *scan = dyn_cast<OMPScanDirective>(s);
    return scan && scan->hasClausesOfKind<OMPExclusiveClause>();
  });
  if (isExclusive)
    return inOrder([&] {
      load();
      emit(reset);
      accumulate();
    });
  reset();
  emit([&] {
    inOrder([&] {
      accumulate();
      load();
    });
  });
}

void OpenMPEmitter::emitLoop(const Loop &loop) {
  cir::Type type = loop.numIterations.getType(builder);
  auto schedule = cir::OmpSchedule::Default;
  cir::Value chunk;
  bool monotonic = false, nonmonotonic = false, ordered = false;
  bool isDoacross = false;
  if (loop.kind == cir::OmpLoopKind::Distribute) {
    if (const auto *c = dir.getSingleClause<OMPDistScheduleClause>())
      if (c->getChunkSize())
        chunk = emitInt(c->getChunkSize(), type);
  } else if (loop.kind == cir::OmpLoopKind::For) {
    if (const auto *c = dir.getSingleClause<OMPScheduleClause>()) {
      schedule = getSchedule(c->getScheduleKind());
      if (c->getChunkSize())
        chunk = emitInt(c->getChunkSize(), type);
      for (OpenMPScheduleClauseModifier modifier :
           {c->getFirstScheduleModifier(), c->getSecondScheduleModifier()}) {
        monotonic |= modifier == OMPC_SCHEDULE_MODIFIER_monotonic;
        nonmonotonic |= modifier == OMPC_SCHEDULE_MODIFIER_nonmonotonic;
      }
    }
    if (const auto *c = dir.getSingleClause<OMPOrderedClause>()) {
      isDoacross = c->getNumForLoops();
      ordered = !isDoacross;
    }
  }
  if (isDoacross)
    emitDoacrossInit();

  bool simd = loop.simd;
  std::optional<uint64_t> simdlen, safelen;
  if (simd) {
    auto getLength = [&](const Expr *e) {
      return e->EvaluateKnownConstInt(cgm.getASTContext()).getZExtValue();
    };
    if (const auto *c = dir.getSingleClause<OMPSimdlenClause>())
      simdlen = getLength(c->getSimdlen());
    if (const auto *c = dir.getSingleClause<OMPSafelenClause>())
      safelen = getLength(c->getSafelen());
    // The iterations may depend on each other.
    if (getIfClause(llvm::omp::OMPD_simd) ||
        contains(dir.getAssociatedStmt(), [](const Stmt *s) {
          return isa<OMPOrderedBlockAssocDirective>(s);
        })) {
      simdlen = {};
      safelen = 1;
    }
  }

  auto emitBody = [&](cir::Value i) {
    if (loop.offset)
      i = builder.createAdd(loc, i, loop.offset);
    if (scanReductions.empty())
      emitIteration(i);
    else
      emitScanIteration(i, loop.kind == cir::OmpLoopKind::For);
  };
  emitLoopWithPrivateVars(loop, [&](Address isLast) {
    if (loop.kind == cir::OmpLoopKind::Simd && !simd)
      return emitFor(loop.numIterations, emitBody);
    if (!scanReductions.empty()) {
      safelen = simd ? 1 : safelen;
      if (loop.kind == cir::OmpLoopKind::For) {
        schedule = cir::OmpSchedule::Static;
        chunk = builder.getConstInt(loc, type, 1);
        ordered = true;
      }
    }
    Address cancelled = Address::invalid();
    if (loop.kind == cir::OmpLoopKind::For)
      cancelled = createCancelFlag(llvm::omp::OMPD_for);
    auto op = cir::OmpLoopOp::create(
        builder, loc, loop.kind, loop.numIterations, schedule, chunk, monotonic,
        nonmonotonic, ordered, simd && loop.kind != cir::OmpLoopKind::Simd,
        simdlen, safelen, isLast.isValid() ? isLast.getPointer() : nullptr);
    cir::Value iv = addArgument(op.getBody(), type);
    emitRegion(op.getBody(), /*outlined=*/false, [&] {
      if (loop.kind == cir::OmpLoopKind::For)
        emitCancellable(llvm::omp::OMPD_for, cancelled, [&] { emitBody(iv); });
      else
        emitBody(iv);
    });
  });
  if (isDoacross)
    callRuntime("__kmpc_doacross_fini", nullptr, {getNull(), emitThreadId()});
}

void OpenMPEmitter::emitIteration(cir::Value iv) {
  const OMPLoopDirective &loop = getLoop();
  DeclMapScope map(cgf);
  Address ivAddr = map.emitUninitialized(getVar(loop.getIterationVariable()));
  builder.createStore(loc, builder.createIntCast(iv, ivAddr.getElementType()),
                      ivAddr);
  for (const Expr *update : loop.updates())
    cgf.emitIgnoredExpr(update);
  if (!llvm::is_contained(allLeaves, llvm::omp::OMPD_distribute))
    for (const auto *c : dir.getClausesOfKind<OMPLinearClause>())
      for (const Expr *update : c->updates())
        cgf.emitIgnoredExpr(update);
  // A nest that is not rectangular may have no iteration with this number.
  for (const Expr *cond : loop.finals_conditions())
    if (cond)
      emitIf(builder.createNot(cgf.evaluateExprAsBool(cond)),
             [&] { builder.createContinue(loc); });
  const Stmt *body = loop.getRawStmt()->IgnoreContainers();
  emitLoopNest(body,
               OMPLoopBasedDirective::tryToFindNextInnerLoop(
                   body, /*TryImperfectlyNestedLoops=*/true),
               0);
}

// Emits `s` without the headers of the loops that the directive has collapsed.
void OpenMPEmitter::emitLoopNest(const Stmt *s, const Stmt *nextLoop,
                                 unsigned level) {
  const Stmt *simplified = s->IgnoreContainers();
  if (const auto *compound = dyn_cast<CompoundStmt>(simplified)) {
    CIRGenFunction::RunCleanupsScope scope(cgf);
    for (const Stmt *child : compound->body())
      emitLoopNest(child, nextLoop, level);
    return;
  }
  if (simplified != OMPLoopBasedDirective::ignoreIntraTileHint(nextLoop))
    return emitStmt(s, /*useCurrentScope=*/false);

  if (const auto *transformation =
          dyn_cast<OMPLoopTransformationDirective>(simplified))
    simplified = transformation->getTransformedStmt();
  if (const auto *canonical = dyn_cast<OMPCanonicalLoop>(simplified))
    simplified = canonical->getLoopStmt();
  const Stmt *body;
  if (const auto *range = dyn_cast<CXXForRangeStmt>(simplified)) {
    emitStmt(range->getLoopVarStmt());
    body = range->getBody();
  } else {
    body = cast<ForStmt>(simplified)->getBody();
  }
  if (level + 1 == getLoop().getLoopsNumber())
    return emitStmt(body, /*useCurrentScope=*/false);
  emitLoopNest(body,
               OMPLoopBasedDirective::tryToFindNextInnerLoop(
                   body, /*TryImperfectlyNestedLoops=*/true),
               level + 1);
}

// `leaves` starts with the first one that shares the iterations.
void OpenMPEmitter::emitLoopConstruct(ArrayRef<Directive> leaves) {
  bool simd = leaves.back() == llvm::omp::OMPD_simd;
  bool shares = leaves.front() != llvm::omp::OMPD_simd;
  cir::OmpLoopKind kind = cir::OmpLoopKind::Simd;
  if (leaves.front() == llvm::omp::OMPD_loop) {
    // Sema adds the clause unless the construct is a combined one.
    OpenMPBindClauseKind bind =
        llvm::is_contained(allLeaves, llvm::omp::OMPD_parallel)
            ? OMPC_BIND_parallel
            : OMPC_BIND_teams;
    if (const auto *c = dir.getSingleClause<OMPBindClause>())
      bind = c->getBindKind();
    if (bind == OMPC_BIND_parallel)
      kind = cir::OmpLoopKind::For;
    else if (bind == OMPC_BIND_teams)
      kind = cir::OmpLoopKind::Distribute;
    simd = bind == OMPC_BIND_thread;
  } else if (shares) {
    kind = leaves.front() == llvm::omp::OMPD_for ? cir::OmpLoopKind::For
                                                 : cir::OmpLoopKind::Distribute;
  }

  if (llvm::is_contained(leaves, llvm::omp::OMPD_parallel))
    return emitScope([&] { emitDistributeParallelFor(simd); });
  emitScope([&] { emitLoop({kind, emitNumIterations(), simd}); });
  if (kind == cir::OmpLoopKind::For)
    emitImplicitBarrier(cir::OmpBarrierKind::For);
}

// Shares the iterations among the threads of all teams. The runtime does it in
// one step if the schedules are the default ones. Otherwise, the teams share
// chunks and start a parallel region for each of them.
void OpenMPEmitter::emitDistributeParallelFor(bool simd) {
  cir::Value n = emitNumIterations();
  const auto *distSchedule = dir.getSingleClause<OMPDistScheduleClause>();
  cir::Type type = n.getType(builder);
  cir::Value one = builder.getConstInt(loc, type, 1);
  // The numerator is not 0 where it matters.
  auto divideCeil = [&](cir::Value a, cir::Value b) {
    cir::Value quotient = builder.createDiv(loc, a, b);
    cir::Value remainder = builder.createRem(loc, a, b);
    cir::Value isExact = builder.createCompare(
        loc, cir::CmpOpKind::eq, remainder, builder.getConstInt(loc, type, 0));
    return builder.createSelect(loc, isExact, quotient,
                                builder.createAdd(loc, quotient, one));
  };
  cir::Value chunk, distChunk;
  if (distSchedule && distSchedule->getChunkSize()) {
    chunk = emitInt(distSchedule->getChunkSize(), type);
    distChunk = one;
  } else {
    cir::FuncOp getNumTeams = cgm.createRuntimeFunction(
        builder.getFuncType({}, cgf.sInt32Ty), "omp_get_num_teams");
    cir::CallOp numTeams = builder.createCallOp(loc, getNumTeams, {});
    numTeams->setAttr(cir::AttrName::NoThrow);
    chunk = divideCeil(n, builder.createIntCast(numTeams.getResult(), type));
    chunk = builder.createMax(loc, chunk, one);
  }
  cir::Value numChunks = divideCeil(n, chunk);
  auto op = cir::OmpLoopOp::create(
      builder, loc, cir::OmpLoopKind::Distribute, numChunks,
      cir::OmpSchedule::Default, distChunk, /*monotonic=*/false,
      /*nonmonotonic=*/false, /*ordered=*/false, /*simd=*/false,
      /*simdlen=*/{}, /*safelen=*/{}, /*last=*/nullptr);
  cir::Value i = addArgument(op.getBody(), type);
  emitRegion(op.getBody(), /*outlined=*/false, [&] {
    cir::Value offset = builder.createMul(loc, i, chunk);
    cir::Value size =
        builder.createMin(loc, chunk, builder.createSub(loc, n, offset));
    cir::Value isLast = builder.createCompare(
        loc, cir::CmpOpKind::eq, builder.createAdd(loc, i, one), numChunks);
    emitParallel(
        [&] { emitLoop({cir::OmpLoopKind::For, size, simd, offset, isLast}); });
  });
}

//===----------------------------------------------------------------------===//
// Tasks
//===----------------------------------------------------------------------===//

// Generates a task that runs `body` with the variables of the construct. The
// task may run after this function has returned.
void OpenMPEmitter::emitTaskRegion(const TaskOptions &options, Emitter body) {
  struct Copy {
    const VarDecl *var;
    QualType type;
    cir::Value scalar;
    Address heap;
  };
  SmallVector<Copy> copies;
  llvm::SmallPtrSet<const VarDecl *, 8> copied;
  // The body gets it from the runtime.
  bool usesEvent = false;
  if (options.event) {
    const VarDecl *vd = getVar(options.event)->getCanonicalDecl();
    copied.insert(vd);
    // Sema lists the uses in the body as well as the operand of `detach`.
    for (const auto *c : dir.getClausesOfKind<OMPFirstprivateClause>())
      usesEvent |= llvm::any_of(c->varlist(), [&](const Expr *e) {
        const auto *ref = cast<DeclRefExpr>(e);
        return ref->refersToEnclosingVariableOrCapture() &&
               ref->getDecl()->getCanonicalDecl() == vd;
      });
  }
  // The runtime finds the task group.
  for (const auto *c : dir.getClausesOfKind<OMPInReductionClause>())
    for (const Expr *e : c->taskgroup_descriptors())
      if (e)
        copied.insert(getVar(e)->getCanonicalDecl());
  for (const auto *c : dir.getClausesOfKind<OMPFirstprivateClause>())
    for (auto [e, copy, init] :
         llvm::zip(c->varlist(), c->private_copies(), c->inits())) {
      const VarDecl *vd = getListVar(e);
      if (!vd || !copied.insert(vd).second ||
          (!cgf.localDeclMap.count(vd) &&
           cgf.tryEmitAsConstant(cast<DeclRefExpr>(e))))
        continue;
      QualType type = getVar(copy)->getType();
      if (type->isVariablyModifiedType()) {
        nyi(e->getExprLoc(), "firstprivate variable length array in a task");
        continue;
      }
      Address original = cgf.emitOMPListItem(e);
      if (CIRGenFunction::hasScalarEvaluationKind(type)) {
        cir::Value value = cgf.emitLoadOfScalar(
            cgf.makeAddrLValue(original, type), e->getExprLoc());
        copies.push_back({vd, type, value, Address::invalid()});
        continue;
      }
      cir::Type cirType = cgf.convertTypeForMem(type);
      cir::Value memory = callRuntime(
          "malloc", builder.getVoidPtrTy(),
          {getSize(cgf.getContext().getTypeSizeInChars(type).getQuantity())});
      Address heap(builder.createPtrBitcast(memory, cirType), cirType,
                   cgf.getContext().getTypeAlignInChars(type));
      emitCopyInit(cgf, getVar(copy), getVar(init), heap, original, loc);
      copies.push_back({vd, type, nullptr, heap});
    }

  // The task cannot use the references and closures of this function.
  SmallVector<std::pair<const VarDecl *, Address>> shared;
  for (const CapturedStmt::Capture &capture :
       dir.getInnermostCapturedStmt()->captures()) {
    if (!capture.capturesVariable() && !capture.capturesVariableByCopy())
      continue;
    VarDecl *vd = capture.getCapturedVar();
    if (copied.contains(vd->getCanonicalDecl()) || vd->hasGlobalStorage() ||
        (cgf.localDeclMap.count(vd) && !vd->getType()->isReferenceType()))
      continue;
    DeclRefExpr ref(cgf.getContext(), vd,
                    /*RefersToEnclosingVariableOrCapture=*/true,
                    vd->getType().getNonReferenceType(), VK_LValue,
                    capture.getLocation());
    if (cgf.localDeclMap.count(vd) || !cgf.tryEmitAsConstant(&ref))
      shared.push_back({vd, cgf.emitOMPListItem(&ref)});
  }

  Address event = Address::invalid();
  if (options.event)
    event = cgf.emitOMPListItem(options.event);
  auto op = cir::OmpTaskOp::create(
      builder, loc, options.ifCond, options.final, options.priority,
      options.untied, options.mergeable,
      options.event ? event.getPointer() : nullptr, options.dependences.array,
      options.dependences.count);
  emitRegion(op.getBody(), /*outlined=*/true, [&] {
    DeclMapScope map(cgf);
    for (auto [vd, addr] : shared)
      map.set(vd, addr);
    // An event that is already fulfilled must not be created again.
    if (usesEvent) {
      cir::Value handle =
          cir::OmpTaskEventOp::create(builder, loc, builder.getVoidPtrTy());
      Address copy =
          cgf.createMemTemp(options.event->getType(), loc, "omp.event");
      builder.createStore(
          loc, builder.createPtrToInt(handle, copy.getElementType()), copy);
      map.set(getVar(options.event), copy);
    }
    for (const Copy &copy : copies) {
      Address addr = copy.heap;
      if (copy.scalar) {
        addr = cgf.createMemTemp(copy.type, loc, copy.var->getName());
        cgf.emitStoreOfScalar(copy.scalar, cgf.makeAddrLValue(addr, copy.type),
                              /*isInit=*/true);
      }
      map.set(copy.var, addr);
    }
    body();
    for (const Copy &copy : copies) {
      if (copy.scalar)
        continue;
      if (QualType::DestructionKind kind = copy.type.isDestructedType())
        cgf.emitDestroy(copy.heap, copy.type, cgf.getDestroyer(kind));
      callRuntime("free", nullptr, {copy.heap.getPointer()});
    }
  });
}

OpenMPEmitter::TaskOptions OpenMPEmitter::emitTaskOptions() {
  TaskOptions options;
  options.ifCond =
      emitIfClause(llvm::is_contained(allLeaves, llvm::omp::OMPD_taskloop)
                       ? llvm::omp::OMPD_taskloop
                       : allLeaves.front());
  if (const auto *c = dir.getSingleClause<OMPFinalClause>())
    options.final = cgf.evaluateExprAsBool(c->getCondition());
  if (const auto *c = dir.getSingleClause<OMPPriorityClause>())
    options.priority = emitInt32(c->getPriority());
  options.untied = dir.getSingleClause<OMPUntiedClause>() != nullptr;
  options.mergeable = dir.getSingleClause<OMPMergeableClause>() != nullptr;
  options.dependences = emitDependences();
  if (const auto *c = dir.getSingleClause<OMPDetachClause>())
    options.event = c->getEventHandler();
  return options;
}

void OpenMPEmitter::emitTask() {
  TaskOptions options = emitTaskOptions();
  emitTaskRegion(options, [&] {
    PrivateVars vars(cgf);
    emitPrivateVars(vars);
    emitInReductions<OMPInReductionClause>(vars.map);
    emitCancellable(llvm::omp::OMPD_taskgroup, Address::invalid(),
                    [&] { emitBody(); });
  });
  freeDependences(options.dependences);
}

void OpenMPEmitter::emitTaskgroup(Emitter body) {
  auto op = cir::OmpTaskgroupOp::create(builder, loc);
  emitRegion(op.getBody(), /*outlined=*/false, [&] {
    SmallVector<Reduction> reductions =
        dir.getDirectiveKind() == llvm::omp::OMPD_taskgroup
            ? getReductions<OMPTaskReductionClause>()
            : getReductions<OMPReductionClause>();
    if (!reductions.empty())
      callRuntime("__kmpc_taskred_init", builder.getVoidPtrTy(),
                  {emitThreadId(), builder.getSInt32(reductions.size(), loc),
                   emitTaskReductions(reductions)});
    body();
  });
}

// Generates tasks that run about the same number of iterations.
void OpenMPEmitter::emitTaskloop(bool simd) {
  cir::Value n = emitNumIterations();
  cir::Type type = n.getType(builder);
  cir::Value zero = builder.getConstInt(loc, type, 0);
  cir::Value one = builder.getConstInt(loc, type, 1);
  cir::Value numTasks;
  if (const auto *c = dir.getSingleClause<OMPNumTasksClause>()) {
    numTasks = emitInt(c->getNumTasks(), type);
  } else if (const auto *c = dir.getSingleClause<OMPGrainsizeClause>()) {
    numTasks = builder.createDiv(loc, n, emitInt(c->getGrainsize(), type));
  } else {
    numTasks = builder.createMul(
        loc,
        builder.createIntCast(
            callRuntime("omp_get_num_threads", cgf.sInt32Ty, {}), type),
        builder.getConstInt(loc, type, 10));
  }
  numTasks = builder.createMax(loc, builder.createMin(loc, numTasks, n), one);
  cir::Value size = builder.createDiv(loc, n, numTasks);
  // The first tasks have one more iteration.
  cir::Value numLarger = builder.createRem(loc, n, numTasks);
  TaskOptions options = emitTaskOptions();

  auto emitTasks = [&] {
    emitFor(numTasks, [&](cir::Value i) {
      cir::Value offset =
          builder.createAdd(loc, builder.createMul(loc, i, size),
                            builder.createMin(loc, i, numLarger));
      cir::Value isLarger =
          builder.createCompare(loc, cir::CmpOpKind::lt, i, numLarger);
      cir::Value taskSize = builder.createAdd(
          loc, size, builder.createSelect(loc, isLarger, one, zero));
      cir::Value isLast = builder.createCompare(
          loc, cir::CmpOpKind::eq, builder.createAdd(loc, i, one), numTasks);
      emitTaskRegion(options, [&] {
        DeclMapScope map(cgf);
        emitInReductions<OMPInReductionClause>(map);
        emitInReductions<OMPReductionClause>(map);
        emitCancellable(llvm::omp::OMPD_taskgroup, Address::invalid(), [&] {
          emitLoop({cir::OmpLoopKind::Simd, taskSize, simd, offset, isLast});
        });
      });
    });
  };
  if (dir.getSingleClause<OMPNogroupClause>())
    return emitTasks();
  emitTaskgroup(emitTasks);
}

//===----------------------------------------------------------------------===//
// Atomics
//===----------------------------------------------------------------------===//

static RValue convertValue(CIRGenFunction &cgf, RValue value, QualType from,
                           QualType to, SourceLocation sloc) {
  if (value.isScalar() && !to->isAnyComplexType())
    return RValue::get(
        cgf.emitScalarConversion(value.getValue(), from, to, sloc));
  CIRGenBuilderTy &builder = cgf.getBuilder();
  cir::Location loc = cgf.getLoc(sloc);
  cir::Value real, imag;
  QualType part = from;
  if (value.isScalar()) {
    real = value.getValue();
  } else {
    part = from->castAs<ComplexType>()->getElementType();
    real = builder.createComplexReal(loc, value.getComplexValue());
    imag = builder.createComplexImag(loc, value.getComplexValue());
  }
  const auto *complex = to->getAs<ComplexType>();
  QualType toPart = complex ? complex->getElementType() : to;
  real = cgf.emitScalarConversion(real, part, toPart, sloc);
  if (!complex)
    return RValue::get(real);
  imag = imag ? cgf.emitScalarConversion(imag, part, toPart, sloc)
              : builder.getNullValue(real.getType(builder), loc);
  return RValue::getComplex(builder.createComplexCreate(loc, real, imag));
}

static void storeValue(CIRGenFunction &cgf, RValue value, LValue dest,
                       cir::Location loc) {
  if (value.isComplex())
    cgf.emitStoreOfComplex(loc, value.getComplexValue(), dest,
                           /*isInit=*/false);
  else
    cgf.emitStoreThroughLValue(value, dest);
}

static RValue loadValue(CIRGenFunction &cgf, LValue src, SourceLocation sloc) {
  if (src.getType()->isAnyComplexType())
    return RValue::getComplex(cgf.emitLoadOfComplex(src, sloc));
  return cgf.emitLoadOfLValue(src, sloc);
}

void OpenMPEmitter::emitAtomic() {
  const auto &s = cast<OMPAtomicDirective>(dir);
  std::optional<cir::MemOrder> orderClause, failOrder;
  auto getOrder = [](OpenMPClauseKind kind) -> std::optional<cir::MemOrder> {
    switch (kind) {
    case llvm::omp::OMPC_seq_cst:
      return cir::MemOrder::SequentiallyConsistent;
    case llvm::omp::OMPC_acq_rel:
      return cir::MemOrder::AcquireRelease;
    case llvm::omp::OMPC_acquire:
      return cir::MemOrder::Acquire;
    case llvm::omp::OMPC_release:
      return cir::MemOrder::Release;
    case llvm::omp::OMPC_relaxed:
      return cir::MemOrder::Relaxed;
    default:
      return std::nullopt;
    }
  };
  bool isRead = false, isWrite = false, compares = false, captures = false;
  for (const OMPClause *c : s.clauses()) {
    if (std::optional<cir::MemOrder> o = getOrder(c->getClauseKind())) {
      orderClause = o;
      continue;
    }
    switch (c->getClauseKind()) {
    case llvm::omp::OMPC_read:
      isRead = true;
      break;
    case llvm::omp::OMPC_write:
      isWrite = true;
      break;
    case llvm::omp::OMPC_compare:
      compares = true;
      break;
    case llvm::omp::OMPC_fail:
      failOrder = getOrder(cast<OMPFailClause>(c)->getFailParameter());
      break;
    case llvm::omp::OMPC_capture:
      captures = true;
      break;
    case llvm::omp::OMPC_hint:
    case llvm::omp::OMPC_update:
    case llvm::omp::OMPC_weak:
      break;
    default:
      return nyi(c->getBeginLoc(), "clause " + llvm::omp::getOpenMPClauseName(
                                                   c->getClauseKind()));
    }
  }
  cir::MemOrder order;
  if (orderClause)
    order = *orderClause;
  else if (cgm.ompAtomicOrder == OMPC_ATOMIC_DEFAULT_MEM_ORDER_seq_cst)
    order = cir::MemOrder::SequentiallyConsistent;
  else if (cgm.ompAtomicOrder != OMPC_ATOMIC_DEFAULT_MEM_ORDER_acq_rel)
    order = cir::MemOrder::Relaxed;
  else if (isRead)
    order = cir::MemOrder::Acquire;
  else if (isWrite ||
           // OpenMP 5.0 does not allow acq_rel on an update.
           (!compares && !captures && cgf.getLangOpts().OpenMP < 51))
    order = cir::MemOrder::Release;
  else
    order = cir::MemOrder::AcquireRelease;
  if (!failOrder)
    failOrder = order == cir::MemOrder::Release ? cir::MemOrder::Relaxed
                : order == cir::MemOrder::AcquireRelease
                    ? cir::MemOrder::Acquire
                    : order;

  // `x` may be a part of the memory that is accessed.
  SourceLocation sloc = dir.getBeginLoc();
  ASTContext &ctx = cgm.getASTContext();
  QualType type = s.getX()->getType().getUnqualifiedType();
  LValue x = cgf.emitLValue(s.getX());
  Address memory = Address::invalid();
  uint64_t width = 0;
  if (x.isSimple() && x.getPointer()) {
    memory = x.getAddress();
    width = ctx.getTypeSize(type);
  } else if (x.isBitField()) {
    memory = x.getBitFieldAddress();
    width = x.getBitFieldInfo().storageSize;
  } else if (x.isVectorElt()) {
    memory = x.getVectorAddress();
    width = cgm.getDataLayout().getTypeAllocSizeInBits(memory.getElementType());
  }
  if (width < 8 || !llvm::isPowerOf2_64(width))
    return nyi(sloc, "atomic access to this object");
  auto getValueIn = [&](Address copy) {
    copy = copy.withElementType(builder, memory.getElementType());
    if (x.isBitField())
      return LValue::makeBitfield(copy, x.getBitFieldInfo(), type,
                                  x.getBaseInfo());
    if (x.isVectorElt())
      return LValue::makeVectorElt(copy, x.getVectorIdx(), type,
                                   x.getBaseInfo());
    return cgf.makeAddrLValue(copy, type);
  };
  cir::IntType intType = builder.getUIntNTy(width);
  Address intMemory = memory.withElementType(builder, intType);
  uint64_t align = memory.getAlignment().getQuantity();
  bool isVolatile = x.isVolatileQualified();
  auto scope = cir::SyncScopeKind::System;

  auto convert = [&](const Expr *e) {
    return convertValue(cgf, cgf.emitAnyExpr(e), e->getType(), type,
                        e->getExprLoc());
  };
  auto loadAtomically = [&](cir::MemOrder order) {
    cir::LoadOp load = builder.createLoad(loc, intMemory, isVolatile);
    load.setMemOrder(order);
    load.setSyncScope(scope);
    return load.getResult();
  };

  const auto *update =
      s.getUpdateExpr()
          ? cast<BinaryOperator>(s.getUpdateExpr()->IgnoreImpCasts())
          : nullptr;
  const OpaqueValueExpr *xValue = nullptr, *operand = nullptr;
  std::optional<cir::AtomicFetchKind> fetchKind;
  if (update) {
    xValue = cast<OpaqueValueExpr>(update->getLHS()->IgnoreImpCasts());
    operand = cast<OpaqueValueExpr>(update->getRHS()->IgnoreImpCasts());
    if (!s.isXLHSInRHSPart())
      std::swap(xValue, operand);
    QualType operandType = s.getExpr()->getType();
    bool isInt = type->isIntegerType() && !type->isBooleanType() &&
                 !type->isBitIntType() && operandType->isIntegerType();
    bool isFloat = type->isRealFloatingType() && width <= 64 &&
                   ctx.hasSameUnqualifiedType(operandType, type) &&
                   ctx.hasSameUnqualifiedType(update->getType(), type);
    switch (update->getOpcode()) {
    case BO_Add:
      if (isInt || isFloat)
        fetchKind = cir::AtomicFetchKind::Add;
      break;
    case BO_Sub:
      if ((isInt || isFloat) && s.isXLHSInRHSPart())
        fetchKind = cir::AtomicFetchKind::Sub;
      break;
    case BO_And:
      if (isInt)
        fetchKind = cir::AtomicFetchKind::And;
      break;
    case BO_Or:
      if (isInt)
        fetchKind = cir::AtomicFetchKind::Or;
      break;
    case BO_Xor:
      if (isInt)
        fetchKind = cir::AtomicFetchKind::Xor;
      break;
    default:
      break;
    }
  }

  // The value that `v` gets.
  std::optional<RValue> captured;
  bool capturesOld = s.isPostfixUpdate();
  // Whether the comparison of `compare` was true.
  Address matched = Address::invalid();
  if (isWrite && x.isSimple()) {
    Address value = cgf.createMemTemp(type, loc, "atomic.new");
    storeValue(cgf, convert(s.getExpr()), cgf.makeAddrLValue(value, type), loc);
    cir::StoreOp store = builder.createStore(
        loc, builder.createLoad(loc, value.withElementType(builder, intType)),
        intMemory, isVolatile);
    store.setMemOrder(order);
    store.setSyncScope(scope);
  } else if (fetchKind && x.isSimple()) {
    captured = RValue::get(cir::AtomicFetchOp::create(
        builder, loc, memory.getElementType(), memory.getPointer(),
        convert(s.getExpr()).getValue(), *fetchKind, order, scope, align,
        isVolatile, capturesOld));
  } else {
    Address oldInt = cgf.createTempAlloca(
        intType, std::max(memory.getAlignment(), CharUnits::fromQuantity(8)),
        loc, "atomic.old");
    Address newInt =
        cgf.createTempAlloca(intType, oldInt.getAlignment(), loc, "atomic.new");
    LValue oldValue = getValueIn(oldInt), newValue = getValueIn(newInt);

    if (isRead) {
      builder.createStore(loc, loadAtomically(order), oldInt);
      captured = loadValue(cgf, oldValue, sloc);
    } else if (!update && !compares && x.isSimple()) {
      storeValue(cgf, convert(s.getExpr()), newValue, loc);
      cir::Value old = cir::AtomicXchgOp::create(
          builder, loc, intType, intMemory.getPointer(),
          builder.createLoad(loc, newInt), order, scope, align, isVolatile);
      builder.createStore(loc, old, oldInt);
    } else {
      // old = x;
      // do {
      //   if (old == e) {
      //     new = d;
      //     done = compare_exchange(x, old, new);
      //   } else {
      //     done = true;
      //   }
      // } while (!done);
      RValue e = update ? cgf.emitAnyExpr(s.getExpr()) : convert(s.getExpr());
      RValue d = s.getD() ? convert(s.getD()) : e;
      builder.createStore(loc, loadAtomically(*failOrder), oldInt);
      auto createFlag = [&](StringRef name) {
        return cgf.createTempAlloca(builder.getBoolTy(), CharUnits::One(), loc,
                                    name);
      };
      Address done = createFlag("atomic.done");
      auto exchange = [&] {
        if (update) {
          CIRGenFunction::OpaqueValueMapping operandMap(cgf, operand, e);
          CIRGenFunction::OpaqueValueMapping xMap(
              cgf, xValue, loadValue(cgf, oldValue, sloc));
          storeValue(cgf, convert(s.getUpdateExpr()), newValue, loc);
        } else {
          storeValue(cgf, d, newValue, loc);
        }
        auto op = cir::AtomicCmpXchgOp::create(
            builder, loc, intType, builder.getBoolTy(), intMemory.getPointer(),
            builder.createLoad(loc, oldInt), builder.createLoad(loc, newInt),
            order, *failOrder, scope, align, /*weak=*/false, isVolatile);
        builder.createStore(loc, op.getSuccess(), done);
        // It has not changed if this was the last iteration.
        builder.createStore(loc, op.getOld(), oldInt);
      };
      if (compares)
        matched = createFlag("atomic.matched");
      builder.createDoWhile(
          loc,
          [&](cir::OpBuilder &, cir::Location) {
            builder.createCondition(builder.createNot(
                builder.createFlagLoad(loc, done.getPointer())));
          },
          [&](cir::OpBuilder &, cir::Location) {
            // The rest of the memory keeps its value.
            builder.createStore(loc, builder.createLoad(loc, oldInt), newInt);
            if (!compares) {
              exchange();
            } else {
              cir::Value lhs = loadValue(cgf, oldValue, sloc).getValue();
              cir::Value rhs = e.getValue();
              if (!s.isXLHSInRHSPart())
                std::swap(lhs, rhs);
              BinaryOperatorKind opcode =
                  cast<BinaryOperator>(s.getCondExpr()->IgnoreImpCasts())
                      ->getOpcode();
              // Equal values have the same bits.
              if (opcode == BO_EQ && type->isRealFloatingType()) {
                cir::Type bits =
                    builder.getUIntNTy(llvm::APFloat::getSizeInBits(
                        ctx.getFloatTypeSemantics(type)));
                lhs = builder.createBitcast(lhs, bits);
                rhs = builder.createBitcast(rhs, bits);
              }
              cir::Value match =
                  builder.createCompare(loc,
                                        opcode == BO_EQ   ? cir::CmpOpKind::eq
                                        : opcode == BO_LT ? cir::CmpOpKind::lt
                                                          : cir::CmpOpKind::gt,
                                        lhs, rhs);
              builder.createStore(loc, match, matched);
              builder.createStore(loc, builder.getTrue(loc), done);
              emitIf(match, exchange);
            }
            builder.createYield(loc);
          });
    }
    if (!captured && s.getV())
      captured = loadValue(
          cgf, capturesOld || s.isFailOnly() ? oldValue : newValue, sloc);
  }

  if (const Expr *v = s.getV()) {
    auto store = [&] {
      storeValue(cgf, convertValue(cgf, *captured, type, v->getType(), sloc),
                 cgf.emitLValue(v), loc);
    };
    emitIf(s.isFailOnly() ? builder.createNot(builder.createFlagLoad(
                                loc, matched.getPointer()))
                          : cir::Value(),
           store);
  }
  if (const Expr *r = s.getR())
    storeValue(
        cgf,
        convertValue(
            cgf, RValue::get(builder.createFlagLoad(loc, matched.getPointer())),
            ctx.BoolTy, r->getType(), sloc),
        cgf.emitLValue(r), loc);
  // Before 5.0, a flush followed.
  if (order == cir::MemOrder::SequentiallyConsistent &&
      cgf.getLangOpts().OpenMP < 50)
    cir::OmpFlushOp::create(builder, loc);
}
