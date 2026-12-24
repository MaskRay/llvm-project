//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass walks every cir.func and cir.call in the module, computes a
// FunctionClassification for it (via either an ABI target or a pre-built
// classification injected as a function attribute), and dispatches to
// CIRABIRewriteContext to perform the actual IR rewriting.
//
// Three driver modes (mutually exclusive):
//
//   target=test
//     Classify with the test ABI target's predictable rules, which approximate
//     x86_64 SysV.
//
//   target=<supported target>
//     Classify with the LLVM ABI Lowering Library's rules for that target.
//
//   classification-attr=<name>
//     Read a DictionaryAttr named <name> from each cir.func.  Used by tests to
//     inject any classification (including shapes the test target itself does
//     not produce) without depending on a real ABI target.
//
// The pass requires a `dlti.dl_spec` attribute on the module so the
// classifier can query type sizes and alignments.
//
//===----------------------------------------------------------------------===//

#include "TargetLowering/CIRABIRewriteContext.h"

#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/SymbolTable.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringSwitch.h"

#include <algorithm>

using namespace cir;

// Whether \p ty, or an aggregate member/element reached by value (never
// through a pointer), is an incomplete record.  Such a record has no known
// layout, so no classification can be built for it.
static bool hasIncompleteRecordByValue(Type ty) {
  if (auto recTy = dyn_cast<RecordType>(ty))
    return !recTy.isComplete() ||
           llvm::any_of(recTy.getMembers(), hasIncompleteRecordByValue);
  if (auto arrTy = dyn_cast<ArrayType>(ty))
    return hasIncompleteRecordByValue(arrTy.getElementType());
  return false;
}

// Whether \p fc gives the callee access to memory through a pointer the ABI
// introduced: an sret slot for an indirect return, or an indirect or byref
// argument.
static bool hasIndirectSlot(const FunctionClassification &fc) {
  if (fc.returnInfo.getKind() == ArgKind::Indirect)
    return true;
  return llvm::any_of(fc.argInfos, [](const ArgClassification &ac) {
    return ac.getKind() == ArgKind::Indirect ||
           ac.getKind() == ArgKind::IndirectAliased;
  });
}

// Record on \p op that the memory its pointer arguments address may be read
// and written.  Absent effects already allow that, since an absent attribute
// means the effects are unknown, so they are left absent.
template <typename OpTy> static void widenForArgMemory(OpTy op) {
  MemoryEffectsAttr effects = op.getMemoryEffectsAttr();
  if (!effects)
    return;
  op.setMemoryEffectsAttr(MemoryEffectsAttr::get(
      effects.getContext(), effects.getOther(), ModRefInfo::ModRef,
      effects.getInaccessibleMem(), effects.getErrnoMem(),
      effects.getTargetMem0(), effects.getTargetMem1()));
}

#ifndef NDEBUG
// Whether \p callFc classifies a call's leading arguments and its return
// exactly as \p calleeFc classifies the callee's declared parameters and
// return.  A function definition and its call sites are rewritten from
// separate classifications, so the two would silently disagree on the wire
// format if an ellipsis argument could ever change how a declared parameter
// is passed.
static bool classifiesSamePrefix(const FunctionClassification &calleeFc,
                                 const FunctionClassification &callFc) {
  if (callFc.argInfos.size() < calleeFc.argInfos.size())
    return false;
  return calleeFc.returnInfo == callFc.returnInfo &&
         std::equal(calleeFc.argInfos.begin(), calleeFc.argInfos.end(),
                    callFc.argInfos.begin());
}
#endif

static StringRef getTargetName(CallConvTarget target) {
  switch (target) {
  case CallConvTarget::None:
    return "";
  case CallConvTarget::Test:
    return "test";
  case CallConvTarget::X86_64:
    return "x86_64";
  case CallConvTarget::AMDGPU:
    return "amdgpu";
  case CallConvTarget::SPIRV:
    return "spirv";
  case CallConvTarget::AArch64:
    return "aarch64";
  }
  llvm_unreachable("unknown calling convention target");
}

static StringRef getAVXLevelName(llvm::abi::X86AVXABILevel level) {
  switch (level) {
  case llvm::abi::X86AVXABILevel::None:
    return "none";
  case llvm::abi::X86AVXABILevel::AVX:
    return "avx";
  case llvm::abi::X86AVXABILevel::AVX512:
    return "avx512";
  }
  llvm_unreachable("unknown AVX ABI level");
}

namespace {

class CallConvLoweringPass final : public Pass {
public:
  CallConvLoweringPass(CallConvTarget target,
                       const ABIClassifierOptions &options)
      : Pass("CallConvLowering", "cir-call-conv-lowering"), target(target),
        options(options) {}

  LogicalResult setOption(StringRef key, StringRef value) override;
  void printOptions(raw_ostream &os) const override;

protected:
  void runOnModule() override;

private:
  // Build the classifier and the rewrite context the pass options select for
  // \p modOp.  Exactly one of `target` and `classificationAttr` must be set.
  std::pair<std::unique_ptr<CIRABIClassifier>,
            std::unique_ptr<CIRABIRewriteContext>>
  createClassifierAndRewriteContext(const DataLayout &dl, Module modOp,
                                    bool enableNoundefAttrs) const;

  // Target whose ABI rules drive classification.
  CallConvTarget target;
  // Has no command line form for x86AbiCompat, so a cir-opt run gets the
  // library defaults rather than a target's values.
  ABIClassifierOptions options;
  // The function attribute carrying a pre-built FunctionClassification, the
  // alternative to `target` that tests use.
  std::string classificationAttr;
};

} // namespace

LogicalResult CallConvLoweringPass::setOption(StringRef key, StringRef value) {
  if (key == "target") {
    auto parsed = llvm::StringSwitch<std::optional<CallConvTarget>>(value)
                      .Case("test", CallConvTarget::Test)
                      .Case("x86_64", CallConvTarget::X86_64)
                      .Case("amdgpu", CallConvTarget::AMDGPU)
                      .Case("spirv", CallConvTarget::SPIRV)
                      .Case("aarch64", CallConvTarget::AArch64)
                      .Default(std::nullopt);
    if (!parsed)
      return failure();
    target = *parsed;
    return success();
  }
  if (key == "classification-attr") {
    classificationAttr = value.str();
    return success();
  }
  if (key == "x86-avx-abi-level") {
    using Level = llvm::abi::X86AVXABILevel;
    auto parsed = llvm::StringSwitch<std::optional<Level>>(value)
                      .Case("none", Level::None)
                      .Case("avx", Level::AVX)
                      .Case("avx512", Level::AVX512)
                      .Default(std::nullopt);
    if (!parsed)
      return failure();
    options.x86AvxAbiLevel = *parsed;
    return success();
  }
  if (key == "x86-target-attr-avx") {
    if (value != "true" && value != "false")
      return failure();
    options.allowsX86TargetAttrAvx = value == "true";
    return success();
  }
  return failure();
}

void CallConvLoweringPass::printOptions(raw_ostream &os) const {
  os << "{classification-attr=" << classificationAttr
     << " target=" << getTargetName(target)
     << " x86-avx-abi-level=" << getAVXLevelName(options.x86AvxAbiLevel)
     << " x86-target-attr-avx="
     << (options.allowsX86TargetAttrAvx ? "true" : "false") << '}';
}

std::pair<std::unique_ptr<CIRABIClassifier>,
          std::unique_ptr<CIRABIRewriteContext>>
CallConvLoweringPass::createClassifierAndRewriteContext(
    const DataLayout &dl, Module modOp, bool enableNoundefAttrs) const {
  auto baseRewriteCtx = [&] {
    return std::make_unique<CIRABIRewriteContext>(modOp, dl,
                                                  enableNoundefAttrs);
  };
  if (!classificationAttr.empty())
    return {createInjectedABIClassifier(classificationAttr), baseRewriteCtx()};

  switch (target) {
  case CallConvTarget::Test:
    return {createTestTargetABIClassifier(dl), baseRewriteCtx()};
  case CallConvTarget::X86_64:
    return {createX86_64ABIClassifier(dl, modOp, options),
            createX86_64ABIRewriteContext(modOp, dl, enableNoundefAttrs)};
  case CallConvTarget::AMDGPU:
    return {createAMDGPUABIClassifier(dl, modOp),
            createAMDGPUABIRewriteContext(modOp, dl, enableNoundefAttrs)};
  case CallConvTarget::SPIRV:
    return {createSPIRVABIClassifier(dl, modOp), baseRewriteCtx()};
  case CallConvTarget::AArch64: {
    llvm::abi::AArch64ABIOptions opts = getAArch64ABIOptions(modOp);
    bool softFloat = opts.Kind == llvm::abi::AArch64ABIKind::AAPCSSoft;
    return {createAArch64ABIClassifier(dl, modOp, opts),
            createAArch64ABIRewriteContext(modOp, dl, enableNoundefAttrs,
                                           softFloat)};
  }
  case CallConvTarget::None:
    break;
  }
  llvm_unreachable("an unset driver mode is rejected before this point");
}

// Find the cir.func declaration matching a direct cir.call / cir.try_call
// callee, if any.  Returns nullptr if the callee is indirect or the symbol
// cannot be resolved.
static FuncOp lookupCallee(Operation *callOp, SymbolTable &symbolTable) {
  SymbolRefAttr callee;
  if (auto call = dyn_cast<CallOp>(callOp))
    callee = call.getCalleeAttr();
  else if (auto tryCall = dyn_cast<TryCallOp>(callOp))
    callee = tryCall.getCalleeAttr();
  else
    return nullptr;
  if (!callee)
    return nullptr;
  return symbolTable.lookup<FuncOp>(callee.getAttr());
}

// Rewrite every function of \p moduleOp that needs it, and all its uses.
static LogicalResult lowerCallConvs(Module moduleOp,
                                    CIRABIClassifier &classifier,
                                    CIRABIRewriteContext &rewriteCtx) {
  SymbolTable symbolTable(moduleOp);

  // Collect everything that a later step looks at in one walk.
  SmallVector<FuncOp> funcs;
  SmallVector<CIRCallOpInterface> directCalls;
  SmallVector<GetGlobalOp> functionAddresses;
  // The functions that have indirect calls.
  llvm::SetVector<FuncOp> indirectCallers;
  moduleOp.walk([&](Operation *op) {
    if (auto f = dyn_cast<FuncOp>(op)) {
      funcs.push_back(f);
    } else if (auto call = dyn_cast<CIRCallOpInterface>(op)) {
      if (!call.isIndirect())
        directCalls.push_back(call);
      else if (auto func = op->getParentOfType<FuncOp>())
        indirectCallers.insert(func);
    } else if (auto getGlobal = dyn_cast<GetGlobalOp>(op)) {
      auto ptrTy = cast<PointerType>(getGlobal.getAddr().getType());
      if (isa<FuncType>(ptrTy.getPointee()))
        functionAddresses.push_back(getGlobal);
    }
  });

  // Classify every cir.func up front.  No IR mutation happens here, so
  // later walks can consult any function's classification regardless of
  // visitation order.
  llvm::MapVector<FuncOp, FunctionClassification> classifications;
  bool anyFailed = false;
  for (FuncOp f : funcs) {
    // A lowered signature uses ordinary CIR types and cannot be told apart
    // from one that still needs lowering, so only a function that says it
    // needs lowering is lowered.
    if (!f.getRequiresCallConvLowering())
      continue;
    // A complete type is required at any call or definition, so only a
    // declaration can carry an incomplete-by-value parameter or return type,
    // and no translation unit can ever call or define it with real argument
    // data.  Leave it unclassified.
    FuncType fnTy = f.getFunctionType();
    if (f.isDeclaration() &&
        (hasIncompleteRecordByValue(fnTy.getReturnType()) ||
         llvm::any_of(fnTy.getInputs(), hasIncompleteRecordByValue)))
      continue;
    FailureOr<FunctionClassification> fc = classifier.classifyFunction(f);
    if (failed(fc)) {
      anyFailed = true;
      continue;
    }
    classifications.insert({f, std::move(*fc)});
  }
  if (anyFailed)
    return failure();

  // Build a callee-to-callers index of every direct cir.call / cir.try_call to
  // each cir.func; the loop below rewrites a function and all of its call sites
  // together.  Unresolved callees are skipped here; rewriteCallSite errors on
  // those at the end.
  //
  // A call that passes arguments through an ellipsis gets its own
  // classification, recorded here while every signature is still in its
  // original form.  The callee's classification covers only its declared
  // parameters and cannot describe those extra arguments.
  llvm::DenseMap<FuncOp, SmallVector<CIRCallOpInterface>> callers;
  // Keyed on the call op collected below, looked up once when that same op is
  // rewritten.  A key must never come from an op created during the rewrite:
  // a recycled address could match an unrelated entry.
  llvm::DenseMap<Operation *, FunctionClassification> variadicCallSites;
  for (CIRCallOpInterface call : directCalls) {
    Operation *op = call;
    FuncOp callee = lookupCallee(op, symbolTable);
    if (!callee || !callee.getRequiresCallConvLowering())
      continue;
    callers[callee].push_back(call);

    FuncType calleeTy = callee.getFunctionType();
    if (call.getNumArgOperands() <= calleeTy.getNumInputs())
      continue;
    // A callee declared without a prototype also takes more operands than it
    // declares, and the verifier allows it.  Those extra arguments are named
    // rather than passed through an ellipsis, so the accounting below does not
    // describe them.
    if (!calleeTy.isVarArg()) {
      op->emitOpError() << "extra arguments to a callee without a prototype "
                           "not yet implemented in CallConvLowering";
      anyFailed = true;
      continue;
    }
    FailureOr<FunctionClassification> fc =
        classifier.classifyVariadicCall(call, callee);
    if (failed(fc)) {
      anyFailed = true;
      continue;
    }
    variadicCallSites.insert({op, std::move(*fc)});
  }
  if (anyFailed)
    return failure();

  // A cir.get_global holding a function's address carries the signature the
  // source wrote, which the verifier ties to the callee, so it goes stale when
  // that callee is rewritten.  A function address in a global initializer is a
  // GlobalViewAttr instead, whose recorded type the verifier does not tie to
  // the callee and which is dropped at opaque-pointer lowering, so it needs no
  // counterpart.
  llvm::DenseMap<FuncOp, SmallVector<GetGlobalOp>> addressTakers;
  for (GetGlobalOp getGlobal : functionAddresses) {
    // A get_global's pointee must equal the named symbol's type, and the
    // GlobalOp verifier rejects a function type there, so this names a
    // cir.func.
    auto callee =
        cast<FuncOp>(symbolTable.lookup(getGlobal.getNameAttr().getAttr()));
    addressTakers[callee].push_back(getGlobal);
  }

  // Restate every non-byval indirect parameter's slot alignment and route any
  // use of such a parameter as a call argument through a load of that slot,
  // before any definition or call site is rewritten.  Doing this up front
  // makes the forwarding decision independent of the order the callee and its
  // caller were declared in.
  for (auto &kv : classifications) {
    if (failed(rewriteCtx.prepareNonByvalParameters(kv.first, kv.second)))
      return failure();
  }

  // An sret slot or an indirect argument is a pointer the source never
  // wrote, and an ellipsis can carry one the declared parameters do not
  // describe.  The callee reads and writes that memory whatever const or
  // pure recorded about it, so the recorded effects have to widen.
  for (auto &kv : classifications) {
    FuncOp func = kv.first;
    if (hasIndirectSlot(kv.second) || func.getFunctionType().isVarArg())
      widenForArgMemory(func);
  }

  // Rewrite each function together with every direct call to it and every op
  // holding its address.  By the time we move on to function F+1, F's
  // signature and every reference to F have already been brought into
  // alignment, and F+1..FN are still in their original (mutually consistent)
  // form, so the IR is verifier-clean at every outer-iteration boundary.
  //
  // There is still a brief inner window where F's signature has been
  // rewritten but its references have not yet caught up -- we have no way to
  // mutate both sides of a call atomically.  No verifier runs inside the
  // pass, and at pass exit the module is verifier-clean.  Fusing the inner
  // loops here keeps the invalid window per-function rather than module-wide.
  OpBuilder builder(moduleOp->getContext());
  for (auto &kv : classifications) {
    FuncOp func = kv.first;
    const FunctionClassification &fc = kv.second;
    if (failed(rewriteCtx.rewriteFunctionDefinition(func, fc, builder)))
      return failure();
    for (CIRCallOpInterface callOp : callers.lookup(func)) {
      const FunctionClassification *callFc = &fc;
      if (auto it = variadicCallSites.find(callOp);
          it != variadicCallSites.end()) {
        callFc = &it->second;
        assert(classifiesSamePrefix(fc, *callFc) &&
               "a call site's declared parameters must be classified the same "
               "way as the callee's");
      }
      if (hasIndirectSlot(*callFc))
        widenForArgMemory(callOp);
      if (failed(rewriteCtx.rewriteCallSite(callOp, *callFc, builder)))
        return failure();
    }
    for (GetGlobalOp addrOp : addressTakers.lookup(func))
      rewriteCtx.rewriteFunctionAddress(addrOp, func, builder);
  }

  // Rewrite indirect call sites.  The callee is opaque, so classify from the
  // function pointer's pointee FuncType and let rewriteCallSite retype the
  // callee pointer to match the coerced signature.  Collect the calls first:
  // when an sret rewrite reuses a single-use store's destination as the return
  // slot it erases that store, which is the operation a live walk has already
  // cached as the next one to visit.
  SmallVector<CIRCallOpInterface> indirectCalls;
  // An indirect call has no callee to say whether it is lowered, but it is
  // lowered together with the function it is in.
  auto inFunctionToLower = [](Operation *op) {
    auto func = op->getParentOfType<FuncOp>();
    return func && func.getRequiresCallConvLowering();
  };
  for (FuncOp func : indirectCallers)
    func.walk([&](CIRCallOpInterface c) {
      if (c.isIndirect() && inFunctionToLower(c))
        indirectCalls.push_back(c);
    });
  for (CIRCallOpInterface c : indirectCalls) {
    FailureOr<FunctionClassification> fc = classifier.classifyIndirectCall(c);
    if (failed(fc))
      return failure();
    if (hasIndirectSlot(*fc))
      widenForArgMemory(c);
    if (failed(rewriteCtx.rewriteCallSite(c, *fc, builder)))
      return failure();
  }

  // Collect the fetches before rewriting any, because rewriting one erases
  // it, and a live walk holds the op it is about to visit next.
  SmallVector<VAArgOp> vaArgs;
  if (moduleOp.getContext()->hasCreated<VAArgOp>())
    moduleOp.walk([&](VAArgOp v) {
      if (inFunctionToLower(v))
        vaArgs.push_back(v);
    });
  for (VAArgOp v : vaArgs) {
    FailureOr<ArgClassification> ac = classifier.classifyVAArg(v);
    if (failed(ac))
      return failure();
    if (failed(rewriteCtx.rewriteVAArg(v, *ac, builder)))
      return failure();
  }

  // Everything in and around these functions now uses the target ABI.
  for (auto &kv : classifications)
    kv.first.setRequiresCallConvLowering(false);
  return success();
}

void CallConvLoweringPass::runOnModule() {
  Module moduleOp = getModule();

  bool haveTarget = target != CallConvTarget::None;
  bool haveAttr = !classificationAttr.empty();
  if (haveTarget == haveAttr) {
    moduleOp.emitOpError() << "CallConvLowering requires exactly one of "
                              "'target' or 'classification-attr' pass options";
    signalPassFailure();
    return;
  }

  if (!moduleOp.getDataLayoutSpec()) {
    moduleOp.emitOpError()
        << "CallConvLowering requires a DataLayout (dlti.dl_spec attribute "
           "on the module)";
    signalPassFailure();
    return;
  }

  // A module without #cir.lowering_options gets the CodeGenOptions
  // default, which marks arguments noundef.
  auto loweringOpts =
      moduleOp->getAttrOfType<LoweringOptionsAttr>(AttrName::LoweringOptions);
  bool enableNoundefAttrs =
      !loweringOpts || loweringOpts.getEnableNoundefAttrs();

  // FIXME: Lowering OpenMP device code to LLVM IR after this pass is not
  // supported for some spirv* triples.
  if (target == CallConvTarget::SPIRV && loweringOpts &&
      loweringOpts.getOpenmpIsTargetDevice()) {
    moduleOp.emitOpError() << "OpenMP device code with SPIR-V target "
                              "is not yet supported";
    signalPassFailure();
    return;
  }

  DataLayout dl(moduleOp);
  auto [classifier, rewriteCtx] =
      createClassifierAndRewriteContext(dl, moduleOp, enableNoundefAttrs);

  LogicalResult result = lowerCallConvs(moduleOp, *classifier, *rewriteCtx);
  // A non-byval indirect parameter's slot outlives the rewrite that retypes
  // the parameter, so that a call forwarding the parameter can still recognize
  // it.
  rewriteCtx->finalizeParameterSlots();
  if (result.failed())
    signalPassFailure();
}

std::unique_ptr<Pass> cir::createCallConvLoweringPass() {
  return std::make_unique<CallConvLoweringPass>(CallConvTarget::None,
                                                ABIClassifierOptions());
}

std::unique_ptr<Pass> cir::createCallConvLoweringPass(
    CallConvTarget target, llvm::abi::X86AVXABILevel x86AvxAbiLevel,
    bool allowsX86TargetAttrAvx,
    const llvm::abi::X86ABICompatInfo &x86AbiCompat) {
  return std::make_unique<CallConvLoweringPass>(
      target, ABIClassifierOptions{x86AvxAbiLevel, allowsX86TargetAttrAvx,
                                   x86AbiCompat});
}
