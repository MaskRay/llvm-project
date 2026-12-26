//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/LowerToLLVM.h"
#include "LowerToLLVM.h"

#include "llvm/Frontend/OpenMP/OMPIRBuilder.h"

#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/BodyMemory.h"
#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Hooks.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/TimeProfiler.h"

using namespace cir;
using namespace cir::direct;

ModuleLowering::ModuleLowering(Module module, llvm::Module &llvmModule)
    : module(module), llvmModule(llvmModule), ctx(llvmModule.getContext()),
      dl(module), symbols(module),
      options(module->getAttr(AttrName::LoweringOptions)) {}

// Whether `func` is only lowered as a part of the functions that use it.
static bool isInlined(FuncOp func) {
  return func->hasAttr(AttrName::CatchCopyThunk);
}

// Collects the block addresses in attributes.
void ModuleLowering::collectAddressedLabels() {
  if (!module->getContext()->hasCreated<BlockAddrInfoAttr, BlockAddrDiffAttr>())
    return;
  module.walk([&](Operation op) {
    if (!llvm::isa<BlockAddressOp>(op))
      walkBlockAddressLabels(op, [&](StringAttr func, LabelAttr label) {
        addressedLabels[func].insert(label);
      });
  });
}

LogicalResult ModuleLowering::run(bool releaseBodies) {
  if (failed(lowerModuleAttrs()))
    return failure();
  for (Module nested : module.getOps<Module>())
    return nested.emitError("cannot lower a nested module");
  for (Operation op : module.getBody())
    if (auto symbol = llvm::dyn_cast<SymbolOpInterface>(op);
        symbol && symbol.getName().empty())
      return op.emitError("cannot lower a symbol without a name");
  // Declare everything first, so that bodies and initializers can refer to any
  // symbol.
  for (GlobalOp global : module.getOps<GlobalOp>())
    if (!global.getAliasee() && failed(declareGlobal(global)))
      return failure();
  for (FuncOp func : module.getOps<FuncOp>())
    if (!func.getAliasee() && !isInlined(func) && failed(declareFunction(func)))
      return failure();
  if (failed(lowerAliases()))
    return failure();
  collectAddressedLabels();
  if (module->getContext()->hasCreated<LabelOp>())
    funcsWithLabels = findTopLevelOpsWith(module, [](Operation op) {
      return llvm::isa<LabelOp, BlockAddressOp>(op);
    });
  registerOMPOffloadEntries();
  for (GlobalOp global : module.getOps<GlobalOp>())
    if (!global.getAliasee() && failed(lowerGlobalInitializer(global)))
      return failure();
  std::optional<BodyMemory> bodies;
  if (releaseBodies) {
    // The address of a label is found in the body of its function.
    bool needsLabels = module->getContext()->hasCreated<BlockAddrInfoAttr>();
    bodies.emplace(module, [&](Operation op) {
      auto func = dyn_cast<FuncOp>(op);
      return !func || isInlined(func) ||
             (needsLabels && funcsWithLabels.contains(op));
    });
  }
  for (FuncOp func : module.getOps<FuncOp>()) {
    if (failed(lowerFunction(func)))
      return failure();
    if (bodies)
      bodies->releaseUpTo(func);
  }
  // Without a landing pad in the module, the personality function is not used.
  for (FuncOp func : module.getOps<FuncOp>())
    if (SymbolRefAttr name = func.getPersonalityAttr())
      if (auto *fn = llvm::dyn_cast_or_null<llvm::Function>(
              llvmModule.getNamedValue(name.getValue()));
          fn && fn->isDeclaration() && fn->use_empty())
        fn->eraseFromParent();
  if (failed(lowerCtorDtorList(AttrName::GlobalCtors, "llvm.global_ctors")) ||
      failed(lowerCtorDtorList(AttrName::GlobalDtors, "llvm.global_dtors")))
    return failure();
  lowerGlobalAnnotations();
  if (failed(emitOMPOffloadEntries()))
    return failure();
  return lowerOffloadEntries();
}

LogicalResult ModuleLowering::lowerFunction(FuncOp func) {
  if (func.isDeclaration() || func.getAliasee() || isInlined(func) ||
      !loweredFuncs.insert(func).second)
    return success();
  llvm::SaveAndRestore nested(depth, depth + 1);
  std::optional<llvm::IRBuilderBase::InsertPointGuard> guard;
  if (ompBuilder)
    guard.emplace(ompBuilder->Builder);
  auto *fn =
      llvm::cast<llvm::Function>(llvmModule.getNamedValue(func.getSymName()));
  if (OmpMapperOp mapper = getOMPMapperOp(func))
    return lowerOMPMapper(func, mapper, *fn);
  return FunctionLowering(*this, func, *fn).run();
}

llvm::GlobalValue *ModuleLowering::getGlobalValue(SymbolRefAttr name,
                                                  Location loc) {
  llvm::GlobalValue *value = llvmModule.getNamedValue(name.getValue());
  if (!value)
    emitError(loc) << "undefined symbol " << name;
  return value;
}

llvm::GlobalValue *ModuleLowering::getVTable(SymbolRefAttr name, Location loc) {
  if (dl.target.relativeVTables)
    if (llvm::GlobalValue *local =
            llvmModule.getNamedValue((name.getValue() + ".local").str()))
      return local;
  return getGlobalValue(name, loc);
}

FunctionLowering::FunctionLowering(ModuleLowering &module, FuncOp func,
                                   llvm::Function &fn)
    : m(module), func(func), fn(fn),
      b(m.llvmModule, llvm::TargetFolder(m.llvmModule.getDataLayout()),
        llvm::IRBuilderCallbackInserter(
            [this](llvm::Instruction *inst) { inserted.push_back(inst); })),
      values(module.valueIndices), users(func) {}

llvm::BasicBlock *
FunctionLowering::getTarget(Block dest, ValueRange args,
                            llvm::SmallPtrSetImpl<Block> &seen) {
  llvm::BasicBlock *from = b.GetInsertBlock();
  llvm::BasicBlock *target = getBlock(dest);
  SmallVector<llvm::Value *> passed = get(args);
  if (!seen.insert(dest).second && !args.empty()) {
    auto *extra = llvm::BasicBlock::Create(m.ctx, "", &fn);
    for (llvm::Value *&value : passed) {
      auto *phi = llvm::PHINode::Create(value->getType(), 1, "", extra);
      phi->addIncoming(value, from);
      value = phi;
    }
    llvm::UncondBrInst::Create(target, extra);
    from = target = extra;
  }
  for (auto [arg, value] : llvm::zip_equal(dest.getArguments(), passed))
    llvm::cast<llvm::PHINode>(get(arg))->addIncoming(value, from);
  return target;
}

llvm::FunctionCallee
ModuleLowering::getRuntimeFunction(llvm::Function &user, StringRef name,
                                   llvm::FunctionType *type) {
  if (llvm::GlobalValue *callee = llvmModule.getNamedValue(name))
    return {type, callee};
  auto *callee = llvm::Function::Create(
      type, llvm::GlobalValue::ExternalLinkage,
      llvmModule.getDataLayout().getProgramAddressSpace(), name);
  llvmModule.getFunctionList().insert(user.getIterator(), callee);
  return callee;
}

llvm::Function *ModuleLowering::getTerminateFunction(llvm::Function &user) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!MissingFeatures::opFuncCallingConv());
  auto *voidTy = llvm::Type::getVoidTy(ctx);
  auto *fn = llvm::cast<llvm::Function>(
      getRuntimeFunction(user, "__clang_call_terminate",
                         llvm::FunctionType::get(voidTy, getPtrTy(), false))
          .getCallee());
  if (!fn->isDeclaration())
    return fn;

  auto &functions = llvmModule.getFunctionList();
  functions.splice(std::next(user.getIterator()), functions, fn);
  fn->setLinkage(llvm::GlobalValue::LinkOnceODRLinkage);
  fn->setVisibility(llvm::GlobalValue::HiddenVisibility);
  fn->setDoesNotReturn();
  if (options)
    addLoweringOptionAttrs(*fn);
  llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "", fn));
  b.CreateCall(getRuntimeFunction(
                   user, "__cxa_begin_catch",
                   llvm::FunctionType::get(getPtrTy(), getPtrTy(), false)),
               fn->getArg(0))
      ->setDoesNotThrow();
  llvm::FunctionCallee terminate = getRuntimeFunction(
      user, "_ZSt9terminatev", llvm::FunctionType::get(voidTy, false));
  if (auto *callee = llvm::dyn_cast<llvm::Function>(terminate.getCallee()))
    callee->setDoesNotReturn();
  llvm::CallInst *call = b.CreateCall(terminate);
  call->setDoesNotThrow();
  call->setDoesNotReturn();
  b.CreateUnreachable();
  return fn;
}

LogicalResult FunctionLowering::lowerOp(Operation op) {
  if (!isPastRegion) {
    isPastRegion = op.getNumRegions() != 0;
    isPastAllocas |= !llvm::isa<AllocaOp>(op);
  }
  // Fold as canonicalization would, since not every pipeline runs it.
  if (op.getNumResults() == 1 && op.getNumRegions() == 0 &&
      !op.hasTrait(OpTrait::ConstantLike)) {
    SmallVector<OpFoldResult, 1> folded;
    if (succeeded(op.fold(folded)) && !folded.empty()) {
      if (auto value = llvm::dyn_cast<Value>(folded.front()))
        return set(op, get(value));
      llvm::Constant *c =
          m.lowerConstant(llvm::cast<Attribute>(folded.front()), op.getLoc());
      return c ? set(op, c) : failure();
    }
  }

  inserted.clear();
  LogicalResult result = failure();
  switch (OpKind(op.getKind())) {
#define LOWER_OP(Op)                                                           \
  case OpKind::Op:                                                             \
    result = lower(llvm::cast<Op>(op));                                        \
    break;
#include "LoweredOps.def"
  default:
    return op.emitError("operation cannot be lowered to LLVM IR");
  }
  if (failed(result) || op.getAttrs().empty() || op.getNumRegions() != 0)
    return result;
  return attachMetadata(op, inserted);
}

std::unique_ptr<llvm::Module> cir::direct::lowerDirectlyFromCIRToLLVMIR(
    Module module, llvm::LLVMContext &llvmCtx, llvm::vfs::FileSystem *fs,
    bool disableVerification, bool releaseBodies) {
  llvm::TimeTraceScope scope("Lower CIR to LLVM IR");
#ifndef NDEBUG
  checkConsistency(module);
#endif
  auto llvmModule = std::make_unique<llvm::Module>(
      module.getName().value_or("CIRToLLVMModule"), llvmCtx);
  if (DataLayoutSpecAttr spec = module.getDataLayoutSpec()) {
    llvm::Expected<llvm::DataLayout> layout =
        llvm::DataLayout::parse(getLLVMDataLayout(spec));
    if (!layout) {
      module.emitError() << llvm::toString(layout.takeError());
      return nullptr;
    }
    llvmModule->setDataLayout(*layout);
  }
  if (failed(ModuleLowering(module, *llvmModule).run(releaseBodies)))
    return nullptr;
  if (!disableVerification && llvm::verifyModule(*llvmModule, &llvm::errs())) {
    module.emitError("the lowered LLVM IR does not verify");
    return nullptr;
  }
  return llvmModule;
}
