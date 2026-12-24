//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/LowerToLLVM.h"
#include "LowerToLLVM.h"

#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/Dominance.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace cir;
using namespace cir::direct;

ModuleLowering::ModuleLowering(Module module, llvm::Module &llvmModule)
    : module(module), llvmModule(llvmModule), ctx(llvmModule.getContext()),
      dl(module), symbols(module),
      options(module->getAttrOfType<LoweringOptionsAttr>(
          AttrName::LoweringOptions)) {}

LogicalResult ModuleLowering::run() {
  if (failed(lowerModuleAttrs()))
    return failure();
  for (Module nested : module.getOps<Module>())
    return nested.emitError("cannot lower a nested module");
  for (Operation &op : *module.getBody())
    if (auto name = op.getAttrOfType<StringAttr>("sym_name");
        name && name.empty())
      return op.emitError("cannot lower a symbol without a name");
  // Declare everything first, so that bodies and initializers can refer to any
  // symbol.
  for (GlobalOp global : module.getOps<GlobalOp>())
    if (!global.getAliasee() && failed(declareGlobal(global)))
      return failure();
  for (FuncOp func : module.getOps<FuncOp>())
    if (!func.getAliasee() && failed(declareFunction(func)))
      return failure();
  if (failed(lowerAliases()))
    return failure();
  for (GlobalOp global : module.getOps<GlobalOp>())
    if (!global.getAliasee() && failed(lowerGlobalInitializer(global)))
      return failure();
  for (FuncOp func : module.getOps<FuncOp>()) {
    if (func.isDeclaration() || func.getAliasee())
      continue;
    auto *fn =
        llvm::cast<llvm::Function>(llvmModule.getNamedValue(func.getSymName()));
    if (SymbolRefAttr personality = func.getPersonalityAttr()) {
      llvm::GlobalValue *value = getGlobalValue(personality, func.getLoc());
      if (!value)
        return failure();
      fn->setPersonalityFn(value);
    }
    if (failed(FunctionLowering(*this, func, *fn).run()))
      return failure();
  }
  if (failed(lowerCtorDtorList(AttrName::GlobalCtors, "llvm.global_ctors")) ||
      failed(lowerCtorDtorList(AttrName::GlobalDtors, "llvm.global_dtors")))
    return failure();
  lowerGlobalAnnotations();
  return lowerOffloadEntries();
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
            [this](llvm::Instruction *inst) { inserted.push_back(inst); })) {}

LogicalResult FunctionLowering::run() {
  Region &body = func.getBody();
  m.createBlocks(func);
  for (auto [arg, llvmArg] :
       llvm::zip_equal(body.front().getArguments(), fn.args()))
    values[arg] = &llvmArg;
  for (Block &block : llvm::drop_begin(body)) {
    b.SetInsertPoint(get(&block));
    for (BlockArgument arg : block.getArguments()) {
      llvm::Type *type = m.convertType(arg.getType());
      if (!type)
        return m.typeError(arg.getLoc(), arg.getType());
      values[arg] = b.CreatePHI(type, 0);
    }
  }

  // Preorder visits a block after its dominators. Labels may still refer to the
  // blocks that are unreachable from the entry.
  llvm::df_iterator_default_set<Block *> visited;
  for (Block &root : body) {
    if (visited.contains(&root))
      continue;
    isUnreachable = !root.isEntryBlock();
    for (Block *block : llvm::depth_first_ext(&root, visited)) {
      b.SetInsertPoint(get(block));
      for (Operation &op : *block)
        if (failed(lowerOp(&op)))
          return failure();
    }
  }

  // List the incoming edges as a walk of the uses of the block would.
  for (Block &block : llvm::drop_begin(body))
    for (BlockArgument arg : block.getArguments()) {
      auto *phi = llvm::cast<llvm::PHINode>(get(arg));
      auto edges = llvm::to_vector(
          llvm::reverse(llvm::zip(phi->blocks(), phi->incoming_values())));
      SmallVector<std::pair<llvm::BasicBlock *, llvm::Value *>> order;
      for (bool isExtra : {true, false})
        for (auto [from, value] : edges)
          if (extraBlocks.contains(from) == isExtra)
            order.push_back({from, value});
      for (auto [i, edge] : llvm::enumerate(order)) {
        phi->setIncomingBlock(i, edge.first);
        phi->setIncomingValue(i, edge.second);
      }
    }
  return success();
}

llvm::BasicBlock *
FunctionLowering::getTarget(Block *dest, ValueRange args,
                            llvm::SmallPtrSetImpl<Block *> &seen) {
  llvm::BasicBlock *from = b.GetInsertBlock();
  llvm::BasicBlock *target = get(dest);
  SmallVector<llvm::Value *> passed = get(args);
  if (!seen.insert(dest).second && !args.empty()) {
    auto *extra = llvm::BasicBlock::Create(m.ctx, "", &fn);
    extraBlocks.insert(extra);
    for (llvm::Value *&value : passed) {
      auto *phi = llvm::PHINode::Create(value->getType(), 1, "", extra);
      phi->addIncoming(value, from);
      value = phi;
    }
    llvm::UncondBrInst::Create(target, extra);
    from = target = extra;
  }
  for (auto [arg, value] : llvm::zip_equal(dest->getArguments(), passed))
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

LogicalResult FunctionLowering::lowerOp(Operation *op) {
  // Fold as canonicalization would, since not every pipeline runs it.
  if (op->getNumResults() == 1 && !op->hasTrait(OpTrait::ConstantLike)) {
    SmallVector<OpFoldResult, 1> folded;
    if (succeeded(op->fold(folded)) && !folded.empty()) {
      if (auto value = llvm::dyn_cast<Value>(folded.front()))
        return set(op, get(value));
      llvm::Constant *c =
          m.lowerConstant(llvm::cast<Attribute>(folded.front()), op->getLoc());
      return c ? set(op, c) : failure();
    }
  }

  inserted.clear();
  LogicalResult result = failure();
  switch (OpKind(op->getKind())) {
#define LOWER_OP(Op)                                                           \
  case OpKind::Op:                                                             \
    result = lower(llvm::cast<Op>(op));                                        \
    break;
#include "LoweredOps.def"
  default:
    return op->emitError("operation cannot be lowered to LLVM IR");
  }
  if (failed(result) || op->getAttrs().empty())
    return result;
  return attachMetadata(op, inserted);
}

std::unique_ptr<llvm::Module>
cir::direct::translateToLLVMIR(Module module, llvm::LLVMContext &llvmCtx,
                               llvm::vfs::FileSystem *fs,
                               bool disableVerification) {
  llvm::TimeTraceScope scope("Translate CIR to LLVM IR");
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
  if (failed(ModuleLowering(module, *llvmModule).run()))
    return nullptr;
  if (!disableVerification && llvm::verifyModule(*llvmModule, &llvm::errs())) {
    module.emitError("the lowered LLVM IR does not verify");
    return nullptr;
  }
  return llvmModule;
}

// Merges the blocks that only forward control, which flattening structured
// control flow leaves behind.
static void mergeForwardingBlocks(llvm::Function &fn) {
  for (llvm::BasicBlock &block : llvm::make_early_inc_range(fn)) {
    llvm::BasicBlock *pred = block.getSinglePredecessor();
    if (pred && !pred->getTerminator()->hasMetadata(llvm::LLVMContext::MD_loop))
      llvm::MergeBlockIntoPredecessor(&block);
  }
}

std::unique_ptr<llvm::Module> cir::direct::lowerDirectlyFromCIRToLLVMIR(
    Module module, llvm::LLVMContext &llvmCtx, llvm::vfs::FileSystem *fs,
    bool enableOptimizations, bool disableVerification) {
  llvm::TimeTraceScope scope("Lower CIR to LLVM IR");
  PassList passes;
  addPreLoweringPasses(passes);
  if (failed(runPasses(module, passes, /*verifyEach=*/!disableVerification)))
    return nullptr;
  std::unique_ptr<llvm::Module> llvmModule =
      translateToLLVMIR(module, llvmCtx, fs, disableVerification);
  if (llvmModule && enableOptimizations)
    for (llvm::Function &fn : *llvmModule)
      if (!fn.hasOptNone())
        mergeForwardingBlocks(fn);
  return llvmModule;
}
