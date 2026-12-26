//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowering of the OpenMP operations with OpenMPIRBuilder. It asks for the body
// of a construct by a callback, which lowers the region at the given point.
// The bodies of cir.omp.parallel, cir.omp.teams and cir.omp.task are extracted
// to functions once the enclosing function is complete.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/Frontend/OpenMP/OMPIRBuilder.h"

using namespace cir;
using namespace cir::direct;
using llvm::OpenMPIRBuilder;
using InsertPoint = OpenMPIRBuilder::InsertPointTy;
namespace omp = llvm::omp;

ModuleLowering::~ModuleLowering() {
  // After an error, some regions have not been extracted.
  if (ompBuilder)
    ompBuilder->OutlineInfos.clear();
}

OpenMPIRBuilder &ModuleLowering::getOMPBuilder() {
  if (!ompBuilder) {
    ompBuilder = std::make_unique<OpenMPIRBuilder>(llvmModule);
    // A CPU device runs the constructs like the host.
    bool isGPU = llvmModule.getTargetTriple().isGPU();
    ompBuilder->setConfig(llvm::OpenMPIRBuilderConfig(
        /*IsTargetDevice=*/isGPU, isGPU,
        /*OpenMPOffloadMandatory=*/false, /*HasRequiresReverseOffload=*/false,
        /*HasRequiresUnifiedAddress=*/false,
        module->hasAttr(cir::AttrName::OmpUnifiedSharedMemory),
        /*HasRequiresDynamicAllocators=*/false));
    ompBuilder->initialize();
  }
  return *ompBuilder;
}

// Whether the module is for a device, for the time that the offload entries are
// handled.
static llvm::SaveAndRestore<std::optional<bool>>
setTargetDevice(OpenMPIRBuilder &omp, LoweringOptionsAttr options) {
  return {omp.Config.IsTargetDevice,
          options && options.getOpenmpIsTargetDevice()};
}

static llvm::Constant *getIdent(OpenMPIRBuilder &omp,
                                omp::IdentFlag flags = omp::IdentFlag(0)) {
  uint32_t size;
  llvm::Constant *source = omp.getOrCreateDefaultSrcLocStr(size);
  return omp.getOrCreateIdent(source, size, flags);
}

void ModuleLowering::registerOMPOffloadEntries() {
  if (!module->getContext()
           ->hasCreated<OmpTargetRegionAttr, OmpDeclareTargetAttr>())
    return;
  SmallVector<std::pair<OmpTargetRegionAttr, FuncOp>> kernels;
  for (FuncOp func : module.getOps<FuncOp>())
    if (auto region = func->getAttr(cir::AttrName::OmpTargetRegion))
      kernels.push_back({region, func});
  SmallVector<std::pair<OmpDeclareTargetAttr, GlobalOp>> variables;
  for (GlobalOp global : module.getOps<GlobalOp>())
    if (auto attr = global->getAttr(cir::AttrName::OmpDeclareTarget))
      variables.push_back({attr, global});
  if (kernels.empty() && variables.empty())
    return;
  // OpenMPIRBuilder counts the regions of a line again.
  llvm::stable_sort(kernels, [](const auto &a, const auto &b) {
    return a.first.getCount() < b.first.getCount();
  });
  OpenMPIRBuilder &omp = getOMPBuilder();
  llvm::SaveAndRestore restore = setTargetDevice(omp, options);
  llvm::OffloadEntriesInfoManager &entries = omp.OffloadInfoManager;
  for (auto [attr, global] : variables) {
    auto *gv = llvm::cast<llvm::GlobalVariable>(
        llvmModule.getNamedValue(global.getSymName()));
    auto flags =
        attr.getLink()
            ? llvm::OffloadEntriesInfoManager::OMPTargetGlobalVarEntryLink
            : llvm::OffloadEntriesInfoManager::OMPTargetGlobalVarEntryTo;
    bool isDevice = omp.Config.isTargetDevice();
    if (isDevice)
      entries.initializeDeviceGlobalVarEntryInfo(gv->getName(), flags,
                                                 entries.size());
    entries.registerDeviceGlobalVarEntryInfo(
        gv->getName(), isDevice && attr.getLink() ? nullptr : gv,
        llvmModule.getDataLayout().getTypeStoreSize(gv->getValueType()), flags,
        gv->getLinkage());
  }
  for (auto [region, func] : kernels) {
    llvm::TargetRegionEntryInfo info(region.getParent().getValue(),
                                     region.getDevice(), region.getFile(),
                                     region.getLine(), region.getCount());
    if (omp.Config.isTargetDevice())
      entries.initializeTargetRegionEntryInfo(info, entries.size());
    info.Count = 0;
    StringRef name = func.getSymName();
    auto *fn = llvm::cast<llvm::Function>(llvmModule.getNamedValue(name));
    ompKernelIds[fn] = omp.registerTargetRegionFunction(
        info, fn, name, (name + ".region_id").str());
  }
}

LogicalResult ModuleLowering::emitOMPOffloadEntries() {
  if (!ompBuilder)
    return success();
  llvm::SaveAndRestore restore = setTargetDevice(*ompBuilder, options);
  LogicalResult result = success();
  llvm::OpenMPIRBuilder::EmitMetadataErrorReportFunctionTy report =
      [&](auto, const llvm::TargetRegionEntryInfo &info) {
        result = module.emitError("cannot create the offload entry of ")
                 << info.ParentName;
      };
  ompBuilder->createOffloadEntriesAndInfoMetadata(report);
  return result;
}

// CodeExtractor rejects llvm.eh.typeid.for, whose result depends on the landing
// pads of the function. A region has all the landing pads it needs, so its
// calls use another function until it is extracted.
llvm::Value *ModuleLowering::createOMPTypeId(llvm::IRBuilderBase &b,
                                             llvm::Value *info) {
  if (!ompTypeIdFn)
    ompTypeIdFn = llvm::Function::Create(
        llvm::FunctionType::get(b.getInt32Ty(), {info->getType()}, false),
        llvm::Function::ExternalLinkage, "", llvmModule);
  llvm::CallInst *call = b.CreateCall(ompTypeIdFn, {info});
  call->setDoesNotThrow();
  return call;
}

void ModuleLowering::extractOMPRegions(llvm::Function &fn) {
  if (!ompBuilder)
    return;
  ompBuilder->finalize(&fn);
  for (auto &[value, block] : ompBlockAddresses) {
    auto *address = llvm::cast<llvm::Instruction>(value);
    address->replaceAllUsesWith(
        llvm::BlockAddress::get(llvm::cast<llvm::BasicBlock>(block)));
    address->eraseFromParent();
  }
  ompBlockAddresses.clear();
  for (llvm::Value *value : ompTaskEvents) {
    // The parameters are the thread and the task.
    auto *event = llvm::cast<llvm::Instruction>(value);
    llvm::IRBuilder<> b(event);
    llvm::Function *task = event->getFunction();
    event->replaceAllUsesWith(b.CreateCall(
        ompBuilder->getOrCreateRuntimeFunctionPtr(
            omp::OMPRTL___kmpc_task_allow_completion_event),
        {getIdent(*ompBuilder), task->getArg(0), task->getArg(1)}));
    event->eraseFromParent();
  }
  ompTaskEvents.clear();
  if (!ompTypeIdFn)
    return;
  ompTypeIdFn->replaceAllUsesWith(llvm::Intrinsic::getOrInsertDeclaration(
      &llvmModule, llvm::Intrinsic::eh_typeid_for,
      {ompTypeIdFn->getArg(0)->getType()}));
  ompTypeIdFn->eraseFromParent();
  ompTypeIdFn = nullptr;
}

// The builder that lowers an operation at the insertion point of `b`.
OpenMPIRBuilder &FunctionLowering::startOMP() {
  // OpenMPIRBuilder splits the current block, which must not have the allocas.
  if (b.GetInsertBlock() == &getAllocaBlock()) {
    llvm::BasicBlock *block = createBlock();
    b.CreateBr(block);
    startBlock(block);
  }
  return m.getOMPBuilder();
}

static OpenMPIRBuilder::LocationDescription
getInsertPoint(const llvm::IRBuilderBase &b) {
  return {b.saveIP(), llvm::DebugLoc()};
}

// Starts a function for a device. A kernel has a global variable that tells the
// runtime how to launch it.
void FunctionLowering::enterOMPDeviceFunction() {
  if (!m.options || !m.options.getOpenmpIsTargetDevice())
    return;
  bool isGPU = m.llvmModule.getTargetTriple().isGPU();
  ompSharesMemory = isGPU;
  auto region = func->getAttr(cir::AttrName::OmpTargetRegion);
  if (!region)
    return;
  OpenMPIRBuilder &omp = m.getOMPBuilder();
  OpenMPIRBuilder::TargetKernelDefaultAttrs attrs;
  attrs.MinTeams = attrs.MaxTeams = {region.getTeams()};
  attrs.MaxThreads = {region.getThreads()};
  if (!isGPU) {
    omp.emitKernelEnvironment(getInsertPoint(b), attrs);
    return;
  }
  ompSharesMemory = !region.getSpmd();
  if (region.getSpmd())
    attrs.ExecFlags = omp::OMP_TGT_EXEC_MODE_SPMD;
  b.restoreIP(omp.createTargetInit(getInsertPoint(b), attrs));
  ompKernelStart = b.GetInsertBlock();
}

// The runtime frees in the reverse order.
void FunctionLowering::freeOMPSharedVariables() {
  for (auto [variable, size] : llvm::reverse(ompSharedVariables))
    b.CreateCall(m.getOMPBuilder().getOrCreateRuntimeFunctionPtr(
                     omp::OMPRTL___kmpc_free_shared),
                 {variable, size});
}

// Emits what a function for a device does before it returns.
void FunctionLowering::leaveOMPDeviceFunction() {
  freeOMPSharedVariables();
  if (ompKernelStart)
    m.getOMPBuilder().createTargetDeinit(getInsertPoint(b));
}

// Whether other threads may use a variable: a `parallel` in its scope does, or
// its address is stored or passed to a function.
static bool isSharedVariable(AllocaOp op, Users &users) {
  SmallVector<Value> pointers = {op.getResult()};
  while (!pointers.empty()) {
    Value pointer = pointers.pop_back_val();
    for (OpOperand *use : users.getUses(pointer)) {
      Operation user = use->getOwner();
      for (Operation parent = user.getParentOp();
           parent && parent != op->getParentOp(); parent = parent.getParentOp())
        if (llvm::isa<OmpParallelOp>(parent))
          return true;
      if (auto store = llvm::dyn_cast<StoreOp>(user)) {
        if (store.getValue() == pointer)
          return true;
      } else if (llvm::isa<CallOp>(user)) {
        return true;
      } else if (!llvm::isa<LoadOp>(user)) {
        for (Value result : user.getResults())
          if (llvm::isa<PointerType>(result.getType(op)))
            pointers.push_back(result);
      }
    }
  }
  return false;
}

// Creates a variable in memory that all the threads of a team can use, unlike
// the stack of a GPU's thread.
bool FunctionLowering::emitOMPSharedVariable(AllocaOp op) {
  const llvm::DataLayout &layout = m.llvmModule.getDataLayout();
  llvm::Type *type = m.convertTypeForMemory(op.getAllocaType());
  if (!type ||
      (layout.getAllocaAddrSpace() && !llvm::all_of(users.getUses(op),
                                                    [](OpOperand *use) {
                                                      return isa<CastOp>(
                                                          use->getOwner());
                                                    })) ||
      !isSharedVariable(op, users))
    return false;
  llvm::IRBuilderBase::InsertPointGuard guard(b);
  if (allocaBlock) {
    b.SetInsertPoint(allocaBlock->getTerminator());
  } else {
    llvm::BasicBlock *start =
        ompKernelStart ? ompKernelStart : &fn.getEntryBlock();
    b.SetInsertPoint(start->getFirstInsertionPt());
  }
  llvm::Value *size = b.getInt64(layout.getTypeAllocSize(type));
  llvm::CallInst *variable =
      b.CreateCall(m.getOMPBuilder().getOrCreateRuntimeFunctionPtr(
                       omp::OMPRTL___kmpc_alloc_shared),
                   {size});
  variable->addRetAttr(llvm::Attribute::getWithAlignment(
      b.getContext(), llvm::Align(op.getAlignment())));
  ompSharedVariables.push_back({variable, size});
  values[op.getResult()] = variable;
  return true;
}

// Where OpenMPIRBuilder may create allocas.
static InsertPoint getAllocaPoint(llvm::BasicBlock &block) {
  return InsertPoint(block.getTerminator()->getIterator());
}

static llvm::Error skipFinalization(InsertPoint) {
  return llvm::Error::success();
}

// Continues where OpenMPIRBuilder left off. An error has been reported.
LogicalResult
FunctionLowering::continueAfterOMP(llvm::Expected<InsertPoint> point) {
  if (!point) {
    llvm::consumeError(point.takeError());
    return failure();
  }
  llvm::BasicBlock *block = point->getNodeParent();
  // The end of a loop with chunks branches to the block after it.
  if (block->hasTerminator())
    block =
        llvm::cast<llvm::UncondBrInst>(block->getTerminator())->getSuccessor();
  b.SetInsertPoint(block);
  return success();
}

// Lowers the body of a construct in the block of `point`, which ends with a
// branch to what follows the body.
llvm::Error FunctionLowering::lowerOMPBody(Region body, InsertPoint point) {
  llvm::BasicBlock *start = point.getNodeParent();
  llvm::Instruction *br = start->getTerminator();
  llvm::SaveAndRestore before(insertBefore, br->getSuccessor(0));
  br->removeFromParent();
  b.SetInsertPoint(start);
  llvm::BasicBlock *end = createBlock();
  LogicalResult result = success();
  {
    Scope s(*this);
    s.dests[Exit::Yield] = s.dests[Exit::Continue] = end;
    result = lowerRegion(body);
  }
  if (succeeded(result) && allocaBlock)
    result = emitTerminateBlocks();
  startBlock(end);
  b.Insert(br);
  return succeeded(result)
             ? llvm::Error::success()
             : llvm::createStringError("the error has been reported");
}

// As above, for a body that is extracted. It shares no blocks and no allocas
// for temporaries with the code around it.
llvm::Error FunctionLowering::lowerOMPFunction(Region body, InsertPoint allocas,
                                               InsertPoint point) {
  llvm::SaveAndRestore s1(allocaBlock, allocas.getNodeParent());
  llvm::SaveAndRestore<llvm::AllocaInst *> s2(lastAlloca, nullptr);
  llvm::SaveAndRestore<llvm::AllocaInst *> s3(cleanupDestSlot, nullptr);
  llvm::SaveAndRestore<llvm::BasicBlock *> s4(terminateLandingPad, nullptr);
  llvm::SaveAndRestore<ExceptionBlock> s5(terminateHandler, ExceptionBlock());
  llvm::SaveAndRestore s6(ompSharedVariables, {});
  llvm::Error result = lowerOMPBody(body, point);
  if (!ompSharedVariables.empty()) {
    b.SetInsertPoint(b.GetInsertBlock()->getTerminator());
    freeOMPSharedVariables();
  }
  return result;
}

auto FunctionLowering::getOMPBody(Region body) {
  return [this, body](InsertPoint, InsertPoint point,
                      ArrayRef<llvm::BasicBlock *>) {
    return lowerOMPBody(body, point);
  };
}

auto FunctionLowering::getOMPFunction(Region body) {
  return [this, body](InsertPoint allocas, InsertPoint point,
                      ArrayRef<llvm::BasicBlock *>) {
    return lowerOMPFunction(body, allocas, point);
  };
}

LogicalResult FunctionLowering::lower(OmpParallelOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPFunction(op.getBody());
  auto share = [](InsertPoint, InsertPoint point, llvm::Value &,
                  llvm::Value &inner, llvm::Value *&replacement) {
    replacement = &inner;
    return point;
  };
  return continueAfterOMP(omp.createParallel(
      getInsertPoint(b), getAllocaPoint(getAllocaBlock()), {}, body, share,
      skipFinalization, getOptional(op.getIfCond()),
      getOptional(op.getNumThreads()), omp::ProcBindKind(op.getProcBind()),
      /*IsCancellable=*/false));
}

LogicalResult FunctionLowering::lower(OmpTeamsOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPFunction(op.getBody());
  return continueAfterOMP(omp.createTeams(
      getInsertPoint(b), body, getOptional(op.getNumTeamsLower()),
      getOptional(op.getNumTeams()), getOptional(op.getThreadLimit()),
      getOptional(op.getIfCond())));
}

namespace {
// Adds the blocks that branches refer to but that are not emitted yet to a
// function, because OpenMPIRBuilder runs analyses on it.
struct PendingBlocks {
  SmallVector<llvm::BasicBlock *> blocks;

  explicit PendingBlocks(llvm::Function &fn) {
    for (llvm::BasicBlock &block : fn)
      if (block.hasTerminator())
        for (llvm::BasicBlock *successor : llvm::successors(&block))
          if (!successor->getParent()) {
            successor->insertInto(&fn);
            blocks.push_back(successor);
          }
  }
  ~PendingBlocks() {
    for (llvm::BasicBlock *block : blocks)
      block->removeFromParent();
  }
};
} // namespace

LogicalResult FunctionLowering::lower(OmpLoopOp op) {
  OpenMPIRBuilder &omp = startOMP();
  // The runtime of a GPU does not tell which thread runs the last iteration.
  bool storesLast = op.getLast() && m.llvmModule.getTargetTriple().isGPU();
  if (storesLast)
    b.CreateStore(b.getInt8(0), get(op.getLast()));
  auto body = [&](InsertPoint point, llvm::Value *iv) {
    values[op.getBody().front().getArgument(0)] = iv;
    if (storesLast) {
      llvm::IRBuilder<> bodyBuilder(point.getNodeParent()->getTerminator());
      llvm::Value *next =
          bodyBuilder.CreateAdd(iv, llvm::ConstantInt::get(iv->getType(), 1));
      llvm::Value *isLast =
          bodyBuilder.CreateICmpEQ(next, get(op.getNumIterations()));
      // An iteration of the thread after it, if any, must not reset it.
      llvm::Value *last = get(op.getLast());
      bodyBuilder.CreateStore(
          bodyBuilder.CreateOr(
              bodyBuilder.CreateLoad(bodyBuilder.getInt8Ty(), last),
              bodyBuilder.CreateZExt(isLast, bodyBuilder.getInt8Ty())),
          last);
    }
    return lowerOMPBody(op.getBody(), point);
  };
  llvm::Expected<llvm::CanonicalLoopInfo *> loop = omp.createCanonicalLoop(
      getInsertPoint(b), body, get(op.getNumIterations()));
  if (!loop)
    return continueAfterOMP(loop.takeError());

  PendingBlocks pendingBlocks(fn);
  bool isSimd = op.getKind() == OmpLoopKind::Simd;
  // The iterations are not independent if they have ordered parts.
  auto hasOrdered = [&] {
    bool found = false;
    op.getBody().walk([&](OmpOrderedOp) { found = true; });
    return found;
  };
  if ((isSimd || op.getSimd()) && !hasOrdered()) {
    auto getLength = [&](std::optional<uint64_t> length) {
      return length ? b.getInt64(*length) : nullptr;
    };
    omp.applySimd(*loop, {}, /*IfCond=*/nullptr,
                  omp::OrderKind::OMP_ORDER_unknown, getLength(op.getSimdlen()),
                  getLength(op.getSafelen()));
  }
  if (isSimd)
    return continueAfterOMP((*loop)->getAfterIP());

  bool isDistribute = op.getKind() == OmpLoopKind::Distribute;
  llvm::Value *chunk = getOptional(op.getChunk());
  // The dynamic schedules put the preheader in a loop over the chunks.
  llvm::Instruction *beforeLoop =
      (*loop)->getPreheader()->getSinglePredecessor()->getTerminator();
  llvm::Instruction *latch = (*loop)->getLatch()->getTerminator();
  InsertPoint allocas = getAllocaPoint(getAllocaBlock());
  if (failed(continueAfterOMP(omp.applyWorkshareLoop(
          llvm::DebugLoc(), *loop, allocas, /*NeedsBarrier=*/false,
          omp::ScheduleKind(op.getSchedule()), isDistribute ? nullptr : chunk,
          /*HasSimdModifier=*/false, op.getMonotonic(), op.getNonmonotonic(),
          op.getOrdered(),
          isDistribute ? omp::WorksharingLoopType::DistributeStaticLoop
                       : omp::WorksharingLoopType::ForStaticLoop,
          /*NoLoop=*/false, /*HasDistSchedule=*/isDistribute && chunk,
          isDistribute ? chunk : nullptr))))
    return failure();
  // OpenMPIRBuilder marks the iterations of a chunk as independent.
  if (chunk && !op.getSimd())
    latch->setMetadata(llvm::LLVMContext::MD_loop, nullptr);
  if (op.getLast() && !storesLast) {
    // The runtime may not set it for a thread without iterations, and sets it
    // for the only thread of a team even if there are none.
    llvm::Value *slot = (*loop)->getLastIter();
    new llvm::StoreInst(b.getInt32(0), slot, beforeLoop->getIterator());
    llvm::Value *isLast = b.CreateAnd(
        b.CreateICmpNE(b.CreateLoad(b.getInt32Ty(), slot), b.getInt32(0)),
        b.CreateIsNotNull(get(op.getNumIterations())));
    Type type = llvm::cast<PointerType>(op.getLast().getType(op)).getPointee();
    b.CreateAlignedStore(emitToMemory(isLast, type), get(op.getLast()),
                         getMemoryAlign(type));
  }
  return success();
}

LogicalResult FunctionLowering::lower(OmpSingleOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  SmallVector<llvm::Value *, 1> lists;
  SmallVector<llvm::Function *, 1> copyFns;
  if (Value list = op.getCopyList()) {
    lists.push_back(get(list));
    copyFns.push_back(llvm::cast<llvm::Function>(
        m.getGlobalValue(op.getCopyFnAttr(), op.getLoc())));
  }
  return continueAfterOMP(omp.createSingle(getInsertPoint(b), body,
                                           skipFinalization, /*IsNowait=*/true,
                                           lists, copyFns));
}

LogicalResult FunctionLowering::lower(OmpMasterOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  return continueAfterOMP(
      omp.createMaster(getInsertPoint(b), body, skipFinalization));
}

LogicalResult FunctionLowering::lower(OmpMaskedOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  return continueAfterOMP(omp.createMasked(
      getInsertPoint(b), body, skipFinalization, get(op.getFilter())));
}

LogicalResult FunctionLowering::lower(OmpCriticalOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  return continueAfterOMP(omp.createCritical(
      getInsertPoint(b), body, skipFinalization, op.getName().value_or(""),
      op.getHint() ? b.getInt32(op.getHint()) : nullptr));
}

LogicalResult FunctionLowering::lower(OmpOrderedOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  return continueAfterOMP(omp.createOrderedThreadsSimd(
      getInsertPoint(b), body, skipFinalization, /*IsThreads=*/!op.getSimd()));
}

LogicalResult FunctionLowering::lower(OmpTaskgroupOp op) {
  OpenMPIRBuilder &omp = startOMP();
  auto body = getOMPBody(op.getBody());
  return continueAfterOMP(omp.createTaskgroup(
      getInsertPoint(b), getAllocaPoint(getAllocaBlock()), {}, body));
}

static OpenMPIRBuilder::DependenciesInfo getDependencies(llvm::Value *array,
                                                         llvm::Value *count) {
  OpenMPIRBuilder::DependenciesInfo result;
  result.DepArray = array;
  result.NumDeps = count;
  return result;
}

LogicalResult FunctionLowering::lower(OmpTaskOp op) {
  OpenMPIRBuilder &omp = startOMP();
  llvm::Value *event = getOptional(op.getDetach());
  llvm::SaveAndRestore restoreEvent(ompEvent,
                                    event ? b.CreateFreeze(event) : nullptr);
  llvm::Value *ifCond = getOptional(op.getIfCond());
  // For a constant 0, createTask makes a merged task, which the runtime defers
  // if it has to wait for others.
  if (ifCond && op.getDependences())
    ifCond = b.CreateFreeze(ifCond);
  auto body = getOMPFunction(op.getBody());
  return continueAfterOMP(omp.createTask(
      getInsertPoint(b), getAllocaPoint(getAllocaBlock()), {}, body,
      /*Tied=*/!op.getUntied(), getOptional(op.getFinal()), ifCond,
      getDependencies(getOptional(op.getDependences()),
                      getOptional(op.getNumDependences())),
      /*Affinities=*/{}, op.getMergeable(), event,
      getOptional(op.getPriority())));
}

LogicalResult FunctionLowering::lower(OmpTaskEventOp op) {
  // The task only has a second parameter if it uses values from outside.
  llvm::Value *event = b.CreateFreeze(ompEvent);
  m.ompTaskEvents.push_back(event);
  return set(op, event);
}

LogicalResult FunctionLowering::lower(OmpTaskwaitOp op) {
  startOMP().createTaskwait(
      getInsertPoint(b),
      getDependencies(getOptional(op.getDependences()),
                      getOptional(op.getNumDependences())),
      op.getNowait());
  return success();
}

LogicalResult FunctionLowering::lower(OmpTaskyieldOp op) {
  startOMP().createTaskyield(getInsertPoint(b));
  return success();
}

LogicalResult FunctionLowering::lower(OmpFlushOp op) {
  startOMP().createFlush(getInsertPoint(b));
  return success();
}

static omp::IdentFlag getIdentFlag(OmpBarrierKind kind) {
  switch (kind) {
  case OmpBarrierKind::Explicit:
    return omp::OMP_IDENT_FLAG_BARRIER_EXPL;
  case OmpBarrierKind::Implicit:
    return omp::OMP_IDENT_FLAG_BARRIER_IMPL;
  case OmpBarrierKind::For:
    return omp::OMP_IDENT_FLAG_BARRIER_IMPL_FOR;
  case OmpBarrierKind::Sections:
    return omp::OMP_IDENT_FLAG_BARRIER_IMPL_SECTIONS;
  case OmpBarrierKind::Single:
    return omp::OMP_IDENT_FLAG_BARRIER_IMPL_SINGLE;
  }
  llvm_unreachable("unknown barrier kind");
}

// Calls `callee` with a source location, the thread and `args`.
static llvm::CallInst *callOMP(OpenMPIRBuilder &omp, llvm::IRBuilderBase &b,
                               omp::RuntimeFunction callee,
                               omp::IdentFlag flags,
                               ArrayRef<llvm::Value *> args) {
  omp.updateToLocation(getInsertPoint(b));
  SmallVector<llvm::Value *> operands{getIdent(omp, flags),
                                      omp.getOrCreateThreadID(getIdent(omp))};
  llvm::append_range(operands, args);
  llvm::CallInst *call = omp.createRuntimeFunctionCall(
      omp.getOrCreateRuntimeFunctionPtr(callee), operands);
  b.restoreIP(omp.Builder.saveIP());
  return call;
}

LogicalResult FunctionLowering::lower(OmpBarrierOp op) {
  callOMP(startOMP(), b, omp::OMPRTL___kmpc_barrier, getIdentFlag(op.getKind()),
          {});
  return success();
}

LogicalResult FunctionLowering::lower(OmpCancelBarrierOp op) {
  return set(op, b.CreateIsNotNull(callOMP(startOMP(), b,
                                           omp::OMPRTL___kmpc_cancel_barrier,
                                           getIdentFlag(op.getKind()), {})));
}

LogicalResult FunctionLowering::lower(OmpCancelOp op) {
  llvm::Value *region = b.getInt32(llvm::to_underlying(op.getRegion()));
  return set(op, b.CreateIsNotNull(callOMP(
                     startOMP(), b,
                     op.getPoint() ? omp::OMPRTL___kmpc_cancellationpoint
                                   : omp::OMPRTL___kmpc_cancel,
                     omp::IdentFlag(0), {region})));
}

// if (__kmpc_reduce_nowait(..., priv, combine_fn, &lock) == 1) {
//   combine_fn(shared, priv);
//   __kmpc_end_reduce_nowait(..., &lock);
// }
LogicalResult FunctionLowering::lower(OmpReduceOp op) {
  if (m.llvmModule.getTargetTriple().isGPU())
    return op.emitError("NYI: OpenMP reduction on a GPU");
  OpenMPIRBuilder &omp = startOMP();
  auto *combine = llvm::cast<llvm::Function>(
      m.getGlobalValue(op.getCombineFnAttr(), op.getLoc()));
  llvm::Constant *ident = getIdent(omp);
  omp.Builder.SetInsertPoint(b.GetInsertBlock());
  llvm::Value *thread = omp.getOrCreateThreadID(ident);
  llvm::Value *lock = omp.getOrCreateInternalVariable(
      omp.KmpCriticalNameTy, ".gomp_critical_user_.reduction.var");
  const llvm::DataLayout &layout = m.llvmModule.getDataLayout();
  llvm::Value *priv = get(op.getPriv());
  llvm::Value *bytes = llvm::ConstantInt::get(
      layout.getIntPtrType(m.ctx), op.getCount() * layout.getPointerSize());
  llvm::Value *method = omp.createRuntimeFunctionCall(
      omp.getOrCreateRuntimeFunctionPtr(omp::OMPRTL___kmpc_reduce_nowait),
      {ident, thread, b.getInt32(op.getCount()), bytes, priv, combine, lock});
  llvm::BasicBlock *then = createBlock(), *end = createBlock();
  b.CreateCondBr(b.CreateICmpEQ(method, b.getInt32(1)), then, end);
  startBlock(then);
  b.CreateCall(combine, {get(op.getShared()), priv});
  omp.Builder.SetInsertPoint(then);
  omp.createRuntimeFunctionCall(
      omp.getOrCreateRuntimeFunctionPtr(omp::OMPRTL___kmpc_end_reduce_nowait),
      {ident, thread, lock});
  b.CreateBr(end);
  startBlock(end);
  return success();
}

//===----------------------------------------------------------------------===//
// Offloading
//===----------------------------------------------------------------------===//

template <typename MapOp, typename Maps>
void FunctionLowering::getOMPMaps(MapOp op, Maps &maps) {
  auto getAll = [&](OperandRange operands) {
    return llvm::map_to_vector<4>(operands, [&](Value v) { return get(v); });
  };
  maps.BasePointers = getAll(op.getBases());
  maps.Pointers = getAll(op.getPointers());
  maps.Sizes = getAll(op.getSizes());
  for (int64_t type : op.getMapTypes())
    maps.Types.push_back(omp::OpenMPOffloadMappingFlags(type));
  maps.DevicePointers.resize(maps.Types.size(),
                             OpenMPIRBuilder::DeviceInfoTy::None);
  maps.HasAttachPtr.resize(maps.Types.size());
}

template <typename MapOp>
llvm::Function *ModuleLowering::getOMPMapper(MapOp op, unsigned entry) {
  auto name = op.getMappers()
                  ? dyn_cast<SymbolRefAttr>((*op.getMappers())[entry])
                  : SymbolRefAttr();
  if (!name)
    return nullptr;
  return llvm::cast<llvm::Function>(getGlobalValue(name, op.getLoc()));
}

// Fills the arrays that the runtime reads the maps from.
template <typename MapOp, typename RuntimeArgs>
void FunctionLowering::emitOMPMaps(MapOp op, RuntimeArgs &args) {
  OpenMPIRBuilder &omp = startOMP();
  OpenMPIRBuilder::MapInfosTy maps;
  getOMPMaps(op, maps);
  OpenMPIRBuilder::TargetDataInfo info;
  llvm::cantFail(omp.emitOffloadingArraysAndArgs(
      getAllocaPoint(getAllocaBlock()), b.saveIP(), info, args, maps,
      [&](unsigned i) -> llvm::Expected<llvm::Function *> {
        llvm::Function *mapper = m.getOMPMapper(op, i);
        info.HasMapper |= mapper != nullptr;
        return mapper;
      }));
}

// Lowers the body of a mapper at `point` in a function that OpenMPIRBuilder
// creates.
template <typename Maps>
LogicalResult FunctionLowering::lowerOMPMapper(InsertPoint point,
                                               llvm::Value *element,
                                               Maps &maps) {
  b.restoreIP(point);
  Block body = func.getBody().front();
  values[body.getArgument(0)] = element;
  auto op = cast<OmpMapperOp>(body.getTerminator());
  for (Operation o : body.without_terminator())
    if (failed(lowerOp(o)))
      return failure();
  getOMPMaps(op, maps);
  for (int64_t i : op.getAttached())
    maps.HasAttachPtr[i] = true;
  m.getOMPBuilder().Builder.restoreIP(b.saveIP());
  return success();
}

LogicalResult ModuleLowering::lowerOMPMapper(FuncOp func, OmpMapperOp op,
                                             llvm::Function &fn) {
  OpenMPIRBuilder::MapInfosTy maps;
  std::string name = fn.getName().str();
  fn.setName("");
  llvm::Expected<llvm::Function *> mapper =
      getOMPBuilder().emitUserDefinedMapper(
          [&](InsertPoint point, llvm::Value *element,
              llvm::Value *) -> OpenMPIRBuilder::MapInfosOrErrorTy {
            if (failed(FunctionLowering(*this, func,
                                        *point.getNodeParent()->getParent())
                           .lowerOMPMapper(point, element, maps)))
              return llvm::createStringError("");
            return maps;
          },
          convertTypeForMemory(
              cast<PointerType>(func.getArgumentTypes()[0]).getPointee()),
          name, [&](unsigned i) { return getOMPMapper(op, i); },
          /*PreserveMemberOfFlags=*/false,
          /*PropagatePresentToPointeeStorage=*/op.getPresentPointees());
  if (!mapper) {
    llvm::consumeError(mapper.takeError());
    return failure();
  }
  fn.replaceAllUsesWith(*mapper);
  fn.eraseFromParent();
  return success();
}

LogicalResult FunctionLowering::lower(OmpTargetOp op) {
  auto kernel = llvm::cast_or_null<llvm::Function>(
      m.getGlobalValue(op.getKernelAttr(), op.getLoc()));
  if (!kernel)
    return failure();
  auto callKernel = [&] {
    SmallVector<llvm::Value *> args;
    for (auto [base, type] : llvm::zip(op.getBases(), op.getMapTypes())) {
      if (!(type &
            int64_t(omp::OpenMPOffloadMappingFlags::OMP_MAP_TARGET_PARAM)))
        continue;
      llvm::Value *arg = get(base);
      llvm::Type *paramType = kernel->getArg(args.size())->getType();
      args.push_back(paramType->isIntegerTy() ? b.CreatePtrToInt(arg, paramType)
                                              : arg);
    }
    b.CreateCall(kernel, args)->setCallingConv(kernel->getCallingConv());
  };
  llvm::Value *ifCond = getOptional(op.getIfCond());
  if (auto *constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(ifCond)) {
    if (constant->isZero()) {
      callKernel();
      return success();
    }
    ifCond = nullptr;
  }
  llvm::BasicBlock *end = nullptr;
  if (ifCond) {
    llvm::BasicBlock *launch = createBlock(), *fallback = createBlock();
    end = createBlock();
    b.CreateCondBr(ifCond, launch, fallback);
    startBlock(fallback);
    callKernel();
    b.CreateBr(end);
    startBlock(launch);
  }

  OpenMPIRBuilder::TargetDataRTArgs maps;
  emitOMPMaps(op, maps);
  llvm::Value *numTeams = getOptional(op.getNumTeams(), b.getInt32(-1));
  llvm::Value *numThreads = getOptional(op.getNumThreads(), b.getInt32(0));
  OpenMPIRBuilder::TargetKernelArgs args(
      op.getMapTypes().size(), maps,
      getOptional(op.getNumIterations(), b.getInt64(0)), numTeams, numThreads,
      /*DynCGroupMem=*/b.getInt32(0), op.getNowait(), /*StrictBlocks=*/false,
      /*StrictThreads=*/false, omp::OMPDynGroupprivateFallbackType::Abort);
  OpenMPIRBuilder &omp = startOMP();
  if (failed(continueAfterOMP(omp.emitKernelLaunch(
          getInsertPoint(b), m.ompKernelIds.lookup(kernel),
          [&](InsertPoint point) -> OpenMPIRBuilder::InsertPointOrErrorTy {
            b.restoreIP(point);
            callKernel();
            return b.saveIP();
          },
          args,
          getOptional(op.getDevice(), b.getInt64(omp::OMP_DEVICEID_UNDEF)),
          getIdent(omp), getAllocaPoint(getAllocaBlock())))))
    return failure();
  if (end) {
    b.CreateBr(end);
    startBlock(end);
  }
  return success();
}

LogicalResult FunctionLowering::lower(OmpTargetDataOp op) {
  OpenMPIRBuilder::TargetDataRTArgs maps;
  emitOMPMaps(op, maps);
  OpenMPIRBuilder &omp = startOMP();
  b.CreateCall(
      omp.getOrCreateRuntimeFunctionPtr(
          op.getKind() == OmpDataKind::Begin
              ? omp::OMPRTL___tgt_target_data_begin_mapper
          : op.getKind() == OmpDataKind::End
              ? omp::OMPRTL___tgt_target_data_end_mapper
              : omp::OMPRTL___tgt_target_data_update_mapper),
      {getIdent(omp),
       getOptional(op.getDevice(), b.getInt64(omp::OMP_DEVICEID_UNDEF)),
       b.getInt32(op.getMapTypes().size()), maps.BasePointersArray,
       maps.PointersArray, maps.SizesArray, maps.MapTypesArray,
       maps.MapNamesArray, maps.MappersArray});
  unsigned result = 0;
  for (auto [i, type] : llvm::enumerate(op.getMapTypes()))
    if (type & int64_t(omp::OpenMPOffloadMappingFlags::OMP_MAP_RETURN_PARAM))
      values[op.getDevicePointers()[result++]] = b.CreateLoad(
          b.getPtrTy(), b.CreateConstInBoundsGEP1_32(
                            b.getPtrTy(), maps.BasePointersArray, i));
  return success();
}
