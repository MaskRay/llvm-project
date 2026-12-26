//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Memory accesses, address computations, and what CIR computes from them.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/MemoryModelRelaxationAnnotations.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/TargetParser/AtomicScope.h"

using namespace cir;
using namespace cir::direct;
using llvm::GEPNoWrapFlags;
using llvm::IRBuilderBase;
using llvm::LLVMContext;
namespace Intrinsic = llvm::Intrinsic;

//===----------------------------------------------------------------------===//
// Values in memory
//===----------------------------------------------------------------------===//

// Drops elements at the end, or adds poison ones.
static llvm::Value *resizeVector(IRBuilderBase &b, llvm::Value *v,
                                 unsigned size) {
  unsigned oldSize =
      llvm::cast<llvm::FixedVectorType>(v->getType())->getNumElements();
  if (oldSize == size)
    return v;
  SmallVector<int> mask(size, llvm::PoisonMaskElem);
  for (unsigned i = 0, e = std::min(size, oldSize); i != e; ++i)
    mask[i] = i;
  return b.CreateShuffleVector(v, mask);
}

// The fixed-length vector of bool that `type` is, or null.
static VectorType getFixedBoolVector(Type type) {
  auto vecTy = llvm::dyn_cast<VectorType>(type);
  return vecTy && llvm::isa<BoolType>(vecTy.getElementType()) &&
                 !vecTy.isScalable()
             ? vecTy
             : VectorType();
}

llvm::Value *FunctionLowering::emitFromMemory(llvm::Value *v, Type type) {
  if (llvm::isa<BoolType>(type))
    return createIntCast(v, 1, /*isSigned=*/false);
  if (VectorType vecTy = getFixedBoolVector(type)) {
    unsigned bits = v->getType()->getIntegerBitWidth();
    v = b.CreateBitCast(v, llvm::FixedVectorType::get(b.getInt1Ty(), bits));
    return resizeVector(b, v, vecTy.getFixedSize());
  }
  if (isBitIntType(type))
    return createIntCast(v, llvm::cast<IntType>(type).getWidth(),
                         /*isSigned=*/false);
  return v;
}

llvm::Value *FunctionLowering::emitToMemory(llvm::Value *v, Type type) {
  if (llvm::isa<BoolType>(type))
    return createIntCast(v, m.dl.getTypeSizeInBits(type), /*isSigned=*/false);
  if (VectorType vecTy = getFixedBoolVector(type)) {
    unsigned bits = vecTy.getBoolStorageWidth();
    return b.CreateBitCast(resizeVector(b, v, bits), b.getIntNTy(bits));
  }
  if (isBitIntType(type)) {
    auto intTy = llvm::cast<IntType>(type);
    return createIntCast(v, intTy.getStorageTypeWidth(m.dl), intTy.isSigned());
  }
  return v;
}

llvm::Align FunctionLowering::getMemoryAlign(Type type) {
  if (isBitIntType(type) || llvm::isa<SveCountType>(type))
    return llvm::Align(m.dl.getTypeLanguageAlignment(type));
  if (auto vector = llvm::dyn_cast<VectorType>(type);
      vector && !llvm::isa<BoolType>(vector.getElementType()))
    return m.dl.getABITypeAlign(type);
  return m.llvmModule.getDataLayout().getABITypeAlign(
      m.convertTypeForLoadStore(type));
}

//===----------------------------------------------------------------------===//
// Loads and stores
//===----------------------------------------------------------------------===//

static llvm::AtomicOrdering convertOrdering(MemOrder order) {
  switch (order) {
  case MemOrder::Relaxed:
    return llvm::AtomicOrdering::Monotonic;
  case MemOrder::Consume:
  case MemOrder::Acquire:
    return llvm::AtomicOrdering::Acquire;
  case MemOrder::Release:
    return llvm::AtomicOrdering::Release;
  case MemOrder::AcquireRelease:
    return llvm::AtomicOrdering::AcquireRelease;
  case MemOrder::SequentiallyConsistent:
    return llvm::AtomicOrdering::SequentiallyConsistent;
  }
  llvm_unreachable("unknown memory order");
}

static llvm::AtomicScope convertScope(SyncScopeKind scope) {
  switch (scope) {
  case SyncScopeKind::SingleThread:
  case SyncScopeKind::HIPSingleThread:
    return llvm::AtomicScope::Single;
  case SyncScopeKind::Wavefront:
  case SyncScopeKind::HIPWavefront:
  case SyncScopeKind::OpenCLSubGroup:
    return llvm::AtomicScope::Wavefront;
  case SyncScopeKind::Workgroup:
  case SyncScopeKind::HIPWorkgroup:
  case SyncScopeKind::OpenCLWorkGroup:
    return llvm::AtomicScope::Workgroup;
  case SyncScopeKind::Cluster:
  case SyncScopeKind::HIPCluster:
    return llvm::AtomicScope::Cluster;
  case SyncScopeKind::Device:
  case SyncScopeKind::HIPAgent:
  case SyncScopeKind::OpenCLDevice:
    return llvm::AtomicScope::Device;
  case SyncScopeKind::System:
  case SyncScopeKind::HIPSystem:
  case SyncScopeKind::OpenCLAllSVMDevices:
    return llvm::AtomicScope::System;
  }
  llvm_unreachable("unknown sync scope");
}

static llvm::SyncScope::ID getSyncScopeID(ModuleLowering &m,
                                          std::optional<SyncScopeKind> kind) {
  if (!kind)
    return llvm::SyncScope::System;
  llvm::AtomicScope scope = convertScope(*kind);
  std::optional<StringRef> name;
  if (std::optional<llvm::Triple> triple = getTripleFromModule(m.module))
    name = llvm::getAtomicScopeIRString(*triple, scope);
  return m.ctx.getOrInsertSyncScopeID(
      name.value_or(scope == llvm::AtomicScope::Single ? "singlethread" : ""));
}

// Applies what cir.load and cir.store have in common.
template <typename OpT, typename InstT>
static void setAccessInfo(ModuleLowering &m, OpT op, InstT &inst) {
  if (std::optional<MemOrder> order = op.getMemOrder())
    inst.setAtomic(convertOrdering(*order),
                   getSyncScopeID(m, op.getSyncScope()));
  if (op.getIsNontemporal())
    inst.setMetadata(
        LLVMContext::MD_nontemporal,
        llvm::MDNode::get(
            m.ctx, llvm::MDBuilder(m.ctx).createConstant(llvm::ConstantInt::get(
                       llvm::Type::getInt32Ty(m.ctx), 1))));
  if (TBAATagAttr tbaa = op.getTbaaAttr())
    inst.setMetadata(LLVMContext::MD_tbaa, m.lowerTBAATag(tbaa));
}

LogicalResult FunctionLowering::lower(LoadOp op) {
  llvm::Type *type = m.convertTypeForLoadStore(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  llvm::MaybeAlign align = op.getAlignment()
                               ? llvm::MaybeAlign(*op.getAlignment())
                               : getMemoryAlign(op.getType());
  llvm::LoadInst *load =
      b.CreateAlignedLoad(type, get(op.getAddr()), align, op.getIsVolatile());
  setAccessInfo(m, op, *load);
  if (op.getInvariant())
    load->setMetadata(LLVMContext::MD_invariant_load,
                      llvm::MDNode::get(m.ctx, {}));
  llvm::Value *result = emitFromMemory(load, op.getType());
  if (load->getPointerOperand() == returnSlot)
    returnSlotAccesses[result] = load;
  // The conversion has no metadata.
  inserted = {load};
  return set(op, result);
}

LogicalResult FunctionLowering::lower(StoreOp op) {
  Type type = op.getValue().getType(op);
  if (!m.convertTypeForLoadStore(type))
    return op.emitError()
           << "NYI: lowering store of a type with no memory representation";
  llvm::MaybeAlign align = op.getAlignment()
                               ? llvm::MaybeAlign(*op.getAlignment())
                               : getMemoryAlign(type);
  llvm::StoreInst *store =
      b.CreateAlignedStore(emitToMemory(get(op.getValue()), type),
                           get(op.getAddr()), align, op.getIsVolatile());
  setAccessInfo(m, op, *store);
  if (store->getPointerOperand() == returnSlot)
    returnSlotAccesses[store] = get(op.getValue());
  inserted = {store};
  return success();
}

//===----------------------------------------------------------------------===//
// Memory intrinsics
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(CopyOp op) {
  // The type of the pointer says nothing about the pointee.
  Type type = op.getType().getPointee();
  if (!m.convertTypeForMemory(type))
    return m.typeError(op.getLoc(), type);
  auto getAlign = [&](std::optional<uint64_t> align, PointerType ptrTy) {
    return llvm::MaybeAlign(
        align ? *align : m.dl.getTypeLanguageAlignment(ptrTy.getPointee()));
  };
  llvm::CallInst *copy = b.CreateMemCpy(
      get(op.getDst()), getAlign(op.getDstAlignment(), op.getDst().getType(op)),
      get(op.getSrc()), getAlign(op.getSrcAlignment(), op.getSrc().getType(op)),
      b.getInt64(op.getCopySizeInBytes(m.dl)), op.getIsVolatile());
  if (ArrayAttr fields = op.getTbaaStructAttr(); fields && !fields.empty())
    copy->setMetadata(LLVMContext::MD_tbaa_struct, m.lowerTBAAStruct(fields));
  return success();
}

// The alignments of cir.libc.memcpy and cir.libc.memmove. One without the other
// makes the other 1.
template <typename OpT>
static std::pair<llvm::MaybeAlign, llvm::MaybeAlign> getAligns(OpT op) {
  if (!op.getDstAlignment() && !op.getSrcAlignment())
    return {};
  return {llvm::MaybeAlign(op.getDstAlignment().value_or(1)),
          llvm::MaybeAlign(op.getSrcAlignment().value_or(1))};
}

LogicalResult FunctionLowering::lower(MemCpyOp op) {
  auto [dstAlign, srcAlign] = getAligns(op);
  b.CreateMemCpy(get(op.getDst()), dstAlign, get(op.getSrc()), srcAlign,
                 get(op.getLen()));
  return success();
}

LogicalResult FunctionLowering::lower(MemMoveOp op) {
  auto [dstAlign, srcAlign] = getAligns(op);
  b.CreateMemMove(get(op.getDst()), dstAlign, get(op.getSrc()), srcAlign,
                  get(op.getLen()));
  return success();
}

LogicalResult FunctionLowering::lower(MemSetOp op) {
  b.CreateMemSet(get(op.getDst()), get(op.getVal()), get(op.getLen()),
                 llvm::MaybeAlign(op.getAlignment().value_or(0)));
  return success();
}

// The byte that -ftrivial-auto-var-init=pattern fills memory of `type` with.
// Floating-point values become NaNs, except in a record. As in classic
// CodeGen, pointers of a 32-bit target are 0xFFFFFFFF.
static uint8_t getAutoInitByte(llvm::Type *type, const llvm::DataLayout &dl) {
  while (auto *array = llvm::dyn_cast<llvm::ArrayType>(type))
    type = array->getElementType();
  return type->isFPOrFPVectorTy() || dl.getPointerSizeInBits() < 64 ? 0xFF
                                                                    : 0xAA;
}

LogicalResult FunctionLowering::lower(AutoInitOp op) {
  llvm::Type *type = m.convertTypeForMemory(
      cast<PointerType>(op.getPtr().getType(op)).getPointee());
  if (!type)
    return m.typeError(op.getLoc(), op.getPtr().getType(op));
  const llvm::DataLayout &dl = m.llvmModule.getDataLayout();
  uint8_t byte =
      op.getKind() == AutoInitKind::Zero ? 0 : getAutoInitByte(type, dl);
  llvm::Value *ptr = get(op.getPtr());
  llvm::Value *size =
      b.CreateTypeSize(b.getInt64Ty(), dl.getTypeAllocSize(type));
  auto alloca = op.getPtr().getDefiningOp<AllocaOp>(op);
  llvm::MaybeAlign align;
  if (alloca)
    align = llvm::Align(alloca.getAlignment());
  llvm::Instruction *inst;
  if (alloca && alloca.isDynamic()) {
    size = b.CreateNUWMul(
        b.CreateZExtOrTrunc(get(alloca.getDynAllocSize()), b.getInt64Ty()),
        size);
    inst = b.CreateMemSet(ptr, b.getInt8(byte), size, align);
  } else if (type->isIntOrPtrTy() || type->isFloatingPointTy()) {
    llvm::Type *intTy = b.getIntNTy(dl.getTypeSizeInBits(type));
    llvm::Constant *value = llvm::ConstantInt::get(
        intTy, APInt::getSplat(intTy->getIntegerBitWidth(), APInt(8, byte)));
    if (type->isPointerTy())
      value = llvm::ConstantExpr::getIntToPtr(value, type);
    else
      value = llvm::ConstantExpr::getBitCast(value, type);
    inst = b.CreateAlignedStore(value, ptr, align);
  } else if (dl.getTypeAllocSize(type).isZero()) {
    return success();
  } else {
    inst = b.CreateMemSet(ptr, b.getInt8(byte), size, align);
  }
  inst->addAnnotationMetadata("auto-init");
  return success();
}

LogicalResult FunctionLowering::lower(MemChrOp op) {
  llvm::Value *args[] = {get(op.getSrc()), get(op.getPattern()),
                         get(op.getLen())};
  auto *type = llvm::FunctionType::get(
      b.getPtrTy(),
      {args[0]->getType(), args[1]->getType(), args[2]->getType()},
      /*isVarArg=*/false);
  bool isNew = !m.llvmModule.getNamedValue("memchr");
  llvm::FunctionCallee callee = m.getRuntimeFunction(fn, "memchr", type);
  llvm::CallInst *call = b.CreateCall(callee, args);
  for (unsigned i = 0; i != 3; ++i) {
    if (isNew)
      llvm::cast<llvm::Function>(callee.getCallee())
          ->addParamAttr(i, llvm::Attribute::NoUndef);
    call->addParamAttr(i, llvm::Attribute::NoUndef);
  }
  return set(op, call);
}

LogicalResult FunctionLowering::lower(ObjSizeOp op) {
  llvm::Value *ptr = get(op.getPtr());
  return set(op,
             b.CreateIntrinsicWithoutFolding(
                 Intrinsic::objectsize,
                 {m.convertType(op.getType()), ptr->getType()},
                 {ptr, b.getInt1(op.getMin()), b.getInt1(op.getNullunknown()),
                  b.getInt1(op.getDynamic())}));
}

LogicalResult FunctionLowering::lower(PrefetchOp op) {
  llvm::Value *addr = get(op.getAddr());
  b.CreateIntrinsicWithoutFolding(Intrinsic::prefetch, {addr->getType()},
                                  {addr, b.getInt32(op.getIsWrite()),
                                   b.getInt32(op.getLocality()),
                                   /*data cache=*/b.getInt32(1)});
  return success();
}

// Calls an intrinsic that takes a pointer of any address space.
static llvm::CallInst *createPtrIntrinsic(IRBuilderBase &b, Intrinsic::ID id,
                                          llvm::Value *ptr) {
  return b.CreateIntrinsicWithoutFolding(id, {ptr->getType()}, {ptr});
}

LogicalResult FunctionLowering::lower(LifetimeStartOp op) {
  createPtrIntrinsic(b, Intrinsic::lifetime_start, get(op.getPtr()));
  return success();
}

LogicalResult FunctionLowering::lower(LifetimeEndOp op) {
  createPtrIntrinsic(b, Intrinsic::lifetime_end, get(op.getPtr()));
  return success();
}

LogicalResult FunctionLowering::lower(LaunderOp op) {
  return set(op, createPtrIntrinsic(b, Intrinsic::launder_invariant_group,
                                    get(op.getArg())));
}

LogicalResult FunctionLowering::lower(PtrMaskOp op) {
  llvm::Value *ptr = get(op.getPtr()), *mask = get(op.getMask());
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::ptrmask, {ptr->getType(), mask->getType()},
                     {ptr, mask}));
}

LogicalResult FunctionLowering::lower(StackSaveOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(op,
             b.CreateIntrinsicWithoutFolding(Intrinsic::stacksave, {type}, {}));
}

LogicalResult FunctionLowering::lower(StackRestoreOp op) {
  createPtrIntrinsic(b, Intrinsic::stackrestore, get(op.getPtr()));
  return success();
}

LogicalResult FunctionLowering::lower(VAStartOp op) {
  createPtrIntrinsic(b, Intrinsic::vastart, get(op.getArgList()));
  return success();
}

LogicalResult FunctionLowering::lower(VAEndOp op) {
  createPtrIntrinsic(b, Intrinsic::vaend, get(op.getArgList()));
  return success();
}

LogicalResult FunctionLowering::lower(VACopyOp op) {
  llvm::Value *dst = get(op.getDstList());
  b.CreateIntrinsicWithoutFolding(Intrinsic::vacopy, {dst->getType()},
                                  {dst, get(op.getSrcList())});
  return success();
}

LogicalResult FunctionLowering::lower(VAArgOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(op, b.CreateVAArg(get(op.getArgList()), type));
}

// This matches ClearPadding in classic CodeGen.
LogicalResult FunctionLowering::lower(ClearPaddingOp op) {
  for (auto range : op.getPadding().getAsRange<OffsetPairAttr>()) {
    uint64_t start = range.getStart(), end = range.getEnd();
    for (uint64_t byte = start / 8; byte * 8 < end; ++byte) {
      llvm::Value *addr =
          b.CreateGEP(b.getInt8Ty(), get(op.getArg()), b.getInt32(byte));
      llvm::Align align =
          llvm::commonAlignment(llvm::Align(op.getAlignment()), byte);
      APInt padding = APInt::getBitsSet(8, std::max(start, byte * 8) - byte * 8,
                                        std::min(end, byte * 8 + 8) - byte * 8);
      llvm::Value *value = b.getInt8(0);
      if (!padding.isAllOnes())
        value = b.CreateAnd(b.CreateAlignedLoad(b.getInt8Ty(), addr, align),
                            b.getInt(~padding));
      b.CreateAlignedStore(value, addr, align);
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Atomics
//===----------------------------------------------------------------------===//

// Attaches the metadata that lets the AMDGPU backend select a native
// instruction instead of a cmpxchg loop.
static void setAMDGPUMetadata(Operation op, llvm::AtomicRMWInst &rmw) {
  LLVMContext &ctx = rmw.getContext();
  llvm::MDNode *empty = llvm::MDNode::get(ctx, {});
  bool noFineGrained = op.hasAttr(AttrName::AMDGPUNoFineGrainedMemory);
  bool ignoreDenormals = op.hasAttr(AttrName::AMDGPUIgnoreDenormalMode);
  // LDS atomics are always native.
  if (op.hasAttr(AttrName::AMDGPURawAtomic) &&
      rmw.getPointerAddressSpace() != llvm::AMDGPUAS::LOCAL_ADDRESS) {
    noFineGrained = true;
    // Denormal flushing only matters for a float add.
    ignoreDenormals |= rmw.getOperation() == llvm::AtomicRMWInst::FAdd &&
                       rmw.getType()->isFloatTy();
  }
  if (noFineGrained)
    rmw.setMetadata("amdgpu.no.fine.grained.memory", empty);
  if (op.hasAttr(AttrName::AMDGPUNoRemoteMemory))
    rmw.setMetadata("amdgpu.no.remote.memory", empty);
  if (ignoreDenormals)
    rmw.setMetadata(LLVMContext::MD_atomic_ignore_denormal_mode, empty);
}

// Tells the AMDGPU backend that a flat pointer is not to private memory.
template <typename InstT>
static void setNoPrivateAddrSpace(Operation op, InstT &inst) {
  if (!op.hasAttr(AttrName::AMDGPUNoPrivateAddrSpace) ||
      inst.getPointerAddressSpace() != llvm::AMDGPUAS::FLAT_ADDRESS)
    return;
  inst.setMetadata(
      LLVMContext::MD_noalias_addrspace,
      llvm::MDBuilder(inst.getContext())
          .createRange(APInt(32, llvm::AMDGPUAS::PRIVATE_ADDRESS),
                       APInt(32, llvm::AMDGPUAS::PRIVATE_ADDRESS + 1)));
}

static LogicalResult checkAtomicType(ModuleLowering &m, Operation op,
                                     Value value) {
  if (llvm::Type *type = m.convertType(value.getType(op));
      llvm::isPowerOf2_64(m.llvmModule.getDataLayout().getTypeSizeInBits(type)))
    return success();
  return op.emitError("cannot access ") << value.getType(op) << " atomically";
}

LogicalResult FunctionLowering::lower(AtomicCmpXchgOp op) {
  if (failed(checkAtomicType(m, op, op.getDesired())))
    return failure();
  if (!llvm::AtomicCmpXchgInst::isValidFailureOrdering(
          convertOrdering(op.getFailOrder())))
    return op.emitError("invalid failure ordering");
  llvm::AtomicCmpXchgInst *cmpxchg = b.CreateAtomicCmpXchg(
      get(op.getPtr()), get(op.getExpected()), get(op.getDesired()),
      llvm::MaybeAlign(op.getAlignment().value_or(0)),
      convertOrdering(op.getSuccOrder()), convertOrdering(op.getFailOrder()),
      getSyncScopeID(m, op.getSyncScope()));
  cmpxchg->setWeak(op.getWeak());
  cmpxchg->setVolatile(op.getIsVolatile());
  setNoPrivateAddrSpace(op, *cmpxchg);
  values[op.getOld()] = b.CreateExtractValue(cmpxchg, 0);
  values[op.getSuccess()] = b.CreateExtractValue(cmpxchg, 1);
  return success();
}

LogicalResult FunctionLowering::lower(AtomicXchgOp op) {
  if (failed(checkAtomicType(m, op, op.getVal())))
    return failure();
  llvm::AtomicRMWInst *rmw = b.CreateAtomicRMW(
      llvm::AtomicRMWInst::Xchg, get(op.getPtr()), get(op.getVal()),
      llvm::MaybeAlign(op.getAlignment().value_or(0)),
      convertOrdering(op.getMemOrder()), getSyncScopeID(m, op.getSyncScope()));
  rmw->setVolatile(op.getIsVolatile());
  setAMDGPUMetadata(op, *rmw);
  setNoPrivateAddrSpace(op, *rmw);
  return set(op, rmw);
}

LogicalResult FunctionLowering::lower(AtomicTestAndSetOp op) {
  llvm::AtomicRMWInst *rmw = b.CreateAtomicRMW(
      llvm::AtomicRMWInst::Xchg, get(op.getPtr()), b.getInt8(1),
      llvm::MaybeAlign(op.getAlignment().value_or(0)),
      convertOrdering(op.getMemOrder()));
  rmw->setVolatile(op.getIsVolatile());
  return set(op, b.CreateICmpNE(rmw, b.getInt8(0)));
}

LogicalResult FunctionLowering::lower(AtomicClearOp op) {
  llvm::StoreInst *store = b.CreateAlignedStore(
      b.getInt8(0), get(op.getPtr()),
      llvm::MaybeAlign(op.getAlignment().value_or(0)), op.getIsVolatile());
  store->setAtomic(convertOrdering(op.getMemOrder()));
  return success();
}

LogicalResult FunctionLowering::lower(AtomicFenceOp op) {
  llvm::FenceInst *fence = b.CreateFence(convertOrdering(op.getOrdering()),
                                         getSyncScopeID(m, op.getSyncscope()));
  if (ArrayAttr spaces = op.getSynchronizeAsAttr()) {
    SmallVector<llvm::MMRAMetadata::TagT> tags;
    for (auto space : spaces.getAsRange<StringAttr>())
      tags.push_back({"amdgpu-synchronize-as", space.getValue()});
    fence->setMetadata(LLVMContext::MD_mmra,
                       llvm::MMRAMetadata::getMD(m.ctx, tags));
  }
  return success();
}

static llvm::AtomicRMWInst::BinOp convertFetchKind(AtomicFetchKind kind,
                                                   bool isInt, bool isSigned) {
  using RMW = llvm::AtomicRMWInst;
  switch (kind) {
  case AtomicFetchKind::Add:
    return isInt ? RMW::Add : RMW::FAdd;
  case AtomicFetchKind::Sub:
    return isInt ? RMW::Sub : RMW::FSub;
  case AtomicFetchKind::And:
    return RMW::And;
  case AtomicFetchKind::Xor:
    return RMW::Xor;
  case AtomicFetchKind::Or:
    return RMW::Or;
  case AtomicFetchKind::Nand:
    return RMW::Nand;
  case AtomicFetchKind::Max:
    return !isInt ? RMW::FMax : isSigned ? RMW::Max : RMW::UMax;
  case AtomicFetchKind::Min:
    return !isInt ? RMW::FMin : isSigned ? RMW::Min : RMW::UMin;
  case AtomicFetchKind::UIncWrap:
    return RMW::UIncWrap;
  case AtomicFetchKind::UDecWrap:
    return RMW::UDecWrap;
  case AtomicFetchKind::Maximum:
    return RMW::FMaximum;
  case AtomicFetchKind::Minimum:
    return RMW::FMinimum;
  case AtomicFetchKind::MaximumNum:
    return RMW::FMaximumNum;
  case AtomicFetchKind::MinimumNum:
    return RMW::FMinimumNum;
  }
  llvm_unreachable("unknown atomic fetch kind");
}

// The value that `rmw` stored.
static llvm::Value *getStoredValue(IRBuilderBase &b, llvm::AtomicRMWInst &rmw) {
  llvm::Value *old = &rmw, *arg = rmw.getValOperand();
  auto pick = [&](llvm::CmpInst::Predicate pred) {
    return b.CreateSelect(b.CreateICmp(pred, old, arg), old, arg);
  };
  switch (rmw.getOperation()) {
  case llvm::AtomicRMWInst::Add:
    return b.CreateAdd(old, arg);
  case llvm::AtomicRMWInst::FAdd:
    return b.CreateFAdd(old, arg);
  case llvm::AtomicRMWInst::Sub:
    return b.CreateSub(old, arg);
  case llvm::AtomicRMWInst::FSub:
    return b.CreateFSub(old, arg);
  case llvm::AtomicRMWInst::And:
    return b.CreateAnd(old, arg);
  case llvm::AtomicRMWInst::Nand:
    return b.CreateNot(b.CreateAnd(old, arg));
  case llvm::AtomicRMWInst::Or:
    return b.CreateOr(old, arg);
  case llvm::AtomicRMWInst::Xor:
    return b.CreateXor(old, arg);
  case llvm::AtomicRMWInst::Max:
    return pick(llvm::CmpInst::ICMP_SGT);
  case llvm::AtomicRMWInst::UMax:
    return pick(llvm::CmpInst::ICMP_UGT);
  case llvm::AtomicRMWInst::Min:
    return pick(llvm::CmpInst::ICMP_SLT);
  case llvm::AtomicRMWInst::UMin:
    return pick(llvm::CmpInst::ICMP_ULT);
  case llvm::AtomicRMWInst::FMax:
    return b.CreateIntrinsicWithoutFolding(Intrinsic::maxnum, {old->getType()},
                                           {old, arg});
  case llvm::AtomicRMWInst::FMin:
    return b.CreateIntrinsicWithoutFolding(Intrinsic::minnum, {old->getType()},
                                           {old, arg});
  default:
    llvm_unreachable("always returns the old value");
  }
}

LogicalResult FunctionLowering::lower(AtomicFetchOp op) {
  Type type = op.getVal().getType(op);
  auto intTy = llvm::dyn_cast<IntType>(type);
  if (!intTy && !isFPOrVectorOfFPType(type))
    return op.emitError() << "Unsupported type: " << type;
  if (failed(checkAtomicType(m, op, op.getVal())))
    return failure();

  llvm::AtomicRMWInst *rmw = b.CreateAtomicRMW(
      convertFetchKind(op.getBinop(), !!intTy, intTy && intTy.isSigned()),
      get(op.getPtr()), get(op.getVal()),
      llvm::MaybeAlign(op.getAlignment().value_or(0)),
      convertOrdering(op.getMemOrder()), getSyncScopeID(m, op.getSyncScope()));
  rmw->setVolatile(op.getIsVolatile());
  setAMDGPUMetadata(op, *rmw);
  setNoPrivateAddrSpace(op, *rmw);
  return set(op, op.getFetchFirst() ? rmw : getStoredValue(b, *rmw));
}

//===----------------------------------------------------------------------===//
// Bit-fields
//===----------------------------------------------------------------------===//

// The width of the integer that is loaded and stored.
static unsigned getStorageWidth(BitfieldInfoAttr info) {
  Type type = info.getStorageType();
  if (auto arrayTy = llvm::dyn_cast<ArrayType>(type))
    return arrayTy.getSize() * 8;
  return llvm::cast<IntType>(type).getWidth();
}

static llvm::Value *createShl(IRBuilderBase &b, llvm::Value *v,
                              unsigned amount) {
  return amount ? b.CreateShl(v, amount) : v;
}

static llvm::Value *createAShr(IRBuilderBase &b, llvm::Value *v,
                               unsigned amount) {
  return amount ? b.CreateAShr(v, amount) : v;
}

LogicalResult FunctionLowering::lower(SetBitfieldOp op) {
  BitfieldInfoAttr info = op.getBitfieldInfo();
  unsigned size = info.getSize(), offset = info.getOffset();
  unsigned width = getStorageWidth(info);
  assert(size <= width && "bit-field is larger than its storage");
  llvm::MaybeAlign align(op.getAlignment().value_or(0));
  llvm::Value *addr = get(op.getAddr());

  llvm::Value *result = createIntCast(get(op.getSrc()), width,
                                      /*isSigned=*/false);
  llvm::Value *storage = result;
  if (size != width) {
    llvm::Value *old = b.CreateAlignedLoad(b.getIntNTy(width), addr, align,
                                           op.getIsVolatile());
    result = b.CreateAnd(result, b.getInt(APInt::getLowBitsSet(width, size)));
    storage = createShl(b, result, offset);
    old = b.CreateAnd(
        old, b.getInt(~APInt::getBitsSet(width, offset, offset + size)));
    storage = b.CreateOr(old, storage);
  }
  b.CreateAlignedStore(storage, addr, align, op.getIsVolatile());

  if (info.getIsSigned())
    result = createAShr(b, createShl(b, result, width - size), width - size);
  return set(op, b.CreateIntCast(result, m.convertType(op.getType()),
                                 info.getIsSigned()));
}

LogicalResult FunctionLowering::lower(GetBitfieldOp op) {
  BitfieldInfoAttr info = op.getBitfieldInfo();
  unsigned size = info.getSize(), offset = info.getOffset();
  unsigned width = getStorageWidth(info);
  assert(offset + size <= width && "bit-field is outside of its storage");
  llvm::Value *v = b.CreateAlignedLoad(
      b.getIntNTy(width), get(op.getAddr()),
      llvm::MaybeAlign(op.getAlignment().value_or(0)), op.getIsVolatile());
  if (info.getIsSigned()) {
    v = createShl(b, v, width - offset - size);
    v = createAShr(b, v, width - size);
  } else {
    if (offset)
      v = b.CreateLShr(v, offset);
    if (offset + size < width)
      v = b.CreateAnd(v, b.getInt(APInt::getLowBitsSet(width, size)));
  }
  return set(
      op, b.CreateIntCast(v, m.convertType(op.getType()), info.getIsSigned()));
}

//===----------------------------------------------------------------------===//
// Objects and constants
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::emitAlloca(AllocaOp op) {
  Type type = op.getAllocaType();
  llvm::Type *llvmType;
  auto matrixTy = llvm::dyn_cast<MatrixType>(type);
  if (matrixTy && m.options && m.options.getHlsl()) {
    if (llvm::isa<BoolType>(matrixTy.getElementType()))
      return op.emitError()
             << "NYI: Builtin matrix type with bool element type for HLSL";
    // An array of the columns.
    llvmType = m.convertType(matrixTy.getElementType());
    if (llvmType)
      llvmType = llvm::ArrayType::get(
          llvm::FixedVectorType::get(llvmType, matrixTy.getNumRows()),
          matrixTy.getNumColumns());
  } else {
    llvmType = m.convertTypeForMemory(type);
  }
  if (!llvmType)
    return op.emitError()
           << "NYI: lowering alloca of a type with no memory representation";
  llvm::Type *ptrTy = m.convertType(op.getType());
  if (!ptrTy)
    return m.typeError(op.getLoc(), op.getType());

  llvm::AllocaInst *alloca = b.CreateAlloca(
      llvmType, ptrTy->getPointerAddressSpace(),
      op.isDynamic() ? get(op.getDynAllocSize()) : b.getInt32(1));
  alloca->setAlignment(llvm::Align(op.getAlignment()));
  if (op.getReturnSlot() &&
      !llvm::isa<RecordType, ArrayType, ComplexType>(type))
    returnSlot = alloca;
  return set(op, alloca);
}

LogicalResult FunctionLowering::lower(ConstantOp op) {
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  llvm::Constant *c = m.lowerConstant(op.getValue(), op.getLoc());
  return c ? set(op, c) : failure();
}

LogicalResult FunctionLowering::lower(GetGlobalOp op) {
  // FIXME: CIRGen should not emit a cir.get_global without uses.
  if (op->use_empty())
    return success();
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  llvm::GlobalValue *global = m.getGlobalValue(op.getNameAttr(), op.getLoc());
  if (!global)
    return failure();
  if (!op.getTls())
    return set(op, global);
  return set(op, createPtrIntrinsic(b, Intrinsic::threadlocal_address, global));
}

//===----------------------------------------------------------------------===//
// Addresses
//===----------------------------------------------------------------------===//

// Casts an index to the width that `ptr` has for them.
static llvm::Value *castIndex(ModuleLowering &m, IRBuilderBase &b,
                              const Tables &t, Value index,
                              llvm::Value *llvmIndex, llvm::Value *ptr) {
  auto intTy = llvm::dyn_cast<IntType>(index.getType(t));
  return b.CreateIntCast(
      llvmIndex, m.llvmModule.getDataLayout().getIndexType(ptr->getType()),
      /*isSigned=*/!intTy || intTy.isSigned());
}

template <typename OpT> static GEPNoWrapFlags getGEPFlags(OpT op) {
  GEPNoWrapFlags flags;
  if (op.getInBounds())
    flags |= GEPNoWrapFlags::inBounds();
  if (op.getNoUnsignedWrap())
    flags |= GEPNoWrapFlags::noUnsignedWrap();
  return flags;
}

LogicalResult FunctionLowering::lower(PtrStrideOp op) {
  llvm::Type *type = m.convertTypeForMemory(op.getElementType());
  if (!type)
    return m.typeError(op.getLoc(), op.getElementType());
  // As an extension, void and functions have size 1.
  if (type->isVoidTy() || type->isFunctionTy())
    type = b.getInt8Ty();
  llvm::Value *base = get(op.getBase());
  llvm::Value *index =
      castIndex(m, b, op, op.getStride(), get(op.getStride()), base);
  return set(op, b.CreateGEP(type, base, index, "", getGEPFlags(op)));
}

LogicalResult FunctionLowering::lower(GetElementOp op) {
  auto arrayTy = llvm::dyn_cast<ArrayType>(op.getBaseType().getPointee());
  if (!arrayTy)
    return op.emitError() << "NYI: GetElementOp lowering to LLVM for non-array";
  llvm::Type *type = m.convertType(arrayTy);
  if (!type)
    return m.typeError(op.getLoc(), arrayTy);
  llvm::Value *base = get(op.getBase());
  llvm::Value *index =
      castIndex(m, b, op, op.getIndex(), get(op.getIndex()), base);
  return set(op,
             b.CreateGEP(type, base,
                         {llvm::ConstantInt::get(index->getType(), 0), index},
                         "", getGEPFlags(op)));
}

LogicalResult FunctionLowering::lower(GetMemberOp op) {
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  llvm::Value *addr = get(op.getAddr());
  // The members of a union have the same address.
  auto structTy = llvm::dyn_cast<StructType>(op.getAddrTy().getPointee());
  if (!structTy)
    return set(op, addr);
  llvm::Type *type = m.convertType(structTy);
  if (!type)
    return m.typeError(op.getLoc(), structTy);
  return set(op, b.CreateStructGEP(type, addr,
                                   structTy.getLLVMFieldIndex(op.getIndex())));
}

// Adds a constant to the address of a class, except that a null pointer stays
// null unless `op` rules it out.
template <typename OpT>
static llvm::Value *adjustClassAddr(ModuleLowering &m, IRBuilderBase &b, OpT op,
                                    llvm::Value *addr, int64_t offset) {
  if (offset == 0)
    return addr;
  llvm::Type *indexTy =
      m.llvmModule.getDataLayout().getIndexType(m.convertType(op.getType()));
  llvm::Value *isNull = op.getAssumeNotNull() ? nullptr : b.CreateIsNull(addr);
  llvm::Value *adjusted = b.CreateGEP(
      b.getInt8Ty(), addr, llvm::ConstantInt::getSigned(indexTy, offset), "",
      GEPNoWrapFlags::inBounds());
  return isNull ? b.CreateSelect(isNull, addr, adjusted) : adjusted;
}

LogicalResult FunctionLowering::lower(BaseClassAddrOp op) {
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  return set(op,
             adjustClassAddr(m, b, op, get(op.getSrcAddr()), op.getOffset()));
}

LogicalResult FunctionLowering::lower(DerivedClassAddrOp op) {
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  return set(op,
             adjustClassAddr(m, b, op, get(op.getSrcAddr()), -op.getOffset()));
}

LogicalResult FunctionLowering::lower(PtrDiffOp op) {
  Type pointee = op.getLhs().getType(op).getPointee();
  if (!m.convertTypeForMemory(pointee))
    return m.typeError(op.getLoc(), pointee);
  llvm::Type *type = m.convertType(op.getType());
  llvm::Value *lhs = b.CreatePtrToInt(get(op.getLhs()), type);
  llvm::Value *rhs = b.CreatePtrToInt(get(op.getRhs()), type);
  llvm::Value *diff = b.CreateSub(lhs, rhs);
  // As an extension, void and functions have size 1.
  uint64_t size = llvm::isa<VoidType, FuncType>(pointee)
                      ? 1
                      : m.dl.getTypeAllocSize(pointee).getFixedValue();
  if (size == 1)
    return set(op, diff);
  llvm::Value *divisor = llvm::ConstantInt::get(type, size);
  return set(op, op.getType().isUnsigned() ? b.CreateExactUDiv(diff, divisor)
                                           : b.CreateExactSDiv(diff, divisor));
}

//===----------------------------------------------------------------------===//
// Members of values
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(ExtractMemberOp op) {
  auto type = llvm::dyn_cast<StructType>(op.getRecord().getType(op));
  if (!type)
    return op.emitError(
        "cir.extract_member cannot extract member from a union");
  return set(op, b.CreateExtractValue(get(op.getRecord()),
                                      type.getLLVMFieldIndex(op.getIndex())));
}

LogicalResult FunctionLowering::lower(InsertMemberOp op) {
  auto type = llvm::dyn_cast<StructType>(op.getRecord().getType(op));
  if (!type)
    return op.emitError("cir.update_member cannot update member of a union");
  return set(op, b.CreateInsertValue(get(op.getRecord()), get(op.getValue()),
                                     type.getLLVMFieldIndex(op.getIndex())));
}

LogicalResult FunctionLowering::lower(TupleExtractOp op) {
  return set(op, b.CreateExtractValue(get(op.getTuple()), op.getIndex()));
}

LogicalResult FunctionLowering::lower(TupleInsertOp op) {
  return set(op, b.CreateInsertValue(get(op.getTuple()), get(op.getValue()),
                                     op.getIndex()));
}

//===----------------------------------------------------------------------===//
// Vtables
//===----------------------------------------------------------------------===//

// Loads the pointer that the entry at `byteOffset` stores relative to `vptr`.
static llvm::Value *loadRelative(IRBuilderBase &b, llvm::Value *vptr,
                                 llvm::Value *byteOffset) {
  return b.CreateIntrinsicWithoutFolding(
      Intrinsic::load_relative, {byteOffset->getType()}, {vptr, byteOffset});
}

static llvm::Value *loadVTableEntry(ModuleLowering &m, IRBuilderBase &b,
                                    llvm::Value *vptr, uint64_t index,
                                    llvm::Type *type, bool isInvariant) {
  if (m.dl.target.relativeVTables)
    return loadRelative(
        b, vptr,
        b.getInt32(index * getVTableEntrySize(m.module.getContext(), m.dl)));
  llvm::Value *slot = b.CreateGEP(b.getPtrTy(), vptr, b.getInt64(index), "",
                                  GEPNoWrapFlags::inBounds());
  llvm::LoadInst *load = b.CreateAlignedLoad(
      type, slot, m.llvmModule.getDataLayout().getPointerABIAlignment(0));
  if (isInvariant)
    load->setMetadata(LLVMContext::MD_invariant_load,
                      llvm::MDNode::get(m.ctx, {}));
  return load;
}

LogicalResult FunctionLowering::lower(VTableGetVPtrOp op) {
  return set(op, get(op.getSrc()));
}

LogicalResult FunctionLowering::lower(VTableGetEntryOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(op, loadVTableEntry(m, b, get(op.getVptr()), op.getIndex(), type,
                                 /*isInvariant=*/false));
}

LogicalResult FunctionLowering::lower(VTableGetVirtualFnOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(op, loadVTableEntry(m, b, get(op.getVptr()), op.getIndex(), type,
                                 op.getInvariant()));
}

LogicalResult FunctionLowering::lower(VTableGetVirtualFnByOffsetOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  llvm::Value *vptr = get(op.getVptr()), *offset = get(op.getOffset());
  llvm::Value *fnPtr;
  if (m.dl.target.relativeVTables)
    fnPtr = loadRelative(b, vptr, offset);
  else
    fnPtr = b.CreateAlignedLoad(
        type, b.CreateGEP(b.getInt8Ty(), vptr, offset),
        m.llvmModule.getDataLayout().getPointerABIAlignment(0));
  // Like classic CodeGen, keep the sanitizers from instrumenting the access.
  for (llvm::Instruction *inst : inserted)
    inst->setNoSanitizeMetadata();
  return set(op, fnPtr);
}

LogicalResult FunctionLowering::lower(VTableGetOffsetOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  uint64_t entrySize = getVTableEntrySize(m.module.getContext(), m.dl);
  llvm::Value *slot = b.CreateGEP(b.getInt8Ty(), get(op.getVptr()),
                                  b.getInt64(op.getIndex() * entrySize), "",
                                  op.getInBounds() ? GEPNoWrapFlags::inBounds()
                                                   : GEPNoWrapFlags::none());
  // Unlike the entries that refer to symbols, a relative layout vtable has the
  // offset itself.
  if (m.dl.target.relativeVTables)
    return set(
        op, b.CreateSExt(b.CreateLoad(b.getIntNTy(entrySize * 8), slot), type));
  return set(op, b.CreateAlignedLoad(
                     type, slot,
                     m.llvmModule.getDataLayout().getPointerABIAlignment(0)));
}

LogicalResult FunctionLowering::lower(VTableTypeTestOp op) {
  llvm::Metadata *typeId = m.getTypeId(op.getTypeIdAttr(), op.getInternal());
  return set(
      op,
      b.CreateIntrinsicWithoutFolding(
          op.getPublicVisibility() ? Intrinsic::public_type_test
                                   : Intrinsic::type_test,
          {}, {get(op.getVptr()), llvm::MetadataAsValue::get(m.ctx, typeId)}));
}

// The type of the variable `name`, or null after an error.
static llvm::Type *getVTableType(ModuleLowering &m, SymbolRefAttr name,
                                 Location loc) {
  Type type = m.symbols.lookup<GlobalOp>(name.getAttr()).getSymType();
  llvm::Type *llvmType = m.convertType(type);
  if (!llvmType)
    emitError(loc) << "ClangIR lowering NYI: cannot convert " << type
                   << " for vtable symbol " << name;
  return llvmType;
}

LogicalResult FunctionLowering::lower(VTableAddrPointOp op) {
  llvm::Type *type = getVTableType(m, op.getNameAttr(), op.getLoc());
  if (!type)
    return failure();
  llvm::GlobalValue *group = m.getVTable(op.getNameAttr(), op.getLoc());
  if (!group)
    return failure();
  AddressPointAttr point = op.getAddressPointAttr();
  llvm::Constant *addr = m.getVTableAddressPoint(
      type, group, point.getIndex(), point.getOffset(), op.getLoc());
  return addr ? set(op, addr) : failure();
}

LogicalResult FunctionLowering::lower(VTTAddrPointOp op) {
  if (!m.convertType(op.getType()))
    return m.typeError(op.getLoc(), op.getType());
  if (Value base = op.getSymAddr()) {
    if (op.getOffset() == 0)
      return set(op, get(base));
    return set(op,
               b.CreateGEP(b.getPtrTy(), get(base), b.getInt64(op.getOffset()),
                           "", GEPNoWrapFlags::inBounds()));
  }
  llvm::Type *type = getVTableType(m, op.getNameAttr(), op.getLoc());
  if (!type)
    return failure();
  llvm::GlobalValue *vtt = m.getGlobalValue(op.getNameAttr(), op.getLoc());
  if (!vtt)
    return failure();
  return set(op,
             b.CreateGEP(type, vtt, {b.getInt32(0), b.getInt32(op.getOffset())},
                         "", GEPNoWrapFlags::inBounds()));
}
