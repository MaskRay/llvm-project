//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowering of calls, terminators, exception handling, coroutine intrinsics and
// inline assembly, and of the metadata that extra attributes and loop hints ask
// for.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "clang/CIR/MissingFeatures.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsSPIRV.h"

using namespace cir;
using namespace cir::direct;
using llvm::Intrinsic::ID;
namespace Intrinsic = llvm::Intrinsic;

//===----------------------------------------------------------------------===//
// Intrinsics
//===----------------------------------------------------------------------===//

static std::string toString(llvm::Type *type) {
  std::string str;
  llvm::raw_string_ostream(str) << *type;
  return str;
}

static LogicalResult checkOperands(llvm::Function &intrinsic,
                                   ArrayRef<llvm::Value *> args, Location loc) {
  for (auto [i, param, arg] : llvm::enumerate(intrinsic.args(), args))
    if (arg->getType() != param.getType())
      return emitError(loc)
             << "intrinsic call operand #" << i << " has type "
             << toString(arg->getType()) << " but \"" << intrinsic.getName()
             << "\" expects " << toString(param.getType());
  return success();
}

// Returns the declaration of the intrinsic `name` for a call with these types,
// or null after an error.
static llvm::Function *getIntrinsic(llvm::Module &module, StringRef name,
                                    llvm::Type *resultType,
                                    ArrayRef<llvm::Value *> args,
                                    Location loc) {
  ID id = Intrinsic::lookupIntrinsicID(name);
  if (!id) {
    emitError(loc) << "could not find LLVM intrinsic: \"" << name << '"';
    return nullptr;
  }

  SmallVector<llvm::Type *> overloads;
  if (Intrinsic::isOverloaded(id)) {
    auto *type = llvm::FunctionType::get(
        resultType,
        llvm::map_to_vector(args, [](llvm::Value *v) { return v->getType(); }),
        /*isVarArg=*/false);
    std::string message;
    llvm::raw_string_ostream os(message);
    if (!Intrinsic::isSignatureValid(id, type, overloads, os)) {
      emitError(loc) << "call intrinsic signature " << toString(type)
                     << " to overloaded intrinsic \"" << name
                     << "\" does not match any of the overloads: " << message;
      return nullptr;
    }
  }
  llvm::Function *fn =
      Intrinsic::getOrInsertDeclaration(&module, id, overloads);

  if (resultType != fn->getReturnType()) {
    emitError(loc) << "intrinsic call returns " << toString(resultType)
                   << " but \"" << name << "\" actually returns "
                   << toString(fn->getReturnType());
    return nullptr;
  }
  if (fn->isVarArg() ? args.size() < fn->arg_size()
                     : args.size() != fn->arg_size()) {
    emitError(loc) << "intrinsic call has " << args.size() << " operands but "
                   << (fn->isVarArg() ? "variadic " : "") << '"' << name
                   << "\" expects " << (fn->isVarArg() ? "at least " : "")
                   << fn->arg_size();
    return nullptr;
  }
  return succeeded(checkOperands(*fn, args, loc)) ? fn : nullptr;
}

LogicalResult FunctionLowering::lowerToIntrinsic(Operation *op, ID id,
                                                 ArrayRef<llvm::Type *> types) {
  if (llvm::is_contained(types, nullptr))
    return m.typeError(op->getLoc(), op->getResult(0).getType());
  SmallVector<llvm::Value *> args = get(op->getOperands());
  if (failed(checkOperands(
          *Intrinsic::getOrInsertDeclaration(&m.llvmModule, id, types), args,
          op->getLoc())))
    return failure();
  llvm::CallInst *call = b.CreateIntrinsicWithoutFolding(id, types, args);
  return call->getType()->isVoidTy() ? success() : set(op, call);
}

LogicalResult FunctionLowering::lower(LLVMIntrinsicCallOp op) {
  llvm::Type *type = b.getVoidTy();
  if (op->getNumResults()) {
    type = m.convertType(op.getResult().getType());
    if (!type)
      return op.emitError("expected LLVM result type");
  }
  SmallVector<llvm::Value *> args = get(op.getArgOps());
  llvm::Function *callee =
      getIntrinsic(m.llvmModule, ("llvm." + op.getIntrinsicName()).str(), type,
                   args, op.getLoc());
  if (!callee)
    return failure();
  llvm::CallInst *call = b.CreateCall(callee, args);
  if (llvm::isa<llvm::FPMathOperator>(call) && op.getFastmathFlags())
    call->setFastMathFlags(convertFastMathFlags(*op.getFastmathFlags()));
  return op->getNumResults() ? set(op, call) : success();
}

LogicalResult FunctionLowering::lower(ReturnAddrOp op) {
  return lowerToIntrinsic(op, Intrinsic::returnaddress,
                          m.convertType(op.getType()));
}

LogicalResult FunctionLowering::lower(FrameAddrOp op) {
  return lowerToIntrinsic(op, Intrinsic::frameaddress,
                          m.convertType(op.getType()));
}

LogicalResult FunctionLowering::lower(AddrOfReturnAddrOp op) {
  return lowerToIntrinsic(op, Intrinsic::addressofreturnaddress,
                          m.convertType(op.getType()));
}

LogicalResult FunctionLowering::lower(ClearCacheOp op) {
  return lowerToIntrinsic(op, Intrinsic::clear_cache,
                          get(op.getBegin())->getType());
}

LogicalResult FunctionLowering::lower(AMDGPUFeaturePredicateOp op) {
  auto *name =
      llvm::MDNode::get(m.ctx, llvm::MDString::get(m.ctx, op.getPredicate()));
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::spv_named_boolean_spec_constant,
                     {b.getInt32(-1), b.getFalse(),
                      llvm::MetadataAsValue::get(m.ctx, name)}));
}

LogicalResult FunctionLowering::lower(AssumeOp op) {
  SmallVector<llvm::OperandBundleDef> bundles;
  if (op.getBundleKind() != AssumeBundleKind::None)
    bundles.emplace_back(stringifyAssumeBundleKind(op.getBundleKind()).str(),
                         get(op.getBundleArgs()));
  b.CreateIntrinsicWithoutFolding(Intrinsic::assume, {},
                                  {get(op.getPredicate())}, {}, "", bundles);
  return success();
}

LogicalResult FunctionLowering::lower(ExpectOp op) {
  // TODO(cir): do not generate LLVM intrinsics under -O0
  assert(!cir::MissingFeatures::optInfoAttr());
  llvm::Type *type = get(op.getVal())->getType();
  std::optional<double> prob = op.getProb();
  if (!prob)
    return lowerToIntrinsic(op, Intrinsic::expect, type);
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::expect_with_probability, {type},
                     {get(op.getVal()), get(op.getExpected()),
                      llvm::ConstantFP::get(b.getDoubleTy(), *prob)}));
}

LogicalResult FunctionLowering::lower(IsConstantOp op) {
  return lowerToIntrinsic(op, Intrinsic::is_constant,
                          get(op->getOperand(0))->getType());
}

LogicalResult FunctionLowering::lower(VarAnnotationOp op) {
  auto [name, file, line, args] =
      m.getAnnotationOperands(op.getAnnotation(), op.getLoc());
  llvm::Value *addr = get(op.getAddr());
  b.CreateIntrinsicWithoutFolding(Intrinsic::var_annotation,
                                  {addr->getType(), name->getType()},
                                  {addr, name, file, line, args});
  return success();
}

LogicalResult FunctionLowering::lower(PtrAnnotationOp op) {
  auto [name, file, line, args] =
      m.getAnnotationOperands(op.getAnnotation(), op.getLoc());
  llvm::Value *addr = get(op.getAddr());
  return set(op,
             b.CreateIntrinsicWithoutFolding(Intrinsic::ptr_annotation,
                                             {addr->getType(), name->getType()},
                                             {addr, name, file, line, args}));
}

LogicalResult FunctionLowering::lower(AnnotationOp op) {
  auto [name, file, line, args] =
      m.getAnnotationOperands(op.getAnnotation(), op.getLoc());
  llvm::Value *value = get(op.getValue());
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::annotation, {value->getType(), name->getType()},
                     {value, name, file, line}));
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

// Whether an extra attribute of a call says something about the call site. The
// others describe the callee.
static bool isCallSiteAttr(StringRef name, bool isInvoke) {
  if (name == AttrName::DefaultFuncAttrs || name.starts_with("aarch64_"))
    return true;
  std::optional<UnitAttrKind> kind = symbolizeUnitAttrKind(name);
  if (kind == UnitAttrKind::StrictFP ||
      kind == UnitAttrKind::UniformWorkGroupSize)
    return true;
  assert(!cir::MissingFeatures::opCallInvokeAttrs());
  if (isInvoke)
    return false;
  if (!kind)
    return name == AttrName::NoBuiltins || name == AttrName::AllocSize ||
           name == AttrName::ModularFormat ||
           name == AttrName::ZeroCallUsedRegs || name == AttrName::TrapFuncName;
  switch (*kind) {
  case UnitAttrKind::NoRecurse:
  case UnitAttrKind::MustProgress:
  case UnitAttrKind::LikelyModuleLocal:
  case UnitAttrKind::OptNone:
  case UnitAttrKind::Naked:
  case UnitAttrKind::RuntimeFunc:
    return false;
  default:
    return true;
  }
}

static llvm::CallInst::TailCallKind convertTailCallKind(TailCallKind kind) {
  switch (kind) {
  case TailCallKind::None:
    return llvm::CallInst::TCK_None;
  case TailCallKind::Tail:
    return llvm::CallInst::TCK_Tail;
  case TailCallKind::MustTail:
    return llvm::CallInst::TCK_MustTail;
  case TailCallKind::NoTail:
    return llvm::CallInst::TCK_NoTail;
  }
  llvm_unreachable("unknown tail call kind");
}

static llvm::Attribute::AttrKind convertInlineKind(InlineKind kind) {
  switch (kind) {
  case InlineKind::NoInline:
    return llvm::Attribute::NoInline;
  case InlineKind::AlwaysInline:
    return llvm::Attribute::AlwaysInline;
  case InlineKind::InlineHint:
    return llvm::Attribute::InlineHint;
  }
  llvm_unreachable("unknown inline kind");
}

LogicalResult FunctionLowering::lowerCallLike(Operation *op, Block *normalDest,
                                              Block *unwindDest) {
  auto call = llvm::cast<CIRCallOpInterface>(op);
  llvm::Value *callee;
  llvm::FunctionType *type;
  if (SymbolRefAttr name = unwindDest
                               ? llvm::cast<TryCallOp>(op).getCalleeAttr()
                               : llvm::cast<CallOp>(op).getCalleeAttr()) {
    callee = m.getGlobalValue(name, op->getLoc());
    if (!callee)
      return failure();
    if (auto *function = llvm::dyn_cast<llvm::Function>(callee)) {
      type = function->getFunctionType();
    } else {
      auto alias = m.symbols.lookup<FuncOp>(name.getAttr());
      if (!alias)
        return op->emitError("Unexpected callee type!");
      type = m.convertFunctionType(alias.getFunctionType());
    }
  } else {
    Value pointer = call.getIndirectCall();
    callee = get(pointer);
    auto calleeType = llvm::cast<FuncType>(
        llvm::cast<PointerType>(pointer.getType()).getPointee());
    type = m.convertFunctionType(calleeType);
    if (!type)
      return m.typeError(op->getLoc(), calleeType);
  }

  FailureOr<llvm::AttributeList> params = m.lowerParamAttrs(
      call.getArgAttrsAttr(), call.getResAttrsAttr(), op->getLoc());
  if (failed(params))
    return failure();
  llvm::AttrBuilder attrs(m.ctx);
  for (NamedAttribute attr : op->getAttrs())
    if (isCallSiteAttr(attr.getName(), /*isInvoke=*/unwindDest))
      m.addFnAttr(attrs, attr);

  SmallVector<llvm::Value *> args = get(call.getArgOperands());
  // A function without a prototype can be called with any arguments.
  auto argTypes = llvm::map_to_vector(
      args, [](llvm::Value *arg) { return arg->getType(); });
  if (args.size() < type->getNumParams() ||
      (args.size() > type->getNumParams() && !type->isVarArg()) ||
      ArrayRef(argTypes).take_front(type->getNumParams()) != type->params())
    type = llvm::FunctionType::get(type->getReturnType(), argTypes,
                                   type->isVarArg());
  llvm::CallBase *inst;
  if (unwindDest) {
    inst = b.CreateInvoke(type, callee, get(normalDest), get(unwindDest), args);
  } else {
    auto callOp = llvm::cast<CallOp>(op);
    llvm::CallInst *callInst = b.CreateCall(type, callee, args);
    callInst->setTailCallKind(convertTailCallKind(callOp.getTailCallKind()));
    inst = callInst;
    // CIR has two attributes for a call that cannot unwind: nothrow, which the
    // callee declares, and nounwind, which follows from its effects.
    if (callOp.getNothrow() || callOp.getNounwind())
      attrs.addAttribute(llvm::Attribute::NoUnwind);
    if (callOp.getWillreturn())
      attrs.addAttribute(llvm::Attribute::WillReturn);
    if (std::optional<InlineKind> kind = callOp.getInlineKind())
      attrs.addAttribute(convertInlineKind(*kind));
    if (MemoryEffectsAttr effects = callOp.getMemoryEffectsAttr())
      attrs.addMemoryAttr(convertMemoryEffects(effects));
  }
  inst->setCallingConv(convertCallingConv(call.getCallingConv()));
  inst->setAttributes(params->addFnAttributes(m.ctx, attrs));
  return op->getNumResults() ? set(op, inst) : success();
}

LogicalResult FunctionLowering::lower(CallOp op) {
  return lowerCallLike(op, nullptr, nullptr);
}

LogicalResult FunctionLowering::lower(TryCallOp op) {
  return lowerCallLike(op, op.getNormalDest(), op.getUnwindDest());
}

LogicalResult FunctionLowering::lower(InlineAsmOp op) {
  llvm::Type *resultType = b.getVoidTy();
  if (op->getNumResults()) {
    Type type = op->getResult(0).getType();
    resultType = m.convertType(type);
    if (!resultType)
      return m.typeError(op.getLoc(), type);
  }

  SmallVector<llvm::Value *> args = get(op->getOperands());
  SmallVector<llvm::Type *> argTypes =
      llvm::map_to_vector(args, [](llvm::Value *v) { return v->getType(); });
  auto *callee = llvm::InlineAsm::get(
      llvm::FunctionType::get(resultType, argTypes, /*isVarArg=*/false),
      op.getAsmString(), op.getConstraints(), op.getSideEffects(),
      /*isAlignStack=*/false,
      op.getAsmFlavor() == AsmFlavor::x86_att ? llvm::InlineAsm::AD_ATT
                                              : llvm::InlineAsm::AD_Intel);
  llvm::CallInst *call = b.CreateCall(callee, args);
  if (op.getConvergent())
    call->addFnAttr(llvm::Attribute::Convergent);
  for (auto [i, operand] : llvm::enumerate(op->getOperands())) {
    if (!op.isMemoryOperand(i))
      continue;
    Type pointee = llvm::cast<PointerType>(operand.getType()).getPointee();
    llvm::Type *type = m.convertTypeForMemory(pointee);
    if (!type)
      return m.typeError(op.getLoc(), pointee);
    call->addParamAttr(
        i, llvm::Attribute::get(m.ctx, llvm::Attribute::ElementType, type));
  }
  return op->getNumResults() ? set(op, call) : success();
}

LogicalResult FunctionLowering::lower(CpuIdOp op) {
  std::optional<llvm::Triple> triple = getTripleFromModule(m.module);
  if (!triple)
    return op.emitOpError()
           << "requires a '" << AttrName::Triple << "' module attribute";

  StringRef asmString, constraints;
  if (triple->getArch() == llvm::Triple::x86) {
    asmString = "cpuid";
    constraints = "={ax},={bx},={cx},={dx},{ax},{cx}";
  } else {
    // x86-64 uses %rbx as the base register, so preserve it.
    asmString = "xchgq %rbx, ${1:q}\n"
                "cpuid\n"
                "xchgq %rbx, ${1:q}";
    constraints = "={ax},=r,={cx},={dx},0,2";
  }

  llvm::Type *i32 = b.getInt32Ty();
  auto *type = llvm::FunctionType::get(
      llvm::StructType::get(i32, i32, i32, i32), {i32, i32}, false);
  llvm::Value *regs =
      b.CreateCall(llvm::InlineAsm::get(type, asmString, constraints,
                                        /*hasSideEffects=*/false),
                   {get(op.getFunctionId()), get(op.getSubFunctionId())});
  llvm::Value *info = get(op.getCpuInfo());
  llvm::Align align = m.llvmModule.getDataLayout().getABITypeAlign(i32);
  for (unsigned i = 0; i < 4; ++i) {
    llvm::Value *reg = b.CreateExtractValue(regs, i);
    b.CreateAlignedStore(reg, b.CreateInBoundsGEP(i32, info, b.getInt32(i)),
                         align);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Terminators and labels
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(BrOp op) {
  llvm::SmallPtrSet<Block *, 2> seen;
  llvm::Instruction *br =
      b.CreateBr(getTarget(op.getDest(), op.getDestOperands(), seen));
  br->setMetadata(llvm::LLVMContext::MD_loop,
                  m.lowerLoopHints(op.getLoopHintsAttr(), op.getLoopIdAttr()));
  return success();
}

LogicalResult FunctionLowering::lower(BrCondOp op) {
  llvm::SmallPtrSet<Block *, 2> seen;
  llvm::BasicBlock *destTrue =
      getTarget(op.getDestTrue(), op.getDestOperandsTrue(), seen);
  llvm::BasicBlock *destFalse =
      getTarget(op.getDestFalse(), op.getDestOperandsFalse(), seen);
  llvm::Instruction *br =
      b.CreateCondBr(get(op.getCond()), destTrue, destFalse);
  br->setMetadata(llvm::LLVMContext::MD_loop,
                  m.lowerLoopHints(op.getLoopHintsAttr(), op.getLoopIdAttr()));
  return success();
}

LogicalResult FunctionLowering::lower(SwitchFlatOp op) {
  if (op.getCaseValues().size() != op.getCaseDestinations().size())
    return op.emitError(
        "expects the number of case values to match the number of "
        "destinations");
  llvm::SmallPtrSet<Block *, 8> seen;
  llvm::BasicBlock *defaultDest =
      getTarget(op.getDefaultDestination(), op.getDefaultOperands(), seen);
  llvm::Value *condition = get(op.getCondition());
  llvm::SwitchInst *inst =
      b.CreateSwitch(condition, defaultDest, op.getCaseDestinations().size());
  for (auto [value, dest, operands] : llvm::zip_equal(
           op.getCaseValues(), op.getCaseDestinations(), op.getCaseOperands()))
    inst->addCase(
        llvm::ConstantInt::get(m.ctx, llvm::cast<IntAttr>(value).getValue()),
        getTarget(dest, operands, seen));
  return success();
}

LogicalResult FunctionLowering::lower(IndirectBrOp op) {
  // The address is poison if the block has no predecessors.
  llvm::Value *addr =
      op.getPoison() ? llvm::PoisonValue::get(m.getPtrTy()) : get(op.getAddr());
  llvm::IndirectBrInst *inst = b.CreateIndirectBr(addr, op->getNumSuccessors());
  llvm::SmallPtrSet<Block *, 8> seen;
  for (auto [dest, operands] :
       llvm::zip_equal(op->getSuccessors(), op.getSuccOperands()))
    inst->addDestination(getTarget(dest, operands, seen));
  return success();
}

LogicalResult FunctionLowering::lower(ReturnOp op) {
  if (op.hasOperand())
    b.CreateRet(get(op->getOperand(0)));
  else
    b.CreateRetVoid();
  return success();
}

LogicalResult FunctionLowering::lower(UnreachableOp op) {
  b.CreateUnreachable();
  return success();
}

LogicalResult FunctionLowering::lower(TrapOp op) {
  // cir.trap is a terminator, and a call of llvm.trap is not.
  b.CreateIntrinsicWithoutFolding(Intrinsic::trap, {});
  b.CreateUnreachable();
  return success();
}

LogicalResult FunctionLowering::lower(LabelOp op) {
  llvm::BasicBlock *entry = &fn.getEntryBlock();
  if (b.GetInsertBlock() != entry)
    return success();
  // The address of the entry block cannot be taken, so the label starts a block
  // of its own.
  auto *block = llvm::BasicBlock::Create(m.ctx, "", &fn, entry->getNextNode());
  b.CreateBr(block);
  b.SetInsertPoint(block);
  m.blocks[op->getBlock()] = block;
  if (llvm::BlockAddress *used = llvm::BlockAddress::lookup(entry)) {
    used->replaceAllUsesWith(llvm::BlockAddress::get(block));
    used->destroyConstant();
  }
  return success();
}

LogicalResult FunctionLowering::lower(BlockAddressOp op) {
  llvm::BlockAddress *addr =
      m.getBlockAddress(op.getBlockAddrInfoAttr(), op.getLoc());
  return addr ? set(op, addr) : failure();
}

//===----------------------------------------------------------------------===//
// Exception handling
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(ThrowOp op) {
  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  if (op.rethrows()) {
    b.CreateCall(m.getRuntimeFunction(
        fn, "__cxa_rethrow",
        llvm::FunctionType::get(b.getVoidTy(), /*isVarArg=*/false)));
    return success();
  }

  llvm::PointerType *ptr = m.getPtrTy();
  llvm::PointerType *dtorPtr = m.getPtrTy(m.dl.getProgramAddressSpace());
  llvm::FunctionCallee callee = m.getRuntimeFunction(
      fn, "__cxa_throw",
      llvm::FunctionType::get(b.getVoidTy(), {ptr, ptr, dtorPtr}, false));
  llvm::Value *typeInfo = m.getGlobalValue(op.getTypeInfoAttr(), op.getLoc());
  llvm::Value *dtor = llvm::ConstantPointerNull::get(dtorPtr);
  if (SymbolRefAttr name = op.getDtorAttr())
    dtor = m.getGlobalValue(name, op.getLoc());
  if (!typeInfo || !dtor)
    return failure();
  b.CreateCall(callee, {get(op.getExceptionPtr()), typeInfo, dtor});
  return success();
}

LogicalResult FunctionLowering::lower(AllocExceptionOp op) {
  llvm::FunctionCallee callee = m.getRuntimeFunction(
      fn, "__cxa_allocate_exception",
      llvm::FunctionType::get(m.getPtrTy(), {b.getInt64Ty()}, false));
  return set(op, b.CreateCall(callee, b.getInt64(op.getSize())));
}

static llvm::StructType *getLandingPadType(ModuleLowering &m) {
  return llvm::StructType::get(m.getPtrTy(), llvm::Type::getInt32Ty(m.ctx));
}

LogicalResult FunctionLowering::lower(EhInflightOp op) {
  ArrayAttr catches = op.getCatchTypeListAttr();
  ArrayAttr filters = op.getFilterTypeListAttr();
  auto getTypeInfos = [&](ArrayAttr names,
                          SmallVectorImpl<llvm::Constant *> &typeInfos) {
    for (auto name : names.getAsRange<SymbolRefAttr>()) {
      typeInfos.push_back(m.getGlobalValue(name, op.getLoc()));
      if (!typeInfos.back())
        return failure();
    }
    return success();
  };

  SmallVector<llvm::Constant *> clauses;
  if (catches && failed(getTypeInfos(catches, clauses)))
    return failure();
  // Without any clause, the landing pad is a plain catch-all.
  if (op.getCatchAll() || (!catches && !op.getCleanup() && !filters))
    clauses.push_back(llvm::ConstantPointerNull::get(m.getPtrTy()));
  if (filters) {
    // An empty list is throw().
    SmallVector<llvm::Constant *> typeInfos;
    if (failed(getTypeInfos(filters, typeInfos)))
      return failure();
    clauses.push_back(llvm::ConstantArray::get(
        llvm::ArrayType::get(m.getPtrTy(), typeInfos.size()), typeInfos));
  }

  llvm::LandingPadInst *pad =
      b.CreateLandingPad(getLandingPadType(m), clauses.size());
  for (llvm::Constant *clause : clauses)
    pad->addClause(clause);
  // The catch-all clause already makes the personality function enter the
  // landing pad for all exceptions.
  pad->setCleanup(op.getCleanup() && !op.getCatchAll());
  values[op.getExceptionPtr()] = b.CreateExtractValue(pad, 0);
  values[op.getTypeId()] = b.CreateExtractValue(pad, 1);
  return success();
}

LogicalResult FunctionLowering::lower(ResumeFlatOp op) {
  llvm::Value *pad = llvm::PoisonValue::get(getLandingPadType(m));
  pad = b.CreateInsertValue(pad, get(op.getExceptionPtr()), 0);
  pad = b.CreateInsertValue(pad, get(op.getTypeId()), 1);
  b.CreateResume(pad);
  return success();
}

LogicalResult FunctionLowering::lower(EhTypeIdOp op) {
  llvm::Value *typeInfo = m.getGlobalValue(op.getTypeSymAttr(), op.getLoc());
  if (!typeInfo)
    return failure();
  return set(op, b.CreateIntrinsicWithoutFolding(Intrinsic::eh_typeid_for,
                                                 {typeInfo->getType()},
                                                 {typeInfo}));
}

LogicalResult FunctionLowering::lower(EhSetjmpOp op) {
  return lowerToIntrinsic(op, Intrinsic::eh_sjlj_setjmp);
}

LogicalResult FunctionLowering::lower(EhLongjmpOp op) {
  return lowerToIntrinsic(op, Intrinsic::eh_sjlj_longjmp);
}

//===----------------------------------------------------------------------===//
// Coroutines
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(TokenNoneOp op) {
  return set(op, llvm::ConstantTokenNone::get(m.ctx));
}

LogicalResult FunctionLowering::lower(CoroIdOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_id);
}

LogicalResult FunctionLowering::lower(CoroAllocOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_alloc);
}

LogicalResult FunctionLowering::lower(CoroBeginOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_begin);
}

LogicalResult FunctionLowering::lower(CoroEndOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_end);
}

LogicalResult FunctionLowering::lower(CoroFreeOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_free);
}

LogicalResult FunctionLowering::lower(CoroSizeOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_size,
                          m.convertType(op->getResult(0).getType()));
}

LogicalResult FunctionLowering::lower(CoroAlignOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_align,
                          m.convertType(op->getResult(0).getType()));
}

LogicalResult FunctionLowering::lower(CoroSuspendOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_suspend);
}

LogicalResult FunctionLowering::lower(CoroSaveOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_save);
}

LogicalResult FunctionLowering::lower(CoroPromiseOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_promise);
}

LogicalResult FunctionLowering::lower(CoroResumeOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_resume);
}

LogicalResult FunctionLowering::lower(CoroDestroyOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_destroy);
}

LogicalResult FunctionLowering::lower(CoroDoneOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_done);
}

LogicalResult FunctionLowering::lower(CoroNoopOp op) {
  return lowerToIntrinsic(op, Intrinsic::coro_noop);
}

//===----------------------------------------------------------------------===//
// Metadata
//===----------------------------------------------------------------------===//

LogicalResult
FunctionLowering::attachMetadata(Operation *op,
                                 ArrayRef<llvm::Instruction *> instructions) {
  auto getNode = [](llvm::ConstantInt *value) {
    return llvm::MDNode::get(value->getContext(),
                             llvm::ConstantAsMetadata::get(value));
  };
  // The lowering of an atomic operation adds the AMDGPU metadata, and the one
  // of cir.vtable.type_test the type identifier.
  for (NamedAttribute attr : op->getAttrs()) {
    StringRef name = attr.getName(), kind;
    llvm::MDNode *node;
    if (name == AttrName::NoSanitize) {
      kind = "nosanitize";
      node = llvm::MDNode::get(m.ctx, {});
    } else if (name == AttrName::SrcLoc) {
      // The raw encoding of a clang::SourceLocation, for diagnostics such as
      // those of dontcall-error.
      kind = "srcloc";
      node = getNode(b.getInt64(
          llvm::cast<IntegerAttr>(attr.getValue()).getValue().getZExtValue()));
    } else if (name == "cir.riscv_nontemporal_domain") {
      kind = "riscv-nontemporal-domain";
      auto domain = llvm::dyn_cast<IntegerAttr>(attr.getValue());
      if (!domain)
        return op->emitError() << "expected " << name << " to be an integer";
      node = getNode(b.getInt32(domain.getInt()));
    } else {
      continue;
    }
    for (llvm::Instruction *inst : instructions)
      inst->setMetadata(kind, node);
  }
  return success();
}

namespace {
// The properties of one !llvm.loop node or of one of its follow-ups. Null and 0
// mean that there is no such property.
struct LoopProperties {
  bool mustProgress = false;
  bool isVectorized = false;
  uint32_t align = 0;
  std::optional<bool> vectorize, vectorizePredicate, vectorizeScalable;
  uint32_t vectorizeWidth = 0;
  llvm::MDNode *vectorizeFollowup = nullptr;
  uint32_t interleaveCount = 0;
  std::optional<bool> unroll;
  uint32_t unrollCount = 0;
  bool unrollFull = false;
  llvm::MDNode *unrollFollowup = nullptr;
  std::optional<bool> unrollAndJam;
  uint32_t unrollAndJamCount = 0;
  llvm::MDNode *unrollAndJamFollowupOuter = nullptr;
  llvm::MDNode *unrollAndJamFollowupInner = nullptr;
  bool licmDisabled = false;
  std::optional<bool> distribute;
  llvm::MDNode *distributeFollowup = nullptr;
  bool pipelineDisabled = false;
  uint32_t pipelineInterval = 0;

  // Adds the properties of `other` that are not set yet.
  void merge(const LoopProperties &other);
  // Appends the operands of the node.
  void append(llvm::LLVMContext &ctx,
              SmallVectorImpl<llvm::Metadata *> &operands) const;
};

// Builds the same !llvm.loop metadata as LoopInfo::createMetadata of
// CGLoopInfo.cpp. Each `create*` function corresponds to the function of the
// same name there, and the transformations are chained in the same order. A
// hint that applies after an earlier transformation goes into the follow-up of
// that transformation. Each function sets `hasTransforms` if the result asks
// for a transformation.
class LoopHintLowering {
public:
  LoopHintLowering(llvm::LLVMContext &ctx, LoopHintAttr hints)
      : ctx(ctx), hints(hints) {}

  LoopProperties createFullUnroll(LoopProperties props, bool &hasTransforms);

private:
  LoopProperties createDistribute(LoopProperties props, bool &hasTransforms);
  LoopProperties createVectorize(LoopProperties props, bool &hasTransforms);
  LoopProperties createUnrollAndJam(LoopProperties props, bool &hasTransforms);
  LoopProperties createPartialUnroll(LoopProperties props, bool &hasTransforms);
  LoopProperties createPipelining(LoopProperties props, bool &hasTransforms);

  // Follow-ups have the properties directly, without a self-reference.
  llvm::MDNode *createFollowup(StringRef name, const LoopProperties &props) {
    SmallVector<llvm::Metadata *> operands = {llvm::MDString::get(ctx, name)};
    props.append(ctx, operands);
    return llvm::MDNode::get(ctx, operands);
  }

  llvm::LLVMContext &ctx;
  LoopHintAttr hints;
};
} // namespace

void LoopProperties::merge(const LoopProperties &other) {
  auto take = [](auto &mine, const auto &theirs) {
    if (!mine)
      mine = theirs;
  };
  take(mustProgress, other.mustProgress);
  take(isVectorized, other.isVectorized);
  take(align, other.align);
  take(vectorize, other.vectorize);
  take(vectorizePredicate, other.vectorizePredicate);
  take(vectorizeScalable, other.vectorizeScalable);
  take(vectorizeWidth, other.vectorizeWidth);
  take(vectorizeFollowup, other.vectorizeFollowup);
  take(interleaveCount, other.interleaveCount);
  take(unroll, other.unroll);
  take(unrollCount, other.unrollCount);
  take(unrollFull, other.unrollFull);
  take(unrollFollowup, other.unrollFollowup);
  take(unrollAndJam, other.unrollAndJam);
  take(unrollAndJamCount, other.unrollAndJamCount);
  take(unrollAndJamFollowupOuter, other.unrollAndJamFollowupOuter);
  take(unrollAndJamFollowupInner, other.unrollAndJamFollowupInner);
  take(licmDisabled, other.licmDisabled);
  take(distribute, other.distribute);
  take(distributeFollowup, other.distributeFollowup);
  take(pipelineDisabled, other.pipelineDisabled);
  take(pipelineInterval, other.pipelineInterval);
}

void LoopProperties::append(llvm::LLVMContext &ctx,
                            SmallVectorImpl<llvm::Metadata *> &operands) const {
  auto addFlag = [&](StringRef name, bool isSet) {
    if (isSet)
      operands.push_back(
          llvm::MDNode::get(ctx, llvm::MDString::get(ctx, name)));
  };
  auto addEnable = [&](const Twine &name, std::optional<bool> enable) {
    if (enable)
      addFlag((name + (*enable ? ".enable" : ".disable")).str(), true);
  };
  auto addValue = [&](StringRef name, llvm::Constant *value) {
    operands.push_back(
        llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, name),
                                llvm::ConstantAsMetadata::get(value)}));
  };
  auto addCount = [&](StringRef name, uint32_t value) {
    if (value)
      addValue(name,
               llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), value));
  };
  auto addFollowup = [&](llvm::MDNode *node) {
    if (node)
      operands.push_back(node);
  };

  addFlag("llvm.loop.mustprogress", mustProgress);
  addCount("llvm.loop.isvectorized", isVectorized);
  addCount("llvm.loop.align", align);
  addEnable("llvm.loop.vectorize", vectorize);
  addEnable("llvm.loop.vectorize.predicate", vectorizePredicate);
  addEnable("llvm.loop.vectorize.scalable", vectorizeScalable);
  addCount("llvm.loop.vectorize.width", vectorizeWidth);
  addFollowup(vectorizeFollowup);
  addCount("llvm.loop.interleave.count", interleaveCount);
  addEnable("llvm.loop.unroll", unroll);
  addCount("llvm.loop.unroll.count", unrollCount);
  addFlag("llvm.loop.unroll.full", unrollFull);
  addFollowup(unrollFollowup);
  addEnable("llvm.loop.unroll_and_jam", unrollAndJam);
  addCount("llvm.loop.unroll_and_jam.count", unrollAndJamCount);
  addFollowup(unrollAndJamFollowupOuter);
  addFollowup(unrollAndJamFollowupInner);
  addFlag("llvm.licm.disable", licmDisabled);
  addEnable("llvm.loop.distribute", distribute);
  addFollowup(distributeFollowup);
  if (pipelineDisabled)
    addValue("llvm.loop.pipeline.disable", llvm::ConstantInt::getTrue(ctx));
  addCount("llvm.loop.pipeline.initiationinterval", pipelineInterval);
}

LoopProperties LoopHintLowering::createPipelining(LoopProperties props,
                                                  bool &hasTransforms) {
  if (hints.getPipelineDisabled()) {
    props.pipelineDisabled = true;
  } else if (uint32_t interval = hints.getPipelineInitiationInterval()) {
    // No follow-up: this is the last transformation.
    props.pipelineInterval = interval;
    hasTransforms = true;
  }
  return props;
}

LoopProperties LoopHintLowering::createPartialUnroll(LoopProperties props,
                                                     bool &hasTransforms) {
  std::optional<LoopUnrollMode> mode = hints.getUnroll();
  uint32_t count = hints.getUnrollCount();
  // createFullUnroll already disabled unrolling if that was requested.
  if (mode == LoopUnrollMode::Disable || mode == LoopUnrollMode::Full ||
      (!mode && !count))
    return createPipelining(props, hasTransforms);

  // Don't unroll an already unrolled loop.
  LoopProperties followupProps = props;
  followupProps.unroll = false;
  bool followupHasTransforms = false;
  LoopProperties next = createPipelining(followupProps, followupHasTransforms);

  props.unrollCount = count;
  if (mode == LoopUnrollMode::Enable)
    props.unroll = true;
  if (followupHasTransforms)
    props.unrollFollowup =
        createFollowup("llvm.loop.unroll.followup_all", next);
  hasTransforms = true;
  return props;
}

LoopProperties LoopHintLowering::createUnrollAndJam(LoopProperties props,
                                                    bool &hasTransforms) {
  std::optional<LoopUnrollMode> mode = hints.getUnrollAndJam();
  uint32_t count = hints.getUnrollAndJamCount();
  if (mode == LoopUnrollMode::Disable) {
    props.unrollAndJam = false;
    return createPartialUnroll(props, hasTransforms);
  }
  if (mode != LoopUnrollMode::Enable && !count)
    return createPartialUnroll(props, hasTransforms);

  LoopProperties followupProps = props;
  followupProps.unrollAndJam = false;
  bool followupHasTransforms = false;
  LoopProperties next =
      createPartialUnroll(followupProps, followupHasTransforms);

  props.unrollAndJamCount = count;
  if (mode == LoopUnrollMode::Enable)
    props.unrollAndJam = true;
  if (followupHasTransforms)
    props.unrollAndJamFollowupOuter =
        createFollowup("llvm.loop.unroll_and_jam.followup_outer", next);

  // CIR codegen has already split the hints of the first loop inside of this
  // one, so these are what is left to do to that loop after the jam.
  if (LoopHintAttr inner = hints.getUnrollAndJamInnerHints()) {
    LoopProperties innerProps;
    innerProps.isVectorized = inner.getVectorized();
    bool innerHasTransforms = false;
    innerProps = LoopHintLowering(ctx, inner)
                     .createFullUnroll(innerProps, innerHasTransforms);
    if (innerHasTransforms)
      props.unrollAndJamFollowupInner =
          createFollowup("llvm.loop.unroll_and_jam.followup_inner", innerProps);
  }
  hasTransforms = true;
  return props;
}

LoopProperties LoopHintLowering::createVectorize(LoopProperties props,
                                                 bool &hasTransforms) {
  std::optional<bool> enable = hints.getVectorizeEnable();
  std::optional<bool> predicate = hints.getVectorizePredicate();
  std::optional<bool> scalable = hints.getVectorizeScalable();
  uint32_t width = hints.getVectorizeWidth();
  uint32_t interleaveCount = hints.getInterleaveCount();

  // No other vectorization hint applies if vectorization is disabled, which is
  // a property of what follows too.
  if (enable == false) {
    props.vectorize = false;
    return createUnrollAndJam(props, hasTransforms);
  }
  if (!enable && !predicate && !scalable && !interleaveCount && !width)
    return createUnrollAndJam(props, hasTransforms);

  // vectorize.enable is set if:
  // * the hint is set, or
  // * it is implied by vectorize.predicate, or
  // * it is implied by a vectorize.width > 1, or
  // * it is implied by vectorize.scalable, or
  // * vectorize.width is unset and the user explicitly requested fixed-width
  //   vectorization, i.e. vectorize.scalable is false.
  bool vectorizeEnabled = enable || (predicate == true && width != 1) ||
                          width > 1 || scalable == true ||
                          (scalable == false && width != 1);

  // The follow-up has all properties of the loop, unless it is merged into this
  // node. Don't vectorize an already vectorized loop.
  LoopProperties followupProps;
  if (vectorizeEnabled)
    followupProps = props;
  followupProps.isVectorized = true;
  bool followupHasTransforms = false;
  LoopProperties next =
      createUnrollAndJam(followupProps, followupHasTransforms);

  if (vectorizeEnabled)
    props.vectorize = true;
  if (predicate)
    props.vectorizePredicate = predicate;
  if (scalable)
    props.vectorizeScalable = scalable;
  props.vectorizeWidth = width;
  props.interleaveCount = interleaveCount;
  if (followupHasTransforms) {
    if (vectorizeEnabled)
      props.vectorizeFollowup =
          createFollowup("llvm.loop.vectorize.followup_all", next);
    else
      props.merge(next);
  }
  hasTransforms = true;
  return props;
}

LoopProperties LoopHintLowering::createDistribute(LoopProperties props,
                                                  bool &hasTransforms) {
  std::optional<bool> enable = hints.getDistribute();
  if (enable != true) {
    if (enable)
      props.distribute = false;
    return createVectorize(props, hasTransforms);
  }

  bool followupHasTransforms = false;
  LoopProperties next = createVectorize(props, followupHasTransforms);
  props.distribute = true;
  if (followupHasTransforms)
    props.distributeFollowup =
        createFollowup("llvm.loop.distribute.followup_all", next);
  hasTransforms = true;
  return props;
}

LoopProperties LoopHintLowering::createFullUnroll(LoopProperties props,
                                                  bool &hasTransforms) {
  std::optional<LoopUnrollMode> mode = hints.getUnroll();
  if (mode == LoopUnrollMode::Full) {
    // No follow-up: there is no loop after full unrolling.
    props.unrollFull = true;
    hasTransforms = true;
    return props;
  }
  if (mode == LoopUnrollMode::Disable)
    props.unroll = false;
  return createDistribute(props, hasTransforms);
}

llvm::MDNode *ModuleLowering::lowerLoopHints(LoopHintAttr hints,
                                             Attribute loopId) {
  if (!hints)
    return nullptr;
  // The back edges of a loop have the same id and share the node.
  llvm::MDNode *&node = loopIds[loopId ? loopId : hints];
  if (node)
    return node;

  LoopProperties props;
  props.mustProgress = hints.getMustProgress();
  props.licmDisabled = hints.getLicmDisabled();
  props.align = hints.getCodeAlign();
  // TODO(cir): `parallel` needs an access group on the memory operations of the
  // loop, which the node refers to.
  assert(!cir::MissingFeatures::loopParallelAccesses());
  // Missing start and end locations.
  assert(!cir::MissingFeatures::generateDebugInfo());
  bool hasTransforms = false;
  props = LoopHintLowering(ctx, hints).createFullUnroll(props, hasTransforms);

  // A loop with hints has a node even if it has no properties, as is the case
  // for a loop that is jammed into its parent.
  SmallVector<llvm::Metadata *> operands = {nullptr};
  props.append(ctx, operands);
  node = llvm::MDNode::getDistinct(ctx, operands);
  node->replaceOperandWith(0, node);
  return node;
}
