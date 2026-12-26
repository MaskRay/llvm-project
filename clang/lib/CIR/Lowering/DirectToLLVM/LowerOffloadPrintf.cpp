//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowering of cir.offload.printf to the printf runtime interface of each device
// target.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SparseBitVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/AMDGPUEmitPrintf.h"

using namespace cir;
using namespace cir::direct;

//===----------------------------------------------------------------------===//
// NVPTX
//===----------------------------------------------------------------------===//

// vprintf takes two args: A format string, and a pointer to a buffer containing
// the varargs.
//
// For example, the call
//
//   printf("format string", arg1, arg2, arg3);
//
// is converted into something resembling
//
//   struct Tmp {
//     Arg1 a1;
//     Arg2 a2;
//     Arg3 a3;
//   };
//   char* buf = alloca(sizeof(Tmp));
//   *(Tmp*)buf = {a1, a2, a3};
//   vprintf("format string", buf);
//
// `buf` is aligned to the max of {alignof(Arg1), ...}. Furthermore, each of
// the args is itself aligned to its ABI alignment.
//
// `args` have undergone the standard C vararg promotion (short -> int, float ->
// double etc).
static llvm::Value *packNVPTXPrintfArgs(llvm::IRBuilderBase &b,
                                        llvm::Function &fn,
                                        ArrayRef<llvm::Value *> args) {
  if (args.empty())
    return llvm::ConstantPointerNull::get(b.getPtrTy());

  // The arguments can be stored into a struct because vprintf does not accept
  // aggregates.
  const llvm::DataLayout &dl = fn.getDataLayout();
  auto *bufferTy = llvm::StructType::get(
      b.getContext(),
      llvm::map_to_vector(args, [](llvm::Value *v) { return v->getType(); }));

  // Allocate the buffer in the entry block, so that a printf in a loop does
  // not grow the stack on every iteration.
  llvm::AllocaInst *buffer;
  {
    llvm::IRBuilderBase::InsertPointGuard guard(b);
    b.SetInsertPoint(fn.getEntryBlock().begin());
    buffer = b.CreateAlloca(bufferTy, /*AddrSpace=*/0, b.getInt32(1));
    buffer->setAlignment(dl.getABITypeAlign(bufferTy));
  }
  for (auto [i, arg] : llvm::enumerate(args))
    b.CreateStore(arg, b.CreateStructGEP(bufferTy, buffer, i));
  return buffer;
}

//===----------------------------------------------------------------------===//
// Constant strings
//===----------------------------------------------------------------------===//

// Folds a constant through widening integral casts, each at its own width.
// `seen` stops at the cycles that unreachable code may have.
static std::optional<APInt> foldConstantInt(const Tables &t, Value value,
                                            SmallPtrSetImpl<Operation> &seen) {
  Operation def = value.getDefiningOp(t);
  if (!def || !seen.insert(def).second)
    return std::nullopt;
  if (auto constant = llvm::dyn_cast<ConstantOp>(def)) {
    auto intAttr = llvm::dyn_cast<IntAttr>(constant.getValue());
    return intAttr ? std::optional(intAttr.getValue()) : std::nullopt;
  }
  auto cast = llvm::dyn_cast<CastOp>(def);
  if (!cast || cast.getKind() != CastKind::integral)
    return std::nullopt;
  auto srcTy = llvm::dyn_cast<IntType>(cast.getSrc().getType(t));
  auto dstTy = llvm::dyn_cast<IntType>(cast.getType());
  if (!srcTy || !dstTy || dstTy.getWidth() < srcTy.getWidth() ||
      dstTy.getWidth() > 64)
    return std::nullopt;
  std::optional<APInt> src = foldConstantInt(t, cast.getSrc(), seen);
  if (!src)
    return std::nullopt;
  return srcTy.isUnsigned() ? src->zext(dstTy.getWidth())
                            : src->sext(dstTy.getWidth());
}

static std::optional<int64_t> getConstantInt(const Tables &t,
                                             TypedValue<IntType> value) {
  SmallPtrSet<Operation, 4> seen;
  std::optional<APInt> result = foldConstantInt(t, value, seen);
  if (!result || result->getBitWidth() > 64)
    return std::nullopt;
  if (value.getType(t).isSigned())
    return result->getSExtValue();
  // An unsigned value past INT64_MAX cannot be a byte offset here:
  // returning it would wrap negative in the signed offset below.
  if (result->getActiveBits() > 63)
    return std::nullopt;
  return result->getZExtValue();
}

// Adds the size of `index` elements to `offset`. Returns false if that is not
// known.
static bool addConstantOffset(const Tables &t, int64_t &offset,
                              TypedValue<IntType> index, Type elementTy,
                              const DataLayout &dl) {
  std::optional<int64_t> value = getConstantInt(t, index);
  if (!value)
    return false;
  llvm::TypeSize size = dl.getTypeAllocSize(elementTy);
  if (size.isScalable() || !llvm::isUInt<63>(size.getFixedValue()))
    return false;
  int64_t step;
  return !llvm::MulOverflow(*value, static_cast<int64_t>(size.getFixedValue()),
                            step) &&
         !llvm::AddOverflow(offset, step, offset);
}

static bool isByteType(Type type) {
  auto intTy = llvm::dyn_cast<IntType>(type);
  return intTy && intTy.getWidth() == 8;
}

// The string that `ptr` points to if it is a known constant.
static std::optional<std::string>
getConstantString(ModuleLowering &m, const Tables &t, Value ptr) {
  int64_t offset = 0;
  SmallPtrSet<Operation, 8> seen;
  while (Operation def = ptr.getDefiningOp(t)) {
    if (!seen.insert(def).second)
      return std::nullopt;
    if (auto cast = llvm::dyn_cast<CastOp>(def)) {
      if (cast.getKind() != CastKind::array_to_ptrdecay &&
          cast.getKind() != CastKind::bitcast &&
          cast.getKind() != CastKind::address_space)
        break;
      ptr = cast.getSrc();
    } else if (auto stride = llvm::dyn_cast<PtrStrideOp>(def)) {
      Type elementTy = stride.getElementType();
      // Lowering treats void and function elements as bytes, and
      // neither has a data layout entry.
      if (llvm::isa<VoidType, FuncType>(elementTy))
        elementTy = IntType::get(elementTy.getContext(), 8, /*isSigned=*/false);
      if (!addConstantOffset(stride, offset, stride.getStride(), elementTy,
                             m.dl))
        return std::nullopt;
      ptr = stride.getBase();
    } else if (auto element = llvm::dyn_cast<GetElementOp>(def)) {
      if (!llvm::isa<ArrayType>(element.getBaseType().getPointee()) ||
          !addConstantOffset(element, offset, element.getIndex(),
                             element.getElementType(), m.dl))
        return std::nullopt;
      ptr = element.getBase();
    } else {
      break;
    }
  }

  auto getGlobal = ptr.getDefiningOp<GetGlobalOp>(t);
  if (!getGlobal)
    return std::nullopt;
  auto global = m.symbols.lookup<GlobalOp>(getGlobal.getName());
  if (!global)
    return std::nullopt;
  std::optional<Attribute> init = global.getInitialValue();
  auto arrayTy = llvm::dyn_cast<ArrayType>(global.getSymType());
  if (!global.getConstant() || !init || !arrayTy ||
      !isByteType(arrayTy.getElementType()))
    return std::nullopt;
  // The linker may pick another definition of an interposable global, and the
  // host may overwrite an externally initialized one before the kernel runs.
  if (isInterposableLinkage(global.getLinkage()) ||
      global->hasAttr(cir::AttrName::CUDAExternallyInitialized))
    return std::nullopt;

  std::string data;
  if (auto array = llvm::dyn_cast<ConstArrayAttr>(*init)) {
    if (auto str = llvm::dyn_cast<StringAttr>(array.getElts())) {
      data = str.getValue().str();
    } else if (auto elements = llvm::dyn_cast<ArrayAttr>(array.getElts())) {
      for (Attribute element : elements) {
        auto byte = llvm::dyn_cast<IntAttr>(element);
        if (!byte || !isByteType(byte.getType()))
          return std::nullopt;
        data.push_back(static_cast<char>(byte.getValue().getZExtValue()));
      }
    } else {
      return std::nullopt;
    }
  } else if (!llvm::isa<ZeroAttr>(*init)) {
    return std::nullopt;
  }
  // Add back the trailing NULs the string attribute leaves out.
  data.resize(arrayTy.getSize(), '\0');

  if (offset < 0 || static_cast<uint64_t>(offset) > data.size())
    return std::nullopt;
  StringRef rest = StringRef(data).drop_front(offset);
  return rest.take_until([](char c) { return c == '\0'; }).str();
}

//===----------------------------------------------------------------------===//
// AMDGPU
//===----------------------------------------------------------------------===//

namespace {
// A string argument of buffered printf. The sizes are null if it is constant.
struct PrintfString {
  std::string str;
  llvm::Value *size = nullptr;
  llvm::Value *alignedSize = nullptr;
};

class AMDGPUPrintfLowering {
public:
  AMDGPUPrintfLowering(ModuleLowering &m, llvm::Function &fn,
                       llvm::IRBuilderBase &b, OffloadPrintfOp op,
                       ArrayRef<llvm::Value *> args, unsigned genericAddrSpace)
      : m(m), fn(fn), b(b), dl(fn.getDataLayout()), op(op), args(args),
        genericAddrSpace(genericAddrSpace) {}

  // Leaves the builder at the block that the code after the call goes to.
  // Returns null after an error.
  llvm::Value *lower(bool isBuffered);

private:
  llvm::BasicBlock *createBlockBefore(llvm::BasicBlock *next) {
    return llvm::BasicBlock::Create(m.ctx, "", &fn, next);
  }
  llvm::CallInst *createCall(StringRef name, llvm::Type *resultTy,
                             ArrayRef<llvm::Value *> args);
  llvm::Value *createByteGEP(llvm::Value *ptr, llvm::Value *offset) {
    return b.CreateInBoundsGEP(b.getInt8Ty(), ptr, offset);
  }
  // Whether argument `i` is a string. An argument for "%s" that is not a
  // pointer, which the frontend warns about, is sent as a scalar.
  bool isCString(unsigned i) const {
    return specIsCString.test(i) && args[i]->getType()->isPointerTy();
  }
  std::optional<std::string> getConstantArg(unsigned i) {
    return getConstantString(m, op, op->getOperand(i));
  }
  llvm::Value *getStrlenWithNull(llvm::Value *str);
  void addFormatMetadata(StringRef entry, bool onlyIfEmpty);

  llvm::Value *lowerHostcall();
  llvm::Value *appendArg(llvm::Value *desc, llvm::Value *arg, bool isLast);
  llvm::Value *appendString(llvm::Value *desc, unsigned i, bool isLast);

  llvm::Value *lowerBuffered();
  PrintfString getRuntimeString(llvm::Value *str);
  llvm::Value *allocateBuffer(SmallVectorImpl<PrintfString> &strings,
                              llvm::Value *&size);
  void pushArgs(llvm::Value *ptr, ArrayRef<PrintfString> strings);

  ModuleLowering &m;
  llvm::Function &fn;
  llvm::IRBuilderBase &b;
  const llvm::DataLayout &dl;
  OffloadPrintfOp op;
  // The format and the arguments.
  ArrayRef<llvm::Value *> args;
  unsigned genericAddrSpace;

  // The block for the code after the call.
  llvm::BasicBlock *cont = nullptr;
  // Empty if the format is not constant.
  std::string format;
  llvm::SparseBitVector<8> specIsCString;
};
} // namespace

llvm::CallInst *AMDGPUPrintfLowering::createCall(StringRef name,
                                                 llvm::Type *resultTy,
                                                 ArrayRef<llvm::Value *> args) {
  auto *type = llvm::FunctionType::get(
      resultTy,
      llvm::map_to_vector(args, [](llvm::Value *v) { return v->getType(); }),
      /*isVarArg=*/false);
  return b.CreateCall(m.getRuntimeFunction(fn, name, type), args);
}

void AMDGPUPrintfLowering::addFormatMetadata(StringRef entry,
                                             bool onlyIfEmpty) {
  llvm::NamedMDNode *formats =
      m.llvmModule.getOrInsertNamedMetadata("llvm.printf.fmts");
  if (!onlyIfEmpty || formats->getNumOperands() == 0)
    formats->addOperand(
        llvm::MDNode::get(m.ctx, llvm::MDString::get(m.ctx, entry)));
}

// The device library does not provide strlen, so we build our own loop
// here. While we are at it, we also include the terminating null in the length.
llvm::Value *AMDGPUPrintfLowering::getStrlenWithNull(llvm::Value *str) {
  // The length is either zero for a null pointer, or the computed value for an
  // actual string. We need a join block for a phi that represents the final
  // value.
  //
  // Strictly speaking, the zero does not matter since
  // __ockl_printf_append_string_n ignores the length if the pointer is null.
  llvm::BasicBlock *entry = b.GetInsertBlock();
  llvm::BasicBlock *loop = createBlockBefore(cont);
  llvm::BasicBlock *loopEnd = createBlockBefore(cont);
  llvm::BasicBlock *join = createBlockBefore(cont);
  auto *null = llvm::Constant::getNullValue(str->getType());
  b.CreateCondBr(b.CreateICmpEQ(str, null), join, loop);

  b.SetInsertPoint(loop);
  llvm::PHINode *ptr = b.CreatePHI(str->getType(), 2);
  llvm::Value *next = b.CreateGEP(b.getInt8Ty(), ptr, b.getInt64(1));
  llvm::Value *data = b.CreateLoad(b.getInt8Ty(), ptr);
  b.CreateCondBr(b.CreateICmpEQ(data, b.getInt8(0)), loopEnd, loop);
  ptr->addIncoming(next, loop);
  ptr->addIncoming(str, entry);

  // Add one to the computed length.
  b.SetInsertPoint(loopEnd);
  llvm::Value *end = b.CreatePtrToAddr(ptr);
  llvm::Value *begin = b.CreatePtrToAddr(str);
  llvm::Value *length = b.CreateZExt(b.CreateSub(end, begin), b.getInt64Ty());
  length = b.CreateAdd(length, b.getInt64(1));
  b.CreateBr(join);

  b.SetInsertPoint(join);
  llvm::PHINode *result = b.CreatePHI(b.getInt64Ty(), 2);
  result->addIncoming(length, loopEnd);
  result->addIncoming(b.getInt64(0), entry);
  return result;
}

//===----------------------------------------------------------------------===//
// Hostcall printf
//===----------------------------------------------------------------------===//

llvm::Value *AMDGPUPrintfLowering::appendArg(llvm::Value *desc,
                                             llvm::Value *arg, bool isLast) {
  llvm::Type *i64Ty = b.getInt64Ty();
  if (arg->getType()->isPointerTy())
    arg = b.CreatePtrToInt(arg, i64Ty);
  else if (arg->getType()->isDoubleTy())
    arg = b.CreateBitCast(arg, i64Ty);
  else
    arg = b.CreateZExt(arg, i64Ty);
  llvm::Value *zero = b.getInt64(0);
  return createCall("__ockl_printf_append_args", i64Ty,
                    {desc, b.getInt32(1), arg, zero, zero, zero, zero, zero,
                     zero, b.getInt32(isLast)});
}

llvm::Value *AMDGPUPrintfLowering::appendString(llvm::Value *desc, unsigned i,
                                                bool isLast) {
  llvm::Value *str = args[i];
  std::optional<std::string> constant = getConstantArg(i);
  llvm::Value *length =
      constant ? b.getInt64(constant->size() + 1) : getStrlenWithNull(str);
  // __ockl_printf_append_string_n takes a generic pointer, which can address a
  // string in any address space.
  str = b.CreateAddrSpaceCast(str, m.getPtrTy(genericAddrSpace));
  return createCall("__ockl_printf_append_string_n", b.getInt64Ty(),
                    {desc, str, length, b.getInt32(isLast)});
}

llvm::Value *AMDGPUPrintfLowering::lowerHostcall() {
  llvm::Value *desc =
      createCall("__ockl_printf_begin", b.getInt64Ty(), {b.getInt64(0)});
  desc = appendString(desc, 0, args.size() == 1);

  // FIXME: This invokes hostcall once for each argument. We can pack up to
  // seven scalar printf arguments in a single hostcall. See the signature of
  // __ockl_printf_append_args.
  for (unsigned i = 1, e = args.size(); i != e; ++i) {
    bool isLast = i == e - 1;
    desc = isCString(i) ? appendString(desc, i, isLast)
                        : appendArg(desc, args[i], isLast);
  }
  llvm::Value *result = b.CreateTrunc(desc, b.getInt32Ty());
  b.CreateBr(cont);
  b.SetInsertPoint(cont);
  return result;
}

//===----------------------------------------------------------------------===//
// Buffered printf
//===----------------------------------------------------------------------===//

PrintfString AMDGPUPrintfLowering::getRuntimeString(llvm::Value *str) {
  llvm::Value *size = getStrlenWithNull(str);
  // Align the computed length to next 8 byte boundary
  llvm::Value *alignedSize =
      b.CreateAnd(b.CreateAdd(size, b.getInt64(7U)), b.getInt64(~7U));
  return {"", size, alignedSize};
}

// Calculates frame size required for current printf expansion and allocates
// space on printf buffer. Printf frame includes following contents
// [ ControlDWord , format string/Hash , Arguments (each aligned to 8 byte) ]
llvm::Value *
AMDGPUPrintfLowering::allocateBuffer(SmallVectorImpl<PrintfString> &strings,
                                     llvm::Value *&size) {
  // The part of the size that is not constant.
  llvm::Value *runtimeSize = nullptr;
  auto addRuntimeString = [&](llvm::Value *str) {
    strings.push_back(getRuntimeString(str));
    llvm::Value *alignedSize = strings.back().alignedSize;
    runtimeSize =
        runtimeSize ? b.CreateAdd(alignedSize, runtimeSize) : alignedSize;
  };

  // First 4 bytes to be reserved for control dword
  uint64_t constantSize = 4;
  if (!format.empty())
    // First 8 bytes of MD5 hash
    constantSize += 8;
  else
    addRuntimeString(args[0]);

  for (unsigned i = 1, e = args.size(); i != e; ++i) {
    if (!isCString(i)) {
      // We end up expanding non string arguments to 8 bytes
      // (args smaller than 8 bytes)
      constantSize += llvm::alignTo(
          dl.getTypeAllocSize(args[i]->getType()).getFixedValue(), 8);
    } else if (std::optional<std::string> str = getConstantArg(i)) {
      constantSize += llvm::alignTo(str->size() + 1, 8);
      strings.push_back({*str});
    } else {
      addRuntimeString(args[i]);
    }
  }

  // calculate final size value to be passed to printf_alloc
  size = b.getInt64(constantSize);
  if (runtimeSize)
    size = b.CreateAdd(runtimeSize, size);
  size = b.CreateTrunc(size, b.getInt32Ty());

  // call the printf_alloc function
  StringRef name = "__printf_alloc";
  bool isDeclared = m.llvmModule.getNamedValue(name);
  llvm::CallInst *ptr =
      createCall(name, m.getPtrTy(m.dl.target.globalsAddrSpace), {size});
  if (!isDeclared)
    ptr->getCalledFunction()->setDoesNotThrow();
  return ptr;
}

void AMDGPUPrintfLowering::pushArgs(llvm::Value *ptr,
                                    ArrayRef<PrintfString> strings) {
  for (unsigned i = format.empty() ? 0 : 1, e = args.size(); i != e; ++i) {
    if (i != 0 && !isCString(i)) {
      // The runtime reads each non-string argument from a slot of at least 8
      // bytes, also when the stored value is smaller.
      llvm::Value *arg = args[i];
      llvm::Type *type = arg->getType();
      if (type->isIntegerTy() && type->getIntegerBitWidth() < 64)
        arg = b.CreateZExt(arg, b.getInt64Ty());
      else if (type->isFloatingPointTy() &&
               dl.getTypeAllocSize(type).getFixedValue() < 8)
        arg = b.CreateFPExt(arg, b.getDoubleTy());
      b.CreateStore(arg, ptr);
      uint64_t size = dl.getTypeAllocSize(arg->getType()).getFixedValue();
      ptr = createByteGEP(ptr, b.getInt32(llvm::alignTo(size, 8)));
      continue;
    }

    const PrintfString &str = strings.consume_front();
    if (str.size) {
      // This copies the contents of the string, however the next offset
      // is at aligned length, the extra space that might be created due
      // to alignment padding is not populated with any specific value
      // here. This would be safe as long as runtime is sync with
      // the offsets.
      b.CreateMemCpy(ptr, llvm::Align(1), args[i], llvm::Align(1), str.size);
      ptr = createByteGEP(ptr, str.alignedSize);
      continue;
    }

    SmallVector<uint32_t, 16> words;
    llvm::packAMDGPUPrintfConstantString(str.str, words);
    for (uint32_t word : words) {
      b.CreateStore(b.getInt32(word), ptr);
      ptr = createByteGEP(ptr, b.getInt32(4));
    }
  }
}

llvm::Value *AMDGPUPrintfLowering::lowerBuffered() {
  bool isConstantFormat = !format.empty();
  SmallVector<PrintfString> strings;
  llvm::Value *size;
  llvm::Value *ptr = allocateBuffer(strings, size);

  // The buffered version still follows OpenCL printf standards for
  // printf return value, i.e 0 on success, -1 on failure.
  llvm::Value *isAllocated =
      b.CreateICmpNE(ptr, llvm::Constant::getNullValue(ptr->getType()));
  llvm::BasicBlock *push = createBlockBefore(cont);
  b.CreateCondBr(isAllocated, push, cont);
  b.SetInsertPoint(push);

  // Create controlDWord and store as the first entry, format as follows
  // Bit 0 (LSB) -> stream (1 if stderr, 0 if stdout, printf always outputs to
  // stdout) Bit 1 -> constant format string (1 if constant) Bits 2-31 -> size
  // of printf data frame
  llvm::Value *control = b.CreateShl(size, b.getInt32(2));
  if (isConstantFormat)
    control = b.CreateOr(control, b.getInt32(2));
  b.CreateStore(control, ptr);
  ptr = createByteGEP(ptr, b.getInt32(4));

  if (isConstantFormat) {
    // Push the low 64 bits of the MD5 hash of a constant format string onto the
    // buffer, and add them to the metadata.
    addFormatMetadata(llvm::getAMDGPUPrintfFormatMetadata(format),
                      /*onlyIfEmpty=*/false);
    b.CreateStore(b.getInt64(llvm::getAMDGPUPrintfFormatHash(format)), ptr);
    ptr = createByteGEP(ptr, b.getInt32(8));
  } else {
    // Include a dummy metadata instance in case of only non constant
    // format string usage, This might be an absurd usecase but needs to
    // be done for completeness
    addFormatMetadata(llvm::AMDGPUPrintfNonConstFormatMetadata,
                      /*onlyIfEmpty=*/true);
  }
  pushArgs(ptr, strings);
  b.CreateBr(cont);

  b.SetInsertPoint(cont);
  return b.CreateSExt(b.CreateNot(isAllocated), b.getInt32Ty());
}

llvm::Value *AMDGPUPrintfLowering::lower(bool isBuffered) {
  if (!isBuffered) {
    for (auto [cirArg, arg] : llvm::zip(op.getArgs(), args.drop_front())) {
      llvm::Type *type = arg->getType();
      if (type->isIntegerTy(32) || type->isIntegerTy(64) ||
          type->isDoubleTy() || type->isPointerTy())
        continue;
      op.emitError() << "unsupported argument type " << cirArg.getType(op)
                     << " for AMDGPU printf";
      return nullptr;
    }
  }

  cont = createBlockBefore(b.GetInsertBlock()->getNextNode());
  if (std::optional<std::string> str = getConstantArg(0)) {
    format = *str;
    llvm::locateAMDGPUPrintfCStrings(specIsCString, format);
  }
  return isBuffered ? lowerBuffered() : lowerHostcall();
}

//===----------------------------------------------------------------------===//
// cir.offload.printf
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(OffloadPrintfOp op) {
  auto getModuleString = [&](AttrKey<StringAttr> key) {
    auto str = m.module->getAttr(key);
    return str ? str.getValue() : StringRef();
  };
  llvm::Triple triple(getModuleString(AttrName::Triple));

  if (triple.isNVPTX()) {
    llvm::Value *buffer = packNVPTXPrintfArgs(b, fn, get(op.getArgs()));
    llvm::PointerType *ptrTy = b.getPtrTy();
    // int vprintf(char *format, void *packedData);
    auto *type = llvm::FunctionType::get(b.getInt32Ty(), {ptrTy, ptrTy},
                                         /*isVarArg=*/false);
    llvm::FunctionCallee callee = m.getRuntimeFunction(fn, "vprintf", type);
    // vprintf takes a generic pointer, which can address a format string in any
    // address space.
    llvm::Value *format = b.CreateAddrSpaceCast(get(op.getFormat()), ptrTy);
    return set(op, b.CreateCall(callee, {format, buffer}));
  }

  if (triple.isAMDGCN() ||
      (triple.isSPIRV() && triple.getVendor() == llvm::Triple::AMD)) {
    SmallVector<llvm::Value *> args = get(op->getOperands());
    AMDGPUPrintfLowering lowering(m, fn, b, op, args,
                                  /*genericAddrSpace=*/triple.isSPIRV() ? 4
                                                                        : 0);
    llvm::Value *result = lowering.lower(
        getModuleString(AttrName::AMDGPUPrintfKind) == "buffered");
    return result ? set(op, result) : failure();
  }

  return op.emitError() << "offload printf lowering is NYI for target '"
                        << triple.str() << "'";
}
