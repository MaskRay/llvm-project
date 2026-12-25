//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace cir;
using namespace cir::direct;

LogicalResult ModuleLowering::typeError(Location loc, Type type) {
  if (auto func = llvm::dyn_cast<FuncType>(type)) {
    if (!convertType(func.getReturnType()))
      return typeError(loc, func.getReturnType());
    for (Type input : func.getInputs())
      if (!convertType(input))
        return typeError(loc, input);
  }
  return emitError(loc) << "ClangIR lowering NYI: cannot convert " << type;
}

bool ModuleLowering::isSplitStorageBitInt(IntType type) {
  if (!type.isBitInt())
    return false;
  unsigned bits = type.getStorageTypeWidth(dl);
  llvm::Align align = llvmModule.getDataLayout().getABITypeAlign(
      llvm::IntegerType::get(ctx, bits));
  return llvm::alignTo(bits / 8, align) != bits / 8;
}

llvm::Type *ModuleLowering::convertTypeForMemory(Type type) {
  if (llvm::isa<BoolType>(type))
    return llvm::IntegerType::get(ctx, dl.getTypeSizeInBits(type));
  if (auto matrixTy = llvm::dyn_cast<MatrixType>(type)) {
    llvm::Type *elementTy = convertType(matrixTy.getElementType());
    return elementTy
               ? llvm::ArrayType::get(elementTy, matrixTy.getNumRows() *
                                                     matrixTy.getNumColumns())
               : nullptr;
  }
  if (auto vecTy = llvm::dyn_cast<VectorType>(type))
    if (llvm::isa<BoolType>(vecTy.getElementType()) && !vecTy.isScalable())
      return llvm::IntegerType::get(ctx, vecTy.getBoolStorageWidth());
  if (auto intTy = llvm::dyn_cast<IntType>(type); intTy && intTy.isBitInt()) {
    unsigned bits = intTy.getStorageTypeWidth(dl);
    if (isSplitStorageBitInt(intTy))
      return llvm::ArrayType::get(llvm::Type::getInt8Ty(ctx), bits / 8);
    return llvm::IntegerType::get(ctx, bits);
  }
  return convertType(type);
}

llvm::Type *ModuleLowering::convertTypeForLoadStore(Type type) {
  // Even with split storage the integer is accessed as a whole.
  if (auto intTy = llvm::dyn_cast<IntType>(type); intTy && intTy.isBitInt())
    return llvm::IntegerType::get(ctx, intTy.getStorageTypeWidth(dl));
  if (llvm::isa<MatrixType>(type))
    return convertType(type);
  return convertTypeForMemory(type);
}

// Appends the memory types of the members that own bytes.
static bool appendMembers(ModuleLowering &m, StructType type,
                          SmallVectorImpl<llvm::Type *> &out) {
  for (Type member : type.getMembers()) {
    // StructType::getLLVMFieldIndex maps to the numbering without them.
    if (!memberOwnsBytes(member))
      continue;
    out.push_back(m.convertTypeForMemory(memberStorageType(member)));
    if (!out.back())
      return false;
  }
  return true;
}

// The largest member and the padding.
static bool appendMembers(ModuleLowering &m, UnionType type,
                          SmallVectorImpl<llvm::Type *> &out) {
  if (!type.getMembers().empty())
    if (Type storage = type.getUnionStorageType(m.dl)) {
      out.push_back(m.convertTypeForMemory(storage));
      if (!out.back())
        return false;
    }
  if (Type padding = type.getPadding()) {
    out.push_back(m.convertTypeForMemory(padding));
    if (!out.back())
      return false;
  }
  return true;
}

template <typename RecordT>
static llvm::Type *convertRecord(ModuleLowering &m, RecordT type) {
  SmallVector<llvm::Type *> members;
  if (!appendMembers(m, type, members))
    return nullptr;
  if (!type.getName())
    return llvm::StructType::get(m.ctx, members, type.getPacked());
  return llvm::StructType::create(m.ctx, members, type.getPrefixedName(),
                                  type.getPacked());
}

llvm::Type *ModuleLowering::convertType(Type type) {
  if (llvm::Type *cached = types.lookup(type))
    return cached;
  using R = llvm::Type *;
  R result =
      llvm::TypeSwitch<Type, R>(type)
          .Case([&](PointerType t) -> R {
            ptr::MemorySpaceAttrInterface as = t.getAddrSpace();
            if (llvm::isa_and_present<LangAddressSpaceAttr>(as))
              return nullptr;
            auto target = llvm::dyn_cast_if_present<TargetAddressSpaceAttr>(as);
            return getPtrTy(target ? target.getValue() : 0);
          })
          .Case([&](VPtrType) -> R { return getPtrTy(); })
          .Case([&](VTableEntryType) -> R {
            if (dl.target.relativeVTables)
              return llvm::Type::getInt32Ty(ctx);
            return getPtrTy(dl.target.globalsAddrSpace);
          })
          // On the device these are 64-bit handles.
          .Case<CUDADeviceSurfaceType, CUDADeviceTextureType>(
              [&](auto) -> R { return llvm::Type::getInt64Ty(ctx); })
          .Case([&](ArrayType t) -> R {
            R element = convertTypeForMemory(t.getElementType());
            return element ? llvm::ArrayType::get(element, t.getSize())
                           : nullptr;
          })
          .Case([&](SveCountType) -> R {
            return llvm::TargetExtType::get(ctx, "aarch64.svcount");
          })
          .Case([&](SveTupleType t) -> R {
            R element = convertType(t.getVectorType());
            if (!element)
              return nullptr;
            return llvm::StructType::get(
                ctx, SmallVector<R>(t.getNumVectors(), element));
          })
          .Case([&](VectorType t) -> R {
            // How vectors of narrow _BitInt are laid out is an open question,
            // see https://github.com/llvm/llvm-project/issues/244489.
            if (auto intTy = llvm::dyn_cast<IntType>(t.getElementType());
                intTy && intTy.isBitInt() && intTy.getWidth() < 8)
              return nullptr;
            R element = convertType(t.getElementType());
            if (!element)
              return nullptr;
            // An opaque float is itself a one-element vector.
            if (auto *vec = llvm::dyn_cast<llvm::VectorType>(element))
              element = vec->getElementType();
            return llvm::VectorType::get(element, t.getSize());
          })
          .Case([&](MatrixType t) -> R {
            R element = convertType(t.getElementType());
            return element ? llvm::FixedVectorType::get(
                                 element, t.getNumRows() * t.getNumColumns())
                           : nullptr;
          })
          .Case([&](BoolType) -> R { return llvm::Type::getInt1Ty(ctx); })
          .Case([&](IntType t) -> R {
            return llvm::IntegerType::get(ctx, t.getWidth());
          })
          .Case([&](IntegerType t) -> R {
            return llvm::IntegerType::get(ctx, t.isIndex() ? 64 : t.getWidth());
          })
          .Case([&](SingleType) -> R { return llvm::Type::getFloatTy(ctx); })
          .Case([&](DoubleType) -> R { return llvm::Type::getDoubleTy(ctx); })
          .Case([&](FP80Type) -> R { return llvm::Type::getX86_FP80Ty(ctx); })
          .Case([&](FP128Type) -> R { return llvm::Type::getFP128Ty(ctx); })
          .Case([&](FP16Type) -> R { return llvm::Type::getHalfTy(ctx); })
          .Case([&](BF16Type) -> R { return llvm::Type::getBFloatTy(ctx); })
          .Case([&](LongDoubleType t) -> R {
            return convertType(t.getUnderlying());
          })
          .Case([&](MFloat8Type t) -> R {
            return llvm::FixedVectorType::get(
                llvm::IntegerType::get(ctx, t.getWidth()), 1);
          })
          .Case([&](ComplexType t) -> R {
            R element = convertType(t.getElementType());
            return element ? llvm::StructType::get(element, element) : nullptr;
          })
          .Case([&](FuncType t) -> R {
            R ret = convertType(t.getReturnType());
            if (!ret)
              return nullptr;
            SmallVector<R> params;
            for (Type input : t.getInputs()) {
              params.push_back(convertType(input));
              if (!params.back())
                return nullptr;
            }
            return llvm::FunctionType::get(ret, params, t.isVarArg());
          })
          .Case<StructType, UnionType>(
              [&](auto t) -> R { return convertRecord(*this, t); })
          .Case([&](VoidType) -> R { return llvm::Type::getVoidTy(ctx); })
          .Case([&](TokenType) -> R { return llvm::Type::getTokenTy(ctx); })
          .Default(R());
  return types[type] = result;
}
