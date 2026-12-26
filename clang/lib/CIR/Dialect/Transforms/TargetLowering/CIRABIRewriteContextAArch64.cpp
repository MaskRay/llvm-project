//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The AArch64 rewrite context, which expands cir.va_arg through the AAPCS64
// __stack / __gr_top / __vr_top / __gr_offs / __vr_offs va_list.
//
//===----------------------------------------------------------------------===//

#include "CIRABIRewriteContext.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

using namespace cir;

namespace {

class AArch64ABIRewriteContext final : public CIRABIRewriteContext {
public:
  AArch64ABIRewriteContext(Module module, const DataLayout &dl,
                           bool enableNoundefAttrs, bool softFloat)
      : CIRABIRewriteContext(module, dl, enableNoundefAttrs),
        softFloat(softFloat) {}

protected:
  LogicalResult expandVAArg(VAArgOp op, const ArgClassification &ac,
                            OpBuilder &opBuilder) override;

private:
  // Whether the module uses the soft-float ABI, which has no vector
  // registers, so floating-point and vector values are read from the general
  // register save area.
  bool softFloat;
};

} // namespace

// The alignment AAPCS64 places a variadic argument at.  This is the
// unadjusted alignment, which an `aligned` attribute on a record does not
// raise.
static uint64_t unadjustedArgAlign(Type ty, Module modOp,
                                   const DataLayout &dl) {
  if (auto recTy = dyn_cast<RecordType>(ty))
    if (auto layout = tryGetRecordLayout(modOp, recTy.getName()))
      return layout.getUnadjustedAlign();
  return dl.getTypeABIAlignment(ty);
}

// Whether AAPCS64 treats \p ty as an aggregate rather than a scalar.
static bool isAAPCS64Aggregate(Type ty) {
  return isa<RecordType, ArrayType, ComplexType>(ty);
}

LogicalResult AArch64ABIRewriteContext::expandVAArg(VAArgOp op,
                                                    const ArgClassification &ac,
                                                    OpBuilder &opBuilder) {
  CIRBaseBuilderTy builder(opBuilder);
  Location loc = op.getLoc();
  Type resultTy = op.getType();
  Value valist = op.getArgList();

  switch (ac.getKind()) {
  case ArgKind::Direct:
  case ArgKind::Extend:
    if (ac.getDirectOffset())
      return reportVAArgNYI(op, "a type read at an offset into its register");
    break;
  case ArgKind::Indirect:
    if (ac.isByVal())
      return reportVAArgNYI(op, "a type passed byval");
    break;
  case ArgKind::IndirectAliased:
    return reportVAArgNYI(op, "a type passed byref");
  case ArgKind::Expand:
    return reportVAArgNYI(op, "a type expanded into its fields");
  case ArgKind::Ignore:
    llvm_unreachable("rewriteVAArg replaces an ignored va_arg");
  }

  auto vaListRecTy =
      dyn_cast<RecordType>(cast<PointerType>(valist.getType(op)).getPointee());
  if (!vaListRecTy || vaListRecTy.getNumElements() != 5) {
    return reportVAArgNYI(op, "a va_list that is not the five-field __stack / "
                              "__gr_top / __vr_top / __gr_offs / __vr_offs "
                              "cursor");
  }
  llvm::ArrayRef<Type> vaFields = vaListRecTy.getMembers();

  IntType byteTy = builder.getUIntNTy(8);
  bool isIndirect = ac.getKind() == ArgKind::Indirect;
  bool isBigEndian = dl.isBigEndian();
  bool isAggregate = isAAPCS64Aggregate(resultTy);
  uint64_t tySize = dl.getTypeAllocSize(resultTy).getFixedValue();
  uint64_t tyAlign = unadjustedArgAlign(resultTy, module, dl);

  // An indirect argument is passed as a pointer to a copy.  Otherwise the
  // coerced type says which registers carry the value, and an array coercion
  // spreads it over one register per element.
  Type baseTy = resultTy;
  if (isIndirect)
    baseTy = builder.getPointerTo(byteTy);
  else if (ac.getCoercedType())
    baseTy = ac.getCoercedType();
  unsigned numRegs = 1;
  if (auto arrTy = dyn_cast<ArrayType>(baseTy)) {
    baseTy = arrTy.getElementType();
    numRegs = arrTy.getSize();
  }
  // An mfp8 is passed in a vector register, as a <1 x i8>.
  bool isFPR =
      !softFloat && isa<FPTypeInterface, VectorType, MFloat8Type>(baseTy);
  bool isHFA = isFPR && isAggregate;

  // Each vector register save slot is 16 bytes, whatever part of it the value
  // fills.  General register slots are 8 bytes and packed.
  unsigned offsIdx = isFPR ? 4 : 3;
  unsigned topIdx = isFPR ? 2 : 1;
  llvm::StringRef offsName = isFPR ? "__vr_offs" : "__gr_offs";
  llvm::StringRef topName = isFPR ? "__vr_top" : "__gr_top";
  uint64_t regSize =
      isFPR ? 16 * numRegs : llvm::alignTo(isIndirect ? 8 : tySize, 8);
  uint64_t regSlotSize = isFPR ? 16 : 8;

  builder.setInsertionPoint(op);

  // The offset is negative, counting up to zero, while registers remain.
  // A value aligned to more than 8 bytes starts at an even general register.
  Value offsP = builder.createGetMember(
      loc, builder.getPointerTo(vaFields[offsIdx]), valist, offsName, offsIdx);
  llvm::Align offsAlign =
      llvm::commonAlignment(llvm::Align(dl.getTypeABIAlignment(vaListRecTy)),
                            vaListRecTy.getElementOffset(dl, offsIdx));
  Value offs =
      builder.createLoad(loc, offsP, /*isVolatile=*/false, offsAlign.value());
  Type offsTy = offs.getType(op);
  Value zero = builder.getConstantInt(loc, offsTy, 0);
  Value usingStack = builder.createCompare(loc, CmpOpKind::ge, offs, zero);
  Value regOffs = offs;
  if (!isFPR && !isIndirect && tyAlign > 8) {
    regOffs = builder.createAdd(
        loc, offs, builder.getConstantInt(loc, offsTy, tyAlign - 1));
    regOffs = builder.createAnd(
        loc, regOffs,
        builder.getConstantInt(loc, offsTy, -static_cast<int64_t>(tyAlign)));
  }
  Value newOffs = builder.createAdd(
      loc, regOffs, builder.getConstantInt(loc, offsTy, regSize));

  // Once the offset is non-negative it is left unchanged.  Otherwise it is
  // advanced past this value even when the value does not fit, since an
  // argument passed on the stack also uses up the remaining registers.
  Value inRegs =
      TernaryOp::create(
          builder, loc, usingStack,
          /*trueBuilder=*/
          [&](OpBuilder &ob, Location l) {
            CIRBaseBuilderTy b(ob);
            YieldOp::create(b, l, Value(b.getBool(false, l)));
          },
          /*falseBuilder=*/
          [&](OpBuilder &ob, Location l) {
            CIRBaseBuilderTy b(ob);
            b.createStore(l, newOffs, offsP, /*isVolatile=*/false,
                          /*isNontemporal=*/false, offsAlign.value());
            Value fits = b.createCompare(l, CmpOpKind::le, newOffs, zero);
            YieldOp::create(b, l, fits);
          })
          .getResult();

  // The members of an HFA in registers are 16 bytes apart, so they are copied
  // into a temporary where they are contiguous.
  bool copyHFA = isHFA && numRegs > 1;
  Value hfaTemp;
  uint64_t regAlign = regSlotSize;
  if (copyHFA) {
    regAlign = std::max<uint64_t>(tyAlign, dl.getTypeABIAlignment(baseTy));
    hfaTemp = builder.createAlloca(
        loc, builder.getPointerTo(ArrayType::get(baseTy, numRegs)), "vaarg.hfa",
        regAlign);
  }

  // On a big-endian target a value smaller than its slot is at the high end
  // of the slot.  In a register slot this applies to scalars and to the
  // members of an HFA.  In a stack slot it applies only to scalars.
  uint64_t regBEOffset = 0;
  if (isBigEndian && copyHFA) {
    uint64_t baseSize = dl.getTypeAllocSize(baseTy).getFixedValue();
    if (baseSize < 16)
      regBEOffset = 16 - baseSize;
  } else if (isBigEndian && !isIndirect && (isHFA || !isAggregate) &&
             tySize < regSlotSize) {
    regBEOffset = regSlotSize - tySize;
    regAlign =
        llvm::commonAlignment(llvm::Align(regAlign), regBEOffset).value();
  }
  uint64_t stackSlotSize = 8;
  uint64_t stackAlign = std::max<uint64_t>(stackSlotSize, tyAlign);
  uint64_t stackBEOffset = 0;
  if (isBigEndian && !isAggregate && tySize < stackSlotSize) {
    stackBEOffset = stackSlotSize - tySize;
    stackAlign =
        llvm::commonAlignment(llvm::Align(stackAlign), stackBEOffset).value();
  }

  Value addr =
      TernaryOp::create(
          builder, loc, inRegs,
          /*trueBuilder=*/
          [&](OpBuilder &ob, Location l) {
            CIRBaseBuilderTy b(ob);
            Value regTop = b.createLoad(
                l, b.createGetMember(l, b.getPointerTo(vaFields[topIdx]),
                                     valist, topName, topIdx));
            Value regAddr =
                b.createPtrStride(l, b.createPtrBitcast(regTop, byteTy),
                                  regOffs, PtrOffsetFlags::InBounds);
            if (copyHFA) {
              Value elems = b.createCast(l, CastKind::array_to_ptrdecay,
                                         hfaTemp, b.getPointerTo(baseTy));
              uint64_t baseSize = dl.getTypeAllocSize(baseTy).getFixedValue();
              for (unsigned i = 0; i < numRegs; ++i) {
                uint64_t srcOffset = 16 * i + regBEOffset;
                Value src = b.createPtrStride(l, regAddr,
                                              b.getSignedInt(l, srcOffset, 64),
                                              PtrOffsetFlags::InBounds);
                Value elem = b.createAlignedLoad(
                    l, b.createPtrBitcast(src, baseTy),
                    llvm::commonAlignment(llvm::Align(16), srcOffset).value());
                Value dst =
                    b.createPtrStride(l, elems, b.getSignedInt(l, i, 64),
                                      PtrOffsetFlags::InBounds);
                b.createStore(
                    l, elem, dst, /*isVolatile=*/false,
                    /*isNontemporal=*/false,
                    llvm::commonAlignment(llvm::Align(regAlign), i * baseSize)
                        .value());
              }
              regAddr = b.createPtrBitcast(hfaTemp, byteTy);
            } else if (regBEOffset) {
              regAddr = b.createPtrStride(l, regAddr,
                                          b.getSignedInt(l, regBEOffset, 64),
                                          PtrOffsetFlags::InBounds);
            }
            YieldOp::create(b, l, regAddr);
          },
          /*falseBuilder=*/
          [&](OpBuilder &ob, Location l) {
            CIRBaseBuilderTy b(ob);
            Value stackP = b.createGetMember(l, b.getPointerTo(vaFields[0]),
                                             valist, "__stack", 0);
            Value stack = b.createPtrBitcast(b.createLoad(l, stackP), byteTy);
            if (!isIndirect && tyAlign > 8)
              stack = roundPointerUpToAlignment(b, l, stack, tyAlign);
            uint64_t stackSize = isIndirect
                                     ? stackSlotSize
                                     : llvm::alignTo(tySize, stackSlotSize);
            b.createStore(l,
                          b.createPtrStride(l, stack,
                                            b.getSignedInt(l, stackSize, 64),
                                            PtrOffsetFlags::InBounds),
                          stackP);
            if (stackBEOffset)
              stack = b.createPtrStride(l, stack,
                                        b.getSignedInt(l, stackBEOffset, 64),
                                        PtrOffsetFlags::InBounds);
            YieldOp::create(b, l, stack);
          })
          .getResult();

  uint64_t addrAlign = std::min(regAlign, stackAlign);
  if (!isIndirect)
    return replaceVAArgResult(builder, op, addr, addrAlign);
  Value ptrAddr =
      builder.createPtrBitcast(addr, builder.getPointerTo(resultTy));
  Value resultAddr = builder.createAlignedLoad(loc, ptrAddr, addrAlign);
  return replaceVAArgResult(builder, op, resultAddr, tyAlign);
}

std::unique_ptr<CIRABIRewriteContext>
cir::createAArch64ABIRewriteContext(Module module, const DataLayout &dl,
                                    bool enableNoundefAttrs, bool softFloat) {
  return std::make_unique<AArch64ABIRewriteContext>(
      module, dl, enableNoundefAttrs, softFloat);
}
