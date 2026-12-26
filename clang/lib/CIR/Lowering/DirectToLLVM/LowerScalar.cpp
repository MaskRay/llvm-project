//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Casts, comparisons, and integer and floating-point arithmetic, of scalars and
// element-wise.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/IntrinsicInst.h"

using namespace cir;
using namespace cir::direct;
using llvm::CmpInst;
using llvm::Constant;
using llvm::Instruction;
namespace Intrinsic = llvm::Intrinsic;
using Intrinsic::not_intrinsic;

static Type getElementTypeOrSelf(Type type) {
  if (auto vecTy = llvm::dyn_cast<VectorType>(type))
    return vecTy.getElementType();
  if (auto matrixTy = llvm::dyn_cast<MatrixType>(type))
    return matrixTy.getElementType();
  return type;
}

static bool isSignedInt(Type type) {
  return llvm::cast<IntType>(getElementTypeOrSelf(type)).isSigned();
}

//===----------------------------------------------------------------------===//
// Floating-point environment
//===----------------------------------------------------------------------===//

static StringRef getRoundingName(FenvAttr fenv) {
  switch (fenv.getDynamicRoundingMode()) {
  case FPDynamicRoundingMode::ToNearest:
    return "round.tonearest";
  case FPDynamicRoundingMode::Downward:
    return "round.downward";
  case FPDynamicRoundingMode::Upward:
    return "round.upward";
  case FPDynamicRoundingMode::UpwardZero:
    return "round.towardzero";
  case FPDynamicRoundingMode::ToNearestAway:
    return "round.tonearestaway";
  case FPDynamicRoundingMode::Unknown:
    return "round.dynamic";
  }
  llvm_unreachable("unknown FP dynamic rounding mode");
}

static StringRef getExceptionName(FenvAttr fenv) {
  if (fenv.canIgnoreExceptions())
    return "fpexcept.ignore";
  return fenv.getStrictExcept() ? "fpexcept.strict" : "fpexcept.maytrap";
}

static llvm::Value *getMetadataString(llvm::LLVMContext &ctx, StringRef str) {
  return llvm::MetadataAsValue::get(ctx, llvm::MDString::get(ctx, str));
}

llvm::Value *
FunctionLowering::createFPIntrinsic(Intrinsic::ID id, Intrinsic::ID constrained,
                                    ArrayRef<llvm::Type *> overloads,
                                    ArrayRef<llvm::Value *> args, FenvAttr fenv,
                                    bool hasRounding, llvm::FastMathFlags fmf) {
  if (!fenv || constrained == not_intrinsic)
    return b.CreateIntrinsicWithoutFolding(id, overloads, args, fmf);
  SmallVector<llvm::Value *> allArgs(args);
  if (hasRounding)
    allArgs.push_back(getMetadataString(m.ctx, getRoundingName(fenv)));
  allArgs.push_back(getMetadataString(m.ctx, getExceptionName(fenv)));
  return b.CreateIntrinsicWithoutFolding(constrained, overloads, allArgs, fmf);
}

llvm::Value *FunctionLowering::createFPBinOp(Instruction::BinaryOps opcode,
                                             Intrinsic::ID constrained,
                                             llvm::Value *lhs, llvm::Value *rhs,
                                             FenvAttr fenv,
                                             llvm::FastMathFlags fmf) {
  if (fenv)
    return createFPIntrinsic(not_intrinsic, constrained, {lhs->getType()},
                             {lhs, rhs}, fenv, /*hasRounding=*/true, fmf);
  return b.CreateBinOpFMF(opcode, lhs, rhs, fmf);
}

//===----------------------------------------------------------------------===//
// Casts
//===----------------------------------------------------------------------===//

// Converts between a fixed-length and a scalable vector. They have the same
// element type, or the fixed-length one has i8 elements and the scalable one i1
// elements: a predicate as bytes.
static llvm::Value *createFixedScalableCast(llvm::IRBuilderBase &b,
                                            llvm::Value *v,
                                            llvm::VectorType *dstTy) {
  auto *srcTy = llvm::cast<llvm::VectorType>(v->getType());
  assert(llvm::isa<llvm::ScalableVectorType>(srcTy) !=
             llvm::isa<llvm::ScalableVectorType>(dstTy) &&
         "expected one fixed-length and one scalable vector");
  auto insert = [&](Constant *into, llvm::Value *v) {
    return b.CreateIntrinsicWithoutFolding(Intrinsic::vector_insert,
                                           {into->getType(), v->getType()},
                                           {into, v, b.getInt64(0)});
  };
  auto extract = [&](llvm::Value *v) {
    return b.CreateIntrinsicWithoutFolding(
        Intrinsic::vector_extract, {dstTy, v->getType()}, {v, b.getInt64(0)});
  };
  bool isPredicate = srcTy->getElementType() != dstTy->getElementType();
  assert((!isPredicate ||
          (srcTy->getElementType()->isIntegerTy(8) &&
           dstTy->getElementType()->isIntegerTy(1)) ||
          (srcTy->getElementType()->isIntegerTy(1) &&
           dstTy->getElementType()->isIntegerTy(8))) &&
         "expected the same element type or a predicate");
  auto *predicateTy =
      llvm::isa<llvm::ScalableVectorType>(dstTy) ? dstTy : srcTy;
  uint64_t numBytes =
      llvm::divideCeil(predicateTy->getElementCount().getKnownMinValue(), 8);
  auto *bytesTy = llvm::ScalableVectorType::get(b.getInt8Ty(), numBytes);
  auto *paddedTy = llvm::ScalableVectorType::get(b.getInt1Ty(), numBytes * 8);

  if (llvm::isa<llvm::FixedVectorType>(srcTy)) {
    if (!isPredicate)
      return insert(llvm::PoisonValue::get(dstTy), v);
    v = insert(llvm::PoisonValue::get(bytesTy), v);
    v = b.CreateBitCast(v, paddedTy);
    return paddedTy == dstTy ? v : extract(v);
  }

  if (isPredicate) {
    if (paddedTy != srcTy)
      v = insert(Constant::getNullValue(paddedTy), v);
    v = b.CreateBitCast(v, bytesTy);
  }
  return extract(v);
}

LogicalResult FunctionLowering::lower(CastOp op) {
  llvm::Value *src = get(op.getSrc());
  Type srcTy = op.getSrc().getType(op), dstTy = op.getType();
  llvm::Type *type = m.convertType(dstTy);
  if (!type)
    return m.typeError(op.getLoc(), dstTy);
  Constant *zero = Constant::getNullValue(src->getType());
  FenvAttr fenv = op.getFenvAttr();
  // A constrained conversion.
  auto convert = [&](Intrinsic::ID id, bool hasRounding) {
    return set(op, createFPIntrinsic(not_intrinsic, id, {type, src->getType()},
                                     {src}, fenv, hasRounding, {}));
  };

  switch (op.getKind()) {
  case CastKind::array_to_ptrdecay: {
    Type pointee = llvm::cast<PointerType>(dstTy).getPointee();
    llvm::Type *elementTy = m.convertTypeForMemory(pointee);
    if (!elementTy)
      return m.typeError(op.getLoc(), pointee);
    return set(op, b.CreateGEP(elementTy, src, b.getInt32(0)));
  }
  case CastKind::int_to_bool:
  case CastKind::ptr_to_bool:
    return set(op, b.CreateICmpNE(src, zero));
  case CastKind::float_to_bool:
    return set(op, b.CreateFCmpUNE(src, zero));
  case CastKind::integral:
    return set(op, b.CreateIntCast(src, type, isSignedInt(srcTy)));
  case CastKind::floating: {
    auto srcFP = llvm::dyn_cast<FPTypeInterface>(getElementTypeOrSelf(srcTy));
    auto dstFP = llvm::dyn_cast<FPTypeInterface>(getElementTypeOrSelf(dstTy));
    if (!srcFP || !dstFP)
      return op.emitError() << "NYI cast from " << getElementTypeOrSelf(srcTy)
                            << " to " << getElementTypeOrSelf(dstTy);
    bool isTrunc = srcFP.getWidth() > dstFP.getWidth();
    if (fenv)
      return convert(isTrunc ? Intrinsic::experimental_constrained_fptrunc
                             : Intrinsic::experimental_constrained_fpext,
                     /*hasRounding=*/isTrunc);
    return set(op,
               isTrunc ? b.CreateFPTrunc(src, type) : b.CreateFPExt(src, type));
  }
  case CastKind::int_to_ptr:
    return set(op, b.CreateIntToPtr(src, type));
  case CastKind::ptr_to_int:
    return set(op, b.CreatePtrToInt(src, type));
  case CastKind::bool_to_int:
    return set(op, b.CreateZExt(src, type));
  case CastKind::bool_to_float:
    return set(op, b.CreateUIToFP(src, type));
  case CastKind::int_to_float: {
    bool isSigned = isSignedInt(srcTy);
    if (fenv)
      return convert(isSigned ? Intrinsic::experimental_constrained_sitofp
                              : Intrinsic::experimental_constrained_uitofp,
                     /*hasRounding=*/true);
    return set(op, isSigned ? b.CreateSIToFP(src, type)
                            : b.CreateUIToFP(src, type));
  }
  case CastKind::float_to_int: {
    bool isSigned = isSignedInt(dstTy);
    if (fenv)
      return convert(isSigned ? Intrinsic::experimental_constrained_fptosi
                              : Intrinsic::experimental_constrained_fptoui,
                     /*hasRounding=*/false);
    return set(op, isSigned ? b.CreateFPToSI(src, type)
                            : b.CreateFPToUI(src, type));
  }
  case CastKind::bitcast: {
    auto srcVecTy = llvm::dyn_cast<VectorType>(srcTy);
    auto dstVecTy = llvm::dyn_cast<VectorType>(dstTy);
    if (srcVecTy && dstVecTy && srcVecTy.isScalable() != dstVecTy.isScalable())
      return set(op, createFixedScalableCast(
                         b, src, llvm::cast<llvm::VectorType>(type)));
    if (src->getType() != type &&
        !llvm::CastInst::castIsValid(llvm::Instruction::BitCast, src, type))
      return op.emitError("cannot bitcast ") << srcTy << " to " << dstTy;
    return set(op, b.CreateBitCast(src, type));
  }
  case CastKind::address_space:
    return set(op, b.CreateAddrSpaceCast(src, type));
  default:
    return op.emitError("Unhandled cast kind: ")
           << stringifyCastKind(op.getKind());
  }
}

LogicalResult FunctionLowering::lower(BuiltinIntCastOp op) {
  // A builtin integer type has no sign, so the CIR type decides.
  Type srcTy = op.getSrc().getType(op);
  auto intTy = llvm::dyn_cast<IntType>(srcTy);
  if (!intTy)
    intTy = llvm::dyn_cast<IntType>(op.getType());
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(
      op, b.CreateIntCast(get(op.getSrc()), type, intTy && intTy.isSigned()));
}

//===----------------------------------------------------------------------===//
// Comparisons
//===----------------------------------------------------------------------===//

static CmpInst::Predicate getICmpPredicate(CmpOpKind kind, bool isSigned) {
  switch (kind) {
  case CmpOpKind::eq:
    return CmpInst::ICMP_EQ;
  case CmpOpKind::ne:
    return CmpInst::ICMP_NE;
  case CmpOpKind::lt:
    return isSigned ? CmpInst::ICMP_SLT : CmpInst::ICMP_ULT;
  case CmpOpKind::le:
    return isSigned ? CmpInst::ICMP_SLE : CmpInst::ICMP_ULE;
  case CmpOpKind::gt:
    return isSigned ? CmpInst::ICMP_SGT : CmpInst::ICMP_UGT;
  case CmpOpKind::ge:
    return isSigned ? CmpInst::ICMP_SGE : CmpInst::ICMP_UGE;
  case CmpOpKind::one:
  case CmpOpKind::uno:
    llvm_unreachable("FP-only comparison used with integer type");
  }
  llvm_unreachable("unknown CmpOpKind");
}

static CmpInst::Predicate getFCmpPredicate(CmpOpKind kind) {
  switch (kind) {
  case CmpOpKind::eq:
    return CmpInst::FCMP_OEQ;
  case CmpOpKind::ne:
    return CmpInst::FCMP_UNE;
  case CmpOpKind::lt:
    return CmpInst::FCMP_OLT;
  case CmpOpKind::le:
    return CmpInst::FCMP_OLE;
  case CmpOpKind::gt:
    return CmpInst::FCMP_OGT;
  case CmpOpKind::ge:
    return CmpInst::FCMP_OGE;
  case CmpOpKind::one:
    return CmpInst::FCMP_ONE;
  case CmpOpKind::uno:
    return CmpInst::FCMP_UNO;
  }
  llvm_unreachable("unknown CmpOpKind");
}

static CmpInst::Predicate getFCmpPredicate(FCmpOpKind kind) {
  switch (kind) {
  case FCmpOpKind::_false:
    return CmpInst::FCMP_FALSE;
  case FCmpOpKind::oeq:
    return CmpInst::FCMP_OEQ;
  case FCmpOpKind::ogt:
    return CmpInst::FCMP_OGT;
  case FCmpOpKind::oge:
    return CmpInst::FCMP_OGE;
  case FCmpOpKind::olt:
    return CmpInst::FCMP_OLT;
  case FCmpOpKind::ole:
    return CmpInst::FCMP_OLE;
  case FCmpOpKind::one:
    return CmpInst::FCMP_ONE;
  case FCmpOpKind::ord:
    return CmpInst::FCMP_ORD;
  case FCmpOpKind::ueq:
    return CmpInst::FCMP_UEQ;
  case FCmpOpKind::ugt:
    return CmpInst::FCMP_UGT;
  case FCmpOpKind::uge:
    return CmpInst::FCMP_UGE;
  case FCmpOpKind::ult:
    return CmpInst::FCMP_ULT;
  case FCmpOpKind::ule:
    return CmpInst::FCMP_ULE;
  case FCmpOpKind::une:
    return CmpInst::FCMP_UNE;
  case FCmpOpKind::uno:
    return CmpInst::FCMP_UNO;
  case FCmpOpKind::_true:
    return CmpInst::FCMP_TRUE;
  }
  llvm_unreachable("unknown FCmpOpKind");
}

// `isSignaling` is for the constrained form, which is used if `fenv` is set.
static llvm::Value *createFCmp(llvm::IRBuilderBase &b, CmpInst::Predicate pred,
                               llvm::Value *lhs, llvm::Value *rhs,
                               FenvAttr fenv, bool isSignaling) {
  if (!fenv)
    return b.CreateFCmp(pred, lhs, rhs);
  llvm::LLVMContext &ctx = b.getContext();
  return b.CreateIntrinsicWithoutFolding(
      isSignaling ? Intrinsic::experimental_constrained_fcmps
                  : Intrinsic::experimental_constrained_fcmp,
      {lhs->getType()},
      {lhs, rhs, getMetadataString(ctx, CmpInst::getPredicateName(pred)),
       getMetadataString(ctx, getExceptionName(fenv))});
}

LogicalResult FunctionLowering::lower(CmpOp op) {
  llvm::Value *lhs = get(op.getLhs()), *rhs = get(op.getRhs());
  Type type = op.getLhs().getType(op);
  CmpOpKind kind = op.getKind();

  // Booleans, including enums with a boolean underlying type, compare as
  // unsigned integers, as do pointers.
  if (llvm::isa<IntType, BoolType, PointerType, VPtrType>(type)) {
    bool isSigned = llvm::isa<IntType>(type) && isSignedInt(type);
    return set(op, b.CreateICmp(getICmpPredicate(kind, isSigned), lhs, rhs));
  }

  if (llvm::isa<FPTypeInterface>(type)) {
    // C's relational operators signal for a quiet NaN.
    bool isSignaling = kind == CmpOpKind::lt || kind == CmpOpKind::le ||
                       kind == CmpOpKind::gt || kind == CmpOpKind::ge;
    return set(op, createFCmp(b, getFCmpPredicate(kind), lhs, rhs,
                              op.getFenvAttr(), isSignaling));
  }

  if (llvm::isa<ComplexType>(type) &&
      (kind == CmpOpKind::eq || kind == CmpOpKind::ne)) {
    llvm::Value *lhsReal = b.CreateExtractValue(lhs, 0);
    llvm::Value *lhsImag = b.CreateExtractValue(lhs, 1);
    llvm::Value *rhsReal = b.CreateExtractValue(rhs, 0);
    llvm::Value *rhsImag = b.CreateExtractValue(rhs, 1);
    CmpInst::Predicate pred = lhsReal->getType()->isIntegerTy()
                                  ? getICmpPredicate(kind, /*isSigned=*/false)
                                  : getFCmpPredicate(kind);
    llvm::Value *real = b.CreateCmp(pred, lhsReal, rhsReal);
    llvm::Value *imag = b.CreateCmp(pred, lhsImag, rhsImag);
    return set(op, kind == CmpOpKind::eq ? b.CreateAnd(real, imag)
                                         : b.CreateOr(real, imag));
  }

  return op.emitError() << "unsupported type for CmpOp: " << type;
}

LogicalResult FunctionLowering::lower(FCmpOp op) {
  return set(op,
             createFCmp(b, getFCmpPredicate(op.getKind()), get(op.getLhs()),
                        get(op.getRhs()), op.getFenvAttr(), op.getSignaling()));
}

LogicalResult FunctionLowering::lower(VecCmpOp op) {
  Type elementTy = op.getLhs().getType(op).getElementType();
  if (!llvm::isa<IntType, BoolType>(elementTy))
    return op.emitError() << "unsupported type for VecCmpOp: " << elementTy;
  llvm::Type *type = m.convertType(op.getType());
  if (!type || !type->isIntOrIntVectorTy())
    return m.typeError(op.getLoc(), op.getType());
  bool isSigned = llvm::isa<IntType>(elementTy) && isSignedInt(elementTy);
  llvm::Value *cmp = b.CreateICmp(getICmpPredicate(op.getKind(), isSigned),
                                  get(op.getLhs()), get(op.getRhs()));
  // Each true element of the result is all ones.
  return set(op, b.CreateSExt(cmp, type));
}

LogicalResult FunctionLowering::lower(VecFCmpOp op) {
  Type elementTy = op.getLhs().getType(op).getElementType();
  if (!llvm::isa<FPTypeInterface>(elementTy))
    return op.emitError() << "unsupported type for VecFCmpOp: " << elementTy;
  llvm::Type *type = m.convertType(op.getType());
  if (!type || !type->isIntOrIntVectorTy())
    return m.typeError(op.getLoc(), op.getType());
  llvm::Value *cmp =
      createFCmp(b, getFCmpPredicate(op.getKind()), get(op.getLhs()),
                 get(op.getRhs()), op.getFenvAttr(), op.getSignaling());
  return set(op, b.CreateSExt(cmp, type));
}

//===----------------------------------------------------------------------===//
// Integer arithmetic
//===----------------------------------------------------------------------===//

#define LOWER_NO_WRAP(Op, Opcode)                                              \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    OverflowFlags flags = op.getOverflowFlags();                               \
    return set(op,                                                             \
               b.CreateNoWrapBinOp(                                            \
                   Instruction::Opcode, get(op.getLhs()), get(op.getRhs()),    \
                   bitEnumContainsAny(flags, OverflowFlags::NoUnsignedWrap),   \
                   bitEnumContainsAny(flags, OverflowFlags::NoSignedWrap)));   \
  }
LOWER_NO_WRAP(AddOp, Add)
LOWER_NO_WRAP(SubOp, Sub)
LOWER_NO_WRAP(MulOp, Mul)
#undef LOWER_NO_WRAP

LogicalResult FunctionLowering::lower(DivOp op) {
  llvm::Value *lhs = get(op.getLhs()), *rhs = get(op.getRhs());
  return set(op, isSignedInt(op.getType()) ? b.CreateSDiv(lhs, rhs)
                                           : b.CreateUDiv(lhs, rhs));
}

LogicalResult FunctionLowering::lower(RemOp op) {
  llvm::Value *lhs = get(op.getLhs()), *rhs = get(op.getRhs());
  return set(op, isSignedInt(op.getType()) ? b.CreateSRem(lhs, rhs)
                                           : b.CreateURem(lhs, rhs));
}

LogicalResult FunctionLowering::lower(IncOp op) {
  llvm::Value *v = get(op.getInput());
  return set(op, b.CreateAdd(v, llvm::ConstantInt::get(v->getType(), 1), "",
                             /*HasNUW=*/false, op.getNoSignedWrap()));
}

LogicalResult FunctionLowering::lower(DecOp op) {
  llvm::Value *v = get(op.getInput());
  return set(op, b.CreateSub(v, llvm::ConstantInt::get(v->getType(), 1), "",
                             /*HasNUW=*/false, op.getNoSignedWrap()));
}

LogicalResult FunctionLowering::lower(MinusOp op) {
  return set(op, b.CreateNeg(get(op.getInput()), "", op.getNoSignedWrap()));
}

LogicalResult FunctionLowering::lower(NotOp op) {
  if (isBranchCondition(op))
    return success();
  return set(op, b.CreateNot(get(op.getInput())));
}

LogicalResult FunctionLowering::lower(AndOp op) {
  return set(op, b.CreateAnd(get(op.getLhs()), get(op.getRhs())));
}

LogicalResult FunctionLowering::lower(OrOp op) {
  return set(op, b.CreateOr(get(op.getLhs()), get(op.getRhs())));
}

LogicalResult FunctionLowering::lower(XorOp op) {
  return set(op, b.CreateXor(get(op.getLhs()), get(op.getRhs())));
}

LogicalResult FunctionLowering::lower(ShiftOp op) {
  assert(op.getValue().getType(op) == op.getType() &&
         "inconsistent operands' types NYI");
  llvm::Value *value = get(op.getValue()), *amount = get(op.getAmount());
  // Undefined behavior might occur in the cast as per [C99 6.5.7.3]. Vector
  // amounts already have the type of the value.
  if (llvm::isa<IntType>(op.getAmount().getType(op)))
    amount = b.CreateZExtOrTrunc(amount, value->getType());
  if (op.getIsShiftleft())
    return set(op, b.CreateShl(value, amount));
  return set(op, isSignedInt(op.getType()) ? b.CreateAShr(value, amount)
                                           : b.CreateLShr(value, amount));
}

#define LOWER_BY_SIGN(Op, SignedID, UnsignedID)                                \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    llvm::Value *lhs = get(op.getLhs()), *rhs = get(op.getRhs());              \
    return set(op, b.CreateIntrinsicWithoutFolding(                            \
                       isSignedInt(op.getType()) ? Intrinsic::SignedID         \
                                                 : Intrinsic::UnsignedID,      \
                       {lhs->getType()}, {lhs, rhs}));                         \
  }
LOWER_BY_SIGN(AddSatOp, sadd_sat, uadd_sat)
LOWER_BY_SIGN(SubSatOp, ssub_sat, usub_sat)
LOWER_BY_SIGN(MaxOp, smax, umax)
LOWER_BY_SIGN(MinOp, smin, umin)
#undef LOWER_BY_SIGN

// Returns the result, of type `resultTy`, and whether it overflows.
static std::pair<llvm::Value *, llvm::Value *>
createCheckedBinOp(llvm::IRBuilderBase &b, llvm::Value *lhs, llvm::Value *rhs,
                   IntType operandTy, Type resultTy, Intrinsic::ID signedID,
                   Intrinsic::ID unsignedID) {
  // The result type may be a `cir.bool`, which behaves as a 1-bit unsigned
  // integer for the purposes of the checked arithmetic.
  auto resultIntTy = llvm::dyn_cast<IntType>(resultTy);
  unsigned resultWidth = resultIntTy ? resultIntTy.getWidth() : 1;
  bool resultSigned = resultIntTy && resultIntTy.isSigned();

  // The operation is done in a type that has all values of both types.
  bool sign = operandTy.isSigned() || resultSigned;
  unsigned width =
      std::max(operandTy.getWidth() + (sign && operandTy.isUnsigned()),
               resultWidth + (sign && !resultSigned));
  llvm::Type *type = b.getIntNTy(width);
  lhs = b.CreateIntCast(lhs, type, operandTy.isSigned());
  rhs = b.CreateIntCast(rhs, type, operandTy.isSigned());

  llvm::Value *call = b.CreateIntrinsicWithoutFolding(
      sign ? signedID : unsignedID, {type}, {lhs, rhs});
  llvm::Value *result = b.CreateExtractValue(call, 0);
  llvm::Value *overflow = b.CreateExtractValue(call, 1);
  if (resultWidth < width) {
    llvm::Value *trunc = b.CreateTrunc(result, b.getIntNTy(resultWidth));
    llvm::Value *ext = b.CreateIntCast(trunc, type, resultSigned);
    overflow = b.CreateOr(overflow, b.CreateICmpNE(ext, result));
    result = trunc;
  }
  return {result, overflow};
}

#define LOWER_CHECKED(Op, SignedID, UnsignedID)                                \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    auto [result, overflow] = createCheckedBinOp(                              \
        b, get(op.getLhs()), get(op.getRhs()), op.getLhs().getType(op),        \
        op.getResult().getType(op), Intrinsic::SignedID,                       \
        Intrinsic::UnsignedID);                                                \
    values[op.getResult()] = result;                                           \
    values[op.getOverflow()] = overflow;                                       \
    return success();                                                          \
  }
LOWER_CHECKED(AddOverflowOp, sadd_with_overflow, uadd_with_overflow)
LOWER_CHECKED(SubOverflowOp, ssub_with_overflow, usub_with_overflow)
LOWER_CHECKED(MulOverflowOp, smul_with_overflow, umul_with_overflow)
#undef LOWER_CHECKED

//===----------------------------------------------------------------------===//
// Bits
//===----------------------------------------------------------------------===//

// Intrinsics that are overloaded on the type of all their operands.
#define LOWER_INTRINSIC(Op, ID)                                                \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    SmallVector<llvm::Value *> args = get(op->getOperands());                  \
    return set(op, b.CreateIntrinsicWithoutFolding(                            \
                       Intrinsic::ID, {args[0]->getType()}, args));            \
  }
LOWER_INTRINSIC(BitPopcountOp, ctpop)
LOWER_INTRINSIC(BitReverseOp, bitreverse)
LOWER_INTRINSIC(ByteSwapOp, bswap)
LOWER_INTRINSIC(FshlOp, fshl)
LOWER_INTRINSIC(FshrOp, fshr)
LOWER_INTRINSIC(CopysignOp, copysign)
LOWER_INTRINSIC(Exp10Op, exp10)
LOWER_INTRINSIC(FAbsOp, fabs)
#undef LOWER_INTRINSIC

// abs, ctlz and cttz, whose operand `isPoison` says whether the result for the
// smallest value, or for zero, is poison.
static llvm::Value *createPoisonIntrinsic(llvm::IRBuilderBase &b,
                                          Intrinsic::ID id, llvm::Value *v,
                                          bool isPoison) {
  return b.CreateIntrinsicWithoutFolding(id, {v->getType()},
                                         {v, b.getInt1(isPoison)});
}

LogicalResult FunctionLowering::lower(AbsOp op) {
  return set(op, createPoisonIntrinsic(b, Intrinsic::abs, get(op.getSrc()),
                                       op.getMinIsPoison()));
}

LogicalResult FunctionLowering::lower(BitClzOp op) {
  return set(op, createPoisonIntrinsic(b, Intrinsic::ctlz, get(op.getInput()),
                                       op.getPoisonZero()));
}

LogicalResult FunctionLowering::lower(BitCtzOp op) {
  return set(op, createPoisonIntrinsic(b, Intrinsic::cttz, get(op.getInput()),
                                       op.getPoisonZero()));
}

LogicalResult FunctionLowering::lower(BitClrsbOp op) {
  llvm::Value *v = get(op.getInput());
  llvm::Value *isNeg = b.CreateICmpSLT(v, Constant::getNullValue(v->getType()));
  llvm::Value *magnitude = b.CreateSelect(isNeg, b.CreateNot(v), v);
  llvm::Value *clz = createPoisonIntrinsic(b, Intrinsic::ctlz, magnitude,
                                           /*isPoison=*/false);
  return set(op, b.CreateNUWSub(clz, llvm::ConstantInt::get(v->getType(), 1)));
}

LogicalResult FunctionLowering::lower(BitFfsOp op) {
  llvm::Value *v = get(op.getInput());
  Constant *zero = Constant::getNullValue(v->getType());
  llvm::Value *ctz =
      createPoisonIntrinsic(b, Intrinsic::cttz, v, /*isPoison=*/true);
  llvm::Value *inc = b.CreateAdd(ctz, llvm::ConstantInt::get(v->getType(), 1));
  return set(op, b.CreateSelect(b.CreateICmpEQ(v, zero), zero, inc));
}

LogicalResult FunctionLowering::lower(BitParityOp op) {
  llvm::Value *v = get(op.getInput());
  llvm::Value *popcount =
      b.CreateIntrinsicWithoutFolding(Intrinsic::ctpop, {v->getType()}, {v});
  return set(op,
             b.CreateAnd(popcount, llvm::ConstantInt::get(v->getType(), 1)));
}

LogicalResult FunctionLowering::lower(RotateOp op) {
  llvm::Value *v = get(op.getInput());
  return set(op, b.CreateIntrinsicWithoutFolding(
                     op.isRotateLeft() ? Intrinsic::fshl : Intrinsic::fshr,
                     {v->getType()}, {v, v, get(op.getAmount())}));
}

LogicalResult FunctionLowering::lower(SignBitOp op) {
  llvm::Value *v = get(op.getInput());
  llvm::Type *intTy = b.getIntNTy(v->getType()->getPrimitiveSizeInBits());
  return set(op, b.CreateICmpSLT(b.CreateBitCast(v, intTy),
                                 Constant::getNullValue(intTy)));
}

LogicalResult FunctionLowering::lower(FreezeOp op) {
  return set(op, b.CreateFreeze(get(op.getInput())));
}

LogicalResult FunctionLowering::lower(SelectOp op) {
  llvm::Value *cond = get(op.getCondition());
  llvm::Value *trueValue = get(op.getTrueValue());
  llvm::Value *falseValue = get(op.getFalseValue());
  if (llvm::isa<BoolType>(op.getType())) {
    // select %0, %1, false => and %0, %1
    auto *c = llvm::dyn_cast<llvm::ConstantInt>(falseValue);
    if (c && c->isZero())
      return set(op, b.CreateAnd(cond, trueValue));
    // select %0, true, %1 => or %0, %1
    c = llvm::dyn_cast<llvm::ConstantInt>(trueValue);
    if (c && c->isOne())
      return set(op, b.CreateOr(cond, falseValue));
  }
  return set(op, b.CreateSelect(cond, trueValue, falseValue));
}

//===----------------------------------------------------------------------===//
// Floating-point arithmetic
//===----------------------------------------------------------------------===//

static llvm::FastMathFlags getFMF(std::optional<FastMathFlags> flags) {
  return flags ? convertFastMathFlags(*flags) : llvm::FastMathFlags();
}

static llvm::FastMathFlags getNSZ() {
  llvm::FastMathFlags fmf;
  fmf.setNoSignedZeros();
  return fmf;
}

#define LOWER_FP_BINOP(Op, Opcode, ID, FMF)                                    \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    return set(op, createFPBinOp(Instruction::Opcode,                          \
                                 Intrinsic::experimental_constrained_##ID,     \
                                 get(op.getLhs()), get(op.getRhs()),           \
                                 op.getFenvAttr(), FMF));                      \
  }
LOWER_FP_BINOP(FAddOp, FAdd, fadd, getFMF(op.getFastmathFlags()))
LOWER_FP_BINOP(FSubOp, FSub, fsub, getFMF(op.getFastmathFlags()))
LOWER_FP_BINOP(FMulOp, FMul, fmul, getFMF(op.getFastmathFlags()))
LOWER_FP_BINOP(FDivOp, FDiv, fdiv, getFMF(op.getFastmathFlags()))
LOWER_FP_BINOP(FRemOp, FRem, frem, getFMF(op.getFastmathFlags()))
LOWER_FP_BINOP(FModOp, FRem, frem, llvm::FastMathFlags())
#undef LOWER_FP_BINOP

LogicalResult FunctionLowering::lower(FNegOp op) {
  return set(
      op, b.CreateFNegFMF(get(op.getInput()), getFMF(op.getFastmathFlags())));
}

// Intrinsics that have a constrained form of the same name. `HasRounding` says
// whether that takes the rounding mode.
#define LOWER_FP_INTRINSIC(Op, ID, HasRounding, FMF)                           \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    SmallVector<llvm::Value *> args = get(op->getOperands());                  \
    return set(op, createFPIntrinsic(Intrinsic::ID,                            \
                                     Intrinsic::experimental_constrained_##ID, \
                                     {args[0]->getType()}, args,               \
                                     op.getFenvAttr(), HasRounding, FMF));     \
  }
LOWER_FP_INTRINSIC(ACosOp, acos, true, {})
LOWER_FP_INTRINSIC(ASinOp, asin, true, {})
LOWER_FP_INTRINSIC(ATan2Op, atan2, true, {})
LOWER_FP_INTRINSIC(ATanOp, atan, true, {})
LOWER_FP_INTRINSIC(CeilOp, ceil, false, {})
LOWER_FP_INTRINSIC(CosOp, cos, true, {})
LOWER_FP_INTRINSIC(CoshOp, cosh, true, {})
LOWER_FP_INTRINSIC(Exp2Op, exp2, true, {})
LOWER_FP_INTRINSIC(ExpOp, exp, true, {})
LOWER_FP_INTRINSIC(FMAOp, fma, true, getFMF(op.getFastmathFlags()))
LOWER_FP_INTRINSIC(FMaxNumOp, maxnum, false, getNSZ())
LOWER_FP_INTRINSIC(FMaximumOp, maximum, false, {})
LOWER_FP_INTRINSIC(FMinNumOp, minnum, false, getNSZ())
LOWER_FP_INTRINSIC(FMinimumOp, minimum, false, {})
LOWER_FP_INTRINSIC(FMulAddOp, fmuladd, true, getFMF(op.getFastmathFlags()))
LOWER_FP_INTRINSIC(FloorOp, floor, false, {})
LOWER_FP_INTRINSIC(Log10Op, log10, true, {})
LOWER_FP_INTRINSIC(Log2Op, log2, true, {})
LOWER_FP_INTRINSIC(LogOp, log, true, {})
LOWER_FP_INTRINSIC(NearbyintOp, nearbyint, true, {})
LOWER_FP_INTRINSIC(PowOp, pow, true, {})
LOWER_FP_INTRINSIC(RintOp, rint, true, {})
LOWER_FP_INTRINSIC(RoundEvenOp, roundeven, false, {})
LOWER_FP_INTRINSIC(RoundOp, round, false, {})
LOWER_FP_INTRINSIC(SinOp, sin, true, {})
LOWER_FP_INTRINSIC(SinhOp, sinh, true, {})
LOWER_FP_INTRINSIC(SqrtOp, sqrt, true, {})
LOWER_FP_INTRINSIC(TanOp, tan, true, {})
LOWER_FP_INTRINSIC(TanhOp, tanh, true, {})
LOWER_FP_INTRINSIC(TruncOp, trunc, false, {})
#undef LOWER_FP_INTRINSIC

// The same for the ones that return an integer.
#define LOWER_FP_TO_INT(Op, ID, HasRounding)                                   \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    llvm::Value *v = get(op.getSrc());                                         \
    return set(op,                                                             \
               createFPIntrinsic(Intrinsic::ID,                                \
                                 Intrinsic::experimental_constrained_##ID,     \
                                 {m.convertType(op.getType()), v->getType()},  \
                                 {v}, op.getFenvAttr(), HasRounding, {}));     \
  }
LOWER_FP_TO_INT(LlrintOp, llrint, true)
LOWER_FP_TO_INT(LlroundOp, llround, false)
LOWER_FP_TO_INT(LrintOp, lrint, true)
LOWER_FP_TO_INT(LroundOp, lround, false)
#undef LOWER_FP_TO_INT

LogicalResult FunctionLowering::lower(LdexpOp op) {
  llvm::Value *v = get(op.getSrc()), *exp = get(op.getExp());
  return set(op, createFPIntrinsic(Intrinsic::ldexp,
                                   Intrinsic::experimental_constrained_ldexp,
                                   {v->getType(), exp->getType()}, {v, exp},
                                   op.getFenvAttr(),
                                   /*hasRounding=*/true, {}));
}

LogicalResult FunctionLowering::lower(IsFPClassOp op) {
  llvm::Value *v = get(op.getSrc());
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::is_fpclass, {v->getType()},
                     {v, b.getInt32(static_cast<uint32_t>(op.getFlags()))}));
}

LogicalResult FunctionLowering::lower(FrexpOp op) {
  llvm::Value *v = get(op.getSrc());
  llvm::Value *call = b.CreateIntrinsicWithoutFolding(
      Intrinsic::frexp, {v->getType(), m.convertType(op.getExp().getType(op))},
      {v});
  values[op.getResult()] = b.CreateExtractValue(call, 0);
  values[op.getExp()] = b.CreateExtractValue(call, 1);
  return success();
}

LogicalResult FunctionLowering::lower(ModfOp op) {
  llvm::Value *v = get(op.getSrc());
  llvm::Value *call =
      b.CreateIntrinsicWithoutFolding(Intrinsic::modf, {v->getType()}, {v});
  values[op.getFractional()] = b.CreateExtractValue(call, 0);
  values[op.getIntegral()] = b.CreateExtractValue(call, 1);
  return success();
}
