//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helper for Fixed point code generation.
//
//===----------------------------------------------------------------------===//

#include "CIRGenBuilder.h"

#include "clang/CIR/IR/Operation.h"
#include <cmath>

namespace clang::CIRGen {
// A CIR-specific generating version of the llvm::FixedPointBuilder.
struct CIRGenFixedPointBuilder {
  CIRGenFixedPointBuilder(CIRGenBuilderTy &builder, cir::Location loc)
      : builder(builder), loc(loc) {}

  cir::Value createFixedToFloating(cir::Value src,
                                   const llvm::FixedPointSemantics &srcSema,
                                   cir::Type dstTy) {
    cir::Type opTy = getAccommodatingFloatType(dstTy, srcSema);
    // Convert the raw fixed-point value directly to floating point. If the
    // value is too large to fit, it will be rounded, not truncated.
    cir::Value result =
        builder.createCast(loc, cir::CastKind::int_to_float, src, opTy);
    // Rescale the integral-in-floating point by the scaling factor.  This is
    // lossless, except for overflow to infinity which is unlikely.
    const llvm::fltSemantics &opSemantics =
        cir::cast<cir::FPTypeInterface>(opTy).getFloatSemantics();
    llvm::APFloat scaleVal(
        std::pow(2.0, -static_cast<int>(srcSema.getScale())));
    bool losesInfo;
    scaleVal.convert(opSemantics, llvm::APFloat::rmNearestTiesToEven,
                     &losesInfo);
    (void)losesInfo;

    cir::ConstantOp fpConst = builder.getConstFP(loc, opTy, scaleVal);
    result = builder.createFMul(loc, result, fpConst);

    if (opTy != dstTy)
      result = builder.createFloatingCast(result, dstTy);
    return result;
  }

  cir::Value createFloatingToFixed(cir::Value src,
                                   const llvm::FixedPointSemantics &dstSema) {
    cir::Value result = src;
    cir::Type opTy = getAccommodatingFloatType(src.getType(builder), dstSema);

    if (opTy != src.getType(builder))
      result = builder.createFloatingCast(result, opTy);

    // Rescale the floating point value so that its significant bits (for the
    // purposes of the conversion) are in the integral range.
    const llvm::fltSemantics &opSemantics =
        cir::cast<cir::FPTypeInterface>(opTy).getFloatSemantics();
    llvm::APFloat scaleVal(std::pow(2.0, dstSema.getScale()));
    bool losesInfo;
    scaleVal.convert(opSemantics, llvm::APFloat::rmNearestTiesToEven,
                     &losesInfo);
    (void)losesInfo;

    cir::ConstantOp fpConst = builder.getConstFP(loc, opTy, scaleVal);
    result = builder.createFMul(loc, result, fpConst);

    cir::IntType opIntTy = getOpIntType(dstSema);
    if (dstSema.isSaturated()) {
      result = builder.createFPToIntSat(loc, result, opIntTy);
      if (dstSema.hasUnsignedPadding())
        result = clampNegativeToZero(result);
    } else {
      result =
          builder.createCast(loc, cir::CastKind::float_to_int, result, opIntTy);
    }

    return builder.createIntCast(result, getIntType(dstSema));
  }

  cir::Value createFixedToInteger(cir::Value src,
                                  const llvm::FixedPointSemantics &srcSema,
                                  unsigned dstWidth, bool dstIsSigned) {
    return convert(
        src, srcSema,
        llvm::FixedPointSemantics::GetIntegerSemantics(dstWidth, dstIsSigned),
        /*dstIsInteger=*/true);
  }

  cir::Value createIntegerToFixed(cir::Value src, unsigned srcIsSigned,
                                  const llvm::FixedPointSemantics &dstSema) {
    unsigned srcWidth;
    if (cir::isa<cir::BoolType>(src.getType(builder))) {
      assert(!srcIsSigned);
      srcWidth = 1;
      src = builder.createBoolToInt(
          src, cir::IntType::get(builder.getContext(), 1, /*isSigned=*/false));
    } else {
      srcWidth = cir::cast<cir::IntType>(src.getType(builder)).getWidth();
    }
    return convert(
        src,
        llvm::FixedPointSemantics::GetIntegerSemantics(srcWidth, srcIsSigned),
        dstSema, /*dstIsInteger=*/false);
  }

  cir::Value createFixedToFixed(cir::Value src,
                                const llvm::FixedPointSemantics &srcSema,
                                const llvm::FixedPointSemantics &dstSema) {
    return convert(src, srcSema, dstSema, /*dstIsInteger=*/false);
  }

  cir::Value createAdd(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs,
                       const llvm::FixedPointSemantics &rhsSema) {
    auto commonSema = getCommonBinopSemantic(lhsSema, rhsSema);

    cir::Value wideLhs = createFixedToFixed(lhs, lhsSema, commonSema);
    cir::Value wideRhs = createFixedToFixed(rhs, rhsSema, commonSema);

    cir::Value result =
        commonSema.isSaturated()
            ? createSaturatingAddSub(wideLhs, wideRhs, commonSema,
                                     /*isSub=*/false)
            : builder.createAdd(loc, wideLhs, wideRhs);

    return createFixedToFixed(result, commonSema,
                              lhsSema.getCommonSemantics(rhsSema));
  }

  cir::Value createSub(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs,
                       const llvm::FixedPointSemantics &rhsSema) {
    auto commonSema = getCommonBinopSemantic(lhsSema, rhsSema);

    cir::Value wideLhs = createFixedToFixed(lhs, lhsSema, commonSema);
    cir::Value wideRhs = createFixedToFixed(rhs, rhsSema, commonSema);

    cir::Value result =
        commonSema.isSaturated()
            ? createSaturatingAddSub(wideLhs, wideRhs, commonSema,
                                     /*isSub=*/true)
            : builder.createSub(loc, wideLhs, wideRhs);

    return createFixedToFixed(result, commonSema,
                              lhsSema.getCommonSemantics(rhsSema));
  }

  // Negates \p value as 0 - value, so that saturating types saturate.
  cir::Value createNeg(cir::Value value,
                       const llvm::FixedPointSemantics &sema) {
    return createSub(builder.getNullValue(value.getType(builder), loc), sema,
                     value, sema);
  }

  cir::Value createMul(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs,
                       const llvm::FixedPointSemantics &rhsSema) {
    auto commonSema = getCommonBinopSemantic(lhsSema, rhsSema);
    bool useSigned = commonSema.isSigned() || commonSema.hasUnsignedPadding();

    cir::Value wideLhs = createFixedToFixed(lhs, lhsSema, commonSema);
    cir::Value wideRhs = createFixedToFixed(rhs, rhsSema, commonSema);

    llvm::SmallString<13> intrinId;
    cir::ConstantOp scale;

    if (useSigned) {
      intrinId = "smul.fix";
      scale = builder.getSInt32(commonSema.getScale(), loc);
    } else {
      intrinId = "umul.fix";
      scale = builder.getUInt32(commonSema.getScale(), loc);
    }

    if (commonSema.isSaturated())
      intrinId += ".sat";

    cir::Value result =
        builder.emitIntrinsicCallOp(loc, intrinId, wideLhs.getType(builder),
                                    cir::ValueRange{wideLhs, wideRhs, scale});

    return createFixedToFixed(result, commonSema,
                              lhsSema.getCommonSemantics(rhsSema));
  }

  cir::Value createDiv(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs,
                       const llvm::FixedPointSemantics &rhsSema) {
    auto commonSema = getCommonBinopSemantic(lhsSema, rhsSema);
    bool useSigned = commonSema.isSigned() || commonSema.hasUnsignedPadding();

    cir::Value wideLhs = createFixedToFixed(lhs, lhsSema, commonSema);
    cir::Value wideRhs = createFixedToFixed(rhs, rhsSema, commonSema);

    llvm::SmallString<13> intrinId;
    cir::ConstantOp scale;

    if (useSigned) {
      intrinId = "sdiv.fix";
      scale = builder.getSInt32(commonSema.getScale(), loc);
    } else {
      intrinId = "udiv.fix";
      scale = builder.getUInt32(commonSema.getScale(), loc);
    }

    if (commonSema.isSaturated())
      intrinId += ".sat";

    cir::Value result =
        builder.emitIntrinsicCallOp(loc, intrinId, wideLhs.getType(builder),
                                    cir::ValueRange{wideLhs, wideRhs, scale});

    return createFixedToFixed(result, commonSema,
                              lhsSema.getCommonSemantics(rhsSema));
  }

  cir::Value createCmp(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs, const llvm::FixedPointSemantics &rhsSema,
                       cir::CmpOpKind kind) {
    auto commonSema = getCommonBinopSemantic(lhsSema, rhsSema);

    cir::Value wideLhs = createFixedToFixed(lhs, lhsSema, commonSema);
    cir::Value wideRhs = createFixedToFixed(rhs, rhsSema, commonSema);

    return builder.createCompare(loc, kind, wideLhs, wideRhs);
  }

  cir::Value createShl(cir::Value lhs, const llvm::FixedPointSemantics &lhsSema,
                       cir::Value rhs) {
    cir::Value result;
    if (lhsSema.isSaturated()) {
      // We have to cast the RHS to the matching int type, but we have to do so
      // through unsigned so we can ensure we get zext.
      auto rhsIntTy = cir::cast<cir::IntType>(rhs.getType(builder));
      auto rhsUnsignedTy = cir::IntType::get(
          builder.getContext(), rhsIntTy.getWidth(), /*isSigned=*/false);

      cir::Value rhsUnsigned =
          builder.createCast(cir::CastKind::integral, rhs, rhsUnsignedTy);
      cir::Value rhsResized = builder.createCast(
          cir::CastKind::integral, rhsUnsigned, lhs.getType(builder));

      bool useSigned = lhsSema.isSigned() || lhsSema.hasUnsignedPadding();
      result = builder.emitIntrinsicCallOp(
          loc, useSigned ? "sshl.sat" : "ushl.sat", lhs.getType(builder),
          cir::ValueRange{lhs, rhsResized});
    } else {
      result = builder.createShiftLeft(loc, lhs, rhs);
    }

    return result;
  }

  cir::Value createShr(cir::Value lhs, cir::Value rhs) {
    return builder.createShiftRight(loc, lhs, rhs);
  }

private:
  cir::Value convert(cir::Value src, const llvm::FixedPointSemantics &srcSema,
                     const llvm::FixedPointSemantics &dstSema,
                     bool dstIsInteger) {
    unsigned srcWidth = srcSema.getWidth();
    unsigned dstWidth = dstSema.getWidth();
    unsigned srcScale = srcSema.getScale();
    unsigned dstScale = dstSema.getScale();
    bool srcIsSigned = srcSema.isSigned();
    bool dstIsSigned = dstSema.isSigned();

    cir::Value result = src;
    unsigned resultWidth = srcWidth;

    // Downscale.
    if (dstScale < srcScale) {
      // When converting to integers, we round towards zero. For negative
      // numbers, right shifting rounds towards negative infinity. In this case,
      // we can just round up before shifting.
      if (dstIsInteger && srcIsSigned) {
        cir::Value zero = builder.getNullValue(result.getType(builder), loc);
        cir::Value isNegative =
            builder.createCompare(loc, cir::CmpOpKind::lt, result, zero);
        cir::Value lowBits = builder.getConstAPInt(
            loc, result.getType(builder),
            llvm::APInt::getLowBitsSet(srcWidth, srcScale));
        cir::Value rounded = builder.createAdd(loc, result, lowBits);
        result = builder.createSelect(loc, isNegative, rounded, result);
      }
      unsigned shift = srcScale - dstScale;
      assert(shift <= resultWidth && "Shift cannot exceed result width");
      if (shift < resultWidth)
        result = builder.createShiftRight(loc, result, shift);
      else
        result = builder.getNullValue(result.getType(builder), loc);
    }

    cir::IntType dstIntTy = getIntType(dstSema);

    if (!dstSema.isSaturated()) {
      // Resize.
      result = builder.createIntCast(result, dstIntTy);
      // Upscale.
      if (dstScale > srcScale)
        result = builder.createShiftLeft(loc, result, dstScale - srcScale);
    } else {
      // Adjust the number of fractional bits.
      if (dstScale > srcScale) {
        // Compare to DstWidth to prevent resizing twice.
        resultWidth = std::max(srcWidth + dstScale - srcScale, dstWidth);
        cir::IntType upscaledTy =
            cir::IntType::get(builder.getContext(), resultWidth, srcIsSigned);
        result = builder.createIntCast(result, upscaledTy);
        result = builder.createShiftLeft(loc, result, dstScale - srcScale);
      }

      // Handle saturation.
      bool fewerIntBits = dstSema.getIntegralBits() < srcSema.getIntegralBits();
      if (fewerIntBits) {
        cir::Value max = builder.getConstAPInt(
            loc, result.getType(builder),
            llvm::APFixedPoint::getMax(dstSema).getValue().extOrTrunc(
                resultWidth));

        cir::Value tooHigh =
            builder.createCompare(loc, cir::CmpOpKind::gt, result, max);
        result = builder.createSelect(loc, tooHigh, max, result);
      }

      // Cannot overflow min to dest type if src is unsigned since all fixed
      // point types can cover the unsigned min of 0.
      if (srcIsSigned && (fewerIntBits || !dstIsSigned)) {
        cir::Value min = builder.getConstAPInt(
            loc, result.getType(builder),
            llvm::APFixedPoint::getMin(dstSema).getValue().extOrTrunc(
                resultWidth));
        cir::Value tooLow =
            builder.createCompare(loc, cir::CmpOpKind::lt, result, min);
        result = builder.createSelect(loc, tooLow, min, result);
      }

      // Unlike LLVM integers, CIR integers carry signedness, so the cast is
      // needed even when only the signedness differs.
      result = builder.createIntCast(result, dstIntTy);
    }
    return result;
  }

  cir::Type getAccommodatingFloatType(cir::Type ty,
                                      const llvm::FixedPointSemantics &sema) {
    const llvm::fltSemantics *floatSema =
        &cir::cast<cir::FPTypeInterface>(ty).getFloatSemantics();
    while (!sema.fitsInFloatSemantics(*floatSema))
      floatSema = llvm::APFixedPoint::promoteFloatSemantics(floatSema);
    cir::FPTypeInterface accommodating =
        cir::getFloatingPointType(*floatSema, builder.getContext());
    assert(accommodating && "no float type for semantics?");
    return accommodating;
  }
  // Get the common semantic for two semantics, with the added imposition that
  // saturated padded types retain the padding bit.
  llvm::FixedPointSemantics
  getCommonBinopSemantic(const llvm::FixedPointSemantics &lhsSema,
                         const llvm::FixedPointSemantics &rhsSema) {
    auto c = lhsSema.getCommonSemantics(rhsSema);
    bool bothPadded =
        lhsSema.hasUnsignedPadding() && rhsSema.hasUnsignedPadding();
    return llvm::FixedPointSemantics(
        c.getWidth() + static_cast<unsigned>(bothPadded && c.isSaturated()),
        c.getScale(), c.isSigned(), c.isSaturated(), bothPadded);
  }

  // The CIR integer type that holds values of \p sema.
  cir::IntType getIntType(const llvm::FixedPointSemantics &sema) {
    return cir::IntType::get(builder.getContext(), sema.getWidth(),
                             sema.isSigned());
  }

  // Padded unsigned semantics compute as signed, as llvm::FixedPointBuilder
  // does: the padding bit keeps values at or below the signed maximum. CIR
  // integers carry signedness, so operands are cast to this type and back.
  cir::IntType getOpIntType(const llvm::FixedPointSemantics &sema) {
    return cir::IntType::get(builder.getContext(), sema.getWidth(),
                             sema.isSigned() || sema.hasUnsignedPadding());
  }

  // A padded unsigned result computed as signed may have gone negative.
  cir::Value clampNegativeToZero(cir::Value value) {
    cir::Value zero = builder.getNullValue(value.getType(builder), loc);
    cir::Value isNeg =
        builder.createCompare(loc, cir::CmpOpKind::lt, value, zero);
    return builder.createSelect(loc, isNeg, zero, value);
  }

  cir::Value createSaturatingAddSub(cir::Value lhs, cir::Value rhs,
                                    const llvm::FixedPointSemantics &sema,
                                    bool isSub) {
    cir::IntType opTy = getOpIntType(sema);
    cir::Value opLhs = builder.createIntCast(lhs, opTy);
    cir::Value opRhs = builder.createIntCast(rhs, opTy);
    cir::Value result = isSub ? builder.createSubSat(loc, opLhs, opRhs)
                              : builder.createAddSat(loc, opLhs, opRhs);
    if (isSub && sema.hasUnsignedPadding())
      result = clampNegativeToZero(result);
    return builder.createIntCast(result, lhs.getType(builder));
  }

  CIRGenBuilderTy &builder;
  cir::Location loc;
};
} // namespace clang::CIRGen
