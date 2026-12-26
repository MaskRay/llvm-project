#include "CIRGenBuilder.h"
#include "CIRGenConstantEmitter.h"
#include "CIRGenFunction.h"

#include "clang/AST/StmtVisitor.h"

using namespace clang;
using namespace clang::CIRGen;

#ifndef NDEBUG
// Return the complex type that we are meant to emit.
static const ComplexType *getComplexType(QualType type) {
  type = type.getCanonicalType();
  if (const ComplexType *comp = dyn_cast<ComplexType>(type))
    return comp;
  return cast<ComplexType>(cast<AtomicType>(type)->getValueType());
}
#endif // NDEBUG

namespace {
class ComplexExprEmitter : public StmtVisitor<ComplexExprEmitter, cir::Value> {
  CIRGenFunction &cgf;
  CIRGenBuilderTy &builder;

public:
  explicit ComplexExprEmitter(CIRGenFunction &cgf)
      : cgf(cgf), builder(cgf.getBuilder()) {}

  //===--------------------------------------------------------------------===//
  //                               Utilities
  //===--------------------------------------------------------------------===//

  // Given an expression with complex type that represents a value l-value,
  // this method emits the address of the l-value, then loads and returns the
  // result.
  cir::Value emitLoadOfLValue(const Expr *e) {
    return emitLoadOfLValue(cgf.emitLValue(e), e->getExprLoc());
  }

  cir::Value emitLoadOfLValue(LValue lv, SourceLocation loc);

  // Returns the TBAA information of an access to the parts of the complex
  // lvalue \p lv.
  TBAAAccessInfo getComplexElementTBAAInfo(LValue lv) {
    QualType elemTy =
        lv.getType()->castAs<clang::ComplexType>()->getElementType();
    return cgf.cgm.getTBAAInfoForSubobject(lv, elemTy);
  }

  // Store the specified real/imag parts into the
  // specified value pointer.
  void emitStoreOfComplex(cir::Location loc, cir::Value val, LValue lv,
                          bool isInit);

  // Emit a cast from complex value Val to DestType.
  cir::Value emitComplexToComplexCast(cir::Value value, QualType srcType,
                                      QualType destType, SourceLocation loc);

  // Emit a cast from scalar value Val to DestType.
  cir::Value emitScalarToComplexCast(cir::Value value, QualType srcType,
                                     QualType destType, SourceLocation loc);

  //===--------------------------------------------------------------------===//
  //                            Visitor Methods
  //===--------------------------------------------------------------------===//

  cir::Value Visit(Expr *e) {
    return StmtVisitor<ComplexExprEmitter, cir::Value>::Visit(e);
  }

  cir::Value VisitStmt(Stmt *s) {
    s->dump(llvm::errs(), cgf.getContext());
    llvm_unreachable("Stmt can't have complex result type!");
  }

  cir::Value VisitExpr(Expr *e);
  cir::Value VisitConstantExpr(ConstantExpr *e) {
    if (cir::Attribute result = ConstantEmitter(cgf).tryEmitConstantExpr(e))
      return builder.getConstant(cgf.getLoc(e->getSourceRange()),
                                 cir::cast<cir::TypedAttr>(result));

    cgf.cgm.errorNYI(e->getExprLoc(),
                     "ComplexExprEmitter VisitConstantExpr non constantexpr");
    return {};
  }

  cir::Value VisitParenExpr(ParenExpr *pe) { return Visit(pe->getSubExpr()); }
  cir::Value VisitGenericSelectionExpr(GenericSelectionExpr *ge) {
    return Visit(ge->getResultExpr());
  }
  cir::Value VisitImaginaryLiteral(const ImaginaryLiteral *il);
  cir::Value
  VisitSubstNonTypeTemplateParmExpr(SubstNonTypeTemplateParmExpr *pe) {
    return Visit(pe->getReplacement());
  }
  cir::Value VisitCoawaitExpr(CoawaitExpr *s) {
    return cgf.emitCoawaitExpr(*s).getComplexValue();
  }
  cir::Value VisitCoyieldExpr(CoyieldExpr *s) {
    return cgf.emitCoyieldExpr(*s).getComplexValue();
  }
  cir::Value VisitUnaryCoawait(const UnaryOperator *e) {
    cgf.cgm.errorNYI(e->getExprLoc(), "ComplexExprEmitter VisitUnaryCoawait");
    return {};
  }

  cir::Value emitConstant(const CIRGenFunction::ConstantEmission &constant,
                          Expr *e) {
    assert(constant && "not a constant");
    if (constant.isReference())
      return emitLoadOfLValue(constant.getReferenceLValue(cgf, e),
                              e->getExprLoc());

    cir::TypedAttr valueAttr = constant.getValue();
    return builder.getConstant(cgf.getLoc(e->getSourceRange()), valueAttr);
  }

  // l-values.
  cir::Value VisitDeclRefExpr(DeclRefExpr *e) {
    if (CIRGenFunction::ConstantEmission constant = cgf.tryEmitAsConstant(e))
      return emitConstant(constant, e);
    return emitLoadOfLValue(e);
  }
  cir::Value VisitObjCIvarRefExpr(ObjCIvarRefExpr *e) {
    cgf.cgm.errorNYI(e->getExprLoc(),
                     "ComplexExprEmitter VisitObjCIvarRefExpr");
    return {};
  }
  cir::Value VisitObjCMessageExpr(ObjCMessageExpr *e) {
    cgf.cgm.errorNYI(e->getExprLoc(),
                     "ComplexExprEmitter VisitObjCMessageExpr");
    return {};
  }
  cir::Value VisitArraySubscriptExpr(Expr *e) { return emitLoadOfLValue(e); }
  cir::Value VisitMemberExpr(MemberExpr *me) {
    if (CIRGenFunction::ConstantEmission constant = cgf.tryEmitAsConstant(me)) {
      cgf.emitIgnoredExpr(me->getBase());
      return emitConstant(constant, me);
    }
    return emitLoadOfLValue(me);
  }
  cir::Value VisitOpaqueValueExpr(OpaqueValueExpr *e) {
    if (e->isGLValue())
      return emitLoadOfLValue(cgf.getOrCreateOpaqueLValueMapping(e),
                              e->getExprLoc());
    return cgf.getOrCreateOpaqueRValueMapping(e).getComplexValue();
  }

  cir::Value VisitPseudoObjectExpr(PseudoObjectExpr *e) {
    cgf.cgm.errorNYI(e->getExprLoc(),
                     "ComplexExprEmitter VisitPseudoObjectExpr");
    return {};
  }

  cir::Value emitCast(CastKind ck, Expr *op, QualType destTy);
  cir::Value VisitImplicitCastExpr(ImplicitCastExpr *e) {
    // Unlike for scalars, we don't have to worry about function->ptr demotion
    // here.
    if (e->changesVolatileQualification())
      return emitLoadOfLValue(e);
    return emitCast(e->getCastKind(), e->getSubExpr(), e->getType());
  }
  cir::Value VisitCastExpr(CastExpr *e) {
    if (const auto *ece = dyn_cast<ExplicitCastExpr>(e))
      cgf.cgm.emitExplicitCastExprType(ece);
    if (e->changesVolatileQualification())
      return emitLoadOfLValue(e);
    return emitCast(e->getCastKind(), e->getSubExpr(), e->getType());
  }
  cir::Value VisitCallExpr(const CallExpr *e);
  cir::Value VisitStmtExpr(const StmtExpr *e);

  // Operators.
  cir::Value VisitPrePostIncDec(const UnaryOperator *e) {
    LValue lv = cgf.emitLValue(e->getSubExpr());
    return cgf.emitComplexPrePostIncDec(e, lv);
  }
  cir::Value VisitUnaryPostDec(const UnaryOperator *e) {
    return VisitPrePostIncDec(e);
  }
  cir::Value VisitUnaryPostInc(const UnaryOperator *e) {
    return VisitPrePostIncDec(e);
  }
  cir::Value VisitUnaryPreDec(const UnaryOperator *e) {
    return VisitPrePostIncDec(e);
  }
  cir::Value VisitUnaryPreInc(const UnaryOperator *e) {
    return VisitPrePostIncDec(e);
  }
  cir::Value VisitUnaryDeref(const Expr *e) { return emitLoadOfLValue(e); }

  cir::Value VisitUnaryPlus(const UnaryOperator *e);
  cir::Value VisitUnaryPlus(const UnaryOperator *e, QualType promotionType);
  cir::Value VisitUnaryMinus(const UnaryOperator *e);
  cir::Value VisitUnaryMinus(const UnaryOperator *e, QualType promotionType);
  cir::Value VisitUnaryNot(const UnaryOperator *e);
  // LNot,Real,Imag never return complex.
  cir::Value VisitUnaryExtension(const UnaryOperator *e) {
    return Visit(e->getSubExpr());
  }
  cir::Value VisitCXXDefaultArgExpr(CXXDefaultArgExpr *dae) {
    CIRGenFunction::CXXDefaultArgExprScope scope(cgf, dae);
    return Visit(dae->getExpr());
  }
  cir::Value VisitCXXDefaultInitExpr(CXXDefaultInitExpr *die) {
    CIRGenFunction::CXXDefaultInitExprScope scope(cgf, die);
    return Visit(die->getExpr());
  }
  cir::Value VisitExprWithCleanups(ExprWithCleanups *e) {
    CIRGenFunction::FullExprCleanupScope scope(cgf, e->getSubExpr());
    cir::Value complexVal = Visit(e->getSubExpr());
    // Defend against dominance problems caused by jumps out of expression
    // evaluation through the shared cleanup block.
    scope.exit({&complexVal});
    return complexVal;
  }
  cir::Value VisitCXXScalarValueInitExpr(CXXScalarValueInitExpr *e) {
    cir::Location loc = cgf.getLoc(e->getExprLoc());
    cir::Type complexTy = cgf.convertType(e->getType());
    return builder.getNullValue(complexTy, loc);
  }
  cir::Value VisitImplicitValueInitExpr(ImplicitValueInitExpr *e) {
    cir::Location loc = cgf.getLoc(e->getExprLoc());
    cir::Type complexTy = cgf.convertType(e->getType());
    return builder.getNullValue(complexTy, loc);
  }

  struct BinOpInfo {
    cir::Location loc;
    cir::Value lhs{};
    cir::Value rhs{};
    QualType ty{}; // Computation Type.
    FPOptions fpFeatures{};
  };

  BinOpInfo emitBinOps(const BinaryOperator *e,
                       QualType promotionTy = QualType());

  cir::Value emitPromoted(const Expr *e, QualType promotionTy);
  cir::Value emitPromotedComplexOperand(const Expr *e, QualType promotionTy);
  LValue emitCompoundAssignLValue(
      const CompoundAssignOperator *e,
      cir::Value (ComplexExprEmitter::*func)(const BinOpInfo &), RValue &value);
  cir::Value
  emitCompoundAssign(const CompoundAssignOperator *e,
                     cir::Value (ComplexExprEmitter::*func)(const BinOpInfo &));

  cir::Value emitBinAdd(const BinOpInfo &op);
  cir::Value emitBinSub(const BinOpInfo &op);
  cir::Value emitBinMul(const BinOpInfo &op);
  cir::Value emitBinDiv(const BinOpInfo &op);

  QualType getPromotionType(QualType ty, bool isDivOpCode = false) {
    if (auto *complexTy = ty->getAs<ComplexType>()) {
      QualType elementTy = complexTy->getElementType();
      if (elementTy.UseExcessPrecision(cgf.getContext()))
        return cgf.getContext().getComplexType(cgf.getContext().FloatTy);
    }

    if (ty.UseExcessPrecision(cgf.getContext()))
      return cgf.getContext().FloatTy;
    return QualType();
  }

#define HANDLEBINOP(OP)                                                        \
  cir::Value VisitBin##OP(const BinaryOperator *e) {                           \
    QualType promotionTy = getPromotionType(                                   \
        e->getType(), e->getOpcode() == BinaryOperatorKind::BO_Div);           \
    cir::Value result = emitBin##OP(emitBinOps(e, promotionTy));               \
    if (!promotionTy.isNull())                                                 \
      result = cgf.emitUnPromotedValue(result, e->getType());                  \
    return result;                                                             \
  }

  HANDLEBINOP(Add)
  HANDLEBINOP(Sub)
  HANDLEBINOP(Mul)
  HANDLEBINOP(Div)
#undef HANDLEBINOP

  cir::Value VisitCXXRewrittenBinaryOperator(CXXRewrittenBinaryOperator *e) {
    return Visit(e->getSemanticForm());
  }

  // Compound assignments.
  cir::Value VisitBinAddAssign(const CompoundAssignOperator *e) {
    return emitCompoundAssign(e, &ComplexExprEmitter::emitBinAdd);
  }
  cir::Value VisitBinSubAssign(const CompoundAssignOperator *e) {
    return emitCompoundAssign(e, &ComplexExprEmitter::emitBinSub);
  }
  cir::Value VisitBinMulAssign(const CompoundAssignOperator *e) {
    return emitCompoundAssign(e, &ComplexExprEmitter::emitBinMul);
  }
  cir::Value VisitBinDivAssign(const CompoundAssignOperator *e) {
    return emitCompoundAssign(e, &ComplexExprEmitter::emitBinDiv);
  }

  // GCC rejects rem/and/or/xor for integer complex.
  // Logical and/or always return int, never complex.

  // No comparisons produce a complex result.

  LValue emitBinAssignLValue(const BinaryOperator *e, cir::Value &val);
  cir::Value VisitBinAssign(const BinaryOperator *e);
  cir::Value VisitBinComma(const BinaryOperator *e);

  cir::Value
  VisitAbstractConditionalOperator(const AbstractConditionalOperator *e);
  cir::Value VisitChooseExpr(ChooseExpr *e);

  cir::Value VisitInitListExpr(InitListExpr *e);

  cir::Value VisitCompoundLiteralExpr(CompoundLiteralExpr *e) {
    return emitLoadOfLValue(e);
  }

  cir::Value VisitVAArgExpr(VAArgExpr *e);

  cir::Value VisitAtomicExpr(AtomicExpr *e) {
    return cgf.emitAtomicExpr(e).getComplexValue();
  }

  cir::Value VisitPackIndexingExpr(PackIndexingExpr *e) {
    return Visit(e->getSelectedExpr());
  }
};
} // namespace

//===----------------------------------------------------------------------===//
//                                Utilities
//===----------------------------------------------------------------------===//

// EmitLoadOfLValue - Given an RValue reference for a complex, emit code to
// load the real and imaginary pieces, returning them as Real/Imag.
cir::Value ComplexExprEmitter::emitLoadOfLValue(LValue lv, SourceLocation loc) {
  assert(lv.isSimple() && "non-simple complex l-value?");
  if (lv.getType()->isAtomicType())
    return cgf.emitAtomicLoad(lv, loc).getComplexValue();

  const Address srcAddr = lv.getAddress();
  cir::LoadOp load =
      builder.createLoad(cgf.getLoc(loc), srcAddr, lv.isVolatileQualified());
  cgf.decorateOperationWithTBAA(load, getComplexElementTBAAInfo(lv));
  return load;
}

// EmitStoreOfComplex - Store the specified real/imag parts into the
// specified value pointer.
void ComplexExprEmitter::emitStoreOfComplex(cir::Location loc, cir::Value val,
                                            LValue lv, bool isInit) {
  if (lv.getType()->isAtomicType() ||
      (!isInit && cgf.isLValueSuitableForInlineAtomic(lv))) {
    return cgf.emitAtomicStore(RValue::getComplex(val), lv, isInit);
  }

  const Address destAddr = lv.getAddress();
  cir::StoreOp store =
      builder.createStore(loc, val, destAddr, lv.isVolatileQualified());
  cgf.decorateOperationWithTBAA(store, getComplexElementTBAAInfo(lv));
}

//===----------------------------------------------------------------------===//
//                            Visitor Methods
//===----------------------------------------------------------------------===//

cir::Value ComplexExprEmitter::VisitExpr(Expr *e) {
  cgf.cgm.errorUnsupported(e, "complex expression");
  cir::Type complexTy = cgf.convertType(e->getType());
  cir::Location loc = cgf.getLoc(e->getExprLoc());
  return builder.getConstant(loc, cir::PoisonAttr::get(complexTy));
}

cir::Value
ComplexExprEmitter::VisitImaginaryLiteral(const ImaginaryLiteral *il) {
  auto ty = cir::cast<cir::ComplexType>(cgf.convertType(il->getType()));
  cir::Type elementTy = ty.getElementType();
  cir::Location loc = cgf.getLoc(il->getExprLoc());

  cir::TypedAttr realValueAttr;
  cir::TypedAttr imagValueAttr;

  if (cir::isa<cir::IntType>(elementTy)) {
    llvm::APInt imagValue = cast<IntegerLiteral>(il->getSubExpr())->getValue();
    realValueAttr = cir::IntAttr::get(elementTy, 0);
    imagValueAttr = cir::IntAttr::get(elementTy, imagValue);
  } else {
    assert(cir::isa<cir::FPTypeInterface>(elementTy) &&
           "Expected complex element type to be floating-point");

    llvm::APFloat imagValue =
        cast<FloatingLiteral>(il->getSubExpr())->getValue();
    realValueAttr = cir::FPAttr::get(
        elementTy, llvm::APFloat::getZero(imagValue.getSemantics()));
    imagValueAttr = cir::FPAttr::get(elementTy, imagValue);
  }

  auto complexAttr = cir::ConstComplexAttr::get(realValueAttr, imagValueAttr);
  return cir::ConstantOp::create(builder, loc, complexAttr);
}

cir::Value ComplexExprEmitter::VisitCallExpr(const CallExpr *e) {
  if (e->getCallReturnType(cgf.getContext())->isReferenceType())
    return emitLoadOfLValue(e);
  return cgf.emitCallExpr(e).getComplexValue();
}

cir::Value ComplexExprEmitter::VisitStmtExpr(const StmtExpr *e) {
  CIRGenFunction::StmtExprEvaluation eval(cgf);
  Address retAlloca =
      cgf.createMemTemp(e->getType(), cgf.getLoc(e->getSourceRange()));
  (void)cgf.emitCompoundStmt(*e->getSubStmt(), &retAlloca);
  assert(retAlloca.isValid() && "Expected complex return value");
  return emitLoadOfLValue(cgf.makeAddrLValue(retAlloca, e->getType()),
                          e->getExprLoc());
}

cir::Value ComplexExprEmitter::emitComplexToComplexCast(cir::Value val,
                                                        QualType srcType,
                                                        QualType destType,
                                                        SourceLocation loc) {
  if (srcType == destType)
    return val;

  // Get the src/dest element type.
  QualType srcElemTy = srcType.getAtomicUnqualifiedType()
                           ->castAs<ComplexType>()
                           ->getElementType();
  QualType destElemTy = destType.getAtomicUnqualifiedType()
                            ->castAs<ComplexType>()
                            ->getElementType();

  cir::CastKind castOpKind;
  if (srcElemTy->isFloatingType() && destElemTy->isFloatingType())
    castOpKind = cir::CastKind::float_complex;
  else if (srcElemTy->isFloatingType() && destElemTy->isIntegerType())
    castOpKind = cir::CastKind::float_complex_to_int_complex;
  else if (srcElemTy->isIntegerType() && destElemTy->isFloatingType())
    castOpKind = cir::CastKind::int_complex_to_float_complex;
  else if (srcElemTy->isIntegerType() && destElemTy->isIntegerType())
    castOpKind = cir::CastKind::int_complex;
  else
    llvm_unreachable("unexpected src type or dest type");

  return builder.createCast(cgf.getLoc(loc), castOpKind, val,
                            cgf.convertType(destType));
}

cir::Value ComplexExprEmitter::emitScalarToComplexCast(cir::Value val,
                                                       QualType srcType,
                                                       QualType destType,
                                                       SourceLocation loc) {
  cir::CastKind castOpKind;
  if (srcType->isFloatingType())
    castOpKind = cir::CastKind::float_to_complex;
  else if (srcType->isIntegerType())
    castOpKind = cir::CastKind::int_to_complex;
  else
    llvm_unreachable("unexpected src type");

  return builder.createCast(cgf.getLoc(loc), castOpKind, val,
                            cgf.convertType(destType));
}

cir::Value ComplexExprEmitter::emitCast(CastKind ck, Expr *op,
                                        QualType destTy) {
  destTy = destTy.getAtomicUnqualifiedType();
  switch (ck) {
  case CK_Dependent:
    llvm_unreachable("dependent type must be resolved before the CIR codegen");

  // Atomic to non-atomic casts may be more than a no-op for some platforms
  // and for some types.
  case CK_NonAtomicToAtomic:
  case CK_AtomicToNonAtomic:
  case CK_NoOp:
  case CK_LValueToRValue:
  case CK_UserDefinedConversion:
    return Visit(op);

  case CK_LValueBitCast: {
    LValue origLV = cgf.emitLValue(op);
    Address addr =
        origLV.getAddress().withElementType(builder, cgf.convertType(destTy));
    LValue destLV = cgf.makeAddrLValue(addr, destTy);
    return emitLoadOfLValue(destLV, op->getExprLoc());
  }

  case CK_LValueToRValueBitCast: {
    LValue sourceLVal = cgf.emitLValue(op);
    Address addr = sourceLVal.getAddress().withElementType(
        builder, cgf.convertTypeForMem(destTy));
    LValue destLV = cgf.makeAddrLValue(addr, destTy);
    destLV.setTBAAInfo(TBAAAccessInfo::getMayAliasInfo());
    return emitLoadOfLValue(destLV, op->getExprLoc());
  }

  case CK_BitCast:
  case CK_BaseToDerived:
  case CK_DerivedToBase:
  case CK_UncheckedDerivedToBase:
  case CK_Dynamic:
  case CK_ToUnion:
  case CK_ArrayToPointerDecay:
  case CK_FunctionToPointerDecay:
  case CK_NullToPointer:
  case CK_NullToMemberPointer:
  case CK_BaseToDerivedMemberPointer:
  case CK_DerivedToBaseMemberPointer:
  case CK_MemberPointerToBoolean:
  case CK_ReinterpretMemberPointer:
  case CK_ConstructorConversion:
  case CK_IntegralToPointer:
  case CK_PointerToIntegral:
  case CK_PointerToBoolean:
  case CK_ToVoid:
  case CK_VectorSplat:
  case CK_IntegralCast:
  case CK_BooleanToSignedIntegral:
  case CK_IntegralToBoolean:
  case CK_IntegralToFloating:
  case CK_FloatingToIntegral:
  case CK_FloatingToBoolean:
  case CK_FloatingCast:
  case CK_CPointerToObjCPointerCast:
  case CK_BlockPointerToObjCPointerCast:
  case CK_AnyPointerToBlockPointerCast:
  case CK_ObjCObjectLValueCast:
  case CK_FloatingComplexToReal:
  case CK_FloatingComplexToBoolean:
  case CK_IntegralComplexToReal:
  case CK_IntegralComplexToBoolean:
  case CK_ARCProduceObject:
  case CK_ARCConsumeObject:
  case CK_ARCReclaimReturnedObject:
  case CK_ARCExtendBlockObject:
  case CK_CopyAndAutoreleaseBlockObject:
  case CK_BuiltinFnToFnPtr:
  case CK_ZeroToOCLOpaqueType:
  case CK_AddressSpaceConversion:
  case CK_IntToOCLSampler:
  case CK_FloatingToFixedPoint:
  case CK_FixedPointToFloating:
  case CK_FixedPointCast:
  case CK_FixedPointToBoolean:
  case CK_FixedPointToIntegral:
  case CK_IntegralToFixedPoint:
  case CK_MatrixCast:
  case CK_CoopMatrixCast:
  case CK_HLSLVectorTruncation:
  case CK_HLSLMatrixTruncation:
  case CK_HLSLArrayRValue:
  case CK_HLSLElementwiseCast:
  case CK_HLSLAggregateSplatCast:
    llvm_unreachable("invalid cast kind for complex value");

  case CK_FloatingRealToComplex:
  case CK_IntegralRealToComplex: {
    CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op);
    return emitScalarToComplexCast(cgf.emitScalarExpr(op), op->getType(),
                                   destTy, op->getExprLoc());
  }

  case CK_FloatingComplexCast:
  case CK_FloatingComplexToIntegralComplex:
  case CK_IntegralComplexCast:
  case CK_IntegralComplexToFloatingComplex: {
    CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op);
    return emitComplexToComplexCast(Visit(op), op->getType(), destTy,
                                    op->getExprLoc());
  }
  }

  llvm_unreachable("unknown cast resulting in complex value");
}

cir::Value ComplexExprEmitter::VisitUnaryPlus(const UnaryOperator *e) {
  QualType promotionTy = getPromotionType(e->getSubExpr()->getType());
  cir::Value result = VisitUnaryPlus(e, promotionTy);
  if (!promotionTy.isNull())
    return cgf.emitUnPromotedValue(result, e->getSubExpr()->getType());
  return result;
}

cir::Value ComplexExprEmitter::VisitUnaryPlus(const UnaryOperator *e,
                                              QualType promotionType) {
  if (!promotionType.isNull())
    return cgf.emitPromotedComplexExpr(e->getSubExpr(), promotionType);
  return Visit(e->getSubExpr());
}

cir::Value ComplexExprEmitter::VisitUnaryMinus(const UnaryOperator *e) {
  QualType promotionTy = getPromotionType(e->getSubExpr()->getType());
  cir::Value result = VisitUnaryMinus(e, promotionTy);
  if (!promotionTy.isNull())
    return cgf.emitUnPromotedValue(result, e->getSubExpr()->getType());
  return result;
}

cir::Value ComplexExprEmitter::VisitUnaryMinus(const UnaryOperator *e,
                                               QualType promotionType) {
  cir::Value op;
  if (!promotionType.isNull())
    op = cgf.emitPromotedComplexExpr(e->getSubExpr(), promotionType);
  else
    op = Visit(e->getSubExpr());

  // Negate each component of the complex value.
  cir::Location loc = cgf.getLoc(e->getExprLoc());
  cir::Value real = builder.createComplexReal(loc, op);
  cir::Value imag = builder.createComplexImag(loc, op);

  cir::Value resultReal;
  cir::Value resultImag;
  if (cir::isFPOrVectorOfFPType(real.getType(builder))) {
    resultReal = builder.createFNeg(loc, real);
    resultImag = builder.createFNeg(loc, imag);
  } else {
    resultReal = builder.createMinus(loc, real);
    resultImag = builder.createMinus(loc, imag);
  }

  return builder.createComplexCreate(loc, resultReal, resultImag);
}

cir::Value ComplexExprEmitter::VisitUnaryNot(const UnaryOperator *e) {
  cir::Value op = Visit(e->getSubExpr());
  return builder.createComplexConj(cgf.getLoc(e->getExprLoc()), op);
}

cir::Value ComplexExprEmitter::emitBinAdd(const BinOpInfo &op) {
  assert(!cir::MissingFeatures::fastMathFlags());
  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op.fpFeatures);

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder)) &&
      cir::isa<cir::ComplexType>(op.rhs.getType(builder)))
    return builder.createComplexAdd(op.loc, op.lhs, op.rhs);

  auto createAdd = [&](cir::Location loc, cir::Value a, cir::Value b) {
    return cir::isFPOrVectorOfFPType(a.getType(builder))
               ? builder.createFAdd(loc, a, b)
               : builder.createAdd(loc, a, b);
  };

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder))) {
    cir::Value real = builder.createComplexReal(op.loc, op.lhs);
    cir::Value imag = builder.createComplexImag(op.loc, op.lhs);
    cir::Value newReal = createAdd(op.loc, real, op.rhs);
    return builder.createComplexCreate(op.loc, newReal, imag);
  }

  assert(cir::isa<cir::ComplexType>(op.rhs.getType(builder)));
  cir::Value real = builder.createComplexReal(op.loc, op.rhs);
  cir::Value imag = builder.createComplexImag(op.loc, op.rhs);
  cir::Value newReal = createAdd(op.loc, op.lhs, real);
  return builder.createComplexCreate(op.loc, newReal, imag);
}

cir::Value ComplexExprEmitter::emitBinSub(const BinOpInfo &op) {
  assert(!cir::MissingFeatures::fastMathFlags());
  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op.fpFeatures);

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder)) &&
      cir::isa<cir::ComplexType>(op.rhs.getType(builder)))
    return builder.createComplexSub(op.loc, op.lhs, op.rhs);

  auto createSub = [&](cir::Location loc, cir::Value a, cir::Value b) {
    return cir::isFPOrVectorOfFPType(a.getType(builder))
               ? builder.createFSub(loc, a, b)
               : builder.createSub(loc, a, b);
  };

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder))) {
    cir::Value real = builder.createComplexReal(op.loc, op.lhs);
    cir::Value imag = builder.createComplexImag(op.loc, op.lhs);
    cir::Value newReal = createSub(op.loc, real, op.rhs);
    return builder.createComplexCreate(op.loc, newReal, imag);
  }

  auto createNeg = [&](cir::Location loc, cir::Value a) {
    return cir::isFPOrVectorOfFPType(a.getType(builder))
               ? builder.createFNeg(loc, a)
               : builder.createNeg(loc, a);
  };

  assert(cir::isa<cir::ComplexType>(op.rhs.getType(builder)));
  cir::Value real = builder.createComplexReal(op.loc, op.rhs);
  cir::Value imag = builder.createComplexImag(op.loc, op.rhs);
  cir::Value newReal = createSub(op.loc, op.lhs, real);
  cir::Value newImag = createNeg(op.loc, imag);
  return builder.createComplexCreate(op.loc, newReal, newImag);
}

static cir::ComplexRangeKind
getComplexRangeAttr(LangOptions::ComplexRangeKind range) {
  switch (range) {
  case LangOptions::CX_Full:
    return cir::ComplexRangeKind::Full;
  case LangOptions::CX_Improved:
    return cir::ComplexRangeKind::Improved;
  case LangOptions::CX_Promoted:
    return cir::ComplexRangeKind::Promoted;
  case LangOptions::CX_Basic:
    return cir::ComplexRangeKind::Basic;
  case LangOptions::CX_None:
    // The default value for ComplexRangeKind is Full if no option is selected
    return cir::ComplexRangeKind::Full;
  }
  llvm_unreachable("fully covered switch");
}

cir::Value ComplexExprEmitter::emitBinMul(const BinOpInfo &op) {
  assert(!cir::MissingFeatures::fastMathFlags());
  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op.fpFeatures);

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder)) &&
      cir::isa<cir::ComplexType>(op.rhs.getType(builder))) {
    cir::ComplexRangeKind rangeKind =
        getComplexRangeAttr(op.fpFeatures.getComplexRange());
    return builder.createComplexMul(op.loc, op.lhs, op.rhs, rangeKind);
  }

  auto createMul = [&](cir::Location loc, cir::Value a, cir::Value b) {
    return cir::isFPOrVectorOfFPType(a.getType(builder))
               ? builder.createFMul(loc, a, b)
               : builder.createMul(loc, a, b);
  };

  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder))) {
    cir::Value real = builder.createComplexReal(op.loc, op.lhs);
    cir::Value imag = builder.createComplexImag(op.loc, op.lhs);
    cir::Value newReal = createMul(op.loc, real, op.rhs);
    cir::Value newImag = createMul(op.loc, imag, op.rhs);
    return builder.createComplexCreate(op.loc, newReal, newImag);
  }

  assert(cir::isa<cir::ComplexType>(op.rhs.getType(builder)));
  cir::Value real = builder.createComplexReal(op.loc, op.rhs);
  cir::Value imag = builder.createComplexImag(op.loc, op.rhs);
  cir::Value newReal = createMul(op.loc, op.lhs, real);
  cir::Value newImag = createMul(op.loc, op.lhs, imag);
  return builder.createComplexCreate(op.loc, newReal, newImag);
}

cir::Value ComplexExprEmitter::emitBinDiv(const BinOpInfo &op) {
  assert(!cir::MissingFeatures::fastMathFlags());
  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, op.fpFeatures);

  // Handle division between two complex values. In the case of complex integer
  // types mixed with scalar integers, the scalar integer type will always be
  // promoted to a complex integer value with a zero imaginary component when
  // the AST is formed.
  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder)) &&
      cir::isa<cir::ComplexType>(op.rhs.getType(builder))) {
    cir::ComplexRangeKind rangeKind =
        getComplexRangeAttr(op.fpFeatures.getComplexRange());
    return builder.createComplexDiv(op.loc, op.lhs, op.rhs, rangeKind);
  }

  // The C99 standard (G.5.1) defines division of a complex value by a real
  // value in the following simplified form.
  if (cir::isa<cir::ComplexType>(op.lhs.getType(builder))) {
    assert(
        cir::cast<cir::ComplexType>(op.lhs.getType(builder)).getElementType() ==
        op.rhs.getType(builder));
    cir::Value real = builder.createComplexReal(op.loc, op.lhs);
    cir::Value imag = builder.createComplexImag(op.loc, op.lhs);
    cir::Value newReal = builder.createFDiv(op.loc, real, op.rhs);
    cir::Value newImag = builder.createFDiv(op.loc, imag, op.rhs);
    return builder.createComplexCreate(op.loc, newReal, newImag);
  }

  assert(cir::isa<cir::ComplexType>(op.rhs.getType(builder)));
  cir::ConstantOp nullValue =
      builder.getNullValue(op.lhs.getType(builder), op.loc);
  cir::Value lhs = builder.createComplexCreate(op.loc, op.lhs, nullValue);
  cir::ComplexRangeKind rangeKind =
      getComplexRangeAttr(op.fpFeatures.getComplexRange());
  return builder.createComplexDiv(op.loc, lhs, op.rhs, rangeKind);
}

cir::Value CIRGenFunction::emitUnPromotedValue(cir::Value result,
                                               QualType unPromotionType) {
  assert(!cir::cast<cir::ComplexType>(result.getType(builder))
              .isIntegerComplex() &&
         "integral complex will never be promoted");
  return builder.createCast(cir::CastKind::float_complex, result,
                            convertType(unPromotionType));
}

cir::Value CIRGenFunction::emitPromotedValue(cir::Value result,
                                             QualType promotionType) {
  assert(!cir::cast<cir::ComplexType>(result.getType(builder))
              .isIntegerComplex() &&
         "integral complex will never be promoted");
  return builder.createCast(cir::CastKind::float_complex, result,
                            convertType(promotionType));
}

cir::Value ComplexExprEmitter::emitPromoted(const Expr *e,
                                            QualType promotionTy) {
  e = e->IgnoreParens();
  if (const auto *bo = dyn_cast<BinaryOperator>(e)) {
    switch (bo->getOpcode()) {
#define HANDLE_BINOP(OP)                                                       \
  case BO_##OP:                                                                \
    return emitBin##OP(emitBinOps(bo, promotionTy));
      HANDLE_BINOP(Add)
      HANDLE_BINOP(Sub)
      HANDLE_BINOP(Mul)
      HANDLE_BINOP(Div)
#undef HANDLE_BINOP
    default:
      break;
    }
  } else if (const auto *unaryOp = dyn_cast<UnaryOperator>(e)) {
    switch (unaryOp->getOpcode()) {
    case UO_Plus:
      return VisitUnaryPlus(unaryOp, promotionTy);
    case UO_Minus:
      return VisitUnaryMinus(unaryOp, promotionTy);
    default:
      break;
    }
  }

  cir::Value result = Visit(const_cast<Expr *>(e));
  if (!promotionTy.isNull())
    return cgf.emitPromotedValue(result, promotionTy);

  return result;
}

cir::Value CIRGenFunction::emitPromotedComplexExpr(const Expr *e,
                                                   QualType promotionType) {
  return ComplexExprEmitter(*this).emitPromoted(e, promotionType);
}

cir::Value
ComplexExprEmitter::emitPromotedComplexOperand(const Expr *e,
                                               QualType promotionTy) {
  if (e->getType()->isAnyComplexType()) {
    if (!promotionTy.isNull())
      return cgf.emitPromotedComplexExpr(e, promotionTy);
    return Visit(const_cast<Expr *>(e));
  }

  if (!promotionTy.isNull()) {
    QualType complexElementTy =
        promotionTy->castAs<ComplexType>()->getElementType();
    return cgf.emitPromotedScalarExpr(e, complexElementTy);
  }
  return cgf.emitScalarExpr(e);
}

ComplexExprEmitter::BinOpInfo
ComplexExprEmitter::emitBinOps(const BinaryOperator *e, QualType promotionTy) {
  BinOpInfo binOpInfo{cgf.getLoc(e->getExprLoc())};
  binOpInfo.lhs = emitPromotedComplexOperand(e->getLHS(), promotionTy);
  binOpInfo.rhs = emitPromotedComplexOperand(e->getRHS(), promotionTy);
  binOpInfo.ty = promotionTy.isNull() ? e->getType() : promotionTy;
  binOpInfo.fpFeatures = e->getFPFeaturesInEffect(cgf.getLangOpts());
  return binOpInfo;
}

LValue ComplexExprEmitter::emitCompoundAssignLValue(
    const CompoundAssignOperator *e,
    cir::Value (ComplexExprEmitter::*func)(const BinOpInfo &), RValue &value) {
  QualType lhsTy = e->getLHS()->getType().getAtomicUnqualifiedType();
  QualType rhsTy = e->getRHS()->getType();
  SourceLocation exprLoc = e->getExprLoc();
  cir::Location loc = cgf.getLoc(exprLoc);

  BinOpInfo opInfo{loc};
  opInfo.fpFeatures = e->getFPFeaturesInEffect(cgf.getLangOpts());

  CIRGenFunction::CIRGenFPOptionsRAII fpOptsRAII(cgf, opInfo.fpFeatures);

  // Load the RHS and LHS operands.
  // __block variables need to have the rhs evaluated first, plus this should
  // improve codegen a little.
  QualType promotionTypeCR = getPromotionType(e->getComputationResultType());
  opInfo.ty = promotionTypeCR.isNull() ? e->getComputationResultType()
                                       : promotionTypeCR;

  QualType complexElementTy =
      opInfo.ty->castAs<ComplexType>()->getElementType();
  QualType promotionTypeRHS = getPromotionType(rhsTy);

  // The RHS should have been converted to the computation type.
  if (e->getRHS()->getType()->isRealFloatingType()) {
    if (!promotionTypeRHS.isNull()) {
      opInfo.rhs = cgf.emitPromotedScalarExpr(e->getRHS(), promotionTypeRHS);
    } else {
      assert(cgf.getContext().hasSameUnqualifiedType(complexElementTy, rhsTy));
      opInfo.rhs = cgf.emitScalarExpr(e->getRHS());
    }
  } else {
    if (!promotionTypeRHS.isNull()) {
      opInfo.rhs = cgf.emitPromotedComplexExpr(e->getRHS(), promotionTypeRHS);
    } else {
      assert(cgf.getContext().hasSameUnqualifiedType(opInfo.ty, rhsTy));
      opInfo.rhs = Visit(e->getRHS());
    }
  }

  LValue lhs = cgf.emitLValue(e->getLHS());

  // Load from the l-value and convert it.
  QualType promotionTypeLHS = getPromotionType(e->getComputationLHSType());
  if (lhsTy->isAnyComplexType()) {
    cir::Value lhsValue = emitLoadOfLValue(lhs, exprLoc);
    QualType destTy = promotionTypeLHS.isNull() ? opInfo.ty : promotionTypeLHS;
    opInfo.lhs = emitComplexToComplexCast(lhsValue, lhsTy, destTy, exprLoc);
  } else {
    cir::Value lhsVal = cgf.emitLoadOfScalar(lhs, exprLoc);
    // For floating point real operands we can directly pass the scalar form
    // to the binary operator emission and potentially get more efficient code.
    if (lhsTy->isRealFloatingType()) {
      QualType promotedComplexElementTy;
      if (!promotionTypeLHS.isNull()) {
        promotedComplexElementTy =
            cast<ComplexType>(promotionTypeLHS)->getElementType();
        if (!cgf.getContext().hasSameUnqualifiedType(promotedComplexElementTy,
                                                     promotionTypeLHS))
          lhsVal = cgf.emitScalarConversion(lhsVal, lhsTy,
                                            promotedComplexElementTy, exprLoc);
      } else {
        if (!cgf.getContext().hasSameUnqualifiedType(complexElementTy, lhsTy))
          lhsVal = cgf.emitScalarConversion(lhsVal, lhsTy, complexElementTy,
                                            exprLoc);
      }
      opInfo.lhs = lhsVal;
    } else {
      opInfo.lhs = emitScalarToComplexCast(lhsVal, lhsTy, opInfo.ty, exprLoc);
    }
  }

  // Expand the binary operator.
  cir::Value result = (this->*func)(opInfo);

  // Truncate the result and store it into the LHS lvalue.
  if (lhsTy->isAnyComplexType()) {
    cir::Value resultValue =
        emitComplexToComplexCast(result, opInfo.ty, lhsTy, exprLoc);
    emitStoreOfComplex(loc, resultValue, lhs, /*isInit*/ false);
    value = RValue::getComplex(resultValue);
  } else {
    cir::Value resultValue =
        cgf.emitComplexToScalarConversion(result, opInfo.ty, lhsTy, exprLoc);
    cgf.emitStoreOfScalar(resultValue, lhs, /*isInit*/ false);
    value = RValue::get(resultValue);
  }

  return lhs;
}

cir::Value ComplexExprEmitter::emitCompoundAssign(
    const CompoundAssignOperator *e,
    cir::Value (ComplexExprEmitter::*func)(const BinOpInfo &)) {
  RValue val;
  LValue lv = emitCompoundAssignLValue(e, func, val);

  // The result of an assignment in C is the assigned r-value.
  if (!cgf.getLangOpts().CPlusPlus)
    return val.getComplexValue();

  // If the lvalue is non-volatile, return the computed value of the assignment.
  if (!lv.isVolatileQualified())
    return val.getComplexValue();

  return emitLoadOfLValue(lv, e->getExprLoc());
}

LValue ComplexExprEmitter::emitBinAssignLValue(const BinaryOperator *e,
                                               cir::Value &value) {
  assert(cgf.getContext().hasSameUnqualifiedType(e->getLHS()->getType(),
                                                 e->getRHS()->getType()) &&
         "Invalid assignment");

  // Emit the RHS.  __block variables need the RHS evaluated first.
  value = Visit(e->getRHS());

  // Compute the address to store into.
  LValue lhs = cgf.emitLValue(e->getLHS());

  // Store the result value into the LHS lvalue.
  emitStoreOfComplex(cgf.getLoc(e->getExprLoc()), value, lhs,
                     /*isInit*/ false);
  return lhs;
}

cir::Value ComplexExprEmitter::VisitBinAssign(const BinaryOperator *e) {
  cir::Value value;
  LValue lv = emitBinAssignLValue(e, value);

  // The result of an assignment in C is the assigned r-value.
  if (!cgf.getLangOpts().CPlusPlus)
    return value;

  // If the lvalue is non-volatile, return the computed value of the
  // assignment.
  if (!lv.isVolatile())
    return value;

  return emitLoadOfLValue(lv, e->getExprLoc());
}

cir::Value ComplexExprEmitter::VisitBinComma(const BinaryOperator *e) {
  cgf.emitIgnoredExpr(e->getLHS());
  return Visit(e->getRHS());
}

cir::Value ComplexExprEmitter::VisitAbstractConditionalOperator(
    const AbstractConditionalOperator *e) {
  cir::Location loc = cgf.getLoc(e->getSourceRange());

  // Bind the common expression if necessary.
  CIRGenFunction::OpaqueValueMapping binding(cgf, e);

  Expr *cond = e->getCond()->IgnoreParens();
  cir::Value condValue = cgf.evaluateExprAsBool(cond);

  CIRGenFunction::ConditionalEvaluation eval(cgf, loc);

  return cir::TernaryOp::create(
             builder, loc, condValue,
             /*trueBuilder=*/
             [&](cir::OpBuilder &b, cir::Location loc) {
               eval.beginEvaluation();
               cir::Value trueValue = Visit(e->getTrueExpr());
               cir::YieldOp::create(b, loc, trueValue);
               eval.endEvaluation();
             },
             /*falseBuilder=*/
             [&](cir::OpBuilder &b, cir::Location loc) {
               eval.beginEvaluation();
               cir::Value falseValue = Visit(e->getFalseExpr());
               cir::YieldOp::create(b, loc, falseValue);
               eval.endEvaluation();
             })
      .getResult();
}

cir::Value ComplexExprEmitter::VisitChooseExpr(ChooseExpr *e) {
  return Visit(e->getChosenSubExpr());
}

cir::Value ComplexExprEmitter::VisitInitListExpr(InitListExpr *e) {
  cir::Location loc = cgf.getLoc(e->getExprLoc());
  if (e->getNumInits() == 2) {
    cir::Value real = cgf.emitScalarExpr(e->getInit(0));
    cir::Value imag = cgf.emitScalarExpr(e->getInit(1));
    return builder.createComplexCreate(loc, real, imag);
  }

  if (e->getNumInits() == 1)
    return Visit(e->getInit(0));

  assert(e->getNumInits() == 0 && "Unexpected number of inits");
  cir::Type complexTy = cgf.convertType(e->getType());
  return builder.getNullValue(complexTy, loc);
}

cir::Value ComplexExprEmitter::VisitVAArgExpr(VAArgExpr *e) {
  return cgf.emitVAArg(e);
}

//===----------------------------------------------------------------------===//
//                         Entry Point into this File
//===----------------------------------------------------------------------===//

// EmitComplexExpr - Emit the computation of the specified expression of
// complex type, ignoring the result.
cir::Value CIRGenFunction::emitComplexExpr(const Expr *e) {
  assert(e && getComplexType(e->getType()) &&
         "Invalid complex expression to emit");

  return ComplexExprEmitter(*this).Visit(const_cast<Expr *>(e));
}

void CIRGenFunction::emitComplexExprIntoLValue(const Expr *e, LValue dest,
                                               bool isInit) {
  assert(e && getComplexType(e->getType()) &&
         "Invalid complex expression to emit");
  ComplexExprEmitter emitter(*this);
  cir::Value value = emitter.Visit(const_cast<Expr *>(e));
  emitter.emitStoreOfComplex(getLoc(e->getExprLoc()), value, dest, isInit);
}

// EmitStoreOfComplex - Store a complex number into the specified l-value.
void CIRGenFunction::emitStoreOfComplex(cir::Location loc, cir::Value v,
                                        LValue dest, bool isInit) {
  ComplexExprEmitter(*this).emitStoreOfComplex(loc, v, dest, isInit);
}

cir::Value CIRGenFunction::emitLoadOfComplex(LValue src, SourceLocation loc) {
  return ComplexExprEmitter(*this).emitLoadOfLValue(src, loc);
}

LValue CIRGenFunction::emitComplexAssignmentLValue(const BinaryOperator *e) {
  assert(e->getOpcode() == BO_Assign && "Expected assign op");

  cir::Value value; // ignored
  LValue lvalue = ComplexExprEmitter(*this).emitBinAssignLValue(e, value);
  assert(!cir::MissingFeatures::openMPLastprivateConditional());

  return lvalue;
}

using CompoundFunc =
    cir::Value (ComplexExprEmitter::*)(const ComplexExprEmitter::BinOpInfo &);

static CompoundFunc getComplexOp(BinaryOperatorKind op) {
  switch (op) {
  case BO_MulAssign:
    return &ComplexExprEmitter::emitBinMul;
  case BO_DivAssign:
    return &ComplexExprEmitter::emitBinDiv;
  case BO_SubAssign:
    return &ComplexExprEmitter::emitBinSub;
  case BO_AddAssign:
    return &ComplexExprEmitter::emitBinAdd;
  default:
    llvm_unreachable("unexpected complex compound assignment");
  }
}

LValue CIRGenFunction::emitComplexCompoundAssignmentLValue(
    const CompoundAssignOperator *e) {
  CompoundFunc op = getComplexOp(e->getOpcode());
  RValue val;
  return ComplexExprEmitter(*this).emitCompoundAssignLValue(e, op, val);
}

cir::Value CIRGenFunction::emitComplexPrePostIncDec(const UnaryOperator *e,
                                                    LValue lv) {
  cir::Value inVal = emitLoadOfComplex(lv, e->getExprLoc());
  cir::Location loc = getLoc(e->getExprLoc());

  // Increment/decrement only the real component of the complex value.
  cir::Value real = builder.createComplexReal(loc, inVal);
  cir::Value imag = builder.createComplexImag(loc, inVal);

  cir::Value resultReal;
  if (cir::isFPOrVectorOfFPType(real.getType(builder))) {
    auto fpType = cir::cast<cir::FPTypeInterface>(real.getType(builder));
    cir::Value amount =
        builder.getConstFP(loc, real.getType(builder),
                           llvm::APFloat(fpType.getFloatSemantics(), 1));
    resultReal = e->isIncrementOp() ? builder.createFAdd(loc, real, amount)
                                    : builder.createFSub(loc, real, amount);
  } else {
    resultReal = e->isIncrementOp() ? builder.createInc(loc, real)
                                    : builder.createDec(loc, real);
  }

  cir::Value incVal = builder.createComplexCreate(loc, resultReal, imag);

  // Store the updated result through the lvalue.
  emitStoreOfComplex(loc, incVal, lv, /*isInit=*/false);

  assert(!cir::MissingFeatures::openMPLastprivateConditional());

  // If this is a postinc, return the value read from memory, otherwise use the
  // updated value.
  return e->isPrefix() ? incVal : inVal;
}

LValue CIRGenFunction::emitScalarCompoundAssignWithComplex(
    const CompoundAssignOperator *e, cir::Value &result) {
  // Key Instructions: Don't need to create an atom group here; one will already
  // be active through scalar handling code.
  CompoundFunc op = getComplexOp(e->getOpcode());
  RValue value;
  LValue ret = ComplexExprEmitter(*this).emitCompoundAssignLValue(e, op, value);
  result = value.getValue();
  return ret;
}
