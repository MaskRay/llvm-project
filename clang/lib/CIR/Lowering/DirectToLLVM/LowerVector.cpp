//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Operations on vectors, matrices and complex numbers. The element-wise ones
// that also take scalars are in LowerScalar.cpp.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/MatrixBuilder.h"

using namespace cir;
using namespace cir::direct;
using llvm::ConstantInt;
using llvm::Instruction;
namespace Intrinsic = llvm::Intrinsic;

//===----------------------------------------------------------------------===//
// Vectors
//===----------------------------------------------------------------------===//

// `v`, a value of CIR type `type`, as an element of a vector. An opaque float
// is a one-element vector.
static llvm::Value *toVectorElement(llvm::IRBuilderBase &b, llvm::Value *v,
                                    Type type) {
  if (!isAnyOpaqueFloatingPointType(type))
    return v;
  return b.CreateBitCast(v, v->getType()->getScalarType());
}

static llvm::Value *fromVectorElement(llvm::IRBuilderBase &b,
                                      llvm::Value *element, Type type) {
  if (!isAnyOpaqueFloatingPointType(type))
    return element;
  auto *vecTy = llvm::FixedVectorType::get(element->getType(), 1);
  return b.CreateInsertElement(llvm::PoisonValue::get(vecTy), element,
                               b.getInt64(0));
}

LogicalResult FunctionLowering::lower(VecExtractOp op) {
  llvm::Value *element =
      b.CreateExtractElement(get(op.getVec()), get(op.getIndex()));
  return set(op, fromVectorElement(b, element, op.getType()));
}

LogicalResult FunctionLowering::lower(VecInsertOp op) {
  llvm::Value *element =
      toVectorElement(b, get(op.getValue()), op.getValue().getType(op));
  return set(
      op, b.CreateInsertElement(get(op.getVec()), element, get(op.getIndex())));
}

LogicalResult FunctionLowering::lower(VecCreateOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  assert(op.getType().getFixedSize() == op.getElements().size() &&
         "cir.vec.create op count doesn't match vector type elements count");
  llvm::Value *vec = llvm::PoisonValue::get(type);
  for (auto [i, element] : llvm::enumerate(op.getElements()))
    vec = b.CreateInsertElement(
        vec, toVectorElement(b, get(element), element.getType(op)),
        b.getInt64(i));
  return set(op, vec);
}

LogicalResult FunctionLowering::lower(VecSplatOp op) {
  auto *type =
      llvm::cast_or_null<llvm::VectorType>(m.convertType(op.getType()));
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  llvm::Value *element =
      toVectorElement(b, get(op.getValue()), op.getValue().getType(op));
  llvm::Value *poison = llvm::PoisonValue::get(type);
  if (llvm::isa<llvm::PoisonValue>(element))
    return set(op, poison);
  if (llvm::isa<ConstantInt, llvm::ConstantFP>(element))
    return set(
        op, llvm::ConstantVector::getSplat(
                type->getElementCount(), llvm::cast<llvm::Constant>(element)));

  // Insert the value as the first element and shuffle it into every element,
  // which is better than an insertelement for each one.
  llvm::Value *first = b.CreateInsertElement(poison, element, b.getInt64(0));
  SmallVector<int> mask(type->getElementCount().getKnownMinValue(), 0);
  return set(op, b.CreateShuffleVector(first, poison, mask));
}

LogicalResult FunctionLowering::lower(VecShuffleOp op) {
  SmallVector<int> mask;
  for (Attribute index : op.getIndices())
    mask.push_back(llvm::cast<IntAttr>(index).getValue().getSExtValue());
  return set(op,
             b.CreateShuffleVector(get(op.getVec1()), get(op.getVec2()), mask));
}

LogicalResult FunctionLowering::lower(VecShuffleDynamicOp op) {
  llvm::Value *vec = get(op.getVec()), *indices = get(op.getIndices());
  uint64_t numElements = op.getVec().getType(op).getFixedSize();
  // An index wraps around at the next power of 2.
  llvm::Value *masked = b.CreateAnd(
      indices, ConstantInt::get(indices->getType(),
                                llvm::NextPowerOf2(numElements - 1) - 1));
  return set(op, b.CreateIntrinsicWithoutFolding(
                     Intrinsic::vector_shuffle,
                     {vec->getType(), indices->getType()}, {vec, masked}));
}

LogicalResult FunctionLowering::lower(VecTernaryOp op) {
  llvm::Value *cond = get(op.getCond());
  if (!llvm::isa<BoolType>(op.getCond().getType(op).getElementType()))
    cond = b.CreateICmpNE(cond, llvm::Constant::getNullValue(cond->getType()));
  return set(op, b.CreateSelect(cond, get(op.getLhs()), get(op.getRhs())));
}

LogicalResult FunctionLowering::lower(VecMaskedLoadOp op) {
  llvm::Type *type = m.convertTypeForLoadStore(op.getType());
  if (!type)
    return op.emitError() << "NYI: lowering masked load of a type with no "
                             "memory representation";
  std::optional<uint64_t> alignment = op.getAlignment();
  llvm::Align align = alignment
                          ? llvm::Align(*alignment)
                          : m.llvmModule.getDataLayout().getABITypeAlign(type);
  return set(op, b.CreateMaskedLoad(type, get(op.getAddr()), align,
                                    get(op.getMask()), get(op.getPassThru())));
}

#define LOWER_REDUCTION(Op, ID)                                                \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    llvm::Value *vec = get(op.getInput());                                     \
    return set(op,                                                             \
               b.CreateIntrinsicWithoutFolding(Intrinsic::vector_reduce_##ID,  \
                                               {vec->getType()}, {vec}));      \
  }
LOWER_REDUCTION(VecReduceAddOp, add)
LOWER_REDUCTION(VecReduceAndOp, and)
LOWER_REDUCTION(VecReduceMulOp, mul)
LOWER_REDUCTION(VecReduceOrOp, or)
LOWER_REDUCTION(VecReduceSMaxOp, smax)
LOWER_REDUCTION(VecReduceSMinOp, smin)
LOWER_REDUCTION(VecReduceUMaxOp, umax)
LOWER_REDUCTION(VecReduceUMinOp, umin)
LOWER_REDUCTION(VecReduceXorOp, xor)
#undef LOWER_REDUCTION

// `args` ends with the vector.
static llvm::Value *createFPReduction(llvm::IRBuilderBase &b, Intrinsic::ID id,
                                      ArrayRef<llvm::Value *> args,
                                      std::optional<FastMathFlags> flags) {
  return b.CreateIntrinsicWithoutFolding(id, {args.back()->getType()}, args,
                                         flags ? convertFastMathFlags(*flags)
                                               : llvm::FastMathFlags());
}

#define LOWER_FP_REDUCTION(Op, ID)                                             \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    return set(op, createFPReduction(b, Intrinsic::vector_reduce_##ID,         \
                                     get(op->getOperands()),                   \
                                     op.getFastmathFlags()));                  \
  }
LOWER_FP_REDUCTION(VecReduceFAddOp, fadd)
LOWER_FP_REDUCTION(VecReduceFMaxOp, fmax)
LOWER_FP_REDUCTION(VecReduceFMinOp, fmin)
LOWER_FP_REDUCTION(VecReduceFMulOp, fmul)
#undef LOWER_FP_REDUCTION

//===----------------------------------------------------------------------===//
// Matrices, which are vectors in column-major order
//===----------------------------------------------------------------------===//

static llvm::Value *getMatrixIndex(llvm::IRBuilderBase &b, MatrixType type,
                                   llvm::Value *row, llvm::Value *column) {
  llvm::Value *numRows = ConstantInt::get(row->getType(), type.getNumRows());
  return b.CreateAdd(b.CreateMul(column, numRows), row);
}

LogicalResult FunctionLowering::lower(MatrixExtractOp op) {
  llvm::Value *index =
      getMatrixIndex(b, op.getMatrix().getType(op), get(op.getRowIdx()),
                     get(op.getColumnIdx()));
  return set(op, b.CreateExtractElement(get(op.getMatrix()), index));
}

LogicalResult FunctionLowering::lower(MatrixExtractRowOp op) {
  MatrixType type = op.getMatrix().getType(op);
  llvm::Value *matrix = get(op.getMatrix()), *row = get(op.getRowIdx());
  llvm::Value *vec = llvm::PoisonValue::get(llvm::FixedVectorType::get(
      matrix->getType()->getScalarType(), type.getNumColumns()));
  for (unsigned i = 0, e = type.getNumColumns(); i != e; ++i) {
    llvm::Value *index =
        getMatrixIndex(b, type, row, ConstantInt::get(row->getType(), i));
    vec = b.CreateInsertElement(vec, b.CreateExtractElement(matrix, index),
                                b.getInt32(i));
  }
  return set(op, vec);
}

LogicalResult FunctionLowering::lower(MatrixInsertOp op) {
  llvm::Value *index =
      getMatrixIndex(b, op.getMatrix().getType(op), get(op.getRowIdx()),
                     get(op.getColumnIdx()));
  return set(op, b.CreateInsertElement(get(op.getMatrix()), get(op.getValue()),
                                       index));
}

LogicalResult FunctionLowering::lower(MatrixColumnMajorLoadOp op) {
  MatrixType type = op.getType();
  llvm::Type *elementTy = m.convertType(type.getElementType());
  if (!elementTy)
    return m.typeError(op.getLoc(), type);
  return set(op, llvm::MatrixBuilder(b).CreateColumnMajorLoad(
                     elementTy, get(op.getValue()),
                     m.llvmModule.getDataLayout().getABITypeAlign(elementTy),
                     get(op.getStride()), op.getIsVolatile(), type.getNumRows(),
                     type.getNumColumns()));
}

LogicalResult FunctionLowering::lower(MatrixColumnMajorStoreOp op) {
  MatrixType type = op.getMatrix().getType(op);
  llvm::Value *matrix = get(op.getMatrix());
  llvm::Align align = m.llvmModule.getDataLayout().getABITypeAlign(
      matrix->getType()->getScalarType());
  llvm::MatrixBuilder(b).CreateColumnMajorStore(
      matrix, get(op.getValue()), align, get(op.getStride()),
      op.getIsVolatile(), type.getNumRows(), type.getNumColumns());
  return success();
}

LogicalResult FunctionLowering::lower(MatrixMultiplyOp op) {
  MatrixType lhsTy = op.getLhs().getType(op), rhsTy = op.getRhs().getType(op);
  return set(op, llvm::MatrixBuilder(b).CreateMatrixMultiply(
                     get(op.getLhs()), get(op.getRhs()), lhsTy.getNumRows(),
                     lhsTy.getNumColumns(), rhsTy.getNumColumns()));
}

LogicalResult FunctionLowering::lower(MatrixTransposeOp op) {
  MatrixType type = op.getValue().getType(op);
  return set(op,
             llvm::MatrixBuilder(b).CreateMatrixTranspose(
                 get(op.getValue()), type.getNumRows(), type.getNumColumns()));
}

//===----------------------------------------------------------------------===//
// Complex numbers
//===----------------------------------------------------------------------===//

static llvm::Value *insertComplex(llvm::IRBuilderBase &b, llvm::Value *into,
                                  llvm::Value *real, llvm::Value *imag) {
  return b.CreateInsertValue(b.CreateInsertValue(into, real, 0), imag, 1);
}

LogicalResult FunctionLowering::lower(ComplexCreateOp op) {
  llvm::Type *type = m.convertType(op.getType());
  if (!type)
    return m.typeError(op.getLoc(), op.getType());
  return set(op, insertComplex(b, llvm::UndefValue::get(type),
                               get(op.getReal()), get(op.getImag())));
}

// Extracts element `index` of `v` from the aggregate that provides it, or
// returns it if it is known.
static llvm::Value *extractFromSource(llvm::IRBuilderBase &b, llvm::Value *v,
                                      unsigned index) {
  SmallVector<unsigned> path = {index};
  for (;;) {
    if (auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(v)) {
      path.insert(path.begin(), extract->idx_begin(), extract->idx_end());
      v = extract->getAggregateOperand();
      continue;
    }
    auto *insert = llvm::dyn_cast<llvm::InsertValueInst>(v);
    if (!insert)
      break;
    ArrayRef<unsigned> inserted = insert->getIndices();
    if (ArrayRef<unsigned>(path).take_front(inserted.size()) == inserted) {
      v = insert->getInsertedValueOperand();
      path.erase(path.begin(), path.begin() + inserted.size());
      if (path.empty())
        return v;
      continue;
    }
    // This provides only a part of the element.
    if (inserted.take_front(path.size()) == ArrayRef<unsigned>(path))
      break;
    v = insert->getAggregateOperand();
  }
  return b.CreateExtractValue(v, path);
}

LogicalResult FunctionLowering::lower(ComplexRealOp op) {
  llvm::Value *v = get(op.getOperand());
  if (llvm::isa<ComplexType>(op.getOperand().getType(op)))
    v = extractFromSource(b, v, 0);
  return set(op, v);
}

LogicalResult FunctionLowering::lower(ComplexImagOp op) {
  llvm::Value *v = get(op.getOperand());
  if (llvm::isa<ComplexType>(op.getOperand().getType(op)))
    v = extractFromSource(b, v, 1);
  else
    v = llvm::Constant::getNullValue(v->getType());
  return set(op, v);
}

static llvm::Value *createComplexBinOp(
    llvm::IRBuilderBase &b, llvm::Value *lhs, llvm::Value *rhs,
    function_ref<llvm::Value *(llvm::Value *, llvm::Value *)> createOp) {
  llvm::Value *lhsReal = b.CreateExtractValue(lhs, 0);
  llvm::Value *lhsImag = b.CreateExtractValue(lhs, 1);
  llvm::Value *rhsReal = b.CreateExtractValue(rhs, 0);
  llvm::Value *rhsImag = b.CreateExtractValue(rhs, 1);
  llvm::Value *real = createOp(lhsReal, rhsReal);
  llvm::Value *imag = createOp(lhsImag, rhsImag);
  return insertComplex(b, llvm::PoisonValue::get(lhs->getType()), real, imag);
}

LogicalResult FunctionLowering::lower(ComplexAddOp op) {
  return set(op, createComplexBinOp(b, get(op.getLhs()), get(op.getRhs()),
                                    [&](llvm::Value *l, llvm::Value *r) {
                                      return b.CreateAdd(l, r);
                                    }));
}

LogicalResult FunctionLowering::lower(ComplexSubOp op) {
  return set(op, createComplexBinOp(b, get(op.getLhs()), get(op.getRhs()),
                                    [&](llvm::Value *l, llvm::Value *r) {
                                      return b.CreateSub(l, r);
                                    }));
}

LogicalResult FunctionLowering::lower(ComplexFAddOp op) {
  return set(op,
             createComplexBinOp(b, get(op.getLhs()), get(op.getRhs()),
                                [&](llvm::Value *l, llvm::Value *r) {
                                  return createFPBinOp(
                                      Instruction::FAdd,
                                      Intrinsic::experimental_constrained_fadd,
                                      l, r, op.getFenvAttr(), {});
                                }));
}

LogicalResult FunctionLowering::lower(ComplexFSubOp op) {
  return set(op,
             createComplexBinOp(b, get(op.getLhs()), get(op.getRhs()),
                                [&](llvm::Value *l, llvm::Value *r) {
                                  return createFPBinOp(
                                      Instruction::FSub,
                                      Intrinsic::experimental_constrained_fsub,
                                      l, r, op.getFenvAttr(), {});
                                }));
}

// The address of the real or imaginary part.
#define LOWER_COMPLEX_PTR(Op, Index)                                           \
  LogicalResult FunctionLowering::lower(Op op) {                               \
    if (!m.convertType(op.getType()))                                          \
      return m.typeError(op.getLoc(), op.getType());                           \
    llvm::Type *type =                                                         \
        m.convertType(op.getOperand().getType(op).getPointee());               \
    return set(op, b.CreateGEP(type, get(op.getOperand()),                     \
                               {b.getInt32(0), b.getInt32(Index)}, "",         \
                               llvm::GEPNoWrapFlags::inBounds() |              \
                                   llvm::GEPNoWrapFlags::noUnsignedWrap()));   \
  }
LOWER_COMPLEX_PTR(ComplexRealPtrOp, 0)
LOWER_COMPLEX_PTR(ComplexImagPtrOp, 1)
#undef LOWER_COMPLEX_PTR
