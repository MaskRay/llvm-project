//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the cir-cxxabi-lowering pass, which lowers C++
// operations and types to target-specific ABI form.
//
//===----------------------------------------------------------------------===//

#include "RecordTypeConverter.h"
#include "TargetLowering/LowerModule.h"

#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/Rewriter.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace cir;

namespace {
struct CXXABILoweringPass : Pass {
  CXXABILoweringPass() : Pass("CXXABILowering", "cir-cxxabi-lowering") {}
  void runOnModule() override;
};

// Lowers member pointer types and constants. Records that reach none of them
// are left alone.
class CIRABITypeConverter : public RecordRewritingTypeConverter {
public:
  CIRABITypeConverter(const DataLayout &layout, const CIRCXXABI &abi)
      : abi(abi) {
    attrReplacer.addReplacement([&](DataMemberAttr attr) {
      return lowered(abi.lowerDataMemberConstant(attr, layout));
    });
    // Members without a CIR field index (e.g. no_unique_address empty fields)
    // are represented by an explicit byte offset instead of a field path.
    attrReplacer.addReplacement([&](DataMemberOffsetAttr attr) {
      return lowered(abi.lowerDataMemberOffsetConstant(attr, layout));
    });
    attrReplacer.addReplacement([&](MethodAttr attr) {
      return lowered(abi.lowerMethodConstant(attr, layout));
    });
  }

private:
  static std::optional<std::pair<Attribute, WalkResult>>
  lowered(Attribute attr) {
    return std::make_pair(attr, WalkResult::skip());
  }

  bool typeMayChange(Type type) const override {
    return llvm::isa<DataMemberType, MethodType>(type);
  }
  Type convertChangingType(Type type) override {
    if (auto member = llvm::dyn_cast<DataMemberType>(type))
      return abi.lowerDataMemberType(member);
    return abi.lowerMethodType(llvm::cast<MethodType>(type));
  }

  const CIRCXXABI &abi;
};

// An operation that is replaced, not just retyped.
struct ABIDependentOp {
  Operation *op;
  // For casts and comparisons: whether the operand was a data member pointer
  // rather than a member function pointer.
  bool isDataMember;
};

// Rewrites ABI-dependent operations whose types are already lowered.
class CXXABIOpLowering {
public:
  CXXABIOpLowering(LowerModule &lowerModule, const DataLayout &dataLayout)
      : lowerModule(lowerModule), abi(lowerModule.getCXXABI()),
        dataLayout(dataLayout), rewriter(lowerModule.getCIRContext()) {}

  void lower(ABIDependentOp dependentOp);

private:
  Value lowerCast(CastOp op, bool isDataMember);
  void lowerDeleteArray(DeleteArrayOp op);
  Value lowerNewArray(NewArrayOp op);

  LowerModule &lowerModule;
  const CIRCXXABI &abi;
  const DataLayout &dataLayout;
  Rewriter rewriter;
  SymbolTableCache symbolTables;
};
} // namespace

static std::optional<ABIDependentOp> getABIDependentOp(Operation *op) {
  auto ifMemberPointer = [&](Value value) -> std::optional<ABIDependentOp> {
    if (llvm::isa<DataMemberType>(value.getType()))
      return ABIDependentOp{op, /*isDataMember=*/true};
    if (llvm::isa<MethodType>(value.getType()))
      return ABIDependentOp{op, /*isDataMember=*/false};
    return std::nullopt;
  };

  if (auto cast = llvm::dyn_cast<CastOp>(op)) {
    if (cast.getKind() == CastKind::bitcast ||
        cast.getKind() == CastKind::member_ptr_to_bool)
      return ifMemberPointer(cast.getSrc());
    return std::nullopt;
  }
  if (auto cmp = llvm::dyn_cast<CmpOp>(op))
    return ifMemberPointer(cmp.getLhs());
  if (llvm::isa<BaseDataMemberOp, BaseMethodOp, DeleteArrayOp,
                DerivedDataMemberOp, DerivedMethodOp, DynamicCastOp,
                GetMethodOp, GetRuntimeMemberOp, NewArrayOp,
                VTableGetTypeInfoOp>(op))
    return ABIDependentOp{op, /*isDataMember=*/false};
  return std::nullopt;
}

// Whether getABIDependentOp can find something in a module of `ctx`.
static bool mayHaveABIDependentOps(const Context &ctx) {
  return ctx.hasCreated<DataMemberType, MethodType, DeleteArrayOp,
                        DynamicCastOp, NewArrayOp, VTableGetTypeInfoOp>();
}

void CXXABIOpLowering::lower(ABIDependentOp dependentOp) {
  Operation *op = dependentOp.op;
  bool isDataMember = dependentOp.isDataMember;
  rewriter.setInsertionPoint(op);

  if (auto deleteArray = llvm::dyn_cast<DeleteArrayOp>(op))
    return lowerDeleteArray(deleteArray);
  if (auto getMethod = llvm::dyn_cast<GetMethodOp>(op)) {
    Value callee, thisArg;
    abi.lowerGetMethod(getMethod, callee, thisArg, op->getOperand(0),
                       op->getOperand(1), rewriter);
    return rewriter.replaceOp(op, {callee, thisArg});
  }

  Value src = op->getNumOperands() ? op->getOperand(0) : Value();
  Value result =
      llvm::TypeSwitch<Operation *, Value>(op)
          .Case([&](CastOp cast) { return lowerCast(cast, isDataMember); })
          .Case([&](CmpOp cmp) {
            Value rhs = cmp.getRhs();
            return isDataMember
                       ? abi.lowerDataMemberCmp(cmp, src, rhs, rewriter)
                       : abi.lowerMethodCmp(cmp, src, rhs, rewriter);
          })
          .Case([&](BaseDataMemberOp cast) {
            return abi.lowerBaseDataMember(cast, src, rewriter);
          })
          .Case([&](BaseMethodOp cast) {
            return abi.lowerBaseMethod(cast, src, rewriter);
          })
          .Case([&](DerivedDataMemberOp cast) {
            return abi.lowerDerivedDataMember(cast, src, rewriter);
          })
          .Case([&](DerivedMethodOp cast) {
            return abi.lowerDerivedMethod(cast, src, rewriter);
          })
          .Case([&](DynamicCastOp cast) {
            return abi.lowerDynamicCast(cast, rewriter);
          })
          .Case([&](GetRuntimeMemberOp get) {
            return abi.lowerGetRuntimeMember(get, op->getOperand(1), rewriter);
          })
          .Case([&](NewArrayOp newArray) { return lowerNewArray(newArray); })
          .Case([&](VTableGetTypeInfoOp get) {
            return abi.lowerVTableGetTypeInfo(get, rewriter);
          });
  rewriter.replaceOp(op, result);
}

Value CXXABIOpLowering::lowerCast(CastOp op, bool isDataMember) {
  Value src = op.getSrc();
  if (op.getKind() == CastKind::bitcast) {
    if (isDataMember)
      return abi.lowerDataMemberBitcast(op, op.getType(), src, rewriter);
    return abi.lowerMethodBitcast(op, op.getType(), src, rewriter);
  }
  if (isDataMember)
    return abi.lowerDataMemberToBoolCast(op, src, rewriter);
  return abi.lowerMethodToBoolCast(op, src, rewriter);
}

// Returns true if an exception escaping `op` terminates the program before it
// reaches a catch handler or an EH cleanup. The body of a catch-parameter copy
// thunk is a terminate scope.
static bool isInTerminateScope(Operation *op) {
  if (Operation *scope = getEnclosingEHScope(op)) {
    auto tryOp = llvm::dyn_cast<TryOp>(scope);
    return tryOp && isTerminateScope(tryOp);
  }
  auto func = op->getParentOfType<FuncOp>();
  return func && func->hasAttr(AttrName::CatchCopyThunk);
}

void CXXABIOpLowering::lowerDeleteArray(DeleteArrayOp op) {
  SymbolRefAttr deleteFn = op.getDeleteFnAttr();
  Location loc = op->getLoc();
  Value address = op.getAddress();

  UsualDeleteParamsAttr deleteParams = op.getDeleteParamsAttr();
  if (!deleteParams)
    deleteParams = UsualDeleteParamsAttr::get(op.getContext(), false,
                                              std::nullopt, false, false);

  assert(!deleteParams.getDestroyingDelete() &&
         "destroying delete not legal on arrays");
  assert(!deleteParams.getTypeAwareDelete() &&
         "type-aware delete not legal on arrays");

  CIRBaseBuilderTy cirBuilder(rewriter);

  // Read the array cookie (or compute the void* pointer for the
  // non-cookie case) before creating the cleanup scope. The cookie read
  // produces values that are needed by both the destruction loop in the
  // body region (numElements for the array.dtor) and the operator
  // delete[] call in the cleanup region (deletePtr / numElements for the
  // total-size computation), so it must dominate both regions.
  Value deletePtr;
  Value numElements;
  auto ptrTy = llvm::cast<PointerType>(address.getType());
  clang::CharUnits cookieSize;
  unsigned ptrWidth =
      lowerModule.getTarget().getPointerWidth(clang::LangAS::Default);
  IntType sizeTy = cirBuilder.getUIntNTy(ptrWidth);

  if (op.hasArrayCookie()) {
    clang::CharUnits elementAlign =
        clang::CharUnits::fromQuantity(*op.getElementAlign());
    abi.readArrayCookie(loc, address, elementAlign, dataLayout, cirBuilder,
                        numElements, deletePtr, cookieSize);
  } else {
    deletePtr = CastOp::create(rewriter, loc,
                               cirBuilder.getVoidPtrTy(ptrTy.getAddrSpace()),
                               CastKind::bitcast, address);
  }

  // Create a cleanup scope to wrap the ArrayDtor operation (if needed) and
  // call the array delete operator from the cleanup region. The normal path
  // always runs the cleanup region after the array dtor completes. When the
  // element dtor may throw, exceptions are enabled, and the op is not in a
  // terminate scope, the cleanup scope also runs on the exception path, and the
  // ArrayDtor is marked 'dtor_may_throw' so that LoweringPrepare gives it an EH
  // cleanup that destroys the remaining elements. Otherwise, the exception path
  // neither destroys the remaining elements nor calls the delete operator.
  SymbolRefAttr dtorFn = op.getElementDtorAttr();

  auto deleteFnOp = symbolTables.lookup<FuncOp>(op, deleteFn);
  assert(deleteFnOp && "operator delete[] must be declared");

  // Some ABIs return 'this' for their destructors, so make sure we get the
  // return type correctly.
  FuncOp dtorFnOp;
  if (dtorFn) {
    dtorFnOp = symbolTables.lookup<FuncOp>(op, dtorFn);
    assert(dtorFnOp && "element destructor must be declared");
  }

  bool emitEHCleanups = op.getDtorMayThrow() &&
                        lowerModule.getLangOpts().Exceptions &&
                        !isInTerminateScope(op);
  CleanupScopeOp::create(
      rewriter, loc, emitEHCleanups ? CleanupKind::All : CleanupKind::Normal,
      /*bodyBuilder=*/
      [&](OpBuilder &b, Location l) {
        if (dtorFn) {
          auto arrayDtor = ArrayDtor::create(
              b, l, address, numElements, [&](OpBuilder &bb, Location ll) {
                Value arg = bb.getInsertionBlock()->addArgument(ptrTy, ll);
                auto dtorCall = CallOp::create(
                    bb, ll, dtorFn, dtorFnOp.getFunctionType().getReturnType(),
                    ValueRange{arg});
                dtorCall.setCallingConv(dtorFnOp.getCallingConv());
                if (!op.getDtorMayThrow())
                  dtorCall.setNothrow(true);
                YieldOp::create(bb, ll);
              });
          if (emitEHCleanups)
            arrayDtor.setDtorMayThrow(true);
        }
        YieldOp::create(b, l);
      },
      /*cleanupBuilder=*/
      [&](OpBuilder &b, Location l) {
        llvm::SmallVector<Value> callArgs;
        callArgs.push_back(deletePtr);
        if (deleteParams.getSize()) {
          uint64_t eltSizeBytes =
              dataLayout.getTypeSizeInBits(ptrTy.getPointee()) / 8;
          auto eltSizeVal =
              ConstantOp::create(b, l, IntAttr::get(sizeTy, eltSizeBytes));
          Value allocSize =
              MulOp::create(b, l, sizeTy, eltSizeVal, numElements);
          auto cookieSizeVal = ConstantOp::create(
              b, l, IntAttr::get(sizeTy, cookieSize.getQuantity()));
          allocSize = AddOp::create(b, l, sizeTy, allocSize, cookieSizeVal);
          callArgs.push_back(allocSize);
        }
        if (deleteParams.getAlignment()) {
          auto alignVal = ConstantOp::create(
              b, l, IntAttr::get(sizeTy, *deleteParams.getAlignment()));
          callArgs.push_back(alignVal);
        }

        auto deleteCall = CallOp::create(b, l, deleteFn, VoidType(), callArgs);
        deleteCall.setCallingConv(deleteFnOp.getCallingConv());
        // The call takes the same parameter attributes (noundef, allocptr) as
        // the callee's declaration.
        if (ArrayAttr calleeArgAttrs = deleteFnOp.getArgAttrsAttr()) {
          assert(calleeArgAttrs.size() == callArgs.size() &&
                 "delete call arguments must match the callee's parameters");
          deleteCall.setArgAttrsAttr(calleeArgAttrs);
        }
        // operator delete[] is implicitly nothrow per [basic.stc.dynamic],
        // matching classic CodeGen's `nounwind` attribute on the call.
        deleteCall.setNothrow(true);
        YieldOp::create(b, l);
      });

  rewriter.eraseOp(op);
}

Value CXXABIOpLowering::lowerNewArray(NewArrayOp op) {
  // The allocation is a call to the allocation function, which has the
  // attributes of this operation.
  auto call = CallOp::create(rewriter, op.getLoc(), op.getCalleeAttr(),
                             op.getAllocation().getType(), op.getArgs());
  copyFields(op, call);
  call->setAttrs(op->getAttrs());
  return call.getResult();
}

// Folds the casts that convert a value to its own type, which TargetLowering
// and the type conversion leave behind.
static void foldSameTypeCasts(Module mod) {
  Rewriter rewriter(mod->getContext());
  mod->walk([&](CastOp op) {
    if (op.getSrc().getType() != op.getType())
      return;
    switch (op.getKind()) {
    case CastKind::bitcast:
    case CastKind::address_space:
    case CastKind::float_complex:
    case CastKind::int_complex:
      break;
    default:
      return;
    }
    rewriter.setInsertionPoint(op);
    llvm::SmallVector<Value, 1> results;
    if (succeeded(rewriter.tryFold(op, results)))
      rewriter.replaceOp(op, results);
  });
}

void CXXABILoweringPass::runOnModule() {
  Module mod = getModule();

  std::unique_ptr<LowerModule> lowerModule = createLowerModule(mod);
  assert(lowerModule && "LowerModule shouldn't be null");
  if (!lowerModule->hasTarget()) {
    mod->emitError() << getArgument() << " requires a module with a supported '"
                     << AttrName::Triple << "' attribute";
    return signalPassFailure();
  }

  if (!lowerModule->hasCXXABI()) {
    mod->emitError() << "C++ ABI '"
                     << clang::TargetCXXABI::getSpelling(
                            lowerModule->getCXXABIKind())
                     << "' is not yet supported by CIR";
    return signalPassFailure();
  }

  const Context &ctx = getContext();
  const bool hasMemberPointers = ctx.hasCreated<DataMemberType, MethodType>();

  DataLayout dataLayout(mod);
  CIRABITypeConverter typeConverter(dataLayout, lowerModule->getCXXABI());
  if (hasMemberPointers)
    typeConverter.foldChangingOps(mod);

  // The conversion erases the difference between data member and method
  // pointers.
  llvm::SmallVector<ABIDependentOp> dependentOps;
  if (mayHaveABIDependentOps(ctx))
    mod->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (std::optional<ABIDependentOp> dependentOp = getABIDependentOp(op))
        dependentOps.push_back(*dependentOp);
    });
  if (hasMemberPointers)
    typeConverter.convertModuleTypes(mod);

  CXXABIOpLowering opLowering(*lowerModule, dataLayout);
  for (ABIDependentOp dependentOp : dependentOps)
    opLowering.lower(dependentOp);

  if (hasMemberPointers || ctx.hasNested<LangAddressSpaceAttr>())
    foldSameTypeCasts(mod);
  typeConverter.restoreRecordTypeNames();
}

std::unique_ptr<Pass> cir::createCXXABILoweringPass() {
  return std::make_unique<CXXABILoweringPass>();
}
