//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass is responsible for recognizing idioms (such as uses of functions
// and types to the C/C++ standard library) and replacing them with Clang IR
// operators for later optimization.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"

#include <utility>

using namespace cir;

// True when the call's no builtin state forbids treating it as `name`. A
// builtin mark wins over a nobuiltin mark or a nobuiltins list.
static bool isNoBuiltin(CallOp call, StringRef name) {
  if (hasUnitAttr(call, UnitAttrKind::Builtin))
    return false;
  if (hasUnitAttr(call, UnitAttrKind::NoBuiltin))
    return true;
  auto noBuiltins = call->getAttrOfType<ArrayAttr>(AttrName::NoBuiltins);
  if (!noBuiltins)
    return false;
  return noBuiltins.empty() || llvm::any_of(noBuiltins, [name](Attribute a) {
           auto builtinName = dyn_cast<StringAttr>(a);
           return builtinName && builtinName.getValue() == name;
         });
}

template <typename TargetOp>
static bool matches(CallOp call, SymbolTableCache &symbolTables) {
  // A musttail call must stay a call, so it is never raised.
  if (call.getTailCallKind() == TailCallKind::MustTail ||
      !TargetOp::signatureMatches(call.getOperandTypes(),
                                  call.getResultTypes()))
    return false;

  if constexpr (TargetOp::hasKnownFuncKind()) {
    // Only a free std function with the right name carries the tag, so members,
    // static members, and operators never match. The shape of the call is
    // checked here, so a variadic callee never matches.
    FuncOp callee = call.resolveCallee(symbolTables);
    if (!callee || callee.getFunctionType().isVarArg())
      return false;
    auto funcIdentity =
        dyn_cast_if_present<FuncIdentityAttr>(callee.getFuncInfoAttr());
    return funcIdentity && funcIdentity.getKind() == TargetOp::getFuncKind();
  } else {
    // A C library function has no identity tag, so it is matched by callee
    // symbol, which works because C names are unmangled. The symbol alone is
    // not enough when builtins are disabled, so the recorded no builtin state
    // gates the match.
    if (*call.getCallee() != TargetOp::getFunctionName() ||
        isNoBuiltin(call, TargetOp::getFunctionName()))
      return false;
    // The library function is not variadic, so a variadic callee that only
    // shares the name is not that function. This lookup runs only after the
    // name matches.
    FuncOp callee = call.resolveCallee(symbolTables);
    return !callee || !callee.getFunctionType().isVarArg();
  }
}

template <typename TargetOp, size_t... Indices>
static TargetOp buildRaised(OpBuilder &builder, CallOp call,
                            std::index_sequence<Indices...>) {
  return TargetOp::create(builder, call.getLoc(), call->getResult(0).getType(),
                          call.getOperand(Indices)..., call.getCalleeAttr());
}

// Replaces a direct call with a TargetOp if it matches.
template <typename TargetOp>
static bool raise(CallOp call, SymbolTableCache &symbolTables) {
  if (!matches<TargetOp>(call, symbolTables))
    return false;

  OpBuilder builder(call.getContext());
  builder.setInsertionPointAfter(call);
  auto op = buildRaised<TargetOp>(
      builder, call, std::make_index_sequence<TargetOp::getNumArgs()>());

  // Keep the fields of the call, except the callee, as named attributes from
  // which LoweringPrepare reconstructs the call.
  // TODO: Give CIR_StdOp the call fields that raised operations need.
  NamedAttrList attrs(call->getAttrs());
  const OpInfo &info = call->getInfo();
  for (auto [i, field] : llvm::enumerate(info.fields))
    if (i != CallOp::calleeField)
      if (Attribute attr =
              getFieldAsAttr(info, i, call->getSlots(), call.getContext()))
        attrs.append(field.name, attr);
  op->setAttrs(attrs.getDictionary(call.getContext()));

  call->replaceAllUsesWith(op.getOperation());
  call.erase();
  return true;
}

namespace {
struct IdiomRecognizerPass : Pass {
  IdiomRecognizerPass() : Pass("IdiomRecognizer", "cir-idiom-recognizer") {}

  void runOnModule() override {
    // The facts this pass reads live on the operations, so it needs no AST
    // and also works on parsed CIR assembly.
    SymbolTableCache symbolTables;
    getModule().walk([&](CallOp call) {
      // Skip indirect calls. The candidates are tried in order.
      if (call.getCallee())
        (void)(raise<StdFindOp>(call, symbolTables) ||
               raise<StrLenOp>(call, symbolTables));
    });
  }
};
} // namespace

std::unique_ptr<Pass> cir::createIdiomRecognizerPass() {
  return std::make_unique<IdiomRecognizerPass>();
}
