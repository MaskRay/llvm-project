//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Diagnostics.h"
#include "clang/CIR/IR/Context.h"

using namespace cir;

void InFlightDiagnostic::report() {
  if (owner && impl)
    owner->emit(std::move(*impl));
  owner = nullptr;
  impl.reset();
}

void DiagnosticEngine::emit(Diagnostic &&diag) {
  for (auto &[id, handler] : llvm::reverse(handlers))
    if (succeeded(handler(diag)))
      return;
  if (diag.getSeverity() != DiagnosticSeverity::Error)
    return;
  if (!llvm::isa<UnknownLoc>(diag.getLocation()))
    llvm::errs() << diag.getLocation() << ": ";
  llvm::errs() << "error: " << diag.getMessage() << '\n';
}

static InFlightDiagnostic emitDiag(Location loc, DiagnosticSeverity severity,
                                   const Twine &message) {
  InFlightDiagnostic diag =
      loc.getContext()->getDiagEngine().emit(loc, severity);
  if (!message.isTriviallyEmpty())
    diag << message;
  return diag;
}
InFlightDiagnostic cir::emitError(Location loc) { return emitError(loc, {}); }
InFlightDiagnostic cir::emitError(Location loc, const Twine &message) {
  return emitDiag(loc, DiagnosticSeverity::Error, message);
}
InFlightDiagnostic cir::emitWarning(Location loc) {
  return emitWarning(loc, {});
}
InFlightDiagnostic cir::emitWarning(Location loc, const Twine &message) {
  return emitDiag(loc, DiagnosticSeverity::Warning, message);
}
InFlightDiagnostic cir::emitRemark(Location loc) { return emitRemark(loc, {}); }
InFlightDiagnostic cir::emitRemark(Location loc, const Twine &message) {
  return emitDiag(loc, DiagnosticSeverity::Remark, message);
}

std::function<InFlightDiagnostic()>
cir::detail::getDefaultDiagnosticEmitFn(Context *ctx) {
  return [ctx] { return emitError(UnknownLoc::get(ctx)); };
}

ScopedDiagnosticHandler::~ScopedDiagnosticHandler() {
  if (handlerID)
    getEngine().eraseHandler(handlerID);
}
DiagnosticEngine &ScopedDiagnosticHandler::getEngine() {
  return ctx->getDiagEngine();
}
