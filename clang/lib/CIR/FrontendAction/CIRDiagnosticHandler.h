//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_FRONTENDACTION_CIRDIAGNOSTICHANDLER_H
#define CLANG_LIB_CIR_FRONTENDACTION_CIRDIAGNOSTICHANDLER_H

#include "clang/CIR/IR/Diagnostics.h"

namespace clang {
class DiagnosticsEngine;
class FileManager;
class SourceLocation;
class SourceManager;
} // namespace clang

namespace cir {

// Routes diagnostics emitted during CIR passes, the verifier, and
// CIR-to-LLVM lowering through the surrounding clang::DiagnosticsEngine.
//
// Locations carrying file/line/column info are translated to a
// clang::SourceLocation via the active SourceManager + FileManager so errors
// surface in the user's preferred format. Locations that cannot be translated
// fall back to an invalid clang::SourceLocation.
class CIRDiagnosticHandler : public cir::ScopedDiagnosticHandler {
public:
  CIRDiagnosticHandler(cir::Context *ctx, clang::DiagnosticsEngine &diags,
                       clang::SourceManager &srcMgr,
                       clang::FileManager &fileMgr);

private:
  cir::LogicalResult handle(cir::Diagnostic &diag);
  void emit(cir::Diagnostic &diag, bool isNote);
  clang::SourceLocation translateLoc(cir::LocationAttr loc);

  clang::DiagnosticsEngine &Diags;
  clang::SourceManager &SrcMgr;
  clang::FileManager &FileMgr;
};

} // namespace cir

#endif // CLANG_LIB_CIR_FRONTENDACTION_CIRDIAGNOSTICHANDLER_H
