//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRDiagnosticHandler.h"

#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticCodeGen.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <optional>
#include <string>

namespace cir {

CIRDiagnosticHandler::CIRDiagnosticHandler(cir::Context *ctx,
                                           clang::DiagnosticsEngine &diags,
                                           clang::SourceManager &srcMgr,
                                           clang::FileManager &fileMgr)
    : cir::ScopedDiagnosticHandler(ctx), Diags(diags), SrcMgr(srcMgr),
      FileMgr(fileMgr) {
  setHandler([this](cir::Diagnostic &D) { return handle(D); });
}

clang::SourceLocation
CIRDiagnosticHandler::translateLoc(cir::LocationAttr loc) {
  // Walk common location wrappers to reach a usable file/line/column triple.
  // Anything we can't translate becomes an invalid SourceLocation, which the
  // diagnostics engine renders without a source line.
  if (auto file = cir::dyn_cast<cir::FileLineColLoc>(loc)) {
    // SourceManager::translateFileLineCol requires 1-based line/column.
    // Module-level locations carry (0, 0); fall through unattached.
    if (file.getLine() == 0 || file.getColumn() == 0)
      return clang::SourceLocation();
    auto fileRef = FileMgr.getOptionalFileRef(file.getFilename().getValue());
    if (!fileRef)
      return clang::SourceLocation();
    return SrcMgr.translateFileLineCol(&fileRef->getFileEntry(), file.getLine(),
                                       file.getColumn());
  }
  if (auto fused = cir::dyn_cast<cir::FusedLoc>(loc)) {
    for (cir::LocationAttr child : fused.getLocations()) {
      clang::SourceLocation translated = translateLoc(child);
      if (translated.isValid())
        return translated;
    }
    return clang::SourceLocation();
  }
  if (auto callsite = cir::dyn_cast<cir::CallSiteLoc>(loc))
    return translateLoc(callsite.getCallee());
  if (auto named = cir::dyn_cast<cir::NameLoc>(loc))
    return translateLoc(named.getChildLoc());
  // OpaqueLoc / UnknownLoc and anything else fall through unattached.
  return clang::SourceLocation();
}

// Returns the first file/line/column location with a known line nested in
// \p loc, walking the same wrappers as translateLoc.
static std::optional<cir::FileLineColLoc>
findFileLineColLoc(cir::LocationAttr loc) {
  if (auto file = cir::dyn_cast<cir::FileLineColLoc>(loc)) {
    if (file.getLine() == 0 || file.getColumn() == 0)
      return std::nullopt;
    return file;
  }
  if (auto fused = cir::dyn_cast<cir::FusedLoc>(loc)) {
    for (cir::LocationAttr child : fused.getLocations())
      if (std::optional<cir::FileLineColLoc> file = findFileLineColLoc(child))
        return file;
    return std::nullopt;
  }
  if (auto callsite = cir::dyn_cast<cir::CallSiteLoc>(loc))
    return findFileLineColLoc(callsite.getCallee());
  if (auto named = cir::dyn_cast<cir::NameLoc>(loc))
    return findFileLineColLoc(named.getChildLoc());
  return std::nullopt;
}

void CIRDiagnosticHandler::emit(cir::Diagnostic &diag, bool isNote) {
  unsigned diagID;
  if (isNote) {
    assert(diag.getSeverity() == cir::DiagnosticSeverity::Note &&
           "a note attached to a diagnostic must have Note severity");
    diagID = clang::diag::note_cir_diagnostic;
  } else {
    switch (diag.getSeverity()) {
    case cir::DiagnosticSeverity::Error:
      diagID = clang::diag::err_cir_diagnostic;
      break;
    case cir::DiagnosticSeverity::Warning:
      diagID = clang::diag::warn_cir_diagnostic;
      break;
    case cir::DiagnosticSeverity::Remark:
      diagID = clang::diag::remark_cir_diagnostic;
      break;
    case cir::DiagnosticSeverity::Note:
      llvm_unreachable("a top-level CIR diagnostic should not have Note "
                       "severity; notes arrive via getNotes()");
    }
  }
  clang::SourceLocation loc = translateLoc(diag.getLocation());
  std::string message = diag.str();
  // A location in a file that is not loaded in the SourceManager, such as the
  // original source of parsed ClangIR input, cannot be attached to the
  // diagnostic. Keep it as text so the user can still find the code.
  if (loc.isInvalid())
    if (std::optional<cir::FileLineColLoc> file =
            findFileLineColLoc(diag.getLocation()))
      message = (llvm::Twine(file->getFilename().getValue()) + ":" +
                 llvm::Twine(file->getLine()) + ":" +
                 llvm::Twine(file->getColumn()) + ": " + message)
                    .str();
  Diags.Report(loc, diagID) << message;
}

cir::LogicalResult CIRDiagnosticHandler::handle(cir::Diagnostic &diag) {
  emit(diag, /*isNote=*/false);
  for (cir::Diagnostic &note : diag.getNotes())
    emit(note, /*isNote=*/true);
  return cir::success();
}

} // namespace cir
