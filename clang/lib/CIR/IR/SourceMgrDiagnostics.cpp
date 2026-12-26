//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/SourceMgrDiagnostics.h"
#include "clang/CIR/IR/Context.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace cir;
using llvm::SourceMgr;

static SourceMgr::DiagKind getDiagKind(DiagnosticSeverity severity) {
  switch (severity) {
  case DiagnosticSeverity::Note:
    return SourceMgr::DK_Note;
  case DiagnosticSeverity::Warning:
    return SourceMgr::DK_Warning;
  case DiagnosticSeverity::Error:
    return SourceMgr::DK_Error;
  case DiagnosticSeverity::Remark:
    return SourceMgr::DK_Remark;
  }
  llvm_unreachable("unknown severity");
}

// The buffer with the contents of a file, which is loaded if needed. 0 if there
// is none.
static unsigned getBufferID(SourceMgr &mgr, StringRef filename) {
  for (unsigned id = 1; id <= mgr.getNumBuffers(); ++id)
    if (mgr.getMemoryBuffer(id)->getBufferIdentifier() == filename)
      return id;
  std::string includedFile;
  return mgr.AddIncludeFile(filename.str(), SMLoc(), includedFile);
}

static CallSiteLoc findCallSite(LocationAttr loc) {
  if (auto name = llvm::dyn_cast<NameLoc>(loc))
    return findCallSite(name.getChildLoc());
  if (auto fused = llvm::dyn_cast<FusedLoc>(loc)) {
    for (LocationAttr child : fused.getLocations())
      if (CallSiteLoc call = findCallSite(child))
        return call;
    return {};
  }
  return llvm::dyn_cast<CallSiteLoc>(loc);
}

//===----------------------------------------------------------------------===//
// SourceMgrDiagnosticHandler
//===----------------------------------------------------------------------===//

SourceMgrDiagnosticHandler::SourceMgrDiagnosticHandler(SourceMgr &mgr,
                                                       Context *ctx,
                                                       raw_ostream &os)
    : ScopedDiagnosticHandler(ctx), mgr(mgr), os(os) {
  setHandler([this](Diagnostic &diag) { emitDiagnostic(diag); });
}

SMLoc SourceMgrDiagnosticHandler::convertLocToSMLoc(FileLineColLoc loc) {
  // 0 stands for an unknown line or column.
  if (!loc.getLine() || !loc.getColumn())
    return SMLoc();
  unsigned id = getBufferID(mgr, loc.getFilename());
  if (!id)
    return SMLoc();
  return mgr.FindLocForLineAndColumn(id, loc.getLine(), loc.getColumn());
}

void SourceMgrDiagnosticHandler::emitDiagnostic(LocationAttr loc,
                                                const Twine &message,
                                                DiagnosticSeverity severity,
                                                bool displaySourceLine) {
  SourceMgr::DiagKind kind = getDiagKind(severity);
  auto fileLoc = loc.findInstanceOf<FileLineColLoc>();
  if (!fileLoc) {
    std::string text;
    llvm::raw_string_ostream textOS(text);
    if (!llvm::isa<UnknownLoc>(loc))
      textOS << loc << ": ";
    textOS << message;
    return mgr.PrintMessage(os, SMLoc(), kind, text);
  }
  if (displaySourceLine)
    if (SMLoc smLoc = convertLocToSMLoc(fileLoc); smLoc.isValid())
      return mgr.PrintMessage(os, smLoc, kind, message);
  std::string position =
      (fileLoc.getFilename().getValue() + ":" + Twine(fileLoc.getLine()) + ":" +
       Twine(fileLoc.getColumn()))
          .str();
  llvm::SMDiagnostic(position, kind, message.str()).print(nullptr, os);
}

void SourceMgrDiagnosticHandler::emitDiagnostic(Diagnostic &diag) {
  LocationAttr loc = diag.getLocation();
  emitDiagnostic(loc, diag.getMessage(), diag.getSeverity());

  constexpr unsigned callStackLimit = 10;
  for (unsigned i = 0; i < callStackLimit; ++i) {
    CallSiteLoc call = findCallSite(loc);
    if (!call)
      break;
    loc = call.getCaller();
    emitDiagnostic(loc, "called from", DiagnosticSeverity::Note);
  }

  // Show a source line once for consecutive notes.
  for (const Diagnostic &note : diag.getNotes()) {
    emitDiagnostic(note.getLocation(), note.getMessage(), note.getSeverity(),
                   /*displaySourceLine=*/loc != note.getLocation());
    loc = note.getLocation();
  }
}

//===----------------------------------------------------------------------===//
// SourceMgrDiagnosticVerifierHandler
//===----------------------------------------------------------------------===//

SourceMgrDiagnosticVerifierHandler::SourceMgrDiagnosticVerifierHandler(
    SourceMgr &mgr, Context *ctx, raw_ostream &os)
    : SourceMgrDiagnosticHandler(mgr, ctx, os),
      verifier(std::make_unique<llvm::SourceMgrDiagnosticVerifier>()) {
  getEngine().eraseHandler(handlerID);
  getEngine().showOperation = false;
  setHandler([this](Diagnostic &diag) { process(diag); });
}
SourceMgrDiagnosticVerifierHandler::~SourceMgrDiagnosticVerifierHandler() {
  (void)verify();
}
LogicalResult SourceMgrDiagnosticVerifierHandler::verify() {
  return success(verifier->verify(os, mgr));
}

void SourceMgrDiagnosticVerifierHandler::process(Diagnostic &diag) {
  using llvm::SourceMgrDiagnosticVerifier;
  SourceMgr::DiagKind kind = getDiagKind(diag.getSeverity());
  auto fileLoc = diag.getLocation().findInstanceOf<FileLineColLoc>();
  const llvm::MemoryBuffer *buffer = nullptr;
  unsigned line = 0, column = 0;
  if (fileLoc) {
    if (unsigned id = getBufferID(mgr, fileLoc.getFilename()))
      buffer = mgr.getMemoryBuffer(id);
    line = fileLoc.getLine();
    column = fileLoc.getColumn();
  }
  if (verifier->process(os, mgr, kind, bool(fileLoc), buffer, line, column,
                        diag.getMessage()) ==
      SourceMgrDiagnosticVerifier::MatchResult::Unexpected)
    emitDiagnostic(diag.getLocation(),
                   "unexpected " +
                       SourceMgrDiagnosticVerifier::getDiagKindStr(kind) +
                       ": " + diag.getMessage(),
                   DiagnosticSeverity::Error);
  for (Diagnostic &note : diag.getNotes())
    process(note);
}

LogicalResult
cir::processInput(llvm::MemoryBufferRef input, bool split,
                  bool verifyDiagnostics, raw_ostream &os,
                  function_ref<LogicalResult(SourceMgr &, Context &)> process) {
  static constexpr StringLiteral marker = "// -----";
  StringRef file = input.getBuffer();
  SmallVector<StringRef> chunks = {file};
  if (split) {
    chunks.clear();
    file.split(chunks, marker);
  }
  bool hadError = false;
  auto processChunk = [&](StringRef chunk) {
    SourceMgr sourceMgr;
    auto addBuffer = [&](StringRef text) {
      sourceMgr.AddNewSourceBuffer(
          llvm::MemoryBuffer::getMemBuffer(text, input.getBufferIdentifier(),
                                           /*RequiresNullTerminator=*/false),
          SMLoc());
    };
    Context context;
    if (verifyDiagnostics) {
      addBuffer(chunk);
      SourceMgrDiagnosticVerifierHandler handler(sourceMgr, &context);
      (void)process(sourceMgr, context);
      hadError |= failed(handler.verify());
      return;
    }
    addBuffer(file);
    addBuffer(chunk);
    SourceMgrDiagnosticHandler handler(sourceMgr, &context);
    hadError |= failed(process(sourceMgr, context));
  };
  llvm::interleave(chunks, processChunk, [&] { os << marker << '\n'; });
  return failure(hadError);
}
