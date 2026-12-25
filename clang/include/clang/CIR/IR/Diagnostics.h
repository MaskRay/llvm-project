//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_DIAGNOSTICS_H
#define CLANG_CIR_IR_DIAGNOSTICS_H

#include "clang/CIR/IR/Attrs.h"
#include "llvm/Support/SourceMgr.h"
#include <functional>
#include <string>

namespace llvm {
class SourceMgrDiagnosticVerifier;
}

namespace cir {
class DiagnosticEngine;
class Value;

enum class DiagnosticSeverity { Note, Warning, Error, Remark };

class Diagnostic {
public:
  Diagnostic(Location loc, DiagnosticSeverity severity)
      : loc(loc.resolve()), severity(severity) {}

  DiagnosticSeverity getSeverity() const { return severity; }
  Location getLocation() const { return loc; }
  StringRef getMessage() const { return message; }
  std::string str() const { return message; }
  void print(raw_ostream &os) const { os << message; }

  Diagnostic &operator<<(char c) {
    message.push_back(c);
    return *this;
  }
  Diagnostic &operator<<(StringRef s) {
    message += s;
    return *this;
  }
  Diagnostic &operator<<(const char *s) { return *this << StringRef(s); }
  Diagnostic &operator<<(const std::string &s) { return *this << StringRef(s); }
  Diagnostic &operator<<(const Twine &s) { return *this << s.str(); }
  // Quoted, like any attribute.
  Diagnostic &operator<<(StringAttr s) { return *this << Attribute(s); }
  Diagnostic &operator<<(Type type);
  Diagnostic &operator<<(Attribute attr);
  Diagnostic &operator<<(Operation &op);
  Diagnostic &operator<<(Operation *op) { return *this << *op; }
  Diagnostic &operator<<(Value value);
  template <typename T>
  std::enable_if_t<std::is_integral_v<T>, Diagnostic &> operator<<(T v) {
    return *this << StringRef(llvm::Twine(v).str());
  }
  template <typename T>
  std::enable_if_t<
      !std::is_integral_v<T> && !std::is_convertible_v<T, StringRef> &&
          !std::is_convertible_v<T, Twine> &&
          !std::is_convertible_v<T, Attribute> &&
          !std::is_convertible_v<T, Type> && !std::is_convertible_v<T, Value>,
      Diagnostic &>
  operator<<(const T &range) {
    llvm::interleave(
        range, [&](const auto &v) { *this << v; }, [&] { *this << ", "; });
    return *this;
  }

  Diagnostic &attachNote(std::optional<Location> noteLoc = std::nullopt) {
    notes.push_back(std::make_unique<Diagnostic>(noteLoc.value_or(loc),
                                                 DiagnosticSeverity::Note));
    return *notes.back();
  }
  auto getNotes() { return llvm::make_pointee_range(notes); }
  auto getNotes() const { return llvm::make_pointee_range(notes); }

private:
  Location loc;
  DiagnosticSeverity severity;
  std::string message;
  std::vector<std::unique_ptr<Diagnostic>> notes;
};

// A diagnostic reported when it goes out of scope.
class InFlightDiagnostic {
public:
  InFlightDiagnostic() = default;
  InFlightDiagnostic(DiagnosticEngine &owner, Diagnostic &&diag)
      : owner(&owner), impl(std::move(diag)) {}
  InFlightDiagnostic(InFlightDiagnostic &&rhs)
      : owner(rhs.owner), impl(std::move(rhs.impl)) {
    rhs.owner = nullptr;
    rhs.impl.reset();
  }
  ~InFlightDiagnostic() {
    if (owner)
      report();
  }

  template <typename Arg> InFlightDiagnostic &operator<<(Arg &&arg) & {
    if (impl)
      *impl << std::forward<Arg>(arg);
    return *this;
  }
  template <typename Arg> InFlightDiagnostic &&operator<<(Arg &&arg) && {
    if (impl)
      *impl << std::forward<Arg>(arg);
    return std::move(*this);
  }
  Diagnostic &attachNote(std::optional<Location> noteLoc = std::nullopt) {
    return impl->attachNote(noteLoc);
  }
  Diagnostic *getUnderlyingDiagnostic() { return impl ? &*impl : nullptr; }
  void report();
  void abandon() {
    owner = nullptr;
    impl.reset();
  }

  operator LogicalResult() const { return failure(); }
  operator ParseResult() const { return failure(); }
  template <typename T> operator FailureOr<T>() const { return failure(); }

private:
  DiagnosticEngine *owner = nullptr;
  std::optional<Diagnostic> impl;
};

class DiagnosticEngine {
public:
  using HandlerTy = std::function<LogicalResult(Diagnostic &)>;
  using HandlerID = uint64_t;

  // Handlers run most recent first, until one succeeds.
  template <typename FuncTy> HandlerID registerHandler(FuncTy &&handler) {
    using ResultT = std::invoke_result_t<FuncTy, Diagnostic &>;
    if constexpr (std::is_same_v<ResultT, void>)
      handlers.emplace_back(++lastID, [handler = std::forward<FuncTy>(handler)](
                                          Diagnostic &diag) mutable {
        handler(diag);
        return success();
      });
    else
      handlers.emplace_back(++lastID, std::forward<FuncTy>(handler));
    return lastID;
  }
  void eraseHandler(HandlerID id) {
    llvm::erase_if(handlers, [&](auto &h) { return h.first == id; });
  }
  InFlightDiagnostic emit(Location loc, DiagnosticSeverity severity) {
    return InFlightDiagnostic(*this, Diagnostic(loc, severity));
  }
  void emit(Diagnostic &&diag);

  // Whether a diagnostic about an operation has a note with the operation.
  bool showOperation = true;

private:
  HandlerID lastID = 0;
  std::vector<std::pair<HandlerID, HandlerTy>> handlers;
};

InFlightDiagnostic emitError(Location loc);
InFlightDiagnostic emitError(Location loc, const Twine &message);
InFlightDiagnostic emitWarning(Location loc);
InFlightDiagnostic emitWarning(Location loc, const Twine &message);
InFlightDiagnostic emitRemark(Location loc);
InFlightDiagnostic emitRemark(Location loc, const Twine &message);

namespace detail {
std::function<InFlightDiagnostic()> getDefaultDiagnosticEmitFn(Context *ctx);
inline std::function<InFlightDiagnostic()>
getDefaultDiagnosticEmitFn(const Location &loc) {
  return getDefaultDiagnosticEmitFn(loc.getContext());
}
} // namespace detail

// Registers a handler for the lifetime of this object.
class ScopedDiagnosticHandler {
public:
  explicit ScopedDiagnosticHandler(Context *ctx) : ctx(ctx) {}
  template <typename FuncTy>
  ScopedDiagnosticHandler(Context *ctx, FuncTy &&handler) : ctx(ctx) {
    setHandler(std::forward<FuncTy>(handler));
  }
  ~ScopedDiagnosticHandler();

protected:
  template <typename FuncTy> void setHandler(FuncTy &&handler) {
    handlerID = getEngine().registerHandler(std::forward<FuncTy>(handler));
  }
  DiagnosticEngine &getEngine();
  Context *ctx;
  DiagnosticEngine::HandlerID handlerID = 0;
};

// Prints diagnostics through an llvm::SourceMgr.
class SourceMgrDiagnosticHandler : public ScopedDiagnosticHandler {
public:
  SourceMgrDiagnosticHandler(llvm::SourceMgr &mgr, Context *ctx,
                             raw_ostream &os = llvm::errs());
  void emitDiagnostic(Diagnostic &diag);

protected:
  SMLoc convertLocToSMLoc(FileLineColLoc loc);
  void emitDiagnostic(Location loc, const Twine &message,
                      DiagnosticSeverity kind, bool displaySourceLine = true);
  llvm::SourceMgr &mgr;
  raw_ostream &os;
};

// Checks diagnostics against `expected-*` comments.
class SourceMgrDiagnosticVerifierHandler : public SourceMgrDiagnosticHandler {
public:
  SourceMgrDiagnosticVerifierHandler(llvm::SourceMgr &mgr, Context *ctx,
                                     raw_ostream &os = llvm::errs());
  ~SourceMgrDiagnosticVerifierHandler();
  // Reports the expectations that were not met.
  LogicalResult verify();

private:
  void process(Diagnostic &diag);
  std::unique_ptr<llvm::SourceMgrDiagnosticVerifier> verifier;
};

// Runs `process` on the input of a tool, or with `split` on each chunk between
// `// -----` lines. `process` parses the main buffer of the source manager.
// With `verifyDiagnostics`, the diagnostics have to match the `expected-*`
// comments instead of `process` having to succeed.
LogicalResult
processInput(llvm::MemoryBufferRef input, bool split, bool verifyDiagnostics,
             raw_ostream &os,
             function_ref<LogicalResult(llvm::SourceMgr &, Context &)> process);

} // namespace cir

#endif // CLANG_CIR_IR_DIAGNOSTICS_H
