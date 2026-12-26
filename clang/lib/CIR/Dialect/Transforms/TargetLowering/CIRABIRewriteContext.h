//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines CIRABIRewriteContext.  Given a FunctionClassification it rewrites a
// cir.func signature, the function body, and call sites to match the
// ABI-lowered shape.
//
// This file handles Direct (pass-through and coerce-in-registers), Extend,
// Ignore, Indirect (sret return, byval and non-byval arguments), and Expand
// (struct flattening into scalar fields).
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRABIREWRITECONTEXT_H
#define CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRABIREWRITECONTEXT_H

#include "../CIRABIClassifier.h"
#include "clang/CIR/Dialect/Analysis/CIRAliasAnalysis.h"
#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include <cassert>
#include <memory>
#include <utility>

namespace cir {

// The driver pass (CallConvLoweringPass) computes a FunctionClassification
// for each cir.func / cir.call and dispatches to this class to perform the
// actual IR rewriting.
//
// The rewriting of signatures, calls and returns is target-independent.  The
// expansion of `cir.va_arg` depends on the target's va_list, and a subclass
// for each target that has one supplies it by overriding expandVAArg.
//
// The DataLayout must outlive the rewrite context.
class CIRABIRewriteContext {
public:
  CIRABIRewriteContext(Module module, const DataLayout &dl,
                       bool enableNoundefAttrs)
      : module(module), dl(dl), users(module),
        enableNoundefAttrs(enableNoundefAttrs), aliasAnalysis(module) {}

  virtual ~CIRABIRewriteContext() {
    assert(pendingParamSlots.empty() &&
           "finalizeParameterSlots must run before the rewrite context dies");
  }

  // Rewrite the signature of \p funcOp to its ABI-lowered types, and adapt its
  // body between those and the original ones.
  LogicalResult rewriteFunctionDefinition(FuncOp funcOp,
                                          const FunctionClassification &fc,
                                          OpBuilder &builder);

  // Rewrite \p callOp, which may be erased, to match its callee's ABI-lowered
  // signature, and adapt its result back to the original type.
  LogicalResult rewriteCallSite(CIRCallOpInterface callOp,
                                const FunctionClassification &fc,
                                OpBuilder &builder);

  // Replace a `cir.va_arg` of an ignored type with poison, leaving the
  // va_list unchanged.  Every other `cir.va_arg` is passed to expandVAArg.
  // Erases \p op, so a caller walking the IR must collect the fetches first.
  LogicalResult rewriteVAArg(VAArgOp op, const ArgClassification &ac,
                             OpBuilder &builder);

  // Retype \p addrOp, which holds the address of \p funcOp, to the signature
  // funcOp was rewritten to, and cast it back so existing uses keep the type
  // they were built for.  A no-op when the ABI left funcOp's type alone.
  // Call after funcOp has been rewritten.
  void rewriteFunctionAddress(GetGlobalOp addrOp, FuncOp funcOp,
                              OpBuilder &builder);

  // Bring each non-byval indirect parameter of \p funcOp into the shape the
  // rest of the rewrite assumes: the parameter's only use, if it has one, is
  // a single store into an alloca of the incoming pointer's type, directly or
  // through an address_space cast of it.  No other non-byval indirect
  // parameter spills to that alloca, and it states the alignment the ABI
  // promises rather than the one CIRGen picked for a local copy.  A use of
  // the parameter as a call argument is routed through a load of that slot,
  // so that it names the storage an argument has to name.
  //
  // Call for every function before any definition or call site is rewritten.
  // findParamSpill asserts this shape while the enclosing definition is
  // rewritten, and a call is rewritten with its callee rather than with its
  // enclosing function and so may be reached first.
  //
  // A parameter read with no spill to name is given one, since it becomes
  // the incoming pointer directly.  A parameter spilled twice, spilled to a
  // slot another such parameter also spills to, consumed other than as a
  // call argument, spilled where the incoming pointer cannot replace the
  // storage, or read where the spill does not dominate it gets a diagnostic
  // on the operation at fault and failure.
  LogicalResult prepareNonByvalParameters(FuncOp funcOp,
                                          const FunctionClassification &fc);

  // Replace each non-byval indirect parameter's spill slot with the
  // incoming pointer, so the body operates on the caller's storage in place.
  // Call once, after every function and call site has been rewritten: a call
  // forwarding such a parameter reads the slot to recognize it.
  void finalizeParameterSlots();

protected:
  // Expand \p op, whose type is not ignored, into a read through the
  // target's va_list that also advances the va_list past the value.  This
  // implementation reports that the target has no expansion.
  virtual LogicalResult expandVAArg(VAArgOp op, const ArgClassification &ac,
                                    OpBuilder &builder);

  // Replaces \p op's result with the value at \p addr, which is \p align
  // aligned, and erases \p op.
  LogicalResult replaceVAArgResult(CIRBaseBuilderTy &b, VAArgOp op, Value addr,
                                   uint64_t align);

  // Report on \p op that a va_arg of \p what is not implemented yet, and
  // fail.
  static LogicalResult reportVAArgNYI(VAArgOp op, llvm::StringRef what);

  // Round \p bytePtr, a pointer to u8, up to a multiple of \p align, which is
  // a power of two.
  Value roundPointerUpToAlignment(CIRBaseBuilderTy &b, Location loc,
                                  Value bytePtr, uint64_t align) const;

  Module module;
  const DataLayout &dl;
  Users users;

private:
  // Whether extended and indirect arguments are marked llvm.noundef.  Set
  // from the enable_noundef_attrs field of the module's
  // #cir.lowering_options.
  bool enableNoundefAttrs;

  // rewriteCallSite asks it whether a byval operand's storage is written
  // between its load and the call.
  AliasAnalysis aliasAnalysis;

  // Param-slot allocas that non-byval indirect parameters will
  // replace, paired with the incoming pointer that replaces them.  The
  // rewrite retypes the block argument but leaves the slot standing, because
  // a call site recognizes a forwardable parameter by the slot its operand
  // was loaded from.  finalizeParameterSlots does the replacement once every
  // call site has been rewritten.
  llvm::SmallVector<std::pair<AllocaOp, BlockArgument>> pendingParamSlots;
};

// The signature the indirect call \p call reaches its callee through.
FuncType getIndirectCalleeType(CIRCallOpInterface call);

// A rewrite context that expands `cir.va_arg` through the x86-64 SysV
// va_list.
std::unique_ptr<CIRABIRewriteContext>
createX86_64ABIRewriteContext(Module module, const DataLayout &dl,
                              bool enableNoundefAttrs);

// A rewrite context that expands `cir.va_arg` through the AMDGPU pointer
// va_list.
std::unique_ptr<CIRABIRewriteContext>
createAMDGPUABIRewriteContext(Module module, const DataLayout &dl,
                              bool enableNoundefAttrs);

// A rewrite context that expands `cir.va_arg` through the AAPCS64 va_list.
// When \p softFloat is set, floating-point and vector values are read from
// the general register save area.
std::unique_ptr<CIRABIRewriteContext>
createAArch64ABIRewriteContext(Module module, const DataLayout &dl,
                               bool enableNoundefAttrs, bool softFloat);

} // namespace cir

#endif // CLANG_LIB_CIR_DIALECT_TRANSFORMS_TARGETLOWERING_CIRABIREWRITECONTEXT_H
