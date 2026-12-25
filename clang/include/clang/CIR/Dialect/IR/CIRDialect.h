//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The operations of CIR.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRDIALECT_H
#define CLANG_CIR_DIALECT_IR_CIRDIALECT_H

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/ControlFlow.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/IR/SideEffects.h"
#include "clang/CIR/IR/SymbolTable.h"
#include "clang/CIR/Interfaces/CIRLoopOpInterface.h"
#include "clang/CIR/Interfaces/CIROpInterfaces.h"
#include "clang/CIR/MissingFeatures.h"

#include "llvm/TargetParser/Triple.h"

#include <optional>

using BuilderCallbackRef =
    llvm::function_ref<void(cir::OpBuilder &, cir::Location)>;
using BuilderOpStateCallbackRef = llvm::function_ref<void(
    cir::OpBuilder &, cir::Location, cir::OperationState &)>;

namespace cir {
void buildTerminatedBody(cir::OpBuilder &builder, cir::Location loc);

// Calls `callback` with the function and label of each block address `op`
// holds: a `cir.block_address`, or the `#cir.block_addr_info` and
// `#cir.block_addr_diff` (both labels) in a `cir.global` or `cir.const`.
void walkBlockAddressLabels(
    cir::Operation *op,
    llvm::function_ref<void(cir::StringAttr func, cir::LabelAttr label)>
        callback);

// The behavior shared by operations with an optional `fenv` field.
template <typename ConcreteType> class FenvOpTrait {
public:
  Speculation::Speculatability getSpeculatability() {
    // An unconstrained operation, and one that can ignore exceptions, cannot
    // trap, and nothing may rely on the exception flags it raises, so
    // speculation is safe.
    FenvAttr fenv = static_cast<ConcreteType *>(this)->getFenvAttr();
    return !fenv || fenv.canIgnoreExceptions() ? Speculation::Speculatable
                                               : Speculation::NotSpeculatable;
  }

  void getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
    if (!static_cast<ConcreteType *>(this)->getFenvAttr())
      return;
    // A constrained operation is modelled as reading the floating-point
    // control state and writing the status flags. The write keeps it ordered
    // against environment changes even when its exceptions can be ignored.
    effects.emplace_back(MemoryEffects::Read::get(),
                         SideEffects::FloatingPointEnvironmentResource::get());
    effects.emplace_back(MemoryEffects::Write::get(),
                         SideEffects::FloatingPointEnvironmentResource::get());
  }
};

// Look up the RecordLayoutAttr for a named record in the module's
// cir.record_layouts dictionary.  Asserts if the entry is missing.
RecordLayoutAttr getRecordLayout(cir::Module mod, cir::StringAttr name);

// Same lookup as getRecordLayout, but returns a null attribute instead of
// asserting when the record has no layout entry.
RecordLayoutAttr tryGetRecordLayout(cir::Module mod, cir::StringAttr name);

// Attempts to construct an llvm::Triple from a module's cir.triple attribute.
std::optional<llvm::Triple> getTripleFromModule(cir::Module mod);
} // namespace cir

#define GET_OP_KINDS
#define GET_OP_DECLS
#include "clang/CIR/Dialect/IR/CIROps.inc"

namespace cir {
// The alloca that defines `addr`, looking through casts that preserve the
// underlying storage.  Null when the chain does not end at an alloca.
//
// Use the result only to inspect the allocation, such as its alignment or
// its allocated type.  Addressing has to keep using `addr`, whose type and
// address space may differ from the alloca's own result.
AllocaOp getUnderlyingAlloca(cir::Value addr);

// Whether the C++ vtables of `module` use the relative layout.
bool usesRelativeVTables(cir::Module mod);

// The size in bytes of an entry of a C++ vtable in the module that
// `dataLayout` is the data layout of.
uint64_t getVTableEntrySize(cir::Context *ctx,
                            const cir::DataLayout &dataLayout);

// Add the unit attribute `kind` to `op`.
void setUnitAttr(cir::Operation *op, UnitAttrKind kind);

// Add the unit attribute `kind` to `attrs`.
void setUnitAttr(cir::NamedAttrList &attrs, cir::Context *ctx,
                 UnitAttrKind kind);

// Return true if `op` has the unit attribute `kind`.
bool hasUnitAttr(cir::Operation *op, UnitAttrKind kind);

// Remove the unit attribute `kind` from `op`, if present.
void removeUnitAttr(cir::Operation *op, UnitAttrKind kind);

// Remove the unit attribute `kind` from `attrs`, if present.
void removeUnitAttr(cir::NamedAttrList &attrs, UnitAttrKind kind);
} // namespace cir

#endif // CLANG_CIR_DIALECT_IR_CIRDIALECT_H
