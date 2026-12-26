//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_MODULE_H
#define CLANG_CIR_IR_MODULE_H

#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/SymbolTable.h"

namespace cir {
class OpBuilder;

// The top-level op, `builtin.module`. Its body is one block without a
// terminator, whose order does not matter for dominance.
class Module : public OpState {
public:
  using OpState::OpState;
  static const OpInfo info;
  static constexpr uint64_t interfaceMask = 0;
  static constexpr unsigned symNameField = 0, symVisibilityField = 1;
  static constexpr StringLiteral getOperationName() { return "builtin.module"; }
  static bool classof(Operation op) { return op.getKind() == ModuleKind; }

  static Module create(Location loc,
                       std::optional<StringRef> name = std::nullopt);
  static Module create(OpBuilder &builder, Location loc,
                       std::optional<StringRef> name = std::nullopt);

  StringAttr getSymNameAttr() {
    return Operation::getNodeField<StringAttr>(symNameField);
  }
  std::optional<StringRef> getName() {
    StringAttr name = getSymNameAttr();
    return name ? std::optional(name.getValue()) : std::nullopt;
  }
  std::optional<StringRef> getSymName() { return getName(); }
  // Removes the name if null.
  void setSymNameAttr(StringAttr name) {
    Operation::setNodeField(symNameField, name);
  }
  void setSymName(StringRef name) {
    setSymNameAttr(StringAttr::get(getContext(), name));
  }

  Region getBodyRegion() { return Operation::getRegion(0); }
  Block getBody() { return getBodyRegion().front(); }
  Block::iterator begin() { return getBody().begin(); }
  Block::iterator end() { return getBody().end(); }
  void push_back(Operation op) { getBody().push_back(op); }
  template <typename OpT> auto getOps() { return getBody().getOps<OpT>(); }

  // Empty if unset.
  StringRef getTriple();
  void setTriple(StringRef triple);
  // Null if the module has none.
  DataLayoutSpecAttr getDataLayoutSpec();
  void setDataLayoutSpec(DataLayoutSpecAttr spec);

  // The symbols in the order of the body.
  auto getSymbols() {
    return llvm::make_filter_range(getBody(), [](Operation op) {
      return bool(SymbolTable::getNameIfSymbol(op));
    });
  }
  // Linear. Use a SymbolTable for repeated lookups.
  Operation lookupSymbol(StringRef name) {
    return SymbolTable::lookupSymbolIn(*this, name);
  }
  Operation lookupSymbol(StringAttr name) {
    return SymbolTable::lookupSymbolIn(*this, name);
  }
  Operation lookupSymbol(SymbolRefAttr ref) {
    return SymbolTable::lookupSymbolIn(*this, ref);
  }
  template <typename OpT, typename NameT> OpT lookupSymbol(NameT name) {
    return llvm::dyn_cast_or_null<OpT>(lookupSymbol(name));
  }
};

// Calls `fn` for the operations in `module` that satisfy `matches`, in
// post-order. Does not walk the top-level operations that contain none.
void walkMatching(Module module, function_ref<bool(Operation)> matches,
                  function_ref<void(Operation)> fn);
// The top-level operations that contain one that satisfies `matches`.
llvm::DenseSet<Operation>
findTopLevelOpsWith(Module module, function_ref<bool(Operation)> matches);

} // namespace cir

#endif // CLANG_CIR_IR_MODULE_H
