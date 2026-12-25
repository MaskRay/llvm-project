//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Named operations and the references to them.
//
// A symbol is an op with a `sym_name` field, directly in the body of an op with
// the SymbolTable trait. References are SymbolRefAttrs, in a field, an extra
// attribute, or nested in either.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_SYMBOLTABLE_H
#define CLANG_CIR_IR_SYMBOLTABLE_H

#include "clang/CIR/IR/Operation.h"

namespace cir {

// The symbols of one table op by name. Keep it up to date with insert, remove
// and rename.
class SymbolTable {
public:
  enum class Visibility { Public, Private, Nested };
  class SymbolUse {
    Operation *user;
    SymbolRefAttr ref;

  public:
    SymbolUse(Operation *user, SymbolRefAttr ref) : user(user), ref(ref) {}
    Operation *getUser() const { return user; }
    SymbolRefAttr getSymbolRef() const { return ref; }
  };
  using UseRange = SmallVector<SymbolUse, 0>;

  // If two symbols have one name, the first is found.
  explicit SymbolTable(Operation *tableOp);
  Operation *getOp() const { return tableOp; }

  Operation *lookup(StringAttr name) const { return symbols.lookup(name); }
  Operation *lookup(StringRef name) const {
    return lookup(StringAttr::get(tableOp->getContext(), name));
  }
  template <typename OpT, typename NameT> OpT lookup(NameT name) const {
    return llvm::dyn_cast_or_null<OpT>(lookup(name));
  }

  // Adds a symbol, first inserting it before `insertPt` (the end by default) if
  // it has no parent. Appends `_N` to its name if that is taken. Returns the
  // name.
  StringAttr insert(Operation *symbol, Block::iterator insertPt = {});
  // Forgets the symbol but keeps the op.
  void remove(Operation *symbol);
  void erase(Operation *symbol);
  // Renames the symbol and its uses. `to` must not be taken.
  void rename(Operation *symbol, StringAttr to);

  //===--------------------------------------------------------------------===//
  // Without a table
  //===--------------------------------------------------------------------===//

  static StringRef getSymbolAttrName() { return "sym_name"; }
  static StringRef getVisibilityAttrName() { return "sym_visibility"; }

  // Null if `op` is not a symbol or has no name.
  static StringAttr getNameIfSymbol(Operation *op);
  static StringAttr getSymbolName(Operation *symbol) {
    StringAttr name = getNameIfSymbol(symbol);
    assert(name && "expected a symbol name");
    return name;
  }
  // Does not update uses.
  static void setSymbolName(Operation *symbol, StringAttr name);
  static Visibility getSymbolVisibility(Operation *symbol);
  static void setSymbolVisibility(Operation *symbol, Visibility vis);

  // `name` with the first suffix `_N` that `isTaken` rejects.
  static std::string generateSymbolName(StringRef name,
                                        function_ref<bool(StringRef)> isTaken,
                                        unsigned &counter);

  // The closest table op that is `from` or encloses it, or null.
  static Operation *getNearestSymbolTable(Operation *from);

  // Linear in the size of the table. Use a SymbolTable for repeated lookups.
  static Operation *lookupSymbolIn(Operation *tableOp, StringAttr name);
  static Operation *lookupSymbolIn(Operation *tableOp, StringRef name) {
    return lookupSymbolIn(tableOp,
                          StringAttr::get(tableOp->getContext(), name));
  }
  static Operation *lookupSymbolIn(Operation *tableOp, SymbolRefAttr ref) {
    return lookupSymbolIn(tableOp, ref.getAttr());
  }
  // Searches the enclosing tables outward.
  static Operation *lookupNearestSymbolFrom(Operation *from, StringAttr name);
  static Operation *lookupNearestSymbolFrom(Operation *from,
                                            SymbolRefAttr ref) {
    return lookupNearestSymbolFrom(from, ref.getAttr());
  }
  template <typename OpT, typename NameT>
  static OpT lookupNearestSymbolFrom(Operation *from, NameT name) {
    return llvm::dyn_cast_or_null<OpT>(lookupNearestSymbolFrom(from, name));
  }

  // The uses in `from`, in pre-order. If `from` is a table op, its own
  // attributes are not included. A nested table is entered unless it has a
  // symbol of the same name, which hides this one.
  static UseRange getSymbolUses(StringAttr name, Operation *from);
  static UseRange getSymbolUses(Operation *symbol, Operation *from);
  // The uses of all symbols, without entering nested tables.
  static UseRange getSymbolUses(Operation *from);
  static bool symbolKnownUseEmpty(StringAttr name, Operation *from);
  static bool symbolKnownUseEmpty(Operation *symbol, Operation *from);
  // Visits the same uses.
  static void replaceAllSymbolUses(StringAttr oldName, StringAttr newName,
                                   Operation *from);
  static void replaceAllSymbolUses(Operation *symbol, StringAttr newName,
                                   Operation *from);

private:
  Operation *tableOp;
  DenseMap<StringAttr, Operation *> symbols;
  unsigned uniquingCounter = 0;
};
raw_ostream &operator<<(raw_ostream &os, SymbolTable::Visibility vis);

// Builds the tables of table ops on demand.
class SymbolTableCache {
public:
  SymbolTable &getSymbolTable(Operation *tableOp);
  void invalidate(Operation *tableOp) { tables.erase(tableOp); }

  Operation *lookupIn(Operation *tableOp, StringAttr name) {
    return getSymbolTable(tableOp).lookup(name);
  }
  template <typename OpT> OpT lookupIn(Operation *tableOp, StringAttr name) {
    return llvm::dyn_cast_or_null<OpT>(lookupIn(tableOp, name));
  }
  // Searches the tables that enclose `from` outward.
  Operation *lookup(Operation *from, SymbolRefAttr ref);
  template <typename OpT> OpT lookup(Operation *from, SymbolRefAttr ref) {
    return llvm::dyn_cast_or_null<OpT>(lookup(from, ref));
  }

private:
  DenseMap<Operation *, std::unique_ptr<SymbolTable>> tables;
};

namespace detail {
// The checks of a symbol op. `isDeclaration` is that of the interface.
LogicalResult verifySymbol(Operation *op, bool isDeclaration);
} // namespace detail

// Implemented next to the ops: calls SymbolUserOpInterface::verifySymbolUses if
// `op` has it.
LogicalResult verifySymbolUses(Operation *op, SymbolTableCache &symbolTables);

} // namespace cir

#endif // CLANG_CIR_IR_SYMBOLTABLE_H
