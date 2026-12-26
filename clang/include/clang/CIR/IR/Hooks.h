//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the generic code asks of the operations, types and attributes. Defined
// with them, since their set is closed.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_HOOKS_H
#define CLANG_CIR_IR_HOOKS_H

#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Module.h"

namespace cir {

enum class AliasKind {
  None,
  Overridable, // Another entity may take the name; a suffix resolves it.
  Final,
};
// Writes the alias of an entity that is printed as `!alias` or `#alias`.
AliasKind getAlias(Type type, raw_ostream &os);
AliasKind getAlias(Attribute attr, raw_ostream &os);

// Parses what follows `!cir.mnemonic` or `#cir.mnemonic`. Reports an error and
// returns null if the mnemonic is unknown.
Type parseCIRType(AsmParser &parser, StringRef mnemonic, SMLoc loc);
Attribute parseCIRAttribute(AsmParser &parser, StringRef mnemonic, SMLoc loc,
                            Type type);

// `#dlti.*` attributes, which carry the data layout in the text.
bool isDLTIAttribute(Attribute attr);
void printDLTIAttribute(Attribute attr, AsmPrinter &printer);
Attribute parseDLTIAttribute(AsmParser &parser, StringRef mnemonic, SMLoc loc);

// Checks a named attribute that is not a field, e.g. `cir.lang`.
LogicalResult verifyNamedAttribute(Operation op, NamedAttribute attr);

// Verifies an operation and everything nested in it.
LogicalResult verify(Operation op);
// Checks what the IR stores redundantly, such as the numbers of uses. An error
// is a bug in the IR library or a value that is used outside of its function,
// and is fatal.
void checkConsistency(Operation module);

// Parses a module. Null after an error, which has been reported.
class Context;
Owning<Module> parseModule(llvm::SourceMgr &sourceMgr, Context *ctx);
Owning<Module> parseModule(StringRef source, Context *ctx);

} // namespace cir

#endif // CLANG_CIR_IR_HOOKS_H
