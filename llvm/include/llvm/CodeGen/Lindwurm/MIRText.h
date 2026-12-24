//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The text form of MIR, `.mi` files.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_MIRTEXT_H
#define LLVM_CODEGEN_LINDWURM_MIRTEXT_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <memory>
#include <string>

namespace llvm {
class raw_ostream;
}

namespace llvm::lindwurm {

class MIFunction;
class MIModule;
class Operation;
class Target;

// A global, value or slot name as LLVM writes one: quoted, with every byte
// but plain characters escaped, unless it is an identifier of LLVM's.
std::string formatName(StringRef Name);
// Name between quotes unless it is an identifier of MIR's.
std::string quoteName(StringRef Name);
// Name between quotes, with `\\`, `\"`, `\n`, `\r` and `\t` escaped.
std::string quoteString(StringRef Name);

// The FunctionProperty that Keyword spells in a function's header, or 0.
unsigned lookupFunctionProperty(StringRef Keyword);

// Printing numbers the values without names, in the order it shows them.
void printModule(raw_ostream &OS, MIModule &M);
void printFunction(raw_ostream &OS, MIFunction &F);
// One operation as its line is written, without indentation or newline.
void printOperation(raw_ostream &OS, const Operation &Op);

// Errors name the line they are on.
Expected<std::unique_ptr<MIModule>> parseModule(StringRef Text,
                                                const Target &Tgt);

} // namespace llvm::lindwurm

#endif
