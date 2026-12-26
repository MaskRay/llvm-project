//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Alias queries on CIR pointers, answered from allocation effects and from the
// byte offset of a pointer within the object it is derived from.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_ANALYSIS_CIRALIASANALYSIS_H
#define CLANG_CIR_DIALECT_ANALYSIS_CIRALIASANALYSIS_H

#include "clang/CIR/IR/DataLayout.h"

namespace cir {

class AliasResult {
public:
  enum Kind {
    // The two locations do not alias at all.
    NoAlias,
    // They may or may not alias. The least precise result.
    MayAlias,
    // They overlap but start at different addresses.
    PartialAlias,
    // They start at the same address.
    MustAlias,
  };

  AliasResult(Kind kind) : kind(kind) {}
  bool operator==(AliasResult other) const { return kind == other.kind; }
  bool operator!=(AliasResult other) const { return kind != other.kind; }

  bool isNo() const { return kind == NoAlias; }
  bool isMay() const { return kind == MayAlias; }
  bool isPartial() const { return kind == PartialAlias; }
  bool isMust() const { return kind == MustAlias; }

  // What holds if either result does. Partial and Must merge to Partial, any
  // other two different results to May.
  AliasResult merge(AliasResult other) const;
  void print(llvm::raw_ostream &os) const;

private:
  Kind kind;
};

// Whether an operation may read (Ref) or write (Mod) a memory location.
class [[nodiscard]] ModRefResult {
  enum Kind { NoModRef = 0, Ref = 1, Mod = 2, ModRef = Ref | Mod };
  Kind kind;
  ModRefResult(int kind) : kind(Kind(kind)) {}

public:
  static ModRefResult getNoModRef() { return NoModRef; }
  static ModRefResult getRef() { return Ref; }
  static ModRefResult getMod() { return Mod; }
  static ModRefResult getModAndRef() { return ModRef; }

  bool operator==(ModRefResult other) const { return kind == other.kind; }
  bool operator!=(ModRefResult other) const { return kind != other.kind; }

  bool isNoModRef() const { return kind == NoModRef; }
  bool isMod() const { return kind & Mod; }
  bool isRef() const { return kind & Ref; }
  bool isModOrRef() const { return kind != NoModRef; }
  bool isModAndRef() const { return kind == ModRef; }

  ModRefResult merge(ModRefResult other) const { return kind | other.kind; }
  void print(llvm::raw_ostream &os) const;
};

inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     AliasResult result) {
  result.print(os);
  return os;
}
inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     ModRefResult result) {
  result.print(os);
  return os;
}

// Stateless apart from the data layout, so the IR may change between queries.
class AliasAnalysis {
public:
  // Answers queries about values in the module that is or encloses `op`.
  explicit AliasAnalysis(Operation op);

  // How the locations at two pointers, as large as their pointee types, alias.
  AliasResult alias(Value lhs, Value rhs);

  // What `op` itself may do to the memory at `location`. Conservatively ModRef
  // if the effects of `op` are not known.
  ModRefResult getModRef(Operation op, Value location);

private:
  const Tables &tables;
  DataLayout dataLayout;
};

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRALIASANALYSIS_H
