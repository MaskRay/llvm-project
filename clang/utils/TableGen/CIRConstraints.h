//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Predicates and constraints of the CIR .td files as C++.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_UTILS_TABLEGEN_CIRCONSTRAINTS_H
#define LLVM_CLANG_UTILS_TABLEGEN_CIRCONSTRAINTS_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/TableGen/Record.h"
#include <string>

namespace clang {

inline std::string replaceAll(std::string Str, llvm::StringRef From,
                              llvm::StringRef To) {
  for (size_t Pos = 0; (Pos = Str.find(From, Pos)) != std::string::npos;
       Pos += To.size())
    Str.replace(Pos, From.size(), To);
  return Str;
}

// The C++ condition of a Pred, with `$_self` and other variables left in.
class CIRPredicateBuilder {
  // The enclosing SubstLeaves, outermost first.
  llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>> Substs;

  std::string substitute(llvm::StringRef Str) const {
    std::string Result = Str.str();
    for (auto [Pattern, Replacement] : llvm::reverse(Substs))
      Result = replaceAll(std::move(Result), Pattern, Replacement);
    return Result;
  }

public:
  std::string build(const llvm::Record &Pred) {
    if (Pred.isSubClassOf("CPred"))
      return "(" + substitute(Pred.getValueAsString("predExpr")) + ")";
    std::vector<const llvm::Record *> Children =
        Pred.getValueAsListOfDefs("children");
    if (Pred.isSubClassOf("SubstLeaves")) {
      Substs.emplace_back(Pred.getValueAsString("pattern"),
                          Pred.getValueAsString("replacement"));
      std::string Result = build(*Children[0]);
      Substs.pop_back();
      return Result;
    }
    if (Pred.isSubClassOf("Concat"))
      return substitute(Pred.getValueAsString("prefix")) + build(*Children[0]) +
             substitute(Pred.getValueAsString("suffix"));
    if (Pred.isSubClassOf("Neg"))
      return "!" + build(*Children[0]);
    bool IsAnd = Pred.isSubClassOf("And");
    if (Children.empty())
      return IsAnd ? "true" : "false";
    std::string Result = "(";
    for (auto [I, Child] : llvm::enumerate(Children))
      Result += (I ? IsAnd ? " && " : " || " : "") + build(*Child);
    return Result + ")";
  }
};

inline bool isAlwaysTrue(const llvm::Record &Pred) {
  if (Pred.isSubClassOf("CPred"))
    return Pred.getValueAsString("predExpr").trim() == "true";
  return Pred.isSubClassOf("And") &&
         llvm::all_of(Pred.getValueAsListOfDefs("children"),
                      [](const llvm::Record *R) { return isAlwaysTrue(*R); });
}

// Whether a Constraint accepts everything, so that no check is needed.
inline bool acceptsAnything(const llvm::Record &Constraint) {
  const llvm::Record *Pred = Constraint.getValueAsOptionalDef("predicate");
  return !Pred || isAlwaysTrue(*Pred);
}

// The condition under which `Self` satisfies a Constraint.
inline std::string getConstraintCondition(const llvm::Record &Constraint,
                                          llvm::StringRef Self) {
  return replaceAll(
      CIRPredicateBuilder().build(*Constraint.getValueAsDef("predicate")),
      "$_self", Self);
}

// What the constraint is, for diagnostics.
inline llvm::StringRef getConstraintSummary(const llvm::Record &Constraint) {
  llvm::StringRef Summary = Constraint.getValueAsString("summary");
  return Summary.empty() ? Constraint.getName() : Summary;
}

inline std::string quote(llvm::StringRef Str) {
  std::string Result = "\"";
  llvm::raw_string_ostream OS(Result);
  llvm::printEscapedString(Str, OS);
  return Result + "\"";
}

} // namespace clang

#endif // LLVM_CLANG_UTILS_TABLEGEN_CIRCONSTRAINTS_H
