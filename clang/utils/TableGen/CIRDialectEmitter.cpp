//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generates the C++ of the CIR operations, types, attributes and enums.
//
//===----------------------------------------------------------------------===//

#include "TableGenBackends.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"

using namespace llvm;

//===----------------------------------------------------------------------===//
// Enums
//===----------------------------------------------------------------------===//

namespace {
struct Enum {
  const Record &R;
  StringRef Name, Type;
  std::vector<const Record *> Cases;
  bool IsBits;

  explicit Enum(const Record &R)
      : R(R), Name(R.getValueAsString("className")),
        Type(R.getValueAsString("underlyingType")),
        Cases(R.getValueAsListOfDefs("enumerants")),
        IsBits(R.isSubClassOf("BitEnumBase")) {}
};
} // namespace

static std::string enumerator(const Record *Case) {
  StringRef Symbol = Case->getValueAsString("symbol");
  return ((isDigit(Symbol.front()) ? "_" : "") + Symbol).str();
}

static void emitEnumDecl(const Enum &E, raw_ostream &OS) {
  OS << "// " << E.R.getValueAsString("summary") << "\nenum class " << E.Name
     << " : " << E.Type << " {\n";
  for (const Record *Case : E.Cases)
    OS << "  " << enumerator(Case) << " = " << Case->getValueAsInt("value")
       << ",\n";
  StringRef Ret = E.IsBits ? "std::string" : "llvm::StringRef";
  OS << "};\n"
     << "std::optional<" << E.Name << "> symbolize" << E.Name << "(" << E.Type
     << ");\n"
     << "std::optional<" << E.Name << "> symbolize" << E.Name
     << "(llvm::StringRef);\n"
     << Ret << " stringify" << E.Name << "(" << E.Name << ");\n"
     << "inline " << Ret << " stringifyEnum(" << E.Name
     << " value) { return stringify" << E.Name << "(value); }\n"
     << "template <> inline std::optional<" << E.Name << "> symbolizeEnum<"
     << E.Name << ">(llvm::StringRef str) { return symbolize" << E.Name
     << "(str); }\n"
     << "template <> inline std::optional<" << E.Name << "> symbolizeEnum<"
     << E.Name << ">(uint64_t value) { return symbolize" << E.Name
     << "(value); }\n"
     << "inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os, " << E.Name
     << " value) { return os << stringify" << E.Name << "(value); }\n";
  if (!E.IsBits) {
    int64_t Max = 0;
    for (const Record *Case : E.Cases)
      Max = std::max(Max, Case->getValueAsInt("value"));
    OS << "inline constexpr unsigned getMaxEnumValFor" << E.Name
       << "() { return " << Max << "; }\n\n";
    return;
  }
  for (char Op : {'|', '&', '^'})
    OS << "inline constexpr " << E.Name << " operator" << Op << "(" << E.Name
       << " a, " << E.Name << " b) { return " << E.Name << "(" << E.Type
       << "(a) " << Op << " " << E.Type << "(b)); }\n"
       << "inline constexpr " << E.Name << " &operator" << Op << "=(" << E.Name
       << " &a, " << E.Name << " b) { return a = a " << Op << " b; }\n";
  OS << "inline constexpr " << E.Name << " operator~(" << E.Name
     << " a) { return " << E.Name << "(~" << E.Type << "(a) & "
     << E.R.getValueAsInt("validBits") << "u); }\n"
     << "inline constexpr bool bitEnumContainsAll(" << E.Name << " bits, "
     << E.Name << " bit) { return (bits & bit) == bit; }\n"
     << "inline constexpr bool bitEnumContainsAny(" << E.Name << " bits, "
     << E.Name << " bit) { return " << E.Type << "(bits & bit) != 0; }\n"
     << "inline constexpr " << E.Name << " bitEnumClear(" << E.Name << " bits, "
     << E.Name << " bit) { return bits & ~bit; }\n"
     << "inline constexpr " << E.Name << " bitEnumSet(" << E.Name << " bits, "
     << E.Name
     << " bit, bool value = true) { return value ? bits | bit : "
        "bitEnumClear(bits, bit); }\n\n";
}

static void emitBitEnumDef(const Enum &E, raw_ostream &OS) {
  StringRef Separator = E.R.getValueAsString("separator");
  const Record *None = nullptr;
  std::vector<const Record *> Groups, Bits;
  for (const Record *Case : E.Cases) {
    int64_t Value = Case->getValueAsInt("value");
    if (!Value)
      None = Case;
    else if (Case->isSubClassOf("BitEnumCaseGroup") ||
             Case->isSubClassOf("BitEnumAttrCaseGroup"))
      Groups.push_back(Case);
    else
      Bits.push_back(Case);
  }
  int64_t Valid = E.R.getValueAsInt("validBits");

  OS << "std::string stringify" << E.Name << "(" << E.Name << " value) {\n"
     << "  " << E.Type << " bits = " << E.Type << "(value);\n"
     << "  assert(!(bits & ~" << Valid << "u) && \"invalid bits set\");\n"
     << "  if (!bits)\n    return \""
     << (None ? None->getValueAsString("str") : "") << "\";\n"
     << "  llvm::SmallVector<llvm::StringRef, 4> strs;\n";
  // Primary groups hide the bits they cover, the last declared one first.
  bool Primary = E.R.getValueAsBit("printBitEnumPrimaryGroups");
  auto EmitCase = [&](const Record *Case, bool Clear) {
    int64_t Value = Case->getValueAsInt("value");
    OS << "  if ((bits & " << Value << "u) == " << Value << "u) {\n"
       << "    strs.push_back(\"" << Case->getValueAsString("str") << "\");\n";
    if (Clear)
      OS << "    bits &= ~" << Value << "u;\n";
    OS << "  }\n";
  };
  if (Primary)
    for (const Record *Case : reverse(Groups))
      EmitCase(Case, true);
  for (const Record *Case : E.Cases) {
    if (is_contained(Bits, Case) || (!Primary && is_contained(Groups, Case)))
      EmitCase(Case, false);
  }
  OS << "  return llvm::join(strs, \"" << Separator << "\");\n}\n";

  OS << "std::optional<" << E.Name << "> symbolize" << E.Name
     << "(llvm::StringRef str) {\n";
  if (None)
    OS << "  if (str == \"" << None->getValueAsString("str")
       << "\")\n    return " << E.Name << "::" << enumerator(None) << ";\n";
  StringRef Split = Separator.trim();
  OS << "  llvm::SmallVector<llvm::StringRef, 4> symbols;\n"
     << "  str.split(symbols, "
     << (Split.empty() ? "' ', /*MaxSplit=*/-1, /*KeepEmpty=*/false"
                       : ("\"" + Split + "\"").str())
     << ");\n"
     << "  " << E.Type << " bits = 0;\n"
     << "  for (llvm::StringRef symbol : symbols) {\n"
     << "    auto bit = llvm::StringSwitch<std::optional<" << E.Type
     << ">>(symbol.trim())\n";
  for (const Record *Case : E.Cases)
    if (Case != None)
      OS << "                   .Case(\"" << Case->getValueAsString("str")
         << "\", " << Case->getValueAsInt("value") << ")\n";
  OS << "                   .Default(std::nullopt);\n"
     << "    if (!bit)\n      return std::nullopt;\n    bits |= *bit;\n  }\n"
     << "  return " << E.Name << "(bits);\n}\n"
     << "std::optional<" << E.Name << "> symbolize" << E.Name << "(" << E.Type
     << " value) {\n  if (value & ~" << Valid
     << "u)\n    return std::nullopt;\n  return " << E.Name
     << "(value);\n}\n\n";
}

static void emitEnumDef(const Enum &E, raw_ostream &OS) {
  if (E.IsBits)
    return emitBitEnumDef(E, OS);
  OS << "llvm::StringRef stringify" << E.Name << "(" << E.Name
     << " value) {\n  switch (value) {\n";
  for (const Record *Case : E.Cases)
    OS << "  case " << E.Name << "::" << enumerator(Case) << ":\n    return \""
       << Case->getValueAsString("str") << "\";\n";
  OS << "  }\n  return \"\";\n}\n"
     << "std::optional<" << E.Name << "> symbolize" << E.Name
     << "(llvm::StringRef str) {\n  return llvm::StringSwitch<std::optional<"
     << E.Name << ">>(str)\n";
  for (const Record *Case : E.Cases)
    OS << "      .Case(\"" << Case->getValueAsString("str") << "\", " << E.Name
       << "::" << enumerator(Case) << ")\n";
  OS << "      .Default(std::nullopt);\n}\n"
     << "std::optional<" << E.Name << "> symbolize" << E.Name << "(" << E.Type
     << " value) {\n  switch (value) {\n";
  for (const Record *Case : E.Cases)
    OS << "  case " << Case->getValueAsInt("value") << ":\n";
  OS << "    return " << E.Name
     << "(value);\n  }\n  return std::nullopt;\n}\n\n";
}

void clang::EmitCIREnums(const RecordKeeper &Records, raw_ostream &OS) {
  emitSourceFileHeader("CIR enums", OS, Records);
  auto Enums = Records.getAllDerivedDefinitions("EnumInfo");
  OS << "#ifdef GET_ENUM_DECLS\n#undef GET_ENUM_DECLS\nnamespace cir {\n"
        "template <typename EnumT> std::optional<EnumT> "
        "symbolizeEnum(llvm::StringRef);\n"
        "template <typename EnumT> std::optional<EnumT> "
        "symbolizeEnum(uint64_t);\n\n"
        "// Names of the attributes that are not fields.\n"
        "struct AttrName {\n";
  for (const Record *R : Records.getAllDerivedDefinitions("CIR_NamedAttr"))
    OS << "  static constexpr llvm::StringLiteral "
       << R->getValueAsString("CppName") << " = \""
       << R->getValueAsString("AttrName") << "\";\n";
  OS << "};\n\n";
  for (const Record *R : Enums)
    emitEnumDecl(Enum(*R), OS);
  OS << "} // namespace cir\n#endif\n\n"
        "#ifdef GET_ENUM_DEFS\n#undef GET_ENUM_DEFS\nnamespace cir {\n";
  for (const Record *R : Enums)
    emitEnumDef(Enum(*R), OS);
  OS << "} // namespace cir\n#endif\n";
}
