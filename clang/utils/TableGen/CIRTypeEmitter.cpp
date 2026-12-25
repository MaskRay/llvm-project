//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generates the CIR type and attribute classes and their interfaces.
//
//===----------------------------------------------------------------------===//

#include "CIRConstraints.h"
#include "CIRFormatLexer.h"
#include "TableGenBackends.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/TableGenBackend.h"

using namespace llvm;
using namespace clang;

//===----------------------------------------------------------------------===//
// Records
//===----------------------------------------------------------------------===//

// The name of a C++ type inside of namespace cir.
static StringRef getLocalName(StringRef Type) {
  Type.consume_front("::");
  Type.consume_front("cir::");
  return Type;
}

static std::vector<const Record *>
getDefsInSourceOrder(const RecordKeeper &Records, StringRef Class) {
  std::vector<const Record *> Defs = Records.getAllDerivedDefinitions(Class);
  llvm::sort(Defs, [](const Record *A, const Record *B) {
    return A->getID() < B->getID();
  });
  return Defs;
}

static StringRef getOptionalString(const Record &R, StringRef Field) {
  return R.getValueAsOptionalString(Field).value_or("");
}

static std::string joinArgs(ArrayRef<std::string> Args) {
  return join(Args, ", ");
}

namespace {
struct Interface {
  const Record &R;
  StringRef Name;
  unsigned Bit;
  std::vector<const Record *> Methods;
};

// The interfaces of the types or of the attributes. Their order gives the bits
// of NodeInfo::interfaces.
class InterfaceList {
  std::vector<Interface> List;

public:
  InterfaceList(const RecordKeeper &Records, bool IsAttr) {
    for (const Record *R : getDefsInSourceOrder(
             Records, IsAttr ? "AttrInterface" : "TypeInterface")) {
      StringRef Name = R->getValueAsString("cppInterfaceName");
      // TypedAttr is a class of its own.
      if (R->isAnonymous() || Name == "TypedAttr")
        continue;
      if (!R->getValueAsListOfDefs("baseInterfaces").empty() ||
          !R->getValueAsString("extraClassOf").empty() ||
          !R->getValueAsString("extraSharedClassDeclaration").empty())
        PrintFatalError(R->getLoc(), "unsupported interface feature");
      unsigned Bit = List.size();
      List.push_back({*R, Name, Bit, R->getValueAsListOfDefs("methods")});
    }
    if (List.size() > 32)
      PrintFatalError("too many interfaces");
  }
  auto begin() const { return List.begin(); }
  auto end() const { return List.end(); }
  const Interface *lookup(StringRef Name) const {
    auto It = find_if(List, [&](const Interface &I) { return I.Name == Name; });
    return It == List.end() ? nullptr : &*It;
  }
};

struct Param {
  StringRef Name, CppType, StorageType, AccessorType;
  StringRef Default, Comparator, Parser, Printer;
  const Record *Constraint = nullptr;
  // The enum that the parameter, or the std::optional, holds.
  const Record *Enum = nullptr;
  bool IsSelfType = false, IsOptionalEnum = false, IsArray = false;

  bool isOptional() const { return !Default.empty(); }
  std::string getter() const {
    return "get" + convertToCamelFromSnakeCase(Name, true);
  }
};

struct InterfaceUse {
  const Interface *I;
  // The methods of the interface that the class gets a declaration for.
  bool Declare;
  std::vector<StringRef> Overridden;
};

// A type or attribute definition.
struct Def {
  const Record &R;
  bool IsAttr;
  StringRef Name, Mnemonic, Base;
  std::optional<StringRef> Format;
  bool HasStorage, HasVerify, HasCustomFormat;
  std::vector<Param> Params;
  std::vector<InterfaceUse> Interfaces;
  std::vector<const Record *> Preds;

  Def(const Record &R, bool IsAttr, const InterfaceList &AllInterfaces,
      const StringMap<const Record *> &Enums);

  bool hasInvariants() const {
    return HasVerify || !Preds.empty() ||
           any_of(Params, [](const Param &P) { return P.Constraint; });
  }
  bool hasSyntax() const { return Format || HasCustomFormat; }
  std::string storage() const { return ("detail::" + Name + "Storage").str(); }
  StringRef root() const { return IsAttr ? "Attribute" : "Type"; }
  // `, type name` or `, name` of each parameter.
  std::string params() const {
    std::string Result;
    for (const Param &P : Params)
      Result += (", " + P.CppType + " " + P.Name).str();
    return Result;
  }
  std::string args() const {
    std::string Result;
    for (const Param &P : Params)
      Result += (", " + P.Name).str();
    return Result;
  }
};
} // namespace

Def::Def(const Record &R, bool IsAttr, const InterfaceList &AllInterfaces,
         const StringMap<const Record *> &Enums)
    : R(R), IsAttr(IsAttr), Name(R.getValueAsString("cppClassName")),
      Mnemonic(R.getValueAsString("mnemonic")),
      Base(getLocalName(R.getValueAsString("cppBaseClassName"))),
      Format(R.getValueAsOptionalString("assemblyFormat")),
      HasStorage(R.getValueAsBit("genStorageClass")),
      HasVerify(R.getValueAsBit("genVerifyDecl")),
      HasCustomFormat(R.getValueAsBit("hasCustomAssemblyFormat")) {
  if (R.getValueAsBit("hasStorageCustomConstructor") ||
      !R.getValueAsBit("genAccessors") || R.getValueAsBit("genMnemonicAlias") ||
      (Format && HasCustomFormat))
    PrintFatalError(R.getLoc(), "unsupported type or attribute feature");

  const DagInit *Dag = R.getValueAsDag("parameters");
  for (unsigned I = 0, E = Dag->getNumArgs(); I != E; ++I) {
    Param P;
    P.Name = Dag->getArgNameStr(I);
    if (const auto *Str = dyn_cast<StringInit>(Dag->getArg(I))) {
      P.CppType = P.StorageType = P.AccessorType = Str->getValue();
    } else {
      const Record &PR = *cast<DefInit>(Dag->getArg(I))->getDef();
      if (PR.isSubClassOf("AttrOrTypeParameter")) {
        P.CppType = PR.getValueAsString("cppType");
        P.StorageType = PR.getValueAsString("cppStorageType");
        P.AccessorType = PR.getValueAsString("cppAccessorType");
        P.Default = PR.getValueAsString("defaultValue");
        P.Comparator = getOptionalString(PR, "comparator");
        P.Parser = getOptionalString(PR, "parser");
        P.Printer = getOptionalString(PR, "printer");
        P.IsSelfType = PR.isSubClassOf("AttributeSelfTypeParameter");
        P.IsArray = PR.isSubClassOf("ArrayRefParameter") ||
                    PR.isSubClassOf("OptionalArrayRefParameter");
        if (PR.getValueAsString("convertFromStorage") != "$_self")
          PrintFatalError(PR.getLoc(), "unsupported convertFromStorage");
      } else {
        P.CppType = PR.getValueAsString("cppType").trim();
        P.StorageType = P.AccessorType = P.CppType;
        P.Default = getOptionalString(PR, "defaultValue");
        if (!acceptsAnything(PR))
          P.Constraint = &PR;
      }
    }
    StringRef Type = P.StorageType;
    if (Type.consume_front("std::optional<") && Type.consume_back(">"))
      P.IsOptionalEnum = true;
    P.Enum = Enums.lookup(getLocalName(Type));
    P.IsOptionalEnum &= P.Enum != nullptr;
    Params.push_back(P);
  }

  for (const Record *T : R.getValueAsListOfDefs("traits")) {
    if (T->isSubClassOf("PredTrait")) {
      Preds.push_back(T);
      continue;
    }
    if (!T->isSubClassOf("Interface")) {
      // Storages have a mutate() if they need one.
      if (T->getValueAsString("trait") != "IsMutable")
        PrintFatalError(R.getLoc(), "unsupported trait " + T->getName());
      continue;
    }
    StringRef Interface = T->getValueAsString("cppInterfaceName");
    if (Interface == "TypedAttr") {
      Base = "TypedAttr";
      continue;
    }
    InterfaceUse Use;
    Use.I = AllInterfaces.lookup(Interface);
    if (!Use.I)
      PrintFatalError(R.getLoc(), "unknown interface " + Interface);
    Use.Declare = T->isSubClassOf("DeclareInterfaceMethods");
    if (Use.Declare)
      Use.Overridden = T->getValueAsListOfStrings("alwaysOverriddenMethods");
    Interfaces.push_back(std::move(Use));
  }
}

static StringMap<const Record *> getEnums(const RecordKeeper &Records) {
  StringMap<const Record *> Enums;
  for (const Record *R : Records.getAllDerivedDefinitions("EnumInfo"))
    Enums[R->getValueAsString("className")] = R;
  return Enums;
}

static std::vector<Def> getDefs(const RecordKeeper &Records, bool IsAttr,
                                const InterfaceList &Interfaces) {
  StringMap<const Record *> Enums = getEnums(Records);
  std::vector<Def> Defs;
  for (const Record *R :
       getDefsInSourceOrder(Records, IsAttr ? "AttrDef" : "TypeDef"))
    Defs.emplace_back(*R, IsAttr, Interfaces, Enums);
  return Defs;
}

//===----------------------------------------------------------------------===//
// Assembly formats
//===----------------------------------------------------------------------===//

namespace {
struct Element {
  enum Kind { Literal, Space, Variable, Struct, Custom, Optional } K;
  // The literal, the space or the name of the custom directive.
  StringRef Text;
  const Param *P = nullptr;
  bool IsQualified = false, IsRef = false;
  // The arguments, or the elements of the optional group.
  std::vector<Element> Args;
  std::vector<Element> Else;
  // The parameter whose presence decides on the optional group. If inverted,
  // the group is there if the parameter is not.
  const Param *Anchor = nullptr;
  bool IsInverted = false;

  explicit Element(Kind K, StringRef Text = {}) : K(K), Text(Text) {}
};

class FormatParser {
  const Def &D;
  CIRFormatLexer Lex;
  SmallPtrSet<const Param *, 8> Seen;

public:
  explicit FormatParser(const Def &D) : D(D), Lex(*D.Format, D.R.getLoc()) {}

  std::vector<Element> parse() {
    std::vector<Element> Elements;
    while (Lex.peek().K != CIRFormatLexer::End)
      Elements.push_back(parseElement(nullptr));
    for (const Param &P : D.Params)
      if (!P.isOptional() && !P.IsSelfType && !Seen.contains(&P))
        PrintFatalError(D.R.getLoc(), "assembly format lacks '" + P.Name + "'");
    return Elements;
  }

private:
  Element parseVariable(bool IsRef = false) {
    if (Lex.peek().K != CIRFormatLexer::Variable)
      Lex.error("expected a parameter");
    StringRef Name = Lex.next().Text;
    auto It = find_if(D.Params, [&](const Param &P) { return P.Name == Name; });
    if (It == D.Params.end())
      Lex.error("unknown parameter '" + Name + "'");
    if (!IsRef && (It->IsSelfType || !Seen.insert(&*It).second))
      Lex.error("parameter '" + Name + "' cannot be here");
    Element E(Element::Variable);
    E.P = &*It;
    E.IsRef = IsRef;
    return E;
  }
  Element parseMaybeQualified() {
    bool IsQualified = Lex.peek().K == CIRFormatLexer::Keyword &&
                       Lex.peek().Text == "qualified";
    if (IsQualified) {
      Lex.next();
      Lex.expect('(');
    }
    Element E = parseVariable();
    E.IsQualified = IsQualified;
    if (IsQualified)
      Lex.expect(')');
    return E;
  }

  // `Anchor` is set to an anchored element.
  Element parseElement(Element *Anchor) {
    const CIRFormatLexer::Token Tok = Lex.peek();
    if (Tok.K == CIRFormatLexer::Literal) {
      Lex.next();
      return Element(Tok.Text.trim().empty() ? Element::Space
                                             : Element::Literal,
                     Tok.Text);
    }
    if (Tok.is('('))
      return parseOptionalGroup();
    Element E(Element::Struct);
    if (Tok.K == CIRFormatLexer::Keyword && Tok.Text == "struct") {
      Lex.next();
      Lex.expect('(');
      if (Lex.peek().Text == "params") {
        Lex.next();
        for (const Param &P : D.Params) {
          Seen.insert(&P);
          E.Args.emplace_back(Element::Variable);
          E.Args.back().P = &P;
        }
      } else {
        do
          E.Args.push_back(parseMaybeQualified());
        while (Lex.consume(','));
      }
      Lex.expect(')');
      for (const Element &Arg : ArrayRef(E.Args).drop_back())
        if (Arg.P->IsArray ||
            (Arg.P->Enum && Arg.P->Enum->isSubClassOf("BitEnumBase")))
          Lex.error("unsupported struct member '" + Arg.P->Name + "'");
    } else if (Tok.K == CIRFormatLexer::Keyword && Tok.Text == "custom") {
      Lex.next();
      Lex.expect('<');
      E = Element(Element::Custom, Lex.next().Text);
      Lex.expect('>');
      Lex.expect('(');
      do {
        bool IsRef =
            Lex.peek().K == CIRFormatLexer::Keyword && Lex.peek().Text == "ref";
        if (IsRef) {
          Lex.next();
          Lex.expect('(');
        }
        E.Args.push_back(parseVariable(IsRef));
        if (IsRef)
          Lex.expect(')');
      } while (Lex.consume(','));
      Lex.expect(')');
    } else {
      E = parseMaybeQualified();
    }
    if (Lex.consume('^')) {
      if (!Anchor || Anchor->Anchor || E.K == Element::Struct)
        Lex.error("unsupported anchor");
      Anchor->Anchor = E.K == Element::Variable ? E.P : E.Args[0].P;
      if (!Anchor->Anchor->isOptional())
        Lex.error("the anchor must be an optional parameter");
    }
    return E;
  }

  Element parseOptionalGroup() {
    Element E(Element::Optional);
    Lex.expect('(');
    while (!Lex.consume(')'))
      E.Args.push_back(parseElement(&E));
    if (Lex.consume(':')) {
      E.IsInverted = !E.Anchor;
      Lex.expect('(');
      while (!Lex.consume(')'))
        E.Else.push_back(parseElement(&E));
    }
    Lex.expect('?');
    if (!E.Anchor)
      Lex.error("optional group lacks an anchor");
    return E;
  }
};

// Writes the lines of a function body.
class Body {
  raw_ostream &OS;
  unsigned Indent = 2;

public:
  explicit Body(raw_ostream &OS) : OS(OS) {}
  void line(const Twine &Line) { OS.indent(Indent) << Line << '\n'; }
  void open(const Twine &Line) {
    line(Line + " {");
    Indent += 2;
  }
  void close(const Twine &Line = "}") {
    Indent -= 2;
    line(Line);
  }
  void reopen(const Twine &Line) {
    close("} " + Line + " {");
    Indent += 2;
  }
};
} // namespace

static bool isPunctuation(StringRef Literal) {
  return Literal[0] != '_' && !isAlpha(Literal[0]);
}

// Whether the enumerators have to be quoted, as in "std::find".
static bool needsQuotes(const Record &Enum) {
  return any_of(Enum.getValueAsListOfDefs("enumerants"), [](const Record *C) {
    StringRef Str = C->getValueAsString("str");
    return isPunctuation(Str) || !all_of(Str, [](char C) {
             return isAlnum(C) || C == '_' || C == '$' || C == '.';
           });
  });
}

namespace {
class PrinterEmitter {
  Body &B;
  bool NeedSpace = false, AfterPunctuation = true;

  // The condition under which an optional parameter is printed.
  static std::string isPresent(const Param &P) {
    std::string Self = P.getter() + "()";
    std::string Default = replaceAll(P.Default.str(), "$_ctxt", "getContext()");
    if (P.Comparator.empty())
      return "!(" + Self + " == " + Default + ")";
    return "!(" +
           replaceAll(replaceAll(P.Comparator.str(), "$_lhs", Self), "$_rhs",
                      Default) +
           ")";
  }

  void emitSpace() {
    if (NeedSpace || !AfterPunctuation)
      B.line("printer << ' ';");
    NeedSpace = true;
    AfterPunctuation = false;
  }

  void emitVariable(const Element &E, bool Guard) {
    const Param &P = *E.P;
    std::string Self = P.getter() + "()";
    if (Guard)
      B.open("if (" + isPresent(P) + ")");
    emitSpace();
    if (E.IsQualified)
      B.line("printer << " + Self + ";");
    else if (!P.Printer.empty())
      B.line(StringRef(
                 replaceAll(replaceAll(P.Printer.str(), "$_printer", "printer"),
                            "$_self", Self))
                 .trim()
                 .rtrim(';') +
             ";");
    else if (P.Enum && needsQuotes(*P.Enum))
      B.line("printer.printKeywordOrString(stringifyEnum(" + Self + "));");
    else
      B.line("printer.printStrippedAttrOrType(" + Self + ");");
    if (Guard)
      B.close();
  }

  void emitStruct(const Element &E) {
    if (NeedSpace || !AfterPunctuation)
      PrintFatalError("a struct has to follow punctuation");
    B.line("const char *separator = \"\";");
    for (const Element &Arg : E.Args) {
      if (Arg.P->isOptional())
        B.open("if (" + isPresent(*Arg.P) + ")");
      B.line("printer << separator << \"" + Arg.P->Name + " = \";");
      NeedSpace = false;
      AfterPunctuation = true;
      emitVariable(Arg, /*Guard=*/false);
      B.line("separator = \", \";");
      if (Arg.P->isOptional())
        B.close();
    }
  }

public:
  explicit PrinterEmitter(Body &B) : B(B) {}

  void emit(ArrayRef<Element> Elements) {
    for (const Element &E : Elements)
      emit(E);
  }
  void emit(const Element &E) {
    switch (E.K) {
    case Element::Literal: {
      bool Space =
          NeedSpace && ((E.Text.size() != 1 && E.Text != "->") ||
                        !StringRef(AfterPunctuation ? ">)}]," : "<>(){}[],")
                             .contains(E.Text[0]));
      B.line("printer << \"" + Twine(Space ? " " : "") + E.Text + "\";");
      NeedSpace = E.Text.size() != 1 || !StringRef("<({[").contains(E.Text[0]);
      AfterPunctuation = isPunctuation(E.Text);
      return;
    }
    case Element::Space:
      if (E.Text.empty())
        AfterPunctuation = true;
      else
        B.line("printer << \"" + E.Text + "\";");
      NeedSpace = false;
      return;
    case Element::Variable:
      return emitVariable(E, E.P->isOptional());
    case Element::Struct:
      return emitStruct(E);
    case Element::Custom: {
      emitSpace();
      std::string Args = "printer";
      for (const Element &Arg : E.Args)
        Args += ", " + Arg.P->getter() + "()";
      B.line("print" + E.Text + "(" + Args + ");");
      return;
    }
    case Element::Optional: {
      B.open("if (" + Twine(E.IsInverted ? "!" : "") +
             (E.IsInverted ? "(" + isPresent(*E.Anchor) + ")"
                           : isPresent(*E.Anchor)) +
             ")");
      bool OldSpace = NeedSpace, OldPunctuation = AfterPunctuation;
      // The anchor's own guard would repeat this one.
      for (const Element &Arg : E.Args)
        if (Arg.K == Element::Variable && Arg.P == E.Anchor)
          emitVariable(Arg, /*Guard=*/false);
        else
          emit(Arg);
      NeedSpace = OldSpace;
      AfterPunctuation = OldPunctuation;
      if (!E.Else.empty()) {
        B.reopen("else");
        for (const Element &Arg : E.Else)
          if (Arg.K == Element::Variable && Arg.P == E.Anchor)
            emitVariable(Arg, /*Guard=*/false);
          else
            emit(Arg);
      }
      B.close();
      return;
    }
    }
  }
};

class ParserEmitter {
  const Def &D;
  Body &B;

  static std::string getLiteralParser(StringRef Literal, StringRef Optional) {
    std::string Call = ("parser.parse" + Optional).str();
    if (!isPunctuation(Literal))
      return Call + "Keyword(\"" + Literal.str() + "\")";
    StringRef Name = StringSwitch<StringRef>(Literal)
                         .Case("->", "Arrow")
                         .Case(":", "Colon")
                         .Case(",", "Comma")
                         .Case("=", "Equal")
                         .Case("<", "Less")
                         .Case(">", "Greater")
                         .Case("{", "LBrace")
                         .Case("}", "RBrace")
                         .Case("(", "LParen")
                         .Case(")", "RParen")
                         .Case("[", "LSquare")
                         .Case("]", "RSquare")
                         .Case("?", "Question")
                         .Case("+", "Plus")
                         .Case("-", "Minus")
                         .Case("*", "Star")
                         .Case("...", "Ellipsis")
                         .Default("");
    if (Name.empty())
      PrintFatalError("unsupported literal '" + Literal + "'");
    return Call + Name.str() + "()";
  }
  void emitLiteral(StringRef Literal) {
    B.line("if (failed(" + getLiteralParser(Literal, "") + "))");
    B.line("  return {};");
  }

  std::string getVariableParser(const Param &P) {
    if (!P.Parser.empty())
      return StringRef(
                 replaceAll(replaceAll(P.Parser.str(), "$_parser", "parser"),
                            "$_ctxt", "parser.getContext()"))
          .trim()
          .str();
    if (!P.Enum)
      return ("FieldParser<" + P.StorageType + ">::parse(parser)").str();
    // Names what was expected, unlike the FieldParser of enums.
    StringRef Name = P.Enum->getValueAsString("className");
    std::string Result =
        ("detail::parse" + Twine(P.IsOptionalEnum ? "Optional" : "") + "Enum<" +
         Name + ">(parser, " + Name + "Info, " +
         quote(P.Enum->getValueAsString("summary")))
            .str();
    if (P.Enum->isSubClassOf("BitEnumBase")) {
      StringRef Separator = P.Enum->getValueAsString("separator").trim();
      if (P.IsOptionalEnum || (Separator != "," && Separator != "|"))
        PrintFatalError(D.R.getLoc(), "unsupported bit enum parameter");
      Result += Separator == "," ? ", &AsmParser::parseOptionalComma"
                                 : ", &AsmParser::parseOptionalVerticalBar";
    }
    return Result + ")";
  }

  void emitVariable(const Param &P) {
    std::string Result = ("_" + P.Name).str();
    B.line(Result + " = " + getVariableParser(P) + ";");
    B.open("if (failed(" + Result + "))");
    B.line("parser.emitError(parser.getCurrentLocation(), \"failed to parse " +
           D.R.getName() + " parameter '" + P.Name + "' which is to be a `" +
           P.CppType + "`\");");
    B.line("return {};");
    B.close();
  }

  void emitStruct(const Element &E) {
    size_t NumOptional =
        count_if(E.Args, [](const Element &A) { return A.P->isOptional(); });
    B.open("");
    for (const Element &Arg : E.Args)
      B.line("bool seen_" + Arg.P->Name + " = false;");
    B.open("auto parseMember = [&](StringRef key) -> bool");
    B.line("if (failed(parser.parseEqual()))");
    B.line("  return false;");
    for (const auto &[I, Arg] : enumerate(E.Args)) {
      std::string Cond =
          ("if (!seen_" + Arg.P->Name + " && key == \"" + Arg.P->Name + "\")")
              .str();
      if (I)
        B.reopen("else " + Cond);
      else
        B.open(Cond);
      B.line("seen_" + Arg.P->Name + " = true;");
      emitVariable(*Arg.P);
    }
    B.reopen("else");
    B.line("parser.emitError(parser.getCurrentLocation(), \"duplicate or "
           "unknown struct parameter name: \") << key;");
    B.line("return false;");
    B.close();
    B.line("return true;");
    B.close("};");

    if (NumOptional == E.Args.size()) {
      B.line("StringRef key;");
      B.open("if (succeeded(parser.parseOptionalKeyword(&key)))");
      B.line("if (!parseMember(key))");
      B.line("  return {};");
      B.open("while (succeeded(parser.parseOptionalComma()))");
    } else if (NumOptional) {
      B.open("do");
    } else {
      B.open("for (unsigned i = 0; i != " + Twine(E.Args.size()) + "; ++i)");
      B.line("if (i && failed(parser.parseComma()))");
      B.line("  return {};");
    }
    if (NumOptional != E.Args.size())
      B.line("StringRef key;");
    B.open("if (failed(parser.parseKeyword(&key)))");
    B.line("parser.emitError(parser.getCurrentLocation(), \"expected a "
           "parameter name in struct\");");
    B.line("return {};");
    B.close();
    B.line("if (!parseMember(key))");
    B.line("  return {};");
    if (NumOptional && NumOptional != E.Args.size()) {
      B.close("} while (succeeded(parser.parseOptionalComma()));");
      for (const Element &Arg : E.Args) {
        if (Arg.P->isOptional())
          continue;
        B.open("if (!seen_" + Arg.P->Name + ")");
        B.line("parser.emitError(parser.getCurrentLocation(), \"struct is "
               "missing required parameter: \") << \"" +
               Arg.P->Name + "\";");
        B.line("return {};");
        B.close();
      }
    } else {
      B.close();
      if (NumOptional)
        B.close();
    }
    B.close();
  }

  void emitCustom(const Element &E) {
    B.open("");
    B.line("[[maybe_unused]] SMLoc customLoc = parser.getCurrentLocation();");
    std::string Args = "parser";
    for (const Element &Arg : E.Args)
      Args += Arg.IsRef ? (", *_" + Arg.P->Name).str()
                        : (", detail::bindParam(_" + Arg.P->Name + ")").str();
    B.line("if (failed(parse" + E.Text + "(" + Args + ")))");
    B.line("  return {};");
    for (const Element &Arg : E.Args) {
      if (Arg.IsRef || Arg.P->isOptional())
        continue;
      B.open("if (failed(_" + Arg.P->Name + "))");
      B.line("parser.emitError(customLoc, \"custom parser failed to parse "
             "parameter '" +
             Arg.P->Name + "'\");");
      B.line("return {};");
      B.close();
    }
    B.close();
  }

  void emitOptional(const Element &E) {
    ArrayRef<Element> Then = E.Args;
    while (Then[0].K == Element::Space)
      Then = Then.drop_front();
    bool IsLiteral = Then[0].K == Element::Literal;
    std::string Present;
    if (IsLiteral) {
      Present = "succeeded(" + getLiteralParser(Then[0].Text, "Optional") + ")";
    } else if (Then[0].K == Element::Variable) {
      const Param &P = *Then[0].P;
      emitVariable(P);
      Present = ("*_" + P.Name).str();
    } else {
      PrintFatalError(D.R.getLoc(), "unsupported start of an optional group");
    }
    Then = Then.drop_front();
    if (Then.empty() && E.Else.empty()) {
      if (IsLiteral)
        B.line("(void)" + Present + ";");
      return;
    }
    B.open("if (" + Present + ")");
    emit(Then);
    if (!E.Else.empty()) {
      B.reopen("else");
      emit(E.Else);
    }
    B.close();
  }

public:
  ParserEmitter(const Def &D, Body &B) : D(D), B(B) {}

  void emit(ArrayRef<Element> Elements) {
    for (const Element &E : Elements)
      emit(E);
  }
  void emit(const Element &E) {
    switch (E.K) {
    case Element::Literal:
      return emitLiteral(E.Text);
    case Element::Space:
      return;
    case Element::Variable:
      return emitVariable(*E.P);
    case Element::Struct:
      return emitStruct(E);
    case Element::Custom:
      return emitCustom(E);
    case Element::Optional:
      return emitOptional(E);
    }
  }
};
} // namespace

static void emitParser(const Def &D, ArrayRef<Element> Elements,
                       raw_ostream &OS) {
  OS << D.root() << " " << D.Name << "::parse(AsmParser &parser"
     << (D.IsAttr ? ", Type type" : "") << ") {\n";
  Body B(OS);
  B.line("[[maybe_unused]] SMLoc loc = parser.getCurrentLocation();");
  for (const Param &P : D.Params) {
    B.line("FailureOr<" + P.StorageType + "> _" + P.Name + ";");
    if (!P.IsSelfType)
      continue;
    B.open("if (type)");
    B.open("if (auto t = llvm::dyn_cast<" + P.StorageType + ">(type))");
    B.line("_" + P.Name + " = t;");
    B.reopen("else");
    B.line("parser.emitError(loc, \"invalid kind of type specified\");");
    B.line("return {};");
    B.close();
    if (!P.isOptional()) {
      B.reopen("else");
      B.line("parser.emitError(loc, \"expected a trailing type\");");
      B.line("return {};");
    }
    B.close();
  }
  ParserEmitter(D, B).emit(Elements);

  std::string Args;
  for (const Param &P : D.Params)
    Args += ", " + (P.isOptional() ? ("_" + P.Name + ".value_or(").str() +
                                         replaceAll(P.Default.str(), "$_ctxt",
                                                    "parser.getContext()") +
                                         ")"
                                   : ("*_" + P.Name).str());
  B.line("return " +
         (D.hasInvariants() ? "parser.getChecked<" + D.Name + ">(loc, "
                            : D.Name + "::get(") +
         "parser.getContext()" + Args + ");");
  OS << "}\n";
}

//===----------------------------------------------------------------------===//
// Classes
//===----------------------------------------------------------------------===//

static std::string getSignature(const Record &Method, StringRef Class) {
  std::vector<std::string> Args;
  const DagInit *Dag = Method.getValueAsDag("arguments");
  for (unsigned I = 0, E = Dag->getNumArgs(); I != E; ++I)
    Args.push_back((cast<StringInit>(Dag->getArg(I))->getValue() + " " +
                    Dag->getArgNameStr(I))
                       .str());
  return (Method.getValueAsString("returnType") + " " + Class +
          Method.getValueAsString("name") + "(" + joinArgs(Args) + ") const")
      .str();
}

// The default body with `$_type` or `$_attr` replaced.
static std::string getDefaultBody(const Record &Method) {
  std::string Default = Method.getValueAsString("defaultBody").trim().str();
  return replaceAll(replaceAll(std::move(Default), "$_type", "(*this)"),
                    "$_attr", "(*this)");
}

static bool usesDefault(const Record &Method, const InterfaceUse &Use) {
  return !Method.getValueAsString("defaultBody").trim().empty() &&
         !is_contained(Use.Overridden, Method.getValueAsString("name"));
}

namespace {
struct Builder {
  // With and without the default arguments.
  std::string DeclParams, DefParams;
  // Empty if the function is defined by hand.
  StringRef Body;
  // The arguments of the function that calls getNode, if there is no body.
  std::string Args;
  bool HasContext;
};
} // namespace

static std::vector<Builder> getBuilders(const Def &D) {
  std::vector<Builder> Builders;
  if (!D.R.getValueAsBit("skipDefaultBuilders"))
    Builders.push_back({D.params(), D.params(), "", D.args(), true});
  std::vector<const Record *> Records;
  if (!D.R.isValueUnset("builders"))
    Records = D.R.getValueAsListOfDefs("builders");
  for (const Record *R : Records) {
    if (!R->getValueAsString("returnType").empty())
      PrintFatalError(D.R.getLoc(), "unsupported builder return type");
    Builder B{"", "", R->getValueAsString("body"), "",
              !R->getValueAsBit("hasInferredContextParam")};
    const DagInit *Dag = R->getValueAsDag("dagParams");
    for (unsigned I = 0, E = Dag->getNumArgs(); I != E; ++I) {
      StringRef Type, Default;
      if (const auto *Str = dyn_cast<StringInit>(Dag->getArg(I))) {
        Type = Str->getValue();
      } else {
        const Record *Arg = cast<DefInit>(Dag->getArg(I))->getDef();
        Type = Arg->getValueAsString("type");
        Default = Arg->getValueAsString("defaultValue");
      }
      std::string P = (", " + Type + " " + Dag->getArgNameStr(I)).str();
      B.DefParams += P;
      B.DeclParams += P;
      if (!Default.empty())
        B.DeclParams += " = " + Default.str();
    }
    Builders.push_back(std::move(B));
  }
  return Builders;
}

constexpr StringLiteral EmitErrorParam =
    "function_ref<InFlightDiagnostic()> emitError";

static StringRef dropComma(StringRef Params) {
  Params.consume_front(", ");
  return Params;
}

static void emitClassDecl(const Def &D, raw_ostream &OS) {
  OS << "class " << D.Name << " : public detail::StorageUser<" << D.Name << ", "
     << D.Base << ", " << D.storage() << "> {\npublic:\n"
     << "  using Base::Base;\n"
        "  static const NodeInfo info;\n"
        "  static constexpr uint32_t interfaceMask = 0";
  for (const InterfaceUse &Use : D.Interfaces)
    OS << " | " << (1u << Use.I->Bit) << "u";
  OS << ";\n  static constexpr StringLiteral getMnemonic() { return \""
     << D.Mnemonic << "\"; }\n";
  StringRef Extra = D.R.getValueAsString("extraClassDeclaration").trim();
  if (!Extra.empty())
    OS << "\n    " << Extra << "\npublic:\n";

  for (const Builder &B : getBuilders(D)) {
    std::string Params =
        (B.HasContext ? "Context *context" : "") + B.DeclParams;
    OS << "  static " << D.Name << " get(" << dropComma(Params) << ");\n";
    if (D.hasInvariants())
      OS << "  static " << D.Name << " getChecked(" << EmitErrorParam << ", "
         << dropComma(Params) << ");\n";
  }
  if (D.HasVerify)
    OS << "  static LogicalResult verify(" << EmitErrorParam << D.params()
       << ");\n";
  if (D.hasInvariants())
    OS << "  static LogicalResult verifyInvariants(" << EmitErrorParam
       << D.params() << ");\n";
  if (D.hasSyntax())
    OS << "  static " << D.root() << " parse(AsmParser &parser"
       << (D.IsAttr ? ", Type type" : "")
       << ");\n  void print(AsmPrinter &printer) const;\n";
  for (const Param &P : D.Params)
    OS << "  " << P.AccessorType << " " << P.getter() << "() const;\n";
  for (const InterfaceUse &Use : D.Interfaces)
    if (Use.Declare)
      for (const Record *M : Use.I->Methods)
        OS << "  " << getSignature(*M, "") << ";\n";
  OS << "};\n\n";
}

static void emitVerifier(const Def &D, raw_ostream &OS) {
  OS << "LogicalResult " << D.Name << "::verifyInvariants(" << EmitErrorParam
     << D.params() << ") {\n";
  for (const Param &P : D.Params)
    if (P.Constraint)
      OS << "  if (!(" << getConstraintCondition(*P.Constraint, P.Name)
         << "))\n    return emitError() << "
         << quote(("failed to verify '" + P.Name +
                   "': " + getConstraintSummary(*P.Constraint))
                      .str())
         << ";\n";
  auto Substitute = [&](std::string Str) {
    for (const Param &P : D.Params)
      Str = replaceAll(std::move(Str), ("$" + P.Name).str(), P.Name);
    return Str;
  };
  for (const Record *Pred : D.Preds)
    OS << "  if (!"
       << Substitute(
              CIRPredicateBuilder().build(*Pred->getValueAsDef("predicate")))
       << ")\n    return emitError() << "
       << quote(Substitute("failed to verify that " +
                           Pred->getValueAsString("summary").str()))
       << ";\n";
  OS << "  return " << (D.HasVerify ? "verify(emitError" : "success(")
     << (D.HasVerify ? D.args() : "") << ");\n}\n";
}

static void emitClassDef(const Def &D, raw_ostream &OS) {
  OS << "//===--- " << D.Name << " ---===//\n\n";
  if (D.HasStorage) {
    OS << "struct " << D.storage() << "\n    : detail::ParamStorage<" << D.Name
       << "Storage, " << D.root() << "Storage";
    for (const Param &P : D.Params)
      OS << ", " << P.CppType;
    OS << "> {\n  using ParamStorage::ParamStorage;\n};\n";
    for (const auto &[I, P] : enumerate(D.Params))
      OS << P.AccessorType << " " << D.Name << "::" << P.getter()
         << "() const { return std::get<" << I << ">(getStorage()->key); }\n";
  }

  for (const Builder &B : getBuilders(D)) {
    std::string Params = (B.HasContext ? "Context *context" : "") + B.DefParams;
    if (B.Body.trim().empty() && B.Args.empty() && !B.DefParams.empty())
      continue;
    auto Emit = [&](bool IsChecked) {
      std::string Get = "detail::getNode<" + D.Name.str() + ">(";
      if (IsChecked)
        Get = "detail::getNodeChecked<" + D.Name.str() + ">(emitError, ";
      OS << D.Name << " " << D.Name << "::get"
         << (IsChecked ? "Checked(" + EmitErrorParam.str() + ", " : "(")
         << dropComma(Params) << ") {\n  ";
      if (B.Body.trim().empty())
        OS << "return " << Get << "context" << B.Args << ");";
      else
        OS << StringRef(replaceAll(replaceAll(B.Body.str(), "$_get(", Get),
                                   "$_ctxt", "context"))
                  .trim();
      OS << "\n}\n";
    };
    Emit(false);
    if (D.hasInvariants())
      Emit(true);
  }
  if (D.hasInvariants())
    emitVerifier(D, OS);

  for (const InterfaceUse &Use : D.Interfaces)
    if (Use.Declare)
      for (const Record *M : Use.I->Methods)
        if (usesDefault(*M, Use))
          OS << getSignature(*M, (D.Name + "::").str()) << " {\n  "
             << getDefaultBody(*M) << "\n}\n";

  StringRef Mnemonic = D.Mnemonic, Space;
  if (D.Format) {
    std::vector<Element> Elements = FormatParser(D).parse();
    // Only punctuation can follow the mnemonic directly.
    if (!Elements.empty() &&
        (Elements[0].K != Element::Literal || !isPunctuation(Elements[0].Text)))
      Space = " ";
    emitParser(D, Elements, OS);
    OS << "void " << D.Name << "::print(AsmPrinter &printer) const {\n";
    Body B(OS);
    PrinterEmitter(B).emit(Elements);
    OS << "}\n";
  }
  OS << "const NodeInfo " << D.Name << "::info = detail::makeNodeInfo<"
     << D.Name << ">(\"" << Mnemonic << Space << "\", unsigned("
     << (D.IsAttr ? "AttrKind" : "TypeKind") << "::" << D.Name << "));\n";

  StringRef Extra = D.R.getValueAsString("extraClassDefinition").trim();
  if (!Extra.empty())
    OS << replaceAll(Extra.str(), "$cppClass", D.Name) << "\n";
  OS << "\n";
}

// The function that maps a mnemonic to a class.
static void emitDispatcher(ArrayRef<Def> Defs, bool IsAttr, raw_ostream &OS) {
  StringRef Root = IsAttr ? "Attribute" : "Type";
  OS << Root << " parseCIR" << Root
     << "(AsmParser &parser, StringRef mnemonic, SMLoc loc"
     << (IsAttr ? ", Type type" : "") << ") {\n  using Fn = " << Root
     << " (*)(AsmParser &" << (IsAttr ? ", Type" : "")
     << ");\n  Fn fn = llvm::StringSwitch<Fn>(mnemonic)\n";
  for (const Def &D : Defs) {
    OS << "    .Case(\"" << D.Mnemonic << "\", ";
    if (D.hasSyntax())
      OS << D.Name << "::parse)\n";
    else
      OS << "[](AsmParser &parser" << (IsAttr ? ", Type" : "") << ") -> "
         << Root << " { return " << D.Name
         << "::get(parser.getContext()); })\n";
  }
  OS << "    .Default(nullptr);\n"
        "  if (fn)\n    return fn(parser"
     << (IsAttr ? ", type" : "") << ");\n";
  if (IsAttr)
    OS << "  parser.emitError(loc) << \"unknown attribute `\" << mnemonic\n"
          "                        << \"` in dialect `cir`\";\n";
  else
    OS << "  parser.emitError(loc) << \"unknown CIR type: \" << mnemonic;\n";
  OS << "  return {};\n}\n";
}

static void emitSection(raw_ostream &OS, StringRef Macro,
                        function_ref<void()> Emit) {
  OS << "#ifdef " << Macro << "\n#undef " << Macro << "\nnamespace cir {\n";
  Emit();
  OS << "} // namespace cir\n#endif // " << Macro << "\n\n";
}

static void emitClasses(const RecordKeeper &Records, bool IsAttr,
                        raw_ostream &OS, function_ref<void()> ExtraDecls,
                        function_ref<void()> ExtraDefs) {
  InterfaceList Interfaces(Records, IsAttr);
  std::vector<Def> Defs = getDefs(Records, IsAttr, Interfaces);
  std::string Prefix = IsAttr ? "GET_ATTR_" : "GET_TYPE_";
  emitSection(OS, Prefix + "KINDS", [&] {
    OS << "enum class " << (IsAttr ? "AttrKind" : "TypeKind")
       << " : unsigned {\n  FirstKind = unsigned(BuiltinKind::NumKinds),\n";
    for (const auto &[I, D] : enumerate(Defs))
      OS << "  " << D.Name << (I ? "" : " = FirstKind") << ",\n";
    OS << "};\n";
  });
  emitSection(OS, Prefix + "DECLS", [&] {
    OS << "namespace detail {\n";
    for (const Def &D : Defs)
      OS << "struct " << D.Name << "Storage;\n";
    OS << "} // namespace detail\n";
    for (const Def &D : Defs)
      OS << "class " << D.Name << ";\n";
    OS << "\n";
    ExtraDecls();
    for (const Def &D : Defs)
      emitClassDecl(D, OS);
  });
  emitSection(OS, Prefix + "DEFS", [&] {
    ExtraDefs();
    for (const Def &D : Defs)
      emitClassDef(D, OS);
    emitDispatcher(Defs, IsAttr, OS);
  });
}

//===----------------------------------------------------------------------===//
// Backends
//===----------------------------------------------------------------------===//

void clang::EmitCIRTypes(const RecordKeeper &Records, raw_ostream &OS) {
  emitSourceFileHeader("CIR types", OS, Records);
  // The type constraints that are also C++ predicates.
  std::vector<const Record *> Constraints;
  StringMap<const Record *> Names;
  for (const Record *R : getDefsInSourceOrder(Records, "TypeConstraint")) {
    StringRef Name = R->getValueAsString("cppFunctionName");
    if (Name.empty())
      continue;
    if (!Names.insert({Name, R}).second)
      PrintFatalError(R->getLoc(), "two constraints are named " + Name);
    Constraints.push_back(R);
  }
  emitClasses(
      Records, /*IsAttr=*/false, OS,
      [&] {
        for (const Record *R : Constraints)
          OS << "// " << R->getValueAsString("summary") << "\nbool "
             << R->getValueAsString("cppFunctionName") << "(Type type);\n";
        OS << "\n";
      },
      [&] {
        for (const Record *R : Constraints)
          OS << "bool " << R->getValueAsString("cppFunctionName")
             << "(Type type) {\n  return " << getConstraintCondition(*R, "type")
             << ";\n}\n";
        OS << "\n";
      });
}

void clang::EmitCIRAttrs(const RecordKeeper &Records, raw_ostream &OS) {
  emitSourceFileHeader("CIR attributes", OS, Records);
  StringMap<StringRef> AttrOfEnum;
  for (const Record *R : Records.getAllDerivedDefinitions("EnumAttr"))
    AttrOfEnum[R->getValueAsDef("enum")->getValueAsString("className")] =
        R->getValueAsString("cppClassName");
  auto Enums = Records.getAllDerivedDefinitions("EnumInfo");
  emitClasses(
      Records, /*IsAttr=*/true, OS,
      [&] {
        for (const Record *R : Enums)
          OS << "extern const EnumInfo " << R->getValueAsString("className")
             << "Info;\n";
        OS << "\n";
      },
      [&] {
        for (const Record *R : Enums) {
          StringRef Name = R->getValueAsString("className");
          OS << "static constexpr StringLiteral cases" << Name << "[] = {";
          for (const Record *Case : R->getValueAsListOfDefs("enumerants"))
            OS << quote(Case->getValueAsString("str")) << ", ";
          OS << "};\nconstexpr EnumInfo " << Name
             << "Info = detail::makeEnumInfo<" << Name << ", "
             << (AttrOfEnum.count(Name) ? AttrOfEnum.lookup(Name) : "void")
             << ">(cases" << Name << ", "
             << (R->isSubClassOf("BitEnumBase") ? "true" : "false") << ");\n";
        }
        OS << "\n";
      });
}

static void emitInterfaceDecl(const Interface &I, bool IsAttr,
                              raw_ostream &OS) {
  StringRef Root = IsAttr ? "Attribute" : "Type";
  StringRef Namespace = I.R.getValueAsString("cppNamespace");
  Namespace.consume_front("::");
  OS << "namespace " << Namespace << " {\nclass " << I.Name << " : public "
     << Root << " {\npublic:\n"
     << "  using " << Root << "::" << Root << ";\n"
     << "  static constexpr uint32_t interfaceBit = " << (1u << I.Bit)
     << "u;\n"
        "  static bool classof("
     << Root << " v) { return v.getInfo().interfaces & interfaceBit; }\n"
     << "  template <typename T, std::enable_if_t<(T::interfaceMask & "
        "interfaceBit) != 0> * = nullptr>\n  "
     << I.Name << "(T v) : " << Root << "(v.getImpl()) {}\n";
  StringRef Extra = I.R.getValueAsString("extraClassDeclaration").trim();
  if (!Extra.empty())
    OS << "\n    " << Extra << "\npublic:\n";
  for (const Record *M : I.Methods)
    OS << "  " << getSignature(*M, "") << ";\n";
  OS << "};\n} // namespace " << Namespace << "\n";
}

static void emitInterfaceDef(const Interface &I, ArrayRef<Def> Defs,
                             bool IsAttr, raw_ostream &OS) {
  std::string Class = I.R.getValueAsString("cppNamespace").str();
  Class = StringRef(Class).ltrim(':').str() + "::" + I.Name.str();
  for (const Record *M : I.Methods) {
    bool HasDefault = !M->getValueAsString("defaultBody").trim().empty();
    std::string Args;
    const DagInit *Dag = M->getValueAsDag("arguments");
    for (unsigned A = 0, E = Dag->getNumArgs(); A != E; ++A)
      Args += (A ? ", " : "") + Dag->getArgNameStr(A).str();
    OS << getSignature(*M, Class + "::") << " {\n  switch ("
       << (IsAttr ? "AttrKind" : "TypeKind") << "(getKind())) {\n";
    for (const Def &D : Defs) {
      auto Use = find_if(D.Interfaces, [&](const InterfaceUse &Use) {
        return Use.I->Bit == I.Bit;
      });
      if (Use == D.Interfaces.end())
        continue;
      // Without a definition of its own the class shares the default.
      if (HasDefault && (!Use->Declare || usesDefault(*M, *Use)))
        continue;
      OS << "  case " << (IsAttr ? "AttrKind" : "TypeKind") << "::" << D.Name
         << ":\n    return llvm::cast<" << D.Name << ">(*this)."
         << M->getValueAsString("name") << "(" << Args << ");\n";
    }
    OS << "  default:\n";
    if (HasDefault)
      OS << "    break;\n  }\n  " << getDefaultBody(*M) << "\n}\n";
    else
      OS << "    llvm_unreachable(\"not a " << I.Name << "\");\n  }\n}\n";
  }
}

void clang::EmitCIRTypeInterfaces(const RecordKeeper &Records,
                                  raw_ostream &OS) {
  emitSourceFileHeader("CIR type and attribute interfaces", OS, Records);
  for (bool IsAttr : {false, true}) {
    InterfaceList Interfaces(Records, IsAttr);
    std::vector<Def> Defs = getDefs(Records, IsAttr, Interfaces);
    std::string Prefix = IsAttr ? "GET_ATTR_INTERFACE_" : "GET_TYPE_INTERFACE_";
    OS << "#ifdef " << Prefix << "DECLS\n#undef " << Prefix << "DECLS\n";
    for (const Interface &I : Interfaces)
      emitInterfaceDecl(I, IsAttr, OS);
    OS << "#endif // " << Prefix << "DECLS\n\n#ifdef " << Prefix
       << "DEFS\n#undef " << Prefix << "DEFS\nusing namespace cir;\n";
    for (const Interface &I : Interfaces)
      emitInterfaceDef(I, Defs, IsAttr, OS);
    OS << "#endif // " << Prefix << "DEFS\n\n";
  }
}
