//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
struct Token {
  enum KindTy {
    // Punctuation is its character.
    Punctuation,
    // An identifier: an opcode, a value name, a register, a keyword.
    Name,
    // A quoted name or string; never a keyword.
    QuotedName,
    Number,
    // `#3`, an operand of the operation being read.
    OperandIndex,
    Newline,
    EndOfInput,
    Error,
  };
  KindTy Kind = EndOfInput;
  char Char = 0;
  // The name, the string's contents, or the number as written.
  std::string Text;
  bool IsHex = false;
  bool FitsInt64 = false;
  // The value is above INT64_MAX, and Value its bits.
  bool FitsUInt64 = false;
  int64_t Value = 0;

  bool is(char C) const { return Kind == Punctuation && Char == C; }
  // An unquoted identifier.
  bool isKeyword(StringRef Keyword) const {
    return Kind == Name && Text == Keyword;
  }
  bool isName() const { return Kind == Name || Kind == QuotedName; }
  std::string describe() const {
    switch (Kind) {
    case Punctuation:
      return std::string(1, Char);
    case Newline:
      return "end of line";
    case EndOfInput:
      return "end of input";
    case Error:
      return "error";
    default:
      return Text;
    }
  }
};

// A line ends an operation, so the end of a line is a token; a run of blank
// and comment lines is one.
class Scanner {
  StringRef Input;
  size_t Pos = 0;
  unsigned Line = 1;
  bool AtOperandIndex = false;

  // 0 at the end.
  char peek() const { return Pos < Input.size() ? Input[Pos] : 0; }
  bool atEnd() const { return Pos >= Input.size(); }
  void next() {
    if (peek() == '\n')
      ++Line;
    ++Pos;
  }
  static bool isSpace(char C) {
    return C == ' ' || C == '\t' || C == '\r' || C == '\0';
  }
  static bool isIdentifierStart(char C) {
    return isAlpha(C) || C == '_' || C == '.';
  }
  static bool isIdentifierRest(char C) {
    return isIdentifierStart(C) || isDigit(C);
  }

  Token error(const Twine &Message) {
    if (ErrorMessage.empty())
      ErrorMessage = ("line " + Twine(Line) + ": " + Message).str();
    Token T;
    T.Kind = Token::Error;
    return T;
  }
  Token scanQuoted(bool Symbol);
  Token scanNumber(bool Negative);
  Token scanOperandIndex();
  Token scanToken();

public:
  Token Tok;
  // The line Tok starts on.
  unsigned TokLine = 1;
  std::string ErrorMessage;

  explicit Scanner(StringRef Input) : Input(Input) {}

  void scan() { Tok = scanToken(); }
  // The rest of the line behind the token just scanned, for text in another
  // language.
  StringRef restOfLine() {
    size_t Start = Pos;
    while (!atEnd() && peek() != '\n')
      next();
    return Input.slice(Start, Pos).trim();
  }
  // The lines behind the `{` just scanned up to one that holds only `}`.
  bool rawBlock(std::string &Lines) {
    while (!atEnd() && isSpace(peek()))
      next();
    if (!atEnd() && peek() != '\n') {
      error("expected the end of the line after '{'");
      return true;
    }
    next();
    for (;;) {
      size_t Start = Pos;
      while (!atEnd() && peek() != '\n')
        next();
      StringRef LineText = Input.slice(Start, Pos);
      if (LineText.trim() == "}")
        return false;
      if (atEnd()) {
        error("missing '}' alone on a line to end the block");
        return true;
      }
      Lines += LineText;
      Lines += '\n';
      next();
    }
  }
};
} // namespace

Token Scanner::scanToken() {
  if (AtOperandIndex) {
    AtOperandIndex = false;
    TokLine = Line;
    return scanOperandIndex();
  }
  bool SawEndOfLine = false;
  while (!atEnd()) {
    char C = peek();
    if (C == '\n') {
      SawEndOfLine = true;
      next();
    } else if (isSpace(C)) {
      next();
    } else if (C == '#') {
      next();
      if (!isDigit(peek()))
        return error("MIR comments use '//' instead of '#'");
      AtOperandIndex = true;
      break;
    } else if (C == '/') {
      next();
      if (peek() != '/')
        return error("unexpected '/' (MIR comments use '//')");
      while (!atEnd() && peek() != '\n')
        next();
    } else {
      break;
    }
  }

  TokLine = Line;
  Token T;
  if (SawEndOfLine) {
    T.Kind = Token::Newline;
    return T;
  }
  if (AtOperandIndex) {
    AtOperandIndex = false;
    return scanOperandIndex();
  }
  if (atEnd())
    return T;

  char C = peek();
  // LLVM's names behind `@` and `%` also have hyphens and dollars.
  if (Tok.is('@') || Tok.is('%')) {
    if (C == '"')
      return scanQuoted(/*Symbol=*/true);
    auto IsSymbolChar = [](char C) { return C == '$' || C == '-'; };
    if (isIdentifierStart(C) || IsSymbolChar(C)) {
      T.Kind = Token::Name;
      for (; !atEnd() && (isIdentifierRest(peek()) || IsSymbolChar(peek()));
           next())
        T.Text += peek();
      return T;
    }
  }
  if (isIdentifierStart(C)) {
    T.Kind = Token::Name;
    for (; !atEnd() && isIdentifierRest(peek()); next())
      T.Text += peek();
    return T;
  }
  if (C == '"')
    return scanQuoted(/*Symbol=*/false);
  if (isDigit(C))
    return scanNumber(/*Negative=*/false);
  if (C == '+' || C == '-') {
    next();
    if (!isDigit(peek()))
      return error(Twine("stray '") + Twine(C) + "'");
    return scanNumber(C == '-');
  }
  if (!StringRef("<[](){},:=>|@%$^!").contains(C))
    return error(Twine("unexpected character '") + Twine(C) + "'");
  next();
  T.Kind = Token::Punctuation;
  T.Char = C;
  return T;
}

// A string escapes `\"`, `\\`, `\n`, `\r`, `\t` and a byte as two hexadecimal
// digits; a symbol only the byte, as LLVM writes it.
Token Scanner::scanQuoted(bool Symbol) {
  next();
  Token T;
  T.Kind = Token::QuotedName;
  while (peek() != '"') {
    if (atEnd() || peek() == '\n')
      return error("unterminated quoted name");
    char C = peek();
    if (C == '\\') {
      next();
      C = peek();
      if (isHexDigit(C)) {
        next();
        if (!isHexDigit(peek()))
          return error("expected two hex digits in an escape");
        T.Text += char(hexDigitValue(C) * 16 + hexDigitValue(peek()));
        next();
        continue;
      }
      if (Symbol)
        return error("expected two hex digits in symbol escape");
      if (C == 'n')
        C = '\n';
      else if (C == 'r')
        C = '\r';
      else if (C == 't')
        C = '\t';
      else if (C != '"' && C != '\\')
        return error(Twine("unknown escape '\\") + Twine(C) +
                     "' in a quoted name");
    }
    T.Text += C;
    next();
  }
  next();
  return T;
}

Token Scanner::scanOperandIndex() {
  Token T = scanNumber(/*Negative=*/false);
  if (T.Kind == Token::Number)
    T.Kind = Token::OperandIndex;
  return T;
}

Token Scanner::scanNumber(bool Negative) {
  Token T;
  T.Kind = Token::Number;
  if (Negative)
    T.Text = "-";
  size_t Start = Pos;
  next();
  if (Input[Start] == '0' && (peek() == 'x' || peek() == 'X')) {
    next();
    size_t Digits = Pos;
    while (isHexDigit(peek()))
      next();
    if (Pos == Digits)
      return error("'0x' with no digits after it");
    T.IsHex = true;
    T.Text += "0x";
    T.Text += Input.slice(Digits, Pos);
  } else {
    while (isDigit(peek()))
      next();
    T.Text += Input.slice(Start, Pos);
  }
  if (peek() == '.' || peek() == 'e' || peek() == 'E' || peek() == 'p' ||
      peek() == 'P')
    return error("floating-point literals belong to generic MIR");
  uint64_t Magnitude;
  StringRef Digits = Input.slice(Start + (T.IsHex ? 2 : 0), Pos);
  if (!Digits.getAsInteger(T.IsHex ? 16 : 10, Magnitude)) {
    T.FitsInt64 = Magnitude <= uint64_t(INT64_MAX) + Negative;
    T.FitsUInt64 = !T.FitsInt64 && !Negative;
    T.Value = Negative ? -Magnitude : Magnitude;
  }
  return T;
}

namespace {
class Parser {
  Scanner S;
  const Target &Tgt;
  const RegisterTable &Regs;
  std::unique_ptr<MIModule> M;
  MIFunction *F = nullptr;
  // Alias to whether it is the x86 dialect, else the generic one.
  StringMap<bool> Imports;

  // Per function.
  StringMap<Value *> NamedValues;
  StringMap<Value *> NumberedValues;
  StringMap<Block *> Blocks;
  StringMap<unsigned> BlockLines;
  DenseSet<Block *> DefinedBlocks;
  StringMap<StackObject *> Slots;
  DenseMap<int64_t, Block *> JumpTables;
  bool ValueNumbered = false;
  struct ValueReference {
    Operand *O;
    std::string Name;
    bool Numbered;
    unsigned Line;
  };
  // In the order of the text, which becomes that of the use lists.
  std::vector<ValueReference> ValueReferences;
  struct SlotReference {
    // What refers to the slot; one of them is set.
    Constraint *Type = nullptr;
    ConstantAddress *Address = nullptr;
    StackObject **Slot = nullptr;
    std::string Name;
    unsigned Line = 0;
  };
  // The frame follows the blocks.
  std::vector<SlotReference> SlotReferences;
  struct TableReference {
    ConstantAddress *Address;
    int64_t Number;
    unsigned Line;
  };
  std::vector<TableReference> TableReferences;

  std::string ErrorMessage;

public:
  Parser(StringRef Text, const Target &Tgt)
      : S(Text), Tgt(Tgt), Regs(Tgt.getRegisters()) {}

  Expected<std::unique_ptr<MIModule>> parse() {
    if (parseModule()) {
      // The scanner knows what was wrong with an error token.
      const std::string &Message =
          S.ErrorMessage.empty() ? ErrorMessage : S.ErrorMessage;
      return createStringError(inconvertibleErrorCode(), Message);
    }
    return std::move(M);
  }

private:
  const Token &tok() const { return S.Tok; }
  void advance() { S.scan(); }
  bool failAt(unsigned Line, const Twine &Message) {
    if (ErrorMessage.empty())
      ErrorMessage = ("line " + Twine(Line) + ": " + Message).str();
    return true;
  }
  bool fail(const Twine &Message) { return failAt(S.TokLine, Message); }
  bool maybe(char C) {
    if (!tok().is(C))
      return false;
    advance();
    return true;
  }
  bool maybeKeyword(StringRef Keyword) {
    if (!tok().isKeyword(Keyword))
      return false;
    advance();
    return true;
  }
  bool expect(char C) {
    if (!tok().is(C))
      return fail(Twine("expected '") + Twine(C) + "', got '" +
                  tok().describe() + "'");
    advance();
    return false;
  }
  bool expectName(std::string &Name, const Twine &What) {
    if (!tok().isName())
      return fail("expected " + What + ", got '" + tok().describe() + "'");
    Name = tok().Text;
    advance();
    return false;
  }
  bool expectQuoted(std::string &Text, const Twine &What) {
    if (tok().Kind != Token::QuotedName)
      return fail("expected " + What + " in quotes, got '" + tok().describe() +
                  "'");
    Text = tok().Text;
    advance();
    return false;
  }
  bool expectNumber(int64_t &Value, const Twine &What) {
    if (tok().Kind != Token::Number)
      return fail("expected " + What + ", got '" + tok().describe() + "'");
    if (!tok().FitsInt64)
      return fail(What + " is out of range");
    Value = tok().Value;
    advance();
    return false;
  }
  // A number from 0 to Max.
  bool expectUnsigned(uint64_t &Value, const Twine &What,
                      uint64_t Max = UINT32_MAX) {
    if (tok().Kind != Token::Number && tok().Kind != Token::OperandIndex)
      return fail("expected " + What + ", got '" + tok().describe() + "'");
    bool Fits = tok().FitsUInt64 || (tok().FitsInt64 && tok().Value >= 0);
    if (!Fits || uint64_t(tok().Value) > Max)
      return fail(What + " is out of range");
    Value = tok().Value;
    advance();
    return false;
  }
  bool expectKeywordNumber(StringRef Keyword, uint64_t &Value) {
    if (!maybeKeyword(Keyword))
      return fail("expected '" + Keyword + "', got '" + tok().describe() + "'");
    return expect('=') ||
           expectUnsigned(Value, "a value for '" + Keyword + "'", UINT64_MAX);
  }
  // `%name` or `%12`.
  bool expectValueName(std::string &Name) {
    if (!maybe('%'))
      return fail("expected SSA value '%name'");
    ValueNumbered = tok().Kind == Token::Number && !tok().IsHex &&
                    all_of(tok().Text, isDigit);
    if (!ValueNumbered)
      return expectName(Name, "an SSA value name after '%'");
    Name = tok().Text;
    advance();
    return false;
  }
  void skipNewlines() {
    while (tok().Kind == Token::Newline)
      advance();
  }
  bool endOfLine() {
    if (tok().Kind == Token::Newline) {
      advance();
      return false;
    }
    if (tok().Kind != Token::EndOfInput && !tok().is('}'))
      return fail("unexpected '" + tok().describe() + "' at end of line");
    return false;
  }
  StringRef save(StringRef Text) { return F->Strings.save(Text); }

  Block &blockNamed(StringRef Name) {
    Block *&B = Blocks[Name];
    if (!B) {
      B = &F->createBlock(Name);
      BlockLines[Name] = S.TokLine;
    }
    return *B;
  }
  bool defineValue(Value &V, StringRef Name, bool Numbered) {
    Value *&Slot = (Numbered ? NumberedValues : NamedValues)[Name];
    if (Slot)
      return fail("'%" + Name + "' is defined twice");
    Slot = &V;
    if (Numbered) {
      unsigned Number = 0;
      Name.getAsInteger(10, Number);
      F->setValueNumber(V, Number);
    } else {
      F->setValueName(V, Name);
    }
    return false;
  }

  bool parseModule();
  bool parseTarget();
  bool parseData();
  bool parseImports();
  bool parseFunction();
  bool parseFunctionEntry(bool &Parsed);
  bool parseTypeInfo(StringRef &Info);
  bool parseLandingPadActions(const LandingPadActions *&Actions);
  bool parseFrame();
  bool parseJumpTables();
  bool parseBlock();
  bool parseEdge(Block &B);
  bool parseOperation(Block &B);
  bool parseOperand(Operation &Op);
  bool parseAnnotation(bool ForResult, Constraint &C, SlotReference &Contents);
  // Type is where the constraint that parseAnnotation() read ended up.
  void referToContents(SlotReference &Contents, Constraint &Type) {
    if (!Contents.Line)
      return;
    Contents.Type = &Type;
    SlotReferences.push_back(Contents);
  }
  bool parseRegister(bool Sigil, unsigned &Reg);
  bool lookupClass(StringRef Name, unsigned &Class);
  bool parseSubRegIndex(unsigned &SubReg);
  bool parseSymbol(std::string &Kind, std::string &Name);
  bool parseProbabilities(SmallVectorImpl<uint32_t> &Numerators);
  bool parseSuccessorProbabilities(const OperationName &Name, Block &B);
  bool parseSelectHints(SelectHints &Hints);
  bool parseConstantAddress(ConstantAddress &Address);
  bool parseAddress(AddressMode &Address);
  bool parseImmediate(Property &P);
  bool parseField(const PropertyField &Field, Property &P);
  bool parseAsmTies(Property &P);
  bool parseProperties(Operation &Op, Block &B);
  bool finishOperation(Operation &Op);
  bool resolveReferences();
};
} // namespace

bool Parser::parseModule() {
  M = std::make_unique<MIModule>(Tgt);
  advance();
  skipNewlines();
  if (parseTarget())
    return true;
  if (maybeKeyword("addrsig")) {
    M->HasAddrsig = true;
    if (expect('['))
      return true;
    while (!maybe(']')) {
      std::string Name;
      if (expectQuoted(Name, "an address-significant symbol"))
        return true;
      M->Addrsig.push_back(Name);
      if (!maybe(',')) {
        if (expect(']'))
          return true;
        break;
      }
    }
    if (endOfLine())
      return true;
    skipNewlines();
  }
  while (tok().Kind != Token::EndOfInput) {
    // A file written function by function imports a dialect, and adds data,
    // where a function first needs it.
    while (tok().isName() && !tok().isKeyword("func"))
      if (parseData() || parseImports())
        return true;
    if (tok().Kind == Token::EndOfInput)
      break;
    if (parseFunction())
      return true;
    skipNewlines();
  }
  return tok().Kind == Token::Error;
}

bool Parser::parseTarget() {
  bool HasTriple = false, HasLayout = false;
  while (maybeKeyword("target")) {
    std::string Key, Value;
    if (expectName(Key, "triple or datalayout"))
      return true;
    if (Key != "triple" && Key != "datalayout")
      return fail("unknown target declaration '" + Key + "'");
    bool &Has = Key == "triple" ? HasTriple : HasLayout;
    if (Has)
      return fail("duplicate target " + Key + " declaration");
    Has = true;
    if (expect('=') || expectQuoted(Value, "target " + Key))
      return true;
    if (StringRef(Value).trim().empty())
      return fail("target " + Key + " must be non-empty");
    (Key == "triple" ? M->Triple : M->DataLayout) = Value;
    if (endOfLine())
      return true;
    skipNewlines();
  }
  if (!HasTriple)
    return fail("missing required target triple declaration");
  if (!HasLayout)
    return fail("missing required target datalayout declaration");
  return false;
}

bool Parser::parseData() {
  while (tok().isKeyword("data")) {
    advance();
    if (!tok().is('{'))
      return fail("expected '{' after 'data'");
    if (S.rawBlock(M->Data))
      return fail("malformed data block");
    advance();
    if (endOfLine())
      return true;
    skipNewlines();
  }
  return false;
}

bool Parser::parseImports() {
  while (tok().isName() && !tok().isKeyword("func") &&
         !tok().isKeyword("data")) {
    std::string Alias, Dialect;
    if (expectName(Alias, "a dialect alias") || expect('='))
      return true;
    if (!maybeKeyword("import"))
      return fail("expected 'import' after dialect alias and '='");
    if (expectName(Dialect, "a known dialect ('generic' or 'x86')"))
      return true;
    if (Dialect != "generic" && Dialect != "x86")
      return fail("unknown dialect '" + Dialect + "'");
    if (!Imports.try_emplace(Alias, Dialect == "x86").second)
      return fail("duplicate dialect alias '" + Alias + "'");
    if (endOfLine())
      return true;
    skipNewlines();
  }
  return false;
}

bool Parser::parseTypeInfo(StringRef &Info) {
  if (maybeKeyword("null")) {
    Info = StringRef();
    return false;
  }
  std::string Name;
  if (expect('@') || expectName(Name, "a type info symbol"))
    return true;
  Info = save(Name);
  return false;
}

bool Parser::parseLandingPadActions(const LandingPadActions *&Actions) {
  auto *Result = new (F->Alloc) LandingPadActions;
  SmallVector<LandingPadClause, 4> Clauses;
  while (!maybe(')')) {
    if ((!Clauses.empty() || Result->Cleanup) && expect(','))
      return true;
    if (maybeKeyword("cleanup")) {
      Result->Cleanup = true;
      continue;
    }
    SmallVector<StringRef, 4> Infos;
    bool IsFilter = false;
    if (maybeKeyword("catch")) {
      if (parseTypeInfo(Infos.emplace_back()))
        return true;
    } else if (maybeKeyword("filter")) {
      IsFilter = true;
      if (expect('['))
        return true;
      while (!maybe(']')) {
        if (!Infos.empty() && expect(','))
          return true;
        if (parseTypeInfo(Infos.emplace_back()))
          return true;
      }
    } else {
      return fail("expected 'cleanup', 'catch' or 'filter'");
    }
    Clauses.push_back({IsFilter, F->copyArray<StringRef>(Infos)});
  }
  Result->Clauses = F->copyArray<LandingPadClause>(Clauses);
  Actions = Result;
  return false;
}

// An entry before the first block that is not LLVM text.
bool Parser::parseFunctionEntry(bool &Parsed) {
  Parsed = true;
  if (maybeKeyword("section_prefix")) {
    F->HasSectionPrefix = true;
    return expectQuoted(F->SectionPrefix, "a text section prefix") ||
           endOfLine();
  }
  if (maybeKeyword("profile")) {
    F->HasProfile = true;
    return expectKeywordNumber("entry", F->ProfileEntry) ||
           expectKeywordNumber("cold", F->ProfileCold) || endOfLine();
  }
  if (tok().isKeyword("constant_pool")) {
    advance();
    if (!tok().is('{'))
      return fail("expected '{' after 'constant_pool'");
    F->HasConstantPool = true;
    if (S.rawBlock(F->ConstantPool))
      return fail("malformed constant pool");
    advance();
    return endOfLine();
  }
  if (maybeKeyword("block_addresses")) {
    if (expect('['))
      return true;
    while (!maybe(']')) {
      std::string Label;
      if (expectQuoted(Label, "a blockaddress label"))
        return true;
      F->BlockAddresses.push_back(save(Label));
      if (!maybe(',')) {
        if (expect(']'))
          return true;
        break;
      }
    }
    return endOfLine();
  }
  if (maybeKeyword("type_infos")) {
    if (F->Personality.empty())
      return fail("type_infos need a personality entry before them");
    F->HasTypeInfos = true;
    if (expect('['))
      return true;
    while (!maybe(']')) {
      if (parseTypeInfo(F->TypeInfos.emplace_back()))
        return true;
      if (!maybe(',')) {
        if (expect(']'))
          return true;
        break;
      }
    }
    return endOfLine();
  }
  // LLVM text up to the end of the line.
  for (auto [Keyword, Text] :
       {std::pair<StringRef, std::string *>{"attributes", &F->Attributes},
        {"personality", &F->Personality},
        {"debug", &F->Debug}}) {
    if (!tok().isKeyword(Keyword))
      continue;
    *Text = S.restOfLine().str();
    advance();
    return endOfLine();
  }
  Parsed = false;
  return false;
}

bool Parser::parseFunction() {
  if (!maybeKeyword("func"))
    return fail("expected 'func', got '" + tok().describe() + "'");
  M->Functions.push_back(std::make_unique<MIFunction>());
  F = M->Functions.back().get();
  F->Module = M.get();
  NamedValues.clear();
  NumberedValues.clear();
  Blocks.clear();
  BlockLines.clear();
  DefinedBlocks.clear();
  Slots.clear();
  JumpTables.clear();
  ValueReferences.clear();
  SlotReferences.clear();
  TableReferences.clear();

  if (expect('@') || expectName(F->Name, "a function symbol"))
    return true;
  while (tok().isName()) {
    unsigned Property =
        tok().Kind == Token::Name ? lookupFunctionProperty(tok().Text) : 0;
    if (!Property)
      return fail("unknown function keyword '" + tok().Text + "'");
    F->Properties |= Property;
    advance();
  }
  unsigned BodyLine = S.TokLine;
  if (expect('{'))
    return true;
  if (tok().is('^') && S.TokLine == BodyLine)
    return fail("block labels must start on a new line");
  skipNewlines();
  while (!tok().is('}')) {
    bool Parsed = false;
    if (tok().Kind == Token::Name && F->Blocks.empty() &&
        parseFunctionEntry(Parsed))
      return true;
    if (!Parsed) {
      if (maybeKeyword("frame")) {
        if (parseFrame())
          return true;
      } else if (maybeKeyword("jump_tables")) {
        if (parseJumpTables())
          return true;
      } else if (parseBlock()) {
        return true;
      }
    }
    skipNewlines();
  }
  if (expect('}') || endOfLine())
    return true;

  // A successor names a block that may not have been read yet, so a typo only
  // shows as a block nothing defined.
  for (auto &[Name, B] : Blocks)
    if (!DefinedBlocks.count(B))
      return failAt(BlockLines[Name], "block '" + Name + "' is never defined");
  return resolveReferences();
}

bool Parser::resolveReferences() {
  for (ValueReference &Reference : ValueReferences) {
    Value *V = (Reference.Numbered ? NumberedValues : NamedValues)
                   .lookup(Reference.Name);
    if (!V)
      return failAt(Reference.Line, "'%" + Reference.Name + "' is not defined");
    Reference.O->set(V);
  }
  for (SlotReference &Reference : SlotReferences) {
    StackObject *Slot = Slots.lookup(Reference.Name);
    if (!Slot)
      return failAt(Reference.Line,
                    "unknown stack slot '" + Reference.Name + "'" +
                        (Reference.Address ? "; globals require @" : ""));
    if (Reference.Type) {
      Reference.Type->Slot = Slot;
    } else if (Reference.Slot) {
      *Reference.Slot = Slot;
    } else {
      Reference.Address->SymbolKind = ConstantAddress::Slot;
      Reference.Address->Object = Slot;
      Reference.Address->Reloc = Relocation::StackAddress;
    }
  }
  for (TableReference &Reference : TableReferences) {
    Block *B = JumpTables.lookup(Reference.Number);
    if (!B)
      return failAt(Reference.Line,
                    "unknown jump table " + Twine(Reference.Number));
    Reference.Address->TableBlock = B;
  }
  return false;
}

bool Parser::parseJumpTables() {
  if (expect('{'))
    return true;
  skipNewlines();
  while (!tok().is('}')) {
    int64_t Number;
    std::string Name;
    if (expectNumber(Number, "a jump-table ID"))
      return true;
    if (Number < 0 || JumpTables.count(Number))
      return fail("invalid or duplicate jump-table ID");
    if (expect(':') || expect('^') ||
        expectName(Name, "a dispatch block after '^'"))
      return true;
    Block &Dispatch = blockNamed(Name);
    SmallVector<unsigned, 8> Entries;
    while (maybe(',')) {
      uint64_t Entry;
      if (expectUnsigned(Entry, "an outgoing-edge index"))
        return true;
      Entries.push_back(Entry);
    }
    if (Dispatch.Props.HasJumpTable)
      return fail("dispatch block already owns a jump table");
    Dispatch.Props.HasJumpTable = true;
    Dispatch.Props.JumpTable = F->copyArray<unsigned>(Entries);
    JumpTables[Number] = &Dispatch;
    if (endOfLine())
      return true;
    skipNewlines();
  }
  return expect('}');
}

// `frame { name: size=8, align=8 ... size=48 }`
bool Parser::parseFrame() {
  if (expect('{'))
    return true;
  skipNewlines();
  while (!tok().is('}')) {
    std::string Name;
    if (expectName(Name, "a slot name or 'size'"))
      return true;
    if (Name == "size" && tok().is('=')) {
      advance();
      if (expectUnsigned(F->FrameSize, "the frame size", UINT64_MAX))
        return true;
    } else {
      uint64_t Size, Alignment;
      if (expect(':') || expectKeywordNumber("size", Size) || expect(',') ||
          expectKeywordNumber("align", Alignment))
        return true;
      StackObject &Slot = F->createStackObject(Size, Alignment);
      while (maybe(',')) {
        std::string Kind;
        if (expectName(Kind, "a slot attribute") || expect('='))
          return true;
        bool *Flag = StringSwitch<bool *>(Kind)
                         .Case("does_not_escape", &Slot.DoesNotEscape)
                         .Case("lifetime_scoped", &Slot.LifetimeScoped)
                         .Case("pushed_store", &Slot.PushedStore)
                         .Case("protector", &Slot.Protector)
                         .Default(nullptr);
        if (Flag) {
          if (!tok().isKeyword("true") && !tok().isKeyword("false"))
            return fail("expected 'true' or 'false' for " + Kind);
          *Flag = tok().Text == "true";
          advance();
          continue;
        }
        if (Kind == "model") {
          std::string Model;
          if (expectName(Model, "a stack model"))
            return true;
          if (Model == "opaque")
            Slot.Model = StackModel::Opaque;
          else if (Model == "direct")
            Slot.Model = StackModel::DirectAccesses;
          else if (Model == "ssa")
            Slot.Model = StackModel::ContentsSSA;
          else
            return fail("unknown stack model '" + Model + "'");
          continue;
        }
        if (Kind == "pushed") {
          unsigned Reg;
          if (parseRegister(/*Sigil=*/true, Reg))
            return true;
          Slot.Pushed = Reg;
          continue;
        }
        int64_t Offset;
        if (expectNumber(Offset, "a stack offset"))
          return true;
        if (Kind == "incoming") {
          Slot.HasIncomingOffset = true;
          Slot.IncomingOffset = Offset;
        } else if (Kind == "outgoing") {
          Slot.HasOutgoingOffset = true;
          Slot.OutgoingOffset = Offset;
        } else if (Kind == "offset") {
          Slot.HasOffset = true;
          Slot.Offset = Offset;
        } else {
          return fail("expected incoming, outgoing or offset");
        }
      }
      if (!Slots.try_emplace(Name, &Slot).second)
        return fail("slot '" + Name + "' is declared twice");
      F->registerStackObject(Slot, Name);
    }
    if (endOfLine())
      return true;
    skipNewlines();
  }
  return expect('}');
}

bool Parser::parseBlock() {
  if (!maybe('^'))
    return fail("expected a block label '^name(...):'");
  std::string Name;
  if (expectName(Name, "a block name"))
    return true;
  Block &B = blockNamed(Name);
  if (!DefinedBlocks.insert(&B).second)
    return fail("block '" + Name + "' is defined twice");
  F->Blocks.push_back(&B);

  if (maybe('(')) {
    while (!maybe(')')) {
      std::string ArgumentName;
      Constraint Type;
      SlotReference Contents;
      if (expectValueName(ArgumentName))
        return true;
      bool Numbered = ValueNumbered;
      if (parseAnnotation(/*ForResult=*/true, Type, Contents))
        return true;
      Value &Argument = B.addArgument(Type);
      referToContents(Contents, Argument.Type);
      if (defineValue(Argument, ArgumentName, Numbered))
        return true;
      if (!maybe(',')) {
        if (expect(')'))
          return true;
        break;
      }
    }
  }

  BlockProperties &Props = B.Props;
  int64_t Number;
  uint64_t Count;
  if (maybeKeyword("align")) {
    if (expect('=') || expectNumber(Number, "the block alignment"))
      return true;
    if (Number <= 0 || !isPowerOf2_64(Number))
      return fail("block alignment " + Twine(Number) + " is not a power of 2");
    Props.Alignment = Number;
  }
  if (maybeKeyword("line_run")) {
    if (expect('=') || expectUnsigned(Count, "the blocks of a line run"))
      return true;
    Props.LineRun = Count;
  }
  if (maybeKeyword("landing_pad")) {
    Props.LandingPad = true;
    if (maybe('(') && parseLandingPadActions(Props.Actions))
      return true;
  }
  if (maybeKeyword("no_edge_hoist"))
    Props.NoEdgeHoist = true;
  if (maybeKeyword("abnormal_entry"))
    Props.AbnormalEntry = true;
  if (maybeKeyword("block_address")) {
    std::string Label;
    if (expect('=') || expectQuoted(Label, "a blockaddress label"))
      return true;
    Props.HasBlockAddress = true;
    Props.BlockAddress = save(Label);
  }
  if (maybeKeyword("irr_loop_weight")) {
    if (expect('=') ||
        expectUnsigned(Props.IrrLoopWeight, "an irreducible loop header weight",
                       UINT64_MAX))
      return true;
    Props.HasIrrLoopWeight = true;
  }
  if (expect(':') || endOfLine())
    return true;
  skipNewlines();

  while (!tok().is('}') && !tok().is('^') && !tok().isKeyword("frame") &&
         !tok().isKeyword("jump_tables")) {
    bool Terminated = !B.Operations.empty() &&
                      B.Operations.back()->hasTrait(Trait::Terminator);
    if (maybe('>')) {
      if (!Terminated)
        return fail("block exit must follow a terminator");
      if (parseEdge(B))
        return true;
    } else if (Terminated) {
      return fail("expected '>' before an edge destination");
    } else if (parseOperation(B)) {
      return true;
    }
    skipNewlines();
  }
  return false;
}

bool Parser::parseEdge(Block &B) {
  std::string Name;
  if (expect('^') || expectName(Name, "an edge destination after '^'"))
    return true;
  BlockEdge &Edge = B.addSuccessor(blockNamed(Name));
  while (tok().Kind != Token::Newline && !tok().is('}')) {
    Operand &O = Edge.addOperand();
    if (maybe('$')) {
      if (!maybeKeyword("INVALID_VALUE"))
        return fail("expected 'INVALID_VALUE', got '" + tok().describe() + "'");
    } else {
      unsigned Line = S.TokLine;
      if (expectValueName(Name))
        return true;
      ValueReferences.push_back({&O, Name, ValueNumbered, Line});
    }
    if (!maybe(','))
      break;
  }
  return endOfLine();
}

bool Parser::parseRegister(bool Sigil, unsigned &Reg) {
  std::string Spelling;
  if ((Sigil && expect('$')) ||
      expectName(Spelling, "an x86 register ('x.rdi')"))
    return true;
  auto [Alias, Name] = StringRef(Spelling).split('.');
  auto It = Imports.find(Alias);
  if (Name.empty() || It == Imports.end() || !It->second)
    return fail("registers require an imported x86 dialect, e.g. " +
                Twine(Sigil ? "'$x.rdi' as an operand" : "'x.rdi' as a type"));
  if (Name != Name.lower())
    return fail("register names are lowercase: use '$" + Alias + "." +
                Name.lower() + "'");
  Reg = Regs.lookupRegister(Name);
  if (!Reg)
    return fail("unknown x86 register '$" + Spelling + "'");
  return false;
}

bool Parser::lookupClass(StringRef Name, unsigned &Class) {
  auto [Alias, Member] = Name.split('.');
  auto It = Imports.find(Alias);
  Class = NoClass;
  if (!Member.empty() && It != Imports.end() && It->second)
    Class = Regs.lookupClass(Member);
  if (Class == NoClass)
    return fail("unknown register class '" + Name +
                "'; use a qualified name such as 'x.gr64'");
  return false;
}

// `sub_32bit>` behind the `<`.
bool Parser::parseSubRegIndex(unsigned &SubReg) {
  std::string Name;
  if (expectName(Name, "a subregister index"))
    return true;
  SubReg = Regs.lookupSubRegIndex(Name);
  if (!SubReg)
    return fail("unknown subregister index '" + Name + "'");
  return expect('>');
}

// The `:x.gr64<sub_32bit>` that follows a value name: of a result or block
// argument its type, of an operand what it requires.
bool Parser::parseAnnotation(bool ForResult, Constraint &C,
                             SlotReference &Contents) {
  if (expect(':'))
    return true;
  if (maybeKeyword("contents")) {
    Contents.Line = S.TokLine;
    C = Constraint::contents(nullptr);
    return expect('(') || expectName(Contents.Name, "a stack object") ||
           expect(')');
  }
  if (maybeKeyword("state")) {
    C = Constraint::state();
    return false;
  }
  if (tok().is('%'))
    return fail("physical registers use '$', not '%'");
  if (tok().is('$'))
    return fail("register type constraints omit '$'");

  if (tok().Kind == Token::Name && StringRef(tok().Text).starts_with("x.") &&
      Regs.lookupRegister(StringRef(tok().Text).drop_front(2))) {
    unsigned Reg, SubReg = 0;
    if (parseRegister(/*Sigil=*/false, Reg))
      return true;
    bool EarlyClobber = false;
    if (maybe('<')) {
      if (ForResult && maybeKeyword("early_clobber")) {
        EarlyClobber = true;
        if (expect('>'))
          return true;
      } else if (parseSubRegIndex(SubReg)) {
        return true;
      } else if (ForResult && maybe('<')) {
        if (!maybeKeyword("early_clobber"))
          return fail("expected 'early_clobber' after the subregister index");
        EarlyClobber = true;
        if (expect('>'))
          return true;
      }
    }
    C = Constraint::fixedReg(Reg, SubReg);
    C.EarlyClobber = EarlyClobber;
    return false;
  }

  std::string Name;
  unsigned Class, SubReg = 0, OuterClass = NoClass;
  if (expectName(Name, "a register class") || lookupClass(Name, Class))
    return true;
  bool EarlyClobber = false;
  if (maybe('<')) {
    if (ForResult && maybeKeyword("early_clobber")) {
      EarlyClobber = true;
      if (expect('>'))
        return true;
    } else if (!ForResult && maybeKeyword("in")) {
      // `x.vr128<in x.vr256>`: the register of that class around it.
      if (expectName(Name, "a register class") ||
          lookupClass(Name, OuterClass) || expect('>'))
        return true;
    } else if (parseSubRegIndex(SubReg)) {
      return true;
    }
  }
  if (ForResult && !EarlyClobber && maybe('<')) {
    if (!maybeKeyword("early_clobber"))
      return fail("expected 'early_clobber' after the subregister index");
    EarlyClobber = true;
    if (expect('>'))
      return true;
  }
  C = Constraint::regClass(Class, SubReg);
  C.OuterClass = OuterClass;
  C.EarlyClobber = EarlyClobber;
  if (maybe('[')) {
    if (!ForResult)
      return fail("only results may have an assigned register");
    unsigned Reg;
    if (parseRegister(/*Sigil=*/false, Reg))
      return true;
    if (!Regs.contains(Class, Reg))
      return fail("register '" + Regs.getName(Reg) + "' is not in class '" +
                  Name + "'");
    C.Reg = Reg;
    return expect(']');
  }
  return false;
}

bool Parser::parseOperation(Block &B) {
  struct ResultInfo {
    std::string Name;
    Constraint Type;
    bool Numbered;
    SlotReference Contents;
  };
  SmallVector<ResultInfo, 4> Results;
  if (tok().is('%')) {
    do {
      ResultInfo &Result = Results.emplace_back();
      if (expectValueName(Result.Name))
        return true;
      Result.Numbered = ValueNumbered;
      if (parseAnnotation(/*ForResult=*/true, Result.Type, Result.Contents))
        return true;
    } while (maybe(','));
    if (expect('='))
      return true;
  }
  std::string Opcode;
  if (expectName(Opcode, "an operation name or '%name' result"))
    return true;
  auto [Alias, Name] = StringRef(Opcode).split('.');
  auto It = Imports.find(Alias);
  if (Name.empty())
    return fail("operation '" + Opcode +
                "' must use an imported dialect alias, for example 'x.RET64'");
  if (It == Imports.end())
    return fail("dialect alias '" + Alias + "' is not imported; add '" + Alias +
                " = import ...'");
  const OperationName *OpName = nullptr;
  if (It->second) {
    OpName = Tgt.lookupOperation(Name);
  } else {
    for (const OperationName *Generic :
         {&GenericOp::ArbitraryState, &GenericOp::Arbitrary,
          &GenericOp::StateJoin, &GenericOp::FrameSetup,
          &GenericOp::LoopInfinite, &GenericOp::AbnormalDispatch})
      if (Generic->Name == Name)
        OpName = Generic;
  }
  if (!OpName)
    return fail("unknown " + Twine(It->second ? "x86" : "generic") +
                " operation '" + Opcode + "'");

  Operation &Op = F->createOperation(*OpName);
  if (parseProperties(Op, B))
    return true;
  B.Operations.push_back(F->Alloc, &Op);
  Op.Parent = &B;
  for (ResultInfo &Result : Results) {
    Value &V = Op.addResult(Result.Type);
    referToContents(Result.Contents, V.Type);
    if (defineValue(V, Result.Name, Result.Numbered))
      return true;
  }
  if (tok().Kind != Token::Newline && !tok().is('}')) {
    do
      if (parseOperand(Op))
        return true;
    while (maybe(','));
  }
  return finishOperation(Op) || endOfLine();
}

bool Parser::parseOperand(Operation &Op) {
  if (maybe('$')) {
    if (!maybeKeyword("INVALID_VALUE"))
      return fail("expected 'INVALID_VALUE', got '" + tok().describe() + "'");
    Op.addOperand(Constraint());
    return false;
  }
  unsigned Line = S.TokLine;
  std::string Name;
  if (expectValueName(Name))
    return true;
  bool Numbered = ValueNumbered;
  if (!tok().is(':'))
    return fail("expected a constraint for operand '" + Name + "'");
  Constraint C;
  SlotReference Contents;
  if (parseAnnotation(/*ForResult=*/false, C, Contents))
    return true;
  Operand &O = Op.addOperand(C);
  referToContents(Contents, O.C);
  ValueReferences.push_back({&O, Name, Numbered, Line});
  return false;
}

// `$x.equal` or `$x.segment.fs`.
bool Parser::parseSymbol(std::string &Kind, std::string &Name) {
  std::string Symbol;
  if (expect('$') || expectName(Symbol, "a symbolic constant (namespace.name)"))
    return true;
  SmallVector<StringRef, 3> Parts;
  StringRef(Symbol).split(Parts, '.');
  if (Parts.size() != 2 && Parts.size() != 3)
    return fail("expected a dialect, kind and name in symbolic constant '$" +
                Symbol + "'");
  auto It = Imports.find(Parts[0]);
  if (It == Imports.end())
    return fail("dialect alias '" + Parts[0] + "' is not imported; add '" +
                Parts[0] + " = import ...'");
  if (!It->second)
    return fail("unknown symbolic constant '$" + Symbol + "'");
  Kind = Parts.size() == 3 ? Parts[1].str() : "cc";
  Name = Parts.back().str();
  if (Name != StringRef(Name).lower())
    return fail("symbolic constant names are lowercase");
  return false;
}

// `(0x7c000000, 0x04000000)`: numerators over 2^31.
bool Parser::parseProbabilities(SmallVectorImpl<uint32_t> &Numerators) {
  if (expect('('))
    return true;
  do {
    int64_t Numerator;
    if (expectNumber(Numerator, "an edge probability"))
      return true;
    if (Numerator < 0 || Numerator > int64_t(1) << 31)
      return fail("edge probability " + Twine(Numerator) +
                  " is not in [0, 2^31]");
    Numerators.push_back(Numerator);
  } while (maybe(','));
  return expect(')');
}

// `probabilities=(...)`, then optionally `, profiled=true`.
bool Parser::parseSuccessorProbabilities(const OperationName &Name, Block &B) {
  if (!Name.hasTrait(Trait::Terminator))
    return fail("successor probabilities require a terminator");
  if (!maybeKeyword("probabilities"))
    return fail("expected 'probabilities=(...)' after the properties");
  SmallVector<uint32_t, 2> Numerators;
  if (expect('=') || parseProbabilities(Numerators))
    return true;
  B.Props.HasProbabilities = true;
  B.Props.Probabilities = F->copyArray<uint32_t>(Numerators);
  if (maybe(',')) {
    if (!maybeKeyword("profiled") || expect('=') || !maybeKeyword("true"))
      return fail("expected 'profiled=true' after the probabilities");
    B.Props.ProfiledProbabilities = true;
  }
  return false;
}

bool Parser::parseSelectHints(SelectHints &Hints) {
  auto ParseTrue = [&](StringRef Name) {
    if (expect('='))
      return true;
    if (!maybeKeyword("true"))
      return fail("expected '" + Name + "=true'");
    return false;
  };
  if (!maybeKeyword("unpredictable")) {
    if (!maybeKeyword("probabilities"))
      return fail("expected 'probabilities=(...)' or 'unpredictable=true' "
                  "after the properties");
    SmallVector<uint32_t, 2> Numerators;
    if (expect('=') || parseProbabilities(Numerators))
      return true;
    if (Numerators.size() != 2)
      return fail("a conditional move's probabilities are two");
    Hints.HasProbabilities = true;
    Hints.Probabilities[0] = Numerators[0];
    Hints.Probabilities[1] = Numerators[1];
    if (!maybe(','))
      return false;
    if (maybeKeyword("profiled")) {
      if (ParseTrue("profiled"))
        return true;
      Hints.Profiled = true;
      if (!maybe(','))
        return false;
    }
    if (!maybeKeyword("unpredictable"))
      return fail("expected 'profiled=true' or 'unpredictable=true'");
  }
  if (ParseTrue("unpredictable"))
    return true;
  Hints.Unpredictable = true;
  return false;
}

// `@bar@PLT`, `@arr@RIPREL +28`, a slot name, `jt(0)` or a bare offset.
bool Parser::parseConstantAddress(ConstantAddress &Address) {
  if (tok().Kind == Token::Number)
    return expectNumber(Address.Offset, "an address");
  bool IsGlobal = maybe('@');
  unsigned Line = S.TokLine;
  std::string Symbol;
  if (expectName(Symbol, "a symbol or slot name"))
    return true;
  bool IsTable = false;
  if (!IsGlobal && Symbol == "jt" && maybe('(')) {
    int64_t Number;
    if (expectNumber(Number, "a jump-table ID") || expect(')'))
      return true;
    IsTable = true;
    Address.SymbolKind = ConstantAddress::JumpTable;
    TableReferences.push_back({&Address, Number, Line});
  }
  if (maybe('@')) {
    std::string Name;
    if (expectName(Name, "a relocation"))
      return true;
    if (!parseRelocation(Name, Address.Reloc))
      return fail("unknown relocation '" + Name + "'");
  }
  if (tok().Kind == Token::Number && expectNumber(Address.Offset, "an offset"))
    return true;
  if (IsGlobal) {
    Address.SymbolKind = ConstantAddress::Global;
    Address.Symbol = save(Symbol);
  } else if (!IsTable) {
    // A bare name is a frame slot, which the frame behind the blocks declares.
    Address.SymbolKind = ConstantAddress::Slot;
    SlotReference Reference;
    Reference.Address = &Address;
    Reference.Name = Symbol;
    Reference.Line = Line;
    SlotReferences.push_back(Reference);
  }
  return false;
}

// `12345(#1,#2,4)`: the constant part, then base, index and scale, with a
// segment in front: `$x.segment.fs:@x@TPOFF`.
bool Parser::parseAddress(AddressMode &Address) {
  if (tok().is('$')) {
    std::string Kind, Name;
    if (parseSymbol(Kind, Name))
      return true;
    Address.Seg = Kind != "segment" ? Segment::None
                                    : StringSwitch<Segment>(Name)
                                          .Case("fs", Segment::FS)
                                          .Case("gs", Segment::GS)
                                          .Case("ss", Segment::SS)
                                          .Default(Segment::None);
    if (Address.Seg == Segment::None)
      return fail("expected an x86 segment constant such as '$x.segment.fs'");
    if (expect(':'))
      return true;
  }
  if (!tok().is('(')) {
    Address.HasAddress = true;
    if (parseConstantAddress(Address.Address))
      return true;
  }
  if (!maybe('('))
    return false;
  uint64_t Index;
  if (tok().Kind == Token::OperandIndex) {
    if (expectUnsigned(Index, "an operand index", INT16_MAX))
      return true;
    Address.Base = Index;
  }
  if (maybe(',')) {
    if (tok().Kind != Token::OperandIndex)
      return fail("expected an index operand, got '" + tok().describe() + "'");
    if (expectUnsigned(Index, "an operand index", INT16_MAX))
      return true;
    Address.Index = Index;
    if (maybe(',')) {
      int64_t Multiplier;
      if (expectNumber(Multiplier, "an address scale"))
        return true;
      if (Multiplier <= 0 || !isPowerOf2_64(Multiplier))
        return fail("address scale " + Twine(Multiplier) +
                    " is not a power of two");
      Address.Scale = Log2_64(Multiplier);
    }
  }
  return expect(')');
}

// Any number of 64 bits, signed or unsigned.
bool Parser::parseImmediate(Property &P) {
  if (tok().Kind != Token::Number || !tok().FitsUInt64)
    return expectNumber(P.Int, "an immediate");
  P.Int = tok().Value;
  P.IntIsUnsigned = true;
  advance();
  return false;
}

bool Parser::parseField(const PropertyField &Field, Property &P) {
  switch (Field.Kind) {
  case PropertyKind::Int:
    return parseImmediate(P);
  case PropertyKind::Clobbers: {
    if (tok().Kind != Token::Number)
      return fail("expected the clobbered register units, got '" +
                  tok().describe() + "'");
    StringRef Text = tok().Text;
    bool Valid = Text.starts_with("-") ? false
                 : tok().IsHex ? P.Units.parseHex(Text.drop_front(2))
                               : !Text.getAsInteger(10, P.Units.Words[0]);
    if (!Valid)
      return fail("the clobbered register units are out of range");
    advance();
    return false;
  }
  case PropertyKind::IntOrConstantAddress:
    if (tok().Kind == Token::Number)
      return parseImmediate(P);
    P.IsAddress = true;
    [[fallthrough]];
  case PropertyKind::ConstantAddress:
    P.Address.HasAddress = true;
    return parseConstantAddress(P.Address.Address);
  case PropertyKind::Address:
    return parseAddress(P.Address);
  case PropertyKind::ConditionCode: {
    std::string Kind, Name;
    if (parseSymbol(Kind, Name))
      return true;
    if (Kind != "cc" || !Tgt.lookupConditionCode(Name, P.ConditionCode))
      return fail("expected an x86 condition code such as '$x.sign'");
    return false;
  }
  case PropertyKind::RegClass: {
    std::string Name;
    if (expectName(Name, "a register class"))
      return true;
    if (Name == "state")
      return false;
    return lookupClass(Name, P.RegClass);
  }
  case PropertyKind::String: {
    std::string Text;
    if (expectQuoted(Text, "a string"))
      return true;
    P.String = save(Text);
    return false;
  }
  case PropertyKind::AsmOperands: {
    SmallVector<StringRef, 8> Entries;
    if (expect('('))
      return true;
    while (!maybe(')')) {
      std::string Entry;
      if (expectQuoted(Entry, "an inline asm operand"))
        return true;
      Entries.push_back(save(Entry));
      if (!maybe(',')) {
        if (expect(')'))
          return true;
        break;
      }
    }
    P.AsmOperands = F->copyArray<StringRef>(Entries);
    return false;
  }
  case PropertyKind::IntelDialect:
  case PropertyKind::SelectHints:
  case PropertyKind::KeptSlots:
    break;
  }
  llvm_unreachable("not a positional field");
}

// `(2: 1, 3: 6)` behind `ties=`.
bool Parser::parseAsmTies(Property &P) {
  SmallVector<std::pair<unsigned, unsigned>, 4> Ties;
  if (expect('=') || expect('('))
    return true;
  while (!maybe(')')) {
    uint64_t Operand, Result;
    if (expectUnsigned(Operand, "a tied operand") || expect(':') ||
        expectUnsigned(Result, "its result"))
      return true;
    Ties.emplace_back(Operand, Result);
    if (!maybe(',')) {
      if (expect(')'))
        return true;
      break;
    }
  }
  P.AsmTies = F->copyArray<std::pair<unsigned, unsigned>>(Ties);
  return false;
}

// `[value, ...]` in the order of the opcode's fields, ahead of the operands.
// A terminator's block keeps the probabilities of its edges there too.
bool Parser::parseProperties(Operation &Op, Block &B) {
  const OperationName &Name = *Op.Name;
  ArrayRef<PropertyField> Fields = Name.Fields;
  if (Fields.size() == 1 && Fields[0].Kind == PropertyKind::KeptSlots) {
    if (!maybe('['))
      return false;
    SmallVector<std::pair<unsigned, StackObject *>, 4> Kept;
    SmallVector<std::pair<std::string, unsigned>, 4> Names;
    do {
      uint64_t Position;
      std::string Slot;
      unsigned Line = S.TokLine;
      if (expectUnsigned(Position, "the folded operand's position") ||
          expect(':') || expectName(Slot, "a stack slot"))
        return true;
      Kept.emplace_back(Position, nullptr);
      Names.emplace_back(Slot, Line);
    } while (maybe(','));
    auto Slots = F->copyArray<std::pair<unsigned, StackObject *>>(Kept);
    Op.Props[0].Slots = Slots;
    for (unsigned I = 0, E = Names.size(); I != E; ++I) {
      SlotReference Reference;
      Reference.Slot = const_cast<StackObject **>(&Slots[I].second);
      Reference.Name = Names[I].first;
      Reference.Line = Names[I].second;
      SlotReferences.push_back(Reference);
    }
    return expect(']');
  }

  unsigned NumPositional = count_if(Fields, [](const PropertyField &Field) {
    return Field.Kind != PropertyKind::SelectHints;
  });
  if (!NumPositional) {
    if (maybe('['))
      return parseSuccessorProbabilities(Name, B) || expect(']');
    return false;
  }
  if (!maybe('['))
    return fail("expected '[' before the properties of " + Name.Name);
  bool NeedComma = false;
  for (unsigned I = 0; I != NumPositional; ++I) {
    Property &P = Op.Props[I];
    if (NeedComma && expect(','))
      return true;
    NeedComma = true;
    if (Fields[I].Kind == PropertyKind::IntelDialect) {
      // Nothing where the flag is not set.
      P.Flag = maybeKeyword("intel");
      NeedComma = P.Flag;
      continue;
    }
    if (parseField(Fields[I], P))
      return true;
    if (Fields[I].Kind == PropertyKind::AsmOperands && maybe(',')) {
      NeedComma = false;
      if (maybeKeyword("ties")) {
        if (parseAsmTies(P))
          return true;
        NeedComma = true;
      }
    }
  }
  if (maybe(',')) {
    if (NumPositional != Fields.size()) {
      if (parseSelectHints(Op.Props[NumPositional].Hints))
        return true;
    } else if (parseSuccessorProbabilities(Name, B)) {
      return true;
    }
  }
  return expect(']');
}

// Tie the operands the opcode ties, and mark the results it writes early: the
// text has neither.
bool Parser::finishOperation(Operation &Op) {
  for (const OperandSpec &Spec : Op.Name->Specs) {
    if (Spec.Kind != OperandSpec::WriteRegister)
      continue;
    unsigned Index = Spec.Index;
    if (Spec.EarlyClobber && Index < Op.Results.size() &&
        Op.Results[Index]->Type.isRegister())
      Op.Results[Index]->Type.EarlyClobber = true;
    if (Spec.TiedTo < 0)
      continue;
    if (Index >= Op.Results.size() ||
        unsigned(Spec.TiedTo) >= Op.Operands.size())
      return fail("x." + Op.Name->Name +
                  ": too few operands for its tied result");
    Constraint &Result = Op.Results[Index]->Type;
    Constraint &Tied = Op.Operands[Spec.TiedTo]->C;
    // Both in one register: the tie holds by itself.
    if (Result.Kind == Constraint::FixedReg &&
        Tied.Kind == Constraint::FixedReg && Result.Reg == Tied.Reg)
      continue;
    if (Result.Kind != Constraint::RegClass ||
        Tied.Kind != Constraint::RegClass)
      return fail("x." + Op.Name->Name +
                  ": a tied operand needs a register class");
    Tied.TiedTo = Index;
    Result.TiedTo = Spec.TiedTo;
  }
  std::string Problem = Tgt.finishOperation(Op);
  return !Problem.empty() && fail(Problem);
}

Expected<std::unique_ptr<MIModule>> lindwurm::parseModule(StringRef Text,
                                                          const Target &Tgt) {
  return Parser(Text, Tgt).parse();
}
