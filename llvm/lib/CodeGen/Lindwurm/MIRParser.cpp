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
  Token scanQuoted();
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
      return scanQuoted();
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
    return scanQuoted();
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

// Only `\HH`, a byte, is an escape.
Token Scanner::scanQuoted() {
  next();
  Token T;
  T.Kind = Token::QuotedName;
  while (peek() != '"') {
    if (atEnd() || peek() == '\n')
      return error("unterminated quoted name");
    char C = peek();
    next();
    if (C == '\\') {
      StringRef Digits = Input.substr(Pos, 2);
      if (Digits.size() != 2 || !all_of(Digits, isHexDigit))
        return error("expected two hex digits in an escape");
      C = hexFromNibbles(Digits[0], Digits[1]);
      Pos += 2;
    }
    T.Text += C;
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
    T.Value = Negative ? -Magnitude : Magnitude;
  }
  return T;
}

namespace {
class Parser {
  Scanner S;
  const Target &Tgt;
  const RegisterTable &Regs;
  MIFunctions Functions;
  MIFunction *F = nullptr;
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
    ConstantAddress *Address = nullptr;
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

  Expected<MIFunctions> parse() {
    if (parseFunctions()) {
      // The scanner knows what was wrong with an error token.
      const std::string &Message =
          S.ErrorMessage.empty() ? ErrorMessage : S.ErrorMessage;
      return createStringError(inconvertibleErrorCode(), Message);
    }
    return std::move(Functions);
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
    if (!tok().FitsInt64 || tok().Value < 0 || uint64_t(tok().Value) > Max)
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

  bool parseFunctions();
  bool parseFunction();
  bool parseSubtarget();
  bool parseFrame();
  bool parseJumpTables();
  bool parseBlock();
  bool parseEdge(Block &B);
  bool parseOperation(Block &B);
  bool parseOperand(Operation &Op);
  bool parseAnnotation(bool ForResult, Constraint &C);
  bool parseRegister(bool Sigil, unsigned &Reg);
  bool lookupClass(StringRef Name, unsigned &Class);
  bool parseSubRegIndex(unsigned &SubReg);
  bool parseSymbol(std::string &Kind, std::string &Name);
  bool parseProbabilities(SmallVectorImpl<uint32_t> &Numerators);
  bool parseSuccessorProbabilities(const OperationName &Name, Block &B);
  bool parseConstantAddress(ConstantAddress &Address);
  bool parseAddress(AddressMode &Address);
  bool parseField(const PropertyField &Field, Property &P);
  bool parseProperties(Operation &Op, Block &B);
  bool finishOperation(Operation &Op);
  bool resolveReferences();
};
} // namespace

bool Parser::parseFunctions() {
  advance();
  skipNewlines();
  while (tok().Kind != Token::EndOfInput) {
    if (parseFunction())
      return true;
    skipNewlines();
  }
  return tok().Kind == Token::Error;
}

bool Parser::parseFunction() {
  if (!maybeKeyword("func"))
    return fail("expected 'func', got '" + tok().describe() + "'");
  F = Functions
          .emplace_back(std::make_unique<MIFunction>(
              Tgt, Tgt.getSubtargetInfo("", "", "")))
          .get();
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
    if (maybeKeyword("subtarget")) {
      if (parseSubtarget())
        return true;
    } else if (maybeKeyword("frame")) {
      if (parseFrame())
        return true;
    } else if (maybeKeyword("jump_tables")) {
      if (parseJumpTables())
        return true;
    } else if (parseBlock()) {
      return true;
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
                    "unknown stack slot '" + Reference.Name +
                        "'; globals require @");
    Reference.Address->SymbolKind = ConstantAddress::Slot;
    Reference.Address->Object = Slot;
    Reference.Address->Reloc = Relocation::StackAddress;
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

// `subtarget cpu="haswell", tune="generic", features="+bmi"`, each if any.
bool Parser::parseSubtarget() {
  std::string CPU, TuneCPU, Features;
  do {
    std::string Key;
    if (expectName(Key, "cpu, tune or features") || expect('='))
      return true;
    std::string *Value = StringSwitch<std::string *>(Key)
                             .Case("cpu", &CPU)
                             .Case("tune", &TuneCPU)
                             .Case("features", &Features)
                             .Default(nullptr);
    if (!Value)
      return fail("unknown subtarget key '" + Key + "'");
    if (expectName(*Value, "a string"))
      return true;
  } while (maybe(','));
  F->STI = &Tgt.getSubtargetInfo(CPU, TuneCPU, Features);
  return false;
}

// `frame { name: size=8, align=8 ... }`
bool Parser::parseFrame() {
  if (expect('{'))
    return true;
  skipNewlines();
  while (!tok().is('}')) {
    std::string Name;
    if (expectName(Name, "a slot name"))
      return true;
    uint64_t Size, Alignment;
    if (expect(':') || expectKeywordNumber("size", Size) || expect(',') ||
        expectKeywordNumber("align", Alignment))
      return true;
    StackObject &Slot = F->createStackObject(Size, Alignment);
    while (maybe(',')) {
      std::string Kind;
      int64_t Offset;
      if (expectName(Kind, "a slot attribute") || expect('=') ||
          expectNumber(Offset, "a stack offset"))
        return true;
      if (Kind == "incoming") {
        Slot.HasIncomingOffset = true;
        Slot.IncomingOffset = Offset;
      } else if (Kind == "outgoing") {
        Slot.HasOutgoingOffset = true;
        Slot.OutgoingOffset = Offset;
      } else {
        return fail("expected incoming or outgoing");
      }
    }
    if (!Slots.try_emplace(Name, &Slot).second)
      return fail("slot '" + Name + "' is declared twice");
    F->registerStackObject(Slot, Name);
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
      if (expectValueName(ArgumentName))
        return true;
      bool Numbered = ValueNumbered;
      if (parseAnnotation(/*ForResult=*/true, Type))
        return true;
      if (defineValue(B.addArgument(Type), ArgumentName, Numbered))
        return true;
      if (!maybe(',')) {
        if (expect(')'))
          return true;
        break;
      }
    }
  }

  if (maybeKeyword("landing_pad"))
    B.Props.LandingPad = true;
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
  StringRef Name = Spelling;
  Reg = Name.consume_front("x.") ? Regs.lookupRegister(Name) : 0;
  if (!Reg)
    return fail("unknown x86 register '$" + Spelling + "'");
  return false;
}

bool Parser::lookupClass(StringRef Name, unsigned &Class) {
  StringRef Member = Name;
  Class = Member.consume_front("x.") ? Regs.lookupClass(Member) : NoClass;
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
bool Parser::parseAnnotation(bool ForResult, Constraint &C) {
  if (expect(':'))
    return true;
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
  };
  SmallVector<ResultInfo, 4> Results;
  if (tok().is('%')) {
    do {
      ResultInfo &Result = Results.emplace_back();
      if (expectValueName(Result.Name))
        return true;
      Result.Numbered = ValueNumbered;
      if (parseAnnotation(/*ForResult=*/true, Result.Type))
        return true;
    } while (maybe(','));
    if (expect('='))
      return true;
  }
  std::string Opcode;
  if (expectName(Opcode, "an operation name or '%name' result"))
    return true;
  const OperationName *OpName = nullptr;
  StringRef Name = Opcode;
  if (Name.consume_front("x.")) {
    OpName = Tgt.lookupOperation(Name);
  } else if (Name.consume_front("g.")) {
    for (const OperationName *Generic :
         {&GenericOp::ArbitraryState, &GenericOp::Arbitrary,
          &GenericOp::StateJoin, &GenericOp::FrameSetup})
      if (Generic->Name == Name)
        OpName = Generic;
  }
  if (!OpName)
    return fail("unknown operation '" + Opcode + "'");

  Operation &Op = F->createOperation(*OpName);
  if (parseProperties(Op, B))
    return true;
  B.Operations.push_back(F->Alloc, &Op);
  Op.Parent = &B;
  for (ResultInfo &Result : Results)
    if (defineValue(Op.addResult(Result.Type), Result.Name, Result.Numbered))
      return true;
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
  if (parseAnnotation(/*ForResult=*/false, C))
    return true;
  ValueReferences.push_back({&Op.addOperand(C), Name, Numbered, Line});
  return false;
}

// `$x.equal` or `$x.segment.fs`.
bool Parser::parseSymbol(std::string &Kind, std::string &Name) {
  std::string Symbol;
  if (expect('$') || expectName(Symbol, "a symbolic constant (namespace.name)"))
    return true;
  SmallVector<StringRef, 3> Parts;
  StringRef(Symbol).split(Parts, '.');
  if ((Parts.size() != 2 && Parts.size() != 3) || Parts[0] != "x")
    return fail("unknown symbolic constant '$" + Symbol + "'");
  Kind = Parts.size() == 3 ? Parts[1].str() : "cc";
  Name = Parts.back().str();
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

// `probabilities=(...)`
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
    SlotReferences.push_back({&Address, Symbol, Line});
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

bool Parser::parseField(const PropertyField &Field, Property &P) {
  switch (Field.Kind) {
  case PropertyKind::Int:
    return expectNumber(P.Int, "an immediate");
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
      return expectNumber(P.Int, "an immediate");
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
  }
  llvm_unreachable("not a positional field");
}

// `[value, ...]` in the order of the opcode's fields, ahead of the operands.
// A terminator's block keeps the probabilities of its edges there too.
bool Parser::parseProperties(Operation &Op, Block &B) {
  const OperationName &Name = *Op.Name;
  ArrayRef<PropertyField> Fields = Name.Fields;
  if (Fields.empty()) {
    if (maybe('['))
      return parseSuccessorProbabilities(Name, B) || expect(']');
    return false;
  }
  if (!maybe('['))
    return fail("expected '[' before the properties of " + Name.Name);
  for (unsigned I = 0, E = Fields.size(); I != E; ++I)
    if ((I && expect(',')) || parseField(Fields[I], Op.Props[I]))
      return true;
  if (maybe(',') && parseSuccessorProbabilities(Name, B))
    return true;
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
  return false;
}

Expected<MIFunctions> lindwurm::parseFunctions(StringRef Text,
                                               const Target &Tgt) {
  return Parser(Text, Tgt).parse();
}
