//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AsmLexer.h"
#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/Format.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace cir;
using namespace cir::detail;

// The op that defines a forward-referenced value until its definition is seen.
static const OpInfo placeholderInfo{"",      ~0u,     0,       0,       0,
                                    {},      {},      {},      {},      {},
                                    nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, nullptr};

static constexpr unsigned maxIntegerWidth = (1 << 24) - 1;

namespace {
// Drops the uses of values and blocks in the regions of an op that could not be
// parsed: other operations may refer to them.
struct CleanupRegions {
  OperationState &state;
  ~CleanupRegions() {
    for (std::unique_ptr<Region> &region : state.regions)
      if (region)
        for (Block &block : *region)
          block.dropAllDefinedValueUses();
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// ParserImpl
//===----------------------------------------------------------------------===//

namespace cir::detail {
class ParserImpl {
public:
  using Argument = OpAsmParser::Argument;
  using Delimiter = AsmParser::Delimiter;
  using UnresolvedOperand = OpAsmParser::UnresolvedOperand;

  // `topLevelOp` has one region with one block, which receives the operations.
  ParserImpl(const llvm::SourceMgr &sourceMgr, Context *context,
             Operation &topLevelOp);
  ~ParserImpl();
  ParseResult parseTopLevel();

  Context *getContext() const { return builder.getContext(); }

  // Tokens and diagnostics.
  const Token &getToken() const { return curToken; }
  void consumeToken() {
    assert(curToken.isNot(Token::eof, Token::error) &&
           "should not advance past EOF or errors");
    curToken = lexer.lexToken();
  }
  bool consumeIf(Token::Kind kind) {
    if (curToken.isNot(kind))
      return false;
    consumeToken();
    return true;
  }
  void resetToken(const char *ptr) {
    lexer.resetPointer(ptr);
    curToken = lexer.lexToken();
  }
  ParseResult parseToken(Token::Kind kind, const Twine &message) {
    if (consumeIf(kind))
      return success();
    return emitWrongTokenError(message);
  }
  Location getEncodedSourceLocation(SMLoc loc) {
    return lexer.getEncodedSourceLocation(loc);
  }
  InFlightDiagnostic emitError(const Twine &message = {});
  InFlightDiagnostic emitError(SMLoc loc, const Twine &message = {});
  // Reports an unexpected token. If it starts a line, the error is at the end
  // of the previous one, where the expected token is missing.
  InFlightDiagnostic emitWrongTokenError(const Twine &message);

  // Lists, keywords and literals.
  ParseResult parseCommaSeparatedList(Delimiter delimiter,
                                      function_ref<ParseResult()> parseElt,
                                      StringRef context = {});
  ParseResult parseCommaSeparatedList(function_ref<ParseResult()> parseElt) {
    return parseCommaSeparatedList(Delimiter::None, parseElt);
  }
  ParseResult parseOptionalKeyword(StringRef *keyword);
  ParseResult parseOptionalString(std::string *string);
  OptionalParseResult parseOptionalInteger(APInt &result);
  ParseResult parseFloatFromLiteral(APFloat &result, const Token &tok,
                                    bool isNegative);

  // Types.
  Type parseType();
  OptionalParseResult parseOptionalType(Type &type);
  ParseResult parseTypeListNoParens(SmallVectorImpl<Type> &types);
  ParseResult parseTypeListParens(SmallVectorImpl<Type> &types);
  ParseResult parseFunctionResultTypes(SmallVectorImpl<Type> &types);
  ParseResult parseFunctionType(SmallVectorImpl<Type> &inputs,
                                SmallVectorImpl<Type> &results);

  // Attributes and locations.
  Attribute parseAttribute(Type type = {});
  OptionalParseResult parseOptionalAttribute(Attribute &attr, Type type);
  ParseResult parseAttributeDict(NamedAttrList &attributes);
  ParseResult parseLocationInstance(LocationAttr &loc);
  // `loc(...)`, which may name an alias that is defined later. `loc` is null
  // if there is none.
  ParseResult parseOptionalLocationSpecifier(LocationAttr &loc);

  // Values.
  ParseResult parseSSAUse(UnresolvedOperand &result,
                          bool allowResultNumber = true);
  ParseResult
  parseOptionalSSAUseList(SmallVectorImpl<UnresolvedOperand> &results);
  ParseResult parseOptionalSSAUseAndTypeList(SmallVectorImpl<Value> &results);
  // Null after an error.
  Value resolveSSAUse(UnresolvedOperand use, Type type);

  // Operations, regions and blocks.
  ParseResult parseOperation();
  ParseResult parseRegion(Region &region, ArrayRef<Argument> arguments,
                          bool isIsolated = false);
  ParseResult parseSuccessor(Block *&dest);
  // Extends `body` from the `<` at the current token to its matching `>`.
  ParseResult parseDialectSymbolBody(StringRef &body);

  Builder builder;
  // What the running parse hook sees. `opName` is empty if it is the one of an
  // attribute or type.
  struct HookState {
    SMLoc nameLoc;
    StringRef opName;
    bool emittedError = false;
  };
  HookState hook;
  SetVector<const void *> cyclicParsingStack;

private:
  Type parseIntegerType();
  Type parseExtendedType();
  Attribute parseExtendedAttr(Type type);
  template <typename T>
  T parseExtendedSymbol(
      const DenseMap<StringRef, T> &aliases,
      function_ref<T(StringRef dialect, StringRef data, SMLoc loc)> create);
  // Runs `parse` on the text at `data`, then returns to the current token.
  template <typename T>
  T parseDialectSymbol(StringRef data,
                       function_ref<T(AsmParser &, SMLoc loc)> parse);

  Attribute parseNumberAttr(Type type, bool isNegative);
  Attribute parseDenseArrayAttr();
  Attribute parseDistinctAttr(Type type);
  ParseResult parseCallSiteLocation(LocationAttr &loc);
  ParseResult parseFusedLocation(LocationAttr &loc);
  ParseResult parseNameOrFileLineColLocation(LocationAttr &loc);

  ParseResult parseAttributeAliasDef();
  ParseResult parseTypeAliasDef();
  // Reports what only the end of the input can show, then verifies.
  ParseResult finalize();

  // The name, number of results and location of `%name:2`.
  struct ResultRecord {
    StringRef name;
    unsigned count;
    SMLoc loc;
  };
  Operation *parseGenericOperation();
  Operation *parseCustomOperation();
  ParseResult parseGenericOperationAfterName(OperationState &state);
  ParseResult setFields(OperationState &state, ArrayRef<NamedAttribute> attrs,
                        Attribute properties);
  Operation *createOperation(OperationState &state);

  ParseResult parseRegionBody(Region &region, ArrayRef<Argument> arguments,
                              bool isIsolated);
  ParseResult parseBlock(Block *&block);
  ParseResult parseBlockBody(Block *block);
  ParseResult parseBlockArgList(Block *owner);

  struct ValueDefinition {
    Value value;
    // Of the definition, or of the first use if there is none yet.
    SMLoc loc;
  };
  // A name scope that hides the names outside, with the scopes nested in it.
  struct IsolatedScope {
    DenseMap<StringRef, SmallVector<ValueDefinition, 1>> values;
    // The names defined in each scope.
    SmallVector<SmallVector<StringRef>, 2> scopes;
  };
  void pushSSANameScope(bool isIsolated);
  ParseResult popSSANameScope();
  ParseResult addDefinition(UnresolvedOperand use, Value value);

  Lexer lexer;
  Token curToken;

  DenseMap<StringRef, Attribute> attributeAliases;
  DenseMap<StringRef, Type> typeAliases;
  DenseMap<uint64_t, DistinctAttr> distinctAttrs;
  // The alias uses that stand for a location that is not defined yet.
  struct DeferredLoc {
    SMLoc loc;
    StringRef alias;
  };
  DenseMap<Attribute, DeferredLoc> deferredLocs;

  SmallVector<IsolatedScope, 2> isolatedScopes;
  struct BlockScope {
    DenseMap<StringRef, Block *> blocks;
    // The referenced blocks without a definition, and their first use.
    MapVector<Block *, SMLoc> forwardRefs;
  };
  SmallVector<BlockScope, 2> blockScopes;
  DenseMap<Value, SMLoc> forwardRefPlaceholders;
  // Kept until the end: hooks may hold on to a placeholder that has been
  // replaced.
  SmallVector<Operation *> forwardRefOps;

  // Where parsed operations go.
  Block *insertionBlock;
  // Prepended to op names without a dot.
  StringRef defaultDialect = "builtin";
  Operation &topLevelOp;
};
} // namespace cir::detail

ParserImpl::ParserImpl(const llvm::SourceMgr &sourceMgr, Context *context,
                       Operation &topLevelOp)
    : builder(context), lexer(sourceMgr, context), curToken(lexer.lexToken()),
      insertionBlock(&topLevelOp.getRegion(0).front()), topLevelOp(topLevelOp) {
  pushSSANameScope(/*isIsolated=*/true);
}

ParserImpl::~ParserImpl() {
  for (Operation *op : forwardRefOps) {
    op->getResult(0).dropAllUses();
    op->destroy();
  }
  for (BlockScope &scope : blockScopes) {
    for (auto &[block, loc] : scope.forwardRefs) {
      block->dropAllDefinedValueUses();
      delete block;
    }
  }
}

InFlightDiagnostic ParserImpl::emitError(const Twine &message) {
  SMLoc loc = curToken.getLoc();
  if (curToken.is(Token::eof))
    loc = SMLoc::getFromPointer(loc.getPointer() - 1);
  return emitError(loc, message);
}

InFlightDiagnostic ParserImpl::emitError(SMLoc loc, const Twine &message) {
  InFlightDiagnostic diag =
      cir::emitError(getEncodedSourceLocation(loc), message);
  // The lexer has reported the cause.
  if (curToken.is(Token::error))
    diag.abandon();
  return diag;
}

// Returns the position of the `//` that starts a comment, or npos.
static size_t findCommentStart(StringRef line) {
  bool inString = false;
  for (size_t i = 0, e = line.size(); i < e; ++i) {
    char c = line[i];
    if (inString && c == '\\')
      ++i;
    else if (c == '"')
      inString = !inString;
    else if (!inString && c == '/' && i + 1 < e && line[i + 1] == '/')
      return i;
  }
  return StringRef::npos;
}

InFlightDiagnostic ParserImpl::emitWrongTokenError(const Twine &message) {
  SMLoc originalLoc = curToken.getLoc();
  if (curToken.is(Token::eof))
    originalLoc = SMLoc::getFromPointer(originalLoc.getPointer() - 1);

  StringRef text(lexer.getBufferBegin(),
                 originalLoc.getPointer() - lexer.getBufferBegin());
  while (true) {
    text = text.rtrim(" \t");
    if (text.empty())
      return emitError(originalLoc, message);
    if (text.back() != '\n' && text.back() != '\r')
      return emitError(SMLoc::getFromPointer(text.end()), message);

    text = text.drop_back();
    StringRef line = text;
    size_t newline = line.find_last_of("\n\r");
    if (newline != StringRef::npos)
      line = line.drop_front(newline);
    size_t comment = findCommentStart(line);
    if (comment != StringRef::npos)
      text = text.drop_back(line.size() - comment);
  }
}

static InFlightDiagnostic withNote(InFlightDiagnostic &&diag, Location noteLoc,
                                   function_ref<void(Diagnostic &)> note) {
  if (diag.getUnderlyingDiagnostic())
    note(diag.attachNote(noteLoc));
  return std::move(diag);
}

ParseResult
ParserImpl::parseCommaSeparatedList(Delimiter delimiter,
                                    function_ref<ParseResult()> parseElt,
                                    StringRef context) {
  struct Brackets {
    Token::Kind left, right;
    StringRef leftMessage, rightMessage;
  } b;
  bool isOptional = false;
  switch (delimiter) {
  case Delimiter::None:
    do
      if (parseElt())
        return failure();
    while (consumeIf(Token::comma));
    return success();
  case Delimiter::OptionalParen:
    isOptional = true;
    [[fallthrough]];
  case Delimiter::Paren:
    b = {Token::l_paren, Token::r_paren, "expected '('", "expected ')'"};
    break;
  case Delimiter::OptionalLessGreater:
    isOptional = true;
    [[fallthrough]];
  case Delimiter::LessGreater:
    b = {Token::less, Token::greater, "expected '<'", "expected '>'"};
    break;
  case Delimiter::OptionalSquare:
    isOptional = true;
    [[fallthrough]];
  case Delimiter::Square:
    b = {Token::l_square, Token::r_square, "expected '['", "expected ']'"};
    break;
  case Delimiter::OptionalBraces:
    isOptional = true;
    [[fallthrough]];
  case Delimiter::Braces:
    b = {Token::l_brace, Token::r_brace, "expected '{'", "expected '}'"};
    break;
  }
  if (isOptional && curToken.isNot(b.left))
    return success();
  if (parseToken(b.left, b.leftMessage + context))
    return failure();
  if (consumeIf(b.right))
    return success();
  if (parseCommaSeparatedList(parseElt))
    return failure();
  return parseToken(b.right, b.rightMessage + context);
}

ParseResult ParserImpl::parseOptionalKeyword(StringRef *keyword) {
  if (!curToken.isWord())
    return failure();
  *keyword = curToken.getSpelling();
  consumeToken();
  return success();
}

ParseResult ParserImpl::parseOptionalString(std::string *string) {
  if (curToken.isNot(Token::string))
    return failure();
  if (string)
    *string = curToken.getStringValue();
  consumeToken();
  return success();
}

OptionalParseResult ParserImpl::parseOptionalInteger(APInt &result) {
  // Two bits, so that `true` is positive.
  if (consumeIf(Token::kw_false)) {
    result = APInt(2, 0);
    return success();
  }
  if (consumeIf(Token::kw_true)) {
    result = APInt(2, 1);
    return success();
  }
  if (curToken.isNot(Token::integer, Token::minus))
    return std::nullopt;

  bool negative = consumeIf(Token::minus);
  Token tok = curToken;
  if (parseToken(Token::integer, "expected integer value"))
    return failure();
  StringRef spelling = tok.getSpelling();
  if (spelling.getAsInteger(Token::isHex(spelling) ? 0 : 10, result))
    return ParseResult(emitError(tok.getLoc(), "integer value too large"));
  // Leave room for the sign.
  if (result.isNegative())
    result = result.zext(result.getBitWidth() + 1);
  if (negative)
    result.negate();
  return success();
}

ParseResult ParserImpl::parseFloatFromLiteral(APFloat &result, const Token &tok,
                                              bool isNegative) {
  const llvm::fltSemantics &semantics = result.getSemantics();
  if (tok.is(Token::floatliteral)) {
    llvm::cantFail(result.convertFromString(tok.getSpelling(),
                                            APFloat::rmNearestTiesToEven));
    if (isNegative)
      result.changeSign();
    return success();
  }
  if (tok.isNot(Token::integer))
    return emitError(tok.getLoc(), "expected floating point literal");

  // A hexadecimal literal gives the bits.
  if (!Token::isHex(tok.getSpelling()))
    return withNote(
        emitError(tok.getLoc(), "unexpected decimal integer literal for a "
                                "floating point value"),
        getEncodedSourceLocation(tok.getLoc()), [](Diagnostic &note) {
          note << "add a trailing dot to make the literal a float";
        });
  if (isNegative)
    return emitError(tok.getLoc(), "hexadecimal float literal should not have "
                                   "a leading minus");
  APInt bits;
  unsigned width = APFloat::semanticsSizeInBits(semantics);
  if (tok.getSpelling().getAsInteger(0, bits) || bits.getActiveBits() > width)
    return emitError(tok.getLoc(),
                     "hexadecimal float constant out of range for type");
  result = APFloat(semantics, bits.zextOrTrunc(width));
  return success();
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

Type ParserImpl::parseIntegerType() {
  StringRef spelling = curToken.getSpelling();
  IntegerType::SignednessSemantics signedness =
      spelling.consume_front("s")   ? IntegerType::Signed
      : spelling.consume_front("u") ? IntegerType::Unsigned
                                    : IntegerType::Signless;
  unsigned width;
  // Width 0 is taken by `index`.
  if (spelling.drop_front().getAsInteger(10, width) || !width)
    return emitError("invalid integer width"), nullptr;
  if (width > maxIntegerWidth) {
    emitError("integer bitwidth is limited to ") << maxIntegerWidth << " bits";
    return nullptr;
  }
  consumeToken();
  return IntegerType::get(getContext(), width, signedness);
}

Type ParserImpl::parseType() {
  switch (curToken.getKind()) {
  case Token::inttype:
    return parseIntegerType();
  case Token::kw_index:
    consumeToken();
    return IntegerType::getIndex(getContext());
  case Token::kw_token:
    consumeToken();
    return TokenType::get(getContext());
  case Token::exclamation_identifier:
    return parseExtendedType();
  case Token::l_paren: {
    SMLoc loc = curToken.getLoc();
    SmallVector<Type> inputs, results;
    if (succeeded(parseFunctionType(inputs, results)))
      emitError(loc, "function types are not supported");
    return nullptr;
  }
  default:
    return emitWrongTokenError("expected non-function type"), nullptr;
  }
}

OptionalParseResult ParserImpl::parseOptionalType(Type &type) {
  if (!curToken.isAny(Token::l_paren, Token::inttype, Token::kw_index,
                      Token::kw_token, Token::exclamation_identifier))
    return std::nullopt;
  return success(bool(type = parseType()));
}

ParseResult ParserImpl::parseTypeListNoParens(SmallVectorImpl<Type> &types) {
  return parseCommaSeparatedList([&]() -> ParseResult {
    types.push_back(parseType());
    return success(bool(types.back()));
  });
}

ParseResult ParserImpl::parseTypeListParens(SmallVectorImpl<Type> &types) {
  if (parseToken(Token::l_paren, "expected '('"))
    return failure();
  if (consumeIf(Token::r_paren))
    return success();
  return failure(parseTypeListNoParens(types) ||
                 parseToken(Token::r_paren, "expected ')'"));
}

ParseResult ParserImpl::parseFunctionResultTypes(SmallVectorImpl<Type> &types) {
  if (curToken.is(Token::l_paren))
    return parseTypeListParens(types);
  types.push_back(parseType());
  return success(bool(types.back()));
}

ParseResult ParserImpl::parseFunctionType(SmallVectorImpl<Type> &inputs,
                                          SmallVectorImpl<Type> &results) {
  return failure(parseTypeListParens(inputs) ||
                 parseToken(Token::arrow, "expected '->' in function type") ||
                 parseFunctionResultTypes(results));
}

//===----------------------------------------------------------------------===//
// `!dialect.x`, `#dialect.x` and aliases
//===----------------------------------------------------------------------===//

// The contents are free text in which brackets and strings balance.
ParseResult ParserImpl::parseDialectSymbolBody(StringRef &body) {
  const char *ptr = curToken.getSpelling().data();
  const char *end = lexer.getBufferEnd();
  SmallVector<char, 8> nesting;
  auto emitPunctError = [&]() -> ParseResult {
    return emitError() << "unbalanced '" << nesting.back()
                       << "' character in pretty dialect name";
  };
  do {
    if (ptr == end)
      return emitPunctError();
    char open = 0;
    switch (char c = *ptr++) {
    case '\0':
      return emitPunctError();
    case '<':
    case '[':
    case '(':
    case '{':
      nesting.push_back(c);
      break;
    case '-':
      if (ptr != end && *ptr == '>')
        ++ptr;
      break;
    case '>':
      open = '<';
      break;
    case ']':
      open = '[';
      break;
    case ')':
      open = '(';
      break;
    case '}':
      open = '{';
      break;
    case '"':
      resetToken(ptr - 1);
      if (curToken.isNot(Token::string))
        return failure();
      ptr = curToken.getEndLoc().getPointer();
      break;
    default:
      break;
    }
    if (open) {
      if (nesting.back() != open)
        return emitPunctError();
      nesting.pop_back();
    }
  } while (!nesting.empty());

  resetToken(ptr);
  body = StringRef(body.data(), ptr - body.data());
  return success();
}

template <typename T>
T ParserImpl::parseExtendedSymbol(
    const DenseMap<StringRef, T> &aliases,
    function_ref<T(StringRef dialect, StringRef data, SMLoc loc)> create) {
  SMLoc loc = curToken.getLoc();
  StringRef identifier = curToken.getSpelling().drop_front();
  consumeToken();

  auto [dialect, data] = identifier.split('.');
  bool hasDot = dialect.size() != identifier.size();
  bool hasBody = curToken.is(Token::less) &&
                 identifier.end() == curToken.getLoc().getPointer();
  if (!hasDot && !hasBody) {
    auto it = aliases.find(identifier);
    if (it != aliases.end())
      return it->second;
    emitWrongTokenError("undefined symbol alias id '" + identifier + "'");
    return nullptr;
  }

  if (hasDot) {
    loc = SMLoc::getFromPointer(data.data());
    if (hasBody && parseDialectSymbolBody(data))
      return nullptr;
  } else {
    // `!dialect<x<...>>`, the same as `!dialect.x<...>`.
    data = StringRef(dialect.end(), 0);
    if (parseDialectSymbolBody(data))
      return nullptr;
    data = data.drop_front().drop_back();
  }
  return create(dialect, data, loc);
}

template <typename T>
T ParserImpl::parseDialectSymbol(
    StringRef data, function_ref<T(AsmParser &, SMLoc loc)> parse) {
  const char *position = curToken.getLoc().getPointer();
  resetToken(data.data());
  llvm::SaveAndRestore<HookState> restore(hook, {curToken.getLoc(), ""});
  AsmParser parser(*this);
  T result = parse(parser, curToken.getLoc());
  resetToken(position);
  return result;
}

Type ParserImpl::parseExtendedType() {
  return parseExtendedSymbol<Type>(
      typeAliases, [&](StringRef dialect, StringRef data, SMLoc loc) -> Type {
        if (dialect != "cir") {
          emitError(loc) << "`!\"" << dialect << "\"<\"" << data
                         << "\">` type created with unregistered dialect";
          return nullptr;
        }
        return parseDialectSymbol<Type>(
            data, [](AsmParser &parser, SMLoc loc) -> Type {
              StringRef mnemonic;
              if (parser.parseKeyword(&mnemonic))
                return nullptr;
              return parseCIRType(parser, mnemonic, loc);
            });
      });
}

Attribute ParserImpl::parseExtendedAttr(Type type) {
  Attribute attr = parseExtendedSymbol<Attribute>(
      attributeAliases,
      [&](StringRef dialect, StringRef data, SMLoc loc) -> Attribute {
        Type attrType = type;
        if (consumeIf(Token::colon) && !(attrType = parseType()))
          return nullptr;
        if (dialect != "cir" && dialect != "dlti") {
          InFlightDiagnostic diag = emitError(loc);
          diag << "#\"" << dialect << "\"<\"" << data << "\"> : ";
          if (attrType)
            diag << attrType;
          else
            diag << "none";
          diag << " attribute created with unregistered dialect";
          return nullptr;
        }
        return parseDialectSymbol<Attribute>(
            data, [&](AsmParser &parser, SMLoc loc) -> Attribute {
              StringRef mnemonic;
              if (parser.parseKeyword(&mnemonic))
                return nullptr;
              return dialect == "cir"
                         ? parseCIRAttribute(parser, mnemonic, loc, attrType)
                         : parseDLTIAttribute(parser, mnemonic, loc);
            });
      });
  auto typed = dyn_cast_or_null<TypedAttr>(attr);
  if (type && typed && typed.getType() != type) {
    emitError("attribute type different than expected: expected ")
        << type << ", but got " << typed.getType();
    return nullptr;
  }
  return attr;
}

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

// The value of a literal as an integer of the type, or nullopt if it does not
// fit.
static std::optional<APInt>
buildAttributeAPInt(IntegerType type, bool isNegative, StringRef spelling) {
  APInt result;
  if (spelling.getAsInteger(Token::isHex(spelling) ? 0 : 10, result))
    return std::nullopt;
  unsigned width = type.isIndex() ? 64 : type.getWidth();
  if (result.getActiveBits() > width)
    return std::nullopt;
  result = result.zextOrTrunc(width);
  if (isNegative) {
    result.negate();
    if (!result.isSignBitSet())
      return std::nullopt;
  } else if ((type.isSigned() || type.isIndex()) && result.isSignBitSet()) {
    return std::nullopt;
  }
  return result;
}

// The current token is an integer or float literal.
Attribute ParserImpl::parseNumberAttr(Type type, bool isNegative) {
  Token tok = curToken;
  consumeToken();
  bool isFloat = tok.is(Token::floatliteral);
  if (!type) {
    if (!consumeIf(Token::colon))
      type = isFloat ? Type() : builder.getI64Type();
    else if (consumeIf(Token::kw_f64))
      isFloat = true;
    else if (!(type = parseType()))
      return nullptr;
  }

  if (isFloat) {
    if (type)
      return emitError("floating point value not valid for specified type"),
             nullptr;
    APFloat value(0.0);
    if (parseFloatFromLiteral(value, tok, isNegative))
      return nullptr;
    return F64Attr::get(getContext(), value.convertToDouble());
  }

  auto intTy = dyn_cast<IntegerType>(type);
  if (!intTy)
    return emitError(tok.getLoc(),
                     "integer literal not valid for specified type"),
           nullptr;
  if (isNegative && intTy.isUnsigned())
    return emitError(
               tok.getLoc(),
               "negative integer literal not valid for unsigned integer type"),
           nullptr;
  std::optional<APInt> value =
      buildAttributeAPInt(intTy, isNegative, tok.getSpelling());
  if (!value)
    return emitError(tok.getLoc(),
                     "integer constant out of range for attribute"),
           nullptr;
  return IntegerAttr::get(intTy, *value);
}

// `array<i32: 1, 2>`
Attribute ParserImpl::parseDenseArrayAttr() {
  consumeToken();
  if (parseToken(Token::less, "expected '<' after 'array'"))
    return nullptr;
  SMLoc typeLoc = curToken.getLoc();
  Type eltType = parseType();
  if (!eltType)
    return emitError(typeLoc, "expected an integer or floating point type"),
           nullptr;
  auto type = dyn_cast<IntegerType>(eltType);
  if (!type || type.isIndex()) {
    emitError(typeLoc, "expected integer or float type, got: ") << eltType;
    return nullptr;
  }
  if (type.getWidth() != 1 && type.getWidth() % 8)
    return emitError(typeLoc, "element type bitwidth must be a multiple of 8"),
           nullptr;
  if (!type.isSignless() ||
      !llvm::is_contained({1u, 8u, 32u, 64u}, type.getWidth())) {
    emitError(typeLoc, "unsupported dense array element type: ") << eltType;
    return nullptr;
  }

  SmallVector<int64_t> elts;
  auto parseElt = [&]() -> ParseResult {
    bool isNegative = consumeIf(Token::minus);
    Token tok = curToken;
    if (tok.isAny(Token::kw_true, Token::kw_false)) {
      if (type.getWidth() != 1)
        return emitError("expected i1 type for 'true' or 'false' values");
      elts.push_back(tok.is(Token::kw_true));
      consumeToken();
      return success();
    }
    if (!consumeIf(Token::integer))
      return emitError("expected integer literal");
    if (type.getWidth() == 1)
      return emitError("expected 'true' or 'false' values for i1 type");
    std::optional<APInt> value =
        buildAttributeAPInt(type, isNegative, tok.getSpelling());
    if (!value)
      return emitError("integer constant out of range");
    elts.push_back(value->getSExtValue());
    return success();
  };
  if (!consumeIf(Token::greater) &&
      (parseToken(Token::colon, "expected ':' after dense array type") ||
       parseCommaSeparatedList(parseElt) ||
       parseToken(Token::greater, "expected '>' to close an array attribute")))
    return nullptr;

  Context *ctx = getContext();
  switch (type.getWidth()) {
  case 1:
    return DenseBoolArrayAttr::get(ctx, llvm::to_vector_of<bool>(elts));
  case 8:
    return DenseI8ArrayAttr::get(ctx, llvm::to_vector_of<int8_t>(elts));
  case 32:
    return DenseI32ArrayAttr::get(ctx, llvm::to_vector_of<int32_t>(elts));
  default:
    return DenseI64ArrayAttr::get(ctx, elts);
  }
}

// `distinct[0]<attr>`. Equal numbers give one attribute.
Attribute ParserImpl::parseDistinctAttr(Type type) {
  SMLoc loc = curToken.getLoc();
  consumeToken();
  if (parseToken(Token::l_square, "expected '[' after 'distinct'"))
    return nullptr;
  Token tok = curToken;
  if (parseToken(Token::integer, "expected distinct ID"))
    return nullptr;
  std::optional<uint64_t> id = tok.getUnsignedValue<uint64_t>();
  if (!id)
    return emitError("expected an unsigned 64-bit integer"), nullptr;
  if (parseToken(Token::r_square, "expected ']' to close distinct ID") ||
      parseToken(Token::less, "expected '<' after distinct ID"))
    return nullptr;

  Attribute referenced;
  if (consumeIf(Token::greater)) {
    referenced = builder.getUnitAttr();
  } else {
    referenced = parseAttribute(type);
    if (!referenced)
      return emitError("expected attribute"), nullptr;
    if (parseToken(Token::greater, "expected '>' to close distinct attribute"))
      return nullptr;
  }

  DistinctAttr &attr = distinctAttrs[*id];
  if (!attr)
    attr = DistinctAttr::create(referenced);
  if (attr.getReferencedAttr() != referenced) {
    emitError(loc, "referenced attribute does not match previous definition: ")
        << attr.getReferencedAttr();
    return nullptr;
  }
  return attr;
}

Attribute ParserImpl::parseAttribute(Type type) {
  switch (curToken.getKind()) {
  case Token::l_square: {
    consumeToken();
    SmallVector<Attribute, 4> elts;
    if (!consumeIf(Token::r_square) &&
        (parseCommaSeparatedList([&]() -> ParseResult {
           elts.push_back(parseAttribute());
           return success(bool(elts.back()));
         }) ||
         parseToken(Token::r_square, "expected ',' or ']'")))
      return nullptr;
    return builder.getArrayAttr(elts);
  }
  case Token::l_brace: {
    NamedAttrList elts;
    if (parseAttributeDict(elts))
      return nullptr;
    return elts.getDictionary(getContext());
  }
  case Token::kw_array:
    return parseDenseArrayAttr();
  case Token::kw_distinct:
    return parseDistinctAttr(type);
  case Token::kw_false:
  case Token::kw_true: {
    bool value = curToken.is(Token::kw_true);
    consumeToken();
    return builder.getIntegerAttr(builder.getI1Type(), value);
  }
  case Token::kw_unit:
    consumeToken();
    return builder.getUnitAttr();
  case Token::kw_loc: {
    consumeToken();
    LocationAttr loc;
    if (parseToken(Token::l_paren, "expected '(' in inline location") ||
        parseLocationInstance(loc) ||
        parseToken(Token::r_paren, "expected ')' in inline location"))
      return nullptr;
    return loc;
  }
  case Token::hash_identifier:
    return parseExtendedAttr(type);
  case Token::floatliteral:
  case Token::integer:
    return parseNumberAttr(type, /*isNegative=*/false);
  case Token::minus:
    consumeToken();
    if (curToken.isAny(Token::integer, Token::floatliteral))
      return parseNumberAttr(type, /*isNegative=*/true);
    return emitWrongTokenError(
               "expected constant integer or floating point value"),
           nullptr;
  case Token::string: {
    std::string value = curToken.getStringValue();
    consumeToken();
    if (!type && consumeIf(Token::colon) && !(type = parseType()))
      return nullptr;
    return type ? StringAttr::get(value, type) : builder.getStringAttr(value);
  }
  case Token::at_identifier: {
    auto attr = SymbolRefAttr::get(getContext(), curToken.getSymbolReference());
    consumeToken();
    // A nested reference `@a::@b`, not `@a : type`.
    if (curToken.is(Token::colon) &&
        StringRef(curToken.getSpelling().data(),
                  lexer.getBufferEnd() - curToken.getSpelling().data())
            .starts_with("::"))
      return emitError("nested symbol references are not supported"), nullptr;
    return attr;
  }
  default:
    Type typeValue;
    OptionalParseResult result = parseOptionalType(typeValue);
    if (!result.has_value())
      return emitWrongTokenError("expected attribute value"), nullptr;
    return failed(*result) ? Attribute() : TypeAttr::get(typeValue);
  }
}

OptionalParseResult ParserImpl::parseOptionalAttribute(Attribute &attr,
                                                       Type type) {
  // Not `loc`, which is the location of an op whose attribute is absent.
  if (curToken.isAny(Token::at_identifier, Token::floatliteral, Token::integer,
                     Token::hash_identifier, Token::kw_false, Token::kw_true,
                     Token::kw_unit, Token::l_brace, Token::l_square,
                     Token::minus, Token::string)) {
    attr = parseAttribute(type);
    return success(bool(attr));
  }
  Type typeValue;
  OptionalParseResult result = parseOptionalType(typeValue);
  if (result.has_value() && succeeded(*result))
    attr = TypeAttr::get(typeValue);
  return result;
}

ParseResult ParserImpl::parseAttributeDict(NamedAttrList &attributes) {
  llvm::SmallDenseSet<StringAttr> seenKeys;
  return parseCommaSeparatedList(
      Delimiter::Braces,
      [&]() -> ParseResult {
        StringAttr name;
        if (curToken.is(Token::string))
          name = builder.getStringAttr(curToken.getStringValue());
        else if (curToken.isWord())
          name = builder.getStringAttr(curToken.getSpelling());
        else
          return emitWrongTokenError("expected attribute name");
        if (name.empty())
          return emitError("expected valid attribute name");
        if (!seenKeys.insert(name).second)
          return emitError("duplicate key '")
                 << name.getValue() << "' in dictionary attribute";
        consumeToken();

        Attribute value =
            consumeIf(Token::equal) ? parseAttribute() : builder.getUnitAttr();
        if (!value)
          return failure();
        attributes.append(name, value);
        return success();
      },
      " in attribute dictionary");
}

//===----------------------------------------------------------------------===//
// Locations
//===----------------------------------------------------------------------===//

// `callsite(loc at loc)`
ParseResult ParserImpl::parseCallSiteLocation(LocationAttr &loc) {
  consumeToken();
  LocationAttr callee, caller;
  if (parseToken(Token::l_paren, "expected '(' in callsite location") ||
      parseLocationInstance(callee))
    return failure();
  if (curToken.isNot(Token::bare_identifier) || curToken.getSpelling() != "at")
    return emitWrongTokenError("expected 'at' in callsite location");
  consumeToken();
  if (parseLocationInstance(caller) ||
      parseToken(Token::r_paren, "expected ')' in callsite location"))
    return failure();
  loc = CallSiteLoc::get(callee, caller);
  return success();
}

// `fused<attr>[loc, loc]`
ParseResult ParserImpl::parseFusedLocation(LocationAttr &loc) {
  consumeToken();
  Attribute metadata;
  if (consumeIf(Token::less) &&
      (!(metadata = parseAttribute()) ||
       parseToken(Token::greater,
                  "expected '>' after fused location metadata")))
    return failure();
  SmallVector<Location, 4> locs;
  if (parseCommaSeparatedList(
          Delimiter::Square,
          [&]() -> ParseResult {
            LocationAttr elt;
            if (parseLocationInstance(elt))
              return failure();
            locs.push_back(elt);
            return success();
          },
          " in fused location"))
    return failure();
  loc = FusedLoc::get(getContext(), locs, metadata);
  return success();
}

// `"file":line:col`, `"name"` or `"name"(loc)`
ParseResult ParserImpl::parseNameOrFileLineColLocation(LocationAttr &loc) {
  auto name = builder.getStringAttr(curToken.getStringValue());
  consumeToken();
  if (consumeIf(Token::colon)) {
    std::optional<unsigned> line, column;
    if (curToken.is(Token::integer))
      line = curToken.getUnsignedValue<unsigned>();
    if (!line)
      return emitWrongTokenError(
          "expected integer line number in FileLineColRange");
    consumeToken();
    if (!consumeIf(Token::colon)) {
      loc = FileLineColLoc::get(name, *line, 0);
      return success();
    }
    if (curToken.isNot(Token::integer))
      return emitWrongTokenError(
          "expected integer column number in FileLineColRange");
    column = curToken.getUnsignedValue<unsigned>();
    if (!column)
      return emitError("expected integer column number in FileLineColRange");
    consumeToken();
    // Only the start of a range `line:col to [line]:col` is kept.
    if (curToken.is(Token::bare_identifier) && curToken.getSpelling() == "to") {
      consumeToken();
      consumeIf(Token::integer);
      if (parseToken(Token::colon, "expected ':' in the end of the range") ||
          parseToken(Token::integer, "expected integer column number"))
        return failure();
    }
    loc = FileLineColLoc::get(name, *line, *column);
    return success();
  }

  if (!consumeIf(Token::l_paren)) {
    loc = NameLoc::get(name);
    return success();
  }
  LocationAttr child;
  if (parseLocationInstance(child))
    return failure();
  loc = NameLoc::get(name, child);
  return parseToken(Token::r_paren,
                    "expected ')' after child location of NameLoc");
}

ParseResult ParserImpl::parseLocationInstance(LocationAttr &loc) {
  if (curToken.is(Token::hash_identifier)) {
    Attribute attr = parseExtendedAttr(Type());
    if (!attr)
      return failure();
    loc = dyn_cast<LocationAttr>(attr);
    if (!loc)
      return emitError("expected location attribute, but got") << attr;
    return success();
  }
  if (curToken.is(Token::string))
    return parseNameOrFileLineColLocation(loc);
  if (curToken.is(Token::bare_identifier)) {
    if (curToken.getSpelling() == "callsite")
      return parseCallSiteLocation(loc);
    if (curToken.getSpelling() == "fused")
      return parseFusedLocation(loc);
    if (curToken.getSpelling() == "unknown") {
      consumeToken();
      loc = UnknownLoc::get(getContext());
      return success();
    }
  }
  return emitWrongTokenError("expected location instance");
}

ParseResult ParserImpl::parseOptionalLocationSpecifier(LocationAttr &loc) {
  if (!consumeIf(Token::kw_loc))
    return success();
  if (parseToken(Token::l_paren, "expected '(' in location"))
    return failure();

  Token tok = curToken;
  if (tok.is(Token::hash_identifier) && !tok.getSpelling().contains('.')) {
    consumeToken();
    StringRef alias = tok.getSpelling().drop_front();
    if (Attribute attr = attributeAliases.lookup(alias)) {
      loc = dyn_cast<LocationAttr>(attr);
      if (!loc)
        return emitError(tok.getLoc())
               << "expected location, but found '" << attr << "'";
    } else {
      // A location that no text gives, until the alias is defined.
      loc = FusedLoc::getRaw(getContext(), {},
                             DistinctAttr::create(builder.getUnitAttr()));
      deferredLocs[loc] = {tok.getLoc(), alias};
    }
  } else if (parseLocationInstance(loc)) {
    return failure();
  }
  return parseToken(Token::r_paren, "expected ')' in location");
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

void ParserImpl::pushSSANameScope(bool isIsolated) {
  blockScopes.emplace_back();
  if (isIsolated)
    isolatedScopes.emplace_back();
  isolatedScopes.back().scopes.emplace_back();
}

ParseResult ParserImpl::popSSANameScope() {
  BlockScope blockScope = blockScopes.pop_back_val();
  if (!blockScope.forwardRefs.empty()) {
    // The uses are in source order. The module takes ownership of the blocks.
    for (auto &[block, loc] : blockScope.forwardRefs) {
      topLevelOp.getRegion(0).push_back(block);
      emitError(loc, "reference to an undefined block");
    }
    return failure();
  }

  IsolatedScope &isolated = isolatedScopes.back();
  if (isolated.scopes.size() == 1) {
    isolatedScopes.pop_back();
    return success();
  }
  for (StringRef name : isolated.scopes.back())
    isolated.values.erase(name);
  isolated.scopes.pop_back();
  return success();
}

ParseResult ParserImpl::addDefinition(UnresolvedOperand use, Value value) {
  IsolatedScope &isolated = isolatedScopes.back();
  auto &entries = isolated.values[use.name];
  if (entries.size() <= use.number)
    entries.resize(use.number + 1);

  ValueDefinition &entry = entries[use.number];
  if (Value existing = entry.value) {
    auto it = forwardRefPlaceholders.find(existing);
    if (it == forwardRefPlaceholders.end())
      return withNote(
          emitError(use.location)
              << "redefinition of SSA value '" << use.name << "'",
          getEncodedSourceLocation(entry.loc),
          [](Diagnostic &note) { note << "previously defined here"; });
    if (existing.getType() != value.getType())
      return withNote(
          emitError(use.location)
              << "definition of SSA value '" << use.name << "#" << use.number
              << "' has type " << value.getType(),
          getEncodedSourceLocation(entry.loc), [&](Diagnostic &note) {
            note << "previously used here with type " << existing.getType();
          });
    existing.replaceAllUsesWith(value);
    forwardRefPlaceholders.erase(it);
  }
  entry = {value, use.location};
  isolated.scopes.back().push_back(use.name);
  return success();
}

ParseResult ParserImpl::parseSSAUse(UnresolvedOperand &result,
                                    bool allowResultNumber) {
  result = {curToken.getLoc(), curToken.getSpelling(), 0};
  if (parseToken(Token::percent_identifier, "expected SSA operand"))
    return failure();
  if (curToken.is(Token::hash_identifier)) {
    if (!allowResultNumber)
      return emitError("result number not allowed in argument list");
    // Values are found by index, so limit the size of the table.
    uint16_t number;
    if (curToken.getSpelling().drop_front().getAsInteger(10, number))
      return emitError("invalid SSA value result number");
    result.number = number;
    consumeToken();
  }
  return success();
}

ParseResult ParserImpl::parseOptionalSSAUseList(
    SmallVectorImpl<UnresolvedOperand> &results) {
  if (curToken.isNot(Token::percent_identifier))
    return success();
  return parseCommaSeparatedList(
      [&] { return parseSSAUse(results.emplace_back()); });
}

ParseResult
ParserImpl::parseOptionalSSAUseAndTypeList(SmallVectorImpl<Value> &results) {
  SmallVector<UnresolvedOperand, 4> uses;
  if (parseOptionalSSAUseList(uses))
    return failure();
  if (uses.empty())
    return success();
  SmallVector<Type, 4> types;
  if (parseToken(Token::colon, "expected ':' in operand list") ||
      parseTypeListNoParens(types))
    return failure();
  if (uses.size() != types.size())
    return emitError("expected ")
           << uses.size() << " types to match operand list";
  for (auto [use, type] : llvm::zip_equal(uses, types)) {
    results.push_back(resolveSSAUse(use, type));
    if (!results.back())
      return failure();
  }
  return success();
}

Value ParserImpl::resolveSSAUse(UnresolvedOperand use, Type type) {
  IsolatedScope &isolated = isolatedScopes.back();
  auto &entries = isolated.values[use.name];
  if (use.number < entries.size() && entries[use.number].value) {
    ValueDefinition &entry = entries[use.number];
    if (entry.value.getType() == type)
      return entry.value;
    withNote(emitError(use.location)
                 << "use of value '" << use.name
                 << "' expects different type than prior uses: " << type
                 << " vs " << entry.value.getType(),
             getEncodedSourceLocation(entry.loc),
             [](Diagnostic &note) { note << "prior use here"; });
    return nullptr;
  }

  if (!entries.empty() && entries[0].value &&
      !forwardRefPlaceholders.contains(entries[0].value))
    return emitError(use.location, "reference to invalid result number"),
           nullptr;

  Operation *op =
      Operation::create(getEncodedSourceLocation(use.location), placeholderInfo,
                        type, {}, {}, nullptr, {}, 0);
  forwardRefOps.push_back(op);
  Value value = op->getResult(0);
  forwardRefPlaceholders[value] = use.location;
  if (entries.size() <= use.number)
    entries.resize(use.number + 1);
  entries[use.number] = {value, use.location};
  return value;
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

// (result (`,` result)* `=`)? (generic-op | custom-op)
ParseResult ParserImpl::parseOperation() {
  SMLoc loc = curToken.getLoc();
  SmallVector<ResultRecord, 1> records;
  uint64_t numExpected = 0;
  if (curToken.is(Token::percent_identifier)) {
    auto parseRecord = [&]() -> ParseResult {
      Token name = curToken;
      if (parseToken(Token::percent_identifier,
                     "expected valid ssa identifier"))
        return failure();
      uint64_t count = 1;
      if (consumeIf(Token::colon)) {
        if (curToken.isNot(Token::integer))
          return emitWrongTokenError("expected integer number of results");
        count = curToken.getUnsignedValue<uint64_t>().value_or(0);
        if (!count)
          return emitError(
              "expected named operation to have at least 1 result");
        consumeToken();
      }
      records.push_back({name.getSpelling(), unsigned(count), name.getLoc()});
      numExpected += count;
      return success();
    };
    if (parseCommaSeparatedList(parseRecord) ||
        parseToken(Token::equal, "expected '=' after SSA name"))
      return failure();
  }

  Operation *op;
  if (curToken.isWord() && curToken.isNot(Token::inttype))
    op = parseCustomOperation();
  else if (curToken.is(Token::string))
    op = parseGenericOperation();
  else
    return emitWrongTokenError("expected operation name in quotes");
  if (!op)
    return failure();
  if (records.empty())
    return success();

  if (op->getNumResults() == 0)
    return emitError(loc, "cannot name an operation with no results");
  if (numExpected != op->getNumResults())
    return emitError(loc, "operation defines ")
           << op->getNumResults() << " results but was provided " << numExpected
           << " to bind";
  unsigned index = 0;
  for (const ResultRecord &record : records)
    for (unsigned i = 0; i != record.count; ++i)
      if (addDefinition({record.loc, record.name, i}, op->getResult(index++)))
        return failure();
  return success();
}

ParseResult ParserImpl::parseSuccessor(Block *&dest) {
  if (curToken.isNot(Token::caret_identifier))
    return emitWrongTokenError("expected block name");
  BlockScope &scope = blockScopes.back();
  Block *&block = scope.blocks[curToken.getSpelling()];
  if (!block) {
    block = new Block;
    scope.forwardRefs[block] = curToken.getLoc();
  }
  dest = block;
  consumeToken();
  return success();
}

// `(` uses `)` successors? (`<` properties `>`)? (`(` regions `)`)? dict?
// `:` `(` types `)` `->` types
ParseResult ParserImpl::parseGenericOperationAfterName(OperationState &state) {
  SmallVector<UnresolvedOperand, 8> uses;
  if (parseToken(Token::l_paren, "expected '(' to start operand list") ||
      parseOptionalSSAUseList(uses) ||
      parseToken(Token::r_paren, "expected ')' to end operand list"))
    return failure();

  if (curToken.is(Token::l_square)) {
    if (!state.info.hasTrait(OpTrait::IsTerminator))
      return emitError("successors in non-terminator");
    consumeToken();
    if (curToken.is(Token::r_square))
      return emitWrongTokenError("expected list element");
    if (parseCommaSeparatedList(
            [&] { return parseSuccessor(state.successors.emplace_back()); }) ||
        parseToken(Token::r_square, "expected ',' or ']'"))
      return failure();
  }

  Attribute properties;
  if (consumeIf(Token::less) &&
      (!(properties = parseAttribute()) ||
       parseToken(Token::greater, "expected '>' to close properties")))
    return failure();

  if (consumeIf(Token::l_paren)) {
    do {
      state.addRegion(std::make_unique<Region>(&topLevelOp));
      if (parseRegion(*state.regions.back(), {}))
        return failure();
    } while (consumeIf(Token::comma));
    if (parseToken(Token::r_paren, "expected ')' to end region list"))
      return failure();
  }

  NamedAttrList attrs;
  if (curToken.is(Token::l_brace) && parseAttributeDict(attrs))
    return failure();

  if (parseToken(Token::colon, "expected ':' followed by operation type"))
    return failure();
  Location typeLoc = getEncodedSourceLocation(curToken.getLoc());
  SmallVector<Type, 8> operandTypes;
  if (curToken.isNot(Token::l_paren)) {
    if (!parseType())
      return failure();
    return cir::emitError(typeLoc, "expected function type");
  }
  if (parseFunctionType(operandTypes, state.types))
    return failure();

  if (operandTypes.size() != uses.size())
    return cir::emitError(typeLoc, "expected ")
           << uses.size() << " operand type" << (uses.size() == 1 ? "" : "s")
           << " but had " << operandTypes.size();
  for (auto [use, type] : llvm::zip_equal(uses, operandTypes)) {
    state.operands.push_back(resolveSSAUse(use, type));
    if (!state.operands.back())
      return failure();
  }
  return setFields(state, attrs, properties);
}

// Sorts the attributes into fields and named attributes. `properties` is the
// dictionary in `<...>`, which may only have fields.
ParseResult ParserImpl::setFields(OperationState &state,
                                  ArrayRef<NamedAttribute> attrs,
                                  Attribute properties) {
  const OpInfo &info = state.info;
  auto emitPropertyError = [&] {
    return cir::emitError(state.location) << "invalid properties " << properties
                                          << " for op " << info.name << ": ";
  };
  auto set = [&](unsigned i, Attribute attr) -> ParseResult {
    if (succeeded(setFieldFromAttr(info, i, state.slots.data(), attr)))
      return success();
    const FieldInfo &f = info.fields[i];
    if (f.kind == FieldInfo::Segments) {
      InFlightDiagnostic diag = emitPropertyError();
      diag << "for `" << f.name << "`: ";
      auto sizes = dyn_cast<DenseI32ArrayAttr>(attr);
      if (!sizes)
        return diag << "expected DenseI32ArrayAttr";
      return diag << "size mismatch in attribute conversion: " << sizes.size()
                  << " vs " << info.operands.size();
    }
    // An enum with a default whose attribute form is an integer is not held as
    // an attribute.
    bool isAttr =
        f.kind != FieldInfo::Enum || f.optional ||
        f.init == FieldInfo::Absent ||
        !isa_and_present<IntegerAttr>(f.enumInfo->toAttr(f.init, getContext()));
    return cir::emitError(state.location)
           << "'" << info.name << "' op " << (isAttr ? "attribute" : "property")
           << " '" << f.name << "' failed to satisfy constraint: " << f.summary;
  };

  for (NamedAttribute attr : attrs) {
    std::optional<unsigned> i = info.findField(attr.getName());
    if (!i)
      state.attributes.append(attr);
    else if (set(*i, attr.getValue()))
      return failure();
  }

  if (properties) {
    if (info.fields.empty())
      return emitPropertyError() << "this operation has empty properties";
    auto dict = dyn_cast<DictionaryAttr>(properties);
    if (!dict)
      return emitPropertyError() << "expected DictionaryAttr to set properties";
    for (NamedAttribute attr : dict) {
      std::optional<unsigned> i = info.findField(attr.getName());
      if (!i && info.hasOperandSegments() &&
          attr.getName().getValue() == "operand_segment_sizes")
        i = info.fields.size() - 1;
      if (!i)
        return emitPropertyError() << "unknown key '" << attr.getName()
                                   << "' when parsing properties dictionary";
      if (set(*i, attr.getValue()))
        return failure();
    }
  }

  for (auto [i, f] : llvm::enumerate(info.fields))
    if (llvm::is_contained({FieldInfo::Int, FieldInfo::Enum, FieldInfo::F64},
                           f.kind) &&
        !f.optional && f.init == FieldInfo::Absent &&
        state.slots[i] == FieldInfo::Absent)
      return cir::emitError(state.location)
             << "'" << info.name << "' op requires attribute '" << f.name
             << "'";
  return success();
}

Operation *ParserImpl::createOperation(OperationState &state) {
  LocationAttr loc;
  if (parseOptionalLocationSpecifier(loc))
    return nullptr;
  if (loc)
    state.location = loc;
  // A type taken from an attribute is null if the attribute has none.
  for (auto [i, type] : llvm::enumerate(state.types)) {
    if (type)
      continue;
    InFlightDiagnostic diag = cir::emitError(state.location);
    diag << "'" << state.info.name << "' op result #" << i;
    if (i < state.info.results.size())
      diag << " must be " << state.info.results[i].summary << ",";
    diag << " but got 'none'";
    return nullptr;
  }
  Operation *op = Operation::create(state);
  insertionBlock->push_back(op);
  return op;
}

// The generated table does not have the module.
static const OpInfo *findOpInfo(StringRef name) {
  return name == Module::info.name ? &Module::info : lookupOpInfo(name);
}

Operation *ParserImpl::parseGenericOperation() {
  Location loc = getEncodedSourceLocation(curToken.getLoc());
  std::string name = curToken.getStringValue();
  if (name.empty())
    return emitError("empty operation name is invalid"), nullptr;
  if (StringRef(name).contains('\0'))
    return emitError("null character not allowed in operation name"), nullptr;
  consumeToken();

  const OpInfo *info = findOpInfo(name);
  if (!info) {
    StringRef dialect = StringRef(name).split('.').first;
    if (dialect == "cir" || dialect == "builtin")
      cir::emitError(loc) << "unregistered operation '" << name
                          << "' found in dialect ('" << dialect
                          << "') that does not allow unknown operations";
    else
      emitError("operation being parsed with an unregistered dialect");
    return nullptr;
  }

  OperationState state(loc, *info);
  CleanupRegions cleanup{state};
  if (parseGenericOperationAfterName(state))
    return nullptr;
  return createOperation(state);
}

Operation *ParserImpl::parseCustomOperation() {
  SMLoc loc = curToken.getLoc();
  StringRef name = curToken.getSpelling();
  consumeToken();

  auto [dialect, rest] = name.split('.');
  const OpInfo *info = findOpInfo(name);
  std::string fullName;
  if (!info && rest.empty()) {
    dialect = defaultDialect;
    fullName = (defaultDialect + "." + name).str();
    info = findOpInfo(fullName);
  }
  if (!info) {
    InFlightDiagnostic diag = emitError(loc);
    if (dialect == "cir" || dialect == "builtin")
      diag << "custom op '" << name << "' is unknown";
    else
      diag << "Dialect `" << dialect << "' not found for custom op '" << name
           << "' ";
    if (!fullName.empty())
      diag << " (tried '" << fullName << "' as well)";
    return nullptr;
  }

  OperationState state(getEncodedSourceLocation(loc), *info);
  CleanupRegions cleanup{state};
  {
    llvm::SaveAndRestore<HookState> restoreHook(hook, {loc, info->name});
    llvm::SaveAndRestore<StringRef> restoreDialect(
        defaultDialect, info == &Module::info ? "builtin" : "");
    OpAsmParser parser(*this);
    if (!info->format && !info->parse) {
      parser.emitError(loc, "has no custom assembly form");
      return nullptr;
    }
    if (info->format ? parseFormat(*info->format, parser, state)
                     : info->parse(parser, state))
      return nullptr;

    // Hooks store fields directly, so only the attribute dictionary of the
    // text can name one.
    NamedAttrList attrs;
    std::swap(attrs, state.attributes);
    llvm::stable_sort(attrs);
    SmallVector<uint64_t, 8> init(info->numSlots);
    info->initSlots(init.data());
    StringAttr previous;
    for (NamedAttribute attr : attrs) {
      std::optional<unsigned> i = info->findField(attr.getName());
      if (attr.getName() == previous || (i && state.slots[*i] != init[*i])) {
        parser.emitError(loc, "attribute '")
            << attr.getName().getValue()
            << "' occurs more than once in the attribute list";
        return nullptr;
      }
      previous = attr.getName();
    }
    if (hook.emittedError || setFields(state, attrs, {}))
      return nullptr;
  }
  return createOperation(state);
}

//===----------------------------------------------------------------------===//
// Regions and blocks
//===----------------------------------------------------------------------===//

ParseResult ParserImpl::parseRegion(Region &region,
                                    ArrayRef<Argument> arguments,
                                    bool isIsolated) {
  if (parseToken(Token::l_brace, "expected '{' to begin a region"))
    return failure();
  if ((!arguments.empty() || curToken.isNot(Token::r_brace)) &&
      parseRegionBody(region, arguments, isIsolated))
    return failure();
  consumeToken();
  return success();
}

ParseResult ParserImpl::parseRegionBody(Region &region,
                                        ArrayRef<Argument> arguments,
                                        bool isIsolated) {
  llvm::SaveAndRestore<Block *> restore(insertionBlock);
  pushSSANameScope(isIsolated);

  // The label of the entry block is optional.
  auto entry = std::make_unique<Block>();
  llvm::scope_exit cleanup([&] {
    if (entry)
      entry->dropAllDefinedValueUses();
  });
  Block *block = entry.get();
  if (!arguments.empty() && !arguments[0].ssaName.name.empty()) {
    if (curToken.is(Token::caret_identifier))
      return emitError("invalid block name in region with named arguments");
    for (const Argument &argument : arguments) {
      const UnresolvedOperand &name = argument.ssaName;
      auto &values = isolatedScopes.back().values;
      auto it = values.find(name.name);
      if (it != values.end() && name.number < it->second.size() &&
          it->second[name.number].value)
        return withNote(
            emitError(name.location, "region entry argument '" + name.name +
                                         "' is already in use"),
            getEncodedSourceLocation(it->second[name.number].loc),
            [](Diagnostic &note) { note << "previously referenced here"; });
      Location loc = argument.sourceLoc
                         ? *argument.sourceLoc
                         : getEncodedSourceLocation(name.location);
      if (addDefinition(name, block->addArgument(argument.type, loc)))
        return failure();
    }
  }
  if (parseBlock(block))
    return failure();
  if (!arguments.empty() && block->getNumArguments() > arguments.size())
    return emitError("entry block arguments were already defined");

  region.push_back(entry.release());
  while (curToken.isNot(Token::r_brace)) {
    Block *next = nullptr;
    if (parseBlock(next))
      return failure();
    region.push_back(next);
  }
  return popSSANameScope();
}

// (`^name` (`(` arguments `)`)? `:`)? operation*
// `block` is the entry block, or null. In the latter case the caller owns the
// result.
ParseResult ParserImpl::parseBlock(Block *&block) {
  if (block && curToken.isNot(Token::caret_identifier))
    return parseBlockBody(block);

  SMLoc nameLoc = curToken.getLoc();
  StringRef name = curToken.getSpelling();
  if (parseToken(Token::caret_identifier, "expected block name"))
    return failure();

  std::unique_ptr<Block> inflight;
  llvm::scope_exit cleanup([&] {
    if (inflight)
      inflight->dropAllDefinedValueUses();
  });
  BlockScope &scope = blockScopes.back();
  Block *&known = scope.blocks[name];
  if (!known) {
    if (!block)
      inflight = std::make_unique<Block>();
    known = block ? block : inflight.get();
  } else if (scope.forwardRefs.erase(known)) {
    inflight.reset(known);
  } else {
    return emitError(nameLoc, "redefinition of block '") << name << "'";
  }
  block = known;

  if (curToken.is(Token::l_paren) && parseBlockArgList(block))
    return failure();
  if (parseToken(Token::colon, "expected ':' after block name") ||
      parseBlockBody(block))
    return failure();
  (void)inflight.release();
  return success();
}

ParseResult ParserImpl::parseBlockBody(Block *block) {
  insertionBlock = block;
  while (curToken.isNot(Token::caret_identifier, Token::r_brace))
    if (parseOperation())
      return failure();
  return success();
}

ParseResult ParserImpl::parseBlockArgList(Block *owner) {
  // The arguments of an entry block may exist; the label then names them.
  bool definingExisting = owner->getNumArguments() != 0;
  unsigned next = 0;
  return parseCommaSeparatedList(Delimiter::Paren, [&]() -> ParseResult {
    UnresolvedOperand use;
    if (parseSSAUse(use) ||
        parseToken(Token::colon, "expected ':' and type for SSA operand"))
      return failure();
    Type type = parseType();
    if (!type)
      return failure();

    BlockArgument arg;
    if (definingExisting) {
      if (next >= owner->getNumArguments())
        return emitError("too many arguments specified in argument list");
      arg = owner->getArgument(next++);
      if (arg.getType() != type)
        return emitError("argument and block argument type mismatch");
    } else {
      arg = owner->addArgument(type, getEncodedSourceLocation(use.location));
    }
    LocationAttr loc;
    if (parseOptionalLocationSpecifier(loc))
      return failure();
    if (loc)
      arg.setLoc(loc);
    return addDefinition(use, arg);
  });
}

//===----------------------------------------------------------------------===//
// Top level
//===----------------------------------------------------------------------===//

// `#alias = attribute`
ParseResult ParserImpl::parseAttributeAliasDef() {
  StringRef alias = curToken.getSpelling().drop_front();
  if (attributeAliases.contains(alias))
    return emitError("redefinition of attribute alias id '" + alias + "'");
  if (alias.contains('.'))
    return emitError("attribute names with a '.' are reserved for "
                     "dialect-defined names");
  consumeToken();
  if (parseToken(Token::equal, "expected '=' in attribute alias definition"))
    return failure();
  Attribute attr = parseAttribute();
  if (!attr)
    return failure();
  attributeAliases[alias] = attr;
  return success();
}

// `!alias = type`
ParseResult ParserImpl::parseTypeAliasDef() {
  StringRef alias = curToken.getSpelling().drop_front();
  if (typeAliases.contains(alias))
    return emitError("redefinition of type alias id '" + alias + "'");
  if (alias.contains('.'))
    return emitError("type names with a '.' are reserved for "
                     "dialect-defined names");
  consumeToken();
  if (parseToken(Token::equal, "expected '=' in type alias definition"))
    return failure();
  Type type = parseType();
  if (!type)
    return failure();
  typeAliases[alias] = type;
  return success();
}

ParseResult ParserImpl::parseTopLevel() {
  while (true) {
    ParseResult result = success();
    switch (curToken.getKind()) {
    default:
      result = parseOperation();
      break;
    case Token::eof:
      return finalize();
    case Token::error:
      return failure();
    case Token::hash_identifier:
      result = parseAttributeAliasDef();
      break;
    case Token::exclamation_identifier:
      result = parseTypeAliasDef();
      break;
    case Token::metadata_begin:
      return emitError("file metadata is not supported");
    }
    if (result)
      return failure();
  }
}

ParseResult ParserImpl::finalize() {
  if (!forwardRefPlaceholders.empty()) {
    SmallVector<const char *, 4> locs;
    for (auto &entry : forwardRefPlaceholders)
      locs.push_back(entry.second.getPointer());
    llvm::sort(locs);
    for (const char *loc : locs)
      emitError(SMLoc::getFromPointer(loc), "use of undeclared SSA value name");
    return failure();
  }

  auto resolveLocation = [&](auto &&opOrArg) -> LogicalResult {
    auto it = deferredLocs.find(opOrArg.getLoc());
    if (it == deferredLocs.end())
      return success();
    Attribute attr = attributeAliases.lookup(it->second.alias);
    if (!attr)
      return emitError(it->second.loc,
                       "operation location alias was never defined");
    auto loc = dyn_cast<LocationAttr>(attr);
    if (!loc)
      return emitError(it->second.loc, "expected location, but found '")
             << attr << "'";
    opOrArg.setLoc(loc);
    return success();
  };
  if (!deferredLocs.empty() && topLevelOp
                                   .walk([&](Operation *op) -> WalkResult {
                                     if (failed(resolveLocation(*op)))
                                       return WalkResult::interrupt();
                                     for (Region &region : op->getRegions())
                                       for (Block &block : region)
                                         for (BlockArgument arg :
                                              block.getArguments())
                                           if (failed(resolveLocation(arg)))
                                             return WalkResult::interrupt();
                                     return WalkResult::advance();
                                   })
                                   .wasInterrupted())
    return failure();

  // The token after a dialect symbol is lexed again, so an error token may not
  // have stopped the parser.
  if (popSSANameScope() || lexer.hadError())
    return failure();
  return verify(&topLevelOp);
}

Operation *cir::parseModule(llvm::SourceMgr &sourceMgr, Context *ctx) {
  const llvm::MemoryBuffer *main =
      sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID());
  const llvm::MemoryBuffer *last =
      sourceMgr.getMemoryBuffer(sourceMgr.getNumBuffers());
  auto filename = StringAttr::get(ctx, main->getBufferIdentifier());
  Operation *top =
      Operation::create(FileLineColLoc::get(filename, 0, 0), Module::info, {},
                        {}, {}, nullptr, {}, /*numRegions=*/1);
  Block &body = top->getRegion(0).emplaceBlock();
  if (ParserImpl(sourceMgr, ctx, *top).parseTopLevel()) {
    top->erase();
    return nullptr;
  }

  if (llvm::hasSingleElement(body) &&
      &body.front().getInfo() == &Module::info) {
    Operation *module = &body.front();
    module->remove();
    top->erase();
    return module;
  }
  // The implicit module is at the start of the chunk of a split input.
  if (main->getBufferStart() < last->getBufferStart() &&
      main->getBufferEnd() >= last->getBufferEnd()) {
    auto [line, column] = sourceMgr.getLineAndColumn(
        SMLoc::getFromPointer(last->getBufferStart()),
        sourceMgr.getMainFileID());
    top->setLoc(FileLineColLoc::get(filename, line, column));
  }
  return top;
}

Operation *cir::parseModule(StringRef source, Context *ctx) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(source, "",
                                       /*RequiresNullTerminator=*/false),
      SMLoc());
  return parseModule(sourceMgr, ctx);
}

//===----------------------------------------------------------------------===//
// AsmParser
//===----------------------------------------------------------------------===//

Context *AsmParser::getContext() const { return impl.getContext(); }
Builder &AsmParser::getBuilder() const { return impl.builder; }
SMLoc AsmParser::getCurrentLocation() { return impl.getToken().getLoc(); }
SMLoc AsmParser::getNameLoc() const { return impl.hook.nameLoc; }
Location AsmParser::getEncodedSourceLoc(SMLoc loc) {
  return impl.getEncodedSourceLocation(loc);
}

InFlightDiagnostic AsmParser::emitError(SMLoc loc, const Twine &message) {
  impl.hook.emittedError = true;
  if (impl.hook.opName.empty())
    return impl.emitError(loc, message);
  return impl.emitError(loc, "custom op '" + impl.hook.opName + "' " + message);
}

#define PUNCTUATION(NAME, KIND, SPELLING)                                      \
  ParseResult AsmParser::parse##NAME() {                                       \
    return impl.parseToken(Token::KIND, "expected '" SPELLING "'");            \
  }                                                                            \
  ParseResult AsmParser::parseOptional##NAME() {                               \
    return success(impl.consumeIf(Token::KIND));                               \
  }
PUNCTUATION(Arrow, arrow, "->")
PUNCTUATION(LBrace, l_brace, "{")
PUNCTUATION(RBrace, r_brace, "}")
PUNCTUATION(Colon, colon, ":")
PUNCTUATION(Comma, comma, ",")
PUNCTUATION(Equal, equal, "=")
PUNCTUATION(Less, less, "<")
PUNCTUATION(Greater, greater, ">")
PUNCTUATION(Question, question, "?")
PUNCTUATION(Star, star, "*")
PUNCTUATION(Plus, plus, "+")
PUNCTUATION(Minus, minus, "-")
PUNCTUATION(VerticalBar, vertical_bar, "|")
PUNCTUATION(LParen, l_paren, "(")
PUNCTUATION(RParen, r_paren, ")")
PUNCTUATION(LSquare, l_square, "[")
PUNCTUATION(RSquare, r_square, "]")
PUNCTUATION(Ellipsis, ellipsis, "...")
#undef PUNCTUATION

ParseResult AsmParser::parseString(std::string *string) {
  SMLoc loc = getCurrentLocation();
  if (parseOptionalString(string))
    return emitError(loc, "expected string");
  return success();
}
ParseResult AsmParser::parseOptionalString(std::string *string) {
  return impl.parseOptionalString(string);
}

ParseResult AsmParser::parseFloat(double &result) {
  APFloat value(0.0);
  if (parseFloat(APFloat::IEEEdouble(), value))
    return failure();
  result = value.convertToDouble();
  return success();
}
ParseResult AsmParser::parseFloat(const llvm::fltSemantics &sem,
                                  APFloat &result) {
  bool isNegative = impl.consumeIf(Token::minus);
  result = APFloat(sem);
  if (impl.parseFloatFromLiteral(result, impl.getToken(), isNegative))
    return failure();
  impl.consumeToken();
  return success();
}

OptionalParseResult AsmParser::parseOptionalAPInteger(APInt &result) {
  return impl.parseOptionalInteger(result);
}
FailureOr<bool> FieldParser<bool>::parse(AsmParser &parser) {
  bool value;
  if (parser.parseInteger(value))
    return failure();
  return value;
}

ParseResult
AsmParser::parseCommaSeparatedList(Delimiter delimiter,
                                   function_ref<ParseResult()> parseElt,
                                   StringRef contextMessage) {
  return impl.parseCommaSeparatedList(delimiter, parseElt, contextMessage);
}

ParseResult AsmParser::parseKeyword(StringRef keyword, const Twine &msg) {
  SMLoc loc = getCurrentLocation();
  if (parseOptionalKeyword(keyword))
    return emitError(loc, "expected '") << keyword << "'" << msg;
  return success();
}
ParseResult AsmParser::parseOptionalKeyword(StringRef keyword) {
  StringRef parsed;
  return parseOptionalKeyword(&parsed, keyword);
}
ParseResult AsmParser::parseOptionalKeyword(StringRef *keyword) {
  return impl.parseOptionalKeyword(keyword);
}
ParseResult AsmParser::parseOptionalKeyword(StringRef *keyword,
                                            ArrayRef<StringRef> allowedValues) {
  if (!llvm::is_contained(allowedValues, impl.getToken().getSpelling()))
    return failure();
  return impl.parseOptionalKeyword(keyword);
}
ParseResult AsmParser::parseOptionalString(std::string *string,
                                           ArrayRef<StringRef> allowedValues) {
  const Token &tok = impl.getToken();
  if (tok.isNot(Token::string) ||
      !llvm::is_contained(allowedValues, tok.getStringValue()))
    return failure();
  return impl.parseOptionalString(string);
}
ParseResult AsmParser::parseKeywordOrString(std::string *result) {
  SMLoc loc = getCurrentLocation();
  if (parseOptionalKeywordOrString(result))
    return emitError(loc, "expected valid keyword or string");
  return success();
}
ParseResult AsmParser::parseOptionalKeywordOrString(std::string *result) {
  StringRef keyword;
  if (parseOptionalKeyword(&keyword))
    return parseOptionalString(result);
  *result = keyword.str();
  return success();
}

ParseResult AsmParser::parseAttribute(Attribute &result, Type type) {
  result = impl.parseAttribute(type);
  return success(bool(result));
}
OptionalParseResult AsmParser::parseOptionalAttribute(Attribute &result,
                                                      Type type) {
  return impl.parseOptionalAttribute(result, type);
}
bool AsmParser::isOptionalAttrStart(AttrKind kind) {
  switch (kind) {
  case AttrKind::Array:
    return impl.getToken().is(Token::l_square);
  case AttrKind::Dictionary:
    return impl.getToken().is(Token::l_brace);
  case AttrKind::String:
    return impl.getToken().is(Token::string);
  case AttrKind::Symbol:
    return impl.getToken().is(Token::at_identifier);
  case AttrKind::Any:
    break;
  }
  llvm_unreachable("not recognizable by one token");
}
Attribute AsmParser::parseStrippedAttr(function_ref<Attribute()> parse,
                                       Type type) {
  return impl.getToken().is(Token::hash_identifier) ? impl.parseAttribute(type)
                                                    : parse();
}
Type AsmParser::parseStrippedType(function_ref<Type()> parse) {
  return impl.getToken().is(Token::exclamation_identifier) ? impl.parseType()
                                                           : parse();
}

ParseResult AsmParser::parseOptionalAttrDict(NamedAttrList &result) {
  if (impl.getToken().isNot(Token::l_brace))
    return success();
  return impl.parseAttributeDict(result);
}
ParseResult AsmParser::parseOptionalAttrDictWithKeyword(NamedAttrList &result) {
  if (parseOptionalKeyword("attributes"))
    return success();
  return impl.parseAttributeDict(result);
}
ParseResult AsmParser::parseOptionalSymbolName(StringAttr &result) {
  if (impl.getToken().isNot(Token::at_identifier))
    return failure();
  result = getBuilder().getStringAttr(impl.getToken().getSymbolReference());
  impl.consumeToken();
  return success();
}

ParseResult AsmParser::parseType(Type &result) {
  result = impl.parseType();
  return success(bool(result));
}
OptionalParseResult AsmParser::parseOptionalType(Type &result) {
  return impl.parseOptionalType(result);
}
ParseResult AsmParser::parseBalancedBody(StringRef &body) {
  const Token &tok = impl.getToken();
  if (tok.isNot(Token::less))
    return impl.emitWrongTokenError("expected '<'");
  body = tok.getSpelling();
  if (impl.parseDialectSymbolBody(body))
    return failure();
  body = body.drop_front().drop_back();
  return success();
}

ParseResult AsmParser::parseTypeList(SmallVectorImpl<Type> &result) {
  return impl.parseTypeListNoParens(result);
}
ParseResult AsmParser::parseFunctionType(SmallVectorImpl<Type> &inputs,
                                         SmallVectorImpl<Type> &results) {
  if (impl.getToken().is(Token::l_paren))
    return impl.parseFunctionType(inputs, results);
  SMLoc loc = getCurrentLocation();
  Type type = impl.parseType();
  if (!type)
    return failure();
  return emitError(loc, "invalid kind of type specified: expected "
                        "builtin.function, but found ")
         << type;
}
ParseResult AsmParser::parseArrowTypeList(SmallVectorImpl<Type> &result) {
  return failure(parseArrow() || impl.parseFunctionResultTypes(result));
}
ParseResult
AsmParser::parseOptionalArrowTypeList(SmallVectorImpl<Type> &result) {
  if (parseOptionalArrow())
    return success();
  return impl.parseFunctionResultTypes(result);
}

LogicalResult AsmParser::pushCyclicParsing(const void *p) {
  return success(impl.cyclicParsingStack.insert(p));
}
AsmParser::CyclicParseReset::~CyclicParseReset() {
  if (impl)
    impl->cyclicParsingStack.pop_back();
}

//===----------------------------------------------------------------------===//
// OpAsmParser
//===----------------------------------------------------------------------===//

ParseResult
OpAsmParser::parseOptionalLocationSpecifier(std::optional<Location> &result) {
  LocationAttr loc;
  if (impl.parseOptionalLocationSpecifier(loc))
    return failure();
  if (loc)
    result = loc;
  return success();
}

ParseResult OpAsmParser::parseOperand(UnresolvedOperand &result,
                                      bool allowResultNumber) {
  return impl.parseSSAUse(result, allowResultNumber);
}
OptionalParseResult OpAsmParser::parseOptionalOperand(UnresolvedOperand &result,
                                                      bool allowResultNumber) {
  if (impl.getToken().isNot(Token::percent_identifier))
    return std::nullopt;
  return parseOperand(result, allowResultNumber);
}
ParseResult
OpAsmParser::parseOperandList(SmallVectorImpl<UnresolvedOperand> &result,
                              Delimiter delimiter, bool allowResultNumber,
                              int requiredOperandCount) {
  const Token &tok = impl.getToken();
  if (delimiter == Delimiter::None && tok.isNot(Token::percent_identifier)) {
    if (requiredOperandCount <= 0)
      return success();
    if (tok.isAny(Token::l_paren, Token::l_square))
      return impl.emitError("unexpected delimiter");
    return impl.emitWrongTokenError("expected operand");
  }

  SMLoc loc = getCurrentLocation();
  if (parseCommaSeparatedList(
          delimiter,
          [&] {
            return parseOperand(result.emplace_back(), allowResultNumber);
          },
          " in operand list"))
    return failure();
  if (requiredOperandCount != -1 &&
      result.size() != size_t(requiredOperandCount))
    return emitError(loc, "expected ") << requiredOperandCount << " operands";
  return success();
}
ParseResult OpAsmParser::resolveOperand(const UnresolvedOperand &operand,
                                        Type type,
                                        SmallVectorImpl<Value> &result) {
  Value value = impl.resolveSSAUse(operand, type);
  if (!value)
    return failure();
  result.push_back(value);
  return success();
}

ParseResult OpAsmParser::parseArgument(Argument &result, bool allowType,
                                       bool allowAttrs) {
  NamedAttrList attrs;
  if (parseOperand(result.ssaName, /*allowResultNumber=*/false) ||
      (allowType && parseColonType(result.type)) ||
      (allowAttrs && parseOptionalAttrDict(attrs)) ||
      parseOptionalLocationSpecifier(result.sourceLoc))
    return failure();
  result.attrs = attrs.getDictionary(getContext());
  return success();
}
OptionalParseResult OpAsmParser::parseOptionalArgument(Argument &result,
                                                       bool allowType,
                                                       bool allowAttrs) {
  if (impl.getToken().isNot(Token::percent_identifier))
    return std::nullopt;
  return parseArgument(result, allowType, allowAttrs);
}
ParseResult OpAsmParser::parseArgumentList(SmallVectorImpl<Argument> &result,
                                           Delimiter delimiter, bool allowType,
                                           bool allowAttrs) {
  if (delimiter == Delimiter::None &&
      impl.getToken().isNot(Token::percent_identifier))
    return success();
  return parseCommaSeparatedList(
      delimiter,
      [&] {
        return parseArgument(result.emplace_back(), allowType, allowAttrs);
      },
      " in argument list");
}

ParseResult OpAsmParser::parseRegion(Region &region,
                                     ArrayRef<Argument> arguments,
                                     bool enableNameShadowing) {
  return impl.parseRegion(region, arguments, enableNameShadowing);
}
OptionalParseResult
OpAsmParser::parseOptionalRegion(Region &region, ArrayRef<Argument> arguments,
                                 bool enableNameShadowing) {
  if (impl.getToken().isNot(Token::l_brace))
    return std::nullopt;
  return parseRegion(region, arguments, enableNameShadowing);
}
OptionalParseResult
OpAsmParser::parseOptionalRegion(std::unique_ptr<Region> &region,
                                 ArrayRef<Argument> arguments,
                                 bool enableNameShadowing) {
  if (impl.getToken().isNot(Token::l_brace))
    return std::nullopt;
  region = std::make_unique<Region>();
  return parseRegion(*region, arguments, enableNameShadowing);
}

ParseResult OpAsmParser::parseSuccessor(Block *&dest) {
  return impl.parseSuccessor(dest);
}
OptionalParseResult OpAsmParser::parseOptionalSuccessor(Block *&dest) {
  if (impl.getToken().isNot(Token::caret_identifier))
    return std::nullopt;
  return parseSuccessor(dest);
}
ParseResult
OpAsmParser::parseSuccessorAndUseList(Block *&dest,
                                      SmallVectorImpl<Value> &operands) {
  if (parseSuccessor(dest))
    return failure();
  if (parseOptionalLParen())
    return success();
  return failure(impl.parseOptionalSSAUseAndTypeList(operands) ||
                 parseRParen());
}
