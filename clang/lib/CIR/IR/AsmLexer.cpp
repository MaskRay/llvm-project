//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AsmLexer.h"
#include "llvm/ADT/StringExtras.h"

using namespace cir;
using llvm::isAlpha;
using llvm::isDigit;
using llvm::isHexDigit;

// Whether `c` can continue a bare word or symbol name.
static bool isWordChar(char c) {
  return llvm::isAlnum(c) || c == '_' || c == '$' || c == '.';
}

std::string Token::unescape(StringRef quoted) {
  StringRef bytes = quoted.drop_front().drop_back();
  std::string result;
  result.reserve(bytes.size());
  while (!bytes.empty()) {
    char c = bytes.front();
    bytes = bytes.drop_front();
    if (c != '\\') {
      result.push_back(c);
      continue;
    }
    // The lexer has rejected incomplete and unknown escapes.
    char c1 = bytes.front();
    bytes = bytes.drop_front();
    if (c1 == '"' || c1 == '\\') {
      result.push_back(c1);
    } else if (c1 == 'n') {
      result.push_back('\n');
    } else if (c1 == 't') {
      result.push_back('\t');
    } else {
      result.push_back(llvm::hexFromNibbles(c1, bytes.front()));
      bytes = bytes.drop_front();
    }
  }
  return result;
}

Lexer::Lexer(const llvm::SourceMgr &sourceMgr, Context *context)
    : sourceMgr(sourceMgr) {
  unsigned id = sourceMgr.getMainFileID();
  const llvm::MemoryBuffer *main = sourceMgr.getMemoryBuffer(id);
  filename = StringAttr::get(context, main->getBufferIdentifier());
  // A last buffer inside the main one is the chunk of a split input to parse.
  const llvm::MemoryBuffer *last =
      sourceMgr.getMemoryBuffer(sourceMgr.getNumBuffers());
  bool isChunk = main->getBufferStart() <= last->getBufferStart() &&
                 main->getBufferEnd() >= last->getBufferEnd();
  buffer = (isChunk ? last : main)->getBuffer();
  curPtr = buffer.begin();
}

Location Lexer::getEncodedSourceLocation(SMLoc loc) {
  auto [line, column] = sourceMgr.getLineAndColumn(loc);
  return FileLineColLoc::get(filename, line, column);
}

Token Lexer::emitError(const char *loc, const Twine &message) {
  emittedError = true;
  cir::emitError(getEncodedSourceLocation(SMLoc::getFromPointer(loc)), message);
  return formToken(Token::error, loc);
}

Token Lexer::lexToken() {
  while (true) {
    const char *start = curPtr;
    if (start == buffer.end())
      return formToken(Token::eof, start);

    switch (char c = *curPtr++) {
    default:
      if (isAlpha(c))
        return lexWord(start);
      return emitError(start, "unexpected character");
    case '_':
      return lexWord(start);

    case ' ':
    case '\t':
    case '\n':
    case '\r':
    case 0:
      continue;

    case ':':
      return formToken(Token::colon, start);
    case ',':
      return formToken(Token::comma, start);
    case '.':
      if (peek() != '.' || peek(1) != '.')
        return emitError(curPtr,
                         "expected three consecutive dots for an ellipsis");
      curPtr += 2;
      return formToken(Token::ellipsis, start);
    case '(':
      return formToken(Token::l_paren, start);
    case ')':
      return formToken(Token::r_paren, start);
    case '{':
      if (peek() == '-' && peek(1) == '#') {
        curPtr += 2;
        return formToken(Token::metadata_begin, start);
      }
      return formToken(Token::l_brace, start);
    case '}':
      return formToken(Token::r_brace, start);
    case '[':
      return formToken(Token::l_square, start);
    case ']':
      return formToken(Token::r_square, start);
    case '<':
      return formToken(Token::less, start);
    case '>':
      return formToken(Token::greater, start);
    case '=':
      return formToken(Token::equal, start);
    case '+':
      return formToken(Token::plus, start);
    case '*':
      return formToken(Token::star, start);
    case '-':
      if (peek() == '>') {
        ++curPtr;
        return formToken(Token::arrow, start);
      }
      return formToken(Token::minus, start);
    case '?':
      return formToken(Token::question, start);
    case '|':
      return formToken(Token::vertical_bar, start);
    case '/':
      if (peek() != '/')
        return formToken(Token::slash, start);
      while (curPtr != buffer.end() && *curPtr != '\n' && *curPtr != '\r')
        ++curPtr;
      continue;

    case '@':
      return lexAtIdentifier(start);
    case '#':
      if (peek() == '-' && peek(1) == '}') {
        curPtr += 2;
        return formToken(Token::metadata_end, start);
      }
      return lexPrefixedIdentifier(start);
    case '!':
    case '^':
    case '%':
      return lexPrefixedIdentifier(start);
    case '"':
      return lexString(start);

    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
      return lexNumber(start);
    }
  }
}

// `@` (word | string)
Token Lexer::lexAtIdentifier(const char *start) {
  if (peek() == '"') {
    ++curPtr;
    Token str = lexString(curPtr);
    return str.is(Token::error) ? str : formToken(Token::at_identifier, start);
  }
  if (!isAlpha(peek()) && peek() != '_')
    return emitError(curPtr,
                     "@ identifier expected to start with letter or '_'");
  skipWhile(isWordChar);
  return formToken(Token::at_identifier, start);
}

Token Lexer::lexWord(const char *start) {
  skipWhile(isWordChar);
  StringRef spelling(start, curPtr - start), width = spelling;
  if (width.front() == 's' || width.front() == 'u')
    width = width.drop_front();
  if (width.consume_front("i") && !width.empty() &&
      llvm::all_of(width, isDigit))
    return Token(Token::inttype, spelling);
  return Token(StringSwitch<Token::Kind>(spelling)
                   .Case("array", Token::kw_array)
                   .Case("distinct", Token::kw_distinct)
                   .Case("f64", Token::kw_f64)
                   .Case("false", Token::kw_false)
                   .Case("index", Token::kw_index)
                   .Case("loc", Token::kw_loc)
                   .Case("token", Token::kw_token)
                   .Case("true", Token::kw_true)
                   .Case("unit", Token::kw_unit)
                   .Default(Token::bare_identifier),
               spelling);
}

// digit+ | `0x` hex-digit+ | digit+ `.` digit* ([eE] [-+]? digit+)?
Token Lexer::lexNumber(const char *start) {
  if (*start == '0' && peek() == 'x') {
    // `0xi32` is `0` followed by a word.
    if (isHexDigit(peek(1))) {
      ++curPtr;
      skipWhile(isHexDigit);
    }
    return formToken(Token::integer, start);
  }
  skipWhile(isDigit);
  if (peek() != '.')
    return formToken(Token::integer, start);
  ++curPtr;
  skipWhile(isDigit);
  if (peek() == 'e' || peek() == 'E') {
    bool hasSign = peek(1) == '-' || peek(1) == '+';
    if (isDigit(peek(1 + hasSign))) {
      curPtr += 1 + hasSign;
      skipWhile(isDigit);
    }
  }
  return formToken(Token::floatliteral, start);
}

// [#%^!] (digit+ | [a-zA-Z$._-] [a-zA-Z0-9$._-]*)
Token Lexer::lexPrefixedIdentifier(const char *start) {
  Token::Kind kind;
  StringRef error;
  switch (*start) {
  case '#':
    kind = Token::hash_identifier;
    error = "invalid attribute name";
    break;
  case '%':
    kind = Token::percent_identifier;
    error = "invalid SSA name";
    break;
  case '^':
    kind = Token::caret_identifier;
    error = "invalid block name";
    break;
  default:
    kind = Token::exclamation_identifier;
    error = "invalid type identifier";
    break;
  }
  auto isSuffixChar = [](char c) { return isWordChar(c) || c == '-'; };
  if (isDigit(peek()))
    skipWhile(isDigit);
  else if (isSuffixChar(peek()))
    skipWhile(isSuffixChar);
  else
    return emitError(start, error);
  return formToken(kind, start);
}

// The opening quote has been consumed.
Token Lexer::lexString(const char *start) {
  while (true) {
    if (curPtr == buffer.end())
      return emitError(curPtr, "expected '\"' in string literal");
    switch (*curPtr++) {
    case '"':
      return formToken(Token::string, start);
    case '\n':
    case '\v':
    case '\f':
      return emitError(curPtr - 1, "expected '\"' in string literal");
    case '\\':
      if (peek() == '"' || peek() == '\\' || peek() == 'n' || peek() == 't')
        ++curPtr;
      else if (isHexDigit(peek()) && isHexDigit(peek(1)))
        curPtr += 2;
      else
        return emitError(curPtr - 1, "unknown escape in string literal");
      break;
    default:
      break;
    }
  }
}
