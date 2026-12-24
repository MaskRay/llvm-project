//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_IR_ASMLEXER_H
#define CLANG_LIB_CIR_IR_ASMLEXER_H

#include "clang/CIR/IR/Diagnostics.h"

namespace cir {

class Token {
public:
  enum Kind : uint8_t {
    eof,
    error,
    // foo, @foo, #foo, %foo, ^foo, !foo
    bare_identifier,
    at_identifier,
    hash_identifier,
    percent_identifier,
    caret_identifier,
    exclamation_identifier,
    floatliteral,
    integer,
    string,
    inttype, // i4, si8, ui16
    arrow,
    colon,
    comma,
    ellipsis,
    equal,
    greater,
    l_brace,
    l_paren,
    l_square,
    less,
    minus,
    plus,
    question,
    r_brace,
    r_paren,
    r_square,
    slash,
    star,
    vertical_bar,
    metadata_begin, // {-#
    metadata_end,   // #-}
    // The keywords that start a builtin type, attribute or location.
    kw_array,
    kw_distinct,
    kw_f64,
    kw_false,
    kw_index,
    kw_loc,
    kw_token,
    kw_true,
    kw_unit,
  };

  Token(Kind kind, StringRef spelling) : kind(kind), spelling(spelling) {}

  Kind getKind() const { return kind; }
  StringRef getSpelling() const { return spelling; }
  bool is(Kind k) const { return kind == k; }
  template <typename... Kinds> bool isAny(Kinds... kinds) const {
    return (is(kinds) || ...);
  }
  template <typename... Kinds> bool isNot(Kinds... kinds) const {
    return !isAny(kinds...);
  }
  // Whether the token can be read as a bare word.
  bool isWord() const {
    return isAny(bare_identifier, inttype) || kind >= kw_array;
  }

  SMLoc getLoc() const { return SMLoc::getFromPointer(spelling.data()); }
  SMLoc getEndLoc() const {
    return SMLoc::getFromPointer(spelling.data() + spelling.size());
  }

  // The value of an integer token, or nullopt if it does not fit.
  template <typename T> std::optional<T> getUnsignedValue() const {
    T result;
    if (spelling.getAsInteger(isHex(spelling) ? 0 : 10, result))
      return std::nullopt;
    return result;
  }
  static bool isHex(StringRef spelling) {
    return spelling.size() > 1 && spelling[1] == 'x';
  }

  // The unescaped contents of a string token.
  std::string getStringValue() const { return unescape(spelling); }
  // The name an at_identifier refers to.
  std::string getSymbolReference() const {
    StringRef name = spelling.drop_front();
    return name.front() == '"' ? unescape(name) : name.str();
  }

private:
  static std::string unescape(StringRef quoted);
  Kind kind;
  StringRef spelling;
};

class Lexer {
public:
  Lexer(const llvm::SourceMgr &sourceMgr, Context *context);
  Lexer(const Lexer &) = delete;

  Token lexToken();
  Location getEncodedSourceLocation(SMLoc loc);
  bool hadError() const { return emittedError; }
  // Continue lexing at `ptr`.
  void resetPointer(const char *ptr) { curPtr = ptr; }
  const char *getBufferBegin() const { return buffer.begin(); }
  const char *getBufferEnd() const { return buffer.end(); }

private:
  Token formToken(Token::Kind kind, const char *start) const {
    return Token(kind, StringRef(start, curPtr - start));
  }
  Token emitError(const char *loc, const Twine &message);
  // The character `offset` positions ahead, or 0 past the end: the buffer need
  // not have a terminator.
  char peek(size_t offset = 0) const {
    return offset < size_t(buffer.end() - curPtr) ? curPtr[offset] : 0;
  }
  template <typename Pred> void skipWhile(Pred pred) {
    while (pred(peek()))
      ++curPtr;
  }

  Token lexAtIdentifier(const char *start);
  Token lexWord(const char *start);
  Token lexNumber(const char *start);
  Token lexPrefixedIdentifier(const char *start);
  Token lexString(const char *start);

  const llvm::SourceMgr &sourceMgr;
  StringAttr filename;
  StringRef buffer;
  const char *curPtr;
  bool emittedError = false;
};

} // namespace cir

#endif // CLANG_LIB_CIR_IR_ASMLEXER_H
