//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tokens of the `assemblyFormat` strings of operations, types and attributes.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_UTILS_TABLEGEN_CIRFORMATLEXER_H
#define LLVM_CLANG_UTILS_TABLEGEN_CIRFORMATLEXER_H

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/TableGen/Error.h"

namespace clang {

class CIRFormatLexer {
public:
  enum Kind {
    End,
    Literal,  // `text`: Text is what is between the backticks
    Variable, // $name: Text is the name
    Keyword,  // attr-dict, custom, type, ...
    String,   // "text": Text is the contents
    Punct,    // one of ( ) , : ? ^ < > =
  };
  struct Token {
    Kind K = End;
    llvm::StringRef Text;
    bool is(char C) const { return K == Punct && Text[0] == C; }
  };

  CIRFormatLexer(llvm::StringRef Format, llvm::ArrayRef<llvm::SMLoc> Loc)
      : Rest(Format), Loc(Loc) {
    lex();
  }
  const Token &peek() const { return Tok; }
  Token next() {
    Token T = Tok;
    lex();
    return T;
  }
  bool consume(char C) {
    if (!Tok.is(C))
      return false;
    lex();
    return true;
  }
  void expect(char C) {
    if (!consume(C))
      error(llvm::Twine("expected '") + llvm::Twine(C) + "'");
  }
  [[noreturn]] void error(const llvm::Twine &Msg) const {
    llvm::PrintFatalError(Loc, Msg + " before '" + Tok.Text +
                                   "' in assembly format");
  }

private:
  void lex() {
    Rest = Rest.ltrim();
    if (Rest.empty()) {
      Tok = Token();
      return;
    }
    char C = Rest[0];
    if (C == '`' || C == '"') {
      size_t E = Rest.find(C, 1);
      if (E == llvm::StringRef::npos)
        llvm::PrintFatalError(Loc, "unterminated token in assembly format");
      Tok = {C == '`' ? Literal : String, Rest.slice(1, E)};
      Rest = Rest.drop_front(E + 1);
      return;
    }
    bool Var = C == '$';
    llvm::StringRef Name = Rest.drop_front(Var).take_while(
        [](char C) { return llvm::isAlnum(C) || C == '_' || C == '-'; });
    if (!Name.empty()) {
      Tok = {Var ? Variable : Keyword, Name};
      Rest = Rest.drop_front(Name.size() + Var);
      return;
    }
    Tok = {Punct, Rest.take_front(1)};
    Rest = Rest.drop_front();
  }

  llvm::StringRef Rest;
  llvm::ArrayRef<llvm::SMLoc> Loc;
  Token Tok;
};

} // namespace clang

#endif // LLVM_CLANG_UTILS_TABLEGEN_CIRFORMATLEXER_H
