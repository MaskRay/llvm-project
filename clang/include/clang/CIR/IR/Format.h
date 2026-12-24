//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The assembly format of an op as data. clang-tblgen compiles the
// `assemblyFormat` string to a table that one printer and one parser walk.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_FORMAT_H
#define CLANG_CIR_IR_FORMAT_H

#include "clang/CIR/IR/Asm.h"

namespace cir {

// The values whose types a directive refers to.
struct TypeSource {
  enum Kind : uint8_t { Operand, Result, Operands, Results };
  Kind kind = Operand;
  uint16_t index = 0; // The operand or result group.
};

// One element of a format, followed by the elements of its group. clang-tblgen
// resolves the spacing: the printer applies only SpaceBefore.
struct FormatElement {
  enum Kind : uint8_t {
    Literal,        // text
    Space,          // An explicit ` `. Ignored by the parser.
    Newline,        // An explicit `\n`. Ignored by the parser.
    Field,          // index: the field
    Operand,        // index: the operand group
    Operands,       // operands
    Region,         // index: the region group
    Successor,      // index: the successor group
    Type,           // type(types)
    FunctionalType, // functional-type(types, resultTypes)
    AttrDict,       // Prints its own leading space, if anything.
    // ` <key = value, flag>` of the present fields among the next numThen
    // entries, which are Field elements.
    PropDict,
    Custom, // index: into FormatInfo::customs
    // The next numThen entries if the anchor, the entry at index, is present,
    // else the numElse entries after them. Both counts include nested entries.
    Optional,
    // The next numThen entries are Clause elements. They print in this order
    // and parse in any, each at most once.
    OIList,
    // Like Optional without an else. The first entry is the literal.
    Clause,
  };
  enum Flag : uint8_t {
    SpaceBefore = 1,
    // Print and parse the full `!cir.x` or `#cir.x`. Otherwise the prefix is
    // dropped if the FieldInfo or ValueInfo has a mnemonic.
    Qualified = 2,
    Keyword = 4,     // An Enum as its bare spelling, not `<spelling>`.
    NoType = 8,      // A Node whose `: type` is implied.
    SymbolName = 16, // A StringAttr as `@name`.
    // A Bool that only its group stands for: prints nothing, and parsing the
    // group sets it.
    Implied = 32,
    // A Keyword that need not be there. The field then keeps its default.
    Property = 64,
  };
  Kind kind;
  uint8_t flags = 0;
  uint16_t index = 0;
  uint16_t numThen = 0;
  uint16_t numElse = 0;
  TypeSource types = {};
  TypeSource resultTypes = {};
  // Also what is between the bits of a Keyword. A space is spelled "".
  StringLiteral text = "";
};

// What a parse of an operation has collected for one op.
struct FormatParseState {
  OperationState &result;
  // Per operand group.
  SmallVector<SmallVector<OpAsmParser::UnresolvedOperand, 4>, 4> operands;
  SmallVector<SMLoc, 4> operandLocs;
  SmallVector<SmallVector<Type, 1>, 4> operandTypes;
  // Per result group.
  SmallVector<SmallVector<Type, 1>, 2> resultTypes;
  // Per region group and successor group.
  SmallVector<SmallVector<std::unique_ptr<Region>, 1>, 2> regions;
  SmallVector<SmallVector<Block *, 1>, 2> successors;
  // What `operands`, type(operands) and type(results) parsed.
  SmallVector<OpAsmParser::UnresolvedOperand, 4> allOperands;
  SMLoc allOperandsLoc;
  std::optional<SmallVector<Type, 4>> allOperandTypes, allResultTypes;

  FormatParseState(OperationState &result, SMLoc loc);
  // After an error, other operations may still use values in `regions`.
  ~FormatParseState();
  // Stores an operand group made of several, whose sizes go to `field`.
  void setOperandGroups(
      unsigned index, unsigned field,
      ArrayRef<SmallVector<OpAsmParser::UnresolvedOperand>> groups);
};

// A custom<Name>(...) directive of one op: thunks that call printName(...) and
// parseName(...).
struct CustomDirective {
  void (*print)(OpAsmPrinter &, Operation *);
  // Has no value if the directive starts an optional group that is not there.
  OptionalParseResult (*parse)(OpAsmParser &, FormatParseState &);
  // Whether the directive prints anything, as an anchor. Null if unused.
  bool (*isPresent)(Operation *);
};

// How the parser obtains the types of an operand or result group.
struct TypeRule {
  enum Kind : uint8_t {
    Parsed,      // The format spells it.
    FromOperand, // index: the operand group with the same types
    FromResult,  // index: the result group with the same types
    FromField,   // index: a typed attribute
    Built,       // build: a type that does not depend on the op
  };
  Kind kind;
  uint16_t index = 0;
  Type (*build)(Context *) = nullptr;
  // Applied to the type of the operand, result or field if set.
  Type (*transform)(Type) = nullptr;
};

struct FormatInfo {
  ArrayRef<FormatElement> elements;
  ArrayRef<CustomDirective> customs;
  ArrayRef<TypeRule> operandTypes;
  ArrayRef<TypeRule> resultTypes;
};

void printFormat(const FormatInfo &format, Operation *op, OpAsmPrinter &p);
ParseResult parseFormat(const FormatInfo &format, OpAsmParser &parser,
                        OperationState &result);

} // namespace cir

#endif // CLANG_CIR_IR_FORMAT_H
