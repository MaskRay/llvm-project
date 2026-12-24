//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Walks format tables.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Format.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/OpDefinition.h"
#include "llvm/ADT/StringExtras.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Printing
//===----------------------------------------------------------------------===//

namespace {
class FormatPrinter {
public:
  FormatPrinter(const FormatInfo &format, Operation *op, OpAsmPrinter &p)
      : format(format), op(op), info(op->getInfo()), p(p) {}
  void printRange(unsigned begin, unsigned end) {
    while (begin != end)
      begin = print(begin);
  }

private:
  // Prints the element at `i` and returns the position after it.
  unsigned print(unsigned i);
  void printField(const FormatElement &e);
  void printTypes(TypeSource source, bool qualified);
  bool isPresent(const FormatElement &anchor);
  OperandRange getOperands(unsigned index) {
    return detail::getOperandGroup(op, index);
  }
  ResultRange getResults(unsigned index) {
    auto [start, size] =
        detail::getGroup(info.results, index, op->getNumResults());
    return op->getResults().slice(start, size);
  }

  const FormatInfo &format;
  Operation *op;
  const OpInfo &info;
  OpAsmPrinter &p;
};
} // namespace

// Whether the text of a region can omit the terminator.
static bool isImplicit(Operation &terminator) {
  return terminator.getAttrs().empty() && !terminator.getNumOperands() &&
         !terminator.getNumResults();
}

bool FormatPrinter::isPresent(const FormatElement &e) {
  switch (e.kind) {
  case FormatElement::Field:
    return info.fields[e.index].isPresent(op->getSlots()[e.index]);
  case FormatElement::Operand:
    return !getOperands(e.index).empty();
  case FormatElement::Region: {
    auto [start, size] =
        detail::getGroup(info.regions, e.index, op->getNumRegions());
    return info.regions[e.index].kind == ValueInfo::Variadic
               ? size != 0
               : size && !op->getRegion(start).empty();
  }
  case FormatElement::Successor:
    return detail::getGroup(info.successors, e.index, op->getNumSuccessors())
        .second;
  case FormatElement::Type:
    return e.types.kind == TypeSource::Operand
               ? !getOperands(e.types.index).empty()
               : !getResults(e.types.index).empty();
  case FormatElement::Custom:
    return format.customs[e.index].isPresent(op);
  default:
    llvm_unreachable("not an anchor");
  }
}

void FormatPrinter::printField(const FormatElement &e) {
  const FieldInfo &f = info.fields[e.index];
  uint64_t value = op->getSlots()[e.index];
  if (f.kind == FieldInfo::Enum && e.flags & FormatElement::Keyword) {
    std::string str = f.enumInfo->stringify(value);
    if (f.enumInfo->isBitEnum)
      p << str;
    else
      p.printKeywordOrString(str);
    return;
  }
  Attribute attr =
      getFieldAsAttr(info, e.index, op->getSlots(), op->getContext());
  if (e.flags & FormatElement::SymbolName)
    p.printSymbolName(llvm::cast<StringAttr>(attr).getValue());
  else if (e.flags & FormatElement::NoType)
    p.printAttributeWithoutType(attr);
  else if (!f.mnemonic.empty() && !(e.flags & FormatElement::Qualified))
    p.printStrippedAttr(attr);
  else
    p.printAttribute(attr);
}

void FormatPrinter::printTypes(TypeSource source, bool qualified) {
  switch (source.kind) {
  case TypeSource::Operands:
    p << op->getOperandTypes();
    return;
  case TypeSource::Results:
    p << op->getResultTypes();
    return;
  case TypeSource::Operand:
  case TypeSource::Result:
    break;
  }
  bool isOperand = source.kind == TypeSource::Operand;
  const ValueInfo &v = (isOperand ? info.operands : info.results)[source.index];
  TypeRange types = isOperand ? getOperands(source.index).getTypes()
                              : getResults(source.index).getTypes();
  if (v.kind == ValueInfo::Single && !v.mnemonic.empty() && !qualified)
    p.printStrippedType(*types.begin());
  else
    p << types;
}

unsigned FormatPrinter::print(unsigned i) {
  const FormatElement &e = format.elements[i];
  if (e.flags & FormatElement::SpaceBefore)
    p << ' ';
  ++i;
  switch (e.kind) {
  case FormatElement::Literal:
    p << e.text;
    break;
  case FormatElement::Space:
    p << ' ';
    break;
  case FormatElement::Newline:
    p.printNewline();
    break;
  case FormatElement::Field:
    if (!(e.flags & FormatElement::Implied))
      printField(e);
    break;
  case FormatElement::Operand:
    p << getOperands(e.index);
    break;
  case FormatElement::Operands:
    p << op->getOperands();
    break;
  case FormatElement::Region: {
    auto [start, size] =
        detail::getGroup(info.regions, e.index, op->getNumRegions());
    for (unsigned j = 0; j != size; ++j) {
      if (j)
        p << ", ";
      Region &region = op->getRegion(start + j);
      p.printRegion(region, /*printEntryBlockArgs=*/true,
                    !info.implicitTerminator || region.empty() ||
                        !isImplicit(region.front().back()));
    }
    break;
  }
  case FormatElement::Successor: {
    auto [start, size] =
        detail::getGroup(info.successors, e.index, op->getNumSuccessors());
    for (unsigned j = 0; j != size; ++j) {
      if (j)
        p << ", ";
      p.printSuccessor(op->getSuccessor(start + j));
    }
    break;
  }
  case FormatElement::Type:
    printTypes(e.types, e.flags & FormatElement::Qualified);
    break;
  case FormatElement::FunctionalType: {
    auto getTypes = [&](TypeSource s) -> SmallVector<Type> {
      switch (s.kind) {
      case TypeSource::Operand:
        return llvm::to_vector_of<Type>(getOperands(s.index).getTypes());
      case TypeSource::Result:
        return llvm::to_vector_of<Type>(getResults(s.index).getTypes());
      case TypeSource::Operands:
        return llvm::to_vector_of<Type>(op->getOperandTypes());
      case TypeSource::Results:
        return llvm::to_vector_of<Type>(op->getResultTypes());
      }
      llvm_unreachable("unknown source");
    };
    p.printFunctionalType(getTypes(e.types), getTypes(e.resultTypes));
    break;
  }
  case FormatElement::AttrDict:
    p.printOptionalAttrDict(op->getAttrs().getValue());
    break;
  case FormatElement::PropDict: {
    StringRef separator = " <";
    for (const FormatElement &field : format.elements.slice(i, e.numThen)) {
      const FieldInfo &f = info.fields[field.index];
      if (!isPresent(field))
        continue;
      p << separator << f.name;
      separator = ", ";
      if (f.kind == FieldInfo::Bool)
        continue;
      bool brackets = f.kind == FieldInfo::Enum && f.enumInfo->isBitEnum;
      p << (brackets ? " = [" : " = ");
      printField(field);
      if (brackets)
        p << ']';
    }
    if (separator == ", ")
      p << '>';
    return i + e.numThen;
  }
  case FormatElement::Custom:
    format.customs[e.index].print(p, op);
    break;
  case FormatElement::Optional:
    if (isPresent(format.elements[e.index]))
      printRange(i, i + e.numThen);
    else
      printRange(i + e.numThen, i + e.numThen + e.numElse);
    return i + e.numThen + e.numElse;
  case FormatElement::OIList:
    printRange(i, i + e.numThen);
    return i + e.numThen;
  case FormatElement::Clause:
    if (isPresent(format.elements[e.index]))
      printRange(i, i + e.numThen);
    return i + e.numThen;
  }
  return i;
}

void cir::printFormat(const FormatInfo &format, Operation *op,
                      OpAsmPrinter &p) {
  FormatPrinter(format, op, p).printRange(0, format.elements.size());
}

//===----------------------------------------------------------------------===//
// Parsing
//===----------------------------------------------------------------------===//

FormatParseState::FormatParseState(OperationState &result, SMLoc loc)
    : result(result) {
  const OpInfo &info = result.info;
  auto init = [](auto &groups, ArrayRef<ValueInfo> infos) {
    groups.resize(infos.size());
    for (auto [group, value] : llvm::zip_equal(groups, infos))
      if (value.kind == ValueInfo::Single)
        group.emplace_back();
  };
  init(operands, info.operands);
  init(operandTypes, info.operands);
  init(resultTypes, info.results);
  init(regions, info.regions);
  init(successors, info.successors);
  operandLocs.assign(info.operands.size(), loc);
  for (auto &group : regions)
    for (std::unique_ptr<Region> &region : group)
      region = std::make_unique<Region>();
}

FormatParseState::~FormatParseState() {
  for (auto &group : regions)
    for (std::unique_ptr<Region> &region : group)
      if (region)
        for (Block &block : *region)
          block.dropAllDefinedValueUses();
}

void FormatParseState::setOperandGroups(
    unsigned index, unsigned field,
    ArrayRef<SmallVector<OpAsmParser::UnresolvedOperand>> groups) {
  SmallVector<int32_t> sizes;
  for (const auto &group : groups) {
    llvm::append_range(operands[index], group);
    sizes.push_back(group.size());
  }
  result.setNodeField(field,
                      DenseI32ArrayAttr::get(result.getContext(), sizes));
}

namespace {
class FormatParser {
public:
  FormatParser(const FormatInfo &format, OpAsmParser &parser,
               OperationState &result)
      : format(format), parser(parser), info(result.info), result(result),
        state(result, parser.getCurrentLocation()) {}
  ParseResult parse() {
    return failure(parseRange(0, format.elements.size()) || finish());
  }

private:
  ParseResult parseRange(unsigned begin, unsigned end);
  // Parses the element at `i` and moves `i` after it. Has no value if the
  // element, which must be `optional`, is not there.
  OptionalParseResult parseElement(unsigned &i, bool optional);
  ParseResult parseOptionalGroup(unsigned i);
  ParseResult parseOIList(unsigned i);
  OptionalParseResult parseLiteral(StringRef text, bool optional);
  OptionalParseResult parseField(const FormatElement &e, bool optional);
  OptionalParseResult parseKeyword(const FormatElement &e, bool optional);
  OptionalParseResult parseOperands(unsigned index, bool optional);
  ParseResult parseSuccessors(unsigned index);
  ParseResult parseTypes(TypeSource source, bool qualified);
  ParseResult parseFunctionalType(const FormatElement &e);
  ParseResult parseAttrDict();
  ParseResult parsePropDict(ArrayRef<FormatElement> entries);
  ParseResult setFields(SMLoc loc, DictionaryAttr dict);
  SmallVectorImpl<Type> &getTypes(TypeSource source);

  // Adds what has been parsed to the OperationState.
  ParseResult finish();
  ParseResult checkSource(const TypeRule &rule, SmallVectorImpl<bool> &checked);
  // The types of a group. `isSingle` is set if one type stands for all.
  SmallVector<Type, 4> resolve(const TypeRule &rule, ArrayRef<Type> parsed,
                               bool &isSingle);
  ParseResult resolveOperands();

  const FormatInfo &format;
  OpAsmParser &parser;
  const OpInfo &info;
  OperationState &result;
  FormatParseState state;
};
} // namespace

ParseResult FormatParser::parseRange(unsigned begin, unsigned end) {
  while (begin != end) {
    OptionalParseResult r = parseElement(begin, false);
    if (r.has_value() && failed(*r))
      return failure();
  }
  return success();
}

OptionalParseResult FormatParser::parseLiteral(StringRef text, bool optional) {
  if (llvm::isAlpha(text[0]) || text[0] == '_') {
    if (!optional)
      return parser.parseKeyword(text);
    return succeeded(parser.parseOptionalKeyword(text))
               ? OptionalParseResult(success())
               : std::nullopt;
  }
  using Fn = ParseResult (AsmParser::*)();
  static constexpr struct {
    StringLiteral text;
    Fn parse, parseOptional;
  } puncts[] = {
      {"->", &AsmParser::parseArrow, &AsmParser::parseOptionalArrow},
      {":", &AsmParser::parseColon, &AsmParser::parseOptionalColon},
      {",", &AsmParser::parseComma, &AsmParser::parseOptionalComma},
      {"=", &AsmParser::parseEqual, &AsmParser::parseOptionalEqual},
      {"(", &AsmParser::parseLParen, &AsmParser::parseOptionalLParen},
      {")", &AsmParser::parseRParen, &AsmParser::parseOptionalRParen},
      {"[", &AsmParser::parseLSquare, &AsmParser::parseOptionalLSquare},
      {"]", &AsmParser::parseRSquare, &AsmParser::parseOptionalRSquare},
      {"{", &AsmParser::parseLBrace, &AsmParser::parseOptionalLBrace},
      {"}", &AsmParser::parseRBrace, &AsmParser::parseOptionalRBrace},
      {"<", &AsmParser::parseLess, &AsmParser::parseOptionalLess},
      {">", &AsmParser::parseGreater, &AsmParser::parseOptionalGreater},
  };
  const auto *it =
      llvm::find_if(puncts, [&](const auto &p) { return p.text == text; });
  assert(it != std::end(puncts) && "unknown literal");
  if (!optional)
    return (parser.*it->parse)();
  return succeeded((parser.*it->parseOptional)())
             ? OptionalParseResult(success())
             : std::nullopt;
}

static std::string joinCases(const EnumInfo &e) {
  return llvm::join(e.cases, ", ");
}

OptionalParseResult FormatParser::parseKeyword(const FormatElement &e,
                                               bool optional) {
  const FieldInfo &f = info.fields[e.index];
  const EnumInfo &enumInfo = *f.enumInfo;
  auto cases = llvm::to_vector_of<StringRef>(enumInfo.cases);
  SMLoc loc = parser.getCurrentLocation();
  StringRef keyword;
  std::string string;
  bool isKeyword = succeeded(parser.parseOptionalKeyword(&keyword, cases));

  if (e.flags & FormatElement::Property) {
    if (!isKeyword) {
      if (enumInfo.isBitEnum ||
          failed(parser.parseOptionalString(&string, cases)))
        return std::nullopt;
      keyword = string;
    }
    uint64_t bits = 0;
    do
      bits |= *enumInfo.symbolize(keyword);
    while (enumInfo.isBitEnum &&
           succeeded(parser.parseOptionalKeyword(&keyword, cases)));
    result.setField(e.index, bits);
    return success();
  }

  if (!isKeyword) {
    if (enumInfo.isBitEnum || failed(parser.parseOptionalString(&string))) {
      if (optional)
        return std::nullopt;
      return ParseResult(
          parser.emitError(loc, "expected string or keyword containing one of "
                                "the following enum values for attribute '")
          << f.name << "' [" << joinCases(enumInfo) << "]");
    }
    keyword = string;
  }
  // An empty string leaves the field unset.
  if (keyword.empty())
    return success();

  uint64_t bits = 0;
  while (true) {
    std::optional<uint64_t> value = enumInfo.symbolize(keyword);
    if (!value)
      return ParseResult(parser.emitError(loc, "invalid ")
                         << f.name << " attribute specification: \"" << keyword
                         << '"');
    bits |= *value;
    if (!enumInfo.isBitEnum ||
        failed(e.text == "|" ? parser.parseOptionalVerticalBar()
                             : parser.parseOptionalComma()))
      break;
    if (parser.parseKeyword(&keyword))
      return failure();
  }
  result.setField(e.index, bits);
  return success();
}

OptionalParseResult FormatParser::parseField(const FormatElement &e,
                                             bool optional) {
  const FieldInfo &f = info.fields[e.index];
  if (e.flags & FormatElement::Implied) {
    result.setField(e.index, 1);
    return success();
  }
  if (f.kind == FieldInfo::Enum && e.flags & FormatElement::Keyword)
    return parseKeyword(e, optional);
  if (e.flags & FormatElement::SymbolName) {
    StringAttr name;
    if (optional && failed(parser.parseOptionalSymbolName(name)))
      return std::nullopt;
    if (!optional && parser.parseSymbolName(name))
      return failure();
    result.setNodeField(e.index, name);
    return success();
  }

  SMLoc loc = parser.getCurrentLocation();
  if (f.kind == FieldInfo::F64 &&
      (llvm::isDigit(*loc.getPointer()) || *loc.getPointer() == '-')) {
    double value;
    if (parser.parseFloat(value))
      return failure();
    result.setField(e.index, detail::getDoubleSlot(value));
    return success();
  }

  // Any type keeps the parser from reading a `: type`.
  Type type;
  if (f.kind == FieldInfo::Int)
    type = IntegerType::get(parser.getContext(), f.width,
                            IntegerType::SignednessSemantics(f.signedness));
  else if (e.flags & FormatElement::NoType)
    type = TokenType::get(parser.getContext());

  Attribute attr;
  if (optional) {
    auto parseAs = [&](auto kind) {
      OptionalParseResult r = parser.parseOptionalAttribute(kind, type);
      attr = kind;
      return r;
    };
    OptionalParseResult r = f.node == &StringAttr::info  ? parseAs(StringAttr())
                            : f.node == &ArrayAttr::info ? parseAs(ArrayAttr())
                                                         : parseAs(Attribute());
    if (!r.has_value() || failed(*r))
      return r;
  } else if (!f.mnemonic.empty() && !(e.flags & FormatElement::Qualified)) {
    attr = parser.parseStrippedAttr(
        [&] { return parseCIRAttribute(parser, f.mnemonic, loc, type); }, type);
    if (!attr)
      return failure();
  } else if (parser.parseAttribute(attr, type)) {
    return failure();
  }

  if (auto str = llvm::dyn_cast<StringAttr>(attr);
      str && e.flags & FormatElement::NoType)
    attr = StringAttr::get(parser.getContext(), str.getValue());
  bool isValid = f.kind != FieldInfo::Node
                     ? succeeded(setFieldFromAttr(info, e.index,
                                                  result.slots.data(), attr))
                 : f.node
                     ? &attr.getInfo() == f.node
                     : !f.check || f.check(uint64_t(attr.getAsOpaquePointer()));
  if (!isValid) {
    InFlightDiagnostic diag =
        parser.emitError(loc, "invalid kind of attribute specified");
    if (optional && !f.mnemonic.empty())
      diag << ": expected cir." << f.mnemonic << ", but found " << attr;
    return ParseResult(diag);
  }
  if (f.kind == FieldInfo::Node)
    result.setNodeField(e.index, attr);
  return success();
}

OptionalParseResult FormatParser::parseOperands(unsigned index, bool optional) {
  auto &group = state.operands[index];
  state.operandLocs[index] = parser.getCurrentLocation();
  switch (info.operands[index].kind) {
  case ValueInfo::Single:
    return parser.parseOperand(group[0]);
  case ValueInfo::Optional: {
    OpAsmParser::UnresolvedOperand operand;
    OptionalParseResult r = parser.parseOptionalOperand(operand);
    if (!r.has_value())
      return r;
    group.push_back(operand);
    return r;
  }
  case ValueInfo::Variadic:
    if (parser.parseOperandList(group))
      return failure();
    if (optional && group.empty())
      return std::nullopt;
    return success();
  }
  llvm_unreachable("unknown kind");
}

ParseResult FormatParser::parseSuccessors(unsigned index) {
  auto &group = state.successors[index];
  if (info.successors[index].kind == ValueInfo::Single)
    return parser.parseSuccessor(group[0]);
  Block *block;
  OptionalParseResult first = parser.parseOptionalSuccessor(block);
  if (!first.has_value())
    return success();
  if (failed(*first))
    return failure();
  group.push_back(block);
  while (succeeded(parser.parseOptionalComma())) {
    if (parser.parseSuccessor(block))
      return failure();
    group.push_back(block);
  }
  return success();
}

SmallVectorImpl<Type> &FormatParser::getTypes(TypeSource source) {
  switch (source.kind) {
  case TypeSource::Operand:
    return state.operandTypes[source.index];
  case TypeSource::Result:
    return state.resultTypes[source.index];
  case TypeSource::Operands:
    return state.allOperandTypes.emplace();
  case TypeSource::Results:
    return state.allResultTypes.emplace();
  }
  llvm_unreachable("unknown source");
}

ParseResult FormatParser::parseTypes(TypeSource source, bool qualified) {
  SmallVectorImpl<Type> &types = getTypes(source);
  if (source.kind == TypeSource::Operands || source.kind == TypeSource::Results)
    return parser.parseTypeList(types);
  const ValueInfo &v = source.kind == TypeSource::Operand
                           ? info.operands[source.index]
                           : info.results[source.index];
  if (v.kind == ValueInfo::Variadic)
    return parser.parseTypeList(types);
  Type type;
  if (v.kind == ValueInfo::Optional) {
    OptionalParseResult r = parser.parseOptionalType(type);
    if (r.has_value() && succeeded(*r))
      types.push_back(type);
    return r.has_value() ? *r : ParseResult(success());
  }
  SMLoc loc = parser.getCurrentLocation();
  if (v.mnemonic.empty() || qualified) {
    if (parser.parseType(type))
      return failure();
  } else {
    type = parser.parseStrippedType([&] {
      Type stripped = parseCIRType(parser, v.mnemonic, loc);
      // A type without parameters only has the full form.
      if (stripped && parser.getCurrentLocation() == loc)
        (void)parser.parseType(stripped = {});
      return stripped;
    });
    if (!type)
      return failure();
    if (type.getInfo().mnemonic != v.mnemonic)
      return parser.emitError(loc,
                              "invalid kind of type specified: expected cir.")
             << v.mnemonic << ", but found " << type;
  }
  types[0] = type;
  return success();
}

ParseResult FormatParser::parseFunctionalType(const FormatElement &e) {
  SmallVectorImpl<Type> &inputs = getTypes(e.types);
  SmallVectorImpl<Type> &results = getTypes(e.resultTypes);
  inputs.clear();
  results.clear();
  return parser.parseFunctionType(inputs, results);
}

ParseResult FormatParser::parseAttrDict() {
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  for (const FieldInfo &f : info.fields)
    if (result.attributes.get(f.name))
      return parser.emitError(loc, "inherent attribute '")
             << f.name
             << "' cannot be parsed from attr-dict when strict properties in "
                "assembly format is enabled";
  return success();
}

ParseResult FormatParser::setFields(SMLoc loc, DictionaryAttr dict) {
  auto emitError = [&] {
    return parser.emitError(loc, "invalid properties ") << dict << ": ";
  };
  for (auto [i, f] : llvm::enumerate(info.fields)) {
    Attribute attr = dict.get(f.name);
    if (attr && failed(setFieldFromAttr(info, i, result.slots.data(), attr)))
      return emitError() << "Invalid attribute `" << f.name
                         << "` in property conversion: " << attr;
  }
  for (NamedAttribute attr : dict.getValue())
    if (!info.findField(attr.getName().getValue()))
      return emitError() << "unknown key '" << attr.getName()
                         << "' when parsing properties dictionary";
  return success();
}

ParseResult FormatParser::parsePropDict(ArrayRef<FormatElement> entries) {
  if (failed(parser.parseOptionalLess()))
    return success();
  SMLoc loc = parser.getCurrentLocation();
  NamedAttrList attrs;
  if (parser.parseOptionalAttrDict(attrs))
    return failure();
  if (loc != parser.getCurrentLocation())
    return failure(parser.parseGreater() ||
                   setFields(loc, attrs.getDictionary(parser.getContext())));

  if (succeeded(parser.parseOptionalGreater()))
    return success();
  SmallVector<bool> seen(entries.size());
  while (true) {
    SMLoc keyLoc = parser.getCurrentLocation();
    StringRef key;
    if (parser.parseKeyword(&key))
      return failure();
    const FormatElement *e =
        llvm::find_if(entries, [&](const FormatElement &e) {
          return info.fields[e.index].name == key;
        });
    const FieldInfo *f = e == entries.end() ? nullptr : &info.fields[e->index];
    bool isFlag = f && f->kind == FieldInfo::Bool;
    if (!isFlag && parser.parseEqual())
      return failure();
    if (!f || std::exchange(seen[e - entries.begin()], true))
      return parser.emitError(
                 keyLoc,
                 "duplicate or unknown property in properties dictionary: ")
             << key;
    if (isFlag) {
      result.setField(e->index, 1);
      Attribute unit;
      SMLoc valueLoc;
      if (succeeded(parser.parseOptionalEqual())) {
        valueLoc = parser.getCurrentLocation();
        if (parser.parseAttribute(unit, TokenType::get(parser.getContext())))
          return failure();
        if (!llvm::isa<UnitAttr>(unit))
          return parser.emitError(valueLoc,
                                  "invalid kind of attribute specified");
      }
    } else {
      bool brackets = f->kind == FieldInfo::Enum && f->enumInfo->isBitEnum;
      if ((brackets && parser.parseLSquare()) ||
          failed(*parseField(*e, false)) || (brackets && parser.parseRSquare()))
        return failure();
    }
    if (succeeded(parser.parseOptionalGreater()))
      return success();
    if (parser.parseComma())
      return failure();
  }
}

ParseResult FormatParser::parseOptionalGroup(unsigned i) {
  const FormatElement &e = format.elements[i];
  unsigned thenEnd = i + 1 + e.numThen, first = i + 1;
  while (llvm::is_contained({FormatElement::Space, FormatElement::Newline},
                            format.elements[first].kind))
    ++first;
  OptionalParseResult r = parseElement(first, true);
  if (!r.has_value())
    return parseRange(thenEnd, thenEnd + e.numElse);
  if (failed(*r))
    return failure();
  return parseRange(first, thenEnd);
}

ParseResult FormatParser::parseOIList(unsigned i) {
  unsigned end = i + 1 + format.elements[i].numThen;
  SmallPtrSet<const FormatElement *, 8> seen;
  while (true) {
    unsigned clause = i + 1;
    for (; clause != end; clause += 1 + format.elements[clause].numThen)
      if (parseLiteral(format.elements[clause + 1].text, true).has_value())
        break;
    if (clause == end)
      return success();
    const FormatElement &e = format.elements[clause];
    if (!seen.insert(&e).second)
      return parser.emitError(parser.getNameLoc(), "`")
             << format.elements[clause + 1].text
             << "` clause can appear at most once in the expansion of the "
                "oilist directive";
    if (parseRange(clause + 2, clause + 1 + e.numThen))
      return failure();
  }
}

OptionalParseResult FormatParser::parseElement(unsigned &i, bool optional) {
  unsigned pos = i++;
  const FormatElement &e = format.elements[pos];
  switch (e.kind) {
  case FormatElement::Literal:
    return parseLiteral(e.text, optional);
  case FormatElement::Space:
  case FormatElement::Newline:
    return success();
  case FormatElement::Field:
    return parseField(e, optional);
  case FormatElement::Operand:
    return parseOperands(e.index, optional);
  case FormatElement::Operands:
    state.allOperandsLoc = parser.getCurrentLocation();
    return parser.parseOperandList(state.allOperands);
  case FormatElement::Region: {
    std::unique_ptr<Region> &region = state.regions[e.index][0];
    if (optional) {
      OptionalParseResult r = parser.parseOptionalRegion(*region);
      if (!r.has_value() || (succeeded(*r) && region->empty()))
        return std::nullopt;
      if (failed(*r))
        return failure();
    } else if (parser.parseRegion(*region)) {
      return failure();
    }
    if (info.implicitTerminator)
      detail::ensureTerminator(info, *region, result.location);
    return success();
  }
  case FormatElement::Successor:
    return parseSuccessors(e.index);
  case FormatElement::Type:
    return parseTypes(e.types, e.flags & FormatElement::Qualified);
  case FormatElement::FunctionalType:
    return parseFunctionalType(e);
  case FormatElement::AttrDict:
    return parseAttrDict();
  case FormatElement::PropDict:
    i += e.numThen;
    return parsePropDict(format.elements.slice(pos + 1, e.numThen));
  case FormatElement::Custom:
    return format.customs[e.index].parse(parser, state);
  case FormatElement::Optional:
    i += e.numThen + e.numElse;
    return parseOptionalGroup(pos);
  case FormatElement::OIList:
    i += e.numThen;
    return parseOIList(pos);
  case FormatElement::Clause:
    break;
  }
  llvm_unreachable("a clause is part of a list");
}

ParseResult FormatParser::checkSource(const TypeRule &rule,
                                      SmallVectorImpl<bool> &checked) {
  bool isOperand = rule.kind == TypeRule::FromOperand;
  if (!rule.transform || (!isOperand && rule.kind != TypeRule::FromResult) ||
      std::exchange(checked[rule.index + (isOperand ? info.results.size() : 0)],
                    true))
    return success();
  const ValueInfo &v = (isOperand ? info.operands : info.results)[rule.index];
  for (Type type : (isOperand ? state.operandTypes[rule.index]
                              : state.resultTypes[rule.index]))
    if (v.check && !v.check(type))
      return parser.emitError(parser.getNameLoc())
             << "'" << v.name << "' must be " << v.summary << ", but got "
             << type;
  return success();
}

SmallVector<Type, 4> FormatParser::resolve(const TypeRule &rule,
                                           ArrayRef<Type> parsed,
                                           bool &isSingle) {
  SmallVector<Type, 4> types;
  isSingle = true;
  switch (rule.kind) {
  case TypeRule::Parsed:
    isSingle = false;
    llvm::append_range(types, parsed);
    return types;
  case TypeRule::FromOperand:
    isSingle = info.operands[rule.index].kind == ValueInfo::Single;
    llvm::append_range(types, state.operandTypes[rule.index]);
    break;
  case TypeRule::FromResult:
    isSingle = info.results[rule.index].kind == ValueInfo::Single;
    llvm::append_range(types, state.resultTypes[rule.index]);
    break;
  case TypeRule::FromField:
    types.push_back(
        llvm::cast<TypedAttr>(detail::getSlotAttr(result.slots[rule.index]))
            .getType());
    break;
  case TypeRule::Built:
    types.push_back(rule.build(parser.getContext()));
    break;
  }
  if (rule.transform)
    for (Type &type : types)
      type = rule.transform(type);
  return types;
}

ParseResult FormatParser::resolveOperands() {
  bool isSingle;
  if (state.allOperandsLoc.isValid() || state.allOperandTypes) {
    bool hasOperands = state.allOperandsLoc.isValid();
    SmallVector<OpAsmParser::UnresolvedOperand, 4> &operands =
        state.allOperands;
    if (!hasOperands)
      for (const auto &group : state.operands)
        llvm::append_range(operands, group);
    if (!state.allOperandTypes) {
      state.allOperandTypes.emplace();
      for (auto [rule, parsed] :
           llvm::zip_equal(format.operandTypes, state.operandTypes))
        llvm::append_range(*state.allOperandTypes,
                           resolve(rule, parsed, isSingle));
    }
    return parser.resolveOperands(operands, *state.allOperandTypes,
                                  hasOperands ? state.allOperandsLoc
                                              : parser.getNameLoc(),
                                  result.operands);
  }
  for (auto [i, group] : llvm::enumerate(state.operands)) {
    SmallVector<Type, 4> types =
        resolve(format.operandTypes[i], state.operandTypes[i], isSingle);
    if (isSingle ? parser.resolveOperands(group, types[0], result.operands)
                 : parser.resolveOperands(group, types, state.operandLocs[i],
                                          result.operands))
      return failure();
  }
  return success();
}

ParseResult FormatParser::finish() {
  for (auto &group : state.regions)
    result.addRegions(group);
  for (const auto &group : state.successors)
    result.addSuccessors(group);
  if (info.hasOperandSegments())
    for (auto [size, group] :
         llvm::zip(MutableArrayRef(info.getOperandSegments(result.slots.data()),
                                   state.operands.size()),
                   state.operands))
      size = group.size();

  // The transforms assume that their argument satisfies its constraint.
  SmallVector<bool> checked(info.results.size() + info.operands.size());
  for (ArrayRef<TypeRule> rules : {format.resultTypes, format.operandTypes})
    for (const TypeRule &rule : rules)
      if (checkSource(rule, checked))
        return failure();

  if (state.allResultTypes) {
    llvm::append_range(result.types, *state.allResultTypes);
  } else {
    bool isSingle;
    for (auto [rule, parsed] :
         llvm::zip_equal(format.resultTypes, state.resultTypes))
      llvm::append_range(result.types, resolve(rule, parsed, isSingle));
  }
  return resolveOperands();
}

ParseResult cir::parseFormat(const FormatInfo &format, OpAsmParser &parser,
                             OperationState &result) {
  return FormatParser(format, parser, result).parse();
}
