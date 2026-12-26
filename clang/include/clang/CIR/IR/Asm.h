//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The printer and parser interfaces used by custom assembly formats. One
// implementation exists, so neither is virtual.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_ASM_H
#define CLANG_CIR_IR_ASM_H

#include "clang/CIR/IR/Operation.h"

namespace cir {
class Builder;
namespace detail {
class PrinterImpl;
class ParserImpl;
} // namespace detail

//===----------------------------------------------------------------------===//
// Printing
//===----------------------------------------------------------------------===//

// Registers `mlir-print-debuginfo` and the like, which set the default flags.
void registerPrinterOptions();

class OpPrintingFlags {
public:
  // Initialized from the command line options.
  OpPrintingFlags();
  OpPrintingFlags &enableDebugInfo(bool enable = true,
                                   bool prettyForm = false) {
    debugInfo = enable;
    debugInfoPretty = prettyForm;
    return *this;
  }
  OpPrintingFlags &printGenericOpForm(bool enable = true) {
    genericForm = enable;
    return *this;
  }
  OpPrintingFlags &skipRegions(bool skip = true) {
    noRegions = skip;
    return *this;
  }
  OpPrintingFlags &assumeVerified(bool enable = true) {
    verified = enable;
    return *this;
  }
  OpPrintingFlags &useLocalScope(bool enable = true) {
    localScope = enable;
    return *this;
  }

  bool debugInfo = false, debugInfoPretty = false, genericForm = false,
       noRegions = false, verified = false, localScope = false,
       printValueUsers = false;
};

// Reusable numbering of an operation for printing.
class AsmState {
public:
  AsmState(Operation op, const OpPrintingFlags &flags = OpPrintingFlags());
  ~AsmState();
  std::unique_ptr<detail::PrinterImpl> impl;
};

class AsmPrinter {
  template <typename T> using NodeInfoOf = decltype(&T::info);

public:
  explicit AsmPrinter(detail::PrinterImpl &impl) : impl(&impl) {}
  raw_ostream &getStream() const;

  void printType(Type type);
  void printAttribute(Attribute attr);
  void printAttributeWithoutType(Attribute attr);
  void printNamedAttribute(NamedAttribute attr);
  void printFloat(const APFloat &value);
  void printKeywordOrString(StringRef keyword);
  void printString(StringRef string);
  void printSymbolName(StringRef symbolRef);

  // Prints without the `!cir.mnemonic` prefix if the static type is one class,
  // so that the parser knows it. Other parameters print as with `<<`.
  template <typename T> void printStrippedAttrOrType(T a) {
    if constexpr (llvm::is_detected<NodeInfoOf, T>::value) {
      if constexpr (std::is_convertible_v<T, Type>)
        printStrippedType(a);
      else
        printStrippedAttr(a);
    } else {
      *this << a;
    }
  }
  template <typename T> void printStrippedAttrOrType(std::optional<T> a) {
    if (a)
      printStrippedAttrOrType(*a);
  }
  template <typename AttrOrType>
  void printStrippedAttrOrType(ArrayRef<AttrOrType> range) {
    llvm::interleaveComma(range, getStream(),
                          [&](AttrOrType a) { printStrippedAttrOrType(a); });
  }
  void printStrippedAttr(Attribute attr);
  void printStrippedType(Type type);

  void printOptionalArrowTypeList(TypeRange types) {
    if (!types.empty())
      printArrowTypeList(types);
  }
  void printArrowTypeList(TypeRange types);
  template <typename InputRangeT, typename ResultRangeT>
  void printFunctionalType(InputRangeT &&inputs, ResultRangeT &&results) {
    printFunctionalTypeImpl(llvm::to_vector_of<Type>(inputs),
                            llvm::to_vector_of<Type>(results));
  }
  void printFunctionalType(TypeRange inputs, TypeRange results) {
    printFunctionalTypeImpl(llvm::to_vector_of<Type>(inputs),
                            llvm::to_vector_of<Type>(results));
  }

  void printOptionalAttrDict(ArrayRef<NamedAttribute> attrs,
                             ArrayRef<StringRef> elidedAttrs = {});
  void printOptionalAttrDictWithKeyword(ArrayRef<NamedAttribute> attrs,
                                        ArrayRef<StringRef> elidedAttrs = {});

  // Marks `attrOrType` as being printed until the result is destroyed. Fails
  // if it already is.
  class CyclicPrintReset {
    detail::PrinterImpl *impl;

  public:
    explicit CyclicPrintReset(detail::PrinterImpl *impl) : impl(impl) {}
    CyclicPrintReset(CyclicPrintReset &&o) : impl(o.impl) { o.impl = nullptr; }
    ~CyclicPrintReset();
  };
  template <typename AttrOrTypeT>
  FailureOr<CyclicPrintReset> tryStartCyclicPrint(AttrOrTypeT attrOrType) {
    if (failed(pushCyclicPrinting(attrOrType.getAsOpaquePointer())))
      return failure();
    return CyclicPrintReset(impl);
  }

protected:
  void printFunctionalTypeImpl(ArrayRef<Type> inputs, ArrayRef<Type> results);
  LogicalResult pushCyclicPrinting(const void *p);
  friend class detail::PrinterImpl;
  detail::PrinterImpl *impl;
};

template <typename P>
using EnablePrinter = std::enable_if_t<std::is_base_of_v<AsmPrinter, P>, P &>;
template <typename P> EnablePrinter<P> operator<<(P &p, Type type) {
  p.printType(type);
  return p;
}
template <typename P> EnablePrinter<P> operator<<(P &p, Attribute attr) {
  p.printAttribute(attr);
  return p;
}
template <
    typename P, typename T,
    std::enable_if_t<!std::is_convertible_v<T &, Value &> &&
                     !std::is_convertible_v<T, Type> &&
                     !std::is_convertible_v<T, Attribute> &&
                     !std::is_convertible_v<T, ValueRange> &&
                     !llvm::is_one_of<T, bool, float, double, APFloat>::value &&
                     !std::is_enum_v<T>> * = nullptr>
auto operator<<(P &p, const T &other)
    -> std::enable_if_t<std::is_base_of_v<AsmPrinter, P>,
                        decltype(p.getStream() << other, p)> & {
  p.getStream() << other;
  return p;
}
template <typename P> EnablePrinter<P> operator<<(P &p, bool value) {
  return p << (value ? StringRef("true") : StringRef("false"));
}
template <typename P> EnablePrinter<P> operator<<(P &p, double value) {
  p.printFloat(APFloat(value));
  return p;
}
template <typename P> EnablePrinter<P> operator<<(P &p, const APFloat &value) {
  p.printFloat(value);
  return p;
}
template <typename P, typename T>
std::enable_if_t<std::is_base_of_v<AsmPrinter, P> && std::is_enum_v<T>, P &>
operator<<(P &p, T value) {
  p.getStream() << stringifyEnum(value);
  return p;
}
template <typename P, typename T>
EnablePrinter<P> operator<<(P &p, ArrayRef<T> range) {
  llvm::interleaveComma(range, p.getStream(), [&](const T &t) { p << t; });
  return p;
}
template <typename P>
EnablePrinter<P> operator<<(P &p, const TypeRange &types) {
  llvm::interleaveComma(types, p.getStream(), [&](Type t) { p.printType(t); });
  return p;
}

class OpAsmPrinter : public AsmPrinter {
public:
  using AsmPrinter::AsmPrinter;

  void printNewline();
  void increaseIndent();
  void decreaseIndent();
  void printOperand(Value value);
  void printOperand(Value value, raw_ostream &os);
  void printOperands(ValueRange operands) {
    llvm::interleaveComma(operands, getStream(),
                          [&](Value v) { printOperand(v); });
  }
  void printSuccessor(Block successor);
  void printSuccessorAndUseList(Block successor, ValueRange succOperands);
  void printRegion(Region region, bool printEntryBlockArgs = true,
                   bool printBlockTerminators = true,
                   bool printEmptyBlock = false);
  void printRegionArgument(BlockArgument arg,
                           ArrayRef<NamedAttribute> argAttrs = {},
                           bool omitType = false);
  void shadowRegionArgs(Region region, ValueRange namesToUse);
  void printGenericOp(Operation op, bool printOpName = true);
  void printCustomOrGenericOp(Operation op);
  void printOptionalLocationSpecifier(Location loc);
};
template <typename P, typename T,
          std::enable_if_t<std::is_base_of_v<OpAsmPrinter, P> &&
                           std::is_base_of_v<Value, T>> * = nullptr>
P &operator<<(P &p, T value) {
  p.printOperand(value);
  return p;
}
template <typename T,
          std::enable_if_t<(std::is_convertible_v<T, ValueRange> &&
                            !std::is_base_of_v<Value, T>)> * = nullptr>
OpAsmPrinter &operator<<(OpAsmPrinter &p, const T &values) {
  p.printOperands(values);
  return p;
}
inline OpAsmPrinter &operator<<(OpAsmPrinter &p, Block value) {
  p.printSuccessor(value);
  return p;
}

//===----------------------------------------------------------------------===//
// Parsing
//===----------------------------------------------------------------------===//

template <typename EnumT> std::optional<EnumT> symbolizeEnum(llvm::StringRef);

template <typename T, typename Enable = void> struct FieldParser;

class AsmParser {
protected:
  enum class AttrKind { Array, Dictionary, String, Symbol, Any };
  template <typename T> static constexpr AttrKind attrKindOf() {
    if (std::is_same_v<T, ArrayAttr>)
      return AttrKind::Array;
    if (std::is_same_v<T, StringAttr>)
      return AttrKind::String;
    if (std::is_base_of_v<SymbolRefAttr, T>)
      return AttrKind::Symbol;
    return AttrKind::Any;
  }

public:
  explicit AsmParser(detail::ParserImpl &impl) : impl(impl) {}

  Context *getContext() const;
  Builder &getBuilder() const;
  SMLoc getCurrentLocation();
  SMLoc getNameLoc() const;
  Location getEncodedSourceLoc(SMLoc loc);
  InFlightDiagnostic emitError(SMLoc loc, const Twine &message = {});

  // Build an attribute or type, reporting verifier errors at `loc`.
  template <typename T, typename... ParamsT>
  auto getChecked(SMLoc loc, ParamsT &&...params) {
    return T::getChecked([&] { return emitError(loc); },
                         std::forward<ParamsT>(params)...);
  }
  template <typename T, typename... ParamsT>
  auto getChecked(ParamsT &&...params) {
    return T::getChecked([&] { return emitError(getNameLoc()); },
                         std::forward<ParamsT>(params)...);
  }

  ParseResult parseArrow();
  ParseResult parseOptionalArrow();
  ParseResult parseLBrace();
  ParseResult parseOptionalLBrace();
  ParseResult parseRBrace();
  ParseResult parseOptionalRBrace();
  ParseResult parseColon();
  ParseResult parseOptionalColon();
  ParseResult parseComma();
  ParseResult parseOptionalComma();
  ParseResult parseEqual();
  ParseResult parseOptionalEqual();
  ParseResult parseLess();
  ParseResult parseOptionalLess();
  ParseResult parseGreater();
  ParseResult parseOptionalGreater();
  ParseResult parseQuestion();
  ParseResult parseOptionalQuestion();
  ParseResult parseStar();
  ParseResult parseOptionalStar();
  ParseResult parsePlus();
  ParseResult parseOptionalPlus();
  ParseResult parseMinus();
  ParseResult parseOptionalMinus();
  ParseResult parseVerticalBar();
  ParseResult parseOptionalVerticalBar();
  ParseResult parseLParen();
  ParseResult parseOptionalLParen();
  ParseResult parseRParen();
  ParseResult parseOptionalRParen();
  ParseResult parseLSquare();
  ParseResult parseOptionalLSquare();
  ParseResult parseRSquare();
  ParseResult parseOptionalRSquare();
  ParseResult parseEllipsis();
  ParseResult parseOptionalEllipsis();

  ParseResult parseString(std::string *string);
  ParseResult parseOptionalString(std::string *string);
  ParseResult parseOptionalString(std::string *string,
                                  ArrayRef<StringRef> allowedValues);
  ParseResult parseFloat(double &result);
  ParseResult parseFloat(const llvm::fltSemantics &sem, APFloat &result);
  OptionalParseResult parseOptionalAPInteger(APInt &result);
  template <typename IntT> ParseResult parseInteger(IntT &result) {
    SMLoc loc = getCurrentLocation();
    OptionalParseResult r = parseOptionalInteger(result);
    if (!r.has_value())
      return emitError(loc, "expected integer value");
    return *r;
  }
  template <typename IntT>
  OptionalParseResult parseOptionalInteger(IntT &result) {
    SMLoc loc = getCurrentLocation();
    APInt v;
    OptionalParseResult r = parseOptionalAPInteger(v);
    if (!r.has_value() || failed(*r))
      return r;
    if constexpr (std::is_same_v<IntT, APInt>) {
      result = v;
      return success();
    } else {
      // The sign bit is only set for a negative number, which wraps if IntT is
      // unsigned.
      result = IntT(v.sextOrTrunc(sizeof(IntT) * 8).getLimitedValue());
      if (APInt(v.getBitWidth(), result, std::is_signed_v<IntT>,
                /*implicitTrunc=*/true) != v)
        return ParseResult(emitError(loc, "integer value too large"));
      return success();
    }
  }

  enum class Delimiter {
    None,
    Paren,
    Square,
    LessGreater,
    Braces,
    OptionalParen,
    OptionalSquare,
    OptionalLessGreater,
    OptionalBraces,
  };
  ParseResult parseCommaSeparatedList(Delimiter delimiter,
                                      function_ref<ParseResult()> parseElt,
                                      StringRef contextMessage = {});
  ParseResult parseCommaSeparatedList(function_ref<ParseResult()> parseElt) {
    return parseCommaSeparatedList(Delimiter::None, parseElt);
  }

  ParseResult parseKeyword(StringRef keyword, const Twine &msg = {});
  ParseResult parseKeyword(StringRef *keyword) {
    SMLoc loc = getCurrentLocation();
    if (succeeded(parseOptionalKeyword(keyword)))
      return success();
    return emitError(loc, "expected valid keyword");
  }
  ParseResult parseOptionalKeyword(StringRef keyword);
  ParseResult parseOptionalKeyword(StringRef *keyword);
  ParseResult parseOptionalKeyword(StringRef *keyword,
                                   ArrayRef<StringRef> allowedValues);
  ParseResult parseKeywordOrString(std::string *result);
  ParseResult parseOptionalKeywordOrString(std::string *result);

  ParseResult parseAttribute(Attribute &result, Type type = {});
  OptionalParseResult parseOptionalAttribute(Attribute &result, Type type = {});
  template <typename AttrType>
  ParseResult parseAttribute(AttrType &result, Type type = {}) {
    SMLoc loc = getCurrentLocation();
    Attribute attr;
    if (failed(parseAttribute(attr, type)))
      return failure();
    result = llvm::dyn_cast<AttrType>(attr);
    if (!result)
      return emitError(loc, "invalid kind of attribute specified");
    return success();
  }
  // Restricted to the attribute kinds that are recognizable by one token.
  template <typename AttrType>
  OptionalParseResult parseOptionalAttribute(AttrType &result, Type type = {}) {
    static_assert(attrKindOf<AttrType>() != AttrKind::Any);
    if (!isOptionalAttrStart(attrKindOf<AttrType>()))
      return std::nullopt;
    return parseAttribute(result, type);
  }
  // Parse an attribute without its `#cir.mnemonic` prefix.
  template <typename AttrType>
  ParseResult parseCustomAttributeWithFallback(AttrType &result,
                                               Type type = {}) {
    SMLoc loc = getCurrentLocation();
    Attribute attr = parseStrippedAttr(
        [&]() -> Attribute { return AttrType::parse(*this, type); }, type);
    if (!attr)
      return failure();
    result = llvm::dyn_cast<AttrType>(attr);
    if (!result)
      return emitError(loc, "invalid kind of attribute specified");
    return success();
  }
  template <typename TypeT>
  ParseResult parseCustomTypeWithFallback(TypeT &result) {
    SMLoc loc = getCurrentLocation();
    Type type =
        parseStrippedType([&]() -> Type { return TypeT::parse(*this); });
    if (!type)
      return failure();
    return castParsedType(loc, type, result);
  }
  // Calls `parse` unless the next token starts a full attribute.
  Attribute parseStrippedAttr(function_ref<Attribute()> parse, Type type);
  Type parseStrippedType(function_ref<Type()> parse);

  ParseResult parseOptionalAttrDict(NamedAttrList &result);
  ParseResult parseOptionalAttrDictWithKeyword(NamedAttrList &result);
  ParseResult parseSymbolName(StringAttr &result) {
    if (failed(parseOptionalSymbolName(result)))
      return emitError(getCurrentLocation(),
                       "expected valid '@'-identifier for symbol name");
    return success();
  }
  ParseResult parseOptionalSymbolName(StringAttr &result);

  ParseResult parseType(Type &result);
  OptionalParseResult parseOptionalType(Type &result);
  template <typename TypeT> ParseResult parseType(TypeT &result) {
    SMLoc loc = getCurrentLocation();
    Type type;
    if (failed(parseType(type)))
      return failure();
    return castParsedType(loc, type, result);
  }
  ParseResult parseTypeList(SmallVectorImpl<Type> &result);
  ParseResult parseArrowTypeList(SmallVectorImpl<Type> &result);
  // `(inputs) -> results`.
  ParseResult parseFunctionType(SmallVectorImpl<Type> &inputs,
                                SmallVectorImpl<Type> &results);
  ParseResult parseOptionalArrowTypeList(SmallVectorImpl<Type> &result);
  template <typename TypeT> ParseResult parseColonType(TypeT &result) {
    return failure(failed(parseColon()) || failed(parseType(result)));
  }
  ParseResult parseColonTypeList(SmallVectorImpl<Type> &result) {
    return failure(failed(parseColon()) || failed(parseTypeList(result)));
  }

  // Sets `body` to the source text between the `<` at the current token and its
  // matching `>`, and continues after them.
  ParseResult parseBalancedBody(StringRef &body);

  // Marks an identified type as being parsed until the result is destroyed.
  class CyclicParseReset {
    detail::ParserImpl *impl;

  public:
    explicit CyclicParseReset(detail::ParserImpl *impl) : impl(impl) {}
    CyclicParseReset(CyclicParseReset &&o) : impl(o.impl) { o.impl = nullptr; }
    ~CyclicParseReset();
  };
  template <typename AttrOrTypeT>
  FailureOr<CyclicParseReset> tryStartCyclicParse(AttrOrTypeT attrOrType) {
    if (failed(pushCyclicParsing(attrOrType.getAsOpaquePointer())))
      return failure();
    return CyclicParseReset(&impl);
  }

  detail::ParserImpl &getImpl() { return impl; }

protected:
  template <typename TypeT> using MnemonicT = decltype(TypeT::getMnemonic());
  template <typename TypeT>
  ParseResult castParsedType(SMLoc loc, Type type, TypeT &result) {
    if ((result = llvm::dyn_cast<TypeT>(type)))
      return success();
    InFlightDiagnostic diag = emitError(loc, "invalid kind of type specified");
    if constexpr (llvm::is_detected<MnemonicT, TypeT>::value)
      diag << ": expected cir." << TypeT::getMnemonic() << ", but found "
           << type;
    return diag;
  }
  bool isOptionalAttrStart(AttrKind kind);
  LogicalResult pushCyclicParsing(const void *p);
  detail::ParserImpl &impl;
};

// What has been parsed of an operation.
struct OperationState {
  Location location;
  const OpInfo &info;
  SmallVector<Value, 4> operands;
  SmallVector<Type, 4> types;
  // Named attributes that are not fields of the op.
  NamedAttrList attributes;
  SmallVector<Block, 1> successors;
  SmallVector<Owning<Region>, 1> regions;
  SmallVector<uint64_t, 4> fieldData;

  OperationState(Location location, const OpInfo &info)
      : location(location), info(info),
        fieldData(info.initialFields, info.initialFields + info.numFieldWords) {
  }

  Context *getContext() const { return location.getContext(); }
  uint64_t getField(unsigned i) const {
    return info.fields[i].pos.get(
        fieldData.data(), Arena::getStart(&getContext()->arena.getTables()));
  }
  void setField(FieldPos pos, uint64_t value) {
    pos.set(fieldData.data(), value);
  }
  void setField(unsigned i, uint64_t value) {
    setField(info.fields[i].pos, value);
  }
  void setNodeField(FieldPos pos, Attribute value) {
    setField(pos, reinterpret_cast<uintptr_t>(value.getAsOpaquePointer()));
  }
  void setNodeField(unsigned i, Attribute value) {
    setNodeField(info.fields[i].pos, value);
  }
  Region addRegion() {
    return regions.emplace_back(Region::create(getContext())).get();
  }
};

class OpAsmParser : public AsmParser {
public:
  using AsmParser::AsmParser;

  // An operand that has been named but whose type is not known.
  struct UnresolvedOperand {
    SMLoc location;
    StringRef name;
    unsigned number;
  };
  // A region or function argument.
  struct Argument {
    UnresolvedOperand ssaName;
    Type type;
    DictionaryAttr attrs;
    std::optional<Location> sourceLoc;
  };

  ParseResult parseOptionalLocationSpecifier(std::optional<Location> &result);

  ParseResult parseOperand(UnresolvedOperand &result,
                           bool allowResultNumber = true);
  OptionalParseResult parseOptionalOperand(UnresolvedOperand &result,
                                           bool allowResultNumber = true);
  ParseResult parseOperandList(SmallVectorImpl<UnresolvedOperand> &result,
                               Delimiter delimiter = Delimiter::None,
                               bool allowResultNumber = true,
                               int requiredOperandCount = -1);
  ParseResult parseOperandList(SmallVectorImpl<UnresolvedOperand> &result,
                               int requiredOperandCount,
                               Delimiter delimiter = Delimiter::None) {
    return parseOperandList(result, delimiter, true, requiredOperandCount);
  }

  ParseResult resolveOperand(const UnresolvedOperand &operand, Type type,
                             SmallVectorImpl<Value> &result);
  template <typename Operands = ArrayRef<UnresolvedOperand>>
  ParseResult resolveOperands(Operands &&operands, Type type,
                              SmallVectorImpl<Value> &result) {
    for (const UnresolvedOperand &operand : operands)
      if (failed(resolveOperand(operand, type, result)))
        return failure();
    return success();
  }
  template <typename Operands = ArrayRef<UnresolvedOperand>,
            typename Types = ArrayRef<Type>>
  std::enable_if_t<!std::is_convertible_v<Types, Type>, ParseResult>
  resolveOperands(Operands &&operands, Types &&types, SMLoc loc,
                  SmallVectorImpl<Value> &result) {
    size_t operandSize = llvm::range_size(operands);
    size_t typeSize = llvm::range_size(types);
    if (operandSize != typeSize)
      return emitError(loc)
             << "number of operands and types do not match: got " << operandSize
             << " operands and " << typeSize << " types";
    for (auto [operand, type] : llvm::zip_equal(operands, types))
      if (failed(resolveOperand(operand, type, result)))
        return failure();
    return success();
  }

  ParseResult parseArgument(Argument &result, bool allowType = false,
                            bool allowAttrs = false);
  OptionalParseResult parseOptionalArgument(Argument &result,
                                            bool allowType = false,
                                            bool allowAttrs = false);
  ParseResult parseArgumentList(SmallVectorImpl<Argument> &result,
                                Delimiter delimiter = Delimiter::None,
                                bool allowType = false,
                                bool allowAttrs = false);

  ParseResult parseRegion(Region region, ArrayRef<Argument> arguments = {},
                          bool enableNameShadowing = false);
  OptionalParseResult parseOptionalRegion(Region region,
                                          ArrayRef<Argument> arguments = {},
                                          bool enableNameShadowing = false);
  OptionalParseResult parseOptionalRegion(Owning<Region> &region,
                                          ArrayRef<Argument> arguments = {},
                                          bool enableNameShadowing = false);

  ParseResult parseSuccessor(Block &dest);
  OptionalParseResult parseOptionalSuccessor(Block &dest);
  ParseResult parseSuccessorAndUseList(Block &dest,
                                       SmallVectorImpl<Value> &operands);
};

//===----------------------------------------------------------------------===//
// FieldParser
//===----------------------------------------------------------------------===//

template <typename T>
struct FieldParser<T, std::enable_if_t<std::is_base_of_v<Attribute, T>>> {
  static FailureOr<T> parse(AsmParser &parser) {
    T value;
    if (failed(parseImpl(parser, value, 0)))
      return failure();
    return value;
  }

private:
  // The stripped form is accepted by the classes that can parse themselves.
  template <typename U>
  static auto parseImpl(AsmParser &parser, U &value, int)
      -> decltype(U::parse(parser, Type()), ParseResult(success())) {
    return parser.parseCustomAttributeWithFallback(value);
  }
  template <typename U>
  static ParseResult parseImpl(AsmParser &parser, U &value, long) {
    return parser.parseAttribute(value);
  }
};
template <typename T>
struct FieldParser<T, std::enable_if_t<std::is_base_of_v<Type, T>>> {
  static FailureOr<T> parse(AsmParser &parser) {
    T value;
    if (failed(parseImpl(parser, value, 0)))
      return failure();
    return value;
  }

private:
  template <typename U>
  static auto parseImpl(AsmParser &parser, U &value, int)
      -> decltype(U::parse(parser), ParseResult(success())) {
    return parser.parseCustomTypeWithFallback(value);
  }
  template <typename U>
  static ParseResult parseImpl(AsmParser &parser, U &value, long) {
    return parser.parseType(value);
  }
};
template <typename T>
struct FieldParser<
    T, std::enable_if_t<(std::is_integral_v<T> && !std::is_same_v<T, bool>)>> {
  static FailureOr<T> parse(AsmParser &parser) {
    T value = 0;
    if (failed(parser.parseInteger(value)))
      return failure();
    return value;
  }
};
template <> struct FieldParser<bool> {
  static FailureOr<bool> parse(AsmParser &parser);
};
template <> struct FieldParser<std::string> {
  static FailureOr<std::string> parse(AsmParser &parser) {
    std::string value;
    if (failed(parser.parseString(&value)))
      return failure();
    return value;
  }
};
// The keyword of an enumerator.
template <typename T>
struct FieldParser<T, std::enable_if_t<std::is_enum_v<T>>> {
  static FailureOr<T> parse(AsmParser &parser) {
    SMLoc loc = parser.getCurrentLocation();
    std::string keyword;
    if (failed(parser.parseKeywordOrString(&keyword)))
      return failure();
    if (std::optional<T> value = symbolizeEnum<T>(keyword))
      return *value;
    return parser.emitError(loc, "invalid enumerator: ") << keyword;
  }
};
// A comma separated list.
template <typename T> struct FieldParser<SmallVector<T>> {
  static FailureOr<SmallVector<T>> parse(AsmParser &parser) {
    SmallVector<T> elements;
    auto parseElt = [&]() -> ParseResult {
      FailureOr<T> elt = FieldParser<T>::parse(parser);
      if (failed(elt))
        return failure();
      elements.push_back(*elt);
      return success();
    };
    if (failed(parser.parseCommaSeparatedList(parseElt)))
      return failure();
    return elements;
  }
};
// Absent if the next token cannot start the value.
template <typename T> struct FieldParser<std::optional<T>> {
  static FailureOr<std::optional<T>> parse(AsmParser &parser) {
    if constexpr (std::is_integral_v<T>) {
      T value;
      OptionalParseResult r = parser.parseOptionalInteger(value);
      if (!r.has_value())
        return std::optional<T>();
      if (failed(*r))
        return failure();
      return std::optional<T>(value);
    } else {
      FailureOr<T> value = FieldParser<T>::parse(parser);
      if (failed(value))
        return failure();
      return std::optional<T>(*value);
    }
  }
};

} // namespace cir

#endif // CLANG_CIR_IR_ASM_H
