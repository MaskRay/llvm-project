//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prints operations, attributes, types and locations as text.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Format.h"
#include "clang/CIR/IR/Hooks.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace cir;
using detail::PrinterImpl;

//===----------------------------------------------------------------------===//
// OpPrintingFlags
//===----------------------------------------------------------------------===//

namespace {
struct PrintOption : llvm::cl::opt<bool> {
  PrintOption(StringRef name, StringRef help)
      : opt(name, llvm::cl::Hidden, llvm::cl::desc(help)) {}
};
struct PrinterOptions {
  PrintOption debugInfo{"mlir-print-debuginfo", "Print locations"};
  PrintOption generic{"mlir-print-op-generic", "Print the generic op form"};
  PrintOption assumeVerified{"mlir-print-assume-verified",
                             "Skip op verification when using custom printers"};
  PrintOption localScope{
      "mlir-print-local-scope",
      "Print types, attributes and locations inline, without aliases"};
  PrintOption skipRegions{"mlir-print-skip-regions", "Skip regions of ops"};
  PrintOption valueUsers{
      "mlir-print-value-users",
      "Print users of results and block arguments as a comment"};
};
} // namespace

static PrinterOptions *printerOptions;

void cir::registerPrinterOptions() {
  static PrinterOptions options;
  printerOptions = &options;
}

OpPrintingFlags::OpPrintingFlags() {
  if (!printerOptions)
    return;
  debugInfo = printerOptions->debugInfo;
  genericForm = printerOptions->generic;
  noRegions = printerOptions->skipRegions;
  verified = printerOptions->assumeVerified;
  localScope = printerOptions->localScope;
  printValueUsers = printerOptions->valueUsers;
}

//===----------------------------------------------------------------------===//
// Lexical forms
//===----------------------------------------------------------------------===//

static void printQuoted(StringRef str, raw_ostream &os) {
  os << '"';
  llvm::printEscapedString(str, os);
  os << '"';
}

static bool isBareIdentifier(StringRef name) {
  if (name.empty() || (!llvm::isAlpha(name[0]) && name[0] != '_'))
    return false;
  return llvm::all_of(name.drop_front(), [](char c) {
    return llvm::isAlnum(c) || c == '_' || c == '$' || c == '.';
  });
}

static void printKeywordOrQuoted(StringRef keyword, raw_ostream &os) {
  if (isBareIdentifier(keyword))
    os << keyword;
  else
    printQuoted(keyword, os);
}

static void printSymbolRef(StringRef symbol, raw_ostream &os) {
  if (symbol.empty()) {
    os << "@<<INVALID EMPTY SYMBOL>>";
    return;
  }
  os << '@';
  printKeywordOrQuoted(symbol, os);
}

// Whether `text` is `identifier (< ... >)?`, which can follow `!cir.`.
static bool isSimpleNodeText(StringRef text) {
  if (text.empty() || !llvm::isAlpha(text.front()))
    return false;
  text = text.drop_while(
      [](char c) { return llvm::isAlnum(c) || c == '.' || c == '_'; });
  return text.empty() || (text.front() == '<' && text.back() == '>');
}

// Prints a value that parses back to the same bits. Returns whether it is in
// hexadecimal, in which case its type cannot be omitted.
static bool printFloatValue(const APFloat &value, raw_ostream &os) {
  if (value.isFinite()) {
    SmallString<128> str;
    if (value.toStringRoundTrip(str, /*FormatPrecision=*/6,
                                /*FormatMaxPadding=*/0,
                                /*TruncateZero=*/false)) {
      os << str;
      return false;
    }
    str.clear();
    value.toString(str);
    // The lexer needs a `.` to recognize a float.
    if (str.str().contains('.')) {
      os << str;
      return false;
    }
  }
  SmallString<40> str;
  value.bitcastToAPInt().toString(str, /*Radix=*/16, /*Signed=*/false,
                                  /*formatAsCLiteral=*/true);
  os << str;
  return true;
}

// Makes `name` a valid identifier, using `buffer` if it has to change.
static StringRef sanitizeIdentifier(StringRef name, SmallString<32> &buffer,
                                    StringRef allowedPunct) {
  assert(!name.empty() && "expected a name");
  auto isValid = [&](char c) {
    return llvm::isAlnum(c) || allowedPunct.contains(c);
  };
  // A leading digit could conflict with the numbers of unnamed values.
  if (llvm::isDigit(name[0]) || (!isValid(name[0]) && name[0] != ' '))
    buffer.push_back('_');
  else if (llvm::all_of(name, isValid))
    return name;
  for (char c : name) {
    if (isValid(c))
      buffer.push_back(c);
    else if (c == ' ')
      buffer.push_back('_');
    else
      buffer.append(llvm::utohexstr(static_cast<unsigned char>(c)));
  }
  return buffer;
}

//===----------------------------------------------------------------------===//
// ValueNames
//===----------------------------------------------------------------------===//

namespace {
// The names of values and blocks.
class ValueNames {
public:
  void number(Operation *op, const OpPrintingFlags &flags);

  void printValue(Value value, bool printResultNo, raw_ostream &os) const;
  // An operation without results is identified by a number in user comments.
  void printOperationID(Operation *op, raw_ostream &os) const;
  // The first result of each group with its own name, empty if there is one
  // group.
  ArrayRef<unsigned> getResultGroups(Operation *op) const {
    auto it = resultGroups.find(op);
    return it == resultGroups.end() ? ArrayRef<unsigned>() : it->second;
  }
  // -1 if the block is not numbered.
  int getBlockNumber(Block *block) const {
    auto it = blockNumbers.find(block);
    return it == blockNumbers.end() ? -1 : it->second;
  }
  void shadowRegionArgs(Region &region, ValueRange namesToUse);

private:
  using NameScope = llvm::ScopedHashTable<StringRef, char>::ScopeTy;
  struct Counters {
    unsigned value = 0, argument = 0, conflict = 0;
  };
  void numberRegions(ArrayRef<Region *> regions);
  void numberOp(Operation &op);
  void setName(Value value, StringRef name);
  StringRef getUniqueName(StringRef name);

  struct Name {
    unsigned number;
    StringRef name; // Takes the place of the number unless empty.
  };
  DenseMap<Value, Name> names;
  DenseMap<Operation *, unsigned> operationIDs;
  DenseMap<Operation *, SmallVector<unsigned, 2>> resultGroups;
  DenseMap<Block *, int> blockNumbers;
  // The names visible in the region being numbered.
  llvm::ScopedHashTable<StringRef, char> usedNames;
  llvm::BumpPtrAllocator allocator;
  Counters next;
  bool genericForm = false, numberUsers = false;
};
} // namespace

void ValueNames::number(Operation *op, const OpPrintingFlags &flags) {
  genericForm = flags.genericForm;
  numberUsers = flags.printValueUsers;
  NameScope scope(usedNames);
  numberOp(*op);
  // The results of the outermost operation do not take numbers from its
  // regions, which cannot refer to them.
  if (!genericForm)
    next = {};
  SmallVector<Region *> regions(llvm::make_pointer_range(op->getRegions()));
  numberRegions(regions);
}

// Sibling regions reuse numbers and names, except in the generic form, where
// numbers are unique. There the last region takes the lowest ones.
void ValueNames::numberRegions(ArrayRef<Region *> regions) {
  for (Region *region : llvm::reverse(regions)) {
    Counters saved = next;
    NameScope scope(usedNames);
    SmallVector<Region *> nested;
    int blockNumber = 0;
    for (Block &block : *region) {
      blockNumbers[&block] = blockNumber++;
      for (BlockArgument arg : block.getArguments()) {
        SmallString<16> name;
        if (block.isEntryBlock())
          ("arg" + Twine(next.argument++)).toVector(name);
        setName(arg, name);
      }
      for (Operation &op : block) {
        numberOp(op);
        llvm::append_range(nested, llvm::make_pointer_range(op.getRegions()));
      }
    }
    numberRegions(nested);
    if (!genericForm)
      next = saved;
  }
}

void ValueNames::numberOp(Operation &op) {
  SmallVector<unsigned, 2> groups(1, 0);
  if (!genericForm && op.getInfo().getAsmResultNames)
    op.getInfo().getAsmResultNames(&op, [&](Value result, StringRef name) {
      setName(result, name);
      if (unsigned i = llvm::cast<OpResult>(result).getResultNumber())
        groups.push_back(i);
    });
  if (!op.getNumResults()) {
    if (numberUsers)
      operationIDs[&op] = next.value++;
    return;
  }
  if (!names.contains(op.getResult(0)))
    setName(op.getResult(0), "");
  if (groups.size() != 1) {
    llvm::sort(groups);
    resultGroups.try_emplace(&op, std::move(groups));
  }
}

void ValueNames::setName(Value value, StringRef name) {
  if (name.empty())
    names[value] = {next.value++, {}};
  else
    names[value] = {0, getUniqueName(name)};
}

StringRef ValueNames::getUniqueName(StringRef name) {
  SmallString<32> buffer;
  name = sanitizeIdentifier(name, buffer, "$._-");
  SmallString<64> probe(name);
  if (usedNames.count(name)) {
    probe.push_back('_');
    size_t prefix = probe.size();
    do {
      probe.resize(prefix);
      Twine(next.conflict++).toVector(probe);
    } while (usedNames.count(probe));
  }
  name = probe.str().copy(allocator);
  usedNames.insert(name, 0);
  return name;
}

void ValueNames::printValue(Value value, bool printResultNo,
                            raw_ostream &os) const {
  if (!value) {
    os << "<<NULL VALUE>>";
    return;
  }
  // The first result of a group has the name.
  std::optional<unsigned> resultNo;
  Operation *op = value.getDefiningOp();
  if (op && op->getNumResults() != 1) {
    unsigned number = llvm::cast<OpResult>(value).getResultNumber();
    unsigned begin = 0, end = op->getNumResults();
    for (unsigned start : getResultGroups(op)) {
      if (start > number) {
        end = start;
        break;
      }
      begin = start;
    }
    if (printResultNo && end - begin != 1)
      resultNo = number - begin;
    value = op->getResult(begin);
  }
  auto it = names.find(value);
  if (it == names.end()) {
    os << "<<UNKNOWN SSA VALUE>>";
    return;
  }
  os << '%';
  if (it->second.name.empty())
    os << it->second.number;
  else
    os << it->second.name;
  if (resultNo)
    os << '#' << *resultNo;
}

void ValueNames::printOperationID(Operation *op, raw_ostream &os) const {
  auto it = operationIDs.find(op);
  if (it == operationIDs.end())
    os << "<<UNKNOWN OPERATION>>";
  else
    os << '%' << it->second;
}

void ValueNames::shadowRegionArgs(Region &region, ValueRange namesToUse) {
  assert(region.getNumArguments() == namesToUse.size() &&
         "incorrect number of names passed in");
  assert(region.getParentOp()->hasTrait(OpTrait::IsIsolatedFromAbove) &&
         "names from above would be ambiguous");
  for (auto [arg, value] : llvm::zip_equal(region.getArguments(), namesToUse)) {
    if (!value)
      continue;
    SmallString<16> name;
    llvm::raw_svector_ostream os(name);
    printValue(value, /*printResultNo=*/true, os);
    names[arg].name = name.str().drop_front().copy(allocator);
  }
}

//===----------------------------------------------------------------------===//
// AliasCollector
//===----------------------------------------------------------------------===//

namespace {
struct Alias {
  StringRef name;
  unsigned suffix; // 0 if none.
  bool isType;
  // The definition may follow the uses.
  bool canBeDeferred;
  // A type prints in full until its alias is defined, as it may be recursive.
  bool isDefined = false;

  void print(raw_ostream &os) const {
    os << (isType ? '!' : '#') << name;
    if (!suffix)
      return;
    if (llvm::isDigit(name.back()))
      os << '_';
    os << suffix;
  }
};
using AliasMap = llvm::MapVector<const void *, Alias>;

// Gives aliases to the attributes and types that printing an operation refers
// to. Nested ones are found by printing with a PrinterImpl that collects.
class AliasCollector {
public:
  explicit AliasCollector(PrinterImpl &printer) : printer(printer) {}

  template <typename T> void collect(T node) {
    if (!node)
      return;
    auto [depth, index] = visit(node, parent && parent->canBeDeferred);
    if (!parent)
      return;
    parent->children.push_back(index);
    parent->depth = std::max(parent->depth, depth);
  }
  // The location of an operation can be resolved after the operation.
  void collectDeferrable(Location loc) {
    visit(static_cast<Attribute>(loc.resolve()), /*canBeDeferred=*/true);
  }
  void assignAliases(AliasMap &aliases, llvm::BumpPtrAllocator &allocator);

private:
  struct Entry {
    std::string name; // Empty if there is no alias.
    // One more than that of the deepest nested alias.
    unsigned depth = 0;
    bool isType = false;
    bool canBeDeferred = false;
    SmallVector<unsigned, 0> children;
  };
  // The attribute or type being printed.
  struct Parent {
    bool canBeDeferred;
    unsigned depth = 0;
    SmallVector<unsigned, 0> children = {};
  };
  // Returns the depth and the index in `entries`.
  template <typename T>
  std::pair<unsigned, unsigned> visit(T node, bool canBeDeferred);
  void visitNested(Attribute attr);
  void visitNested(Type type);
  void markNonDeferrable(unsigned index);

  PrinterImpl &printer;
  Parent *parent = nullptr;
  llvm::MapVector<const void *, Entry> entries;
};
} // namespace

// Builtin attributes and types have their own syntax and no mnemonic.
template <typename T> static bool isBuiltin(T node) {
  return node.getKind() < unsigned(BuiltinKind::NumKinds);
}

static AliasKind getNodeAlias(Type type, raw_ostream &os) {
  return isBuiltin(type) ? AliasKind::None : getAlias(type, os);
}
static AliasKind getNodeAlias(Attribute attr, raw_ostream &os) {
  if (!isBuiltin(attr))
    return getAlias(attr, os);
  if (llvm::isa<LocationAttr>(attr))
    os << "loc";
  else if (auto distinct = llvm::dyn_cast<DistinctAttr>(attr);
           distinct && !llvm::isa<UnitAttr>(distinct.getReferencedAttr()))
    os << "distinct";
  else
    return AliasKind::None;
  return AliasKind::Overridable;
}

template <typename T>
std::pair<unsigned, unsigned> AliasCollector::visit(T node,
                                                    bool canBeDeferred) {
  auto [it, inserted] = entries.try_emplace(node.getAsOpaquePointer());
  unsigned index = it - entries.begin();
  if (!inserted) {
    if (!canBeDeferred)
      markNonDeferrable(index);
    return {it->second.depth, index};
  }

  SmallString<32> name, buffer;
  llvm::raw_svector_ostream os(name);
  if (getNodeAlias(node, os) != AliasKind::None) {
    it->second.name = sanitizeIdentifier(name, buffer, "$_-").str();
    it->second.depth = 1;
  }
  it->second.isType = std::is_same_v<T, Type>;
  it->second.canBeDeferred = canBeDeferred;

  Parent self{canBeDeferred};
  {
    llvm::SaveAndRestore saved(parent, &self);
    visitNested(node);
  }
  Entry &entry = entries.begin()[index].second;
  entry.children = std::move(self.children);
  if (self.depth)
    entry.depth = self.depth + 1;
  return {entry.depth, index};
}

void AliasCollector::markNonDeferrable(unsigned index) {
  Entry &entry = entries.begin()[index].second;
  if (!entry.canBeDeferred)
    return;
  entry.canBeDeferred = false;
  for (unsigned child : entry.children)
    markNonDeferrable(child);
}

void AliasCollector::assignAliases(AliasMap &aliases,
                                   llvm::BumpPtrAllocator &allocator) {
  SmallVector<std::pair<const void *, Entry>, 0> named =
      llvm::to_vector<0>(llvm::make_filter_range(
          entries, [](const auto &e) { return !e.second.name.empty(); }));
  llvm::stable_sort(named, [](const auto &lhs, const auto &rhs) {
    const Entry &a = lhs.second, &b = rhs.second;
    return std::make_tuple(a.depth, !a.isType, StringRef(a.name)) <
           std::make_tuple(b.depth, !b.isType, StringRef(b.name));
  });

  llvm::StringSet<> used;
  llvm::StringMap<unsigned> nextSuffix;
  for (const auto &[node, entry] : named) {
    unsigned suffix = 0;
    if (!used.insert(entry.name).second) {
      std::string prefix = entry.name;
      if (llvm::isDigit(prefix.back()))
        prefix += '_';
      unsigned &last = nextSuffix[prefix];
      do
        suffix = ++last;
      while (!used.insert(prefix + llvm::utostr(suffix)).second);
    }
    aliases.insert({node, Alias{StringRef(entry.name).copy(allocator), suffix,
                                entry.isType, entry.canBeDeferred}});
  }
}

//===----------------------------------------------------------------------===//
// PrinterImpl
//===----------------------------------------------------------------------===//

// The state of a print. If `collector` is set, nothing is printed and the
// attributes and types that would be are collected instead.
class detail::PrinterImpl {
public:
  explicit PrinterImpl(const OpPrintingFlags &flags) : flags(flags) {}

  enum class TypeElision {
    Never,
    May, // If it is what the parser assumes.
    Must,
  };
  void printAttribute(Attribute attr, TypeElision elision = TypeElision::Never);
  void printType(Type type);
  void printLocation(LocationAttr loc, bool allowAlias);
  void printTrailingLocation(Location loc, bool allowAlias) {
    if (!flags.debugInfo)
      return;
    *os << ' ';
    printLocation(loc.resolve(), allowAlias);
  }
  void printNamedAttribute(NamedAttribute attr);
  bool printAlias(const void *node);
  // What follows the mnemonic. For the types and attributes of CIR.
  template <typename T> void printBody(T node) {
    AsmPrinter p(*this);
    if (auto print = node.getInfo().print)
      print(node.getImpl(), p);
  }

  void printTopLevelOp(Operation *op);
  void printFullOp(Operation *op);
  void printCustomOrGenericOp(Operation *op);
  void printGenericOp(Operation *op, bool printOpName);
  void printRegion(Region &region, bool printEntryBlockArgs,
                   bool printBlockTerminators, bool printEmptyBlock);
  void printBlock(Block *block, bool printHeader, bool printTerminator);
  void printBlockName(Block *block) {
    printBlockNumber(names.getBlockNumber(block));
  }
  void printValue(Value value) {
    names.printValue(value, /*printResultNo=*/true, *os);
  }
  void printNewline() {
    *os << '\n';
    os->indent(indent);
  }

  static constexpr unsigned indentWidth = 2;
  raw_ostream *os = nullptr;
  OpPrintingFlags flags;
  unsigned indent = 0;
  ValueNames names;
  AliasCollector *collector = nullptr;
  // The attributes and types that contain what is being printed.
  SmallVector<const void *, 4> cyclicStack;

private:
  void printAttributeImpl(Attribute attr, TypeElision elision);
  void printTypeImpl(Type type);
  void printLocationImpl(LocationAttr loc, bool pretty, bool isTopLevel);
  template <typename T> void printNode(T node, char prefix);
  void printAliases(bool deferred);
  void printBlockNumber(int number) {
    if (number < 0)
      *os << "INVALIDBLOCK";
    else
      *os << "^bb" << number;
  }
  void printPredecessors(Block *block);
  void printUsersComment(Operation *op);
  void printUsersComment(BlockArgument arg);
  void printUsers(Value value);

  bool hasCustomForm(Operation *op) const {
    return !flags.genericForm && (op->getInfo().print || op->getInfo().format);
  }
  void printCustomForm(Operation *op);
  void collectOp(Operation *op);
  void collectRegion(Region &region, bool entryBlockArgs, bool terminators);

  AliasMap aliases;
  llvm::BumpPtrAllocator aliasAllocator;
  DenseMap<DistinctAttr, unsigned> distinctIDs;
  // Whether the `builtin.` prefix of an op name is dropped.
  bool dropBuiltinPrefix = true;
};

void AliasCollector::visitNested(Attribute attr) {
  if (isDLTIAttribute(attr)) {
    AsmPrinter p(printer);
    printDLTIAttribute(attr, p);
    return;
  }
  if (isBuiltin(attr)) {
    if (auto distinct = llvm::dyn_cast<DistinctAttr>(attr))
      return collect(distinct.getReferencedAttr());
    // An unknown child is not printed.
    if (auto name = llvm::dyn_cast<NameLoc>(attr);
        name && llvm::isa<UnknownLoc>(name.getChildLoc()))
      return;
    if (auto walk = attr.getInfo().walk)
      walk(
          attr.getImpl(), [&](Attribute a) { collect(a); },
          [&](Type t) { collect(t); });
    return;
  }
  printer.printBody(attr);
  if (auto typed = llvm::dyn_cast<TypedAttr>(attr))
    collect(typed.getType());
}
void AliasCollector::visitNested(Type type) {
  if (!isBuiltin(type))
    printer.printBody(type);
}

//===----------------------------------------------------------------------===//
// Attributes, types and locations
//===----------------------------------------------------------------------===//

bool PrinterImpl::printAlias(const void *node) {
  auto it = aliases.find(node);
  if (it == aliases.end() || (it->second.isType && !it->second.isDefined))
    return false;
  it->second.print(*os);
  return true;
}

template <typename T> void PrinterImpl::printNode(T node, char prefix) {
  SmallString<64> text;
  {
    llvm::raw_svector_ostream textOS(text);
    llvm::SaveAndRestore<raw_ostream *> saved(os, &textOS);
    textOS << node.getInfo().mnemonic;
    printBody(node);
  }
  *os << prefix << "cir";
  if (isSimpleNodeText(text))
    *os << '.' << text;
  else
    *os << '<' << text << '>';
}

template <typename T>
static void printDenseArrayElements(ArrayRef<T> elements, raw_ostream &os) {
  llvm::interleaveComma(elements, os, [&](T v) {
    if constexpr (std::is_same_v<T, bool>)
      os << (v ? "true" : "false");
    else
      os << int64_t(v);
  });
}
// Calls `fn(elements, bitWidth)` if `attr` is a dense array.
template <typename Fn> static bool visitDenseArray(Attribute attr, Fn fn) {
  if (auto a = llvm::dyn_cast<DenseBoolArrayAttr>(attr))
    fn(a.asArrayRef(), 1);
  else if (auto a = llvm::dyn_cast<DenseI8ArrayAttr>(attr))
    fn(a.asArrayRef(), 8);
  else if (auto a = llvm::dyn_cast<DenseI32ArrayAttr>(attr))
    fn(a.asArrayRef(), 32);
  else if (auto a = llvm::dyn_cast<DenseI64ArrayAttr>(attr))
    fn(a.asArrayRef(), 64);
  else
    return false;
  return true;
}

void PrinterImpl::printAttribute(Attribute attr, TypeElision elision) {
  if (collector)
    return collector->collect(attr);
  if (!attr)
    *os << "<<NULL ATTRIBUTE>>";
  else if (!printAlias(attr.getAsOpaquePointer()))
    printAttributeImpl(attr, elision);
}

void PrinterImpl::printAttributeImpl(Attribute attr, TypeElision elision) {
  if (isDLTIAttribute(attr)) {
    AsmPrinter p(*this);
    printDLTIAttribute(attr, p);
    return;
  }
  if (!isBuiltin(attr)) {
    printNode(attr, '#');
    if (auto typed = llvm::dyn_cast<TypedAttr>(attr);
        typed && typed.getType() && elision != TypeElision::Must) {
      *os << " : ";
      printType(typed.getType());
    }
    return;
  }

  switch (BuiltinKind(attr.getKind())) {
  case BuiltinKind::Unit:
    *os << "unit";
    return;
  case BuiltinKind::Distinct: {
    auto distinct = llvm::cast<DistinctAttr>(attr);
    auto it = distinctIDs.try_emplace(distinct, distinctIDs.size()).first;
    *os << "distinct[" << it->second << "]<";
    if (!llvm::isa<UnitAttr>(distinct.getReferencedAttr()))
      printAttribute(distinct.getReferencedAttr());
    *os << '>';
    return;
  }
  case BuiltinKind::Dictionary:
    *os << '{';
    llvm::interleaveComma(llvm::cast<DictionaryAttr>(attr), *os,
                          [&](NamedAttribute a) { printNamedAttribute(a); });
    *os << '}';
    return;
  case BuiltinKind::Integer: {
    auto i = llvm::cast<IntegerAttr>(attr);
    auto type = llvm::cast<IntegerType>(i.getType());
    if (type.getWidth() == 1 && type.isSignless()) {
      *os << (i.getValue().isZero() ? "false" : "true");
      return;
    }
    i.getValue().print(*os, /*isSigned=*/!type.isUnsigned());
    if (elision == TypeElision::Must ||
        (elision == TypeElision::May && type.getWidth() == 64 &&
         type.isSignless()))
      return;
    *os << " : ";
    printType(type);
    return;
  }
  case BuiltinKind::F64: {
    bool isHex =
        printFloatValue(APFloat(llvm::cast<F64Attr>(attr).getValue()), *os);
    if (elision == TypeElision::Never || (elision == TypeElision::May && isHex))
      *os << " : f64";
    return;
  }
  case BuiltinKind::String: {
    auto str = llvm::cast<StringAttr>(attr);
    printQuoted(str, *os);
    if (str.getType() && elision != TypeElision::Must) {
      *os << " : ";
      printType(str.getType());
    }
    return;
  }
  case BuiltinKind::Array:
    *os << '[';
    llvm::interleaveComma(llvm::cast<ArrayAttr>(attr), *os, [&](Attribute a) {
      printAttribute(a, TypeElision::May);
    });
    *os << ']';
    return;
  case BuiltinKind::TypeAttr:
    printType(llvm::cast<TypeAttr>(attr).getValue());
    return;
  case BuiltinKind::SymbolRef:
    printSymbolRef(llvm::cast<SymbolRefAttr>(attr).getValue(), *os);
    return;
  case BuiltinKind::DenseBool:
  case BuiltinKind::DenseI8:
  case BuiltinKind::DenseI32:
  case BuiltinKind::DenseI64:
    visitDenseArray(attr, [&](auto elements, unsigned width) {
      *os << "array<i" << width;
      if (!elements.empty()) {
        *os << ": ";
        printDenseArrayElements(elements, *os);
      }
      *os << '>';
    });
    return;
  case BuiltinKind::UnknownLoc:
  case BuiltinKind::FileLineColLoc:
  case BuiltinKind::NameLoc:
  case BuiltinKind::CallSiteLoc:
  case BuiltinKind::FusedLoc:
  case BuiltinKind::SourceLoc:
    printLocation(llvm::cast<LocationAttr>(attr), /*allowAlias=*/false);
    return;
  default:
    llvm_unreachable("not an attribute with a syntax of its own");
  }
}

void PrinterImpl::printNamedAttribute(NamedAttribute attr) {
  printKeywordOrQuoted(attr.getName(), *os);
  // The name of a unit attribute stands for it.
  if (attr.getValue() && llvm::isa<UnitAttr>(attr.getValue()))
    return;
  *os << " = ";
  printAttribute(attr.getValue());
}

void PrinterImpl::printType(Type type) {
  if (collector)
    return collector->collect(type);
  if (!type)
    *os << "<<NULL TYPE>>";
  else if (!printAlias(type.getAsOpaquePointer()))
    printTypeImpl(type);
}

void PrinterImpl::printTypeImpl(Type type) {
  if (!isBuiltin(type))
    return printNode(type, '!');
  if (llvm::isa<TokenType>(type)) {
    *os << "token";
    return;
  }
  auto i = llvm::cast<IntegerType>(type);
  if (i.isIndex()) {
    *os << "index";
    return;
  }
  if (!i.isSignless())
    *os << (i.isSigned() ? 's' : 'u');
  *os << 'i' << i.getWidth();
}

void PrinterImpl::printLocation(LocationAttr loc, bool allowAlias) {
  if (flags.debugInfoPretty)
    return printLocationImpl(loc, /*pretty=*/true, /*isTopLevel=*/true);
  *os << "loc(";
  if (!allowAlias || !printAlias(loc.getAsOpaquePointer()))
    printLocationImpl(loc, /*pretty=*/false, /*isTopLevel=*/true);
  *os << ')';
}

void PrinterImpl::printLocationImpl(LocationAttr attr, bool pretty,
                                    bool isTopLevel) {
  if (!isTopLevel && printAlias(attr.getAsOpaquePointer()))
    return;
  if (llvm::isa<UnknownLoc>(attr)) {
    *os << (pretty ? "[unknown]" : "unknown");
  } else if (auto loc = llvm::dyn_cast<FileLineColLoc>(attr)) {
    if (pretty)
      *os << loc.getFilename().getValue();
    else
      printQuoted(loc.getFilename(), *os);
    *os << ':' << loc.getLine() << ':' << loc.getColumn();
  } else if (auto loc = llvm::dyn_cast<NameLoc>(attr)) {
    printQuoted(loc.getName(), *os);
    if (llvm::isa<UnknownLoc>(loc.getChildLoc()))
      return;
    *os << '(';
    printLocationImpl(loc.getChildLoc(), pretty, /*isTopLevel=*/false);
    *os << ')';
  } else if (auto loc = llvm::dyn_cast<CallSiteLoc>(attr)) {
    if (!pretty)
      *os << "callsite(";
    printLocationImpl(loc.getCallee(), pretty, /*isTopLevel=*/false);
    if (pretty && !(llvm::isa<NameLoc>(loc.getCallee()) &&
                    llvm::isa<FileLineColLoc>(loc.getCaller())))
      *os << '\n';
    *os << " at ";
    printLocationImpl(loc.getCaller(), pretty, /*isTopLevel=*/false);
    if (!pretty)
      *os << ')';
  } else {
    auto fused = llvm::cast<FusedLoc>(attr);
    if (!pretty)
      *os << "fused";
    if (fused.getMetadata()) {
      *os << '<';
      printAttribute(fused.getMetadata());
      *os << '>';
    }
    *os << '[';
    llvm::interleaveComma(fused.getLocations(), *os, [&](Location l) {
      printLocationImpl(l, pretty, /*isTopLevel=*/false);
    });
    *os << ']';
  }
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

// The attribute form of the fields that are present, sorted by name.
static SmallVector<NamedAttribute> getFieldAttrs(Operation *op) {
  SmallVector<NamedAttribute> attrs;
  const OpInfo &info = op->getInfo();
  for (unsigned i = 0, e = info.fields.size(); i != e; ++i)
    if (Attribute a = getFieldAsAttr(info, i, op->getSlots(), op->getContext()))
      attrs.emplace_back(info.fields[i].name, a);
  llvm::sort(attrs);
  return attrs;
}

void PrinterImpl::printTopLevelOp(Operation *op) {
  aliases.clear();
  {
    llvm::raw_null_ostream nullOS;
    AliasCollector newCollector(*this);
    llvm::SaveAndRestore<raw_ostream *> savedOS(os, &nullOS);
    llvm::SaveAndRestore savedCollector(collector, &newCollector);
    collectOp(op);
    newCollector.assignAliases(aliases, aliasAllocator);
  }
  printAliases(/*deferred=*/false);
  printFullOp(op);
  *os << '\n';
  printAliases(/*deferred=*/true);
}

void PrinterImpl::printAliases(bool deferred) {
  for (auto &[node, alias] : aliases) {
    if (alias.canBeDeferred != deferred)
      continue;
    alias.print(*os);
    *os << " = ";
    if (alias.isType)
      printTypeImpl(Type::getFromOpaquePointer(node));
    else
      printAttributeImpl(Attribute::getFromOpaquePointer(node),
                         TypeElision::Never);
    alias.isDefined = true;
    *os << '\n';
  }
}

void PrinterImpl::printFullOp(Operation *op) {
  os->indent(indent);
  if (unsigned numResults = op->getNumResults()) {
    static constexpr unsigned oneGroup[] = {0};
    ArrayRef<unsigned> groups = names.getResultGroups(op);
    if (groups.empty())
      groups = oneGroup;
    for (auto [i, start] : llvm::enumerate(groups)) {
      if (i)
        *os << ", ";
      names.printValue(op->getResult(start), /*printResultNo=*/false, *os);
      unsigned end = i + 1 == groups.size() ? numResults : groups[i + 1];
      if (end - start > 1)
        *os << ':' << end - start;
    }
    *os << " = ";
  }
  printCustomOrGenericOp(op);
  printTrailingLocation(op->getLoc(), /*allowAlias=*/true);
  if (flags.printValueUsers)
    printUsersComment(op);
}

void PrinterImpl::printCustomForm(Operation *op) {
  const OpInfo &info = op->getInfo();
  OpAsmPrinter p(*this);
  StringRef name = info.name;
  if (dropBuiltinPrefix)
    name.consume_front("builtin.");
  *os << name;
  if (info.print)
    info.print(op, p);
  else
    printFormat(*info.format, op, p);
}

void PrinterImpl::printCustomOrGenericOp(Operation *op) {
  if (collector)
    return collectOp(op);
  if (hasCustomForm(op))
    printCustomForm(op);
  else
    printGenericOp(op, /*printOpName=*/true);
}

void PrinterImpl::printGenericOp(Operation *op, bool printOpName) {
  ArrayRef<NamedAttribute> attrs = op->getAttrs().getValue();
  SmallVector<NamedAttribute> fields = getFieldAttrs(op);
  if (collector) {
    for (Region &region : op->getRegions())
      collectRegion(region, /*entryBlockArgs=*/true, /*terminators=*/true);
    for (Value operand : op->getOperands())
      if (operand)
        collector->collect(operand.getType());
    for (Type type : op->getResultTypes())
      collector->collect(type);
    for (NamedAttribute attr : attrs)
      collector->collect(attr.getValue());
    for (NamedAttribute attr : fields)
      collector->collect(attr.getValue());
    return;
  }

  OpAsmPrinter p(*this);
  if (printOpName)
    printQuoted(op->getName(), *os);
  p << '(' << op->getOperands() << ')';
  if (op->getNumSuccessors()) {
    *os << '[';
    llvm::interleaveComma(op->getSuccessors(), *os,
                          [&](Block *b) { printBlockName(b); });
    *os << ']';
  }
  if (!fields.empty()) {
    *os << " <{";
    llvm::interleaveComma(fields, *os,
                          [&](NamedAttribute a) { printNamedAttribute(a); });
    *os << "}>";
  }
  if (op->getNumRegions()) {
    *os << " (";
    llvm::interleaveComma(op->getRegions(), *os, [&](Region &region) {
      printRegion(region, /*printEntryBlockArgs=*/true,
                  /*printBlockTerminators=*/true, /*printEmptyBlock=*/true);
    });
    *os << ')';
  }
  p.printOptionalAttrDict(attrs);
  *os << " : (";
  llvm::interleaveComma(op->getOperands(), *os, [&](Value operand) {
    printType(operand ? operand.getType() : Type());
  });
  *os << ')';
  p.printArrowTypeList(op->getResultTypes());
}

void PrinterImpl::printRegion(Region &region, bool printEntryBlockArgs,
                              bool printBlockTerminators,
                              bool printEmptyBlock) {
  if (collector)
    return collectRegion(region, printEntryBlockArgs, printBlockTerminators);
  if (flags.noRegions) {
    *os << "{...}";
    return;
  }
  *os << "{\n";
  if (!region.empty()) {
    Operation *op = region.getParentOp();
    llvm::SaveAndRestore saved(dropBuiltinPrefix,
                               op && op->getName().starts_with("builtin."));
    Block &entry = region.front();
    bool printHeader = (printEmptyBlock && entry.empty()) ||
                       (printEntryBlockArgs && !entry.args_empty());
    for (Block &block : region)
      if (&block == &entry)
        printBlock(&block, printHeader, printBlockTerminators);
      else
        printBlock(&block, /*printHeader=*/true, /*printTerminator=*/true);
  }
  os->indent(indent) << '}';
}

// The operations of `block`, without the terminator if it is not printed.
static iterator_range<Block::iterator> getPrintedOps(Block *block,
                                                     bool printTerminator) {
  return printTerminator ? llvm::make_range(block->begin(), block->end())
                         : block->without_terminator();
}

void PrinterImpl::printBlock(Block *block, bool printHeader,
                             bool printTerminator) {
  if (printHeader) {
    os->indent(indent);
    printBlockName(block);
    if (!block->args_empty()) {
      *os << '(';
      llvm::interleaveComma(block->getArguments(), *os, [&](BlockArgument arg) {
        printValue(arg);
        *os << ": ";
        printType(arg.getType());
        printTrailingLocation(arg.getLoc(), /*allowAlias=*/false);
      });
      *os << ')';
    }
    *os << ':';
    printPredecessors(block);
    *os << '\n';
  }

  indent += indentWidth;
  if (flags.printValueUsers)
    for (BlockArgument arg : block->getArguments())
      printUsersComment(arg);
  for (Operation &op : getPrintedOps(block, printTerminator)) {
    printFullOp(&op);
    *os << '\n';
  }
  indent -= indentWidth;
}

void PrinterImpl::printPredecessors(Block *block) {
  if (!block->getParent()) {
    *os << "  // block is not in a region!";
  } else if (block->hasNoPredecessors()) {
    if (!block->isEntryBlock())
      *os << "  // no predecessors";
  } else if (Block *pred = block->getSinglePredecessor()) {
    *os << "  // pred: ";
    printBlockName(pred);
  } else {
    SmallVector<int, 4> preds;
    for (Block *pred : block->getPredecessors())
      preds.push_back(names.getBlockNumber(pred));
    llvm::sort(preds);
    *os << "  // " << preds.size() << " preds: ";
    llvm::interleaveComma(preds, *os, [&](int n) { printBlockNumber(n); });
  }
}

//===----------------------------------------------------------------------===//
// Collection of the attributes and types an operation prints
//===----------------------------------------------------------------------===//

void PrinterImpl::collectOp(Operation *op) {
  if (flags.debugInfo)
    collector->collectDeferrable(op->getLoc());
  if (hasCustomForm(op))
    printCustomForm(op);
  else
    printGenericOp(op, /*printOpName=*/true);
}

void PrinterImpl::collectRegion(Region &region, bool entryBlockArgs,
                                bool terminators) {
  if (flags.noRegions)
    return;
  for (Block &block : region) {
    bool isEntry = &block == &region.front();
    if (!isEntry || entryBlockArgs)
      for (BlockArgument arg : block.getArguments())
        OpAsmPrinter(*this).printRegionArgument(arg);
    for (Operation &op : getPrintedOps(&block, !isEntry || terminators))
      collectOp(&op);
  }
}

//===----------------------------------------------------------------------===//
// Users of values
//===----------------------------------------------------------------------===//

void PrinterImpl::printUsersComment(Operation *op) {
  if (!op->getNumResults()) {
    if (op->getNumOperands()) {
      *os << " // id: ";
      names.printOperationID(op, *os);
    }
    return;
  }
  if (op->use_empty()) {
    *os << " // unused";
    return;
  }
  unsigned numResultsOfUsers = 0;
  SmallPtrSet<Operation *, 1> users;
  for (OpResult result : op->getResults())
    for (Operation *user : result.getUsers())
      if (users.insert(user).second)
        numResultsOfUsers += user->getNumResults();
  bool hasOneResult = op->getNumResults() == 1;
  bool hasOneUser = numResultsOfUsers <= 1 && users.size() == 1 && hasOneResult;
  *os << (hasOneUser ? " // user: " : " // users: ");
  llvm::interleaveComma(op->getResults(), *os, [&](OpResult result) {
    if (!hasOneResult)
      *os << '(';
    printUsers(result);
    if (!hasOneResult)
      *os << ')';
  });
}

void PrinterImpl::printUsersComment(BlockArgument arg) {
  os->indent(indent) << "// ";
  printValue(arg);
  *os << (arg.use_empty() ? " is " : " is used by ");
  printUsers(arg);
  *os << '\n';
}

void PrinterImpl::printUsers(Value value) {
  if (value.use_empty())
    *os << "unused";
  SmallPtrSet<Operation *, 1> users;
  for (Operation *user : value.getUsers()) {
    if (!users.insert(user).second)
      continue;
    if (users.size() != 1)
      *os << ", ";
    if (user->getNumResults())
      llvm::interleaveComma(user->getResults(), *os,
                            [&](Value v) { printValue(v); });
    else
      names.printOperationID(user, *os);
  }
}

//===----------------------------------------------------------------------===//
// AsmState
//===----------------------------------------------------------------------===//

// A custom form may rely on what the verifier checks, so invalid IR prints in
// the generic form.
static OpPrintingFlags adjustFlags(Operation *op, OpPrintingFlags flags) {
  if (flags.genericForm || flags.verified)
    return flags;
  ScopedDiagnosticHandler ignore(op->getContext(), [](Diagnostic &) {});
  flags.genericForm = failed(verify(op));
  return flags;
}

AsmState::AsmState(Operation *op, const OpPrintingFlags &flags)
    : impl(std::make_unique<PrinterImpl>(adjustFlags(op, flags))) {
  impl->names.number(op, impl->flags);
}
AsmState::~AsmState() = default;

//===----------------------------------------------------------------------===//
// AsmPrinter
//===----------------------------------------------------------------------===//

raw_ostream &AsmPrinter::getStream() const { return *impl->os; }
void AsmPrinter::printType(Type type) { impl->printType(type); }
void AsmPrinter::printAttribute(Attribute attr) { impl->printAttribute(attr); }
void AsmPrinter::printAttributeWithoutType(Attribute attr) {
  impl->printAttribute(attr, PrinterImpl::TypeElision::Must);
}
void AsmPrinter::printNamedAttribute(NamedAttribute attr) {
  impl->printNamedAttribute(attr);
}
void AsmPrinter::printFloat(const APFloat &value) {
  printFloatValue(value, getStream());
}
void AsmPrinter::printKeywordOrString(StringRef keyword) {
  printKeywordOrQuoted(keyword, getStream());
}
void AsmPrinter::printString(StringRef string) {
  printQuoted(string, getStream());
}
void AsmPrinter::printSymbolName(StringRef symbolRef) {
  printSymbolRef(symbolRef, getStream());
}

template <typename T> static bool isStrippable(T node) {
  return node && !isBuiltin(node);
}
// Prints `node` without prefix. Fails if that gives no text.
template <typename T>
static LogicalResult printStripped(PrinterImpl &impl, T node) {
  if (impl.printAlias(node.getAsOpaquePointer()))
    return success();
  uint64_t begin = impl.os->tell();
  impl.printBody(node);
  return success(impl.os->tell() != begin);
}
void AsmPrinter::printStrippedAttr(Attribute attr) {
  if (impl->collector || !attr)
    return printAttribute(attr);
  raw_ostream &os = getStream();
  if (visitDenseArray(attr, [&](auto elements, unsigned) {
        os << '[';
        printDenseArrayElements(elements, os);
        os << ']';
      }))
    return;
  if (!isStrippable(attr) || isDLTIAttribute(attr) ||
      failed(printStripped(*impl, attr)))
    printAttribute(attr);
}
void AsmPrinter::printStrippedType(Type type) {
  if (impl->collector || !isStrippable(type) ||
      failed(printStripped(*impl, type)))
    printType(type);
}

void AsmPrinter::printArrowTypeList(TypeRange types) {
  raw_ostream &os = getStream() << " -> ";
  if (types.size() == 1)
    return printType(types.front());
  os << '(';
  llvm::interleaveComma(types, os, [&](Type type) { printType(type); });
  os << ')';
}
void AsmPrinter::printFunctionalTypeImpl(ArrayRef<Type> inputs,
                                         ArrayRef<Type> results) {
  raw_ostream &os = getStream() << '(';
  llvm::interleaveComma(inputs, os, [&](Type type) { printType(type); });
  os << ')';
  printArrowTypeList(results);
}

static void printAttrDict(AsmPrinter &p, StringRef prefix,
                          ArrayRef<NamedAttribute> attrs,
                          ArrayRef<StringRef> elidedAttrs) {
  auto shown = llvm::make_filter_range(attrs, [&](NamedAttribute attr) {
    return !llvm::is_contained(elidedAttrs, attr.getName().getValue());
  });
  if (shown.empty())
    return;
  p << prefix;
  llvm::interleaveComma(shown, p.getStream(), [&](NamedAttribute attr) {
    p.printNamedAttribute(attr);
  });
  p << '}';
}
void AsmPrinter::printOptionalAttrDict(ArrayRef<NamedAttribute> attrs,
                                       ArrayRef<StringRef> elidedAttrs) {
  printAttrDict(*this, " {", attrs, elidedAttrs);
}
void AsmPrinter::printOptionalAttrDictWithKeyword(
    ArrayRef<NamedAttribute> attrs, ArrayRef<StringRef> elidedAttrs) {
  printAttrDict(*this, " attributes {", attrs, elidedAttrs);
}

LogicalResult AsmPrinter::pushCyclicPrinting(const void *p) {
  if (llvm::is_contained(impl->cyclicStack, p))
    return failure();
  impl->cyclicStack.push_back(p);
  return success();
}
AsmPrinter::CyclicPrintReset::~CyclicPrintReset() {
  if (impl)
    impl->cyclicStack.pop_back();
}

//===----------------------------------------------------------------------===//
// OpAsmPrinter
//===----------------------------------------------------------------------===//

void OpAsmPrinter::printNewline() { impl->printNewline(); }
void OpAsmPrinter::increaseIndent() {
  impl->indent += PrinterImpl::indentWidth;
}
void OpAsmPrinter::decreaseIndent() {
  impl->indent -= PrinterImpl::indentWidth;
}
void OpAsmPrinter::printOperand(Value value) {
  if (!impl->collector)
    impl->printValue(value);
}
void OpAsmPrinter::printOperand(Value value, raw_ostream &os) {
  impl->names.printValue(value, /*printResultNo=*/true, os);
}
void OpAsmPrinter::printSuccessor(Block *successor) {
  impl->printBlockName(successor);
}
void OpAsmPrinter::printSuccessorAndUseList(Block *successor,
                                            ValueRange succOperands) {
  if (impl->collector)
    return;
  printSuccessor(successor);
  if (succOperands.empty())
    return;
  *this << '(' << succOperands << " : " << succOperands.getTypes() << ')';
}
void OpAsmPrinter::printRegion(Region &region, bool printEntryBlockArgs,
                               bool printBlockTerminators,
                               bool printEmptyBlock) {
  impl->printRegion(region, printEntryBlockArgs, printBlockTerminators,
                    printEmptyBlock);
}
void OpAsmPrinter::printRegionArgument(BlockArgument arg,
                                       ArrayRef<NamedAttribute> argAttrs,
                                       bool omitType) {
  // Aliases of the attributes are not collected. A location that is printed
  // before the operation's end cannot be deferred.
  if (impl->collector) {
    printType(arg.getType());
    if (impl->flags.debugInfo)
      printAttribute(arg.getLoc().resolve());
    return;
  }
  printOperand(arg);
  if (!omitType) {
    *this << ": ";
    printType(arg.getType());
  }
  printOptionalAttrDict(argAttrs);
  impl->printTrailingLocation(arg.getLoc(), /*allowAlias=*/false);
}
void OpAsmPrinter::shadowRegionArgs(Region &region, ValueRange namesToUse) {
  if (!impl->collector)
    impl->names.shadowRegionArgs(region, namesToUse);
}
void OpAsmPrinter::printGenericOp(Operation *op, bool printOpName) {
  impl->printGenericOp(op, printOpName);
}
void OpAsmPrinter::printCustomOrGenericOp(Operation *op) {
  impl->printCustomOrGenericOp(op);
}
void OpAsmPrinter::printOptionalLocationSpecifier(Location loc) {
  if (impl->collector)
    printAttribute(loc.resolve());
  else
    impl->printTrailingLocation(loc, /*allowAlias=*/true);
}

//===----------------------------------------------------------------------===//
// print and dump
//===----------------------------------------------------------------------===//

void Attribute::print(raw_ostream &os, bool elideType) const {
  PrinterImpl printer{OpPrintingFlags()};
  printer.os = &os;
  printer.printAttribute(*this, elideType ? PrinterImpl::TypeElision::Must
                                          : PrinterImpl::TypeElision::Never);
}
void Type::print(raw_ostream &os) const {
  PrinterImpl printer{OpPrintingFlags()};
  printer.os = &os;
  printer.printType(*this);
}
raw_ostream &cir::operator<<(raw_ostream &os, Attribute attr) {
  attr.print(os);
  return os;
}
raw_ostream &cir::operator<<(raw_ostream &os, Type type) {
  type.print(os);
  return os;
}
raw_ostream &cir::operator<<(raw_ostream &os, const TypeRange &types) {
  llvm::interleaveComma(types, os);
  return os;
}
LLVM_DUMP_METHOD void Attribute::dump() const { llvm::errs() << *this << '\n'; }
LLVM_DUMP_METHOD void Type::dump() const { llvm::errs() << *this << '\n'; }

// The operation to number from so that names match those in a larger print.
static Operation *getNumberingRoot(Operation *op, bool localScope) {
  while (!(localScope && op->hasTrait(OpTrait::IsIsolatedFromAbove)) &&
         op->getParentOp())
    op = op->getParentOp();
  return op;
}

void Operation::print(raw_ostream &os, const OpPrintingFlags &flags) {
  AsmState state(getNumberingRoot(this, flags.localScope), flags);
  print(os, state);
}
void Operation::print(raw_ostream &os) { print(os, OpPrintingFlags()); }
void Operation::print(raw_ostream &os, AsmState &state) {
  PrinterImpl &printer = *state.impl;
  llvm::SaveAndRestore<raw_ostream *> saved(printer.os, &os);
  if (!getParent() && !printer.flags.localScope)
    printer.printTopLevelOp(this);
  else
    printer.printFullOp(this);
}
raw_ostream &cir::operator<<(raw_ostream &os, Operation &op) {
  op.print(os, OpPrintingFlags().useLocalScope());
  return os;
}
LLVM_DUMP_METHOD void Operation::dump() { llvm::errs() << *this << '\n'; }

static void printValueDef(Value value, raw_ostream &os,
                          const OpPrintingFlags &flags) {
  if (!value) {
    os << "<<NULL VALUE>>";
  } else if (Operation *op = value.getDefiningOp()) {
    op->print(os, flags);
  } else {
    auto arg = llvm::cast<BlockArgument>(value);
    os << "<block argument> of type '" << arg.getType()
       << "' at index: " << arg.getArgNumber();
  }
}
void Value::print(raw_ostream &os) const {
  printValueDef(*this, os, OpPrintingFlags());
}
raw_ostream &cir::operator<<(raw_ostream &os, Value value) {
  printValueDef(value, os, OpPrintingFlags().useLocalScope());
  return os;
}
LLVM_DUMP_METHOD void Value::dump() const { llvm::errs() << *this << '\n'; }
void Value::printAsOperand(raw_ostream &os, AsmState &state) const {
  state.impl->names.printValue(*this, /*printResultNo=*/true, os);
}

LLVM_DUMP_METHOD void OpFoldResult::dump() const {
  PointerUnion<Attribute, Value> pu = *this;
  if (auto value = llvm::dyn_cast_if_present<Value>(pu))
    value.print(llvm::errs());
  else
    llvm::dyn_cast_if_present<Attribute>(pu).print(llvm::errs());
  llvm::errs() << '\n';
}

template <typename Fn>
static void printWithBlockState(Block &block, raw_ostream &os, Fn fn) {
  Operation *op = block.getParentOp();
  if (!op) {
    os << "<<UNLINKED BLOCK>>\n";
    return;
  }
  AsmState state(getNumberingRoot(op, /*localScope=*/false));
  state.impl->os = &os;
  fn(*state.impl);
}
void Block::print(raw_ostream &os) {
  printWithBlockState(*this, os, [&](PrinterImpl &printer) {
    printer.printBlock(this, /*printHeader=*/true, /*printTerminator=*/true);
  });
}
void Block::printAsOperand(raw_ostream &os, bool) {
  printWithBlockState(
      *this, os, [&](PrinterImpl &printer) { printer.printBlockName(this); });
}
raw_ostream &cir::operator<<(raw_ostream &os, Block &block) {
  block.print(os);
  return os;
}
LLVM_DUMP_METHOD void Block::dump() { print(llvm::errs()); }

//===----------------------------------------------------------------------===//
// Diagnostic
//===----------------------------------------------------------------------===//

Diagnostic &Diagnostic::operator<<(Type type) {
  llvm::raw_string_ostream(message) << '\'' << type << '\'';
  return *this;
}
Diagnostic &Diagnostic::operator<<(Attribute attr) {
  llvm::raw_string_ostream(message) << attr;
  return *this;
}

// The operation of an error may be invalid.
static OpPrintingFlags getDiagnosticFlags(DiagnosticSeverity severity) {
  return OpPrintingFlags().useLocalScope().printGenericOpForm(
      severity == DiagnosticSeverity::Error);
}
Diagnostic &Diagnostic::operator<<(Operation &op) {
  std::string str;
  llvm::raw_string_ostream os(str);
  op.print(os, getDiagnosticFlags(severity));
  if (StringRef(str).contains('\n'))
    *this << '\n';
  return *this << str;
}
Diagnostic &Diagnostic::operator<<(Value value) {
  llvm::raw_string_ostream os(message);
  printValueDef(value, os, getDiagnosticFlags(severity));
  return *this;
}
