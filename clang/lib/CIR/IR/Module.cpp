//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Module.h"
#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Builder.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Module
//===----------------------------------------------------------------------===//

static bool isString(uint64_t node) {
  return llvm::isa<StringAttr>(
      Attribute(reinterpret_cast<const AttributeStorage *>(node)));
}
static constexpr FieldInfo moduleFields[] = {
    {"sym_name",
     {0, 32, true},
     FieldInfo::Node,
     true,
     0,
     isString,
     "string attribute"},
    {"sym_visibility",
     {32, 32, true},
     FieldInfo::Node,
     true,
     0,
     isString,
     "string attribute"},
};
static constexpr auto moduleInitialFields =
    detail::getInitialFields<1>(moduleFields);
static constexpr ValueInfo moduleRegions[] = {
    {"bodyRegion", ValueInfo::Single, nullptr, "region with 1 blocks", "",
     [](Region region) { return region.hasOneBlock(); }},
};
static constexpr AttrKey<StringAttr> tripleName = {"cir.triple"};

static void printModule(Operation op, OpAsmPrinter &p) {
  Module module(op);
  if (std::optional<StringRef> name = module.getName()) {
    p << ' ';
    p.printSymbolName(*name);
  }
  if (auto visibility =
          op.getNodeField<StringAttr>(Module::symVisibilityField)) {
    p << " <sym_visibility = ";
    p.printAttribute(visibility);
    p << '>';
  }
  p.printOptionalAttrDictWithKeyword(op.getAttrs().getValue());
  p << ' ';
  p.printRegion(module.getBodyRegion());
}

static ParseResult parseModuleProperties(OpAsmParser &parser,
                                         OperationState &state) {
  if (failed(parser.parseOptionalLess()) ||
      succeeded(parser.parseOptionalGreater()))
    return success();
  for (bool seen = false;;) {
    SMLoc loc = parser.getCurrentLocation();
    StringRef name;
    StringAttr value;
    if (failed(parser.parseKeyword(&name)) || failed(parser.parseEqual()))
      return failure();
    if (std::exchange(seen, true) || name != Module::info.fields[1].name)
      return parser.emitError(
          loc,
          "duplicate or unknown property in properties dictionary: " + name);
    if (failed(parser.parseAttribute(value)))
      return failure();
    state.setNodeField(Module::symVisibilityField, value);
    if (succeeded(parser.parseOptionalGreater()))
      return success();
    if (failed(parser.parseComma()))
      return failure();
  }
}

static ParseResult parseModuleOp(OpAsmParser &parser, OperationState &state) {
  StringAttr name;
  if (succeeded(parser.parseOptionalSymbolName(name)))
    state.setNodeField(Module::symNameField, name);
  if (failed(parseModuleProperties(parser, state)))
    return failure();
  SMLoc loc = parser.getCurrentLocation();
  if (failed(parser.parseOptionalAttrDictWithKeyword(state.attributes)))
    return failure();
  for (NamedAttribute attr : state.attributes)
    if (Module::info.findField(attr.getName()))
      return parser.emitError(loc)
             << "inherent attribute '" << attr.getName().getValue()
             << "' cannot be parsed from attr-dict when strict properties in "
                "assembly format is enabled";
  Region body = state.addRegion();
  if (failed(parser.parseRegion(body)))
    return failure();
  if (body.empty())
    body.emplaceBlock(state.getContext());
  return success();
}

static LogicalResult verifyModule(Operation op) {
  if (failed(detail::verifySymbol(op, /*isDeclaration=*/false)))
    return failure();
  for (NamedAttribute attr : op.getAttrs())
    if (!attr.getName().getValue().contains('.'))
      return op.emitOpError() << "can only contain attributes with "
                                 "dialect-prefixed names, found: '"
                              << attr.getName().getValue() << "'";
  std::optional<NamedAttribute> layout;
  for (NamedAttribute attr : op.getAttrs()) {
    if (!llvm::isa<DataLayoutSpecAttr>(attr.getValue()))
      continue;
    if (layout) {
      InFlightDiagnostic diag =
          op.emitOpError("expects at most one data layout attribute");
      for (NamedAttribute a : {*layout, attr})
        diag.attachNote() << "'" << a.getName().getValue()
                          << "' is a data layout attribute";
      return diag;
    }
    layout = attr;
  }
  return success();
}

const OpInfo Module::info = {
    "builtin.module",
    ModuleKind,
    1ull << unsigned(OpTrait::IsIsolatedFromAbove) |
        1ull << unsigned(OpTrait::SymbolTable) |
        1ull << unsigned(OpTrait::NoTerminator) |
        1ull << unsigned(OpTrait::SingleBlock) |
        1ull << unsigned(OpTrait::NoRegionArguments),
    interfaceMask,
    moduleInitialFields.size(),
    moduleInitialFields.data(),
    moduleFields,
    {},
    {},
    moduleRegions,
    {},
    nullptr,
    nullptr,
    verifyModule,
    nullptr,
    parseModuleOp,
    printModule,
    nullptr,
    nullptr,
    nullptr,
};

Module Module::create(Location loc, std::optional<StringRef> name) {
  OpBuilder builder(loc.getContext());
  return create(builder, loc, name);
}
Module Module::create(OpBuilder &builder, Location loc,
                      std::optional<StringRef> name) {
  Context *ctx = builder.getContext();
  Owning region(Region::create(ctx));
  region.get().emplaceBlock(ctx);
  Module module(builder.insert(
      Operation::create(loc, info, {}, {}, nullptr, {}, region)));
  if (name)
    module->setNodeField(symNameField, builder.getStringAttr(*name));
  return module;
}

StringRef Module::getTriple() {
  auto triple = Operation::getAttr(tripleName);
  return triple ? triple.getValue() : StringRef();
}
void Module::setTriple(StringRef triple) {
  Operation::setAttr(tripleName, StringAttr::get(getContext(), triple));
}
DataLayoutSpecAttr Module::getDataLayoutSpec() {
  for (NamedAttribute attr : Operation::getAttrs())
    if (auto spec = llvm::dyn_cast<DataLayoutSpecAttr>(attr.getValue()))
      return spec;
  return {};
}
void Module::setDataLayoutSpec(DataLayoutSpecAttr spec) {
  Operation::setAttr(DataLayoutSpecAttr::attrName, spec);
}

//===----------------------------------------------------------------------===//
// Symbols
//===----------------------------------------------------------------------===//

raw_ostream &cir::operator<<(raw_ostream &os, SymbolTable::Visibility vis) {
  static constexpr StringLiteral names[] = {"public", "private", "nested"};
  return os << names[unsigned(vis)];
}

SymbolRefAttr SymbolRefAttr::get(Operation symbol) {
  return get(SymbolTable::getSymbolName(symbol));
}

StringAttr SymbolTable::getNameIfSymbol(Operation op) {
  std::optional<unsigned> field = op.getInfo().findField(getSymbolAttrName());
  return field ? op.getNodeField<StringAttr>(*field) : StringAttr();
}
void SymbolTable::setSymbolName(Operation symbol, StringAttr name) {
  symbol.setNodeField(*symbol.getInfo().findField(getSymbolAttrName()), name);
}
SymbolTable::Visibility SymbolTable::getSymbolVisibility(Operation symbol) {
  std::optional<unsigned> field =
      symbol.getInfo().findField(getVisibilityAttrName());
  auto vis = field ? symbol.getNodeField<StringAttr>(*field) : StringAttr();
  if (!vis)
    return Visibility::Public;
  return StringSwitch<Visibility>(vis.getValue())
      .Case("private", Visibility::Private)
      .Case("nested", Visibility::Nested)
      .Default(Visibility::Public);
}
void SymbolTable::setSymbolVisibility(Operation symbol, Visibility vis) {
  StringAttr attr;
  if (vis != Visibility::Public)
    attr = StringAttr::get(symbol.getContext(),
                           vis == Visibility::Private ? "private" : "nested");
  symbol.setNodeField(*symbol.getInfo().findField(getVisibilityAttrName()),
                      attr);
}

SymbolTable::SymbolTable(Operation tableOp) : tableOp(tableOp) {
  assert(tableOp.hasTrait(OpTrait::SymbolTable) && "expected a symbol table");
  for (Operation op : tableOp.getRegion(0).front())
    if (StringAttr name = getNameIfSymbol(op))
      symbols.try_emplace(name, op);
}

std::string SymbolTable::generateSymbolName(StringRef name,
                                            function_ref<bool(StringRef)> taken,
                                            unsigned &counter) {
  std::string result;
  do
    result = (name + "_" + Twine(counter++)).str();
  while (taken(result));
  return result;
}

StringAttr SymbolTable::insert(Operation symbol, Block::iterator insertPt) {
  if (!symbol.getBlock()) {
    Block body = tableOp.getRegion(0).front();
    if (insertPt == Block::iterator())
      insertPt = body.end();
    if (insertPt == body.end() && body.mightHaveTerminator())
      --insertPt;
    body.insert(insertPt, symbol);
  }
  assert(symbol.getParentOp() == tableOp && "the symbol is in another table");
  StringAttr name = getSymbolName(symbol);
  auto [it, inserted] = symbols.try_emplace(name, symbol);
  if (inserted || it->second == symbol)
    return name;
  Context *ctx = symbol.getContext();
  name = StringAttr::get(ctx, generateSymbolName(
                                  name,
                                  [&](StringRef candidate) {
                                    return symbols.contains(
                                        StringAttr::get(ctx, candidate));
                                  },
                                  uniquingCounter));
  symbols[name] = symbol;
  setSymbolName(symbol, name);
  return name;
}
void SymbolTable::remove(Operation symbol) {
  auto it = symbols.find(getSymbolName(symbol));
  if (it != symbols.end() && it->second == symbol)
    symbols.erase(it);
}
void SymbolTable::erase(Operation symbol) {
  remove(symbol);
  symbol.erase();
}
void SymbolTable::rename(Operation symbol, StringAttr to) {
  assert(!lookup(to) && "the name is taken");
  replaceAllSymbolUses(symbol, to, tableOp);
  remove(symbol);
  setSymbolName(symbol, to);
  symbols[to] = symbol;
}

Operation SymbolTable::getNearestSymbolTable(Operation from) {
  while (from && !from.hasTrait(OpTrait::SymbolTable))
    from = from.getParentOp();
  return from;
}
Operation SymbolTable::lookupSymbolIn(Operation tableOp, StringAttr name) {
  Region body = tableOp.getRegion(0);
  if (!body.empty())
    for (Operation op : body.front())
      if (getNameIfSymbol(op) == name)
        return op;
  return nullptr;
}
Operation SymbolTable::lookupNearestSymbolFrom(Operation from,
                                               StringAttr name) {
  Operation table = getNearestSymbolTable(from);
  return table ? lookupSymbolIn(table, name) : nullptr;
}

SymbolTable &SymbolTableCache::getSymbolTable(Operation tableOp) {
  std::unique_ptr<SymbolTable> &table = tables[tableOp];
  if (!table)
    table = std::make_unique<SymbolTable>(tableOp);
  return *table;
}
Operation SymbolTableCache::lookup(Operation from, SymbolRefAttr ref) {
  Operation table = SymbolTable::getNearestSymbolTable(from);
  return table ? lookupIn(table, ref.getAttr()) : nullptr;
}

//===----------------------------------------------------------------------===//
// Symbol uses
//===----------------------------------------------------------------------===//

// Calls `fn` for the ops in the scope described at getSymbolUses, until it
// returns interrupt. A null `name` stands for every symbol.
static WalkResult walkScope(Operation op, StringAttr name,
                            function_ref<WalkResult(Operation)> fn,
                            bool isRoot = true) {
  bool isTable = op.hasTrait(OpTrait::SymbolTable);
  if (!isRoot || !isTable) {
    if (fn(op).wasInterrupted())
      return WalkResult::interrupt();
    if (isTable && (!name || SymbolTable::lookupSymbolIn(op, name)))
      return WalkResult::advance();
  }
  for (Region region : op.getRegions())
    for (Operation nested : region.getOps())
      if (walkScope(nested, name, fn, false).wasInterrupted())
        return WalkResult::interrupt();
  return WalkResult::advance();
}

// The root to search for uses of `symbol` that are in `from`, or null if there
// can be none.
static Operation getUseScope(Operation symbol, Operation from) {
  Operation table = symbol.getParentOp();
  if (!table || from.isAncestor(table))
    return table;
  StringAttr name = SymbolTable::getSymbolName(symbol);
  for (Operation op = from.getParentOp(); op; op = op.getParentOp()) {
    if (op == table)
      return from;
    if (op.hasTrait(OpTrait::SymbolTable) &&
        SymbolTable::lookupSymbolIn(op, name))
      break;
  }
  return nullptr;
}

namespace {
// Finds references in attributes, each of which is walked once.
class UseFinder {
  DenseMap<Attribute, SmallVector<SymbolRefAttr, 1>> refs;

  ArrayRef<SymbolRefAttr> getRefs(Attribute attr) {
    auto [it, inserted] = refs.try_emplace(attr);
    if (inserted) {
      SmallVector<SymbolRefAttr, 1> &found = it->second;
      AttrTypeWalker walker;
      walker.addWalk([&](SymbolRefAttr ref) { found.push_back(ref); });
      walker.walk<WalkOrder::PreOrder>(attr);
    }
    return it->second;
  }

public:
  // Appends the distinct references in the fields and attributes of `op`.
  void find(Operation op, SmallVectorImpl<SymbolRefAttr> &result) {
    auto add = [&](Attribute attr) {
      if (!attr.getImpl()->hasSymbolRef)
        return;
      for (SymbolRefAttr ref : getRefs(attr))
        if (!llvm::is_contained(result, ref))
          result.push_back(ref);
    };
    for (auto [i, field] : llvm::enumerate(op.getInfo().fields))
      if (field.kind == FieldInfo::Node)
        if (auto attr = op.getNodeField<Attribute>(i))
          add(attr);
    for (NamedAttribute attr : op.getAttrs())
      add(attr.getValue());
  }
};
} // namespace

static SymbolTable::UseRange findUses(StringAttr name, Operation from,
                                      bool stopAtFirst = false) {
  SymbolTable::UseRange uses;
  UseFinder finder;
  SmallVector<SymbolRefAttr> refs;
  walkScope(from, name, [&](Operation op) {
    refs.clear();
    finder.find(op, refs);
    for (SymbolRefAttr ref : refs)
      if (!name || ref.getAttr() == name)
        uses.emplace_back(op, ref);
    return stopAtFirst && !uses.empty() ? WalkResult::interrupt()
                                        : WalkResult::advance();
  });
  return uses;
}

SymbolTable::UseRange SymbolTable::getSymbolUses(StringAttr name,
                                                 Operation from) {
  return findUses(name, from);
}
SymbolTable::UseRange SymbolTable::getSymbolUses(Operation symbol,
                                                 Operation from) {
  from = getUseScope(symbol, from);
  return from ? findUses(getSymbolName(symbol), from) : UseRange();
}
SymbolTable::UseRange SymbolTable::getSymbolUses(Operation from) {
  return findUses({}, from);
}
bool SymbolTable::symbolKnownUseEmpty(StringAttr name, Operation from) {
  return findUses(name, from, /*stopAtFirst=*/true).empty();
}
bool SymbolTable::symbolKnownUseEmpty(Operation symbol, Operation from) {
  from = getUseScope(symbol, from);
  return !from || symbolKnownUseEmpty(getSymbolName(symbol), from);
}

void SymbolTable::replaceAllSymbolUses(StringAttr oldName, StringAttr newName,
                                       Operation from) {
  auto newRef = SymbolRefAttr::get(newName);
  AttrTypeReplacer replacer;
  replacer.addReplacement([&](SymbolRefAttr ref) {
    return ref.getAttr() == oldName ? newRef : ref;
  });
  walkScope(from, oldName, [&](Operation op) {
    for (auto [i, field] : llvm::enumerate(op.getInfo().fields))
      if (field.kind == FieldInfo::Node)
        if (auto attr = op.getNodeField<Attribute>(i);
            attr && attr.getImpl()->hasSymbolRef)
          op.setNodeField(i, replacer.replace(attr));
    if (op.getAttrs().getImpl()->hasSymbolRef)
      op.setAttrs(llvm::cast<DictionaryAttr>(replacer.replace(op.getAttrs())));
    return WalkResult::advance();
  });
}
void SymbolTable::replaceAllSymbolUses(Operation symbol, StringAttr newName,
                                       Operation from) {
  if ((from = getUseScope(symbol, from)))
    replaceAllSymbolUses(getSymbolName(symbol), newName, from);
}

llvm::DenseSet<Operation>
cir::findTopLevelOpsWith(Module module, function_ref<bool(Operation)> matches) {
  llvm::DenseSet<Operation> result;
  Block body = module.getBody();
  Operation::forEachIn(module->getContext(), [&](Operation op) {
    if (matches(op))
      if (Operation topLevel = body.findAncestorOpInBlock(op))
        result.insert(topLevel);
  });
  return result;
}
void cir::walkMatching(Module module, function_ref<bool(Operation)> matches,
                       function_ref<void(Operation)> fn) {
  llvm::DenseSet<Operation> topLevelOps = findTopLevelOpsWith(module, matches);
  for (Operation topLevel : llvm::make_early_inc_range(module.getBody()))
    if (topLevelOps.contains(topLevel))
      topLevel.walk([&](Operation op) {
        if (matches(op))
          fn(op);
      });
}
