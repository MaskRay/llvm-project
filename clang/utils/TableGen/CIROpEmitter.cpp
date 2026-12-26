//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// These tablegen backends emit the CIR operation classes and the interfaces
// they implement. What an op is made of is emitted as constant tables that
// shared code reads; equal tables and functions are emitted once.
//
//===----------------------------------------------------------------------===//

#include "CIRConstraints.h"
#include "CIRFormatLexer.h"
#include "TableGenBackends.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <set>

using namespace llvm;
using namespace clang;

using RecordVec = std::vector<const Record *>;

static StringRef getString(const Record &R, StringRef Name) {
  return R.getValueAsOptionalString(Name).value_or("").trim();
}
static bool getBit(const Record &R, StringRef Name) {
  return R.getValue(Name) && R.getValueAsBit(Name);
}

// The definition that `R.Name` refers to, null if unset or not a field of `R`.
static const Record *getDef(const Record &R, StringRef Name) {
  const RecordVal *V = R.getValue(Name);
  const auto *DI = V ? dyn_cast<DefInit>(V->getValue()) : nullptr;
  return DI ? DI->getDef() : nullptr;
}

// Names in namespace cir, which encloses the generated code.
static std::string dropNamespace(StringRef Str) {
  return replaceAll(replaceAll(Str.trim().str(), "::cir::", ""),
                    "::std::", "std::");
}

static std::string upperCamel(StringRef Name) {
  return convertToCamelFromSnakeCase(Name, /*capitalizeFirst=*/true);
}

//===----------------------------------------------------------------------===//
// Model
//===----------------------------------------------------------------------===//

namespace {
enum class Arity { Single, Optional, Variadic };

// An operand, result, region or successor of an op. An optional or variadic one
// stands for a group of entries.
struct Group {
  StringRef Name;
  const Record &C; // The constraint of one entry.
  Arity A = Arity::Single;
  std::string Type; // The C++ class of a value's type.
  // The field with the group sizes of a VariadicOfVariadic operand.
  StringRef SegmentField;
  RecordVec Effects;

  std::string get() const { return "get" + upperCamel(Name); }
  bool isSingle() const { return A == Arity::Single; }
};

struct Field {
  enum Kind { Bool, Int, Enum, F64, Node };
  StringRef Name;
  const Record &C;
  Kind K = Node;
  bool Optional = false;
  // Whether a native property, not an attribute, holds the value in the .td.
  bool IsProperty = false;
  // What a new op has if the field is not given. Empty if it must be.
  std::string Default = {};
  std::string Type = {};     // Of the accessors, without std::optional.
  std::string AttrType = {}; // The attribute class.
  const Record *EnumDef = nullptr;
  const Record *ValueType = nullptr; // The type of a typed attribute.

  std::string get() const { return "get" + upperCamel(Name); }
  std::string getIndexName() const {
    return convertToCamelFromSnakeCase(Name) + "Field";
  }
  // What the field takes in an op.
  unsigned getNumBits() const;
  bool isText() const {
    return AttrType == "StringAttr" || AttrType == "SymbolRefAttr";
  }
  std::string getOptionalType() const {
    return Optional ? "std::optional<" + Type + ">" : Type;
  }
};

struct Interface {
  const Record &R;
  std::string Name;
  unsigned Bit;
  // Transitively, bases first.
  SmallVector<const Interface *, 2> Bases;
  uint64_t Mask;

  RecordVec methods() const { return R.getValueAsListOfDefs("methods"); }
  // Whether op classes inherit members from the interface.
  bool hasTrait() const {
    return !getString(R, "extraSharedClassDeclaration").empty() ||
           any_of(methods(), [](const Record *M) {
             return !getString(*M, "defaultBody").empty();
           });
  }
};

struct Interfaces {
  std::vector<std::unique_ptr<Interface>> All; // Indexed by bit.
  StringMap<const Interface *> ByName;

  explicit Interfaces(const RecordKeeper &RK);
  const Interface *add(const Record &R,
                       const StringMap<const Record *> &Records);
};

// Where the type of a result or operand comes from.
struct TypeOrigin {
  enum Kind { None, Operand, Result, Field, Builder };
  Kind K = None;
  unsigned Index = 0;
  StringRef Transform = {}; // In terms of $_self. Empty for the same type.
};

struct Op {
  const Record &R;
  std::string Class;
  std::string Name;
  std::vector<Group> Operands, Results, Regions, Successors;
  std::vector<Field> Fields;
  // The operands and fields in declaration order.
  std::vector<std::pair<bool, unsigned>> Args;
  RecordVec Traits; // Lists and base interfaces expanded.
  SmallVector<const Interface *> Implements;
  uint64_t InterfaceMask = 0;
  bool HasOperandSegments = false;
  // The fields are packed into words. The offsets are in bits.
  std::vector<unsigned> FieldOffsets;
  unsigned SegmentsOffset = 0;
  unsigned NumFieldWords = 0;
  // Per result. Empty if they do not follow from the operands and fields.
  std::vector<TypeOrigin> Inferred;

  Op(const Record &R, const Interfaces &Is);
  bool hasTrait(StringRef Name) const {
    return any_of(Traits, [&](const Record *T) {
      return getString(*T, "trait") == Name;
    });
  }
  bool implements(StringRef Name) const {
    return any_of(Implements,
                  [&](const Interface *I) { return I->Name == Name; });
  }
  std::optional<TypeOrigin> find(StringRef Name) const;
  // The initializer of a FieldPos.
  std::string getFieldPos(unsigned Index) const;
  // The region-branch hooks take a FoldAdaptor, also in an op with no folder.
  bool usesFoldAdaptor() const {
    return getBit(R, "hasFolder") ||
           (!Operands.empty() &&
            (implements("RegionBranchOpInterface") ||
             implements("RegionBranchTerminatorOpInterface")));
  }

private:
  void addTrait(const Record &T, const Interfaces &Is);
  void addInterface(const Interface &I);
  Group makeGroup(StringRef Name, const Init *I);
  void addField(StringRef Name, const Record &C);
  void inferResultTypes();
  void layOutFields();
};
} // namespace

Interfaces::Interfaces(const RecordKeeper &RK) {
  StringMap<const Record *> Records;
  RecordVec Defs;
  for (const Record *R : RK.getAllDerivedDefinitions("OpInterface")) {
    if (R->isSubClassOf("DeclareInterfaceMethods"))
      continue;
    // Type inference is a function in OpInfo, not an interface.
    if (R->getValueAsString("cppInterfaceName") == "InferTypeOpInterface")
      continue;
    Records[R->getValueAsString("cppInterfaceName")] = R;
    Defs.push_back(R);
  }
  for (const Record *R : Defs)
    add(*R, Records);
}

const Interface *Interfaces::add(const Record &R,
                                 const StringMap<const Record *> &Records) {
  StringRef Name = R.getValueAsString("cppInterfaceName");
  if (const Interface *I = ByName.lookup(Name))
    return I;
  SetVector<const Interface *> Bases;
  for (const Record *Base : R.getValueAsListOfDefs("baseInterfaces")) {
    const Interface *I = add(
        *Records.lookup(Base->getValueAsString("cppInterfaceName")), Records);
    Bases.insert_range(I->Bases);
    Bases.insert(I);
  }
  unsigned Bit = All.size();
  uint64_t Mask = uint64_t(1) << Bit;
  for (const Interface *I : Bases)
    Mask |= I->Mask;
  All.push_back(std::make_unique<Interface>(Interface{
      R, Name.str(), Bit,
      SmallVector<const Interface *, 2>(Bases.begin(), Bases.end()), Mask}));
  return ByName[Name] = All.back().get();
}

void Op::addTrait(const Record &T, const Interfaces &Is) {
  if (T.isSubClassOf("TraitList")) {
    for (const Record *Sub : T.getValueAsListOfDefs("traits"))
      addTrait(*Sub, Is);
    return;
  }
  if (is_contained(Traits, &T))
    return;
  if (T.isSubClassOf("OpInterface"))
    for (const Record *Base : T.getValueAsListOfDefs("baseInterfaces"))
      addTrait(*Base, Is);
  if (T.isSubClassOf("OpInterfaceTrait")) {
    for (const Record *Sub : T.getValueAsListOfDefs("dependentTraits"))
      addTrait(*Sub, Is);
    StringRef Name = getString(T, "trait");
    Name.consume_back("::Trait");
    const Interface *I = Is.ByName.lookup(Name);
    if (!I)
      PrintFatalError(R.getLoc(), "unknown interface '" + Name + "'");
    addInterface(*I);
  }
  Traits.push_back(&T);
}

void Op::addInterface(const Interface &I) {
  for (const Interface *Base : I.Bases)
    if (!is_contained(Implements, Base))
      Implements.push_back(Base);
  if (!is_contained(Implements, &I))
    Implements.push_back(&I);
  InterfaceMask |= I.Mask;
}

Group Op::makeGroup(StringRef Name, const Init *I) {
  const Record *C = cast<DefInit>(I)->getDef();
  RecordVec Decorators;
  if (C->isSubClassOf("OpVariable")) {
    Decorators = C->getValueAsListOfDefs("decorators");
    C = C->getValueAsDef("constraint");
  }
  Arity A = Arity::Single;
  StringRef SegmentField;
  if (C->isSubClassOf("Optional"))
    A = Arity::Optional;
  else if (C->isSubClassOf("Variadic") || C->isSubClassOf("VariadicRegion") ||
           C->isSubClassOf("VariadicSuccessor"))
    A = Arity::Variadic;
  if (C->isSubClassOf("VariadicOfVariadic"))
    SegmentField = C->getValueAsString("segmentAttrName");
  std::string Type = dropNamespace(getString(*C, "cppType"));
  if (const Record *Base = getDef(*C, "baseType"); Base && A != Arity::Single)
    C = Base;
  return Group{Name, *C, A, Type, SegmentField, Decorators};
}

unsigned Field::getNumBits() const {
  switch (K) {
  case Bool:
    return 1;
  case Node:
    return 32;
  case Int:
  case F64:
    return 64;
  case Enum:
    break;
  }
  // All ones stands for an absent value.
  uint64_t Bits = 0;
  for (const Record *Case : EnumDef->getValueAsListOfDefs("enumerants")) {
    uint64_t Value = Case->getValueAsInt("value");
    Bits = EnumDef->isSubClassOf("BitEnumBase") ? Bits | Value
                                                : std::max(Bits, Value);
  }
  return Bits < UINT8_MAX ? 8 : Bits < UINT32_MAX ? 32 : 64;
}

std::string Op::getFieldPos(unsigned Index) const {
  const Field &F = Fields[Index];
  return "{" + utostr(FieldOffsets[Index]) + ", " + utostr(F.getNumBits()) +
         ", " + (F.K == Field::Node ? "true" : "false") + "}";
}

void Op::layOutFields() {
  FieldOffsets.resize(Fields.size());
  unsigned Offset = 0;
  // In this order, nothing needs padding.
  for (unsigned Size : {64, 32, 8, 1}) {
    if (Size == 8 && HasOperandSegments) {
      SegmentsOffset = Offset;
      Offset += 32 * Operands.size();
    }
    for (auto [F, FieldOffset] : zip_equal(Fields, FieldOffsets))
      if (F.getNumBits() == Size) {
        FieldOffset = Offset;
        Offset += Size;
      }
  }
  NumFieldWords = divideCeil(Offset, 64);
}

void Op::addField(StringRef Name, const Record &C) {
  Field F{Name, C};
  std::string Default = getString(C, "defaultValue").str();
  if (C.isSubClassOf("Property")) {
    const Record *Base = &C;
    while (const Record *B = getDef(*Base, "baseProperty"))
      Base = B;
    F.IsProperty = true;
    F.Type = dropNamespace(getString(C, "interfaceType"));
    F.EnumDef = getDef(*Base, "enum");
    F.K = F.EnumDef ? Field::Enum : Field::Bool;
    if (!F.EnumDef && F.Type != "bool")
      PrintFatalError(R.getLoc(), "unsupported property '" + Name + "'");
    F.Default = Default;
    Fields.push_back(std::move(F));
    return;
  }
  const Record *Base = &C;
  while (const Record *B = getDef(*Base, "baseAttr"))
    Base = B;
  F.Optional = getBit(C, "isOptional");
  F.AttrType = dropNamespace(getString(C, "storageType"));
  if (F.AttrType.empty())
    F.AttrType = "Attribute";
  F.Type = dropNamespace(getString(*Base, "returnType"));
  F.ValueType = getDef(C, "valueType");
  if (F.ValueType && getString(*F.ValueType, "builderCall").empty())
    F.ValueType = nullptr;
  F.EnumDef = getDef(*Base, "enum");
  F.Default = Default;
  if (F.EnumDef) {
    F.K = Field::Enum;
  } else if (F.AttrType == "UnitAttr") {
    F.K = Field::Bool;
    F.Optional = false;
  } else if (F.AttrType == "IntegerAttr") {
    F.K = Field::Int;
    if (F.Type == "::llvm::APInt")
      F.Type = "uint64_t";
  } else if (F.AttrType == "F64Attr" || F.AttrType == "FloatAttr") {
    F.K = Field::F64;
    F.Type = "double";
  } else {
    F.K = Field::Node;
    // A default would need a context. Absent stands for it.
    if (!F.Default.empty()) {
      if (F.Default != "{}")
        PrintFatalError(R.getLoc(), "unsupported default of '" + Name + "'");
      F.Default = "";
      F.Optional = true;
    }
    if (F.Type.empty())
      F.Type = F.AttrType;
  }
  Fields.push_back(std::move(F));
}

Op::Op(const Record &R, const Interfaces &Is) : R(R) {
  auto [Prefix, Rest] = R.getName().split('_');
  Class = (Rest.empty() ? Prefix : Rest).str();
  Name = (R.getValueAsDef("opDialect")->getValueAsString("name") + "." +
          R.getValueAsString("opName"))
             .str();
  auto ForEach = [&](StringRef Dag, auto Fn) {
    const DagInit *D = R.getValueAsDag(Dag);
    for (unsigned I = 0, E = D->getNumArgs(); I != E; ++I)
      Fn(D->getArgNameStr(I), D->getArg(I));
  };
  ForEach("arguments", [&](StringRef ArgName, const Init *I) {
    const Record *C = cast<DefInit>(I)->getDef();
    bool IsOperand =
        C->isSubClassOf("TypeConstraint") ||
        (C->isSubClassOf("OpVariable") &&
         C->getValueAsDef("constraint")->isSubClassOf("TypeConstraint"));
    if (C->isSubClassOf("OpVariable") && !IsOperand)
      C = C->getValueAsDef("constraint");
    // An interface is both a type and an attribute constraint.
    Args.push_back({IsOperand, IsOperand ? Operands.size() : Fields.size()});
    if (IsOperand)
      Operands.push_back(makeGroup(ArgName, I));
    else
      addField(ArgName, *C);
  });
  auto AddTo = [&](std::vector<Group> &Groups) {
    return [&](StringRef Name, const Init *I) {
      Groups.push_back(makeGroup(Name, I));
    };
  };
  ForEach("results", AddTo(Results));
  ForEach("regions", AddTo(Regions));
  ForEach("successors", AddTo(Successors));
  for (const Record *T : R.getValueAsListOfDefs("traits"))
    addTrait(*T, Is);
  for (const std::vector<Group> *Groups : {&Operands, &Results})
    if (any_of(*Groups, [](const Group &G) { return !G.Effects.empty(); }))
      addInterface(*Is.ByName.lookup("MemoryEffectOpInterface"));
  HasOperandSegments = hasTrait("AttrSizedOperandSegments");
  if (!HasOperandSegments &&
      count_if(Operands, [](const Group &G) { return !G.isSingle(); }) > 1)
    PrintFatalError(R.getLoc(), "op needs AttrSizedOperandSegments");
  for (const std::vector<Group> *Groups : {&Results, &Regions, &Successors})
    for (const Group &G : *Groups)
      if (!G.isSingle() && &G != &Groups->back())
        PrintFatalError(R.getLoc(), "only the last one can be variadic");
  layOutFields();
  inferResultTypes();
}

std::optional<TypeOrigin> Op::find(StringRef Name) const {
  for (auto [I, G] : enumerate(Operands))
    if (G.Name == Name)
      return TypeOrigin{TypeOrigin::Operand, unsigned(I)};
  for (auto [I, G] : enumerate(Results))
    if (G.Name == Name)
      return TypeOrigin{TypeOrigin::Result, unsigned(I)};
  for (auto [I, F] : enumerate(Fields))
    if (F.Name == Name)
      return TypeOrigin{TypeOrigin::Field, unsigned(I)};
  return std::nullopt;
}

void Op::inferResultTypes() {
  if (Results.empty() ||
      any_of(Results, [](const Group &G) { return !G.isSingle(); }))
    return;
  std::vector<TypeOrigin> From(Results.size());
  if (hasTrait("SameOperandsAndResultType")) {
    const auto *It =
        find_if(Operands, [](const Group &G) { return G.isSingle(); }).base();
    if (It == Operands.data() + Operands.size())
      return;
    Inferred.assign(Results.size(),
                    {TypeOrigin::Operand, unsigned(It - Operands.data())});
    return;
  }
  for (auto [G, O] : zip(Results, From))
    if (!getString(G.C, "builderCall").empty())
      O.K = TypeOrigin::Builder;
  // A type is known if it is that of an operand, a field or a known result.
  auto IsKnown = [&](const TypeOrigin &O) {
    return O.K != TypeOrigin::Result || From[O.Index].K != TypeOrigin::None;
  };
  // Results may depend on results that a later trait determines.
  for (bool Changed = true; std::exchange(Changed, false);) {
    for (const Record *T : Traits) {
      auto Set = [&](StringRef To, TypeOrigin O, StringRef Transform) {
        std::optional<TypeOrigin> Target = find(To);
        if (!Target || Target->K != TypeOrigin::Result ||
            From[Target->Index].K != TypeOrigin::None)
          return;
        O.Transform = Transform;
        From[Target->Index] = O;
        Changed = true;
      };
      if (T->isSubClassOf("TypesMatchWith")) {
        TypeOrigin O = *find(T->getValueAsString("lhs"));
        if (IsKnown(O))
          Set(T->getValueAsString("rhs"), O,
              T->getValueAsString("transformer"));
      } else if (T->isSubClassOf("AllTypesMatch")) {
        std::vector<StringRef> Values = T->getValueAsListOfStrings("values");
        std::optional<TypeOrigin> Known;
        for (StringRef V : Values)
          if (TypeOrigin O = *find(V); IsKnown(O))
            Known = O;
        if (Known)
          for (StringRef V : Values)
            Set(V, *Known, "");
      }
    }
  }
  if (all_of(From, [](const TypeOrigin &O) { return O.K; }))
    Inferred = std::move(From);
}

//===----------------------------------------------------------------------===//
// Tables
//===----------------------------------------------------------------------===//

namespace {
// Static definitions that ops share if their text is equal.
class Tables {
  std::map<std::string, std::string> Names;
  std::map<std::string, unsigned> NumOf;
  std::string Out;

  std::string add(StringRef Prefix, StringRef Before, StringRef After) {
    std::string Key = (Before + "\n" + After).str();
    std::string &Name = Names[Key];
    if (Name.empty()) {
      Name = (Prefix + Twine(NumOf[Prefix.str()]++)).str();
      Out += ((Before.starts_with("template") ? "" : "static ") + Before +
              Name + After + "\n")
                 .str();
    }
    return Name;
  }

public:
  // An array of `Type` with the given elements, or `{}`.
  std::string array(StringRef Type, StringRef Prefix,
                    ArrayRef<std::string> Elements) {
    if (Elements.empty())
      return "{}";
    return add(Prefix,
               ((Type == "ValueInfo" || Type == "FieldInfo" ? "constexpr "
                                                            : "const ") +
                Type + " ")
                   .str(),
               "[] = {\n    " + join(Elements, ",\n    ") + "};");
  }
  std::string object(StringRef Type, StringRef Prefix, StringRef Value) {
    return add(Prefix, ("const " + Type + " ").str(),
               (" = {" + Value + "};").str());
  }
  std::string value(StringRef Prefix, StringRef Value) {
    return add(Prefix, "constexpr auto ", (" = " + Value + ";").str());
  }
  std::string function(StringRef Result, StringRef Prefix, StringRef Params,
                       StringRef Body) {
    return add(Prefix, (Result + " ").str(),
               ("(" + Params + ") {\n" + Body + "}").str());
  }
  StringRef str() const { return Out; }
};

class OpEmitter {
public:
  OpEmitter(const RecordKeeper &RK, const Interfaces &Is);
  void emit(raw_ostream &OS);

  std::vector<Op> Ops;

private:
  void emitDecl(const Op &O, raw_ostream &OS);
  void emitAccessors(const Op &O, raw_ostream &OS);
  void emitField(const Op &O, unsigned Index, raw_ostream &OS);
  void emitFoldAdaptor(const Op &O, raw_ostream &OS);
  void emitInterfaceMethods(const Op &O, raw_ostream &OS);
  void emitBuilders(const Op &O, raw_ostream &Decls);
  void emitDef(const Op &O, raw_ostream &OS);

  std::string getMnemonic(StringRef Class) const {
    return Mnemonics.lookup(Class);
  }
  // Whether `AttrType` is one class, not an interface or any attribute.
  bool isConcrete(StringRef AttrType) const {
    return Mnemonics.contains(AttrType) ||
           is_contained({"StringAttr", "SymbolRefAttr", "ArrayAttr", "TypeAttr",
                         "DistinctAttr", "DictionaryAttr", "DenseI32ArrayAttr",
                         "DenseI64ArrayAttr"},
                        AttrType);
  }
  std::string getTypeCheck(const Record &C);
  std::string getFieldTable(const Op &O);
  std::string getGroupTable(ArrayRef<Group> Groups, bool AreValues);
  // Expressions for the result types. `Tables` is one for a Tables.
  std::vector<std::string>
  getInferredTypes(const Op &O, StringRef Tables,
                   function_ref<std::string(unsigned)> GetOperand,
                   function_ref<std::string(unsigned)> GetField);
  std::string getInferFunction(const Op &O);
  std::string getInvariants(const Op &O);
  std::string getVerifier(const Op &O, bool WithRegions);
  std::string getFolder(const Op &O);

  // Of the types and attributes, by class.
  StringMap<std::string> Mnemonics;
  Tables T;
  std::string BuilderDefs;
};

//===----------------------------------------------------------------------===//
// Assembly formats
//===----------------------------------------------------------------------===//

// Compiles an `assemblyFormat` to the table that IR/Format.h describes.
class FormatCompiler {
public:
  FormatCompiler(const Op &O, Tables &T)
      : O(O), T(T), Lex(O.R.getValueAsString("assemblyFormat"), O.R.getLoc()),
        SeenOperandTypes(O.Operands.size()), SeenResultTypes(O.Results.size()) {
  }
  // The name of the FormatInfo.
  std::string compile();

private:
  struct Element {
    std::string Kind;
    SmallVector<StringRef, 2> Flags = {};
    unsigned Index = 0, NumThen = 0, NumElse = 0;
    std::string Types = {}, ResultTypes = {};
    StringRef Text = {};
    std::string str() const;
  };
  using Token = CIRFormatLexer::Token;

  unsigned add(Element E) {
    Elements.push_back(std::move(E));
    return Elements.size() - 1;
  }
  // Adds an element that prints a space before it unless one is implied.
  unsigned addSpaced(Element E) {
    if (EmitSpace || !LastWasPunct)
      E.Flags.push_back("SpaceBefore");
    LastWasPunct = false;
    EmitSpace = true;
    return add(std::move(E));
  }
  void parseLiteral(StringRef Text);
  void parseElement();
  void parseVariable(StringRef Name, bool Qualified, bool Keyword);
  void parseGroup();
  void parseOIList();
  void parseCustom();
  void parseType(bool Qualified);
  std::string parseTypeSource();
  Token expect(CIRFormatLexer::Kind K, const Twine &What) {
    if (Lex.peek().K != K)
      Lex.error("expected " + What);
    return Lex.next();
  }
  void addPropDict();
  std::string getTypeRules(ArrayRef<Group> Groups, const BitVector &Seen);
  std::map<std::string, TypeOrigin> getResolvers();

  const Op &O;
  Tables &T;
  CIRFormatLexer Lex;
  std::vector<Element> Elements;
  std::vector<std::string> Customs;
  bool EmitSpace = true, LastWasPunct = false;
  BitVector SeenOperandTypes, SeenResultTypes;
  bool AllOperandTypes = false, AllResultTypes = false;
  std::set<StringRef> SeenFields;
  // The position of the prop-dict, whose fields are the unseen ones.
  std::optional<unsigned> PropDict;
};
} // namespace

std::string FormatCompiler::Element::str() const {
  std::string S = "{FormatElement::" + Kind;
  std::vector<std::string> Rest = {
      Flags.empty() ? "0"
                    : join(map_range(Flags,
                                     [](StringRef F) {
                                       return "FormatElement::" + F.str();
                                     }),
                           " | "),
      utostr(Index),
      utostr(NumThen),
      utostr(NumElse),
      Types.empty() ? "{}" : Types,
      ResultTypes.empty() ? "{}" : ResultTypes,
      quote(Text)};
  static const char *const Defaults[] = {"0",  "0",  "0",   "0",
                                         "{}", "{}", "\"\""};
  while (!Rest.empty() && Rest.back() == Defaults[Rest.size() - 1])
    Rest.pop_back();
  for (const std::string &R : Rest)
    S += ", " + R;
  return S + "}";
}

void FormatCompiler::parseLiteral(StringRef Text) {
  if (Text.empty() || Text == " " || Text == "\\n") {
    if (!Text.empty())
      add({Text == " " ? "Space" : "Newline"});
    if (Text != "\\n")
      LastWasPunct = Text.empty();
    EmitSpace = false;
    return;
  }
  char C = Text.front();
  bool SpaceBefore = true;
  if (Text.size() == 1 || Text == "->")
    SpaceBefore = LastWasPunct ? !StringRef(">)}],").contains(C)
                               : !StringRef("<>(){}[],").contains(C);
  Element E{"Literal"};
  E.Text = Text;
  if (EmitSpace && SpaceBefore)
    E.Flags.push_back("SpaceBefore");
  add(std::move(E));
  EmitSpace = Text.size() != 1 || !StringRef("<({[").contains(C);
  LastWasPunct = C != '_' && !isAlpha(C);
}

void FormatCompiler::parseVariable(StringRef Name, bool Qualified,
                                   bool Keyword) {
  for (auto [Groups, Kind] :
       {std::pair(&O.Regions, "Region"), std::pair(&O.Successors, "Successor"),
        std::pair(&O.Operands, "Operand")})
    for (auto [I, G] : enumerate(*Groups))
      if (G.Name == Name) {
        addSpaced({Kind, {}, unsigned(I)});
        return;
      }
  std::optional<TypeOrigin> Origin = O.find(Name);
  if (!Origin || Origin->K != TypeOrigin::Field)
    Lex.error("unknown variable '" + Name + "'");
  const Field &F = O.Fields[Origin->Index];
  SeenFields.insert(Name);
  Element E{"Field", {}, Origin->Index};
  if (F.K == Field::Enum && (Keyword || F.IsProperty)) {
    E.Flags.push_back("Keyword");
    if (F.IsProperty)
      E.Flags.push_back("Property");
    if (F.EnumDef->isSubClassOf("BitEnumBase"))
      E.Text = F.EnumDef->getValueAsString("separator").trim();
  } else if (F.C.getName() == "SymbolNameAttr") {
    E.Flags.push_back("SymbolName");
  } else {
    if (F.K == Field::Bool)
      Lex.error("flag '" + Name + "' must anchor its group");
    if (F.ValueType)
      E.Flags.push_back("NoType");
    if (Qualified)
      E.Flags.push_back("Qualified");
  }
  addSpaced(std::move(E));
}

std::string FormatCompiler::parseTypeSource() {
  Token Tok = Lex.next();
  if (Tok.K == CIRFormatLexer::Keyword && Tok.Text == "operands") {
    AllOperandTypes = true;
    return "{TypeSource::Operands}";
  }
  if (Tok.K == CIRFormatLexer::Keyword && Tok.Text == "results") {
    AllResultTypes = true;
    return "{TypeSource::Results}";
  }
  std::optional<TypeOrigin> Origin = O.find(Tok.Text);
  if (Tok.K != CIRFormatLexer::Variable || !Origin ||
      Origin->K == TypeOrigin::Field)
    Lex.error("expected an operand or result");
  bool IsOperand = Origin->K == TypeOrigin::Operand;
  (IsOperand ? SeenOperandTypes : SeenResultTypes).set(Origin->Index);
  return (Twine("{TypeSource::") + (IsOperand ? "Operand" : "Result") + ", " +
          Twine(Origin->Index) + "}")
      .str();
}

void FormatCompiler::parseType(bool Qualified) {
  Lex.expect('(');
  Element E{"Type"};
  E.Types = parseTypeSource();
  Lex.expect(')');
  if (Qualified)
    E.Flags.push_back("Qualified");
  addSpaced(std::move(E));
}

void FormatCompiler::parseGroup() {
  unsigned Pos = add({"Optional"});
  std::optional<unsigned> Anchor;
  bool AnchorInElse = false;
  auto ParseRange = [&](bool IsElse) {
    unsigned Begin = Elements.size();
    while (!Lex.consume(')')) {
      unsigned I = Elements.size();
      // The anchor stands for a flag unless it is the whole group.
      Token Tok = Lex.peek();
      std::optional<TypeOrigin> Origin;
      if (Tok.K == CIRFormatLexer::Variable && I != Begin)
        Origin = O.find(Tok.Text);
      if (Origin && Origin->K == TypeOrigin::Field &&
          O.Fields[Origin->Index].K == Field::Bool) {
        Lex.next();
        if (!Lex.peek().is('^'))
          Lex.error("flag '" + Tok.Text + "' must anchor its group");
        SeenFields.insert(Tok.Text);
        add({"Field", {"Implied"}, Origin->Index});
      } else {
        parseElement();
      }
      if (Lex.consume('^')) {
        if (Anchor)
          Lex.error("more than one anchor");
        Anchor = I;
        AnchorInElse = IsElse;
      }
    }
    return Elements.size() - Begin;
  };
  unsigned NumThen = ParseRange(false), NumElse = 0;
  if (Lex.consume(':')) {
    Lex.expect('(');
    NumElse = ParseRange(true);
  }
  Lex.expect('?');
  if (!Anchor || AnchorInElse)
    Lex.error("expected an anchor in the first part of the group");
  Elements[Pos].Index = *Anchor;
  Elements[Pos].NumThen = NumThen;
  Elements[Pos].NumElse = NumElse;
}

void FormatCompiler::parseOIList() {
  Lex.expect('(');
  unsigned Pos = add({"OIList"});
  do {
    unsigned Clause = add({"Clause"});
    Token Name = expect(CIRFormatLexer::Literal, "a literal");
    parseLiteral(Name.Text);
    Token Var = expect(CIRFormatLexer::Variable, "a flag");
    std::optional<TypeOrigin> Origin = O.find(Var.Text);
    if (!Origin || Origin->K != TypeOrigin::Field ||
        O.Fields[Origin->Index].K != Field::Bool)
      Lex.error("only flags are supported in an oilist");
    SeenFields.insert(Var.Text);
    Elements[Clause].Index = add({"Field", {"Implied"}, Origin->Index});
    Elements[Clause].NumThen = 2;
  } while (Lex.peek().is('|') && (Lex.next(), true));
  Lex.expect(')');
  Elements[Pos].NumThen = Elements.size() - Pos - 1;
}

void FormatCompiler::parseCustom() {
  Lex.expect('<');
  StringRef Name = expect(CIRFormatLexer::Keyword, "a name").Text;
  Lex.expect('>');
  Lex.expect('(');
  std::string PrintArgs, ParseArgs, Before, After;
  std::string First; // How to tell whether a field parameter is present.
  std::map<unsigned, std::string> OperandGroups;
  do {
    bool IsRef = false, IsType = false;
    if (Lex.peek().K == CIRFormatLexer::Keyword && Lex.peek().Text == "ref") {
      IsRef = true;
      Lex.next();
      Lex.expect('(');
    }
    if (Lex.peek().K == CIRFormatLexer::Keyword) {
      if (Lex.next().Text != "type")
        Lex.error("unsupported directive in custom");
      IsType = true;
      Lex.expect('(');
    }
    StringRef Var = expect(CIRFormatLexer::Variable, "a variable").Text;
    if (IsType)
      Lex.expect(')');
    if (IsRef)
      Lex.expect(')');

    std::string Print, Parse;
    std::optional<TypeOrigin> Origin = O.find(Var);
    std::string Local = Var.str();
    if (Origin && Origin->K == TypeOrigin::Field) {
      const Field &F = O.Fields[Origin->Index];
      SeenFields.insert(Var);
      bool IsNode = F.K == Field::Node;
      Print = "op." + F.get() + (IsNode ? "Attr()" : "()");
      Before +=
          "  " + (IsNode ? F.AttrType : F.getOptionalType()) + " " + Local +
          (F.Default.empty() ? "{}" : " = " + dropNamespace(F.Default)) + ";\n";
      After += "  state.result.set" + std::string(IsNode ? "Node" : "") +
               "Field(" + O.getFieldPos(Origin->Index) + ", " + Local + ");\n";
      if (!IsNode)
        After = replaceAll(std::move(After), ", " + Local + ")",
                           ", uint64_t(" + Local + "))");
      Parse = Local;
      if (First.empty())
        First = "  return op.getInfo().fields[" + utostr(Origin->Index) +
                "].isPresent(op.getFieldValue(" + O.getFieldPos(Origin->Index) +
                "));\n";
    } else if (Origin) {
      bool IsOperand = Origin->K == TypeOrigin::Operand;
      const Group &G = (IsOperand ? O.Operands : O.Results)[Origin->Index];
      std::string At = "[" + utostr(Origin->Index) + "]";
      Print = "op." + G.get() + "()";
      if (IsType) {
        Print += G.A == Arity::Variadic ? ".getTypes(op)" : ".getType(op)";
        Parse = (IsOperand ? "state.operandTypes" : "state.resultTypes") + At;
        if (!IsRef)
          (IsOperand ? SeenOperandTypes : SeenResultTypes).set(Origin->Index);
      } else {
        Parse = "state.operands" + At;
        if (!IsRef)
          Before +=
              "  state.operandLocs" + At + " = parser.getCurrentLocation();\n";
      }
      if (!G.SegmentField.empty()) {
        Local += IsType ? "Types" : "";
        Before +=
            Twine("  SmallVector<SmallVector<" +
                  Twine(IsType ? "Type" : "OpAsmParser::UnresolvedOperand") +
                  ">> " + Local + ";\n")
                .str();
        if (IsType)
          After += "  for (ArrayRef<Type> group : " + Local +
                   ")\n    append_range(" + Parse + ", group);\n";
        else
          After += "  state.setOperandGroups(" + utostr(Origin->Index) + ", " +
                   utostr(O.find(G.SegmentField)->Index) + ", " + Local +
                   ");\n";
        Parse = Local;
      } else if (G.isSingle()) {
        Parse += "[0]";
      }
    } else {
      for (auto [Groups, Member] : {std::pair(&O.Regions, "regions"),
                                    std::pair(&O.Successors, "successors")})
        for (auto [I, G] : enumerate(*Groups)) {
          if (G.Name != Var)
            continue;
          Print = "op." + G.get() + "()";
          Parse = "state." + std::string(Member) + "[" + utostr(I) + "]";
          if (G.isSingle())
            Parse = (Groups == &O.Regions ? "*" : "") + Parse + "[0]";
        }
      if (Print.empty())
        Lex.error("unknown variable '" + Var + "'");
    }
    PrintArgs += ", " + Print;
    ParseArgs += ", " + Parse;
  } while (Lex.consume(','));
  Lex.expect(')');

  std::string PrintFn =
      T.function("void", "printCustom", "OpAsmPrinter &p, Operation o",
                 ("  " + O.Class + " op(o);\n  print" + Name + "(p, op" +
                  PrintArgs + ");\n")
                     .str());
  std::string ParseFn = T.function(
      "OptionalParseResult", "parseCustom",
      "OpAsmParser &parser, FormatParseState &state",
      (Before + "  OptionalParseResult r = parse" + Name + "(parser" +
       ParseArgs + ");\n  if (!r.has_value() || failed(*r))\n    return r;\n" +
       After + "  return success();\n")
          .str());
  std::string PresentFn = First.empty() ? "nullptr"
                                        : T.function("bool", "isCustomPresent",
                                                     "Operation op", First);
  Element E{"Custom", {}, unsigned(Customs.size())};
  Customs.push_back("{" + PrintFn + ", " + ParseFn + ", " + PresentFn + "}");
  addSpaced(std::move(E));
}

void FormatCompiler::parseElement() {
  Token Tok = Lex.next();
  if (Tok.K == CIRFormatLexer::Literal)
    return parseLiteral(Tok.Text);
  if (Tok.K == CIRFormatLexer::Variable)
    return parseVariable(Tok.Text, false, false);
  if (Tok.is('('))
    return parseGroup();
  if (Tok.K != CIRFormatLexer::Keyword)
    Lex.error("unexpected token");
  if (Tok.Text == "attr-dict") {
    LastWasPunct = false;
    add({"AttrDict"});
  } else if (Tok.Text == "prop-dict") {
    LastWasPunct = false;
    PropDict = add({"PropDict"});
  } else if (Tok.Text == "operands") {
    addSpaced({"Operands"});
  } else if (Tok.Text == "type") {
    parseType(false);
  } else if (Tok.Text == "functional-type") {
    Lex.expect('(');
    Element E{"FunctionalType"};
    E.Types = parseTypeSource();
    Lex.expect(',');
    E.ResultTypes = parseTypeSource();
    Lex.expect(')');
    addSpaced(std::move(E));
  } else if (Tok.Text == "qualified") {
    Lex.expect('(');
    if (Lex.peek().K == CIRFormatLexer::Variable) {
      parseVariable(Lex.next().Text, true, false);
    } else {
      if (Lex.next().Text != "type")
        Lex.error("expected a type or variable");
      parseType(true);
    }
    Lex.expect(')');
  } else if (Tok.Text == "enum") {
    Lex.expect('(');
    parseVariable(expect(CIRFormatLexer::Variable, "a variable").Text, false,
                  true);
    Lex.expect(')');
  } else if (Tok.Text == "custom") {
    parseCustom();
  } else if (Tok.Text == "oilist") {
    parseOIList();
  } else {
    Lex.error("unknown directive '" + Tok.Text + "'");
  }
}

void FormatCompiler::addPropDict() {
  std::vector<Element> Entries;
  for (auto [I, F] : enumerate(O.Fields)) {
    if (SeenFields.count(F.Name))
      continue;
    Element E{"Field", {}, unsigned(I)};
    if (F.K == Field::Enum) {
      E.Flags.push_back("Keyword");
      if (F.EnumDef->isSubClassOf("BitEnumBase"))
        E.Text = ",";
    } else if (F.K != Field::Bool && F.ValueType) {
      E.Flags.push_back("NoType");
    }
    Entries.push_back(std::move(E));
  }
  Elements[*PropDict].NumThen = Entries.size();
  // Anchors are positions in the table.
  for (Element &E : Elements)
    if ((E.Kind == "Optional" || E.Kind == "Clause") && E.Index > *PropDict)
      E.Index += Entries.size();
  Elements.insert(Elements.begin() + *PropDict + 1, Entries.begin(),
                  Entries.end());
}

// The types that follow from others the format spells, by name.
std::map<std::string, TypeOrigin> FormatCompiler::getResolvers() {
  std::map<std::string, TypeOrigin> Result;
  auto FindSeen = [&](StringRef Name) -> std::optional<TypeOrigin> {
    std::optional<TypeOrigin> Origin = O.find(Name);
    if (!Origin)
      return std::nullopt;
    bool Seen =
        Origin->K == TypeOrigin::Operand  ? SeenOperandTypes.test(Origin->Index)
        : Origin->K == TypeOrigin::Result ? SeenResultTypes.test(Origin->Index)
                                          : SeenFields.count(Name) != 0;
    return Seen ? Origin : std::nullopt;
  };
  for (const Record *Trait : O.Traits) {
    bool WithResults =
        getString(*Trait, "trait") == "SameOperandsAndResultType";
    if (Trait->isSubClassOf("AllTypesMatch")) {
      std::vector<StringRef> Values = Trait->getValueAsListOfStrings("values");
      for (StringRef V : Values)
        if (std::optional<TypeOrigin> Origin = FindSeen(V))
          for (StringRef Other : Values)
            if (Other != V)
              Result[Other.str()] = *Origin;
    } else if (WithResults ||
               getString(*Trait, "trait") == "SameTypeOperands") {
      TypeOrigin Origin;
      if (int I = SeenOperandTypes.find_first(); I != -1)
        Origin = {TypeOrigin::Operand, unsigned(I)};
      else if (int I = SeenResultTypes.find_first(); WithResults && I != -1)
        Origin = {TypeOrigin::Result, unsigned(I)};
      else
        continue;
      for (auto [I, G] : enumerate(O.Operands))
        if (!SeenOperandTypes.test(I))
          Result[G.Name.str()] = Origin;
      if (WithResults)
        for (auto [I, G] : enumerate(O.Results))
          if (!SeenResultTypes.test(I))
            Result[G.Name.str()] = Origin;
    } else if (Trait->isSubClassOf("TypesMatchWith")) {
      if (std::optional<TypeOrigin> Origin =
              FindSeen(Trait->getValueAsString("lhs"))) {
        Origin->Transform = Trait->getValueAsString("transformer");
        Result[Trait->getValueAsString("rhs").str()] = *Origin;
      }
    }
  }
  return Result;
}

static std::string getTransformFunction(Tables &T, StringRef Transform) {
  return T.function(
      "Type", "transformType", "Type type",
      "  return " +
          replaceAll(replaceAll(Transform.str(), "$_self", "type"), "$_ctxt",
                     "type.getContext()") +
          ";\n");
}
static std::string getBuildFunction(Tables &T, const Group &G) {
  return T.function("Type", "buildType", "Context *ctx",
                    "  return " +
                        replaceAll(getString(G.C, "builderCall").str(),
                                   "$_builder", "Builder(ctx)") +
                        ";\n");
}

std::string FormatCompiler::getTypeRules(ArrayRef<Group> Groups,
                                         const BitVector &Seen) {
  std::map<std::string, TypeOrigin> Resolvers = getResolvers();
  std::vector<std::string> Rules;
  for (auto [I, G] : enumerate(Groups)) {
    if (Seen.test(I)) {
      Rules.push_back("{TypeRule::Parsed}");
      continue;
    }
    auto It = Resolvers.find(G.Name.str());
    if (It == Resolvers.end()) {
      if (getString(G.C, "builderCall").empty())
        PrintFatalError(O.R.getLoc(), "the assembly format does not determine "
                                      "the type of '" +
                                          G.Name + "'");
      Rules.push_back("{TypeRule::Built, 0, " + getBuildFunction(T, G) + "}");
      continue;
    }
    const TypeOrigin &Origin = It->second;
    std::string Rule = "{TypeRule::";
    Rule += Origin.K == TypeOrigin::Operand  ? "FromOperand"
            : Origin.K == TypeOrigin::Result ? "FromResult"
                                             : "FromField";
    Rule += ", " + utostr(Origin.Index);
    if (!Origin.Transform.empty())
      Rule += ", nullptr, " + getTransformFunction(T, Origin.Transform);
    Rules.push_back(Rule + "}");
  }
  return T.array("TypeRule", "typeRules", Rules);
}

std::string FormatCompiler::compile() {
  while (Lex.peek().K != CIRFormatLexer::End)
    parseElement();
  if (PropDict)
    addPropDict();
  std::vector<std::string> Lines;
  for (const Element &E : Elements)
    Lines.push_back(E.str());
  std::string OperandRules =
      AllOperandTypes ? "{}" : getTypeRules(O.Operands, SeenOperandTypes);
  std::string ResultRules =
      AllResultTypes ? "{}" : getTypeRules(O.Results, SeenResultTypes);
  return T.object("FormatInfo", "format",
                  T.array("FormatElement", "elements", Lines) + ", " +
                      T.array("CustomDirective", "customs", Customs) + ", " +
                      OperandRules + ", " + ResultRules);
}

//===----------------------------------------------------------------------===//
// Constraints and tables of an op
//===----------------------------------------------------------------------===//

OpEmitter::OpEmitter(const RecordKeeper &RK, const Interfaces &Is) {
  for (const Record *R : RK.getAllDerivedDefinitions("Op"))
    Ops.emplace_back(*R, Is);
  for (const char *Class : {"TypeDef", "AttrDef"})
    for (const Record *R : RK.getAllDerivedDefinitions(Class))
      if (StringRef Mnemonic = getString(*R, "mnemonic"); !Mnemonic.empty())
        Mnemonics[dropNamespace(getString(*R, "cppType"))] = Mnemonic.str();
}

std::string OpEmitter::getTypeCheck(const Record &C) {
  if (acceptsAnything(C))
    return "nullptr";
  return T.function("bool", "isType", "Type type",
                    "  return " + getConstraintCondition(C, "type") + ";\n");
}

std::string OpEmitter::getFieldTable(const Op &O) {
  std::vector<std::string> Lines;
  for (auto [I, F] : enumerate(O.Fields)) {
    static const char *const Kinds[] = {"Bool", "Int", "Enum", "F64", "Node"};
    std::string Init = "0", Check = "nullptr", Width = "0";
    if (!F.Default.empty())
      Init = F.K == Field::Bool   ? "0"
             : F.K == Field::Enum ? "uint64_t(" + dropNamespace(F.Default) + ")"
                                  : F.Default;
    else if (F.K != Field::Node)
      Init = "FieldInfo::Absent";
    if (F.K == Field::Node) {
      std::string Cond = getConstraintCondition(F.C, "attr");
      if (StringRef(Cond).trim("()") != "true")
        Check = T.function("bool", "isAttr", "uint64_t value",
                           "  Attribute attr = detail::getFieldAttr(value);\n"
                           "  return " +
                               Cond + ";\n");
    } else if (F.K == Field::Int) {
      if (F.ValueType->getValue("bitwidth"))
        Width = utostr(F.ValueType->getValueAsInt("bitwidth"));
      const Record *Confined = &F.C;
      while (!Confined->isSubClassOf("ConfinedAttr") &&
             getDef(*Confined, "baseAttr"))
        Confined = getDef(*Confined, "baseAttr");
      if (Confined->isSubClassOf("ConfinedAttr")) {
        std::string Cond;
        for (const Record *C :
             Confined->getValueAsListOfDefs("attrConstraints"))
          Cond += (Cond.empty() ? "" : " && ") +
                  getConstraintCondition(*C, "$_self");
        std::string Self = "::llvm::cast<::cir::IntegerAttr>($_self)";
        Cond =
            replaceAll(std::move(Cond), Self + ".getValue()",
                       "APInt(" + (Width == "0" ? "64" : Width) + ", value)");
        Cond =
            replaceAll(std::move(Cond), Self + ".getInt()", "int64_t(value)");
        if (StringRef(Cond).contains("$_self"))
          PrintFatalError(O.R.getLoc(),
                          "unsupported constraint of '" + F.Name + "'");
        Check = T.function("bool", "isInt", "uint64_t value",
                           "  return " + Cond + ";\n");
      }
    }
    std::string Line =
        ("{" + quote(F.Name) + ", " + O.getFieldPos(I) +
         ", FieldInfo::" + Kinds[F.K] + ", " + (F.Optional ? "true" : "false") +
         ", " + Init + ", " + Check + ", " + quote(getConstraintSummary(F.C)));
    std::string Mnemonic = getMnemonic(F.AttrType);
    if (F.K == Field::Enum)
      Line += ", 0, 0, &" + F.EnumDef->getValueAsString("className").str() +
              "Info, " + quote(Mnemonic);
    else if (F.K == Field::Int)
      Line += ", " + Width;
    else if (F.K == Field::Node && isConcrete(F.AttrType))
      Line +=
          ", 0, 0, nullptr, " + quote(Mnemonic) + ", &" + F.AttrType + "::info";
    Lines.push_back(Line + "}");
  }
  if (O.HasOperandSegments)
    Lines.push_back(
        "{\"operandSegmentSizes\", {" + utostr(O.SegmentsOffset) +
        ", 32, false}, FieldInfo::Segments, false, 0, nullptr, \"\"}");
  return T.array("FieldInfo", "fields", Lines);
}

std::string OpEmitter::getGroupTable(ArrayRef<Group> Groups, bool AreValues) {
  std::vector<std::string> Lines;
  for (const Group &G : Groups) {
    static const char *const Kinds[] = {"Single", "Optional", "Variadic"};
    std::string Line =
        ("{" + quote(G.Name) + ", ValueInfo::" + Kinds[unsigned(G.A)] + ", ");
    // The constraint that a variadic value reports is that of the group.
    std::string Summary = getConstraintSummary(G.C).str();
    if (AreValues) {
      if (G.A == Arity::Variadic)
        Summary = "variadic of " + Summary;
      Line += getTypeCheck(G.C) + ", " + quote(Summary);
      std::string Mnemonic = getMnemonic(G.Type);
      if (G.isSingle() && !Mnemonic.empty())
        Line += ", " + quote(Mnemonic);
    } else {
      Line += "nullptr, " + quote(Summary);
      if (!acceptsAnything(G.C))
        Line += ", \"\", " +
                T.function("bool", "isRegion", "Region region",
                           "  return " + getConstraintCondition(G.C, "region") +
                               ";\n");
    }
    Lines.push_back(Line + "}");
  }
  return T.array("ValueInfo", "values", Lines);
}

std::vector<std::string>
OpEmitter::getInferredTypes(const Op &O, StringRef Tables,
                            function_ref<std::string(unsigned)> GetOperand,
                            function_ref<std::string(unsigned)> GetField) {
  std::vector<std::string> Types;
  for (auto [I, Origin] : enumerate(O.Inferred)) {
    std::string Source;
    switch (Origin.K) {
    case TypeOrigin::Builder:
      Types.push_back(getBuildFunction(T, O.Results[I]) + "(" + Tables.str() +
                      ".getContext())");
      continue;
    case TypeOrigin::Operand:
      for (const Group &G : ArrayRef(O.Operands).take_front(Origin.Index + 1))
        if (!G.isSingle())
          PrintFatalError(O.R.getLoc(), "unsupported type inference");
      Source = GetOperand(Origin.Index) + ".getType(" + Tables.str() + ")";
      break;
    case TypeOrigin::Result:
      Source = Types[Origin.Index];
      break;
    case TypeOrigin::Field:
      Source = GetField(Origin.Index) + ".getType()";
      break;
    case TypeOrigin::None:
      llvm_unreachable("not inferred");
    }
    Types.push_back(Origin.Transform.empty()
                        ? Source
                        : getTransformFunction(T, Origin.Transform) + "(" +
                              Source + ")");
  }
  return Types;
}

std::string OpEmitter::getInferFunction(const Op &O) {
  if (O.Inferred.empty())
    return "nullptr";
  std::string Body;
  for (auto [I, Type] : enumerate(getInferredTypes(
           O, "t", [](unsigned I) { return "operands[" + utostr(I) + "]"; },
           [&](unsigned I) {
             return "detail::getNodeField<" + O.Fields[I].AttrType +
                    ">(t, fieldData, " + O.getFieldPos(I) + ")";
           })))
    Body += "  types[" + utostr(I) + "] = " + Type + ";\n";
  return T.function("void", "inferTypes",
                    "const Tables &t, ArrayRef<Value> operands, const uint64_t "
                    "*fieldData, Type *types",
                    Body);
}

// Replaces `$name` by the accessor of the operand, result or field.
static std::string substituteAccessors(const Op &O, StringRef Str) {
  std::string Result;
  while (true) {
    size_t Pos = Str.find('$');
    Result += Str.take_front(Pos);
    if (Pos == StringRef::npos)
      return Result;
    Str = Str.drop_front(Pos + 1);
    StringRef Name =
        Str.take_while([](char C) { return isAlnum(C) || C == '_'; });
    Str = Str.drop_front(Name.size());
    if (Name == "_op")
      Result += "o";
    else if (std::optional<TypeOrigin> From = O.find(Name)) {
      Result += "op.get" + upperCamel(Name) + "()";
      // The type of a value is in the tables.
      if (From->K != TypeOrigin::Field && Str.consume_front(".getType()"))
        Result += ".getType(op)";
    } else
      PrintFatalError(O.R.getLoc(), "unknown '$" + Name + "' in a predicate");
  }
}

std::string OpEmitter::getInvariants(const Op &O) {
  std::string Body;
  for (auto [I, G] : enumerate(O.Operands))
    if (!G.SegmentField.empty())
      Body += "  if (failed(detail::verifyOperandGroups(op, " + utostr(I) +
              ", " + utostr(O.find(G.SegmentField)->Index) +
              ")))\n    return failure();\n";
  for (const Record *Trait : O.Traits)
    if (Trait->isSubClassOf("PredOpTrait"))
      Body +=
          "  if (!(" +
          substituteAccessors(O, CIRPredicateBuilder().build(
                                     *Trait->getValueAsDef("predicate"))) +
          "))\n    return op.emitOpError(" +
          quote(("failed to verify that " + Trait->getValueAsString("summary"))
                    .str()) +
          ");\n";
  if (Body.empty())
    return "nullptr";
  return T.function("LogicalResult", "verifyInvariants", "Operation o",
                    "  " + O.Class + " op(o);\n" + Body +
                        "  return success();\n");
}

std::string OpEmitter::getVerifier(const Op &O, bool WithRegions) {
  std::vector<std::string> Calls;
  for (const Interface *I : O.Implements) {
    StringRef Code = getString(I->R, "verify");
    if (Code.empty() || getBit(I->R, "verifyWithRegions") != WithRegions)
      continue;
    Calls.push_back(
        T.function("LogicalResult", "verify" + I->Name, "Operation o",
                   "  " + I->Name + " op(o);\n  " +
                       replaceAll(Code.str(), "$_op", "op") + "\n") +
        "(op)");
  }
  if (WithRegions && !O.Inferred.empty())
    Calls.push_back("detail::verifyInferredTypes(op)");
  if (getBit(O.R, WithRegions ? "hasRegionVerifier" : "hasVerifier"))
    Calls.push_back(O.Class + "(op)" +
                    (WithRegions ? ".verifyRegions()" : ".verify()"));
  if (Calls.empty())
    return "nullptr";
  std::string Body;
  for (const std::string &Call : ArrayRef(Calls).drop_back())
    Body += "  if (failed(" + Call + "))\n    return failure();\n";
  return T.function("LogicalResult", "verifyOp", "Operation op",
                    Body + "  return " + Calls.back() + ";\n");
}

static bool hasSingleResultFold(const Op &O) {
  return O.Results.size() == 1 && O.Results[0].isSingle();
}

std::string OpEmitter::getFolder(const Op &O) {
  if (!getBit(O.R, "hasFolder"))
    return "nullptr";
  std::string Call = O.Class + "(op).fold(" + O.Class +
                     "::FoldAdaptor(operands, " + O.Class + "(op))";
  return T.function("LogicalResult", "foldOp",
                    "Operation op, ArrayRef<Attribute> operands, "
                    "SmallVectorImpl<OpFoldResult> &results",
                    hasSingleResultFold(O)
                        ? "  return detail::addFoldResult(op, " + Call +
                              "), results);\n"
                        : "  return " + Call + ", results);\n");
}

//===----------------------------------------------------------------------===//
// Class declarations
//===----------------------------------------------------------------------===//

void OpEmitter::emitField(const Op &O, unsigned Index, raw_ostream &OS) {
  const Field &F = O.Fields[Index];
  std::string Get = F.get(), Set = "set" + upperCamel(F.Name);
  std::string Type = F.getOptionalType(), I = O.getFieldPos(Index);
  if (F.K == Field::F64) {
    if (!F.Optional)
      PrintFatalError(O.R.getLoc(), "unsupported field '" + F.Name + "'");
    OS << "  " << Type << " " << Get
       << "() { return detail::getFieldDouble(Operation::getFieldValue(" << I
       << ")); }\n"
       << "  void " << Set << "(" << Type << " v) { Operation::setFieldValue("
       << I << ", detail::getDoubleField(v)); }\n";
    return;
  }
  if (F.K != Field::Node) {
    StringRef Optional = F.Optional ? "Optional" : "";
    OS << "  " << Type << " " << Get << "() { return Operation::get" << Optional
       << "Field<" << F.Type << ">(" << I << "); }\n"
       << "  void " << Set << "(" << Type << " v) { Operation::set" << Optional
       << "Field(" << I << ", v); }\n";
    // Some enum attributes have methods of their own.
    if (F.K != Field::Enum || F.IsProperty)
      return;
    const Record *Attr = &F.C;
    while (const Record *Base = getDef(*Attr, "baseAttr"))
      Attr = Base;
    if (getString(*Attr, "extraClassDeclaration").empty())
      return;
    OS << "  " << F.AttrType << " " << Get << "Attr() {\n";
    if (F.Optional)
      OS << "    auto v = " << Get << "();\n    return v ? " << F.AttrType
         << "::get(getContext(), *v) : " << F.AttrType << "();\n";
    else
      OS << "    return " << F.AttrType << "::get(getContext(), " << Get
         << "());\n";
    OS << "  }\n";
    return;
  }

  OS << "  " << F.AttrType << " " << Get
     << "Attr() { return Operation::getNodeField<" << F.AttrType << ">(" << I
     << "); }\n"
     << "  void " << Set << "Attr(" << F.AttrType
     << " v) { Operation::setNodeField(" << I << ", v); }\n";
  std::string Convert =
      F.Type == F.AttrType
          ? "attr"
          : dropNamespace(replaceAll(
                [&] {
                  const Record *Base = &F.C;
                  while (const Record *B = getDef(*Base, "baseAttr"))
                    Base = B;
                  return getString(*Base, "convertFromStorage").str();
                }(),
                "$_self", "attr"));
  if (F.Optional)
    OS << "  " << Type << " " << Get << "() {\n    " << F.AttrType
       << " attr = " << Get << "Attr();\n    return attr ? " << Type << "("
       << Convert << ") : std::nullopt;\n  }\n"
       << "  Attribute remove" << upperCamel(F.Name) << "Attr() {\n    "
       << F.AttrType << " attr = " << Get << "Attr();\n    " << Set
       << "Attr({});\n    return attr;\n  }\n";
  else if (F.Type == F.AttrType)
    OS << "  " << Type << " " << Get << "() { return " << Get << "Attr(); }\n";
  else
    OS << "  " << Type << " " << Get << "() { return "
       << replaceAll(Convert, "attr", Get + "Attr()") << "; }\n";
  if (F.isText()) {
    OS << "  void " << Set << "(" << Type << " v) { " << Set << "Attr(";
    if (F.Optional)
      OS << "v ? " << F.AttrType << "::get(getContext(), *v) : " << F.AttrType
         << "()";
    else
      OS << F.AttrType << "::get(getContext(), v)";
    OS << "); }\n";
  } else if (F.Type == F.AttrType) {
    OS << "  void " << Set << "(" << F.Type << " v) { " << Set
       << "Attr(v); }\n";
  } else {
    // A type or an array.
    OS << "  void " << Set << "(" << F.Type << " v) { " << Set << "Attr("
       << F.AttrType << "::get("
       << (F.AttrType == "TypeAttr" ? "" : "getContext(), ") << "v)); }\n";
  }
}

void OpEmitter::emitAccessors(const Op &O, raw_ostream &OS) {
  bool SeenVariable = false;
  for (auto [I, G] : enumerate(O.Operands)) {
    bool IsLast = I + 1 == O.Operands.size();
    std::string Value =
        G.Type == "Type" ? "Value" : "TypedValue<" + G.Type + ">";
    std::string Group = "detail::getOperandGroup(*this, " + utostr(I) + ")";
    if (!SeenVariable && IsLast)
      Group = "getOperands().drop_front(" + utostr(I) + ")";
    switch (G.A) {
    case Arity::Single: {
      std::string Index = utostr(I);
      if (SeenVariable && !O.HasOperandSegments)
        Index = "getNumOperands() - " + utostr(O.Operands.size() - I);
      else if (SeenVariable)
        Index = Group + ".getBeginOperandIndex()";
      OS << "  " << Value << " " << G.get() << "() { return " << Value
         << "(Operation::getOperand(" << Index << ")); }\n"
         << "  OpOperand &" << G.get()
         << "Mutable() { return Operation::getOpOperand(" << Index << "); }\n";
      continue;
    }
    case Arity::Optional:
      OS << "  " << Value << " " << G.get()
         << "() {\n    auto group = " << Group
         << ";\n    return group.empty() ? " << Value << "() : " << Value
         << "(group[0]);\n  }\n";
      break;
    case Arity::Variadic:
      if (G.SegmentField.empty())
        OS << "  OperandRange " << G.get() << "() { return " << Group
           << "; }\n";
      else
        OS << "  OperandRangeRange " << G.get() << "() { return " << Group
           << ".split(get" << upperCamel(G.SegmentField) << "Attr()); }\n";
      break;
    }
    std::string Mutable =
        "detail::getMutableOperandGroup(*this, " + utostr(I) + ")";
    if (G.SegmentField.empty())
      OS << "  MutableOperandRange " << G.get() << "Mutable() { return "
         << Mutable << "; }\n";
    else
      OS << "  MutableOperandRangeRange " << G.get() << "Mutable() { return {"
         << Mutable << ", " << O.find(G.SegmentField)->Index << "}; }\n";
    SeenVariable = true;
  }
  for (auto [I, G] : enumerate(O.Results)) {
    std::string Value =
        G.Type == "Type" ? "Value" : "TypedValue<" + G.Type + ">";
    if (G.isSingle())
      OS << "  " << Value << " " << G.get() << "() { return " << Value
         << "(Operation::getResult(" << I << ")); }\n";
    else if (G.A == Arity::Optional)
      OS << "  " << Value << " " << G.get()
         << "() { return getNumResults() == " << I << " ? " << Value
         << "() : " << Value << "(Operation::getResult(" << I << ")); }\n";
    else
      OS << "  ResultRange " << G.get()
         << "() { return getResults().drop_front(" << I << "); }\n";
    if (O.Results.size() == 1 && G.isSingle()) {
      if (G.Name != "result")
        OS << "  " << Value << " getResult() { return " << G.get() << "(); }\n";
      // An op may define what its type is.
      if (!StringRef(getString(O.R, "extraClassDeclaration"))
               .contains("Type getType()"))
        OS << "  " << G.Type << " getType() { return " << G.get()
           << "().getType(*this); }\n";
      OS << "  operator " << Value << "() const { return " << Value
         << "(Operation::getResult(0)); }\n";
    }
  }
  for (auto [I, G] : enumerate(O.Regions)) {
    if (G.isSingle())
      OS << "  Region " << G.get() << "() { return Operation::getRegion(" << I
         << "); }\n";
    else
      OS << "  RegionRange " << G.get()
         << "() { return Operation::getRegions().drop_front(" << I << "); }\n";
  }
  for (auto [I, G] : enumerate(O.Successors)) {
    if (G.isSingle())
      OS << "  Block " << G.get() << "() { return Operation::getSuccessor(" << I
         << "); }\n";
    // The accessor of a group that has them all is inherited.
    else if (G.Name != "successors" || I)
      OS << "  SuccessorRange " << G.get()
         << "() { return getSuccessors().drop_front(" << I << "); }\n";
  }
  for (unsigned I = 0, E = O.Fields.size(); I != E; ++I)
    emitField(O, I, OS);
}

void OpEmitter::emitFoldAdaptor(const Op &O, raw_ostream &OS) {
  OS << "  // The constant operands, null if not constant, and the fields.\n"
        "  class FoldAdaptor {\n"
        "    ArrayRef<Attribute> operands;\n    Operation op;\n\n"
        "  public:\n    FoldAdaptor(ArrayRef<Attribute> operands, "
     << O.Class
     << " op)\n        : operands(operands), op(op) {}\n"
        "    ArrayRef<Attribute> getOperands() { return operands; }\n";
  for (auto [I, G] : enumerate(O.Operands)) {
    if (G.isSingle() && !O.HasOperandSegments)
      OS << "    Attribute " << G.get() << "() { return operands[" << I
         << "]; }\n";
    else if (G.A == Arity::Variadic && I + 1 == O.Operands.size() &&
             !O.HasOperandSegments)
      OS << "    ArrayRef<Attribute> " << G.get()
         << "() { return operands.drop_front(" << I << "); }\n";
  }
  for (const Field &F : O.Fields)
    OS << "    auto " << F.get() << "() { return " << O.Class << "(op)."
       << F.get() << "(); }\n";
  OS << "  };\n";
}

static std::string getMethodParams(const Record &Method, bool WithNames,
                                   bool WithTypes) {
  const DagInit *D = Method.getValueAsDag("arguments");
  std::vector<std::string> Params;
  for (unsigned I = 0, E = D->getNumArgs(); I != E; ++I) {
    std::string Type =
        dropNamespace(cast<StringInit>(D->getArg(I))->getValue());
    if (!WithTypes)
      Type.clear();
    else if (WithNames && Type.back() != '&' && Type.back() != '*')
      Type += " ";
    Params.push_back(Type + (WithNames ? D->getArgNameStr(I).str() : ""));
  }
  return "(" + join(Params, ", ") + ")";
}
static std::string getMethodType(const Record &Method) {
  std::string Type = dropNamespace(getString(Method, "returnType"));
  return StringRef("&*").contains(Type.back()) ? Type : Type + " ";
}

void OpEmitter::emitInterfaceMethods(const Op &O, raw_ostream &OS) {
  StringSet<> Accessors;
  for (const std::vector<Group> *Groups :
       {&O.Operands, &O.Results, &O.Regions, &O.Successors})
    for (const Group &G : *Groups)
      Accessors.insert(G.get());
  for (const Field &F : O.Fields)
    for (const char *Prefix : {"get", "set", "remove"}) {
      Accessors.insert(Prefix + upperCamel(F.Name));
      Accessors.insert(Prefix + upperCamel(F.Name) + "Attr");
    }
  for (const Record *Trait : O.Traits) {
    if (!Trait->isSubClassOf("DeclareInterfaceMethods"))
      continue;
    std::vector<StringRef> Always =
        Trait->getValueAsListOfStrings("alwaysOverriddenMethods");
    for (const Record *M : Trait->getValueAsListOfDefs("methods")) {
      StringRef Name = M->getValueAsString("name");
      if (!getString(*M, "body").empty() ||
          (!getString(*M, "defaultBody").empty() &&
           !is_contained(Always, Name)))
        continue;
      if (Accessors.contains(Name))
        continue;
      OS << "  " << getMethodType(*M) << Name << getMethodParams(*M, true, true)
         << ";\n";
    }
  }
}

namespace {
struct Param {
  std::string Type, Name, Default;
};
} // namespace

static std::string getParams(ArrayRef<Param> Params, bool WithDefaults) {
  std::string S;
  for (const Param &P : Params) {
    S += ", " + P.Type + (StringRef("&*").contains(P.Type.back()) ? "" : " ") +
         P.Name;
    if (WithDefaults && !P.Default.empty())
      S += " = " + P.Default;
  }
  return S;
}

void OpEmitter::emitBuilders(const Op &O, raw_ostream &Decls) {
  // An empty body is defined elsewhere.
  auto Emit = [&](ArrayRef<Param> Params, StringRef Body) {
    Decls << "  static " << O.Class
          << " create(OpBuilder &builder, Location loc"
          << getParams(Params, true) << ");\n";
    if (!Body.empty())
      BuilderDefs += O.Class + " " + O.Class +
                     "::create(OpBuilder &builder, Location loc" +
                     getParams(Params, false) + ") {\n" + Body.str() + "}\n";
  };

  if (const RecordVal *V = O.R.getValue("builders");
      V && isa<ListInit>(V->getValue()))
    for (const Record *B : O.R.getValueAsListOfDefs("builders")) {
      const DagInit *D = B->getValueAsDag("dagParams");
      std::vector<Param> Params;
      for (unsigned I = 0, E = D->getNumArgs(); I != E; ++I) {
        Param P;
        P.Name = D->getArgNameStr(I).str();
        if (const auto *S = dyn_cast<StringInit>(D->getArg(I))) {
          P.Type = dropNamespace(S->getValue());
        } else {
          const Record *Arg = cast<DefInit>(D->getArg(I))->getDef();
          P.Type = dropNamespace(getString(*Arg, "type"));
          P.Default = dropNamespace(getString(*Arg, "defaultValue"));
        }
        Params.push_back(std::move(P));
      }
      std::string Body;
      if (StringRef Code = getString(*B, "body"); !Code.empty())
        Body = "  " +
               replaceAll(replaceAll(Code.str(), "$_builder", "builder"),
                          "$_loc", "loc") +
               "\n";
      Emit(Params, Body);
    }

  std::vector<Param> Params;
  std::string Body;
  bool AllSingle = all_of(O.Operands, std::mem_fn(&Group::isSingle));
  if (O.NumFieldWords)
    Body += "  detail::FieldWords<" + utostr(O.NumFieldWords) + "> fields(" +
            O.Class + "::info);\n";
  if (!AllSingle)
    Body += "  SmallVector<Value, 4> operands;\n";
  std::vector<std::string> Operands, Segments;
  for (auto [IsOperand, Index] : O.Args) {
    std::string I = utostr(Index);
    if (IsOperand) {
      const Group &G = O.Operands[Index];
      std::string Name = G.Name.str(), Size = "1";
      Param P{"Value", Name, ""};
      Operands.push_back(Name);
      if (AllSingle) {
      } else if (G.isSingle()) {
        Body += "  operands.push_back(" + Name + ");\n";
      } else if (!G.SegmentField.empty()) {
        P.Type = "ArrayRef<ValueRange>";
        Size = "operands.size() - " + Name + "Begin";
        if (O.HasOperandSegments)
          Body += "  size_t " + Name + "Begin = operands.size();\n";
        Body += "  fields.setNode(" +
                O.getFieldPos(O.find(G.SegmentField)->Index) +
                ", detail::addOperandGroups(builder.getContext(), operands, " +
                Name + "));\n";
        if (O.HasOperandSegments) {
          Body += "  size_t " + Name + "Size = " + Size + ";\n";
          Size = Name + "Size";
        }
      } else if (G.A == Arity::Optional) {
        Body += "  if (" + Name + ")\n    operands.push_back(" + Name + ");\n";
        Size = "bool(" + Name + ")";
      } else {
        P.Type = "ValueRange";
        Body +=
            "  operands.append(" + Name + ".begin(), " + Name + ".end());\n";
        Size = Name + ".size()";
      }
      Segments.push_back("int32_t(" + Size + ")");
      Params.push_back(std::move(P));
      continue;
    }
    const Field &F = O.Fields[Index];
    I = O.getFieldPos(Index);
    // A VariadicOfVariadic operand sets it.
    if (any_of(O.Operands,
               [&](const Group &G) { return G.SegmentField == F.Name; }))
      continue;
    std::string Name = F.Name.str();
    Param P{F.getOptionalType(), Name, ""};
    if (F.K == Field::Node) {
      P.Type = F.isText() ? "TextArg<" + F.AttrType + ">" : F.AttrType;
      Body += "  fields.setNode(" + I + ", " + Name +
              (F.isText() ? ".get(builder.getContext())" : "") + ");\n";
      if (F.Optional)
        P.Default = "{}";
    } else {
      std::string Value = "uint64_t(" + Name + ")";
      if (F.K == Field::F64)
        Value = "detail::getDoubleField(" + Name + ")";
      else if (F.Optional)
        Value = Name + " ? uint64_t(*" + Name + ") : FieldInfo::Absent";
      Body += "  fields.set(" + I + ", " + Value + ");\n";
      P.Default = F.Optional ? "{}" : dropNamespace(F.Default);
    }
    Params.push_back(std::move(P));
  }
  if (O.HasOperandSegments)
    Body += "  const int32_t segmentSizes[] = {" + join(Segments, ", ") +
            "};\n  llvm::copy(segmentSizes, " + O.Class +
            "::info.getOperandSegments(fields.words));\n";
  auto GetUnusedName = [&](StringRef Name, StringRef Suffix) {
    return any_of(Params, [&](const Param &P) { return P.Name == Name; })
               ? (Name + Suffix).str()
               : Name.str();
  };
  auto IsSingle = [](const Group &G) { return G.isSingle(); };
  if (!O.Successors.empty()) {
    Body += "  SmallVector<Block, 2> successors;\n";
    for (const Group &G : O.Successors) {
      std::string Name = G.Name.str();
      Params.push_back({G.isSingle() ? "Block" : "BlockRange", Name, ""});
      Body += G.isSingle()
                  ? "  successors.push_back(" + Name + ");\n"
                  : "  llvm::append_range(successors, " + Name + ");\n";
    }
  }
  if (!O.Regions.empty()) {
    std::vector<std::string> Regions;
    for (const Group &G : O.Regions) {
      std::string Name = GetUnusedName(G.Name, "Region");
      Params.push_back(
          {G.isSingle() ? "Owning<Region>" : "MutableArrayRef<Owning<Region>>",
           Name, "{}"});
      if (G.isSingle())
        Regions.push_back("std::move(" + Name + ")");
    }
    if (all_of(O.Regions, IsSingle)) {
      Body += "  Owning<Region> regions[] = {" + join(Regions, ", ") + "};\n";
    } else {
      Body += "  SmallVector<Owning<Region>> regions;\n";
      for (const std::string &R : Regions)
        Body += "  regions.push_back(" + R + ");\n";
      Body += "  llvm::append_range(regions, llvm::make_range(\n"
              "      std::make_move_iterator(" +
              Params.back().Name +
              ".begin()),\n      std::make_move_iterator(" +
              Params.back().Name + ".end())));\n";
    }
  }
  if (AllSingle && !Operands.empty())
    Body += "  Value operands[] = {" + join(Operands, ", ") + "};\n";
  auto Arg = [](bool Present, const char *Name, const char *Empty = "{}") {
    return std::string(Present ? Name : Empty);
  };
  std::string Args = Arg(!O.Results.empty(), "types") + ", " +
                     Arg(!O.Operands.empty(), "operands") + ", " +
                     Arg(O.NumFieldWords, "fields.words", "nullptr");
  if (!O.Successors.empty() || !O.Regions.empty())
    Args += ", " + Arg(!O.Successors.empty(), "successors");
  if (!O.Regions.empty())
    Args += ", regions";
  Body += "  return " + O.Class + "(builder.insert(Operation::create(loc, " +
          O.Class + "::info, " + Args + ")));\n";
  // Only trailing parameters can have a default.
  bool AllDefault = true;
  for (Param &P : reverse(Params)) {
    AllDefault &= !P.Default.empty();
    if (!AllDefault)
      P.Default.clear();
  }

  std::vector<Param> Spelled;
  std::vector<std::string> TypeNames;
  std::string AddTypes;
  for (const Group &G : O.Results) {
    // A result may have the name of an operand or field.
    std::string Name = GetUnusedName(G.Name, "Type");
    Spelled.push_back(
        {G.A == Arity::Variadic ? "TypeRange" : "Type", Name, ""});
    TypeNames.push_back(Name);
    AddTypes +=
        G.A == Arity::Variadic
            ? "  types.append(" + Name + ".begin(), " + Name + ".end());\n"
            : (G.A == Arity::Optional ? "  if (" + Name + ")\n  " : "") +
                  "  types.push_back(" + Name + ");\n";
  }
  append_range(Spelled, Params);
  if (all_of(O.Results, IsSingle)) {
    if (!O.Results.empty())
      AddTypes = "  Type types[] = {" + join(TypeNames, ", ") + "};\n";
  } else {
    AddTypes = "  SmallVector<Type, 2> types;\n" + AddTypes;
  }
  Emit(Spelled, AddTypes + Body);
  if (!O.Inferred.empty())
    Emit(Params,
         "  Type types[] = {" +
             join(getInferredTypes(
                      O, "builder",
                      [&](unsigned I) { return O.Operands[I].Name.str(); },
                      [&](unsigned I) { return O.Fields[I].Name.str(); }),
                  ", ") +
             "};\n" + Body);
}

void OpEmitter::emitDecl(const Op &O, raw_ostream &OS) {
  OS << "class " << O.Class << " : public OpState";
  for (const Record *Trait : O.Traits)
    if (getString(*Trait, "cppNamespace") == "::cir" &&
        Trait->isSubClassOf("NativeOpTrait"))
      OS << ", public " << getString(*Trait, "trait") << "<" << O.Class << ">";
  for (const Interface *I : O.Implements)
    if (I->hasTrait())
      OS << ", public " << I->Name << "Trait<" << O.Class << ">";
  OS << " {\npublic:\n  using OpState::OpState;\n  static const OpInfo info;\n"
     << "  static constexpr uint64_t interfaceMask = " << O.InterfaceMask
     << ";\n  static constexpr StringLiteral getOperationName() { return "
     << quote(O.Name)
     << "; }\n  static bool classof(Operation op) { return "
        "op.getKind() == unsigned(OpKind::"
     << O.Class << "); }\n";
  if (!O.Fields.empty()) {
    OS << "  enum : unsigned { ";
    interleaveComma(O.Fields, OS,
                    [&](const Field &F) { OS << F.getIndexName(); });
    OS << " };\n";
  }
  emitAccessors(O, OS);
  emitBuilders(O, OS);
  if (O.usesFoldAdaptor())
    emitFoldAdaptor(O, OS);
  if (getBit(O.R, "hasFolder"))
    OS << (hasSingleResultFold(O)
               ? "  OpFoldResult fold(FoldAdaptor adaptor);\n"
               : "  LogicalResult fold(FoldAdaptor adaptor, "
                 "SmallVectorImpl<OpFoldResult> &results);\n");
  if (getBit(O.R, "hasVerifier"))
    OS << "  LogicalResult verify();\n";
  if (getBit(O.R, "hasRegionVerifier"))
    OS << "  LogicalResult verifyRegions();\n";
  if (getBit(O.R, "hasCustomAssemblyFormat"))
    OS << "  static ParseResult parse(OpAsmParser &parser, OperationState "
          "&result);\n  using OpState::print;\n  void print(OpAsmPrinter "
          "&p);\n";
  emitInterfaceMethods(O, OS);
  if (StringRef Extra = getString(O.R, "extraClassDeclaration"); !Extra.empty())
    OS << "\n  " << replaceAll(Extra.str(), "$cppClass", O.Class) << "\n";
  OS << "};\n\n";
}

//===----------------------------------------------------------------------===//
// Definitions
//===----------------------------------------------------------------------===//

// The traits that generic code knows, by their .td name.
static std::optional<StringRef> getTraitBit(StringRef Name) {
  return StringSwitch<std::optional<StringRef>>(Name)
      .Cases({"IsTerminator", "IsIsolatedFromAbove", "SymbolTable",
              "ConstantLike", "ReturnLike", "NoTerminator", "SingleBlock",
              "NoRegionArguments", "AutomaticAllocationScope",
              "HasRecursiveMemoryEffects", "AttrSizedOperandSegments",
              "SameOperandsAndResultType", "SameTypeOperands",
              "SameOperandsElementType", "IsIdempotent", "IsInvolution"},
             Name)
      .Case("RecursivelySpeculatableImplTrait", "RecursivelySpeculatable")
      .Case("AlwaysSpeculatableImplTrait", "AlwaysSpeculatable")
      .Case("IsCommutative", "Commutative")
      .Default(std::nullopt);
}

void OpEmitter::emitDef(const Op &O, raw_ostream &OS) {
  std::string Traits, Parents = "{}", Terminator = "nullptr";
  bool AnyAncestor = false;
  for (const Record *Trait : O.Traits) {
    if (!Trait->isSubClassOf("NativeTrait") ||
        Trait->isSubClassOf("OpInterfaceTrait") ||
        getString(*Trait, "cppNamespace") == "::cir")
      continue;
    StringRef Name = getString(*Trait, "trait");
    if (std::optional<StringRef> Bit = getTraitBit(Name)) {
      Traits += (Traits.empty() ? "" : " | ") +
                ("uint64_t(1) << unsigned(OpTrait::" + *Bit + ")").str();
      continue;
    }
    // Name<Arg, ...>::Impl
    auto [Base, Rest] = Name.split('<');
    SmallVector<StringRef> Args;
    Rest.take_until([](char C) { return C == '>'; }).split(Args, ',');
    if (Base == "SingleBlockImplicitTerminator") {
      Terminator = "&" + dropNamespace(Args[0]) + "::info";
    } else if (Base == "HasParent" || Base == "HasAncestor") {
      std::vector<std::string> Infos;
      for (StringRef Arg : Args)
        Infos.push_back("&" + dropNamespace(Arg) + "::info");
      Parents = T.array("OpInfo *const", "parents", Infos);
      AnyAncestor = Base == "HasAncestor";
    } else if (!is_contained({"SymbolName", "SymbolVisibility",
                              "TokenConsumerTrait", "TokenProducerTrait",
                              "::cir::OpTrait::SameVariadicOperandSize"},
                             Name)) {
      PrintFatalError(O.R.getLoc(), "unknown trait '" + Name + "'");
    }
  }

  std::string FieldTable = getFieldTable(O), InitialFields = "nullptr";
  if (O.NumFieldWords)
    InitialFields = T.value("initialFields", "detail::getInitialFields<" +
                                                 utostr(O.NumFieldWords) +
                                                 ">(" + FieldTable + ")") +
                    ".data()";
  bool Custom = getBit(O.R, "hasCustomAssemblyFormat");
  std::string Format =
      Custom ? "nullptr" : "&" + FormatCompiler(O, T).compile();
  std::string Print =
      Custom ? T.function("void", "printOp", "Operation op, OpAsmPrinter &p",
                          "  " + O.Class + "(op).print(p);\n")
             : "nullptr";
  // Each names what it adds to the tables, so the order is fixed here.
  std::vector<std::string> Parts = {quote(O.Name),
                                    "unsigned(OpKind::" + O.Class + ")",
                                    Traits.empty() ? "0" : Traits,
                                    utostr(O.InterfaceMask),
                                    utostr(O.NumFieldWords),
                                    InitialFields,
                                    FieldTable,
                                    getGroupTable(O.Operands, true),
                                    getGroupTable(O.Results, true),
                                    getGroupTable(O.Regions, false),
                                    getGroupTable(O.Successors, false),
                                    Format,
                                    getInvariants(O),
                                    getVerifier(O, false),
                                    getVerifier(O, true),
                                    Custom ? O.Class + "::parse" : "nullptr",
                                    Print,
                                    getFolder(O),
                                    O.Results.size() > 1 ? "detail::nameResults"
                                                         : "nullptr",
                                    getInferFunction(O),
                                    Parents,
                                    AnyAncestor ? "true" : "false",
                                    Terminator};
  static const char *const Defaults[] = {"{}", "false", "nullptr"};
  while (Parts.size() > 20 && Parts.back() == Defaults[Parts.size() - 21])
    Parts.pop_back();
  OS << "LLVM_REQUIRE_CONSTANT_INITIALIZATION const OpInfo " << O.Class
     << "::info = {" << join(Parts, ", ") << "};\n";
  if (StringRef Extra = getString(O.R, "extraClassDefinition"); !Extra.empty())
    OS << replaceAll(Extra.str(), "$cppClass", O.Class) << "\n";
}

void OpEmitter::emit(raw_ostream &OS) {
  // lookupOpInfo searches the infos, of which that of the module is the first.
  SmallVector<const Op *> Sorted(make_pointer_range(Ops));
  sort(Sorted, [](const Op *A, const Op *B) { return A->Name < B->Name; });
  assert(StringRef(Sorted.front()->Name) > "builtin.module");

  OS << "#ifdef GET_OP_KINDS\n#undef GET_OP_KINDS\nnamespace cir {\n"
        "enum class OpKind : unsigned {\n";
  for (const auto &[I, O] : enumerate(Sorted))
    OS << "  " << O->Class << (I ? "" : " = FirstOpKind") << ",\n";
  OS << "};\n} // namespace cir\n#endif\n\n";

  std::string Infos;
  raw_string_ostream InfosOS(Infos);
  OS << "#ifdef GET_OP_DECLS\n#undef GET_OP_DECLS\n"
        "#include \"clang/CIR/IR/OpDefinition.h\"\nnamespace cir {\n";
  for (const Op &O : Ops)
    OS << "class " << O.Class << ";\n";
  OS << "\n";
  for (const Op &O : Ops)
    emitDecl(O, OS);
  OS << "} // namespace cir\n#endif\n\n";

  for (const Op &O : Ops)
    emitDef(O, InfosOS);
  OS << "#ifdef GET_OP_DEFS\n#undef GET_OP_DEFS\nnamespace cir {\n"
     << T.str() << "\n"
     << Infos << "\n"
     << BuilderDefs;

  OS << "\nconst OpInfo *const opInfos[] = {\n    nullptr,\n    "
        "&Module::info,\n";
  for (const Op *O : Sorted)
    OS << "    &" << O->Class << "::info,\n";
  OS << "};\n\n"
        "const OpInfo *lookupOpInfo(StringRef name) {\n"
        "  const auto *it = llvm::partition_point(\n"
        "      ArrayRef(opInfos).drop_front(), [&](const OpInfo *info) { "
        "return info->name < name; "
        "});\n"
        "  return it != std::end(opInfos) && (*it)->name == name ? *it : "
        "nullptr;\n}\n"
        "} // namespace cir\n#endif\n";
}

void clang::EmitCIROps(const RecordKeeper &RK, raw_ostream &OS) {
  emitSourceFileHeader("CIR operations", OS, RK);
  Interfaces Is(RK);
  OpEmitter(RK, Is).emit(OS);
}

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

static std::string getCode(const Record &R, StringRef Name, StringRef Self) {
  return replaceAll(getString(R, Name).str(), "$_op", Self);
}

static void emitInterfaceDecl(const Interface &I, raw_ostream &OS) {
  OS << "class " << I.Name << " : public OpInterface<" << I.Name
     << "> {\npublic:\n  static constexpr unsigned interfaceBit = " << I.Bit
     << ";\n  static constexpr uint64_t interfaceMask = " << I.Mask
     << ";\n  using OpInterface::OpInterface;\n";
  for (const Record *M : I.methods())
    OS << "  " << getMethodType(*M) << M->getValueAsString("name")
       << getMethodParams(*M, true, true) << ";\n";
  for (const Interface *Base : I.Bases)
    for (const Record *M : Base->methods()) {
      StringRef Name = M->getValueAsString("name");
      OS << "  " << getMethodType(*M) << Name << getMethodParams(*M, true, true)
         << " { return " << Base->Name << "(*this)." << Name
         << getMethodParams(*M, true, false) << "; }\n";
    }
  auto EmitExtra = [&](const Interface &From, StringRef Name) {
    if (std::string Code = getCode(From.R, Name, "(*this)"); !Code.empty())
      OS << "\n  " << Code << "\n";
  };
  EmitExtra(I, "extraClassDeclaration");
  for (const Interface *Base : I.Bases)
    EmitExtra(*Base, "extraSharedClassDeclaration");
  EmitExtra(I, "extraSharedClassDeclaration");
  OS << "};\n";

  if (I.hasTrait()) {
    StringRef Self = "(*static_cast<ConcreteOp *>(this))";
    OS << "template <typename ConcreteOp> class " << I.Name
       << "Trait {\npublic:\n";
    for (const Record *M : I.methods())
      if (std::string Code = getCode(*M, "defaultBody", Self); !Code.empty())
        OS << "  " << getMethodType(*M) << M->getValueAsString("name")
           << getMethodParams(*M, true, true) << " {\n    " << Code
           << "\n  }\n";
    if (std::string Code = getCode(I.R, "extraSharedClassDeclaration", Self);
        !Code.empty())
      OS << "\n  " << Code << "\n";
    OS << "};\n";
  }
  OS << "\n";
}

// The effects that `MemoryEffects<...>` and the decorators of the operands and
// results give an op.
static std::string getStaticEffects(const Op &O) {
  std::string Body;
  auto Add = [&](const Record &E, StringRef On) {
    Body += ("    effects.emplace_back(" + getString(E, "effect") +
             "::get(), " + On + getString(E, "resource") + "::get());\n")
                .str();
  };
  for (const Record *Trait : O.Traits)
    if (Trait->isSubClassOf("MemoryEffects"))
      for (const Record *E : Trait->getValueAsListOfDefs("effects"))
        Add(*E, "");
  for (auto [Groups, Get] :
       {std::pair(&O.Operands, "&Operation::getOpOperand("),
        std::pair(&O.Results, "Operation::getOpResult(")})
    for (auto [I, G] : enumerate(*Groups))
      for (const Record *E : G.Effects) {
        if (any_of(ArrayRef(*Groups).take_front(I + 1),
                   [](const Group &G) { return !G.isSingle(); }))
          PrintFatalError(O.R.getLoc(),
                          "unsupported effect on '" + G.Name + "'");
        Add(*E, Get + utostr(I) + "), ");
      }
  return Body;
}

static void emitInterfaceDefs(const Interface &I, ArrayRef<Op> Ops,
                              raw_ostream &OS) {
  for (const Record *M : I.methods()) {
    StringRef Name = M->getValueAsString("name");
    std::string Args = getMethodParams(*M, true, false);
    bool IsSpeculatability = Name == "getSpeculatability";
    // The ops by what they do.
    MapVector<std::string, std::vector<StringRef>, StringMap<unsigned>> Cases;
    for (const Op &O : Ops) {
      if (!(O.InterfaceMask >> I.Bit & 1))
        continue;
      bool IsDefined = true;
      if (IsSpeculatability || Name == "getEffects")
        IsDefined = any_of(O.Traits, [&](const Record *Trait) {
          return getString(*Trait, "cppNamespace") == "::cir" &&
                 (Trait->isSubClassOf("NativeOpTrait") ||
                  (Trait->isSubClassOf("DeclareInterfaceMethods") &&
                   getString(*Trait, "cppInterfaceName") == I.Name));
        });
      if (IsDefined)
        Cases["    return " + O.Class + "(*this)." + Name.str() + Args + ";\n"]
            .push_back(O.Class);
      else if (std::string Body = getStaticEffects(O);
               !IsSpeculatability && !Body.empty())
        Cases[Body + "    return;\n"].push_back(O.Class);
    }
    OS << getMethodType(*M) << I.Name << "::" << Name
       << getMethodParams(*M, true, true)
       << " {\n  switch (OpKind(Operation::getKind())) {\n";
    for (const auto &[Body, Classes] : Cases) {
      for (StringRef Class : Classes)
        OS << "  case OpKind::" << Class << ":\n";
      OS << Body;
    }
    OS << "  default:\n";
    if (IsSpeculatability)
      OS << "    if (Operation::hasTrait(OpTrait::AlwaysSpeculatable))\n"
            "      return Speculation::Speculatable;\n"
            "    return Operation::hasTrait(OpTrait::RecursivelySpeculatable)\n"
            "               ? Speculation::RecursivelySpeculatable\n"
            "               : Speculation::NotSpeculatable;\n";
    else if (Name == "getEffects")
      OS << "    return;\n";
    else
      OS << "    llvm_unreachable(\"the op does not implement the "
            "interface\");\n";
    OS << "  }\n}\n";
  }
}

void clang::EmitCIROpInterfaces(const RecordKeeper &RK, raw_ostream &OS) {
  emitSourceFileHeader("CIR operation interfaces", OS, RK);
  Interfaces Is(RK);
  OS << "#ifdef GET_OP_INTERFACE_DECLS\n#undef GET_OP_INTERFACE_DECLS\n"
        "namespace cir {\n";
  for (const auto &I : Is.All)
    OS << "class " << I->Name << ";\n";
  OS << "\n";
  for (const auto &I : Is.All)
    emitInterfaceDecl(*I, OS);
  OS << "} // namespace cir\n#endif\n\n"
        "#ifdef GET_OP_INTERFACE_DEFS\n#undef GET_OP_INTERFACE_DEFS\n"
        "namespace cir {\n";
  OpEmitter Emitter(RK, Is);
  for (const auto &I : Is.All)
    emitInterfaceDefs(*I, Emitter.Ops, OS);
  OS << "} // namespace cir\n#endif\n";
}
