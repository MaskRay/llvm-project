//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The classes that describe the operations, types, attributes and enums of CIR.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_BASE_TD
#define CLANG_CIR_IR_BASE_TD

class StrFunc<string r> {
  string result = r;
}

def ins;

def outs;

class CArg<string ty, string value = ""> {
  string type = ty;
  string defaultValue = value;
}

class Dialect {
  string name = ?;
  string summary = ?;
  string description = ?;
  list<string> dependentDialects = [];
  dag discardableAttrs = (ins);
  string cppNamespace = name;
  code extraClassDeclaration = "";
  bit useStrictPropertiesInAssemblyFormat = 1;
  bit hasConstantMaterializer = 0;
  bit hasNonDefaultDestructor = 0;
  bit hasOperationAttrVerify = 0;
  bit hasRegionArgAttrVerify = 0;
  bit hasRegionResultAttrVerify = 0;
  bit hasOperationInterfaceFallback = 0;
  bit hasInitializer = 1;
  bit hasAttributes = 0;
  bit hasTypes = 0;
  bit useDefaultAttributeRegistration = hasAttributes;
  bit useDefaultTypeRegistration = hasTypes;
  bit useDefaultOperationRegistration = 0;
  bit useDefaultAttributePrinterParser = hasAttributes;
  bit useDefaultTypePrinterParser = hasTypes;
  bit hasCanonicalizer = 0;
  bit isExtensible = 0;
}

class Partition<string name> {
  string partitionName = name;
  assert !match(partitionName, "^[A-Za-z_][A-Za-z0-9_]*$"),
         "partition name '" # partitionName # "' is not a C++ identifier";
}

class Pred;

class CPred<code pred> : Pred {
  code predExpr = "(" # pred # ")";
}

class PredCombinerKind;

def PredCombinerAnd : PredCombinerKind;

def PredCombinerOr : PredCombinerKind;

def PredCombinerNot : PredCombinerKind;

def PredCombinerSubstLeaves : PredCombinerKind;

def PredCombinerConcat : PredCombinerKind;

class CombinedPred<PredCombinerKind k, list<Pred> c> : Pred {
  PredCombinerKind kind = k;
  list<Pred> children = c;
}

class And<list<Pred> children> : CombinedPred<PredCombinerAnd, children>;

class Or<list<Pred> children> : CombinedPred<PredCombinerOr, children>;

class Neg<Pred child> : CombinedPred<PredCombinerNot, [child]>;

defvar TruePred = And<[]>;

class SubstLeaves<string pat, string repl, Pred child>
    : CombinedPred<PredCombinerSubstLeaves, [child]> {
  string pattern = pat;
  string replacement = repl;
}

class Concat<string pre, Pred child, string suf> :
    CombinedPred<PredCombinerConcat, [child]> {
  string prefix = pre;
  string suffix = suf;
}

class Constraint<Pred pred, string desc = ""> {
  Pred predicate = pred;
  string summary = desc;
}

class AttrTypeConstraint<Pred pred, string summary = "",
                         string cppFunctionNameParam = ""> :
    Constraint<pred, summary> {
  string cppFunctionName = cppFunctionNameParam;
  list<string> cppIncludes = [];
}

class AllCppIncludes<list<AttrTypeConstraint> constraints> {
  list<string> ret = !listflatten(!foreach(constraint, constraints,
                                           constraint.cppIncludes));
}

class TypeConstraint<Pred predicate, string summary = "",
                     string cppTypeParam = "::cir::Type",
                     string cppFunctionNameParam = ""> :
    AttrTypeConstraint<predicate, summary, cppFunctionNameParam> {
  string cppType = cppTypeParam;
}

class AttrConstraint<Pred predicate, string summary = "",
                     string cppFunctionNameParam = ""> :
    AttrTypeConstraint<predicate, summary, cppFunctionNameParam> {
}

class PropConstraint<Pred predicate, string summary = "", string interfaceTypeParam = ""> :
    Constraint<predicate, summary> {
  code interfaceType = interfaceTypeParam;
}

class RegionConstraint<Pred predicate, string summary = ""> :
    Constraint<predicate, summary>;

class SuccessorConstraint<Pred predicate, string summary = ""> :
    Constraint<predicate, summary>;

class Trait {
  list<string> cppIncludes = [];
}

class TraitList<list<Trait> props> : Trait {
  list<Trait> traits = props;
}

class NativeTrait<string name, string entityType,
                    code extraClassDeclaration = [{}],
                    code extraClassDefinition = [{}]> : Trait {
  string trait = name;
  string cppNamespace = "::cir::" # entityType # "Trait";
  code extraConcreteClassDeclaration = extraClassDeclaration;
  code extraConcreteClassDefinition = extraClassDefinition;
}

class ParamNativeTrait<string prop, string params, string entityType>
    : NativeTrait<prop # "<" # params # ">::Impl", entityType>;

class GenInternalTrait<string prop, string entityType> : Trait {
  string trait = "::cir::" # entityType # "Trait::" # prop;
}

class PredTrait<string descr, Pred pred> : Trait {
  string summary = descr;
  Pred predicate = pred;
}

class Type<Pred condition, string descr = "",
           string cppType = "::cir::Type"> :
    TypeConstraint<condition, descr, cppType> {
  string description = "";
  string builderCall = "";
}

class TypeAlias<Type t, string summary = t.summary> :
    Type<t.predicate, summary, t.cppType> {
  let description = t.description;
  let builderCall = t.builderCall;
}

class DialectType<Dialect d, Pred condition, string descr = "",
                  string cppType = "::cir::Type"> :
    Type<condition, descr, cppType> {
  Dialect dialect = d;
}

class Variadic<Type type> : TypeConstraint<type.predicate,
                                           "variadic of " # type.summary,
                                           type.cppType> {
  Type baseType = type;
}

class VariadicOfVariadic<Type type, string variadicSegmentAttrName>
    : Variadic<type> {
  string segmentAttrName = variadicSegmentAttrName;
}

class Optional<Type type> : TypeConstraint<type.predicate, type.summary,
                                           type.cppType> {
  Type baseType = type;
}

class BuildableType<code builder> {
  code builderCall = builder;
}

class SameBuildabilityAs<Type type, code builder> {
  code builderCall = !if(!empty(type.builderCall), "", builder);
}

def IsTokenTypePred : CPred<"::llvm::isa<::cir::TokenType>($_self)">;

def AnyType : Type<Neg<IsTokenTypePred>, "any non-token type">;

def Token : Type<IsTokenTypePred, "token", "::cir::TokenType">,
            BuildableType<"$_builder.getType<::cir::TokenType>()"> {
}

def NoneType : Type<CPred<"::llvm::isa<::cir::NoneType>($_self)">, "none type",
                    "::cir::NoneType">,
      BuildableType<"$_builder.getType<::cir::NoneType>()"> {
}

class AnyTypeOf<list<Type> allowedTypeList, string summary = "",
                string cppType = "::cir::Type"> : Type<
    Or<!foreach(allowedtype, allowedTypeList, allowedtype.predicate)>,
    !if(!eq(summary, ""),
        !interleave(!foreach(t, allowedTypeList, t.summary), " or "),
        summary),
    cppType> {
  list<Type> allowedTypes = allowedTypeList;
}

class ConfinedType<Type type, list<Pred> predicates, string summary = "",
                   string cppType = type.cppType> : Type<
    And<!listconcat([type.predicate], !foreach(pred, predicates, pred))>,
    summary, cppType> {
    Type baseType = type;
    list<Pred> predicateList = predicates;
}

def AnyInteger : Type<CPred<"::llvm::isa<::cir::IntegerType>($_self) && !::llvm::cast<::cir::IntegerType>($_self).isIndex()">, "integer",
                      "::cir::IntegerType">;

class I<int width>
    : Type<CPred<"$_self.isSignlessInteger(" # width # ")">,
                  width # "-bit signless integer", "::cir::IntegerType">,
      BuildableType<"$_builder.getIntegerType(" # width # ")"> {
  int bitwidth = width;
}

def I1  : I<1>;

def I32 : I<32>;

def I64 : I<64>;

def Index : Type<CPred<"::llvm::isa<::cir::IntegerType>($_self) && ::llvm::cast<::cir::IntegerType>($_self).isIndex()">, "index",
                 "::cir::IntegerType">,
            BuildableType<"::cir::IntegerType::getIndex($_builder.getContext())">;

class F<int width>
    : Type<CPred<"$_self.isF" # width # "()">,
           width # "-bit float", "::cir::FloatType">,
      BuildableType<"$_builder.getF" # width # "Type()"> {
  int bitwidth = width;
}

def F64 : F<64>;

def BF16 : Type<CPred<"::llvm::isa<::cir::BFloat16Type>($_self)">, "bfloat16 type">,
           BuildableType<"$_builder.getType<BFloat16Type>()">;

def AnyComplex : Type<CPred<"::llvm::isa<::cir::ComplexType>($_self)">,
                      "complex-type", "::cir::ComplexType">;

class Complex<Type elType>
    : ConfinedType<AnyComplex, [
          SubstLeaves<"$_self",
                      "::llvm::cast<::cir::ComplexType>($_self).getElementType()",
           elType.predicate>],
           "complex type with " # elType.summary # " elements",
           "::cir::ComplexType">,
      SameBuildabilityAs<elType, "::cir::ComplexType::get($_builder.get" # elType #
                               "Type())"> {
  Type elementType = elType;
}

class Attr<Pred condition, string summary = ""> :
    AttrConstraint<condition, summary> {
  code storageType = ?;
  code returnType = ?;
  code convertFromStorage = "$_self.getValue()";
  string constBuilderCall = ?;
  string defaultValue = ?;
  Type valueType = ?;
  bit isOptional = 0;
  Attr baseAttr = ?;
  string cppNamespace = "";
  string description = "";
}

class DialectAttr<Dialect d, Pred condition, string summary = ""> :
    Attr<condition, summary> {
  Dialect dialect = d;
  let cppNamespace = d.cppNamespace;
}

class DefaultValuedAttr<Attr attr, string val> :
    Attr<attr.predicate, attr.summary> {
  let storageType = attr.storageType;
  let returnType = attr.returnType;
  let convertFromStorage = attr.convertFromStorage;
  let constBuilderCall = attr.constBuilderCall;
  let defaultValue = val;
  let valueType = attr.valueType;
  let baseAttr = attr;
}

class OptionalAttr<Attr attr> : Attr<attr.predicate, attr.summary> {
  let storageType = attr.storageType;
  let returnType = "::std::optional<" # attr.returnType #">";
  let convertFromStorage = "$_self ? " # returnType # "(" #
                           attr.convertFromStorage # ") : (::std::nullopt)";
  let valueType = attr.valueType;
  let isOptional = 1;
  let baseAttr = attr;
}

class TypedAttrBase<Type attrValType, string attrKind, Pred condition,
                    string descr> :
    Attr<condition, descr> {
  let constBuilderCall = "$_builder.get" # attrKind # "(" #
                         attrValType.builderCall # ", $0)";
  let storageType = "::cir::" # attrKind;
  let valueType = attrValType;
}

def AnyAttr : Attr<CPred<"true">, "any attribute"> {
  let storageType = "::cir::Attribute";
  let returnType = "::cir::Attribute";
  let convertFromStorage = "$_self";
  let constBuilderCall = "$0";
}

class AnyAttrOf<list<Attr> allowedAttrs, string summary = "",
                string cppType = "::cir::Attribute",
                string fromStorage = "$_self"> : Attr<
    Or<!foreach(allowedattr, allowedAttrs, allowedattr.predicate)>,
    !if(!eq(summary, ""),
        !interleave(!foreach(t, allowedAttrs, t.summary), " or "),
        summary)> {
    let returnType = cppType;
    let convertFromStorage = fromStorage;
    list<Attr> allowedAttributes = allowedAttrs;
}

def LocationAttr : Attr<CPred<"::llvm::isa<::cir::LocationAttr>($_self)">,
                        "location attribute"> {
  let storageType = [{ ::cir::LocationAttr }];
  let returnType = [{ ::cir::Location }];
  let convertFromStorage = "::cir::Location($_self)";
  let constBuilderCall = "(::cir::LocationAttr)$0";
}

def AnyDistinctAttr : Attr<CPred<"::llvm::isa<::cir::DistinctAttr>($_self)">,
                           "distinct attribute"> {
  let storageType = "::cir::DistinctAttr";
  let returnType = "::cir::DistinctAttr";
  let convertFromStorage = "$_self";
}

def BoolAttr : Attr<CPred<"::llvm::isa<::cir::BoolAttr>($_self)">, "bool attribute"> {
  let storageType = [{ ::cir::BoolAttr }];
  let returnType = [{ bool }];
  let valueType = I1;
  let constBuilderCall = "$_builder.getBoolAttr($0)";
}

def IndexAttr :
    TypedAttrBase<
      Index, "IntegerAttr",
      And<[CPred<"::llvm::isa<::cir::IntegerAttr>($_self)">,
           CPred<"::llvm::isa<::cir::IntegerType>(::llvm::cast<::cir::IntegerAttr>($_self).getType()) && ::llvm::cast<::cir::IntegerType>(::llvm::cast<::cir::IntegerAttr>($_self).getType()).isIndex()">]>,
      "index attribute"> {
  let returnType = [{ ::llvm::APInt }];
}

class SignlessIntegerAttrBase<I attrValType, string descr> :
    TypedAttrBase<
      attrValType, "IntegerAttr",
      And<[CPred<"::llvm::isa<::cir::IntegerAttr>($_self)">,
           CPred<"::llvm::cast<::cir::IntegerAttr>($_self).getType()."
                 "isSignlessInteger(" # attrValType.bitwidth # ")">]>,
      descr> {
  let returnType = [{ ::llvm::APInt }];
}

class TypedSignlessIntegerAttrBase<I attrValType, string retType, string descr>
    : SignlessIntegerAttrBase<attrValType, descr> {
  let returnType = retType;
  let convertFromStorage = "$_self.getValue().getZExtValue()";
}

def I32Attr : TypedSignlessIntegerAttrBase<
    I32, "uint32_t", "32-bit signless integer attribute">;

def I64Attr : TypedSignlessIntegerAttrBase<
    I64, "uint64_t", "64-bit signless integer attribute">;

class FloatAttrBase<F attrValType, string descr> :
    TypedAttrBase<attrValType, "FloatAttr",
              And<[CPred<"::llvm::isa<::cir::FloatAttr>($_self)">,
                     CPred<"::llvm::cast<::cir::FloatAttr>($_self).getType().isF" #
                           attrValType.bitwidth # "()">]>,
              descr> {
  let returnType = [{ ::llvm::APFloat }];
}

def F64Attr : FloatAttrBase<F64, "64-bit float attribute">;

class StringBasedAttr<Pred condition, string descr> : Attr<condition, descr> {
  let constBuilderCall = "$_builder.getStringAttr($0)";
  let storageType = [{ ::cir::StringAttr }];
  let returnType = [{ ::llvm::StringRef }];
  let valueType = NoneType;
}

def StrAttrPred : CPred<"::llvm::isa<::cir::StringAttr>($_self)">;

def StrAttr : StringBasedAttr<StrAttrPred, "string attribute">;

def SymbolNameAttr : StringBasedAttr<StrAttrPred, "string attribute">;

class TypeAttrBase<string retType, string summary,
                        Pred typePred = CPred<"true">> :
    Attr<And<[
      CPred<"::llvm::isa<::cir::TypeAttr>($_self)">,
      CPred<"::llvm::isa<" # retType # ">(::llvm::cast<::cir::TypeAttr>($_self).getValue())">,
      SubstLeaves<"$_self",
                    "::llvm::cast<::cir::TypeAttr>($_self).getValue()", typePred>]>,
    summary> {
  let storageType = [{ ::cir::TypeAttr }];
  let returnType = retType;
  let valueType = NoneType;
  let convertFromStorage = "::llvm::cast<" # retType # ">($_self.getValue())";
}

def TypeAttr : TypeAttrBase<"::cir::Type", "any type attribute"> {
  let constBuilderCall = "::cir::TypeAttr::get($0)";
}

class TypeAttrOf<Type ty>
   : TypeAttrBase<ty.cppType, "type attribute of " # ty.summary,
                    ty.predicate> {
  let constBuilderCall = "::cir::TypeAttr::get($0)";
}

def UnitAttr : Attr<CPred<"::llvm::isa<::cir::UnitAttr>($_self)">, "unit attribute"> {
  let storageType = [{ ::cir::UnitAttr }];
  let constBuilderCall = "(($0) ? $_builder.getUnitAttr() : nullptr)";
  let convertFromStorage = "$_self != nullptr";
  let returnType = "bool";
  let defaultValue = "false";
  let valueType = NoneType;
  let isOptional = 1;
}

class DictionaryAttrBase<Pred condition, string summary> :
    Attr<condition, summary> {
  let storageType = [{ ::cir::DictionaryAttr }];
  let constBuilderCall = "$_builder.getDictionaryAttr($0)";
  let returnType = [{ ::cir::DictionaryAttr }];
  let valueType = NoneType;
  let convertFromStorage = "$_self";
}

def DictionaryAttr
    : DictionaryAttrBase<CPred<"::llvm::isa<::cir::DictionaryAttr>($_self)">,
                               "dictionary of named attribute values">;

class ElementsAttrBase<Pred condition, string summary> :
    Attr<condition, summary> {
  let storageType = [{ ::cir::ElementsAttr }];
  let returnType = [{ ::cir::ElementsAttr }];
  let convertFromStorage = "$_self";
}

class DenseArrayAttrBase<string denseAttrName, string cppType, string summaryName> :
    ElementsAttrBase<CPred<"::llvm::isa<::cir::" # denseAttrName # ">($_self)">,
                     summaryName # " dense array attribute"> {
  let storageType = "::cir::" # denseAttrName;
  let returnType = "::llvm::ArrayRef<" # cppType # ">";
  let constBuilderCall = "$_builder.get" # denseAttrName # "($0)";
}

def DenseI32ArrayAttr : DenseArrayAttrBase<"DenseI32ArrayAttr", "int32_t", "i32">;
def DenseI64ArrayAttr : DenseArrayAttrBase<"DenseI64ArrayAttr", "int64_t", "i64">;

class ArrayAttrBase<Pred condition, string summary> : Attr<condition, summary> {
  let storageType = [{ ::cir::ArrayAttr }];
  let returnType = [{ ::cir::ArrayAttr }];
  let valueType = NoneType;
  let convertFromStorage = "$_self";
  let constBuilderCall = "$_builder.getArrayAttr($0)";
}

def ArrayAttr : ArrayAttrBase<CPred<"::llvm::isa<::cir::ArrayAttr>($_self)">,
                              "array attribute">;

class TypedArrayAttrBase<Attr element, string summary>: ArrayAttrBase<
    And<[
      CPred<"::llvm::isa<::cir::ArrayAttr>($_self)">,
      Concat<"::llvm::all_of(::llvm::cast<::cir::ArrayAttr>($_self), "
                            "[&](::cir::Attribute attr) { return attr && (",
                               SubstLeaves<"$_self", "attr", element.predicate>,
                            "); })">]>,
    summary> {
  Attr elementAttr = element;
}

def DictArrayAttr :
  TypedArrayAttrBase<DictionaryAttr, "Array of dictionary attributes">;

def SymbolRefAttr : Attr<CPred<"::llvm::isa<::cir::SymbolRefAttr>($_self)">,
                                   "flat symbol reference attribute"> {
  let storageType = [{ ::cir::SymbolRefAttr }];
  let returnType = [{ ::llvm::StringRef }];
  let valueType = NoneType;
  let constBuilderCall =
    "::cir::SymbolRefAttr::get($_builder.getContext(), $0)";
  let convertFromStorage = "$_self.getValue()";
}

def FlatSymbolRefArrayAttr :
  TypedArrayAttrBase<SymbolRefAttr, "flat symbol ref array attribute"> {
  let constBuilderCall = ?;
}

class ConfinedAttr<Attr attr, list<AttrConstraint> constraints> : Attr<
    And<!listconcat([attr.predicate],
                      !foreach(pred, constraints, pred.predicate))>,
    !foldl(/*init*/attr.summary, /*list*/constraints,
           prev, cur, prev # " " # cur.summary)> {
  let storageType = attr.storageType;
  let returnType = attr.returnType;
  let convertFromStorage = attr.convertFromStorage;
  let constBuilderCall = attr.constBuilderCall;
  let defaultValue = attr.defaultValue;
  let valueType = attr.valueType;
  let isOptional = attr.isOptional;
  let baseAttr = attr;
  list<AttrConstraint> attrConstraints = constraints;
}

class AllAttrOf<list<AttrConstraint> constraints> : AttrConstraint<
    And<!listconcat([!head(constraints).predicate],
                    !foreach(pred, !tail(constraints), pred.predicate))>,
    !interleave(!foreach(con, constraints, con.summary), " and ")> {
}

class IntMinValue<int n> : AttrConstraint<
    CPred<"::llvm::cast<::cir::IntegerAttr>($_self).getInt() >= " # n>,
    "whose minimum value is " # n>;

class IntMaxValue<int n> : AttrConstraint<
    CPred<"::llvm::cast<::cir::IntegerAttr>($_self).getInt() <= " # n>,
    "whose maximum value is " # n>;

def IntPositive : AttrConstraint<
    CPred<"::llvm::cast<::cir::IntegerAttr>($_self).getValue().isStrictlyPositive()">,
    "whose value is positive">;

def IntPowerOf2 : AttrConstraint<
    CPred<"::llvm::cast<::cir::IntegerAttr>($_self).getValue().isPowerOf2()">,
    "whose value is a power of two > 0">;

def IntPositivePowerOf2 : AllAttrOf<[IntPositive, IntPowerOf2]>;

class IntValidAlignment<Attr attr>: ConfinedAttr<attr, [IntPositivePowerOf2]>;

class InterfaceTrait<string name> : NativeTrait<"", ""> {
  let trait = name # "::Trait";
  let cppNamespace = "";
  code extraTraitClassDeclaration = "";
}

class OpInterfaceTrait<string name, code verifyBody = [{}],
                       list<Trait> traits = []>
    : InterfaceTrait<name> {
  code verify = verifyBody;
  bit verifyWithRegions = 0;
  list<Trait> dependentTraits = traits;
}

class InterfaceMethod<string desc, string retTy, string methodName,
                      dag args = (ins), code methodBody = [{}],
                      code defaultImplementation = [{}]> {
  string description = desc;
  string name = methodName;
  string returnType = retTy;
  dag arguments = args;
  code body = methodBody;
  code defaultBody = defaultImplementation;
}

class StaticInterfaceMethod<string desc, string retTy, string methodName,
                            dag args = (ins), code methodBody = [{}],
                            code defaultImplementation = [{}]>
    : InterfaceMethod<desc, retTy, methodName, args, methodBody,
                      defaultImplementation>;

class Interface<string name, list<Interface> baseInterfacesArg = []> {
  string description = "";
  string cppInterfaceName = name;
  string cppNamespace = "";
  list<string> cppIncludes = [];
  list<InterfaceMethod> methods = [];
  code extraClassDeclaration = "";
  code extraSharedClassDeclaration = "";
  code extraClassOf = "";
  list<Interface> baseInterfaces = baseInterfacesArg;
}

class AttrInterface<string name, list<Interface> baseInterfaces = []>
  : Interface<name, baseInterfaces>, InterfaceTrait<name>,
	  Attr<CPred<"::llvm::isa<"
		  # !if(!empty(cppNamespace),"", cppNamespace # "::") # name # ">($_self)">,
			name # " instance"
    > {
	let storageType = !if(!empty(cppNamespace), "", cppNamespace # "::") # name;
	let returnType = storageType;
	let convertFromStorage = "$_self";
}

class OpInterface<string name, list<Interface> baseInterfaces = []>
  : Interface<name, baseInterfaces>, OpInterfaceTrait<name>;

class TypeInterface<string name, list<Interface> baseInterfaces = []>
  : Interface<name, baseInterfaces>, InterfaceTrait<name>,
	  Type<CPred<"::llvm::isa<"
		  # !if(!empty(cppNamespace),"", cppNamespace # "::") # name # ">($_self)">,
			name # " instance",
			!if(!empty(cppNamespace),"", cppNamespace # "::") # name
    >;

class DeclareInterfaceMethods<list<string> overridenMethods = []> {
    list<string> alwaysOverriddenMethods = overridenMethods;
}

class DeclareAttrInterfaceMethods<AttrInterface interface,
                                  list<string> overridenMethods = []>
      : DeclareInterfaceMethods<overridenMethods>,
        AttrInterface<interface.cppInterfaceName, interface.baseInterfaces> {
    let description = interface.description;
    let cppInterfaceName = interface.cppInterfaceName;
    let cppNamespace = interface.cppNamespace;
    let methods = interface.methods;
    let baseInterfaces = interface.baseInterfaces;
}

class DeclareOpInterfaceMethods<OpInterface interface,
                                list<string> overridenMethods = []>
      : DeclareInterfaceMethods<overridenMethods>,
        OpInterface<interface.cppInterfaceName, interface.baseInterfaces> {
    let description = interface.description;
    let cppInterfaceName = interface.cppInterfaceName;
    let cppNamespace = interface.cppNamespace;
    let methods = interface.methods;
    let baseInterfaces = interface.baseInterfaces;
}

class DeclareTypeInterfaceMethods<TypeInterface interface,
                                  list<string> overridenMethods = []>
      : DeclareInterfaceMethods<overridenMethods>,
        TypeInterface<interface.cppInterfaceName, interface.baseInterfaces> {
    let description = interface.description;
    let cppInterfaceName = interface.cppInterfaceName;
    let cppNamespace = interface.cppNamespace;
    let methods = interface.methods;
    let baseInterfaces = interface.baseInterfaces;
}

class PredAttrTrait<string descr, Pred pred> : PredTrait<descr, pred>;

class NativeTypeTrait<string name,
                      code extraTypeDeclaration = [{}],
                      code extraTypeDefinition = [{}]>
    : NativeTrait<name, "Type", extraTypeDeclaration, extraTypeDefinition>;

def MutableType : NativeTypeTrait<"IsMutable"> {
}

class AttrOrTypeBuilder<dag parameters, code bodyCode = "",
                        string returnTypeStr = ""> {
  dag dagParams = parameters;
  code body = bodyCode;
  string returnType = returnTypeStr;
  bit hasInferredContextParam = 0;
}

class AttrBuilder<dag parameters, code bodyCode = "", string returnType = "">
  : AttrOrTypeBuilder<parameters, bodyCode, returnType>;

class TypeBuilder<dag parameters, code bodyCode = "", string returnType = "">
  : AttrOrTypeBuilder<parameters, bodyCode, returnType>;

class AttrOrTypeBuilderWithInferredContext<dag parameters, code bodyCode = "",
                                           string returnType = "">
  : TypeBuilder<parameters, bodyCode, returnType> {
  let hasInferredContextParam = 1;
}

class AttrBuilderWithInferredContext<dag parameters, code bodyCode = "",
                                     string returnType = "">
  : AttrOrTypeBuilderWithInferredContext<parameters, bodyCode, returnType>;

class TypeBuilderWithInferredContext<dag parameters, code bodyCode = "",
                                     string returnType = "">
  : AttrOrTypeBuilderWithInferredContext<parameters, bodyCode, returnType>;

class AttrOrTypeDef<string valueType, string name, list<Trait> defTraits,
                    string baseCppClass> {
  string cppBaseClassName = baseCppClass;
  string description = "";
  string storageClass = name # valueType # "Storage";
  string storageNamespace = "detail";
  bit genStorageClass = 1;
  bit hasStorageCustomConstructor = 0;
  dag parameters = (ins);
  list<AttrOrTypeBuilder> builders = ?;
  list<Trait> traits = defTraits;
  string mnemonic = ?;
  string assemblyFormat = ?;
  bit hasCustomAssemblyFormat = 0;
  bit genAccessors = 1;
  bit skipDefaultBuilders = 0;
  bit genVerifyDecl = 0;
  code extraClassDeclaration = [{}];
  code extraClassDefinition = [{}];
  bit genMnemonicAlias = 0;
  Partition partition = ?;
}

class AttrDef<Dialect dialect, string name, list<Trait> traits = [],
              string baseCppClass = "::cir::Attribute">
    : DialectAttr<dialect, CPred<"">, /*descr*/"">,
      AttrOrTypeDef<"Attr", name, traits, baseCppClass> {
  string cppClassName = name # "Attr";
  let storageType = dialect.cppNamespace # "::" # cppClassName;
  let returnType = dialect.cppNamespace # "::" # cppClassName;
  string cppType = dialect.cppNamespace # "::" # cppClassName;
  string attrName = dialect.name # "." # mnemonic;
  let convertFromStorage = "::llvm::cast<" # cppType # ">($_self)";
  let predicate = CPred<"::llvm::isa<" # cppType # ">($_self)">;
}

class TypeDef<Dialect dialect, string name, list<Trait> traits = [],
              string baseCppClass = "::cir::Type">
    : DialectType<dialect, CPred<"">, /*descr*/"", name # "Type">,
      AttrOrTypeDef<"Type", name, traits, baseCppClass> {
  string cppClassName = name # "Type";
  string cppType = dialect.cppNamespace # "::" # cppClassName;
  string typeName = dialect.name # "." # mnemonic;
  let builderCall = !if(!empty(parameters),
                           "$_builder.getType<" # cppType # ">()",
                           "");
  let predicate = CPred<"::llvm::isa<" # cppType # ">($_self)">;
}

class AttrOrTypeParameter<string type, string desc, string accessorType = ""> {
  code allocator = ?;
  code comparator = ?;
  string cppType = type;
  string cppAccessorType = !if(!empty(accessorType), type, accessorType);
  string cppStorageType = cppType;
  string convertFromStorage = "$_self";
  string summary = desc;
  string syntax = ?;
  string parser = ?;
  string printer = ?;
  string defaultValue = "";
}

class AttrParameter<string type, string desc, string accessorType = "">
 : AttrOrTypeParameter<type, desc, accessorType>;

class OptionalParameter<string type, string desc = ""> :
    AttrOrTypeParameter<type, desc> {
  let defaultValue = cppStorageType # "()";
}

class DefaultValuedParameter<string type, string value, string desc = ""> :
    AttrOrTypeParameter<type, desc> {
  let defaultValue = value;
}

class StringRefParameter<string desc = "", string value = ""> :
    AttrOrTypeParameter<"::llvm::StringRef", desc> {
  let allocator = [{$_dst = $_allocator.copyInto($_self);}];
  let printer = [{$_printer.printString($_self);}];
  let cppStorageType = "std::string";
  let defaultValue = value;
}

class APIntParameter<string desc> :
    AttrOrTypeParameter<"::llvm::APInt", desc, "const ::llvm::APInt &"> {
  let comparator = "$_lhs.getBitWidth() == $_rhs.getBitWidth() && $_lhs == $_rhs";
}

class APFloatParameter<string desc> :
    AttrOrTypeParameter<"::llvm::APFloat", desc> {
  let comparator = "$_lhs.bitwiseIsEqual($_rhs)";
}

class ArrayRefParameter<string arrayOf, string desc = ""> :
    AttrOrTypeParameter<"::llvm::ArrayRef<" # arrayOf # ">", desc> {
  let allocator = [{$_dst = $_allocator.copyInto($_self);}];
  let cppStorageType = "::llvm::SmallVector<" # arrayOf # ">";
}

class OptionalArrayRefParameter<string arrayOf, string desc = ""> :
    OptionalParameter<"::llvm::ArrayRef<" # arrayOf # ">", desc> {
  let allocator = [{$_dst = $_allocator.copyInto($_self);}];
  let cppStorageType = "::llvm::SmallVector<" # arrayOf # ">";
  let comparator = cppType # "($_lhs) == " # cppType # "($_rhs)";
}

class AttributeSelfTypeParameter<string desc,
                                 string derivedType = "::cir::Type",
                                 string typeBuilder = ""> :
    AttrOrTypeParameter<derivedType, desc> {
  let defaultValue = !if(!and(!empty(typeBuilder),
                              !eq(derivedType, "::cir::Type")),
                         "::cir::Type()", typeBuilder);
}

class Property<string storageTypeParam = "", string desc = "", string interfaceTypeParam = storageTypeParam>
    : PropConstraint<TruePred, desc, interfaceTypeParam> {
  string description = "";
  code storageType = storageTypeParam;
  code convertFromStorage = "$_storage";
  code assignToStorage = "$_storage = $_value";
  code convertToAttribute = [{
    return convertToAttribute($_ctxt, $_storage);
  }];
  code convertFromAttribute = [{
    return convertFromAttribute($_storage, $_attr, $_diag);
  }];
  code hashProperty = "";
  code parser = [{
    auto value = ::cir::FieldParser<}] # storageType # [{>::parse($_parser);
    if (::cir::failed(value))
      return ::cir::failure();
    $_storage = std::move(*value);
  }];
  code optionalParser = "";
  code printer = "$_printer << $_storage";
  Property baseProperty = ?;
  string defaultValue = "";
  string storageTypeValueOverride = "";
}

class _cls_UnitProp : Property<"bool", "unit property"> {
  let summary = "unit property";
  let defaultValue = "false";
  let convertToAttribute = [{
    if ($_storage)
      return ::cir::UnitAttr::get($_ctxt);
    else
      return ::cir::BoolAttr::get($_ctxt, false);
  }];
  let convertFromAttribute = [{
    if (::llvm::isa<::cir::UnitAttr>($_attr)) {
      $_storage = true;
      return ::cir::success();
    }
    if (auto boolAttr = ::llvm::dyn_cast<::cir::BoolAttr>($_attr)) {
      $_storage = boolAttr.getValue();
      return ::cir::success();
    }
    return ::cir::failure();
  }];
  let parser = [{
    ::llvm::StringRef keyword;
    if (::cir::failed($_parser.parseOptionalKeyword(&keyword,
        {"unit", "unit_absent"})))
      return $_parser.emitError($_parser.getCurrentLocation(),
        "expected 'unit' or 'unit_absent'");
    $_storage = (keyword == "unit");
  }];
  let optionalParser = [{
    ::llvm::StringRef keyword;
    if (::cir::failed($_parser.parseOptionalKeyword(&keyword,
        {"unit", "unit_absent"})))
      return std::nullopt;
    $_storage = (keyword == "unit");
  }];
  let printer = [{
    $_printer << ($_storage ? "unit" : "unit_absent")
  }];
}

def UnitProp : _cls_UnitProp;

class StructuralOpTrait;

class NativeOpTrait<string name, list<Trait> traits = [],
                    code extraOpDeclaration = [{}],
                    code extraOpDefinition = [{}]>
    : NativeTrait<name, "Op", extraOpDeclaration, extraOpDefinition> {
  list<Trait> dependentTraits = traits;
}

class ParamNativeOpTrait<string prop, string params,
                         list<Trait> traits = []>
    : ParamNativeTrait<prop, params, "Op"> {
  list<Trait> dependentTraits = traits;
}

class GenInternalOpTrait<string prop, list<Trait> traits = []>
    : GenInternalTrait<prop, "Op"> {
  list<Trait> dependentTraits = traits;
}

class PredOpTrait<string descr, Pred pred, list<Trait> traits = []>
    : PredTrait<descr, pred> {
  list<Trait> dependentTraits = traits;
}

def AutomaticAllocationScope :
  NativeOpTrait<"AutomaticAllocationScope">;

def Commutative  : NativeOpTrait<"IsCommutative">;

def Idempotent : NativeOpTrait<"IsIdempotent">;

def Involution : NativeOpTrait<"IsInvolution">;

def ConstantLike : NativeOpTrait<"ConstantLike">;

def IsolatedFromAbove : NativeOpTrait<"IsIsolatedFromAbove">;

def SameTypeOperands : NativeOpTrait<"SameTypeOperands">;

def Terminator : NativeOpTrait<"IsTerminator">;

def TokenProducerTrait : NativeOpTrait<"TokenProducerTrait">;

def TokenConsumerTrait : NativeOpTrait<"TokenConsumerTrait">;

def SingleBlock : NativeOpTrait<"SingleBlock">, StructuralOpTrait;

class SingleBlockImplicitTerminatorImpl<string op>
    : ParamNativeOpTrait<"SingleBlockImplicitTerminator", op, [SingleBlock]>,
      StructuralOpTrait;

class SingleBlockImplicitTerminator<string op>
    : TraitList<[SingleBlock, SingleBlockImplicitTerminatorImpl<op>]>;

class HasParent<string op>
    : ParamNativeOpTrait<"HasParent", op>, StructuralOpTrait;

class ParentOneOf<list<string> ops>
    : ParamNativeOpTrait<"HasParent", !interleave(ops, ", ")>,
      StructuralOpTrait;

class HasAncestor<string op> : ParamNativeOpTrait<"HasAncestor", op>,
                               StructuralOpTrait;

class AncestorOneOf<list<string> ops>
    : ParamNativeOpTrait<"HasAncestor", !interleave(ops, ", ")>,
      StructuralOpTrait;

def SameVariadicOperandSize : GenInternalOpTrait<"SameVariadicOperandSize">;

def AttrSizedOperandSegments :
  NativeOpTrait<"AttrSizedOperandSegments">, StructuralOpTrait;

def NoRegionArguments : NativeOpTrait<"NoRegionArguments">, StructuralOpTrait;

class Successor<Pred condition, string descr = ""> :
    SuccessorConstraint<condition, descr>;

def AnySuccessor : Successor<?, "any successor">;

class VariadicSuccessor<Successor successor>
  : Successor<successor.predicate, successor.summary>;

class Region<Pred condition, string descr = ""> :
    RegionConstraint<condition, descr>;

def AnyRegion : Region<CPred<"true">, "any region">;

class SizedRegion<int numBlocks> : Region<
  CPred<"::llvm::hasNItems($_self, " # numBlocks # ")">,
  "region with " # numBlocks # " blocks"> {
  int blocks = numBlocks;
}

class MinSizedRegion<int numBlocks> : Region<
  CPred<"::llvm::hasNItemsOrMore($_self, " # numBlocks # ")">,
  "region with at least " # numBlocks # " blocks">;

class MaxSizedRegion<int numBlocks> : Region<
  CPred<"::llvm::hasNItemsOrLess($_self, " # numBlocks # ")">,
  "region with at most " # numBlocks # " blocks">;

class VariadicRegion<Region region>
  : Region<region.predicate, region.summary>;

def region;

def successor;

// Declares `static OpTy create(OpBuilder &builder, Location loc, p...)`. The body
// calls a more general `create`. In it, $_builder and $_loc are the first two
// parameters. If empty, the function is defined elsewhere.
class OpBuilder<dag p, code b = ""> {
  dag dagParams = p;
  code body = b;
}

class OpVariableDecorator;

class OpVariable<Constraint varConstraint, string desc = "",
                 list<OpVariableDecorator> varDecorators = []> {
  Constraint constraint = varConstraint;
  string summary = desc;
  list<OpVariableDecorator> decorators = varDecorators;
}

class Arg<Constraint constraint, string desc = "",
          list<OpVariableDecorator> decorators = []>
  : OpVariable<constraint, desc, decorators>;

class Res<Constraint constraint, string desc = "",
          list<OpVariableDecorator> decorators = []>
  : OpVariable<constraint, desc, decorators>;

class OpDocGroup {
  string summary;
  string description;
}

class Op<Dialect dialect, string mnemonic, list<Trait> props = []> {
  Dialect opDialect = dialect;
  string opName = mnemonic;
  string cppNamespace = dialect.cppNamespace;
  string summary = "";
  string description = "";
  OpDocGroup opDocGroup = ?;
  Partition partition = ?;
  dag arguments = (ins);
  dag results = (outs);
  dag regions = (region);
  dag successors = (successor);
  list<OpBuilder> builders = ?;
  string assemblyFormat = ?;
  bit hasCustomAssemblyFormat = 0;
  bit hasCustomPropertiesPrinter = 0;
  bit hasVerifier = 0;
  bit hasRegionVerifier = 0;
  bit hasCanonicalizer = 0;
  bit hasCanonicalizeMethod = 0;
  bit hasFolder = 0;
  bit useCustomPropertiesEncoding = 0;
  list<Trait> traits = props;
  code extraClassDeclaration = ?;
  code extraClassDefinition = ?;
}

class ElementCount<string name> :
  StrFunc<"llvm::cast<::cir::ShapedType>($" # name # ".getType())"
                                 ".getNumElements()">;

class AllMatchPred<list<string> values> :
  CPred<!if(!lt(!size(values), 2),
            "true",
            !foldl("(" # !head(values) # ")", !tail(values), acc, v,
                   acc # " == (" # v # ") && (" # v # ")")
              # " == (" # !head(values) # ")")>;

class AllMatchSameOperatorPred<list<string> names, string operator> :
    AllMatchPred<!foreach(n, names, !subst("$_self", "$" # n, operator))>;

class AllMatchSameOperatorTrait<list<string> names, string operator,
                                string summary> :
    PredOpTrait<
        "all of {" # !interleave(names, ", ") # "} have same " # summary,
        AllMatchSameOperatorPred<names, operator>> {
  list<string> values = names;
}

class AllTypesMatch<list<string> names> :
    AllMatchSameOperatorTrait<names, "$_self.getType()", "type">;

class TypesMatchWith<string summary, string lhsArg, string rhsArg,
                     string transform, string comparator = "std::equal_to<>()">
  : PredOpTrait<summary, CPred<
      comparator # "(" #
      !subst("$_self", "$" # lhsArg # ".getType()", transform) #
      ", $" # rhsArg # ".getType())">> {
  string lhs = lhsArg;
  string rhs = rhsArg;
  string transformer = transform;
}

class EnumCase<string sym, int intVal, string strVal, int widthVal> {
  string symbol = sym;
  int value = intVal;
  string str = strVal;
  int width = widthVal;
}

class I32EnumCase<string sym, int val, string str = sym>
  : EnumCase<sym, val, str, 32>;

class BitEnumCaseBase<string sym, int val, string str, int width> :
    EnumCase<sym, val, str, width>;

class BitEnumAttrCaseBase<I intType, string sym, int val, string str = sym> :
    BitEnumCaseBase<sym, val, str, intType.bitwidth>,
    SignlessIntegerAttrBase<intType, "case " #str>;

class I32BitEnumAttrCase<string sym, int val, string str = sym>
    : BitEnumAttrCaseBase<I32, sym, val, str>;

class BitEnumCaseNone<string sym, string str, int width>
    : BitEnumCaseBase<sym, 0, str, width>;

class I32BitEnumCaseNone<string sym, string str = sym>
  : BitEnumCaseNone<sym, str, 32>;

class I32BitEnumAttrCaseNone<string sym, string str = sym>
    : I32BitEnumAttrCase<sym, 0, str>;

class BitEnumCaseBit<string sym, int pos, string str, int width>
    : BitEnumCaseBase<sym, !shl(1, pos), str, width> {
  assert !and(!ge(pos, 0), !lt(pos, width)),
      "bit position larger than underlying storage";
}

class I32BitEnumCaseBit<string sym, int pos, string str = sym>
    : BitEnumCaseBit<sym, pos, str, 32>;

class BitEnumAttrCaseBit<I intType, string sym, int pos, string str = sym>
    : BitEnumAttrCaseBase<intType, sym, !shl(1, pos), str> {
  assert !and(!ge(pos, 0), !lt(pos, intType.bitwidth)),
      "bit position larger than underlying storage";
}

class I32BitEnumAttrCaseBit<string sym, int pos, string str = sym>
    : BitEnumAttrCaseBit<I32, sym, pos, str>;

class BitEnumCaseGroup<string sym, list<BitEnumCaseBase> cases, string str = sym>
    : BitEnumCaseBase<sym,
      !foldl(0, cases, value, bitcase, !or(value, bitcase.value)),
      str, !head(cases).width>;

class BitEnumAttrCaseGroup<I intType, string sym,
                           list<BitEnumCaseBase> cases, string str = sym>
    : BitEnumAttrCaseBase<intType, sym,
          !foldl(0, cases, value, bitcase, !or(value, bitcase.value)),
          str>;

class I32BitEnumAttrCaseGroup<string sym, list<BitEnumAttrCaseBase> cases,
                              string str = sym>
    : BitEnumAttrCaseGroup<I32, sym, cases, str>;

class EnumInfo<string name, string summaryValue, list<EnumCase> cases, int width> {
  string summary = summaryValue;
  string description =
        "Enum cases:\n" # !interleave(
          !foreach(case, cases,
              "* " # case.str  # " (`" # case.symbol # "`)"), "\n");
  string cppNamespace = "";
  string className = name;
  string cppType = cppNamespace # "::" # className;
  list<EnumCase> enumerants = cases;
  int bitwidth = width;
  string underlyingType = "uint" # width # "_t";
  string underlyingToSymbolFnName = "symbolize" # name;
  string stringToSymbolFnName = "symbolize" # name;
  string symbolToStringFnName = "stringify" # name;
  string symbolToStringFnRetType = "::llvm::StringRef";
  string maxEnumValFnName = "getMaxEnumValFor" # name;
}

class EnumAttrInfo<
    string name, list<EnumCase> cases, SignlessIntegerAttrBase baseClass> :
      EnumInfo<name, baseClass.summary, cases, !cast<I>(baseClass.valueType).bitwidth>,
      Attr<baseClass.predicate, baseClass.summary> {
  bit genSpecializedAttr = 1;
  Attr baseAttrClass = baseClass;
  string specializedAttrClassName = name # Attr;
  let predicate = !if(genSpecializedAttr,
    CPred<"::llvm::isa<" # cppNamespace # "::" # specializedAttrClassName # ">($_self)">,
    baseAttrClass.predicate);
  let storageType = !if(genSpecializedAttr,
    cppNamespace # "::" # specializedAttrClassName,
    baseAttrClass.storageType);
  let returnType = !if(genSpecializedAttr,
    cppNamespace # "::" # className,
    baseAttrClass.returnType);
  let constBuilderCall = !if(genSpecializedAttr,
    cppNamespace # "::" # specializedAttrClassName # "::get($_builder.getContext(), $0)",
    baseAttrClass.constBuilderCall);
  let valueType = baseAttrClass.valueType;
  string parameterParser = ?;
  string parameterPrinter = ?;
}

class IntEnum<string name, string summary, list<EnumCase> cases, int width>
    : EnumInfo<name,
      !if(!empty(summary), "allowed i" # width # " cases: " #
          !interleave(!foreach(case, cases, case.value), ", "),
          summary),
      cases, width>;

class I32Enum<string name, string summary, list<EnumCase> cases>
    : IntEnum<name, summary, cases, 32>;

class I64Enum<string name, string summary, list<EnumCase> cases>
    : IntEnum<name, summary, cases, 64>;

class BitEnumBase<list<BitEnumCaseBase> cases> {
  int validBits = !foldl(0, cases, value, bitcase, !or(value, bitcase.value));
  string separator = "|";
  assert !match(separator, "^( *[|,] *| +)$"),
      "separator must be '|', ',', or a space ' '";
  bit printBitEnumPrimaryGroups = 0;
  bit printBitEnumQuoted = 0;
}

class BitEnum<string name, string summary, list<BitEnumCaseBase> cases, int width>
    : EnumInfo<name, summary, cases, width>, BitEnumBase<cases> {
  let symbolToStringFnRetType = "std::string";
}

class I32BitEnum<string name, string summary,
                     list<BitEnumCaseBase> cases>
    : BitEnum<name, summary, cases, 32>;

class EnumParameter<EnumInfo enumInfo>
    : AttrParameter<enumInfo.cppNamespace # "::" # enumInfo.className,
                    "an enum of type " # enumInfo.className> {
  EnumInfo enum = enumInfo;
  let parser = !if(!isa<EnumAttrInfo>(enumInfo),
    !cast<EnumAttrInfo>(enumInfo).parameterParser, ?);
  let printer = !if(!isa<EnumAttrInfo>(enumInfo),
    !cast<EnumAttrInfo>(enumInfo).parameterPrinter, ?);
}

class EnumAttr<Dialect dialect, EnumInfo enumInfo, string name = "",
               list <Trait> traits = []>
    : AttrDef<dialect, enumInfo.className, traits> {
  let summary = enumInfo.summary;
  let description = enumInfo.description;
  EnumInfo enum = enumInfo;
  let cppNamespace = enumInfo.cppNamespace;
  let constBuilderCall = cppNamespace # "::" # cppClassName #
                         "::get($_builder.getContext(), $0)";
  let returnType = enumInfo.cppNamespace # "::" # enumInfo.className;
  let convertFromStorage = "$_self.getValue()";
  let parameters = (ins EnumParameter<enumInfo>:$value);
  let mnemonic = name;
  let assemblyFormat = "`<` $value `>`";
}

class EnumProp<EnumInfo enumInfo> : Property<enumInfo.cppType, enumInfo.summary> {
  EnumInfo enum = enumInfo;
  let description = enum.description;
  let predicate = !if(
    !isa<BitEnumBase>(enum),
    CPred<"(static_cast<" # enum.underlyingType # ">($_self) & ~" # !cast<BitEnumBase>(enum).validBits # ") == 0">,
    Or<!foreach(case, enum.enumerants, CPred<"$_self == " # enum.cppType # "::" # case.symbol>)>);
  let convertFromAttribute = [{
    auto intAttr = ::cir::dyn_cast_if_present<::cir::IntegerAttr>($_attr);
    if (!intAttr) {
      return $_diag() << "expected IntegerAttr storage for }] #
        enum.cppType # [{";
    }
    $_storage = static_cast<}] # enum.cppType # [{>(intAttr.getValue().getZExtValue());
    return ::cir::success();
  }];
  let convertToAttribute = [{
    return ::cir::IntegerAttr::get(::cir::IntegerType::get($_ctxt, }] # enum.bitwidth
      # [{), static_cast<}] # enum.underlyingType #[{>($_storage));
  }];
  let optionalParser = [{
    auto value = ::cir::FieldParser<std::optional<}] # enum.cppType # [{>>::parse($_parser);
    if (::cir::failed(value))
      return ::cir::failure();
    if (!(value->has_value()))
      return std::nullopt;
    $_storage = std::move(**value);
  }];
}

class DefaultValuedEnumProp<EnumInfo enumInfo, EnumCase case>
    : EnumProp<enumInfo> {
  assert !not(!empty(!filter(c, enumInfo.enumerants, !eq(c, case)))),
      "default `" # case.symbol # "` is not a case of " # enumInfo.cppType;
  let defaultValue = enumInfo.cppType # "::" # case.symbol;
}

#endif // CLANG_CIR_IR_BASE_TD
