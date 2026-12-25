//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Interfaces of the operations and types.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_INTERFACES_TD
#define CLANG_CIR_IR_INTERFACES_TD

include "clang/CIR/IR/Base.td"

//===----------------------------------------------------------------------===//
// Control flow
//===----------------------------------------------------------------------===//

def BranchOpInterface : OpInterface<"BranchOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::SuccessorOperands", "getSuccessorOperands", (ins "unsigned":$index)>,
    InterfaceMethod<"", "::cir::Block *", "getSuccessorForOperands", (ins "::llvm::ArrayRef<::cir::Attribute>":$operands), [{}], [{
      return nullptr;
    }]>,
  ];
  let verify = "return ::cir::detail::verifyBranchOpInterface($_op);";
}

def RegionBranchOpInterface : OpInterface<"RegionBranchOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::OperandRange", "getEntrySuccessorOperands", (ins "::cir::RegionSuccessor":$successor), [{}], [{
      auto operandEnd = $_op.getOperation()->operand_end();
      return ::cir::OperandRange(operandEnd, operandEnd);
    }]>,
    InterfaceMethod<"", "void", "getEntrySuccessorRegions",
      (ins "::llvm::ArrayRef<::cir::Attribute>":$operands, "::llvm::SmallVectorImpl<::cir::RegionSuccessor> &":$regions), [{}], [{
      $_op.getSuccessorRegions(::cir::RegionBranchPoint::parent(), regions);
    }]>,
    InterfaceMethod<"", "void", "getSuccessorRegions",
      (ins "::cir::RegionBranchPoint":$point, "::llvm::SmallVectorImpl<::cir::RegionSuccessor> &":$regions)>,
    InterfaceMethod<"", "::cir::ValueRange", "getSuccessorInputs", (ins "::cir::RegionSuccessor":$successor), [{}], [{
      return ::cir::ValueRange();
    }]>,
  ];
  let extraClassDeclaration = [{
    ::cir::OperandRange getSuccessorOperands(::cir::RegionBranchPoint src, ::cir::RegionSuccessor dest);
    // The op itself, then the terminators of its regions.
    ::llvm::SmallVector<::cir::RegionBranchPoint> getAllRegionBranchPoints();
    void getPredecessors(::cir::RegionSuccessor successor, ::llvm::SmallVectorImpl<::cir::RegionBranchPoint> &predecessors);
  }];
  let verify = "return ::cir::detail::verifyRegionBranchOpInterface($_op);";
  let verifyWithRegions = 1;
}

def RegionBranchTerminatorOpInterface : OpInterface<"RegionBranchTerminatorOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::MutableOperandRange", "getMutableSuccessorOperands", (ins "::cir::RegionSuccessor":$point), [{}], [{
      return ::cir::MutableOperandRange($_op.getOperation());
    }]>,
    InterfaceMethod<"", "void", "getSuccessorRegions",
      (ins "::llvm::ArrayRef<::cir::Attribute>":$operands, "::llvm::SmallVectorImpl<::cir::RegionSuccessor> &":$regions), [{}], [{
      ::cir::detail::getTerminatorSuccessorRegions($_op.getOperation(), regions);
    }]>,
  ];
  let extraClassDeclaration = [{
    ::cir::OperandRange getSuccessorOperands(::cir::RegionSuccessor point) {
      return getMutableSuccessorOperands(point);
    }
  }];
}

def ReturnLike : TraitList<[
  DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface>, NativeOpTrait<"ReturnLike">,
]>;

def LoopLikeOpInterface : OpInterface<"LoopLikeOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::llvm::SmallVector<::cir::Region *>", "getLoopRegions", (ins)>,
  ];
}

//===----------------------------------------------------------------------===//
// Calls, functions and symbols
//===----------------------------------------------------------------------===//

def ArgAndResultAttrsOpInterface : OpInterface<"ArgAndResultAttrsOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::ArrayAttr", "getArgAttrsAttr", (ins)>,
    InterfaceMethod<"", "::cir::ArrayAttr", "getResAttrsAttr", (ins)>,
    InterfaceMethod<"", "void", "setArgAttrsAttr", (ins "::cir::ArrayAttr":$attrs)>,
    InterfaceMethod<"", "void", "setResAttrsAttr", (ins "::cir::ArrayAttr":$attrs)>,
    InterfaceMethod<"", "::cir::Attribute", "removeArgAttrsAttr", (ins)>,
    InterfaceMethod<"", "::cir::Attribute", "removeResAttrsAttr", (ins)>,
  ];
}

def CallOpInterface : OpInterface<"CallOpInterface", [ArgAndResultAttrsOpInterface]> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::OperandRange", "getArgOperands">,
    InterfaceMethod<"", "::cir::MutableOperandRange", "getArgOperandsMutable">,
  ];
}

def CallableOpInterface : OpInterface<"CallableOpInterface", [ArgAndResultAttrsOpInterface]> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::Region *", "getCallableRegion">,
    InterfaceMethod<"", "::llvm::ArrayRef<::cir::Type>", "getArgumentTypes">,
    InterfaceMethod<"", "::llvm::ArrayRef<::cir::Type>", "getResultTypes">,
  ];
}

def Symbol : OpInterface<"SymbolOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::StringAttr", "getNameAttr", (ins), [{}], "return $_op.getSymNameAttr();">,
    InterfaceMethod<"", "void", "setSymbolName", (ins "::cir::StringAttr":$name), [{}], [{
      ::cir::SymbolTable::setSymbolName($_op.getOperation(), name);
    }]>,
    InterfaceMethod<"", "::cir::SymbolTable::Visibility", "getVisibility", (ins), [{}], [{
      return ::cir::SymbolTable::getSymbolVisibility($_op.getOperation());
    }]>,
    InterfaceMethod<"", "void", "setVisibility", (ins "::cir::SymbolTable::Visibility":$vis), [{}], [{
      ::cir::SymbolTable::setSymbolVisibility($_op.getOperation(), vis);
    }]>,
    InterfaceMethod<"", "::cir::SymbolTable::UseRange", "getSymbolUses", (ins "::cir::Operation *":$from), [{}], [{
      return ::cir::SymbolTable::getSymbolUses($_op.getOperation(), from);
    }]>,
    InterfaceMethod<"", "bool", "symbolKnownUseEmpty", (ins "::cir::Operation *":$from), [{}], [{
      return ::cir::SymbolTable::symbolKnownUseEmpty($_op.getOperation(), from);
    }]>,
    InterfaceMethod<"", "void", "replaceAllSymbolUses", (ins "::cir::StringAttr":$newSymbol, "::cir::Operation *":$from), [{}], [{
      ::cir::SymbolTable::replaceAllSymbolUses($_op.getOperation(), newSymbol, from);
    }]>,
    InterfaceMethod<"", "bool", "isDeclaration", (ins), [{}], "return false;">,
  ];
  let extraSharedClassDeclaration = [{
    using Visibility = ::cir::SymbolTable::Visibility;
    ::llvm::StringRef getName() { return $_op.getNameAttr().getValue(); }
    bool isNested() { return $_op.getVisibility() == Visibility::Nested; }
    bool isPrivate() { return $_op.getVisibility() == Visibility::Private; }
    bool isPublic() { return $_op.getVisibility() == Visibility::Public; }
    void setNested() { $_op.setVisibility(Visibility::Nested); }
    void setPrivate() { $_op.setVisibility(Visibility::Private); }
    void setPublic() { $_op.setVisibility(Visibility::Public); }
  }];
  let verify = "return ::cir::detail::verifySymbol($_op, $_op.isDeclaration());";
}

def SymbolUserOpInterface : OpInterface<"SymbolUserOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::llvm::LogicalResult", "verifySymbolUses", (ins "::cir::SymbolTableCache &":$symbolTables)>,
  ];
}

def SymbolName : NativeOpTrait<"SymbolName">;
def SymbolVisibility : NativeOpTrait<"SymbolVisibility">;
def SymbolTable : NativeOpTrait<"SymbolTable">;

def FunctionOpInterface : OpInterface<"FunctionOpInterface", [Symbol, CallableOpInterface]> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::Type", "getFunctionType">,
    InterfaceMethod<"", "void", "setFunctionTypeAttr", (ins "::cir::TypeAttr":$type)>,
    InterfaceMethod<"", "::cir::Type", "cloneTypeWith", (ins "::cir::TypeRange":$inputs, "::cir::TypeRange":$results), [{}], [{
      return $_op.getFunctionType().clone(inputs, results);
    }]>,
    InterfaceMethod<"", "::llvm::LogicalResult", "verifyType", (ins), [{}], "return ::llvm::success();">,
  ];
  let extraSharedClassDeclaration = [{
    using BlockListType = ::cir::Region::BlockListType;
    using iterator = BlockListType::iterator;
    bool isExternal() { return empty(); }
    ::cir::Region &getFunctionBody() { return $_op->getRegion(0); }
    void eraseBody() {
      getFunctionBody().dropAllReferences();
      getFunctionBody().getBlocks().clear();
    }
    BlockListType &getBlocks() { return getFunctionBody().getBlocks(); }
    iterator begin() { return getFunctionBody().begin(); }
    iterator end() { return getFunctionBody().end(); }
    bool empty() { return getFunctionBody().empty(); }
    ::cir::Block &back() { return getFunctionBody().back(); }
    ::cir::Block &front() { return getFunctionBody().front(); }
    ::cir::Block *addEntryBlock() { return ::cir::function_interface_impl::addEntryBlock($_op.getOperation(), $_op.getArgumentTypes()); }
    ::cir::Block *addBlock() { getFunctionBody().push_back(new ::cir::Block()); return &back(); }
    void setType(::cir::Type newType) { $_op.setFunctionTypeAttr(::cir::TypeAttr::get(newType)); }
    unsigned getNumArguments() { return $_op.getArgumentTypes().size(); }
    unsigned getNumResults() { return $_op.getResultTypes().size(); }
    ::cir::BlockArgument getArgument(unsigned idx) { return getFunctionBody().getArgument(idx); }
    ::llvm::MutableArrayRef<::cir::BlockArgument> getArguments() { return getFunctionBody().getArguments(); }
    ::cir::DictionaryAttr getArgAttrDict(unsigned index) { return ::cir::function_interface_impl::getAttrDict($_op.getArgAttrsAttr(), index); }
    ::cir::DictionaryAttr getResultAttrDict(unsigned index) { return ::cir::function_interface_impl::getAttrDict($_op.getResAttrsAttr(), index); }
    ::llvm::ArrayRef<::cir::NamedAttribute> getArgAttrs(unsigned index) { return ::cir::function_interface_impl::getAttrs($_op.getArgAttrsAttr(), index); }
    ::llvm::ArrayRef<::cir::NamedAttribute> getResultAttrs(unsigned index) { return ::cir::function_interface_impl::getAttrs($_op.getResAttrsAttr(), index); }
    ::cir::ArrayAttr getAllArgAttrs() { return $_op.getArgAttrsAttr(); }
    ::cir::ArrayAttr getAllResultAttrs() { return $_op.getResAttrsAttr(); }
    void getAllArgAttrs(::llvm::SmallVectorImpl<::cir::DictionaryAttr> &result) { ::cir::function_interface_impl::getAllAttrDicts($_op.getArgAttrsAttr(), $_op.getNumArguments(), $_op->getContext(), result); }
    void getAllResultAttrs(::llvm::SmallVectorImpl<::cir::DictionaryAttr> &result) { ::cir::function_interface_impl::getAllAttrDicts($_op.getResAttrsAttr(), $_op.getResultTypes().size(), $_op->getContext(), result); }
    ::cir::Attribute getArgAttr(unsigned index, ::llvm::StringRef name) { ::cir::DictionaryAttr d = getArgAttrDict(index); return d ? d.get(name) : nullptr; }
    ::cir::Attribute getResultAttr(unsigned index, ::llvm::StringRef name) { ::cir::DictionaryAttr d = getResultAttrDict(index); return d ? d.get(name) : nullptr; }
    template <typename AttrClass> AttrClass getArgAttrOfType(unsigned index, ::llvm::StringRef name) { return ::llvm::dyn_cast_or_null<AttrClass>(getArgAttr(index, name)); }
    template <typename AttrClass> AttrClass getResultAttrOfType(unsigned index, ::llvm::StringRef name) { return ::llvm::dyn_cast_or_null<AttrClass>(getResultAttr(index, name)); }
    void setArgAttrs(unsigned index, ::cir::DictionaryAttr attrs) { $_op.setArgAttrsAttr(::cir::function_interface_impl::replaceAttrDict($_op.getArgAttrsAttr(), $_op.getNumArguments(), index, attrs)); }
    void setResultAttrs(unsigned index, ::cir::DictionaryAttr attrs) { $_op.setResAttrsAttr(::cir::function_interface_impl::replaceAttrDict($_op.getResAttrsAttr(), $_op.getResultTypes().size(), index, attrs)); }
    void setArgAttrs(unsigned index, ::llvm::ArrayRef<::cir::NamedAttribute> attrs) { setArgAttrs(index, ::cir::DictionaryAttr::get($_op->getContext(), attrs)); }
    void setResultAttrs(unsigned index, ::llvm::ArrayRef<::cir::NamedAttribute> attrs) { setResultAttrs(index, ::cir::DictionaryAttr::get($_op->getContext(), attrs)); }
    void setAllArgAttrs(::llvm::ArrayRef<::cir::DictionaryAttr> attrs) { $_op.setArgAttrsAttr(::cir::function_interface_impl::getAttrDictArray($_op->getContext(), attrs)); }
    void setAllResultAttrs(::llvm::ArrayRef<::cir::DictionaryAttr> attrs) { $_op.setResAttrsAttr(::cir::function_interface_impl::getAttrDictArray($_op->getContext(), attrs)); }
    void setAllArgAttrs(::cir::ArrayAttr attrs) { $_op.setArgAttrsAttr(attrs); }
    void setAllResultAttrs(::cir::ArrayAttr attrs) { $_op.setResAttrsAttr(attrs); }
    void setArgAttr(unsigned index, ::llvm::StringRef name, ::cir::Attribute value) { setArgAttrs(index, ::cir::function_interface_impl::setAttr($_op->getContext(), getArgAttrDict(index), name, value)); }
    void setResultAttr(unsigned index, ::llvm::StringRef name, ::cir::Attribute value) { setResultAttrs(index, ::cir::function_interface_impl::setAttr($_op->getContext(), getResultAttrDict(index), name, value)); }
    ::cir::Attribute removeArgAttr(unsigned index, ::llvm::StringRef name) { ::cir::Attribute a = getArgAttr(index, name); if (a) setArgAttr(index, name, nullptr); return a; }
    ::cir::Attribute removeResultAttr(unsigned index, ::llvm::StringRef name) { ::cir::Attribute a = getResultAttr(index, name); if (a) setResultAttr(index, name, nullptr); return a; }
  }];
  let verify = "return ::cir::detail::verifyFunctionOpInterface($_op);";
}

//===----------------------------------------------------------------------===//
// Type inference
//===----------------------------------------------------------------------===//

def InferTypeOpInterface : OpInterface<"InferTypeOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    // Appends the result types to `state`, whose operands, fields and regions
    // are complete.
    StaticInterfaceMethod<"", "::llvm::LogicalResult", "inferResultTypes", (ins "::cir::OperationState &":$state)>,
  ];
}

def SameOperandsAndResultType : NativeOpTrait<"SameOperandsAndResultType">;

//===----------------------------------------------------------------------===//
// Side effects
//===----------------------------------------------------------------------===//

class Resource<string resourceName> {
  string name = resourceName;
}
def DefaultResource : Resource<"::cir::SideEffects::DefaultResource">;
def AutomaticAllocationScopeResource : Resource<"::cir::SideEffects::AutomaticAllocationScopeResource">;

def MemoryEffectsOpInterface : OpInterface<"MemoryEffectOpInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "void", "getEffects", (ins "::llvm::SmallVectorImpl<::cir::MemoryEffects::EffectInstance> &":$effects)>,
  ];
  let extraClassDeclaration = [{
    template <typename Effect> bool hasEffect() {
      ::llvm::SmallVector<::cir::MemoryEffects::EffectInstance, 4> effects;
      getEffects(effects);
      return ::llvm::any_of(effects, [](const auto &it) { return ::llvm::isa<Effect>(it.getEffect()); });
    }
    template <typename Effect> bool onlyHasEffect() {
      ::llvm::SmallVector<::cir::MemoryEffects::EffectInstance, 4> effects;
      getEffects(effects);
      return !effects.empty() && ::llvm::all_of(effects, [](const auto &it) { return ::llvm::isa<Effect>(it.getEffect()); });
    }
    bool hasNoEffect() {
      ::llvm::SmallVector<::cir::MemoryEffects::EffectInstance, 4> effects;
      getEffects(effects);
      return effects.empty();
    }
    void getEffectsOnValue(::cir::Value value, ::llvm::SmallVectorImpl<::cir::MemoryEffects::EffectInstance> &effects) {
      getEffects(effects);
      ::llvm::erase_if(effects, [&](auto &it) { return it.getValue() != value; });
    }
  }];
}

class MemoryEffect<string effectName, Resource resourceReference> : OpVariableDecorator {
  string effect = effectName;
  string resource = resourceReference.name;
}
// The interface trait together with the op's operand-independent effects.
class MemoryEffects<list<MemoryEffect> staticEffects = []> : OpInterfaceTrait<"MemoryEffectOpInterface"> {
  let cppNamespace = "::cir";
  list<MemoryEffect> effects = staticEffects;
}

class MemAlloc<Resource resource> : MemoryEffect<"::cir::MemoryEffects::Allocate", resource>;
def MemAlloc : MemAlloc<DefaultResource>;
class MemFree<Resource resource> : MemoryEffect<"::cir::MemoryEffects::Free", resource>;
def MemFree : MemFree<DefaultResource>;
class MemRead<Resource resource> : MemoryEffect<"::cir::MemoryEffects::Read", resource>;
def MemRead : MemRead<DefaultResource>;
class MemWrite<Resource resource> : MemoryEffect<"::cir::MemoryEffects::Write", resource>;
def MemWrite : MemWrite<DefaultResource>;

def NoMemoryEffect : MemoryEffects<[]>;
def RecursiveMemoryEffects : NativeOpTrait<"HasRecursiveMemoryEffects">;
def RecursivelySpeculatableImplTrait : NativeOpTrait<"RecursivelySpeculatableImplTrait">;
def AlwaysSpeculatableImplTrait : NativeOpTrait<"AlwaysSpeculatableImplTrait">;

def ConditionallySpeculatable : OpInterface<"ConditionallySpeculatable"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::cir::Speculation::Speculatability", "getSpeculatability", (ins)>,
  ];
}

def AlwaysSpeculatable : TraitList<[ConditionallySpeculatable, AlwaysSpeculatableImplTrait]>;
def RecursivelySpeculatable : TraitList<[ConditionallySpeculatable, RecursivelySpeculatableImplTrait]>;
def Pure : TraitList<[AlwaysSpeculatable, NoMemoryEffect]>;

//===----------------------------------------------------------------------===//
// Attributes and types
//===----------------------------------------------------------------------===//

def TypedAttrInterface : AttrInterface<"TypedAttr"> {
  let cppNamespace = "::cir";
  let methods = [InterfaceMethod<"", "::cir::Type", "getType">];
}

// The size and alignment of a type. Ask DataLayout, which adds what does not
// depend on the class of the type.
def DataLayoutTypeInterface : TypeInterface<"DataLayoutTypeInterface"> {
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "::llvm::TypeSize", "getTypeSizeInBits", (ins "const ::cir::DataLayout &":$dataLayout)>,
    // In bytes.
    InterfaceMethod<"", "uint64_t", "getABIAlignment", (ins "const ::cir::DataLayout &":$dataLayout)>,
    InterfaceMethod<"", "uint64_t", "getPreferredAlignment", (ins "const ::cir::DataLayout &":$dataLayout), [{}], [{
      return $_type.getABIAlignment(dataLayout);
    }]>,
  ];
}
def MemorySpaceAttrInterface : AttrInterface<"MemorySpaceAttrInterface"> {
  let cppNamespace = "::cir::ptr";
}

#endif // CLANG_CIR_IR_INTERFACES_TD
