//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Translation of a flat CIR module to LLVM IR in one walk. The CIR is read and
// never changed, so an operation can always look at the CIR types and
// definitions of its operands.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H
#define CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/ParamAttrs.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Analysis/TargetFolder.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include <array>

namespace cir::direct {

class ModuleLowering {
public:
  ModuleLowering(Module module, llvm::Module &llvmModule);
  LogicalResult run();

  Module module;
  llvm::Module &llvmModule;
  llvm::LLVMContext &ctx;
  DataLayout dl;
  SymbolTable symbols;
  // Null if the module has none.
  LoweringOptionsAttr options;

  //===--------------------------------------------------------------------===//
  // Types, LowerTypes.cpp. Null if the type is not supported.
  //===--------------------------------------------------------------------===//

  // The type of a value.
  llvm::Type *convertType(Type type);
  // The type in memory, which differs for bool, _BitInt and matrices.
  llvm::Type *convertTypeForMemory(Type type);
  // The type that a load or store of a value uses.
  llvm::Type *convertTypeForLoadStore(Type type);
  llvm::FunctionType *convertFunctionType(FuncType type) {
    return llvm::cast_or_null<llvm::FunctionType>(convertType(type));
  }
  llvm::PointerType *getPtrTy(unsigned addrSpace = 0) {
    return llvm::PointerType::get(ctx, addrSpace);
  }
  // Whether iM, M being the width in memory, is larger than M/8 bytes, so that
  // the memory type is an array of bytes.
  bool isSplitStorageBitInt(IntType type);
  // Reports that `type` is not supported.
  LogicalResult typeError(Location loc, Type type);

  //===--------------------------------------------------------------------===//
  // Constants, LowerConstants.cpp. Null after an error, which is reported at
  // `loc`.
  //===--------------------------------------------------------------------===//

  llvm::Constant *lowerConstant(Attribute attr, Location loc);
  llvm::Constant *lowerConstantForMemory(Attribute attr, Location loc);
  LogicalResult lowerGlobalInitializer(GlobalOp global);

  //===--------------------------------------------------------------------===//
  // Symbols
  //===--------------------------------------------------------------------===//

  // Null after an error if `name` is not a symbol of the module.
  llvm::GlobalValue *getGlobalValue(SymbolRefAttr name, Location loc);
  // As above, but a relative layout vtable that is defined under a local name
  // gives that definition instead of the alias.
  llvm::GlobalValue *getVTable(SymbolRefAttr name, Location loc);
  // The address of slot `slot` of the vtable `vtable` in `group`, a variable of
  // type `groupTy`. Null after an error.
  llvm::Constant *getVTableAddressPoint(llvm::Type *groupTy,
                                        llvm::GlobalValue *group,
                                        uint64_t vtable, int64_t slot,
                                        Location loc);

  // The runtime function `name`, declared before its user if it is new.
  llvm::FunctionCallee getRuntimeFunction(llvm::Function &user, StringRef name,
                                          llvm::FunctionType *type);

  //===--------------------------------------------------------------------===//
  // Attributes and metadata
  //===--------------------------------------------------------------------===//

  // Adds what an extra attribute of a cir.func or cir.call says about the
  // function. Ignores the ones named `cir.*`.
  void addFnAttr(llvm::AttrBuilder &attrs, NamedAttribute attr);
  // `argAttrs` and `resAttrs` as they are in cir.func and cir.call. Fails after
  // an error.
  FailureOr<llvm::AttributeList>
  lowerParamAttrs(ArrayAttr argAttrs, ArrayAttr resAttrs, Location loc);
  llvm::MDNode *lowerTBAATag(TBAATagAttr tag);
  llvm::MDNode *lowerTBAAStruct(ArrayAttr fields);
  // The !llvm.loop node of a branch, null if there are no hints.
  llvm::MDNode *lowerLoopHints(LoopHintAttr hints, Attribute loopId);
  // The type identifier of `internal` types is a distinct node.
  llvm::Metadata *getTypeId(StringAttr id, bool internal);
  // The name, file, line and arguments operands of the annotation intrinsics
  // and of llvm.global.annotations.
  std::array<llvm::Constant *, 4> getAnnotationOperands(AnnotationAttr attr,
                                                        Location loc);

  //===--------------------------------------------------------------------===//
  // Blocks
  //===--------------------------------------------------------------------===//

  // Creates the LLVM blocks of `func` if there are none yet.
  void createBlocks(FuncOp func);
  // The address of the block with the label. Null after an error.
  llvm::BlockAddress *getBlockAddress(BlockAddrInfoAttr label, Location loc);

  DenseMap<Block *, llvm::BasicBlock *> blocks;

private:
  LogicalResult declareGlobal(GlobalOp global);
  LogicalResult declareFunction(FuncOp func);
  LogicalResult lowerAliases();
  LogicalResult lowerModuleAttrs();
  LogicalResult lowerCtorDtorList(StringRef attrName, StringRef globalName);
  void lowerGlobalAnnotations();
  LogicalResult lowerOffloadEntries();
  llvm::MDNode *lowerTBAAType(TBAATypeDescriptorAttr type);
  llvm::GlobalVariable *createAnnotationGlobal(llvm::Constant *init,
                                               const Twine &name);
  llvm::Constant *getAnnotationString(StringRef str, bool isArg);
  llvm::Constant *getAnnotationArgs(ArrayAttr args);

  DenseMap<Type, llvm::Type *> types;
  // By the `argAttrs` and `resAttrs` of a cir.func or cir.call.
  DenseMap<std::pair<Attribute, Attribute>, llvm::AttributeList> paramAttrs;
  DenseMap<Attribute, llvm::MDNode *> tbaaTypes;
  DenseMap<Attribute, llvm::MDNode *> loopIds;
  DenseMap<Attribute, llvm::MDNode *> internalTypeIds;
  // The blocks of the labels of the functions in `labeledFuncs`.
  DenseMap<Attribute, Block *> labels;
  llvm::DenseSet<Operation *> labeledFuncs;
  llvm::StringMap<llvm::Constant *> annotationStrings, annotationArgStrings;
  DenseMap<Attribute, llvm::Constant *> annotationArgs;
};

// What the values of a function lower to, indexed by a number that is stored in
// the value.
class ValueMap {
  SmallVector<std::pair<Value, llvm::Value *>> entries;

public:
  llvm::Value *lookup(Value value) const {
    unsigned number = value.getImpl()->number;
    return number < entries.size() && entries[number].first == value
               ? entries[number].second
               : nullptr;
  }
  llvm::Value *&operator[](Value value) {
    if (!lookup(value)) {
      value.getImpl()->number = entries.size();
      entries.push_back({value, nullptr});
    }
    return entries[value.getImpl()->number].second;
  }
};

class FunctionLowering {
public:
  using Builder =
      llvm::IRBuilder<llvm::TargetFolder, llvm::IRBuilderCallbackInserter>;

  FunctionLowering(ModuleLowering &module, FuncOp func, llvm::Function &fn);
  LogicalResult run();

private:
  // Lowers `op` to instructions at the insertion point, or reports an error.
  LogicalResult lowerOp(Operation *op);
#define LOWER_OP(Op) LogicalResult lower(Op op);
#include "LoweredOps.def"

  llvm::Value *get(Value value) {
    if (llvm::Value *v = values.lookup(value))
      return v;
    // Only unreachable code can precede the definition.
    assert(isUnreachable && "use before definition");
    return llvm::PoisonValue::get(m.convertType(value.getType()));
  }
  SmallVector<llvm::Value *> get(ValueRange range) {
    return llvm::map_to_vector(range, [&](Value v) { return get(v); });
  }
  // Sets what the only result of `op` lowers to.
  LogicalResult set(Operation *op, llvm::Value *v) {
    assert(op->getNumResults() == 1 && "expected one result");
    values[op->getResult(0)] = v;
    return success();
  }
  llvm::BasicBlock *get(Block *block) { return m.blocks.lookup(block); }
  // Makes the current block a predecessor of `dest` that passes `args`, and
  // returns the block to branch to. `seen` has the earlier successors of the
  // same terminator: a second edge with arguments needs a block of its own.
  llvm::BasicBlock *getTarget(Block *dest, ValueRange args,
                              llvm::SmallPtrSetImpl<Block *> &seen);

  // Between the value type and the type in memory.
  llvm::Value *emitFromMemory(llvm::Value *v, Type type);
  llvm::Value *emitToMemory(llvm::Value *v, Type type);
  // The alignment of an access that has none of its own.
  llvm::Align getMemoryAlign(Type type);
  llvm::Value *createIntCast(llvm::Value *v, unsigned width, bool isSigned) {
    return b.CreateIntCast(v, b.getIntNTy(width), isSigned);
  }
  // Lowers `op` to a call of the intrinsic with the same operands.
  LogicalResult lowerToIntrinsic(Operation *op, llvm::Intrinsic::ID id,
                                 ArrayRef<llvm::Type *> overloads = {});
  // Calls the constrained intrinsic if `fenv` is set and `Opcode` otherwise.
  llvm::Value *createFPBinOp(llvm::Instruction::BinaryOps opcode,
                             llvm::Intrinsic::ID constrained, llvm::Value *lhs,
                             llvm::Value *rhs, FenvAttr fenv,
                             llvm::FastMathFlags fmf);
  // As above, for intrinsics with a constrained form. `constrained` is
  // not_intrinsic if there is none.
  llvm::Value *createFPIntrinsic(llvm::Intrinsic::ID id,
                                 llvm::Intrinsic::ID constrained,
                                 ArrayRef<llvm::Type *> overloads,
                                 ArrayRef<llvm::Value *> args, FenvAttr fenv,
                                 bool hasRounding, llvm::FastMathFlags fmf);
  LogicalResult lowerCallLike(Operation *op, Block *normalDest,
                              Block *unwindDest);
  // Attaches the metadata that extra attributes such as `cir.nosanitize` ask
  // for.
  LogicalResult attachMetadata(Operation *op,
                               ArrayRef<llvm::Instruction *> instructions);

  ModuleLowering &m;
  FuncOp func;
  llvm::Function &fn;
  // Whether the current block is unreachable from the entry.
  bool isUnreachable = false;
  // The instructions of the current operation.
  SmallVector<llvm::Instruction *> inserted;
  Builder b;
  ValueMap values;
  // The blocks that getTarget creates.
  llvm::SmallPtrSet<llvm::BasicBlock *, 4> extraBlocks;
};

llvm::GlobalValue::LinkageTypes convertLinkage(GlobalLinkageKind linkage);
llvm::GlobalValue::VisibilityTypes convertVisibility(VisibilityKind visibility);
llvm::CallingConv::ID convertCallingConv(CallingConv cc);
llvm::MemoryEffects convertMemoryEffects(MemoryEffectsAttr effects);
llvm::FastMathFlags convertFastMathFlags(FastMathFlags flags);

} // namespace cir::direct

#endif // CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H
