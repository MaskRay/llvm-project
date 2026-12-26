//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Translation of a CIR module to LLVM IR in one walk. The CIR is read and never
// changed, so an operation can always look at the CIR types and definitions of
// its operands.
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
#include "llvm/Support/SaveAndRestore.h"
#include <array>

namespace llvm {
class OpenMPIRBuilder;
}

namespace cir::direct {

class ModuleLowering {
public:
  ModuleLowering(Module module, llvm::Module &llvmModule);
  ~ModuleLowering();
  LogicalResult run(bool releaseBodies);
  // Lowers the body of `func`, unless that has started.
  LogicalResult lowerFunction(FuncOp func);

  // How many functions are being lowered, each for a call in the previous one.
  unsigned depth = 0;
  static constexpr unsigned maxDepth = 64;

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

  // The address of the block with the label. Null after an error.
  llvm::BlockAddress *getBlockAddress(BlockAddrInfoAttr label, Location loc);

  DenseMap<Block, llvm::BasicBlock *> blocks;
  // The functions with a label or the address of one.
  llvm::DenseSet<Operation> funcsWithLabels;
  // For the ValueMap of each function.
  std::vector<unsigned> valueIndices;
  // The blocks that exist because their address is taken, but are not lowered
  // yet.
  llvm::SmallPtrSet<Block, 4> addressedBlocks;
  // By function, the labels whose address is in an initializer or a constant.
  DenseMap<Attribute, llvm::SmallSetVector<LabelAttr, 4>> addressedLabels;

  // Returns __clang_call_terminate.
  llvm::Function *getTerminateFunction(llvm::Function &user);

  //===--------------------------------------------------------------------===//
  // OpenMP, LowerOpenMP.cpp
  //===--------------------------------------------------------------------===//

  llvm::OpenMPIRBuilder &getOMPBuilder();
  // The end of `func` if it is a mapper, or null.
  static OmpMapperOp getOMPMapperOp(FuncOp func) {
    return func.getBody().hasOneBlock()
               ? dyn_cast<OmpMapperOp>(func.getBody().front().getTerminator())
               : OmpMapperOp();
  }
  LogicalResult lowerOMPMapper(FuncOp func, OmpMapperOp op, llvm::Function &fn);
  // The mapper of an entry of a map, or null.
  template <typename MapOp>
  llvm::Function *getOMPMapper(MapOp op, unsigned entry);
  // Creates the entries of the kernels and variables in the offload table.
  void registerOMPOffloadEntries();
  LogicalResult emitOMPOffloadEntries();
  // What the host tells the runtime to identify a kernel.
  llvm::DenseMap<llvm::Function *, llvm::Constant *> ompKernelIds;
  llvm::Value *createOMPTypeId(llvm::IRBuilderBase &b, llvm::Value *info);
  // Placeholders for the addresses of blocks that extractOMPRegions moves.
  SmallVector<std::pair<llvm::WeakTrackingVH, llvm::WeakVH>> ompBlockAddresses;
  // Placeholders for the events of the tasks that extractOMPRegions creates.
  SmallVector<llvm::WeakTrackingVH> ompTaskEvents;
  // Moves the bodies of parallel constructs and tasks out of `fn`.
  void extractOMPRegions(llvm::Function &fn);

private:
  // Null until the first use.
  std::unique_ptr<llvm::OpenMPIRBuilder> ompBuilder;
  // Stands for llvm.eh.typeid.for in the regions to extract.
  llvm::Function *ompTypeIdFn = nullptr;

  LogicalResult declareGlobal(GlobalOp global);
  LogicalResult declareFunction(FuncOp func);
  // Adds the attributes that `options` asks for.
  void addLoweringOptionAttrs(llvm::Function &fn);
  void collectAddressedLabels();
  LogicalResult lowerAliases();
  LogicalResult lowerModuleAttrs();
  LogicalResult lowerCtorDtorList(AttrKey<ArrayAttr> key, StringRef globalName);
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
  DenseMap<Attribute, Block> labels;
  llvm::DenseSet<Operation> labeledFuncs;
  llvm::DenseSet<Operation> loweredFuncs;
  llvm::StringMap<llvm::Constant *> annotationStrings, annotationArgStrings;
  DenseMap<Attribute, llvm::Constant *> annotationArgs;
};

// What the values of a function lower to.
class ValueMap {
  SmallVector<std::pair<Value, llvm::Value *>> entries;
  // By value id, the index of its entry. An index may be from another function.
  std::vector<unsigned> &indices;

public:
  explicit ValueMap(std::vector<unsigned> &indices) : indices(indices) {}
  llvm::Value *lookup(Value value) const {
    unsigned id = value.getId();
    unsigned index = id < indices.size() ? indices[id] : 0;
    return index < entries.size() && entries[index].first == value
               ? entries[index].second
               : nullptr;
  }
  llvm::Value *&operator[](Value value) {
    unsigned id = value.getId();
    if (!lookup(value)) {
      if (id >= indices.size())
        indices.resize(llvm::NextPowerOf2(id));
      indices[id] = entries.size();
      entries.push_back({value, nullptr});
    }
    return entries[indices[id]].second;
  }
};

class FunctionLowering {
public:
  using Builder =
      llvm::IRBuilder<llvm::TargetFolder, llvm::IRBuilderCallbackInserter>;

  FunctionLowering(ModuleLowering &module, FuncOp func, llvm::Function &fn);
  LogicalResult run();
  template <typename Maps>
  LogicalResult lowerOMPMapper(llvm::IRBuilderBase::InsertPoint point,
                               llvm::Value *element, Maps &maps);

private:
  // The exception that a landing pad receives.
  struct Exception {
    llvm::Value *ptr, *typeId;
  };
  // A block that is entered with an exception. Its phis hold the exception
  // until all predecessors are known.
  struct ExceptionBlock {
    llvm::BasicBlock *block = nullptr;
    Exception exception;
  };

  // A terminator that leaves regions.
  struct Exit {
    enum Kind {
      Yield,
      Break,
      Continue,
      Return,
      Goto,
      CoReturn,
      CoroDestroy,
      NumKinds
    } kind;
    // The target of a goto.
    LabelAttr label = {};
    // The returned value, and the slot that holds it during cleanups if it
    // cannot be computed again after them.
    llvm::Value *value = nullptr;
    OpOperand *operand = nullptr;
    llvm::AllocaInst *slot = nullptr;
  };
  struct PendingExit {
    Exit exit;
    llvm::BasicBlock *from;
  };

  // What the terminators and exceptions in the region that is being lowered
  // reach. The scopes form a stack.
  struct Scope {
    enum Kind { Plain, Cleanup, Try, Terminate } kind;
    FunctionLowering &f;
    Scope *parent;
    unsigned depth;

    // Null if an outer scope handles the terminator.
    std::array<llvm::BasicBlock *, Exit::NumKinds> dests = {};
    // The successors of a cir.condition, or of a cir.ternary that is only a
    // branch condition.
    llvm::BasicBlock *trueDest = nullptr, *falseDest = nullptr;
    // Branches to `loopHead` carry the metadata.
    llvm::BasicBlock *loopHead = nullptr;
    llvm::MDNode *loopHints = nullptr;

    // Of a cleanup or try scope. `op` is a loop or a cir.cleanup, which covers
    // what follows it.
    Operation op = nullptr;
    Region cleanup = nullptr;
    // What follows the cleanup.
    llvm::BasicBlock *end = nullptr;
    // Whether the cleanup runs on `exits`, which wait for it.
    bool runsOnExit = false;
    SmallVector<PendingExit, 2> exits;

    // Whether exceptions that inner scopes resume enter `handler`.
    bool isEH;
    // Whether calls that throw unwind to `landingPad`.
    bool invokes;
    // The innermost outer scope with `invokes`.
    Scope *outerInvokes;
    // The innermost outer scope that handles exceptions.
    Scope *outerHandler;
    // Whether this or an outer scope has a handler or a cleanup that is worth a
    // landing pad.
    bool catches;
    llvm::BasicBlock *landingPad = nullptr;
    ExceptionBlock handler;
    // The exception to resume at the end of a cleanup.
    const Exception *resumed = nullptr;

    // Of a cir.coroutine and a cir.await.
    llvm::BasicBlock *coroutineExit = nullptr;
    llvm::Value *coroutineSave = nullptr;

    Scope(FunctionLowering &f, Kind kind = Plain)
        : kind(kind), f(f), parent(f.scope),
          depth(parent ? parent->depth + 1 : 0), isEH(kind == Terminate),
          invokes(kind == Terminate),
          outerInvokes(!parent || parent->invokes ? parent
                                                  : parent->outerInvokes),
          outerHandler(!parent || (parent->isEH && parent->kind != Cleanup)
                           ? parent
                           : parent->outerHandler),
          catches(parent && parent->catches) {
      f.scope = this;
    }
    Scope(const Scope &) = delete;
    ~Scope() { f.scope = parent; }
    void pop() { f.scope = parent; }
  };

  //===--------------------------------------------------------------------===//
  // Regions, LowerRegions.cpp
  //===--------------------------------------------------------------------===//

  llvm::BasicBlock *createBlock();
  // Appends `block` to the blocks emitted so far and continues there.
  void startBlock(llvm::BasicBlock *block);
  void continueIn(llvm::BasicBlock *block, Operation op = nullptr);
  void enterBlock(llvm::BasicBlock *block);
  llvm::BasicBlock *getBlock(Block block);
  llvm::BasicBlock *getNewBlock(Block block);
  LogicalResult lowerBlock(Block block);
  LogicalResult lowerRegion(Region region);
  FailureOr<llvm::BasicBlock *> createContinuation(Operation op);
  LogicalResult lowerLoop(LoopOpInterface op);
  LogicalResult lowerInScope(Operation op, Region body);
  LogicalResult lowerReachable(Region region, llvm::BasicBlock *entry);
  LogicalResult emitCondBr(Value cond, llvm::BasicBlock *trueDest,
                           llvm::BasicBlock *falseDest);

  void emitExit(const Exit &exit);
  LogicalResult emitReturns();
  // The stores to an alloca and its lifetime markers.
  struct SlotWrites {
    // Whether anything else but loads uses the alloca.
    bool escapes = false;
    // By block, the last operation that is or contains one.
    DenseMap<Block, Operation> last;
  };
  const SlotWrites &getWrites(Value slot);
  bool mayChangeBeforeEnd(LoadOp load, Region cleanup);
  Exit mergeExits(ArrayRef<PendingExit> exits, Region cleanup);
  LogicalResult emitMergedExit(Exit exit);
  void enterCleanup(Scope &s, Operation op, CleanupKindAttr kind,
                    Region cleanup);
  LogicalResult leaveCleanup(Scope &s);
  bool covers(const Scope &cleanup, Operation op);

  llvm::BasicBlock *getUnwindDest();
  ExceptionBlock createExceptionBlock(llvm::BasicBlock *block);
  void addPredecessor(const ExceptionBlock &dest, const Exception &e);
  void startHandler(ExceptionBlock &handler);
  void emitResume(const Exception &e);
  FailureOr<Exception> createLandingPad(const Scope &from);
  LogicalResult emitLandingPad(Scope &s);
  void emitTerminateCall(const Exception &e);
  LogicalResult emitTerminateBlocks();

  void addJumpTarget(Operation op);
  void collectLabels();
  void emitIndirectBranch();
  LogicalResult emitAlloca(AllocaOp op);
  llvm::AllocaInst *createEntryAlloca(llvm::Type *type, llvm::Align align);
  llvm::AllocaInst *getCleanupDestSlot();
  void forwardReturnSlot();
  llvm::BasicBlock &getAllocaBlock() {
    return allocaBlock ? *allocaBlock : fn.getEntryBlock();
  }

  //===--------------------------------------------------------------------===//
  // OpenMP, LowerOpenMP.cpp
  //===--------------------------------------------------------------------===//

  // What `detach` of the enclosing task points to.
  llvm::Value *ompEvent = nullptr;
  using InsertPoint = llvm::IRBuilderBase::InsertPoint;
  // Whether the threads of a GPU have to share the variables of the function.
  bool ompSharesMemory = false;
  // The variables of the region or function that are not on the stack, and
  // their sizes.
  SmallVector<std::pair<llvm::Value *, llvm::Value *>, 0> ompSharedVariables;
  // Where the code of a GPU's kernel starts.
  llvm::BasicBlock *ompKernelStart = nullptr;
  void enterOMPDeviceFunction();
  void leaveOMPDeviceFunction();
  void freeOMPSharedVariables();
  bool emitOMPSharedVariable(AllocaOp op);
  llvm::OpenMPIRBuilder &startOMP();
  template <typename MapOp, typename RuntimeArgs>
  void emitOMPMaps(MapOp op, RuntimeArgs &args);
  template <typename MapOp, typename Maps>
  void getOMPMaps(MapOp op, Maps &maps);
  LogicalResult continueAfterOMP(llvm::Expected<InsertPoint> point);
  llvm::Error lowerOMPBody(Region body, InsertPoint point);
  llvm::Error lowerOMPFunction(Region body, InsertPoint allocas,
                               InsertPoint point);
  // The body callbacks of OpenMPIRBuilder that call these.
  auto getOMPBody(Region body);
  auto getOMPFunction(Region body);
  llvm::Value *getOptional(Value value, llvm::Value *absent = nullptr) {
    return value ? get(value) : absent;
  }

  // Lowers `op` to instructions at the insertion point, or reports an error.
  LogicalResult lowerOp(Operation op);
#define LOWER_OP(Op) LogicalResult lower(Op op);
#include "LoweredOps.def"

  llvm::Value *get(Value value) {
    if (llvm::Value *v = values.lookup(value))
      return v;
    // Only unreachable code can precede the definition.
    return llvm::PoisonValue::get(m.convertType(value.getType(func.getBody())));
  }
  SmallVector<llvm::Value *> get(ValueRange range) {
    return llvm::map_to_vector(range, [&](Value v) { return get(v); });
  }
  // Sets what the only result of `op` lowers to.
  LogicalResult set(Operation op, llvm::Value *v) {
    assert(op.getNumResults() == 1 && "expected one result");
    values[op.getResult(0)] = v;
    return success();
  }
  llvm::BasicBlock *get(Block block) { return m.blocks.lookup(block); }
  // Makes the current block a predecessor of `dest` that passes `args`, and
  // returns the block to branch to. `seen` has the earlier successors of the
  // same terminator: a second edge with arguments needs a block of its own.
  llvm::BasicBlock *getTarget(Block dest, ValueRange args,
                              llvm::SmallPtrSetImpl<Block> &seen);

  // Between the value type and the type in memory.
  llvm::Value *emitFromMemory(llvm::Value *v, Type type);
  llvm::Value *emitToMemory(llvm::Value *v, Type type);
  // The alignment of an access that has none of its own.
  llvm::Align getMemoryAlign(Type type);
  llvm::Value *createIntCast(llvm::Value *v, unsigned width, bool isSigned) {
    return b.CreateIntCast(v, b.getIntNTy(width), isSigned);
  }
  // Lowers `op` to a call of the intrinsic with the same operands.
  LogicalResult lowerToIntrinsic(Operation op, llvm::Intrinsic::ID id,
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
  // Calls `callee`, or invokes it and continues in the normal destination if an
  // enclosing scope handles exceptions.
  llvm::CallBase *createCallOrInvoke(llvm::FunctionCallee callee,
                                     ArrayRef<llvm::Value *> args);
  // Attaches the metadata that extra attributes such as `cir.nosanitize` ask
  // for.
  LogicalResult attachMetadata(Operation op,
                               ArrayRef<llvm::Instruction *> instructions);

  ModuleLowering &m;
  FuncOp func;
  llvm::Function &fn;
  // The instructions of the current operation.
  SmallVector<llvm::Instruction *> inserted;
  Builder b;
  ValueMap values;
  Users users;
  DenseMap<Value, SlotWrites> slotWrites;

  Scope *scope = nullptr;
  // The blocks that return.
  SmallVector<PendingExit> returns;
  // Where startBlock puts blocks. Null for the end of the function.
  llvm::BasicBlock *insertBefore = nullptr;
  // By !cir.eh_token.
  DenseMap<Value, Exception> exceptions;
  bool hasLandingPad = false;
  // Whether the current operation is in another function, which must not be
  // inlined twice at a time.
  bool isInlining = false;
  llvm::BasicBlock *terminateLandingPad = nullptr;
  ExceptionBlock terminateHandler;
  DenseMap<Operation, llvm::BasicBlock *> caseBlocks;
  // By cir.cleanup, its scope.
  DenseMap<Operation, Scope *> cleanupScopes;
  // The scope at the start of the blocks of a cir.cleanup.scope, except the
  // first one.
  DenseMap<Block, Scope *> blockScopes;
  // The block after the previous operation if nothing reaches it.
  llvm::BasicBlock *deadBlock = nullptr;

  DenseMap<Attribute, LabelOp> labels;
  // The blocks and operations that have a label or a case, at any depth.
  llvm::SmallPtrSet<const void *, 8> jumpTargets;
  // The labels that a cir.indirect_goto may reach.
  llvm::SmallSetVector<LabelAttr, 4> addressedLabels;
  llvm::PHINode *indirectGoto = nullptr;

  // Where the static allocas are if that is not the entry block of the
  // function.
  llvm::BasicBlock *allocaBlock = nullptr;
  // The last one of the static allocas that start the function.
  llvm::AllocaInst *lastAlloca = nullptr;
  // Whether an operation other than an alloca, or one with regions, has been
  // lowered.
  bool isPastAllocas = false, isPastRegion = false;
  llvm::AllocaInst *cleanupDestSlot = nullptr;
  llvm::AllocaInst *returnSlot = nullptr;
  // The instruction behind a value that is loaded from the return slot, and the
  // value behind a store to it. They differ if the type in memory does.
  DenseMap<llvm::Value *, llvm::Value *> returnSlotAccesses;
};

// Whether the result of `op`, a cir.ternary or a cir.not, is only the condition
// of a branch. `op` is then lowered with the branch.
bool isBranchCondition(Operation op);
llvm::GlobalValue::LinkageTypes convertLinkage(GlobalLinkageKind linkage);
llvm::GlobalValue::VisibilityTypes convertVisibility(VisibilityKind visibility);
llvm::CallingConv::ID convertCallingConv(CallingConv cc);
llvm::MemoryEffects convertMemoryEffects(MemoryEffectsAttr effects);
llvm::FastMathFlags convertFastMathFlags(FastMathFlags flags);

} // namespace cir::direct

#endif // CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H
