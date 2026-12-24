//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The target-independent part of the direct -O0 code generator, which compiles
// an IR function to encoded instructions in two walks over it, without
// MachineInstrs. The result is a MachineFunction of ENCODED_CODE, CFI, label
// debug and inline asm instructions, so the AsmPrinter treats the function like
// any other. A function that is not supported is left to the regular pipeline.
//
// The first walk (analyze) counts the uses of each value and finds the values
// used outside their block. The second (compileBlock) selects instructions
// and assigns registers:
//
// * A static alloca has a fixed frame offset.
// * A value used only in its block lives in registers. It gets a frame slot
//   only when its register is needed for something else.
// * Any other value is stored to its slot where it is defined. Its registers
//   are then clean copies, which can be dropped without emitting code.
// * An address, a compare, or a load that can be folded into its user is
//   deferred: it emits nothing, and keeps its operands alive.
//
// Lowering code gets registers as RegLocks and never releases a value: the
// uses of the operands of an instruction are consumed after it is compiled.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_DIRECTCODEGEN_H
#define LLVM_CODEGEN_DIRECTCODEGEN_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/CallingConvLower.h"
#include "llvm/CodeGen/EncodedCode.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCDwarf.h"
#include "llvm/MC/MCInst.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/MathExtras.h"
#include <map>
#include <memory>
#include <optional>

namespace llvm {
class AsmPrinter;
class DirectCodeGen;
class GEPOperator;
class MCCodeEmitter;
class MCInstrInfo;
class TargetLowering;
class TargetMachine;

// Compiles one function.
class LLVM_ABI DirectCompiler {
public:
  // A register number chosen by the target. General-purpose registers are
  // below FirstFP.
  using RegId = uint8_t;
  static constexpr RegId FirstFP = 32, NumRegs = 64, NoReg = 0xff;
  static bool isFP(RegId R) { return R >= FirstFP; }

  // The type of a part of a value: a scalar in one register.
  struct PartTy {
    uint8_t Size = 0; // in bytes
    bool FP = false;
    bool I1 = false;
    // An integer of 3, 5, 6 or 7 bytes, which Clang uses to pass small structs.
    // It can be moved and extended, but has no arithmetic.
    bool isOdd() const { return !isPowerOf2_32(Size); }
  };
  static constexpr PartTy I64{8, false, false};

  // A type as one or two parts with their offsets in memory. An i128 has two
  // i64 parts, a struct or array one part per element.
  struct ValueTy {
    PartTy Parts[2];
    uint8_t Offsets[2] = {0, 0};
    uint8_t NumParts = 0;
    bool isScalar() const { return NumParts == 1; }
  };

  // Where the calling convention puts a part of an argument or return value.
  struct ABIPart {
    uint16_t Val; // argument number
    uint8_t Part;
    RegId Reg = NoReg; // or, if NoReg, on the stack at StackOff
    PartTy Ty;
    CCValAssign::LocInfo Ext = CCValAssign::Full;
    int32_t StackOff = 0;
    // The bytes to store at StackOff, as arguments may be packed.
    uint8_t StoreSize = 8;
    // For a byval argument, the size of the object at StackOff.
    std::optional<uint32_t> ByValSize = std::nullopt;
  };
  struct Signature {
    SmallVector<ABIPart, 6> Args;
    SmallVector<ABIPart, 2> Rets;
    uint32_t StackSize = 0;
    const char *Unsupported = nullptr;
  };

  // Encodings of instructions without fixups, by opcode and operands.
  class EncodingCache {
  public:
    static constexpr unsigned MaxOps = 8, MaxSize = 15;
    struct Entry {
      const MCSubtargetInfo *STI = nullptr;
      uint32_t Opcode;
      uint16_t Flags;
      uint8_t NumOps, ImmMask, Size;
      int64_t Ops[MaxOps];
      char Bytes[MaxSize + 1];
    };
    // Set Key to the key of I and return its place in the table, or null if I
    // cannot be cached.
    Entry *find(const MCInst &I, const MCSubtargetInfo &STI, Entry &Key);
    static bool matches(const Entry &E, const Entry &Key);
    void clear();

  private:
    static constexpr unsigned Size = 4096;
    std::unique_ptr<Entry[]> Table;
  };

  // State shared by the functions of a module.
  struct ModuleState {
    const DirectCodeGen *Pass = nullptr;
    AsmPrinter *AP = nullptr;
    bool Text = false;
    std::unique_ptr<MCCodeEmitter> Emitter;
    // Attribute lists and types are uniqued, so verdicts and signatures are
    // cached by address.
    DenseMap<const void *, bool> AttrVerdicts, CalleeVerdicts;
    DenseMap<std::pair<std::pair<const void *, const void *>, unsigned>,
             std::unique_ptr<Signature>>
        Signatures;
    // By global and PreferLocal; see symbol().
    DenseMap<std::pair<const GlobalValue *, unsigned>, MCSymbol *> Symbols;
    EncodingCache Encodings;
    EncodedCode Encoded;
    bool attrsHandled(AttributeList AL);
    // Whether the attributes of a callee's declaration allow a direct call.
    bool calleeHandled(AttributeList AL);
  };

  virtual ~DirectCompiler();

  // Compile the function into MF. On failure, FailReason says why and MF has
  // to be reset.
  bool run();
  std::string FailReason;
  bool failed() const { return !FailReason.empty(); }

protected:
  DirectCompiler(MachineFunction &MF, ModuleState &G, ArrayRef<RegId> GPOrder,
                 ArrayRef<RegId> FPOrder);

  void fail(const Twine &Reason) {
    if (!failed())
      FailReason = Reason.str();
  }
  void fail(StringRef Reason, const Type &Ty);

  MachineFunction &MF;
  const Function &F;
  const TargetMachine &TM;
  const TargetSubtargetInfo &STI;
  const TargetLowering &TLI;
  const TargetRegisterInfo &TRI;
  const MCInstrInfo &MII;
  const DataLayout &DL;
  MCContext &Ctx;
  ModuleState &G;

  //===--------------------------------------------------------------------===//
  // Registers
  //===--------------------------------------------------------------------===//

  // Keeps a register from being reused. A register that holds no value is free
  // when its last lock is gone.
  class RegLock {
  public:
    RegLock() = default;
    RegLock(RegLock &&O) : C(O.C), R(std::exchange(O.R, RegId(NoReg))) {}
    RegLock &operator=(RegLock &&O) {
      if (this != &O) {
        reset();
        C = O.C;
        R = std::exchange(O.R, RegId(NoReg));
      }
      return *this;
    }
    ~RegLock() { reset(); }
    operator RegId() const { return R; }
    void reset() {
      if (R != NoReg)
        C->unlock(std::exchange(R, RegId(NoReg)));
    }

  private:
    friend class DirectCompiler;
    RegLock(DirectCompiler &C, RegId R) : C(&C), R(R) { ++C.Locks[R]; }
    DirectCompiler *C = nullptr;
    RegId R = NoReg;
  };

  // A register for a temporary or a result. Hint is taken if it is free.
  RegLock alloc(bool FP, RegId Hint = NoReg);
  RegLock allocGP(RegId Hint = NoReg) { return alloc(false, Hint); }
  // Register R itself. A value in it moves elsewhere.
  RegLock claim(RegId R);

  //===--------------------------------------------------------------------===//
  // Values
  //===--------------------------------------------------------------------===//

  static constexpr int32_t NoSlot = INT32_MIN;
  struct ValInfo {
    enum KindTy : uint8_t { Normal, FrameObject, Address, Compare, Load };
    // Frame offset of the slot, 8 bytes per part, or of the frame object.
    int32_t Slot = NoSlot;
    // Uses to come in layout order. MaxUses sticks.
    uint16_t Uses = 0;
    RegId Reg[2] = {NoReg, NoReg};
    // Register that a call or return wants the value in.
    RegId Hint = NoReg;
    // Normal, a frame object, or what kind of instruction is deferred.
    KindTy Kind = Normal;
    // Used in another block, a PHI, or a dynamic alloca.
    bool Global = false;
    bool TwoParts = false;
    // Whether the slot holds the value, per part. For a Global value it does
    // wherever the value may be used.
    uint8_t Stored = 0;
  };
  static constexpr uint16_t MaxUses = UINT16_MAX;

  // The state of an argument or instruction, or null for other values.
  ValInfo *lookup(const Value *V) {
    if (auto *I = dyn_cast<Instruction>(V))
      return &Vals[NumArgs + I->getNumber()];
    if (auto *A = dyn_cast<Argument>(V))
      return &Vals[A->getArgNo()];
    return nullptr;
  }
  ValInfo &info(const Value *V) { return *lookup(V); }
  bool isDeferred(const Value *V, ValInfo::KindTy K) {
    ValInfo *VI = lookup(V);
    return VI && VI->Kind == K;
  }

  static bool classify(Type *T, PartTy &Ty);
  bool classify(Type *T, ValueTy &Ty) const;
  // The type of V, which must be a scalar, and not an odd one unless AllowOdd;
  // otherwise the function fails.
  PartTy scalarTy(const Value *V, bool AllowOdd = false);

  // The register holding a part of V, which the caller must not change. The
  // upper bits of a narrow integer are undefined and may be changed.
  RegLock use(const Value *V, unsigned Part = 0);
  // A register holding a part of V, which the caller may change.
  RegLock useMut(const Value *V, unsigned Part = 0, RegId Hint = NoReg);
  // Register R holding a part of V, which the caller may change.
  RegLock useIn(const Value *V, unsigned Part, RegId R);
  // The slot of a part of V if V is in no register, so that it can be read as
  // a memory operand; otherwise NoSlot.
  int32_t slotOnly(const Value *V, unsigned Part = 0);
  // A register holding the scalar V of type Ty extended to 64 bits, which the
  // caller may change.
  RegLock useExt(const Value *V, PartTy Ty, bool Signed, RegId Hint = NoReg);
  // Define a part of I as the content of R, a register from alloc, claim or
  // useMut. ZExt says that the bits above the type are zero.
  void def(const Value &I, RegLock R, bool ZExt = false, unsigned Part = 0);
  // Extend a narrow integer in its register to 64 bits.
  void zext(RegId R, PartTy Ty);
  void sext(RegId R, PartTy Ty);

  // A memory operand: a register, the frame, the stack pointer or a global,
  // plus Index * Scale + Disp.
  struct Addr {
    enum BaseTy : uint8_t { Reg, Frame, Stack, Global } Base = Reg;
    uint8_t Scale = 1;
    RegLock BaseReg, Index;
    const GlobalValue *GV = nullptr;
    int64_t Disp = 0;
    static Addr frame(int64_t Off) {
      Addr A;
      A.Base = Frame;
      A.Disp = Off;
      return A;
    }
  };
  // The operand to access P, or to compute it with lea.
  Addr address(const Value *P);
  // Load or store a part of any size.
  void loadPart(RegId R, PartTy Ty, const Addr &A, int64_t Off);
  void storePart(RegId R, PartTy Ty, const Addr &A, int64_t Off);
  // Copy Size bytes of a small object.
  void copyMemory(const Addr &Dst, const Addr &Src, uint64_t Size);

  // The slot of a part of VI, allocated if needed.
  int32_t slotFor(ValInfo &VI, unsigned Part = 0);
  // The register that a call or return wants I in, for alloc.
  RegId hint(const Value &I) { return info(&I).Hint; }

  //===--------------------------------------------------------------------===//
  // Code
  //===--------------------------------------------------------------------===//

  // Append I to the code.
  void emit(const MCInst &I);
  uint32_t offset() const { return Code.size(); }
  void cfi(const MCCFIInstruction &I) {
    if (!MF.needsFrameMoves())
      return;
    Events.push_back({offset(), Event::CFI});
    Events.back().Index = MF.addFrameInst(I);
  }
  MCSymbol *symbol(const GlobalValue &GV, bool PreferLocal);

  // A branch, whose target is a block or an offset. Pos is its place in Code.
  struct Branch {
    uint32_t Pos;
    uint32_t Target;
    const BasicBlock *BB;
    bool Conditional;
  };
  SmallVector<Branch, 0> Branches;
  uint32_t targetOf(const Branch &B) const {
    return B.BB ? BlockOffsets[B.BB->getNumber()] : B.Target;
  }

  // A condition in the flags: CC, or a combination of CC and CC2.
  struct Cond {
    enum CombineTy : uint8_t { One, Or, And } Combine = One;
    unsigned CC = 0, CC2 = 0;
  };
  Cond invert(Cond C) const;
  // Jump to BB, or forward if BB is null. Return the index of the branch.
  size_t jump(const BasicBlock *BB);
  // Jump to BB if C holds. Return the index of the first branch.
  size_t jumpIf(Cond C, const BasicBlock *BB);
  // Bind the forward branches [First, Last) to the current offset.
  void bindBranches(size_t First, size_t Last);
  // The block laid out after the current one, or null.
  const BasicBlock *NextBB = nullptr;

  SmallVector<char, 0> &Code;
  SmallVector<MCFixup, 0> &Fixups;
  EncodedCode &Encoded;

  // Things other than code, in the order of their offsets.
  struct Event {
    enum KindTy : uint8_t {
      Block,      // Ptr: BasicBlock; only with debug info
      CFI,        // Index: number of the frame instruction
      Row,        // Ptr: DILocation
      Label,      // Ptr: DbgLabelRecord
      LandingPad, // Index: number in Pads
      Invoke,     // the call begins; Index: number in Pads, or NoPad
      InvokeEnd,  // the call ends
      Throw,      // a call that may throw but is not in an invoke
      Flag,       // Index: MachineInstr flag of the code up to the next one
                  // or the next MachineBasicBlock
      Asm,        // Ptr: INLINEASM MachineInstr; Index: the bytes that stand
                  // for it in Code
    };
    static constexpr uint32_t NoPad = UINT32_MAX;
    uint32_t Offset;
    KindTy Kind;
    uint32_t Index = 0;
    const void *Ptr = nullptr;
  };
  SmallVector<Event, 16> Events;
  // Map all offsets after code was removed. NewOffset is called with
  // increasing offsets for each kind of record.
  void remapOffsets(function_ref<uint32_t(uint32_t)> NewOffset);

  // Whether to record the instructions, for text output or because of inline
  // asm. The assembler then resolves the branches.
  bool RecordInsts;
  // The recorded instruction at an offset, and a label at the final offset
  // Target as operand OpIdx of a branch.
  using TextInst = std::pair<uint32_t, MCInst>;
  TextInst *instAt(uint32_t Offset);
  void labelTarget(TextInst &I, unsigned OpIdx, uint32_t Target);

  // The largest area for stack arguments of a call. If a dynamic alloca moves
  // the stack pointer, each call allocates its own.
  uint32_t MaxCallFrame = 0;
  bool DynamicStack = false;
  bool HasCalls = false;
  // Frame offset of the stack protector guard, or NoSlot.
  int32_t GuardSlot = NoSlot;
  // While allocating the guard and the objects it guards.
  bool LayingOutGuarded = false;
  const Signature *Sig = nullptr;
  SmallVector<uint32_t, 0> BlockOffsets;

  // The assignment of the arguments and return value of a call to a function
  // of type FT.
  const Signature &signature(FunctionType *FT, AttributeList AL,
                             CallingConv::ID CC);
  // As signature, for the arguments of one variadic call.
  void computeSignature(Signature &S, ArrayRef<Type *> Args, Type *Ret,
                        AttributeList AL, CallingConv::ID CC, bool IsVarArg);
  // Call a runtime library function, defining the result of I.
  void callLibrary(const char *Name, ArrayRef<const Value *> Args,
                   const Instruction &I, Type *Ret);

  //===--------------------------------------------------------------------===//
  // Target hooks
  //===--------------------------------------------------------------------===//

  // Allocate bytes in the frame and return their offset, which is final.
  virtual int32_t allocFrame(uint64_t Size, Align Alignment) = 0;
  // The frame offset of an incoming stack argument.
  virtual int32_t incomingOffset(uint32_t StackOff) const = 0;
  // The offset of a frame object from the incoming stack arguments, once
  // finish() has run.
  virtual int64_t fixedObjectOffset(int64_t FrameOff) const = 0;
  virtual RegId regId(MCRegister R) const = 0;
  // The 64-bit general-purpose or a floating-point register that R stands for,
  // which may be one that is not allocated, or 0.
  virtual MCRegister fullReg(RegId R) const = 0;
  // Whether inline asm may use a register that is not allocated.
  enum class OtherReg {
    Scratch,     // It holds nothing between instructions.
    CalleeSaved, // It has to be saved.
    Fixed,       // It is needed by the code around the asm.
  };
  virtual OtherReg otherReg(RegId R) const = 0;
  virtual CCAssignFn *argAssignFn(CallingConv::ID CC, bool IsVarArg) const = 0;
  virtual CCAssignFn *retAssignFn(CallingConv::ID CC) const = 0;

  // The types of these accesses are not odd.
  virtual void load(RegId R, PartTy Ty, const Addr &A, int64_t Off = 0) = 0;
  // Load an integer narrower than 64 bits, other than i1, and sign-extend it.
  virtual void loadSigned(RegId R, PartTy Ty, const Addr &A) = 0;
  virtual void store(RegId R, PartTy Ty, const Addr &A, int64_t Off = 0) = 0;
  // Store an integer constant, or return false if it needs a register.
  virtual bool storeImm(int64_t Imm, PartTy Ty, const Addr &A,
                        int64_t Off = 0) = 0;
  // Dst = address A. Dst may be a register of A.
  virtual void lea(RegId Dst, const Addr &A) = 0;
  virtual void move(RegId Dst, RegId Src) = 0;
  virtual void moveImm(RegId R, uint64_t Imm) = 0;
  virtual void moveFPImm(RegId R, uint64_t Bits, PartTy Ty) = 0;
  // Dst = Src extended to 64 bits.
  virtual void extend(RegId Dst, RegId Src, PartTy Ty, bool Signed) = 0;
  // Dst = the sign bit of the 64-bit Src in all bits.
  virtual void signWord(RegId Dst, RegId Src) = 0;
  // Dst = the 64-bit Src shifted right, filling with zeros.
  virtual void shiftRight(RegId Dst, RegId Src, unsigned Amount) = 0;
  // Dst = Base + Index * Stride. Index may be changed.
  virtual void addScaled(RegId Dst, RegId Base, RegId Index,
                         int64_t Stride) = 0;
  // Dst = L op R on 64 bits, for add, sub and xor.
  virtual void binary64(unsigned Opcode, RegId Dst, RegId L, RegId R) = 0;
  // L = R on 64 bits unless L Pred R.
  virtual void minMax(RegId L, RegId R, CmpInst::Predicate Pred) = 0;

  // Whether an access of Size bytes takes Index * Stride + Disp.
  virtual bool foldsIndex(int64_t Stride, int64_t Disp, unsigned Size) const {
    return false;
  }
  // Whether User takes the value of the load L as a memory operand.
  virtual bool foldsLoad(const Instruction &User, const LoadInst &L) {
    return false;
  }
  // Whether GV can be a base of a memory operand.
  virtual bool isDirectGlobal(const GlobalValue &GV) const { return false; }

  // Emit a jump with an unresolved target.
  virtual void emitJump() = 0;
  virtual void emitJump(unsigned CC) = 0;
  virtual unsigned invertCC(unsigned CC) const = 0;
  virtual Cond compare(const CmpInst &I) = 0;
  // As condition, for a jump that follows immediately. The result may refer to
  // a register.
  virtual Cond branchCondition(const Value *V) { return condition(V); }
  // Test bit 0 of R.
  virtual Cond testBit(RegId R) = 0;
  // Compare R with a switch case; Greater compares as signed.
  virtual Cond compareImm(RegId R, bool Is64, int64_t Imm, bool Greater) = 0;
  // Set bit 0 of R to C. Return whether the other bits are zero.
  virtual bool setCC(RegId R, Cond C) = 0;

  virtual void prologue() = 0;
  virtual void epilogue() = 0;
  // Call __stack_chk_fail if the stack protector guard has changed.
  virtual void checkGuard() = 0;
  // Patch the frame size and resolve the branches.
  virtual void finish() = 0;
  // Call GV, or a library function, or the address in CalleeReg.
  virtual void emitCall(const GlobalValue *GV, const char *Library,
                        RegId CalleeReg) = 0;
  // Registers for the address of an indirect call.
  virtual RegId calleeReg() const = 0;
  // The register to return the pointer to a struct return area in, if any.
  virtual RegId structRetReg() const { return NoReg; }
  // Called before a variadic call.
  virtual void prepareVarArgCall(const Signature &S,
                                 SmallVectorImpl<RegLock> &Locks) {}
  virtual void emitTrap(bool Debug) = 0;
  virtual void compileAtomic(const Instruction &I) {
    fail(Twine("atomic ") + I.getOpcodeName());
  }
  // An operator on two-part integers, other than those of the runtime library.
  virtual void compileWide(const BinaryOperator &I) { fail("i128 operator"); }
  virtual Cond compareWide(const ICmpInst &I) {
    fail("i128 compare");
    return {};
  }
  // Add Bytes, a multiple of 16, to the stack pointer.
  virtual void adjustStack(int64_t Bytes) = 0;
  // Lower the stack pointer by Size bytes, align it down and copy it to Size.
  virtual void allocateStack(RegId Size, Align Alignment) = 0;
  // Mark a target of an indirect jump.
  virtual void emitLandingPad() {}

  virtual void compileBinary(const BinaryOperator &I) = 0;
  // A conversion that involves floating point.
  virtual void compileCast(const CastInst &I) = 0;
  virtual void compileSelect(const SelectInst &I) = 0;
  virtual void compileFNeg(const UnaryOperator &I) = 0;
  // Define part 0 of I as the result, and return the condition for overflow.
  virtual Cond compileOverflow(const WithOverflowInst &I, RegLock &Res) = 0;
  // An intrinsic that needs target instructions. The default is to call the
  // math library.
  virtual void compileTargetIntrinsic(const IntrinsicInst &I);
  // Append the memory operand of inline asm for A to Ops, and its registers to
  // Hold.
  virtual void asmMemory(Addr A, SmallVectorImpl<MachineOperand> &Ops,
                         SmallVectorImpl<RegLock> &Hold) = 0;
  // The bits of a floating-point value without the sign.
  RegLock magnitude(const Value *V, PartTy Ty);

  // Use the operands of I now rather than after it is compiled.
  void consumeOperands(const Instruction &I);
  Cond condition(const Value *V);
  void compileLoad(const LoadInst &I);

private:
  friend class RegLock;
  static constexpr uint32_t NoOwner = UINT32_MAX;

  void unlock(RegId R) {
    if (!--Locks[R] && Owner[R] == NoOwner)
      Used &= ~bit(R);
  }
  static uint64_t bit(RegId R) { return uint64_t(1) << R; }
  RegLock take(RegId R);
  void bind(ValInfo &VI, unsigned Part, RegId R);
  // Write a part of V to R, which the caller has locked.
  void readInto(RegId R, const Value *V, unsigned Part);
  void detach(RegId R);
  void evict(RegId R);
  void dropRegisters();
  void consume(const Value *V);
  void constantInto(RegId R, const Constant *C, unsigned Part);
  // Split GEP into a constant offset and variable indices with strides.
  bool decompose(const GEPOperator &GEP, int64_t &Disp,
                 SmallVectorImpl<std::pair<const Value *, int64_t>> &Vars);

  bool checkFunction();
  void computeOrder();
  void analyze();
  void hintOperands(const Instruction &I);
  void layoutStackProtector();
  void assignArguments();
  void compileBlock(const BasicBlock &BB);
  void compile(const Instruction &I);
  void buildMachineFunction();
  void recordDebugRecords(const Instruction &I);

  void compileAlloca(const AllocaInst &I);
  void compileDynamicAlloca(const AllocaInst &I);
  void compileStore(const StoreInst &I);
  void compileGEP(const GetElementPtrInst &I);
  void compileCmp(const CmpInst &I);
  void compileConversion(const CastInst &I);
  bool defersGEP(const GetElementPtrInst &I);
  void compileExtractValue(const ExtractValueInst &I);
  void compileInsertValue(const InsertValueInst &I);
  void compileInvokeEdges(const InvokeInst &I, uint32_t Pad);
  void compileCall(const CallBase &I);
  void compileInlineAsm(const CallBase &I, const InlineAsm &IA);
  // The register of RC that is part of R, or 0.
  MCRegister inClass(const TargetRegisterClass &RC, RegId R) const;
  RegLock allocIn(const TargetRegisterClass &RC);
  void compileIntrinsic(const IntrinsicInst &I);
  void compileLandingPad(const LandingPadInst &I);
  void compileResume(const ResumeInst &I);
  void compileRet(const ReturnInst &I);
  void compileCondBr(const CondBrInst &I);
  void compileSwitch(const SwitchInst &I);
  void lowerCall(const Signature &S, ArrayRef<const Value *> Args,
                 const Value *Callee, const char *Library, const Instruction &I,
                 bool IsVarArg, bool MayThrow, uint32_t Pad);

  void edge(const BasicBlock &Pred, const BasicBlock &Succ);
  void jumpTo(const BasicBlock &BB, bool Force = false);
  // Make registers available for edge code, which must not spill.
  void reserveForEdges();

  std::map<uint32_t, MCSymbol *> TargetLabels;
  ArrayRef<RegId> GPOrder, FPOrder;
  // Registers that hold a value or are locked.
  uint64_t Used = 0;
  // Registers whose value is also in its slot.
  uint64_t Clean = 0;
  // Registers whose bits above the type of their value are zero.
  uint64_t ZExt = 0;
  uint8_t Locks[NumRegs] = {};
  // Two times the index of the value in Vals, plus the part.
  uint32_t Owner[NumRegs];
  // By argument number, then by instruction number.
  SmallVector<ValInfo, 0> Vals;
  unsigned NumArgs;
  const Argument *SRetArg = nullptr;
  // Hold the exception pointer and selector at a landing pad.
  RegId ExceptionRegs[2] = {NoReg, NoReg};

  SmallVector<const BasicBlock *, 32> Order;
  // Where the callee-saved registers that inline asm uses are saved.
  DenseMap<unsigned, int32_t> SaveSlots;
  bool OperandsConsumed = false;
  // While moving PHI inputs, whose code is on one of several paths.
  bool OnEdge = false;
  // The debug location of the last Row.
  const DILocation *LastLoc = nullptr;
  // Blocks unwound to. A pad with PHIs has an entry per invoke.
  SmallVector<const BasicBlock *, 0> Pads;
  DenseMap<const BasicBlock *, uint32_t> PadIndex;

  // Debug info.
  bool RecordDebug = false;
  struct Variable {
    const DbgVariableRecord *Record;
    int64_t Offset;
    uint64_t Size;
    bool Indirect;
  };
  SmallVector<Variable, 0> Variables;
};

// The pass that compiles functions with a target's DirectCompiler.
class LLVM_ABI DirectCodeGen : public MachineFunctionPass {
public:
  ~DirectCodeGen() override;
  void getAnalysisUsage(AnalysisUsage &AU) const override;
  bool doInitialization(Module &M) override;
  bool runOnMachineFunction(MachineFunction &MF) override;

  // Whether A has no effect on the code, or its effect is implemented.
  virtual bool isHandledAttr(Attribute A) const;
  // Whether a function attribute of a callee changes how it is called.
  virtual bool changesCalls(Attribute A) const { return false; }

protected:
  // AsmPrinterID identifies the target's AsmPrinter pass.
  DirectCodeGen(char &ID, TargetMachine &TM, const DirectCodeGenOptions &Opts,
                AnalysisID AsmPrinterID);

  // The reason why functions of the module or subtarget have to go through the
  // regular pipeline, which implements an option or feature; or null.
  virtual const char *unsupportedModule(const Module &M) const {
    return nullptr;
  }
  // Module flags the target handles beyond the target-independent ones.
  virtual bool isHandledModuleFlag(const Module::ModuleFlagEntry &Flag) const {
    return false;
  }
  virtual const char *unsupportedSubtarget(const MachineFunction &MF) const = 0;
  virtual std::unique_ptr<DirectCompiler>
  createCompiler(MachineFunction &MF, DirectCompiler::ModuleState &G) = 0;

  TargetMachine &TM;

private:
  const char *checkModule(const Module &M);

  DirectCodeGenOptions Opts;
  AnalysisID AsmPrinterID;
  unsigned NumCompiled = 0;
  DirectCompiler::ModuleState G;
  // Unset until the first function.
  std::optional<const char *> ModuleVerdict;
};

} // namespace llvm

#endif
