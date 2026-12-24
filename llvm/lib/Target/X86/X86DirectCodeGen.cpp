//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The X86 part of the direct -O0 code generator, for x86-64 ELF; see
// llvm/CodeGen/DirectCodeGen.h.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86EncodingOptimization.h"
#include "MCTargetDesc/X86MCAsmInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86.h"
#include "X86AsmPrinter.h"
#include "X86CallingConv.h"
#include "X86InstrInfo.h"
#include "X86Subtarget.h"
#include "X86TargetMachine.h"
#include "llvm/CodeGen/DirectCodeGen.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInstBuilder.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

namespace {
// General-purpose registers are numbered as in their encoding.
enum : uint8_t {
  RAX,
  RCX,
  RDX,
  RBX,
  RSP,
  RBP,
  RSI,
  RDI,
  R8,
  R9,
  R10,
  R11,
  R12,
  R15 = R12 + 3
};

constexpr uint8_t xmm(unsigned N) { return DirectCompiler::FirstFP + N; }

// Argument registers come last, so that call operands rarely have to move, but
// before xmm8-xmm15, which need a REX prefix.
constexpr uint8_t AllocGP[] = {RAX, R10, R11, R9, R8, RCX, RDX, RSI, RDI};
constexpr uint8_t AllocFP[] = {
    xmm(7), xmm(6), xmm(5),  xmm(4),  xmm(3),  xmm(2),  xmm(1),  xmm(0),
    xmm(8), xmm(9), xmm(10), xmm(11), xmm(12), xmm(13), xmm(14), xmm(15)};
constexpr uint8_t ArgGP[] = {RDI, RSI, RDX, RCX, R8, R9};

class X86DirectCompiler final : public DirectCompiler {
public:
  X86DirectCompiler(MachineFunction &MF, ModuleState &G, bool IBT)
      : DirectCompiler(MF, G, AllocGP, AllocFP),
        ST(MF.getSubtarget<X86Subtarget>()), IBT(IBT) {}

private:
  const X86Subtarget &ST;
  // Whether targets of indirect branches begin with endbr64.
  const bool IBT;
  // Bytes below rbp, without outgoing arguments.
  uint64_t FrameSize = 0;
  // Offsets of "sub rsp, imm32" and of each "mov rsp, rbp".
  uint32_t SubSP = 0;
  SmallVector<uint32_t, 4> RestoreSP;
  // The register save area of a variadic function.
  int32_t RegSaveArea = 0;
  // The variable of a __tls_get_addr call.
  const MCSymbol *TLSSym = nullptr;

  //===--------------------------------------------------------------------===//
  // Instructions
  //===--------------------------------------------------------------------===//

  struct Mem {
    MCRegister Base, Index, Segment;
    unsigned Scale = 1;
    int64_t Disp = 0;
    const MCExpr *Expr = nullptr;
  };
  struct Operand {
    enum { Register, Immediate, Memory } Kind;
    RegId R = NoReg;
    int64_t Imm = 0;
    const Mem *M = nullptr;
    Operand(RegId R) : Kind(Register), R(R) {}
    Operand(const RegLock &R) : Kind(Register), R(R) {}
    Operand(const Mem &M) : Kind(Memory), M(&M) {}
    static Operand imm(int64_t V) {
      Operand O(NoReg);
      O.Kind = Immediate;
      O.Imm = V;
      return O;
    }
  };

  static MCRegister physReg(RegId R, unsigned RegClass) {
    if (isFP(R))
      return X86::XMM0 + (R - FirstFP);
    static const MCPhysReg GR64[] = {X86::RAX, X86::RCX, X86::RDX, X86::RBX,
                                     X86::RSP, X86::RBP, X86::RSI, X86::RDI,
                                     X86::R8,  X86::R9,  X86::R10, X86::R11,
                                     X86::R12, X86::R13, X86::R14, X86::R15};
    static const MCPhysReg GR32[] = {
        X86::EAX,  X86::ECX,  X86::EDX,  X86::EBX, X86::ESP,  X86::EBP,
        X86::ESI,  X86::EDI,  X86::R8D,  X86::R9D, X86::R10D, X86::R11D,
        X86::R12D, X86::R13D, X86::R14D, X86::R15D};
    static const MCPhysReg GR16[] = {X86::AX,  X86::CX,  X86::DX,   X86::BX,
                                     X86::SP,  X86::BP,  X86::SI,   X86::DI,
                                     X86::R8W, X86::R9W, X86::R10W, X86::R11W};
    static const MCPhysReg GR8[] = {X86::AL,  X86::CL,  X86::DL,   X86::BL,
                                    X86::SPL, X86::BPL, X86::SIL,  X86::DIL,
                                    X86::R8B, X86::R9B, X86::R10B, X86::R11B};
    switch (RegClass) {
    case X86::GR8RegClassID:
      return GR8[R];
    case X86::GR16RegClassID:
      return GR16[R];
    case X86::GR32RegClassID:
      return GR32[R];
    default:
      return GR64[R];
    }
  }

  // Emit an instruction. The operands exclude those tied to another one, and
  // a register is narrowed to the class of its operand.
  void inst(unsigned Opcode, std::initializer_list<Operand> Ops = {}) {
    MCInst I;
    I.setOpcode(Opcode);
    const MCInstrDesc &Desc = MII.get(Opcode);
    const Operand *Op = Ops.begin();
    for (unsigned Idx = 0, E = Desc.getNumOperands(); Idx != E; ++Idx) {
      if (int Tied = Desc.getOperandConstraint(Idx, MCOI::TIED_TO);
          Tied != -1) {
        I.addOperand(MCOperand(I.getOperand(Tied)));
        continue;
      }
      assert(Op != Ops.end() && "missing operand");
      switch (Op->Kind) {
      case Operand::Register:
        I.addOperand(MCOperand::createReg(
            physReg(Op->R, Desc.operands()[Idx].RegClass)));
        break;
      case Operand::Immediate:
        I.addOperand(MCOperand::createImm(Op->Imm));
        break;
      case Operand::Memory: {
        const Mem &M = *Op->M;
        I.addOperand(MCOperand::createReg(M.Base));
        I.addOperand(MCOperand::createImm(M.Scale));
        I.addOperand(MCOperand::createReg(M.Index));
        const MCExpr *Expr = M.Expr;
        if (Expr && M.Disp)
          Expr = MCBinaryExpr::createAdd(
              Expr, MCConstantExpr::create(M.Disp, Ctx), Ctx);
        I.addOperand(Expr ? MCOperand::createExpr(Expr)
                          : MCOperand::createImm(M.Disp));
        I.addOperand(MCOperand::createReg(M.Segment));
        Idx += X86::AddrNumOperands - 1;
        break;
      }
      }
      ++Op;
    }
    assert(Op == Ops.end() && "extra operand");
    // The short forms the assembler would choose.
    if (Ops.size() && std::prev(Ops.end())->Kind == Operand::Immediate &&
        !X86::optimizeShiftRotateWithImmediateOne(I))
      X86::optimizeToFixedRegisterOrShortImmediateForm(I);
    emit(I);
  }

  // The opcode for an access or operation of Size bytes.
  static unsigned sized(unsigned Size, unsigned Opc8, unsigned Opc16,
                        unsigned Opc32, unsigned Opc64) {
    return Size == 8 ? Opc64 : Size == 4 ? Opc32 : Size == 2 ? Opc16 : Opc8;
  }

  const MCExpr *symExpr(const MCSymbol *Sym, uint16_t Spec = 0) {
    return MCSymbolRefExpr::create(Sym, Spec, Ctx);
  }
  Mem ripRelative(const MCSymbol *Sym, uint16_t Spec = 0) {
    Mem M;
    M.Base = X86::RIP;
    M.Expr = symExpr(Sym, Spec);
    return M;
  }
  static Mem threadPointer(int64_t Off) {
    Mem M;
    M.Segment = X86::FS;
    M.Disp = Off;
    return M;
  }

  Mem mem(const Addr &A, int64_t Off = 0) {
    Mem M;
    M.Disp = A.Disp + Off;
    if (!isInt<32>(M.Disp))
      fail("displacement");
    switch (A.Base) {
    case Addr::Reg:
      M.Base = physReg(A.BaseReg, X86::GR64RegClassID);
      break;
    case Addr::Frame:
      M.Base = X86::RBP;
      break;
    case Addr::Stack:
      M.Base = X86::RSP;
      break;
    case Addr::Global:
      M.Base = X86::RIP;
      M.Expr = symExpr(symbol(*A.GV, /*PreferLocal=*/true));
      break;
    }
    if (A.Index != NoReg) {
      M.Index = physReg(A.Index, X86::GR64RegClassID);
      M.Scale = A.Scale;
    }
    return M;
  }

  // The memory V can be read from as an operand: the address of a deferred
  // load, or the slot if V is in no register. Hold keeps the address alive.
  std::optional<Mem> memOperand(const Value *V, Addr &Hold) {
    if (isDeferred(V, ValInfo::Load)) {
      Hold = address(cast<LoadInst>(V)->getPointerOperand());
      return mem(Hold);
    }
    if (int32_t Slot = slotOnly(V); Slot != NoSlot)
      return mem(Addr::frame(Slot));
    return std::nullopt;
  }
  // Emit "A op= V" as the register form RR or the memory form RM.
  void instRV(unsigned RR, unsigned RM, RegId A, const Value *V) {
    Addr Hold;
    if (std::optional<Mem> M = memOperand(V, Hold))
      inst(RM, {A, *M});
    else
      inst(RR, {A, use(V)});
  }
  // The immediate that V is in an operation of 4 or 8 bytes, if it fits.
  static std::optional<int64_t> immOperand(const Value *V, bool Is64,
                                           bool Signed = true) {
    if (isa<ConstantPointerNull>(V))
      return 0;
    auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI || CI->getBitWidth() > 64)
      return std::nullopt;
    int64_t Imm = Signed ? CI->getSExtValue() : CI->getZExtValue();
    if (!Is64)
      return int32_t(Imm);
    return isInt<32>(Imm) ? std::optional(Imm) : std::nullopt;
  }

  //===--------------------------------------------------------------------===//
  // Hooks
  //===--------------------------------------------------------------------===//

  int32_t allocFrame(uint64_t Size, Align Alignment) override {
    FrameSize = alignTo(FrameSize + Size, Alignment);
    return -int32_t(FrameSize);
  }
  // The return address and the saved rbp are in between.
  int32_t incomingOffset(uint32_t StackOff) const override {
    return StackOff + 16;
  }
  int64_t fixedObjectOffset(int64_t FrameOff) const override {
    return FrameOff - 16;
  }
  RegId regId(MCRegister R) const override {
    unsigned Enc = TRI.getEncodingValue(R);
    if (X86::FR64RegClass.contains(R))
      return xmm(Enc);
    return X86::GR64RegClass.contains(getX86SubSuperRegister(R, 64)) &&
                   Enc <= R11
               ? RegId(Enc)
               : RegId(NoReg);
  }
  MCRegister fullReg(RegId R) const override {
    return isFP(R) || R <= R15 ? physReg(R, X86::GR64RegClassID) : MCRegister();
  }
  OtherReg otherReg(RegId R) const override {
    return R == RSP || R == RBP ? OtherReg::Fixed
           : isFP(R)            ? OtherReg::Scratch
                                : OtherReg::CalleeSaved;
  }
  void asmMemory(Addr A, SmallVectorImpl<MachineOperand> &Ops,
                 SmallVectorImpl<RegLock> &Hold) override {
    // The asm may add registers to a symbol, so keep it if possible.
    bool Symbol = A.Base == Addr::Global && isDirectGlobal(*A.GV);
    if (A.Base == Addr::Global && !Symbol) {
      RegLock R = allocGP();
      lea(R, A);
      A = Addr();
      A.BaseReg = std::move(R);
    }
    if (failed())
      return;
    Mem M = mem(A);
    Ops.push_back(MachineOperand::CreateReg(M.Base, /*isDef=*/false));
    Ops.push_back(MachineOperand::CreateImm(M.Scale));
    Ops.push_back(MachineOperand::CreateReg(M.Index, /*isDef=*/false));
    Ops.push_back(Symbol ? MachineOperand::CreateGA(A.GV, M.Disp)
                         : MachineOperand::CreateImm(M.Disp));
    Ops.push_back(MachineOperand::CreateReg(M.Segment, /*isDef=*/false));
    Hold.push_back(std::move(A.BaseReg));
    Hold.push_back(std::move(A.Index));
  }
  CCAssignFn *argAssignFn(CallingConv::ID, bool) const override {
    return CC_X86;
  }
  CCAssignFn *retAssignFn(CallingConv::ID) const override { return RetCC_X86; }
  RegId calleeReg() const override { return R11; }
  RegId structRetReg() const override { return RAX; }

  void load(RegId R, PartTy Ty, const Addr &A, int64_t Off) override {
    inst(Ty.FP ? (Ty.Size == 4 ? X86::MOVSSrm : X86::MOVSDrm)
               : sized(Ty.Size, X86::MOVZX32rm8, X86::MOVZX32rm16, X86::MOV32rm,
                       X86::MOV64rm),
         {R, mem(A, Off)});
  }
  void loadSigned(RegId R, PartTy Ty, const Addr &A) override {
    inst(sized(Ty.Size, X86::MOVSX64rm8, X86::MOVSX64rm16, X86::MOVSX64rm32, 0),
         {R, mem(A)});
  }
  void store(RegId R, PartTy Ty, const Addr &A, int64_t Off) override {
    inst(Ty.FP ? (Ty.Size == 4 ? X86::MOVSSmr : X86::MOVSDmr)
               : sized(Ty.Size, X86::MOV8mr, X86::MOV16mr, X86::MOV32mr,
                       X86::MOV64mr),
         {mem(A, Off), R});
  }
  bool storeImm(int64_t Imm, PartTy Ty, const Addr &A, int64_t Off) override {
    if (Ty.Size == 8 && !isInt<32>(Imm))
      return false;
    inst(
        sized(Ty.Size, X86::MOV8mi, X86::MOV16mi, X86::MOV32mi, X86::MOV64mi32),
        {mem(A, Off), Operand::imm(SignExtend64(Imm, 8 * Ty.Size))});
    return true;
  }
  void lea(RegId Dst, const Addr &A) override {
    if (A.Base == Addr::Reg && !A.Disp && A.Index == NoReg)
      return move(Dst, A.BaseReg);
    if (A.Base == Addr::Global && !isDirectGlobal(*A.GV)) {
      unsigned char Flag = ST.classifyGlobalReference(A.GV);
      if (A.GV->isAbsoluteSymbolRef() || TM.isLargeGlobalValue(A.GV) ||
          (Flag != X86II::MO_GOTPCREL && Flag != X86II::MO_GOTPCREL_NORELAX))
        return fail("global reference");
      return inst(X86::MOV64rm,
                  {Dst, ripRelative(symbol(*A.GV, false),
                                    Flag == X86II::MO_GOTPCREL
                                        ? X86::S_GOTPCREL
                                        : X86::S_GOTPCREL_NORELAX)});
    }
    inst(X86::LEA64r, {Dst, mem(A)});
  }
  void move(RegId Dst, RegId Src) override {
    if (Dst == Src)
      return;
    if (isFP(Dst))
      inst(isFP(Src) ? X86::MOVAPSrr : X86::MOV64toPQIrr, {Dst, Src});
    else
      inst(isFP(Src) ? X86::MOVPQIto64rr : X86::MOV64rr, {Dst, Src});
  }
  void moveImm(RegId R, uint64_t Imm) override {
    if (!Imm)
      inst(X86::XOR32rr, {R, R});
    else
      inst(isUInt<32>(Imm)  ? X86::MOV32ri
           : isInt<32>(Imm) ? X86::MOV64ri32
                            : X86::MOV64ri,
           {R, Operand::imm(Imm)});
  }
  void moveFPImm(RegId R, uint64_t Bits, PartTy Ty) override {
    if (!Bits)
      return inst(X86::XORPSrr, {R, R});
    RegLock T = allocGP();
    moveImm(T, Bits);
    inst(Ty.Size == 8 ? X86::MOV64toPQIrr : X86::MOVDI2PDIrr, {R, T});
  }
  void extend(RegId Dst, RegId Src, PartTy Ty, bool Signed) override {
    if (Ty.I1) {
      if (Dst != Src)
        inst(X86::MOV32rr, {Dst, Src});
      inst(X86::AND32ri, {Dst, Operand::imm(1)});
      if (Signed)
        inst(X86::NEG64r, {Dst});
      return;
    }
    if (Ty.Size == 8)
      return move(Dst, Src);
    if (Ty.isOdd()) {
      Operand Unused = Operand::imm(64 - 8 * Ty.Size);
      move(Dst, Src);
      inst(X86::SHL64ri, {Dst, Unused});
      return inst(Signed ? X86::SAR64ri : X86::SHR64ri, {Dst, Unused});
    }
    inst(Signed ? sized(Ty.Size, X86::MOVSX64rr8, X86::MOVSX64rr16,
                        X86::MOVSX64rr32, 0)
                : sized(Ty.Size, X86::MOVZX32rr8, X86::MOVZX32rr16,
                        X86::MOV32rr, 0),
         {Dst, Src});
  }
  void signWord(RegId Dst, RegId Src) override {
    move(Dst, Src);
    inst(X86::SAR64ri, {Dst, Operand::imm(63)});
  }
  void shiftRight(RegId Dst, RegId Src, unsigned Amount) override {
    move(Dst, Src);
    inst(X86::SHR64ri, {Dst, Operand::imm(Amount)});
  }
  void addScaled(RegId Dst, RegId Base, RegId Index, int64_t Stride) override {
    Mem M;
    M.Base = physReg(Base, X86::GR64RegClassID);
    M.Index = physReg(Index, X86::GR64RegClassID);
    if (isPowerOf2_64(Stride) && uint64_t(Stride) <= 8) {
      M.Scale = Stride;
    } else if (isPowerOf2_64(Stride)) {
      inst(X86::SHL64ri, {Index, Operand::imm(Log2_64(Stride))});
    } else {
      if (!isInt<32>(Stride))
        return fail("gep stride");
      inst(X86::IMUL64rri32, {Index, Index, Operand::imm(Stride)});
    }
    inst(X86::LEA64r, {Dst, M});
  }
  void adjustStack(int64_t Bytes) override {
    inst(Bytes < 0 ? X86::SUB64ri32 : X86::ADD64ri32,
         {RSP, Operand::imm(std::abs(Bytes))});
  }
  void allocateStack(RegId Size, Align Alignment) override {
    inst(X86::SUB64rr, {RSP, Size});
    inst(X86::AND64ri32, {RSP, Operand::imm(-int64_t(Alignment.value()))});
    inst(X86::MOV64rr, {Size, RSP});
  }
  void binary64(unsigned Opcode, RegId Dst, RegId L, RegId R) override {
    move(Dst, L);
    inst(Opcode == Instruction::Add   ? X86::ADD64rr
         : Opcode == Instruction::Sub ? X86::SUB64rr
                                      : X86::XOR64rr,
         {Dst, R});
  }
  void minMax(RegId L, RegId R, CmpInst::Predicate Pred) override {
    inst(X86::CMP64rr, {L, R});
    inst(X86::CMOV64rr,
         {L, R, Operand::imm(invertCC(X86::getX86ConditionCode(Pred).first))});
  }

  bool foldsIndex(int64_t Stride, int64_t, unsigned) const override {
    return isPowerOf2_64(Stride) && uint64_t(Stride) <= 8;
  }
  bool foldsLoad(const Instruction &User, const LoadInst &L) override {
    if (isa<ICmpInst>(User))
      return !L.getType()->isIntegerTy(1) && User.getOperand(0) == &L &&
             immOperand(User.getOperand(1), L.getType()->isPointerTy() ||
                                                L.getType()->isIntegerTy(64));
    if (isa<SExtInst>(User))
      return !L.getType()->isIntegerTy(1) && !User.getType()->isIntegerTy(128);
    PartTy Ty;
    if (!isa<BinaryOperator>(User) || !classify(L.getType(), Ty) || Ty.Size < 4)
      return false;
    switch (User.getOpcode()) {
    case Instruction::Add:
    case Instruction::Mul:
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor:
    case Instruction::Sub:
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FMul:
    case Instruction::FDiv:
      return User.getOperand(1) == &L;
    default:
      return false;
    }
  }
  bool isDirectGlobal(const GlobalValue &GV) const override {
    return !GV.isThreadLocal() && GV.getAddressSpace() == 0 &&
           !GV.isAbsoluteSymbolRef() && !TM.isLargeGlobalValue(&GV) &&
           ST.classifyGlobalReference(&GV) == X86II::MO_NO_FLAG;
  }

  // The target of a rel32 jump is resolved in the code, so write the bytes
  // without the fixup that MCCodeEmitter creates.
  void emitJump() override {
    if (RecordInsts)
      Encoded.Insts.emplace_back(offset(), MCInstBuilder(X86::JMP_1).addImm(0));
    Code.push_back(char(0xe9));
    Code.append(4, 0);
  }
  void emitJump(unsigned CC) override {
    if (RecordInsts)
      Encoded.Insts.emplace_back(
          offset(), MCInstBuilder(X86::JCC_1).addImm(0).addImm(CC));
    Code.push_back(0x0f);
    Code.push_back(char(0x80 | CC));
    Code.append(4, 0);
  }
  unsigned invertCC(unsigned CC) const override {
    return X86::GetOppositeBranchCondition(X86::CondCode(CC));
  }
  Cond testBit(RegId R) override {
    inst(X86::TEST8ri, {R, Operand::imm(1)});
    return {Cond::One, X86::COND_NE};
  }
  Cond compareImm(RegId R, bool Is64, int64_t Imm, bool Greater) override {
    if (Is64 && !isInt<32>(Imm)) {
      RegLock T = allocGP();
      moveImm(T, Imm);
      inst(X86::CMP64rr, {R, T});
    } else {
      inst(Is64 ? X86::CMP64ri32 : X86::CMP32ri, {R, Operand::imm(Imm)});
    }
    return {Cond::One, unsigned(Greater ? X86::COND_G : X86::COND_E)};
  }
  bool setCC(RegId R, Cond C) override {
    inst(X86::SETCCr, {R, Operand::imm(C.CC)});
    if (C.Combine != Cond::One) {
      RegLock T = allocGP();
      inst(X86::SETCCr, {T, Operand::imm(C.CC2)});
      inst(C.Combine == Cond::And ? X86::AND32rr : X86::OR32rr, {R, T});
    }
    return false;
  }
  void emitTrap(bool Debug) override { inst(Debug ? X86::INT3 : X86::TRAP); }
  void emitLandingPad() override {
    if (IBT)
      inst(X86::ENDBR64);
  }

  void prologue() override;
  void epilogue() override;
  void checkGuard() override;
  void finish() override;
  void emitCall(const GlobalValue *GV, const char *Library,
                RegId CalleeReg) override;
  void prepareVarArgCall(const Signature &S,
                         SmallVectorImpl<RegLock> &Locks) override {
    // al is the number of vector registers used.
    unsigned NumFP = count_if(
        S.Args, [](const ABIPart &P) { return isFP(P.Reg) && P.Reg != NoReg; });
    Locks.push_back(claim(RAX));
    moveImm(RAX, NumFP);
  }

  Cond compare(const CmpInst &I) override;
  Cond compareWide(const ICmpInst &I) override;
  void compileBinary(const BinaryOperator &I) override;
  void compileShift(const BinaryOperator &I, PartTy Ty);
  void compileDivision(const BinaryOperator &I, PartTy Ty);
  void compileWide(const BinaryOperator &I) override;
  void compileCast(const CastInst &I) override;
  void compileSelect(const SelectInst &I) override;
  // Change the sign bit in a general-purpose register.
  void compileSignBit(const Instruction &I, unsigned Opc64, unsigned Opc32);
  void compileFNeg(const UnaryOperator &I) override {
    compileSignBit(I, X86::BTC64ri8, X86::BTC32ri8);
  }
  Cond compileOverflow(const WithOverflowInst &I, RegLock &Res) override;
  void compileAtomic(const Instruction &I) override;
  void compileAtomicLoop(const AtomicRMWInst &I, PartTy Ty);
  void compileTargetIntrinsic(const IntrinsicInst &I) override;
  void compileThreadLocalAddress(const IntrinsicInst &I);
  void compileRound(const IntrinsicInst &I, unsigned Mode);
  void compilePopCount(const IntrinsicInst &I);
  void relax(ArrayRef<std::pair<uint32_t, uint32_t>> Drops);
};
} // namespace

//===----------------------------------------------------------------------===//
// Integer and floating-point operations
//===----------------------------------------------------------------------===//

DirectCompiler::Cond X86DirectCompiler::compare(const CmpInst &I) {
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  PartTy Ty = scalarTy(L);
  auto [CC, Swap] = X86::getX86ConditionCode(I.getPredicate());
  if (Ty.FP) {
    Cond C{Cond::One, unsigned(CC)};
    if (I.getPredicate() == CmpInst::FCMP_OEQ)
      C = {Cond::And, X86::COND_E, X86::COND_NP};
    else if (I.getPredicate() == CmpInst::FCMP_UNE)
      C = {Cond::Or, X86::COND_NE, X86::COND_P};
    else if (CC == X86::COND_INVALID)
      fail("fcmp predicate");
    if (Swap)
      std::swap(L, R);
    RegLock A = use(L);
    instRV(Ty.Size == 4 ? X86::UCOMISSrr : X86::UCOMISDrr,
           Ty.Size == 4 ? X86::UCOMISSrm : X86::UCOMISDrm, A, R);
    return C;
  }
  Cond C{Cond::One, unsigned(CC)};
  bool Is64 = Ty.Size == 8;
  // Memory operands have the exact size. An i1 in memory is not known to be
  // extended.
  if (!Ty.I1) {
    Addr Hold;
    std::optional<int64_t> Imm = immOperand(R, Is64);
    if (Imm || slotOnly(L) != NoSlot) {
      if (std::optional<Mem> M = memOperand(L, Hold)) {
        if (Imm)
          inst(sized(Ty.Size, X86::CMP8mi, X86::CMP16mi, X86::CMP32mi,
                     X86::CMP64mi32),
               {*M, Operand::imm(SignExtend64(*Imm, 8 * Ty.Size))});
        else
          inst(sized(Ty.Size, X86::CMP8mr, X86::CMP16mr, X86::CMP32mr,
                     X86::CMP64mr),
               {*M, use(R)});
        return C;
      }
    }
    if (!Imm && slotOnly(R) != NoSlot) {
      RegLock A = use(L);
      if (std::optional<Mem> M = memOperand(R, Hold)) {
        inst(sized(Ty.Size, X86::CMP8rm, X86::CMP16rm, X86::CMP32rm,
                   X86::CMP64rm),
             {A, *M});
        return C;
      }
    }
  }
  // Narrow operands are extended in place.
  auto Extend = [&](RegId Reg) {
    if (Ty.Size < 4)
      I.isSigned() ? sext(Reg, Ty) : zext(Reg, Ty);
  };
  RegLock A = use(L);
  Extend(A);
  if (std::optional<int64_t> Imm = immOperand(R, Is64, I.isSigned() || Is64)) {
    if (!*Imm)
      inst(Is64 ? X86::TEST64rr : X86::TEST32rr, {A, A});
    else
      inst(Is64 ? X86::CMP64ri32 : X86::CMP32ri, {A, Operand::imm(*Imm)});
    return C;
  }
  RegLock B = use(R);
  Extend(B);
  inst(Is64 ? X86::CMP64rr : X86::CMP32rr, {A, B});
  return C;
}

DirectCompiler::Cond X86DirectCompiler::compareWide(const ICmpInst &I) {
  CmpInst::Predicate Pred = I.getPredicate();
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  if (ICmpInst::isEquality(Pred)) {
    RegLock Lo = allocGP(), Hi = allocGP();
    move(Lo, use(L, 0));
    move(Hi, use(L, 1));
    inst(X86::XOR64rr, {Lo, use(R, 0)});
    inst(X86::XOR64rr, {Hi, use(R, 1)});
    inst(X86::OR64rr, {Lo, Hi});
    return {Cond::One,
            unsigned(Pred == ICmpInst::ICMP_EQ ? X86::COND_E : X86::COND_NE)};
  }
  // The borrow of L - R gives L < R; L > R is R < L.
  if (Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_ULE ||
      Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SLE) {
    std::swap(L, R);
    Pred = ICmpInst::getSwappedPredicate(Pred);
  }
  RegLock Hi = allocGP();
  move(Hi, use(L, 1));
  RegLock RHi = use(R, 1);
  {
    RegLock LLo = use(L, 0), RLo = use(R, 0);
    inst(X86::CMP64rr, {LLo, RLo});
  }
  inst(X86::SBB64rr, {Hi, RHi});
  return {Cond::One, unsigned(X86::getX86ConditionCode(Pred).first)};
}

void X86DirectCompiler::compileBinary(const BinaryOperator &I) {
  PartTy Ty = scalarTy(&I);
  bool Is64 = Ty.Size == 8;
  // Integers narrower than 32 bits are computed in 32 bits.
  unsigned RR, RM, RI = 0;
#define OPCODES(NAME)                                                          \
  RR = Is64 ? X86::NAME##64rr : X86::NAME##32rr;                               \
  RM = Is64 ? X86::NAME##64rm : X86::NAME##32rm;                               \
  RI = Is64 ? X86::NAME##64ri32 : X86::NAME##32ri
#define FP_OPCODES(NAME)                                                       \
  RR = Is64 ? X86::NAME##SDrr : X86::NAME##SSrr;                               \
  RM = Is64 ? X86::NAME##SDrm : X86::NAME##SSrm
  switch (I.getOpcode()) {
  case Instruction::Add:
    OPCODES(ADD);
    break;
  case Instruction::Sub:
    OPCODES(SUB);
    break;
  case Instruction::And:
    OPCODES(AND);
    break;
  case Instruction::Or:
    OPCODES(OR);
    break;
  case Instruction::Xor:
    OPCODES(XOR);
    break;
  case Instruction::Mul:
    RR = Is64 ? X86::IMUL64rr : X86::IMUL32rr;
    RM = Is64 ? X86::IMUL64rm : X86::IMUL32rm;
    RI = Is64 ? X86::IMUL64rri32 : X86::IMUL32rri;
    break;
  case Instruction::FAdd:
    FP_OPCODES(ADD);
    break;
  case Instruction::FSub:
    FP_OPCODES(SUB);
    break;
  case Instruction::FMul:
    FP_OPCODES(MUL);
    break;
  case Instruction::FDiv:
    FP_OPCODES(DIV);
    break;
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
    return compileShift(I, Ty);
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem:
    return compileDivision(I, Ty);
  default:
    return fail(I.getOpcodeName());
  }
#undef OPCODES
#undef FP_OPCODES
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  std::optional<int64_t> Imm = Ty.FP ? std::nullopt : immOperand(R, Is64);
  // Read an operand that is only in memory in place.
  if (I.isCommutative() && !Imm && slotOnly(L) != NoSlot &&
      slotOnly(R) == NoSlot && !isDeferred(R, ValInfo::Load))
    std::swap(L, R);
  RegLock A;
  if (Imm && I.getOpcode() == Instruction::Mul) {
    RegLock Src = use(L);
    A = info(&I).Uses ? alloc(false, hint(I)) : allocGP();
    inst(RI, {A, Src, Operand::imm(*Imm)});
  } else {
    A = useMut(L, 0, hint(I));
    if (Imm)
      inst(RI, {A, Operand::imm(*Imm)});
    else
      instRV(RR, RM, A, R);
  }
  def(I, std::move(A), /*ZExt=*/Ty.Size == 4 && !Ty.FP);
}

void X86DirectCompiler::compileShift(const BinaryOperator &I, PartTy Ty) {
  bool Is64 = Ty.Size == 8;
  unsigned Opc = I.getOpcode();
  unsigned CL = Opc == Instruction::Shl ? (Is64 ? X86::SHL64rCL : X86::SHL32rCL)
                : Opc == Instruction::LShr
                    ? (Is64 ? X86::SHR64rCL : X86::SHR32rCL)
                    : (Is64 ? X86::SAR64rCL : X86::SAR32rCL);
  unsigned RI = Opc == Instruction::Shl ? (Is64 ? X86::SHL64ri : X86::SHL32ri)
                : Opc == Instruction::LShr
                    ? (Is64 ? X86::SHR64ri : X86::SHR32ri)
                    : (Is64 ? X86::SAR64ri : X86::SAR32ri);
  auto *Amt = dyn_cast<ConstantInt>(I.getOperand(1));
  RegLock Count;
  if (!Amt)
    Count = useIn(I.getOperand(1), 0, RCX);
  RegLock A =
      Opc == Instruction::Shl || Ty.Size >= 4
          ? useMut(I.getOperand(0), 0, hint(I))
          : useExt(I.getOperand(0), Ty, Opc == Instruction::AShr, hint(I));
  if (Amt)
    inst(RI, {A, Operand::imm(Amt->getZExtValue() & (Is64 ? 63 : 31))});
  else
    inst(CL, {A});
  // Shifting right keeps zero bits above the type zero.
  def(I, std::move(A),
      Ty.Size == 4 || (Ty.Size < 4 && Opc == Instruction::LShr));
}

void X86DirectCompiler::compileDivision(const BinaryOperator &I, PartTy Ty) {
  bool Is64 = Ty.Size == 8;
  unsigned Opc = I.getOpcode();
  bool Signed = Opc == Instruction::SDiv || Opc == Instruction::SRem;
  auto Extend = [&](RegId R) {
    if (Ty.Size < 4)
      Signed ? sext(R, Ty) : zext(R, Ty);
  };
  RegLock Lo = useIn(I.getOperand(0), 0, RAX);
  Extend(Lo);
  RegLock Hi = claim(RDX);
  auto SetHi = [&] {
    if (Signed)
      inst(Is64 ? X86::CQO : X86::CDQ);
    else
      moveImm(Hi, 0);
  };
  if (int32_t Slot = Ty.Size < 4 ? NoSlot : slotOnly(I.getOperand(1));
      Slot != NoSlot) {
    SetHi();
    inst(Signed ? (Is64 ? X86::IDIV64m : X86::IDIV32m)
                : (Is64 ? X86::DIV64m : X86::DIV32m),
         {mem(Addr::frame(Slot))});
  } else {
    RegLock R = use(I.getOperand(1));
    Extend(R);
    SetHi();
    inst(Signed ? (Is64 ? X86::IDIV64r : X86::IDIV32r)
                : (Is64 ? X86::DIV64r : X86::DIV32r),
         {R});
  }
  bool Rem = Opc == Instruction::URem || Opc == Instruction::SRem;
  def(I, std::move(Rem ? Hi : Lo), Ty.Size == 4 || (Ty.Size < 4 && !Signed));
}

void X86DirectCompiler::compileWide(const BinaryOperator &I) {
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  unsigned OpLo, OpHi;
  switch (I.getOpcode()) {
  case Instruction::Add:
    OpLo = X86::ADD64rr, OpHi = X86::ADC64rr;
    break;
  case Instruction::Sub:
    OpLo = X86::SUB64rr, OpHi = X86::SBB64rr;
    break;
  case Instruction::And:
    OpLo = OpHi = X86::AND64rr;
    break;
  case Instruction::Or:
    OpLo = OpHi = X86::OR64rr;
    break;
  case Instruction::Xor:
    OpLo = OpHi = X86::XOR64rr;
    break;
  case Instruction::Mul: {
    // The low halves give a 128-bit product; the cross products add to its
    // high half.
    RegLock Lo = useIn(L, 0, RAX), Hi = claim(RDX);
    RegLock Cross = useMut(L, 1), Cross2 = useMut(R, 1);
    inst(X86::IMUL64rr, {Cross, use(R, 0)});
    inst(X86::IMUL64rr, {Cross2, Lo});
    inst(X86::ADD64rr, {Cross, Cross2});
    Cross2.reset();
    inst(X86::MUL64r, {use(R, 0)});
    inst(X86::ADD64rr, {Hi, Cross});
    def(I, std::move(Lo), false, 0);
    return def(I, std::move(Hi), false, 1);
  }
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr: {
    auto *CI = dyn_cast<ConstantInt>(R);
    if (!CI || CI->getValue().uge(128))
      return fail("i128 shift");
    unsigned Amt = CI->getZExtValue();
    bool Left = I.getOpcode() == Instruction::Shl;
    bool Arith = I.getOpcode() == Instruction::AShr;
    unsigned Shr = Arith ? X86::SAR64ri : X86::SHR64ri;
    // Bits move from the half From to the half To.
    unsigned FromPart = Left ? 0 : 1;
    RegLock From = useMut(L, FromPart);
    RegLock To;
    if (Amt >= 64) {
      To = allocGP();
      move(To, From);
      if (Amt != 64)
        inst(Left ? X86::SHL64ri : Shr, {To, Operand::imm(Amt - 64)});
      if (Arith)
        inst(X86::SAR64ri, {From, Operand::imm(63)});
      else
        moveImm(From, 0);
    } else {
      To = useMut(L, 1 - FromPart);
      if (Amt) {
        inst(Left ? X86::SHLD64rri8 : X86::SHRD64rri8,
             {To, From, Operand::imm(Amt)});
        inst(Left ? X86::SHL64ri : Shr, {From, Operand::imm(Amt)});
      }
    }
    def(I, std::move(From), false, FromPart);
    return def(I, std::move(To), false, 1 - FromPart);
  }
  default:
    return fail("i128 operator");
  }
  RegLock Lo = useMut(L, 0), Hi = useMut(L, 1);
  // Loading the operands must not come between the two operations.
  RegLock RLo = use(R, 0), RHi = use(R, 1);
  inst(OpLo, {Lo, RLo});
  inst(OpHi, {Hi, RHi});
  def(I, std::move(Lo), false, 0);
  def(I, std::move(Hi), false, 1);
}

void X86DirectCompiler::compileCast(const CastInst &I) {
  const Value *Src = I.getOperand(0);
  PartTy From = scalarTy(Src), To = scalarTy(&I);
  RegLock R = alloc(To.FP, hint(I));
  switch (I.getOpcode()) {
  case Instruction::SIToFP:
  case Instruction::UIToFP: {
    bool Unsigned = I.getOpcode() == Instruction::UIToFP;
    if (Unsigned && From.Size == 8) {
      // Halve a value with the top bit set, keeping the lost bit for rounding.
      RegLock X = useMut(Src), T = allocGP();
      bool IsDouble = To.Size == 8;
      unsigned Convert = IsDouble ? X86::CVTSI642SDrr : X86::CVTSI642SSrr;
      inst(Convert, {R, X});
      inst(X86::TEST64rr, {X, X});
      size_t Skip = jumpIf({Cond::One, X86::COND_NS}, nullptr);
      move(T, X);
      inst(X86::SHR64ri, {X, Operand::imm(1)});
      inst(X86::AND32ri, {T, Operand::imm(1)});
      inst(X86::OR64rr, {X, T});
      inst(Convert, {R, X});
      inst(IsDouble ? X86::ADDSDrr : X86::ADDSSrr, {R, R});
      bindBranches(Skip, Skip + 1);
      break;
    }
    // An unsigned i32 is converted as an i64.
    bool Is64 = From.Size == 8 || Unsigned;
    unsigned RR = To.Size == 8 ? (Is64 ? X86::CVTSI642SDrr : X86::CVTSI2SDrr)
                               : (Is64 ? X86::CVTSI642SSrr : X86::CVTSI2SSrr);
    unsigned RM = To.Size == 8 ? (Is64 ? X86::CVTSI642SDrm : X86::CVTSI2SDrm)
                               : (Is64 ? X86::CVTSI642SSrm : X86::CVTSI2SSrm);
    if (!Unsigned && From.Size >= 4) {
      instRV(RR, RM, R, Src);
      break;
    }
    RegLock X = use(Src);
    Unsigned ? zext(X, From) : sext(X, From);
    inst(RR, {R, X});
    break;
  }
  case Instruction::FPToSI:
  case Instruction::FPToUI: {
    bool Unsigned = I.getOpcode() == Instruction::FPToUI;
    bool Is64 = To.Size == 8 || Unsigned;
    unsigned RR = From.Size == 8
                      ? (Is64 ? X86::CVTTSD2SI64rr : X86::CVTTSD2SIrr)
                      : (Is64 ? X86::CVTTSS2SI64rr : X86::CVTTSS2SIrr);
    unsigned RM = From.Size == 8
                      ? (Is64 ? X86::CVTTSD2SI64rm : X86::CVTTSD2SIrm)
                      : (Is64 ? X86::CVTTSS2SI64rm : X86::CVTTSS2SIrm);
    if (Unsigned && To.Size == 8) {
      // Add the conversion of Src - 2^63 if that of Src is out of range.
      bool IsDouble = From.Size == 8;
      RegLock X = useMut(Src), Bias = alloc(/*FP=*/true);
      moveFPImm(Bias, IsDouble ? 0x43e0000000000000 : 0x5f000000, From);
      inst(RR, {R, X});
      inst(IsDouble ? X86::SUBSDrr : X86::SUBSSrr, {X, Bias});
      RegLock High = allocGP(), Mask = allocGP();
      inst(RR, {High, X});
      signWord(Mask, R);
      inst(X86::AND64rr, {High, Mask});
      inst(X86::OR64rr, {R, High});
      break;
    }
    instRV(RR, RM, R, Src);
    break;
  }
  case Instruction::FPExt:
    instRV(X86::CVTSS2SDrr, X86::CVTSS2SDrm, R, Src);
    break;
  case Instruction::FPTrunc:
    instRV(X86::CVTSD2SSrr, X86::CVTSD2SSrm, R, Src);
    break;
  default:
    return fail(I.getOpcodeName());
  }
  def(I, std::move(R));
}

void X86DirectCompiler::compileSelect(const SelectInst &I) {
  PartTy Ty = scalarTy(&I);
  if (!I.getCondition()->getType()->isIntegerTy(1))
    return fail("select condition");
  RegLock T = useMut(I.getTrueValue(), 0, hint(I));
  int32_t Slot = slotOnly(I.getFalseValue());
  RegLock E;
  if (Slot == NoSlot)
    E = use(I.getFalseValue());
  // Comes last, as materializing the operands may clobber the flags.
  Cond C = condition(I.getCondition());
  if (failed())
    return;
  if (Ty.FP || C.Combine != Cond::One) {
    size_t First = jumpIf(C, nullptr), Last = Branches.size();
    if (Slot != NoSlot)
      load(T, {8, Ty.FP, false}, Addr::frame(Slot), 0);
    else
      move(T, E);
    // A Cond::And jump leaves only its last branch unbound.
    bindBranches(First, Last);
  } else {
    bool Is64 = Ty.Size == 8;
    Operand CC = Operand::imm(invertCC(C.CC));
    if (Slot != NoSlot)
      inst(Is64 ? X86::CMOV64rm : X86::CMOV32rm,
           {T, mem(Addr::frame(Slot)), CC});
    else
      inst(Is64 ? X86::CMOV64rr : X86::CMOV32rr, {T, E, CC});
  }
  def(I, std::move(T));
}

void X86DirectCompiler::compileSignBit(const Instruction &I, unsigned Opc64,
                                       unsigned Opc32) {
  bool Is64 = scalarTy(&I).Size == 8;
  RegLock T = allocGP();
  move(T, use(I.getOperand(0)));
  inst(Is64 ? Opc64 : Opc32, {T, Operand::imm(Is64 ? 63 : 31)});
  RegLock X = alloc(true, hint(I));
  move(X, T);
  def(I, std::move(X));
}

DirectCompiler::Cond
X86DirectCompiler::compileOverflow(const WithOverflowInst &I, RegLock &Res) {
  bool Is64 = scalarTy(I.getLHS()).Size == 8;
  Instruction::BinaryOps Op = I.getBinaryOp();
  if (Op == Instruction::Mul && !I.isSigned()) {
    // mul sets OF if the high half of the product is not zero.
    Res = useIn(I.getLHS(), 0, RAX);
    RegLock Hi = claim(RDX);
    inst(Is64 ? X86::MUL64r : X86::MUL32r, {use(I.getRHS())});
    return {Cond::One, X86::COND_O};
  }
  unsigned RR = Is64 ? X86::IMUL64rr : X86::IMUL32rr;
  unsigned RM = Is64 ? X86::IMUL64rm : X86::IMUL32rm;
  unsigned RI = 0;
  if (Op == Instruction::Add) {
    RR = Is64 ? X86::ADD64rr : X86::ADD32rr;
    RM = Is64 ? X86::ADD64rm : X86::ADD32rm;
    RI = Is64 ? X86::ADD64ri32 : X86::ADD32ri;
  } else if (Op == Instruction::Sub) {
    RR = Is64 ? X86::SUB64rr : X86::SUB32rr;
    RM = Is64 ? X86::SUB64rm : X86::SUB32rm;
    RI = Is64 ? X86::SUB64ri32 : X86::SUB32ri;
  }
  Res = useMut(I.getLHS());
  if (std::optional<int64_t> Imm = immOperand(I.getRHS(), Is64); Imm && RI)
    inst(RI, {Res, Operand::imm(*Imm)});
  else
    instRV(RR, RM, Res, I.getRHS());
  return {Cond::One, unsigned(I.isSigned() ? X86::COND_O : X86::COND_B)};
}

//===----------------------------------------------------------------------===//
// Memory and intrinsics
//===----------------------------------------------------------------------===//

void X86DirectCompiler::compileAtomic(const Instruction &I) {
  auto IsNatural = [](PartTy Ty, Align A) { return A >= Align(Ty.Size); };
  if (auto *L = dyn_cast<LoadInst>(&I)) {
    if (!IsNatural(scalarTy(L), L->getAlign()))
      return fail("atomic alignment");
    return compileLoad(*L);
  }
  if (auto *S = dyn_cast<StoreInst>(&I)) {
    PartTy Ty = scalarTy(S->getValueOperand());
    if (!IsNatural(Ty, S->getAlign()))
      return fail("atomic alignment");
    Addr A = address(S->getPointerOperand());
    if (S->getOrdering() != AtomicOrdering::SequentiallyConsistent || Ty.FP) {
      if (S->getOrdering() == AtomicOrdering::SequentiallyConsistent)
        return fail("atomic type");
      RegLock R = use(S->getValueOperand());
      if (Ty.I1)
        zext(R, Ty);
      return store(R, Ty, A, 0);
    }
    RegLock R = useMut(S->getValueOperand());
    if (Ty.I1)
      zext(R, Ty);
    return inst(sized(Ty.Size, X86::XCHG8rm, X86::XCHG16rm, X86::XCHG32rm,
                      X86::XCHG64rm),
                {R, mem(A)});
  }
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
    PartTy Ty = scalarTy(RMW);
    AtomicRMWInst::BinOp Op = RMW->getOperation();
    if (Ty.FP || Ty.I1 || !IsNatural(Ty, RMW->getAlign()) ||
        Op > AtomicRMWInst::UMin)
      return fail("atomicrmw");
    if (Op != AtomicRMWInst::Add && Op != AtomicRMWInst::Sub &&
        Op != AtomicRMWInst::Xchg)
      return compileAtomicLoop(*RMW, Ty);
    Addr A = address(RMW->getPointerOperand());
    RegLock R = useMut(RMW->getValOperand());
    if (Op == AtomicRMWInst::Sub)
      inst(X86::NEG64r, {R});
    if (Op == AtomicRMWInst::Xchg)
      inst(sized(Ty.Size, X86::XCHG8rm, X86::XCHG16rm, X86::XCHG32rm,
                 X86::XCHG64rm),
           {R, mem(A)});
    else
      inst(
          sized(Ty.Size, X86::LXADD8, X86::LXADD16, X86::LXADD32, X86::LXADD64),
          {R, mem(A)});
    return def(I, std::move(R));
  }
  if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
    PartTy Ty = scalarTy(CX->getCompareOperand());
    if (Ty.I1 || Ty.FP || !IsNatural(Ty, CX->getAlign()))
      return fail("cmpxchg");
    RegLock Old = useIn(CX->getCompareOperand(), 0, RAX);
    Addr A = address(CX->getPointerOperand());
    RegLock OK = allocGP();
    inst(sized(Ty.Size, X86::LCMPXCHG8, X86::LCMPXCHG16, X86::LCMPXCHG32,
               X86::LCMPXCHG64),
         {mem(A), use(CX->getNewValOperand())});
    setCC(OK, {Cond::One, X86::COND_E});
    def(I, std::move(Old), false, 0);
    return def(I, std::move(OK), false, 1);
  }
  auto *Fence = cast<FenceInst>(&I);
  // Other fences only constrain the compiler.
  if (Fence->getOrdering() == AtomicOrdering::SequentiallyConsistent &&
      Fence->getSyncScopeID() != SyncScope::SingleThread)
    inst(X86::MFENCE);
}

void X86DirectCompiler::compileAtomicLoop(const AtomicRMWInst &I, PartTy Ty) {
  AtomicRMWInst::BinOp Op = I.getOperation();
  bool Signed = Op == AtomicRMWInst::Max || Op == AtomicRMWInst::Min;
  RegLock Old = claim(RAX);
  Addr A = address(I.getPointerOperand());
  RegLock V = useExt(I.getValOperand(), Ty, Signed), New = allocGP();
  load(Old, Ty, A, 0);
  // A failed cmpxchg loads the current value into rax.
  uint32_t Loop = offset();
  extend(New, Old, Ty, Signed);
  switch (Op) {
  case AtomicRMWInst::And:
  case AtomicRMWInst::Nand:
    inst(X86::AND64rr, {New, V});
    if (Op == AtomicRMWInst::Nand)
      inst(X86::NOT64r, {New});
    break;
  case AtomicRMWInst::Or:
    inst(X86::OR64rr, {New, V});
    break;
  case AtomicRMWInst::Xor:
    inst(X86::XOR64rr, {New, V});
    break;
  default:
    minMax(New, V,
           Op == AtomicRMWInst::Max    ? CmpInst::ICMP_SGT
           : Op == AtomicRMWInst::Min  ? CmpInst::ICMP_SLT
           : Op == AtomicRMWInst::UMax ? CmpInst::ICMP_UGT
                                       : CmpInst::ICMP_ULT);
  }
  inst(sized(Ty.Size, X86::LCMPXCHG8, X86::LCMPXCHG16, X86::LCMPXCHG32,
             X86::LCMPXCHG64),
       {mem(A), New});
  Branches[jumpIf({Cond::One, X86::COND_NE}, nullptr)].Target = Loop;
  def(I, std::move(Old));
}

void X86DirectCompiler::compileThreadLocalAddress(const IntrinsicInst &I) {
  auto *GV = dyn_cast<GlobalValue>(I.getArgOperand(0));
  if (!GV || !GV->isThreadLocal() || TM.useEmulatedTLS() || TM.useTLSDESC())
    return fail("thread-local address");
  const MCSymbol *Sym = symbol(*GV, /*PreferLocal=*/false);
  TLSModel::Model Model = TM.getTLSModel(GV);
  if (Model != TLSModel::LocalExec && Model != TLSModel::InitialExec) {
    // The local-dynamic model takes the general-dynamic sequence.
    TLSSym = Sym;
    callLibrary("__tls_get_addr", {}, I, I.getType());
    TLSSym = nullptr;
    return;
  }
  RegLock R = allocGP(hint(I));
  inst(X86::MOV64rm, {R, threadPointer(0)});
  if (Model == TLSModel::LocalExec) {
    Mem M;
    M.Base = physReg(R, X86::GR64RegClassID);
    M.Expr = symExpr(Sym, X86::S_TPOFF);
    inst(X86::LEA64r, {R, M});
  } else {
    inst(X86::ADD64rm, {R, ripRelative(Sym, X86::S_GOTTPOFF)});
  }
  def(I, std::move(R));
}

void X86DirectCompiler::compileRound(const IntrinsicInst &I, unsigned Mode) {
  if (!ST.hasSSE41())
    return DirectCompiler::compileTargetIntrinsic(I);
  bool Is64 = scalarTy(&I).Size == 8;
  RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
  if (I.getIntrinsicID() == Intrinsic::round) {
    // Add the largest value below 0.5 with the sign of the operand.
    unsigned SignBit = Is64 ? 63 : 31;
    RegLock Sign = allocGP(), Half = allocGP(), Addend = alloc(true);
    move(Sign, R);
    shiftRight(Sign, Sign, SignBit);
    moveImm(Half, Is64 ? 0x3fdfffffffffffff : 0x3effffff);
    addScaled(Half, Half, Sign, uint64_t(1) << SignBit);
    move(Addend, Half);
    inst(Is64 ? X86::ADDSDrr : X86::ADDSSrr, {R, Addend});
  }
  inst(Is64 ? X86::ROUNDSDri : X86::ROUNDSSri, {R, R, Operand::imm(Mode)});
  def(I, std::move(R));
}

void X86DirectCompiler::compilePopCount(const IntrinsicInst &I) {
  PartTy Ty = scalarTy(&I);
  if (Ty.I1)
    return fail("bit count type");
  RegLock X = useExt(I.getArgOperand(0), Ty, /*Signed=*/false, hint(I));
  if (ST.hasPOPCNT()) {
    inst(X86::POPCNT64rr, {X, X});
    return def(I, std::move(X), true);
  }
  // Add up neighboring fields of 1, 2 and 4 bits, then all bytes.
  RegLock T = allocGP(), Mask = allocGP();
  move(T, X);
  inst(X86::SHR64ri, {T, Operand::imm(1)});
  moveImm(Mask, 0x5555555555555555);
  inst(X86::AND64rr, {T, Mask});
  inst(X86::SUB64rr, {X, T});
  moveImm(Mask, 0x3333333333333333);
  move(T, X);
  inst(X86::SHR64ri, {T, Operand::imm(2)});
  inst(X86::AND64rr, {T, Mask});
  inst(X86::AND64rr, {X, Mask});
  inst(X86::ADD64rr, {X, T});
  move(T, X);
  inst(X86::SHR64ri, {T, Operand::imm(4)});
  inst(X86::ADD64rr, {X, T});
  moveImm(Mask, 0x0f0f0f0f0f0f0f0f);
  inst(X86::AND64rr, {X, Mask});
  moveImm(Mask, 0x0101010101010101);
  inst(X86::IMUL64rr, {X, Mask});
  inst(X86::SHR64ri, {X, Operand::imm(56)});
  def(I, std::move(X), true);
}

void X86DirectCompiler::compileTargetIntrinsic(const IntrinsicInst &I) {
  switch (I.getIntrinsicID()) {
  case Intrinsic::threadlocal_address:
    return compileThreadLocalAddress(I);
  case Intrinsic::fmuladd: {
    PartTy Ty = scalarTy(&I);
    if (!Ty.FP)
      return fail("fmuladd type");
    bool Is64 = Ty.Size == 8;
    RegLock A = useMut(I.getArgOperand(0), 0, hint(I));
    instRV(Is64 ? X86::MULSDrr : X86::MULSSrr,
           Is64 ? X86::MULSDrm : X86::MULSSrm, A, I.getArgOperand(1));
    instRV(Is64 ? X86::ADDSDrr : X86::ADDSSrr,
           Is64 ? X86::ADDSDrm : X86::ADDSSrm, A, I.getArgOperand(2));
    return def(I, std::move(A));
  }
  case Intrinsic::sqrt: {
    bool Is64 = scalarTy(&I).Size == 8;
    RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
    inst(Is64 ? X86::SQRTSDr : X86::SQRTSSr, {R, R});
    return def(I, std::move(R));
  }
  case Intrinsic::floor:
    return compileRound(I, 9);
  case Intrinsic::ceil:
    return compileRound(I, 10);
  case Intrinsic::round:
  case Intrinsic::trunc:
    return compileRound(I, 11);
  case Intrinsic::rint:
    return compileRound(I, 4);
  case Intrinsic::nearbyint:
    return compileRound(I, 12);
  case Intrinsic::roundeven:
    return compileRound(I, 8);
  case Intrinsic::minnum:
  case Intrinsic::maxnum: {
    // The instructions return the second operand if either is NaN.
    bool Is64 = scalarTy(&I).Size == 8;
    bool Min = I.getIntrinsicID() == Intrinsic::minnum;
    RegLock R = alloc(true, hint(I));
    RegLock L = use(I.getArgOperand(0)), Other = use(I.getArgOperand(1));
    move(R, Other);
    inst(Is64 ? (Min ? X86::MINSDrr : X86::MAXSDrr)
              : (Min ? X86::MINSSrr : X86::MAXSSrr),
         {R, L});
    inst(Is64 ? X86::UCOMISDrr : X86::UCOMISSrr, {L, L});
    size_t Skip = jumpIf({Cond::One, X86::COND_NP}, nullptr);
    move(R, Other);
    bindBranches(Skip, Skip + 1);
    return def(I, std::move(R));
  }
  case Intrinsic::ctpop:
    return compilePopCount(I);
  case Intrinsic::fshl:
  case Intrinsic::fshr: {
    PartTy Ty = scalarTy(&I);
    if (Ty.I1 || I.getArgOperand(0) != I.getArgOperand(1))
      return fail("funnel shift");
    bool Left = I.getIntrinsicID() == Intrinsic::fshl;
    // The instructions reduce the amount modulo the size.
    if (auto *CI = dyn_cast<ConstantInt>(I.getArgOperand(2))) {
      RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
      if (unsigned Amt = CI->getValue().urem(8 * Ty.Size))
        inst(Left ? sized(Ty.Size, X86::ROL8ri, X86::ROL16ri, X86::ROL32ri,
                          X86::ROL64ri)
                  : sized(Ty.Size, X86::ROR8ri, X86::ROR16ri, X86::ROR32ri,
                          X86::ROR64ri),
             {R, Operand::imm(Amt)});
      return def(I, std::move(R));
    }
    RegLock Amt = useIn(I.getArgOperand(2), 0, RCX);
    RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
    inst(Left ? sized(Ty.Size, X86::ROL8rCL, X86::ROL16rCL, X86::ROL32rCL,
                      X86::ROL64rCL)
              : sized(Ty.Size, X86::ROR8rCL, X86::ROR16rCL, X86::ROR32rCL,
                      X86::ROR64rCL),
         {R});
    return def(I, std::move(R));
  }
  case Intrinsic::prefetch: {
    if (cast<ConstantInt>(I.getArgOperand(3))->isZero())
      return fail("instruction prefetch");
    static const unsigned Opcodes[] = {X86::PREFETCHNTA, X86::PREFETCHT2,
                                       X86::PREFETCHT1, X86::PREFETCHT0};
    unsigned Locality = cast<ConstantInt>(I.getArgOperand(2))->getZExtValue();
    return inst(Opcodes[Locality], {mem(address(I.getArgOperand(0)))});
  }
  case Intrinsic::fabs:
    return compileSignBit(I, X86::BTR64ri8, X86::BTR32ri8);
  case Intrinsic::bswap: {
    unsigned Bits = 8 * scalarTy(&I).Size;
    RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
    inst(X86::BSWAP64r, {R});
    if (Bits != 64)
      inst(X86::SHR64ri, {R, Operand::imm(64 - Bits)});
    return def(I, std::move(R), true);
  }
  case Intrinsic::ctlz:
  case Intrinsic::cttz: {
    PartTy Ty = scalarTy(&I);
    if (Ty.I1)
      return fail("bit count type");
    unsigned Bits = 8 * Ty.Size;
    bool Leading = I.getIntrinsicID() == Intrinsic::ctlz;
    RegLock R = allocGP(hint(I)), T = allocGP();
    // bsr and bsf set ZF and no defined result if the input is zero.
    if (Leading) {
      RegLock X = useExt(I.getArgOperand(0), Ty, /*Signed=*/false);
      moveImm(T, 127);
      inst(X86::BSR64rr, {R, X});
    } else {
      RegLock X = useMut(I.getArgOperand(0));
      if (Bits != 64)
        inst(X86::BTS64ri8, {X, Operand::imm(Bits)});
      moveImm(T, 64);
      inst(X86::BSF64rr, {R, X});
    }
    inst(X86::CMOV64rr, {R, T, Operand::imm(X86::COND_E)});
    if (Leading) {
      inst(X86::XOR32ri, {R, Operand::imm(63)});
      if (Bits != 64)
        inst(X86::SUB32ri, {R, Operand::imm(64 - Bits)});
    }
    return def(I, std::move(R), true);
  }
  case Intrinsic::vastart: {
    unsigned NumGP = 0, NumFP = 0;
    for (const ABIPart &P : Sig->Args)
      if (P.Reg != NoReg)
        ++(isFP(P.Reg) ? NumFP : NumGP);
    Addr List = address(I.getArgOperand(0));
    storeImm(NumGP * 8, {4, false, false}, List, 0);
    storeImm(48 + NumFP * 16, {4, false, false}, List, 4);
    RegLock T = allocGP();
    lea(T, Addr::frame(incomingOffset(Sig->StackSize)));
    store(T, I64, List, 8);
    lea(T, Addr::frame(RegSaveArea));
    return store(T, I64, List, 16);
  }
  case Intrinsic::stacksave: {
    RegLock R = allocGP(hint(I));
    inst(X86::MOV64rr, {R, RSP});
    return def(I, std::move(R));
  }
  case Intrinsic::stackrestore:
    return inst(X86::MOV64rr, {RSP, use(I.getArgOperand(0))});
  case Intrinsic::vacopy:
    return copyMemory(address(I.getArgOperand(0)), address(I.getArgOperand(1)),
                      24);
  case Intrinsic::returnaddress:
  case Intrinsic::frameaddress: {
    if (!cast<ConstantInt>(I.getArgOperand(0))->isZero())
      return fail("frame depth");
    RegLock R = allocGP(hint(I));
    if (I.getIntrinsicID() == Intrinsic::returnaddress)
      load(R, I64, Addr::frame(8), 0);
    else
      inst(X86::MOV64rr, {R, RBP});
    return def(I, std::move(R));
  }
  default:
    return DirectCompiler::compileTargetIntrinsic(I);
  }
}

//===----------------------------------------------------------------------===//
// Function
//===----------------------------------------------------------------------===//

void X86DirectCompiler::emitCall(const GlobalValue *GV, const char *Library,
                                 RegId CalleeReg) {
  if (!GV && !Library)
    return inst(X86::CALL64r, {CalleeReg});
  if (GV && (GV->isAbsoluteSymbolRef() || TM.isLargeGlobalValue(GV)))
    return fail("global reference");
  bool ViaGOT;
  uint16_t Spec = X86::S_GOTPCREL;
  if (TLSSym) {
    ViaGOT = F.getParent()->getRtLibUseGOT() &&
             Ctx.getTargetOptions().X86RelaxRelocations;
    // The padding makes the sequence relaxable by the linker.
    inst(X86::DATA16_PREFIX);
    inst(X86::LEA64r, {RDI, ripRelative(TLSSym, X86::S_TLSGD)});
    if (!ViaGOT)
      inst(X86::DATA16_PREFIX);
    inst(X86::DATA16_PREFIX);
    inst(X86::REX64_PREFIX);
  } else {
    unsigned char Flag = ST.classifyGlobalFunctionReference(GV, *F.getParent());
    ViaGOT = Flag == X86II::MO_GOTPCREL || Flag == X86II::MO_GOTPCREL_NORELAX;
    if (Flag == X86II::MO_GOTPCREL_NORELAX)
      Spec = X86::S_GOTPCREL_NORELAX;
    if (!ViaGOT && Flag != X86II::MO_NO_FLAG && Flag != X86II::MO_PLT)
      return fail("call reference");
  }
  const MCSymbol *Sym = GV ? symbol(*GV, /*PreferLocal=*/!ViaGOT)
                           : Ctx.getOrCreateSymbol(Library);
  if (ViaGOT) {
    inst(X86::CALL64m, {ripRelative(Sym, Spec)});
  } else {
    MCInst Call;
    Call.setOpcode(X86::CALL64pcrel32);
    Call.addOperand(MCOperand::createExpr(symExpr(Sym)));
    emit(Call);
  }
}

void X86DirectCompiler::prologue() {
  const Triple &TT = ST.getTargetTriple();
  if (GuardSlot != NoSlot && !TT.isOSGlibc() && !TT.isMusl())
    return fail("stack protector guard");
  // As X86IndirectBranchTracking: the function may be called indirectly.
  if (IBT && (F.hasAddressTaken() || !F.hasLocalLinkage()))
    inst(X86::ENDBR64);
  unsigned DwarfRBP = TRI.getDwarfRegNum(X86::RBP, true);
  inst(X86::PUSH64r, {RBP});
  cfi(MCCFIInstruction::cfiDefCfaOffset(nullptr, 16));
  cfi(MCCFIInstruction::createOffset(nullptr, DwarfRBP, -16));
  inst(X86::MOV64rr, {RBP, RSP});
  cfi(MCCFIInstruction::createDefCfaRegister(nullptr, DwarfRBP));
  // finish() sets the frame size.
  SubSP = offset();
  MCInst Sub;
  Sub.setOpcode(X86::SUB64ri32);
  Sub.addOperand(MCOperand::createReg(X86::RSP));
  Sub.addOperand(MCOperand::createReg(X86::RSP));
  Sub.addOperand(MCOperand::createImm(0));
  emit(Sub);
  if (GuardSlot != NoSlot) {
    inst(X86::MOV64rm, {R11, threadPointer(0x28)});
    store(R11, I64, Addr::frame(GuardSlot), 0);
  }
  if (F.isVarArg()) {
    RegSaveArea = allocFrame(176, Align(16));
    for (auto [Idx, R] : enumerate(ArgGP))
      store(R, I64, Addr::frame(RegSaveArea + 8 * Idx), 0);
    inst(X86::TEST8rr, {RAX, RAX});
    size_t Skip = jumpIf({Cond::One, X86::COND_E}, nullptr);
    for (int Idx = 0; Idx != 8; ++Idx)
      inst(X86::MOVAPSmr,
           {mem(Addr::frame(RegSaveArea + 48 + 16 * Idx)), xmm(Idx)});
    bindBranches(Skip, Skip + 1);
  }
}

void X86DirectCompiler::checkGuard() {
  RegLock T = claim(R11);
  inst(X86::MOV64rm, {T, threadPointer(0x28)});
  inst(X86::CMP64rm, {T, mem(Addr::frame(GuardSlot))});
  size_t OK = jumpIf({Cond::One, X86::COND_E}, nullptr);
  HasCalls = true;
  emitCall(nullptr, "__stack_chk_fail", NoReg);
  bindBranches(OK, OK + 1);
}

// The return registers are locked.
void X86DirectCompiler::epilogue() {
  if (GuardSlot != NoSlot)
    checkGuard();
  Events.push_back({offset(), Event::Flag, MachineInstr::FrameDestroy});
  RestoreSP.push_back(offset());
  // LEAVE is slower.
  inst(X86::MOV64rr, {RSP, RBP});
  inst(X86::POP64r, {RBP});
  cfi(MCCFIInstruction::cfiDefCfa(nullptr, TRI.getDwarfRegNum(X86::RSP, true),
                                  8));
  inst(X86::RET64);
  if (NextBB)
    cfi(MCCFIInstruction::cfiDefCfa(nullptr, TRI.getDwarfRegNum(X86::RBP, true),
                                    16));
}

// Resolve the branches after removing the ranges Drops (offset and size, by
// increasing offset). As in the assembler, every jump starts short, and those
// whose target is out of range grow until there is none.
void X86DirectCompiler::relax(ArrayRef<std::pair<uint32_t, uint32_t>> Drops) {
  // Bytes to remove that end at End: a dropped range, or the bytes that the
  // short form of a jump saves.
  struct Cut {
    uint32_t End, Size;
  };
  SmallVector<Cut, 64> Cuts;
  SmallVector<uint32_t, 64> CutOf, TargetCut;
  auto LengthOf = [](const Branch &B) { return B.Conditional ? 6 : 5; };
  for (const Branch &B : Branches) {
    for (; !Drops.empty() && Drops[0].first <= B.Pos;
         Drops = Drops.drop_front())
      Cuts.push_back({Drops[0].first + Drops[0].second, Drops[0].second});
    CutOf.push_back(Cuts.size());
    Cuts.push_back({B.Pos + LengthOf(B), uint32_t(LengthOf(B)) - 2});
  }
  for (auto [Pos, Size] : Drops)
    Cuts.push_back({Pos + Size, Size});
  if (Cuts.empty())
    return;
  // The number of cuts up to an offset.
  auto CutsBefore = [&](uint32_t Off) -> uint32_t {
    return partition_point(Cuts, [&](const Cut &C) { return C.End <= Off; }) -
           Cuts.begin();
  };
  for (Branch &B : Branches) {
    B.Target = targetOf(B);
    TargetCut.push_back(CutsBefore(B.Target));
  }
  // The bytes removed by the first N cuts.
  SmallVector<uint32_t, 64> Removed(Cuts.size() + 1);
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto [Idx, C] : enumerate(Cuts))
      Removed[Idx + 1] = Removed[Idx] + C.Size;
    for (auto [Idx, B] : enumerate(Branches)) {
      Cut &C = Cuts[CutOf[Idx]];
      int64_t Distance = int64_t(B.Target - Removed[TargetCut[Idx]]) -
                         int64_t(C.End - Removed[CutOf[Idx] + 1]);
      if (C.Size && !isInt<8>(Distance)) {
        C.Size = 0;
        Changed = true;
      }
    }
  }

  for (auto [Idx, B] : enumerate(Branches)) {
    uint32_t End = Cuts[CutOf[Idx]].End;
    uint32_t Target = B.Target - Removed[TargetCut[Idx]];
    int32_t Distance = Target - (End - Removed[CutOf[Idx] + 1]);
    if (Cuts[CutOf[Idx]].Size) {
      // jmp rel32 (E9 cd) becomes EB cb; jcc rel32 (0F 8x cd) becomes 7x cb.
      Code[B.Pos] =
          B.Conditional ? char(0x70 | (Code[B.Pos + 1] & 0xf)) : char(0xeb);
      Code[B.Pos + 1] = char(Distance);
    } else {
      support::endian::write32le(&Code[End - 4], Distance);
    }
    if (RecordInsts)
      labelTarget(*instAt(B.Pos), 0, Target);
  }

  char *Dst = Code.data();
  uint32_t Src = 0;
  for (const Cut &C : Cuts) {
    Dst = std::copy(Code.data() + Src, Code.data() + C.End - C.Size, Dst);
    Src = C.End;
  }
  Dst = std::copy(Code.data() + Src, Code.end(), Dst);
  Code.truncate(Dst - Code.data());

  // Offsets mostly come in increasing order.
  uint32_t Cur = 0;
  remapOffsets([&](uint32_t Off) {
    if (Cur && Cuts[Cur - 1].End > Off)
      Cur = CutsBefore(Off);
    while (Cur != Cuts.size() && Cuts[Cur].End <= Off)
      ++Cur;
    return Off - Removed[Cur];
  });
}

void X86DirectCompiler::finish() {
  if (FrameSize + MaxCallFrame > (1u << 30))
    return fail("frame size");
  uint32_t Total = alignTo(FrameSize + MaxCallFrame, 16);
  // A frame that spans a guard page needs probes, which are not implemented.
  if (Total >= 4096 && F.hasFnAttribute("probe-stack"))
    return fail("stack probe");
  // A leaf function with a small frame uses the red zone.
  if (!HasCalls && !DynamicStack && Total <= 128 &&
      !F.hasFnAttribute(Attribute::NoRedZone))
    Total = 0;
  MachineFrameInfo &MFI = MF.getFrameInfo();
  MFI.setStackSize(Total + 8);
  // Debug info describes variables relative to rbp.
  MFI.setFrameAddressIsTaken(true);

  // Offsets and sizes of the code to remove.
  SmallVector<std::pair<uint32_t, uint32_t>, 4> Drops;
  if (!Total) {
    Drops.emplace_back(SubSP, 7);
    // rsp already equals rbp.
    if (!DynamicStack)
      for (uint32_t Off : RestoreSP)
        Drops.emplace_back(Off, 3);
    if (RecordInsts)
      for (auto [Off, Size] : Drops)
        Encoded.Insts.erase(instAt(Off));
  } else {
    if (RecordInsts) {
      MCInst &Sub = instAt(SubSP)->second;
      Sub.getOperand(2).setImm(Total);
      if (Total <= 127)
        Sub.setOpcode(X86::SUB64ri8);
    }
    if (Total <= 127) {
      // sub rsp, imm32 (48 81 EC id) becomes sub rsp, imm8 (48 83 EC ib).
      Code[SubSP + 1] = char(0x83);
      Code[SubSP + 3] = char(Total);
      Drops.emplace_back(SubSP + 4, 3);
    } else {
      support::endian::write32le(&Code[SubSP + 3], Total);
    }
  }
  relax(Drops);
}

namespace {
class X86DirectCodeGen final : public DirectCodeGen {
  bool IBT = false;

public:
  static char ID;
  X86DirectCodeGen(X86TargetMachine &TM, const DirectCodeGenOptions &Opts)
      : DirectCodeGen(ID, TM, Opts, &X86AsmPrinter::ID) {}

  StringRef getPassName() const override { return "X86 Direct Code Generator"; }
  bool doInitialization(Module &M) override {
    IBT = M.getModuleFlag("cf-protection-branch");
    return DirectCodeGen::doInitialization(M);
  }

private:
  // The shadow stack needs no code.
  bool isHandledModuleFlag(const Module::ModuleFlagEntry &Flag) const override {
    StringRef Key = Flag.Key->getString();
    return Key == "cf-protection-branch" || Key == "cf-protection-return";
  }
  // Options of skipped passes that apply regardless of function attributes.
  const char *unsupportedModule(const Module &M) const override {
    const X86Options &CL = static_cast<X86TargetMachine &>(TM).getCLOpts();
    if (CL.indirect_branch_tracking || CL.speculative_load_hardening ||
        CL.seses_enable_without_lvi_cfi)
      return "codegen option";
    return nullptr;
  }
  const char *unsupportedSubtarget(const MachineFunction &MF) const override;
  std::unique_ptr<DirectCompiler>
  createCompiler(MachineFunction &MF, DirectCompiler::ModuleState &G) override {
    return std::make_unique<X86DirectCompiler>(MF, G, IBT);
  }
};
} // namespace

char X86DirectCodeGen::ID = 0;

// Target features and the triple select passes that would rewrite or
// instrument the code: hardening, reserved registers, sandboxing. They may come
// from -mattr as well as "target-features", so query the subtarget.
const char *
X86DirectCodeGen::unsupportedSubtarget(const MachineFunction &MF) const {
  const auto &ST = MF.getSubtarget<X86Subtarget>();
  if (!ST.is64Bit() || !ST.isTargetELF() || ST.isOSWindows() ||
      ST.getTargetTriple().isLFI() || ST.isTarget64BitILP32() ||
      TM.getCodeModel() != CodeModel::Small)
    return "target";
  if (!ST.hasSSE2() || ST.useSoftFloat() || ST.hasUserReservedRegisters() ||
      ST.useIndirectThunkCalls() || ST.useIndirectThunkBranches() ||
      ST.useLVILoadHardening() ||
      ST.useSpeculativeExecutionSideEffectSuppression() || ST.hardenSlsRet() ||
      ST.hardenSlsIJmp() ||
      (static_cast<X86TargetMachine &>(TM).getCLOpts().enable_branch_hint &&
       ST.hasBranchHint()))
    return "target feature";
  return nullptr;
}

FunctionPass *
llvm::createX86DirectCodeGenPass(X86TargetMachine &TM,
                                 const DirectCodeGenOptions &Opts) {
  return new X86DirectCodeGen(TM, Opts);
}
