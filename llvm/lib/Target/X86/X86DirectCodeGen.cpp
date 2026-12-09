//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The X86 part of the direct -O0 code generator; see
// llvm/CodeGen/DirectCodeGen.h. x86-64 ELF with a fixed rbp frame, or a
// fixed rsp frame where the frame pointer may be omitted.
// Constant-offset addresses, one scaled variable index, loads used by the
// next instruction and operands that are only in their frame slot are folded
// into memory operands.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86EncodingOptimization.h"
#include "MCTargetDesc/X86MCAsmInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86.h"
#include "X86AsmPrinter.h"
#include "X86InstrInfo.h"
#include "X86Subtarget.h"
#include "X86TargetMachine.h"
#include "llvm/CodeGen/DirectCodeGen.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCDwarf.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

namespace {
// Register ids: 0-15 are the general-purpose registers in hardware encoding
// order, 16-31 are XMM0-XMM15.
enum : uint8_t {
  RAX = 0,
  RCX = 1,
  RDX = 2,
  RSI = 6,
  RDI = 7,
  R8 = 8,
  R9 = 9,
  R10 = 10,
  R11 = 11,
  XMM0 = 16,
};
} // namespace

const MCPhysReg GR64[16] = {X86::RAX, X86::RCX, X86::RDX, X86::RBX,
                            X86::RSP, X86::RBP, X86::RSI, X86::RDI,
                            X86::R8,  X86::R9,  X86::R10, X86::R11,
                            X86::R12, X86::R13, X86::R14, X86::R15};
const MCPhysReg GR32[16] = {X86::EAX,  X86::ECX,  X86::EDX,  X86::EBX,
                            X86::ESP,  X86::EBP,  X86::ESI,  X86::EDI,
                            X86::R8D,  X86::R9D,  X86::R10D, X86::R11D,
                            X86::R12D, X86::R13D, X86::R14D, X86::R15D};
const MCPhysReg GR16[16] = {X86::AX,   X86::CX,   X86::DX,   X86::BX,
                            X86::SP,   X86::BP,   X86::SI,   X86::DI,
                            X86::R8W,  X86::R9W,  X86::R10W, X86::R11W,
                            X86::R12W, X86::R13W, X86::R14W, X86::R15W};
const MCPhysReg GR8[16] = {X86::AL,   X86::CL,   X86::DL,   X86::BL,
                           X86::SPL,  X86::BPL,  X86::SIL,  X86::DIL,
                           X86::R8B,  X86::R9B,  X86::R10B, X86::R11B,
                           X86::R12B, X86::R13B, X86::R14B, X86::R15B};
const MCPhysReg XMM[16] = {X86::XMM0,  X86::XMM1,  X86::XMM2,  X86::XMM3,
                           X86::XMM4,  X86::XMM5,  X86::XMM6,  X86::XMM7,
                           X86::XMM8,  X86::XMM9,  X86::XMM10, X86::XMM11,
                           X86::XMM12, X86::XMM13, X86::XMM14, X86::XMM15};

// Allocation order. Argument registers come last so that call operands rarely
// sit in them, but XMM8-XMM15 come after them because they need a REX prefix.
constexpr uint8_t GPOrder[] = {RAX, R10, R11, R9, R8, RCX, RDX, RSI, RDI};
constexpr uint8_t FPOrder[] = {23, 22, 21, 20, 19, 18, 17, 16,
                               24, 25, 26, 27, 28, 29, 30, 31};
constexpr uint8_t ArgGP[] = {RDI, RSI, RDX, RCX, R8, R9};
// An sret pointer is an ordinary argument.
constexpr DirectCompiler::RegisterInfo X86Regs = {
    GPOrder,
    FPOrder,
    ArgGP,
    /*FirstFP=*/XMM0,
    /*NumFPArgs=*/8,
    /*NumRegs=*/32,
    {RAX, RDX},
    /*FirstRetFP=*/XMM0,
    /*SRetArg=*/DirectCompiler::NoReg,
    /*RetHint=*/DirectCompiler::NoReg};

// Whether each directly encoded branch is checked against MCCodeEmitter.
#ifdef NDEBUG
constexpr bool CheckFastEncoding = false;
#else
constexpr bool CheckFastEncoding = true;
#endif

namespace {
struct Mem {
  MCRegister Base;
  int64_t Disp = 0;
  MCRegister Index = {};
  unsigned Scale = 1;
  const MCExpr *Expr = nullptr;
  MCRegister Segment = {};
  Mem(MCRegister Base, int64_t Disp, MCRegister Index = {}, unsigned Scale = 1,
      const MCExpr *Expr = nullptr)
      : Base(Base), Disp(Disp), Index(Index), Scale(Scale), Expr(Expr) {}
};

class X86DirectCompiler final : public DirectCompiler {
public:
  X86DirectCompiler(const Function &F, const X86Subtarget &ST, AsmPrinter &AP,
                    const MCCodeEmitter &CE, ModuleState &G, unsigned DwarfRSP,
                    unsigned DwarfRBP, bool IBT, bool Frameless)
      : DirectCompiler(F, ST, AP, CE, G, X86Regs), ST(ST), DwarfRSP(DwarfRSP),
        DwarfRBP(DwarfRBP), IBT(IBT), Frameless(Frameless) {
    // A fixed frame object at offset X is at rbp + X + 16.
    FixedObjectBias = -16;
    MinAllocaAlign = 1;
  }

private:
  const X86Subtarget &ST;
  unsigned DwarfRSP, DwarfRBP;
  // Whether indirect branch targets get an ENDBR64.
  bool IBT;
  // Whether rsp is the frame register. Frame objects are then allocated
  // upwards from rsp, so that their offsets are final when allocated. A frame
  // offset is the rsp displacement plus SPBias, which keeps it negative, as 0
  // means no slot.
  bool Frameless;
  static constexpr int32_t SPBias = -(1 << 30);
  MCRegister FrameReg = X86::RBP;
  // Position of the frame size immediate in the prologue.
  size_t FramePatch = 0;
  // Offsets of the "mov rsp, rbp", or of the "add rsp, imm32", of each
  // epilogue.
  SmallVector<uint32_t, 2> EpilogueMovs;
  // Variadic function state: frame offset of the register save area, the
  // initial va_list offsets, and the frame offset of the first stack argument.
  int32_t RegSaveArea = 0;
  unsigned VAGPOffset = 0, VAFPOffset = 0;
  int32_t VAStackOff = 0;
  const Argument *SRetArg = nullptr;

  // Encoding.
  void addMem(MCInst &I, const Mem &M) {
    if (!fitsDisp(M.Disp))
      fail("memory offset");
    I.addOperand(MCOperand::createReg(M.Base));
    I.addOperand(MCOperand::createImm(M.Scale));
    I.addOperand(MCOperand::createReg(M.Index));
    if (M.Expr)
      I.addOperand(MCOperand::createExpr(
          M.Disp ? MCBinaryExpr::createAdd(
                       M.Expr, MCConstantExpr::create(M.Disp, Ctx), Ctx)
                 : M.Expr));
    else
      I.addOperand(MCOperand::createImm(M.Disp));
    I.addOperand(MCOperand::createReg(M.Segment));
  }
  void op0(unsigned Opc) {
    MCInst I;
    I.setOpcode(Opc);
    emit(I);
  }
  void opR(unsigned Opc, MCRegister A) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    emit(I);
  }
  void opRR(unsigned Opc, MCRegister A, MCRegister B) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    I.addOperand(MCOperand::createReg(B));
    emit(I);
  }
  void opRRR(unsigned Opc, MCRegister A, MCRegister B, MCRegister C) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    I.addOperand(MCOperand::createReg(B));
    I.addOperand(MCOperand::createReg(C));
    emit(I);
  }
  // Emit an instruction with an immediate in the encoding the assembler
  // chooses, so that text output assembles to the same bytes.
  void emitImm(MCInst &I) {
    if (!X86::optimizeShiftRotateWithImmediateOne(I))
      X86::optimizeToFixedRegisterOrShortImmediateForm(I);
    emit(I);
  }
  void opRI(unsigned Opc, MCRegister A, int64_t Imm) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    I.addOperand(MCOperand::createImm(Imm));
    emitImm(I);
  }
  void opRRI(unsigned Opc, MCRegister A, MCRegister B, int64_t Imm) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    I.addOperand(MCOperand::createReg(B));
    I.addOperand(MCOperand::createImm(Imm));
    emitImm(I);
  }
  void checkBranch(const MCInst &I, size_t Start);
  void opRM(unsigned Opc, MCRegister A, const Mem &M) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    addMem(I, M);
    emit(I);
  }
  void opMR(unsigned Opc, const Mem &M, MCRegister A) {
    MCInst I;
    I.setOpcode(Opc);
    addMem(I, M);
    I.addOperand(MCOperand::createReg(A));
    emit(I);
  }
  void opM(unsigned Opc, const Mem &M) {
    MCInst I;
    I.setOpcode(Opc);
    addMem(I, M);
    emit(I);
  }
  void opRRM(unsigned Opc, MCRegister A, MCRegister B, const Mem &M) {
    MCInst I;
    I.setOpcode(Opc);
    I.addOperand(MCOperand::createReg(A));
    I.addOperand(MCOperand::createReg(B));
    addMem(I, M);
    emit(I);
  }
  // File[A - First] op= V, reading V in place if it is only in its slot.
  void opRV(unsigned RR, unsigned RM, uint8_t A, const Value *V,
            const MCPhysReg *File, uint8_t First = 0) {
    MCRegister AR = File[A - First];
    if (int32_t S = slotOnly(V))
      return opRRM(RM, AR, AR, frame(S));
    uint8_t B = useRO(V);
    opRRR(RR, AR, AR, File[B - First]);
    keep(B);
  }
  void opMI(unsigned Opc, const Mem &M, int64_t Imm) {
    MCInst I;
    I.setOpcode(Opc);
    addMem(I, M);
    I.addOperand(MCOperand::createImm(Imm));
    emitImm(I);
  }
  void zeroGP(uint8_t R) { opRRR(X86::XOR32rr, GR32[R], GR32[R], GR32[R]); }
  void movImm(uint8_t R, int64_t V, unsigned Size) override {
    if (Size <= 4)
      V = uint32_t(V);
    if (V == 0)
      zeroGP(R);
    else if (isUInt<32>(V))
      opRI(X86::MOV32ri, GR32[R], V);
    else if (isInt<32>(V))
      opRI(X86::MOV64ri32, GR64[R], V);
    else
      opRI(X86::MOV64ri, GR64[R], V);
  }
  Mem frame(int32_t Off) const {
    return Mem{FrameReg, int64_t(Off) + FrameRegBias};
  }

  // Branch::Pos is the offset of the rel32 field, which is always the last
  // four bytes of the instruction.
  void patch32(size_t Pos, int32_t V) {
    support::endian::write32le(&Code[Pos], V);
  }
  // Emit JCC_4 (CC >= 0) or JMP_4 with a zero rel32, patched later.
  void branch(int CC) {
    if (!G.Text) {
      size_t Start = Code.size();
      unsigned Len = CC < 0 ? 5 : 6;
      Code.resize_for_overwrite(Start + 8);
      char *P = Code.data() + Start;
      if (CC < 0) {
        P[0] = char(0xE9);
      } else {
        P[0] = 0x0F;
        P[1] = char(0x80 | CC);
      }
      support::endian::write32le(P + Len - 4, 0);
      Code.truncate(Start + Len);
      if (!CheckFastEncoding)
        return;
    }
    MCInst I;
    I.setOpcode(CC < 0 ? X86::JMP_4 : X86::JCC_4);
    I.addOperand(MCOperand::createImm(0));
    if (CC >= 0)
      I.addOperand(MCOperand::createImm(CC));
    if (G.Text)
      return emitBranch(I);
    checkBranch(I, Code.size() - (CC < 0 ? 5 : 6));
  }
  uint32_t emitJcc(unsigned CC) override {
    branch(CC);
    return Code.size() - 4;
  }
  uint32_t emitJmp() override {
    branch(-1);
    return Code.size() - 4;
  }
  unsigned invertCC(unsigned CC) override {
    return X86::GetOppositeBranchCondition(X86::CondCode(CC));
  }
  void relaxBranches(ArrayRef<std::pair<uint32_t, uint32_t>> Drops);

  int32_t allocFrame(uint64_t Size, uint64_t Alignment) override {
    if (Frameless) {
      uint64_t Off = alignTo(FrameSize, Alignment);
      FrameSize = Off + Size;
      return int32_t(Off) + SPBias;
    }
    FrameSize = alignTo(FrameSize + Size, Alignment);
    return -int32_t(FrameSize);
  }
  // The guard, allocated first, must sit above the objects it guards.
  int32_t allocGuardedFrame(uint64_t Size, uint64_t Alignment) override {
    Frameless = false;
    return allocFrame(Size, Alignment);
  }
  void loadMem(uint8_t R, ValTy VT, const Mem &M) {
    if (VT.FP)
      opRM(VT.Size == 4 ? X86::MOVSSrm : X86::MOVSDrm, XMM[R - XMM0], M);
    else if (VT.Size == 1)
      opRM(X86::MOVZX32rm8, GR32[R], M);
    else if (VT.Size == 2)
      opRM(X86::MOVZX32rm16, GR32[R], M);
    else if (VT.Size == 4)
      opRM(X86::MOV32rm, GR32[R], M);
    else
      opRM(X86::MOV64rm, GR64[R], M);
  }
  // Copy exactly Len bytes; reading past the source object could fault.
  void copyMem(Mem D, Mem S, unsigned Len) {
    uint8_t R = allocGP();
    for (unsigned Off = 0, Size; Off != Len;
         Off += Size, D.Disp += Size, S.Disp += Size) {
      Size = std::min(8u, llvm::bit_floor(Len - Off));
      ValTy VT{uint8_t(Size)};
      loadMem(R, VT, S);
      storeMem(D, VT, R);
    }
    release(R);
  }
  void storeMem(const Mem &M, ValTy VT, uint8_t R) {
    if (VT.FP)
      opMR(VT.Size == 4 ? X86::MOVSSmr : X86::MOVSDmr, M, XMM[R - XMM0]);
    else if (VT.Size == 1)
      opMR(X86::MOV8mr, M, GR8[R]);
    else if (VT.Size == 2)
      opMR(X86::MOV16mr, M, GR16[R]);
    else if (VT.Size == 4)
      opMR(X86::MOV32mr, M, GR32[R]);
    else
      opMR(X86::MOV64mr, M, GR64[R]);
  }
  void storeSlot(int32_t Slot, ValTy VT, uint8_t R) override {
    if (!VT.FP)
      VT.Size = 8;
    storeMem(frame(Slot), VT, R);
  }
  void loadSlot(uint8_t R, ValTy VT, int32_t Slot) override {
    loadMem(R, VT, frame(Slot));
  }
  bool storeImmToSlot(int32_t Slot, int64_t Imm) override {
    if (!isInt<32>(Imm))
      return false;
    opMI(X86::MOV64mi32, frame(Slot), Imm);
    return true;
  }
  void regMove(uint8_t Dst, uint8_t Src) override {
    if (Dst == Src)
      return;
    if (Dst >= XMM0)
      opRR(X86::MOVAPSrr, XMM[Dst - XMM0], XMM[Src - XMM0]);
    else
      opRR(X86::MOV64rr, GR64[Dst], GR64[Src]);
  }

  // Constants and globals.
  const MCExpr *symExpr(const MCSymbol *Sym, uint16_t Spec = 0) {
    return MCSymbolRefExpr::create(Sym, Spec, Ctx);
  }
  // Set R to the address of GV under the local-exec or initial-exec TLS
  // model. Return false under another model.
  bool execTLSAddr(const GlobalValue &GV, uint8_t R) {
    TLSModel::Model Model = AP.TM.getTLSModel(&GV);
    if (AP.TM.useEmulatedTLS() || AP.TM.useTLSDESC() ||
        (Model != TLSModel::LocalExec && Model != TLSModel::InitialExec))
      return false;
    const MCSymbol *Sym = sym(GV, /*PreferLocal=*/false);
    Mem TP{MCRegister(), 0};
    TP.Segment = X86::FS;
    opRM(X86::MOV64rm, GR64[R], TP);
    if (Model == TLSModel::LocalExec) {
      opRM(X86::LEA64r, GR64[R],
           {GR64[R], 0, MCRegister(), 1, symExpr(Sym, X86::S_TPOFF)});
    } else {
      MCInst Add;
      Add.setOpcode(X86::ADD64rm);
      Add.addOperand(MCOperand::createReg(GR64[R]));
      Add.addOperand(MCOperand::createReg(GR64[R]));
      addMem(Add,
             {X86::RIP, 0, MCRegister(), 1, symExpr(Sym, X86::S_GOTTPOFF)});
      emit(Add);
    }
    return true;
  }
  void globalAddr(const GlobalValue &GV, int64_t Off, uint8_t R) override {
    // A constant cannot make the call of the dynamic TLS models.
    if (GV.isThreadLocal() && isInt<32>(Off) && execTLSAddr(GV, R)) {
      if (Off)
        addDisp(R, R, Off);
      return;
    }
    if (GV.isThreadLocal() || GV.isAbsoluteSymbolRef() ||
        AP.TM.isLargeGlobalValue(&GV) || !isInt<32>(Off))
      return fail("global reference");
    unsigned char Flag = ST.classifyGlobalReference(&GV);
    if (Flag == X86II::MO_NO_FLAG) {
      opRM(X86::LEA64r, GR64[R],
           {X86::RIP, Off, MCRegister(), 1, symExpr(sym(GV, true))});
    } else if (Flag == X86II::MO_GOTPCREL ||
               Flag == X86II::MO_GOTPCREL_NORELAX) {
      opRM(X86::MOV64rm, GR64[R],
           {X86::RIP, 0, MCRegister(), 1,
            symExpr(sym(GV, false), Flag == X86II::MO_GOTPCREL
                                        ? X86::S_GOTPCREL
                                        : X86::S_GOTPCREL_NORELAX)});
      if (Off)
        opRRI(X86::ADD64ri32, GR64[R], GR64[R], Off);
    } else {
      fail("global reference kind");
    }
  }
  void fpConstant(uint8_t R, uint64_t Bits, ValTy VT) override {
    MCRegister X = XMM[R - XMM0];
    if (!Bits)
      return opRRR(X86::XORPSrr, X, X, X);
    uint8_t T = allocGP();
    movImm(T, Bits, VT.Size);
    if (VT.Size == 8)
      opRR(X86::MOV64toPQIrr, X, GR64[T]);
    else
      opRR(X86::MOVDI2PDIrr, X, GR32[T]);
    release(T);
  }

  uint8_t useDeferred(const Value *V, ValInfo &VI, ValTy VT,
                      uint8_t R) override {
    uint8_t Tmp;
    if (VI.Kind == ValInfo::DeferredGEP) {
      Mem M = addr(V, Tmp);
      R = resultReg(R, Tmp);
      opRM(X86::LEA64r, GR64[R], M);
      return R;
    }
    Mem M = addr(cast<LoadInst>(V)->getPointerOperand(), Tmp);
    R = resultReg(R, Tmp);
    loadMem(R, VT, M);
    ZExtKnown = true;
    return R;
  }
  // Extensions of a narrow value held in a general-purpose register.
  void zext32(uint8_t R, ValTy VT) override {
    if (VT.I1)
      opRRI(X86::AND32ri, GR32[R], GR32[R], 1);
    else if (VT.Size == 1)
      opRR(X86::MOVZX32rr8, GR32[R], GR8[R]);
    else if (VT.Size == 2)
      opRR(X86::MOVZX32rr16, GR32[R], GR16[R]);
  }
  void sext32(uint8_t R, ValTy VT) override {
    if (VT.I1) {
      opRRI(X86::AND32ri, GR32[R], GR32[R], 1);
      opRR(X86::NEG32r, GR32[R], GR32[R]);
    } else if (VT.Size == 1) {
      opRR(X86::MOVSX32rr8, GR32[R], GR8[R]);
    } else if (VT.Size == 2) {
      opRR(X86::MOVSX32rr16, GR32[R], GR16[R]);
    }
  }
  void sext64(uint8_t R, ValTy VT) override {
    if (VT.I1) {
      opRRI(X86::AND32ri, GR32[R], GR32[R], 1);
      opRR(X86::NEG64r, GR64[R], GR64[R]);
    } else if (VT.Size == 1) {
      opRR(X86::MOVSX64rr8, GR64[R], GR8[R]);
    } else if (VT.Size == 2) {
      opRR(X86::MOVSX64rr16, GR64[R], GR16[R]);
    } else if (VT.Size == 4) {
      opRR(X86::MOVSX64rr32, GR64[R], GR32[R]);
    }
  }
  void zextLow32(uint8_t R) override { opRR(X86::MOV32rr, GR32[R], GR32[R]); }

  // A global addressed RIP-relative without the GOT.
  bool isDirectGlobal(const Value *P) {
    auto *GV = dyn_cast<GlobalVariable>(P);
    return GV && !GV->isThreadLocal() && GV->getAddressSpace() == 0 &&
           !GV->isAbsoluteSymbolRef() && !AP.TM.isLargeGlobalValue(GV) &&
           ST.classifyGlobalReference(GV) == X86II::MO_NO_FLAG;
  }
  // The stack alignment of a byval argument, as in the regular pipeline.
  Align byValAlign(MaybeAlign StackAlign, MaybeAlign ParamAlign,
                   Type *Ty) const {
    return std::max(StackAlign.value_or(ParamAlign.value_or(
                        ST.getTargetLowering()->getByValTypeAlignment(Ty, DL))),
                    Align(8));
  }
  // A direct global is addressed RIP-relative.
  bool isFixedAddress(const Value *P) override {
    return isDirectGlobal(P) || DirectCompiler::isFixedAddress(P);
  }
  void addDisp(uint8_t Dst, uint8_t Base, int64_t Disp) override {
    opRM(X86::LEA64r, GR64[Dst],
         Base == NoReg ? frame(Disp) : Mem{GR64[Base], Disp});
  }
  void addScaled(uint8_t R, uint8_t X, int64_t Stride) override {
    if (isPowerOf2_64(Stride) && uint64_t(Stride) <= 8) {
      opRM(X86::LEA64r, GR64[R], {GR64[R], 0, GR64[X], unsigned(Stride)});
      return;
    }
    if (!isInt<32>(Stride))
      return fail("gep stride");
    opRRI(X86::IMUL64rri32, GR64[X], GR64[X], Stride);
    opRRR(X86::ADD64rr, GR64[R], GR64[R], GR64[X]);
  }

  // Memory operand for a pointer. Tmp receives a register to keep(), if any.
  Mem addr(const Value *P, uint8_t &Tmp) {
    Tmp = NoReg;
    // Address spaces 256-258 are segment-relative.
    if (P->getType()->getPointerAddressSpace() != 0) {
      fail("address space");
      return frame(0);
    }
    if (auto *VI = lookup(P); VI) {
      if (VI->Kind == ValInfo::Alloca)
        return frame(VI->Slot);
      if (VI->Kind == ValInfo::DeferredGEP) {
        auto *GEP = cast<GetElementPtrInst>(P);
        Mem M = addr(GEP->getPointerOperand(), Tmp);
        if (GEP->hasAllConstantIndices())
          M.Disp += constGEPOffset(*GEP);
        else
          addIndex(*GEP, M, Tmp);
        return M;
      }
    }
    if (isDirectGlobal(P))
      return {X86::RIP, 0, MCRegister(), 1,
              symExpr(sym(*cast<GlobalVariable>(P), true))};
    Tmp = useRO(P);
    return Mem{GR64[Tmp], 0};
  }
  // Add the indices of GEP, which canFoldIndex accepted, to M.
  void addIndex(const GetElementPtrInst &GEP, Mem &M, uint8_t &Tmp) {
    for (gep_type_iterator GTI = gep_type_begin(GEP), E = gep_type_end(GEP);
         GTI != E; ++GTI) {
      const Value *Idx = GTI.getOperand();
      if (StructType *STy = GTI.getStructTypeOrNull()) {
        M.Disp += DL.getStructLayout(STy)->getElementOffset(
            cast<ConstantInt>(Idx)->getZExtValue());
        continue;
      }
      int64_t Stride = GTI.getSequentialElementStride(DL).getFixedValue();
      if (auto *CI = dyn_cast<ConstantInt>(Idx)) {
        M.Disp += CI->getSExtValue() * Stride;
        continue;
      }
      // RIP-relative addressing takes no index.
      if (M.Base == X86::RIP) {
        Tmp = allocGP();
        UsedVal[Tmp] = nullptr;
        opRM(X86::LEA64r, GR64[Tmp], M);
        M = Mem{GR64[Tmp], 0};
      }
      ValTy XT = typeOf(Idx);
      bool Scale = uint64_t(Stride) <= 8 && isPowerOf2_64(Stride);
      uint8_t X = XT.Size == 8 && Scale ? useRO(Idx) : use(Idx);
      sext64(X, XT);
      if (!Scale) {
        opRRI(X86::IMUL64rri32, GR64[X], GR64[X], Stride);
        Stride = 1;
      }
      // Only the one instruction that takes M reads X, and it may write X.
      keep(X);
      M.Index = GR64[X];
      M.Scale = Stride;
    }
  }
  bool canFoldIndex(const GetElementPtrInst &GEP) override;

  // The slot of V if V is only there, to be read as a memory operand;
  // otherwise 0.
  int32_t slotOnly(const Value *V) {
    auto *VI = lookup(V);
    return VI && VI->Kind == ValInfo::Normal && VI->Reg == NoReg ? slotFor(*VI)
                                                                 : 0;
  }

  MCRegister gpr64(uint8_t R) const override { return GR64[R]; }
  uint8_t exceptionPointerReg() override { return RAX; }
  uint8_t exceptionSelectorReg() override { return RDX; }

  bool prologue() override;
  bool finish() override;
  unsigned emitCondition(const Value *C) override {
    if (auto *VI = lookup(C); VI && VI->Kind == ValInfo::DeferredCmp)
      return emitICmp(*cast<ICmpInst>(C));
    if (int32_t S = slotOnly(C)) {
      opMI(X86::TEST8mi, frame(S), 1);
      return X86::COND_NE;
    }
    uint8_t R = use(C);
    opRI(X86::TEST8ri, GR8[R], 1);
    release(R);
    return X86::COND_NE;
  }
  unsigned emitCaseCompare(uint8_t R, bool Is64, int64_t V,
                           bool Greater) override {
    if (!Is64) {
      opRI(X86::CMP32ri, GR32[R], V);
    } else if (isInt<32>(V)) {
      opRI(X86::CMP64ri32, GR64[R], V);
    } else {
      uint8_t T = allocGP();
      opRI(X86::MOV64ri, GR64[T], V);
      opRR(X86::CMP64rr, GR64[R], GR64[T]);
      release(T);
    }
    return Greater ? X86::COND_G : X86::COND_E;
  }
  void emitTrap(bool Debug) override { op0(Debug ? X86::INT3 : X86::TRAP); }
  void emitLandingPadEntry() override {
    if (IBT)
      op0(X86::ENDBR64);
  }
  // The guard value is at %fs:0x28. R11 is free in the prologue and at a
  // return.
  Mem stackGuard() {
    Mem M{MCRegister(), 0x28};
    M.Segment = X86::FS;
    return M;
  }
  unsigned emitICmp(const ICmpInst &I) override;
  void setCC(uint8_t R, unsigned CC) override { opRI(X86::SETCCr, GR8[R], CC); }
  void emitCallTo(const Function *Direct, const char *LibName,
                  bool MayThrow) override;
  void emitCall(const Instruction &I, const Value *Callee, const char *LibName,
                ArrayRef<const Value *> Args, const CallBase *Attrs,
                bool IsVarArg, bool MayThrow) override;
  bool canFoldLoadInto(const ICmpInst &Cmp, const LoadInst &L) override;
  void compileLoad(const LoadInst &I) override;
  void compileStore(const StoreInst &I) override;
  void compileBinary(const BinaryOperator &I) override;
  void compileFCmp(const FCmpInst &I) override;
  void compileSelect(const SelectInst &I) override;
  void compileCast(const CastInst &I) override;
  void compileFNeg(const UnaryOperator &I) override;
  void compileTargetIntrinsic(const IntrinsicInst &I) override;
  void emitSmallMemcpy(const Value *Dst, const Value *Src,
                       unsigned Len) override;
  void compileThreadLocalAddress(const IntrinsicInst &I);
  void compileDynamicAlloca(const AllocaInst &I) override;
  uint8_t emitOverflowOp(const WithOverflowInst &I, bool Is64,
                         unsigned &CC) override;
  void emitBinOp64(unsigned Opcode, uint8_t R, uint8_t B) override {
    unsigned Opc = Opcode == Instruction::Add   ? X86::ADD64rr
                   : Opcode == Instruction::Sub ? X86::SUB64rr
                                                : X86::XOR64rr;
    opRRR(Opc, GR64[R], GR64[R], GR64[B]);
  }
  void emitI128Op(unsigned Opcode, uint8_t Lo, uint8_t Hi, uint8_t BLo,
                  uint8_t BHi) override {
    unsigned L, H;
    switch (Opcode) {
    case Instruction::Add:
      L = X86::ADD64rr, H = X86::ADC64rr;
      break;
    case Instruction::Sub:
      L = X86::SUB64rr, H = X86::SBB64rr;
      break;
    case Instruction::And:
      L = H = X86::AND64rr;
      break;
    case Instruction::Or:
      L = H = X86::OR64rr;
      break;
    default:
      L = H = X86::XOR64rr;
      break;
    }
    opRRR(L, GR64[Lo], GR64[Lo], GR64[BLo]);
    opRRR(H, GR64[Hi], GR64[Hi], GR64[BHi]);
  }
  void emitI128ShiftImm(unsigned Opcode, uint8_t Lo, uint8_t Hi,
                        unsigned Amt) override {
    bool Left = Opcode == Instruction::Shl;
    unsigned Shr = Opcode == Instruction::AShr ? X86::SAR64ri : X86::SHR64ri;
    if (Amt >= 64) {
      // One half moves into the other; the vacated half is zero or the sign.
      uint8_t To = Left ? Hi : Lo, From = Left ? Lo : Hi;
      regMove(To, From);
      if (Amt != 64)
        opRRI(Left ? X86::SHL64ri : Shr, GR64[To], GR64[To], Amt - 64);
      if (Opcode == Instruction::AShr)
        opRRI(X86::SAR64ri, GR64[Hi], GR64[Hi], 63);
      else
        zeroGP(From);
      return;
    }
    if (!Amt)
      return;
    MCInst Double;
    Double.setOpcode(Left ? X86::SHLD64rri8 : X86::SHRD64rri8);
    for (uint8_t R : {Left ? Hi : Lo, Left ? Hi : Lo, Left ? Lo : Hi})
      Double.addOperand(MCOperand::createReg(GR64[R]));
    Double.addOperand(MCOperand::createImm(Amt));
    emit(Double);
    if (Left)
      opRRI(X86::SHL64ri, GR64[Lo], GR64[Lo], Amt);
    else
      opRRI(Shr, GR64[Hi], GR64[Hi], Amt);
  }
  unsigned emitI128Compare(CmpInst::Predicate Pred, uint8_t ALo, uint8_t AHi,
                           uint8_t BLo, uint8_t BHi) override {
    if (ICmpInst::isEquality(Pred)) {
      opRRR(X86::XOR64rr, GR64[ALo], GR64[ALo], GR64[BLo]);
      opRRR(X86::XOR64rr, GR64[AHi], GR64[AHi], GR64[BHi]);
      opRRR(X86::OR64rr, GR64[ALo], GR64[ALo], GR64[AHi]);
      return Pred == ICmpInst::ICMP_EQ ? X86::COND_E : X86::COND_NE;
    }
    // The borrow of A - B gives A < B; A > B is B < A.
    if (Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_ULE ||
        Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SLE) {
      std::swap(ALo, BLo);
      std::swap(AHi, BHi);
      Pred = ICmpInst::getSwappedPredicate(Pred);
    }
    opRR(X86::CMP64rr, GR64[ALo], GR64[BLo]);
    opRRR(X86::SBB64rr, GR64[AHi], GR64[AHi], GR64[BHi]);
    return X86::getX86ConditionCode(Pred).first;
  }
  void emitSignWord(uint8_t Dst, uint8_t Src) override {
    regMove(Dst, Src);
    opRRI(X86::SAR64ri, GR64[Dst], GR64[Dst], 63);
  }
  void compileRet(const ReturnInst &I) override;
};
} // namespace

// The bytes branch() writes are what MCCodeEmitter produces, minus the fixup:
// the displacement is patched in the buffer.
void X86DirectCompiler::checkBranch(const MCInst &I, size_t Start) {
  SmallVector<char, 8> Ref;
  SmallVector<MCFixup, 1> RefFixups;
  CE.encodeInstruction(I, Ref, RefFixups, STI);
  if (ArrayRef(Ref) != ArrayRef(Code).drop_front(Start))
    reportFatalInternalError(
        "direct-codegen: branch encoding differs from MCCodeEmitter");
}

bool X86DirectCompiler::prologue() {
  const Triple &TT = ST.getTargetTriple();
  if (StackGuardSlot && !TT.isOSGlibc() && !TT.isMusl()) {
    fail("stack protector guard");
    return false;
  }
  // As X86IndirectBranchTracking: the function may be called indirectly.
  if (IBT && (F.hasAddressTaken() || !F.hasLocalLinkage()))
    op0(X86::ENDBR64);
  if (Frameless) {
    FrameReg = X86::RSP;
    FrameRegBias = -SPBias;
    // A fixed object at offset X is at rsp + X + 8 while the skeleton's stack
    // size is 0.
    FixedObjectBias = -SPBias - 8;
    Debug.SetupFrame = [](MachineFunction &MF) {
      MF.getFrameInfo().setFrameAddressIsTaken(false);
    };
  } else {
    opR(X86::PUSH64r, X86::RBP);
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::cfiDefCfaOffset(nullptr, 16));
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::createOffset(nullptr, DwarfRBP, -16));
    opRR(X86::MOV64rr, X86::RBP, X86::RSP);
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::createDefCfaRegister(nullptr, DwarfRBP));
  }
  // The frame size is patched in later, so keep the 32-bit immediate form.
  MCInst Sub;
  Sub.setOpcode(X86::SUB64ri32);
  Sub.addOperand(MCOperand::createReg(X86::RSP));
  Sub.addOperand(MCOperand::createReg(X86::RSP));
  Sub.addOperand(MCOperand::createImm(0));
  emit(Sub);
  FramePatch = Code.size() - 4;
  // The CFA offset 0 stands for the frame size plus 8, patched in finish().
  if (Frameless)
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::cfiDefCfaOffset(nullptr, 0));
  if (StackGuardSlot) {
    opRM(X86::MOV64rm, X86::R11, stackGuard());
    opMR(X86::MOV64mr, frame(StackGuardSlot), X86::R11);
  }

  if (F.isVarArg()) {
    FrameSize = alignTo(FrameSize + 176, 16);
    RegSaveArea = -int32_t(FrameSize);
    for (unsigned I = 0; I != 6; ++I)
      opMR(X86::MOV64mr, frame(RegSaveArea + 8 * I), GR64[ArgGP[I]]);
    opRR(X86::TEST8rr, X86::AL, X86::AL);
    size_t Skip = jccFwd(X86::COND_E);
    for (unsigned I = 0; I != 8; ++I)
      opMR(X86::MOVAPSmr, frame(RegSaveArea + 48 + 16 * I), XMM[I]);
    bindFwd(Skip);
  }

  unsigned NumGP = 0, NumFP = 0;
  int32_t StackOff = 16;
  for (const Argument &A : F.args()) {
    if (A.hasByValAttr()) {
      Type *Ty = A.getParamByValType();
      uint64_t Size = DL.getTypeAllocSize(Ty);
      Align BA = byValAlign(A.getParamStackAlign(), A.getParamAlign(), Ty);
      if (BA > Align(16) || Size > (1u << 20)) {
        fail("byval argument");
        return false;
      }
      if (Frameless) {
        fail("stack argument");
        return false;
      }
      ValInfo &VI = info(&A);
      VI.Kind = ValInfo::Alloca;
      VI.Slot = alignTo(StackOff, BA);
      StackOff = VI.Slot + alignTo(std::max<uint64_t>(Size, 1), 8);
      continue;
    }
    // An i128 takes two registers, or 16-byte aligned stack space.
    if (A.getType()->isIntegerTy(128)) {
      if (NumGP + 2 <= 6) {
        storeI128Half(&A, 0, ArgGP[NumGP++]);
        storeI128Half(&A, 1, ArgGP[NumGP++]);
      } else {
        if (Frameless) {
          fail("stack argument");
          return false;
        }
        StackOff = 16 + alignTo(StackOff - 16, 16);
        info(&A).Slot = StackOff;
        StackOff += 16;
      }
      continue;
    }
    ValTy VT;
    if (!classify(A.getType(), VT)) {
      fail("argument type", *A.getType());
      return false;
    }
    if (A.hasStructRetAttr())
      SRetArg = &A;
    if (VT.FP ? NumFP == 8 : NumGP == 6) {
      if (Frameless) {
        fail("stack argument");
        return false;
      }
      info(&A).Slot = StackOff;
      StackOff += 8;
      continue;
    }
    uint8_t R = VT.FP ? XMM0 + NumFP++ : ArgGP[NumGP++];
    assignArgReg(A, VT, R, /*NeedSlot=*/&A == SRetArg);
  }
  VAGPOffset = NumGP * 8;
  VAFPOffset = 48 + NumFP * 16;
  VAStackOff = StackOff;
  return true;
}

unsigned X86DirectCompiler::emitICmp(const ICmpInst &I) {
  const Value *L = I.getOperand(0), *Rhs = I.getOperand(1);
  if (L->getType()->isIntegerTy(128))
    return emitI128ICmp(I);
  ValTy VT = typeOf(L);
  if (VT.FP || FailReason) {
    fail("icmp type");
    return X86::COND_E;
  }
  bool Signed = I.isSigned(), W = VT.Size == 8;
  X86::CondCode CC = X86::getX86ConditionCode(I.getPredicate()).first;
  static const unsigned CmpMI[] = {
      0, X86::CMP8mi, X86::CMP16mi, 0, X86::CMP32mi, 0, 0, 0, X86::CMP64mi32};
  auto *CI = dyn_cast<ConstantInt>(Rhs);
  bool IsImm = (CI && (!W || isInt<32>(CI->getSExtValue()))) ||
               isa<ConstantPointerNull>(Rhs);
  // A folded load, or an operand that is only in its slot (whose low bytes
  // hold it), compares in memory. The upper bits of an i1 are undefined.
  auto Sized = [&](uint8_t R) -> MCRegister {
    return VT.Size == 1   ? GR8[R]
           : VT.Size == 2 ? GR16[R]
           : W            ? GR64[R]
                          : GR32[R];
  };
  auto *VI = lookup(L);
  if (int32_t S = VT.I1 ? 0 : slotOnly(L);
      S || (IsImm && VI && VI->Kind == ValInfo::DeferredLoad)) {
    if (IsImm) {
      uint8_t Tmp = NoReg;
      Mem M = S ? frame(S) : addr(cast<LoadInst>(L)->getPointerOperand(), Tmp);
      opMI(CmpMI[VT.Size], M,
           CI ? SignExtend64(CI->getSExtValue(), 8 * VT.Size) : 0);
      keep(Tmp);
    } else {
      static const unsigned CmpMR[] = {
          0, X86::CMP8mr, X86::CMP16mr, 0, X86::CMP32mr, 0, 0, 0, X86::CMP64mr};
      uint8_t B = useRO(Rhs);
      opMR(CmpMR[VT.Size], frame(S), Sized(B));
      keep(B);
    }
    return CC;
  }
  if (int32_t S = VT.I1 || IsImm ? 0 : slotOnly(Rhs)) {
    static const unsigned CmpRM[] = {
        0, X86::CMP8rm, X86::CMP16rm, 0, X86::CMP32rm, 0, 0, 0, X86::CMP64rm};
    uint8_t A = useRO(L);
    opRM(CmpRM[VT.Size], Sized(A), frame(S));
    keep(A);
    return CC;
  }
  // A narrow operand is extended in place.
  bool Narrow = VT.Size < 4;
  uint8_t A = Narrow ? use(L) : useRO(L);
  if (Narrow)
    Signed ? sext32(A, VT) : zext32Use(A, VT);
  if (IsImm) {
    int64_t Imm = !CI                      ? 0
                  : Signed || VT.Size >= 4 ? CI->getSExtValue()
                                           : CI->getZExtValue();
    opRI(W ? X86::CMP64ri32 : X86::CMP32ri, W ? GR64[A] : GR32[A],
         W ? Imm : int32_t(Imm));
  } else {
    uint8_t B = Narrow ? use(Rhs) : useRO(Rhs);
    if (Narrow)
      Signed ? sext32(B, VT) : zext32Use(B, VT);
    opRR(W ? X86::CMP64rr : X86::CMP32rr, W ? GR64[A] : GR32[A],
         W ? GR64[B] : GR32[B]);
    keep(B);
  }
  keep(A);
  return CC;
}

void X86DirectCompiler::compileFCmp(const FCmpInst &I) {
  ValTy VT = typeOf(I.getOperand(0));
  if (!VT.FP || I.getType()->isVectorTy())
    return fail("fcmp type");
  auto [CC, Swap] = X86::getX86ConditionCode(I.getPredicate());
  X86::CondCode CC2 = X86::COND_INVALID;
  if (I.getPredicate() == CmpInst::FCMP_OEQ) {
    CC = X86::COND_E;
    CC2 = X86::COND_NP;
  } else if (I.getPredicate() == CmpInst::FCMP_UNE) {
    CC = X86::COND_NE;
    CC2 = X86::COND_P;
  } else if (CC == X86::COND_INVALID) {
    return fail("fcmp predicate");
  }
  const Value *X = I.getOperand(0), *Y = I.getOperand(1);
  if (Swap)
    std::swap(X, Y);
  uint8_t A = use(X);
  if (int32_t S = slotOnly(Y)) {
    opRM(VT.Size == 4 ? X86::UCOMISSrm : X86::UCOMISDrm, XMM[A - XMM0],
         frame(S));
  } else {
    uint8_t B = use(Y);
    opRR(VT.Size == 4 ? X86::UCOMISSrr : X86::UCOMISDrr, XMM[A - XMM0],
         XMM[B - XMM0]);
    release(B);
  }
  release(A);
  uint8_t R = allocGP();
  setCC(R, CC);
  if (CC2 != X86::COND_INVALID) {
    uint8_t T = allocGP();
    opRI(X86::SETCCr, GR8[T], CC2);
    opRRR(CC == X86::COND_E ? X86::AND32rr : X86::OR32rr, GR32[R], GR32[R],
          GR32[T]);
    release(T);
  }
  def(I, R);
}

// A compare with a constant compares in memory.
bool X86DirectCompiler::canFoldLoadInto(const ICmpInst &Cmp,
                                        const LoadInst &L) {
  if (Cmp.getOperand(0) != &L ||
      !isa<ConstantInt, ConstantPointerNull>(Cmp.getOperand(1)))
    return false;
  // A compare deferred into its branch must still be emitted next.
  auto *Br = Cmp.hasOneUse() ? dyn_cast<CondBrInst>(Cmp.user_back()) : nullptr;
  return !Br || Br->getParent() != Cmp.getParent() || Br == Cmp.getNextNode();
}

// One variable index, for a scalar load or store in the same block, possibly
// through GEPs with constant indices.
bool X86DirectCompiler::canFoldIndex(const GetElementPtrInst &GEP) {
  const Instruction *P = &GEP, *U;
  for (;; P = U) {
    if (!P->hasOneUse())
      return false;
    U = cast<Instruction>(P->user_back());
    if (U->getParent() != GEP.getParent())
      return false;
    auto *Next = dyn_cast<GetElementPtrInst>(U);
    if (!Next || !Next->hasAllConstantIndices())
      break;
  }
  const Value *Acc = U;
  if (auto *SI = dyn_cast<StoreInst>(U))
    Acc = SI->getValueOperand();
  else if (!isa<LoadInst>(U))
    return false;
  ValTy VT;
  if (Acc == P || !classify(Acc->getType(), VT))
    return false;
  unsigned NumVar = 0;
  for (gep_type_iterator GTI = gep_type_begin(GEP), E = gep_type_end(GEP);
       GTI != E; ++GTI) {
    if (isa<ConstantInt>(GTI.getOperand()))
      continue;
    TypeSize TS = GTI.getSequentialElementStride(DL);
    if (++NumVar > 1 || TS.isScalable() || !isInt<32>(TS.getFixedValue()))
      return false;
  }
  return true;
}

void X86DirectCompiler::compileLoad(const LoadInst &I) {
  ValTy VT;
  SmallVector<AggPart, 2> Parts;
  if (!I.isAtomic() && aggParts(I.getType(), Parts)) {
    uint8_t Tmp;
    Mem M = addr(I.getPointerOperand(), Tmp);
    int32_t Slot = aggSlotFor(&I);
    for (unsigned P = 0; P != Parts.size(); ++P) {
      uint8_t R = Parts[P].VT.FP ? allocFP() : allocGP();
      Mem Elt = M;
      Elt.Disp += Parts[P].MemOff;
      loadMem(R, Parts[P].VT, Elt);
      storeSlot(aggPartSlot(Slot, P), Parts[P].VT, R);
      cachePart(&I, P, R);
    }
    return keep(Tmp);
  }
  if (I.isAtomic() || !classify(I.getType(), VT))
    return I.isAtomic() ? fail("load") : fail("load", *I.getType());
  if (canFoldLoad(I, VT)) {
    info(&I).Kind = ValInfo::DeferredLoad;
    return;
  }
  uint8_t Tmp;
  Mem M = addr(I.getPointerOperand(), Tmp);
  uint8_t R = loadDest(I, VT, Tmp);
  loadMem(R, VT, M);
  keep(Tmp);
  def(I, R);
}

void X86DirectCompiler::compileStore(const StoreInst &I) {
  const Value *V = I.getValueOperand();
  ValTy VT;
  SmallVector<AggPart, 2> Parts;
  if (!I.isAtomic() && aggParts(V->getType(), Parts)) {
    bool Wide = V->getType()->isIntegerTy(128);
    auto *VI = lookup(V);
    if (!Wide && (!VI || !VI->Slot))
      return fail("aggregate store value");
    uint8_t Tmp;
    Mem M = addr(I.getPointerOperand(), Tmp);
    for (unsigned P = 0; P != Parts.size(); ++P) {
      uint8_t R = Parts[P].VT.FP ? allocFP() : allocGP();
      Mem Elt = M;
      Elt.Disp += Parts[P].MemOff;
      loadAggPart(V, P, Parts[P].VT, R);
      if (Parts[P].VT.I1)
        opRRI(X86::AND32ri, GR32[R], GR32[R], 1);
      storeMem(Elt, Parts[P].VT, R);
      release(R);
    }
    return keep(Tmp);
  }
  if (I.isAtomic() || !classify(V->getType(), VT))
    return I.isAtomic() ? fail("store") : fail("store", *V->getType());
  uint8_t Tmp;
  auto *CI = dyn_cast<ConstantInt>(V);
  if ((CI && (VT.Size < 8 || isInt<32>(CI->getSExtValue()))) ||
      isa<ConstantPointerNull>(V)) {
    int64_t Imm = !CI ? 0 : VT.I1 ? CI->getZExtValue() : CI->getSExtValue();
    Mem M = addr(I.getPointerOperand(), Tmp);
    static const unsigned Opc[] = {
        0, X86::MOV8mi, X86::MOV16mi, 0, X86::MOV32mi, 0, 0, 0, X86::MOV64mi32};
    opMI(Opc[VT.Size], M, SignExtend64(Imm, 8 * VT.Size));
    keep(Tmp);
    return;
  }
  // Masking an i1 leaves its value unchanged.
  uint8_t R = useRO(V);
  if (VT.I1)
    opRRI(X86::AND32ri, GR32[R], GR32[R], 1);
  Mem M = addr(I.getPointerOperand(), Tmp);
  storeMem(M, VT, R);
  keep(R);
  keep(Tmp);
}

void X86DirectCompiler::compileBinary(const BinaryOperator &I) {
  ValTy VT;
  if (!classify(I.getType(), VT))
    return fail("binary operator type");
  const Value *L = I.getOperand(0), *Rhs = I.getOperand(1);
  if (VT.FP) {
    bool S = VT.Size == 4;
    unsigned Opc, OpcM;
    switch (I.getOpcode()) {
    case Instruction::FAdd:
      Opc = S ? X86::ADDSSrr : X86::ADDSDrr;
      OpcM = S ? X86::ADDSSrm : X86::ADDSDrm;
      break;
    case Instruction::FSub:
      Opc = S ? X86::SUBSSrr : X86::SUBSDrr;
      OpcM = S ? X86::SUBSSrm : X86::SUBSDrm;
      break;
    case Instruction::FMul:
      Opc = S ? X86::MULSSrr : X86::MULSDrr;
      OpcM = S ? X86::MULSSrm : X86::MULSDrm;
      break;
    case Instruction::FDiv:
      Opc = S ? X86::DIVSSrr : X86::DIVSDrr;
      OpcM = S ? X86::DIVSSrm : X86::DIVSDrm;
      break;
    default:
      return fail("fp operator");
    }
    uint8_t A = use(L);
    opRV(Opc, OpcM, A, Rhs, XMM, XMM0);
    return def(I, A);
  }

  bool W = VT.Size == 8;
  auto Reg = [&](uint8_t R) { return MCRegister(W ? GR64[R] : GR32[R]); };
  auto *CI = dyn_cast<ConstantInt>(Rhs);
  switch (I.getOpcode()) {
  case Instruction::Add:
  case Instruction::Sub:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Mul: {
    unsigned RR, RI, RM;
    switch (I.getOpcode()) {
    case Instruction::Add:
      RR = W ? X86::ADD64rr : X86::ADD32rr;
      RI = W ? X86::ADD64ri32 : X86::ADD32ri;
      RM = W ? X86::ADD64rm : X86::ADD32rm;
      break;
    case Instruction::Sub:
      RR = W ? X86::SUB64rr : X86::SUB32rr;
      RI = W ? X86::SUB64ri32 : X86::SUB32ri;
      RM = W ? X86::SUB64rm : X86::SUB32rm;
      break;
    case Instruction::And:
      RR = W ? X86::AND64rr : X86::AND32rr;
      RI = W ? X86::AND64ri32 : X86::AND32ri;
      RM = W ? X86::AND64rm : X86::AND32rm;
      break;
    case Instruction::Or:
      RR = W ? X86::OR64rr : X86::OR32rr;
      RI = W ? X86::OR64ri32 : X86::OR32ri;
      RM = W ? X86::OR64rm : X86::OR32rm;
      break;
    case Instruction::Xor:
      RR = W ? X86::XOR64rr : X86::XOR32rr;
      RI = W ? X86::XOR64ri32 : X86::XOR32ri;
      RM = W ? X86::XOR64rm : X86::XOR32rm;
      break;
    default:
      RR = W ? X86::IMUL64rr : X86::IMUL32rr;
      RI = W ? X86::IMUL64rri32 : X86::IMUL32rri;
      RM = W ? X86::IMUL64rm : X86::IMUL32rm;
      break;
    }
    // A commutative operation reads an operand that is only in its slot in
    // place.
    if (I.isCommutative() && !CI && slotOnly(L) && !slotOnly(Rhs))
      std::swap(L, Rhs);
    uint8_t A = use(L);
    if (CI && (!W || isInt<32>(CI->getSExtValue()))) {
      opRRI(RI, Reg(A), Reg(A),
            W ? CI->getSExtValue() : int32_t(CI->getZExtValue()));
    } else {
      opRV(RR, RM, A, Rhs, W ? GR64 : GR32);
    }
    return def(I, A);
  }
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr: {
    bool IsShl = I.getOpcode() == Instruction::Shl;
    bool IsAShr = I.getOpcode() == Instruction::AShr;
    unsigned CL, RI;
    if (IsShl) {
      CL = W ? X86::SHL64rCL : X86::SHL32rCL;
      RI = W ? X86::SHL64ri : X86::SHL32ri;
    } else if (IsAShr) {
      CL = W ? X86::SAR64rCL : X86::SAR32rCL;
      RI = W ? X86::SAR64ri : X86::SAR32ri;
    } else {
      CL = W ? X86::SHR64rCL : X86::SHR32rCL;
      RI = W ? X86::SHR64ri : X86::SHR32ri;
    }
    if (!CI)
      claim(RCX);
    uint8_t A = use(L);
    if (!IsShl && VT.Size < 4)
      IsAShr ? sext32(A, VT) : zext32(A, VT);
    if (CI) {
      opRRI(RI, Reg(A), Reg(A), CI->getZExtValue() & (W ? 63 : 31));
    } else {
      useInto(Rhs, RCX);
      opRR(CL, Reg(A), Reg(A));
      release(RCX);
    }
    return def(I, A);
  }
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem: {
    bool Signed = I.getOpcode() == Instruction::SDiv ||
                  I.getOpcode() == Instruction::SRem;
    bool IsRem = I.getOpcode() == Instruction::URem ||
                 I.getOpcode() == Instruction::SRem;
    claim(RAX);
    claim(RDX);
    int32_t S = VT.Size < 4 ? 0 : slotOnly(Rhs);
    uint8_t B = S ? NoReg : use(Rhs);
    useInto(L, RAX);
    if (VT.Size < 4) {
      Signed ? sext32(B, VT) : zext32(B, VT);
      Signed ? sext32(RAX, VT) : zext32(RAX, VT);
    }
    if (Signed)
      op0(W ? X86::CQO : X86::CDQ);
    else
      zeroGP(RDX);
    if (S)
      opM(Signed ? (W ? X86::IDIV64m : X86::IDIV32m)
                 : (W ? X86::DIV64m : X86::DIV32m),
          frame(S));
    else
      opR(Signed ? (W ? X86::IDIV64r : X86::IDIV32r)
                 : (W ? X86::DIV64r : X86::DIV32r),
          Reg(B));
    release(B);
    release(IsRem ? RAX : RDX);
    return def(I, IsRem ? RDX : RAX);
  }
  default:
    return fail("binary operator");
  }
}

void X86DirectCompiler::compileSelect(const SelectInst &I) {
  ValTy VT, CT;
  if (!classify(I.getType(), VT) ||
      !classify(I.getCondition()->getType(), CT) || !CT.I1)
    return fail("select");
  // A compare deferred into the select is emitted last, as materializing the
  // operands may clobber the flags.
  const Value *Cond = I.getCondition();
  auto *CVI = lookup(Cond);
  uint8_t C = (CVI && CVI->Kind == ValInfo::DeferredCmp) || slotOnly(Cond)
                  ? NoReg
                  : use(Cond);
  uint8_t T = use(I.getTrueValue());
  int32_t S = slotOnly(I.getFalseValue());
  uint8_t E = S ? NoReg : use(I.getFalseValue());
  X86::CondCode CC = X86::COND_NE;
  if (C != NoReg)
    opRI(X86::TEST8ri, GR8[C], 1);
  else
    CC = X86::CondCode(emitCondition(Cond));
  if (VT.FP) {
    size_t Pos = jccFwd(CC);
    if (S)
      loadSlot(T, VT, S);
    else
      regMove(T, E);
    bindFwd(Pos);
  } else {
    bool W = VT.Size == 8;
    MCInst MI;
    MI.setOpcode(S ? (W ? X86::CMOV64rm : X86::CMOV32rm)
                   : (W ? X86::CMOV64rr : X86::CMOV32rr));
    MI.addOperand(MCOperand::createReg(W ? GR64[T] : GR32[T]));
    MI.addOperand(MCOperand::createReg(W ? GR64[T] : GR32[T]));
    if (S)
      addMem(MI, frame(S));
    else
      MI.addOperand(MCOperand::createReg(W ? GR64[E] : GR32[E]));
    MI.addOperand(MCOperand::createImm(X86::GetOppositeBranchCondition(CC)));
    emit(MI);
  }
  release(C);
  release(E);
  def(I, T);
}

void X86DirectCompiler::compileCast(const CastInst &I) {
  ValTy S, D;
  const Value *Op = I.getOperand(0);
  if (!classify(Op->getType(), S) || !classify(I.getType(), D))
    return fail("cast type");
  switch (I.getOpcode()) {
  case Instruction::Trunc:
  case Instruction::PtrToInt:
  case Instruction::PtrToAddr:
  case Instruction::IntToPtr:
  case Instruction::BitCast: {
    uint8_t R = use(Op);
    if (S.FP != D.FP) {
      uint8_t N = D.FP ? allocFP() : allocGP();
      if (D.FP)
        opRR(D.Size == 8 ? X86::MOV64toPQIrr : X86::MOVDI2PDIrr, XMM[N - XMM0],
             D.Size == 8 ? GR64[R] : GR32[R]);
      else
        opRR(D.Size == 8 ? X86::MOVPQIto64rr : X86::MOVPDI2DIrr,
             D.Size == 8 ? GR64[N] : GR32[N], XMM[R - XMM0]);
      release(R);
      R = N;
    } else if (!D.FP && D.Size > S.Size) {
      zext64(R, S);
    }
    return def(I, R);
  }
  case Instruction::ZExt: {
    uint8_t R = use(Op);
    zext64Use(R, S);
    return def(I, R);
  }
  case Instruction::SExt: {
    auto *VI = lookup(Op);
    int32_t Slot = S.I1 ? 0 : slotOnly(Op);
    if (Slot || (VI && VI->Kind == ValInfo::DeferredLoad)) {
      uint8_t Tmp = NoReg;
      Mem M = Slot ? frame(Slot)
                   : addr(cast<LoadInst>(Op)->getPointerOperand(), Tmp);
      uint8_t R = resultReg(NoReg, Tmp);
      static const unsigned Opc32[] = {0, X86::MOVSX32rm8, X86::MOVSX32rm16};
      static const unsigned Opc64[] = {0, X86::MOVSX64rm8, X86::MOVSX64rm16, 0,
                                       X86::MOVSX64rm32};
      if (D.Size == 8)
        opRM(Opc64[S.Size], GR64[R], M);
      else
        opRM(Opc32[S.Size], GR32[R], M);
      return def(I, R);
    }
    uint8_t R = use(Op);
    D.Size == 8 ? sext64(R, S) : sext32(R, S);
    return def(I, R);
  }
  case Instruction::SIToFP:
  case Instruction::UIToFP: {
    bool Unsigned = I.getOpcode() == Instruction::UIToFP;
    if (Unsigned && S.Size == 8)
      return fail("uitofp i64");
    bool W = S.Size == 8 || Unsigned;
    if (int32_t Slot = Unsigned || S.Size < 4 ? 0 : slotOnly(Op)) {
      uint8_t X = allocFP();
      unsigned Opc = D.Size == 8 ? (W ? X86::CVTSI642SDrm : X86::CVTSI2SDrm)
                                 : (W ? X86::CVTSI642SSrm : X86::CVTSI2SSrm);
      opRM(Opc, XMM[X - XMM0], frame(Slot));
      return def(I, X);
    }
    uint8_t R = use(Op);
    if (Unsigned)
      zext64(R, S);
    else if (S.Size < 4)
      sext32(R, S);
    uint8_t X = allocFP();
    unsigned Opc = D.Size == 8 ? (W ? X86::CVTSI642SDrr : X86::CVTSI2SDrr)
                               : (W ? X86::CVTSI642SSrr : X86::CVTSI2SSrr);
    opRR(Opc, XMM[X - XMM0], W ? GR64[R] : GR32[R]);
    release(R);
    return def(I, X);
  }
  case Instruction::FPToSI:
  case Instruction::FPToUI: {
    bool Unsigned = I.getOpcode() == Instruction::FPToUI;
    if (Unsigned && D.Size == 8)
      return fail("fptoui i64");
    bool W = D.Size == 8 || Unsigned;
    if (int32_t Slot = slotOnly(Op)) {
      uint8_t R = allocGP();
      unsigned Opc = S.Size == 8 ? (W ? X86::CVTTSD2SI64rm : X86::CVTTSD2SIrm)
                                 : (W ? X86::CVTTSS2SI64rm : X86::CVTTSS2SIrm);
      opRM(Opc, W ? GR64[R] : GR32[R], frame(Slot));
      return def(I, R);
    }
    uint8_t X = use(Op);
    uint8_t R = allocGP();
    unsigned Opc = S.Size == 8 ? (W ? X86::CVTTSD2SI64rr : X86::CVTTSD2SIrr)
                               : (W ? X86::CVTTSS2SI64rr : X86::CVTTSS2SIrr);
    opRR(Opc, W ? GR64[R] : GR32[R], XMM[X - XMM0]);
    release(X);
    return def(I, R);
  }
  case Instruction::FPExt:
  case Instruction::FPTrunc: {
    bool Ext = I.getOpcode() == Instruction::FPExt;
    if (int32_t Slot = slotOnly(Op)) {
      uint8_t X = allocFP();
      opRM(Ext ? X86::CVTSS2SDrm : X86::CVTSD2SSrm, XMM[X - XMM0], frame(Slot));
      return def(I, X);
    }
    uint8_t X = use(Op);
    opRR(Ext ? X86::CVTSS2SDrr : X86::CVTSD2SSrr, XMM[X - XMM0], XMM[X - XMM0]);
    return def(I, X);
  }
  default:
    return fail("cast");
  }
}

void X86DirectCompiler::compileFNeg(const UnaryOperator &I) {
  ValTy VT;
  if (!classify(I.getType(), VT) || !VT.FP)
    return fail("fneg");
  uint8_t X = use(I.getOperand(0)), T = allocGP();
  MCRegister XR = XMM[X - XMM0];
  if (VT.Size == 8) {
    opRR(X86::MOVPQIto64rr, GR64[T], XR);
    opRRI(X86::BTC64ri8, GR64[T], GR64[T], 63);
    opRR(X86::MOV64toPQIrr, XR, GR64[T]);
  } else {
    opRR(X86::MOVPDI2DIrr, GR32[T], XR);
    opRRI(X86::XOR32ri, GR32[T], GR32[T], int32_t(0x80000000));
    opRR(X86::MOVDI2PDIrr, XR, GR32[T]);
  }
  release(T);
  def(I, X);
}

void X86DirectCompiler::emitCallTo(const Function *Direct, const char *LibName,
                                   bool MayThrow) {
  if (Direct &&
      (Direct->isAbsoluteSymbolRef() || AP.TM.isLargeGlobalValue(Direct)))
    return fail("global reference");
  const MCSymbol *Sym;
  if (LibName) {
    Sym = libSym(LibName);
  } else {
    Sym = sym(*Direct, true);
  }
  unsigned char Flag =
      ST.classifyGlobalFunctionReference(Direct, *F.getParent());
  MCInst MI;
  if (Flag == X86II::MO_NO_FLAG || Flag == X86II::MO_PLT) {
    // The call relocates with R_X86_64_PLT32 without @PLT.
    MI.setOpcode(X86::CALL64pcrel32);
    MI.addOperand(MCOperand::createExpr(symExpr(Sym)));
  } else if (Flag == X86II::MO_GOTPCREL || Flag == X86II::MO_GOTPCREL_NORELAX) {
    MI.setOpcode(X86::CALL64m);
    addMem(MI, {X86::RIP, 0, MCRegister(), 1,
                symExpr(LibName ? Sym : sym(*Direct, false),
                        Flag == X86II::MO_GOTPCREL ? X86::S_GOTPCREL
                                                   : X86::S_GOTPCREL_NORELAX)});
  } else {
    return fail("call reference kind");
  }
  size_t Start = Code.size();
  emit(MI);
  recordCall(Start, MayThrow);
  // setjmp returns a second time through an indirect jump.
  if (IBT && Direct && Direct->hasFnAttribute(Attribute::ReturnsTwice))
    op0(X86::ENDBR64);
}

void X86DirectCompiler::emitCall(const Instruction &I, const Value *Callee,
                                 const char *LibName,
                                 ArrayRef<const Value *> Args,
                                 const CallBase *Attrs, bool IsVarArg,
                                 bool MayThrow) {
  SmallVector<ArgLoc, 8> Locs;
  unsigned NumGP = 0, NumFP = 0, Stack = 0;
  for (unsigned Idx = 0; Idx != Args.size(); ++Idx) {
    ArgLoc L{Args[Idx]};
    if (L.V->getType()->isIntegerTy(128) && !IsVarArg) {
      L.VT = GP64;
      bool InRegs = NumGP + 2 <= 6;
      if (!InRegs)
        Stack = alignTo(Stack, 16);
      for (int8_t Half = 0; Half != 2; ++Half) {
        L.Half = Half;
        if (InRegs)
          L.Reg = ArgGP[NumGP++];
        else
          L.StackOff = Stack + 8 * Half;
        Locs.push_back(L);
      }
      if (!InRegs)
        Stack += 16;
      continue;
    }
    if (!classify(L.V->getType(), L.VT))
      return fail("call argument type", *L.V->getType());
    if (Attrs && Attrs->isByValArgument(Idx)) {
      Type *Ty = Attrs->getParamByValType(Idx);
      uint64_t Size = DL.getTypeAllocSize(Ty);
      Align BA = byValAlign(Attrs->getParamStackAlign(Idx),
                            Attrs->getParamAlign(Idx), Ty);
      if (BA > Align(16) || Size > 512)
        return fail("byval call argument");
      Stack = alignTo(Stack, BA);
      // An empty byval argument takes 8 bytes and copies nothing.
      if (!Size) {
        dropOperand(L.V);
        Stack += 8;
        continue;
      }
      L.ByValSize = Size;
      L.StackOff = Stack;
      Stack += alignTo(Size, 8);
      Locs.push_back(L);
      continue;
    }
    L.Ext = argExt(Attrs, Idx, L.VT);
    if (L.VT.FP ? NumFP < 8 : NumGP < 6) {
      L.Reg = L.VT.FP ? XMM0 + NumFP++ : ArgGP[NumGP++];
    } else {
      L.StackOff = Stack;
      Stack += 8;
    }
    Locs.push_back(L);
  }
  // needsStackArguments() keeps the frame pointer for these.
  if (Stack && Frameless)
    return fail("stack argument");
  const Function *Direct = Callee ? dyn_cast<Function>(Callee) : nullptr;
  bool Indirect = !LibName && !Direct;
  // The variadic register count goes in AL, so the callee cannot stay in RAX.
  if (Indirect && Owner[RAX] == Callee)
    spillReg(RAX);
  spillForCall(Indirect ? Callee : nullptr, Args, Locs);

  uint8_t CalleeReg = NoReg;
  if (Indirect) {
    auto *VI = lookup(Callee);
    if (VI && VI->Reg != NoReg) {
      CalleeReg = useRO(Callee);
    } else {
      CalleeReg = !Owner[R11] ? R11 : R10;
      claim(CalleeReg);
      useInto(Callee, CalleeReg);
    }
  }

  auto Extend = [&](const ArgLoc &L, uint8_t R) {
    if (L.VT.FP || L.VT.Size >= 4)
      return;
    if (L.Ext == ArgExt::Sign)
      sext32(R, L.VT);
    else if (L.Ext == ArgExt::Zero)
      zext32(R, L.VT);
  };
  for (const ArgLoc &L : Locs) {
    if (L.Reg != NoReg)
      continue;
    Mem M{X86::RSP, L.StackOff};
    if (L.ByValSize) {
      uint8_t Tmp;
      copyMem(M, addr(L.V, Tmp), L.ByValSize);
      keep(Tmp);
      continue;
    }
    if (L.Half >= 0) {
      uint8_t R = allocGP();
      loadI128Half(L.V, L.Half, R);
      storeMem(M, GP64, R);
      release(R);
      continue;
    }
    auto *CI = dyn_cast<ConstantInt>(L.V);
    int64_t Imm = 0;
    if (CI)
      Imm = L.VT.I1 || L.Ext == ArgExt::Zero ? int64_t(CI->getZExtValue())
                                             : CI->getSExtValue();
    if (CI && isInt<32>(Imm)) {
      opMI(X86::MOV64mi32, M, Imm);
      continue;
    }
    uint8_t R = use(L.V);
    Extend(L, R);
    ValTy SlotTy = L.VT;
    if (!SlotTy.FP)
      SlotTy.Size = 8;
    storeMem(M, SlotTy, R);
    release(R);
  }
  for (const ArgLoc &L : Locs) {
    if (L.Reg == NoReg)
      continue;
    if (L.Half >= 0) {
      claim(L.Reg);
      loadI128Half(L.V, L.Half, L.Reg);
      continue;
    }
    useIn(L.V, L.Reg);
    Extend(L, L.Reg);
  }
  MaxOutgoing = std::max(MaxOutgoing, Stack);
  if (IsVarArg) {
    claim(RAX);
    if (NumFP)
      opRI(X86::MOV8ri, X86::AL, NumFP);
    else
      zeroGP(RAX);
  }
  if (FailReason)
    return;

  if (Indirect) {
    size_t Start = Code.size();
    opR(X86::CALL64r, GR64[CalleeReg]);
    recordCall(Start, MayThrow);
  } else {
    emitCallTo(Direct, LibName, MayThrow);
    if (FailReason)
      return;
  }
  finishCall(I);
}

// The sequences of X86AsmPrinter::LowerTlsAddr and X86 instruction selection,
// which the linker recognizes for TLS relaxation.
void X86DirectCompiler::compileThreadLocalAddress(const IntrinsicInst &I) {
  auto *GV = dyn_cast<GlobalValue>(I.getArgOperand(0));
  if (!GV || !GV->isThreadLocal() || AP.TM.useEmulatedTLS() ||
      AP.TM.useTLSDESC())
    return fail("thread-local address");
  const MCSymbol *Sym = sym(*GV, /*PreferLocal=*/false);
  TLSModel::Model Model = AP.TM.getTLSModel(GV);
  if (Model == TLSModel::LocalExec || Model == TLSModel::InitialExec) {
    uint8_t R = allocGP();
    execTLSAddr(*GV, R);
    return def(I, R);
  }
  // The dynamic models call __tls_get_addr, which returns the address in rax.
  // The local-dynamic model takes the general-dynamic sequence.
  spillForCall(nullptr, {}, {});
  claim(RDI);
  bool UseGot = F.getParent()->getRtLibUseGOT() &&
                Ctx.getTargetOptions().X86RelaxRelocations;
  size_t Start = Code.size();
  op0(X86::DATA16_PREFIX);
  opRM(X86::LEA64r, X86::RDI,
       {X86::RIP, 0, MCRegister(), 1, symExpr(Sym, X86::S_TLSGD)});
  if (!UseGot)
    op0(X86::DATA16_PREFIX);
  op0(X86::DATA16_PREFIX);
  op0(X86::REX64_PREFIX);
  const MCSymbol *GetAddr = libSym("__tls_get_addr");
  MCInst Call;
  if (UseGot) {
    Call.setOpcode(X86::CALL64m);
    addMem(Call,
           {X86::RIP, 0, MCRegister(), 1, symExpr(GetAddr, X86::S_GOTPCREL)});
  } else {
    Call.setOpcode(X86::CALL64pcrel32);
    Call.addOperand(MCOperand::createExpr(symExpr(GetAddr)));
  }
  emit(Call);
  recordCall(Start, /*MayThrow=*/false);
  finishCall(I);
}

uint8_t X86DirectCompiler::emitOverflowOp(const WithOverflowInst &I, bool Is64,
                                          unsigned &CC) {
  auto Reg = [&](uint8_t R) { return MCRegister(Is64 ? GR64[R] : GR32[R]); };
  Instruction::BinaryOps Op = I.getBinaryOp();
  if (Op == Instruction::Mul && !I.isSigned()) {
    // mul sets CF and OF if the high half of the product is not zero.
    claim(RAX);
    claim(RDX);
    uint8_t B = useRO(I.getRHS());
    useInto(I.getLHS(), RAX);
    opR(Is64 ? X86::MUL64r : X86::MUL32r, Reg(B));
    keep(B);
    release(RDX);
    CC = X86::COND_O;
    return RAX;
  }
  unsigned Opc = Is64 ? X86::IMUL64rr : X86::IMUL32rr;
  unsigned OpcM = Is64 ? X86::IMUL64rm : X86::IMUL32rm;
  if (Op == Instruction::Add) {
    Opc = Is64 ? X86::ADD64rr : X86::ADD32rr;
    OpcM = Is64 ? X86::ADD64rm : X86::ADD32rm;
  } else if (Op == Instruction::Sub) {
    Opc = Is64 ? X86::SUB64rr : X86::SUB32rr;
    OpcM = Is64 ? X86::SUB64rm : X86::SUB32rm;
  }
  uint8_t A = use(I.getLHS());
  opRV(Opc, OpcM, A, I.getRHS(), Is64 ? GR64 : GR32);
  CC = I.isSigned() ? X86::COND_O : X86::COND_B;
  return A;
}

void X86DirectCompiler::emitSmallMemcpy(const Value *Dst, const Value *Src,
                                        unsigned Len) {
  uint8_t TD, TS;
  Mem D = addr(Dst, TD), S = addr(Src, TS);
  copyMem(D, S, Len);
  keep(TS);
  keep(TD);
}

void X86DirectCompiler::compileDynamicAlloca(const AllocaInst &I) {
  std::optional<TypeSize> Size = I.getAllocationSize(DL);
  // The epilogue restores rsp from the frame pointer. A variable size and
  // stack probes are not implemented.
  if (Frameless || !Size || Size->isScalable() ||
      Size->getFixedValue() > (1u << 28) || I.getAlign() > Align(1u << 28) ||
      I.isUsedWithInAlloca() || F.hasFnAttribute("probe-stack"))
    return fail("dynamic or over-aligned alloca");
  DynamicStack = true;
  opRRI(X86::SUB64ri32, X86::RSP, X86::RSP, alignTo(Size->getFixedValue(), 16));
  if (I.getAlign() > Align(16))
    opRRI(X86::AND64ri32, X86::RSP, X86::RSP, -int64_t(I.getAlign().value()));
  uint8_t R = allocGP();
  opRR(X86::MOV64rr, GR64[R], X86::RSP);
  def(I, R);
}

void X86DirectCompiler::compileTargetIntrinsic(const IntrinsicInst &I) {
  switch (I.getIntrinsicID()) {
  case Intrinsic::threadlocal_address:
    return compileThreadLocalAddress(I);
  case Intrinsic::fmuladd: {
    ValTy VT;
    if (!classify(I.getType(), VT) || !VT.FP)
      return fail("fmuladd type");
    bool S = VT.Size == 4;
    uint8_t A = use(I.getArgOperand(0));
    MCRegister AR = XMM[A - XMM0];
    for (unsigned Idx : {1, 2}) {
      unsigned RR = Idx == 1 ? (S ? X86::MULSSrr : X86::MULSDrr)
                             : (S ? X86::ADDSSrr : X86::ADDSDrr);
      unsigned RM = Idx == 1 ? (S ? X86::MULSSrm : X86::MULSDrm)
                             : (S ? X86::ADDSSrm : X86::ADDSDrm);
      if (int32_t Slot = slotOnly(I.getArgOperand(Idx))) {
        opRRM(RM, AR, AR, frame(Slot));
      } else {
        uint8_t B = use(I.getArgOperand(Idx));
        opRRR(RR, AR, AR, XMM[B - XMM0]);
        release(B);
      }
    }
    return def(I, A);
  }
  case Intrinsic::vastart: {
    uint8_t Tmp;
    Mem M = addr(I.getArgOperand(0), Tmp);
    Mem Field = M;
    opMI(X86::MOV32mi, Field, VAGPOffset);
    Field.Disp = M.Disp + 4;
    opMI(X86::MOV32mi, Field, VAFPOffset);
    uint8_t T = allocGP();
    opRM(X86::LEA64r, GR64[T], frame(VAStackOff));
    Field.Disp = M.Disp + 8;
    opMR(X86::MOV64mr, Field, GR64[T]);
    opRM(X86::LEA64r, GR64[T], frame(RegSaveArea));
    Field.Disp = M.Disp + 16;
    opMR(X86::MOV64mr, Field, GR64[T]);
    release(T);
    return keep(Tmp);
  }
  case Intrinsic::vacopy: {
    uint8_t DstTmp, SrcTmp;
    Mem Dst = addr(I.getArgOperand(0), DstTmp);
    Mem Src = addr(I.getArgOperand(1), SrcTmp);
    uint8_t T = allocGP();
    for (unsigned Off = 0; Off != 24; Off += 8) {
      Mem S = Src, D = Dst;
      S.Disp += Off;
      D.Disp += Off;
      opRM(X86::MOV64rm, GR64[T], S);
      opMR(X86::MOV64mr, D, GR64[T]);
    }
    release(T);
    keep(DstTmp);
    return keep(SrcTmp);
  }
  case Intrinsic::returnaddress: {
    // Only the frame pointer locates it before the frame size is known.
    if (Frameless || !cast<ConstantInt>(I.getArgOperand(0))->isZero())
      return fail("intrinsic", I);
    uint8_t R = allocGP();
    loadMem(R, GP64, frame(8));
    return def(I, R);
  }
  default:
    return fail("intrinsic", I);
  }
}

void X86DirectCompiler::compileRet(const ReturnInst &I) {
  setReturnValue(I);
  if (!I.getReturnValue() && SRetArg) {
    useIn(SRetArg, RAX);
    release(RAX);
  }
  if (StackGuardSlot) {
    opRM(X86::MOV64rm, X86::R11, stackGuard());
    opRM(X86::CMP64rm, X86::R11, frame(StackGuardSlot));
    size_t Ok = jccFwd(X86::COND_E);
    emitNoReturnCall("__stack_chk_fail", /*MayThrow=*/false);
    bindFwd(Ok);
  }
  EpilogueStart = Code.size();
  EpilogueMovs.push_back(EpilogueStart);
  if (Frameless) {
    MCInst Add;
    Add.setOpcode(X86::ADD64ri32);
    Add.addOperand(MCOperand::createReg(X86::RSP));
    Add.addOperand(MCOperand::createReg(X86::RSP));
    Add.addOperand(MCOperand::createImm(0));
    emit(Add);
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::cfiDefCfaOffset(nullptr, 8));
    op0(X86::RET64);
    CFI.emplace_back(Code.size(),
                     MCCFIInstruction::cfiDefCfaOffset(nullptr, 0));
    return;
  }
  // Avoid the slow LEAVE instruction.
  opRR(X86::MOV64rr, X86::RSP, X86::RBP);
  opR(X86::POP64r, X86::RBP);
  CFI.emplace_back(Code.size(),
                   MCCFIInstruction::cfiDefCfa(nullptr, DwarfRSP, 8));
  op0(X86::RET64);
  CFI.emplace_back(Code.size(),
                   MCCFIInstruction::cfiDefCfa(nullptr, DwarfRBP, 16));
}

// Resolve branch targets, shrinking rel32 jumps to rel8 as the assembler
// relaxes them, so that text output assembles to the same bytes: every jump
// starts short, and those whose target is out of range grow until none does.
void X86DirectCompiler::relaxBranches(
    ArrayRef<std::pair<uint32_t, uint32_t>> Drops) {
  // Bytes removed up to Off, given the old end offset of each removed range
  // and the bytes removed up to it.
  auto RemovedBefore = [](ArrayRef<std::pair<uint32_t, uint32_t>> Ends,
                          uint32_t Off) -> uint32_t {
    auto It = upper_bound(
        Ends, Off, [](uint32_t O, const auto &P) { return O < P.first; });
    return It == Ends.begin() ? 0 : std::prev(It)->second;
  };
  SmallVector<std::pair<uint32_t, uint32_t>, 4> DropEnds;
  uint32_t Dropped = 0;
  for (auto [DropOff, Len] : Drops)
    DropEnds.emplace_back(DropOff + Len, Dropped += Len);
  // The same for the shrunk jumps and the drops.
  SmallVector<std::pair<uint32_t, uint32_t>, 32> Removed;
  auto NewOff = [&](uint32_t Off) { return Off - RemovedBefore(Removed, Off); };
  size_t NumBranches = Branches.size();
  SmallVector<bool, 64> Short(NumBranches, true);
  // The number of jumps that end at or before the target of each jump, the
  // bytes that shortening saves up to the end of each jump, and the dropped
  // bytes between the end of each jump and its target.
  SmallVector<uint32_t, 64> TargetIdx(NumBranches), Saved(NumBranches + 1);
  SmallVector<int32_t, 64> DropDist(NumBranches);
  for (size_t Idx = 0; Idx != NumBranches; ++Idx) {
    Branch &B = Branches[Idx];
    B.Target = targetOf(B);
    TargetIdx[Idx] =
        partition_point(
            Branches, [&](const Branch &O) { return O.Pos + 4 <= B.Target; }) -
        Branches.begin();
    DropDist[Idx] = int32_t(RemovedBefore(DropEnds, B.Target)) -
                    int32_t(RemovedBefore(DropEnds, B.Pos + 4));
  }
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (size_t Idx = 0; Idx != NumBranches; ++Idx)
      Saved[Idx + 1] =
          Saved[Idx] + (Short[Idx] ? (Branches[Idx].Cond ? 4 : 3) : 0);
    for (size_t Idx = 0; Idx != NumBranches; ++Idx) {
      const Branch &B = Branches[Idx];
      if (Short[Idx] &&
          !isInt<8>((int64_t(B.Target) - Saved[TargetIdx[Idx]]) -
                    (int64_t(B.Pos + 4) - Saved[Idx + 1]) - DropDist[Idx])) {
        Short[Idx] = false;
        Changed = true;
      }
    }
  }
  size_t Src = 0, Dst = 0;
  uint32_t Total = 0;
  // Move the bytes before Start down and continue at End.
  auto Cut = [&](size_t Start, size_t End) {
    std::copy(Code.begin() + Src, Code.begin() + Start, Code.begin() + Dst);
    Dst += Start - Src;
    Src = End;
  };
  size_t NextDrop = 0;
  auto CutDrops = [&](size_t Off) {
    for (; NextDrop != Drops.size() && Drops[NextDrop].first < Off;
         ++NextDrop) {
      auto [DropOff, Len] = Drops[NextDrop];
      Cut(DropOff, DropOff + Len);
      Total += Len;
      Removed.emplace_back(DropOff + Len, Total);
    }
  };
  for (size_t Idx = 0; Idx != NumBranches; ++Idx) {
    Branch &B = Branches[Idx];
    if (!Short[Idx])
      continue;
    // jmp rel32 (E9 cd) becomes EB cb; jcc rel32 (0F 8x cd) becomes 7x cb.
    bool Jmp = !B.Cond;
    uint8_t Opc = Jmp ? 0xeb : 0x70 | (uint8_t(Code[B.Pos - 1]) & 0xf);
    size_t Start = B.Pos - (Jmp ? 1 : 2);
    CutDrops(Start);
    Cut(Start, B.Pos + 4);
    Code[Dst++] = Opc;
    ++Dst;
    Total += (B.Pos + 4 - Start) - 2;
    Removed.emplace_back(B.Pos + 4, Total);
  }
  CutDrops(Code.size());
  std::copy(Code.begin() + Src, Code.end(), Code.begin() + Dst);
  Code.truncate(Dst + Code.size() - Src);

  for (size_t Idx = 0; Idx != Branches.size(); ++Idx) {
    const Branch &B = Branches[Idx];
    uint32_t End = NewOff(B.Pos + 4), Target = NewOff(B.Target);
    if (Short[Idx])
      Code[End - 1] = char(int8_t(Target - End));
    else
      patch32(End - 4, Target - End);
    if (G.Text)
      setBranchTarget(B.Pos, 0, Target);
  }
  if (!Removed.empty())
    remapOffsets(NewOff);
}

bool X86DirectCompiler::finish() {
  // Keep frame offsets well inside the range of a 32-bit displacement.
  if (FrameSize + uint64_t(MaxOutgoing) > (1u << 30)) {
    fail("frame size");
    return false;
  }
  // Outgoing stack arguments are addressed from rsp, which a dynamic alloca
  // has moved.
  if (DynamicStack && MaxOutgoing) {
    fail("dynamic or over-aligned alloca");
    return false;
  }
  // The prologue reserved "sub rsp, imm32" (7 bytes). An empty frame, or with
  // the frame pointer a leaf function with a small frame that fits in the red
  // zone, needs no adjustment at all; a small frame takes the imm8 form.
  unsigned Total = alignTo(FrameSize + MaxOutgoing, 16);
  // Without the frame pointer, the adjustment also aligns rsp at calls.
  if (Frameless && (FrameSize || HasCalls))
    Total = alignTo(FrameSize + 8, 16) - 8;
  // A frame that spans a guard page needs probes, which are not implemented.
  if (Total >= 4096 && F.hasFnAttribute("probe-stack")) {
    fail("stack probe");
    return false;
  }
  bool NoAdjust =
      Total == 0 || (!Frameless && !HasCalls && FrameSize <= 128 &&
                     !DynamicStack && !F.hasFnAttribute(Attribute::NoRedZone));
  // The pushed rbp, if any, plus the adjustment, as X86FrameLowering counts
  // it.
  StackSize = (Frameless ? 0 : 8) + (NoAdjust ? 0 : Total);
  // Byte ranges (offset, length) to remove, sorted by offset.
  SmallVector<std::pair<uint32_t, uint32_t>, 4> Drops;
  if (NoAdjust) {
    Drops.emplace_back(FramePatch - 3, 7);
    // rsp already equals rbp, or its value at entry, at every return.
    if (!DynamicStack)
      for (uint32_t Off : EpilogueMovs)
        Drops.emplace_back(Off, Frameless ? 7 : 3);
    if (G.Text)
      for (auto [Off, Len] : Drops)
        Insts.erase(instAt(Off));
    if (Frameless)
      CFI.clear();
  } else {
    if (G.Text)
      instAt(FramePatch)->second.getOperand(2).setImm(Total);
    if (Total <= 127) {
      // sub rsp, imm32 (48 81 EC id) becomes sub rsp, imm8 (48 83 EC ib).
      Code[FramePatch - 2] = char(0x83);
      Code[FramePatch] = char(Total);
      Drops.emplace_back(FramePatch + 1, 3);
    } else {
      patch32(FramePatch, Total);
    }
    if (Frameless) {
      // The same for each add rsp, imm32 (48 81 C4 id).
      for (uint32_t Off : EpilogueMovs) {
        if (G.Text)
          instAt(Off)->second.getOperand(2).setImm(Total);
        if (Total <= 127) {
          Code[Off + 1] = char(0x83);
          Code[Off + 3] = char(Total);
          Drops.emplace_back(Off + 4, 3);
        } else {
          patch32(Off + 3, Total);
        }
      }
      for (auto &Entry : CFI)
        if (!Entry.second.getOffset())
          Entry.second = MCCFIInstruction::cfiDefCfaOffset(nullptr, Total + 8);
    }
  }
  relaxBranches(Drops);
  return true;
}

// Whether arguments of types Ty(0) to Ty(N - 1) take more registers than
// X86DirectCompiler::prologue and emitCall have. Types they reject do not
// matter.
template <typename TyFn> static bool needsStack(unsigned N, TyFn Ty) {
  unsigned NumGP = 0, NumFP = 0;
  for (unsigned Idx = 0; Idx != N; ++Idx) {
    Type *T = Ty(Idx);
    if (T->isIntegerTy(128)) {
      if (NumGP + 2 > 6)
        return true;
      NumGP += 2;
    } else if (T->isFloatTy() || T->isDoubleTy() ? NumFP++ == 8
                                                 : NumGP++ == 6) {
      return true;
    }
  }
  return false;
}

// Whether F has a stack argument or calls a function with one, which the
// frameless layout does not support. A byval argument is passed on the stack.
static bool needsStackArguments(const Function &F) {
  if (needsStack(F.arg_size(),
                 [&](unsigned Idx) { return F.getArg(Idx)->getType(); }) ||
      (F.getAttributes().hasAttrSomewhere(Attribute::ByVal) &&
       any_of(F.args(), [](const Argument &A) { return A.hasByValAttr(); })))
    return true;
  for (const Instruction &I : instructions(F)) {
    auto *CB = dyn_cast<CallBase>(&I);
    if (!CB || isa<IntrinsicInst>(CB))
      continue;
    if (needsStack(CB->arg_size(), [&](unsigned Idx) {
          return CB->getArgOperand(Idx)->getType();
        }))
      return true;
    const Function *Callee = CB->getCalledFunction();
    if (CB->getAttributes().hasAttrSomewhere(Attribute::ByVal) ||
        (Callee && Callee->getAttributes().hasAttrSomewhere(Attribute::ByVal)))
      for (unsigned Idx = 0; Idx != CB->arg_size(); ++Idx)
        if (CB->isByValArgument(Idx))
          return true;
  }
  return false;
}

namespace {
class X86DirectCodeGen final : public DirectCodeGen {
  unsigned DwarfRSP = 0, DwarfRBP = 0;
  bool IBT = false;

public:
  static char ID;
  X86DirectCodeGen(X86TargetMachine &TM, const DirectCodeGenOptions &Opts)
      : DirectCodeGen(ID, TM, Opts, &X86AsmPrinter::ID) {}

  StringRef getPassName() const override { return "X86 Direct Code Generator"; }
  bool doInitialization(Module &M) override {
    const MCRegisterInfo &MRI = TM.getMCRegisterInfo();
    DwarfRSP = MRI.getDwarfRegNum(X86::RSP, true);
    DwarfRBP = MRI.getDwarfRegNum(X86::RBP, true);
    IBT = M.getModuleFlag("cf-protection-branch");
    return DirectCodeGen::doInitialization(M);
  }

private:
  const X86TargetMachine &getX86TM() const {
    return static_cast<const X86TargetMachine &>(TM);
  }
  // The shadow stack needs no code.
  bool isHandledModuleFlag(const Module::ModuleFlagEntry &Flag) const override {
    StringRef Key = Flag.Key->getString();
    return Key == "cf-protection-branch" || Key == "cf-protection-return";
  }
  // Options of skipped passes that apply regardless of function attributes.
  const char *unsupportedModuleReason(const Module &M) override {
    const X86Options &CL = getX86TM().getCLOpts();
    if (CL.indirect_branch_tracking || CL.speculative_load_hardening ||
        CL.seses_enable_without_lvi_cfi)
      return "codegen option";
    return nullptr;
  }
  const char *unsupportedSubtargetReason(const Function &F) override;
  bool compile(const Function &F, AsmPrinter &AP, const MCCodeEmitter &CE,
               DirectCompiler::ModuleState &G) override {
    // As MachineFunction::disableFramePointerElim, except that "non-leaf"
    // keeps the frame pointer: calls are not known up front.
    StringRef FP = F.getFnAttribute("frame-pointer").getValueAsString();
    bool Frameless = (FP.empty() || FP == "none" || FP == "reserved") &&
                     !F.isVarArg() && !needsStackArguments(F);
    X86DirectCompiler C(F, *getX86TM().getSubtargetImpl(F), AP, CE, G, DwarfRSP,
                        DwarfRBP, IBT, Frameless);
    return runAndEmit(F, C);
  }
};
} // namespace

char X86DirectCodeGen::ID = 0;

// Target features and the triple select passes that would rewrite or
// instrument the code: hardening, reserved registers, sandboxing. They may come
// from -mattr as well as "target-features", so query the subtarget.
const char *X86DirectCodeGen::unsupportedSubtargetReason(const Function &F) {
  const X86TargetMachine &TM = getX86TM();
  const X86Subtarget &ST = *TM.getSubtargetImpl(F);
  if (!ST.is64Bit() || !ST.isTargetELF() || ST.isOSWindows() ||
      ST.getTargetTriple().isLFI() || ST.isTarget64BitILP32() ||
      TM.getCodeModel() != CodeModel::Small)
    return "target";
  if (!ST.hasSSE2() || ST.useSoftFloat() || ST.hasUserReservedRegisters() ||
      ST.useIndirectThunkCalls() || ST.useIndirectThunkBranches() ||
      ST.useLVILoadHardening() ||
      ST.useSpeculativeExecutionSideEffectSuppression() || ST.hardenSlsRet() ||
      ST.hardenSlsIJmp() ||
      (TM.getCLOpts().enable_branch_hint && ST.hasBranchHint()))
    return "target feature";
  return nullptr;
}

FunctionPass *
llvm::createX86DirectCodeGenPass(X86TargetMachine &TM,
                                 const DirectCodeGenOptions &Opts) {
  return new X86DirectCodeGen(TM, Opts);
}
