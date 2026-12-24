//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The AArch64 part of the direct -O0 code generator, for ELF.
//
// Frame layout, from high to low addresses:
// * incoming stack arguments;
// * frame objects and slots, at x29 + 16 and up, so that an offset is final
//   when it is allocated and fits a scaled load/store offset;
// * the frame record, at x29;
// * with a stack protector, the guard and below it the objects it guards;
// * outgoing stack arguments, at sp.
// The prologue is written last, into space reserved for it, and every return
// branches to one epilogue at the end.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64ExpandImm.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64Subtarget.h"
#include "AArch64TargetMachine.h"
#include "GISel/AArch64GlobalISelUtils.h"
#include "MCTargetDesc/AArch64AddressingModes.h"
#include "MCTargetDesc/AArch64MCAsmInfo.h"
#include "MCTargetDesc/AArch64MCTargetDesc.h"
#include "Utils/AArch64BaseInfo.h"
#include "llvm/CodeGen/DirectCodeGen.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/Support/Endian.h"

using namespace llvm;

namespace {
// 0-30 are x0-x30, and 31 is sp or zr, depending on the operand. x16 and x17
// are used within the code for one IR instruction, x18 is the platform
// register, and callee-saved registers are not used.
enum : uint8_t { X0 = 0, X15 = 15, X16, X17, FP = 29, LR, SP, ZR = SP };
} // namespace

// Argument registers come last, so that call operands rarely sit in them.
constexpr DirectCompiler::RegId AllocGP[] = {9, 10, 11, 12, 13, 14, 15, 8,
                                             7, 6,  5,  4,  3,  2,  1,  0};
constexpr DirectCompiler::RegId AllocFP[] = {48, 49, 50, 51, 52, 53, 54, 55,
                                             56, 57, 58, 59, 60, 61, 62, 63,
                                             39, 38, 37, 36, 35, 34, 33, 32};

static AArch64CC::CondCode integerCC(CmpInst::Predicate Pred) {
  static const AArch64CC::CondCode CCs[] = {
      AArch64CC::EQ, AArch64CC::NE, AArch64CC::HI, AArch64CC::HS,
      AArch64CC::LO, AArch64CC::LS, AArch64CC::GT, AArch64CC::GE,
      AArch64CC::LT, AArch64CC::LE};
  return CCs[Pred - CmpInst::FIRST_ICMP_PREDICATE];
}

namespace {
class AArch64DirectCompiler final : public DirectCompiler {
public:
  AArch64DirectCompiler(MachineFunction &MF, ModuleState &G)
      : DirectCompiler(MF, G, AllocGP, AllocFP),
        ST(MF.getSubtarget<AArch64Subtarget>()),
        BTI(F.hasFnAttribute("branch-target-enforcement")) {
    // "non-leaf" signs if the link register is saved, which it always is.
    Attribute Sign = F.getFnAttribute("sign-return-address");
    SignLR = Sign.isValid() && Sign.getValueAsString() != "none";
  }

private:
  const AArch64Subtarget &ST;
  const bool BTI;
  bool SignLR;
  // Bytes of frame objects and slots above the frame record, and of guarded
  // objects below it.
  uint64_t FrameSize = 0, GuardedSize = 0;
  // Bytes from x29 to the incoming stack arguments, set by finish().
  uint64_t RecordToArgs = 0;
  // Frame offsets from here on are relative to the incoming stack arguments.
  static constexpr int32_t IncomingBase = 1 << 28;
  // Offsets of "add xN, x29, #imm" for such an address, and its offset.
  SmallVector<std::pair<uint32_t, uint32_t>, 4> IncomingRefs;
  static constexpr unsigned MaxPrologueSize = 28;
  // Indices of the branches to the epilogue.
  SmallVector<size_t, 4> Returns;
  // Whether the last block falls through to the epilogue.
  bool ReturnsAtEnd = false;
  const DILocation *ReturnLoc = nullptr;
  // The register save areas of a variadic function.
  int32_t GPSaveArea = 0, FPSaveArea = 0;

  //===--------------------------------------------------------------------===//
  // Instructions
  //===--------------------------------------------------------------------===//

  struct Operand {
    enum { Register, Immediate, Expression } Kind;
    RegId R = NoReg;
    int64_t Imm = 0;
    const MCExpr *Expr = nullptr;
    Operand(RegId R) : Kind(Register), R(R) {}
    Operand(const RegLock &R) : Kind(Register), R(R) {}
    Operand(const MCExpr *E) : Kind(Expression), Expr(E) {}
    static Operand imm(int64_t V) {
      Operand O(NoReg);
      O.Kind = Immediate;
      O.Imm = V;
      return O;
    }
  };

  static MCRegister physReg(RegId R, unsigned RegClass) {
    switch (RegClass) {
    case AArch64::FPR128RegClassID:
      return AArch64::Q0 + (R - FirstFP);
    case AArch64::FPR64RegClassID:
      return AArch64::D0 + (R - FirstFP);
    case AArch64::FPR32RegClassID:
      return AArch64::S0 + (R - FirstFP);
    case AArch64::FPR8RegClassID:
      return AArch64::B0 + (R - FirstFP);
    case AArch64::GPR32RegClassID:
    case AArch64::GPR32commonRegClassID:
      return MCRegister(R == ZR ? unsigned(AArch64::WZR) : AArch64::W0 + R);
    case AArch64::GPR32spRegClassID:
      return MCRegister(R == SP ? unsigned(AArch64::WSP) : AArch64::W0 + R);
    case AArch64::GPR64spRegClassID:
      if (R == SP)
        return AArch64::SP;
      break;
    default:
      if (R == ZR)
        return AArch64::XZR;
      break;
    }
    return MCRegister(R == FP   ? unsigned(AArch64::FP)
                      : R == LR ? unsigned(AArch64::LR)
                                : AArch64::X0 + R);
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
      if (Op->Kind == Operand::Register)
        I.addOperand(MCOperand::createReg(
            physReg(Op->R, Desc.operands()[Idx].RegClass)));
      else if (Op->Kind == Operand::Immediate)
        I.addOperand(MCOperand::createImm(Op->Imm));
      else
        I.addOperand(MCOperand::createExpr(Op->Expr));
      ++Op;
    }
    assert(Op == Ops.end() && "extra operand");
    emit(I);
  }
  static Operand imm(int64_t V) { return Operand::imm(V); }
  static Operand shifted(AArch64_AM::ShiftExtendType Type, unsigned Amount) {
    return imm(AArch64_AM::getShifterImm(Type, Amount));
  }
  static Operand logicalImm(uint64_t V, unsigned Bits) {
    return imm(AArch64_AM::encodeLogicalImmediate(V, Bits));
  }

  void moveWide(RegId R, uint64_t V, bool Is64) {
    SmallVector<AArch64_IMM::ImmInsnModel, 4> Insns;
    AArch64_IMM::expandMOVImm(V, Is64 ? 64 : 32, Insns);
    for (const AArch64_IMM::ImmInsnModel &I : Insns) {
      switch (I.Opcode) {
      case AArch64::ORRWri:
      case AArch64::ORRXri:
      case AArch64::ANDXri:
      case AArch64::EORXri:
        inst(I.Opcode, {R, I.Op1 == 0 ? RegId(ZR) : R, imm(*I.Op2)});
        break;
      case AArch64::EONXrs:
      case AArch64::EORXrs:
      case AArch64::ORRWrs:
      case AArch64::ORRXrs:
        inst(I.Opcode, {R, R, R, imm(*I.Op2)});
        break;
      case AArch64::MOVNWi:
      case AArch64::MOVNXi:
      case AArch64::MOVZWi:
      case AArch64::MOVZXi:
      case AArch64::MOVKWi:
      case AArch64::MOVKXi:
        inst(I.Opcode, {R, imm(*I.Op1), imm(*I.Op2)});
        break;
      default:
        return fail("immediate");
      }
    }
  }

  // Dst = Src + Off, where either may be sp. If two instructions are needed,
  // Step runs between them with the magnitude the first one added.
  void addImm(RegId Dst, RegId Src, int64_t Off,
              function_ref<void(uint64_t)> Step = {}) {
    uint64_t Abs = Off < 0 ? -uint64_t(Off) : Off;
    unsigned Opc = Off < 0 ? AArch64::SUBXri : AArch64::ADDXri;
    if (Abs >> 24) {
      moveWide(X17, Off, true);
      return inst(AArch64::ADDXrs, {Dst, Src, X17, imm(0)});
    }
    if (Abs >> 12) {
      inst(Opc, {Dst, Src, imm(Abs >> 12), imm(12)});
      Src = Dst;
      if ((Abs & 0xfff) && Step)
        Step(Abs & ~uint64_t(0xfff));
    }
    if ((Abs & 0xfff) || (!(Abs >> 12) && Dst != Src))
      inst(Opc, {Dst, Src, imm(Abs & 0xfff), imm(0)});
  }

  // Compare R with an immediate.
  void compareWith(RegId R, bool Is64, int64_t V) {
    if (V >= 0 && V < 4096)
      return inst(Is64 ? AArch64::SUBSXri : AArch64::SUBSWri,
                  {ZR, R, imm(V), imm(0)});
    if (V < 0 && V > -4096)
      return inst(Is64 ? AArch64::ADDSXri : AArch64::ADDSWri,
                  {ZR, R, imm(-V), imm(0)});
    moveWide(X17, Is64 ? V : uint32_t(V), Is64);
    inst(Is64 ? AArch64::SUBSXrs : AArch64::SUBSWrs, {ZR, R, X17, imm(0)});
  }

  //===--------------------------------------------------------------------===//
  // Memory
  //===--------------------------------------------------------------------===//

  struct MemOpcodes {
    unsigned Scaled, Unscaled, Indexed;
  };
#define MEM_OPCODES(OP, SUFFIX)                                                \
  MemOpcodes {                                                                 \
    AArch64::OP##R##SUFFIX##ui, AArch64::OP##UR##SUFFIX##i,                    \
        AArch64::OP##R##SUFFIX##roX                                            \
  }
  void access(const MemOpcodes &Opc, RegId R, unsigned Size, const Addr &A,
              int64_t Off) {
    int64_t Disp = A.Disp + Off;
    unsigned Shift = Log2_32(Size);
    RegId Base = X16;
    if (A.Base == Addr::Global || isIncoming(A) ||
        (A.Index != NoReg &&
         (Disp || A.Base != Addr::Reg || (A.Scale != 1 && A.Scale != Size)))) {
      addressInto(X16, A, Off);
      Disp = 0;
    } else {
      Base = baseReg(A);
      if (A.Index != NoReg)
        return inst(Opc.Indexed, {R, Base, A.Index, imm(0), imm(A.Scale != 1)});
    }
    if (Disp >= 0 && !(Disp & (Size - 1)) && Disp >> Shift < 4096)
      return inst(Opc.Scaled, {R, Base, imm(Disp >> Shift)});
    if (isInt<9>(Disp))
      return inst(Opc.Unscaled, {R, Base, imm(Disp)});
    addImm(X16, Base, Disp);
    inst(Opc.Scaled, {R, X16, imm(0)});
  }
  static RegId baseReg(const Addr &A) {
    return A.Base == Addr::Reg     ? RegId(A.BaseReg)
           : A.Base == Addr::Frame ? RegId(FP)
                                   : RegId(SP);
  }
  static bool isIncoming(const Addr &A) {
    return A.Base == Addr::Frame && A.Disp >= IncomingBase / 2;
  }
  void addressInto(RegId Dst, const Addr &A, int64_t Off) {
    int64_t Disp = A.Disp + Off;
    // Dst may be the index.
    RegId Tmp = A.Index != NoReg ? RegId(X16) : Dst;
    RegId Base = Tmp;
    if (A.Base == Addr::Global) {
      globalAddress(Tmp, *A.GV, Disp);
      Disp = 0;
    } else if (isIncoming(A)) {
      IncomingRefs.emplace_back(offset(), Disp - IncomingBase);
      inst(AArch64::ADDXri, {Tmp, FP, imm(0), imm(0)});
      Disp = 0;
    } else {
      Base = baseReg(A);
    }
    if (A.Index != NoReg) {
      if (Base == SP)
        return fail("indexed stack argument");
      addScaled(Dst, Base, A.Index, A.Scale);
      Base = Dst;
    }
    addImm(Dst, Base, Disp);
  }

  const MCExpr *symExpr(const MCSymbol *Sym, int64_t Off, uint16_t Spec) {
    const MCExpr *E = MCSymbolRefExpr::create(Sym, Ctx);
    if (Off)
      E = MCBinaryExpr::createAdd(E, MCConstantExpr::create(Off, Ctx), Ctx);
    return MCSpecifierExpr::create(E, Spec, Ctx);
  }
  void loadGOT(RegId R, const MCSymbol *S) {
    inst(AArch64::ADRP, {R, symExpr(S, 0, AArch64::S_GOT_PAGE)});
    inst(AArch64::LDRXui, {R, R, symExpr(S, 0, AArch64::S_GOT_LO12)});
  }
  void globalAddress(RegId R, const GlobalValue &GV, int64_t Off) {
    unsigned Flags = ST.ClassifyGlobalReference(&GV, TM);
    if (GV.isThreadLocal() ||
        (Flags != AArch64II::MO_NO_FLAG && Flags != AArch64II::MO_GOT))
      return fail("global reference");
    if (Flags == AArch64II::MO_GOT) {
      loadGOT(R, symbol(GV, /*PreferLocal=*/false));
    } else {
      // The addend must stay within the range of ADRP.
      int64_t Addend = Off >= 0 && Off < (1 << 20) ? Off : 0;
      const MCSymbol *S = symbol(GV, /*PreferLocal=*/true);
      inst(AArch64::ADRP, {R, symExpr(S, Addend, AArch64::S_ABS_PAGE)});
      inst(AArch64::ADDXri,
           {R, R, symExpr(S, Addend, AArch64::S_LO12), imm(0)});
      Off -= Addend;
    }
    addImm(R, R, Off);
  }
  // The stack protector guard value, which glibc and musl keep in a variable.
  void loadStackGuard(RegId R) {
    loadGOT(R, Ctx.getOrCreateSymbol("__stack_chk_guard"));
    inst(AArch64::LDRXui, {R, R, imm(0)});
  }

  //===--------------------------------------------------------------------===//
  // Hooks
  //===--------------------------------------------------------------------===//

  int32_t allocFrame(uint64_t Size, Align Alignment) override {
    if (Alignment > Align(16) || Size >= (1 << 24) ||
        FrameSize + GuardedSize + Size >= (1 << 24)) {
      fail("frame object");
      return 0;
    }
    if (LayingOutGuarded) {
      GuardedSize = alignTo(GuardedSize + Size, Alignment);
      return -int32_t(GuardedSize);
    }
    uint64_t Off = alignTo(16 + FrameSize, Alignment);
    FrameSize = Off + Size - 16;
    return Off;
  }
  int32_t incomingOffset(uint32_t StackOff) const override {
    return IncomingBase + StackOff;
  }
  int64_t fixedObjectOffset(int64_t Off) const override {
    return Off -
           (Off >= IncomingBase / 2 ? IncomingBase : int64_t(RecordToArgs));
  }
  RegId regId(MCRegister R) const override {
    if (AArch64::GPR64RegClass.contains(R) ||
        AArch64::GPR32RegClass.contains(R))
      return TRI.getEncodingValue(R);
    if (AArch64::FPR64RegClass.contains(R) ||
        AArch64::FPR32RegClass.contains(R))
      return FirstFP + TRI.getEncodingValue(R);
    return NoReg;
  }
  MCRegister fullReg(RegId R) const override {
    return isFP(R) ? physReg(R, AArch64::FPR64RegClassID)
                   : physReg(R, AArch64::GPR64spRegClassID);
  }
  // x16 and x17 are not live between instructions, the frame record has lr, and
  // the platform decides about x18.
  OtherReg otherReg(RegId R) const override {
    return R == FP || R == SP        ? OtherReg::Fixed
           : isFP(R)                 ? OtherReg::CalleeSaved
           : R == LR || R <= X17 + 1 ? OtherReg::Scratch
                                     : OtherReg::CalleeSaved;
  }
  void asmMemory(Addr A, SmallVectorImpl<MachineOperand> &Ops,
                 SmallVectorImpl<RegLock> &Hold) override {
    RegLock R;
    if (A.Base == Addr::Reg && !A.Disp && A.Index == NoReg) {
      R = std::move(A.BaseReg);
    } else {
      R = allocGP();
      lea(R, A);
    }
    Ops.push_back(MachineOperand::CreateReg(
        physReg(R, AArch64::GPR64spRegClassID), /*isDef=*/false));
    Hold.push_back(std::move(R));
  }
  CCAssignFn *argAssignFn(CallingConv::ID CC, bool IsVarArg) const override {
    return ST.getTargetLowering()->CCAssignFnForCall(CC, IsVarArg);
  }
  CCAssignFn *retAssignFn(CallingConv::ID CC) const override {
    return ST.getTargetLowering()->CCAssignFnForReturn(CC);
  }
  RegId calleeReg() const override { return X15; }

  void load(RegId R, PartTy Ty, const Addr &A, int64_t Off) override {
    access(Ty.FP ? Ty.Size == 4 ? MEM_OPCODES(LD, S) : MEM_OPCODES(LD, D)
           : Ty.Size == 1 ? MEM_OPCODES(LD, BB)
           : Ty.Size == 2 ? MEM_OPCODES(LD, HH)
           : Ty.Size == 4 ? MEM_OPCODES(LD, W)
                          : MEM_OPCODES(LD, X),
           R, Ty.Size, A, Off);
  }
  void loadSigned(RegId R, PartTy Ty, const Addr &A) override {
    access(Ty.Size == 1   ? MEM_OPCODES(LD, SBX)
           : Ty.Size == 2 ? MEM_OPCODES(LD, SHX)
                          : MEM_OPCODES(LD, SW),
           R, Ty.Size, A, 0);
  }
  void store(RegId R, PartTy Ty, const Addr &A, int64_t Off) override {
    access(Ty.FP ? Ty.Size == 4 ? MEM_OPCODES(ST, S) : MEM_OPCODES(ST, D)
           : Ty.Size == 1 ? MEM_OPCODES(ST, BB)
           : Ty.Size == 2 ? MEM_OPCODES(ST, HH)
           : Ty.Size == 4 ? MEM_OPCODES(ST, W)
                          : MEM_OPCODES(ST, X),
           R, Ty.Size, A, Off);
  }
  bool storeImm(int64_t Imm, PartTy Ty, const Addr &A, int64_t Off) override {
    if (Imm || Ty.FP)
      return false;
    store(ZR, Ty, A, Off);
    return true;
  }
  void lea(RegId Dst, const Addr &A) override { addressInto(Dst, A, 0); }
  void move(RegId Dst, RegId Src) override {
    if (Dst == Src)
      return;
    if (isFP(Dst))
      inst(isFP(Src) ? AArch64::FMOVDr : AArch64::FMOVXDr, {Dst, Src});
    else if (isFP(Src))
      inst(AArch64::FMOVDXr, {Dst, Src});
    else
      inst(AArch64::ORRXrs, {Dst, ZR, Src, imm(0)});
  }
  void moveImm(RegId R, uint64_t Imm) override { moveWide(R, Imm, true); }
  void moveFPImm(RegId R, uint64_t Bits, PartTy Ty) override {
    if (Bits)
      moveWide(X16, Bits, Ty.Size == 8);
    inst(Ty.Size == 8 ? AArch64::FMOVXDr : AArch64::FMOVWSr,
         {R, Bits ? RegId(X16) : RegId(ZR)});
  }
  void extend(RegId Dst, RegId Src, PartTy Ty, bool Signed) override {
    unsigned Bits = Ty.I1 ? 1 : 8 * Ty.Size;
    if (Bits == 64)
      move(Dst, Src);
    else if (Signed)
      inst(AArch64::SBFMXri, {Dst, Src, imm(0), imm(Bits - 1)});
    else if (Bits == 32)
      inst(AArch64::ORRWrs, {Dst, ZR, Src, imm(0)});
    else if (Bits > 32)
      inst(AArch64::UBFMXri, {Dst, Src, imm(0), imm(Bits - 1)});
    else
      inst(AArch64::ANDWri,
           {Dst, Src, logicalImm(maskTrailingOnes<uint64_t>(Bits), 32)});
  }
  void signWord(RegId Dst, RegId Src) override {
    inst(AArch64::SBFMXri, {Dst, Src, imm(63), imm(63)});
  }
  void shiftRight(RegId Dst, RegId Src, unsigned Amount) override {
    inst(AArch64::UBFMXri, {Dst, Src, imm(Amount), imm(63)});
  }
  void addScaled(RegId Dst, RegId Base, RegId Index, int64_t Stride) override {
    if (isPowerOf2_64(Stride))
      return inst(AArch64::ADDXrs, {Dst, Base, Index,
                                    shifted(AArch64_AM::LSL, Log2_64(Stride))});
    moveWide(X17, Stride, true);
    inst(AArch64::MADDXrrr, {Dst, Index, X17, Base});
  }
  void adjustStack(int64_t Bytes) override { addImm(SP, SP, Bytes); }
  void allocateStack(RegId Size, Align Alignment) override {
    inst(AArch64::SUBXrx64,
         {X16, SP, Size,
          imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTX, 0))});
    inst(AArch64::ANDXri,
         {SP, X16, logicalImm(-uint64_t(Alignment.value()), 64)});
    inst(AArch64::ADDXri, {Size, SP, imm(0), imm(0)});
  }
  void binary64(unsigned Opcode, RegId Dst, RegId L, RegId R) override {
    switch (Opcode) {
    case Instruction::Add:
      return inst(AArch64::ADDXrs, {Dst, L, R, imm(0)});
    case Instruction::Sub:
      return inst(AArch64::SUBXrs, {Dst, L, R, imm(0)});
    case Instruction::Xor:
      return inst(AArch64::EORXrs, {Dst, L, R, imm(0)});
    default:
      return fail("constant expression");
    }
  }
  void minMax(RegId L, RegId R, CmpInst::Predicate Pred) override {
    inst(AArch64::SUBSXrs, {ZR, L, R, imm(0)});
    inst(AArch64::CSELXr, {L, L, R, imm(integerCC(Pred))});
  }
  bool foldsLoad(const Instruction &User, const LoadInst &L) override {
    return isa<SExtInst>(User) && !L.getType()->isIntegerTy(1) &&
           !User.getType()->isIntegerTy(128);
  }
  bool foldsIndex(int64_t Stride, int64_t Disp, unsigned Size) const override {
    return !Disp && (Stride == 1 || Stride == Size) && Size <= 8;
  }

  void emitJump() override { inst(AArch64::B, {imm(0)}); }
  // A condition with CBFlag is a CBZ or CBNZ of the register in the low bits.
  enum : unsigned { CBFlag = 0x100, CBNonZero = 0x40, CB64 = 0x20 };
  void emitJump(unsigned CC) override {
    if (!(CC & CBFlag))
      return inst(AArch64::Bcc, {imm(CC), imm(0)});
    unsigned Opc = CC & CBNonZero
                       ? (CC & CB64 ? AArch64::CBNZX : AArch64::CBNZW)
                       : (CC & CB64 ? AArch64::CBZX : AArch64::CBZW);
    inst(Opc, {RegId(CC & 31), imm(0)});
  }
  Cond branchCondition(const Value *V) override;
  unsigned invertCC(unsigned CC) const override {
    if (CC & CBFlag)
      return CC ^ CBNonZero;
    return AArch64CC::getInvertedCondCode(AArch64CC::CondCode(CC));
  }
  Cond testBit(RegId R) override {
    inst(AArch64::ANDSWri, {ZR, R, logicalImm(1, 32)});
    return {Cond::One, AArch64CC::NE};
  }
  Cond compareImm(RegId R, bool Is64, int64_t Imm, bool Greater) override {
    compareWith(R, Is64, Imm);
    return {Cond::One, unsigned(Greater ? AArch64CC::GT : AArch64CC::EQ)};
  }
  bool setCC(RegId R, Cond C) override {
    inst(AArch64::CSINCWr, {R, ZR, ZR, imm(invertCC(C.CC))});
    if (C.Combine == Cond::Or)
      inst(AArch64::CSINCWr, {R, R, ZR, imm(invertCC(C.CC2))});
    else if (C.Combine == Cond::And)
      inst(AArch64::CSELWr, {R, R, ZR, imm(C.CC2)});
    return true;
  }
  void emitTrap(bool Debug) override {
    inst(AArch64::BRK, {imm(Debug ? 0xf000 : 1)});
  }
  void emitLandingPad() override {
    if (BTI)
      inst(AArch64::HINT,
           {imm(getBTIHintNum(/*CallTarget=*/false, /*JumpTarget=*/true))});
  }

  void prologue() override;
  void epilogue() override;
  void checkGuard() override;
  void finish() override;
  void writePrologue(uint64_t Below);
  void writeEpilogue(uint64_t Below);
  void resolveBranches();
  void emitCall(const GlobalValue *GV, const char *Library,
                RegId CalleeReg) override;

  Cond compare(const CmpInst &I) override;
  Cond compareWide(const ICmpInst &I) override;
  void compileBinary(const BinaryOperator &I) override;
  void compileShift(const BinaryOperator &I, PartTy Ty);
  void compileDivision(const BinaryOperator &I, PartTy Ty);
  void compileWide(const BinaryOperator &I) override;
  void compileCast(const CastInst &I) override;
  void compileSelect(const SelectInst &I) override;
  void compileFNeg(const UnaryOperator &I) override;
  void compileAtomic(const Instruction &I) override;
  void compileThreadLocalAddress(const IntrinsicInst &I);
  Cond compileOverflow(const WithOverflowInst &I, RegLock &Res) override;
  void compileFPUnary(const IntrinsicInst &I, unsigned OpcD, unsigned OpcS);
  void compileTargetIntrinsic(const IntrinsicInst &I) override;
};
} // namespace

//===----------------------------------------------------------------------===//
// Comparisons and arithmetic
//===----------------------------------------------------------------------===//

DirectCompiler::Cond AArch64DirectCompiler::compare(const CmpInst &I) {
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  PartTy Ty = scalarTy(L);
  if (Ty.FP) {
    CmpInst::Predicate Pred = I.getPredicate();
    if (Pred == CmpInst::FCMP_FALSE || Pred == CmpInst::FCMP_TRUE) {
      fail("fcmp predicate");
      return {};
    }
    AArch64CC::CondCode CC, CC2;
    AArch64GISelUtils::changeFCMPPredToAArch64CC(Pred, CC, CC2);
    RegLock A = use(L), B = use(R);
    inst(Ty.Size == 4 ? AArch64::FCMPSrr : AArch64::FCMPDrr, {A, B});
    if (CC2 == AArch64CC::AL)
      return {Cond::One, unsigned(CC)};
    return {Cond::Or, unsigned(CC), unsigned(CC2)};
  }
  bool Is64 = Ty.Size == 8;
  // Narrow operands are extended in place.
  auto Extend = [&](RegId Reg) {
    if (Ty.Size < 4)
      I.isSigned() ? sext(Reg, Ty) : zext(Reg, Ty);
  };
  Cond C{Cond::One, unsigned(integerCC(I.getPredicate()))};
  RegLock A = use(L);
  Extend(A);
  if (auto *CI = dyn_cast<ConstantInt>(R)) {
    compareWith(A, Is64,
                I.isSigned() || Ty.Size >= 4 ? CI->getSExtValue()
                                             : int64_t(CI->getZExtValue()));
  } else if (isa<ConstantPointerNull>(R)) {
    compareWith(A, true, 0);
  } else {
    RegLock B = use(R);
    Extend(B);
    inst(Is64 ? AArch64::SUBSXrs : AArch64::SUBSWrs, {ZR, A, B, imm(0)});
  }
  return C;
}

DirectCompiler::Cond AArch64DirectCompiler::branchCondition(const Value *V) {
  auto *I = dyn_cast<ICmpInst>(V);
  if (!I || !isDeferred(V, ValInfo::Compare) || !I->isEquality() ||
      !match(I->getOperand(1), PatternMatch::m_Zero()) ||
      I->getOperand(0)->getType()->isIntegerTy(128))
    return condition(V);
  PartTy Ty = scalarTy(I->getOperand(0));
  RegLock A = use(I->getOperand(0));
  if (Ty.Size < 4)
    zext(A, Ty);
  unsigned CC = CBFlag | A;
  if (I->getPredicate() == CmpInst::ICMP_NE)
    CC |= CBNonZero;
  if (Ty.Size == 8)
    CC |= CB64;
  return {Cond::One, CC};
}

DirectCompiler::Cond AArch64DirectCompiler::compareWide(const ICmpInst &I) {
  CmpInst::Predicate Pred = I.getPredicate();
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  // L > R is R < L.
  if (Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_ULE ||
      Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SLE) {
    std::swap(L, R);
    Pred = ICmpInst::getSwappedPredicate(Pred);
  }
  RegLock LLo = use(L, 0), LHi = use(L, 1), RLo = use(R, 0), RHi = use(R, 1);
  inst(AArch64::SUBSXrs, {ZR, LLo, RLo, imm(0)});
  if (ICmpInst::isEquality(Pred))
    // If the low halves differ, set the flags to "not equal".
    inst(AArch64::CCMPXr, {LHi, RHi, imm(0), imm(AArch64CC::EQ)});
  else
    inst(AArch64::SBCSXr, {ZR, LHi, RHi});
  return {Cond::One, unsigned(integerCC(Pred))};
}

void AArch64DirectCompiler::compileBinary(const BinaryOperator &I) {
  PartTy Ty = scalarTy(&I);
  bool Is64 = Ty.Size == 8;
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  // Integers narrower than 32 bits are computed in 32 bits.
  auto Pick = [&](unsigned Opc64, unsigned Opc32) {
    return Is64 ? Opc64 : Opc32;
  };
  unsigned RR, RI = 0;
  switch (I.getOpcode()) {
  case Instruction::FAdd:
    RR = Pick(AArch64::FADDDrr, AArch64::FADDSrr);
    break;
  case Instruction::FSub:
    RR = Pick(AArch64::FSUBDrr, AArch64::FSUBSrr);
    break;
  case Instruction::FMul:
    RR = Pick(AArch64::FMULDrr, AArch64::FMULSrr);
    break;
  case Instruction::FDiv:
    RR = Pick(AArch64::FDIVDrr, AArch64::FDIVSrr);
    break;
  case Instruction::Add:
    RR = Pick(AArch64::ADDXrs, AArch64::ADDWrs);
    break;
  case Instruction::Sub:
    RR = Pick(AArch64::SUBXrs, AArch64::SUBWrs);
    break;
  case Instruction::And:
    RR = Pick(AArch64::ANDXrs, AArch64::ANDWrs);
    RI = Pick(AArch64::ANDXri, AArch64::ANDWri);
    break;
  case Instruction::Or:
    RR = Pick(AArch64::ORRXrs, AArch64::ORRWrs);
    RI = Pick(AArch64::ORRXri, AArch64::ORRWri);
    break;
  case Instruction::Xor:
    RR = Pick(AArch64::EORXrs, AArch64::EORWrs);
    RI = Pick(AArch64::EORXri, AArch64::EORWri);
    break;
  case Instruction::Mul:
    RR = Pick(AArch64::MADDXrrr, AArch64::MADDWrrr);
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
  RegLock A = useMut(L, 0, hint(I));
  auto *CI = dyn_cast<ConstantInt>(R);
  int64_t Imm = CI ? CI->getSExtValue() : 0;
  uint64_t Encoded;
  unsigned Bits = Is64 ? 64 : 32;
  bool IsSub = I.getOpcode() == Instruction::Sub;
  if (CI && (IsSub || I.getOpcode() == Instruction::Add) && Imm > -4096 &&
      Imm < 4096) {
    inst(IsSub != (Imm < 0) ? Pick(AArch64::SUBXri, AArch64::SUBWri)
                            : Pick(AArch64::ADDXri, AArch64::ADDWri),
         {A, A, imm(std::abs(Imm)), imm(0)});
  } else if (CI && RI &&
             AArch64_AM::processLogicalImmediate(
                 Imm & maskTrailingOnes<uint64_t>(Bits), Bits, Encoded)) {
    inst(RI, {A, A, imm(Encoded)});
  } else {
    RegLock B = use(R);
    if (Ty.FP)
      inst(RR, {A, A, B});
    else if (I.getOpcode() == Instruction::Mul)
      inst(RR, {A, A, B, ZR});
    else
      inst(RR, {A, A, B, imm(0)});
  }
  def(I, std::move(A), /*ZExt=*/Ty.Size == 4 && !Ty.FP);
}

void AArch64DirectCompiler::compileShift(const BinaryOperator &I, PartTy Ty) {
  bool Is64 = Ty.Size == 8;
  unsigned Opc = I.getOpcode(), Bits = Is64 ? 64 : 32;
  RegLock A =
      Opc == Instruction::Shl || Ty.Size >= 4
          ? useMut(I.getOperand(0), 0, hint(I))
          : useExt(I.getOperand(0), Ty, Opc == Instruction::AShr, hint(I));
  if (auto *Amt = dyn_cast<ConstantInt>(I.getOperand(1))) {
    unsigned S = Amt->getZExtValue() & (Bits - 1);
    unsigned Move = Opc == Instruction::AShr
                        ? (Is64 ? AArch64::SBFMXri : AArch64::SBFMWri)
                        : (Is64 ? AArch64::UBFMXri : AArch64::UBFMWri);
    if (Opc == Instruction::Shl)
      inst(Move, {A, A, imm((Bits - S) % Bits), imm(Bits - 1 - S)});
    else
      inst(Move, {A, A, imm(S), imm(Bits - 1)});
  } else {
    unsigned Shift =
        Opc == Instruction::Shl    ? (Is64 ? AArch64::LSLVXr : AArch64::LSLVWr)
        : Opc == Instruction::AShr ? (Is64 ? AArch64::ASRVXr : AArch64::ASRVWr)
                                   : (Is64 ? AArch64::LSRVXr : AArch64::LSRVWr);
    inst(Shift, {A, A, use(I.getOperand(1))});
  }
  // Shifting right keeps zero bits above the type zero.
  def(I, std::move(A),
      Ty.Size == 4 || (Ty.Size < 4 && Opc == Instruction::LShr));
}

void AArch64DirectCompiler::compileDivision(const BinaryOperator &I,
                                            PartTy Ty) {
  bool Is64 = Ty.Size == 8;
  unsigned Opc = I.getOpcode();
  bool Signed = Opc == Instruction::SDiv || Opc == Instruction::SRem;
  auto Extend = [&](RegId R) {
    if (Ty.Size < 4)
      Signed ? sext(R, Ty) : zext(R, Ty);
  };
  RegLock A = useMut(I.getOperand(0), 0, hint(I));
  Extend(A);
  RegLock B = use(I.getOperand(1));
  Extend(B);
  unsigned Div = Signed ? (Is64 ? AArch64::SDIVXr : AArch64::SDIVWr)
                        : (Is64 ? AArch64::UDIVXr : AArch64::UDIVWr);
  if (Opc == Instruction::SDiv || Opc == Instruction::UDiv) {
    inst(Div, {A, A, B});
  } else {
    inst(Div, {X17, A, B});
    inst(Is64 ? AArch64::MSUBXrrr : AArch64::MSUBWrrr, {A, X17, B, A});
  }
  def(I, std::move(A), /*ZExt=*/Ty.Size == 4);
}

void AArch64DirectCompiler::compileWide(const BinaryOperator &I) {
  const Value *L = I.getOperand(0), *R = I.getOperand(1);
  unsigned Opc = I.getOpcode(), LoOpc, HiOpc;
  switch (Opc) {
  case Instruction::Add:
    LoOpc = AArch64::ADDSXrs;
    HiOpc = AArch64::ADCXr;
    break;
  case Instruction::Sub:
    LoOpc = AArch64::SUBSXrs;
    HiOpc = AArch64::SBCXr;
    break;
  case Instruction::And:
    LoOpc = HiOpc = AArch64::ANDXrs;
    break;
  case Instruction::Or:
    LoOpc = HiOpc = AArch64::ORRXrs;
    break;
  case Instruction::Xor:
    LoOpc = HiOpc = AArch64::EORXrs;
    break;
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr: {
    auto *CI = dyn_cast<ConstantInt>(R);
    if (!CI)
      return fail("i128 shift");
    unsigned Amt = CI->getValue().getLimitedValue(127);
    bool Left = Opc == Instruction::Shl;
    unsigned Right =
        Opc == Instruction::AShr ? AArch64::SBFMXri : AArch64::UBFMXri;
    // Rd = Rn shifted by S < 64.
    auto Shift = [&](RegId Rd, RegId Rn, unsigned S) {
      if (Left)
        inst(AArch64::UBFMXri, {Rd, Rn, imm((64 - S) % 64), imm(63 - S)});
      else
        inst(Right, {Rd, Rn, imm(S), imm(63)});
    };
    RegLock Lo = useMut(L, 0), Hi = useMut(L, 1);
    // Bits move from From to To.
    RegId From = Left ? Lo : Hi, To = Left ? Hi : Lo;
    if (Amt >= 64) {
      Shift(To, From, Amt - 64);
      if (Opc == Instruction::AShr)
        signWord(From, From);
      else
        moveImm(From, 0);
    } else if (Amt) {
      inst(AArch64::EXTRXrri, {To, Hi, Lo, imm(Left ? 64 - Amt : Amt)});
      Shift(From, From, Amt);
    }
    def(I, std::move(Lo), false, 0);
    return def(I, std::move(Hi), false, 1);
  }
  case Instruction::Mul: {
    // The low halves give a 128-bit product; the cross products add to its
    // high half.
    RegLock Lo = useMut(L, 0), Hi = useMut(L, 1);
    RegLock RLo = use(R, 0), RHi = use(R, 1);
    inst(AArch64::UMULHrr, {X17, Lo, RLo});
    inst(AArch64::MADDXrrr, {Hi, Hi, RLo, X17});
    inst(AArch64::MADDXrrr, {Hi, Lo, RHi, Hi});
    inst(AArch64::MADDXrrr, {Lo, Lo, RLo, ZR});
    def(I, std::move(Lo), false, 0);
    return def(I, std::move(Hi), false, 1);
  }
  default:
    return fail("i128 operator");
  }
  RegLock Lo = useMut(L, 0), Hi = useMut(L, 1);
  RegLock RLo = use(R, 0), RHi = use(R, 1);
  inst(LoOpc, {Lo, Lo, RLo, imm(0)});
  if (LoOpc == HiOpc)
    inst(HiOpc, {Hi, Hi, RHi, imm(0)});
  else
    inst(HiOpc, {Hi, Hi, RHi});
  def(I, std::move(Lo), false, 0);
  def(I, std::move(Hi), false, 1);
}

void AArch64DirectCompiler::compileCast(const CastInst &I) {
  const Value *Src = I.getOperand(0);
  PartTy From = scalarTy(Src), To = scalarTy(&I);
  RegLock R = alloc(To.FP, hint(I));
  // By the integer and the floating-point size.
  auto Pick = [](PartTy Int, PartTy FP, unsigned XD, unsigned XS, unsigned WD,
                 unsigned WS) {
    return Int.Size == 8 ? (FP.Size == 8 ? XD : XS) : FP.Size == 8 ? WD : WS;
  };
  unsigned Opc;
  switch (I.getOpcode()) {
  case Instruction::SIToFP:
  case Instruction::UIToFP: {
    RegLock X = use(Src);
    if (I.getOpcode() == Instruction::UIToFP) {
      if (From.Size < 4)
        zext(X, From);
      Opc = Pick(From, To, AArch64::UCVTFUXDri, AArch64::UCVTFUXSri,
                 AArch64::UCVTFUWDri, AArch64::UCVTFUWSri);
    } else {
      if (From.Size < 4)
        sext(X, From);
      Opc = Pick(From, To, AArch64::SCVTFUXDri, AArch64::SCVTFUXSri,
                 AArch64::SCVTFUWDri, AArch64::SCVTFUWSri);
    }
    inst(Opc, {R, X});
    return def(I, std::move(R));
  }
  case Instruction::FPToSI:
    Opc = Pick(To, From, AArch64::FCVTZSUXDr, AArch64::FCVTZSUXSr,
               AArch64::FCVTZSUWDr, AArch64::FCVTZSUWSr);
    break;
  case Instruction::FPToUI:
    Opc = Pick(To, From, AArch64::FCVTZUUXDr, AArch64::FCVTZUUXSr,
               AArch64::FCVTZUUWDr, AArch64::FCVTZUUWSr);
    break;
  case Instruction::FPExt:
    Opc = AArch64::FCVTDSr;
    break;
  case Instruction::FPTrunc:
    Opc = AArch64::FCVTSDr;
    break;
  default:
    return fail(I.getOpcodeName());
  }
  inst(Opc, {R, use(Src)});
  def(I, std::move(R));
}

void AArch64DirectCompiler::compileSelect(const SelectInst &I) {
  PartTy Ty = scalarTy(&I);
  if (!I.getCondition()->getType()->isIntegerTy(1))
    return fail("select condition");
  RegLock T = useMut(I.getTrueValue(), 0, hint(I));
  RegLock E = use(I.getFalseValue());
  // Comes last, as materializing the operands may clobber the flags.
  Cond C = condition(I.getCondition());
  if (failed())
    return;
  if (C.Combine != Cond::One) {
    size_t First = jumpIf(C, nullptr), Last = Branches.size();
    move(T, E);
    bindBranches(First, Last);
  } else {
    inst(Ty.FP ? AArch64::FCSELDrrr : AArch64::CSELXr, {T, T, E, imm(C.CC)});
  }
  def(I, std::move(T));
}

void AArch64DirectCompiler::compileFNeg(const UnaryOperator &I) {
  RegLock X = useMut(I.getOperand(0), 0, hint(I));
  inst(scalarTy(&I).Size == 8 ? AArch64::FNEGDr : AArch64::FNEGSr, {X, X});
  def(I, std::move(X));
}

DirectCompiler::Cond
AArch64DirectCompiler::compileOverflow(const WithOverflowInst &I,
                                       RegLock &Res) {
  bool Is64 = scalarTy(I.getLHS()).Size == 8, Signed = I.isSigned();
  Res = useMut(I.getLHS());
  RegLock B = use(I.getRHS());
  if (I.getBinaryOp() != Instruction::Mul) {
    bool IsSub = I.getBinaryOp() == Instruction::Sub;
    inst(IsSub ? (Is64 ? AArch64::SUBSXrs : AArch64::SUBSWrs)
               : (Is64 ? AArch64::ADDSXrs : AArch64::ADDSWrs),
         {Res, Res, B, imm(0)});
    // A borrow clears the carry flag.
    return {Cond::One, unsigned(Signed  ? AArch64CC::VS
                                : IsSub ? AArch64CC::LO
                                        : AArch64CC::HS)};
  }
  if (!Is64) {
    // The product overflows if it differs from its extended low half.
    inst(Signed ? AArch64::SMADDLrrr : AArch64::UMADDLrrr, {Res, Res, B, ZR});
    if (Signed)
      inst(AArch64::SUBSXrx,
           {ZR, Res, Res,
            imm(AArch64_AM::getArithExtendImm(AArch64_AM::SXTW, 0))});
    else
      inst(AArch64::SUBSXrs, {ZR, ZR, Res, shifted(AArch64_AM::LSR, 32)});
  } else {
    // The high half must be the sign or zero extension of the low half.
    inst(Signed ? AArch64::SMULHrr : AArch64::UMULHrr, {X17, Res, B});
    inst(AArch64::MADDXrrr, {Res, Res, B, ZR});
    if (Signed)
      inst(AArch64::SUBSXrs, {ZR, X17, Res, shifted(AArch64_AM::ASR, 63)});
    else
      inst(AArch64::SUBSXri, {ZR, X17, imm(0), imm(0)});
  }
  return {Cond::One, AArch64CC::NE};
}

void AArch64DirectCompiler::compileAtomic(const Instruction &I) {
  if (auto *Fence = dyn_cast<FenceInst>(&I)) {
    constexpr unsigned ISHLD = 9, ISH = 11;
    if (Fence->getSyncScopeID() != SyncScope::SingleThread)
      inst(
          AArch64::DMB,
          {imm(Fence->getOrdering() == AtomicOrdering::Acquire ? ISHLD : ISH)});
    return;
  }
  // The value to store, or the result of a load.
  const Value *V, *Ptr;
  Align Alignment;
  AtomicOrdering Ordering = AtomicOrdering::SequentiallyConsistent;
  auto *L = dyn_cast<LoadInst>(&I);
  auto *S = dyn_cast<StoreInst>(&I);
  auto *RMW = dyn_cast<AtomicRMWInst>(&I);
  auto *CX = dyn_cast<AtomicCmpXchgInst>(&I);
  if (L)
    std::tie(V, Ptr, Alignment, Ordering) =
        std::tuple(L, L->getPointerOperand(), L->getAlign(), L->getOrdering());
  else if (S)
    std::tie(V, Ptr, Alignment, Ordering) =
        std::tuple(S->getValueOperand(), S->getPointerOperand(), S->getAlign(),
                   S->getOrdering());
  else if (RMW)
    std::tie(V, Ptr, Alignment) = std::tuple(
        RMW->getValOperand(), RMW->getPointerOperand(), RMW->getAlign());
  else
    std::tie(V, Ptr, Alignment) = std::tuple(
        CX->getNewValOperand(), CX->getPointerOperand(), CX->getAlign());
  PartTy Ty = scalarTy(V);
  if (failed())
    return;
  if (Alignment < Align(Ty.Size))
    return fail("atomic alignment");
  bool Relaxed = !isStrongerThanMonotonic(Ordering);
  if (L && Relaxed)
    return compileLoad(*L);
  if ((Ty.FP && !Relaxed) || (Ty.I1 && (RMW || CX)))
    return fail("atomic type");

  auto Sized = [&](unsigned B, unsigned H, unsigned W, unsigned X) {
    return Ty.Size == 8 ? X : Ty.Size == 4 ? W : Ty.Size == 2 ? H : B;
  };
  Addr A = address(Ptr);
  if (L) {
    RegLock R = allocGP(hint(I));
    lea(X16, A);
    inst(Sized(AArch64::LDARB, AArch64::LDARH, AArch64::LDARW, AArch64::LDARX),
         {R, X16});
    return def(I, std::move(R));
  }
  if (S) {
    RegLock R = use(V);
    if (Ty.I1)
      zext(R, Ty);
    if (Relaxed)
      return store(R, Ty, A, 0);
    lea(X16, A);
    return inst(
        Sized(AArch64::STLRB, AArch64::STLRH, AArch64::STLRW, AArch64::STLRX),
        {R, X16});
  }

  // A loop of a load-acquire exclusive and a store-release exclusive. Nothing
  // in it may access other memory, so all operands are in registers.
  unsigned LoadOpc =
      Sized(AArch64::LDAXRB, AArch64::LDAXRH, AArch64::LDAXRW, AArch64::LDAXRX);
  unsigned StoreOpc =
      Sized(AArch64::STLXRB, AArch64::STLXRH, AArch64::STLXRW, AArch64::STLXRX);
  auto StoreAndRepeat = [&](RegId New, uint32_t Loop) {
    inst(StoreOpc, {X17, New, X16});
    inst(AArch64::CBNZW, {X17, imm((int64_t(Loop) - offset()) / 4)});
  };
  RegLock Old = allocGP(), T = allocGP();
  if (CX) {
    RegLock Cmp = useExt(CX->getCompareOperand(), Ty, /*Signed=*/false);
    RegLock New = use(V);
    lea(X16, A);
    uint32_t Loop = offset();
    inst(LoadOpc, {Old, X16});
    inst(AArch64::SUBSXrs, {ZR, Old, Cmp, imm(0)});
    // Skip the store.
    inst(AArch64::Bcc, {imm(AArch64CC::NE), imm(3)});
    StoreAndRepeat(New, Loop);
    bool ZExt = setCC(T, {Cond::One, AArch64CC::EQ});
    def(I, std::move(Old), true, 0);
    return def(I, std::move(T), ZExt, 1);
  }
  AtomicRMWInst::BinOp Op = RMW->getOperation();
  bool Signed = Op == AtomicRMWInst::Max || Op == AtomicRMWInst::Min;
  RegLock R = useExt(V, Ty, Signed);
  lea(X16, A);
  uint32_t Loop = offset();
  inst(LoadOpc, {Old, X16});
  switch (Op) {
  case AtomicRMWInst::Xchg:
    move(T, R);
    break;
  case AtomicRMWInst::Add:
    inst(AArch64::ADDXrs, {T, Old, R, imm(0)});
    break;
  case AtomicRMWInst::Sub:
    inst(AArch64::SUBXrs, {T, Old, R, imm(0)});
    break;
  case AtomicRMWInst::And:
  case AtomicRMWInst::Nand:
    inst(AArch64::ANDXrs, {T, Old, R, imm(0)});
    if (Op == AtomicRMWInst::Nand)
      inst(AArch64::ORNXrs, {T, ZR, T, imm(0)});
    break;
  case AtomicRMWInst::Or:
    inst(AArch64::ORRXrs, {T, Old, R, imm(0)});
    break;
  case AtomicRMWInst::Xor:
    inst(AArch64::EORXrs, {T, Old, R, imm(0)});
    break;
  case AtomicRMWInst::Max:
  case AtomicRMWInst::Min:
  case AtomicRMWInst::UMax:
  case AtomicRMWInst::UMin:
    extend(T, Old, Ty, Signed);
    minMax(T, R,
           Op == AtomicRMWInst::Max    ? CmpInst::ICMP_SGT
           : Op == AtomicRMWInst::Min  ? CmpInst::ICMP_SLT
           : Op == AtomicRMWInst::UMax ? CmpInst::ICMP_UGT
                                       : CmpInst::ICMP_ULT);
    break;
  default:
    return fail("atomicrmw");
  }
  StoreAndRepeat(T, Loop);
  def(I, std::move(Old), true);
}

void AArch64DirectCompiler::compileThreadLocalAddress(const IntrinsicInst &I) {
  auto *GV = dyn_cast<GlobalValue>(I.getArgOperand(0));
  if (!GV || !GV->isThreadLocal() || TM.useEmulatedTLS() ||
      TM.Options.TLSSize != 24 || ST.useEL1ForTP() || ST.useEL2ForTP() ||
      ST.useEL3ForTP() || ST.useROEL0ForTP())
    return fail("thread-local address");
  const MCSymbol *Sym = symbol(*GV, /*PreferLocal=*/false);
  auto Expr = [&](uint16_t Spec) { return symExpr(Sym, 0, Spec); };
  TLSModel::Model Model = TM.getTLSModel(GV);
  if (Model == TLSModel::LocalExec) {
    RegLock R = allocGP(hint(I));
    inst(AArch64::MRS, {R, imm(AArch64SysReg::TPIDR_EL0)});
    inst(AArch64::ADDXri, {R, R, Expr(AArch64::S_TPREL_HI12), imm(0)});
    inst(AArch64::ADDXri, {R, R, Expr(AArch64::S_TPREL_LO12_NC), imm(0)});
    return def(I, std::move(R));
  }
  RegLock Off;
  if (Model == TLSModel::InitialExec) {
    Off = allocGP(hint(I));
    inst(AArch64::ADRP, {Off, Expr(AArch64::S_GOTTPREL_PAGE)});
    inst(AArch64::LDRXui, {Off, Off, Expr(AArch64::S_GOTTPREL_LO12_NC)});
  } else {
    // The descriptor's resolver preserves all registers but x0, x1 and lr. The
    // local-dynamic model takes this sequence as well.
    Off = claim(0);
    RegLock Resolver = claim(1);
    inst(AArch64::ADRP, {Off, Expr(AArch64::S_TLSDESC_PAGE)});
    inst(AArch64::LDRXui, {Resolver, Off, Expr(AArch64::S_TLSDESC_LO12)});
    inst(AArch64::ADDXri, {Off, Off, Expr(AArch64::S_TLSDESC_LO12), imm(0)});
    inst(AArch64::TLSDESCCALL, {Expr(AArch64::S_TLSDESC)});
    inst(AArch64::BLR, {Resolver});
    HasCalls = true;
  }
  inst(AArch64::MRS, {X16, imm(AArch64SysReg::TPIDR_EL0)});
  inst(AArch64::ADDXrs, {Off, X16, Off, imm(0)});
  def(I, std::move(Off));
}

void AArch64DirectCompiler::compileFPUnary(const IntrinsicInst &I,
                                           unsigned OpcD, unsigned OpcS) {
  RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
  inst(scalarTy(&I).Size == 8 ? OpcD : OpcS, {R, R});
  def(I, std::move(R));
}

void AArch64DirectCompiler::compileTargetIntrinsic(const IntrinsicInst &I) {
  switch (I.getIntrinsicID()) {
  case Intrinsic::threadlocal_address:
    return compileThreadLocalAddress(I);
  case Intrinsic::fmuladd: {
    PartTy Ty = scalarTy(&I);
    if (!Ty.FP)
      return fail("fmuladd type");
    // The regular pipeline fuses as well, and the results must agree.
    RegLock A = useMut(I.getArgOperand(0), 0, hint(I));
    RegLock B = use(I.getArgOperand(1)), C = use(I.getArgOperand(2));
    inst(Ty.Size == 8 ? AArch64::FMADDDrrr : AArch64::FMADDSrrr, {A, A, B, C});
    return def(I, std::move(A));
  }
#define UNARY(ID, OPC)                                                         \
  case Intrinsic::ID:                                                          \
    return compileFPUnary(I, AArch64::OPC##Dr, AArch64::OPC##Sr);
    UNARY(ceil, FRINTP)
    UNARY(fabs, FABS)
    UNARY(floor, FRINTM)
    UNARY(nearbyint, FRINTI)
    UNARY(rint, FRINTX)
    UNARY(round, FRINTA)
    UNARY(roundeven, FRINTN)
    UNARY(sqrt, FSQRT)
    UNARY(trunc, FRINTZ)
#undef UNARY
  case Intrinsic::minnum:
  case Intrinsic::maxnum: {
    bool Is64 = scalarTy(&I).Size == 8;
    RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
    inst(I.getIntrinsicID() == Intrinsic::minnum
             ? (Is64 ? AArch64::FMINNMDrr : AArch64::FMINNMSrr)
             : (Is64 ? AArch64::FMAXNMDrr : AArch64::FMAXNMSrr),
         {R, R, use(I.getArgOperand(1))});
    return def(I, std::move(R));
  }
  case Intrinsic::ctpop: {
    PartTy Ty = scalarTy(&I);
    if (Ty.I1 || !ST.isNeonAvailable())
      return fail("bit count type");
    RegLock V = alloc(true);
    move(V, useExt(I.getArgOperand(0), Ty, /*Signed=*/false));
    inst(AArch64::CNTv8i8, {V, V});
    inst(AArch64::ADDVv8i8v, {V, V});
    RegLock R = allocGP(hint(I));
    move(R, V);
    return def(I, std::move(R), true);
  }
  case Intrinsic::fshl:
  case Intrinsic::fshr: {
    PartTy Ty = scalarTy(&I);
    unsigned Bits = 8 * Ty.Size;
    if (Bits < 32 || I.getArgOperand(0) != I.getArgOperand(1))
      return fail("funnel shift");
    bool Left = I.getIntrinsicID() == Intrinsic::fshl, Is64 = Bits == 64;
    const Value *Amt = I.getArgOperand(2);
    if (auto *CI = dyn_cast<ConstantInt>(Amt)) {
      RegLock R = useMut(I.getArgOperand(0), 0, hint(I));
      unsigned N = CI->getValue().urem(Bits);
      inst(Is64 ? AArch64::EXTRXrri : AArch64::EXTRWrri,
           {R, R, R, imm(Left ? (Bits - N) % Bits : N)});
      return def(I, std::move(R), !Is64);
    }
    RegLock R = useMut(I.getArgOperand(0), 0, hint(I)), N = useMut(Amt);
    if (Left)
      inst(AArch64::SUBXrs, {N, ZR, N, imm(0)});
    inst(Is64 ? AArch64::RORVXr : AArch64::RORVWr, {R, R, N});
    return def(I, std::move(R), !Is64);
  }
  case Intrinsic::prefetch: {
    if (cast<ConstantInt>(I.getArgOperand(3))->isZero())
      return fail("instruction prefetch");
    // The operand has a bit for stores, the cache level and a bit for
    // streaming. As in the regular pipeline, no locality means streaming.
    unsigned Locality = cast<ConstantInt>(I.getArgOperand(2))->getZExtValue();
    unsigned Op = cast<ConstantInt>(I.getArgOperand(1))->isZero() ? 0 : 16;
    Op |= Locality ? (3 - Locality) << 1 : 1;
    return inst(AArch64::PRFMui, {imm(Op), use(I.getArgOperand(0)), imm(0)});
  }
  case Intrinsic::bswap: {
    unsigned Bits = 8 * scalarTy(&I).Size;
    RegLock X = useMut(I.getArgOperand(0), 0, hint(I));
    inst(AArch64::REVXr, {X, X});
    if (Bits != 64)
      inst(AArch64::UBFMXri, {X, X, imm(64 - Bits), imm(63)});
    return def(I, std::move(X), true);
  }
  case Intrinsic::ctlz: {
    PartTy Ty = scalarTy(&I);
    if (Ty.I1)
      return fail("bit count type");
    RegLock X = useExt(I.getArgOperand(0), Ty, /*Signed=*/false, hint(I));
    inst(AArch64::CLZXr, {X, X});
    if (Ty.Size != 8)
      inst(AArch64::SUBXri, {X, X, imm(64 - 8 * Ty.Size), imm(0)});
    return def(I, std::move(X), true);
  }
  case Intrinsic::cttz: {
    PartTy Ty = scalarTy(&I);
    if (Ty.I1)
      return fail("bit count type");
    RegLock X = useMut(I.getArgOperand(0), 0, hint(I));
    // Bound the count of a narrow type by the bit above it.
    if (Ty.Size != 8)
      inst(AArch64::ORRXri,
           {X, X,
            imm(AArch64_AM::encodeLogicalImmediate(1ULL << 8 * Ty.Size, 64))});
    inst(AArch64::RBITXr, {X, X});
    inst(AArch64::CLZXr, {X, X});
    return def(I, std::move(X), true);
  }
  case Intrinsic::vastart: {
    // struct { void *stack, *gr_top, *vr_top; int gr_offs, vr_offs; }
    int NumGP = 0, NumFP = 0;
    for (const ABIPart &P : Sig->Args) {
      if (P.ByValSize)
        continue;
      if (P.Reg == NoReg)
        // No register follows a stack argument of its kind.
        (P.Ty.FP ? NumFP : NumGP) = 8;
      else if (isFP(P.Reg))
        NumFP = std::max(NumFP, P.Reg - FirstFP + 1);
      else if (P.Reg < 8)
        NumGP = std::max(NumGP, P.Reg + 1);
    }
    Addr List = address(I.getArgOperand(0));
    RegLock T = allocGP();
    lea(T, Addr::frame(incomingOffset(alignTo(Sig->StackSize, 8))));
    store(T, I64, List, 0);
    lea(T, Addr::frame(GPSaveArea + 64));
    store(T, I64, List, 8);
    lea(T, Addr::frame(FPSaveArea + 128));
    store(T, I64, List, 16);
    moveWide(T, uint32_t((NumGP - 8) * 8), false);
    store(T, {4, false, false}, List, 24);
    moveWide(T, uint32_t((NumFP - 8) * 16), false);
    return store(T, {4, false, false}, List, 28);
  }
  case Intrinsic::stacksave: {
    RegLock R = allocGP(hint(I));
    inst(AArch64::ADDXri, {R, SP, imm(0), imm(0)});
    return def(I, std::move(R));
  }
  case Intrinsic::stackrestore:
    return inst(AArch64::ADDXri, {SP, use(I.getArgOperand(0)), imm(0), imm(0)});
  case Intrinsic::vacopy:
    return copyMemory(address(I.getArgOperand(0)), address(I.getArgOperand(1)),
                      32);
  case Intrinsic::returnaddress:
  case Intrinsic::frameaddress: {
    if (!cast<ConstantInt>(I.getArgOperand(0))->isZero())
      return fail("frame depth");
    RegLock R = allocGP(hint(I));
    if (I.getIntrinsicID() == Intrinsic::frameaddress) {
      move(R, FP);
    } else if (SignLR) {
      // XPACLRI strips the signature of x30, which the epilogue reloads.
      load(LR, I64, Addr::frame(8), 0);
      inst(AArch64::XPACLRI);
      move(R, LR);
    } else {
      load(R, I64, Addr::frame(8), 0);
    }
    return def(I, std::move(R));
  }
  default:
    return DirectCompiler::compileTargetIntrinsic(I);
  }
}

//===----------------------------------------------------------------------===//
// Function
//===----------------------------------------------------------------------===//

void AArch64DirectCompiler::emitCall(const GlobalValue *GV, const char *Library,
                                     RegId CalleeReg) {
  if (CalleeReg != NoReg)
    return inst(AArch64::BLR, {CalleeReg});
  unsigned Flags = AArch64II::MO_NO_FLAG;
  if (GV)
    Flags = ST.classifyGlobalFunctionReference(GV, TM);
  else if (F.getParent()->getRtLibUseGOT())
    Flags = AArch64II::MO_GOT;
  bool ViaGOT = Flags == AArch64II::MO_GOT;
  if (!ViaGOT && Flags != AArch64II::MO_NO_FLAG)
    return fail("call reference");
  const MCSymbol *Sym = GV ? symbol(*GV, /*PreferLocal=*/!ViaGOT)
                           : Ctx.getOrCreateSymbol(Library);
  if (ViaGOT) {
    loadGOT(X16, Sym);
    inst(AArch64::BLR, {X16});
  } else {
    inst(AArch64::BL, {MCSymbolRefExpr::create(Sym, Ctx)});
  }
}

void AArch64DirectCompiler::prologue() {
  const Triple &TT = ST.getTargetTriple();
  if (GuardSlot != NoSlot && (!TT.isOSLinux() || TT.isAndroid()))
    return fail("stack protector guard");
  Code.append(MaxPrologueSize, 0);
  if (GuardSlot != NoSlot) {
    loadStackGuard(X17);
    store(X17, I64, Addr::frame(GuardSlot), 0);
  }
  if (F.isVarArg()) {
    GPSaveArea = allocFrame(64, Align(8));
    FPSaveArea = allocFrame(128, Align(16));
    for (RegId R = X0; R != 8; ++R)
      store(R, I64, Addr::frame(GPSaveArea + 8 * R), 0);
    lea(X16, Addr::frame(FPSaveArea));
    for (RegId R = 0; R != 8; ++R)
      inst(AArch64::STRQui, {RegId(FirstFP + R), X16, imm(R)});
  }
}

void AArch64DirectCompiler::checkGuard() {
  loadStackGuard(X16);
  inst(AArch64::LDURXi, {X17, FP, imm(GuardSlot)});
  inst(AArch64::SUBSXrs, {ZR, X16, X17, imm(0)});
  size_t OK = jumpIf({Cond::One, AArch64CC::EQ}, nullptr);
  HasCalls = true;
  emitCall(nullptr, "__stack_chk_fail", NoReg);
  bindBranches(OK, OK + 1);
}

// The return registers are locked.
void AArch64DirectCompiler::epilogue() {
  if (GuardSlot != NoSlot)
    checkGuard();
  for (const Event &E : llvm::reverse(Events))
    if (E.Kind == Event::Row) {
      ReturnLoc = static_cast<const DILocation *>(E.Ptr);
      break;
    }
  if (NextBB)
    Returns.push_back(jump(nullptr));
  else
    ReturnsAtEnd = true;
}

void AArch64DirectCompiler::writeEpilogue(uint64_t Below) {
  if (ReturnLoc)
    Events.push_back({offset(), Event::Row, 0, ReturnLoc});
  for (size_t Idx : Returns)
    Branches[Idx].Target = offset();
  Events.push_back({offset(), Event::Flag, MachineInstr::FrameDestroy});
  unsigned DwarfFP = TRI.getDwarfRegNum(AArch64::FP, true);
  unsigned DwarfLR = TRI.getDwarfRegNum(AArch64::LR, true);
  unsigned DwarfSP = TRI.getDwarfRegNum(AArch64::SP, true);
  if (Below || DynamicStack)
    inst(AArch64::ADDXri, {SP, FP, imm(0), imm(0)});
  if (RecordToArgs <= 504) {
    inst(AArch64::LDPXpost, {SP, FP, LR, imm(RecordToArgs / 8)});
  } else {
    inst(AArch64::LDPXi, {FP, LR, SP, imm(0)});
    cfi(MCCFIInstruction::cfiDefCfa(nullptr, DwarfSP, RecordToArgs));
    addImm(SP, SP, RecordToArgs, [&](uint64_t Done) {
      cfi(MCCFIInstruction::cfiDefCfaOffset(nullptr, RecordToArgs - Done));
    });
  }
  cfi(MCCFIInstruction::cfiDefCfa(nullptr, DwarfSP, 0));
  cfi(MCCFIInstruction::createRestore(nullptr, DwarfLR));
  cfi(MCCFIInstruction::createRestore(nullptr, DwarfFP));
  if (SignLR) {
    inst(AArch64::AUTIASP);
    cfi(MCCFIInstruction::createNegateRAState(nullptr));
  }
  inst(AArch64::RET, {LR});
}

// Write the prologue at the end of the code, then move it to the start.
void AArch64DirectCompiler::writePrologue(uint64_t Below) {
  uint32_t Start = offset();
  size_t FirstEvent = Events.size(), FirstInst = Encoded.Insts.size();
  unsigned DwarfFP = TRI.getDwarfRegNum(AArch64::FP, true);
  unsigned DwarfLR = TRI.getDwarfRegNum(AArch64::LR, true);
  int64_t Size = RecordToArgs;
  // PACIASP is also a landing pad for calls. As AArch64BranchTargets, omit
  // the BTI if the function is not called indirectly.
  if (SignLR) {
    inst(AArch64::PACIASP);
    cfi(MCCFIInstruction::createNegateRAState(nullptr));
  } else if (BTI && (!F.hasLocalLinkage() || F.hasAddressTaken())) {
    inst(AArch64::HINT,
         {imm(getBTIHintNum(/*CallTarget=*/true, /*JumpTarget=*/false))});
  }
  if (Size <= 504) {
    inst(AArch64::STPXpre, {SP, FP, LR, imm(-Size / 8)});
    cfi(MCCFIInstruction::cfiDefCfaOffset(nullptr, Size));
  } else {
    addImm(SP, SP, -Size, [&](uint64_t Done) {
      cfi(MCCFIInstruction::cfiDefCfaOffset(nullptr, Done));
    });
    cfi(MCCFIInstruction::cfiDefCfaOffset(nullptr, Size));
    inst(AArch64::STPXi, {FP, LR, SP, imm(0)});
  }
  cfi(MCCFIInstruction::createOffset(nullptr, DwarfFP, -Size));
  cfi(MCCFIInstruction::createOffset(nullptr, DwarfLR, 8 - Size));
  inst(AArch64::ADDXri, {FP, SP, imm(0), imm(0)});
  cfi(MCCFIInstruction::cfiDefCfa(nullptr, DwarfFP, Size));
  if (Below)
    addImm(SP, SP, -int64_t(Below));

  uint32_t Length = offset() - Start, Unused = MaxPrologueSize - Length;
  llvm::copy(ArrayRef(Code).drop_front(Start), Code.begin() + Unused);
  Code.truncate(Start);
  Code.erase(Code.begin(), Code.begin() + Unused);
  // The body may have events at Start as well.
  remapOffsets([&](uint32_t Off) { return Off ? Off - Unused : 0; });
  for (Event &E : drop_begin(Events, FirstEvent))
    E.Offset -= Start - Unused;
  for (TextInst &I : drop_begin(Encoded.Insts, FirstInst))
    I.first -= Start - Unused;
  for (Branch &B : Branches) {
    B.Target = targetOf(B) - Unused;
    B.BB = nullptr;
    B.Pos -= Unused;
  }
  for (auto &[Off, Disp] : IncomingRefs)
    Off -= Unused;
  // The directives go after the event that begins the prologue.
  auto *Setup = llvm::find_if(
      Events, [](const Event &E) { return E.Kind == Event::Flag; });
  std::rotate(std::next(Setup), Events.begin() + FirstEvent, Events.end());
  std::rotate(Encoded.Insts.begin(), Encoded.Insts.begin() + FirstInst,
              Encoded.Insts.end());
}

void AArch64DirectCompiler::resolveBranches() {
  for (const Branch &B : Branches) {
    int64_t Distance = (int64_t(B.Target) - B.Pos) / 4;
    if (B.Conditional ? !isInt<19>(Distance) : !isInt<26>(Distance))
      return fail("branch range");
    uint32_t Field = B.Conditional ? (uint32_t(Distance) & 0x7ffff) << 5
                                   : uint32_t(Distance) & 0x3ffffff;
    char *P = &Code[B.Pos];
    support::endian::write32le(P, support::endian::read32le(P) | Field);
    if (RecordInsts)
      labelTarget(*instAt(B.Pos), B.Conditional, B.Target);
  }
}

void AArch64DirectCompiler::finish() {
  RecordToArgs = alignTo(16 + FrameSize, 16);
  uint64_t Below = alignTo(GuardedSize, 16) + alignTo(MaxCallFrame, 16);
  if (RecordToArgs + Below >= (1 << 24))
    return fail("frame size");
  // The store of the frame record is the only probe. The caller may leave 1024
  // bytes above sp unprobed, and so may this function.
  if ((RecordToArgs > 4096 - 1024 || Below > 1024) &&
      F.hasFnAttribute("probe-stack"))
    return fail("stack probe");
  if (ReturnsAtEnd || !Returns.empty())
    writeEpilogue(Below);
  writePrologue(Below);
  resolveBranches();
  for (auto [Off, Disp] : IncomingRefs) {
    uint64_t Imm = RecordToArgs + Disp;
    if (Imm >= 4096)
      return fail("incoming argument offset");
    char *P = &Code[Off];
    support::endian::write32le(P, support::endian::read32le(P) | Imm << 10);
    if (RecordInsts)
      instAt(Off)->second.getOperand(2).setImm(Imm);
  }

  // Debug info describes variables relative to x29.
  MachineFrameInfo &MFI = MF.getFrameInfo();
  MFI.setStackSize(RecordToArgs + Below);
  MFI.setFrameAddressIsTaken(true);
  auto *AFI = MF.getInfo<AArch64FunctionInfo>();
  AFI->setStackSizeSVE(0, 0);
  AFI->setHasStackFrame(true);
  MFI.setCalleeSavedInfoValid(true);
  AFI->setCalleeSaveBaseToFrameRecordOffset(-int(RecordToArgs));
}

namespace {
class AArch64DirectCodeGen final : public DirectCodeGen {
public:
  static char ID;
  AArch64DirectCodeGen(AArch64TargetMachine &TM,
                       const DirectCodeGenOptions &Opts)
      : DirectCodeGen(ID, TM, Opts, &AArch64AsmPrinterID) {}

  StringRef getPassName() const override {
    return "AArch64 Direct Code Generator";
  }

private:
  bool isHandledAttr(Attribute A) const override {
    if (A.isStringAttribute()) {
      StringRef K = A.getKindAsString(), V = A.getValueAsString();
      // Signing with the B key needs a .cfi_b_key_frame directive.
      if (K == "branch-target-enforcement" || K == "guarded-control-stack" ||
          (K == "sign-return-address" &&
           (V == "none" || V == "non-leaf" || V == "all")) ||
          (K == "sign-return-address-key" && V == "a_key"))
        return true;
    }
    return DirectCodeGen::isHandledAttr(A);
  }
  // A call to a function with SME attributes may need a streaming mode change
  // or a lazy ZA save around it.
  bool changesCalls(Attribute A) const override {
    return A.isStringAttribute() && A.getKindAsString().starts_with("aarch64_");
  }
  // Flags that select module-level output, that function attributes repeat, or
  // that are off.
  bool isHandledModuleFlag(const Module::ModuleFlagEntry &Flag) const override {
    static const StringRef Any[] = {"aarch64-elf-pauthabi-platform",
                                    "aarch64-elf-pauthabi-version",
                                    "ptrauth-init-fini",
                                    "ptrauth-init-fini-address-discrimination",
                                    "branch-target-enforcement",
                                    "guarded-control-stack",
                                    "sign-return-address",
                                    "sign-return-address-all"};
    static const StringRef Off[] = {"ptrauth-elf-got",
                                    "ptrauth-sign-personality",
                                    "sign-return-address-with-bkey"};
    StringRef Key = Flag.Key->getString();
    auto *CI = mdconst::dyn_extract_or_null<ConstantInt>(Flag.Val);
    return is_contained(Any, Key) ||
           (is_contained(Off, Key) && CI && CI->isZero());
  }
  const char *unsupportedSubtarget(const MachineFunction &MF) const override;
  std::unique_ptr<DirectCompiler>
  createCompiler(MachineFunction &MF, DirectCompiler::ModuleState &G) override {
    return std::make_unique<AArch64DirectCompiler>(MF, G);
  }
};
} // namespace

char AArch64DirectCodeGen::ID = 0;

// Target features and the triple select passes that would rewrite or
// instrument the code. They may come from -mattr as well as "target-features",
// so query the subtarget.
const char *
AArch64DirectCodeGen::unsupportedSubtarget(const MachineFunction &MF) const {
  const auto &ST = MF.getSubtarget<AArch64Subtarget>();
  if (!ST.isTargetELF() || !ST.isLittleEndian() || ST.isTargetILP32() ||
      ST.isLFI() || TM.getCodeModel() != CodeModel::Small)
    return "target";
  if (!ST.hasFPARMv8() || ST.requiresStrictAlign() ||
      ST.hasCustomCallingConv() || ST.hardenSlsRetBr() || ST.hardenSlsBlr() ||
      ST.fixCortexA53_835769() || ST.isLRReservedForRA() ||
      ST.noBTIAtReturnTwice() ||
      ST.getNumXRegisterReserved() != ST.isXRegisterReserved(18))
    return "target feature";
  return nullptr;
}

FunctionPass *
llvm::createAArch64DirectCodeGenPass(AArch64TargetMachine &TM,
                                     const DirectCodeGenOptions &Opts) {
  return new AArch64DirectCodeGen(TM, Opts);
}
