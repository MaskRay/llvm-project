//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The SSE conversions and square roots into a scalar write the low lanes of
// their XMM register and keep the rest: `cvtsi2sd %rax, %xmm1` waits for the
// last value of %xmm1 although nothing reads its upper half. On some
// processors `popcnt`, `lzcnt` and `tzcnt` wait for the last value of their
// destination although they write all of it. These are the instructions of
// X86InstrInfo::hasPartialRegUpdate(); the break is a zeroing idiom.
//
// The VEX forms read the upper lanes from a source instead, which is an
// arbitrary value where nothing needs them. As pickBestRegisterForUndef() of
// BreakFalseDeps, give it a register that the instruction reads anyway, or the
// one written longest ago, and zero that one only if it is dead.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

// LLVM's default -partial-reg-update-clearance and -undef-reg-clearance.
static const unsigned PartialUpdateClearance = 64;
static const unsigned UndefSourceClearance = 128;

static bool hasPartialUpdate(unsigned Opcode, const MCSubtargetInfo &STI) {
  switch (Opcode) {
  case X86::CVTSI2SSrr:
  case X86::CVTSI2SSrm:
  case X86::CVTSI642SSrr:
  case X86::CVTSI642SSrm:
  case X86::CVTSI2SDrr:
  case X86::CVTSI2SDrm:
  case X86::CVTSI642SDrr:
  case X86::CVTSI642SDrm:
  case X86::CVTSD2SSrr:
  case X86::CVTSD2SSrm:
  case X86::CVTSS2SDrr:
  case X86::CVTSS2SDrm:
  case X86::SQRTSSr:
  case X86::SQRTSSm:
  case X86::SQRTSDr:
  case X86::SQRTSDm:
  case X86::RCPSSr:
  case X86::RCPSSm:
  case X86::RSQRTSSr:
  case X86::RSQRTSSm:
  case X86::ROUNDSSri:
  case X86::ROUNDSSmi:
  case X86::ROUNDSDri:
  case X86::ROUNDSDmi:
    return true;
  case X86::POPCNT32rr:
  case X86::POPCNT32rm:
  case X86::POPCNT64rr:
  case X86::POPCNT64rm:
    return STI.hasFeature(X86::TuningPOPCNTFalseDeps);
  case X86::LZCNT32rr:
  case X86::LZCNT32rm:
  case X86::LZCNT64rr:
  case X86::LZCNT64rm:
  case X86::TZCNT32rr:
  case X86::TZCNT32rm:
  case X86::TZCNT64rr:
  case X86::TZCNT64rm:
    return STI.hasFeature(X86::TuningLZCNTFalseDeps);
  default:
    return false;
  }
}

// Whether the first source of the instruction only supplies upper lanes that
// a scalar result leaves unobserved; EVEX is its opcode for xmm16 to xmm31,
// if it is not that already.
static bool hasUndefSource(unsigned Opcode, unsigned &EVEX) {
  EVEX = 0;
  switch (Opcode) {
#define VEX_AND_EVEX(NAME)                                                     \
  case X86::NAME:                                                              \
    EVEX = X86::NAME##Z;                                                       \
    return true;
#define VEX_AND_EVEX_KINDS(NAME, KINDS)                                        \
  case X86::NAME##KINDS:                                                       \
    EVEX = X86::NAME##Z##KINDS;                                                \
    return true;
    VEX_AND_EVEX_KINDS(VCVTSI2SS, rr)
    VEX_AND_EVEX_KINDS(VCVTSI2SS, rm)
    VEX_AND_EVEX_KINDS(VCVTSI2SD, rr)
    VEX_AND_EVEX_KINDS(VCVTSI2SD, rm)
    VEX_AND_EVEX_KINDS(VCVTSI642SS, rr)
    VEX_AND_EVEX_KINDS(VCVTSI642SS, rm)
    VEX_AND_EVEX_KINDS(VCVTSI642SD, rr)
    VEX_AND_EVEX_KINDS(VCVTSI642SD, rm)
    VEX_AND_EVEX_KINDS(VSQRTSS, r)
    VEX_AND_EVEX_KINDS(VSQRTSD, r)
    VEX_AND_EVEX_KINDS(VCVTSS2SD, rr)
    VEX_AND_EVEX_KINDS(VCVTSD2SS, rr)
#undef VEX_AND_EVEX
#undef VEX_AND_EVEX_KINDS
  case X86::VROUNDSSri:
  case X86::VROUNDSDri:
  case X86::VCVTUSI2SDZrr:
  case X86::VCVTUSI2SDZrm:
  case X86::VCVTUSI2SSZrr:
  case X86::VCVTUSI2SSZrm:
  case X86::VCVTUSI642SDZrr:
  case X86::VCVTUSI642SDZrm:
  case X86::VCVTUSI642SSZrr:
  case X86::VCVTUSI642SSZrm:
    return true;
  default:
    return false;
  }
}

namespace {
class FalseDependencies {
  MIFunction &F;
  const X86Target &Tgt;
  const RegisterTable &Regs;
  const MCSubtargetInfo &STI;
  std::unique_ptr<Liveness> Live;

public:
  FalseDependencies(MIFunction &F, const X86Target &Tgt)
      : F(F), Tgt(Tgt), Regs(Tgt.getRegisters()),
        STI(Tgt.getSubtargetInfo(F.Attributes)) {}
  void run();

private:
  // The register that holds V: the subregister its type selects of the
  // assigned one, as xmm5 for the low half of a YMM value in ymm5.
  unsigned valueRegister(const Value *V) const {
    if (!V)
      return 0;
    const Constraint &Type = V->Type;
    return Type.Kind == Constraint::RegClass
               ? Regs.getValueRegister(Type.Reg, Type.SubReg)
               : Type.assignedReg();
  }
  unsigned resultRegister(const Operation &Op) const {
    return valueRegister(Op.Results[Op.Name->findMCOperand(0)->Index]);
  }
  bool partialUpdate(Operation &Op, unsigned &Reg) const;
  unsigned pickUndefSource(Operation &Op);
  void useEVEXForm(Operation &Op, unsigned EVEX) const;
  bool isLiveBefore(const Operation &Op, unsigned Reg);
  void zero(Operation &Before, unsigned Reg) const;
};
} // namespace

bool FalseDependencies::partialUpdate(Operation &Op, unsigned &Reg) const {
  if (!hasPartialUpdate(Op.Name->MCOpcode, STI))
    return false;
  Reg = resultRegister(Op);
  if (!Reg)
    return false;
  // An instruction that reads its destination depends on it anyway.
  for (Operand *O : Op.Operands)
    if (unsigned Source = valueRegister(O->get()))
      if (Regs.getUnits(Source).intersects(Regs.getUnits(Reg)))
        return false;
  return true;
}

// `xorps %x, %x`, and for an integer register `xorl %e, %e`, which writes the
// whole 64-bit register and the flags; those are dead in front of the bit
// counts, which write them.
void FalseDependencies::zero(Operation &Before, unsigned Reg) const {
  if (Regs.contains(X86::GR32RegClassID, Reg))
    Reg = Regs.getOuterRegister(Reg, X86::GR64RegClassID);
  // xmm16 to xmm31 take an EVEX `vpxord`.
  unsigned Opcode = Regs.contains(X86::GR64RegClassID, Reg) ? X86::MOV32r0
                    : Regs.contains(X86::VR128RegClassID, Reg)
                        ? X86::V_SET0
                        : X86::AVX512_128_SET0;
  const OperationName &Name = *Tgt.getOperation(Opcode);
  Operation &Zero = F.createOperation(Name);
  for (const OperandSpec &Spec : Name.Specs) {
    Constraint Type = makeX86ResultConstraint(Spec);
    if (Type.Kind == Constraint::RegClass)
      Type.Reg = Reg;
    Zero.addResult(Type);
  }
  insertBefore(Before, Zero);
}

void FalseDependencies::useEVEXForm(Operation &Op, unsigned EVEX) const {
  if (!EVEX || !STI.hasFeature(X86::FeatureAVX512) ||
      !STI.hasFeature(X86::FeatureVLX))
    return;
  RegUnits Extended = Regs.getClassUnits(X86::VR128XRegClassID) |
                      Regs.getClassUnits(X86::VR256XRegClassID);
  Extended &= ~(Regs.getClassUnits(X86::VR128RegClassID) |
                Regs.getClassUnits(X86::VR256RegClassID));
  auto IsExtended = [&](unsigned Reg) {
    return Reg && Regs.getUnits(Reg).intersects(Extended);
  };
  bool Needed = false;
  for (Value *Result : Op.Results)
    Needed |= IsExtended(Result->Type.assignedReg());
  for (Operand *O : Op.Operands) {
    Needed |= O->get() && IsExtended(O->get()->Type.assignedReg());
    // An undefined source has its register in its constraint only.
    Needed |= O->C.Kind == Constraint::FixedReg && IsExtended(O->C.Reg);
  }
  if (!Needed)
    return;
  const OperationName *Name = Tgt.getOperation(EVEX);
  assert(Name->Fields.size() == Op.Name->Fields.size() &&
         "the EVEX form has other properties");
  Op.Name = Name;
}

// Give the undefined source of Op a register. Returns that register if it was
// written recently, for a break where it is dead; else 0.
unsigned FalseDependencies::pickUndefSource(Operation &Op) {
  unsigned EVEX;
  if (!hasUndefSource(Op.Name->MCOpcode, EVEX))
    return 0;
  const MCInstrDesc &Desc = Tgt.getMCInstrInfo().get(Op.Name->MCOpcode);
  Operand &Source =
      *Op.Operands[Op.Name->findMCOperand(Desc.getNumDefs())->Index];
  if (!isArbitrary(Source.get()) || Source.C.Kind != Constraint::RegClass ||
      Source.C.TiedTo >= 0)
    return 0;
  unsigned Class = Source.C.Class;
  unsigned Destination = resultRegister(Op);
  assert(Regs.contains(Class, Destination));
  // Waiting for a register that the instruction reads is a true dependency.
  for (Operand *O : Op.Operands) {
    unsigned Actual = valueRegister(O->get());
    if (Actual && Regs.contains(Class, Actual)) {
      Source.C = Constraint::fixedReg(Actual);
      useEVEXForm(Op, EVEX);
      return 0;
    }
  }
  // The highest register first, as llc: a callee writes the low ones, and its
  // writes do not count. xmm16 to xmm31 only where the destination needs EVEX
  // anyway.
  unsigned Best = Destination, DestinationDistance = 0;
  int BestDistance = -1;
  bool OnlyVEX = Regs.contains(X86::VR128RegClassID, Destination);
  for (MCPhysReg Candidate : reverse(Regs.getMembers(Class))) {
    if (OnlyVEX && !Regs.contains(X86::VR128RegClassID, Candidate))
      continue;
    unsigned Distance = distanceToLastWrite(F, Op, Regs.getUnits(Candidate),
                                            UndefSourceClearance);
    if (Candidate == Destination)
      DestinationDistance = Distance;
    if (int(Distance) > BestDistance) {
      Best = Candidate;
      BestDistance = Distance;
    }
    if (Distance >= UndefSourceClearance)
      break;
  }
  bool Recent = unsigned(BestDistance) < UndefSourceClearance;
  // A recent source needs a zero, and the destination is free for it.
  if (Recent && DestinationDistance == unsigned(BestDistance))
    Best = Destination;
  Source.C = Constraint::fixedReg(Best);
  useEVEXForm(Op, EVEX);
  return Recent ? Best : 0;
}

bool FalseDependencies::isLiveBefore(const Operation &Op, unsigned Reg) {
  if (!Live)
    Live = std::make_unique<Liveness>(F);
  ArrayRef<Value *> LiveOut = Live->getLiveOut(*Op.Parent);
  LiveValues Values(LiveOut.begin(), LiveOut.end());
  for (Operation *Candidate : reverse(Op.Parent->Operations)) {
    livenessStepBackward(*Candidate, Values);
    if (Candidate == &Op)
      break;
  }
  for (Value *V : Values)
    if (unsigned LiveReg = V->Type.assignedReg())
      if (Regs.getUnits(LiveReg).intersects(Regs.getUnits(Reg)))
        return true;
  return false;
}

void FalseDependencies::run() {
  for (Block *B : F.Blocks) {
    SmallVector<Operation *, 32> Operations(B->Operations.begin(),
                                            B->Operations.end());
    for (Operation *Op : Operations)
      if (unsigned Reg = pickUndefSource(*Op))
        if (!isLiveBefore(*Op, Reg))
          zero(*Op, Reg);
  }
  breakFalseDependencies(
      F,
      [&](Operation &Op, unsigned &Reg, unsigned &Preferred) {
        Preferred = PartialUpdateClearance;
        return partialUpdate(Op, Reg);
      },
      [&](Operation &Op, unsigned Reg) { zero(Op, Reg); });
}

void lindwurm::breakFalseDependencies(MIFunction &F, const X86Target &Tgt) {
  FalseDependencies(F, Tgt).run();
}
