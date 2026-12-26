//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An MIFunction with registers assigned as the body of the MachineFunction it
// was made of: a block per block, and an instruction per operation that has
// code, in the order of the schedule, with the registers of its values. The
// slots that allocation added become spill slots of the frame.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86MachineFunctionInfo.h"
#include "X86MachineIR.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/Lindwurm/MachineExport.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define DEBUG_TYPE "x86-lindwurm"

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Exporter : public MachineExporter {
  X86ImportedFunction &R;
  // The jump table made anew for each block that jumps through one.
  DenseMap<const Block *, unsigned> JumpTables;
  // Where the stack pointer moves for the arguments of calls, the frame of a
  // call is open from the first access to its arguments in memory on: the
  // call whose frame is open, the block it is open in, and the bytes that its
  // pushes have yet to store.
  bool MovingFrames;
  const Operation *FramedCall = nullptr;
  const MachineBasicBlock *FramedIn = nullptr;
  int64_t Unpushed = 0;

  void startBlocks() override;
  bool exportOperation(const Operation &Op) override;
  bool finishBlocks(ArrayRef<MachineBasicBlock *> New) override;
  void abandon() override;
  void exportJumpTables() override;
  void addWholeRegister(MachineInstrBuilder &MIB, const Value &Result) override;

  void addMemRefs(const Operation &Op, MachineInstr &MI);
  bool addSymbol(const Operation &Op, MachineInstrBuilder &MIB,
                 const ConstantAddress &Address);
  bool addAddress(const Operation &Op, MachineInstrBuilder &MIB,
                  const AddressMode &Mode);
  bool openFrame(const Operation &Op, const Operation &Call);
  bool exportPush(const Operation &Op);
  bool admitsRegisters(const Operation &Op);
  bool placeUndefReads(ArrayRef<MachineBasicBlock *> New);
  bool placeFrameSetups(ArrayRef<MachineBasicBlock *> New);
  void foldCopiesIntoLeas(ArrayRef<MachineBasicBlock *> New);
  void mergeJumpTables();

public:
  Exporter(X86ImportedFunction &R, MachineFunction &MF)
      : MachineExporter(R, MF), R(R),
        MovingFrames(
            !MF.getSubtarget().getFrameLowering()->hasReservedCallFrame(MF)) {}
};
} // namespace

// A result in the low 8 or 16 bits of a register leaves the rest as it was, and
// a reader of more of the register reads that.
void Exporter::addWholeRegister(MachineInstrBuilder &MIB, const Value &Result) {
  if (Result.Type.isRegister() &&
      (Result.Type.SubReg == X86::sub_8bit ||
       Result.Type.SubReg == X86::sub_16bit) &&
      Result.Type.Reg)
    MIB.addReg(Result.Type.Reg,
               RegState::ImplicitDefine | getDeadRegState(!Result.hasUses()));
}

bool Exporter::addSymbol(const Operation &Op, MachineInstrBuilder &MIB,
                         const ConstantAddress &Address) {
  auto It = R.Symbols.find(Address.Symbol);
  if (Address.SymbolKind != ConstantAddress::Global || It == R.Symbols.end())
    return fail(Op, "symbol of this kind");
  MachineOperand MO = It->second;
  MO.setOffset(Address.Offset);
  switch (Address.Reloc) {
  case Relocation::Absolute:
  case Relocation::RipRel:
    MO.setTargetFlags(X86II::MO_NO_FLAG);
    break;
  case Relocation::GotPcRel:
    MO.setTargetFlags(X86II::MO_GOTPCREL);
    break;
  case Relocation::Plt:
    MO.setTargetFlags(X86II::MO_PLT);
    break;
  case Relocation::TpOff:
    MO.setTargetFlags(X86II::MO_TPOFF);
    break;
  case Relocation::GotTpOff:
    MO.setTargetFlags(X86II::MO_GOTTPOFF);
    break;
  default:
    return fail(Op, "relocation of this kind");
  }
  MIB.add(MO);
  return true;
}

// Base, scale, index, displacement and segment.
bool Exporter::addAddress(const Operation &Op, MachineInstrBuilder &MIB,
                          const AddressMode &Mode) {
  const ConstantAddress &Address = Mode.Address;
  bool InFrame = Mode.HasAddress && Address.Reloc == Relocation::StackAddress;
  bool HasSymbol =
      Mode.HasAddress && Address.SymbolKind != ConstantAddress::NoSymbol;
  bool Undef;
  // The arguments of a call in memory are at the stack pointer.
  bool IsOutgoing =
      InFrame && Address.Object && Address.Object->HasOutgoingOffset;
  if (InFrame) {
    if (Mode.Base >= 0 || !Address.Object)
      return fail(Op, "frame address with a base");
    if (IsOutgoing)
      MIB.addReg(X86::RSP);
    else
      MIB.addFrameIndex(getFrameIndex(*Address.Object));
  } else if (Mode.Base >= 0) {
    MCRegister Reg = getOperandRegister(Op, *Op.Operands[Mode.Base], Undef);
    if (!Reg)
      return false;
    MIB.addReg(Reg, getUndefRegState(Undef));
  } else if (HasSymbol && (Address.Reloc == Relocation::RipRel ||
                           Address.Reloc == Relocation::GotPcRel ||
                           Address.Reloc == Relocation::GotTpOff)) {
    MIB.addReg(X86::RIP);
  } else {
    MIB.addReg(MCRegister());
  }
  MIB.addImm(Mode.Index >= 0 ? uint64_t(1) << Mode.Scale : 1);
  if (Mode.Index >= 0) {
    MCRegister Reg = getOperandRegister(Op, *Op.Operands[Mode.Index], Undef);
    if (!Reg)
      return false;
    MIB.addReg(Reg, getUndefRegState(Undef));
  } else {
    MIB.addReg(MCRegister());
  }
  if (HasSymbol && Address.SymbolKind == ConstantAddress::JumpTable) {
    auto It = JumpTables.find(Address.TableBlock);
    if (It == JumpTables.end() || (Address.Reloc != Relocation::RipRel &&
                                   Address.Reloc != Relocation::Absolute))
      return fail(Op, "jump table of this kind");
    MIB.addJumpTableIndex(It->second);
  } else if (HasSymbol && !InFrame) {
    if (!addSymbol(Op, MIB, Address))
      return false;
  } else {
    MIB.addImm((Mode.HasAddress ? Address.Offset : 0) +
               (IsOutgoing ? Address.Object->OutgoingOffset : 0));
  }
  switch (Mode.Seg) {
  case Segment::None:
    MIB.addReg(MCRegister());
    break;
  case Segment::FS:
    MIB.addReg(X86::FS);
    break;
  case Segment::GS:
    MIB.addReg(X86::GS);
    break;
  case Segment::SS:
    MIB.addReg(X86::SS);
    break;
  }
  return true;
}

// The slot of a call's arguments in memory that Op accesses, if any.
static const StackObject *getOutgoingSlot(const Operation &Op) {
  const OperandSpec *Spec = Op.Name->findSpec(OperandSpec::Address);
  if (!Spec)
    return nullptr;
  const AddressMode &Mode = Op.Props[Spec->Field].Address;
  const StackObject *Slot = Mode.Address.Object;
  return Mode.HasAddress && Mode.Address.Reloc == Relocation::StackAddress &&
                 Slot && Slot->HasOutgoingOffset
             ? Slot
             : nullptr;
}

// The frame of Call's arguments is open from here on to the call, unless it
// is already; that of another call may not be.
bool Exporter::openFrame(const Operation &Op, const Operation &Call) {
  if (FramedCall == &Call && FramedIn == MBB)
    return true;
  if (FramedCall)
    return fail(Op,
                "access to the arguments of a call in the frame of another");
  FramedCall = &Call;
  FramedIn = MBB;
  std::array<int64_t, 5> CallFrame = R.CallFrames.lookup(&Call);
  Unpushed = CallFrame[2];
  BuildMI(MBB, R.Locations.lookup(&Call), TII.get(X86::ADJCALLSTACKDOWN64))
      .addImm(CallFrame[0])
      .addImm(CallFrame[1])
      .addImm(CallFrame[2]);
  return true;
}

// A store into the arguments that a call pushes is the push it was, of the
// eight bytes below those pushed before.
bool Exporter::exportPush(const Operation &Op) {
  unsigned Opcode = Op.Name->MCOpcode;
  const AddressMode &Mode =
      Op.Props[Op.Name->findSpec(OperandSpec::Address)->Field].Address;
  if ((Opcode != X86::MOV64mr && Opcode != X86::MOV64mi32) || Mode.Base >= 0 ||
      Mode.Index >= 0 || Mode.Seg != Segment::None ||
      Mode.Address.Offset != Unpushed - 8)
    return fail(Op, "access to pushed arguments other than their pushes");
  Unpushed -= 8;
  DebugLoc DL = R.Locations.lookup(&Op);
  if (Opcode == X86::MOV64mr) {
    bool Undef;
    MCRegister Reg = getOperandRegister(
        Op, *Op.Operands[Op.Name->findSpec(OperandSpec::ReadRegister)->Index],
        Undef);
    if (!Reg)
      return false;
    Debug.setOrigin(*BuildMI(MBB, DL, TII.get(X86::PUSH64r))
                         .addReg(Reg, getUndefRegState(Undef)),
                    Op);
  } else {
    MachineInstrBuilder MIB = BuildMI(MBB, DL, TII.get(X86::PUSH64i32));
    Debug.setOrigin(*MIB, Op);
    const Property &P =
        Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field];
    if (!P.IsAddress)
      MIB.addImm(P.Int);
    else if (!addSymbol(Op, MIB, P.Address.Address))
      return false;
  }
  if (R.PushCFI)
    BuildMI(MBB, DL, TII.get(TargetOpcode::CFI_INSTRUCTION))
        .addCFIIndex(*R.PushCFI);
  return true;
}

// Whether each register of Op is one of the class that the instruction's
// operand names.
bool Exporter::admitsRegisters(const Operation &Op) {
  for (const OperandSpec &Spec : Op.Name->Specs) {
    if (Spec.IsFixedReg || Spec.Index < 0)
      continue;
    MCRegister Reg;
    if (Spec.Kind == OperandSpec::WriteRegister &&
        unsigned(Spec.Index) < Op.Results.size()) {
      Reg = getResultRegister(*Op.Results[Spec.Index]);
    } else if (Spec.Kind == OperandSpec::ReadRegister) {
      const Operand &O = *Op.Operands[Spec.Index];
      if (isUnheldArbitrary(*O.get()))
        continue;
      Reg = Regs.getValueRegister(O.get()->Type.assignedReg(), O.C.SubReg);
      if (Reg && O.C.OuterClass != NoClass)
        Reg = Regs.getOuterRegister(Reg, O.C.OuterClass);
    }
    if (Reg && !Regs.contains(Spec.RegOrClass, Reg))
      return false;
  }
  return true;
}

// The memory operands of what Op was made of: of a load that was split from
// an update of memory, only the loads, and as few as say the same.
void Exporter::addMemRefs(const Operation &Op, MachineInstr &MI) {
  MachineMemOperand::Flags Other = MachineMemOperand::MONone;
  if (!MI.mayLoad())
    Other |= MachineMemOperand::MOLoad;
  if (!MI.mayStore())
    Other |= MachineMemOperand::MOStore;
  SmallVector<MachineMemOperand *, 2> MemRefs;
  for (MachineMemOperand *MMO : Op.MemRefs) {
    MachineMemOperand::Flags Flags = MMO->getFlags() & ~Other;
    if (!(Flags & (MachineMemOperand::MOLoad | MachineMemOperand::MOStore)))
      continue;
    if (Flags != MMO->getFlags())
      MMO = MF.getMachineMemOperand(MMO, Flags);
    if (none_of(MemRefs,
                [&](const MachineMemOperand *M) { return *M == *MMO; }))
      MemRefs.push_back(MMO);
  }
  MI.setMemRefs(MF, MemRefs);
}

bool Exporter::exportOperation(const Operation &Op) {
  const OperationName &Name = *Op.Name;
  // Bits nobody chose, in a register.
  if (&Name == &GenericOp::Arbitrary) {
    if (MCRegister Reg = Op.Results[0]->Type.assignedReg())
      BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::IMPLICIT_DEF), Reg);
    return true;
  }
  if (Name.hasTrait(Trait::NoCode | Trait::Unscheduled))
    return true;
  // The byte of a condition in a register that holds zero: the rest of the
  // register stays.
  if (Name.Name == "SETCC32r") {
    unsigned CC = Op.Props[0].ConditionCode;
    MCRegister Reg =
        Regs.getValueRegister(Op.Results[0]->Type.Reg, X86::sub_8bit);
    if (!Reg || CC & X86Cond::FloatParity)
      return fail(Op, "condition that tests the parity flag besides");
    Debug.setOrigin(
        *BuildMI(MBB, R.Locations.lookup(&Op), TII.get(X86::SETCCr), Reg)
             .addImm(CC & 0xF),
        Op);
    return true;
  }
  // An access to the arguments of a call in memory is inside the call's
  // frame, and where the call pushes them, a push; they are at the stack
  // pointer, which nothing else in the frame reads or writes.
  auto InSP = [](const Value *V) {
    return V && V->Type.assignedReg() == X86::RSP;
  };
  if (FramedCall &&
      (any_of(Op.Results, InSP) ||
       any_of(Op.Operands, [&](const Operand *O) { return InSP(O->get()); })))
    return fail(Op, "stack pointer in the frame of a call");
  if (const StackObject *Slot = MovingFrames ? getOutgoingSlot(Op) : nullptr) {
    const Operation *Call = R.OutgoingCalls.lookup(Slot);
    if (!Call)
      return fail(Op, "access to the arguments of no call");
    if (!openFrame(Op, *Call))
      return false;
    if (R.CallFrames.lookup(Call)[2])
      return exportPush(Op);
  }
  // An invoke is the call between the labels of the call site.
  unsigned MCOpcode = Name.MCOpcode;
  std::pair<MCSymbol *, MCSymbol *> Labels;
  if (Name.Shape == ControlFlow::Invoke) {
    StringRef Call = Name.Name;
    const OperationName *Plain =
        Call.consume_back("_INVOKE") ? F.Tgt.lookupOperation(Call) : nullptr;
    Labels = R.InvokeLabels.lookup(&Op);
    if (!Plain || !Labels.first)
      return fail(Op, "invoke that the function did not have");
    MCOpcode = Plain->MCOpcode;
  }
  if (!MCOpcode)
    return fail(Op, "no instruction of LLVM");
  // An instruction with a register that its operand does not admit, as a VEX
  // one with xmm16, has an EVEX form of the same operands or none.
  if (!admitsRegisters(Op)) {
    const OperationName *Evex = getX86EvexForm(
        static_cast<const X86Target &>(F.Tgt), Name, MF.getSubtarget());
    if (!Evex || !Evex->MCOpcode)
      return fail(Op, "register that the instruction does not admit");
    MCOpcode = Evex->MCOpcode;
  }
  const MCInstrDesc &Desc = TII.get(MCOpcode);
  DebugLoc DL = R.Locations.lookup(&Op);
  if (Name.MCOpcode == X86::JCC_1) {
    unsigned CC = Op.Props[Name.findSpec(OperandSpec::ConditionCode)->Field]
                      .ConditionCode;
    unsigned Tested = CC & 0xF;
    MachineBasicBlock *Taken = Blocks.lookup(Op.Parent->Outs[0]->Dest);
    MachineBasicBlock *Other = Blocks.lookup(Op.Parent->Outs[1]->Dest);
    auto Jump = [&](MachineBasicBlock *Dest, unsigned Condition) {
      BuildMI(MBB, DL, Desc).addMBB(Dest).addImm(Condition);
    };
    // A condition that tests the parity flag besides is two jumps: for
    // "unordered or", both to the taken block, and for "ordered and", both
    // past it.
    if (!(CC & X86Cond::FloatParity)) {
      Jump(Taken, Tested);
    } else if (Tested & X86Cond::Negated) {
      Jump(Taken, Tested);
      Jump(Taken, X86Cond::Parity);
    } else {
      Jump(Other, Tested ^ X86Cond::Negated);
      Jump(Other, X86Cond::Parity);
      std::swap(Taken, Other);
    }
    BuildMI(MBB, DL, TII.get(X86::JMP_1)).addMBB(Other);
    return true;
  }
  bool IsCall = Name.hasTrait(Trait::Call);
  // A tail call is the pseudo that the epilogue goes in front of.
  unsigned Opcode = MCOpcode;
  if (Opcode == X86::TAILJMPd64)
    Opcode = X86::TCRETURNdi64;
  else if (Opcode == X86::TAILJMPr64)
    Opcode = X86::TCRETURNri64;
  else if (Opcode == X86::TAILJMPm64)
    Opcode = X86::TCRETURNmi64;
  bool IsTailCall = Opcode != MCOpcode;
  std::array<int64_t, 5> CallFrame = R.CallFrames.lookup(&Op);
  if (Labels.first)
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(Labels.first);
  if (IsCall && !openFrame(Op, Op))
    return false;
  if (IsCall && Unpushed)
    return fail(Op, "call in front of the pushes of its arguments");
  MachineInstrBuilder MIB = BuildMI(MBB, DL, TII.get(Opcode));
  Debug.setOrigin(*MIB, Op);

  // The explicit operands, in the order of the instruction's.
  unsigned NumOperands = Desc.getNumOperands();
  SmallVector<const OperandSpec *, 8> Specs(NumOperands, nullptr);
  for (const OperandSpec &Spec : Name.Specs)
    if (Spec.MCOperand >= 0)
      Specs[Spec.MCOperand] = &Spec;
  for (unsigned I = 0; I != NumOperands; ++I) {
    const OperandSpec *Spec = Specs[I];
    if (!Spec)
      return fail(Op, "operand " + Twine(I) + " of the instruction");
    switch (Spec->Kind) {
    case OperandSpec::WriteRegister: {
      if (unsigned(Spec->Index) >= Op.Results.size())
        return fail(Op, "result left out");
      const Value &Result = *Op.Results[Spec->Index];
      MCRegister Reg = getResultRegister(Result);
      if (!Reg)
        return fail(Op, "result without a register");
      // A stack pointer is live to the return.
      MIB.addReg(Reg, RegState::Define | getDeadRegState(!Result.hasUses() &&
                                                         Reg != X86::RSP));
      break;
    }
    case OperandSpec::ReadRegister: {
      bool Undef;
      MCRegister Reg = getOperandRegister(Op, *Op.Operands[Spec->Index], Undef);
      if (!Reg)
        return false;
      MIB.addReg(Reg, getUndefRegState(Undef));
      break;
    }
    case OperandSpec::Address:
      if (!addAddress(Op, MIB, Op.Props[Spec->Field].Address))
        return false;
      I += X86::AddrNumOperands - 1;
      break;
    case OperandSpec::Immediate: {
      const Property &P = Op.Props[Spec->Field];
      if (!P.IsAddress)
        MIB.addImm(P.Int);
      else if (!addSymbol(Op, MIB, P.Address.Address))
        return false;
      break;
    }
    case OperandSpec::ConditionCode: {
      unsigned CC = Op.Props[Spec->Field].ConditionCode;
      if (CC & X86Cond::FloatParity)
        return fail(Op, "condition that tests the parity flag besides");
      MIB.addImm(CC & 0xF);
      break;
    }
    case OperandSpec::CallTarget:
      if (!addSymbol(Op, MIB, Op.Props[Spec->Field].Address.Address))
        return false;
      break;
    case OperandSpec::BranchTarget:
      MIB.addMBB(Blocks.lookup(Op.Parent->Outs[0]->Dest));
      break;
    default:
      return fail(Op, "operand of this kind");
    }
  }

  completeDefs(MIB, Op);
  // No argument in memory to remove.
  if (IsTailCall)
    MIB.addImm(0);
  if ((IsCall || IsTailCall) && !completeCall(MIB, Op))
    return false;
  // The expansion of va_start's stores reads these explicit operands.
  if (Opcode == X86::VASTART_SAVE_XMM_REGS) {
    MIB.addImm(MF.getInfo<X86MachineFunctionInfo>()->getVarArgsFPOffset());
    for (const Operand *O : Op.Operands)
      if (O->C.Kind == Constraint::FixedReg)
        MIB.addReg(Regs.getValueRegister(O->C.Reg, O->C.SubReg));
  }
  addMemRefs(Op, *MIB);
  Debug.numberResults(Op, *MIB);
  if (IsCall) {
    BuildMI(MBB, DL, TII.get(X86::ADJCALLSTACKUP64))
        .addImm(CallFrame[3])
        .addImm(CallFrame[4]);
    FramedCall = nullptr;
  }
  if (Labels.second)
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(Labels.second);

  switch (Name.Shape) {
  case ControlFlow::None:
  case ControlFlow::Jump:
  case ControlFlow::NoReturn:
    break;
  case ControlFlow::Indirect:
    if (!JumpTables.count(Op.Parent))
      return fail(Op, "jump without a jump table");
    break;
  case ControlFlow::Invoke:
    BuildMI(MBB, DL, TII.get(X86::JMP_1))
        .addMBB(Blocks.lookup(Op.Parent->Outs[0]->Dest));
    break;
  case ControlFlow::Exit:
    if (IsTailCall)
      break;
    if (Opcode != X86::RET)
      return fail(Op, "return of this kind");
    addReturnRegisters(MIB, Op);
    break;
  default:
    return fail(Op, "control flow of this kind");
  }
  return true;
}

// Where the instruction is one whose false dependency on a register that it
// reads undef a pass behind breaks, that pass zeroes the register unless it
// is live. Such a read takes a register that another operand reads, or one
// that holds nothing in front of the instruction, its own result first.
bool Exporter::placeUndefReads(ArrayRef<MachineBasicBlock *> New) {
  const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  auto WantsClearance = [&](const MachineInstr &MI, unsigned I) {
    const MachineOperand &MO = MI.getOperand(I);
    return MO.isReg() && MO.isUse() && MO.isUndef() && !MO.isTied() &&
           MO.getReg().isPhysical() && TII.getUndefRegClearance(MI, I);
  };
  LiveRegUnits Live(TRI);
  for (MachineBasicBlock *NewMBB : New) {
    if (none_of(*NewMBB, [&](const MachineInstr &MI) {
          return any_of(seq(MI.getNumExplicitOperands()),
                        [&](unsigned I) { return WantsClearance(MI, I); });
        }))
      continue;
    Live.init(TRI);
    Live.addLiveOuts(*NewMBB);
    for (MachineInstr &MI : reverse(*NewMBB)) {
      Live.stepBackward(MI);
      auto IsFree = [&](MCRegister Reg) {
        if (!Live.available(Reg) || MRI.isReserved(Reg))
          return false;
        // Nothing saves a register of the caller for it.
        for (const MCPhysReg *Saved = MRI.getCalleeSavedRegs(); *Saved; ++Saved)
          if (TRI.regsOverlap(Reg, *Saved))
            return false;
        return true;
      };
      for (unsigned I = 0, E = MI.getNumExplicitOperands(); I != E; ++I) {
        MachineOperand &MO = MI.getOperand(I);
        if (!WantsClearance(MI, I) || Live.available(MO.getReg()))
          continue;
        const TargetRegisterClass *RC = TII.getRegClass(MI.getDesc(), I);
        if (!RC)
          continue;
        MCRegister Reg;
        for (const MachineOperand &Other : MI.explicit_uses())
          if (Other.isReg() && !Other.isUndef() && Other.getReg() &&
              RC->contains(Other.getReg()))
            Reg = Other.getReg();
        for (const MachineOperand &Def : MI.defs())
          if (!Reg && Def.isReg() && RC->contains(Def.getReg()) &&
              IsFree(Def.getReg()))
            Reg = Def.getReg();
        for (MCRegister Member : *RC)
          if (!Reg && IsFree(Member))
            Reg = Member;
        if (!Reg) {
          Problem = (TII.getName(MI.getOpcode()) +
                     ": no free register for an operand that nothing defines")
                        .str();
          return false;
        }
        MO.setReg(Reg);
      }
    }
  }
  return true;
}

// The setup of a call frame in front of the first access to the arguments
// clobbers the flags where it moves the stack pointer: where flags live across
// it, it goes in front of their definition, past nothing that reads or writes
// the stack pointer.
bool Exporter::placeFrameSetups(ArrayRef<MachineBasicBlock *> New) {
  if (!MovingFrames)
    return true;
  const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();
  LiveRegUnits Live(TRI);
  for (MachineBasicBlock *NewMBB : New) {
    Live.init(TRI);
    Live.addLiveOuts(*NewMBB);
    SmallVector<MachineInstr *, 2> Setups;
    for (MachineInstr &MI : reverse(*NewMBB)) {
      if (MI.getOpcode() == X86::ADJCALLSTACKDOWN64 &&
          !Live.available(X86::EFLAGS))
        Setups.push_back(&MI);
      Live.stepBackward(MI);
    }
    for (MachineInstr *Setup : Setups) {
      MachineBasicBlock::iterator I = Setup->getIterator();
      do {
        if (I == NewMBB->begin() || std::prev(I)->isCall() ||
            std::prev(I)->isLabel() || TII.isFrameInstr(*std::prev(I)) ||
            std::prev(I)->readsRegister(X86::RSP, &TRI) ||
            std::prev(I)->modifiesRegister(X86::RSP, &TRI)) {
          Problem = "flags live across the setup of a call frame";
          return false;
        }
        --I;
      } while (!I->modifiesRegister(X86::EFLAGS, &TRI) ||
               I->readsRegister(X86::EFLAGS, &TRI));
      NewMBB->splice(I, NewMBB, Setup);
    }
  }
  return true;
}

// A copy right in front of an addition or a small left shift that overwrites
// it in place, with the flags unread, is one LEA from the copy's source. A
// scale without a base takes a longer encoding.
void Exporter::foldCopiesIntoLeas(ArrayRef<MachineBasicBlock *> New) {
  bool ForSize = MF.getFunction().hasOptSize();
  for (MachineBasicBlock *NewMBB : New) {
    for (MachineInstr &MI : make_early_inc_range(*NewMBB)) {
      unsigned Opcode = MI.getOpcode();
      bool Is64 = Opcode == X86::ADD64ri32 || Opcode == X86::ADD64rr ||
                  Opcode == X86::INC64r || Opcode == X86::DEC64r ||
                  Opcode == X86::SHL64ri;
      bool Is32 = Opcode == X86::ADD32ri || Opcode == X86::ADD32rr ||
                  Opcode == X86::INC32r || Opcode == X86::DEC32r ||
                  Opcode == X86::SHL32ri;
      MachineInstr *Copy = MI.getPrevNode();
      if ((!Is64 && !Is32) || !Copy)
        continue;
      // A copy of the whole register serves the low half as well.
      if ((Copy->getOpcode() != X86::MOV64rr &&
           (Is64 || Copy->getOpcode() != X86::MOV32rr)) ||
          getX86SubSuperRegister(Copy->getOperand(0).getReg(), 64) !=
              getX86SubSuperRegister(MI.getOperand(0).getReg(), 64) ||
          !MI.registerDefIsDead(X86::EFLAGS, /*TRI=*/nullptr))
        continue;
      const MachineOperand &Dest = MI.getOperand(0);
      const MachineOperand &Source = Copy->getOperand(1);
      const MachineOperand *Index = nullptr;
      int64_t Disp = 0;
      unsigned Shift = 0;
      if (Opcode == X86::SHL64ri || Opcode == X86::SHL32ri) {
        Shift = MI.getOperand(2).getImm();
        // The stack pointer cannot be scaled.
        if (ForSize || Shift < 1 || Shift > 3 || Source.getReg() == X86::RSP ||
            Source.getReg() == X86::ESP)
          continue;
      } else if (Opcode == X86::INC64r || Opcode == X86::INC32r)
        Disp = 1;
      else if (Opcode == X86::DEC64r || Opcode == X86::DEC32r)
        Disp = -1;
      else if (MI.getOperand(2).isReg() &&
               MI.getOperand(2).getReg() != Dest.getReg())
        Index = &MI.getOperand(2);
      else if (MI.getOperand(2).isImm() && isInt<32>(MI.getOperand(2).getImm()))
        Disp = MI.getOperand(2).getImm();
      else
        continue;
      MCRegister From = getX86SubSuperRegister(Source.getReg(), 64);
      MachineInstr *Lea =
          BuildMI(*NewMBB, MI, MI.getDebugLoc(),
                  TII.get(Is64 ? X86::LEA64r : X86::LEA64_32r))
              .addReg(Dest.getReg(),
                      RegState::Define | getDeadRegState(Dest.isDead()))
              .addReg(Shift > 1 ? MCRegister() : From,
                      getUndefRegState(Shift <= 1 && Source.isUndef()))
              .addImm(Shift > 1 ? 1 << Shift : 1)
              .addReg(Shift   ? From
                      : Index ? getX86SubSuperRegister(Index->getReg(), 64)
                              : MCRegister(),
                      getUndefRegState(Shift ? Source.isUndef()
                                             : Index && Index->isUndef()))
              .addImm(Disp)
              .addReg(MCRegister());
      // The result is operand 0 of both.
      Debug.replaceInstr(MI, *Lea);
      Debug.forgetInstr(*Copy);
      Copy->eraseFromParent();
      MI.eraseFromParent();
    }
  }
}

// Each block that jumps through a table got one of its own, for the moves on
// its edges. Lead the entries past the edges that have none, and share the
// tables that become equal: an interpreter may jump behind every opcode.
void Exporter::mergeJumpTables() {
  if (JumpTables.size() < 2)
    return;
  MachineJumpTableInfo &Tables = *MF.getJumpTableInfo();
  std::map<std::vector<MachineBasicBlock *>, unsigned> First;
  DenseMap<unsigned, unsigned> Merged;
  for (const Block *B : F.Blocks) {
    auto It = JumpTables.find(B);
    if (It == JumpTables.end())
      continue;
    unsigned Table = It->second;
    MachineBasicBlock &Source = *Blocks.lookup(B);
    SmallVector<MachineBasicBlock *, 8> Successors(Source.successors());
    for (MachineBasicBlock *Edge : Successors) {
      if (Edge->pred_size() != 1 || Edge->isEHPad() || Edge->size() != 1 ||
          Edge->front().getOpcode() != X86::JMP_1)
        continue;
      MachineBasicBlock *Dest = Edge->front().getOperand(0).getMBB();
      Source.replaceSuccessor(Edge, Dest);
      Tables.ReplaceMBBInJumpTable(Table, Edge, Dest);
      Edge->removeSuccessor(Dest);
      MF.erase(Edge);
    }
    auto [Same, IsNew] =
        First.try_emplace(Tables.getJumpTables()[Table].MBBs, Table);
    if (IsNew)
      continue;
    Merged[Table] = Same->second;
    Tables.RemoveJumpTable(Table);
  }
  if (Merged.empty())
    return;
  for (MachineBasicBlock &Block : MF)
    for (MachineInstr &MI : Block)
      for (MachineOperand &MO : MI.operands())
        if (MO.isJTI())
          if (auto It = Merged.find(MO.getIndex()); It != Merged.end())
            MO.setIndex(It->second);
}

// The entries of a jump table follow its block's edges, which may lead to
// other blocks than they did.
void Exporter::startBlocks() {
  for (const Block *B : F.Blocks) {
    if (!B->Props.HasJumpTable)
      continue;
    std::vector<MachineBasicBlock *> Dests;
    for (unsigned Edge : B->Props.JumpTable)
      Dests.push_back(Blocks.lookup(B->Outs[Edge]->Dest));
    JumpTables[B] = MF.getJumpTableInfo()->createJumpTableIndex(Dests);
  }
}

bool Exporter::finishBlocks(ArrayRef<MachineBasicBlock *> New) {
  if (FramedCall)
    return fail(*FramedCall, "frame of a call across blocks");
  foldCopiesIntoLeas(New);
  computeLiveIns(New);
  return placeUndefReads(New) && placeFrameSetups(New);
}

void Exporter::abandon() {
  for (auto [B, Table] : JumpTables)
    MF.getJumpTableInfo()->RemoveJumpTable(Table);
}

void Exporter::exportJumpTables() {
  for (auto [B, Table] : R.JumpTables)
    MF.getJumpTableInfo()->RemoveJumpTable(Table);
  mergeJumpTables();
}
} // namespace llvm::lindwurm

std::string lindwurm::exportX86MachineFunction(X86ImportedFunction &Imported,
                                               MachineFunction &MF) {
  return Exporter(Imported, MF).run();
}
