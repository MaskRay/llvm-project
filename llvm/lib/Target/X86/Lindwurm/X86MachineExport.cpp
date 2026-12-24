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
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/MC/MCContext.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define DEBUG_TYPE "x86-lindwurm"

STATISTIC(NumDebugKept, "Number of debug instructions kept");
STATISTIC(NumDebugPhis, "Number of DBG_PHIs made of PHIs");
STATISTIC(NumRefsDropped,
          "Number of instruction references made undef: no definition left");
STATISTIC(NumSuperseded, "Number of debug values dropped: another of the "
                         "variable follows at the same place");
STATISTIC(NumRefsOvertaken, "Number of instruction references made undef: "
                            "defined behind the next location of the variable");
STATISTIC(NumLocationsDropped,
          "Number of register locations of debug values made undef or of "
          "DBG_PHIs dropped");

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Exporter {
  X86ImportedFunction &R;
  MIFunction &F;
  MachineFunction &MF;
  const RegisterTable &Regs;
  const TargetInstrInfo &TII;
  MachineFrameInfo &MFI;
  std::string Problem;

  DenseMap<const Block *, MachineBasicBlock *> Blocks;
  DenseMap<const StackObject *, int> FrameIndices;
  SmallVector<int, 8> NewFrameIndices;
  // The jump table made anew for each block that jumps through one.
  DenseMap<const Block *, unsigned> JumpTables;
  // The label of each landing pad: that of the entry of getLandingPads() for
  // the first one that stands in for it, a new one for the others.
  DenseMap<const Block *, MCSymbol *> PadLabels;
  SmallDenseSet<unsigned, 4> LabeledPads;
  // The landing pads that are the block they jump to, which only they enter.
  SmallPtrSet<const Block *, 8> BarePads;
  MachineBasicBlock *MBB = nullptr;
  // Where the stack pointer moves for the arguments of calls, the frame of a
  // call is open from the first access to its arguments in memory on: the
  // call whose frame is open, and the bytes that its pushes have yet to store.
  bool MovingFrames;
  const Operation *FramedCall = nullptr;
  int64_t Unpushed = 0;
  // The operation of each instruction, if debug instructions have to find
  // their places among them; the number and operand of the definition of each
  // value that they refer to; and the calls with what they carry over.
  DenseMap<const MachineInstr *, const Operation *> Origins;
  DenseMap<const Value *, std::pair<unsigned, unsigned>> Numbers, NumberedDefs;
  SmallVector<std::pair<const MachineInstr *, MachineInstr *>, 8> Calls;

  void setOrigin(const MachineInstr *MI, const Operation &Op) {
    if (!R.DebugOrder.empty())
      Origins[MI] = &Op;
  }
  bool fail(const Operation &Op, const Twine &Why) {
    if (Problem.empty())
      Problem = (Op.Name->Name + ": " + Why).str();
    return false;
  }

  int getFrameIndex(const StackObject &Slot);
  void addMemRefs(const Operation &Op, MachineInstr &MI);
  // The register that O reads, 0 with a problem noted. Undef says that it
  // reads bits nobody chose.
  MCRegister getOperandRegister(const Operation &Op, const Operand &O,
                                bool &Undef);
  static MCRegister getResultRegister(const RegisterTable &Regs,
                                      const Value &V) {
    return Regs.getValueRegister(V.Type.Reg, V.Type.SubReg);
  }
  // A result in the low 8 or 16 bits of a register leaves the rest as it
  // was, and a reader of more of the register reads that: the instruction
  // defines all of it, as far as liveness goes.
  static void addWholeRegister(MachineInstrBuilder &MIB, const Value &Result) {
    if (Result.Type.isRegister() &&
        (Result.Type.SubReg == X86::sub_8bit ||
         Result.Type.SubReg == X86::sub_16bit) &&
        Result.Type.Reg)
      MIB.addReg(Result.Type.Reg,
                 RegState::ImplicitDefine | getDeadRegState(!Result.hasUses()));
  }
  bool addSymbol(const Operation &Op, MachineInstrBuilder &MIB,
                 const ConstantAddress &Address);
  bool addAddress(const Operation &Op, MachineInstrBuilder &MIB,
                  const AddressMode &Mode);
  void defineArbitraryArguments(const BlockEdge &Edge);
  bool openFrame(const Operation &Op, const Operation &Call);
  bool exportPush(const Operation &Op);
  bool admitsRegisters(const Operation &Op);
  void numberResults(const Operation &Op, MachineInstr &MI);
  bool exportOperation(const Operation &Op);
  bool exportBlock(const Block &B);
  bool placeUndefReads(ArrayRef<MachineBasicBlock *> New);
  bool placeFrameSetups(ArrayRef<MachineBasicBlock *> New);
  void foldCopiesIntoLeas(ArrayRef<MachineBasicBlock *> New);
  void mergeJumpTables();
  void exportDebug();
  void dropSupersededValues();
  void dropOvertakenReferences();

public:
  Exporter(X86ImportedFunction &R, MachineFunction &MF)
      : R(R), F(*R.F), MF(MF), Regs(F.Tgt.getRegisters()),
        TII(*MF.getSubtarget().getInstrInfo()), MFI(MF.getFrameInfo()),
        FrameIndices(R.FrameIndices),
        MovingFrames(
            !MF.getSubtarget().getFrameLowering()->hasReservedCallFrame(MF)) {}
  std::string run();
};
} // namespace

// Whether V is bits nobody chose that no register holds.
static bool isUnheldArbitrary(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name == &GenericOp::Arbitrary && !V.Type.assignedReg();
}

int Exporter::getFrameIndex(const StackObject &Slot) {
  auto [It, New] = FrameIndices.try_emplace(&Slot);
  if (New) {
    It->second = MFI.CreateSpillStackObject(Slot.Size, Align(Slot.Alignment));
    NewFrameIndices.push_back(It->second);
  }
  return It->second;
}

MCRegister Exporter::getOperandRegister(const Operation &Op, const Operand &O,
                                        bool &Undef) {
  const Value &V = *O.get();
  Undef = isUnheldArbitrary(V);
  unsigned Reg = V.Type.assignedReg();
  if (Undef) {
    // Any register does. A tied operand has that of its result.
    if (O.C.Kind == Constraint::RegClass && O.C.TiedTo >= 0)
      return getResultRegister(Regs, *Op.Results[O.C.TiedTo]);
    Reg = O.C.Kind == Constraint::FixedReg ? O.C.Reg
                                           : Regs.getMembers(O.C.Class)[0];
  }
  Reg = Regs.getValueRegister(Reg, O.C.SubReg);
  if (Reg && O.C.Kind == Constraint::RegClass && O.C.OuterClass != NoClass)
    Reg = Regs.getOuterRegister(Reg, O.C.OuterClass);
  if (!Reg)
    fail(Op, "operand " + Twine(O.Number) + " without a register");
  return Reg;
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

// The registers of the arguments that Edge passes such bits hold something
// from here on, as far as liveness goes.
void Exporter::defineArbitraryArguments(const BlockEdge &Edge) {
  for (unsigned I = 0, E = Edge.Operands.size(); I != E; ++I) {
    const Value &Argument = *Edge.Dest->Arguments[I];
    if (!isUnheldArbitrary(*Edge.Operands[I]->get()))
      continue;
    if (MCRegister Reg = Argument.Type.assignedReg())
      BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::IMPLICIT_DEF), Reg);
  }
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
  if (FramedCall == &Call)
    return true;
  if (FramedCall)
    return fail(Op,
                "access to the arguments of a call in the frame of another");
  FramedCall = &Call;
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
    setOrigin(BuildMI(MBB, DL, TII.get(X86::PUSH64r))
                  .addReg(Reg, getUndefRegState(Undef)),
              Op);
  } else {
    MachineInstrBuilder MIB = BuildMI(MBB, DL, TII.get(X86::PUSH64i32));
    setOrigin(MIB, Op);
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
      Reg = getResultRegister(Regs, *Op.Results[Spec.Index]);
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

// Number the definitions of the values of Op that debug instructions refer
// to: with the number of the instruction that Op was made of where each is the
// same operand of MI as of that instruction, else with a new one.
void Exporter::numberResults(const Operation &Op, MachineInstr &MI) {
  SmallVector<std::pair<const Value *, unsigned>, 2> Defs;
  unsigned Number = 0;
  bool Same = true;
  for (const Value *Result : Op.Results) {
    auto It = Numbers.find(Result);
    MCRegister Reg = getResultRegister(Regs, *Result);
    if (It == Numbers.end() || !Reg)
      continue;
    for (const MachineOperand &MO : MI.all_defs()) {
      if (MO.getReg() != Reg)
        continue;
      Defs.push_back({Result, MO.getOperandNo()});
      Same &= It->second.second == MO.getOperandNo() &&
              (!Number || Number == It->second.first);
      Number = It->second.first;
      break;
    }
  }
  if (Defs.empty())
    return;
  if (Same)
    MI.setDebugInstrNum(Number);
  for (auto [Result, Index] : Defs)
    NumberedDefs[Result] = {MI.getDebugInstrNum(), Index};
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
    setOrigin(BuildMI(MBB, R.Locations.lookup(&Op), TII.get(X86::SETCCr), Reg)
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
    const OperationName *Plain = Call.consume_back("_INVOKE")
                                     ? F.Tgt.lookupOperation(Call)
                                     : nullptr;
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
  setOrigin(MIB, Op);

  // The explicit operands, in the order of the instruction's.
  unsigned NumOperands = Desc.getNumOperands();
  SmallVector<const OperandSpec *, 8> Specs(NumOperands, nullptr);
  for (const OperandSpec &Spec : Name.Specs)
    if (Spec.MCOperand >= 0)
      Specs[Spec.MCOperand] = &Spec;
  SmallVector<const Value *, 2> DefinedWhole;
  for (unsigned I = 0; I != NumOperands; ++I) {
    const OperandSpec *Spec = Specs[I];
    if (!Spec)
      return fail(Op, "operand " + Twine(I) + " of the instruction");
    switch (Spec->Kind) {
    case OperandSpec::WriteRegister: {
      if (unsigned(Spec->Index) >= Op.Results.size())
        return fail(Op, "result left out");
      const Value &Result = *Op.Results[Spec->Index];
      MCRegister Reg = getResultRegister(Regs, Result);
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

  // The fixed registers that the opcode names are operands already; mark
  // those that hold nothing read.
  for (const OperandSpec &Spec : Name.Specs) {
    if (Spec.Kind != OperandSpec::WriteRegister ||
        unsigned(Spec.Index) >= Op.Results.size())
      continue;
    const Value &Result = *Op.Results[Spec.Index];
    if (Spec.IsFixedReg && !Result.hasUses())
      if (MachineOperand *MO = MIB->findRegisterDefOperand(Spec.RegOrClass,
                                                           /*TRI=*/nullptr))
        MO->setIsDead();
    DefinedWhole.push_back(&Result);
  }

  if (IsCall || IsTailCall) {
    const uint32_t *Mask = R.CallMasks.lookup(&Op);
    if (!Mask)
      return fail(Op, "call that the function did not have");
    // No argument in memory to remove.
    if (IsTailCall)
      MIB.addImm(0);
    MIB.addRegMask(Mask);
    if (const MachineInstr *Call = R.Calls.lookup(&Op)) {
      MIB->cloneInstrSymbols(MF, *Call);
      MIB->setCFIType(MF, Call->getCFIType());
      Calls.push_back({Call, MIB});
    }
    // The registers of the arguments and, where the call returns here, of
    // the results.
    for (const Operand *O : Op.Operands)
      if (O->C.Kind == Constraint::FixedReg)
        MIB.addReg(Regs.getValueRegister(O->C.Reg, O->C.SubReg),
                   RegState::Implicit);
    if (IsCall) {
      for (const Value *Result : Op.Results)
        if (Result->Type.Kind == Constraint::FixedReg) {
          MIB.addReg(getResultRegister(Regs, *Result),
                     RegState::ImplicitDefine |
                         getDeadRegState(!Result->hasUses()));
          addWholeRegister(MIB, *Result);
        }
    }
  }
  // The expansion of va_start's stores reads these explicit operands.
  if (Opcode == X86::VASTART_SAVE_XMM_REGS) {
    MIB.addImm(MF.getInfo<X86MachineFunctionInfo>()->getVarArgsFPOffset());
    for (const Operand *O : Op.Operands)
      if (O->C.Kind == Constraint::FixedReg)
        MIB.addReg(Regs.getValueRegister(O->C.Reg, O->C.SubReg));
  }
  for (const Value *Result : DefinedWhole)
    addWholeRegister(MIB, *Result);
  addMemRefs(Op, *MIB);
  numberResults(Op, *MIB);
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
    // After the state, in the order of the exit's arguments.
    for (unsigned I = 0, E = R.ReturnRegs.size(); I != E; ++I)
      MIB.addReg(R.ReturnRegs[I],
                 RegState::Implicit |
                     getUndefRegState(isUnheldArbitrary(
                         *Op.Parent->Outs[0]->Operands[I + 1]->get())));
    break;
  default:
    return fail(Op, "control flow of this kind");
  }
  return true;
}

bool Exporter::exportBlock(const Block &B) {
  MBB = Blocks.lookup(&B);
  // A landing pad, or the block of the bare ones in front of it.
  SmallVector<const Block *, 4> Pads;
  if (B.Props.LandingPad)
    Pads.push_back(&B);
  else if (!B.Ins.empty() && BarePads.contains(B.Ins[0]->Source))
    for (const BlockEdge *In : B.Ins)
      Pads.push_back(In->Source);
  if (!Pads.empty()) {
    auto It = R.LandingPads.find(Pads[0]);
    if (It == R.LandingPads.end()) {
      Problem = "landing pad ^" + Pads[0]->Name.str() +
                " that the function did not have";
      return false;
    }
    assert(all_of(Pads,
                  [&](const Block *Pad) {
                    return R.LandingPads.lookup(Pad) == It->second;
                  }) &&
           "bare landing pads of one block stand for different landing pads");
    MCSymbol *Label = LabeledPads.insert(It->second).second
                          ? MF.getLandingPads()[It->second].LandingPadLabel
                          : MF.getContext().createTempSymbol();
    for (const Block *Pad : Pads)
      PadLabels[Pad] = Label;
    MBB->setIsEHPad();
    BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::EH_LABEL)).addSym(Label);
  }
  // No edge is critical: the arguments of one are defined behind it where it
  // is the only one in, and in front of it where it is the only one out. The
  // unwinder sets those of a landing pad.
  if (B.Ins.size() == 1 && !B.Props.LandingPad)
    defineArbitraryArguments(*B.Ins[0]);
  for (const Operation *Op : B.Operations) {
    if (Op->hasTrait(Trait::Terminator) && B.Outs.size() == 1 &&
        B.Outs[0]->Dest->Ins.size() > 1)
      defineArbitraryArguments(*B.Outs[0]);
    if (!exportOperation(*Op))
      return false;
  }
  if (FramedCall) {
    Problem = "frame of a call across blocks";
    return false;
  }
  SmallPtrSet<const Block *, 2> Seen;
  for (unsigned I = 0, E = B.Outs.size(); I != E; ++I) {
    const Block *Dest = B.Outs[I]->Dest;
    if (Dest == &F.getExit())
      continue;
    if (!Seen.insert(Dest).second) {
      Problem = "two edges from " + B.Name.str() + " to one block";
      return false;
    }
    if (B.Props.HasProbabilities && I < B.Props.Probabilities.size())
      MBB->addSuccessor(Blocks.lookup(Dest),
                        BranchProbability::getRaw(B.Props.Probabilities[I]));
    else
      MBB->addSuccessorWithoutProb(Blocks.lookup(Dest));
  }
  return true;
}

// Computes the registers live into the blocks. Walks them last to first, as
// liveness flows, and returns only to those with a successor that changed.
static void computeLiveIns(ArrayRef<MachineBasicBlock *> New) {
  SmallPtrSet<const MachineBasicBlock *, 16> Pending(llvm::from_range, New);
  bool Changed;
  do {
    Changed = false;
    for (MachineBasicBlock *MBB : reverse(New))
      if (Pending.erase(MBB) && recomputeLiveIns(*MBB)) {
        Pending.insert_range(MBB->predecessors());
        Changed = true;
      }
  } while (Changed);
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
      Lea->setDebugInstrNum(MI.peekDebugInstrNum());
      if (const Operation *Op = Origins.lookup(&MI))
        setOrigin(Lea, *Op);
      Origins.erase(&MI);
      Origins.erase(Copy);
      Copy->eraseFromParent();
      MI.eraseFromParent();
    }
  }
}

// Each debug instruction goes behind the instruction of the last effect in
// front of it in its block, whose order the schedule keeps, else behind the
// labels at the block start; in front of the terminators and never in front
// of the debug instruction before it. A definition behind it in the block is
// a use before the definition, which starts the location there. A reference
// to a value that no instruction defines any more becomes undef; a PHI that
// one refers to is a DBG_PHI of the register that its block argument is in.
void Exporter::exportDebug() {
  using Pair = std::pair<unsigned, unsigned>;
  DenseSet<Pair> Defined;
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *Dest = Blocks.lookup(B);
    for (const Value *Argument : B->Arguments) {
      auto It = Numbers.find(Argument);
      MCRegister Reg = getResultRegister(Regs, *Argument);
      if (It == Numbers.end() || !Dest || !Reg || !Argument->hasUses())
        continue;
      BuildMI(*Dest, Dest->SkipPHIsLabelsAndDebug(Dest->begin()), DebugLoc(),
              TII.get(TargetOpcode::DBG_PHI))
          .addReg(Reg)
          .addImm(It->second.first);
      Defined.insert(It->second);
      ++NumDebugPhis;
    }
  }
  SmallVector<MachineFunction::DebugSubstitution, 8> Added;
  for (auto [Number, V] : R.NumberedValues) {
    auto It = NumberedDefs.find(V);
    if (It == NumberedDefs.end())
      continue;
    Defined.insert(Number);
    if (It->second != Number)
      Added.push_back({Number, It->second, 0});
  }
  for (const X86ImportedFunction::DebugEntry &E : R.DebugOrder)
    if (E.Debug && E.Debug->isDebugPHI() && !E.Undef)
      Defined.insert({E.Debug->getOperand(1).getImm(), 0});
  DenseMap<Pair, Pair> Substitutions;
  for (const MachineFunction::DebugSubstitution &S : MF.DebugValueSubstitutions)
    Substitutions[S.Src] = S.Dest;
  auto IsDefined = [&](Pair P) {
    for (auto It = Substitutions.find(P); It != Substitutions.end();
         It = Substitutions.find(P))
      P = It->second;
    return Defined.contains(P);
  };

  DenseMap<const Operation *, const MachineInstr *> Placed;
  for (auto [MI, Op] : Origins)
    Placed[Op] = MI;
  const Block *B = nullptr;
  SmallVector<MachineInstr *, 32> Instrs;
  DenseMap<const MachineInstr *, unsigned> Order;
  // Indices into Instrs: the first that a debug instruction may go in front
  // of, the first terminator, behind the last effect, the last place.
  unsigned Start = 0, End = 0, Behind = 0, Last = 0;
  for (const X86ImportedFunction::DebugEntry &E : R.DebugOrder) {
    if (E.B != B) {
      B = E.B;
      MBB = Blocks.lookup(B);
      Instrs.clear();
      Order.clear();
      for (MachineInstr &MI : *MBB)
        if (!MI.isDebugInstr()) {
          Order[&MI] = Instrs.size();
          Instrs.push_back(&MI);
        }
      Start = 0;
      while (Start != Instrs.size() && Instrs[Start]->isLabel())
        ++Start;
      Behind = Last = Start;
      auto Terminator = MBB->getFirstTerminator();
      End = Terminator == MBB->end() ? Instrs.size() : Order[&*Terminator];
    }
    if (E.Op) {
      if (const MachineInstr *MI = Placed.lookup(E.Op);
          MI && MI->getParent() == MBB)
        Behind = std::max(Order[MI] + 1, Start);
      continue;
    }
    bool Undef = E.Undef;
    if (Undef && E.Debug->isDebugPHI()) {
      ++NumLocationsDropped;
      continue;
    }
    if (E.Debug->isDebugRef() &&
        any_of(E.Debug->debug_operands(), [&](const MachineOperand &MO) {
          return MO.isDbgInstrRef() && !IsDefined({MO.getInstrRefInstrIndex(),
                                                   MO.getInstrRefOpIndex()});
        })) {
      Undef = true;
      ++NumRefsDropped;
    } else if (Undef) {
      ++NumLocationsDropped;
    } else {
      ++NumDebugKept;
    }
    Last = std::min(std::max(Behind, Last), End);
    MachineInstr &Debug = *MF.CloneMachineInstr(E.Debug);
    MBB->insert(Last < Instrs.size() ? Instrs[Last]->getIterator() : MBB->end(),
                &Debug);
    if (!Undef)
      continue;
    if (Debug.isDebugRef())
      Debug.setDesc(TII.get(TargetOpcode::DBG_VALUE_LIST));
    for (MachineOperand &MO : Debug.debug_operands())
      if (MO.isReg() || MO.isDbgInstrRef())
        MO.ChangeToRegister(Register(), /*isDef=*/false, /*isImp=*/false,
                            /*isKill=*/false, /*isDead=*/false,
                            /*isUndef=*/false, /*isDebug=*/true);
  }
  erase_if(MF.DebugValueSubstitutions,
           [&](const MachineFunction::DebugSubstitution &S) {
             return !IsDefined(S.Src);
           });
  llvm::sort(Added);
  append_range(MF.DebugValueSubstitutions, Added);
  dropSupersededValues();
  dropOvertakenReferences();
}

// A debug value that another of its variable follows with nothing but debug
// instructions between has an empty range; LiveDebugVariables may emit the two
// at one slot index in the other order, so it is dropped.
void Exporter::dropSupersededValues() {
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *DebugMBB = Blocks.lookup(B);
    if (!DebugMBB || BarePads.contains(B))
      continue;
    DenseMap<DebugVariable, MachineInstr *> Last;
    for (MachineInstr &MI : make_early_inc_range(*DebugMBB)) {
      if (!MI.isDebugInstr()) {
        Last.clear();
        continue;
      }
      if (!MI.isDebugValueLike())
        continue;
      MachineInstr *&Previous =
          Last[{MI.getDebugVariable(), MI.getDebugExpression(),
                MI.getDebugLoc()->getInlinedAt()}];
      if (Previous) {
        Previous->eraseFromParent();
        ++NumSuperseded;
      }
      Previous = &MI;
    }
  }
}

// InstrRefBasedLDV starts the location of a reference to a value defined
// behind it in its block at the definition, also where a later debug
// instruction of the variable comes first: such a reference is made undef.
void Exporter::dropOvertakenReferences() {
  using Pair = std::pair<unsigned, unsigned>;
  DenseMap<Pair, Pair> Substitutions;
  for (const MachineFunction::DebugSubstitution &S : MF.DebugValueSubstitutions)
    Substitutions[S.Src] = S.Dest;
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *DebugMBB = Blocks.lookup(B);
    if (!DebugMBB || BarePads.contains(B))
      continue;
    DenseMap<unsigned, unsigned> Defined;
    SmallVector<MachineInstr *, 32> Instrs(make_pointer_range(*DebugMBB));
    for (unsigned I = 0, E = Instrs.size(); I != E; ++I)
      if (unsigned Number = Instrs[I]->peekDebugInstrNum())
        Defined[Number] = I;
    // The position of the next debug instruction of the same variable.
    DenseMap<DebugVariable, unsigned> Next;
    for (unsigned I = Instrs.size(); I--;) {
      MachineInstr &MI = *Instrs[I];
      if (!MI.isDebugValueLike())
        continue;
      DebugVariable Var(MI.getDebugVariable(), MI.getDebugExpression(),
                        MI.getDebugLoc()->getInlinedAt());
      auto [It, New] = Next.try_emplace(Var, I);
      unsigned Later = It->second;
      It->second = I;
      if (New || !MI.isDebugRef() ||
          none_of(MI.debug_operands(), [&](const MachineOperand &MO) {
            if (!MO.isDbgInstrRef())
              return false;
            Pair P(MO.getInstrRefInstrIndex(), MO.getInstrRefOpIndex());
            for (auto S = Substitutions.find(P); S != Substitutions.end();
                 S = Substitutions.find(P))
              P = S->second;
            return Defined.lookup(P.first) > Later;
          }))
        continue;
      ++NumRefsOvertaken;
      MI.setDesc(TII.get(TargetOpcode::DBG_VALUE_LIST));
      for (MachineOperand &MO : MI.debug_operands())
        if (MO.isDbgInstrRef())
          MO.ChangeToRegister(Register(), /*isDef=*/false, /*isImp=*/false,
                              /*isKill=*/false, /*isDead=*/false,
                              /*isUndef=*/false, /*isDebug=*/true);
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

std::string Exporter::run() {
  for (auto [Number, V] : R.NumberedValues)
    Numbers[V] = Number;
  unsigned NumberingCount = MF.DebugInstrNumberingCount;
  SmallVector<MachineBasicBlock *, 16> Old;
  for (MachineBasicBlock &OldMBB : MF)
    Old.push_back(&OldMBB);
  // Where only landing pads that hold nothing but their jump enter a block,
  // the calls unwind to that block.
  for (const Block *B : F.Blocks)
    if (!B->Ins.empty() && all_of(B->Ins, [](const BlockEdge *In) {
          return In->Source->Props.LandingPad &&
                 In->Source->Operations.size() == 1;
        }))
      for (const BlockEdge *In : B->Ins)
        BarePads.insert(In->Source);
  SmallVector<MachineBasicBlock *, 16> New;
  for (const Block *B : F.Blocks) {
    if (B == &F.getExit() || BarePads.contains(B))
      continue;
    MachineBasicBlock *NewMBB =
        MF.CreateMachineBasicBlock(R.BasicBlocks.lookup(B));
    MF.push_back(NewMBB);
    New.push_back(NewMBB);
    Blocks[B] = NewMBB;
  }
  for (const Block *Pad : BarePads)
    Blocks[Pad] = Blocks.lookup(Pad->Outs[0]->Dest);
  // The entries of a jump table follow its block's edges, which may lead to
  // other blocks than they did.
  MachineJumpTableInfo *Tables = MF.getJumpTableInfo();
  for (const Block *B : F.Blocks) {
    if (!B->Props.HasJumpTable)
      continue;
    std::vector<MachineBasicBlock *> Dests;
    for (unsigned Edge : B->Props.JumpTable)
      Dests.push_back(Blocks.lookup(B->Outs[Edge]->Dest));
    JumpTables[B] = Tables->createJumpTableIndex(Dests);
  }
  bool Done = all_of(F.Blocks, [&](const Block *B) {
    return B == &F.getExit() || BarePads.contains(B) || exportBlock(*B);
  });
  if (Done) {
    foldCopiesIntoLeas(New);
    computeLiveIns(New);
  }
  if (!Done || !placeUndefReads(New) || !placeFrameSetups(New)) {
    for (auto [B, Table] : JumpTables)
      Tables->RemoveJumpTable(Table);
    for (MachineBasicBlock *NewMBB : New)
      MF.erase(NewMBB);
    for (int FrameIndex : NewFrameIndices)
      MFI.RemoveStackObject(FrameIndex);
    MF.setDebugInstrNumberingCount(NumberingCount);
    return Problem;
  }
  exportDebug();
  for (auto [Original, Call] : Calls)
    if (Original->shouldUpdateAdditionalCallInfo())
      MF.copyAdditionalCallInfo(Original, Call);

  for (auto [B, Table] : R.JumpTables)
    Tables->RemoveJumpTable(Table);
  for (MachineBasicBlock *OldMBB : Old) {
    for (MachineInstr &MI : *OldMBB)
      if (MI.shouldUpdateAdditionalCallInfo())
        MF.eraseAdditionalCallInfo(&MI);
    MF.erase(OldMBB);
  }
  // The entries of the exception table follow the landing pads, which may be
  // more than there were.
  if (!PadLabels.empty()) {
    std::vector<LandingPadInfo> OldPads = MF.getLandingPads();
    MF.clearLandingPads();
    for (const Block *B : F.Blocks) {
      if (!B->Props.LandingPad)
        continue;
      LandingPadInfo &Info = MF.getOrCreateLandingPadInfo(Blocks.lookup(B));
      Info.LandingPadLabel = PadLabels.lookup(B);
      Info.TypeIds = OldPads[R.LandingPads.lookup(B)].TypeIds;
    }
    for (const Block *B : F.Blocks)
      if (const Operation *Last = B->getTerminator();
          Last && Last->Name->Shape == ControlFlow::Invoke) {
        auto [Begin, End] = R.InvokeLabels.lookup(Last);
        MF.addInvoke(Blocks.lookup(B->Outs[1]->Dest), Begin, End);
      }
  }
  mergeJumpTables();
  MF.RenumberBlocks();
  MF.getRegInfo().clearVirtRegs();
  MF.getProperties()
      .resetIsSSA()
      .setNoPHIs()
      .setNoVRegs()
      .setTiedOpsRewritten();
  return std::string();
}
} // namespace llvm::lindwurm

std::string lindwurm::exportX86MachineFunction(X86ImportedFunction &Imported,
                                               MachineFunction &MF) {
  return Exporter(Imported, MF).run();
}
