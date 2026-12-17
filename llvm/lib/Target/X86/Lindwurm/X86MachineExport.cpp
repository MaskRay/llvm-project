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
#include "X86MachineIR.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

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
  MachineBasicBlock *MBB = nullptr;

  bool fail(const Operation &Op, const Twine &Why) {
    if (Problem.empty())
      Problem = (Op.Name->Name + ": " + Why).str();
    return false;
  }

  int getFrameIndex(const StackObject &Slot);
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
  bool admitsRegisters(const Operation &Op);
  bool exportOperation(const Operation &Op);
  bool exportBlock(const Block &B);

public:
  Exporter(X86ImportedFunction &R, MachineFunction &MF)
      : R(R), F(*R.F), MF(MF), Regs(F.Module->Tgt.getRegisters()),
        TII(*MF.getSubtarget().getInstrInfo()), MFI(MF.getFrameInfo()),
        FrameIndices(R.FrameIndices) {}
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
    if (It == JumpTables.end() || Address.Reloc != Relocation::RipRel)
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
    }
    if (Reg && !Regs.contains(Spec.RegOrClass, Reg))
      return false;
  }
  return true;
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
    BuildMI(MBB, R.Locations.lookup(&Op), TII.get(X86::SETCCr), Reg)
        .addImm(CC & 0xF);
    return true;
  }
  if (!Name.MCOpcode)
    return fail(Op, "no instruction of LLVM");
  // An instruction with a register that its operand does not admit, as a VEX
  // one with xmm16, has an EVEX form of the same operands or none.
  unsigned MCOpcode = Name.MCOpcode;
  if (!admitsRegisters(Op)) {
    const OperationName *Evex = getX86EvexForm(
        static_cast<const X86Target &>(F.Module->Tgt), Name, MF.getSubtarget());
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
  if (IsCall)
    BuildMI(MBB, DL, TII.get(X86::ADJCALLSTACKDOWN64))
        .addImm(CallFrame[0])
        .addImm(CallFrame[1])
        .addImm(CallFrame[2]);
  MachineInstrBuilder MIB = BuildMI(MBB, DL, TII.get(Opcode));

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
      MIB.addReg(Reg, RegState::Define | getDeadRegState(!Result.hasUses()));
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
  for (const Value *Result : DefinedWhole)
    addWholeRegister(MIB, *Result);
  if (IsCall)
    BuildMI(MBB, DL, TII.get(X86::ADJCALLSTACKUP64))
        .addImm(CallFrame[3])
        .addImm(CallFrame[4]);

  switch (Name.Shape) {
  case ControlFlow::None:
  case ControlFlow::Jump:
  case ControlFlow::NoReturn:
    break;
  case ControlFlow::Indirect:
    if (!JumpTables.count(Op.Parent))
      return fail(Op, "jump without a jump table");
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
  // No edge is critical: the arguments of one are defined behind it where it
  // is the only one in, and in front of it where it is the only one out.
  if (B.Ins.size() == 1)
    defineArbitraryArguments(*B.Ins[0]);
  for (const Operation *Op : B.Operations) {
    if (Op->hasTrait(Trait::Terminator) && B.Outs.size() == 1 &&
        B.Outs[0]->Dest->Ins.size() > 1)
      defineArbitraryArguments(*B.Outs[0]);
    if (!exportOperation(*Op))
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

std::string Exporter::run() {
  SmallVector<MachineBasicBlock *, 16> Old;
  for (MachineBasicBlock &OldMBB : MF)
    Old.push_back(&OldMBB);
  SmallVector<MachineBasicBlock *, 16> New;
  for (const Block *B : F.Blocks) {
    if (B == &F.getExit())
      continue;
    MachineBasicBlock *NewMBB =
        MF.CreateMachineBasicBlock(R.BasicBlocks.lookup(B));
    MF.push_back(NewMBB);
    New.push_back(NewMBB);
    Blocks[B] = NewMBB;
  }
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
    return B == &F.getExit() || exportBlock(*B);
  });
  if (!Done) {
    for (auto [B, Table] : JumpTables)
      Tables->RemoveJumpTable(Table);
    for (MachineBasicBlock *NewMBB : New)
      MF.erase(NewMBB);
    for (int FrameIndex : NewFrameIndices)
      MFI.RemoveStackObject(FrameIndex);
    return Problem;
  }

  for (auto [B, Table] : R.JumpTables)
    Tables->RemoveJumpTable(Table);
  for (MachineBasicBlock *OldMBB : Old) {
    for (MachineInstr &MI : *OldMBB)
      if (MI.shouldUpdateAdditionalCallInfo())
        MF.eraseAdditionalCallInfo(&MI);
    MF.erase(OldMBB);
  }
  MF.RenumberBlocks();
  MF.getRegInfo().clearVirtRegs();
  MF.getProperties()
      .resetIsSSA()
      .setNoPHIs()
      .setNoVRegs()
      .setTiedOpsRewritten();
  fullyRecomputeLiveIns(New);
  return std::string();
}
} // namespace llvm::lindwurm

std::string lindwurm::exportX86MachineFunction(X86ImportedFunction &Imported,
                                               MachineFunction &MF) {
  return Exporter(Imported, MF).run();
}
