//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The machine instructions of an MIFunction with registers assigned, in the
// place of those that the import read. The passes behind register allocation
// take over from there: they insert the prologue and the epilogue, expand
// copies and other pseudo instructions, and lay out the blocks.
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrInfo.h"
#include "AArch64Lindwurm.h"
#include "llvm/CodeGen/Lindwurm/MachineExport.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Exporter : public MachineExporter {
  AArch64ImportedFunction &R;
  const AArch64Target &Tgt;
  // The values of a part of a register, of which something reads more: 1 for
  // all of its X or D register, 2 for the Q register around that.
  DenseMap<const Value *, unsigned> ReadWhole;

  bool exportOperation(const Operation &Op) override;
  bool finishBlocks(ArrayRef<MachineBasicBlock *> New) override;
  void exportJumpTables() override;
  void addWholeRegister(MachineInstrBuilder &MIB, const Value &Result) override;

  unsigned getReadWidth(const Operand &O) const;
  void findReadWhole();
  // The register that holds V as wide as some operand reads it, which may be
  // wider than its definition.
  MCRegister getReadRegister(const Value &V);
  bool addProperty(const Operation &Op, MachineInstrBuilder &MIB,
                   const Property &P, bool IsDef);
  void addMemRefs(const Operation &Op, MachineInstr &MI);
  bool hasEmptyLatch(const Block &B) const;

public:
  Exporter(AArch64ImportedFunction &R, const AArch64Target &Tgt,
           MachineFunction &MF)
      : MachineExporter(R, MF), R(R), Tgt(Tgt) {
    findReadWhole();
  }
};
} // namespace

// The passes behind may give a value that any register of a class does for
// another one, as the one that pairs loads and stores does.
static RegState getRenamable(const Value &V) {
  return getRenamableRegState(V.Type.Kind == Constraint::RegClass);
}

// Whether a back edge leaves B through a block with nothing but a jump. The
// sinking of renamable copies behind would put them back there, where
// hoistEdgeMoves moved them from.
bool Exporter::hasEmptyLatch(const Block &B) const {
  return B.Outs.size() > 1 && any_of(B.successors(), [&](const Block *S) {
           return S->Operations.size() == 1 &&
                  S->getTerminator()->Name->Shape == ControlFlow::Jump &&
                  Blocks.lookup(S->Outs[0]->Dest)->getNumber() <=
                      Blocks.lookup(&B)->getNumber();
         });
}

// What of the register of its value O reads, as ReadWhole has it.
unsigned Exporter::getReadWidth(const Operand &O) const {
  const Value &V = *O.get();
  if (O.getEdge() || !O.C.isRegister() || !V.Type.isRegister())
    return 0;
  if (O.C.Kind == Constraint::RegClass && O.C.OuterClass != NoClass)
    return 2;
  if (O.C.SubReg && (O.C.SubReg != AArch64::dsub || !V.Type.SubReg ||
                     V.Type.SubReg == AArch64::dsub))
    return 0;
  if (Tgt.getVectorBits(V.Type) == 128)
    return O.C.SubReg ? 1 : V.Type.SubReg ? 2 : 0;
  return V.Type.SubReg ? 1 : 0;
}

void Exporter::findReadWhole() {
  SmallVector<const Value *, 16> Pending;
  auto Visit = [&](const Value &V, unsigned Width) {
    if (!Width || !V.Type.isRegister())
      return;
    unsigned &Known = ReadWhole[&V];
    if (Known >= Width)
      return;
    Known = Width;
    Pending.push_back(&V);
  };
  for (const Block *B : F.Blocks)
    for (const Operation *Op : B->Operations)
      for (const Operand *O : Op->Operands)
        Visit(*O->get(), getReadWidth(*O));
  while (!Pending.empty()) {
    const Value &V = *Pending.pop_back_val();
    if (const auto *B = dyn_cast<Block>(V.Owner))
      for (const BlockEdge *Edge : B->Ins)
        Visit(*Edge->Operands[V.Number]->get(), ReadWhole.lookup(&V));
  }
}

MCRegister Exporter::getReadRegister(const Value &V) {
  MCRegister Reg = getResultRegister(V);
  unsigned Width = ReadWhole.lookup(&V);
  if (!Width || !Reg)
    return Reg;
  MCRegister Whole = V.Type.Reg;
  if (Tgt.getVectorBits(V.Type) == 128 && Width == 1)
    Whole = Regs.getSubRegister(Whole, AArch64::dsub);
  else if (Tgt.getVectorBits(V.Type) == 64 && Width == 2)
    Whole = Regs.getOuterRegister(Whole, AArch64::FPR128RegClassID);
  return Tgt.getRegisterInfo().isSuperRegister(Reg, Whole) ? Whole : Reg;
}

void Exporter::addWholeRegister(MachineInstrBuilder &MIB, const Value &Result) {
  if (MCRegister Read = getReadRegister(Result);
      Read != getResultRegister(Result))
    MIB.addReg(Read, RegState::ImplicitDefine);
}

bool Exporter::addProperty(const Operation &Op, MachineInstrBuilder &MIB,
                           const Property &P, bool IsDef) {
  if (P.Reg) {
    bool IsZero = P.Reg == AArch64::WZR || P.Reg == AArch64::XZR;
    MIB.addReg(P.Reg, IsDef ? RegState::Define | getDeadRegState(IsZero)
                            : RegState::NoFlags);
    return true;
  }
  if (!P.IsAddress) {
    MIB.addImm(P.Int);
    return true;
  }
  const ConstantAddress &Address = P.Address.Address;
  if (Address.SymbolKind == ConstantAddress::Slot) {
    MIB.addFrameIndex(getFrameIndex(*Address.Object));
    return true;
  }
  auto It = R.Symbols.find(Address.Symbol);
  if (It == R.Symbols.end())
    return fail(Op, "symbol of this kind");
  MachineOperand MO = It->second;
  if (!MO.isJTI())
    MO.setOffset(Address.Offset);
  MIB.add(MO);
  return true;
}

// The memory operands of what Op was made of, or that of the spill slot that
// allocation made it access: the pass that pairs loads and stores leaves an
// access alone of which it knows nothing.
void Exporter::addMemRefs(const Operation &Op, MachineInstr &MI) {
  if (!Op.MemRefs.empty()) {
    MI.setMemRefs(MF, Op.MemRefs);
    return;
  }
  const StackObject *Slot = getAArch64SpillSlot(Op);
  if (!Slot || !Slot->IsSpillSlot)
    return;
  int Index = getFrameIndex(*Slot);
  MI.addMemOperand(
      MF, MF.getMachineMemOperand(MachinePointerInfo::getFixedStack(MF, Index),
                                  MI.mayStore() ? MachineMemOperand::MOStore
                                                : MachineMemOperand::MOLoad,
                                  LocationSize::precise(Slot->Size),
                                  MFI.getObjectAlign(Index)));
}

bool Exporter::exportOperation(const Operation &Op) {
  const OperationName &Name = *Op.Name;
  DebugLoc DL = R.Locations.lookup(&Op);
  // Bits nobody chose, in a register.
  if (&Name == &GenericOp::Arbitrary) {
    if (MCRegister Reg = Op.Results[0]->Type.assignedReg())
      BuildMI(MBB, DL, TII.get(TargetOpcode::IMPLICIT_DEF), Reg);
    return true;
  }
  if (!Name.MCOpcode) {
    if (Name.hasTrait(Trait::NoCode | Trait::Unscheduled))
      return true;
    return fail(Op, "no instruction of LLVM");
  }

  // An invoke is the call between the labels of the call site.
  bool IsInvoke = Name.Shape == ControlFlow::Invoke;
  auto [Begin, End] = R.InvokeLabels.lookup(&Op);
  if (IsInvoke) {
    if (!Begin)
      return fail(Op, "invoke that the function did not have");
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(Begin);
  }
  const MCInstrDesc &Desc = TII.get(Name.MCOpcode);
  MachineInstrBuilder MIB = BuildMI(MBB, DL, Desc);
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
    MCRegister Reg;
    switch (Spec->Kind) {
    case OperandSpec::WriteRegister: {
      const Value &Result = *Op.Results[Spec->Index];
      if (!(Reg = getResultRegister(Result)))
        return fail(Op, "result without a register");
      MIB.addReg(Reg, RegState::Define | getDeadRegState(!Result.hasUses()) |
                          (MIB->isCopy() && hasEmptyLatch(*Op.Parent)
                               ? RegState::NoFlags
                               : getRenamable(Result)));
      break;
    }
    case OperandSpec::ReadRegister: {
      bool Undef;
      if (!(Reg = getOperandRegister(Op, *Op.Operands[Spec->Index], Undef)))
        return false;
      MIB.addReg(Reg, getUndefRegState(Undef) |
                          getRenamable(*Op.Operands[Spec->Index]->get()));
      break;
    }
    case OperandSpec::Immediate:
      if (!addProperty(Op, MIB, Op.Props[Spec->Field], I < Desc.getNumDefs()))
        return false;
      break;
    case OperandSpec::BranchTarget:
      MIB.addMBB(Blocks.lookup(Op.Parent->Outs[0]->Dest));
      break;
    default:
      return fail(Op, "operand of this kind");
    }
    // The register is one that the operand of the instruction admits.
    if (Reg && Name.MCOpcode != TargetOpcode::COPY &&
        !Regs.contains(Spec->RegOrClass, Reg))
      return fail(Op, "register " + Regs.getName(Reg) +
                          " that the instruction does not admit");
  }

  completeDefs(MIB, Op);
  if (Desc.isCall() && !completeCall(MIB, Op))
    return false;
  if (MIB->mayLoadOrStore())
    addMemRefs(Op, *MIB);
  Debug.numberResults(Op, *MIB);

  switch (Name.Shape) {
  case ControlFlow::Conditional:
    BuildMI(MBB, DL, TII.get(AArch64::B))
        .addMBB(Blocks.lookup(Op.Parent->Outs[1]->Dest));
    break;
  case ControlFlow::Indirect:
    if (!R.JumpTables.count(Op.Parent))
      return fail(Op, "jump without a jump table");
    break;
  case ControlFlow::Invoke:
    MBB->push_back(MF.CloneMachineInstr(R.FrameEnds.lookup(&Op)));
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(End);
    BuildMI(MBB, DL, TII.get(AArch64::B))
        .addMBB(Blocks.lookup(Op.Parent->Outs[0]->Dest));
    break;
  case ControlFlow::Exit:
    if (!Desc.isCall())
      addReturnRegisters(MIB, Op);
    break;
  default:
    break;
  }
  return true;
}

bool Exporter::finishBlocks(ArrayRef<MachineBasicBlock *> New) {
  // The entry's are those that the function has, as wide as they are read.
  for (auto LiveIn : MF.front().liveins()) {
    for (const Value *Argument : F.getEntry().Arguments)
      if (Argument->Type.isRegister() &&
          getResultRegister(*Argument) == LiveIn.PhysReg)
        LiveIn.PhysReg = getReadRegister(*Argument);
    New.front()->addLiveIn(LiveIn);
  }
  computeLiveIns(ArrayRef(New).drop_front());
  // The pass that pairs stores renames only what the first one kills.
  for (MachineBasicBlock *NewMBB : New)
    recomputeLivenessFlags(*NewMBB);
  // References to instructions are for the LiveDebugValues that knows them.
  if (!R.Debug.Order.empty())
    MF.setUseDebugInstrRef(true);
  return true;
}

// The entries of a jump table follow its block's edges, which may lead to
// other blocks than they did.
void Exporter::exportJumpTables() {
  for (auto &[B, Table] : R.JumpTables)
    for (unsigned I = 0, E = Table.Dests.size(); I != E; ++I)
      MF.getJumpTableInfo()->ReplaceMBBInJumpTable(
          Table.Index, Table.Dests[I], Blocks.lookup(B->Outs[I]->Dest));
}

} // namespace llvm::lindwurm

std::string
lindwurm::exportAArch64MachineFunction(AArch64ImportedFunction &Imported,
                                       const AArch64Target &Tgt,
                                       MachineFunction &MF) {
  return Exporter(Imported, Tgt, MF).run();
}
