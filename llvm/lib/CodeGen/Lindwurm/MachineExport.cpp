//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/MachineExport.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/MC/MCContext.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {

MachineExporter::MachineExporter(ImportedFunction &R, MachineFunction &MF)
    : R(R), F(*R.F), MF(MF), Regs(F.Tgt.getRegisters()),
      TII(*MF.getSubtarget().getInstrInfo()), MFI(MF.getFrameInfo()),
      Debug(R.Debug, MF, Regs), FrameIndices(R.FrameIndices) {}

MachineExporter::~MachineExporter() = default;

bool MachineExporter::fail(const Operation &Op, const Twine &Why) {
  if (Problem.empty())
    Problem = (Op.Name->Name + ": " + Why).str();
  return false;
}

bool MachineExporter::isUnheldArbitrary(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name == &GenericOp::Arbitrary && !V.Type.assignedReg();
}

int MachineExporter::getFrameIndex(const StackObject &Slot) {
  auto [It, New] = FrameIndices.try_emplace(&Slot);
  if (New) {
    It->second = MFI.CreateSpillStackObject(Slot.Size, Align(Slot.Alignment));
    NewFrameIndices.push_back(It->second);
  }
  return It->second;
}

MCRegister MachineExporter::getResultRegister(const Value &V) const {
  return Regs.getValueRegister(V.Type.Reg, V.Type.SubReg);
}

MCRegister MachineExporter::getOperandRegister(const Operation &Op,
                                               const Operand &O, bool &Undef) {
  const Value &V = *O.get();
  Undef = isUnheldArbitrary(V);
  unsigned Reg = V.Type.assignedReg();
  if (Undef) {
    // Any register does. A tied operand has that of its result.
    if (O.C.Kind == Constraint::RegClass && O.C.TiedTo >= 0)
      return getResultRegister(*Op.Results[O.C.TiedTo]);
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

void MachineExporter::completeDefs(MachineInstrBuilder &MIB,
                                   const Operation &Op) {
  for (const OperandSpec &Spec : Op.Name->Specs) {
    if (Spec.Kind != OperandSpec::WriteRegister ||
        unsigned(Spec.Index) >= Op.Results.size())
      continue;
    const Value &Result = *Op.Results[Spec.Index];
    if (Spec.IsFixedReg && !Result.hasUses())
      if (MachineOperand *MO = MIB->findRegisterDefOperand(Spec.RegOrClass,
                                                           /*TRI=*/nullptr))
        MO->setIsDead();
    addWholeRegister(MIB, Result);
  }
}

bool MachineExporter::completeCall(MachineInstrBuilder &MIB,
                                   const Operation &Op) {
  const MachineInstr *Call = R.Calls.lookup(&Op);
  if (!Call)
    return fail(Op, "call that the function did not have");
  for (const MachineOperand &MO : Call->operands())
    if (MO.isRegMask())
      MIB.add(MO);
  MIB->cloneInstrSymbols(MF, *Call);
  MIB->setCFIType(MF, Call->getCFIType());
  Calls.push_back({Call, MIB});
  for (const Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::FixedReg)
      MIB.addReg(Regs.getValueRegister(O->C.Reg, O->C.SubReg),
                 RegState::Implicit);
  if (!Op.hasTrait(Trait::Call))
    return true;
  for (const Value *Result : Op.Results)
    if (Result->Type.Kind == Constraint::FixedReg) {
      MIB.addReg(getResultRegister(*Result),
                 RegState::ImplicitDefine |
                     getDeadRegState(!Result->hasUses()));
      addWholeRegister(MIB, *Result);
    }
  return true;
}

void MachineExporter::addReturnRegisters(MachineInstrBuilder &MIB,
                                         const Operation &Op) {
  // After the state, in the order of the exit's arguments.
  for (unsigned I = 0, E = R.ReturnRegs.size(); I != E; ++I)
    MIB.addReg(R.ReturnRegs[I],
               RegState::Implicit |
                   getUndefRegState(isUnheldArbitrary(
                       *Op.Parent->Outs[0]->Operands[I + 1]->get())));
}

// The registers of the arguments that Edge passes such bits hold something
// from here on, as far as liveness goes.
void MachineExporter::defineArbitraryArguments(const BlockEdge &Edge) {
  for (unsigned I = 0, E = Edge.Operands.size(); I != E; ++I) {
    if (!isUnheldArbitrary(*Edge.Operands[I]->get()))
      continue;
    if (MCRegister Reg = Edge.Dest->Arguments[I]->Type.assignedReg())
      BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::IMPLICIT_DEF), Reg);
  }
}

// The label of a landing pad, or of the block of the bare ones in front of it.
bool MachineExporter::startPad(const Block &B) {
  SmallVector<const Block *, 4> Pads;
  if (B.Props.LandingPad)
    Pads.push_back(&B);
  else if (!B.Ins.empty() && BarePads.contains(B.Ins[0]->Source))
    for (const BlockEdge *In : B.Ins)
      Pads.push_back(In->Source);
  if (Pads.empty())
    return true;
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
  return true;
}

bool MachineExporter::exportBlock(const Block &B) {
  MBB = Blocks.lookup(&B);
  if (!startPad(B))
    return false;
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
void MachineExporter::computeLiveIns(ArrayRef<MachineBasicBlock *> Of) {
  SmallPtrSet<const MachineBasicBlock *, 16> Pending(llvm::from_range, Of);
  bool Changed;
  do {
    Changed = false;
    for (MachineBasicBlock *MBB : reverse(Of))
      if (Pending.erase(MBB) && recomputeLiveIns(*MBB)) {
        Pending.insert_range(MBB->predecessors());
        Changed = true;
      }
  } while (Changed);
}

// The entries of the exception table follow the landing pads, which may be
// more than there were.
void MachineExporter::exportLandingPads() {
  if (PadLabels.empty())
    return;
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

std::string MachineExporter::run() {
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
  startBlocks();
  if (!all_of(F.Blocks,
              [&](const Block *B) {
                return B == &F.getExit() || BarePads.contains(B) ||
                       exportBlock(*B);
              }) ||
      !finishBlocks(New)) {
    abandon();
    for (MachineBasicBlock *NewMBB : New)
      MF.erase(NewMBB);
    for (int FrameIndex : NewFrameIndices)
      MFI.RemoveStackObject(FrameIndex);
    Debug.abandon();
    return Problem;
  }
  Debug.run(F, Blocks, BarePads);
  for (auto [Original, Call] : Calls)
    if (Original->shouldUpdateAdditionalCallInfo())
      MF.copyAdditionalCallInfo(Original, Call);
  exportJumpTables();
  exportLandingPads();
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
  return std::string();
}

} // namespace llvm::lindwurm
