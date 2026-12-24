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
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/MC/MCContext.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Exporter {
  AArch64ImportedFunction &R;
  const AArch64Target &Tgt;
  MIFunction &F;
  MachineFunction &MF;
  const RegisterTable &Regs;
  const TargetInstrInfo &TII;
  MachineFrameInfo &MFI;
  std::string Problem;

  DenseMap<const Block *, MachineBasicBlock *> Blocks;
  DenseMap<const StackObject *, int> FrameIndices;
  SmallVector<int, 8> NewFrameIndices;
  // The label of each landing pad: that of the entry of getLandingPads() for
  // the first one that stands in for it, a new one for the others.
  DenseMap<const Block *, MCSymbol *> PadLabels;
  SmallDenseSet<unsigned, 4> LabeledPads;
  // The landing pads that are the block they jump to, which only they enter.
  SmallPtrSet<const Block *, 8> BarePads;
  // The values of a part of a register, of which something reads more: 1 for
  // all of its X or D register, 2 for the Q register around that.
  DenseMap<const Value *, unsigned> ReadWhole;
  SmallVector<std::pair<const MachineInstr *, MachineInstr *>, 8> Calls;
  MachineBasicBlock *MBB = nullptr;
  DebugInstrExporter Debug;

  bool fail(const Operation &Op, const Twine &Why) {
    if (Problem.empty())
      Problem = (Op.Name->Name + ": " + Why).str();
    return false;
  }
  int getFrameIndex(const StackObject &Slot);
  MCRegister getResultRegister(const Value &V) const {
    return Regs.getValueRegister(V.Type.Reg, V.Type.SubReg);
  }
  // The register that O reads, 0 with a problem noted. Undef says that it
  // reads bits nobody chose.
  MCRegister getOperandRegister(const Operation &Op, const Operand &O,
                                bool &Undef);
  unsigned getReadWidth(const Operand &O) const;
  void findReadWhole();
  // The register that holds V as wide as some operand reads it, which may be
  // wider than its definition.
  MCRegister getReadRegister(const Value &V);
  // What defines a part of a register defines all of it where something reads
  // more, as far as liveness goes.
  void addWholeRegister(MachineInstrBuilder &MIB, const Value &Result);
  bool addProperty(const Operation &Op, MachineInstrBuilder &MIB,
                   const Property &P, bool IsDef);
  void defineArbitraryArguments(const BlockEdge &Edge);
  void addMemRefs(const Operation &Op, MachineInstr &MI);
  bool exportOperation(const Operation &Op);
  bool hasEmptyLatch(const Block &B) const;
  bool startPad(const Block &B);
  bool exportBlock(const Block &B);
  void exportJumpTables();
  void exportLandingPads();

public:
  Exporter(AArch64ImportedFunction &R, const AArch64Target &Tgt,
           MachineFunction &MF)
      : R(R), Tgt(Tgt), F(*R.F), MF(MF), Regs(Tgt.getRegisters()),
        TII(*MF.getSubtarget().getInstrInfo()), MFI(MF.getFrameInfo()),
        FrameIndices(R.FrameIndices), Debug(R.Debug, MF, Regs) {}
  std::string run();
};
} // namespace

// Whether V is bits nobody chose that no register holds.
static bool isUnheldArbitrary(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name == &GenericOp::Arbitrary && !V.Type.assignedReg();
}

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

// The registers of the arguments that Edge passes such bits hold something
// from here on, as far as liveness goes.
void Exporter::defineArbitraryArguments(const BlockEdge &Edge) {
  for (unsigned I = 0, E = Edge.Operands.size(); I != E; ++I) {
    if (!isUnheldArbitrary(*Edge.Operands[I]->get()))
      continue;
    if (MCRegister Reg = Edge.Dest->Arguments[I]->Type.assignedReg())
      BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::IMPLICIT_DEF), Reg);
  }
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
  AArch64ImportedFunction::Invoke Invoke = R.Invokes.lookup(&Op);
  if (IsInvoke) {
    if (!Invoke.FrameEnd)
      return fail(Op, "invoke that the function did not have");
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(Invoke.Begin);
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

  // The fixed registers that the opcode names are operands already; mark
  // those that hold nothing read.
  for (const OperandSpec &Spec : Name.Specs) {
    if (Spec.Kind != OperandSpec::WriteRegister)
      continue;
    const Value &Result = *Op.Results[Spec.Index];
    if (Spec.IsFixedReg && !Result.hasUses())
      if (MachineOperand *MO = MIB->findRegisterDefOperand(Spec.RegOrClass,
                                                           /*TRI=*/nullptr))
        MO->setIsDead();
    addWholeRegister(MIB, Result);
  }

  bool IsCall = Name.hasTrait(Trait::Call);
  if (IsCall || Desc.isCall()) {
    const MachineInstr *Call = R.Calls.lookup(&Op);
    if (!Call)
      return fail(Op, "call that the function did not have");
    for (const MachineOperand &MO : Call->operands())
      if (MO.isRegMask())
        MIB.add(MO);
    MIB->cloneInstrSymbols(MF, *Call);
    MIB->setCFIType(MF, Call->getCFIType());
    Calls.push_back({Call, MIB});
    // The registers of the arguments and, where the call returns here, of
    // the results.
    for (const Operand *O : Op.Operands)
      if (O->C.Kind == Constraint::FixedReg)
        MIB.addReg(Regs.getValueRegister(O->C.Reg, O->C.SubReg),
                   RegState::Implicit);
    if (IsCall)
      for (const Value *Result : Op.Results)
        if (Result->Type.Kind == Constraint::FixedReg) {
          MIB.addReg(getResultRegister(*Result),
                     RegState::ImplicitDefine |
                         getDeadRegState(!Result->hasUses()));
          addWholeRegister(MIB, *Result);
        }
  }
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
    MBB->push_back(MF.CloneMachineInstr(Invoke.FrameEnd));
    BuildMI(MBB, DL, TII.get(TargetOpcode::EH_LABEL)).addSym(Invoke.End);
    BuildMI(MBB, DL, TII.get(AArch64::B))
        .addMBB(Blocks.lookup(Op.Parent->Outs[0]->Dest));
    break;
  case ControlFlow::Exit:
    if (Desc.isCall())
      break;
    // After the state, in the order of the exit's arguments.
    for (unsigned I = 0, E = R.ReturnRegs.size(); I != E; ++I)
      MIB.addReg(R.ReturnRegs[I],
                 RegState::Implicit |
                     getUndefRegState(isUnheldArbitrary(
                         *Op.Parent->Outs[0]->Operands[I + 1]->get())));
    break;
  default:
    break;
  }
  return true;
}

// The label of a landing pad, or of the block of the bare ones in front of it.
bool Exporter::startPad(const Block &B) {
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
  MCSymbol *Label = LabeledPads.insert(It->second).second
                        ? MF.getLandingPads()[It->second].LandingPadLabel
                        : MF.getContext().createTempSymbol();
  for (const Block *Pad : Pads)
    PadLabels[Pad] = Label;
  MBB->setIsEHPad();
  BuildMI(MBB, DebugLoc(), TII.get(TargetOpcode::EH_LABEL)).addSym(Label);
  return true;
}

bool Exporter::exportBlock(const Block &B) {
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

// The entries of a jump table follow its block's edges, which may lead to
// other blocks than they did.
void Exporter::exportJumpTables() {
  for (auto &[B, Table] : R.JumpTables)
    for (unsigned I = 0, E = Table.Dests.size(); I != E; ++I)
      MF.getJumpTableInfo()->ReplaceMBBInJumpTable(
          Table.Index, Table.Dests[I], Blocks.lookup(B->Outs[I]->Dest));
}

// The entries of the exception table follow the landing pads, which may be
// more than there were.
void Exporter::exportLandingPads() {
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
      AArch64ImportedFunction::Invoke Invoke = R.Invokes.lookup(Last);
      MF.addInvoke(Blocks.lookup(B->Outs[1]->Dest), Invoke.Begin, Invoke.End);
    }
}

std::string Exporter::run() {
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
  findReadWhole();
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
  if (!all_of(F.Blocks, [&](const Block *B) {
        return B == &F.getExit() || BarePads.contains(B) || exportBlock(*B);
      })) {
    for (MachineBasicBlock *NewMBB : New)
      MF.erase(NewMBB);
    for (int FrameIndex : NewFrameIndices)
      MFI.RemoveStackObject(FrameIndex);
    Debug.abandon();
    return Problem;
  }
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
  Debug.run(F, Blocks, BarePads);
  // References to instructions are for the LiveDebugValues that knows them.
  if (!R.Debug.Order.empty())
    MF.setUseDebugInstrRef(true);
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

std::string
lindwurm::exportAArch64MachineFunction(AArch64ImportedFunction &Imported,
                                       const AArch64Target &Tgt,
                                       MachineFunction &MF) {
  return Exporter(Imported, Tgt, MF).run();
}
