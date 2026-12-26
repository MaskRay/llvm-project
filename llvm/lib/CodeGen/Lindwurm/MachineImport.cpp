//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/MachineImport.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {

MachineImporter::MachineImporter(MachineFunction &MF, ImportedFunction &R,
                                 const TargetTraits &Traits)
    : MF(MF), R(R), F(*R.F), Traits(Traits),
      TRI(*MF.getSubtarget().getRegisterInfo()),
      TII(*MF.getSubtarget().getInstrInfo()), MRI(MF.getRegInfo()),
      MFI(MF.getFrameInfo()), HasDebugInfo(MF.getFunction().getSubprogram()) {}

MachineImporter::~MachineImporter() = default;

bool MachineImporter::refuse(const Twine &Why) {
  if (Refusal.empty())
    Refusal = Why.str();
  return false;
}

bool MachineImporter::refuse(const MachineInstr &MI, const Twine &Why) {
  return refuse(Twine(TII.getName(MI.getOpcode())) + ": " + Why);
}

Operation &MachineImporter::append(Operation &Op, const MachineInstr *MI) {
  B->Operations.push_back(F.Alloc, &Op);
  Op.Parent = B;
  if (MI)
    R.Locations[&Op] = MI->getDebugLoc();
  return Op;
}

Value &MachineImporter::makeArbitrary(const Constraint &C, Block &In) {
  Operation &Op = F.createOperation(GenericOp::Arbitrary);
  Op.Props[0].RegClass = C.Class;
  Value &V = Op.addResult(Constraint::regClass(C.Class, C.SubReg));
  insertAtEnd(In, Op);
  return V;
}

Value &MachineImporter::getFrameState() {
  if (!FrameState)
    FrameState = &makeFrameState(F);
  return *FrameState;
}

Value &MachineImporter::getArbitraryState() {
  if (ArbitraryState)
    return *ArbitraryState;
  Block &Entry = F.getEntry();
  Operation &Op = F.createOperation(GenericOp::ArbitraryState);
  ArbitraryState = &Op.addResult(Constraint::state());
  Entry.Operations.insert(F.Alloc, 0, &Op);
  Op.Parent = &Entry;
  return *ArbitraryState;
}

Value &MachineImporter::flushLoads() {
  if (Loads.empty())
    return *Effect;
  if (Loads.size() > 1) {
    Operation &Join = F.createOperation(GenericOp::StateJoin);
    for (Value *Load : Loads)
      Join.addOperand(Constraint::state(), Load);
    Effect = &Join.addResult(Constraint::state());
    insertAtEnd(*B, Join);
  } else {
    Effect = Loads.front();
  }
  Loads.clear();
  return *Effect;
}

Value *MachineImporter::findPhys(MCRegister Reg) {
  for (auto [Held, V] : Phys) {
    if (Held == Reg || (TRI.regsOverlap(Held, Reg) && holds(Held, *V, Reg))) {
      erase(UnreadCopies, Held);
      return V;
    }
  }
  return nullptr;
}

void MachineImporter::forgetPhys(MCRegister Reg) {
  erase_if(Phys, [&](const std::pair<MCRegister, Value *> &Entry) {
    if (!TRI.regsOverlap(Entry.first, Reg))
      return false;
    LostCopy |= is_contained(UnreadCopies, Entry.first);
    return true;
  });
}

void MachineImporter::setPhys(MCRegister Reg, Value &V) {
  forgetPhys(Reg);
  Phys.push_back({Reg, &V});
}

StackObject &MachineImporter::getSlot(int FrameIndex) {
  StackObject *&Slot = Slots[FrameIndex];
  if (Slot)
    return *Slot;
  Slot = &F.createStackObject(MFI.getObjectSize(FrameIndex),
                              MFI.getObjectAlign(FrameIndex).value());
  if (MFI.isFixedObjectIndex(FrameIndex)) {
    Slot->HasIncomingOffset = true;
    Slot->IncomingOffset =
        MFI.getObjectOffset(FrameIndex) + Traits.IncomingBase;
  }
  R.FrameIndices[Slot] = FrameIndex;
  return *Slot;
}

bool MachineImporter::checkFunction() {
  if (!checkTarget())
    return false;
  const Function &Fn = MF.getFunction();
  // Landing pads that a table of call sites names, and nothing else.
  if (MF.hasEHFunclets() || MF.hasEHScopes() || MF.callsEHReturn() ||
      MF.callsUnwindInit() || MF.hasAnyWasmLandingPadIndex())
    return refuse("exception handling");
  if (!MF.getLandingPads().empty() &&
      (Fn.getParent()->getExceptionModel() != ExceptionHandling::DwarfCFI ||
       !Fn.hasPersonalityFn() ||
       isScopedEHPersonality(classifyEHPersonality(Fn.getPersonalityFn()))))
    return refuse("exception handling of this kind");
  if (MF.hasInlineAsm())
    return refuse("inline assembly");
  if (MF.exposesReturnsTwice())
    return refuse("call that returns twice");
  if (MFI.hasOpaqueSPAdjustment() || MFI.hasStackMap() || MFI.hasPatchPoint() ||
      MFI.isFrameAddressTaken() || MFI.hasMustTailInVarArgFunc())
    return refuse("frame of this kind");
  for (int I = MFI.getObjectIndexBegin(); I != MFI.getObjectIndexEnd(); ++I)
    if (MFI.getStackID(I) != TargetStackID::Default)
      return refuse("frame of this kind");
  if (Fn.hasFnAttribute(Attribute::Naked) ||
      Fn.hasFnAttribute("patchable-function-entry") ||
      Fn.hasFnAttribute("split-stack") || Fn.hasFnAttribute("interrupt"))
    return refuse("function attribute");
  return true;
}

// The entry of MF.getLandingPads() of the landing pad MBB, which its label
// starts, and the invokes that unwind to it.
bool MachineImporter::findLandingPad(const MachineBasicBlock &MBB) {
  auto First = MBB.getFirstNonPHI();
  while (First != MBB.end() && First->isDebugInstr())
    ++First;
  if (First == MBB.end() || !First->isEHLabel())
    return refuse("landing pad without its label first");
  const MCSymbol *Label = First->getOperand(0).getMCSymbol();
  ArrayRef<LandingPadInfo> Infos = MF.getLandingPads();
  for (unsigned I = 0, E = Infos.size(); I != E; ++I) {
    const LandingPadInfo &Info = Infos[I];
    if (Info.LandingPadLabel != Label || Info.LandingPadBlock != &MBB)
      continue;
    if (!PadInfos.try_emplace(&MBB, I).second)
      return refuse("landing pad with two labels");
    if (Info.BeginLabels.size() != Info.EndLabels.size())
      return refuse("invoke without an end label");
    for (auto [Begin, End] : zip(Info.BeginLabels, Info.EndLabels))
      if (!InvokeRanges.try_emplace(Begin, &MBB, End).second)
        return refuse("invoke of two landing pads");
  }
  if (!PadInfos.count(&MBB))
    return refuse("landing pad of no exception table entry");
  return true;
}

bool MachineImporter::createBlocks() {
  for (const MachineBasicBlock &MBB : MF) {
    bool IsEntry = &MBB == &MF.front();
    if (MBB.hasAddressTaken() || MBB.isInlineAsmBrIndirectTarget())
      return refuse("block that no branch enters");
    if (MBB.isEHPad() && !findLandingPad(MBB))
      return false;
    // Flags may live into a block, and what the unwinder sets into a landing
    // pad.
    for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MBB.liveins())
      if (!IsEntry && LiveIn.PhysReg != Traits.Flags &&
          !(MBB.isEHPad() && is_contained(Traits.UnwindRegs, LiveIn.PhysReg)))
        return refuse("physical register that lives across an edge");
    Block &New = F.createBlock(MBB.getName().empty()
                                   ? "bb." + Twine(MBB.getNumber()).str()
                                   : MBB.getName());
    F.Blocks.push_back(&New);
    Blocks[&MBB] = &New;
    R.BasicBlocks[&New] = MBB.getBasicBlock();
    New.addArgument(Constraint::state());
    if (!IsEntry)
      addTargetArguments(MBB, New);
    for (const MachineInstr &Phi : MBB.phis()) {
      const MachineOperand &Def = Phi.getOperand(0);
      std::optional<Constraint> C =
          getClassConstraint(*MRI.getRegClass(Def.getReg()));
      if (Def.getSubReg() || !C)
        return refuse(Phi,
                      Twine("register class ") +
                          TRI.getRegClassName(MRI.getRegClass(Def.getReg())));
      VRegs[Def.getReg()] = &New.addArgument(*C);
    }
    // The registers that the unwinder sets, from each landing pad in front.
    if (MBB.isEHPad())
      for (unsigned I = 0, E = range_size(MBB.liveins()); I != E; ++I)
        New.addArgument(Constraint::regClass(Traits.UnwindClass));
    for (const MachineInstr &MI : MBB) {
      // A tail call returns what its callee does.
      if (!MI.isReturn() || MI.isCall())
        continue;
      if (MI.getOpcode() != Traits.ReturnOpcode)
        return refuse(MI, "return of this kind");
      SmallVector<MCRegister, 4> Regs;
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg() || !MO.isUse())
          continue;
        // The x87 stack is not allocated yet.
        if (!MO.getReg().isPhysical())
          return refuse(MI, "return of a virtual register");
        Regs.push_back(MO.getReg().asMCReg());
      }
      if (Exit && Regs != R.ReturnRegs)
        return refuse(MI, "returns in different registers");
      if (!Exit) {
        Exit = &F.createBlock("exit");
        R.ReturnRegs = Regs;
      }
    }
  }

  // The entry gets the registers that are live in.
  B = &F.getEntry();
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn :
       MF.front().liveins()) {
    std::optional<Constraint> C = getFixedConstraint(LiveIn.PhysReg);
    if (!C)
      return refuse(Twine("live-in register ") + TRI.getName(LiveIn.PhysReg));
    setPhys(F.Tgt.getRegisters().getValueRegister(C->Reg, C->SubReg),
            B->addArgument(*C));
  }

  if (!Exit)
    Exit = &F.createBlock("exit");
  Exit->addArgument(Constraint::state());
  for (MCRegister Reg : R.ReturnRegs) {
    std::optional<Constraint> C = getFixedConstraint(Reg);
    if (!C)
      return refuse(Twine("return register ") + TRI.getName(Reg));
    Exit->addArgument(*C);
  }
  return true;
}

// A location in a virtual register is dropped where the target cannot find it
// again, and one in a physical register unless it is the register's entry value
// or at the entry in front of all but copies out of registers, where each holds
// what the function was entered with; so is a DBG_PHI.
void MachineImporter::importDebug(const MachineInstr &MI) {
  bool Undef = false;
  if (MI.isDebugPHI() || MI.isDebugValueLike())
    for (const MachineOperand &MO :
         MI.isDebugPHI() ? MI.operands() : MI.debug_operands())
      if (MO.isReg() && MO.getReg())
        Undef |= MO.getReg().isVirtual() ? !Traits.LocatesDebugValues
                                         : !AtEntry && !MI.isDebugEntryValue();
  R.Debug.Order.push_back({B, nullptr, &MI, Undef});
}

// The values that debug instructions refer to by MI's number. An insertion is
// a name of the part it inserts, but the variable has the other bits too.
void MachineImporter::noteNumbers(const MachineInstr &MI) {
  unsigned Number = MI.peekDebugInstrNum();
  if (!Number || MI.isInsertSubreg())
    return;
  for (const MachineOperand &MO : MI.all_defs()) {
    const Value *V = VRegs.lookup(MO.getReg());
    for (auto [Held, Result] : Phys)
      if (Register(Held) == MO.getReg())
        V = Result;
    if (V)
      R.Debug.NumberedValues[{Number, MO.getOperandNo()}] = V;
  }
}

// The labels around an invoke, and that of a landing pad, which its block
// has already.
bool MachineImporter::importLabel(const MachineInstr &MI) {
  const MachineBasicBlock &MBB = *MI.getParent();
  MCSymbol *Label = MI.getOperand(0).getMCSymbol();
  if (MBB.isEHPad() &&
      Label == MF.getLandingPads()[PadInfos.lookup(&MBB)].LandingPadLabel)
    return true;
  if (InvokeBegin) {
    if (Label != InvokeEnd || !Invoked)
      return refuse(MI, "label inside an invoke");
    InvokeBegin = nullptr;
    return true;
  }
  auto It = InvokeRanges.find(Label);
  if (It == InvokeRanges.end())
    return refuse(MI, "label of no invoke");
  if (InvokePad)
    return refuse(MI, "two invokes in a block");
  InvokeBegin = Label;
  std::tie(InvokePad, InvokeEnd) = It->second;
  return true;
}

// The call between the labels of an invoke ends its block: the return leads
// on to the rest of the block, and unwinding to a landing pad of its own,
// whose arguments are what the unwinder sets, which jumps to the block of the
// landing pad with the values of its PHIs.
bool MachineImporter::importInvoke(const MachineInstr &MI, Operation &Call,
                                   const OperationName *Invoke) {
  const MachineBasicBlock &MBB = *MI.getParent();
  if (Invoked || !Invoke)
    return refuse(MI, "invoke of this kind");
  if (!MBB.isSuccessor(InvokePad))
    return refuse(MI, "invoke of a landing pad that is no successor");
  Invoked = &Call;
  Call.Name = Invoke;
  R.InvokeLabels[&Call] = {InvokeBegin, InvokeEnd};

  BranchProbability Unwinds =
      MBB.getSuccProbability(find(MBB.successors(), InvokePad));
  uint32_t Probabilities[] = {
      (BranchProbability::getOne() - Unwinds).getNumerator(),
      Unwinds.getNumerator()};
  B->Props.HasProbabilities = true;
  B->Props.Probabilities = F.copyArray(ArrayRef<uint32_t>(Probabilities));
  Block &Normal = F.createBlock(B->Name);
  F.Blocks.push_back(&Normal);
  R.BasicBlocks[&Normal] = MBB.getBasicBlock();
  B->addSuccessor(Normal);

  Block &Body = *Blocks.lookup(InvokePad);
  Block &Pad = F.createBlock((Body.Name + ".pad").str());
  Pad.Props.LandingPad = true;
  F.Blocks.push_back(&Pad);
  R.BasicBlocks[&Pad] = InvokePad->getBasicBlock();
  R.LandingPads[&Pad] = PadInfos.lookup(InvokePad);
  BlockEdge &Unwind = B->addSuccessor(Pad);
  Pad.addArgument(Constraint::state());
  Unwind.addOperand(Effect);
  unsigned Field = 0;
  while (Invoke->Fields[Field].Kind != PropertyKind::Clobbers)
    ++Field;
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn :
       InvokePad->liveins()) {
    // The unwinder writes the register even where the callee preserves it.
    Call.Props[Field].Units |= F.Tgt.getRegisters().getUnits(LiveIn.PhysReg);
    Pad.addArgument(*getFixedConstraint(LiveIn.PhysReg));
    Unwind.addOperand(
        &makeArbitrary(Constraint::regClass(Traits.UnwindClass), *B));
  }
  insertAtEnd(Pad, F.createOperation(Traits.Jump));
  Edges.push_back({&Pad.addSuccessor(Body), &MBB, InvokePad});

  Continuations[&MBB] = &Normal;
  B = &Normal;
  return true;
}

BlockEdge &MachineImporter::addEdge(const MachineBasicBlock &Source,
                                    const MachineBasicBlock &Dest) {
  BlockEdge &Edge = B->addSuccessor(*Blocks.lookup(&Dest));
  Edges.push_back({&Edge, &Source, &Dest});
  return Edge;
}

void MachineImporter::addBranchEdges(const MachineBasicBlock &MBB,
                                     const MachineBasicBlock &Taken,
                                     const MachineBasicBlock &Other) {
  uint32_t Probabilities[2];
  unsigned I = 0;
  for (const MachineBasicBlock *Dest : {&Taken, &Other}) {
    addEdge(MBB, *Dest);
    Probabilities[I++] =
        MBB.getSuccProbability(find(MBB.successors(), Dest)).getNumerator();
  }
  B->Props.HasProbabilities = true;
  B->Props.Probabilities = F.copyArray(ArrayRef<uint32_t>(Probabilities));
}

// An edge per successor, and for each entry of the table the edge it takes.
bool MachineImporter::addTableEdges(const MachineInstr &MI, unsigned Table) {
  const MachineBasicBlock &MBB = *MI.getParent();
  SmallVector<uint32_t, 8> Probabilities;
  DenseMap<const MachineBasicBlock *, unsigned> EdgeOf;
  for (auto I = MBB.succ_begin(), E = MBB.succ_end(); I != E; ++I) {
    if (!EdgeOf.try_emplace(*I, EdgeOf.size()).second)
      return refuse(MI, "two edges to one block");
    addEdge(MBB, **I);
    Probabilities.push_back(MBB.getSuccProbability(I).getNumerator());
  }
  SmallVector<unsigned, 8> Entries;
  for (const MachineBasicBlock *Entry :
       MF.getJumpTableInfo()->getJumpTables()[Table].MBBs) {
    auto It = EdgeOf.find(Entry);
    if (It == EdgeOf.end())
      return refuse(MI, "jump table entry that is no successor");
    Entries.push_back(It->second);
  }
  B->Props.HasProbabilities = true;
  B->Props.Probabilities = F.copyArray(ArrayRef<uint32_t>(Probabilities));
  B->Props.HasJumpTable = true;
  B->Props.JumpTable = F.copyArray(ArrayRef<unsigned>(Entries));
  return true;
}

bool MachineImporter::readTerminators(const MachineBasicBlock &MBB) {
  SmallVector<const MachineInstr *, 2> Terminators;
  for (const MachineInstr &MI : MBB.terminators()) {
    if (!MI.isDebugInstr())
      Terminators.push_back(&MI);
    else if (HasDebugInfo)
      importDebug(MI);
  }
  // The landing pad has its edge from the invoke.
  SmallVector<const MachineBasicBlock *, 2> Successors;
  for (const MachineBasicBlock *Successor : MBB.successors())
    if (!Successor->isEHPad())
      Successors.push_back(Successor);
  // A trap ends its block in MIR.
  if (Operation *Last = B->getTerminator();
      Last && Last->hasTrait(Trait::Terminator)) {
    if (!Terminators.empty() || !Successors.empty())
      return refuse("instruction behind a trap");
    return true;
  }
  Value &End = flushLoads();
  EndStates[&MBB] = &End;

  auto Jump = [&](const MachineBasicBlock &Dest, const MachineInstr *MI) {
    append(F.createOperation(Traits.Jump), MI);
    addEdge(MBB, Dest);
    return true;
  };
  if (Terminators.empty()) {
    if (Successors.size() == 1)
      return Jump(*Successors.front(), nullptr);
    if (!Successors.empty())
      return refuse("block without a branch that has several successors");
    Operation &Op = F.createOperation(Traits.Unreachable);
    Op.addOperand(Constraint::state(), &End);
    Op.addResult(Constraint::state());
    append(Op);
    return true;
  }
  const MachineInstr &First = *Terminators.front();
  if (Terminators.size() == 1 && Successors.size() == 1 &&
      First.getOpcode() == Traits.Jump.MCOpcode)
    return Jump(*First.getOperand(0).getMBB(), &First);
  return importTerminators(MBB, Terminators, Successors, End);
}

bool MachineImporter::importBlock(const MachineBasicBlock &MBB) {
  B = Blocks.lookup(&MBB);
  Effect = B->Arguments[0];
  Loads.clear();
  InvokeBegin = InvokeEnd = nullptr;
  InvokePad = nullptr;
  Invoked = nullptr;
  // The entry has its arguments in theirs.
  if (&MBB != &MF.front())
    Phys.clear();
  UnreadCopies.clear();
  LostCopy = false;
  AtEntry = &MBB == &MF.front();
  startBlock(MBB);
  if (MBB.isEHPad()) {
    unsigned I = B->Arguments.size() - range_size(MBB.liveins());
    for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MBB.liveins())
      setPhys(LiveIn.PhysReg, *B->Arguments[I++]);
  }
  // Flags that live into the block are those that every predecessor ends
  // with, one value: the flags are no block argument.
  if (&MBB != &MF.front() && MBB.isLiveIn(Traits.Flags)) {
    Value *Flags = EndFlags.lookup(*MBB.pred_begin());
    if (!Flags || any_of(MBB.predecessors(), [&](const MachineBasicBlock *P) {
          return EndFlags.lookup(P) != Flags;
        }))
      return refuse("flags that live into a block from several definitions");
    setPhys(Traits.Flags, *Flags);
  }
  for (const MachineInstr &Phi : MBB.phis())
    noteNumbers(Phi);
  for (const MachineInstr &MI :
       make_range(MBB.getFirstNonPHI(), MBB.getFirstTerminator())) {
    if (MI.isDebugInstr()) {
      if (HasDebugInfo)
        importDebug(MI);
      continue;
    }
    if (const Operation *Last = B->getTerminator();
        Last && Last->hasTrait(Trait::Terminator))
      return refuse(MI, "instruction behind a trap");
    AtEntry &= MI.isCopy() && MI.getOperand(0).getReg().isVirtual() &&
               MI.getOperand(1).getReg().isPhysical();
    if (MI.isLifetimeMarker() || MI.isPseudoProbe())
      continue;
    const Value *Before = Effect;
    if (!(MI.isEHLabel() ? importLabel(MI) : importInstruction(MI)))
      return false;
    noteNumbers(MI);
    // Debug instructions keep their place among the effects, whose order the
    // schedule keeps.
    if (const Operation *Op = Effect->getDefiningOperation();
        HasDebugInfo && Effect != Before && Op)
      R.Debug.Order.push_back({Op->Parent, Op, nullptr, false});
    if (LostCopy)
      return refuse(MI, "copy into a register that nothing reads");
  }
  if (!finishBlock(MBB))
    return false;
  if (InvokeBegin)
    return refuse("invoke across blocks");
  if (any_of(MBB.successors(), [&](const MachineBasicBlock *Successor) {
        return Successor->isEHPad() && Successor != InvokePad;
      }))
    return refuse("landing pad without an invoke");
  EndFlags[&MBB] = findPhys(Traits.Flags);
  if (!readTerminators(MBB))
    return false;
  if (LostCopy || !UnreadCopies.empty())
    return refuse("copy into a register that nothing reads");
  return true;
}

Value *MachineImporter::getPhiOperand(const MachineOperand &MO, Block &Source) {
  return VRegs.lookup(MO.getReg());
}

bool MachineImporter::fillEdges() {
  for (const PendingEdge &Pending : Edges) {
    // From a landing pad in front of the block of one: the state and the
    // registers that it has, with the values that the invoke's block gives
    // its PHIs, which only what is in front of the invoke is.
    Block &Source = *Pending.Edge->Source;
    bool FromPad = Source.Props.LandingPad;
    const Block *Normal = Continuations.lookup(Pending.Source);
    Pending.Edge->addOperand(FromPad ? Source.Arguments[0]
                                     : EndStates.lookup(Pending.Source));
    addTargetOperands(*Pending.Edge, *Pending.Source, *Pending.Dest);
    for (const MachineInstr &Phi : Pending.Dest->phis()) {
      const MachineOperand *Incoming = nullptr;
      for (unsigned I = 1, E = Phi.getNumOperands(); I != E; I += 2)
        if (Phi.getOperand(I + 1).getMBB() == Pending.Source)
          Incoming = &Phi.getOperand(I);
      if (!Incoming || Incoming->getSubReg())
        return refuse(Phi, "operand");
      Value *V;
      if (Incoming->isUndef()) {
        std::optional<Constraint> C =
            getClassConstraint(*MRI.getRegClass(Incoming->getReg()));
        if (!C)
          return refuse(Phi, "operand");
        V = &makeArbitrary(*C, Source);
      } else if (!(V = getPhiOperand(*Incoming, Source))) {
        return refuse(Phi, "operand without a definition");
      } else if (const Operation *Def = V->getDefiningOperation();
                 FromPad && (V->getBlock() == Normal ||
                             (Def && Def->Name->Shape == ControlFlow::Invoke &&
                              Def->Parent->Outs[0]->Dest == Normal))) {
        return refuse(Phi, "operand defined behind the invoke");
      }
      Pending.Edge->addOperand(V);
    }
    if (FromPad)
      for (Value *Argument : drop_begin(Source.Arguments))
        Pending.Edge->addOperand(Argument);
  }
  return true;
}

bool MachineImporter::matchVectorWidths() {
  for (Block *Blk : F.Blocks) {
    SmallVector<Operation *, 16> Ops(Blk->Operations.begin(),
                                     Blk->Operations.end());
    for (Operation *Op : Ops) {
      for (Operand *O : Op->Operands) {
        unsigned Bits = getVectorBits(O->C);
        unsigned ValueBits = getVectorBits(O->get()->Type);
        if (!Bits || !ValueBits || Bits == ValueBits)
          continue;
        Constraint &C = O->C;
        if (C.Kind == Constraint::RegClass && C.TiedTo < 0) {
          if (!readAtWidth(C, Bits, ValueBits))
            return refuse(Twine(Op->Name->Name) + ": operand of class " +
                          F.Tgt.getRegisters().getClassName(C.Class) +
                          " at another width");
          continue;
        }
        Operation &Move = makeWidthMove(*O->get(), Bits);
        insertBefore(*Op, Move);
        O->set(Move.Results[0]);
      }
    }
    for (BlockEdge *Edge : Blk->Outs) {
      for (unsigned I = 0, E = Edge->Operands.size(); I != E; ++I) {
        Value &V = *Edge->Operands[I]->get();
        unsigned Bits = getVectorBits(Edge->Dest->Arguments[I]->Type);
        unsigned ValueBits = getVectorBits(V.Type);
        if (!Bits || !ValueBits || Bits == ValueBits || isArbitrary(&V))
          continue;
        Operation &Move = makeWidthMove(V, Bits);
        insertBefore(*Blk->getTerminator(), Move);
        Edge->Operands[I]->set(Move.Results[0]);
      }
    }
  }
  return true;
}

std::string MachineImporter::run() {
  if (!checkFunction() || !createBlocks())
    return Refusal;
  // A definition is read in front of its uses, but for those of a PHI.
  ReversePostOrderTraversal<const MachineFunction *> Order(&MF);
  unsigned NumImported = 0;
  for (const MachineBasicBlock *MBB : Order) {
    if (!importBlock(*MBB))
      return Refusal;
    ++NumImported;
  }
  if (NumImported != MF.size())
    return "unreachable block";
  if (!fillEdges() || !finish())
    return Refusal;
  F.Blocks.push_back(Exit);
  sortIntoDefinitionOrder(F);
  return std::string();
}

} // namespace llvm::lindwurm
