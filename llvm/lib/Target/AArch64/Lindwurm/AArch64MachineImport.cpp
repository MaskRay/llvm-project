//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A MachineFunction in SSA form as an MIFunction. A virtual register becomes
// the value of its definition, and a copy, also of a part or into a wider
// register, another name of the value it copies. A copy of the zero register or
// the stack pointer is that register for the instructions that can read it.
// What a physical register holds is followed through each block, so that the
// instructions that read and write fixed registers read and define values. A
// PHI is a block argument.
//
// Memory and other effects are ordered by state: an effect reads the state
// after the effect in front of it and after the loads in between, each of
// which reads the state of that effect alone. A load of memory that nothing
// writes reads the arbitrary state, and an access to the frame also reads
// the frame-ready state.
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrInfo.h"
#include "AArch64Lindwurm.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64Subtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Importer {
  using RegisterValues = SmallDenseMap<Register, Value *, 2>;

  MachineFunction &MF;
  const AArch64Target &Tgt;
  AArch64ImportedFunction &R;
  MIFunction &F;
  const TargetRegisterInfo &TRI;
  const TargetInstrInfo &TII;
  const MachineRegisterInfo &MRI;
  const MachineFrameInfo &MFI;
  std::string Refusal;

  DenseMap<const MachineBasicBlock *, Block *> Blocks;
  DenseMap<Register, Value *> VRegs;
  // Whether arithmetic stays in order with what sets or reads the rounding mode
  // and the exception flags.
  bool OrdersFPEnvironment;
  const bool HasDebugInfo;
  // The virtual registers that are a copy of the zero register or the stack
  // pointer.
  DenseMap<Register, MCRegister> Constants;
  // What is in each register of a virtual one of several, and the vector
  // register from which on to look for the next ones to fix.
  using Tuple = SmallVector<Value *, 4>;
  DenseMap<Register, Tuple> Tuples;
  unsigned NextOfTuple = 16;
  DenseMap<int, StackObject *> Slots;
  // The state each block ends in.
  DenseMap<const MachineBasicBlock *, Value *> EndStates;
  // The flags each block ends with, for a successor that they live into.
  DenseMap<const MachineBasicBlock *, Value *> EndFlags;
  // The entry of MF.getLandingPads() of each landing pad, and the landing pad
  // and end label of the invoke that each label begins.
  DenseMap<const MachineBasicBlock *, unsigned> PadInfos;
  DenseMap<const MCSymbol *, std::pair<const MachineBasicBlock *, MCSymbol *>>
      InvokeRanges;
  // The block behind the invoke of each block that has one.
  DenseMap<const MachineBasicBlock *, Block *> Continuations;
  struct PendingEdge {
    BlockEdge *Edge;
    const MachineBasicBlock *Source, *Dest;
  };
  std::vector<PendingEdge> Edges;
  SmallDenseSet<unsigned, 4> UsedTables;
  Block *Exit = nullptr;
  Value *FrameState = nullptr;
  Value *ArbitraryState = nullptr;
  // Whether nothing but copies out of registers was read of the function yet.
  bool AtEntry = true;

  // Of the block being read: the state after its last effect, the states of
  // the loads since, and what the physical registers hold.
  Block *B = nullptr;
  Value *Effect = nullptr;
  SmallVector<Value *, 4> Loads;
  SmallVector<std::pair<MCRegister, Value *>, 8> Phys;
  // The registers among them that a copy wrote and nothing has read yet,
  // and whether one was overwritten so: MIR would not have that copy.
  SmallVector<MCRegister, 4> UnreadCopies;
  bool LostCopy = false;
  // The labels of the invoke of the block, from its first label on, its
  // landing pad, and the call once it was read.
  MCSymbol *InvokeBegin = nullptr, *InvokeEnd = nullptr;
  const MachineBasicBlock *InvokePad = nullptr;
  const Operation *Invoked = nullptr;

  bool refuse(const Twine &Why) {
    if (Refusal.empty())
      Refusal = Why.str();
    return false;
  }
  bool refuse(const MachineInstr &MI, const Twine &Why) {
    return refuse(Twine(TII.getName(MI.getOpcode())) + ": " + Why);
  }

  Operation &append(Operation &Op, const MachineInstr *MI = nullptr) {
    B->Operations.push_back(F.Alloc, &Op);
    Op.Parent = B;
    if (MI)
      R.Locations[&Op] = MI->getDebugLoc();
    return Op;
  }
  Value &makeArbitrary(const Constraint &C, Block &In);
  Value &getFrameState();
  Value &getArbitraryState();
  // The state an effect reads, after the loads since the last one.
  Value &flushLoads();

  Value *findPhys(MCRegister Reg);
  void forgetPhys(MCRegister Reg);
  void setPhys(MCRegister Reg, Value &V);
  // A value that is what the register Reg always holds, in front of the
  // terminator of In if In has one.
  Value &materialize(MCRegister Reg, Block &In, const MachineInstr *MI);
  // What a use of a virtual register reads; null after a refusal.
  Value *getUse(const MachineInstr &MI, const MachineOperand &MO,
                RegisterValues &Undefs);
  // The register that MO always holds, as a copy of it; 0 if there is none.
  MCRegister getConstant(const MachineOperand &MO) const;
  // The class of a virtual register of several consecutive ones, or null.
  const TargetRegisterClass *getTupleClass(const MachineOperand &MO) const;
  MCRegister chooseTuple(const TargetRegisterClass &RC, unsigned Size);
  Value &readStackPointer(const MachineInstr &MI);
  StackObject &getSlot(int FrameIndex);
  bool getProperty(const MachineInstr &MI, const MachineOperand &MO,
                   Property &P);

  bool checkFunction();
  bool findLandingPad(const MachineBasicBlock &MBB);
  bool createBlocks();
  bool importBlock(const MachineBasicBlock &MBB);
  bool importCopy(const MachineInstr &MI);
  Value *changeBank(const MachineInstr &MI, Value &V, bool ToVector,
                    unsigned Bits);
  bool importSubregToReg(const MachineInstr &MI);
  bool importRegSequence(const MachineInstr &MI);
  bool importInsertSubreg(const MachineInstr &MI);
  Operation &makeWidthMove(Value &V, unsigned Bits);
  void widenTiedValues();
  bool matchVectorWidths();
  bool importInstruction(const MachineInstr &MI);
  bool importLabel(const MachineInstr &MI);
  bool importInvoke(const MachineInstr &MI, Operation &Call);
  bool importTableJump(const MachineBasicBlock &MBB, const MachineInstr &MI);
  bool importBranch(const MachineBasicBlock &MBB, const MachineInstr &MI,
                    const MachineBasicBlock &Other);
  bool importReturn(const MachineInstr &MI, Value &State);
  bool importTerminators(const MachineBasicBlock &MBB);
  void importDebug(const MachineInstr &MI);
  void noteNumbers(const MachineInstr &MI);
  void locateDebugValues();
  BlockEdge &addEdge(const MachineBasicBlock &Source,
                     const MachineBasicBlock &Dest);
  bool fillEdges();

public:
  Importer(MachineFunction &MF, const AArch64Target &Tgt,
           AArch64ImportedFunction &R)
      : MF(MF), Tgt(Tgt), R(R), F(*R.F), TRI(Tgt.getRegisterInfo()),
        TII(*MF.getSubtarget().getInstrInfo()), MRI(MF.getRegInfo()),
        MFI(MF.getFrameInfo()),
        OrdersFPEnvironment(
            MF.getFunction().hasFnAttribute(Attribute::StrictFP) ||
            !MRI.def_empty(AArch64::FPCR) || !MRI.reg_empty(AArch64::FPSR)),
        HasDebugInfo(MF.getFunction().getSubprogram()) {}
  std::string run();
};
} // namespace

static bool isLowPart(unsigned SubReg) {
  return SubReg == AArch64::sub_32 || SubReg == AArch64::bsub ||
         SubReg == AArch64::hsub || SubReg == AArch64::ssub ||
         SubReg == AArch64::dsub;
}

// Which register of several consecutive ones SubReg is or is a low part of, or
// -1.
static int getTupleIndex(unsigned SubReg) {
  switch (SubReg) {
  case AArch64::dsub1:
  case AArch64::qsub1:
    return 1;
  case AArch64::dsub2:
  case AArch64::qsub2:
    return 2;
  case AArch64::dsub3:
  case AArch64::qsub3:
    return 3;
  case AArch64::dsub0:
  case AArch64::qsub0:
    return 0;
  default:
    return isLowPart(SubReg) ? 0 : -1;
  }
}

static bool isZeroRegister(MCRegister Reg) {
  return Reg == AArch64::WZR || Reg == AArch64::XZR;
}

// Whether V is what an instruction wrote as fewer bits than its register has,
// which cleared the rest: all that write W registers and scalar vector
// registers do. A block argument, the result of a call or bits that nobody
// chose need not be, nor is a copy that puts one of those elsewhere.
static bool clearsUpperBits(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name != &GenericOp::Arbitrary &&
         Def->Name->MCOpcode != TargetOpcode::COPY &&
         !Def->hasTrait(Trait::Call) && V.Type.SubReg;
}

Value &Importer::makeArbitrary(const Constraint &C, Block &In) {
  Operation &Op = F.createOperation(GenericOp::Arbitrary);
  Op.Props[0].RegClass = C.Class;
  Value &V = Op.addResult(Constraint::regClass(C.Class, C.SubReg));
  insertAtEnd(In, Op);
  return V;
}

Value &Importer::getFrameState() {
  if (!FrameState)
    FrameState = &makeFrameState(F);
  return *FrameState;
}

Value &Importer::getArbitraryState() {
  if (ArbitraryState)
    return *ArbitraryState;
  Block &Entry = F.getEntry();
  Operation &Op = F.createOperation(GenericOp::ArbitraryState);
  ArbitraryState = &Op.addResult(Constraint::state());
  Entry.Operations.insert(F.Alloc, 0, &Op);
  Op.Parent = &Entry;
  return *ArbitraryState;
}

Value &Importer::flushLoads() {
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

Value *Importer::findPhys(MCRegister Reg) {
  for (auto [Held, V] : Phys) {
    // The register, the low part of a wider one, or all of a register whose low
    // part an instruction wrote, which cleared the rest.
    if (Held == Reg ||
        (TRI.isSuperRegister(Reg, Held) &&
         isLowPart(TRI.getSubRegIndex(Held, Reg))) ||
        (TRI.isSubRegister(Reg, Held) &&
         TRI.getSubRegIndex(Reg, Held) == AArch64::sub_32 &&
         clearsUpperBits(*V))) {
      erase(UnreadCopies, Held);
      return V;
    }
  }
  return nullptr;
}

void Importer::forgetPhys(MCRegister Reg) {
  erase_if(Phys, [&](const std::pair<MCRegister, Value *> &Entry) {
    if (!TRI.regsOverlap(Entry.first, Reg))
      return false;
    LostCopy |= is_contained(UnreadCopies, Entry.first);
    return true;
  });
}

void Importer::setPhys(MCRegister Reg, Value &V) {
  forgetPhys(Reg);
  Phys.push_back({Reg, &V});
}

Value &Importer::materialize(MCRegister Reg, Block &In,
                             const MachineInstr *MI) {
  Operation *Op;
  if (Reg == AArch64::SP) {
    Op =
        &Tgt.build(F, AArch64::ADDXri,
                   {Reg, AArch64Source(int64_t(0)), AArch64Source(int64_t(0))});
    Op->addOperand(Constraint::state(), &getFrameState());
  } else {
    Op = &Tgt.build(
        F, Reg == AArch64::XZR ? AArch64::MOVi64imm : AArch64::MOVi32imm,
        {AArch64Source(int64_t(0))});
  }
  insertAtEnd(In, *Op);
  if (MI)
    R.Locations[Op] = MI->getDebugLoc();
  return getAArch64Result(*Op);
}

MCRegister Importer::getConstant(const MachineOperand &MO) const {
  MCRegister Reg = MO.getReg().isVirtual() ? Constants.lookup(MO.getReg())
                                           : MO.getReg().asMCReg();
  if (Reg == AArch64::XZR && MO.getSubReg() == AArch64::sub_32)
    return AArch64::WZR;
  return isZeroRegister(Reg) || Reg == AArch64::SP ? Reg : MCRegister();
}

Value *Importer::getUse(const MachineInstr &MI, const MachineOperand &MO,
                        RegisterValues &Undefs) {
  Register Reg = MO.getReg();
  if (auto It = Tuples.find(Reg); It != Tuples.end()) {
    int Index = getTupleIndex(MO.getSubReg());
    if (Index >= 0 && Index < int(It->second.size()))
      return It->second[Index];
  }
  if (MO.getSubReg() && !isLowPart(MO.getSubReg())) {
    refuse(MI, Twine("subregister ") + TRI.getSubRegIndexName(MO.getSubReg()));
    return nullptr;
  }
  if (MCRegister Constant = getConstant(MO))
    return &materialize(Constant, *B, &MI);
  if (!Reg.isVirtual()) {
    Value *V = findPhys(Reg.asMCReg());
    if (!V)
      refuse(MI, Twine("operand ") + TRI.getName(Reg));
    return V;
  }
  if (MO.isUndef()) {
    // The uses of one instruction read the same bits.
    Value *&V = Undefs[Reg];
    if (!V) {
      std::optional<Constraint> C =
          Tgt.getConstraint(MRI.getRegClass(Reg)->getID());
      if (!C) {
        refuse(MI, "undefined operand");
        return nullptr;
      }
      V = &makeArbitrary(*C, *B);
    }
    return V;
  }
  Value *V = VRegs.lookup(Reg);
  if (!V)
    refuse(MI, "use without a definition in front");
  return V;
}

const TargetRegisterClass *
Importer::getTupleClass(const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.getReg().isVirtual() || MO.getSubReg())
    return nullptr;
  const TargetRegisterClass *RC = MRI.getRegClass(MO.getReg());
  for (const TargetRegisterClass *Several :
       {&AArch64::DDRegClass, &AArch64::DDDRegClass, &AArch64::DDDDRegClass,
        &AArch64::QQRegClass, &AArch64::QQQRegClass, &AArch64::QQQQRegClass})
    if (Several->hasSubClassEq(RC))
      return RC;
  return nullptr;
}

// The register number I of the consecutive ones Reg, 0 behind the last one.
static MCRegister getTupleMember(const TargetRegisterInfo &TRI, MCRegister Reg,
                                 unsigned I) {
  static const unsigned D[] = {AArch64::dsub0, AArch64::dsub1, AArch64::dsub2,
                               AArch64::dsub3};
  static const unsigned Q[] = {AArch64::qsub0, AArch64::qsub1, AArch64::qsub2,
                               AArch64::qsub3};
  if (I >= 4)
    return MCRegister();
  MCRegister Member = TRI.getSubReg(Reg, Q[I]);
  return Member || TRI.getSubReg(Reg, AArch64::qsub0)
             ? Member
             : TRI.getSubReg(Reg, D[I]);
}

// Registers of RC that no call preserves. Different ones each time, so that the
// values in them can stay there.
MCRegister Importer::chooseTuple(const TargetRegisterClass &RC, unsigned Size) {
  if (NextOfTuple + Size > 32)
    NextOfTuple = 16;
  unsigned First = NextOfTuple;
  NextOfTuple += Size;
  for (MCPhysReg Reg : RC)
    if (TRI.getEncodingValue(getTupleMember(TRI, Reg, 0)) == First)
      return Reg;
  // Instructions on a lane may admit the lower half alone.
  return *RC.begin();
}

// What the stack pointer is between the effects around MI.
Value &Importer::readStackPointer(const MachineInstr &MI) {
  Operation &Op = F.createOperation(Tgt.getStackPointerMove(/*Write=*/false));
  Op.Props[0].Reg = AArch64::SP;
  Op.addOperand(Constraint::state(), Effect);
  Loads.push_back(&Op.addResult(Constraint::state()));
  Value &Result =
      Op.addResult(Constraint::regClass(AArch64::GPR64commonRegClassID));
  append(Op, &MI);
  return Result;
}

StackObject &Importer::getSlot(int FrameIndex) {
  StackObject *&Slot = Slots[FrameIndex];
  if (Slot)
    return *Slot;
  Slot = &F.createStackObject(MFI.getObjectSize(FrameIndex),
                              MFI.getObjectAlign(FrameIndex).value());
  if (MFI.isFixedObjectIndex(FrameIndex)) {
    Slot->HasIncomingOffset = true;
    Slot->IncomingOffset = MFI.getObjectOffset(FrameIndex);
  }
  R.FrameIndices[Slot] = FrameIndex;
  return *Slot;
}

// A symbol is spelled by what makes its operand, without the offset.
bool Importer::getProperty(const MachineInstr &MI, const MachineOperand &MO,
                           Property &P) {
  if (MO.isImm()) {
    P.Int = MO.getImm();
    return true;
  }
  if (MO.isReg()) {
    P.Reg = getConstant(MO).id();
    return true;
  }
  P.IsAddress = true;
  P.Address.HasAddress = true;
  ConstantAddress &Address = P.Address.Address;
  if (MO.isFI()) {
    Address.Reloc = Relocation::StackAddress;
    Address.SymbolKind = ConstantAddress::Slot;
    Address.Object = &getSlot(MO.getIndex());
    return true;
  }
  SmallString<64> Name;
  raw_svector_ostream OS(Name);
  if (MO.isGlobal()) {
    OS << MO.getGlobal()->getName();
    if (Name.empty())
      return refuse(MI, "global without a name");
  } else if (MO.isSymbol()) {
    // Not the name of a global.
    OS << '\1' << MO.getSymbolName();
  } else if (MO.isCPI()) {
    OS << "\1cp" << MO.getIndex();
  } else if (MO.isJTI()) {
    OS << "\1jt" << MO.getIndex();
  } else {
    return refuse(MI, "operand of this kind");
  }
  if (unsigned Flags = MO.getTargetFlags())
    OS << '!' << Flags;
  if (!MO.isJTI())
    Address.Offset = MO.getOffset();
  Address.SymbolKind = ConstantAddress::Global;
  auto It = R.Symbols.find(Name);
  if (It == R.Symbols.end()) {
    MachineOperand Template = MO;
    if (!MO.isJTI())
      Template.setOffset(0);
    Template.clearParent();
    It = R.Symbols.try_emplace(Name, Template).first;
  }
  Address.Symbol = It->first();
  return true;
}

bool Importer::checkFunction() {
  const auto &STI = MF.getSubtarget<AArch64Subtarget>();
  const Function &Fn = MF.getFunction();
  if ((!STI.isTargetELF() && !STI.isTargetMachO()) || STI.isTargetILP32())
    return refuse("target other than ELF and Mach-O with 64-bit pointers");
  const auto &AFI = *MF.getInfo<AArch64FunctionInfo>();
  if (!(AFI.getSMEFnAttrs() == SMEAttrs()) || AFI.isSVECC() || AFI.isSplitCSR())
    return refuse("function attribute");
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
      MFI.isFrameAddressTaken() || MFI.isReturnAddressTaken() ||
      MFI.hasMustTailInVarArgFunc())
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
bool Importer::findLandingPad(const MachineBasicBlock &MBB) {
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

bool Importer::createBlocks() {
  for (const MachineBasicBlock &MBB : MF) {
    bool IsEntry = &MBB == &MF.front();
    if (MBB.hasAddressTaken() || MBB.isInlineAsmBrIndirectTarget())
      return refuse("block that no branch enters");
    if (MBB.isEHPad() && !findLandingPad(MBB))
      return false;
    // Flags may live into a block, and what the unwinder sets into a landing
    // pad.
    for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MBB.liveins())
      if (!IsEntry && LiveIn.PhysReg != AArch64::NZCV &&
          !(MBB.isEHPad() &&
            (LiveIn.PhysReg == AArch64::X0 || LiveIn.PhysReg == AArch64::X1)))
        return refuse("physical register that lives across an edge");
    Block &New = F.createBlock(MBB.getName().empty()
                                   ? "bb." + Twine(MBB.getNumber()).str()
                                   : MBB.getName());
    F.Blocks.push_back(&New);
    Blocks[&MBB] = &New;
    R.BasicBlocks[&New] = MBB.getBasicBlock();
    New.addArgument(Constraint::state());
    for (const MachineInstr &Phi : MBB.phis()) {
      const MachineOperand &Def = Phi.getOperand(0);
      std::optional<Constraint> C =
          Tgt.getConstraint(MRI.getRegClass(Def.getReg())->getID());
      if (Def.getSubReg() || !C)
        return refuse(Phi,
                      Twine("register class ") +
                          TRI.getRegClassName(MRI.getRegClass(Def.getReg())));
      VRegs[Def.getReg()] = &New.addArgument(*C);
    }
    // The registers that the unwinder sets, from each landing pad in front.
    if (MBB.isEHPad())
      for (unsigned I = 0, E = range_size(MBB.liveins()); I != E; ++I)
        New.addArgument(Constraint::regClass(AArch64::GPR64commonRegClassID));
    for (const MachineInstr &MI : MBB) {
      // A tail call returns what its callee does.
      if (!MI.isReturn() || MI.isCall())
        continue;
      if (MI.getOpcode() != AArch64::RET_ReallyLR)
        return refuse(MI, "return of this kind");
      SmallVector<MCRegister, 4> Regs;
      for (const MachineOperand &MO : MI.operands())
        if (MO.isReg() && MO.isUse())
          Regs.push_back(MO.getReg().asMCReg());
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
    std::optional<Constraint> C = Tgt.getConstraint(LiveIn.PhysReg);
    if (!C)
      return refuse(Twine("live-in register ") + TRI.getName(LiveIn.PhysReg));
    setPhys(LiveIn.PhysReg, B->addArgument(*C));
  }

  if (!Exit)
    Exit = &F.createBlock("exit");
  Exit->addArgument(Constraint::state());
  for (MCRegister Reg : R.ReturnRegs) {
    std::optional<Constraint> C = Tgt.getConstraint(Reg);
    if (!C)
      return refuse(Twine("return register ") + TRI.getName(Reg));
    Exit->addArgument(*C);
  }
  return true;
}

// V, of the low Bits bits, moved to a vector register or from one.
Value *Importer::changeBank(const MachineInstr &MI, Value &V, bool ToVector,
                            unsigned Bits) {
  if (Bits != 32 && Bits != 64) {
    refuse(MI, "between register banks");
    return nullptr;
  }
  unsigned Opcode = ToVector
                        ? (Bits == 64 ? AArch64::FMOVXDr : AArch64::FMOVWSr)
                        : (Bits == 64 ? AArch64::FMOVDXr : AArch64::FMOVSWr);
  return &getAArch64Result(append(Tgt.build(F, Opcode, {V}), &MI));
}

bool Importer::importCopy(const MachineInstr &MI) {
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  if (Dst.getSubReg())
    return refuse(MI, "into a subregister");
  if (Dst.getReg() == AArch64::SP) {
    RegisterValues Undefs;
    Value *V = getUse(MI, Src, Undefs);
    if (!V)
      return false;
    Operation &Op = F.createOperation(Tgt.getStackPointerMove(/*Write=*/true));
    Op.Props[0].Reg = AArch64::SP;
    Op.addOperand(Constraint::state(), &flushLoads());
    Op.addOperand(Constraint::regClass(AArch64::GPR64commonRegClassID), V);
    Effect = &Op.addResult(Constraint::state());
    append(Op, &MI);
    return true;
  }
  if (getTupleClass(Dst) && getTupleClass(Src)) {
    auto It = Tuples.find(Src.getReg());
    if (It == Tuples.end())
      return refuse(MI, "of several registers");
    Tuple Members = It->second;
    Tuples[Dst.getReg()] = std::move(Members);
    return true;
  }
  const TargetRegisterClass *RC =
      Dst.getReg().isVirtual() ? MRI.getRegClass(Dst.getReg()) : nullptr;
  std::optional<Constraint> C = RC ? Tgt.getConstraint(RC->getID())
                                   : Tgt.getConstraint(Dst.getReg().asMCReg());
  if (!C || Dst.getReg() == AArch64::NZCV)
    return refuse(MI, Twine("into ") + (RC ? TRI.getRegClassName(RC)
                                           : TRI.getName(Dst.getReg())));
  bool ToVector = Tgt.getVectorBits(*C);
  Value *V;
  bool FromVector = false;
  if (Src.getReg() == AArch64::SP && MFI.hasVarSizedObjects()) {
    V = &readStackPointer(MI);
  } else if (MCRegister Constant = getConstant(Src)) {
    if (RC && !ToVector) {
      Constants[Dst.getReg()] = Constant;
      return true;
    }
    if (ToVector) {
      if (Constant == AArch64::SP)
        return refuse(MI, "of the stack pointer");
      V = &getAArch64Result(append(
          Tgt.build(
              F, Constant == AArch64::XZR ? AArch64::FMOVD0 : AArch64::FMOVS0,
              {}),
          &MI));
      FromVector = true;
    } else {
      V = &materialize(Constant, *B, &MI);
    }
  } else {
    RegisterValues Undefs;
    if (Src.getReg().isPhysical() &&
        (Src.getReg() == AArch64::NZCV ||
         !Tgt.getConstraint(Src.getReg().asMCReg())))
      return refuse(MI, Twine("of ") + TRI.getName(Src.getReg()));
    if (!(V = getUse(MI, Src, Undefs)))
      return false;
    FromVector = Tgt.getVectorBits(V->Type);
  }
  if (FromVector != ToVector) {
    unsigned Bits = RC ? TRI.getRegSizeInBits(*RC)
                       : TRI.getRegSizeInBits(Dst.getReg(), MRI);
    if (!(V = changeBank(MI, *V, ToVector, Bits)))
      return false;
  }
  if (RC) {
    VRegs[Dst.getReg()] = V;
    return true;
  }
  MCRegister Reg = Dst.getReg().asMCReg();
  setPhys(Reg, *V);
  UnreadCopies.push_back(Reg);
  return true;
}

// The value of a register of which an instruction wrote a part and perhaps
// cleared the rest: the same value, if one did. The rest is undefined where Src
// is part of a value that fills the register, which stands for itself then.
bool Importer::importSubregToReg(const MachineInstr &MI) {
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  unsigned SubReg = MI.getOperand(2).getImm();
  std::optional<Constraint> C =
      Tgt.getConstraint(MRI.getRegClass(Dst.getReg())->getID());
  if (!isLowPart(SubReg) || !C || C->SubReg)
    return refuse(MI, "of this part");
  if (MCRegister Constant = getConstant(Src);
      Constant && isZeroRegister(Constant) && SubReg == AArch64::sub_32) {
    Constants[Dst.getReg()] = AArch64::XZR;
    return true;
  }
  RegisterValues Undefs;
  Value *V = getUse(MI, Src, Undefs);
  if (!V)
    return false;
  unsigned Bits = Tgt.getVectorBits(*C);
  bool Same = V->Type.SubReg == SubReg && clearsUpperBits(*V);
  // A D register is no part of a value yet.
  if (SubReg == AArch64::dsub && !V->Type.SubReg &&
      Tgt.getVectorBits(V->Type) == 64) {
    const Operation *Def = V->getDefiningOperation();
    Same = Def && Def->Name != &GenericOp::Arbitrary &&
           V->Type.Kind == Constraint::RegClass;
  }
  // Nor is one of a wider value.
  if (Src.getSubReg() && Tgt.getVectorBits(V->Type) != 64)
    Same = V->Type.SubReg == SubReg && clearsUpperBits(*V);
  if (!V->Type.SubReg && Tgt.getVectorBits(V->Type) == Bits)
    Same = true;
  if (Bits == 128 && V->Type.TiedTo >= 0 && Tgt.getVectorBits(V->Type) == 64)
    Same = false;
  if (!Same) {
    Operation *Move;
    if (!Bits) {
      Move =
          &Tgt.build(F, AArch64::ORRWrs,
                     {MCRegister(AArch64::WZR), *V, AArch64Source(int64_t(0))});
    } else if (SubReg == AArch64::dsub || SubReg == AArch64::ssub) {
      Move = &Tgt.build(
          F, SubReg == AArch64::dsub ? AArch64::FMOVDr : AArch64::FMOVSr, {*V});
    } else {
      return refuse(MI, "of a narrow argument");
    }
    V = &getAArch64Result(append(*Move, &MI));
  }
  // What is in the low half of a Q register that is zero otherwise is a value
  // of that register.
  if (Bits == 128 && Tgt.getVectorBits(V->Type) == 64) {
    unsigned Class = Tgt.getVectorClass(V->Type.Class, 128);
    if (Class == NoClass)
      return refuse(MI, "of this class");
    V->Type.Class = Class;
    if (!V->Type.SubReg)
      V->Type.SubReg = AArch64::dsub;
  }
  VRegs[Dst.getReg()] = V;
  return true;
}

// Values in consecutive registers, where nothing puts them before an
// instruction reads them there.
bool Importer::importRegSequence(const MachineInstr &MI) {
  const MachineOperand &Dst = MI.getOperand(0);
  if (!getTupleClass(Dst))
    return refuse(MI, "of this class");
  Tuple Members(MI.getNumOperands() / 2);
  RegisterValues Undefs;
  for (unsigned I = 1, E = MI.getNumOperands(); I != E; I += 2) {
    int Index = getTupleIndex(MI.getOperand(I + 1).getImm());
    if (Index < 0 || Index >= int(Members.size()) || Members[Index])
      return refuse(MI, "of this part");
    if (!(Members[Index] = getUse(MI, MI.getOperand(I), Undefs)))
      return false;
  }
  Tuples[Dst.getReg()] = std::move(Members);
  return true;
}

// Into bits that nobody chose, the inserted value with more bits read; into
// another value, a move of a bit field or a lane.
bool Importer::importInsertSubreg(const MachineInstr &MI) {
  const MachineOperand &Into = MI.getOperand(1);
  unsigned SubReg = MI.getOperand(3).getImm();
  if (!isLowPart(SubReg))
    return refuse(MI, "of this part");
  RegisterValues Undefs;
  Value *V = getUse(MI, MI.getOperand(2), Undefs);
  if (!V)
    return false;
  Register Dst = MI.getOperand(0).getReg();
  if (Into.isUndef()) {
    VRegs[Dst] = V;
    return true;
  }
  Value *Old = getUse(MI, Into, Undefs);
  if (!Old)
    return false;
  std::optional<Constraint> C =
      Tgt.getConstraint(MRI.getRegClass(Dst)->getID());
  AArch64Source Zero(int64_t(0));
  Operation *Op;
  if (C && SubReg == AArch64::sub_32) {
    Op = &Tgt.build(F, AArch64::BFMXri, {*Old, *V, Zero, int64_t(31)});
  } else if (C && Tgt.getVectorBits(*C) == 128) {
    unsigned Opcode = SubReg == AArch64::dsub   ? AArch64::INSvi64lane
                      : SubReg == AArch64::ssub ? AArch64::INSvi32lane
                      : SubReg == AArch64::hsub ? AArch64::INSvi16lane
                                                : AArch64::INSvi8lane;
    Op = &Tgt.build(F, Opcode, {*Old, Zero, *V, Zero});
  } else {
    return refuse(MI, "into a value");
  }
  VRegs[Dst] = &getAArch64Result(append(*Op, &MI));
  return true;
}

// A location in a physical register is dropped unless it is the register's
// entry value or at the entry in front of all but copies out of registers,
// where each holds what the function was entered with; so is a DBG_PHI.
void Importer::importDebug(const MachineInstr &MI) {
  bool Undef = false;
  if (MI.isDebugPHI() || MI.isDebugValueLike())
    for (const MachineOperand &MO :
         MI.isDebugPHI() ? MI.operands() : MI.debug_operands())
      Undef |= MO.isReg() && MO.getReg().isPhysical() && !AtEntry &&
               !MI.isDebugEntryValue();
  R.Debug.Order.push_back({B, nullptr, &MI, Undef});
}

// The values that debug instructions refer to by MI's number.
void Importer::noteNumbers(const MachineInstr &MI) {
  if (unsigned Number = MI.peekDebugInstrNum())
    for (const MachineOperand &MO : MI.all_defs())
      if (MO.getReg().isVirtual())
        if (const Value *V = VRegs.lookup(MO.getReg()))
          R.Debug.NumberedValues[{Number, MO.getOperandNo()}] = V;
}

// The location of a debug value in a virtual register becomes a reference to
// the instruction that defines it, or the constant that it is. The registers
// change on the way to the export; LiveDebugValues finds them again.
void Importer::locateDebugValues() {
  DenseMap<const Value *, unsigned> Numbers;
  for (ImportedDebugInstrs::Entry &E : R.Debug.Order) {
    if (!E.Debug || !E.Debug->isDebugValue() || E.Undef)
      continue;
    const MachineInstr &MI = *E.Debug;
    if (none_of(MI.debug_operands(), [](const MachineOperand &MO) {
          return MO.isReg() && MO.getReg().isVirtual();
        }))
      continue;
    for (const MachineOperand &MO : MI.debug_operands()) {
      if (!MO.isReg() || !MO.getReg().isVirtual()) {
        // What else a reference to an instruction can stand next to.
        E.Undef |= !MO.isImm() && !MO.isCImm() && !MO.isFPImm();
        E.Locations.push_back(MO);
        continue;
      }
      const Value *V = VRegs.lookup(MO.getReg());
      const Operation *Def = V ? V->getDefiningOperation() : nullptr;
      if (getConstant(MO) == AArch64::XZR || getConstant(MO) == AArch64::WZR) {
        E.Locations.push_back(MachineOperand::CreateImm(0));
      } else if (Def && (Def->Name->MCOpcode == AArch64::MOVi32imm ||
                         Def->Name->MCOpcode == AArch64::MOVi64imm)) {
        E.Locations.push_back(MachineOperand::CreateImm(Def->Props[0].Int));
      } else if (V && !isArbitrary(V) &&
                 (!MO.getSubReg() || isLowPart(MO.getSubReg()))) {
        unsigned &Number = Numbers[V];
        if (!Number)
          Number = MF.getNewDebugInstrNum();
        R.Debug.NumberedValues[{Number, 0}] = V;
        E.Locations.push_back(MachineOperand::CreateDbgInstrRef(Number, 0));
      } else {
        E.Undef = true;
      }
    }
    // An address that is a constant.
    E.Undef |= MI.isIndirectDebugValue() && E.Locations[0].isImm();
    if (E.Undef)
      E.Locations.clear();
  }
}

bool Importer::importInstruction(const MachineInstr &MI) {
  if (MI.isDebugInstr()) {
    if (HasDebugInfo)
      importDebug(MI);
    return true;
  }
  AtEntry &= MI.isCopy() && MI.getOperand(0).getReg().isVirtual() &&
             MI.getOperand(1).getReg().isPhysical();
  if (MI.isLifetimeMarker() || MI.isPseudoProbe() || MI.isKill() ||
      MI.getOpcode() == TargetOpcode::JUMP_TABLE_DEBUG_INFO)
    return true;
  unsigned Opcode = MI.getOpcode();
  if (MI.isEHLabel())
    return importLabel(MI);
  if (MI.isCopy())
    return importCopy(MI);
  if (MI.isSubregToReg())
    return importSubregToReg(MI);
  if (MI.isRegSequence())
    return importRegSequence(MI);
  if (MI.isInsertSubreg())
    return importInsertSubreg(MI);
  if (MI.isImplicitDef()) {
    Register Def = MI.getOperand(0).getReg();
    // A register that holds nothing from here on, which only an undef use,
    // as of a call argument, may read.
    if (Def.isPhysical()) {
      forgetPhys(Def.asMCReg());
      return true;
    }
    std::optional<Constraint> C =
        Tgt.getConstraint(MRI.getRegClass(Def)->getID());
    if (!C)
      return refuse(MI, "result");
    VRegs[Def] = &makeArbitrary(*C, *B);
    return true;
  }
  // The frame of an invoke's call ends in front of the edges.
  if (Opcode == AArch64::ADJCALLSTACKUP && Invoked &&
      !R.Invokes[Invoked].FrameEnd) {
    R.Invokes[Invoked].FrameEnd = &MI;
    return true;
  }
  // The export carries over what a call has attached.
  if (!MI.isCall() && (MI.getPreInstrSymbol() || MI.getPostInstrSymbol() ||
                       MI.getHeapAllocMarker() || MI.getPCSections() ||
                       MI.getCFIType() || MI.getMMRAMetadata()))
    return refuse(MI, "attached symbol or metadata");

  const MCInstrDesc &Desc = MI.getDesc();
  unsigned NumOperands = Desc.getNumOperands(), NumDefs = Desc.getNumDefs();
  if (MI.isInlineAsm() || MI.getNumOperands() < NumOperands || NumOperands > 31)
    return refuse(MI, "no opcode of MIR");
  // The operands that are no values, and those of them in several registers.
  uint32_t Properties = 0;
  SmallDenseMap<unsigned, MCRegister, 2> Several;
  for (unsigned I = 0; I != NumOperands; ++I) {
    const MachineOperand &MO = MI.getOperand(I);
    if (MO.isMBB())
      continue;
    if (!MO.isReg()) {
      Properties |= 1u << I;
      continue;
    }
    if (!MO.getReg())
      return refuse(MI, "no register");
    if (const TargetRegisterClass *RC = getTupleClass(MO)) {
      Properties |= 1u << I;
      if (MO.isUse() && MO.isTied()) {
        Several[I] = Several.lookup(MI.findTiedOperandIdx(I));
        continue;
      }
      if (MO.isUse() && !Tuples.count(MO.getReg()))
        return refuse(MI, "operand of several registers");
      unsigned Size = 1;
      while (getTupleMember(TRI, *RC->begin(), Size))
        ++Size;
      Several[I] = chooseTuple(*RC, Size);
      continue;
    }
    MCRegister Constant = getConstant(MO);
    if (!Constant)
      continue;
    const TargetRegisterClass *RC = TII.getRegClass(Desc, I);
    if (I < NumDefs || (!MO.isTied() && RC && RC->contains(Constant)))
      Properties |= 1u << I;
  }
  const OperationName *Name = Tgt.getOperation(
      Opcode, Properties, /*IsInvoke=*/false, OrdersFPEnvironment);
  if (!Name || Name->hasTrait(Trait::Terminator)) {
    for (unsigned I = 0; I != NumOperands; ++I)
      if (const MachineOperand &MO = MI.getOperand(I); MO.isReg())
        if (const TargetRegisterClass *RC = TII.getRegClass(Desc, I);
            RC && !Tgt.getConstraint(RC->getID()))
          return refuse(MI, Twine("register class ") + TRI.getRegClassName(RC));
    return refuse(MI, "no opcode of MIR");
  }
  bool IsCall = Name->hasTrait(Trait::Call);
  auto Variadic = drop_begin(MI.operands(), NumOperands);
  if (IsCall && (Variadic.empty() || !Variadic.begin()->isRegMask()))
    return refuse(MI, "call without a register mask");

  Operation &Op = F.createOperation(*Name);
  Op.MemRefs = F.copyArray(MI.memoperands());
  Value *StateResult = nullptr;
  bool Ordered = false, Constant = false, InFrame = false;
  // The properties come first: they say whether a load is one of the frame.
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Kind != OperandSpec::Immediate)
      continue;
    Property &P = Op.Props[Spec.Field];
    if (MCRegister Reg = Several.lookup(Spec.MCOperand))
      P.Reg = Reg.id();
    else if (!getProperty(MI, MI.getOperand(Spec.MCOperand), P))
      return false;
    InFrame |= P.Reg == AArch64::SP ||
               P.Address.Address.Reloc == Relocation::StackAddress;
    if (P.Address.Address.Object &&
        MFI.isImmutableObjectIndex(
            R.FrameIndices.lookup(P.Address.Address.Object)))
      Constant = true;
  }

  RegisterValues Undefs;
  SmallVector<std::pair<MCRegister, Value *>, 2> Held;
  for (const OperandSpec &Spec : Name->Specs) {
    switch (Spec.Kind) {
    case OperandSpec::ReadState: {
      Value *State;
      if (!Name->findSpec(OperandSpec::AntiDependencyState)) {
        State = &flushLoads();
      } else {
        // A volatile or atomic load, or one that nothing describes, is ordered
        // like an effect: two of them are never one.
        Constant |= MI.isDereferenceableInvariantLoad();
        Ordered = !Constant && MI.hasOrderedMemoryRef();
        State = Ordered     ? &flushLoads()
                : !Constant ? Effect
                : InFrame   ? &getFrameState()
                            : &getArbitraryState();
      }
      Op.addOperand(Constraint::state(), State);
      break;
    }
    case OperandSpec::ReadRegister: {
      Value *V;
      Constraint C;
      if (Spec.IsFixedReg) {
        MCRegister Reg = Spec.RegOrClass;
        const MachineOperand *MO =
            MI.findRegisterUseOperand(Reg, /*TRI=*/nullptr);
        if (!MO || MO->isUndef() || !(V = findPhys(Reg)))
          return refuse(MI, Twine("use of ") + TRI.getName(Reg));
        C = *Tgt.getConstraint(Reg);
      } else {
        if (!(V = getUse(MI, MI.getOperand(Spec.MCOperand), Undefs)))
          return false;
        C = *Tgt.getConstraint(unsigned(Spec.RegOrClass));
      }
      Op.addOperand(C, V);
      break;
    }
    case OperandSpec::WriteState:
    case OperandSpec::AntiDependencyState:
      StateResult = &Op.addResult(Constraint::state());
      break;
    case OperandSpec::WriteRegister: {
      Constraint Type = Spec.IsFixedReg
                            ? *Tgt.getConstraint(MCRegister(Spec.RegOrClass))
                            : *Tgt.getConstraint(unsigned(Spec.RegOrClass));
      Type.EarlyClobber = Spec.EarlyClobber;
      Type.TiedTo = Spec.TiedTo;
      Value &Result = Op.addResult(Type);
      if (Spec.TiedTo >= 0)
        Op.Operands[Spec.TiedTo]->C.TiedTo = Result.Number;
      if (Spec.IsFixedReg) {
        Held.push_back({Spec.RegOrClass, &Result});
        break;
      }
      // A result in a physical register is a value that the register holds:
      // what reads it there makes allocation put it there.
      const MachineOperand &Def = MI.getOperand(Spec.MCOperand);
      if (Def.getSubReg())
        return refuse(MI, "result");
      if (Def.getReg().isVirtual())
        VRegs[Def.getReg()] = &Result;
      else if (Tgt.getConstraint(Def.getReg().asMCReg()))
        Held.push_back({Def.getReg().asMCReg(), &Result});
      else
        return refuse(MI, "result");
      break;
    }
    default:
      break;
    }
  }

  for (unsigned I = 0; I != NumOperands; ++I) {
    MCRegister Reg = Several.lookup(I);
    if (!Reg)
      continue;
    Register Virtual = MI.getOperand(I).getReg();
    if (I >= NumDefs) {
      auto It = Tuples.find(Virtual);
      if (It == Tuples.end())
        return refuse(MI, "operand of several registers");
      for (auto [Index, V] : enumerate(It->second))
        Op.addOperand(*Tgt.getConstraint(getTupleMember(TRI, Reg, Index)), V);
      continue;
    }
    Tuple Members;
    while (MCRegister Member = getTupleMember(TRI, Reg, Members.size()))
      Members.push_back(&Op.addResult(*Tgt.getConstraint(Member)));
    Tuples[Virtual] = std::move(Members);
  }

  // The registers a call takes its arguments in and returns in are operands
  // of the instruction alone. What another opcode does not say of its
  // registers, MIR does not know.
  for (const MachineOperand &MO : Variadic) {
    if (MO.isRegMask() && IsCall)
      continue;
    if (!MO.isReg() || !MO.isImplicit())
      return refuse(MI, "operand the opcode does not declare");
    MCRegister Reg = MO.getReg().asMCReg();
    if (Reg == AArch64::SP || Reg == AArch64::FPCR)
      continue;
    if (!IsCall) {
      if (!(MO.isDef() ? Desc.hasImplicitDefOfPhysReg(Reg)
                       : Desc.hasImplicitUseOfPhysReg(Reg)))
        return refuse(MI, Twine("operand ") + TRI.getName(Reg));
      continue;
    }
    // The link register is among what the call clobbers.
    if (Reg == AArch64::LR && MO.isDef())
      continue;
    std::optional<Constraint> C = Tgt.getConstraint(Reg);
    if (!C || Reg == AArch64::NZCV)
      return refuse(MI, Twine("operand ") + TRI.getName(Reg));
    if (MO.isDef()) {
      Held.push_back({Reg, &Op.addResult(*C)});
      continue;
    }
    // An argument that nobody chose is none.
    if (MO.isUndef())
      continue;
    Value *V = findPhys(Reg);
    if (!V)
      return refuse(MI, Twine("argument ") + TRI.getName(Reg));
    Op.addOperand(*C, V);
  }
  if (IsCall) {
    // A register that is preserved says so of its parts; one that is not says
    // nothing of the low half of it that may be.
    const uint32_t *Mask = Variadic.begin()->getRegMask();
    const RegisterTable &Regs = Tgt.getRegisters();
    RegUnits Preserved;
    for (unsigned Reg = 1, E = TRI.getNumRegs(); Reg != E; ++Reg)
      if (!MachineOperand::clobbersPhysReg(Mask, Reg))
        Preserved |= Regs.getUnits(Reg);
    Op.Props[Name->Fields.size() - 1].Units =
        ~Preserved | Regs.getUnits(AArch64::LR);
    R.Calls[&Op] = &MI;
    LostCopy |= !UnreadCopies.empty();
    UnreadCopies.clear();
    Phys.clear();
  }
  if (InFrame && MFI.hasVarSizedObjects() &&
      !Name->findSpec(OperandSpec::ReadState))
    for (const Property &P : ArrayRef(Op.Props, Name->Fields.size()))
      if (P.Reg == AArch64::SP)
        return refuse(MI, "stack pointer that changes");
  if (InFrame || IsCall)
    Op.addOperand(Constraint::state(), &getFrameState());
  append(Op, &MI);

  if (StateResult) {
    if (Ordered || !Name->findSpec(OperandSpec::AntiDependencyState))
      Effect = StateResult;
    else if (!Constant)
      Loads.push_back(StateResult);
  }
  for (auto [Reg, Result] : Held)
    setPhys(Reg, *Result);
  if (IsCall && InvokeBegin)
    return importInvoke(MI, Op);
  return true;
}

// The labels around an invoke, and that of a landing pad, which its block
// has already.
bool Importer::importLabel(const MachineInstr &MI) {
  const MachineBasicBlock &MBB = *MI.getParent();
  MCSymbol *Label = MI.getOperand(0).getMCSymbol();
  if (MBB.isEHPad() &&
      Label == MF.getLandingPads()[PadInfos.lookup(&MBB)].LandingPadLabel)
    return true;
  if (InvokeBegin) {
    if (Label != InvokeEnd || !Invoked || !R.Invokes[Invoked].FrameEnd)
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
bool Importer::importInvoke(const MachineInstr &MI, Operation &Call) {
  const MachineBasicBlock &MBB = *MI.getParent();
  const OperationName *Invoke = Tgt.getOperation(
      MI.getOpcode(), MI.getOpcode() == AArch64::BL, /*IsInvoke=*/true);
  if (Invoked || !Invoke)
    return refuse(MI, "invoke of this kind");
  if (!MBB.isSuccessor(InvokePad))
    return refuse(MI, "invoke of a landing pad that is no successor");
  Invoked = &Call;
  Call.Name = Invoke;
  R.Invokes[&Call] = {InvokeBegin, InvokeEnd, nullptr};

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
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn :
       InvokePad->liveins()) {
    // The unwinder writes the register even where the callee preserves it.
    Call.Props[Invoke->Fields.size() - 1].Units |=
        Tgt.getRegisters().getUnits(LiveIn.PhysReg);
    Pad.addArgument(Constraint::fixedReg(LiveIn.PhysReg));
    Unwind.addOperand(&makeArbitrary(
        Constraint::regClass(AArch64::GPR64commonRegClassID), *B));
  }
  insertAtEnd(Pad, F.createOperation(*Tgt.getOperation(AArch64::B)));
  Edges.push_back({&Pad.addSuccessor(Body), &MBB, InvokePad});

  Continuations[&MBB] = &Normal;
  B = &Normal;
  return true;
}

BlockEdge &Importer::addEdge(const MachineBasicBlock &Source,
                             const MachineBasicBlock &Dest) {
  BlockEdge &Edge = B->addSuccessor(*Blocks.lookup(&Dest));
  Edges.push_back({&Edge, &Source, &Dest});
  return Edge;
}

// A return, or a jump to another function, which returns for this one: its
// results are what the function returns.
bool Importer::importReturn(const MachineInstr &MI, Value &State) {
  BlockEdge *Edge;
  if (!MI.isCall()) {
    append(Tgt.build(F, MI.getOpcode(), {}), &MI);
    Edge = &B->addSuccessor(*Exit);
    Edge->addOperand(&State);
    for (const MachineOperand &MO : MI.operands()) {
      if (!MO.isReg() || !MO.isUse())
        continue;
      MCRegister Reg = MO.getReg().asMCReg();
      Value *V;
      if (MO.isUndef()) {
        // Bits nobody chose, of the register's kind.
        Constraint C = *Tgt.getConstraint(Reg);
        unsigned Bits = Tgt.getVectorBits(C);
        V = &makeArbitrary(
            Constraint::regClass(Bits == 128  ? AArch64::FPR128RegClassID
                                 : Bits == 64 ? AArch64::FPR64RegClassID
                                              : AArch64::GPR64commonRegClassID,
                                 C.SubReg),
            *B);
      } else if (!(V = findPhys(Reg))) {
        return refuse(MI, Twine("no value in ") + TRI.getName(Reg));
      }
      Edge->addOperand(V);
    }
    return true;
  }

  unsigned NumOperands = MI.getDesc().getNumOperands();
  auto Variadic = drop_begin(MI.operands(), NumOperands);
  if (Variadic.empty() || !Variadic.begin()->isRegMask())
    return refuse(MI, "call without a register mask");
  uint32_t Properties = 0;
  for (unsigned I = 0; I != NumOperands; ++I)
    if (!MI.getOperand(I).isReg())
      Properties |= 1u << I;
  const OperationName *Name = Tgt.getOperation(MI.getOpcode(), Properties);
  if (!Name || Name->Shape != ControlFlow::Exit)
    return refuse(MI, "no opcode of MIR");
  Operation &Op = F.createOperation(*Name);
  Op.MemRefs = F.copyArray(MI.memoperands());
  RegisterValues Undefs;
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Kind == OperandSpec::ReadState) {
      Op.addOperand(Constraint::state(), &State);
    } else if (Spec.Kind == OperandSpec::WriteState) {
      Op.addResult(Constraint::state());
    } else if (Spec.Kind == OperandSpec::Immediate) {
      if (!getProperty(MI, MI.getOperand(Spec.MCOperand), Op.Props[Spec.Field]))
        return false;
    } else if (Spec.Kind == OperandSpec::ReadRegister) {
      Value *V = getUse(MI, MI.getOperand(Spec.MCOperand), Undefs);
      if (!V)
        return false;
      Op.addOperand(*Tgt.getConstraint(unsigned(Spec.RegOrClass)), V);
    }
  }
  R.Calls[&Op] = &MI;
  for (const MachineOperand &MO : drop_begin(Variadic)) {
    if (MO.isReg() && MO.getReg() == AArch64::FPCR)
      continue;
    if (!MO.isReg() || !MO.isUse())
      return refuse(MI, "operand");
    MCRegister Reg = MO.getReg().asMCReg();
    if (Reg == AArch64::SP || MO.isUndef())
      continue;
    std::optional<Constraint> C = Tgt.getConstraint(Reg);
    Value *V = C ? findPhys(Reg) : nullptr;
    if (!V)
      return refuse(MI, Twine("argument ") + TRI.getName(Reg));
    Op.addOperand(*C, V);
  }
  append(Op, &MI);
  Edge = &B->addSuccessor(*Exit);
  Edge->addOperand(Op.Results[0]);
  for (MCRegister Reg : R.ReturnRegs)
    Edge->addOperand(&Op.addResult(*Tgt.getConstraint(Reg)));
  return true;
}

// A jump through a table, to an address in a register: an edge per successor,
// and for each entry of the table the edge it takes. The instruction that
// computes the address names the table.
bool Importer::importTableJump(const MachineBasicBlock &MBB,
                               const MachineInstr &MI) {
  const MachineInstr *Dest = MRI.getVRegDef(MI.getOperand(0).getReg());
  while (Dest && Dest->isCopy() && Dest->getOperand(1).getReg().isVirtual())
    Dest = MRI.getVRegDef(Dest->getOperand(1).getReg());
  if (!Dest || (Dest->getOpcode() != AArch64::JumpTableDest32 &&
                Dest->getOpcode() != AArch64::JumpTableDest16 &&
                Dest->getOpcode() != AArch64::JumpTableDest8))
    return refuse(MI, "jump without a jump table");
  unsigned Table = Dest->getOperand(4).getIndex();
  if (!UsedTables.insert(Table).second)
    return refuse(MI, "jump table of several blocks");
  RegisterValues Undefs;
  Value *Target = getUse(MI, MI.getOperand(0), Undefs);
  if (!Target)
    return false;
  append(Tgt.build(F, AArch64::BR, {*Target}), &MI);
  AArch64ImportedFunction::JumpTable &Info = R.JumpTables[B];
  Info.Index = Table;
  SmallVector<uint32_t, 8> Probabilities;
  DenseMap<const MachineBasicBlock *, unsigned> EdgeOf;
  for (auto I = MBB.succ_begin(), E = MBB.succ_end(); I != E; ++I) {
    if (!EdgeOf.try_emplace(*I, EdgeOf.size()).second)
      return refuse(MI, "two edges to one block");
    addEdge(MBB, **I);
    Info.Dests.push_back(*I);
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

// A conditional branch, on the flags or on a register, and where control goes
// if it is not taken.
bool Importer::importBranch(const MachineBasicBlock &MBB,
                            const MachineInstr &MI,
                            const MachineBasicBlock &Other) {
  unsigned Last = MI.getDesc().getNumOperands() - 1;
  const MachineBasicBlock &Taken = *MI.getOperand(Last).getMBB();
  if (&Taken == &Other)
    return refuse(MI, "two edges to one block");
  SmallVector<AArch64Source, 3> Sources;
  RegisterValues Undefs;
  for (unsigned I = 0; I != Last; ++I) {
    const MachineOperand &MO = MI.getOperand(I);
    if (MO.isImm()) {
      Sources.push_back(MO.getImm());
      continue;
    }
    MCRegister Constant = getConstant(MO);
    if (Constant && isZeroRegister(Constant)) {
      Sources.push_back(Constant);
      continue;
    }
    Value *V = getUse(MI, MO, Undefs);
    if (!V)
      return false;
    Sources.push_back(*V);
  }
  uint32_t Properties = 0;
  for (unsigned I = 0; I != Last; ++I)
    if (!Sources[I].V)
      Properties |= 1u << I;
  const OperationName *Name = Tgt.getOperation(MI.getOpcode(), Properties);
  if (!Name || Name->Shape != ControlFlow::Conditional)
    return refuse(MI, "no opcode of MIR");
  Operation &Op = F.createOperation(*Name);
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Kind == OperandSpec::Immediate) {
      Op.Props[Spec.Field].Int = Sources[Spec.MCOperand].Int;
      Op.Props[Spec.Field].Reg = Sources[Spec.MCOperand].Reg.id();
    } else if (Spec.Kind == OperandSpec::ReadRegister) {
      if (!Spec.IsFixedReg) {
        Op.addOperand(*Tgt.getConstraint(unsigned(Spec.RegOrClass)),
                      Sources[Spec.MCOperand].V);
        continue;
      }
      Value *Flags = findPhys(Spec.RegOrClass);
      if (!Flags)
        return refuse(MI, "flags without a definition in the block");
      Op.addOperand(Constraint::fixedReg(Spec.RegOrClass), Flags);
    } else if (Spec.Kind != OperandSpec::BranchTarget) {
      return refuse(MI, "branch of this kind");
    }
  }
  append(Op, &MI);
  uint32_t Probabilities[2];
  unsigned I = 0;
  for (const MachineBasicBlock *Dest : {&Taken, &Other}) {
    addEdge(MBB, *Dest);
    Probabilities[I++] =
        MBB.getSuccProbability(find(MBB.successors(), Dest)).getNumerator();
  }
  B->Props.HasProbabilities = true;
  B->Props.Probabilities = F.copyArray(ArrayRef<uint32_t>(Probabilities));
  return true;
}

bool Importer::importTerminators(const MachineBasicBlock &MBB) {
  SmallVector<const MachineInstr *, 2> Terminators;
  for (const MachineInstr &MI : MBB.terminators())
    if (!MI.isDebugInstr())
      Terminators.push_back(&MI);
  // The landing pad has its edge from the invoke.
  SmallVector<const MachineBasicBlock *, 2> Successors;
  for (const MachineBasicBlock *Successor : MBB.successors())
    if (!Successor->isEHPad())
      Successors.push_back(Successor);
  Value &End = flushLoads();
  EndStates[&MBB] = &End;

  auto Jump = [&](const MachineBasicBlock &Dest, const MachineInstr *MI) {
    append(F.createOperation(*Tgt.getOperation(AArch64::B)), MI);
    addEdge(MBB, Dest);
    return true;
  };
  if (Terminators.empty()) {
    if (Successors.size() == 1)
      return Jump(*Successors.front(), nullptr);
    if (!Successors.empty())
      return refuse("block without a branch that has several successors");
    Operation &Op = F.createOperation(Tgt.getUnreachable());
    Op.addOperand(Constraint::state(), &End);
    Op.addResult(Constraint::state());
    append(Op);
    return true;
  }
  const MachineInstr &First = *Terminators.front();
  if (Terminators.size() == 1) {
    if (First.getOpcode() == AArch64::BR)
      return importTableJump(MBB, First);
    if (First.getOpcode() == AArch64::B && Successors.size() == 1)
      return Jump(*First.getOperand(0).getMBB(), &First);
    if (First.isReturn())
      return importReturn(First, End);
    if (First.isConditionalBranch() && Successors.size() == 2) {
      const MachineBasicBlock *Taken =
          First.getOperand(First.getDesc().getNumOperands() - 1).getMBB();
      return importBranch(MBB, First,
                          *Successors[Successors[0] == Taken ? 1 : 0]);
    }
  }
  if (Terminators.size() == 2 && First.isConditionalBranch() &&
      Terminators[1]->getOpcode() == AArch64::B && Successors.size() == 2)
    return importBranch(MBB, First, *Terminators[1]->getOperand(0).getMBB());
  return refuse(First, "terminators of this kind");
}

bool Importer::importBlock(const MachineBasicBlock &MBB) {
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
  if (MBB.isEHPad()) {
    unsigned I = B->Arguments.size() - range_size(MBB.liveins());
    for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MBB.liveins())
      setPhys(LiveIn.PhysReg, *B->Arguments[I++]);
  }
  // Flags that live into the block are those that every predecessor ends
  // with, one value: the flags are no block argument.
  if (&MBB != &MF.front() && MBB.isLiveIn(AArch64::NZCV)) {
    Value *Flags = EndFlags.lookup(*MBB.pred_begin());
    if (!Flags || any_of(MBB.predecessors(), [&](const MachineBasicBlock *P) {
          return EndFlags.lookup(P) != Flags;
        }))
      return refuse("flags that live into a block from several definitions");
    setPhys(AArch64::NZCV, *Flags);
  }
  for (const MachineInstr &Phi : MBB.phis())
    noteNumbers(Phi);
  for (auto I = MBB.getFirstNonPHI(), E = MBB.getFirstTerminator(); I != E;
       ++I) {
    const Value *Before = Effect;
    if (!importInstruction(*I))
      return false;
    noteNumbers(*I);
    // Debug instructions keep their place among the effects, whose order the
    // schedule keeps.
    if (const Operation *Op = Effect->getDefiningOperation();
        HasDebugInfo && Effect != Before && Op)
      R.Debug.Order.push_back({Op->Parent, Op, nullptr, false});
    if (LostCopy)
      return refuse(*I, "copy into a register that nothing reads");
  }
  if (InvokeBegin)
    return refuse("invoke across blocks");
  if (any_of(MBB.successors(), [&](const MachineBasicBlock *Successor) {
        return Successor->isEHPad() && Successor != InvokePad;
      }))
    return refuse("landing pad without an invoke");
  EndFlags[&MBB] = findPhys(AArch64::NZCV);
  if (!importTerminators(MBB))
    return false;
  if (LostCopy || !UnreadCopies.empty())
    return refuse("copy into a register that nothing reads");
  return true;
}

bool Importer::fillEdges() {
  for (const PendingEdge &Pending : Edges) {
    // From a landing pad in front of the block of one: the state and the
    // registers that it has, with the values that the invoke's block gives
    // its PHIs, which only what is in front of the invoke is.
    Block &Source = *Pending.Edge->Source;
    bool FromPad = Source.Props.LandingPad;
    const Block *Normal = Continuations.lookup(Pending.Source);
    Pending.Edge->addOperand(FromPad ? Source.Arguments[0]
                                     : EndStates.lookup(Pending.Source));
    for (const MachineInstr &Phi : Pending.Dest->phis()) {
      const MachineOperand *Incoming = nullptr;
      for (unsigned I = 1, E = Phi.getNumOperands(); I != E; I += 2)
        if (Phi.getOperand(I + 1).getMBB() == Pending.Source)
          Incoming = &Phi.getOperand(I);
      if (!Incoming || Incoming->getSubReg())
        return refuse(Phi, "operand");
      Value *V;
      if (Incoming->isUndef()) {
        V = &makeArbitrary(
            *Tgt.getConstraint(MRI.getRegClass(Incoming->getReg())->getID()),
            Source);
      } else if (MCRegister Constant = getConstant(*Incoming)) {
        V = &materialize(Constant, Source, nullptr);
      } else if (!(V = VRegs.lookup(Incoming->getReg()))) {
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

// A copy of what V has in the low 64 bits, or of V, into a vector register of
// Bits bits.
Operation &Importer::makeWidthMove(Value &V, unsigned Bits) {
  unsigned Class =
      Bits == 128 ? AArch64::FPR128RegClassID : AArch64::FPR64RegClassID;
  Operation &Move = Tgt.buildCopy(F, V, Class);
  unsigned SubReg = V.Type.SubReg ? V.Type.SubReg : unsigned(AArch64::dsub);
  Move.Operands[0]->C = Constraint::regClass(
      Bits == 128 ? AArch64::FPR64RegClassID : AArch64::FPR128RegClassID,
      Bits == 128 ? V.Type.SubReg : SubReg);
  Move.Results[0]->Type = Constraint::regClass(
      Class, Bits == 128 || SubReg != AArch64::dsub ? SubReg : 0);
  return Move;
}

// A value in a D register that an operand which is overwritten reads as a Q
// register, as the first lane that the others are inserted behind, is defined
// as the low half of one.
void Importer::widenTiedValues() {
  for (Block *Blk : F.Blocks)
    for (Operation *Op : Blk->Operations)
      for (Operand *O : Op->Operands) {
        Constraint &Type = O->get()->Type;
        const Operation *Def = O->get()->getDefiningOperation();
        if (O->C.TiedTo < 0 || Tgt.getVectorBits(O->C) != 128 ||
            Tgt.getVectorBits(Type) != 64 || !Def ||
            Type.Kind != Constraint::RegClass || Type.TiedTo >= 0)
          continue;
        unsigned Class = Tgt.getVectorClass(Type.Class, 128);
        if (Class == NoClass)
          continue;
        Type.Class = Class;
        if (!Type.SubReg)
          Type.SubReg = AArch64::dsub;
        if (Def->Name == &GenericOp::Arbitrary)
          Def->Props[0].RegClass = Class;
      }
}

// A vector register read at another width than its value has: an untied
// operand of a class reads the low part of a wider value in place, or a
// narrower value as the register around it, whose bits above it nobody chose;
// a tied or fixed operand and an edge read a move of the value to their width.
bool Importer::matchVectorWidths() {
  widenTiedValues();
  for (Block *Blk : F.Blocks) {
    SmallVector<Operation *, 16> Ops(Blk->Operations.begin(),
                                     Blk->Operations.end());
    for (Operation *Op : Ops) {
      for (Operand *O : Op->Operands) {
        unsigned Bits = Tgt.getVectorBits(O->C);
        unsigned ValueBits = Tgt.getVectorBits(O->get()->Type);
        if (!Bits || !ValueBits || Bits == ValueBits)
          continue;
        Constraint &C = O->C;
        if (C.Kind == Constraint::RegClass && C.TiedTo < 0) {
          unsigned Class = Tgt.getVectorClass(C.Class, ValueBits);
          if (C.OuterClass != NoClass || Class == NoClass)
            return refuse(Twine(Op->Name->Name) + ": operand of class " +
                          Tgt.getRegisters().getClassName(C.Class) +
                          " at another width");
          if (ValueBits > Bits) {
            if (!C.SubReg)
              C.SubReg = AArch64::dsub;
          } else {
            C.OuterClass = C.Class;
          }
          C.Class = Class;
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
        unsigned Bits = Tgt.getVectorBits(Edge->Dest->Arguments[I]->Type);
        unsigned ValueBits = Tgt.getVectorBits(V.Type);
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

std::string Importer::run() {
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
  if (!fillEdges() || !matchVectorWidths())
    return Refusal;
  if (HasDebugInfo)
    locateDebugValues();
  F.Blocks.push_back(Exit);
  sortIntoDefinitionOrder(F);
  return std::string();
}
} // namespace llvm::lindwurm

std::string
lindwurm::importAArch64MachineFunction(MachineFunction &MF,
                                       const AArch64Target &Tgt,
                                       AArch64ImportedFunction &Result) {
  Result.F = std::make_unique<MIFunction>(Tgt, MF.getSubtarget());
  Result.F->Name = MF.getName().str();
  return Importer(MF, Tgt, Result).run();
}
