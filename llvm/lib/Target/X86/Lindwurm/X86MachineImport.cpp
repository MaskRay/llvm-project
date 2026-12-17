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
// register, another name of the value it copies. What a physical register
// holds is followed through each block, so that the instructions that read
// and write fixed registers read and define values. A PHI is a block argument.
//
// Memory and other effects are ordered by state: an effect reads the state
// after the effect in front of it and after the loads in between, each of
// which reads the state of that effect alone. A load of memory that nothing
// writes reads the arbitrary state, and an access to the frame also reads
// the frame-ready state.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86MachineIR.h"
#include "X86Subtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/CodeGen/MachineConstantPool.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Importer {
  MachineFunction &MF;
  const X86Target &Tgt;
  X86ImportedFunction &R;
  MIFunction &F;
  const TargetRegisterInfo &TRI;
  const MachineRegisterInfo &MRI;
  const MachineFrameInfo &MFI;
  std::string Refusal;

  DenseMap<const MachineBasicBlock *, Block *> Blocks;
  DenseMap<Register, Value *> VRegs;
  DenseMap<int, StackObject *> Slots;
  // The state each block ends in.
  DenseMap<const MachineBasicBlock *, Value *> EndStates;
  // The flags each block ends with, for a successor that they live into.
  DenseMap<const MachineBasicBlock *, Value *> EndFlags;
  // The block that jumps through each jump table.
  DenseMap<unsigned, const MachineBasicBlock *> TableBlocks;
  struct PendingEdge {
    BlockEdge *Edge;
    const MachineBasicBlock *Source, *Dest;
  };
  std::vector<PendingEdge> Edges;
  SmallVectorImpl<MCRegister> &ReturnRegs;
  Block *Exit = nullptr;
  Value *StackPointer = nullptr;
  Value *FrameState = nullptr;
  Value *ArbitraryState = nullptr;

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
  // Between the pseudo instructions around a call: the operands of the first,
  // the slot of the arguments in memory, the virtual registers that hold the
  // stack pointer as their address, and the call.
  bool InCallFrame = false;
  std::array<int64_t, 5> CallFrame = {};
  StackObject *Outgoing = nullptr;
  SmallVector<Register, 2> OutgoingBases;
  const Operation *FramedCall = nullptr;

  bool refuse(const Twine &Why) {
    if (Refusal.empty())
      Refusal = Why.str();
    return false;
  }
  bool refuse(const MachineInstr &MI, const Twine &Why) {
    return refuse(Twine(Tgt.getMCInstrInfo().getName(MI.getOpcode())) + ": " +
                  Why);
  }

  void append(Operation &Op) {
    B->Operations.push_back(F.Alloc, &Op);
    Op.Parent = B;
  }
  // The register class of MIR that holds what the registers of RC hold, with
  // the part of it that they are; false if MIR has none.
  bool getConstraint(const TargetRegisterClass &RC, Constraint &C);
  Constraint getFixedConstraint(MCRegister Reg, bool Whole);
  Value &makeArbitrary(const Constraint &C, Block &In);
  Value &getFrameState();
  Value &getArbitraryState();
  // The state an effect reads, after the loads since the last one.
  Value &flushLoads();

  Value *findPhys(MCRegister Reg);
  void setPhys(MCRegister Reg, Value &V);
  void clearPhys();
  // What a use of a virtual register reads; null after a refusal.
  Value *getUse(const MachineInstr &MI, const MachineOperand &MO,
                DenseMap<Register, Value *> &Undefs);
  StackObject &getSlot(int FrameIndex);
  bool getSymbol(const MachineInstr &MI, const MachineOperand &MO, bool RipBase,
                 ConstantAddress &Address);
  // The address at operand First of MI, with whether it is in the frame and
  // whether nothing ever writes what is there.
  bool getAddress(const MachineInstr &MI, unsigned First,
                  DenseMap<Register, Value *> &Undefs, AddressMode &Mode,
                  Value *&Base, Value *&Index, bool &InFrame, bool &Constant);

  bool checkFunction();
  bool createBlocks();
  bool importBlock(const MachineBasicBlock &MBB);
  bool importCopy(const MachineInstr &MI);
  bool importSubregToReg(const MachineInstr &MI);
  bool importWidenedCondition(const MachineInstr &MI);
  bool importInstruction(const MachineInstr &MI);
  bool importTailCall(const MachineInstr &MI, Value &State);
  bool importTableJump(const MachineBasicBlock &MBB, const MachineInstr &MI);
  bool findTableBlocks();
  bool importTerminators(const MachineBasicBlock &MBB);
  BlockEdge &addEdge(const MachineBasicBlock &Source,
                     const MachineBasicBlock &Dest);
  bool fillEdges();

public:
  Importer(MachineFunction &MF, const X86Target &Tgt, X86ImportedFunction &R)
      : MF(MF), Tgt(Tgt), R(R), F(*R.F),
        TRI(*MF.getSubtarget().getRegisterInfo()), MRI(MF.getRegInfo()),
        MFI(MF.getFrameInfo()), ReturnRegs(R.ReturnRegs) {}
  std::string run();
};
} // namespace

static bool isLowPart(unsigned SubReg) {
  return SubReg == X86::sub_8bit || SubReg == X86::sub_16bit ||
         SubReg == X86::sub_32bit;
}

static bool isGeneralPurpose(MCRegister Reg) {
  return X86::GR64RegClass.contains(Reg) || X86::GR32RegClass.contains(Reg) ||
         X86::GR16RegClass.contains(Reg) || X86::GR8RegClass.contains(Reg);
}

static bool isHighByte(MCRegister Reg) {
  return Reg == X86::AH || Reg == X86::BH || Reg == X86::CH || Reg == X86::DH;
}

// A register that holds values: no stack or instruction pointer, no segment,
// mask or x87 register.
static bool holdsValues(MCRegister Reg) {
  if (isGeneralPurpose(Reg))
    return !isHighByte(Reg) && getX86SubSuperRegister(Reg, 64) != X86::RSP &&
           getX86SubSuperRegister(Reg, 64) != X86::RIP;
  return X86::VR128XRegClass.contains(Reg) ||
         X86::VR256XRegClass.contains(Reg) || X86::VR512RegClass.contains(Reg);
}

// Whether V is the flags of a comparison of floating-point numbers, whose
// readers test a condition marked so.
static bool isFloatFlags(const Value *V) {
  const Operation *Def = V ? V->getDefiningOperation() : nullptr;
  if (!Def)
    return false;
  StringRef Name = Def->Name->Name;
  Name.consume_front("V");
  Name.consume_front("U");
  return Name.starts_with("COMIS");
}

bool Importer::getConstraint(const TargetRegisterClass &RC, Constraint &C) {
  MCRegister First = *RC.begin();
  OperandSpec Spec;
  Spec.Kind = OperandSpec::WriteRegister;
  if (X86::GR64RegClass.contains(First))
    Spec.RegOrClass = X86::GR64RegClassID;
  else if (X86::GR32RegClass.contains(First))
    Spec.RegOrClass = X86::GR32RegClassID;
  else if (X86::GR16RegClass.contains(First))
    Spec.RegOrClass = X86::GR16RegClassID;
  else if (X86::GR8RegClass.contains(First) && !isHighByte(First))
    Spec.RegOrClass = X86::GR8RegClassID;
  else if (X86::VR128XRegClass.contains(First))
    Spec.RegOrClass =
        RC.contains(X86::XMM16) ? X86::VR128XRegClassID : X86::VR128RegClassID;
  else if (X86::VR256XRegClass.contains(First))
    Spec.RegOrClass =
        RC.contains(X86::YMM16) ? X86::VR256XRegClassID : X86::VR256RegClassID;
  else if (X86::VR512RegClass.contains(First))
    Spec.RegOrClass = X86::VR512RegClassID;
  else
    return refuse(Twine("register class ") + TRI.getRegClassName(&RC));
  C = makeX86ResultConstraint(Spec);
  return true;
}

// Whole: the 64-bit register of a general-purpose one, as the arguments of
// the entry and of the exit are.
Constraint Importer::getFixedConstraint(MCRegister Reg, bool Whole) {
  if (Whole && isGeneralPurpose(Reg))
    return Constraint::fixedReg(getX86SubSuperRegister(Reg, 64));
  OperandSpec Spec;
  Spec.Kind = OperandSpec::ReadRegister;
  Spec.IsFixedReg = true;
  Spec.RegOrClass = Reg;
  return makeX86OperandConstraint(Spec);
}

Value &Importer::makeArbitrary(const Constraint &C, Block &In) {
  Operation &Op = F.createOperation(GenericOp::Arbitrary);
  Op.Props[0].RegClass = C.Class;
  Constraint Type = Constraint::regClass(C.Class, C.SubReg);
  Value &V = Op.addResult(Type);
  insertAtEnd(In, Op);
  return V;
}

Value &Importer::getFrameState() {
  if (FrameState)
    return *FrameState;
  Block &Entry = F.getEntry();
  Operation &Setup = F.createOperation(GenericOp::FrameSetup);
  Setup.addOperand(Constraint::state(), Entry.Arguments[0]);
  FrameState = &Setup.addResult(Constraint::state());
  Entry.Operations.insert(F.Alloc, 0, &Setup);
  Setup.Parent = &Entry;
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

// Whether V is what an instruction wrote as 32 bits, which cleared the rest of
// its register. A block argument, the result of a call, or a value that is
// only read as 32 bits need not have.
static bool clearsUpperHalf(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name != &GenericOp::Arbitrary &&
         !Def->hasTrait(Trait::Call) && V.Type.SubReg == X86::sub_32bit;
}

Value *Importer::findPhys(MCRegister Reg) {
  for (auto [Held, V] : Phys) {
    // The register, the low part of a wider one, or all of a 64-bit register
    // whose low half an instruction wrote, which cleared the rest.
    if (Held == Reg ||
        (TRI.isSuperRegister(Reg, Held) &&
         isLowPart(TRI.getSubRegIndex(Held, Reg))) ||
        (TRI.isSubRegister(Reg, Held) &&
         TRI.getSubRegIndex(Reg, Held) == X86::sub_32bit &&
         clearsUpperHalf(*V))) {
      erase(UnreadCopies, Held);
      return V;
    }
  }
  return nullptr;
}

void Importer::setPhys(MCRegister Reg, Value &V) {
  erase_if(Phys, [&](const std::pair<MCRegister, Value *> &Entry) {
    if (!TRI.regsOverlap(Entry.first, Reg))
      return false;
    LostCopy |= is_contained(UnreadCopies, Entry.first);
    return true;
  });
  Phys.push_back({Reg, &V});
}

void Importer::clearPhys() {
  LostCopy |= !UnreadCopies.empty();
  UnreadCopies.clear();
  Phys.clear();
}

Value *Importer::getUse(const MachineInstr &MI, const MachineOperand &MO,
                        DenseMap<Register, Value *> &Undefs) {
  Register Reg = MO.getReg();
  if (!Reg.isVirtual()) {
    refuse(MI, Twine("operand ") + TRI.getName(Reg));
    return nullptr;
  }
  if (MO.getSubReg() && !isLowPart(MO.getSubReg())) {
    refuse(MI, Twine("subregister ") + TRI.getSubRegIndexName(MO.getSubReg()));
    return nullptr;
  }
  if (MO.isUndef()) {
    // The uses of one instruction read the same bits.
    Value *&V = Undefs[Reg];
    if (!V) {
      Constraint C;
      if (!getConstraint(*MRI.getRegClass(Reg), C))
        return nullptr;
      V = &makeArbitrary(C, *B);
    }
    return V;
  }
  Value *V = VRegs.lookup(Reg);
  if (!V)
    refuse(MI, "use without a definition in front");
  return V;
}

StackObject &Importer::getSlot(int FrameIndex) {
  StackObject *&Slot = Slots[FrameIndex];
  if (Slot)
    return *Slot;
  Slot = &F.createStackObject(MFI.getObjectSize(FrameIndex),
                              MFI.getObjectAlign(FrameIndex).value());
  if (MFI.isFixedObjectIndex(FrameIndex)) {
    Slot->HasIncomingOffset = true;
    // From the stack pointer at the entry, which points to the return address.
    Slot->IncomingOffset = MFI.getObjectOffset(FrameIndex) + 8;
  }
  R.FrameIndices[Slot] = FrameIndex;
  return *Slot;
}

bool Importer::getSymbol(const MachineInstr &MI, const MachineOperand &MO,
                         bool RipBase, ConstantAddress &Address) {
  SmallString<64> Name;
  if (MO.isGlobal()) {
    Name = MO.getGlobal()->getName();
    if (Name.empty())
      return refuse(MI, "global without a name");
  } else if (MO.isSymbol()) {
    Name = MO.getSymbolName();
  } else if (MO.isCPI()) {
    if (MO.getOffset() != 0)
      return refuse(MI, "offset into a constant pool entry");
    Name = (Twine(".LCPI") + Twine(MF.getFunctionNumber()) + "_" +
            Twine(MO.getIndex()))
               .str();
  } else {
    return refuse(MI, "symbol operand of this kind");
  }
  switch (MO.getTargetFlags()) {
  case X86II::MO_NO_FLAG:
    Address.Reloc = RipBase ? Relocation::RipRel : Relocation::Absolute;
    break;
  case X86II::MO_GOTPCREL:
    Address.Reloc = Relocation::GotPcRel;
    break;
  case X86II::MO_PLT:
    Address.Reloc = Relocation::Plt;
    break;
  case X86II::MO_TPOFF:
    Address.Reloc = Relocation::TpOff;
    break;
  case X86II::MO_GOTTPOFF:
    Address.Reloc = Relocation::GotTpOff;
    break;
  default:
    return refuse(MI, "relocation of this kind");
  }
  Address.SymbolKind = ConstantAddress::Global;
  Address.Symbol = F.Strings.save(Name.str());
  Address.Offset = MO.getOffset();
  // The operand as it is, but for the offset: the export makes it again.
  MachineOperand Template = MO;
  Template.setOffset(0);
  Template.clearParent();
  auto [It, New] = R.Symbols.try_emplace(Address.Symbol, Template);
  if (!New && (It->second.getType() != MO.getType() ||
               (MO.isGlobal() && It->second.getGlobal() != MO.getGlobal())))
    return refuse(MI, "two symbols of one name");
  return true;
}

bool Importer::getAddress(const MachineInstr &MI, unsigned First,
                          DenseMap<Register, Value *> &Undefs,
                          AddressMode &Mode, Value *&Base, Value *&Index,
                          bool &InFrame, bool &Constant) {
  const MachineOperand &BaseMO = MI.getOperand(First + X86::AddrBaseReg);
  const MachineOperand &ScaleMO = MI.getOperand(First + X86::AddrScaleAmt);
  const MachineOperand &IndexMO = MI.getOperand(First + X86::AddrIndexReg);
  const MachineOperand &DispMO = MI.getOperand(First + X86::AddrDisp);
  const MachineOperand &SegmentMO = MI.getOperand(First + X86::AddrSegmentReg);
  Base = Index = nullptr;
  InFrame = Constant = false;

  switch (SegmentMO.getReg().id()) {
  case X86::NoRegister:
    break;
  case X86::FS:
    Mode.Seg = Segment::FS;
    break;
  case X86::GS:
    Mode.Seg = Segment::GS;
    break;
  default:
    return refuse(MI, "segment of this kind");
  }
  if (IndexMO.getReg()) {
    if (!(Index = getUse(MI, IndexMO, Undefs)))
      return false;
    Mode.Scale = Log2_64(ScaleMO.getImm());
  }
  bool RipBase = false;
  if (BaseMO.isFI()) {
    InFrame = true;
    Constant = MFI.isImmutableObjectIndex(BaseMO.getIndex());
    Mode.HasAddress = true;
    Mode.Address.Reloc = Relocation::StackAddress;
    Mode.Address.SymbolKind = ConstantAddress::Slot;
    Mode.Address.Object = &getSlot(BaseMO.getIndex());
  } else if (BaseMO.getReg() == X86::RIP) {
    RipBase = true;
  } else if (is_contained(OutgoingBases, BaseMO.getReg())) {
    InFrame = true;
    Mode.HasAddress = true;
    Mode.Address.Reloc = Relocation::StackAddress;
    Mode.Address.SymbolKind = ConstantAddress::Slot;
    Mode.Address.Object = Outgoing;
  } else if (BaseMO.getReg()) {
    if (!(Base = getUse(MI, BaseMO, Undefs)))
      return false;
  }
  if (DispMO.isImm()) {
    Mode.Address.Offset = DispMO.getImm();
    if (RipBase)
      return refuse(MI, "address at a distance from the instruction");
    if (Mode.Address.Offset != 0 || !(Base || Index))
      Mode.HasAddress = true;
    return true;
  }
  if (InFrame)
    return refuse(MI, "symbol in a frame address");
  Mode.HasAddress = true;
  if (DispMO.isJTI()) {
    const MachineBasicBlock *Jumps = TableBlocks.lookup(DispMO.getIndex());
    if (!Jumps || DispMO.getTargetFlags() != X86II::MO_NO_FLAG || !RipBase)
      return refuse(MI, "jump table that no block jumps through");
    Mode.Address.SymbolKind = ConstantAddress::JumpTable;
    Mode.Address.Reloc = Relocation::RipRel;
    Mode.Address.TableBlock = Blocks.lookup(Jumps);
    return true;
  }
  if (!getSymbol(MI, DispMO, RipBase, Mode.Address))
    return false;
  Constant = DispMO.isCPI() || Mode.Address.Reloc == Relocation::GotPcRel ||
             Mode.Address.Reloc == Relocation::GotTpOff;
  return true;
}

bool Importer::checkFunction() {
  const auto &STI = MF.getSubtarget<X86Subtarget>();
  const Function &Fn = MF.getFunction();
  if (!STI.is64Bit() || !STI.isTargetELF() || STI.isTarget64BitILP32())
    return refuse("target other than x86-64 ELF");
  if (STI.hasEGPR() || STI.hasNDD() || STI.hasNF())
    return refuse("APX");
  // Allocation hands out every general-purpose register but the stack
  // pointer and, where it is reserved, the frame pointer.
  for (MCRegister Reg :
       {X86::RAX, X86::RCX, X86::RDX, X86::RBX, X86::RSI, X86::RDI, X86::R8,
        X86::R9, X86::R10, X86::R11, X86::R12, X86::R13, X86::R14, X86::R15})
    if (MRI.isReserved(Reg))
      return refuse(Twine("reserved register ") + TRI.getName(Reg));
  if (!MF.getLandingPads().empty() || MF.hasEHFunclets() ||
      MF.callsEHReturn() || MF.callsUnwindInit())
    return refuse("exception handling");
  if (MF.hasInlineAsm())
    return refuse("inline assembly");
  if (MF.exposesReturnsTwice())
    return refuse("call that returns twice");
  if (MFI.hasVarSizedObjects() || MFI.hasOpaqueSPAdjustment() ||
      MFI.hasStackMap() || MFI.hasPatchPoint() || MFI.isFrameAddressTaken() ||
      MFI.hasMustTailInVarArgFunc())
    return refuse("frame of this kind");
  if (Fn.hasFnAttribute(Attribute::Naked) ||
      Fn.hasFnAttribute("patchable-function-entry") ||
      Fn.hasFnAttribute("split-stack") || Fn.hasFnAttribute("interrupt"))
    return refuse("function attribute");
  if (Fn.getCallingConv() == CallingConv::X86_INTR)
    return refuse("interrupt handler");
  // Nor is arithmetic ordered against what reads the exception flags.
  if (Fn.hasFnAttribute(Attribute::StrictFP))
    return refuse("strict floating-point semantics");
  return true;
}

bool Importer::createBlocks() {
  for (const MachineBasicBlock &MBB : MF) {
    bool IsEntry = &MBB == &MF.front();
    if (MBB.isEHPad() || MBB.hasAddressTaken() ||
        MBB.isInlineAsmBrIndirectTarget())
      return refuse("block that no branch enters");
    // Flags may live into a block.
    if (!IsEntry &&
        any_of(MBB.liveins(), [](const MachineBasicBlock::RegisterMaskPair &P) {
          return P.PhysReg != X86::EFLAGS;
        }))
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
      Constraint C;
      if (Def.getSubReg() || !getConstraint(*MRI.getRegClass(Def.getReg()), C))
        return refuse(Phi, "result");
      VRegs[Def.getReg()] = &New.addArgument(C);
    }
    for (const MachineInstr &MI : MBB) {
      // A tail call returns what its callee does.
      if (!MI.isReturn() || MI.getOpcode() == X86::TCRETURNdi64 ||
          MI.getOpcode() == X86::TCRETURNri64 ||
          MI.getOpcode() == X86::TCRETURNmi64)
        continue;
      if (MI.getOpcode() != X86::RET)
        return refuse(MI, "return of this kind");
      SmallVector<MCRegister, 2> Regs;
      for (const MachineOperand &MO : drop_begin(MI.operands())) {
        if (!MO.isReg() || !MO.isUse())
          continue;
        // The x87 stack is not allocated yet.
        if (!MO.getReg().isPhysical())
          return refuse(MI, "return of a virtual register");
        Regs.push_back(MO.getReg().asMCReg());
      }
      if (Exit && Regs != ArrayRef<MCRegister>(ReturnRegs))
        return refuse(MI, "returns in different registers");
      if (!Exit) {
        Exit = &F.createBlock("exit");
        ReturnRegs.assign(Regs.begin(), Regs.end());
      }
    }
  }

  // The entry gets the registers that are live in, and the stack pointer,
  // which the exit gets back.
  B = &F.getEntry();
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn :
       MF.front().liveins()) {
    if (!holdsValues(LiveIn.PhysReg))
      return refuse(Twine("live-in register ") + TRI.getName(LiveIn.PhysReg));
    Constraint C = getFixedConstraint(LiveIn.PhysReg, /*Whole=*/true);
    setPhys(C.Reg, B->addArgument(C));
  }
  StackPointer = &B->addArgument(Constraint::fixedReg(X86::RSP));

  if (!Exit)
    Exit = &F.createBlock("exit");
  Exit->addArgument(Constraint::state());
  for (MCRegister Reg : ReturnRegs) {
    if (!holdsValues(Reg))
      return refuse(Twine("return register ") + TRI.getName(Reg));
    Exit->addArgument(getFixedConstraint(Reg, /*Whole=*/true));
  }
  Exit->addArgument(Constraint::fixedReg(X86::RSP));
  return true;
}

bool Importer::importCopy(const MachineInstr &MI) {
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  if (Dst.getSubReg())
    return refuse(MI, "into a subregister");
  Value *V;
  bool General;
  if (Src.getReg().isVirtual()) {
    DenseMap<Register, Value *> Undefs;
    if (!(V = getUse(MI, Src, Undefs)))
      return false;
    General = isGeneralPurpose(*MRI.getRegClass(Src.getReg())->begin());
    if (!General && Src.getSubReg())
      return refuse(MI, "of a subregister");
  } else {
    MCRegister Reg = Src.getReg().asMCReg();
    // The address of the arguments of a call in memory.
    if (Reg == X86::RSP && InCallFrame && Outgoing &&
        Dst.getReg().isVirtual()) {
      OutgoingBases.push_back(Dst.getReg());
      return true;
    }
    if (!holdsValues(Reg) || !(V = findPhys(Reg)))
      return refuse(MI, Twine("of ") + TRI.getName(Reg));
    General = isGeneralPurpose(Reg);
  }
  if (!Dst.getReg().isVirtual()) {
    MCRegister Reg = Dst.getReg().asMCReg();
    if (!holdsValues(Reg) || General != isGeneralPurpose(Reg))
      return refuse(MI, Twine("into ") + TRI.getName(Reg));
    setPhys(Reg, *V);
    UnreadCopies.push_back(Reg);
    return true;
  }
  // Between general-purpose registers a copy is one of equal widths or of
  // a low part; between vector registers only one of equal widths is.
  const TargetRegisterClass &RC = *MRI.getRegClass(Dst.getReg());
  Constraint C;
  if (!getConstraint(RC, C))
    return false;
  if (General != isGeneralPurpose(*RC.begin()))
    return refuse(MI, "between register banks");
  if (!General && Src.getReg().isVirtual()) {
    Constraint SrcC;
    if (!getConstraint(*MRI.getRegClass(Src.getReg()), SrcC))
      return false;
    if (Tgt.getRegisters().getClassSizeInBits(SrcC.Class) !=
        Tgt.getRegisters().getClassSizeInBits(C.Class))
      return refuse(MI, "between vector widths");
  }
  VRegs[Dst.getReg()] = V;
  return true;
}

bool Importer::importSubregToReg(const MachineInstr &MI) {
  const MachineOperand &Src = MI.getOperand(1);
  if (MI.getOperand(2).getImm() != X86::sub_32bit || Src.getSubReg())
    return refuse(MI, "of this part");
  DenseMap<Register, Value *> Undefs;
  Value *V = getUse(MI, Src, Undefs);
  if (!V)
    return false;
  if (!clearsUpperHalf(*V)) {
    Operation &Move = buildX86Operation(Tgt, F, X86::MOV32rr, {V});
    append(Move);
    R.Locations[&Move] = MI.getDebugLoc();
    V = Move.Results[0];
  }
  VRegs[MI.getOperand(0).getReg()] = V;
  return true;
}

// The byte of a condition inserted into a zeroed register is the condition as
// 32 bits, tied to the zero.
bool Importer::importWidenedCondition(const MachineInstr &MI) {
  DenseMap<Register, Value *> Undefs;
  Value *Zero = getUse(MI, MI.getOperand(1), Undefs);
  Value *Byte = getUse(MI, MI.getOperand(2), Undefs);
  if (!Zero || !Byte)
    return false;
  const Operation *ZeroDef = Zero->getDefiningOperation();
  const Operation *ByteDef = Byte->getDefiningOperation();
  if (MI.getOperand(3).getImm() != X86::sub_8bit || !ZeroDef ||
      ZeroDef->Name->MCOpcode != X86::MOV32r0 || !ByteDef ||
      ByteDef->Name->MCOpcode != X86::SETCCr)
    return refuse(MI, "into a value");
  const OperationName &Name = *Tgt.lookupOperation("SETCC32r");
  Operation &Op = F.createOperation(Name);
  Value *Result = nullptr;
  for (const OperandSpec &Spec : Name.Specs) {
    if (Spec.Kind == OperandSpec::ReadRegister)
      Op.addOperand(makeX86OperandConstraint(Spec),
                    Spec.IsFixedReg ? ByteDef->Operands[0]->get() : Zero);
    else if (Spec.Kind == OperandSpec::WriteRegister)
      Result = &Op.addResult(makeX86ResultConstraint(Spec));
  }
  Result->Type.TiedTo = 0;
  Op.Operands[0]->C.TiedTo = Result->Number;
  Op.Props[0].ConditionCode = ByteDef->Props[0].ConditionCode;
  R.Locations[&Op] = MI.getDebugLoc();
  append(Op);
  VRegs[MI.getOperand(0).getReg()] = Result;
  return true;
}

bool Importer::importInstruction(const MachineInstr &MI) {
  if (MI.isDebugInstr() || MI.isLifetimeMarker() || MI.isPseudoProbe())
    return true;
  unsigned Opcode = MI.getOpcode();
  if (MI.isCopy())
    return importCopy(MI);
  if (MI.isSubregToReg())
    return importSubregToReg(MI);
  if (MI.isImplicitDef()) {
    const MachineOperand &Def = MI.getOperand(0);
    Constraint C;
    if (!Def.getReg().isVirtual() ||
        !getConstraint(*MRI.getRegClass(Def.getReg()), C))
      return refuse(MI, "result");
    VRegs[Def.getReg()] = &makeArbitrary(C, *B);
    return true;
  }
  if (MI.isInsertSubreg()) {
    if (!MI.getOperand(1).isUndef())
      return importWidenedCondition(MI);
    // Into bits that nobody chose: the inserted value with more bits read.
    if (!isLowPart(MI.getOperand(3).getImm()))
      return refuse(MI, "into a value");
    DenseMap<Register, Value *> Undefs;
    Value *V = getUse(MI, MI.getOperand(2), Undefs);
    if (!V)
      return false;
    VRegs[MI.getOperand(0).getReg()] = V;
    return true;
  }
  // The arguments of a call in memory are in a slot at the stack pointer,
  // which the frame has room for.
  if (Opcode == X86::ADJCALLSTACKDOWN64) {
    if (InCallFrame)
      return refuse(MI, "inside the frame of another call");
    InCallFrame = true;
    FramedCall = nullptr;
    OutgoingBases.clear();
    for (unsigned I = 0; I != 3; ++I)
      CallFrame[I] = MI.getOperand(I).getImm();
    Outgoing = nullptr;
    if (CallFrame[0] > 0) {
      Outgoing = &F.createStackObject(CallFrame[0], 16);
      Outgoing->HasOutgoingOffset = true;
    }
    return true;
  }
  if (Opcode == X86::ADJCALLSTACKUP64) {
    if (!InCallFrame || !FramedCall)
      return refuse(MI, "without a call");
    InCallFrame = false;
    CallFrame[3] = MI.getOperand(0).getImm();
    CallFrame[4] = MI.getOperand(1).getImm();
    R.CallFrames[FramedCall] = CallFrame;
    return true;
  }
  if (MI.getPreInstrSymbol() || MI.getPostInstrSymbol() ||
      MI.getHeapAllocMarker() || MI.getPCSections() || MI.getCFIType() ||
      MI.getMMRAMetadata())
    return refuse(MI, "attached symbol or metadata");

  // The address of a symbol in 32 bits, which clears the rest of the register
  // like any other: MIR has it as an immediate of that move.
  if (Opcode == X86::MOV32ri64)
    Opcode = X86::MOV32ri;
  // The program's own: MIR's is the one that allocation needs nowhere.
  if (Opcode == X86::VZEROUPPER)
    return refuse(MI, "of the program");
  const OperationName *Name = Tgt.getOperation(Opcode);
  // A trap ends its block in MIR.
  if (!Name || (Name->hasTrait(Trait::Terminator) && Opcode != X86::TRAP))
    return refuse(MI, "no opcode of MIR");
  const MCInstrDesc &Desc = MI.getDesc();
  bool IsCall = Name->hasTrait(Trait::Call);
  auto Variadic = drop_begin(MI.operands(), Desc.getNumOperands());
  if (IsCall && (Variadic.empty() || !Variadic.begin()->isRegMask()))
    return refuse(MI, "call without a register mask");

  // The register sources in the order of the opcode's operands, the address,
  // and the fields of the properties.
  DenseMap<Register, Value *> Undefs;
  SmallVector<Value *, 8> Sources;
  SmallVector<const OperandSpec *, 8> Reads;
  for (const OperandSpec &Spec : Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister)
      Reads.push_back(&Spec);
  sort(Reads, [](const OperandSpec *A, const OperandSpec *B) {
    return A->Index < B->Index;
  });
  for (const OperandSpec *Spec : Reads) {
    Value *V;
    if (Spec->IsFixedReg) {
      MCRegister Reg = Spec->RegOrClass;
      const MachineOperand *MO =
          MI.findRegisterUseOperand(Reg, /*TRI=*/nullptr);
      if (!MO || MO->isUndef() || !(V = findPhys(Reg)))
        return refuse(MI, Twine("use of ") + TRI.getName(Reg));
    } else {
      const MachineOperand &MO = MI.getOperand(Spec->MCOperand);
      if (!MO.isReg() || !(V = getUse(MI, MO, Undefs)))
        return refuse(MI, "operand");
    }
    Sources.push_back(V);
  }

  AddressMode Mode;
  Value *Base = nullptr, *Index = nullptr;
  bool HasAddress = false, InFrame = false, Constant = false;
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Kind != OperandSpec::Address)
      continue;
    if (HasAddress)
      return refuse(MI, "two addresses");
    HasAddress = true;
    if (!getAddress(MI, Spec.MCOperand, Undefs, Mode, Base, Index, InFrame,
                    Constant))
      return false;
  }

  // The state the operation reads.
  Value *State = nullptr;
  // A volatile or atomic load, or one that nothing describes, is ordered
  // like an effect: two of them are never one.
  bool Ordered = false;
  if (Name->findSpec(OperandSpec::AntiDependencyState)) {
    Constant |= MI.isDereferenceableInvariantLoad();
    Ordered = !Constant && MI.hasOrderedMemoryRef();
    if (Ordered)
      State = &flushLoads();
    else if (!Constant)
      State = Effect;
    else if (InFrame)
      State = &getFrameState();
    else
      State = &getArbitraryState();
  } else if (Name->findSpec(OperandSpec::WriteState)) {
    State = &flushLoads();
  } else if (Name->findSpec(OperandSpec::ReadState)) {
    return refuse(MI, "state that is only read");
  }

  Operation &Op = buildX86Operation(Tgt, F, Opcode, Sources, State,
                                    HasAddress ? &Mode : nullptr, Base, Index);
  R.Locations[&Op] = MI.getDebugLoc();
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Field < 0 || Spec.MCOperand < 0)
      continue;
    const MachineOperand &MO = MI.getOperand(Spec.MCOperand);
    Property &P = Op.Props[Spec.Field];
    switch (Spec.Kind) {
    case OperandSpec::Immediate:
      if (MO.isImm()) {
        P.Int = MO.getImm();
      } else if (Name->Fields[Spec.Field].Kind ==
                 PropertyKind::IntOrConstantAddress) {
        P.IsAddress = true;
        P.Address.HasAddress = true;
        if (!getSymbol(MI, MO, /*RipBase=*/false, P.Address.Address))
          return false;
      } else {
        return refuse(MI, "immediate that is no number");
      }
      break;
    case OperandSpec::ConditionCode:
      P.ConditionCode = MO.getImm();
      if (isFloatFlags(findPhys(X86::EFLAGS)))
        P.ConditionCode |= X86Cond::Float;
      break;
    case OperandSpec::CallTarget:
      if (!getSymbol(MI, MO, /*RipBase=*/true, P.Address.Address))
        return false;
      break;
    case OperandSpec::Address:
      break;
    default:
      return refuse(MI, "operand of this kind");
    }
  }

  // The registers a call takes its arguments in and returns in are operands
  // of the instruction alone.
  SmallVector<MCRegister, 4> CallResults;
  if (IsCall) {
    for (const MachineOperand &MO : Variadic) {
      if (!MO.isReg() || !MO.getReg())
        continue;
      MCRegister Reg = MO.getReg().asMCReg();
      if (Reg == X86::RSP || Reg == X86::SSP)
        continue;
      if (!holdsValues(Reg))
        return refuse(MI, Twine("operand ") + TRI.getName(Reg));
      // An argument that nobody chose is none.
      if (MO.isUse() && MO.isUndef())
        continue;
      if (MO.isDef()) {
        // A register may come with the registers it is part of.
        if (none_of(CallResults, [&](MCRegister Other) {
              return TRI.regsOverlap(Other, Reg);
            }))
          CallResults.push_back(Reg);
        continue;
      }
      Value *V = findPhys(Reg);
      if (!V)
        return refuse(MI, Twine("argument ") + TRI.getName(Reg));
      Op.addOperand(getFixedConstraint(Reg, /*Whole=*/false), V);
    }
    const uint32_t *Mask = Variadic.begin()->getRegMask();
    R.CallMasks[&Op] = Mask;
    if (!InCallFrame || FramedCall)
      return refuse(MI, "call without a frame of its own");
    FramedCall = &Op;
    unsigned Field = 0;
    while (Name->Fields[Field].Kind != PropertyKind::Clobbers)
      ++Field;
    // The mask says nothing of the stack pointer, which a call leaves as it
    // was.
    for (unsigned Reg = 1, E = TRI.getNumRegs(); Reg != E; ++Reg)
      if (MachineOperand::clobbersPhysReg(Mask, Reg) &&
          !TRI.regsOverlap(Reg, X86::RSP))
        Op.Props[Field].Units |= Tgt.getRegisters().getUnits(Reg);
  } else {
    // What the opcode does not say of its registers, MIR does not know.
    for (const MachineOperand &MO : Variadic) {
      if (!MO.isReg() || !MO.getReg())
        return refuse(MI, "operand the opcode does not declare");
      MCRegister Reg = MO.getReg().asMCReg();
      // The rounding mode and the exception flags are not modeled, so
      // nothing orders an instruction that sets or reads them against the
      // arithmetic that they count for.
      if (Reg == X86::MXCSR &&
          (MO.isDef() || !MI.getDesc().mayRaiseFPException()))
        return refuse(MI, "access to the floating-point environment");
      if (Reg == X86::MXCSR || Reg == X86::FPCW || Reg == X86::FPSW)
        continue;
      if (!(MO.isDef() ? Desc.hasImplicitDefOfPhysReg(Reg)
                       : Desc.hasImplicitUseOfPhysReg(Reg)))
        return refuse(MI, Twine("operand ") + TRI.getName(Reg));
    }
  }
  if (InFrame || IsCall)
    Op.addOperand(Constraint::state(), &getFrameState());
  append(Op);

  if (IsCall)
    clearPhys();
  for (const OperandSpec &Spec : Name->Specs) {
    Value *Result = Spec.Index >= 0 && unsigned(Spec.Index) < Op.Results.size()
                        ? Op.Results[Spec.Index]
                        : nullptr;
    switch (Spec.Kind) {
    case OperandSpec::WriteState:
      Effect = Result;
      break;
    case OperandSpec::AntiDependencyState:
      if (Ordered)
        Effect = Result;
      else if (!Constant)
        Loads.push_back(Result);
      break;
    case OperandSpec::WriteRegister:
      if (Spec.IsFixedReg) {
        setPhys(Spec.RegOrClass, *Result);
        break;
      }
      // A result in a physical register is a value that the register holds:
      // what reads it there makes allocation put it there.
      if (const MachineOperand &Def = MI.getOperand(Spec.MCOperand);
          Def.getSubReg())
        return refuse(MI, "result");
      else if (Def.getReg().isVirtual())
        VRegs[Def.getReg()] = Result;
      else if (holdsValues(Def.getReg().asMCReg()) && Result->Type.TiedTo < 0)
        setPhys(Def.getReg().asMCReg(), *Result);
      else
        return refuse(MI, "result");
      break;
    default:
      break;
    }
  }
  for (MCRegister Reg : CallResults)
    setPhys(Reg, Op.addResult(getFixedConstraint(Reg, /*Whole=*/false)));
  return true;
}

BlockEdge &Importer::addEdge(const MachineBasicBlock &Source,
                             const MachineBasicBlock &Dest) {
  BlockEdge &Edge = B->addSuccessor(*Blocks.lookup(&Dest));
  Edges.push_back({&Edge, &Source, &Dest});
  return Edge;
}

// A jump to another function, which returns for this one: its results are
// what the function returns.
bool Importer::importTailCall(const MachineInstr &MI, Value &State) {
  bool Direct = MI.getOpcode() == X86::TCRETURNdi64;
  bool Memory = MI.getOpcode() == X86::TCRETURNmi64;
  // The target, then the bytes of arguments in memory to remove.
  unsigned NumExplicit = Memory ? X86::AddrNumOperands + 1 : 2;
  if (MI.getOperand(NumExplicit - 1).getImm() != 0)
    return refuse(MI, "argument in memory");
  auto Variadic = drop_begin(MI.operands(), NumExplicit);
  if (Variadic.empty() || !Variadic.begin()->isRegMask())
    return refuse(MI, "call without a register mask");
  DenseMap<Register, Value *> Undefs;
  SmallVector<Value *, 1> Sources;
  AddressMode Mode;
  Value *Base = nullptr, *Index = nullptr;
  bool InFrame = false, Constant = false;
  if (Memory) {
    if (!getAddress(MI, 0, Undefs, Mode, Base, Index, InFrame, Constant))
      return false;
  } else if (!Direct) {
    Value *Target = getUse(MI, MI.getOperand(0), Undefs);
    if (!Target)
      return false;
    Sources.push_back(Target);
  }
  Operation &Op =
      buildX86Operation(Tgt, F,
                        Memory   ? X86::TAILJMPm64
                        : Direct ? X86::TAILJMPd64
                                 : X86::TAILJMPr64,
                        Sources, &State, Memory ? &Mode : nullptr, Base, Index);
  if (InFrame)
    Op.addOperand(Constraint::state(), &getFrameState());
  R.Locations[&Op] = MI.getDebugLoc();
  R.CallMasks[&Op] = Variadic.begin()->getRegMask();
  if (Direct &&
      !getSymbol(MI, MI.getOperand(0), /*RipBase=*/true,
                 Op.Props[Op.Name->findSpec(OperandSpec::CallTarget)->Field]
                     .Address.Address))
    return false;
  for (const MachineOperand &MO : drop_begin(Variadic)) {
    if (!MO.isReg() || !MO.isUse())
      return refuse(MI, "operand");
    MCRegister Reg = MO.getReg().asMCReg();
    if (Reg == X86::RSP || Reg == X86::SSP || MO.isUndef())
      continue;
    Value *V = holdsValues(Reg) ? findPhys(Reg) : nullptr;
    if (!V)
      return refuse(MI, Twine("argument ") + TRI.getName(Reg));
    Op.addOperand(getFixedConstraint(Reg, /*Whole=*/false), V);
  }
  append(Op);
  BlockEdge &Edge = B->addSuccessor(*Exit);
  Edge.addOperand(Op.Results[0]);
  for (MCRegister Reg : ReturnRegs)
    Edge.addOperand(&Op.addResult(getFixedConstraint(Reg, /*Whole=*/true)));
  Edge.addOperand(StackPointer);
  return true;
}

// The block that jumps through each jump table: the one that names the table,
// or else the only one whose successors are the table's blocks.
bool Importer::findTableBlocks() {
  const MachineJumpTableInfo *Tables = MF.getJumpTableInfo();
  if (!Tables || Tables->isEmpty())
    return true;
  for (const MachineBasicBlock &MBB : MF) {
    auto Last = MBB.getLastNonDebugInstr();
    if (Last == MBB.end() || Last->getOpcode() != X86::JMP64r)
      continue;
    int Table = -1;
    for (const MachineInstr &MI : MBB)
      for (const MachineOperand &MO : MI.operands())
        if (MO.isJTI()) {
          if (Table >= 0 && Table != MO.getIndex())
            return refuse("block with two jump tables");
          Table = MO.getIndex();
        }
    if (Table < 0) {
      SmallPtrSet<const MachineBasicBlock *, 8> Successors(llvm::from_range,
                                                           MBB.successors());
      for (unsigned I = 0, E = Tables->getJumpTables().size(); I != E; ++I) {
        const std::vector<MachineBasicBlock *> &Dests =
            Tables->getJumpTables()[I].MBBs;
        SmallPtrSet<const MachineBasicBlock *, 8> Set(llvm::from_range, Dests);
        if (Dests.empty() || Set != Successors)
          continue;
        if (Table >= 0)
          return refuse("jump that two jump tables fit");
        Table = I;
      }
    }
    if (Table < 0 || !TableBlocks.try_emplace(Table, &MBB).second)
      return refuse("jump without a jump table of its own");
  }
  return true;
}

// A jump through a table: an edge per successor, and for each entry of the
// table the edge it takes.
bool Importer::importTableJump(const MachineBasicBlock &MBB,
                               const MachineInstr &MI) {
  unsigned Table = 0;
  bool Found = false;
  for (auto [Index, Jumps] : TableBlocks)
    if (Jumps == &MBB) {
      Table = Index;
      Found = true;
    }
  if (!Found)
    return refuse(MI, "jump without a jump table");
  DenseMap<Register, Value *> Undefs;
  Value *Target = getUse(MI, MI.getOperand(0), Undefs);
  if (!Target)
    return false;
  Operation &Op = buildX86Operation(Tgt, F, X86::JMP64r, {Target});
  R.Locations[&Op] = MI.getDebugLoc();
  append(Op);
  SmallVector<uint32_t, 8> Probabilities;
  DenseMap<const MachineBasicBlock *, unsigned> EdgeOf;
  for (auto I = MBB.succ_begin(), E = MBB.succ_end(); I != E; ++I) {
    if (!EdgeOf.try_emplace(*I, EdgeOf.size()).second)
      return refuse(MI, "two edges to one block");
    addEdge(MBB, **I);
    Probabilities.push_back(MBB.getSuccProbability(I).getNumerator());
  }
  SmallVector<unsigned, 8> Entries;
  for (const MachineBasicBlock *Dest :
       MF.getJumpTableInfo()->getJumpTables()[Table].MBBs) {
    auto It = EdgeOf.find(Dest);
    if (It == EdgeOf.end())
      return refuse(MI, "jump table entry that is no successor");
    Entries.push_back(It->second);
  }
  B->Props.HasProbabilities = true;
  B->Props.Probabilities = F.copyArray(ArrayRef<uint32_t>(Probabilities));
  B->Props.HasJumpTable = true;
  B->Props.JumpTable = F.copyArray(ArrayRef<unsigned>(Entries));
  R.JumpTables[B] = Table;
  return true;
}

bool Importer::importTerminators(const MachineBasicBlock &MBB) {
  SmallVector<const MachineInstr *, 2> Terminators;
  for (const MachineInstr &MI : MBB.terminators())
    if (!MI.isDebugInstr())
      Terminators.push_back(&MI);
  // A trap ends its block in MIR.
  if (Operation *Last = B->getTerminator();
      Last && Last->hasTrait(Trait::Terminator)) {
    if (!Terminators.empty() || !MBB.succ_empty())
      return refuse("instruction behind a trap");
    return true;
  }
  Value &End = flushLoads();
  EndStates[&MBB] = &End;

  auto Jump = [&](const MachineBasicBlock &Dest, const MachineInstr *MI) {
    Operation &Op = F.createOperation(*Tgt.getOperation(X86::JMP_1));
    append(Op);
    if (MI)
      R.Locations[&Op] = MI->getDebugLoc();
    addEdge(MBB, Dest);
    return true;
  };
  auto Branch = [&](const MachineInstr &MI, unsigned Condition,
                    const MachineBasicBlock &Taken,
                    const MachineBasicBlock &Other) {
    if (&Taken == &Other || MBB.succ_size() != 2)
      return refuse(MI, "two edges to one block");
    Value *Flags = findPhys(X86::EFLAGS);
    if (!Flags)
      return refuse(MI, "flags without a definition in the block");
    if (isFloatFlags(Flags))
      Condition |= X86Cond::Float;
    Operation &Op = buildX86Operation(Tgt, F, X86::JCC_1, {Flags});
    *getTestedCondition(Op) = Condition;
    R.Locations[&Op] = MI.getDebugLoc();
    append(Op);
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
  };

  if (Terminators.empty()) {
    if (MBB.succ_size() == 1)
      return Jump(**MBB.succ_begin(), nullptr);
    if (!MBB.succ_empty())
      return refuse("block without a branch that has several successors");
    Operation &Op = F.createOperation(*Tgt.lookupOperation("UNREACHABLE"));
    Op.addOperand(Constraint::state(), &End);
    Op.addResult(Constraint::state());
    append(Op);
    return true;
  }
  const MachineInstr &First = *Terminators.front();
  if (Terminators.size() == 1) {
    if (First.getOpcode() == X86::JMP64r)
      return importTableJump(MBB, First);
    if (First.getOpcode() == X86::JMP_1 && MBB.succ_size() == 1)
      return Jump(*First.getOperand(0).getMBB(), &First);
    if (First.getOpcode() == X86::JCC_1 && MBB.succ_size() == 2) {
      const MachineBasicBlock *Taken = First.getOperand(0).getMBB();
      for (const MachineBasicBlock *Other : MBB.successors())
        if (Other != Taken)
          return Branch(First, First.getOperand(1).getImm(), *Taken, *Other);
    }
    if (First.getOpcode() == X86::RET) {
      Operation &Op = F.createOperation(*Tgt.getOperation(X86::RET));
      Op.Props[0].Int = First.getOperand(0).getImm();
      R.Locations[&Op] = First.getDebugLoc();
      append(Op);
      BlockEdge &Edge = B->addSuccessor(*Exit);
      Edge.addOperand(&End);
      for (const MachineOperand &MO : drop_begin(First.operands())) {
        if (!MO.isReg() || !MO.isUse())
          continue;
        MCRegister Reg = MO.getReg().asMCReg();
        Value *V;
        if (MO.isUndef()) {
          // Bits nobody chose, of the register's kind.
          unsigned Class =
              isGeneralPurpose(Reg)               ? X86::GR64RegClassID
              : X86::VR128XRegClass.contains(Reg) ? X86::VR128RegClassID
              : X86::VR256XRegClass.contains(Reg) ? X86::VR256RegClassID
                                                  : X86::VR512RegClassID;
          V = &makeArbitrary(Constraint::regClass(Class), *B);
        } else if (!(V = findPhys(Reg))) {
          return refuse(First, Twine("no value in ") + TRI.getName(Reg));
        }
        Edge.addOperand(V);
      }
      Edge.addOperand(StackPointer);
      return true;
    }
    if (First.getOpcode() == X86::TCRETURNdi64 ||
        First.getOpcode() == X86::TCRETURNri64 ||
        First.getOpcode() == X86::TCRETURNmi64)
      return importTailCall(First, End);
    return refuse(First, "terminator of this kind");
  }
  const MachineInstr &Second = *Terminators[1];
  if (Terminators.size() == 2 && First.getOpcode() == X86::JCC_1 &&
      Second.getOpcode() == X86::JMP_1)
    return Branch(First, First.getOperand(1).getImm(),
                  *First.getOperand(0).getMBB(),
                  *Second.getOperand(0).getMBB());

  // The two jumps of a comparison of floating-point numbers for equality,
  // which tests the parity flag besides: one condition in MIR.
  if (First.getOpcode() != X86::JCC_1 || Second.getOpcode() != X86::JCC_1 ||
      Terminators.size() > 3 ||
      (Terminators.size() == 3 && Terminators[2]->getOpcode() != X86::JMP_1) ||
      !isFloatFlags(findPhys(X86::EFLAGS)))
    return refuse(First, "terminators of this kind");
  const MachineBasicBlock *Target0 = First.getOperand(0).getMBB();
  const MachineBasicBlock *Target1 = Second.getOperand(0).getMBB();
  unsigned Condition0 = First.getOperand(1).getImm();
  unsigned Condition1 = Second.getOperand(1).getImm();
  // Where control goes behind the two jumps.
  const MachineBasicBlock *Else = nullptr;
  if (Terminators.size() == 3) {
    Else = Terminators[2]->getOperand(0).getMBB();
  } else {
    for (const MachineBasicBlock *Successor : MBB.successors())
      if (MBB.isLayoutSuccessor(Successor))
        Else = Successor;
    if (!Else)
      return refuse(First, "terminators of this kind");
  }
  // Not equal or unordered, to one block.
  if (Target0 == Target1 &&
      ((Condition0 == X86Cond::NotEqual && Condition1 == X86Cond::Parity) ||
       (Condition0 == X86Cond::Parity && Condition1 == X86Cond::NotEqual)))
    return Branch(First, X86Cond::NotEqual | X86Cond::FloatParity, *Target0,
                  *Else);
  // Not equal to one block, then ordered, so equal, to another.
  if (Target0 == Else && Condition0 == X86Cond::NotEqual &&
      Condition1 == X86Cond::NotParity)
    return Branch(First, X86Cond::Equal | X86Cond::FloatParity, *Target1,
                  *Else);
  return refuse(First, "terminators of this kind");
}

bool Importer::importBlock(const MachineBasicBlock &MBB) {
  B = Blocks.lookup(&MBB);
  Effect = B->Arguments[0];
  Loads.clear();
  InCallFrame = false;
  // The entry has its arguments in theirs.
  if (&MBB != &MF.front())
    Phys.clear();
  UnreadCopies.clear();
  LostCopy = false;
  // Flags that live into the block are those that every predecessor ends
  // with, one value: the flags are no block argument.
  if (&MBB != &MF.front() && !MBB.livein_empty()) {
    Value *Flags = EndFlags.lookup(*MBB.pred_begin());
    if (!Flags || any_of(MBB.predecessors(), [&](const MachineBasicBlock *P) {
          return EndFlags.lookup(P) != Flags;
        }))
      return refuse("flags that live into a block from several definitions");
    setPhys(X86::EFLAGS, *Flags);
  }
  for (auto I = MBB.getFirstNonPHI(), E = MBB.getFirstTerminator(); I != E;
       ++I) {
    if (Operation *Last = B->getTerminator();
        Last && Last->hasTrait(Trait::Terminator) && !I->isDebugInstr())
      return refuse(*I, "instruction behind a trap");
    if (!importInstruction(*I))
      return false;
    if (LostCopy)
      return refuse(*I, "copy into a register that nothing reads");
  }
  if (InCallFrame)
    return refuse("frame of a call across blocks");
  EndFlags[&MBB] = findPhys(X86::EFLAGS);
  if (!importTerminators(MBB))
    return false;
  if (LostCopy || !UnreadCopies.empty())
    return refuse("copy into a register that nothing reads");
  return true;
}

bool Importer::fillEdges() {
  for (const PendingEdge &Pending : Edges) {
    Pending.Edge->addOperand(EndStates.lookup(Pending.Source));
    Block &Source = *Blocks.lookup(Pending.Source);
    for (const MachineInstr &Phi : Pending.Dest->phis()) {
      const MachineOperand *Incoming = nullptr;
      for (unsigned I = 1, E = Phi.getNumOperands(); I != E; I += 2)
        if (Phi.getOperand(I + 1).getMBB() == Pending.Source)
          Incoming = &Phi.getOperand(I);
      if (!Incoming || Incoming->getSubReg())
        return refuse(Phi, "operand");
      Value *V;
      if (Incoming->isUndef()) {
        Constraint C;
        if (!getConstraint(*MRI.getRegClass(Incoming->getReg()), C))
          return false;
        V = &makeArbitrary(C, Source);
      } else if (!(V = VRegs.lookup(Incoming->getReg()))) {
        return refuse(Phi, "operand without a definition");
      }
      Pending.Edge->addOperand(V);
    }
  }
  return true;
}

std::string Importer::run() {
  if (!checkFunction() || !createBlocks() || !findTableBlocks())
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
  if (!fillEdges())
    return Refusal;
  F.Blocks.push_back(Exit);
  sortIntoDefinitionOrder(F);
  return std::string();
}
} // namespace llvm::lindwurm

std::string lindwurm::importX86MachineFunction(MachineFunction &MF,
                                               const X86Target &Tgt,
                                               X86ImportedFunction &Result) {
  Result.Module = std::make_unique<MIModule>(Tgt);
  MIModule &M = *Result.Module;
  const Module &IRModule = *MF.getFunction().getParent();
  M.Triple = IRModule.getTargetTriple().str();
  M.DataLayout = IRModule.getDataLayoutStr();
  M.Functions.push_back(std::make_unique<MIFunction>());
  MIFunction &F = *M.Functions.back();
  Result.F = &F;
  F.Module = &M;
  F.Name = MF.getName().str();
  const MCSubtargetInfo &STI = MF.getSubtarget();
  F.Attributes =
      ("\"target-cpu\"=\"" + STI.getCPU() + "\" \"tune-cpu\"=\"" +
       STI.getTuneCPU() + "\" \"target-features\"=\"" + STI.getFeatureString() +
       "\" \"frame-pointer\"=\"" +
       (MF.getRegInfo().isReserved(X86::RBP) ? "all" : "none") + "\"")
          .str();
  return Importer(MF, Tgt, Result).run();
}
