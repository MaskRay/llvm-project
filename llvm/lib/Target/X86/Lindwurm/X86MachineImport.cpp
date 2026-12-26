//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A MachineFunction in SSA form as an MIFunction.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86MachineFunctionInfo.h"
#include "X86MachineIR.h"
#include "X86Subtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/CodeGen/MachineConstantPool.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCDwarf.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Value is that of MIR in here.
namespace llvm::lindwurm {
namespace {
class Importer : public MachineImporter {
  const X86Target &Tgt;
  X86ImportedFunction &R;

  // The virtual registers that copy bits 8 to 15 of a value, which only the
  // GR8_NOREX operand of a NOREX instruction reads, as AH, BH, CH or DH.
  DenseMap<Register, Value *> HighBytes;
  // The jump table of each block that jumps through one.
  DenseMap<const MachineBasicBlock *, unsigned> TableBlocks;
  // The virtual registers that hold the address of a table that several blocks
  // jump through, and that address in each block.
  DenseMap<Register, const MachineInstr *> SharedTables;
  DenseMap<std::pair<const MachineBasicBlock *, Register>, Value *>
      TableAddresses;
  Value *StackPointer = nullptr;
  // Where allocas move the stack pointer, the value it has at the start of
  // each block but the entry and at the end of each block.
  const bool DynamicStack;
  DenseMap<const MachineBasicBlock *, Value *> StackArguments, EndStackPointers;

  // The stack pointer in the block being read.
  Value *SP = nullptr;
  // Between the pseudo instructions around a call: the operands of the first,
  // the slot of the arguments in memory, the virtual registers that hold the
  // stack pointer as their address, and the call; or, around an alloca,
  // whether the stack pointer moved.
  bool InCallFrame = false;
  bool FrameMovesSP = false;
  std::array<int64_t, 5> CallFrame = {};
  StackObject *Outgoing = nullptr;
  SmallVector<Register, 2> OutgoingBases;
  const Operation *FramedCall = nullptr;
  // The bytes of the frame's arguments that pushes have yet to store, and
  // the pushes of the function so far.
  int64_t Unpushed = 0;
  unsigned NumPushes = 0;

  bool checkTarget() override;
  std::optional<Constraint>
  getClassConstraint(const TargetRegisterClass &RC) override {
    Constraint C;
    return getConstraint(RC, C) ? std::optional(C) : std::nullopt;
  }
  std::optional<Constraint> getFixedConstraint(MCRegister Reg) override;
  bool holds(MCRegister Held, const Value &V, MCRegister Reg) const override;
  void addTargetArguments(const MachineBasicBlock &MBB, Block &New) override;
  void addTargetOperands(BlockEdge &Edge, const MachineBasicBlock &Source,
                         const MachineBasicBlock &Dest) override;
  bool createBlocks() override;
  void startBlock(const MachineBasicBlock &MBB) override;
  bool finishBlock(const MachineBasicBlock &MBB) override;
  bool importInstruction(const MachineInstr &MI) override;
  bool importTerminators(const MachineBasicBlock &MBB,
                         ArrayRef<const MachineInstr *> Terminators,
                         ArrayRef<const MachineBasicBlock *> Successors,
                         Value &End) override;
  bool finish() override;
  unsigned getVectorBits(const Constraint &C) const override;
  bool readAtWidth(Constraint &C, unsigned Bits,
                   unsigned ValueBits) const override;
  Operation &makeWidthMove(Value &V, unsigned Bits) override {
    return makeVectorMove(V, std::min(Bits, getVectorBits(V.Type)), Bits);
  }

  // The register class of MIR that holds what the registers of RC hold, with
  // the part of it that they are; false if MIR has none.
  bool getConstraint(const TargetRegisterClass &RC, Constraint &C);
  // The state that the load of MI reads, and whether it is ordered like an
  // effect.
  Value &getLoadState(const MachineInstr &MI, bool InFrame, bool &Constant,
                      bool &Ordered);
  void clearPhys();
  // What a use of a virtual register reads; null after a refusal.
  Value *getUse(const MachineInstr &MI, const MachineOperand &MO,
                DenseMap<Register, Value *> &Undefs);
  bool getSymbol(const MachineInstr &MI, const MachineOperand &MO, bool RipBase,
                 ConstantAddress &Address);
  bool getImmediate(const MachineInstr &MI, const MachineOperand &MO,
                    PropertyKind Kind, Property &P);
  // The address at operand First of MI, with whether it is in the frame and
  // whether nothing ever writes what is there.
  bool getAddress(const MachineInstr &MI, unsigned First,
                  DenseMap<Register, Value *> &Undefs, AddressMode &Mode,
                  Value *&Base, Value *&Index, bool &InFrame, bool &Constant);

  bool importCopy(const MachineInstr &MI);
  bool importStackPointerCopy(const MachineInstr &MI);
  bool importSubregToReg(const MachineInstr &MI);
  bool importVectorSubregToReg(const MachineInstr &MI);
  Operation &makeVectorMove(Value &V, unsigned Moved, unsigned Bits);
  bool importWidenedCondition(const MachineInstr &MI);
  bool importPush(const MachineInstr &MI);
  bool importTailCall(const MachineInstr &MI, Value &State);
  bool importTableJump(const MachineInstr &MI);
  bool findTableBlocks();
  // Whether MBB is one of several blocks that jump through Table.
  bool sharesTable(const MachineBasicBlock &MBB, unsigned Table) const;
  bool staysInBlock(const MachineInstr &MI) const;
  bool importSharedTable(const MachineInstr &MI, unsigned Table);
  Value &getTableAddress(const MachineInstr &User, Register Reg);
  void removeEqualStackArguments();

public:
  Importer(MachineFunction &MF, const X86Target &Tgt, X86ImportedFunction &R)
      : MachineImporter(MF, R,
                        {*Tgt.getOperation(X86::JMP_1),
                         *Tgt.lookupOperation("UNREACHABLE"),
                         X86::RET,
                         X86::EFLAGS,
                         {X86::RAX, X86::RDX},
                         X86::GR64RegClassID,
                         // The return address is in between.
                         /*IncomingBase=*/8,
                         /*LocatesDebugValues=*/false}),
        Tgt(Tgt), R(R), DynamicStack(MFI.hasVarSizedObjects()) {}
};
} // namespace

static bool isLowPart(unsigned SubReg) {
  return SubReg == X86::sub_8bit || SubReg == X86::sub_16bit ||
         SubReg == X86::sub_32bit || SubReg == X86::sub_xmm ||
         SubReg == X86::sub_ymm;
}

static bool isGeneralPurpose(MCRegister Reg) {
  return X86::GR64RegClass.contains(Reg) || X86::GR32RegClass.contains(Reg) ||
         X86::GR16RegClass.contains(Reg) || X86::GR8RegClass.contains(Reg);
}

static bool isMask(const TargetRegisterClass &RC) {
  return X86::VK64RegClass.contains(*RC.begin());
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
  else if (isMask(RC))
    Spec.RegOrClass =
        RC.contains(X86::K0) ? X86::VK64RegClassID : X86::VK64WMRegClassID;
  else
    return refuse(Twine("register class ") + TRI.getRegClassName(&RC));
  C = makeX86ResultConstraint(Spec);
  return true;
}

static Constraint getUseConstraint(MCRegister Reg) {
  OperandSpec Spec;
  Spec.Kind = OperandSpec::ReadRegister;
  Spec.IsFixedReg = true;
  Spec.RegOrClass = Reg;
  return makeX86OperandConstraint(Spec);
}

// All of a general-purpose register.
std::optional<Constraint> Importer::getFixedConstraint(MCRegister Reg) {
  if (!holdsValues(Reg))
    return std::nullopt;
  if (isGeneralPurpose(Reg))
    return Constraint::fixedReg(getX86SubSuperRegister(Reg, 64));
  return getUseConstraint(Reg);
}

// Reg is the low part of Held, or all of a 64-bit register whose low half,
// Held, an instruction wrote, which cleared the rest.
bool Importer::holds(MCRegister Held, const Value &V, MCRegister Reg) const {
  if (TRI.isSuperRegister(Reg, Held))
    return isLowPart(TRI.getSubRegIndex(Held, Reg));
  return TRI.isSubRegister(Reg, Held) &&
         TRI.getSubRegIndex(Reg, Held) == X86::sub_32bit &&
         clearsX86UpperHalf(V);
}

Value &Importer::getLoadState(const MachineInstr &MI, bool InFrame,
                              bool &Constant, bool &Ordered) {
  // A volatile or atomic load, or one that nothing describes, is ordered
  // like an effect: two of them are never one.
  // An entry of a jump table is in bounds only behind the range check of its
  // index, so it must not move to where that check has not happened.
  if (any_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
        const PseudoSourceValue *PSV = MMO->getPseudoValue();
        return PSV && PSV->isJumpTable();
      }))
    Constant = false;
  else
    Constant |= MI.isDereferenceableInvariantLoad();
  Ordered = !Constant && MI.hasOrderedMemoryRef();
  if (Ordered)
    return flushLoads();
  if (!Constant)
    return *Effect;
  return InFrame ? getFrameState() : getArbitraryState();
}

void Importer::clearPhys() {
  LostCopy |= !UnreadCopies.empty();
  UnreadCopies.clear();
  Phys.clear();
}

static ConstantAddress getSlotAddress(StackObject &Slot) {
  ConstantAddress Address;
  Address.Reloc = Relocation::StackAddress;
  Address.SymbolKind = ConstantAddress::Slot;
  Address.Object = &Slot;
  return Address;
}

Value *Importer::getUse(const MachineInstr &MI, const MachineOperand &MO,
                        DenseMap<Register, Value *> &Undefs) {
  Register Reg = MO.getReg();
  if (!Reg.isVirtual()) {
    refuse(MI, Twine("operand ") + TRI.getName(Reg));
    return nullptr;
  }
  if (HighBytes.count(Reg)) {
    refuse(MI, "read of a high byte");
    return nullptr;
  }
  if (is_contained(OutgoingBases, Reg)) {
    // The address of the arguments of the call in memory, as a value.
    AddressMode Mode;
    Mode.HasAddress = true;
    Mode.Address = getSlotAddress(*Outgoing);
    Operation &Lea = buildX86Operation(Tgt, F, X86::LEA64r, {}, nullptr, &Mode);
    Lea.addOperand(Constraint::state(), &getFrameState());
    // Between the allocas around it, whose writes of the stack pointer move
    // the arguments.
    if (DynamicStack) {
      Lea.addOperand(Constraint::state(), &flushLoads());
      Effect = &Lea.addResult(Constraint::state());
    }
    append(Lea, &MI);
    return Lea.Results[0];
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
  if (SharedTables.contains(Reg))
    return &getTableAddress(MI, Reg);
  Value *V = VRegs.lookup(Reg);
  if (!V)
    refuse(MI, "use without a definition in front");
  return V;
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
  if (New)
    return true;
  // A library call by name, as of a lowered intrinsic, and the global whose
  // symbol has that name are one symbol: the export writes the global for both.
  const MachineOperand &Known = It->second;
  const MachineOperand &Global = Known.isGlobal() ? Known : MO;
  bool OneSymbol =
      Known.getType() == MO.getType()
          ? !MO.isGlobal() || Known.getGlobal() == MO.getGlobal()
          : Global.isGlobal() && (Known.isSymbol() || MO.isSymbol()) &&
                MF.getTarget().getSymbol(Global.getGlobal())->getName() ==
                    Address.Symbol;
  if (!OneSymbol)
    return refuse(MI, "two symbols of one name");
  if (Known.isSymbol())
    It->second = Template;
  return true;
}

bool Importer::getImmediate(const MachineInstr &MI, const MachineOperand &MO,
                            PropertyKind Kind, Property &P) {
  if (MO.isImm()) {
    P.Int = MO.getImm();
    return true;
  }
  if (Kind != PropertyKind::IntOrConstantAddress)
    return refuse(MI, "immediate that is no number");
  P.IsAddress = true;
  P.Address.HasAddress = true;
  return getSymbol(MI, MO, /*RipBase=*/false, P.Address.Address);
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
    Mode.Address = getSlotAddress(getSlot(BaseMO.getIndex()));
  } else if (BaseMO.getReg() == X86::RIP) {
    RipBase = true;
  } else if (is_contained(OutgoingBases, BaseMO.getReg())) {
    InFrame = true;
    Mode.HasAddress = true;
    Mode.Address = getSlotAddress(*Outgoing);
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
    // The block that jumps through the table; where several do, each reads
    // the address in its own block.
    unsigned Table = DispMO.getIndex();
    const MachineBasicBlock *Jumps = nullptr;
    if (sharesTable(*MI.getParent(), Table)) {
      if (!staysInBlock(MI))
        return refuse(MI, "jump table of several blocks outside them");
      Jumps = MI.getParent();
    } else {
      for (auto [Block, BlockTable] : TableBlocks)
        if (BlockTable == Table) {
          if (Jumps)
            return refuse(MI, "jump table of several blocks outside them");
          Jumps = Block;
        }
    }
    if (!Jumps || DispMO.getTargetFlags() != X86II::MO_NO_FLAG ||
        (!RipBase && Base))
      return refuse(MI, "jump table that no block jumps through");
    Mode.Address.SymbolKind = ConstantAddress::JumpTable;
    Mode.Address.Reloc = RipBase ? Relocation::RipRel : Relocation::Absolute;
    Mode.Address.TableBlock = Blocks.lookup(Jumps);
    Constant = true;
    return true;
  }
  if (!getSymbol(MI, DispMO, RipBase, Mode.Address))
    return false;
  Constant = DispMO.isCPI() || Mode.Address.Reloc == Relocation::GotPcRel ||
             Mode.Address.Reloc == Relocation::GotTpOff;
  return true;
}

bool Importer::checkTarget() {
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
  if (Fn.getCallingConv() == CallingConv::X86_INTR)
    return refuse("interrupt handler");
  // Nor is arithmetic ordered against what reads the exception flags.
  if (Fn.hasFnAttribute(Attribute::StrictFP))
    return refuse("strict floating-point semantics");
  return true;
}

bool Importer::importCopy(const MachineInstr &MI) {
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  if (Dst.getSubReg())
    return refuse(MI, "into a subregister");
  if (DynamicStack &&
      (Dst.getReg() == X86::RSP ||
       (Src.getReg() == X86::RSP && !(InCallFrame && Outgoing))))
    return importStackPointerCopy(MI);
  Value *V;
  bool General;
  if (Src.getSubReg() == X86::sub_8bit_hi && Dst.getReg().isVirtual()) {
    if (!(V = VRegs.lookup(Src.getReg())))
      return refuse(MI, "use without a definition in front");
    HighBytes[Dst.getReg()] = V;
    return true;
  }
  if (Src.getReg().isVirtual()) {
    DenseMap<Register, Value *> Undefs;
    if (!(V = getUse(MI, Src, Undefs)))
      return false;
    General = isGeneralPurpose(*MRI.getRegClass(Src.getReg())->begin());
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
  // From or to a mask register it is a KMOV, as in copyPhysReg(). Between two
  // of those it is one of equal widths, whatever part of them the classes name.
  const TargetRegisterClass &RC = *MRI.getRegClass(Dst.getReg());
  bool FromMask =
      Src.getReg().isVirtual() && isMask(*MRI.getRegClass(Src.getReg()));
  if (FromMask != isMask(RC)) {
    unsigned Bits =
        TRI.getRegSizeInBits(FromMask ? RC : *MRI.getRegClass(Src.getReg()));
    if (Src.getSubReg() ||
        (FromMask ? !isGeneralPurpose(*RC.begin()) : !General) ||
        !Src.getReg().isVirtual() || (Bits != 32 && Bits != 64))
      return refuse(MI, "between register banks");
    bool Wide = MF.getSubtarget<X86Subtarget>().hasBWI();
    unsigned Opcode = Bits == 64 ? (FromMask ? X86::KMOVQrk : X86::KMOVQkr)
                      : Wide     ? (FromMask ? X86::KMOVDrk : X86::KMOVDkr)
                                 : (FromMask ? X86::KMOVWrk : X86::KMOVWkr);
    Operation &Move = buildX86Operation(Tgt, F, Opcode, {V});
    append(Move, &MI);
    VRegs[Dst.getReg()] = Move.Results[0];
    return true;
  }
  if (FromMask) {
    VRegs[Dst.getReg()] = V;
    return true;
  }
  // Between general-purpose registers a copy is one of equal widths or of
  // a low part; between vector registers one of equal widths, of the low part
  // too, which its readers read in place (matchVectorWidths).
  Constraint C;
  if (!getConstraint(RC, C))
    return false;
  if (General != isGeneralPurpose(*RC.begin()))
    return refuse(MI, "between register banks");
  if (!General && Src.getReg().isVirtual()) {
    Constraint SrcC;
    if (!getConstraint(*MRI.getRegClass(Src.getReg()), SrcC))
      return false;
    unsigned SrcBits = Src.getSubReg()
                           ? TRI.getSubRegIdxSize(Src.getSubReg())
                           : Tgt.getRegisters().getClassSizeInBits(SrcC.Class);
    if (SrcBits != Tgt.getRegisters().getClassSizeInBits(C.Class))
      return refuse(MI, "between vector widths");
  }
  VRegs[Dst.getReg()] = V;
  return true;
}

// A copy out of the stack pointer or into it, where allocas move it. Both are
// effects, so that each read comes before the next write, and a write after
// what may still use the memory that it releases.
bool Importer::importStackPointerCopy(const MachineInstr &MI) {
  const MachineOperand &Src = MI.getOperand(1);
  bool Write = MI.getOperand(0).getReg() == X86::RSP;
  const MachineOperand &Other = MI.getOperand(Write ? 1 : 0);
  if (!Other.getReg().isVirtual() || Other.getSubReg() || Other.isUndef() ||
      TRI.getRegSizeInBits(*MRI.getRegClass(Other.getReg())) != 64)
    return refuse(MI, "stack pointer of this kind");
  // The arguments of a call in memory are at the stack pointer.
  if (InCallFrame && (FramedCall || CallFrame[0]))
    return refuse(MI, "stack pointer in the frame of a call");
  // The landing pad has the stack pointer of the invoke.
  if (Write && Invoked)
    return refuse(MI, "stack pointer written behind an invoke");
  Value *Source = SP;
  DenseMap<Register, Value *> Undefs;
  if (Write && !(Source = getUse(MI, Src, Undefs)))
    return false;
  Operation &Move = buildX86Operation(Tgt, F, X86::MOV64rr, {Source});
  Move.addOperand(Constraint::state(), &flushLoads());
  Effect = &Move.addResult(Constraint::state());
  append(Move, &MI);
  if (Write) {
    Move.Results[0]->Type = Constraint::fixedReg(X86::RSP);
    SP = Move.Results[0];
    FrameMovesSP = InCallFrame;
  } else {
    VRegs[Other.getReg()] = Move.Results[0];
  }
  return true;
}

bool Importer::importSubregToReg(const MachineInstr &MI) {
  const MachineOperand &Src = MI.getOperand(1);
  unsigned SubReg = MI.getOperand(2).getImm();
  if (SubReg == X86::sub_xmm || SubReg == X86::sub_ymm)
    return importVectorSubregToReg(MI);
  if (SubReg != X86::sub_32bit || Src.getSubReg())
    return refuse(MI, "of this part");
  DenseMap<Register, Value *> Undefs;
  Value *V = getUse(MI, Src, Undefs);
  if (!V)
    return false;
  if (!clearsX86UpperHalf(*V)) {
    Operation &Move = buildX86Operation(Tgt, F, X86::MOV32rr, {V});
    append(Move, &MI);
    V = Move.Results[0];
  }
  VRegs[MI.getOperand(0).getReg()] = V;
  return true;
}

// The Bits-wide vector registers whose low bits are those of the registers of
// Class, or the other way around: VR256 and VR512_0_15 for VR128.
static unsigned getVectorClass(unsigned Class, unsigned Bits) {
  bool Extended = Class == X86::VR128XRegClassID ||
                  Class == X86::VR256XRegClassID ||
                  Class == X86::VR512RegClassID;
  switch (Bits) {
  case 128:
    return Extended ? X86::VR128XRegClassID : X86::VR128RegClassID;
  case 256:
    return Extended ? X86::VR256XRegClassID : X86::VR256RegClassID;
  default:
    return Extended ? X86::VR512RegClassID : X86::VR512_0_15RegClassID;
  }
}

static unsigned getVectorSubReg(unsigned Bits) {
  return Bits == 128 ? X86::sub_xmm : X86::sub_ymm;
}

// The width of the vector registers of C, 0 for other registers.
unsigned Importer::getVectorBits(const Constraint &C) const {
  if (!C.isRegister())
    return 0;
  MCRegister Reg = C.Kind == Constraint::FixedReg
                       ? MCRegister(C.Reg)
                       : MCRegister(Tgt.getRegisters().getMembers(C.Class)[0]);
  if (X86::VR512RegClass.contains(Reg))
    return 512;
  if (X86::VR256XRegClass.contains(Reg))
    return 256;
  return X86::VR128XRegClass.contains(Reg) ? 128 : 0;
}

// A VEX move of the low Moved bits of V into a register Bits wide, which
// zeroes the bits above them.
Operation &Importer::makeVectorMove(Value &V, unsigned Moved, unsigned Bits) {
  unsigned ValueBits = getVectorBits(V.Type);
  Operation &Move = buildX86Operation(
      Tgt, F, Moved == 128 ? X86::VMOVAPSrr : X86::VMOVAPSYrr, {&V});
  for (auto [C, Wide] : {std::pair(&Move.Operands[0]->C, ValueBits),
                         std::pair(&Move.Results[0]->Type, Bits)}) {
    if (Wide <= Moved)
      continue;
    C->Class = getVectorClass(C->Class, Wide);
    C->SubReg = getVectorSubReg(Moved);
  }
  return Move;
}

// A value with zeros above it in a wider register: the result of an
// instruction encoded with VEX or EVEX, which zeroes the register above what
// it writes, becomes that wider value; another one is moved so.
bool Importer::importVectorSubregToReg(const MachineInstr &MI) {
  const MachineOperand &Src = MI.getOperand(1);
  unsigned Bits = TRI.getSubRegIdxSize(MI.getOperand(2).getImm());
  Constraint C;
  if (Src.getSubReg() ||
      !getConstraint(*MRI.getRegClass(MI.getOperand(0).getReg()), C))
    return refuse(MI, "of this part");
  DenseMap<Register, Value *> Undefs;
  Value *V = getUse(MI, Src, Undefs);
  if (!V)
    return false;
  const Operation *Def = V->getDefiningOperation();
  uint64_t Encoding =
      Def && Def->Name->MCOpcode && !Def->hasTrait(Trait::Call)
          ? Tgt.getMCInstrInfo().get(Def->Name->MCOpcode).TSFlags &
                X86II::EncodingMask
          : 0;
  if ((Encoding == X86II::VEX || Encoding == X86II::EVEX) &&
      V->Type.Kind == Constraint::RegClass && !V->Type.SubReg &&
      V->Type.TiedTo < 0 && getVectorBits(V->Type) == Bits) {
    V->Type.Class = getVectorClass(V->Type.Class, getVectorBits(C));
    V->Type.SubReg = getVectorSubReg(Bits);
  } else {
    Operation &Move = makeVectorMove(*V, Bits, getVectorBits(C));
    append(Move, &MI);
    V = Move.Results[0];
  }
  VRegs[MI.getOperand(0).getReg()] = V;
  return true;
}

// The byte of a condition inserted into a zeroed register is the condition as
// 32 bits, tied to the zero; another byte or 16 bits so are a zero-extension,
// and inserted into another 32-bit value, that or the value with those bits
// cleared.
bool Importer::importWidenedCondition(const MachineInstr &MI) {
  DenseMap<Register, Value *> Undefs;
  Value *Into = getUse(MI, MI.getOperand(1), Undefs);
  Value *Byte = getUse(MI, MI.getOperand(2), Undefs);
  if (!Into || !Byte)
    return false;
  const Operation *IntoDef = Into->getDefiningOperation();
  const Operation *ByteDef = Byte->getDefiningOperation();
  unsigned SubReg = MI.getOperand(3).getImm();
  bool Zero = IntoDef && IntoDef->Name->MCOpcode == X86::MOV32r0;
  if ((SubReg != X86::sub_8bit && SubReg != X86::sub_16bit) ||
      (!Zero &&
       TRI.getRegSizeInBits(*MRI.getRegClass(MI.getOperand(0).getReg())) != 32))
    return refuse(MI, "into a value");
  if (!Zero || SubReg != X86::sub_8bit || !ByteDef ||
      ByteDef->Name->MCOpcode != X86::SETCCr) {
    bool Low8 = SubReg == X86::sub_8bit;
    Operation &Extend = buildX86Operation(
        Tgt, F, Low8 ? X86::MOVZX32rr8 : X86::MOVZX32rr16, {Byte});
    append(Extend, &MI);
    Value *Result = Extend.Results[0];
    if (!Zero) {
      Operation &Clear = buildX86Operation(Tgt, F, X86::AND32ri, {Into});
      Clear.Props[Clear.Name->findSpec(OperandSpec::Immediate)->Field].Int =
          Low8 ? -256 : -65536;
      Operation &Or =
          buildX86Operation(Tgt, F, X86::OR32rr, {Clear.Results[0], Result});
      for (Operation *Op : {&Clear, &Or}) {
        append(*Op, &MI);
      }
      Result = Or.Results[0];
    }
    VRegs[MI.getOperand(0).getReg()] = Result;
    return true;
  }
  const OperationName &Name = *Tgt.lookupOperation("SETCC32r");
  Operation &Op = F.createOperation(Name);
  Value *Result = nullptr;
  for (const OperandSpec &Spec : Name.Specs) {
    if (Spec.Kind == OperandSpec::ReadRegister)
      Op.addOperand(makeX86OperandConstraint(Spec),
                    Spec.IsFixedReg ? ByteDef->Operands[0]->get() : Into);
    else if (Spec.Kind == OperandSpec::WriteRegister)
      Result = &Op.addResult(makeX86ResultConstraint(Spec));
  }
  Result->Type.TiedTo = 0;
  Op.Operands[0]->C.TiedTo = Result->Number;
  Op.Props[0].ConditionCode = ByteDef->Props[0].ConditionCode;
  append(Op, &MI);
  VRegs[MI.getOperand(0).getReg()] = Result;
  return true;
}

static bool isArgumentPush(unsigned Opcode) {
  return Opcode == X86::PUSH64r || Opcode == X86::PUSH64i32 ||
         Opcode == X86::PUSH64rmm;
}

// The CFI instruction behind Push that says that the push moves the stack
// pointer, as there is one where the frame has no frame pointer.
static std::optional<unsigned> getPushCFI(const MachineInstr &Push) {
  const MachineInstr *Next = Push.getNextNode();
  if (!Next || !Next->isCFIInstruction())
    return std::nullopt;
  unsigned Index = Next->getOperand(0).getCFIIndex();
  const MCCFIInstruction &CFI = Push.getMF()->getFrameInstructions()[Index];
  if (CFI.getOperation() != MCCFIInstruction::OpAdjustCfaOffset ||
      CFI.getOffset() != 8)
    return std::nullopt;
  return Index;
}

bool Importer::importInstruction(const MachineInstr &MI) {
  unsigned Opcode = MI.getOpcode();
  if (MI.isCopy())
    return importCopy(MI);
  if (MI.isSubregToReg())
    return importSubregToReg(MI);
  if (MI.isImplicitDef()) {
    const MachineOperand &Def = MI.getOperand(0);
    // A register that holds nothing from here on, which only an undef use,
    // as of a call argument, may read.
    if (Def.getReg().isPhysical() && holdsValues(Def.getReg())) {
      forgetPhys(Def.getReg());
      return true;
    }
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
  if (Opcode == X86::LEA64r) {
    const MachineOperand &Disp = MI.getOperand(1 + X86::AddrDisp);
    if (Disp.isJTI() && MI.getOperand(1).getReg() == X86::RIP &&
        Disp.getTargetFlags() == X86II::MO_NO_FLAG &&
        count_if(TableBlocks, [&](const auto &Entry) {
          return Entry.second == unsigned(Disp.getIndex());
        }) > 1)
      return importSharedTable(MI, Disp.getIndex());
  }
  // The arguments of a call in memory are in a slot at the stack pointer,
  // which the frame has room for.
  if (Opcode == X86::ADJCALLSTACKDOWN64) {
    if (InCallFrame)
      return refuse(MI, "inside the frame of another call");
    InCallFrame = true;
    FrameMovesSP = false;
    FramedCall = nullptr;
    OutgoingBases.clear();
    for (unsigned I = 0; I != 3; ++I)
      CallFrame[I] = MI.getOperand(I).getImm();
    Outgoing = nullptr;
    if (CallFrame[0] > 0) {
      Outgoing = &F.createStackObject(CallFrame[0], 16);
      Outgoing->HasOutgoingOffset = true;
    }
    Unpushed = CallFrame[2];
    if (Unpushed % 8 || Unpushed > CallFrame[0])
      return refuse(MI, "pushes of this kind");
    return true;
  }
  if (Opcode == X86::ADJCALLSTACKUP64) {
    // That of an alloca has no call.
    if (DynamicStack && InCallFrame && !FramedCall && !CallFrame[0] &&
        !MI.getOperand(0).getImm() && !MI.getOperand(1).getImm()) {
      InCallFrame = false;
      return true;
    }
    if (!InCallFrame || !FramedCall)
      return refuse(MI, "without a call");
    InCallFrame = false;
    CallFrame[3] = MI.getOperand(0).getImm();
    CallFrame[4] = MI.getOperand(1).getImm();
    R.CallFrames[FramedCall] = CallFrame;
    if (Outgoing)
      R.OutgoingCalls[Outgoing] = FramedCall;
    return true;
  }
  // The export carries over what a call has attached.
  if (!MI.isCall() && (MI.getPreInstrSymbol() || MI.getPostInstrSymbol() ||
                       MI.getHeapAllocMarker() || MI.getPCSections() ||
                       MI.getCFIType() || MI.getMMRAMetadata()))
    return refuse(MI, "attached symbol or metadata");
  if (isArgumentPush(Opcode))
    return importPush(MI);
  // The export writes the CFI instruction behind each push again.
  if (MI.isCFIInstruction() && MI.getPrevNode() &&
      isArgumentPush(MI.getPrevNode()->getOpcode()) &&
      getPushCFI(*MI.getPrevNode()))
    return true;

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
  SmallVector<bool, 8> High;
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
      if (MO.isReg() && Spec->RegOrClass == X86::GR8_NOREXRegClassID &&
          (V = HighBytes.lookup(MO.getReg()))) {
        High.resize(Sources.size() + 1);
        High.back() = true;
      } else if (!MO.isReg() || !(V = getUse(MI, MO, Undefs))) {
        return refuse(MI, "operand");
      }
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
  bool Ordered = false;
  if (Name->findSpec(OperandSpec::AntiDependencyState)) {
    State = &getLoadState(MI, InFrame, Constant, Ordered);
  } else if (Name->findSpec(OperandSpec::WriteState)) {
    State = &flushLoads();
  } else if (Name->findSpec(OperandSpec::ReadState)) {
    return refuse(MI, "state that is only read");
  }

  Operation &Op = buildX86Operation(Tgt, F, Opcode, Sources, State,
                                    HasAddress ? &Mode : nullptr, Base, Index);
  R.Locations[&Op] = MI.getDebugLoc();
  Op.MemRefs = F.copyArray(MI.memoperands());
  // The sources are the operands in order, but for those of the state.
  for (unsigned I = 0, Source = 0; Source != High.size(); ++I)
    if (!Op.Operands[I]->C.isState() && High[Source++])
      Op.Operands[I]->C =
          Constraint::regClass(X86::GR64_ABCDRegClassID, X86::sub_8bit_hi);
  // A NOREX instruction reads a value in a register that its class lacks
  // through a copy.
  for (Operand *O : Op.Operands) {
    const Constraint &Type = O->get()->Type;
    if (O->C.Kind != Constraint::RegClass ||
        Type.Kind != Constraint::FixedReg ||
        !X86::GR64RegClass.contains(Type.Reg) ||
        Tgt.getRegisters().getOuterRegister(Type.Reg, O->C.Class))
      continue;
    Operation &Copy = buildX86Operation(Tgt, F, X86::MOV64rr, {O->get()});
    append(Copy, &MI);
    O->set(Copy.Results[0]);
  }
  for (const OperandSpec &Spec : Name->Specs) {
    if (Spec.Field < 0 || Spec.MCOperand < 0)
      continue;
    const MachineOperand &MO = MI.getOperand(Spec.MCOperand);
    Property &P = Op.Props[Spec.Field];
    switch (Spec.Kind) {
    case OperandSpec::Immediate:
      if (!getImmediate(MI, MO, Name->Fields[Spec.Field].Kind, P))
        return false;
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
      Op.addOperand(getUseConstraint(Reg), V);
    }
    const uint32_t *Mask = Variadic.begin()->getRegMask();
    R.Calls[&Op] = &MI;
    if (!InCallFrame || FramedCall || FrameMovesSP)
      return refuse(MI, "call without a frame of its own");
    if (Unpushed)
      return refuse(MI, "call in front of the pushes of its arguments");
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
    // What va_start saves: the offset of the area of the vector registers,
    // which the function's info has, then those of the arguments.
    if (Opcode == X86::VASTART_SAVE_XMM_REGS) {
      if (Variadic.empty() || !Variadic.begin()->isImm() ||
          Variadic.begin()->getImm() !=
              MF.getInfo<X86MachineFunctionInfo>()->getVarArgsFPOffset())
        return refuse(MI, "offset of this kind");
      Variadic = drop_begin(Variadic);
      for (; !Variadic.empty() && !Variadic.begin()->isImplicit();
           Variadic = drop_begin(Variadic)) {
        const MachineOperand &MO = *Variadic.begin();
        Value *V =
            MO.isReg() && MO.isUse() && X86::VR128RegClass.contains(MO.getReg())
                ? findPhys(MO.getReg())
                : nullptr;
        if (!V)
          return refuse(MI, "operand");
        Op.addOperand(getUseConstraint(MO.getReg()), V);
      }
    }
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
    setPhys(Reg, Op.addResult(getUseConstraint(Reg)));
  if (IsCall && InvokeBegin)
    return importInvoke(MI, Op,
                        Tgt.lookupOperation((Op.Name->Name + "_INVOKE").str()));
  return true;
}

// A push of an argument of a call is the store into the call's slot of
// arguments that it does, from the highest offset down; that of a value in
// memory is a load and the store.
bool Importer::importPush(const MachineInstr &MI) {
  if (!InCallFrame || FramedCall || Unpushed < 8)
    return refuse(MI, "push outside the arguments of a call");
  std::optional<unsigned> CFI = getPushCFI(MI);
  if (NumPushes++ && CFI.has_value() != R.PushCFI.has_value())
    return refuse(MI, "push with and without CFI");
  R.PushCFI = CFI;
  Unpushed -= 8;
  DenseMap<Register, Value *> Undefs;
  Value *Source = nullptr;
  if (MI.getOpcode() == X86::PUSH64r) {
    if (!(Source = getUse(MI, MI.getOperand(0), Undefs)))
      return false;
  } else if (MI.getOpcode() == X86::PUSH64rmm) {
    AddressMode Mode;
    Value *Base, *Index;
    bool InFrame, Constant, Ordered;
    if (!getAddress(MI, 0, Undefs, Mode, Base, Index, InFrame, Constant))
      return false;
    Value &State = getLoadState(MI, InFrame, Constant, Ordered);
    Operation &Load =
        buildX86Operation(Tgt, F, X86::MOV64rm, {}, &State, &Mode, Base, Index);
    if (InFrame)
      Load.addOperand(Constraint::state(), &getFrameState());
    R.Locations[&Load] = MI.getDebugLoc();
    Load.MemRefs = F.copyArray(MI.memoperands());
    append(Load);
    const OperationName &Name = *Load.Name;
    Source = Load.Results[Name.findSpec(OperandSpec::WriteRegister)->Index];
    Value *Read =
        Load.Results[Name.findSpec(OperandSpec::AntiDependencyState)->Index];
    if (Ordered)
      Effect = Read;
    else if (!Constant)
      Loads.push_back(Read);
  }
  AddressMode Mode;
  Mode.HasAddress = true;
  Mode.Address = getSlotAddress(*Outgoing);
  Mode.Address.Offset = Unpushed;
  Operation &Store = buildX86Operation(
      Tgt, F, Source ? X86::MOV64mr : X86::MOV64mi32,
      Source ? ArrayRef<Value *>(Source) : ArrayRef<Value *>(), &flushLoads(),
      &Mode);
  const OperationName &Name = *Store.Name;
  if (!Source) {
    unsigned Field = Name.findSpec(OperandSpec::Immediate)->Field;
    if (!getImmediate(MI, MI.getOperand(0), Name.Fields[Field].Kind,
                      Store.Props[Field]))
      return false;
  }
  Store.addOperand(Constraint::state(), &getFrameState());
  append(Store, &MI);
  Effect = Store.Results[Name.findSpec(OperandSpec::WriteState)->Index];
  return true;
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
  Op.MemRefs = F.copyArray(MI.memoperands());
  R.Calls[&Op] = &MI;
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
    Op.addOperand(getUseConstraint(Reg), V);
  }
  append(Op);
  BlockEdge &Edge = B->addSuccessor(*Exit);
  Edge.addOperand(Op.Results[0]);
  for (MCRegister Reg : R.ReturnRegs)
    Edge.addOperand(&Op.addResult(*getFixedConstraint(Reg)));
  Edge.addOperand(SP);
  return true;
}

// The jump table of each block that jumps through one: the one that the block
// names or whose address its target is computed from, or else the only one
// whose blocks are the block's successors.
bool Importer::findTableBlocks() {
  const MachineJumpTableInfo *Tables = MF.getJumpTableInfo();
  if (!Tables || Tables->isEmpty())
    return true;
  for (const MachineBasicBlock &MBB : MF) {
    auto Last = MBB.getLastNonDebugInstr();
    if (Last == MBB.end() ||
        (Last->getOpcode() != X86::JMP64r && Last->getOpcode() != X86::JMP64m))
      continue;
    int Table = -1;
    for (const MachineInstr &MI : MBB)
      for (const MachineOperand &MO : MI.operands())
        if (MO.isJTI()) {
          if (Table >= 0 && Table != MO.getIndex())
            return refuse("block with two jump tables");
          Table = MO.getIndex();
        }
    // The address of the table may come from another block.
    if (Table < 0 && Last->getOpcode() == X86::JMP64r) {
      SmallVector<Register, 4> Work = {Last->getOperand(0).getReg()};
      SmallDenseSet<Register, 8> Seen;
      while (!Work.empty()) {
        Register Reg = Work.pop_back_val();
        const MachineInstr *Def = Reg.isVirtual() && Seen.insert(Reg).second
                                      ? MRI.getVRegDef(Reg)
                                      : nullptr;
        // What memory a load reads is not the address it adds to.
        if (!Def || Def->isPHI() || Def->mayLoad())
          continue;
        for (const MachineOperand &MO : Def->operands()) {
          if (MO.isReg() && MO.isUse()) {
            Work.push_back(MO.getReg());
          } else if (MO.isJTI()) {
            if (Table >= 0 && Table != MO.getIndex())
              return refuse("block with two jump tables");
            Table = MO.getIndex();
          }
        }
      }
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
    if (Table < 0)
      return refuse("jump without a jump table");
    TableBlocks[&MBB] = Table;
  }
  return true;
}

bool Importer::sharesTable(const MachineBasicBlock &MBB, unsigned Table) const {
  auto It = TableBlocks.find(&MBB);
  return It != TableBlocks.end() && It->second == Table &&
         count_if(TableBlocks,
                  [&](const auto &Entry) { return Entry.second == Table; }) > 1;
}

// Whether every value computed from the results of MI stays in its block. The
// target of a jump must, as another block would jump through this one's table.
bool Importer::staysInBlock(const MachineInstr &MI) const {
  SmallVector<const MachineInstr *, 8> Work = {&MI};
  SmallPtrSet<const MachineInstr *, 8> Seen = {&MI};
  while (!Work.empty()) {
    for (const MachineOperand &Def : Work.pop_back_val()->defs()) {
      if (!Def.getReg().isVirtual())
        continue;
      for (const MachineInstr &User :
           MRI.use_nodbg_instructions(Def.getReg())) {
        if (User.getParent() != MI.getParent() || User.isPHI())
          return false;
        if (Seen.insert(&User).second)
          Work.push_back(&User);
      }
    }
  }
  return true;
}

// MI computes the address of a table that several blocks jump through. The
// tables of the blocks differ once their edges are split, so each block that
// reads the address computes that of its own.
bool Importer::importSharedTable(const MachineInstr &MI, unsigned Table) {
  Register Reg = MI.getOperand(0).getReg();
  for (const MachineInstr &User : MRI.use_nodbg_instructions(Reg))
    if (User.isPHI() || !sharesTable(*User.getParent(), Table) ||
        !staysInBlock(User))
      return refuse(MI, "jump table of several blocks outside them");
  SharedTables[Reg] = &MI;
  return true;
}

Value &Importer::getTableAddress(const MachineInstr &User, Register Reg) {
  Value *&V = TableAddresses[{User.getParent(), Reg}];
  if (V)
    return *V;
  const MachineInstr &MI = *SharedTables.lookup(Reg);
  AddressMode Mode;
  Mode.HasAddress = true;
  Mode.Address.SymbolKind = ConstantAddress::JumpTable;
  Mode.Address.Reloc = Relocation::RipRel;
  Mode.Address.TableBlock = B;
  Operation &Lea = buildX86Operation(Tgt, F, X86::LEA64r, {}, nullptr, &Mode);
  // Like a load, so that it stays in the block. In registers across the blocks,
  // the addresses of all tables would compete.
  Lea.addOperand(Constraint::state(), Effect);
  Loads.push_back(&Lea.addResult(Constraint::state()));
  append(Lea, &MI);
  V = Lea.Results[0];
  return *V;
}

// A jump through a table, to an address in a register or in the table: an
// edge per successor, and for each entry of the table the edge it takes.
bool Importer::importTableJump(const MachineInstr &MI) {
  auto It = TableBlocks.find(MI.getParent());
  if (It == TableBlocks.end())
    return refuse(MI, "jump without a jump table");
  unsigned Table = It->second;
  DenseMap<Register, Value *> Undefs;
  Operation *Op;
  if (MI.getOpcode() == X86::JMP64m) {
    AddressMode Mode;
    Value *Base, *Index;
    bool InFrame, Constant;
    if (!getAddress(MI, 0, Undefs, Mode, Base, Index, InFrame, Constant))
      return false;
    if (Mode.Address.SymbolKind != ConstantAddress::JumpTable)
      return refuse(MI, "jump through memory other than a jump table");
    Op = &buildX86Operation(Tgt, F, X86::JMP64m, {}, &getArbitraryState(),
                            &Mode, Base, Index);
  } else {
    Value *Target = getUse(MI, MI.getOperand(0), Undefs);
    if (!Target)
      return false;
    Op = &buildX86Operation(Tgt, F, X86::JMP64r, {Target});
  }
  Op->MemRefs = F.copyArray(MI.memoperands());
  append(*Op, &MI);
  R.JumpTables[B] = Table;
  return addTableEdges(MI, Table);
}

bool Importer::importTerminators(const MachineBasicBlock &MBB,
                                 ArrayRef<const MachineInstr *> Terminators,
                                 ArrayRef<const MachineBasicBlock *> Successors,
                                 Value &End) {
  auto Branch = [&](const MachineInstr &MI, unsigned Condition,
                    const MachineBasicBlock &Taken,
                    const MachineBasicBlock &Other) {
    if (&Taken == &Other || Successors.size() != 2)
      return refuse(MI, "two edges to one block");
    Value *Flags = findPhys(X86::EFLAGS);
    if (!Flags)
      return refuse(MI, "flags without a definition in the block");
    if (isFloatFlags(Flags))
      Condition |= X86Cond::Float;
    Operation &Op = buildX86Operation(Tgt, F, X86::JCC_1, {Flags});
    *getTestedCondition(Op) = Condition;
    append(Op, &MI);
    addBranchEdges(MBB, Taken, Other);
    return true;
  };

  const MachineInstr &First = *Terminators.front();
  if (Terminators.size() == 1) {
    if (First.getOpcode() == X86::JMP64r || First.getOpcode() == X86::JMP64m)
      return importTableJump(First);
    if (First.getOpcode() == X86::JCC_1 && Successors.size() == 2) {
      const MachineBasicBlock *Taken = First.getOperand(0).getMBB();
      for (const MachineBasicBlock *Other : Successors)
        if (Other != Taken)
          return Branch(First, First.getOperand(1).getImm(), *Taken, *Other);
    }
    if (First.getOpcode() == X86::RET) {
      Operation &Op = F.createOperation(*Tgt.getOperation(X86::RET));
      Op.Props[0].Int = First.getOperand(0).getImm();
      append(Op, &First);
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
      Edge.addOperand(SP);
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
    for (const MachineBasicBlock *Successor : Successors)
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

void Importer::addTargetArguments(const MachineBasicBlock &MBB, Block &New) {
  if (DynamicStack)
    StackArguments[&MBB] = &New.addArgument(Constraint::fixedReg(X86::RSP));
}

void Importer::addTargetOperands(BlockEdge &Edge,
                                 const MachineBasicBlock &Source,
                                 const MachineBasicBlock &Dest) {
  if (StackArguments.contains(&Dest))
    Edge.addOperand(EndStackPointers.lookup(&Source));
}

// The entry gets the stack pointer, and the exit gets it back.
bool Importer::createBlocks() {
  if (!MachineImporter::createBlocks())
    return false;
  StackPointer = &F.getEntry().addArgument(Constraint::fixedReg(X86::RSP));
  Exit->addArgument(Constraint::fixedReg(X86::RSP));
  return findTableBlocks();
}

void Importer::startBlock(const MachineBasicBlock &MBB) {
  SP = StackArguments.lookup(&MBB);
  if (!SP)
    SP = StackPointer;
  InCallFrame = false;
}

bool Importer::finishBlock(const MachineBasicBlock &MBB) {
  EndStackPointers[&MBB] = SP;
  return !InCallFrame || refuse("frame of a call across blocks");
}

bool Importer::readAtWidth(Constraint &C, unsigned Bits,
                           unsigned ValueBits) const {
  if (C.SubReg || C.OuterClass != NoClass ||
      getVectorClass(C.Class, Bits) != C.Class)
    return false;
  if (ValueBits > Bits)
    C.SubReg = getVectorSubReg(Bits);
  else
    C.OuterClass = C.Class;
  C.Class = getVectorClass(C.Class, ValueBits);
  return true;
}

// A block whose edges in pass one value of the stack pointer, or the block's
// own, has that value.
void Importer::removeEqualStackArguments() {
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const MachineBasicBlock &MBB : MF) {
      Value *&Arg = StackArguments[&MBB], *Passed = nullptr;
      if (!Arg)
        continue;
      bool Equal = true;
      for (BlockEdge *Edge : cast<Block>(Arg->Owner)->Ins) {
        Value *V = Edge->Operands[Arg->Number]->get();
        Equal &= V == Arg || !Passed || V == Passed;
        if (V != Arg)
          Passed = V;
      }
      if (!Equal || !Passed)
        continue;
      Arg->replaceAllUsesWith(*Passed);
      removeBlockArgument(*Arg);
      Arg = nullptr;
      Changed = true;
    }
  }
}

bool Importer::finish() {
  if (!matchVectorWidths())
    return false;
  if (DynamicStack)
    removeEqualStackArguments();
  return true;
}
} // namespace llvm::lindwurm

std::string lindwurm::importX86MachineFunction(MachineFunction &MF,
                                               const X86Target &Tgt,
                                               X86ImportedFunction &Result) {
  Result.F = std::make_unique<MIFunction>(Tgt, MF.getSubtarget());
  Result.F->Name = MF.getName().str();
  if (MF.getRegInfo().isReserved(X86::RBP))
    Result.F->Properties |= FunctionProperty::FramePointer;
  return Importer(MF, Tgt, Result).run();
}
