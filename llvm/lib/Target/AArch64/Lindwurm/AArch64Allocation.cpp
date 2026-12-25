//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What scheduling and register allocation ask of AArch64. A value that is a
// part of a register is copied, stored and reloaded as that part: each of these
// instructions clears the rest of the register, as the one that defined the
// value did if anything reads more.
//
//===----------------------------------------------------------------------===//

#include "AArch64ExpandImm.h"
#include "AArch64InstrInfo.h"
#include "AArch64Lindwurm.h"
#include "AArch64Subtarget.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

// The value of the property that is operand MCOperand of the instruction.
static const Property *getProperty(const Operation &Op, unsigned MCOperand) {
  const OperandSpec *Spec = Op.Name->findMCOperand(MCOperand);
  return Spec && Spec->Kind == OperandSpec::Immediate ? &Op.Props[Spec->Field]
                                                      : nullptr;
}

StackObject *lindwurm::getAArch64SpillSlot(const Operation &Op) {
  switch (Op.Name->MCOpcode) {
  case AArch64::LDRBui:
  case AArch64::LDRHui:
  case AArch64::LDRWui:
  case AArch64::LDRXui:
  case AArch64::LDRSui:
  case AArch64::LDRDui:
  case AArch64::LDRQui:
  case AArch64::STRBui:
  case AArch64::STRHui:
  case AArch64::STRWui:
  case AArch64::STRXui:
  case AArch64::STRSui:
  case AArch64::STRDui:
  case AArch64::STRQui:
    break;
  default:
    return nullptr;
  }
  const Property *Base = getProperty(Op, 1), *Offset = getProperty(Op, 2);
  if (!Base || !Offset || Offset->IsAddress || Offset->Int != 0 ||
      Base->Address.Address.Reloc != Relocation::StackAddress)
    return nullptr;
  StackObject *Slot = Base->Address.Address.Object;
  return Slot && !Slot->HasIncomingOffset ? Slot : nullptr;
}

// The bytes that a load or store of getAArch64SpillSlot() accesses, with
// whether it is one of a vector register.
static std::pair<unsigned, bool> getAccessedBytes(unsigned Opcode) {
  switch (Opcode) {
  case AArch64::LDRBui:
  case AArch64::STRBui:
    return {1, true};
  case AArch64::LDRHui:
  case AArch64::STRHui:
    return {2, true};
  case AArch64::LDRSui:
  case AArch64::STRSui:
    return {4, true};
  case AArch64::LDRDui:
  case AArch64::STRDui:
    return {8, true};
  case AArch64::LDRQui:
  case AArch64::STRQui:
    return {16, true};
  case AArch64::LDRWui:
  case AArch64::STRWui:
    return {4, false};
  default:
    return {8, false};
  }
}

// How many low bits of its register an operand or value with constraint C is;
// 0 for all.
static unsigned getBits(const Constraint &C) {
  switch (C.SubReg) {
  case AArch64::bsub:
    return 8;
  case AArch64::hsub:
    return 16;
  case AArch64::ssub:
  case AArch64::sub_32:
    return 32;
  case AArch64::dsub:
    return 64;
  default:
    return 0;
  }
}

namespace {
class AArch64RegAllocTarget : public RegAllocTarget {
  const AArch64Target &Tgt;
  const RegisterTable &Regs;
  MIFunction &F;
  // What each slot holds: the type of its values, without a register.
  DenseMap<const StackObject *, Constraint> SlotTypes;
  lindwurm::Value *FrameState = nullptr;

  lindwurm::Value &getFrameState() {
    if (!FrameState)
      FrameState = &makeFrameState(F);
    return *FrameState;
  }

public:
  AArch64RegAllocTarget(const AArch64Target &Tgt, MIFunction &F,
                        const RegUnits &Reserved, ArrayRef<PressureBank> Banks,
                        bool IsMachO)
      : Tgt(Tgt), Regs(Tgt.getRegisters()), F(F) {
    Unallocatable = Reserved;
    PressureBanks = Banks.vec();
    // Of `stp` and `ldp`.
    CallerValuesPerSave = 2;
    // The compact unwind format knows certain pairs only.
    if (IsMachO)
      for (auto [First, Last] :
           {std::pair(AArch64::X19, AArch64::X28), {AArch64::D8, AArch64::D15}})
        for (unsigned Reg = First; Reg < Last; Reg += 2) {
          SavedTogether[Reg] = Reg + 1;
          SavedTogether[Reg + 1] = Reg;
        }
    // Many cores rename a copy away.
    CopyCost = 0.25;
    DefineInCallerRegisters = true;
  }

  lindwurm::Value &makeCopy(Operation &Before, lindwurm::Value &V,
                            unsigned Class) override {
    Operation &Op =
        Tgt.buildCopy(F, V, Class == NoClass ? getCopyClass(V) : Class);
    insertBefore(Before, Op);
    return *Op.Results[0];
  }
  lindwurm::Value &rematerialize(Operation &Before,
                                 lindwurm::Value &V) override {
    Operation &Clone = F.cloneOperation(*V.getDefiningOperation());
    lindwurm::Value &Result = *Clone.Results[V.Number];
    Result.Type.Reg = 0;
    insertBefore(Before, Clone);
    return Result;
  }
  StackObject &makeSpillSlot(const lindwurm::Value &V) override;
  lindwurm::Value &spill(Operation &Before, lindwurm::Value &V,
                         StackObject &Slot) override;
  lindwurm::Value &reload(Operation &Before, StackObject &Slot) override;
  bool spillConstant(Operation &Before, lindwurm::Value &V,
                     StackObject &Slot) override;
  bool classify(const Operation &Op, ValueTransfer &Transfer) override;
  // The class of a value, and for one in a fixed register all of its kind.
  unsigned getCopyClass(const lindwurm::Value &V) override {
    return V.Type.Kind == Constraint::RegClass ? V.Type.Class
                                               : getWidestCopyClass(V);
  }
  unsigned getWidestCopyClass(const lindwurm::Value &V) override {
    if (!V.Type.isRegister() || V.Type.Reg == AArch64::NZCV)
      return NoClass;
    switch (Tgt.getVectorBits(V.Type)) {
    case 64:
      return AArch64::FPR64RegClassID;
    case 128:
      return AArch64::FPR128RegClassID;
    default:
      return AArch64::GPR64commonRegClassID;
    }
  }
  double getRecreationCost(const lindwurm::Value &V) override;
  unsigned getWrittenClass(const lindwurm::Value &V) override;
  unsigned getValueBits(const lindwurm::Value &V) override {
    return getBits(V.Type);
  }
  unsigned getOperandBits(const Operation &Op, unsigned Index) override {
    const Constraint &C = Op.Operands[Index]->C;
    return C.Kind == Constraint::RegClass && C.OuterClass != NoClass
               ? 0
               : getBits(C);
  }
  bool getRegisterConstant(const Operation &Op, uint64_t &Constant) override;
};
} // namespace

StackObject &AArch64RegAllocTarget::makeSpillSlot(const lindwurm::Value &V) {
  unsigned Bits = getBits(V.Type);
  uint64_t Size = Bits ? Bits / 8 : Tgt.getVectorBits(V.Type) == 128 ? 16 : 8;
  StackObject &Slot = F.createStackObject(Size, Size);
  Slot.IsSpillSlot = true;
  SlotTypes[&Slot] = Constraint::regClass(getWidestCopyClass(V), V.Type.SubReg);
  return Slot;
}

lindwurm::Value &AArch64RegAllocTarget::spill(Operation &Before,
                                              lindwurm::Value &V,
                                              StackObject &Slot) {
  bool IsVector = Tgt.getVectorBits(V.Type);
  unsigned Opcode;
  switch (Slot.Size) {
  case 1:
    Opcode = AArch64::STRBui;
    break;
  case 2:
    Opcode = AArch64::STRHui;
    break;
  case 4:
    Opcode = IsVector ? AArch64::STRSui : AArch64::STRWui;
    break;
  case 8:
    Opcode = IsVector ? AArch64::STRDui : AArch64::STRXui;
    break;
  default:
    Opcode = AArch64::STRQui;
    break;
  }
  Operation &Op = Tgt.build(F, Opcode, {V, Slot, AArch64Source(int64_t(0))},
                            &getFrameState());
  // The part of the register that is stored, whichever class the value has.
  Constraint &C = Op.Operands[1]->C;
  unsigned SubReg = C.SubReg;
  C = Constraint::regClass(getWidestCopyClass(V), SubReg);
  if (Slot.Size == 8 && Tgt.getVectorBits(V.Type) == 128)
    C.SubReg = AArch64::dsub;
  insertBefore(Before, Op);
  return *Op.Results[0];
}

lindwurm::Value &AArch64RegAllocTarget::reload(Operation &Before,
                                               StackObject &Slot) {
  Constraint Type = SlotTypes.lookup(&Slot);
  bool IsVector = Tgt.getVectorBits(Type);
  unsigned Opcode;
  switch (Slot.Size) {
  case 1:
    Opcode = AArch64::LDRBui;
    break;
  case 2:
    Opcode = AArch64::LDRHui;
    break;
  case 4:
    Opcode = IsVector ? AArch64::LDRSui : AArch64::LDRWui;
    break;
  case 8:
    Opcode = IsVector ? AArch64::LDRDui : AArch64::LDRXui;
    break;
  default:
    Opcode = AArch64::LDRQui;
    break;
  }
  // The order of instructions is final, so the load depends on the frame
  // alone, not on the store that filled the slot.
  Operation &Op =
      Tgt.build(F, Opcode, {Slot, AArch64Source(int64_t(0))}, &getFrameState());
  lindwurm::Value &Result = getAArch64Result(Op);
  Result.Type = Type;
  insertBefore(Before, Op);
  return Result;
}

bool AArch64RegAllocTarget::spillConstant(Operation &Before, lindwurm::Value &V,
                                          StackObject &Slot) {
  uint64_t Constant;
  if (!getRegisterConstant(*V.getDefiningOperation(), Constant) || Constant)
    return false;
  bool Wide = Slot.Size == 8;
  insertBefore(Before,
               Tgt.build(F, Wide ? AArch64::STRXui : AArch64::STRWui,
                         {MCRegister(Wide ? AArch64::XZR : AArch64::WZR), Slot,
                          AArch64Source(int64_t(0))},
                         &getFrameState()));
  return true;
}

bool AArch64RegAllocTarget::classify(const Operation &Op,
                                     ValueTransfer &Transfer) {
  Transfer = ValueTransfer();
  if (Op.Name->MCOpcode == TargetOpcode::COPY) {
    Transfer.Bits = getBits(Op.Operands[0]->C);
    Transfer.Moves.push_back({0, 0});
    return true;
  }
  if (!(Transfer.Slot = getAArch64SpillSlot(Op)))
    return false;
  unsigned Bytes = getAccessedBytes(Op.Name->MCOpcode).first;
  if (Op.hasTrait(Trait::MayLoad)) {
    const lindwurm::Value &Result =
        getAArch64Result(const_cast<Operation &>(Op));
    Transfer.Bits = getBits(Result.Type);
    Transfer.Kind = ValueTransfer::SlotLoad;
    Transfer.Moves.push_back({0, Result.Number});
    return true;
  }
  if (const Property *Zero = getProperty(Op, 0)) {
    Transfer.Bits = Bytes == 4 ? 32 : 0;
    Transfer.Kind = ValueTransfer::SlotConstant;
    return Zero->Reg;
  }
  unsigned Index = Op.Name->findMCOperand(0)->Index;
  Transfer.Bits = getBits(Op.Operands[Index]->C);
  Transfer.Kind = ValueTransfer::SlotStore;
  Transfer.Moves.push_back({Index, 0});
  return true;
}

// A constant that takes more than one instruction, and the address of a symbol,
// which takes two or a load.
double AArch64RegAllocTarget::getRecreationCost(const lindwurm::Value &V) {
  const Operation *Def = V.getDefiningOperation();
  if (!Def)
    return 1.0;
  switch (Def->Name->MCOpcode) {
  case AArch64::MOVi32imm:
  case AArch64::MOVi64imm: {
    const Property &P = Def->Props[0];
    if (P.IsAddress)
      return 2.0;
    SmallVector<AArch64_IMM::ImmInsnModel, 4> Instructions;
    AArch64_IMM::expandMOVImm(
        P.Int, Def->Name->MCOpcode == AArch64::MOVi32imm ? 32 : 64,
        Instructions);
    return Instructions.size();
  }
  case AArch64::LOADgot:
  case AArch64::MOVaddr:
  case AArch64::MOVaddrJT:
  case AArch64::MOVaddrCP:
  case AArch64::MOVaddrBA:
  case AArch64::MOVaddrTLS:
  case AArch64::MOVaddrEXT:
    return 2.0;
  default:
    return 1.0;
  }
}

unsigned AArch64RegAllocTarget::getWrittenClass(const lindwurm::Value &V) {
  for (const OperandSpec &Spec : V.getDefiningOperation()->Name->Specs) {
    if (Spec.Kind != OperandSpec::WriteRegister || Spec.Index != int(V.Number))
      continue;
    // A copy names the widest class of its kind.
    if (V.getDefiningOperation()->Name->MCOpcode == TargetOpcode::COPY)
      break;
    unsigned Class = Tgt.getConstraint(unsigned(Spec.RegOrClass))->Class;
    unsigned Bits = Tgt.getVectorBits(V.Type);
    return Bits ? Tgt.getVectorClass(Class, Bits) : Class;
  }
  return getWidestCopyClass(V);
}

bool AArch64RegAllocTarget::getRegisterConstant(const Operation &Op,
                                                uint64_t &Constant) {
  unsigned Opcode = Op.Name->MCOpcode;
  if (Opcode != AArch64::MOVi32imm && Opcode != AArch64::MOVi64imm)
    return false;
  if (Op.Props[0].IsAddress)
    return false;
  Constant = Op.Props[0].Int;
  if (Opcode == AArch64::MOVi32imm)
    Constant = uint32_t(Constant);
  return true;
}

struct AArch64Allocation::Implementation {
  MIFunction &F;
  const AArch64Target &Tgt;
  const RegisterTable &Regs;
  const AArch64Subtarget &STI;
  const CFGInfo &CFG;
  RegUnits Reserved, CalleeSaved;
  // The callee-saved registers that values can be in, each a whole one.
  SmallVector<MCPhysReg, 20> CallerRegisters;
  std::vector<PressureBank> Banks;
  std::unique_ptr<AArch64RegAllocTarget> CheckTarget;
  std::unique_ptr<ValueFlowCheck> Check;

  Implementation(MIFunction &F, const AArch64Target &Tgt,
                 const MachineFunction &MF, const CFGInfo &CFG);
  bool fuses(const Operation &First, const Operation &Second) const;
  std::optional<PairableAccess> getPairableAccess(const Operation &Op) const;
  Operation *recomputeFlags(Operation &Op, Operation &Before) const;
};

AArch64Allocation::Implementation::Implementation(MIFunction &F,
                                                  const AArch64Target &Tgt,
                                                  const MachineFunction &MF,
                                                  const CFGInfo &CFG)
    : F(F), Tgt(Tgt), Regs(Tgt.getRegisters()),
      STI(MF.getSubtarget<AArch64Subtarget>()), CFG(CFG) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  Banks.resize(2);
  Banks[0].Name = "GPR";
  Banks[1].Name = "FPR";
  for (auto [Bank, Class] :
       {std::pair(&Banks[0], AArch64::GPR64commonRegClassID),
        {&Banks[1], AArch64::FPR64RegClassID}})
    for (MCPhysReg Reg : Regs.getMembers(Class)) {
      if (MRI.isReserved(Reg))
        Reserved |= Regs.getUnits(Reg);
      else
        Bank->Registers.push_back(Reg);
    }
  for (const MCPhysReg *Reg = MRI.getCalleeSavedRegs(); *Reg; ++Reg) {
    CalleeSaved |= Regs.getUnits(*Reg);
    std::optional<Constraint> C = Tgt.getConstraint(MCRegister(*Reg));
    if (C && !C->SubReg && !MRI.isReserved(*Reg))
      CallerRegisters.push_back(*Reg);
  }
}

// A load or a store that `ldp` or `stp` can do along with another one.
std::optional<PairableAccess>
AArch64Allocation::Implementation::getPairableAccess(
    const Operation &Op) const {
  unsigned Opcode = Op.Name->MCOpcode;
  switch (Opcode) {
  case AArch64::LDRSWui:
  case AArch64::LDRWui:
  case AArch64::LDRXui:
  case AArch64::LDRSui:
  case AArch64::LDRDui:
  case AArch64::LDRQui:
  case AArch64::STRWui:
  case AArch64::STRXui:
  case AArch64::STRSui:
  case AArch64::STRDui:
  case AArch64::STRQui:
    Opcode = *AArch64InstrInfo::getUnscaledLdSt(Opcode);
    break;
  case AArch64::LDURSWi:
  case AArch64::LDURWi:
  case AArch64::LDURXi:
  case AArch64::LDURSi:
  case AArch64::LDURDi:
  case AArch64::LDURQi:
  case AArch64::STURWi:
  case AArch64::STURXi:
  case AArch64::STURSi:
  case AArch64::STURDi:
  case AArch64::STURQi:
    break;
  default:
    return std::nullopt;
  }
  unsigned Bytes = AArch64InstrInfo::getMemScale(Opcode);
  if (Bytes == 16 && STI.isPaired128Slow())
    return std::nullopt;
  // Of a value and an immediate, not of a symbol or a slot.
  const OperandSpec *Base = Op.Name->findMCOperand(1);
  const Property *Offset = getProperty(Op, 2);
  if (Base->Kind != OperandSpec::ReadRegister || !Offset || Offset->IsAddress)
    return std::nullopt;
  bool IsScaled = Opcode != Op.Name->MCOpcode;
  // `ldp` can extend one of its results in another instruction.
  if (Opcode == AArch64::LDURSWi)
    Opcode = AArch64::LDURWi;
  return PairableAccess{Op.Operands[Base->Index]->get(),
                        IsScaled ? Offset->Int * Bytes : Offset->Int, Bytes,
                        Opcode, Op.hasTrait(Trait::MayStore)};
}

// Whether the processor fuses First with the branch Second that reads its
// result: a comparison or another instruction that sets the flags with a
// conditional branch, or an arithmetic one with a branch on its result. A
// shifted register prevents it.
bool AArch64Allocation::Implementation::fuses(const Operation &First,
                                              const Operation &Second) const {
  if (!Second.hasTrait(Trait::Terminator) || Second.Operands.empty())
    return false;
  const lindwurm::Value *Read = Second.Operands[0]->get();
  if (Read->getDefiningOperation() != &First)
    return false;
  bool OnFlags = Second.Name->MCOpcode == AArch64::Bcc;
  if (!OnFlags && !STI.hasArithmeticCbzFusion())
    return false;
  if (OnFlags && !STI.hasArithmeticBccFusion()) {
    // Comparisons alone, whose other result nothing reads.
    if (!STI.hasCmpBccFusion() ||
        any_of(First.Results, [&](const lindwurm::Value *V) {
          return V != Read && V->hasUses();
        }))
      return false;
  }
  switch (First.Name->MCOpcode) {
#define LINDWURM_PLAIN(Name)                                                   \
  case AArch64::Name##Wrr:                                                     \
  case AArch64::Name##Xrr:
#define LINDWURM_IMMEDIATE(Name)                                               \
  case AArch64::Name##Wri:                                                     \
  case AArch64::Name##Xri:                                                     \
    LINDWURM_PLAIN(Name)
#define LINDWURM_SHIFTED(Name)                                                 \
  case AArch64::Name##Wrs:                                                     \
  case AArch64::Name##Xrs:
    LINDWURM_IMMEDIATE(ADDS)
    LINDWURM_IMMEDIATE(ANDS)
    LINDWURM_IMMEDIATE(SUBS)
    LINDWURM_PLAIN(BICS)
    return OnFlags;
    LINDWURM_SHIFTED(ADDS)
    LINDWURM_SHIFTED(ANDS)
    LINDWURM_SHIFTED(SUBS)
    LINDWURM_SHIFTED(BICS)
    return OnFlags && getProperty(First, 3)->Int == 0;
    LINDWURM_IMMEDIATE(ADD)
    LINDWURM_IMMEDIATE(AND)
    LINDWURM_IMMEDIATE(EOR)
    LINDWURM_IMMEDIATE(ORR)
    LINDWURM_IMMEDIATE(SUB)
    LINDWURM_PLAIN(ORN)
    LINDWURM_PLAIN(BIC)
    return !OnFlags;
    LINDWURM_SHIFTED(ADD)
    LINDWURM_SHIFTED(AND)
    LINDWURM_SHIFTED(EOR)
    LINDWURM_SHIFTED(ORR)
    LINDWURM_SHIFTED(SUB)
    LINDWURM_SHIFTED(ORN)
    LINDWURM_SHIFTED(BIC)
    return !OnFlags && getProperty(First, 3)->Int == 0;
#undef LINDWURM_SHIFTED
#undef LINDWURM_IMMEDIATE
#undef LINDWURM_PLAIN
  default:
    return false;
  }
}

// The instruction again in front of Before, with the flags that it reads, for
// its flags alone: what it writes besides goes to the zero register.
Operation *
AArch64Allocation::Implementation::recomputeFlags(Operation &Op,
                                                  Operation &Before) const {
  if (hasEffect(Op) || !Op.Name->MCOpcode)
    return nullptr;
  const OperandSpec *Def = Op.Name->findMCOperand(0);
  bool DropsResult = Def && Def->Kind == OperandSpec::WriteRegister &&
                     Regs.contains(Def->RegOrClass, AArch64::WZR) !=
                         Regs.contains(Def->RegOrClass, AArch64::XZR);
  const OperationName *Name = Op.Name;
  if (DropsResult) {
    uint32_t Properties = 1;
    for (const OperandSpec &Spec : Op.Name->Specs)
      if (Spec.Kind == OperandSpec::Immediate)
        Properties |= 1u << Spec.MCOperand;
    Name = Tgt.getOperation(Op.Name->MCOpcode, Properties);
  }
  Operation &Clone = F.createOperation(*Name);
  for (const OperandSpec &Spec : Name->Specs)
    if (Spec.Kind == OperandSpec::Immediate) {
      if (DropsResult && Spec.MCOperand == 0)
        Clone.Props[Spec.Field].Reg =
            Regs.contains(Def->RegOrClass, AArch64::WZR) ? AArch64::WZR
                                                         : AArch64::XZR;
      else
        Clone.Props[Spec.Field] = *getProperty(Op, Spec.MCOperand);
    }
  for (Operand *O : Op.Operands) {
    lindwurm::Value *V = O->get();
    if (V->Type.Kind == Constraint::FixedReg && V->Type.Reg == AArch64::NZCV) {
      Operation *Flags =
          V->getDefiningOperation()
              ? recomputeFlags(*V->getDefiningOperation(), Before)
              : nullptr;
      if (!Flags)
        return nullptr;
      V = *find_if(Flags->Results, [](const lindwurm::Value *Result) {
        return Result->Type.Kind == Constraint::FixedReg &&
               Result->Type.Reg == AArch64::NZCV;
      });
    }
    Clone.addOperand(O->C, V);
  }
  for (const lindwurm::Value *Result : Op.Results)
    if (!DropsResult || int(Result->Number) != Def->Index)
      Clone.addResult(Result->Type);
  insertBefore(Before, Clone);
  return &Clone;
}

AArch64Allocation::AArch64Allocation(MIFunction &F, const AArch64Target &Tgt,
                                     const MachineFunction &MF,
                                     const CFGInfo &CFG)
    : Impl(std::make_unique<Implementation>(F, Tgt, MF, CFG)) {}
AArch64Allocation::~AArch64Allocation() = default;

std::string AArch64Allocation::schedule() {
  MIFunction &F = Impl->F;
  const MCPhysReg Flags[] = {AArch64::NZCV};
  auto Recompute = [&](Operation &Op, Operation &Before) {
    return Impl->recomputeFlags(Op, Before);
  };
  auto Fuses = [&](const Operation &First, const Operation &Second) {
    return Impl->fuses(First, Second);
  };
  ScheduleOptions Options;
  Options.Unspillable = Flags;
  Options.Recompute = Recompute;
  Options.CarriedReaderBanks = Impl->Banks;
  if (std::string Problem = scheduleFunction(F, Impl->CFG.Dominators, Options);
      !Problem.empty())
    return Problem;
  Liveness Live(F);
  schedulePressure(F, Live, Impl->Banks, Flags, Fuses, /*Commute=*/nullptr,
                   /*Rebase=*/nullptr);
  hoistCallReaders(F, Live, Impl->Banks);
  pairAccesses(F, Live, Impl->Banks, Flags, [&](const Operation &Op) {
    return Impl->getPairableAccess(Op);
  });
  hoistFlagProducers(F, Flags, Fuses);
  return std::string();
}

void AArch64Allocation::recordValueFlow() {
  Impl->CheckTarget = std::make_unique<AArch64RegAllocTarget>(
      Impl->Tgt, Impl->F, Impl->Reserved, Impl->Banks,
      Impl->STI.isTargetMachO());
  Impl->Check = std::make_unique<ValueFlowCheck>(Impl->F, *Impl->CheckTarget);
}

bool AArch64Allocation::allocate() {
  MIFunction &F = Impl->F;
  AArch64RegAllocTarget Target(Impl->Tgt, F, Impl->Reserved, Impl->Banks,
                               Impl->STI.isTargetMachO());
  constrainOperandClasses(
      F,
      [&](Operation &Before, lindwurm::Value &V, unsigned Class)
          -> lindwurm::Value & { return Target.makeCopy(Before, V, Class); },
      [&](const lindwurm::Value &V) { return Target.getCopyClass(V); },
      Impl->Reserved, 4);
  unsigned NumArguments = F.getEntry().Arguments.size();
  addCallerValues(F, Impl->CallerRegisters);
  allocateRegisters(F, Impl->CFG, Target);
  F.Properties |= FunctionProperty::RegistersAssigned;
  return removeCallerValues(F, NumArguments, Target,
                            [&](Operation &Before, lindwurm::Value &V,
                                unsigned Reg) -> lindwurm::Value & {
                              lindwurm::Value &Copy =
                                  Target.makeCopy(Before, V, NoClass);
                              Copy.Type.Reg = Reg;
                              return Copy;
                            });
}

std::vector<std::string> AArch64Allocation::checkValueFlow() {
  return Impl->Check ? Impl->Check->check() : std::vector<std::string>();
}

void AArch64Allocation::finish() {
  MIFunction &F = Impl->F;
  auto Fuses = [&](const Operation &First, const Operation &Second) {
    return Impl->fuses(First, Second);
  };
  auto IsCopy = [](const Operation &Op) {
    return Op.Name->MCOpcode == TargetOpcode::COPY &&
           Op.Operands[0]->C.SubReg == Op.Results[0]->Type.SubReg &&
           Op.Operands[0]->C.Class == Op.Results[0]->Type.Class;
  };
  AArch64RegAllocTarget Target(Impl->Tgt, F, Impl->Reserved, Impl->Banks,
                               Impl->STI.isTargetMachO());
  auto MakeCopy = [&](Operation &Before, lindwurm::Value &V,
                      unsigned Reg) -> lindwurm::Value & {
    lindwurm::Value &Copy = Target.makeCopy(Before, V, NoClass);
    Copy.Type.Reg = Reg;
    return Copy;
  };
  auto IsReload = [](const Operation &Op) {
    return Op.hasTrait(Trait::MayLoad) && getAArch64SpillSlot(Op) &&
           isFrameReady(Op.Operands[0]->get()) && !Op.Results[0]->hasUses();
  };
  hoistEdgeMoves(F, Impl->CFG, Fuses, Impl->CalleeSaved,
                 {IsCopy, MakeCopy, IsReload});
  shareSpillSlots(F, [](const Operation &Op) {
    return Op.hasTrait(Trait::MayStore) && getAArch64SpillSlot(Op)
               ? getAccessedBytes(Op.Name->MCOpcode).first
               : 0;
  });
}
