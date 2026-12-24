//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The AArch64 opcodes of MIR; see AArch64Target. FPCR and FPSR are no
// registers of MIR: what depends on them is ordered by the state in a function
// where that matters. Nor is the stack pointer, which only a function without
// dynamic allocas has: it does not change between the prologue and the
// epilogue.
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrInfo.h"
#include "AArch64Lindwurm.h"
#include "AArch64RegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
struct OperationBuilder {
  SmallVector<OperandSpec, 8> Specs;
  SmallVector<PropertyField, 4> Fields;
  unsigned NumOperands = 0;
  unsigned NumResults = 0;

  OperandSpec &operand(OperandSpec::KindTy Kind) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = Kind;
    S.Index = NumOperands++;
    return S;
  }
  OperandSpec &result(OperandSpec::KindTy Kind) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = Kind;
    S.Index = NumResults++;
    return S;
  }
  static void setRegister(OperandSpec &S, unsigned RegOrClass,
                          bool IsFixedReg) {
    S.RegOrClass = RegOrClass;
    S.IsFixedReg = IsFixedReg;
  }
  OperandSpec &property(OperandSpec::KindTy Kind, PropertyKind Field) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = Kind;
    S.Field = Fields.size();
    Fields.push_back({Field});
    return S;
  }
};
} // namespace

struct AArch64Target::Implementation {
  const TargetRegisterInfo &TRI;
  const TargetInstrInfo &TII;
  std::unique_ptr<RegisterTable> Regs;
  std::vector<std::optional<Constraint>> Classes;
  DenseMap<uint64_t, const OperationName *> Operations;
  BumpPtrAllocator Alloc;
  const OperationName *Unreachable;
  // The copies between general purpose and between vector registers.
  const OperationName *GeneralCopy, *VectorCopy;
  const OperationName *ReadStackPointer, *WriteStackPointer;

  Implementation(const TargetRegisterInfo &TRI, const TargetInstrInfo &TII);
  std::optional<Constraint> deriveConstraint(const TargetRegisterClass &RC);
  const OperationName *create(StringRef Name, const OperationBuilder &B,
                              unsigned Traits, ControlFlow Shape,
                              unsigned MCOpcode);
  const OperationName *derive(unsigned Opcode, uint32_t Properties,
                              bool IsInvoke, bool OrdersFPEnvironment);
};

// A register of a 64 or 128-bit class with the part of it that Reg is; no
// register for one that holds no values.
static std::pair<MCRegister, unsigned> getWhole(const TargetRegisterInfo &TRI,
                                                MCRegister Reg) {
  if (AArch64::GPR64commonRegClass.contains(Reg) ||
      AArch64::FPR64RegClass.contains(Reg) ||
      AArch64::FPR128RegClass.contains(Reg))
    return {Reg, 0};
  if (AArch64::GPR32commonRegClass.contains(Reg))
    return {TRI.getMatchingSuperReg(Reg, AArch64::sub_32,
                                    &AArch64::GPR64commonRegClass),
            AArch64::sub_32};
  for (auto [RC, SubReg] : {std::pair(&AArch64::FPR32RegClass, AArch64::ssub),
                            {&AArch64::FPR16RegClass, AArch64::hsub},
                            {&AArch64::FPR8RegClass, AArch64::bsub}})
    if (RC->contains(Reg))
      return {TRI.getMatchingSuperReg(Reg, SubReg, &AArch64::FPR64RegClass),
              SubReg};
  return {MCRegister(), 0};
}

// The stack pointer and the zero register, which some classes have besides,
// hold no values. Where no class has exactly the registers, a smaller one
// does.
std::optional<Constraint>
AArch64Target::Implementation::deriveConstraint(const TargetRegisterClass &RC) {
  SmallVector<MCRegister, 32> Registers;
  std::optional<unsigned> SubReg;
  for (MCPhysReg Reg : RC) {
    if (AArch64::GPR32allRegClass.contains(Reg) ||
        AArch64::GPR64allRegClass.contains(Reg))
      if (!AArch64::GPR32commonRegClass.contains(Reg) &&
          !AArch64::GPR64commonRegClass.contains(Reg))
        continue;
    auto [Whole, Part] = getWhole(TRI, Reg);
    if (!Whole || SubReg.value_or(Part) != Part)
      return std::nullopt;
    SubReg = Part;
    Registers.push_back(Whole);
  }
  if (Registers.empty())
    return std::nullopt;
  const TargetRegisterClass *Best = nullptr;
  for (const TargetRegisterClass *Home :
       {&AArch64::GPR64commonRegClass, &AArch64::FPR64RegClass,
        &AArch64::FPR128RegClass}) {
    if (!Home->contains(Registers[0]))
      continue;
    for (const TargetRegisterClass &Class : TRI.regclasses())
      if (Home->hasSubClassEq(&Class) &&
          all_of(Class,
                 [&](MCPhysReg Reg) {
                   return is_contained(Registers, MCRegister(Reg));
                 }) &&
          (!Best || Class.getNumRegs() > Best->getNumRegs()))
        Best = &Class;
  }
  if (!Best || Best->getNumRegs() < 4)
    return std::nullopt;
  return Constraint::regClass(Best->getID(), *SubReg);
}

AArch64Target::Implementation::Implementation(const TargetRegisterInfo &TRI,
                                              const TargetInstrInfo &TII)
    : TRI(TRI), TII(TII) {
  SmallVector<StringRef, 0> SubRegIndexNames;
  for (unsigned I = 1; I != AArch64::NUM_TARGET_SUBREGS; ++I)
    SubRegIndexNames.push_back(TRI.getSubRegIndexName(I));
  // Each part of a register has a name, though some are artificial.
  Regs = std::make_unique<RegisterTable>(
      TRI, [](MCRegister) { return true; }, SubRegIndexNames,
      ArrayRef<MCPhysReg>());
  for (const TargetRegisterClass &RC : TRI.regclasses())
    Classes.push_back(deriveConstraint(RC));

  OperationBuilder B;
  B.operand(OperandSpec::ReadState);
  B.result(OperandSpec::WriteState);
  Unreachable = create("UNREACHABLE", B,
                       Trait::Terminator | Trait::SideEffects | Trait::NoCode,
                       ControlFlow::NoReturn, 0);
  auto MakeCopy = [&](StringRef Name, unsigned Class) {
    OperationBuilder B;
    OperandSpec &Read = B.operand(OperandSpec::ReadRegister);
    B.setRegister(Read, Class, /*IsFixedReg=*/false);
    Read.MCOperand = 1;
    OperandSpec &Write = B.result(OperandSpec::WriteRegister);
    B.setRegister(Write, Class, /*IsFixedReg=*/false);
    Write.MCOperand = 0;
    return create(Name, B, Trait::AsCheapAsMove, ControlFlow::None,
                  TargetOpcode::COPY);
  };
  GeneralCopy = MakeCopy("COPY", AArch64::GPR64commonRegClassID);
  VectorCopy = MakeCopy("COPY_V", AArch64::FPR128RegClassID);

  // Both are an addition of zero.
  auto MakeStackPointerMove = [&](StringRef Name, bool Write) {
    OperationBuilder B;
    B.operand(OperandSpec::ReadState);
    for (int I : {int(!Write), 2, 3})
      B.property(OperandSpec::Immediate, PropertyKind::IntOrConstantAddress)
          .MCOperand = I;
    B.result(Write ? OperandSpec::WriteState
                   : OperandSpec::AntiDependencyState);
    OperandSpec &Register = Write ? B.operand(OperandSpec::ReadRegister)
                                  : B.result(OperandSpec::WriteRegister);
    B.setRegister(Register, AArch64::GPR64commonRegClassID,
                  /*IsFixedReg=*/false);
    Register.MCOperand = Write;
    return create(Name, B, Write ? Trait::SideEffects : Trait::MayLoad,
                  ControlFlow::None, AArch64::ADDXri);
  };
  ReadStackPointer = MakeStackPointerMove("READ_SP", /*Write=*/false);
  WriteStackPointer = MakeStackPointerMove("WRITE_SP", /*Write=*/true);
}

const OperationName *
AArch64Target::Implementation::create(StringRef Name, const OperationBuilder &B,
                                      unsigned Traits, ControlFlow Shape,
                                      unsigned MCOpcode) {
  auto *Op = new (Alloc) OperationName;
  Op->Name = Name;
  Op->Traits = Traits;
  Op->Shape = Shape;
  Op->MCOpcode = MCOpcode;
  Op->Specs = ArrayRef(B.Specs).copy(Alloc);
  Op->Fields = ArrayRef(B.Fields).copy(Alloc);
  return Op;
}

static bool isCallOpcode(unsigned Opcode) {
  return Opcode == AArch64::BL || Opcode == AArch64::BLR ||
         Opcode == AArch64::BLRNoIP;
}

const OperationName *
AArch64Target::Implementation::derive(unsigned Opcode, uint32_t Properties,
                                      bool IsInvoke, bool OrdersFPEnvironment) {
  const MCInstrDesc &Desc = TII.get(Opcode);
  if ((Opcode <= TargetOpcode::GENERIC_OP_END &&
       Opcode != TargetOpcode::LOAD_STACK_GUARD) ||
      Desc.isVariadic())
    return nullptr;
  bool MayLoad = Desc.mayLoad();
  bool MayStore = Desc.mayStore();
  bool SideEffects =
      Desc.hasUnmodeledSideEffects() ||
      (OrdersFPEnvironment && (Desc.mayRaiseFPException() ||
                               Desc.hasImplicitUseOfPhysReg(AArch64::FPCR)));
  bool IsCall = isCallOpcode(Opcode);
  bool IsTailCall = Desc.isCall() && Desc.isReturn();
  if (Desc.isCall() && !IsCall && !IsTailCall)
    return nullptr;
  bool IsTerminator = Desc.isTerminator() || IsInvoke;
  SmallVector<MCPhysReg, 4> Uses, Defs;
  if (IsCall) {
    // What a call reads and defines follows per instance.
    MayLoad = MayStore = true;
  } else if (IsTailCall) {
    SideEffects = true;
  } else if (Desc.isReturn()) {
    MayLoad = MayStore = SideEffects = false;
  } else {
    auto IsUnmodeled = [](MCPhysReg Reg) {
      return Reg == AArch64::SP || Reg == AArch64::FPCR || Reg == AArch64::FPSR;
    };
    copy_if(Desc.implicit_uses(), std::back_inserter(Uses),
            std::not_fn(IsUnmodeled));
    copy_if(Desc.implicit_defs(), std::back_inserter(Defs),
            std::not_fn(IsUnmodeled));
  }
  // An entry of a jump table is in bounds only behind the range check of its
  // index, as other loads may be valid only where they are.
  if (Opcode == AArch64::JumpTableDest32 ||
      Opcode == AArch64::JumpTableDest16 || Opcode == AArch64::JumpTableDest8)
    MayLoad = true;

  OperationBuilder B;
  if (MayLoad || MayStore || SideEffects)
    B.operand(OperandSpec::ReadState);
  for (ArrayRef<MCPhysReg> Implicit : {ArrayRef(Uses), ArrayRef(Defs)})
    for (MCPhysReg Reg : Implicit)
      if (Reg != AArch64::NZCV && !getWhole(TRI, Reg).first)
        return nullptr;
  for (MCPhysReg Reg : Uses)
    B.setRegister(B.operand(OperandSpec::ReadRegister), Reg,
                  /*IsFixedReg=*/true);

  unsigned NumDefs = Desc.getNumDefs(), NumOperands = Desc.getNumOperands();
  SmallVector<int16_t, 8> OperandOfMCOperand(NumOperands, -1);
  auto GetClass = [&](unsigned I) {
    const TargetRegisterClass *RC = TII.getRegClass(Desc, I);
    return RC && Classes[RC->getID()] ? RC->getID() : NoClass;
  };
  bool IsBranch = Desc.isBranch() && !Desc.isIndirectBranch();
  for (unsigned I = 0; I != NumOperands; ++I) {
    if (Properties >> I & 1) {
      B.property(OperandSpec::Immediate, PropertyKind::IntOrConstantAddress)
          .MCOperand = I;
      continue;
    }
    if (I < NumDefs)
      continue;
    // The destination of a branch is its last operand.
    if (IsBranch && I == NumOperands - 1) {
      OperandSpec &S = B.Specs.emplace_back();
      S.Kind = OperandSpec::BranchTarget;
      S.MCOperand = I;
      continue;
    }
    unsigned Class = GetClass(I);
    if (Class == NoClass)
      return nullptr;
    OperandSpec &S = B.operand(OperandSpec::ReadRegister);
    B.setRegister(S, Class, /*IsFixedReg=*/false);
    S.MCOperand = I;
    OperandOfMCOperand[I] = S.Index;
  }

  if (MayStore || SideEffects)
    B.result(OperandSpec::WriteState);
  else if (MayLoad)
    B.result(OperandSpec::AntiDependencyState);
  for (unsigned I = 0; I != NumDefs; ++I) {
    if (Properties >> I & 1)
      continue;
    unsigned Class = GetClass(I);
    if (Class == NoClass)
      return nullptr;
    OperandSpec &S = B.result(OperandSpec::WriteRegister);
    B.setRegister(S, Class, /*IsFixedReg=*/false);
    S.MCOperand = I;
    S.EarlyClobber = Desc.getOperandConstraint(I, MCOI::EARLY_CLOBBER) != -1;
    for (unsigned Use = NumDefs; Use != NumOperands; ++Use)
      if (Desc.getOperandConstraint(Use, MCOI::TIED_TO) == int(I))
        S.TiedTo = OperandOfMCOperand[Use];
  }
  for (MCPhysReg Reg : Defs)
    B.setRegister(B.result(OperandSpec::WriteRegister), Reg,
                  /*IsFixedReg=*/true);
  if (IsCall)
    B.Fields.push_back({PropertyKind::Clobbers});

  ControlFlow Shape = ControlFlow::None;
  if (IsInvoke) {
    Shape = ControlFlow::Invoke;
  } else if (IsTerminator) {
    if (Opcode == AArch64::BR)
      Shape = ControlFlow::Indirect;
    else if (Opcode == AArch64::RET_ReallyLR || IsTailCall)
      Shape = ControlFlow::Exit;
    else if (Desc.isUnconditionalBranch() && IsBranch)
      Shape = ControlFlow::Jump;
    else if (Desc.isConditionalBranch() && IsBranch)
      Shape = ControlFlow::Conditional;
    else
      return nullptr;
  }

  unsigned Traits = 0;
  auto AddTrait = [&](bool Has, unsigned Trait) {
    if (Has)
      Traits |= Trait;
  };
  AddTrait(IsTerminator, Trait::Terminator);
  AddTrait(SideEffects, Trait::SideEffects);
  AddTrait(MayLoad, Trait::MayLoad);
  AddTrait(MayStore, Trait::MayStore);
  AddTrait(IsCall, Trait::Clobbers | Trait::Call);
  AddTrait(Desc.isRematerializable(), Trait::Rematerializable);
  AddTrait(Desc.isAsCheapAsAMove(), Trait::AsCheapAsMove);
  // An `adrp` and a load.
  AddTrait(Opcode == AArch64::LOADgot, Trait::SlowerThanReload);
  AddTrait(Opcode == AArch64::ADJCALLSTACKDOWN ||
               Opcode == AArch64::ADJCALLSTACKUP,
           Trait::NoCode);
  return create(TII.getName(Opcode), B, Traits, Shape, Opcode);
}

AArch64Target::AArch64Target(const TargetRegisterInfo &TRI,
                             const TargetInstrInfo &TII)
    : Impl(std::make_unique<Implementation>(TRI, TII)) {}
AArch64Target::~AArch64Target() = default;

const RegisterTable &AArch64Target::getRegisters() const { return *Impl->Regs; }

const TargetRegisterInfo &AArch64Target::getRegisterInfo() const {
  return Impl->TRI;
}

const MCSubtargetInfo &
AArch64Target::getSubtargetInfo(StringRef CPU, StringRef TuneCPU,
                                StringRef Features) const {
  llvm_unreachable("MIR text is not parsed for AArch64");
}

const OperationName *
AArch64Target::getOperation(unsigned Opcode, uint32_t Properties, bool IsInvoke,
                            bool OrdersFPEnvironment) const {
  uint64_t Key = Opcode | uint64_t(OrdersFPEnvironment) << 30 |
                 uint64_t(IsInvoke) << 31 | uint64_t(Properties) << 32;
  auto [It, New] = Impl->Operations.try_emplace(Key);
  if (New) {
    const OperationName *Name =
        Impl->derive(Opcode, Properties, IsInvoke, OrdersFPEnvironment);
    return Impl->Operations[Key] = Name;
  }
  return It->second;
}

const OperationName &AArch64Target::getUnreachable() const {
  return *Impl->Unreachable;
}

const OperationName &AArch64Target::getStackPointerMove(bool Write) const {
  return Write ? *Impl->WriteStackPointer : *Impl->ReadStackPointer;
}

std::optional<Constraint>
AArch64Target::getConstraint(unsigned RegClass) const {
  return Impl->Classes[RegClass];
}

std::optional<Constraint> AArch64Target::getConstraint(MCRegister Reg) const {
  if (Reg == AArch64::NZCV)
    return Constraint::fixedReg(Reg);
  auto [Whole, SubReg] = getWhole(Impl->TRI, Reg);
  if (!Whole)
    return std::nullopt;
  return Constraint::fixedReg(Whole, SubReg);
}

unsigned AArch64Target::getVectorClass(unsigned Class, unsigned Bits) const {
  static const std::pair<unsigned, unsigned> Pairs[] = {
      {AArch64::FPR64RegClassID, AArch64::FPR128RegClassID},
      {AArch64::FPR64_loRegClassID, AArch64::FPR128_loRegClassID}};
  if (Impl->Regs->getClassSizeInBits(Class) == Bits)
    return Class;
  for (auto [D, Q] : Pairs)
    if (Class == (Bits == 128 ? D : Q))
      return Bits == 128 ? Q : D;
  return NoClass;
}

unsigned AArch64Target::getVectorBits(const Constraint &C) const {
  if (!C.isRegister())
    return 0;
  MCRegister Reg = C.Kind == Constraint::FixedReg
                       ? MCRegister(C.Reg)
                       : MCRegister(Impl->Regs->getMembers(C.Class)[0]);
  if (AArch64::FPR128RegClass.contains(Reg))
    return 128;
  return AArch64::FPR64RegClass.contains(Reg) ? 64 : 0;
}

Operation &AArch64Target::build(MIFunction &F, unsigned Opcode,
                                ArrayRef<AArch64Source> Sources,
                                lindwurm::Value *State) const {
  unsigned NumDefs = Impl->TII.get(Opcode).getNumDefs();
  uint32_t Properties = 0;
  for (unsigned I = 0, E = Sources.size(); I != E; ++I)
    if (!Sources[I].V)
      Properties |= 1u << (NumDefs + I);
  const OperationName &Name = *getOperation(Opcode, Properties);
  Operation &Op = F.createOperation(Name);
  for (const OperandSpec &Spec : Name.Specs) {
    const AArch64Source *Source =
        Spec.MCOperand >= int(NumDefs) &&
                Spec.MCOperand < int(NumDefs + Sources.size())
            ? &Sources[Spec.MCOperand - NumDefs]
            : nullptr;
    switch (Spec.Kind) {
    case OperandSpec::ReadState:
      Op.addOperand(Constraint::state(), State);
      break;
    case OperandSpec::ReadRegister:
      assert(!Spec.IsFixedReg && "an implicit operand is the caller's to add");
      Op.addOperand(*getConstraint(unsigned(Spec.RegOrClass)), Source->V);
      break;
    case OperandSpec::Immediate: {
      Property &P = Op.Props[Spec.Field];
      P.Int = Source->Int;
      P.Reg = Source->Reg.id();
      if (Source->Slot) {
        P.IsAddress = true;
        P.Address.HasAddress = true;
        P.Address.Address.Reloc = Relocation::StackAddress;
        P.Address.Address.SymbolKind = ConstantAddress::Slot;
        P.Address.Address.Object = Source->Slot;
      }
      break;
    }
    case OperandSpec::WriteState:
    case OperandSpec::AntiDependencyState:
      Op.addResult(Constraint::state());
      break;
    case OperandSpec::WriteRegister: {
      Constraint Type = Spec.IsFixedReg
                            ? *getConstraint(MCRegister(Spec.RegOrClass))
                            : *getConstraint(unsigned(Spec.RegOrClass));
      Type.EarlyClobber = Spec.EarlyClobber;
      Type.TiedTo = Spec.TiedTo;
      lindwurm::Value &Result = Op.addResult(Type);
      if (Spec.TiedTo >= 0)
        Op.Operands[Spec.TiedTo]->C.TiedTo = Result.Number;
      break;
    }
    default:
      break;
    }
  }
  return Op;
}

Operation &AArch64Target::buildCopy(MIFunction &F, lindwurm::Value &V,
                                    unsigned Class) const {
  Operation &Op = F.createOperation(getVectorBits(Constraint::regClass(Class))
                                        ? *Impl->VectorCopy
                                        : *Impl->GeneralCopy);
  Constraint C = Constraint::regClass(Class, V.Type.SubReg);
  Op.addOperand(C, &V);
  Op.addResult(C);
  return Op;
}

lindwurm::Value &lindwurm::getAArch64Result(Operation &Op) {
  return *Op.Results[Op.Name->findSpec(OperandSpec::WriteRegister)->Index];
}
