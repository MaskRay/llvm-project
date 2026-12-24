//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The x86 opcodes of MIR. An LLVM instruction becomes an opcode of the same
// name whose operands are, in this order: a state if it reads or writes memory
// or has other effects, the registers it uses implicitly, its explicit
// register operands, and the base and index of its addresses. Its results are
// a state, its explicit definitions and the registers it defines implicitly.
// Immediates, condition codes, addresses and call targets are properties.
//
// The floating-point environment is not modeled: no opcode reads or writes
// MXCSR, and the instructions that load and store control words are ordered by
// state.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;
using namespace llvm::lindwurm;

static const StringRef SubRegIndexNames[] = {
    "sub_8bit",     "sub_8bit_hi", "sub_8bit_hi_phony", "sub_16bit",
    "sub_16bit_hi", "sub_32bit",   "sub_mask_0",        "sub_mask_1",
    "sub_xmm",      "sub_ymm",
};
static_assert(X86::sub_8bit == 1 && X86::sub_8bit_hi == 2 &&
                  X86::sub_8bit_hi_phony == 3 && X86::sub_16bit == 4 &&
                  X86::sub_16bit_hi == 5 && X86::sub_32bit == 6 &&
                  X86::sub_mask_0 == 7 && X86::sub_mask_1 == 8 &&
                  X86::sub_xmm == 9 && X86::sub_ymm == 10 &&
                  X86::NUM_TARGET_SUBREGS == 11,
              "SubRegIndexNames is out of date");

// The condition an instruction encodes is the low four bits. The Float bit
// marks one on the flags of a floating-point comparison, and with FloatParity
// it also tests the parity flag, which takes a second instruction.
static const std::pair<unsigned, StringLiteral> ConditionCodeNames[] = {
    {0x0, "overflow"},
    {0x1, "not_overflow"},
    {0x2, "below"},
    {0x3, "above_equal"},
    {0x4, "equal"},
    {0x5, "not_equal"},
    {0x6, "below_equal"},
    {0x7, "above"},
    {0x8, "sign"},
    {0x9, "not_sign"},
    {0xA, "parity"},
    {0xB, "not_parity"},
    {0xC, "less"},
    {0xD, "greater_equal"},
    {0xE, "less_equal"},
    {0xF, "greater"},
    {0x12, "float_unordered_below"},
    {0x13, "float_above_equal"},
    {0x14, "float_unordered_equal"},
    {0x15, "float_ordered_not_equal"},
    {0x16, "float_unordered_below_equal"},
    {0x17, "float_above"},
    {0x1A, "float_unordered"},
    {0x1B, "float_ordered"},
    {0x32, "float_below"},
    {0x33, "float_unordered_above_equal"},
    {0x34, "float_equal"},
    {0x35, "float_not_equal"},
    {0x36, "float_below_equal"},
    {0x37, "float_unordered_above"},
    // Another spelling; the first of a value is the one written.
    {0x2, "carry"},
};

namespace {
// What an opcode is made from: an LLVM instruction as it is, as the terminator
// an invoke is, or VZEROUPPER as the program's own, which clobbers what it
// zeroes per instance.
enum class Variant { Plain, Invoke, VZeroUpperIntrinsic };

struct OperationBuilder {
  SmallVector<OperandSpec, 8> Specs;
  SmallVector<PropertyField, 4> Fields;
  unsigned NumOperands = 0;
  unsigned NumResults = 0;

  void readState() {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = OperandSpec::ReadState;
    S.Index = NumOperands++;
  }
  OperandSpec &readRegister(unsigned RegOrClass, bool IsFixedReg) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = OperandSpec::ReadRegister;
    S.IsFixedReg = IsFixedReg;
    S.RegOrClass = RegOrClass;
    S.Index = NumOperands++;
    return S;
  }
  OperandSpec &property(OperandSpec::KindTy Kind, PropertyKind Field) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = Kind;
    S.Field = Fields.size();
    Fields.push_back({Field});
    return S;
  }
  void writeState(bool AntiDependency = false) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = AntiDependency ? OperandSpec::AntiDependencyState
                            : OperandSpec::WriteState;
    S.Index = NumResults++;
  }
  OperandSpec &writeRegister(unsigned RegOrClass, bool IsFixedReg) {
    OperandSpec &S = Specs.emplace_back();
    S.Kind = OperandSpec::WriteRegister;
    S.IsFixedReg = IsFixedReg;
    S.RegOrClass = RegOrClass;
    S.Index = NumResults++;
    return S;
  }
};
} // namespace

struct X86Target::Implementation {
  std::unique_ptr<MCRegisterInfo> MRI;
  std::unique_ptr<MCInstrInfo> MII;
  std::unique_ptr<MCSubtargetInfo> STI;
  const llvm::Target *LLVMTarget = nullptr;
  Triple TT;
  std::unique_ptr<RegisterTable> Regs;
  StringMap<unsigned> OpcodesByName;
  // Opcodes that LLVM does not have, and variants of those it has.
  mutable StringMap<const OperationName *> OtherOperations;
  mutable StringMap<std::unique_ptr<MCSubtargetInfo>> Subtargets;
  mutable BumpPtrAllocator Alloc;
  mutable std::vector<const OperationName *> Operations;
  mutable std::vector<bool> Derived;

  const OperationName *create(StringRef Name, const OperationBuilder &B,
                              unsigned Traits, ControlFlow Shape,
                              unsigned MCOpcode = 0) const {
    auto *Op = new (Alloc) OperationName;
    Op->Name = Name;
    Op->Namespace = OperationName::X86;
    Op->Traits = Traits;
    Op->Shape = Shape;
    Op->MCOpcode = MCOpcode;
    OperandSpec *Specs = Alloc.Allocate<OperandSpec>(B.Specs.size());
    std::uninitialized_copy(B.Specs.begin(), B.Specs.end(), Specs);
    Op->Specs = ArrayRef(Specs, B.Specs.size());
    PropertyField *Fields = Alloc.Allocate<PropertyField>(B.Fields.size());
    std::uninitialized_copy(B.Fields.begin(), B.Fields.end(), Fields);
    Op->Fields = ArrayRef(Fields, B.Fields.size());
    return Op;
  }
  const OperationName *derive(unsigned Opcode, Variant V) const;
  const OperationName *getOperation(unsigned Opcode) const {
    if (!Derived[Opcode]) {
      Derived[Opcode] = true;
      Operations[Opcode] = derive(Opcode, Variant::Plain);
    }
    return Operations[Opcode];
  }
  void addOtherOperations();
};

static bool isOneOf(StringRef Name, std::initializer_list<StringRef> Names) {
  return is_contained(Names, Name);
}

// The conversions to an integer that round as the environment says.
static bool isRoundingConversion(StringRef Name) {
  Name.consume_front("V");
  if (!Name.consume_front("CVTSS2SI") && !Name.consume_front("CVTSD2SI"))
    return false;
  Name.consume_front("64");
  return Name == "rr" || Name == "Zrr";
}

const OperationName *X86Target::Implementation::derive(unsigned Opcode,
                                                       Variant V) const {
  if (Opcode <= TargetOpcode::GENERIC_OP_END)
    return nullptr;
  const MCInstrDesc &Desc = MII->get(Opcode);
  StringRef Name = MII->getName(Opcode);
  unsigned HwMode = STI->getHwMode(MCSubtargetInfo::HwMode_RegInfo);

  bool MayLoad = Desc.mayLoad();
  bool MayStore = Desc.mayStore();
  bool SideEffects = Desc.hasUnmodeledSideEffects();
  bool IsTerminator = Desc.isTerminator();
  bool IsCall = false;
  bool HasClobbers = false;
  SmallVector<MCPhysReg, 4> Uses(Desc.implicit_uses());
  SmallVector<MCPhysReg, 4> Defs(Desc.implicit_defs());
  erase(Uses, X86::MXCSR);
  erase(Defs, X86::MXCSR);

  // Returns end the function, and the branches on RCX and into a transaction
  // are ordered by the control flow. The high half of MULX is arithmetic, and
  // VZEROUPPER goes in after allocation, where nothing moves any more.
  if (isOneOf(Name, {"RET16", "RET32", "RET64", "LOOP", "LOOPE", "LOOPNE",
                     "XBEGIN_2", "XBEGIN_4", "MULX64Hrr"}) ||
      (Name == "VZEROUPPER" && V == Variant::Plain)) {
    MayLoad = MayStore = SideEffects = false;
  } else if (Name == "MULX64Hrm") {
    MayStore = SideEffects = false;
  }
  if (isOneOf(Name, {"CALL64pcrel32", "CALL64r", "CALL64m"})) {
    MayLoad = MayStore = HasClobbers = IsCall = true;
    Uses.clear();
  }
  // The calls of thread-local access take their clobbers per instance like
  // calls, and read no memory the program can write.
  if (isOneOf(Name,
              {"TLS_addr64", "TLS_base_addr64", "TLSCall_64", "TLS_desc64"})) {
    HasClobbers = IsCall = true;
    Uses.clear();
    Defs.assign({X86::RAX});
  }
  // Tail calls are jumps that leave the function, with the state they need.
  if (isOneOf(Name, {"TAILJMPd64", "TAILJMPm64", "TAILJMPr64"})) {
    Uses.clear();
    SideEffects = true;
    MayLoad |= Name == "TAILJMPm64";
  }
  // The control and status words of x87 and SSE order by state, like stores.
  if (isOneOf(Name, {"FNSTCW16m", "FLDCW16m", "STMXCSR", "LDMXCSR", "VSTMXCSR",
                     "VLDMXCSR"})) {
    Uses.clear();
    Defs.clear();
    MayStore = true;
  }
  // So do the x87 words that FXSAVE and FXRSTOR save and restore, the shadow
  // stack pointer, and the direction flag and stack pointer of PUSHF and POPF,
  // which end where they began.
  if (isOneOf(Name, {"FXSAVE", "FXSAVE64", "FXRSTOR", "FXRSTOR64", "INCSSPD",
                     "INCSSPQ", "RDSSPD", "RDSSPQ", "SAVEPREVSSP", "RSTORSSP",
                     "SETSSBSY", "CLRSSBSY", "RDFLAGS64", "WRFLAGS64"})) {
    auto Unmodeled = [](MCPhysReg Reg) {
      return is_contained(
          {X86::FPSW, X86::FPCW, X86::SSP, X86::DF, X86::ESP, X86::RSP}, Reg);
    };
    erase_if(Uses, Unmodeled);
    erase_if(Defs, Unmodeled);
  }
  if (isRoundingConversion(Name))
    SideEffects = true;
  // LLVM leaves `ud2` an ordinary instruction; here it ends its block.
  if (Name == "TRAP")
    IsTerminator = true;
  // Both results of a byte division are in AX, which a spill keeps whole.
  if ((Name.starts_with("DIV8") || Name.starts_with("IDIV8")) &&
      is_contained(Defs, X86::AL) && is_contained(Defs, X86::AH)) {
    erase(Defs, X86::AH);
    *find(Defs, X86::AL) = X86::AX;
  }
  // The low byte of a byte product is part of the product in AX.
  if (is_contained(Defs, X86::AL) && is_contained(Defs, X86::AX))
    erase(Defs, X86::AL);
  if (V == Variant::Invoke) {
    IsTerminator = true;
  } else if (V == Variant::VZeroUpperIntrinsic) {
    SideEffects = HasClobbers = true;
    Defs.clear();
  }

  OperationBuilder B;
  if (MayLoad || MayStore || SideEffects)
    B.readState();
  for (MCPhysReg Reg : Uses)
    B.readRegister(Reg, /*IsFixedReg=*/true);

  ArrayRef<MCOperandInfo> Operands = Desc.operands();
  unsigned NumDefs = Desc.getNumDefs();
  // The addresses follow the other operands.
  SmallVector<OperandSpec, 2> Addresses;
  SmallVector<int16_t, 8> OperandOfMCOperand(Operands.size(), -1);
  unsigned NumBranchTargets = 0;
  // The address of LEA is no memory operand to LLVM.
  int MemoryOperand = X86II::getMemoryOperandNo(Desc.TSFlags);
  if (MemoryOperand >= 0)
    MemoryOperand += X86II::getOperandBias(Desc);
  for (unsigned I = NumDefs, E = Operands.size(); I != E; ++I) {
    const MCOperandInfo &Info = Operands[I];
    unsigned Type = Info.OperandType;
    if (int(I) == MemoryOperand)
      Type = MCOI::OPERAND_MEMORY;
    switch (Type) {
    case MCOI::OPERAND_REGISTER: {
      OperandSpec &S = B.readRegister(MII->getOpRegClassID(Info, HwMode),
                                      /*IsFixedReg=*/false);
      S.MCOperand = I;
      OperandOfMCOperand[I] = S.Index;
      break;
    }
    case MCOI::OPERAND_MEMORY: {
      // Base, scale, index, displacement and segment.
      if (I + X86::AddrNumOperands > E)
        return nullptr;
      if (int(I) != MemoryOperand)
        for (unsigned J = 1; J != X86::AddrNumOperands; ++J)
          if (Operands[I + J].OperandType != MCOI::OPERAND_MEMORY)
            return nullptr;
      unsigned BaseClass =
          MII->getOpRegClassID(Operands[I + X86::AddrBaseReg], HwMode);
      unsigned IndexClass =
          MII->getOpRegClassID(Operands[I + X86::AddrIndexReg], HwMode);
      PropertyField Field{PropertyKind::Address, X86::GR64RegClassID,
                          X86::GR64RegClassID};
      // No register of the address of an instruction with a high-byte
      // operand may need a REX prefix.
      if (BaseClass == X86::GR64_NOREXRegClassID)
        Field.BaseClass = Field.IndexClass = X86::GR64_NOREXRegClassID;
      // Nor may the address of a tail call be in a register that the epilogue
      // in front of it restores.
      if (BaseClass == X86::GR64_TCRegClassID)
        Field.BaseClass = Field.IndexClass = X86::GR64_TCRegClassID;
      // A vector of indices.
      if (!MRI->getRegClass(X86::GR64RegClassID)
               .contains(*MRI->getRegClass(IndexClass).begin()))
        Field.IndexClass = IndexClass;
      OperandSpec &S = B.property(OperandSpec::Address, PropertyKind::Address);
      B.Fields.back() = Field;
      S.MCOperand = I;
      Addresses.push_back(S);
      B.Specs.pop_back();
      I += X86::AddrNumOperands - 1;
      break;
    }
    case MCOI::OPERAND_IMMEDIATE:
    case X86::OPERAND_ROUNDING_CONTROL: {
      // Those for which instruction selection folds the address of a symbol.
      bool Symbolic =
          isOneOf(Name, {"MOV32ri", "MOV64ri", "MOV64ri32", "MOV32mi",
                         "MOV64mi32", "ADD64ri32", "ADD64mi32", "SUB64ri32",
                         "SUB64mi32", "AND64ri32", "OR64ri32", "XOR64ri32",
                         "CMP64ri32", "CMP64mi32", "TEST64ri32"});
      B.property(OperandSpec::Immediate,
                 Symbolic ? PropertyKind::IntOrConstantAddress
                          : PropertyKind::Int)
          .MCOperand = I;
      break;
    }
    case X86::OPERAND_COND_CODE:
      B.property(OperandSpec::ConditionCode, PropertyKind::ConditionCode)
          .MCOperand = I;
      break;
    case MCOI::OPERAND_PCREL:
      if (Desc.isCall() || Desc.isReturn()) {
        B.property(OperandSpec::CallTarget, PropertyKind::ConstantAddress)
            .MCOperand = I;
      } else {
        OperandSpec &S = B.Specs.emplace_back();
        S.Kind = OperandSpec::BranchTarget;
        S.MCOperand = I;
        ++NumBranchTargets;
      }
      break;
    default:
      return nullptr;
    }
  }
  append_range(B.Specs, Addresses);

  if (MayStore || SideEffects)
    B.writeState();
  else if (MayLoad)
    B.writeState(/*AntiDependency=*/true);
  for (unsigned I = 0; I != NumDefs; ++I) {
    const MCOperandInfo &Info = Operands[I];
    if (Info.OperandType != MCOI::OPERAND_REGISTER)
      return nullptr;
    OperandSpec &S = B.writeRegister(MII->getOpRegClassID(Info, HwMode),
                                     /*IsFixedReg=*/false);
    S.MCOperand = I;
    S.EarlyClobber = Desc.getOperandConstraint(I, MCOI::EARLY_CLOBBER) != -1;
    for (unsigned Use = NumDefs, E = Operands.size(); Use != E; ++Use)
      if (Desc.getOperandConstraint(Use, MCOI::TIED_TO) == int(I))
        S.TiedTo = OperandOfMCOperand[Use];
  }
  for (MCPhysReg Reg : Defs) {
    OperandSpec &S = B.writeRegister(Reg, /*IsFixedReg=*/true);
    // Inserted where no upper half is live, so clearing them changes nothing
    // that MIR describes.
    S.Omissible = Name == "VZEROUPPER" && V == Variant::Plain;
  }
  if (HasClobbers)
    B.Fields.push_back({PropertyKind::Clobbers});
  if (isOneOf(Name, {"CMOV16rr", "CMOV32rr", "CMOV64rr"}))
    B.Fields.push_back({PropertyKind::SelectHints});

  ControlFlow Shape = ControlFlow::None;
  if (V == Variant::Invoke) {
    Shape = ControlFlow::Invoke;
  } else if (IsTerminator) {
    if (Name == "JMP64r" || Name == "JMP64m")
      Shape = ControlFlow::Indirect;
    else if (Name == "TRAP")
      Shape = ControlFlow::NoReturn;
    else if (Desc.isReturn() && Desc.isBarrier())
      Shape = ControlFlow::Exit;
    else if (Desc.isBranch() && !Desc.isIndirectBranch() &&
             NumBranchTargets == 1)
      Shape = Desc.isBarrier()           ? ControlFlow::Jump
              : Name.starts_with("JCC_") ? ControlFlow::Conditional
                                         : ControlFlow::ConditionalFixed;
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
  AddTrait(HasClobbers, Trait::Clobbers);
  AddTrait(IsCall, Trait::Call);
  AddTrait(Desc.isRematerializable(), Trait::Rematerializable);
  AddTrait(Desc.isAsCheapAsAMove(), Trait::AsCheapAsMove);
  AddTrait(Desc.TSFlags & X86II::LOCK, Trait::LockPrefix);

  if (V == Variant::Invoke)
    return create(StringSaver(Alloc).save(Name + "_INVOKE"), B, Traits, Shape);
  if (V == Variant::VZeroUpperIntrinsic)
    return create("VZEROUPPER_INTRINSIC", B, Traits, Shape);
  return create(Name, B, Traits, Shape, Opcode);
}

void X86Target::Implementation::addOtherOperations() {
  auto Add = [&](const OperationName *Op) { OtherOperations[Op->Name] = Op; };
  for (unsigned Call : {X86::CALL64pcrel32, X86::CALL64m, X86::CALL64r})
    Add(derive(Call, Variant::Invoke));
  Add(derive(X86::VZEROUPPER, Variant::VZeroUpperIntrinsic));

  // The zeros of a YMM and a ZMM register, which LLVM had as opcodes until 24.
  for (auto [Name, Class] :
       {std::pair<StringRef, unsigned>("AVX_SET0", X86::VR256RegClassID),
        {"AVX512_256_SET0", X86::VR256XRegClassID},
        {"AVX512_512_SET0", X86::VR512RegClassID}}) {
    OperationBuilder B;
    B.writeRegister(Class, false);
    Add(create(Name, B, Trait::Rematerializable | Trait::AsCheapAsMove,
               ControlFlow::None));
  }

  // A 64-bit division that takes the 32-bit one where its operands fit. The
  // width test writes RDX before the divisor is read, except where the
  // dividend is known to be short and RDX comes in as zero.
  for (StringRef Name : {"DIV64r_FAST32", "DIV64r_GUARDED",
                         "DIV64r_SHORT_DIVIDEND", "IDIV64r_GUARDED"}) {
    bool ReadsHigh = Name == "DIV64r_SHORT_DIVIDEND";
    OperationBuilder B;
    B.readState();
    B.readRegister(X86::RAX, true);
    if (ReadsHigh)
      B.readRegister(X86::RDX, true);
    B.readRegister(X86::GR64RegClassID, false);
    B.writeState();
    B.writeRegister(X86::RAX, true);
    B.writeRegister(X86::RDX, true).EarlyClobber = !ReadsHigh;
    B.writeRegister(X86::EFLAGS, true);
    Add(create(Name, B, 0, ControlFlow::None));
  }

  // The byte of a condition in a register whose other bits are zero: the
  // result is tied to a zeroed input.
  {
    OperationBuilder B;
    B.readRegister(X86::GR32RegClassID, false);
    B.readRegister(X86::EFLAGS, true);
    B.property(OperandSpec::ConditionCode, PropertyKind::ConditionCode);
    B.writeRegister(X86::GR32RegClassID, false).TiedTo = 0;
    Add(create("SETCC32r", B, 0, ControlFlow::None));
  }

  // Traps and ends of blocks that control never leaves. The keeping ones read
  // the caller's values of the callee-saved registers, in the order the
  // prologue pushes them, so that an unwinder can recover them.
  unsigned TrapTraits = getOperation(X86::TRAP)->Traits;
  for (StringRef Name : {"TRAP_KEEP", "UNREACHABLE_KEEP", "UNREACHABLE"}) {
    OperationBuilder B;
    B.readState();
    if (Name != "UNREACHABLE") {
      for (unsigned I = 0; I != 6; ++I)
        B.readRegister(X86::GR64RegClassID, false);
      B.Fields.push_back({PropertyKind::KeptSlots});
    }
    B.writeState();
    Add(create(Name, B, TrapTraits | (Name == "TRAP_KEEP" ? 0 : Trait::NoCode),
               ControlFlow::NoReturn));
  }

  // Probes of the pages of a frame, step by step. The properties are the step
  // and the size, which is 0 where a register holds it.
  for (bool Dynamic : {false, true}) {
    OperationBuilder B;
    B.readRegister(X86::RSP, true);
    if (Dynamic)
      B.readRegister(X86::GR64_NOSPRegClassID, false);
    B.readState();
    B.property(OperandSpec::Immediate, PropertyKind::Int);
    B.property(OperandSpec::Immediate, PropertyKind::Int);
    B.writeRegister(X86::RSP, true);
    if (Dynamic)
      B.writeRegister(X86::GR64_NOSPRegClassID, false).EarlyClobber = true;
    else
      B.writeRegister(X86::R11, true);
    B.writeRegister(X86::EFLAGS, true);
    B.writeState();
    Add(create(Dynamic ? "STACK_PROBE_DYNAMIC" : "STACK_PROBE_FIXED", B,
               Trait::MayStore | (Dynamic ? Trait::MayLoad : 0),
               ControlFlow::None));
  }

  // Inline assembly, whose text goes into the output with its operands filled
  // in; as a terminator it may jump to the edges behind the first. Operands
  // and results are the registers of the assembly's operands. The properties
  // are the template, what each `$N` of it stands for, its dialect and the
  // registers it clobbers.
  for (bool Branches : {false, true}) {
    OperationBuilder B;
    B.readState();
    B.Specs.emplace_back().Kind = OperandSpec::AsmOperands;
    B.writeState();
    for (PropertyKind Kind :
         {PropertyKind::String, PropertyKind::AsmOperands,
          PropertyKind::IntelDialect, PropertyKind::Clobbers})
      B.Fields.push_back({Kind});
    Add(create(Branches ? "INLINEASM_BR" : "INLINEASM", B,
               Trait::Clobbers | (Branches ? Trait::Terminator : 0),
               Branches ? ControlFlow::AsmGoto : ControlFlow::None));
  }

  // Where the lifetime of a frame slot starts and ends, and a value that
  // stands for its contents in between.
  for (StringRef Name : {"LIFETIME_START", "LIFETIME_END"}) {
    OperationBuilder B;
    B.readState();
    B.property(OperandSpec::Address, PropertyKind::Address);
    B.Fields.back().BaseClass = B.Fields.back().IndexClass =
        X86::GR64RegClassID;
    B.writeState();
    Add(create(Name, B, Trait::NoCode, ControlFlow::None));
  }
  Add(create("LIFETIME_CONTENTS", OperationBuilder(), Trait::NoCode,
             ControlFlow::None));
}

// A fixed register as the register model has it: the low 8, 16 and 32 bits of
// a general-purpose register are parts of the 64-bit one.
static Constraint makeFixedConstraint(MCRegister Reg) {
  if (MCRegister Reg64 = getX86SubSuperRegister(Reg, 64))
    for (auto [Bits, SubReg] :
         {std::pair<unsigned, unsigned>(32, X86::sub_32bit),
          {16, X86::sub_16bit},
          {8, X86::sub_8bit}})
      if (getX86SubSuperRegister(Reg64, Bits) == Reg)
        return Constraint::fixedReg(Reg64, SubReg);
  return Constraint::fixedReg(Reg);
}

Constraint lindwurm::makeX86ResultConstraint(const OperandSpec &Spec) {
  assert(Spec.Kind == OperandSpec::WriteRegister);
  Constraint C;
  if (Spec.IsFixedReg) {
    C = makeFixedConstraint(Spec.RegOrClass);
  } else {
    switch (Spec.RegOrClass) {
    case X86::FR32RegClassID:
    case X86::FR64RegClassID:
      C = Constraint::regClass(X86::VR128RegClassID);
      break;
    case X86::FR32XRegClassID:
    case X86::FR64XRegClassID:
      C = Constraint::regClass(X86::VR128XRegClassID);
      break;
    case X86::GR8RegClassID:
      C = Constraint::regClass(X86::GR64RegClassID, X86::sub_8bit);
      break;
    case X86::GR16RegClassID:
      C = Constraint::regClass(X86::GR64RegClassID, X86::sub_16bit);
      break;
    case X86::GR32RegClassID:
      C = Constraint::regClass(X86::GR64RegClassID, X86::sub_32bit);
      break;
    case X86::GR8_NOREXRegClassID:
      C = Constraint::regClass(X86::GR64_NOREXRegClassID, X86::sub_8bit);
      break;
    case X86::GR32_NOREXRegClassID:
      C = Constraint::regClass(X86::GR64_NOREXRegClassID, X86::sub_32bit);
      break;
    default:
      C = Constraint::regClass(Spec.RegOrClass);
    }
  }
  C.EarlyClobber = Spec.EarlyClobber;
  return C;
}

Constraint lindwurm::makeX86OperandConstraint(const OperandSpec &Spec) {
  assert(Spec.Kind == OperandSpec::ReadRegister);
  if (Spec.IsFixedReg)
    return makeFixedConstraint(Spec.RegOrClass);
  switch (Spec.RegOrClass) {
  case X86::FR32RegClassID:
  case X86::FR64RegClassID:
    return Constraint::regClass(X86::VR128RegClassID);
  case X86::FR32XRegClassID:
  case X86::FR64XRegClassID:
    return Constraint::regClass(X86::VR128XRegClassID);
  case X86::GR8RegClassID:
    return Constraint::regClass(X86::GR64RegClassID, X86::sub_8bit);
  case X86::GR16RegClassID:
    return Constraint::regClass(X86::GR64RegClassID, X86::sub_16bit);
  case X86::GR32RegClassID:
    return Constraint::regClass(X86::GR64RegClassID, X86::sub_32bit);
  case X86::GR8_NOREXRegClassID:
    return Constraint::regClass(X86::GR64_NOREXRegClassID, X86::sub_8bit);
  default:
    return Constraint::regClass(Spec.RegOrClass);
  }
}

unsigned *lindwurm::getTestedCondition(Operation &Op) {
  const OperandSpec *Spec = Op.Name->findSpec(OperandSpec::ConditionCode);
  return Spec ? &Op.Props[Spec->Field].ConditionCode : nullptr;
}

Operation &lindwurm::buildX86Operation(const X86Target &Tgt, MIFunction &F,
                                       unsigned Opcode,
                                       ArrayRef<Value *> Sources, Value *State,
                                       const AddressMode *Mode, Value *Base,
                                       Value *Index) {
  const OperationName &Name = *Tgt.getOperation(Opcode);
  Operation &Op = F.createOperation(Name);
  auto ByIndex = [&](bool Results) {
    SmallVector<const OperandSpec *, 8> Specs;
    for (const OperandSpec &Spec : Name.Specs) {
      bool IsResult = Spec.Kind == OperandSpec::WriteState ||
                      Spec.Kind == OperandSpec::AntiDependencyState ||
                      Spec.Kind == OperandSpec::WriteRegister;
      bool IsOperand = Spec.Kind == OperandSpec::ReadState ||
                       Spec.Kind == OperandSpec::ReadRegister;
      if (Spec.Index >= 0 && (Results ? IsResult : IsOperand))
        Specs.push_back(&Spec);
    }
    sort(Specs, [](const OperandSpec *A, const OperandSpec *B) {
      return A->Index < B->Index;
    });
    return Specs;
  };
  for (const OperandSpec *Spec : ByIndex(false)) {
    if (Spec->Kind == OperandSpec::ReadState) {
      Op.addOperand(Constraint::state(), State);
    } else {
      Op.addOperand(makeX86OperandConstraint(*Spec), Sources.front());
      Sources = Sources.drop_front();
    }
  }
  assert(Sources.empty() && "more sources than the opcode reads");
  if (Mode) {
    const OperandSpec *Spec = Name.findSpec(OperandSpec::Address);
    const PropertyField &Field = Name.Fields[Spec->Field];
    AddressMode &New = Op.Props[Spec->Field].Address;
    New = *Mode;
    New.Base = New.Index = -1;
    if (Base) {
      New.Base = Op.Operands.size();
      Op.addOperand(Constraint::regClass(Field.BaseClass), Base);
    }
    if (Index) {
      New.Index = Op.Operands.size();
      Op.addOperand(Constraint::regClass(Field.IndexClass), Index);
    }
  }
  for (const OperandSpec *Spec : ByIndex(true)) {
    if (Spec->Kind != OperandSpec::WriteRegister) {
      Op.addResult(Constraint::state());
      continue;
    }
    Value &Result = Op.addResult(makeX86ResultConstraint(*Spec));
    if (Spec->TiedTo >= 0) {
      Result.Type.TiedTo = Spec->TiedTo;
      Op.Operands[Spec->TiedTo]->C.TiedTo = Result.Number;
    }
  }
  return Op;
}

X86Target::X86Target(std::unique_ptr<Implementation> Impl)
    : Impl(std::move(Impl)) {}
X86Target::~X86Target() = default;

Expected<std::unique_ptr<X86Target>> X86Target::create() {
  auto Impl = std::make_unique<Implementation>();
  Impl->TT = Triple("x86_64-unknown-linux-gnu");
  std::string Error;
  Impl->LLVMTarget = TargetRegistry::lookupTarget(Impl->TT, Error);
  if (!Impl->LLVMTarget)
    return createStringError(inconvertibleErrorCode(), Error);
  Impl->MRI.reset(Impl->LLVMTarget->createMCRegInfo(Impl->TT));
  Impl->MII.reset(Impl->LLVMTarget->createMCInstrInfo());
  Impl->STI.reset(Impl->LLVMTarget->createMCSubtargetInfo(Impl->TT, "", ""));
  if (!Impl->MRI || !Impl->MII || !Impl->STI)
    return createStringError(inconvertibleErrorCode(),
                             "the X86 target has no MC layer");
  // The 64-bit registers and the wider vector registers have bits that no
  // subregister has.
  const MCRegisterInfo &MRI = *Impl->MRI;
  auto CoveredBySubRegs = [&](MCRegister Reg) {
    return !MRI.getRegClass(X86::GR64RegClassID).contains(Reg) &&
           !MRI.getRegClass(X86::VR256XRegClassID).contains(Reg) &&
           !MRI.getRegClass(X86::VR512RegClassID).contains(Reg);
  };
  // LLVM 24 added the block scale register of ACE.
  static const MCPhysReg AddedRegisters[] = {X86::BSR0};
  Impl->Regs = std::make_unique<RegisterTable>(
      MRI, CoveredBySubRegs, SubRegIndexNames, AddedRegisters);
  unsigned NumOpcodes = Impl->MII->getNumOpcodes();
  Impl->Operations.resize(NumOpcodes);
  Impl->Derived.resize(NumOpcodes);
  for (unsigned Opcode = TargetOpcode::GENERIC_OP_END + 1; Opcode != NumOpcodes;
       ++Opcode)
    Impl->OpcodesByName[Impl->MII->getName(Opcode)] = Opcode;
  Impl->addOtherOperations();
  return std::unique_ptr<X86Target>(new X86Target(std::move(Impl)));
}

const RegisterTable &X86Target::getRegisters() const { return *Impl->Regs; }

const MCInstrInfo &X86Target::getMCInstrInfo() const { return *Impl->MII; }

const OperationName *X86Target::getOperation(unsigned MCOpcode) const {
  return Impl->getOperation(MCOpcode);
}

const OperationName *X86Target::lookupOperation(StringRef Name) const {
  if (const OperationName *Op = Impl->OtherOperations.lookup(Name))
    return Op;
  auto It = Impl->OpcodesByName.find(Name);
  return It == Impl->OpcodesByName.end() ? nullptr
                                         : Impl->getOperation(It->second);
}

// Tie what the properties of inline assembly tie. An entry of a register
// operand or result may name a narrower part of it, as `r1:32`; drop the part
// where the register's constraint says the same.
std::string X86Target::finishOperation(Operation &Op) const {
  StringRef Name = Op.Name->Name;
  if (Op.Name->Namespace != OperationName::X86 ||
      (Name != "INLINEASM" && Name != "INLINEASM_BR"))
    return std::string();
  Property &P = Op.Props[1];
  for (auto &[Operand, Result] : P.AsmTies) {
    if (Operand >= Op.Operands.size() || Result >= Op.Results.size())
      return "INLINEASM ties a missing operand or result";
    Constraint &Tied = Op.Operands[Operand]->C;
    Constraint &Type = Op.Results[Result]->Type;
    if (Tied.Kind == Constraint::FixedReg &&
        Type.Kind == Constraint::FixedReg && Type.EarlyClobber &&
        Tied.Reg == Type.Reg) {
      Type.TiedTo = Operand;
      continue;
    }
    if (Tied.Kind != Constraint::RegClass || Type.Kind != Constraint::RegClass)
      return "INLINEASM: a tied operand needs a register class";
    Tied.TiedTo = Result;
    Type.TiedTo = Operand;
  }

  // A kind and a number, then a width and a detail where the kind has them.
  MIFunction &F = Op.getFunction();
  SmallVector<StringRef, 8> Entries(P.AsmOperands);
  for (StringRef &Entry : Entries) {
    auto [Key, Rest] = Entry.split(':');
    auto [Width, Detail] = Rest.split(':');
    int64_t Index;
    unsigned Bits = 0;
    bool IsRegister = Key.starts_with("r") || Key.starts_with("o");
    if (Key.empty() || !StringRef("romifasl").contains(Key[0]) ||
        Key.drop_front().getAsInteger(10, Index) ||
        (Width.empty() ? !IsRegister || Entry.contains(':')
                       : Width.getAsInteger(10, Bits)) ||
        (IsRegister && Rest.contains(':')))
      return ("malformed inline asm operand '" + Entry + "'").str();
    if (!IsRegister)
      continue;
    unsigned Part = Bits == 8    ? X86::sub_8bit
                    : Bits == 16 ? X86::sub_16bit
                    : Bits == 32 ? X86::sub_32bit
                                 : X86::NoSubRegister;
    const Constraint *Binding = nullptr;
    if (Key[0] == 'r' && uint64_t(Index) < Op.Results.size())
      Binding = &Op.Results[Index]->Type;
    else if (Key[0] == 'o' && uint64_t(Index) < Op.Operands.size())
      Binding = &Op.Operands[Index]->C;
    if (Binding && !Binding->isRegister())
      Binding = nullptr;
    bool IsGPR = Binding &&
                 (Binding->Kind == Constraint::FixedReg
                      ? Impl->Regs->contains(X86::GR64RegClassID, Binding->Reg)
                      : Binding->Class == X86::GR64RegClassID);
    if (!Part || (Binding && (!IsGPR || Binding->SubReg == Part ||
                              Binding->SubReg == X86::sub_8bit_hi)))
      Width = StringRef();
    Entry = F.Strings.save(Twine(Key.take_front(1)) + Twine(Index) +
                           (Width.empty() ? "" : ":") + Width);
  }
  P.AsmOperands = F.copyArray<StringRef>(Entries);
  return std::string();
}

StringRef X86Target::getConditionCodeName(unsigned CC) const {
  for (auto &[Value, Name] : ConditionCodeNames)
    if (Value == CC)
      return Name;
  llvm_unreachable("not a condition code");
}

bool X86Target::lookupConditionCode(StringRef Name, unsigned &CC) const {
  for (auto &[Value, CCName] : ConditionCodeNames) {
    if (CCName != Name)
      continue;
    CC = Value;
    return true;
  }
  return false;
}

// The value of the string attribute Key in a list of LLVM function
// attributes, as `"target-cpu"="haswell" uwtable`; empty if it has none.
static StringRef findAttribute(StringRef Attributes, StringRef Key) {
  auto Quoted = [&](StringRef &Text) {
    Attributes = Attributes.ltrim();
    if (!Attributes.consume_front("\""))
      return false;
    Text = Attributes.take_until([](char C) { return C == '"'; });
    Attributes = Attributes.drop_front(Text.size());
    Attributes.consume_front("\"");
    return true;
  };
  while (!Attributes.ltrim().empty()) {
    StringRef Name, Value;
    if (!Quoted(Name)) {
      Attributes = Attributes.ltrim().drop_while(
          [](char C) { return C != ' ' && C != '"'; });
      continue;
    }
    Attributes = Attributes.ltrim();
    if (Attributes.consume_front("=") && Quoted(Value) && Name == Key)
      return Value;
  }
  return StringRef();
}

bool X86Target::reservesFramePointer(const MIFunction &F) const {
  StringRef Kind = findAttribute(F.Attributes, "frame-pointer");
  if (!Kind.empty() && Kind != "none" && Kind != "reserved" &&
      Kind != "non-leaf" && Kind != "non-leaf-no-reserve" && Kind != "all")
    report_fatal_error("@" + Twine(F.Name) +
                       ": unsupported \"frame-pointer\"=\"" + Kind + "\"");
  if (F.hasProperty(FunctionProperty::DynamicStack |
                    FunctionProperty::FrameAddressTaken))
    return true;
  if (Kind != "non-leaf-no-reserve")
    return !Kind.empty() && Kind != "none";
  // A tail jump is no call.
  return any_of(F.Blocks, [](const Block *B) {
    return any_of(B->Operations, [](const Operation *Op) {
      return Op->hasTrait(Trait::Call);
    });
  });
}

// As X86TargetMachine makes it: "x86-64", the default of many front ends,
// asks for generic tuning unless a tune-cpu says otherwise.
const MCSubtargetInfo &
X86Target::getSubtargetInfo(StringRef FunctionAttributes) const {
  StringRef CPU = findAttribute(FunctionAttributes, "target-cpu");
  StringRef TuneCPU = findAttribute(FunctionAttributes, "tune-cpu");
  StringRef Features = findAttribute(FunctionAttributes, "target-features");
  if (CPU.empty())
    CPU = "x86-64";
  if (TuneCPU.empty())
    TuneCPU = CPU == "x86-64" ? "generic" : CPU;
  std::unique_ptr<MCSubtargetInfo> &STI =
      Impl->Subtargets[(CPU + "/" + TuneCPU + "/" + Features).str()];
  if (STI)
    return *STI;
  STI.reset(Impl->LLVMTarget->createMCSubtargetInfo(Impl->TT, CPU, Features));
  std::string ArchFeatures = X86_MC::ParseX86Triple(Impl->TT);
  if (!Features.empty())
    ArchFeatures += ("," + Features).str();
  STI->setDefaultFeatures(CPU, TuneCPU, ArchFeatures);
  return *STI;
}

static void dumpOperation(raw_ostream &OS, const OperationName &Op,
                          const MCRegisterInfo &MRI) {
  static const std::pair<unsigned, StringLiteral> TraitNames[] = {
      {Trait::Terminator, "Terminator"},
      {Trait::Keep, "Keep"},
      {Trait::Clobbers, "Clobbers"},
      {Trait::Call, "Call"},
      {Trait::Unscheduled, "Unscheduled"},
      {Trait::NoCode, "NoCode"},
      {Trait::Distinct, "Distinct"},
      {Trait::Rematerializable, "Rematerializable"},
      {Trait::AsCheapAsMove, "AsCheapAsMove"},
      {Trait::SideEffects, "SideEffects"},
      {Trait::MayLoad, "MayLoad"},
      {Trait::MayStore, "MayStore"},
      {Trait::LockPrefix, "LockPrefix"},
  };
  static const StringLiteral ShapeNames[] = {
      "NONE",     "JUMP",     "INDIRECT", "CONDITIONAL", "CONDITIONAL_FIXED",
      "EXIT",     "NORETURN", "ALWAYS",   "DISPATCH",    "INVOKE",
      "ASM_GOTO",
  };
  static const StringLiteral FieldNames[] = {
      "Int",       "ConstantAddress", "IntOrConstantAddress",
      "Address",   "ConditionCode",   "Clobbers",
      "RegClass",  "String",          "SelectHints",
      "KeptSlots", "AsmOperands",     "IntelDialect",
  };
  OS << "op " << Op.Name << " [";
  ListSeparator TraitSeparator(",");
  for (auto &[Trait, Name] : TraitNames)
    if (Op.hasTrait(Trait))
      OS << TraitSeparator << Name;
  OS << "] " << ShapeNames[unsigned(Op.Shape)] << " (";
  auto Constraint = [&](const OperandSpec &S) {
    if (S.IsFixedReg)
      OS << "reg:" << MRI.getName(S.RegOrClass);
    else
      OS << "cls:" << MRI.getRegClassName(&MRI.getRegClass(S.RegOrClass));
  };
  ListSeparator OperandSeparator(",");
  for (const OperandSpec &S : Op.Specs) {
    switch (S.Kind) {
    case OperandSpec::ReadState:
      OS << OperandSeparator << S.Index << ":state";
      break;
    case OperandSpec::ReadRegister:
      OS << OperandSeparator << S.Index << ':';
      Constraint(S);
      break;
    case OperandSpec::Immediate:
      OS << OperandSeparator << "imm";
      break;
    case OperandSpec::ConditionCode:
      OS << OperandSeparator << "cc";
      break;
    case OperandSpec::Address:
      OS << OperandSeparator << "addr";
      break;
    case OperandSpec::BranchTarget:
      OS << OperandSeparator << "branch";
      break;
    case OperandSpec::CallTarget:
      OS << OperandSeparator << "call";
      break;
    default:
      break;
    }
  }
  OS << ") -> (";
  ListSeparator ResultSeparator(",");
  for (const OperandSpec &S : Op.Specs) {
    switch (S.Kind) {
    case OperandSpec::WriteState:
      OS << ResultSeparator << S.Index << ":state";
      break;
    case OperandSpec::AntiDependencyState:
      OS << ResultSeparator << S.Index << ":anti";
      break;
    case OperandSpec::WriteRegister:
      OS << ResultSeparator << S.Index << ':';
      Constraint(S);
      if (S.TiedTo >= 0)
        OS << "=#" << S.TiedTo;
      if (S.EarlyClobber)
        OS << '!';
      if (S.Omissible)
        OS << '?';
      break;
    default:
      break;
    }
  }
  OS << ") fields=(";
  ListSeparator FieldSeparator(",");
  for (const PropertyField &Field : Op.Fields)
    OS << FieldSeparator << FieldNames[unsigned(Field.Kind)];
  OS << ")\n";
}

void X86Target::dumpOperations(raw_ostream &OS) const {
  std::vector<const OperationName *> Ops;
  for (auto &Entry : Impl->OtherOperations)
    Ops.push_back(Entry.second);
  for (unsigned Opcode = 0, E = Impl->Operations.size(); Opcode != E; ++Opcode)
    if (const OperationName *Op = getOperation(Opcode))
      Ops.push_back(Op);
  sort(Ops, [](const OperationName *A, const OperationName *B) {
    return A->Name < B->Name;
  });
  for (const OperationName *Op : Ops)
    dumpOperation(OS, *Op, *Impl->MRI);
}
