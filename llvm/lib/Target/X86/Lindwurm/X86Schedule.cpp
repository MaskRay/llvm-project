//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Instruction scheduling for x86: what the scheduler has to know of the
// registers, and the hooks that set EFLAGS again.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

// The registers that values compete for: the general-purpose registers that
// are allocated, the XMM registers, and with AVX-512 the mask registers.
static std::vector<PressureBank> makePressureBanks(const MIFunction &F,
                                                   const X86Target &Tgt,
                                                   bool ReserveFramePointer) {
  const RegisterTable &Regs = Tgt.getRegisters();
  std::vector<PressureBank> Banks(2);
  Banks[0].Name = "GPR";
  for (MCPhysReg Reg : Regs.getMembers(X86::GR64RegClassID)) {
    // R16 to R31 are APX, which no supported processor has.
    if (Reg == X86::RSP || Reg == X86::RIP ||
        (Reg >= X86::R16 && Reg <= X86::R31) ||
        (ReserveFramePointer && Reg == X86::RBP))
      continue;
    Banks[0].Registers.push_back(Reg);
  }
  Banks[1].Name = "XMM";
  Banks[1].Registers = Regs.getMembers(X86::VR128RegClassID);
  if (Tgt.getSubtargetInfo(F.Attributes).hasFeature(X86::FeatureAVX512)) {
    Banks.emplace_back();
    Banks[2].Name = "MASK";
    Banks[2].Registers = Regs.getMembers(X86::VK64WMRegClassID);
  }
  return Banks;
}

namespace {
enum class FusionKind { None, Test, Compare, Increment };
} // namespace

// What a conditional branch right behind the instruction fuses as: `test` and
// `and`, `cmp`, `add` and `sub`, or `inc` and `dec`, of registers, immediates
// and one memory operand.
static FusionKind fusionKind(StringRef Name) {
  FusionKind Kind;
  ArrayRef<StringLiteral> Forms;
  static const StringLiteral TestForms[] = {"rr", "mr",  "ri", "ri32",
                                            "i8", "i16", "i32"};
  static const StringLiteral CompareForms[] = {"rr",   "mr", "rm",  "ri", "ri8",
                                               "ri32", "i8", "i16", "i32"};
  static const StringLiteral ArithmeticForms[] = {"rr",   "rm", "ri",  "ri8",
                                                  "ri32", "i8", "i16", "i32"};
  static const StringLiteral IncrementForms[] = {"r", "r_alt"};
  if (Name.consume_front("TEST")) {
    Kind = FusionKind::Test;
    Forms = TestForms;
  } else if (Name.consume_front("CMP")) {
    Kind = FusionKind::Compare;
    Forms = CompareForms;
  } else if (Name.consume_front("AND")) {
    Kind = FusionKind::Test;
    Forms = ArithmeticForms;
  } else if (Name.consume_front("ADD") || Name.consume_front("SUB")) {
    Kind = FusionKind::Compare;
    Forms = ArithmeticForms;
  } else if (Name.consume_front("INC") || Name.consume_front("DEC")) {
    Kind = FusionKind::Increment;
    Forms = IncrementForms;
  } else {
    return FusionKind::None;
  }
  if (!Name.consume_front("8") && !Name.consume_front("16") &&
      !Name.consume_front("32") && !Name.consume_front("64"))
    return FusionKind::None;
  return is_contained(Forms, Name) ? Kind : FusionKind::None;
}

// Whether the processor fuses First with the conditional branch Second that
// reads its flags. Memory with an immediate and RIP-relative accesses do not
// fuse. With branch fusion alone only comparisons and tests do, and of the
// others only with the conditions the processors fuse them for.
static bool fuses(const MCSubtargetInfo &STI, const Operation &First,
                  const Operation &Second) {
  unsigned Branch = Second.Name->MCOpcode;
  if (!Branch || (Branch != X86::JCC_1 && Branch != X86::JCC_4))
    return false;
  if (none_of(Second.Operands, [&](const Operand *O) {
        const Value *V = O->get();
        return V->getDefiningOperation() == &First &&
               V->Type.Kind == Constraint::FixedReg &&
               V->Type.Reg == X86::EFLAGS;
      }))
    return false;
  FusionKind Kind =
      First.Name->MCOpcode ? fusionKind(First.Name->Name) : FusionKind::None;
  if (Kind == FusionKind::None)
    return false;
  if (const OperandSpec *Spec = First.Name->findSpec(OperandSpec::Address)) {
    const AddressMode &Mode = First.Props[Spec->Field].Address;
    if (Mode.HasAddress && Mode.Address.Reloc != Relocation::Absolute &&
        Mode.Address.Reloc != Relocation::StackAddress)
      return false;
  }
  if (STI.hasFeature(X86::TuningBranchFusion))
    return First.Name->Name.starts_with("CMP") ||
           First.Name->Name.starts_with("TEST");
  if (Kind == FusionKind::Test)
    return true;
  unsigned Condition = *getTestedCondition(const_cast<Operation &>(Second));
  switch (Condition) {
  case X86Cond::Equal:
  case X86Cond::NotEqual:
  case X86Cond::Less:
  case X86Cond::LessEqual:
  case X86Cond::Greater:
  case X86Cond::GreaterEqual:
    return true;
  case X86Cond::Below:
  case X86Cond::BelowEqual:
  case X86Cond::Above:
  case X86Cond::AboveEqual:
    return Kind == FusionKind::Compare;
  default:
    return false;
  }
}

// Make the address of First read the result of Mover, which adds a constant to
// a 64-bit register (`lea`, `add`, `sub`, `inc`, `dec`), in place of that
// register, with the constant taken off the displacement, so that Mover can go
// first: First stays next to its branch, or the old value dies at Mover. Only
// a plain base or index register of an address without a symbol, or relative
// to a stack object, is rebased, never a value First also reads otherwise, and
// the displacement stays a signed 32-bit one.
static std::function<void()> rebaseRead(Operation &First, Operation &Mover) {
  auto OnlyAddress = [](Operation &Op) -> AddressMode * {
    AddressMode *Found = nullptr;
    for (const OperandSpec &Spec : Op.Name->Specs)
      if (Spec.Kind == OperandSpec::Address) {
        if (Found)
          return nullptr;
        Found = &Op.Props[Spec.Field].Address;
      }
    return Found;
  };
  Value *Register;
  int64_t StepOffset;
  switch (Mover.Name->MCOpcode) {
  case X86::LEA64r: {
    AddressMode *Step = OnlyAddress(Mover);
    if (!Step || Step->Seg != Segment::None || Step->Base < 0 ||
        Step->Index >= 0 || !Step->HasAddress ||
        Step->Address.Reloc != Relocation::Absolute ||
        Step->Address.SymbolKind != ConstantAddress::NoSymbol)
      return nullptr;
    Register = Mover.Operands[Step->Base]->get();
    StepOffset = Step->Address.Offset;
    break;
  }
  case X86::ADD64ri32:
  case X86::SUB64ri32: {
    const Property &Immediate =
        Mover.Props[Mover.Name->findSpec(OperandSpec::Immediate)->Field];
    if (Immediate.IsAddress || Immediate.IntIsUnsigned ||
        !isInt<32>(Immediate.Int))
      return nullptr;
    Register = Mover.Operands[0]->get();
    StepOffset =
        Mover.Name->MCOpcode == X86::ADD64ri32 ? Immediate.Int : -Immediate.Int;
    break;
  }
  case X86::INC64r:
  case X86::DEC64r:
    Register = Mover.Operands[0]->get();
    StepOffset = Mover.Name->MCOpcode == X86::INC64r ? 1 : -1;
    break;
  default:
    return nullptr;
  }
  AddressMode *Mode = OnlyAddress(First);
  if (!Mode || Mode->Seg != Segment::None)
    return nullptr;
  if (Mode->HasAddress && Mode->Address.Reloc != Relocation::StackAddress &&
      !(Mode->Address.Reloc == Relocation::Absolute &&
        Mode->Address.SymbolKind == ConstantAddress::NoSymbol))
    return nullptr;
  SmallVector<unsigned, 2> Uses;
  for (Operand *O : First.Operands)
    if (O->get() == Register) {
      if (int(O->Number) != Mode->Base && int(O->Number) != Mode->Index)
        return nullptr;
      Uses.push_back(O->Number);
    }
  if (Uses.empty())
    return nullptr;
  int64_t Delta = 0;
  if (is_contained(Uses, unsigned(Mode->Base)))
    Delta += StepOffset;
  if (is_contained(Uses, unsigned(Mode->Index)))
    Delta += StepOffset * (int64_t(1) << Mode->Scale);
  int64_t Offset = (Mode->HasAddress ? Mode->Address.Offset : 0) - Delta;
  if (!isInt<32>(Offset))
    return nullptr;
  AddressMode Old = *Mode;
  if (Mode->HasAddress && Mode->Address.Reloc != Relocation::Absolute) {
    Mode->Address.Offset = Offset;
  } else {
    Mode->HasAddress = Offset != 0;
    Mode->Address = ConstantAddress();
    Mode->Address.Offset = Offset;
  }
  for (unsigned Index : Uses)
    First.Operands[Index]->set(Mover.Results[0]);
  return [&First, Mode, Old, Uses, Register] {
    for (unsigned Index : Uses)
      First.Operands[Index]->set(Register);
    *Mode = Old;
  };
}

void lindwurm::splitX86CriticalEdges(MIFunction &F, const X86Target &Tgt) {
  // Refilled block by block, so that the blocks of a source's edges go in at
  // the end of the list.
  std::vector<Block *> Blocks = std::move(F.Blocks);
  F.Blocks.clear();
  for (Block *B : Blocks) {
    F.Blocks.push_back(B);
    if (B->Outs.size() <= 1)
      continue;
    SmallVector<BlockEdge *, 8> Critical;
    for (BlockEdge *Edge : B->Outs)
      if (Edge->Dest->Ins.size() > 1)
        Critical.push_back(Edge);
    for (BlockEdge *Edge : Critical) {
      Block &New = splitEdge(F, *Edge);
      Operation &Jump = F.createOperation(*Tgt.getOperation(X86::JMP_1));
      insertAtEnd(New, Jump);
    }
  }
}

void lindwurm::hoistX86EdgeMoves(MIFunction &F, const X86Target &Tgt) {
  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  auto Fuses = [&](const Operation &First, const Operation &Second) {
    return fuses(STI, First, Second);
  };
  // Those of the C calling convention.
  RegUnits CalleeSaved;
  for (unsigned Reg :
       {X86::RBX, X86::RBP, X86::R12, X86::R13, X86::R14, X86::R15})
    CalleeSaved |= Tgt.getRegisters().getUnits(Reg);
  auto IsCopy = [](const Operation &Op) { return isX86RegisterCopy(Op); };
  auto MakeCopy = [&](Operation &Before, Value &V, unsigned Reg) -> Value & {
    return makeX86RegisterCopy(F, Tgt, Before, V, Reg);
  };
  auto IsReload = [](const Operation &Op) {
    switch (Op.Name->MCOpcode) {
    case X86::MOV32rm:
    case X86::MOV64rm:
    case X86::MOVSSrm_alt:
    case X86::MOVSDrm_alt:
    case X86::MOVUPSrm:
    case X86::VMOVSSrm_alt:
    case X86::VMOVSDrm_alt:
    case X86::VMOVUPSrm:
    case X86::VMOVUPSYrm:
    case X86::VMOVSSZrm_alt:
    case X86::VMOVSDZrm_alt:
    case X86::VMOVUPSZrm:
      return isFrameReady(Op.Operands[0]->get()) && !Op.Results[0]->hasUses() &&
             getX86SpillSlot(Op);
    default:
      return false;
    }
  };
  hoistEdgeMoves(F,
                 STI.hasFeature(X86::TuningBranchFusion) ||
                         STI.hasFeature(X86::TuningMacroFusion)
                     ? ShouldScheduleAdjacent(Fuses)
                     : nullptr,
                 CalleeSaved, {IsCopy, MakeCopy, IsReload});
}

std::string lindwurm::scheduleOperations(MIFunction &F, const X86Target &Tgt,
                                         X86ScheduleKind Kind) {
  bool ReserveFramePointer = Tgt.reservesFramePointer(F);
  std::vector<PressureBank> Banks =
      makePressureBanks(F, Tgt, ReserveFramePointer);
  // Of the stack and frame pointers, which are not allocated, one value lives
  // at a time, as of EFLAGS.
  const MCPhysReg Unspillable[] = {X86::EFLAGS};
  SmallVector<MCPhysReg, 3> Reserved = {X86::RSP};
  if (ReserveFramePointer)
    Reserved.push_back(X86::RBP);
  auto Recompute = [&](Operation &Op, Operation &Before) {
    return recomputeX86Flags(Tgt, Op, Before);
  };
  auto Prepare = [&](Value &Flags) {
    return prepareX86FlagRematerialization(Tgt, Flags);
  };
  ScheduleOptions Options;
  Options.Unspillable = Unspillable;
  Options.SingleRegisters = Reserved;
  Options.Recompute = Recompute;
  Options.Prepare = Prepare;
  Options.AcrossEdges = true;
  Options.CarriedReaderBanks = Banks;
  if (std::string Problem = scheduleFunction(F, Options);
      !Problem.empty() || Kind == X86ScheduleKind::Normal)
    return Problem;

  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  bool Fusion = STI.hasFeature(X86::TuningBranchFusion) ||
                STI.hasFeature(X86::TuningMacroFusion);
  auto Fuses = [&](const Operation &First, const Operation &Second) {
    return fuses(STI, First, Second);
  };
  ShouldScheduleAdjacent Policy = nullptr;
  if (Fusion)
    Policy = Fuses;
  SmallVector<MCPhysReg, 4> Single(Reserved.begin(), Reserved.end());
  Single.push_back(X86::EFLAGS);
  if (Kind == X86ScheduleKind::Current) {
    if (Policy)
      scheduleAdjacent(F, Banks, Single, Policy);
  } else {
    schedulePressure(F, Banks, Single, Policy, getX86Commutations, rebaseRead);
  }
  hoistFlagProducers(F, Unspillable, Policy);
  unfoldX86TiedReads(F, Tgt);
  if (Kind == X86ScheduleKind::Pressure)
    checkUnspillableLifetimes(F, Unspillable, /*AcrossEdges=*/true);
  return std::string();
}
