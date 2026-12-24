//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Reading memory in the instruction that uses the value: the memory form of an
// instruction in place of a load into a register and the register form.
//
// * A constant from the constant pool that placement left in the block of its
//   only reader becomes that reader's memory operand, `paddd .Lconst(%rip)`
//   in place of a `movups` to a register. One that several instructions read,
//   or that left a loop, stays in its register. A scalar constant is also read
//   from memory by all its readers in loops that clobber every XMM register,
//   where a register could not keep it anyway.
// * A load whose only reader is an integer comparison in its block is read by
//   the comparison, which CSE makes possible where it merges the comparisons
//   of several blocks into one.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86InstrFMA3Info.h"
#include "X86InstrFoldTables.h"
#include "X86Lindwurm.h"
#include "llvm/CodeGen/Lindwurm/Analysis.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
enum class FoldKind {
  None,
  // The last register source may come from memory.
  LastSource,
  // A multiply-add reads its addend or a multiplicand from memory.
  MultiplyAdd,
};
} // namespace

// Which register sources of an instruction may be read from memory instead.
// LLVM's folding tables know many more; these are the ones in use.
static FoldKind foldKind(unsigned Opcode) {
#define X86_LINDWURM_PACKED(Name)                                              \
  case X86::Name##rr:                                                          \
  case X86::V##Name##rr:                                                       \
  case X86::V##Name##Yrr:
#define X86_LINDWURM_PACKED_512(Name)                                          \
  X86_LINDWURM_PACKED(Name)                                                    \
  case X86::V##Name##Zrr:
#define X86_LINDWURM_PACKED_IMM(Name, Suffix)                                  \
  case X86::Name##Suffix:                                                      \
  case X86::V##Name##Suffix:                                                   \
  case X86::V##Name##Y##Suffix:
#define X86_LINDWURM_SCALAR(Name)                                              \
  case X86::Name##rr:                                                          \
  case X86::V##Name##rr:
#define X86_LINDWURM_VEX(Name)                                                 \
  case X86::V##Name##rr:                                                       \
  case X86::V##Name##Yrr:                                                      \
  case X86::V##Name##Zrr:
#define X86_LINDWURM_EVEX(Name, Suffix)                                        \
  case X86::V##Name##Z128##Suffix:                                             \
  case X86::V##Name##Z256##Suffix:                                             \
  case X86::V##Name##Z##Suffix:
#define X86_LINDWURM_LANES(Name, Suffix)                                       \
  X86_LINDWURM_EVEX(Name##B, Suffix)                                           \
  X86_LINDWURM_EVEX(Name##W, Suffix)                                           \
  X86_LINDWURM_EVEX(Name##D, Suffix)                                           \
  X86_LINDWURM_EVEX(Name##Q, Suffix)
#define X86_LINDWURM_FMA(Name)                                                 \
  case X86::Name##SSr:                                                         \
  case X86::Name##SSZr:                                                        \
  case X86::Name##SDr:                                                         \
  case X86::Name##SDZr:                                                        \
  case X86::Name##PSr:                                                         \
  case X86::Name##PSYr:                                                        \
  case X86::Name##PSZr:                                                        \
  case X86::Name##PDr:                                                         \
  case X86::Name##PDYr:                                                        \
  case X86::Name##PDZr:
#define X86_LINDWURM_FMAS(Name)                                                \
  X86_LINDWURM_FMA(Name##213)                                                  \
  X86_LINDWURM_FMA(Name##231)
  switch (Opcode) {
  case X86::ADD32rr:
  case X86::ADD64rr:
  case X86::SUB32rr:
  case X86::SUB64rr:
  // Byte booleans are combined with AND8; a spilled one is read from the low
  // byte of its slot.
  case X86::AND8rr:
  case X86::OR8rr:
  case X86::XOR8rr:
  case X86::ADC32rr:
  case X86::ADC64rr:
  case X86::SBB32rr:
  case X86::SBB64rr:
  case X86::AND32rr:
  case X86::AND64rr:
  case X86::ANDN32rr:
  case X86::ANDN64rr:
  case X86::OR32rr:
  case X86::OR64rr:
  case X86::XOR32rr:
  case X86::XOR64rr:
  case X86::IMUL32rr:
  case X86::IMUL32rri:
  case X86::IMUL64rr:
  case X86::IMUL64rri32:
  // The factor beside the fixed registers. A division may trap and has a state
  // of its own, which the one of the slot would replace.
  case X86::MUL32r:
  case X86::MUL64r:
  case X86::IMUL32r:
  case X86::IMUL64r:
  case X86::CMOV32rr:
  case X86::CMOV64rr:
  case X86::MOVSX32rr8:
  case X86::MOVSX32rr16:
  case X86::MOVSX64rr8:
  case X86::MOVSX64rr16:
  case X86::MOVSX64rr32:
  case X86::MOVZX32rr8:
  case X86::MOVZX32rr16:
  case X86::POPCNT32rr:
  case X86::POPCNT64rr:
  case X86::LZCNT32rr:
  case X86::LZCNT64rr:
  case X86::TZCNT32rr:
  case X86::TZCNT64rr:
  case X86::CMP8rr:
  case X86::CMP16rr:
  case X86::CMP32rr:
  case X86::CMP64rr:
  // The register an immediate is compared with.
  case X86::CMP8ri:
  case X86::CMP16ri:
  case X86::CMP32ri:
  case X86::CMP64ri32:
  case X86::TEST8ri:
  case X86::TEST16ri:
  case X86::TEST32ri:
  case X86::TEST64ri32:
    X86_LINDWURM_SCALAR(ADDSS)
    X86_LINDWURM_SCALAR(ADDSD)
    X86_LINDWURM_SCALAR(SUBSS)
    X86_LINDWURM_SCALAR(SUBSD)
    X86_LINDWURM_SCALAR(MULSS)
    X86_LINDWURM_SCALAR(MULSD)
    X86_LINDWURM_SCALAR(DIVSS)
    X86_LINDWURM_SCALAR(DIVSD)
    X86_LINDWURM_SCALAR(MINSS)
    X86_LINDWURM_SCALAR(MINSD)
    X86_LINDWURM_SCALAR(MAXSS)
    X86_LINDWURM_SCALAR(MAXSD)
    X86_LINDWURM_SCALAR(MINCSS)
    X86_LINDWURM_SCALAR(MINCSD)
    X86_LINDWURM_SCALAR(MAXCSS)
    X86_LINDWURM_SCALAR(MAXCSD)
    X86_LINDWURM_SCALAR(UCOMISS)
    X86_LINDWURM_SCALAR(UCOMISD)
    X86_LINDWURM_SCALAR(COMISS)
    X86_LINDWURM_SCALAR(COMISD)
    // The integer they convert; the write to a part of the register is the
    // same for both forms. Conversions between floating-point types and
    // square roots are not here: from memory they depend on what the register
    // held before.
    X86_LINDWURM_SCALAR(CVTSI2SS)
    X86_LINDWURM_SCALAR(CVTSI2SD)
    X86_LINDWURM_SCALAR(CVTSI642SS)
    X86_LINDWURM_SCALAR(CVTSI642SD)
    X86_LINDWURM_SCALAR(CVTTSS2SI)
    X86_LINDWURM_SCALAR(CVTTSD2SI)
    X86_LINDWURM_SCALAR(CVTTSS2SI64)
    X86_LINDWURM_SCALAR(CVTTSD2SI64)
    X86_LINDWURM_PACKED_512(ADDPS)
    X86_LINDWURM_PACKED_512(ADDPD)
    X86_LINDWURM_PACKED_512(SUBPS)
    X86_LINDWURM_PACKED_512(SUBPD)
    X86_LINDWURM_PACKED_512(MULPS)
    X86_LINDWURM_PACKED_512(MULPD)
    X86_LINDWURM_PACKED_512(DIVPS)
    X86_LINDWURM_PACKED_512(DIVPD)
    X86_LINDWURM_PACKED_512(MINPS)
    X86_LINDWURM_PACKED_512(MINPD)
    X86_LINDWURM_PACKED_512(MAXPS)
    X86_LINDWURM_PACKED_512(MAXPD)
    X86_LINDWURM_PACKED_512(ANDPS)
    X86_LINDWURM_PACKED_512(ANDNPS)
    X86_LINDWURM_PACKED_512(ORPS)
    X86_LINDWURM_PACKED_512(XORPS)
    X86_LINDWURM_PACKED_512(ANDPD)
    X86_LINDWURM_PACKED_512(ANDNPD)
    X86_LINDWURM_PACKED_512(ORPD)
    X86_LINDWURM_PACKED_512(XORPD)
    X86_LINDWURM_PACKED(PAND)
    X86_LINDWURM_PACKED(PANDN)
    X86_LINDWURM_PACKED(POR)
    X86_LINDWURM_PACKED(PXOR)
    X86_LINDWURM_PACKED_512(UNPCKLPS)
    X86_LINDWURM_PACKED_512(UNPCKLPD)
    X86_LINDWURM_PACKED_512(UNPCKHPS)
    X86_LINDWURM_PACKED_512(UNPCKHPD)
    X86_LINDWURM_PACKED_512(PACKSSDW)
    X86_LINDWURM_PACKED_512(PACKSSWB)
    X86_LINDWURM_PACKED_512(PACKUSDW)
    X86_LINDWURM_PACKED_512(PACKUSWB)
    X86_LINDWURM_PACKED_512(PADDB)
    X86_LINDWURM_PACKED_512(PADDW)
    X86_LINDWURM_PACKED_512(PADDD)
    X86_LINDWURM_PACKED_512(PADDQ)
    X86_LINDWURM_PACKED_512(PADDSB)
    X86_LINDWURM_PACKED_512(PADDSW)
    X86_LINDWURM_PACKED_512(PADDUSB)
    X86_LINDWURM_PACKED_512(PADDUSW)
    X86_LINDWURM_PACKED_512(PSUBB)
    X86_LINDWURM_PACKED_512(PSUBW)
    X86_LINDWURM_PACKED_512(PSUBD)
    X86_LINDWURM_PACKED_512(PSUBQ)
    X86_LINDWURM_PACKED_512(PSUBSB)
    X86_LINDWURM_PACKED_512(PSUBSW)
    X86_LINDWURM_PACKED_512(PSUBUSB)
    X86_LINDWURM_PACKED_512(PSUBUSW)
    X86_LINDWURM_PACKED_512(PAVGB)
    X86_LINDWURM_PACKED_512(PAVGW)
    X86_LINDWURM_PACKED_512(PCMPEQB)
    X86_LINDWURM_PACKED_512(PCMPEQW)
    X86_LINDWURM_PACKED_512(PCMPEQD)
    X86_LINDWURM_PACKED_512(PCMPEQQ)
    X86_LINDWURM_PACKED_512(PCMPGTB)
    X86_LINDWURM_PACKED_512(PCMPGTW)
    X86_LINDWURM_PACKED_512(PCMPGTD)
    X86_LINDWURM_PACKED_512(PCMPGTQ)
    X86_LINDWURM_PACKED_512(PMADDUBSW)
    X86_LINDWURM_PACKED_512(PMADDWD)
    X86_LINDWURM_PACKED_512(PMAXSB)
    X86_LINDWURM_PACKED_512(PMAXSW)
    X86_LINDWURM_PACKED_512(PMAXSD)
    X86_LINDWURM_PACKED_512(PMAXUB)
    X86_LINDWURM_PACKED_512(PMAXUW)
    X86_LINDWURM_PACKED_512(PMAXUD)
    X86_LINDWURM_PACKED_512(PMINSB)
    X86_LINDWURM_PACKED_512(PMINSW)
    X86_LINDWURM_PACKED_512(PMINSD)
    X86_LINDWURM_PACKED_512(PMINUB)
    X86_LINDWURM_PACKED_512(PMINUW)
    X86_LINDWURM_PACKED_512(PMINUD)
    X86_LINDWURM_PACKED_512(PMULDQ)
    X86_LINDWURM_PACKED_512(PMULUDQ)
    X86_LINDWURM_PACKED_512(PMULHRSW)
    X86_LINDWURM_PACKED_512(PMULHUW)
    X86_LINDWURM_PACKED_512(PMULHW)
    X86_LINDWURM_PACKED_512(PMULLW)
    X86_LINDWURM_PACKED_512(PMULLD)
    X86_LINDWURM_PACKED_512(PSADBW)
    X86_LINDWURM_PACKED_512(PSHUFB)
    X86_LINDWURM_PACKED_512(PUNPCKLBW)
    X86_LINDWURM_PACKED_512(PUNPCKLWD)
    X86_LINDWURM_PACKED_512(PUNPCKLDQ)
    X86_LINDWURM_PACKED_512(PUNPCKLQDQ)
    X86_LINDWURM_PACKED_512(PUNPCKHBW)
    X86_LINDWURM_PACKED_512(PUNPCKHWD)
    X86_LINDWURM_PACKED_512(PUNPCKHDQ)
    X86_LINDWURM_PACKED_512(PUNPCKHQDQ)
    // With an immediate behind the source.
    X86_LINDWURM_PACKED_IMM(PSHUFD, ri)
    X86_LINDWURM_PACKED_IMM(PSHUFLW, ri)
    X86_LINDWURM_PACKED_IMM(PSHUFHW, ri)
    X86_LINDWURM_PACKED_IMM(SHUFPS, rri)
    X86_LINDWURM_PACKED_IMM(SHUFPD, rri)
    X86_LINDWURM_PACKED_IMM(CMPPS, rri)
    X86_LINDWURM_PACKED_IMM(CMPPD, rri)
    X86_LINDWURM_PACKED(HADDPS)
    X86_LINDWURM_PACKED(HADDPD)
    X86_LINDWURM_PACKED(HSUBPS)
    X86_LINDWURM_PACKED(HSUBPD)
    X86_LINDWURM_PACKED(PHADDW)
    X86_LINDWURM_PACKED(PHADDD)
    X86_LINDWURM_PACKED(PHADDSW)
    X86_LINDWURM_PACKED(PHSUBW)
    X86_LINDWURM_PACKED(PHSUBD)
    X86_LINDWURM_PACKED(PHSUBSW)
    X86_LINDWURM_PACKED(PSIGNB)
    X86_LINDWURM_PACKED(PSIGNW)
    X86_LINDWURM_PACKED(PSIGND)
    X86_LINDWURM_VEX(PERMILPS)
    X86_LINDWURM_VEX(PERMILPD)
    X86_LINDWURM_VEX(PSLLVD)
    X86_LINDWURM_VEX(PSLLVQ)
    X86_LINDWURM_VEX(PSRLVD)
    X86_LINDWURM_VEX(PSRLVQ)
    X86_LINDWURM_VEX(PSRAVD)
    X86_LINDWURM_EVEX(PMULLQ, rr)
    X86_LINDWURM_EVEX(PMULTISHIFTQB, rr)
    X86_LINDWURM_EVEX(PROLVD, rr)
    X86_LINDWURM_EVEX(PROLVQ, rr)
    X86_LINDWURM_EVEX(PRORVD, rr)
    X86_LINDWURM_EVEX(PRORVQ, rr)
    // Comparisons and bit tests into a mask register.
    X86_LINDWURM_LANES(PCMP, rri)
    X86_LINDWURM_LANES(PCMPU, rri)
    X86_LINDWURM_LANES(PTESTM, rr)
    X86_LINDWURM_LANES(PTESTNM, rr)
    return FoldKind::LastSource;
    X86_LINDWURM_FMAS(VFMADD)
    X86_LINDWURM_FMAS(VFMSUB)
    X86_LINDWURM_FMAS(VFNMADD)
    X86_LINDWURM_FMAS(VFNMSUB)
    return FoldKind::MultiplyAdd;
  default:
    return FoldKind::None;
  }
#undef X86_LINDWURM_PACKED
#undef X86_LINDWURM_PACKED_512
#undef X86_LINDWURM_PACKED_IMM
#undef X86_LINDWURM_SCALAR
#undef X86_LINDWURM_VEX
#undef X86_LINDWURM_EVEX
#undef X86_LINDWURM_LANES
#undef X86_LINDWURM_FMA
#undef X86_LINDWURM_FMAS
}

// The register sources an opcode names, in the order of the instruction.
static SmallVector<const OperandSpec *, 4>
explicitSources(const OperationName &Name) {
  SmallVector<const OperandSpec *, 4> Sources;
  for (const OperandSpec &Spec : Name.Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
      Sources.push_back(&Spec);
  sort(Sources, [](const OperandSpec *A, const OperandSpec *B) {
    return A->MCOperand < B->MCOperand;
  });
  return Sources;
}

namespace {
struct MemoryForm {
  const OperationName *Name = nullptr;
  // What it reads at the address.
  unsigned Bits = 0;
};
} // namespace

// The form of Name that reads register source Source from memory instead.
static MemoryForm getMemoryForm(const X86Target &Tgt, const OperationName &Name,
                                const OperandSpec &Source) {
  unsigned Opcode = Name.MCOpcode;
  FoldKind Kind = foldKind(Opcode);
  if (Kind == FoldKind::None || Source.IsFixedReg)
    return {};
  SmallVector<const OperandSpec *, 4> Sources = explicitSources(Name);
  unsigned FromEnd = Sources.end() - find(Sources, &Source);
  unsigned Folded;
  if (FromEnd == 1) {
    Folded = lookupFoldTable(Opcode, Source.MCOperand)->DstOp;
  } else if (Kind == FoldKind::MultiplyAdd && FromEnd == 2) {
    // The 231 form multiplies its last two sources, which may swap. The 213
    // form multiplies its first two and adds the last; with a multiplicand
    // in memory that is the 132 form.
    const MCInstrInfo &MII = Tgt.getMCInstrInfo();
    Folded = lookupFoldTable(Opcode, Source.MCOperand + 1)->DstOp;
    if (getFMA3Group(Opcode, MII.get(Opcode).TSFlags)->get213Opcode() == Opcode)
      Folded = getFMA3Group(Folded, MII.get(Folded).TSFlags)->get132Opcode();
  } else {
    return {};
  }
  return {Tgt.getOperation(Folded),
          Tgt.getRegisters().getClassSizeInBits(Source.RegOrClass)};
}

static const OperandSpec *sourceSpec(const OperationName &Name,
                                     unsigned Index) {
  for (const OperandSpec &Spec : Name.Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.Index == int(Index))
      return &Spec;
  return nullptr;
}

// The form of Op that reads its operand Index from memory instead, alone.
static MemoryForm getMemoryForm(const X86Target &Tgt, const Operation &Op,
                                unsigned Index) {
  // Folding one of two reads would still need the register for the other.
  const Value *V = Op.Operands[Index]->get();
  if (count_if(Op.Operands, [&](const Operand *O) { return O->get() == V; }) >
      1)
    return {};
  const OperandSpec *Source = sourceSpec(*Op.Name, Index);
  return Source ? getMemoryForm(Tgt, *Op.Name, *Source) : MemoryForm();
}

template <typename PredicateT>
static SmallVector<const OperandSpec *, 8>
specsByIndex(const OperationName &Name, PredicateT Predicate) {
  SmallVector<const OperandSpec *, 8> Specs;
  for (const OperandSpec &Spec : Name.Specs)
    if (Spec.Index >= 0 && Predicate(Spec.Kind))
      Specs.push_back(&Spec);
  sort(Specs, [](const OperandSpec *A, const OperandSpec *B) {
    return A->Index < B->Index;
  });
  return Specs;
}

static bool isRead(OperandSpec::KindTy Kind) {
  return Kind == OperandSpec::ReadState || Kind == OperandSpec::ReadRegister;
}

static bool isWrite(OperandSpec::KindTy Kind) {
  return Kind == OperandSpec::WriteState ||
         Kind == OperandSpec::AntiDependencyState ||
         Kind == OperandSpec::WriteRegister;
}

// The comparison of memory with zero that sets the flags of a register tested
// against itself; 0 for any other opcode.
static unsigned selfTestFold(unsigned Opcode) {
  switch (Opcode) {
  case X86::TEST8rr:
    return X86::CMP8mi;
  case X86::TEST16rr:
    return X86::CMP16mi;
  case X86::TEST32rr:
    return X86::CMP32mi;
  case X86::TEST64rr:
    return X86::CMP64mi32;
  default:
    return 0;
  }
}

Operation *lindwurm::foldX86Operand(const X86Target &Tgt, Operation &Op,
                                    unsigned Index,
                                    const ConstantAddress &Address,
                                    Value &State,
                                    DenseMap<unsigned, unsigned> *Moved) {
  // A register tested against itself is read from memory once.
  const Value *V = Op.Operands[Index]->get();
  bool SelfTest = selfTestFold(Op.Name->MCOpcode) &&
                  count_if(Op.Operands,
                           [&](const Operand *O) { return O->get() == V; }) > 1;
  MemoryForm Form;
  if (SelfTest)
    Form = {Tgt.getOperation(selfTestFold(Op.Name->MCOpcode)),
            Tgt.getRegisters().getClassSizeInBits(
                sourceSpec(*Op.Name, Index)->RegOrClass)};
  else
    Form = getMemoryForm(Tgt, Op, Index);
  if (!Form.Name)
    return nullptr;
  // A slot of a narrow value holds no more than its bytes.
  if (Address.Object && Form.Bits > 8 * Address.Object->Size)
    return nullptr;
  // The high byte is at offset 1, and a read around the value goes past it.
  const Constraint &Folded = Op.Operands[Index]->C;
  if (Folded.Kind == Constraint::RegClass &&
      (Folded.SubReg == X86::sub_8bit_hi || Folded.OuterClass != NoClass))
    return nullptr;

  const OperationName &Register = *Op.Name, &Memory = *Form.Name;
  MIFunction &F = Op.getFunction();
  Operation &New = F.createOperation(Memory);
  // The comparison of a self-test reads no register and compares with zero.
  const OperandSpec *FoldedSpec = nullptr;
  SmallVector<const OperandSpec *, 4> Sources;
  if (!SelfTest) {
    FoldedSpec = sourceSpec(Register, Index);
    Sources = explicitSources(Register);
    Sources.erase(find(Sources, FoldedSpec));
  }
  // The address takes five operands of the instruction in place of one.
  for (const OperandSpec &Spec : Memory.Specs) {
    if (Spec.Kind == OperandSpec::Address) {
      AddressMode &Mode = New.Props[Spec.Field].Address;
      Mode.HasAddress = true;
      Mode.Address = Address;
    } else if (!SelfTest && Spec.Field >= 0 && Spec.MCOperand >= 0) {
      int MCOperand = Spec.MCOperand < FoldedSpec->MCOperand
                          ? Spec.MCOperand
                          : Spec.MCOperand - 4;
      New.Props[Spec.Field] =
          Op.Props[Register.findMCOperand(MCOperand)->Field];
    }
  }
  unsigned NextSource = 0;
  for (const OperandSpec *Spec : specsByIndex(Memory, isRead)) {
    if (Spec->Kind == OperandSpec::ReadState) {
      New.addOperand(Constraint::state(), &State);
      continue;
    }
    const OperandSpec *Source;
    if (Spec->MCOperand >= 0) {
      Source = Sources[NextSource++];
    } else {
      Source = find_if(Register.Specs, [&](const OperandSpec &S) {
        return S.Kind == OperandSpec::ReadRegister && S.MCOperand < 0 &&
               S.RegOrClass == Spec->RegOrClass;
      });
    }
    const Operand &Old = *Op.Operands[Source->Index];
    Operand &O = New.addOperand(makeX86OperandConstraint(*Spec), Old.get());
    if (Moved)
      (*Moved)[Source->Index] = O.Number;
    // As the operand of the register form read the XMM or YMM register
    // inside a wider value, or the register around a narrower one.
    if (Old.C.Kind == Constraint::RegClass &&
        (Old.C.SubReg == X86::sub_xmm || Old.C.SubReg == X86::sub_ymm ||
         Old.C.OuterClass != NoClass)) {
      O.C.Class = Old.C.Class;
      O.C.SubReg = Old.C.SubReg;
      O.C.OuterClass = Old.C.OuterClass;
    }
  }
  SmallVector<const OperandSpec *, 8> OldResults =
      specsByIndex(Register, [](OperandSpec::KindTy Kind) {
        return Kind == OperandSpec::WriteRegister;
      });
  unsigned NextResult = 0;
  for (const OperandSpec *Spec : specsByIndex(Memory, isWrite)) {
    if (Spec->Kind != OperandSpec::WriteRegister) {
      New.addResult(Constraint::state());
      continue;
    }
    Value *Result = Op.Results[OldResults[NextResult++]->Index];
    Result->Owner = &New;
    Result->Number = New.Results.size();
    New.Results.push_back(F.Alloc, Result);
    if (Result->Type.Kind == Constraint::RegClass)
      Result->Type.TiedTo = Spec->TiedTo;
    if (Spec->TiedTo >= 0)
      New.Operands[Spec->TiedTo]->C.TiedTo = Result->Number;
  }
  insertBefore(Op, New);
  Op.Results.clear();
  removeOperation(Op);
  return &New;
}

// What a whole load from the constant pool reads: the access in bits and
// whether it is a scalar; 0 for any other operation.
static unsigned poolLoadBits(const Operation &Load, bool &Scalar) {
  Scalar = false;
  switch (Load.Name->MCOpcode) {
  case X86::MOVSSrm:
  case X86::MOVSSrm_alt:
  case X86::VMOVSSrm:
  case X86::VMOVSSrm_alt:
    Scalar = true;
    return 32;
  case X86::MOVSDrm:
  case X86::MOVSDrm_alt:
  case X86::VMOVSDrm:
  case X86::VMOVSDrm_alt:
    Scalar = true;
    return 64;
  case X86::MOVUPSrm:
  case X86::VMOVUPSrm:
    return 128;
  case X86::VMOVUPSYrm:
    return 256;
  case X86::VMOVUPSZrm:
    return 512;
  default:
    return 0;
  }
}

// The address that a whole load from the constant pool reads, in the arbitrary
// state, with the access in bits and whether it is a scalar; null for any
// other operation.
static const AddressMode *getPoolRead(const Operation &Load, unsigned &Bits,
                                      bool &Scalar) {
  Bits = poolLoadBits(Load, Scalar);
  if (!Bits || Load.Operands.size() != 1 ||
      !isArbitrary(Load.Operands[0]->get()))
    return nullptr;
  const AddressMode &Mode =
      Load.Props[Load.Name->findSpec(OperandSpec::Address)->Field].Address;
  if (!Mode.HasAddress || Mode.Address.Reloc != Relocation::RipRel ||
      Mode.Base != -1 || Mode.Index != -1)
    return nullptr;
  return &Mode;
}

// The blocks whose innermost loop holds an operation that overwrites every
// XMM register, itself or in a loop within.
static DenseSet<const Block *> clobberingLoopBlocks(const MIFunction &F,
                                                    const RegisterTable &Regs) {
  ArrayRef<MCPhysReg> Bank = Regs.getMembers(X86::VR128RegClassID);
  auto ClobbersBank = [&](const Operation &Op) {
    RegUnits Units = getClobberedUnits(Op, Regs);
    return all_of(Bank, [&](MCPhysReg Reg) {
      return Regs.getUnits(Reg).intersects(Units);
    });
  };
  DenseSet<const Block *> Result;
  std::unique_ptr<LoopTree> LT;
  DenseSet<const Loop *> Affected;
  for (Block *B : F.Blocks) {
    if (none_of(B->Operations,
                [&](const Operation *Op) { return ClobbersBank(*Op); }))
      continue;
    if (!LT)
      LT = std::make_unique<LoopTree>(F);
    for (const Loop *L = LT->getLoopFor(*B);
         L && L->Parent && Affected.insert(L).second;)
      L = L->Parent;
  }
  if (LT)
    for (Block *B : LT->getBlocks(LT->getRoot()))
      if (Affected.count(LT->getLoopFor(*B)))
        Result.insert(B);
  return Result;
}

// The readers of the scalar constant Result if each can read Bits of memory
// in its place: one per block, and none that would widen the read.
static bool scalarPoolReaders(const X86Target &Tgt, const Value &Result,
                              unsigned Bits,
                              SmallVectorImpl<Operand *> &Readers) {
  DenseSet<const Block *> Blocks;
  for (Operand &Use : Result.uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader || Reader->hasTrait(Trait::Unscheduled) ||
        !Blocks.insert(Reader->Parent).second)
      return false;
    MemoryForm Form = getMemoryForm(Tgt, *Reader, Use.Number);
    if (!Form.Name || Form.Bits != Bits || Use.C.Kind != Constraint::RegClass ||
        Use.C.OuterClass != NoClass || Use.C.SubReg)
      return false;
    Readers.push_back(&Use);
  }
  return !Readers.empty();
}

void lindwurm::foldConstantLoads(MIFunction &F, const X86Target &Tgt) {
  std::optional<DenseSet<const Block *>> Clobbering;
  SmallVector<Operand *, 4> Readers;
  for (Block *B : F.Blocks) {
    SmallVector<Operation *, 32> Operations(B->Operations.begin(),
                                            B->Operations.end());
    for (Operation *Load : Operations) {
      bool Scalar;
      unsigned Bits;
      // The pool is read in the arbitrary state, as its readers then are, so
      // nothing leaves the state chain.
      const AddressMode *Read = getPoolRead(*Load, Bits, Scalar);
      if (!Read)
        continue;
      const AddressMode &Mode = *Read;
      Value &State = *Load->Operands[0]->get();
      Value &Result =
          *Load->Results[Load->Name->findSpec(OperandSpec::WriteRegister)
                             ->Index];
      if (any_of(Load->Results,
                 [&](const Value *R) { return R != &Result && R->hasUses(); }))
        continue;
      if (Scalar) {
        Readers.clear();
        if (!scalarPoolReaders(Tgt, Result, Bits, Readers))
          continue;
        bool Local =
            Readers.size() == 1 && Readers[0]->getOperation()->Parent == B;
        if (!Local) {
          if (!Clobbering)
            Clobbering = clobberingLoopBlocks(F, Tgt.getRegisters());
          if (any_of(Readers, [&](const Operand *Use) {
                return !Clobbering->count(Use->getOperation()->Parent);
              }))
            continue;
        }
        for (Operand *Use : Readers) {
          Operation *Folded = foldX86Operand(Tgt, *Use->getOperation(),
                                             Use->Number, Mode.Address, State);
          assert(Folded && "a reader that scalarPoolReaders() accepted");
          Folded->MemRefs = Load->MemRefs;
        }
      } else {
        Operand *Use = Result.getSingleUse();
        if (!Use || !Use->getOperation() || Use->getOperation()->Parent != B ||
            Use->getOperation()->hasTrait(Trait::Unscheduled))
          continue;
        Operation *Folded = foldX86Operand(Tgt, *Use->getOperation(),
                                           Use->Number, Mode.Address, State);
        if (!Folded)
          continue;
        Folded->MemRefs = Load->MemRefs;
      }
      removeOperation(*Load);
    }
  }
}

namespace {
// A comparison of a register that a load of its exact width wrote, and the
// comparison of memory that both make.
struct ComparedLoad {
  unsigned Load, Compare, Memory;
  // The load is the left operand.
  bool MemoryLeft;
};
} // namespace

static const ComparedLoad ComparedLoads[] = {
    {X86::MOVZX32rm8, X86::CMP8rr, X86::CMP8rm, false},
    {X86::MOVZX32rm8, X86::CMP8rr, X86::CMP8mr, true},
    {X86::MOVZX32rm8, X86::CMP8ri, X86::CMP8mi, true},
    {X86::MOVZX32rm8, X86::TEST8rr, X86::TEST8mr, true},
    {X86::MOVZX32rm8, X86::TEST8ri, X86::TEST8mi, true},
    {X86::MOVZX32rm16, X86::CMP16rr, X86::CMP16rm, false},
    {X86::MOVZX32rm16, X86::CMP16rr, X86::CMP16mr, true},
    {X86::MOVZX32rm16, X86::CMP16ri, X86::CMP16mi, true},
    {X86::MOVZX32rm16, X86::TEST16rr, X86::TEST16mr, true},
    {X86::MOVZX32rm16, X86::TEST16ri, X86::TEST16mi, true},
    {X86::MOV32rm, X86::CMP32rr, X86::CMP32rm, false},
    {X86::MOV32rm, X86::CMP32rr, X86::CMP32mr, true},
    {X86::MOV32rm, X86::CMP32ri, X86::CMP32mi, true},
    {X86::MOV32rm, X86::TEST32rr, X86::TEST32mr, true},
    {X86::MOV32rm, X86::TEST32ri, X86::TEST32mi, true},
    {X86::MOV64rm, X86::CMP64rr, X86::CMP64rm, false},
    {X86::MOV64rm, X86::CMP64rr, X86::CMP64mr, true},
    {X86::MOV64rm, X86::CMP64ri32, X86::CMP64mi32, true},
    {X86::MOV64rm, X86::TEST64rr, X86::TEST64mr, true},
    {X86::MOV64rm, X86::TEST64ri32, X86::TEST64mi32, true},
};

// Whether one of Values is computed from a result of Op in its block.
static bool dependsOn(ArrayRef<Value *> Values, const Operation &Op) {
  DenseSet<const Operation *> Seen;
  SmallVector<const Operation *, 8> Work;
  for (Value *V : Values)
    Work.push_back(V->getDefiningOperation());
  while (!Work.empty()) {
    const Operation *Def = Work.pop_back_val();
    if (!Def || Def->Parent != Op.Parent)
      continue;
    if (Def == &Op)
      return true;
    if (!Seen.insert(Def).second)
      continue;
    for (const Operand *O : Def->Operands)
      Work.push_back(O->get()->getDefiningOperation());
  }
  return false;
}

static bool hasAntiDependencyResult(const OperationName &Name) {
  return Name.findSpec(OperandSpec::AntiDependencyState);
}

static void foldComparedLoad(const X86Target &Tgt, Operation &Compare) {
  const OperationName &Name = *Compare.Name;
  if (Compare.hasTrait(Trait::Unscheduled) || Compare.Results.size() != 1)
    return;
  SmallVector<const OperandSpec *, 4> Sources = explicitSources(Name);
  for (bool MemoryLeft : {true, false}) {
    if (!MemoryLeft && Sources.size() != 2)
      continue;
    const OperandSpec &Spec = *Sources[MemoryLeft ? 0 : 1];
    Operand &Use = *Compare.Operands[Spec.Index];
    Operation *Load = Use.get()->getDefiningOperation();
    if (!Load || Load->Parent != Compare.Parent)
      continue;
    const ComparedLoad *Entry = find_if(ComparedLoads, [&](auto &E) {
      return E.Load == Load->Name->MCOpcode && E.Compare == Name.MCOpcode &&
             E.MemoryLeft == MemoryLeft;
    });
    if (Entry == std::end(ComparedLoads))
      continue;
    const OperationName &Memory = *Tgt.getOperation(Entry->Memory);
    if (Load->hasTrait(Trait::Unscheduled) || Load->Results.size() != 2 ||
        !hasAntiDependencyResult(*Load->Name) ||
        !hasAntiDependencyResult(Memory))
      continue;
    Value &Loaded =
        *Load->Results[Load->Name->findSpec(OperandSpec::WriteRegister)->Index];
    if (Use.get() != &Loaded || Loaded.getNumUses() != 1)
      continue;
    // The comparison has to read the whole of what the load wrote for it.
    Constraint Default = makeX86OperandConstraint(Spec);
    if (Use.C.Kind != Constraint::RegClass ||
        Default.Kind != Constraint::RegClass || Use.C.Class != Default.Class ||
        Use.C.SubReg != Default.SubReg || Use.C.OuterClass != NoClass)
      continue;
    SmallVector<Value *, 2> Others;
    for (Operand *O : Compare.Operands)
      if (O != &Use)
        Others.push_back(O->get());
    // The comparison takes the place of the load in the state chain, which
    // it may unless what it compares the load with depends on the load.
    if (dependsOn(Others, *Load))
      continue;

    MIFunction &F = Compare.getFunction();
    Operation &Folded = F.createOperation(Memory);
    const AddressMode &Mode =
        Load->Props[Load->Name->findSpec(OperandSpec::Address)->Field].Address;
    Value *State =
        Load->Operands[Load->Name->findSpec(OperandSpec::ReadState)->Index]
            ->get();
    Value *Base = Mode.Base >= 0 ? Load->Operands[Mode.Base]->get() : nullptr;
    Value *Index =
        Mode.Index >= 0 ? Load->Operands[Mode.Index]->get() : nullptr;
    Folded.addOperand(Constraint::state(), State);
    if (const OperandSpec *Immediate = Memory.findSpec(OperandSpec::Immediate))
      Folded.Props[Immediate->Field] =
          Compare.Props[Name.findSpec(OperandSpec::Immediate)->Field];
    else
      Folded.addOperand(
          makeX86OperandConstraint(*Memory.findSpec(OperandSpec::ReadRegister)),
          Others.front());
    const PropertyField &Field =
        Memory.Fields[Memory.findSpec(OperandSpec::Address)->Field];
    AddressMode &NewMode =
        Folded.Props[Memory.findSpec(OperandSpec::Address)->Field].Address;
    NewMode = Mode;
    NewMode.Base = NewMode.Index = -1;
    if (Base) {
      NewMode.Base = Folded.Operands.size();
      Folded.addOperand(Constraint::regClass(Field.BaseClass), Base);
    }
    if (Index) {
      NewMode.Index = Folded.Operands.size();
      Folded.addOperand(Constraint::regClass(Field.IndexClass), Index);
    }
    Value *NewState = nullptr, *Flags = nullptr;
    for (const OperandSpec *Result : specsByIndex(Memory, isWrite)) {
      if (Result->Kind == OperandSpec::WriteRegister)
        Flags = &Folded.addResult(makeX86ResultConstraint(*Result));
      else
        NewState = &Folded.addResult(Constraint::state());
    }
    Folded.MemRefs = Load->MemRefs;
    insertBefore(Compare, Folded);
    Compare.Results[0]->replaceAllUsesWith(*Flags);
    Load->Results[Load->Name->findSpec(OperandSpec::AntiDependencyState)->Index]
        ->replaceAllUsesWith(*NewState);
    removeOperation(Compare);
    removeOperation(*Load);
    return;
  }
}

void lindwurm::foldComparedLoads(MIFunction &F, const X86Target &Tgt) {
  for (Block *B : F.Blocks) {
    SmallVector<Operation *, 32> Operations(B->Operations.begin(),
                                            B->Operations.end());
    for (Operation *Op : Operations)
      if (Op->Parent == B && any_of(ComparedLoads, [&](const ComparedLoad &E) {
            return E.Compare == Op->Name->MCOpcode;
          }))
        foldComparedLoad(Tgt, *Op);
  }
}

bool lindwurm::isX86ConstantPoolLoad(const Operation &Op) {
  unsigned Bits;
  bool Scalar;
  return getPoolRead(Op, Bits, Scalar);
}

// The address that a load of an argument from its incoming stack slot reads,
// if it depends on the frame alone, with the access in bits; null for any
// other operation.
static const AddressMode *getArgumentRead(const Operation &Load,
                                          unsigned &Bits) {
  switch (Load.Name->MCOpcode) {
  case X86::MOVSSrm:
  case X86::VMOVSSrm:
    Bits = 32;
    break;
  case X86::MOV64rm:
  case X86::MOVSDrm:
  case X86::VMOVSDrm:
    Bits = 64;
    break;
  case X86::MOVUPSrm:
  case X86::VMOVUPSrm:
    Bits = 128;
    break;
  default:
    return nullptr;
  }
  if (Load.Operands.empty() || !all_of(Load.Operands, [](const Operand *O) {
        return isFrameReady(O->get());
      }))
    return nullptr;
  const AddressMode &Mode =
      Load.Props[Load.Name->findSpec(OperandSpec::Address)->Field].Address;
  if (!Mode.HasAddress || Mode.Address.Reloc != Relocation::StackAddress ||
      Mode.Address.Offset != 0 || Mode.Base != -1 || Mode.Index != -1 ||
      !Mode.Address.Object || !Mode.Address.Object->HasIncomingOffset)
    return nullptr;
  return &Mode;
}

// The bits that the memory form of Op reads in place of its operand Index,
// read alone; 0 where there is none or the operand reads a part of its value,
// but for LowPart, which admits a low part: it is at the start of the bytes.
static unsigned getMemoryFormBits(const X86Target &Tgt, const Operation &Op,
                                  unsigned Index, bool LowPart = false) {
  MemoryForm Form = getMemoryForm(Tgt, Op, Index);
  const Constraint &C = Op.Operands[Index]->C;
  if (!Form.Name || C.Kind != Constraint::RegClass || C.OuterClass != NoClass ||
      (C.SubReg && (!LowPart || C.SubReg == X86::sub_8bit_hi)))
    return 0;
  return Form.Bits;
}

Operation *lindwurm::foldX86Constant(const X86Target &Tgt, Operation &Op,
                                     unsigned Index, const Value &Constant,
                                     DenseMap<unsigned, unsigned> &Moved) {
  const Operation *Load = Constant.getDefiningOperation();
  if (!Load)
    return nullptr;
  unsigned Bits;
  bool Scalar;
  const AddressMode *Read = getPoolRead(*Load, Bits, Scalar);
  if (Read) {
    // Exactly the entry.
    if (getMemoryFormBits(Tgt, Op, Index) != Bits)
      return nullptr;
  } else {
    Read = getArgumentRead(*Load, Bits);
    if (!Read)
      return nullptr;
    // No more than the load reads; fewer bits are the low part.
    unsigned Form = getMemoryFormBits(Tgt, Op, Index, /*LowPart=*/true);
    if (!Form || Form > Bits)
      return nullptr;
  }
  Operation *Folded = foldX86Operand(Tgt, Op, Index, Read->Address,
                                     *Load->Operands[0]->get(), &Moved);
  if (Folded)
    Folded->MemRefs = Load->MemRefs;
  return Folded;
}

bool lindwurm::foldsX86Reload(const X86Target &Tgt, const Operation &Op,
                              unsigned Index) {
  const Value *V = Op.Operands[Index]->get();
  if (count_if(Op.Operands, [&](const Operand *O) { return O->get() == V; }) >
      1)
    return selfTestFold(Op.Name->MCOpcode);
  if (!getMemoryForm(Tgt, Op, Index).Name) {
    // An integer comparison reads its other operand from memory once its
    // operands are swapped, and so does a commutative operation, whose first
    // operand is tied.
    SmallVector<std::pair<unsigned, unsigned>, 2> Swaps;
    getX86Commutations(Op, Swaps);
    if (Swaps.empty())
      return false;
    auto [Index0, Index1] = Swaps[0];
    if (isX86IntegerComparison(Op.Name->MCOpcode))
      return Index == Index0 || Index == Index1;
    return Index == Index0 && isX86TiedCommutative(*Op.Name) &&
           getMemoryForm(Tgt, Op, Index1).Name;
  }
  const Constraint &C = Op.Operands[Index]->C;
  return C.Kind != Constraint::RegClass ||
         (C.SubReg != X86::sub_8bit_hi && C.OuterClass == NoClass);
}

bool lindwurm::foldsX86WholeRegister(const X86Target &Tgt,
                                     const OperationName &Name) {
  if (Name.MCOpcode == X86::TEST64rr)
    return true;
  if (foldKind(Name.MCOpcode) == FoldKind::None)
    return false;
  return any_of(explicitSources(Name), [&](const OperandSpec *Source) {
    return getMemoryForm(Tgt, Name, *Source).Bits == 64;
  });
}

// The load of its exact width and the register form of a commutative
// instruction that overwrites its register source and reads the other from
// memory.
static std::pair<unsigned, unsigned> unfoldCommutative(unsigned Opcode) {
#define X86_LINDWURM_UNFOLD(Name, Load)                                        \
  case X86::Name##rm:                                                          \
    return {X86::Load, X86::Name##rr};
  switch (Opcode) {
    X86_LINDWURM_UNFOLD(ADD32, MOV32rm)
    X86_LINDWURM_UNFOLD(ADD64, MOV64rm)
    X86_LINDWURM_UNFOLD(AND32, MOV32rm)
    X86_LINDWURM_UNFOLD(AND64, MOV64rm)
    X86_LINDWURM_UNFOLD(OR32, MOV32rm)
    X86_LINDWURM_UNFOLD(OR64, MOV64rm)
    X86_LINDWURM_UNFOLD(XOR32, MOV32rm)
    X86_LINDWURM_UNFOLD(XOR64, MOV64rm)
    X86_LINDWURM_UNFOLD(IMUL32, MOV32rm)
    X86_LINDWURM_UNFOLD(IMUL64, MOV64rm)
    X86_LINDWURM_UNFOLD(ADDSS, MOVSSrm_alt)
    X86_LINDWURM_UNFOLD(ADDSD, MOVSDrm_alt)
    X86_LINDWURM_UNFOLD(MULSS, MOVSSrm_alt)
    X86_LINDWURM_UNFOLD(MULSD, MOVSDrm_alt)
    X86_LINDWURM_UNFOLD(ADDPS, MOVAPSrm)
    X86_LINDWURM_UNFOLD(ADDPD, MOVAPDrm)
    X86_LINDWURM_UNFOLD(MULPS, MOVAPSrm)
    X86_LINDWURM_UNFOLD(MULPD, MOVAPDrm)
    X86_LINDWURM_UNFOLD(ANDPS, MOVAPSrm)
    X86_LINDWURM_UNFOLD(ANDPD, MOVAPDrm)
    X86_LINDWURM_UNFOLD(ORPS, MOVAPSrm)
    X86_LINDWURM_UNFOLD(ORPD, MOVAPDrm)
    X86_LINDWURM_UNFOLD(XORPS, MOVAPSrm)
    X86_LINDWURM_UNFOLD(XORPD, MOVAPDrm)
    X86_LINDWURM_UNFOLD(PADDB, MOVDQArm)
    X86_LINDWURM_UNFOLD(PADDW, MOVDQArm)
    X86_LINDWURM_UNFOLD(PADDD, MOVDQArm)
    X86_LINDWURM_UNFOLD(PADDQ, MOVDQArm)
    X86_LINDWURM_UNFOLD(PMULLW, MOVDQArm)
    X86_LINDWURM_UNFOLD(PMULUDQ, MOVDQArm)
    X86_LINDWURM_UNFOLD(PAND, MOVDQArm)
    X86_LINDWURM_UNFOLD(POR, MOVDQArm)
    X86_LINDWURM_UNFOLD(PXOR, MOVDQArm)
  default:
    return {};
  }
#undef X86_LINDWURM_UNFOLD
}

void lindwurm::unfoldX86TiedReads(MIFunction &F, const X86Target &Tgt) {
  std::optional<Liveness> Live;
  SmallVector<Operation *, 8> Unfold;
  SmallPtrSet<const Value *, 16> ReadLater;
  for (Block *B : F.Blocks) {
    ReadLater.clear();
    for (Operation *Op : reverse(B->Operations)) {
      if (unfoldCommutative(Op->Name->MCOpcode).first) {
        const Value *Tied = nullptr;
        for (const OperandSpec &Spec : Op->Name->Specs)
          if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
            Tied = Op->Operands[Spec.Index]->get();
        // The one reader in the block of the value is the last.
        if (Tied && !(Tied->getSingleUse() && Tied->getBlock() == B)) {
          if (!Live)
            Live.emplace(F);
          if (ReadLater.count(Tied) || Live->isLiveOut(*B, *Tied))
            Unfold.push_back(Op);
        }
      }
      for (const Operand *O : Op->Operands)
        ReadLater.insert(O->get());
    }
  }
  for (Operation *Op : Unfold) {
    auto [LoadOpcode, RegisterOpcode] = unfoldCommutative(Op->Name->MCOpcode);
    const OperationName &Name = *Op->Name;
    const AddressMode &Mode =
        Op->Props[Name.findSpec(OperandSpec::Address)->Field].Address;
    auto GetValue = [&](int Index) {
      return Index >= 0 ? Op->Operands[Index]->get() : nullptr;
    };
    Value *Other = nullptr;
    for (const OperandSpec &Spec : Name.Specs)
      if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
        Other = GetValue(Spec.Index);
    Operation &Load = buildX86Operation(
        Tgt, F, LoadOpcode, {},
        GetValue(Name.findSpec(OperandSpec::ReadState)->Index), &Mode,
        GetValue(Mode.Base), GetValue(Mode.Index));
    Operation &Compute =
        buildX86Operation(Tgt, F, RegisterOpcode, {Load.Results[1], Other});
    Load.MemRefs = Op->MemRefs;
    insertBefore(*Op, Load);
    insertBefore(*Op, Compute);
    // The state first, then what the register form has as well.
    Op->Results[0]->replaceAllUsesWith(*Load.Results[0]);
    for (unsigned I = 0, E = Compute.Results.size(); I != E; ++I)
      Op->Results[I + 1]->replaceAllUsesWith(*Compute.Results[I]);
    removeOperation(*Op);
  }
}

Operation *lindwurm::foldX86Lea(const X86Target &Tgt, Operation &Op,
                                unsigned Index, const ConstantAddress &Address,
                                Value &State, ArrayRef<unsigned> Dying,
                                bool FlagsLiveOn,
                                DenseMap<unsigned, unsigned> &Moved) {
  unsigned Add;
  switch (Op.Name->MCOpcode) {
  case X86::LEA64_32r:
    Add = X86::ADD32rm;
    break;
  case X86::LEA64r:
    Add = X86::ADD64rm;
    break;
  default:
    return nullptr;
  }
  const AddressMode &Lea =
      Op.Props[Op.Name->findSpec(OperandSpec::Address)->Field].Address;
  // The sum of two registers and nothing else.
  if (Op.Operands.size() != 2 || Op.Results.size() != 1 || Index > 1 ||
      !((Lea.Base == 0 && Lea.Index == 1) ||
        (Lea.Base == 1 && Lea.Index == 0)) ||
      Lea.Scale != 0 || Lea.Seg != Segment::None ||
      (Lea.HasAddress &&
       (Lea.Address.Offset != 0 || Lea.Address.Reloc != Relocation::Absolute ||
        Lea.Address.SymbolKind != ConstantAddress::NoSymbol)))
    return nullptr;
  // The addition overwrites the other register, which has to die here, and
  // the flags, which the address computation left alone.
  unsigned Other = 1 - Index;
  Value *Kept = Op.Operands[Other]->get();
  if (!is_contained(Dying, Other) || Kept == Op.Operands[Index]->get())
    return nullptr;
  unsigned Bytes = Add == X86::ADD64rm ? 8 : 4;
  if ((Address.Object && Bytes > Address.Object->Size) || FlagsLiveOn)
    return nullptr;
  AddressMode Mode;
  Mode.HasAddress = true;
  Mode.Address = Address;
  MIFunction &F = Op.getFunction();
  Operation &New = buildX86Operation(Tgt, F, Add, {Kept}, &State, &Mode);
  for (const OperandSpec &Spec : New.Name->Specs) {
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
      Moved[Other] = Spec.Index;
    // The sum keeps its identity.
    if (Spec.Kind != OperandSpec::WriteRegister || Spec.TiedTo < 0)
      continue;
    Value *Sum = Op.Results[0];
    Sum->Owner = &New;
    Sum->Number = Spec.Index;
    Sum->Type.TiedTo = Spec.TiedTo;
    New.Results[Spec.Index] = Sum;
  }
  insertBefore(Op, New);
  Op.Results.clear();
  removeOperation(Op);
  return &New;
}

Operation &lindwurm::foldX86Trap(Operation &Op, unsigned Index,
                                 StackObject &Slot,
                                 DenseMap<unsigned, unsigned> &Moved) {
  MIFunction &F = Op.getFunction();
  Operation &New = F.createOperation(*Op.Name);
  SmallVector<std::pair<unsigned, StackObject *>, 6> Kept(
      Op.Props[0].Slots.begin(), Op.Props[0].Slots.end());
  Kept.push_back({Index, &Slot});
  New.Props[0].Slots = F.copyArray<std::pair<unsigned, StackObject *>>(Kept);
  for (Operand *O : Op.Operands) {
    Value *V = O->get();
    if (O->Number == Index) {
      // The operand reads nothing; the slot is read in its place.
      Operation &Arbitrary = F.createOperation(GenericOp::Arbitrary);
      Arbitrary.Props[0].RegClass = X86::GR64RegClassID;
      V = &Arbitrary.addResult(Constraint::regClass(X86::GR64RegClassID));
      insertBefore(Op, Arbitrary);
    } else {
      Moved[O->Number] = O->Number;
    }
    New.addOperand(O->C, V);
  }
  for (Value *R : Op.Results) {
    R->Owner = &New;
    R->Number = New.Results.size();
    New.Results.push_back(F.Alloc, R);
  }
  insertBefore(Op, New);
  Op.Results.clear();
  removeOperation(Op);
  return New;
}

void X86Target::dumpReloadFolds(raw_ostream &OS) const {
  const MCInstrInfo &MII = getMCInstrInfo();
  for (unsigned Opcode = 1, E = MII.getNumOpcodes(); Opcode != E; ++Opcode) {
    if (foldKind(Opcode) == FoldKind::None)
      continue;
    const OperationName &Name = *getOperation(Opcode);
    for (const OperandSpec *Source : explicitSources(Name))
      if (MemoryForm Form = getMemoryForm(*this, Name, *Source); Form.Name)
        OS << Name.Name << ' ' << Form.Name->Name << ' ' << Form.Bits << '\n';
  }
}

bool lindwurm::isX86IntegerComparison(unsigned Opcode) {
  switch (Opcode) {
  case X86::CMP8rr:
  case X86::CMP16rr:
  case X86::CMP32rr:
  case X86::CMP64rr:
    return true;
  default:
    return false;
  }
}

StackObject *lindwurm::getX86SpillSlot(const Operation &Op) {
  const AddressMode &Mode =
      Op.Props[Op.Name->findSpec(OperandSpec::Address)->Field].Address;
  if (!Mode.HasAddress || Mode.Address.Reloc != Relocation::StackAddress ||
      Mode.Address.Offset != 0 || Mode.Base != -1 || Mode.Index != -1)
    return nullptr;
  StackObject *Slot = Mode.Address.Object;
  return Slot && !Slot->HasIncomingOffset ? Slot : nullptr;
}

// What a memory operand that reads Bits bits of constant memory alone reads:
// an entry of the pool, or the start of the incoming slot of an argument, of
// which fewer bits are the low part.
static bool getConstantKey(const AddressMode &Mode, unsigned Bits,
                           ConstantKey &Key) {
  if (!Mode.HasAddress || Mode.Base != -1 || Mode.Index != -1)
    return false;
  const ConstantAddress &Address = Mode.Address;
  Key = ConstantKey();
  if (Address.Reloc == Relocation::StackAddress) {
    Key.Slot = Address.Object;
    return Address.Object && Address.Object->HasIncomingOffset &&
           Address.Offset == 0;
  }
  Key.Symbol = Address.Symbol;
  Key.Offset = Address.Offset;
  Key.Size = Bits;
  return Address.Reloc == Relocation::RipRel;
}

bool lindwurm::getX86ConstantRead(const Operation &Op, ConstantKey &Key) {
  unsigned Bits;
  bool Scalar;
  const AddressMode *Mode = getPoolRead(Op, Bits, Scalar);
  if (!Mode)
    Mode = getArgumentRead(Op, Bits);
  return Mode && getConstantKey(*Mode, Bits, Key);
}

void lindwurm::getX86ReplacementOperands(
    const X86Target &Tgt, const OperationName &Original, const Operation &Op,
    std::vector<std::vector<OperandSource>> &Mappings) {
  const OperationName &Memory = *Op.Name;
  const OperandSpec *Address = Memory.findSpec(OperandSpec::Address);
  if (!Address)
    return;
  // The memory operand, which reads Bits bits.
  auto GetRead = [&](unsigned Bits, OperandSource &Read) {
    Read.Bits = Bits;
    Read.Slot = getX86SpillSlot(Op);
    Read.Kind =
        Read.Slot ? OperandSource::SlotRead : OperandSource::ConstantRead;
    return Read.Slot ||
           getConstantKey(Op.Props[Address->Field].Address, Bits, Read.Key);
  };
  auto Register = [](const OperandSpec &Spec) {
    OperandSource Source;
    Source.Kind = OperandSource::Operand;
    Source.Index = Spec.Index;
    return Source;
  };
  const RegisterTable &Regs = Tgt.getRegisters();
  unsigned OriginalOpcode = Original.MCOpcode, Opcode = Memory.MCOpcode;
  SmallVector<const OperandSpec *, 4> Sources = explicitSources(Original);
  SmallVector<const OperandSpec *, 4> MemorySources = explicitSources(Memory);
  OperandSource Read;

  // The two registers of the address computation, either of them from the
  // slot.
  if ((OriginalOpcode == X86::LEA64_32r && Opcode == X86::ADD32rm) ||
      (OriginalOpcode == X86::LEA64r && Opcode == X86::ADD64rm)) {
    if (!GetRead(Opcode == X86::ADD32rm ? 32 : 64, Read))
      return;
    OperandSource Kept = Register(*MemorySources[0]);
    Mappings.push_back({Read, Kept});
    Mappings.push_back({Kept, Read});
    return;
  }
  // Both operands of the test read the one value, which the comparison
  // with zero reads once.
  if (OriginalOpcode && selfTestFold(OriginalOpcode) == Opcode) {
    const Property &Zero =
        Op.Props[Memory.findSpec(OperandSpec::Immediate)->Field];
    if (!Zero.IsAddress && Zero.Int == 0 &&
        GetRead(Regs.getClassSizeInBits(Sources[0]->RegOrClass), Read))
      Mappings.push_back({Read, Read});
    return;
  }

  // With its sources swapped, MOVSD is a shuffle of the low half of the tied
  // source and the high half of the other.
  if (OriginalOpcode == X86::MOVSDrr && Opcode == X86::SHUFPDrmi) {
    if (Op.Props[Memory.findSpec(OperandSpec::Immediate)->Field].Int == 2 &&
        GetRead(128, Read))
      Mappings.push_back({Read, Register(*MemorySources[0])});
    return;
  }

  unsigned Count = 0;
  for (const OperandSpec &Spec : Original.Specs)
    if (isRead(Spec.Kind))
      Count = std::max(Count, unsigned(Spec.Index + 1));
  // An implicit register is read where the memory form reads it.
  std::vector<OperandSource> Implicit(Count);
  for (const OperandSpec &Spec : Original.Specs) {
    if (Spec.Kind != OperandSpec::ReadRegister || Spec.MCOperand >= 0)
      continue;
    for (const OperandSpec &Other : Memory.Specs)
      if (Other.Kind == OperandSpec::ReadRegister && Other.MCOperand < 0 &&
          Other.RegOrClass == Spec.RegOrClass &&
          Other.IsFixedReg == Spec.IsFixedReg)
        Implicit[Spec.Index] = Register(Other);
  }
  // Folded is read from memory, and the register sources of the memory form
  // read Others in their order.
  auto Add = [&](const OperandSpec &Folded,
                 ArrayRef<const OperandSpec *> Others) {
    if (Others.size() != MemorySources.size() ||
        !GetRead(Regs.getClassSizeInBits(Folded.RegOrClass), Read))
      return;
    std::vector<OperandSource> Mapping = Implicit;
    Mapping[Folded.Index] = Read;
    for (auto [From, To] : zip(Others, MemorySources))
      Mapping[From->Index] = Register(*To);
    Mappings.push_back(Mapping);
    // Allocation swaps the operands of a comparison whose readers have the
    // conditions for it, and a tied operand, to fold the other one.
    if (isX86IntegerComparison(OriginalOpcode)) {
      const OperandSpec *Flags =
          find_if(Memory.Specs, [](const OperandSpec &S) {
            return S.Kind == OperandSpec::WriteRegister && S.IsFixedReg &&
                   S.RegOrClass == X86::EFLAGS;
          });
      if (!swapX86ConditionsOfReaders(*Op.Results[Flags->Index],
                                      /*Apply=*/false))
        return;
    } else if (!isX86TiedCommutative(Original) &&
               // With the condition negated.
               OriginalOpcode != X86::CMOV32rr &&
               OriginalOpcode != X86::CMOV64rr) {
      return;
    }
    std::swap(Mapping[Sources[0]->Index], Mapping[Sources[1]->Index]);
    Mappings.push_back(Mapping);
  };

  if (foldKind(OriginalOpcode) != FoldKind::MultiplyAdd) {
    for (const OperandSpec *Folded : Sources) {
      if (getMemoryForm(Tgt, Original, *Folded).Name != &Memory)
        continue;
      SmallVector<const OperandSpec *, 4> Others(Sources);
      Others.erase(find(Others, Folded));
      Add(*Folded, Others);
    }
    return;
  }
  // Allocation may retie a multiply-add and exchange its factors before a
  // source goes to memory. The digits of a form number its sources: the
  // first two multiply and the third is added. Every memory form of the
  // instruction computes the same where its sources read those of the same
  // roles, the factors in either order.
  const MCInstrInfo &MII = Tgt.getMCInstrInfo();
  const X86InstrFMA3Group *Old =
      getFMA3Group(OriginalOpcode, MII.get(OriginalOpcode).TSFlags);
  const X86InstrFMA3Group *New = getFMA3Group(Opcode, MII.get(Opcode).TSFlags);
  if (!Old || !New || Sources.size() != 3)
    return;
  const X86FoldTableEntry *Last =
      lookupFoldTable(Old->get132Opcode(), Sources[2]->MCOperand);
  if (!Last || Last->DstOp != New->get132Opcode())
    return;
  static constexpr uint8_t Orders[3][3] = {{1, 3, 2}, {2, 1, 3}, {2, 3, 1}};
  auto Order = [](const X86InstrFMA3Group &Group, unsigned Form) {
    return Orders[Form == Group.get132Opcode()   ? 0
                  : Form == Group.get213Opcode() ? 1
                                                 : 2];
  };
  const uint8_t *OldOrder = Order(*Old, OriginalOpcode);
  const uint8_t *NewOrder = Order(*New, Opcode);
  for (bool Exchanged : {false, true}) {
    // The source of the original that each source of the memory form reads.
    unsigned Reads[4];
    Reads[NewOrder[0]] = OldOrder[Exchanged];
    Reads[NewOrder[1]] = OldOrder[!Exchanged];
    Reads[NewOrder[2]] = OldOrder[2];
    // An intrinsic form also copies the upper lanes of its first source.
    if (Old->isIntrinsic() && Reads[1] != 1)
      continue;
    Add(*Sources[Reads[3] - 1], {Sources[Reads[1] - 1], Sources[Reads[2] - 1]});
  }
}
