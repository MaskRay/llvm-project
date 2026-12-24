//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Code placement for x86, and its policy for common subexpressions.
//
// `cmp a, b` sets the flags `sub a, b` does, so a comparison next to a
// subtraction of the same operands and width need not be computed: its flag
// readers read the flags of the subtraction. Operands in the opposite order
// are fine as long as every flag reader tests a condition that has a
// counterpart for swapped operands, which it then gets: `a < b` becomes
// `b > a`. An instruction that computes the same with its two operands
// swapped is equal to one that has them the other way round.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86InstrFMA3Info.h"
#include "X86Lindwurm.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

// The subtraction whose flags Opcode sets, a subtraction or a comparison in
// register or immediate form; 0 for any other.
static unsigned subtractionOf(unsigned Opcode) {
  switch (Opcode) {
  case X86::SUB32rr:
  case X86::CMP32rr:
    return X86::SUB32rr;
  case X86::SUB32ri:
  case X86::CMP32ri:
    return X86::SUB32ri;
  case X86::SUB64rr:
  case X86::CMP64rr:
    return X86::SUB64rr;
  case X86::SUB64ri32:
  case X86::CMP64ri32:
    return X86::SUB64ri32;
  default:
    return 0;
  }
}

// Whether the instruction computes the same with its two register sources
// swapped and nothing else changed. Of two NaN operands floating-point
// addition and multiplication return the first, which LLVM leaves
// unspecified; minimum and maximum are not among these, as of a NaN or two
// zeros they return the second.
static bool isCommutative(unsigned Opcode) {
#define X86_LINDWURM_PACKED(Name)                                              \
  case X86::Name##rr:                                                          \
  case X86::V##Name##rr:                                                       \
  case X86::V##Name##Yrr:
#define X86_LINDWURM_SCALAR(Name)                                              \
  case X86::Name##rr:                                                          \
  case X86::V##Name##rr:
#define X86_LINDWURM_INTEGER(Name)                                             \
  case X86::Name##8rr:                                                         \
  case X86::Name##16rr:                                                        \
  case X86::Name##32rr:                                                        \
  case X86::Name##64rr:
  switch (Opcode) {
    X86_LINDWURM_INTEGER(ADD)
    X86_LINDWURM_INTEGER(AND)
    X86_LINDWURM_INTEGER(OR)
    X86_LINDWURM_INTEGER(XOR)
    X86_LINDWURM_INTEGER(TEST)
  case X86::IMUL16rr:
  case X86::IMUL32rr:
  case X86::IMUL64rr:
    X86_LINDWURM_SCALAR(ADDSS)
    X86_LINDWURM_SCALAR(ADDSD)
    X86_LINDWURM_SCALAR(MULSS)
    X86_LINDWURM_SCALAR(MULSD)
    X86_LINDWURM_PACKED(PADDB)
    X86_LINDWURM_PACKED(PADDW)
    X86_LINDWURM_PACKED(PADDD)
    X86_LINDWURM_PACKED(PADDQ)
    X86_LINDWURM_PACKED(PADDSB)
    X86_LINDWURM_PACKED(PADDSW)
    X86_LINDWURM_PACKED(PADDUSB)
    X86_LINDWURM_PACKED(PADDUSW)
    X86_LINDWURM_PACKED(PAND)
    X86_LINDWURM_PACKED(POR)
    X86_LINDWURM_PACKED(PXOR)
    X86_LINDWURM_PACKED(PMULLW)
    X86_LINDWURM_PACKED(PMULLD)
    X86_LINDWURM_PACKED(PMULHW)
    X86_LINDWURM_PACKED(PMULHUW)
    X86_LINDWURM_PACKED(PMULUDQ)
    X86_LINDWURM_PACKED(PMULDQ)
    X86_LINDWURM_PACKED(PMADDWD)
    X86_LINDWURM_PACKED(PAVGB)
    X86_LINDWURM_PACKED(PAVGW)
    X86_LINDWURM_PACKED(PSADBW)
    X86_LINDWURM_PACKED(PCMPEQB)
    X86_LINDWURM_PACKED(PCMPEQW)
    X86_LINDWURM_PACKED(PCMPEQD)
    X86_LINDWURM_PACKED(PCMPEQQ)
    X86_LINDWURM_PACKED(PMAXSB)
    X86_LINDWURM_PACKED(PMAXSW)
    X86_LINDWURM_PACKED(PMAXSD)
    X86_LINDWURM_PACKED(PMAXUB)
    X86_LINDWURM_PACKED(PMAXUW)
    X86_LINDWURM_PACKED(PMAXUD)
    X86_LINDWURM_PACKED(PMINSB)
    X86_LINDWURM_PACKED(PMINSW)
    X86_LINDWURM_PACKED(PMINSD)
    X86_LINDWURM_PACKED(PMINUB)
    X86_LINDWURM_PACKED(PMINUW)
    X86_LINDWURM_PACKED(PMINUD)
    X86_LINDWURM_PACKED(ADDPS)
    X86_LINDWURM_PACKED(ADDPD)
    X86_LINDWURM_PACKED(MULPS)
    X86_LINDWURM_PACKED(MULPD)
    X86_LINDWURM_PACKED(ANDPS)
    X86_LINDWURM_PACKED(ANDPD)
    X86_LINDWURM_PACKED(ORPS)
    X86_LINDWURM_PACKED(ORPD)
    X86_LINDWURM_PACKED(XORPS)
    X86_LINDWURM_PACKED(XORPD)
    return true;
  default:
    return false;
  }
#undef X86_LINDWURM_PACKED
#undef X86_LINDWURM_SCALAR
#undef X86_LINDWURM_INTEGER
}

// The condition that holds for the flags of a comparison with its operands
// swapped, `a < b` for `b > a`; false if there is none, as for the sign flag
// alone. Unordered stays unordered. This is not the negation.
static bool swapCondition(unsigned &CC) {
  static const uint8_t Pairs[][2] = {
      {0x2, 0x7},   {0x6, 0x3},   {0xC, 0xF},   {0xE, 0xD},
      {0x12, 0x37}, {0x16, 0x33}, {0x32, 0x17}, {0x36, 0x13},
  };
  for (auto &[A, B] : Pairs) {
    if (CC == A || CC == B) {
      CC = CC == A ? B : A;
      return true;
    }
  }
  switch (CC) {
  // Equality and orderedness.
  case 0x4:
  case 0x5:
  case 0x14:
  case 0x15:
  case 0x1A:
  case 0x1B:
  case 0x34:
  case 0x35:
    return true;
  default:
    return false;
  }
}

// Have every reader of Flags test the condition for swapped operands, if all
// of them can: each has to test a condition that has such a counterpart, and
// only a branch can test one that needs the parity flag besides.
bool lindwurm::swapX86ConditionsOfReaders(Value &Flags, bool Apply) {
  constexpr unsigned NeedsParity = 0x20;
  SmallVector<std::pair<unsigned *, unsigned>, 4> Swapped;
  for (Operand &Use : Flags.uses()) {
    Operation *Reader = Use.getOperation();
    unsigned *CC = Reader ? getTestedCondition(*Reader) : nullptr;
    if (!CC)
      return false;
    unsigned New = *CC;
    if (!swapCondition(New) ||
        (New & NeedsParity && Reader->Name->MCOpcode != X86::JCC_1))
      return false;
    Swapped.push_back({CC, New});
  }
  if (Apply)
    for (auto [CC, New] : Swapped)
      *CC = New;
  return true;
}

// A multiply-add of the plain scalar and packed forms: which of its sources
// it multiplies, 132, 213 or 231, and whether the last one is in memory.
static bool parseMultiplyAdd(StringRef Name, unsigned &Form, bool &Memory) {
  if (!Name.consume_front("VF"))
    return false;
  Name.consume_front("N");
  if (!Name.consume_front("MADD") && !Name.consume_front("MSUB"))
    return false;
  if (Name.size() < 6 || Name.take_front(3).getAsInteger(10, Form) ||
      (Form != 132 && Form != 213 && Form != 231))
    return false;
  Name = Name.drop_front(3);
  bool Packed = Name.consume_front("PS") || Name.consume_front("PD");
  if (!Packed && !Name.consume_front("SS") && !Name.consume_front("SD"))
    return false;
  if (!Name.consume_front("Z") && Packed)
    Name.consume_front("Y");
  Memory = Name == "m";
  return Memory || Name == "r";
}

bool lindwurm::isX86TiedCommutative(const OperationName &Name) {
  return isCommutative(Name.MCOpcode) && !Name.Name.starts_with("V");
}

void lindwurm::getX86Commutations(
    const Operation &Op,
    SmallVectorImpl<std::pair<unsigned, unsigned>> &Swaps) {
  unsigned Opcode = Op.Name->MCOpcode;
  if (!Opcode)
    return;
  SmallVector<unsigned, 3> Sources;
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
      Sources.push_back(Spec.Index);
  sort(Sources);
  StringRef Name = Op.Name->Name;
  unsigned Form;
  bool Memory;
  switch (Opcode) {
  case X86::CMP8rr:
  case X86::CMP16rr:
  case X86::CMP32rr:
  case X86::CMP64rr:
    // Only where every reader of the flags has a condition for swapped
    // operands.
    if (swapX86ConditionsOfReaders(*Op.Results.back(), /*Apply=*/false))
      Swaps.push_back({Sources[0], Sources[1]});
    return;
  // The condition is negated with the sources.
  case X86::CMOV16rr:
  case X86::CMOV32rr:
  case X86::CMOV64rr:
  // Swapped, it is a blend or a shuffle.
  case X86::MOVSDrr:
  // The mask is inverted with the sources.
  case X86::BLENDPDrri:
  case X86::BLENDPSrri:
  case X86::PBLENDWrri:
    Swaps.push_back({Sources[0], Sources[1]});
    return;
  default:
    break;
  }
  // The forms with a tie that allocation may move to the other source.
  if (isX86TiedCommutative(*Op.Name)) {
    Swaps.push_back({Sources[0], Sources[1]});
  } else if (parseMultiplyAdd(Name, Form, Memory)) {
    // The 213 form multiplies its first two sources, which may swap. With the
    // addend as the tied source it is the 231 form, as the 132 form with a
    // factor in memory is.
    if (Form == 213)
      Swaps.push_back({Sources[0], Sources[1]});
    if (Memory ? Form != 213 : Form != 132)
      Swaps.push_back({Sources[0], Sources.back()});
  }
}

bool lindwurm::isPlainX86Commutation(const Operation &Op, unsigned Index0,
                                     unsigned Index1) {
  switch (Op.Name->MCOpcode) {
  case X86::CMP8rr:
  case X86::CMP16rr:
  case X86::CMP32rr:
  case X86::CMP64rr:
  case X86::CMOV16rr:
  case X86::CMOV32rr:
  case X86::CMOV64rr:
  case X86::MOVSDrr:
  case X86::BLENDPDrri:
  case X86::BLENDPSrri:
  case X86::PBLENDWrri:
    return false;
  default:
    break;
  }
  unsigned Form;
  bool Memory;
  if (!parseMultiplyAdd(Op.Name->Name, Form, Memory))
    return true;
  SmallVector<unsigned, 3> Sources;
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
      Sources.push_back(Spec.Index);
  sort(Sources);
  return Form == 213 &&
         std::minmax(Index0, Index1) == std::minmax(Sources[0], Sources[1]);
}

void lindwurm::adjustX86Commutation(const X86Target &Tgt,
                                    const MCSubtargetInfo &STI, Operation &Op,
                                    unsigned Index0, unsigned Index1) {
  unsigned Opcode = Op.Name->MCOpcode;
  switch (Opcode) {
  case X86::CMP8rr:
  case X86::CMP16rr:
  case X86::CMP32rr:
  case X86::CMP64rr: {
    [[maybe_unused]] bool Swapped =
        swapX86ConditionsOfReaders(*Op.Results.back());
    assert(Swapped && "a reader of the flags without a swapped condition");
    return;
  }
  case X86::CMOV16rr:
  case X86::CMOV32rr:
  case X86::CMOV64rr:
    *getTestedCondition(Op) ^= X86Cond::Negated;
    // The probabilities follow the sources.
    for (unsigned I = 0, E = Op.Name->Fields.size(); I != E; ++I)
      if (SelectHints &Hints = Op.Props[I].Hints;
          Op.Name->Fields[I].Kind == PropertyKind::SelectHints &&
          Hints.HasProbabilities)
        std::swap(Hints.Probabilities[0], Hints.Probabilities[1]);
    return;
  case X86::MOVSDrr:
    // The low half of the tied source and the high half of the other.
    Op.Name = Tgt.getOperation(
        STI.hasFeature(X86::FeatureSSE41) ? X86::BLENDPDrri : X86::SHUFPDrri);
    Op.Props = new (Op.getFunction().Alloc) Property();
    Op.Props->Int = 2;
    return;
  case X86::BLENDPDrri:
    Op.Props->Int ^= 0x3;
    return;
  case X86::BLENDPSrri:
    Op.Props->Int ^= 0xf;
    return;
  case X86::PBLENDWrri:
    Op.Props->Int ^= 0xff;
    return;
  default:
    break;
  }
  unsigned Form;
  bool Memory;
  if (!parseMultiplyAdd(Op.Name->Name, Form, Memory))
    return;
  SmallVector<unsigned, 3> Sources;
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
      Sources.push_back(Spec.Index);
  sort(Sources);
  // The two factors of the 213 form swap as they are.
  if (Form == 213 &&
      std::minmax(Index0, Index1) == std::minmax(Sources[0], Sources[1]))
    return;
  // With the tied source exchanged for the last one, a 213 form in registers
  // is the 231 form and the other way round, as are the 132 and the 231 form
  // with a source in memory.
  const X86InstrFMA3Group &Group =
      *getFMA3Group(Opcode, Tgt.getMCInstrInfo().get(Opcode).TSFlags);
  unsigned Other = Form == 231
                       ? (Memory ? Group.get132Opcode() : Group.get213Opcode())
                       : Group.get231Opcode();
  Op.Name = Tgt.getOperation(Other);
}

static uint64_t resultClass(const Value &R) {
  if (R.Type.Kind != Constraint::RegClass)
    return 0;
  return 1 | R.Type.Class << 8 | uint64_t(R.Type.SubReg) << 32;
}

namespace {
class X86CSE : public CSEPolicy {
  enum KeyKind { Structural, Commutative, Subtraction };
  StructuralCSE Base;

  static bool getCommutativeKey(const Operation &Op, CSEKey &Key);

public:
  bool getKey(const Operation &Op, CSEKey &Key) const override;
  Operation *merge(Operation &Existing, Operation &New) override;
  Value *getMoved(const Value &V) const override;
};
} // namespace

Value *X86CSE::getMoved(const Value &V) const {
  const Operation *Def = V.getDefiningOperation();
  if (!Def || Def->Name->MCOpcode != X86::MOV32rr)
    return nullptr;
  Value &Source = *Def->Operands[0]->get();
  return Source.Type.SubReg == X86::sub_32bit ? &Source : nullptr;
}

// The two swappable sources as a set, each with the part of its value that it
// reads but without the tie, which belongs to the position.
bool X86CSE::getCommutativeKey(const Operation &Op, CSEKey &Key) {
  if (!Op.Name->Fields.empty() || any_of(Op.Operands, [](const Operand *O) {
        return O->C.Kind != Constraint::RegClass;
      }))
    return false;
  int Sources[2];
  unsigned NumSources = 0;
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0 &&
        NumSources != 2)
      Sources[NumSources++] = Spec.Index;
  assert(NumSources == 2);
  using Read = std::tuple<const Value *, unsigned, unsigned, unsigned>;
  auto ReadOf = [&](unsigned I) {
    const Operand &O = *Op.Operands[I];
    return Read(O.get(), O.C.Class, O.C.SubReg, O.C.OuterClass);
  };
  auto Add = [&](const Read &R) {
    Key.addPointer(std::get<0>(R));
    Key.add(std::get<1>(R) | uint64_t(std::get<2>(R)) << 16 |
            uint64_t(std::get<3>(R)) << 32);
  };
  Key.add(Commutative);
  Key.addPointer(Op.Name);
  Read First = ReadOf(Sources[0]), Second = ReadOf(Sources[1]);
  if (Second < First)
    std::swap(First, Second);
  Add(First);
  Add(Second);
  Key.add(Op.Operands.size());
  for (unsigned I = 0, E = Op.Operands.size(); I != E; ++I)
    if (int(I) != Sources[0] && int(I) != Sources[1])
      Add(ReadOf(I));
  return true;
}

bool X86CSE::getKey(const Operation &Op, CSEKey &Key) const {
  unsigned Opcode = Op.Name->MCOpcode;
  if (unsigned Sub = subtractionOf(Opcode)) {
    // The two registers as a set, so that `cmp b, a` finds `sub a, b`.
    Key.add(Subtraction);
    Key.add(Sub);
    const Value *First = Op.Operands[0]->get();
    if (Sub == X86::SUB32rr || Sub == X86::SUB64rr) {
      const Value *Second = Op.Operands[1]->get();
      if (std::less<const Value *>()(Second, First))
        std::swap(First, Second);
      Key.addPointer(First);
      Key.addPointer(Second);
      return true;
    }
    Key.addPointer(First);
    const OperandSpec *Spec = find_if(Op.Name->Specs, [](const OperandSpec &S) {
      return S.Kind == OperandSpec::Immediate;
    });
    const Property &Immediate = Op.Props[Spec->Field];
    Key.add(Immediate.Int);
    Key.add(Immediate.IsAddress);
    if (Immediate.IsAddress) {
      const ConstantAddress &Address = Immediate.Address.Address;
      Key.add(Address.Offset);
      Key.add(unsigned(Address.Reloc) | unsigned(Address.SymbolKind) << 8);
      Key.addString(Address.Symbol);
      Key.addPointer(Address.Object);
      Key.addPointer(Address.TableBlock);
    }
    return true;
  }
  if (Op.hasTrait(Trait::Terminator | Trait::Keep | Trait::Distinct))
    return false;
  if (!isCommutative(Opcode) || !getCommutativeKey(Op, Key)) {
    Key.add(Structural);
    Base.getKey(Op, Key);
  }
  // A result that serves as part of a wider register is no replacement for
  // one in a class of its own, as their readers read one class each.
  for (const Value *R : Op.Results)
    Key.add(resultClass(*R));
  return true;
}

Operation *X86CSE::merge(Operation &Existing, Operation &New) {
  if (!subtractionOf(Existing.Name->MCOpcode))
    return Base.merge(Existing, New);
  auto IsSub = [](const Operation &Op) {
    return subtractionOf(Op.Name->MCOpcode) == Op.Name->MCOpcode;
  };
  // The key made sure of the same two values.
  bool Swapped = Existing.Operands[0]->get() != New.Operands[0]->get();
  if (IsSub(Existing) && IsSub(New)) {
    // In the opposite order they compute different values.
    if (Swapped)
      return nullptr;
    replaceOperation(New, Existing);
    return &Existing;
  }
  // The subtraction survives if there is one, which it may only from the same
  // block where it came second; the other operation only has flags.
  Operation *Survivor = &Existing, *Dropped = &New;
  if (IsSub(New)) {
    if (New.Parent != Existing.Parent)
      return nullptr;
    std::swap(Survivor, Dropped);
  }
  Value &Flags = *Dropped->Results.back();
  if (Swapped && !swapX86ConditionsOfReaders(Flags))
    return nullptr;
  Flags.replaceAllUsesWith(*Survivor->Results.back());
  mergeMemRefs(*Survivor, *Dropped);
  removeOperation(*Dropped);
  return Survivor;
}

// Register sign extensions: what CSE offers again to the copies it declined
// to merge with before. Recomputing other operations where they are used
// costs no more than keeping the merged one in a register from the entry on.
static bool isSignExtension(const Operation &Op) {
  switch (Op.Name->MCOpcode) {
  case X86::MOVSX32rr8:
  case X86::MOVSX32rr16:
  case X86::MOVSX64rr8:
  case X86::MOVSX64rr16:
  case X86::MOVSX64rr32:
    return true;
  default:
    return false;
  }
}

// Division and square root, and a conversion or packed multiplication of a
// value it loads: ten cycles or more, which is worth overlapping with a call.
static bool isLongLatency(const Operation &Op) {
  if (Op.hasTrait(Trait::NoCode) || Op.Name->Namespace != OperationName::X86)
    return false;
  StringRef Name = Op.Name->Name;
  // A load, plain or with extension.
  if (Name.starts_with("MOV"))
    return false;
  Name.consume_front("V");
  for (StringRef Prefix : {"SQRTS", "SQRTP", "DIV", "IDIV"})
    if (Name.starts_with(Prefix))
      return true;
  return Op.hasTrait(Trait::MayLoad) &&
         (Name.starts_with("PMUL") || Name.starts_with("CVT"));
}

// The import clears the upper half of what need not have it clear, such as a
// block argument. Where that turned out to be the result of an instruction
// that does so itself, drop the move.
static void removeUpperHalfClears(MIFunction &F) {
  for (Block *B : F.Blocks) {
    SmallVector<Operation *, 8> Redundant;
    for (Operation *Op : B->Operations)
      if (Op->Name->MCOpcode == X86::MOV32rr &&
          clearsX86UpperHalf(*Op->Operands[0]->get()))
        Redundant.push_back(Op);
    for (Operation *Op : Redundant) {
      Op->Results[0]->replaceAllUsesWith(*Op->Operands[0]->get());
      removeOperation(*Op);
    }
  }
}

void lindwurm::placeOperations(MIFunction &F, const X86Target &Tgt) {
  X86CSE Policy;
  // EFLAGS cannot be saved across a block boundary.
  placeOperations(F, Tgt.getRegisters().getUnits(X86::EFLAGS), Policy,
                  isSignExtension, isLongLatency);
  removeUpperHalfClears(F);
  // What placement left next to its only reader.
  foldConstantLoads(F, Tgt);
  foldComparedLoads(F, Tgt);
}
