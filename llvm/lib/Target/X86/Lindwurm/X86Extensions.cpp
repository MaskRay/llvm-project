//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What a register holds above the bits a value needs: where an instruction
// leaves those bits zero or copies of the sign bit of the value. A block
// argument has the facts that all its incoming values share.
//
// Register allocation asks for the block arguments of 32 bits whose register
// holds their sign beyond bit 31: something reads those whole, and a 32-bit
// copy, store or reload would clear the upper half.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/bit.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// Bits Bits to Width - 1 are zero, or with Sign copies of bit Bits - 1.
struct Extension {
  unsigned Bits;
  bool Sign;
  unsigned Width = 64;

  bool operator==(const Extension &RHS) const {
    return Bits == RHS.Bits && Sign == RHS.Sign && Width == RHS.Width;
  }
};
using Extensions = SmallVector<Extension, 2>;

class KnownExtensions {
  DenseMap<const Value *, Extensions> Cache;
  DenseSet<const Value *> Pending;

  Extensions ofBlockArgument(const Value &Argument);
  Extensions ofResult(const Value &Result);
  std::optional<unsigned> zeroBits(const Value *V, unsigned Width);
  std::optional<unsigned> leaZeroBits(const Operation &Op,
                                      const AddressMode &Mode, unsigned Width);

public:
  Extensions facts(const Value &V);
};
} // namespace

// The strongest fact that both A and B imply.
static std::optional<Extension> meetOne(const Extension &A,
                                        const Extension &B) {
  unsigned Width = std::min(A.Width, B.Width);
  unsigned Bits;
  bool Sign;
  if (A.Sign == B.Sign) {
    Bits = std::max(A.Bits, B.Bits);
    Sign = A.Sign;
  } else {
    const Extension &Zero = A.Sign ? B : A;
    const Extension &Signed = A.Sign ? A : B;
    Bits = std::max(Zero.Bits + 1, Signed.Bits);
    Sign = true;
  }
  if (Bits < Width)
    return Extension{Bits, Sign, Width};
  return std::nullopt;
}

// The facts of a value that is either A or B.
static Extensions meet(const Extensions &A, const Extensions &B) {
  Extensions Result;
  for (const Extension &FactA : A)
    for (const Extension &FactB : B)
      if (std::optional<Extension> Fact = meetOne(FactA, FactB))
        if (!is_contained(Result, *Fact))
          Result.push_back(*Fact);
  return Result;
}

Extensions KnownExtensions::facts(const Value &V) {
  auto Cached = Cache.find(&V);
  if (Cached != Cache.end())
    return Cached->second;
  // A cycle through block arguments: nothing is known.
  if (!Pending.insert(&V).second)
    return {};
  Extensions Result =
      V.getDefiningOperation() ? ofResult(V) : ofBlockArgument(V);
  Pending.erase(&V);
  Cache[&V] = Result;
  return Result;
}

Extensions KnownExtensions::ofBlockArgument(const Value &Argument) {
  const Block &B = *cast<Block>(Argument.Owner);
  Extensions Result;
  bool First = true;
  for (BlockEdge *Edge : B.Ins) {
    Value *Incoming = Edge->Operands[Argument.Number]->get();
    if (!Incoming)
      return {};
    Extensions Facts = facts(*Incoming);
    Result = First ? Facts : meet(Result, Facts);
    First = false;
    if (Result.empty())
      return {};
  }
  return Result;
}

// The fewest bits V is zero-extended from within Width, if any.
std::optional<unsigned> KnownExtensions::zeroBits(const Value *V,
                                                  unsigned Width) {
  if (!V || !V->getDefiningOperation())
    return std::nullopt;
  std::optional<unsigned> Bits;
  for (const Extension &Fact : facts(*V))
    if (!Fact.Sign && Fact.Width >= Width && (!Bits || Fact.Bits < *Bits))
      Bits = Fact.Bits;
  return Bits;
}

static unsigned bitLength(uint64_t V) { return 64 - countl_zero(V); }

// Below how many bits the sum of a LEA lies, where its terms are known to be
// zero-extended and its displacement is a small number that is not negative:
// each term is below two to the bits of the widest, and each further term can
// carry one bit more.
std::optional<unsigned> KnownExtensions::leaZeroBits(const Operation &Op,
                                                     const AddressMode &Mode,
                                                     unsigned Width) {
  if (Mode.Seg != Segment::None ||
      (Mode.HasAddress &&
       (Mode.Address.SymbolKind != ConstantAddress::NoSymbol ||
        Mode.Address.Offset < 0)))
    return std::nullopt;
  SmallVector<unsigned, 3> Terms;
  if (Mode.Base >= 0) {
    std::optional<unsigned> Bits =
        zeroBits(Op.Operands[Mode.Base]->get(), Width);
    if (!Bits)
      return std::nullopt;
    Terms.push_back(*Bits);
  }
  if (Mode.Index >= 0) {
    std::optional<unsigned> Bits =
        zeroBits(Op.Operands[Mode.Index]->get(), Width);
    if (!Bits)
      return std::nullopt;
    Terms.push_back(*Bits + Mode.Scale);
  }
  if (Mode.HasAddress && Mode.Address.Offset)
    Terms.push_back(bitLength(Mode.Address.Offset));
  if (Terms.empty())
    return std::nullopt;
  return *max_element(Terms) + Terms.size() - 1;
}

// The bits an extension reads, whether it extends with the sign, and the
// width it writes; false for any other opcode. Register says whether the
// source is a register.
static bool getExtension(unsigned Opcode, unsigned &Read, bool &Signed,
                         unsigned &Width, bool &Register) {
  switch (Opcode) {
#define EXTENSION(NAME, READ, SIGNED, WIDTH)                                   \
  case X86::NAME##rr##READ:                                                    \
  case X86::NAME##rm##READ:                                                    \
    Read = READ;                                                               \
    Signed = SIGNED;                                                           \
    Width = WIDTH;                                                             \
    Register = Opcode == X86::NAME##rr##READ;                                  \
    return true;
    EXTENSION(MOVZX32, 8, false, 64)
    EXTENSION(MOVZX32, 16, false, 64)
    EXTENSION(MOVSX32, 8, true, 32)
    EXTENSION(MOVSX32, 16, true, 32)
    EXTENSION(MOVSX64, 8, true, 64)
    EXTENSION(MOVSX64, 16, true, 64)
    EXTENSION(MOVSX64, 32, true, 64)
#undef EXTENSION
  default:
    return false;
  }
}

// The immediate of Op as a number; false if it is the address of a symbol.
static bool getImmediate(const Operation &Op, uint64_t &Immediate) {
  const Property &Source =
      Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field];
  if (Source.IsAddress)
    return false;
  Immediate = Source.Int;
  return true;
}

Extensions KnownExtensions::ofResult(const Value &Result) {
  const Operation &Op = *Result.getDefiningOperation();
  unsigned Opcode = Op.Name->Namespace == OperationName::X86
                        ? Op.Name->MCOpcode
                        : unsigned(X86::INSTRUCTION_LIST_END);
  Extensions Facts;
  // Any write to a 32-bit register clears bits 32 to 63.
  if (Result.Type.isRegister() && Result.Type.SubReg == X86::sub_32bit)
    Facts.push_back({32, false});
  auto IsResult = [&](int Index) {
    return Op.Results[Index < 0 ? Op.Results.size() + Index : Index] == &Result;
  };
  auto Source = [&](unsigned Index) -> const Value * {
    return Op.Operands[Index]->get();
  };
  unsigned Read, Width;
  bool Signed, Register;
  uint64_t Immediate;
  if (getExtension(Opcode, Read, Signed, Width, Register)) {
    Facts.push_back({Read, Signed, Width});
    if (!Register)
      return Facts;
    // A fact within the bits read survives the extension.
    if (const Value *Operand0 = Source(0))
      for (const Extension &Fact : facts(*Operand0))
        if (Fact.Bits < Read && Fact.Width >= Read &&
            (Fact.Sign == Signed || (Signed && !Fact.Sign)))
          Facts.push_back({Fact.Bits, Fact.Sign, Width});
    return Facts;
  }
  switch (Opcode) {
  case X86::MOVZX32rr8_NOREX:
    // It can read a high byte: eight bits, whatever is known of the low byte
    // of the source.
    Facts.push_back({8, false});
    break;
  case X86::SETCCr:
    Facts.push_back({1, false, 8});
    break;
  case X86::AND32rr:
  case X86::AND64rr:
  case X86::OR32rr:
  case X86::OR64rr:
  case X86::XOR32rr:
  case X86::XOR64rr: {
    if (!IsResult(0))
      break;
    bool Conjunction = Opcode == X86::AND32rr || Opcode == X86::AND64rr;
    Width = Opcode == X86::AND32rr || Opcode == X86::OR32rr ||
                    Opcode == X86::XOR32rr
                ? 32
                : 64;
    std::optional<unsigned> First = zeroBits(Source(0), Width);
    std::optional<unsigned> Second = zeroBits(Source(1), Width);
    // A conjunction is zero where either source is, the others where both.
    if (Conjunction && (First || Second))
      Facts.push_back(
          {std::min(First.value_or(64), Second.value_or(64)), false});
    else if (!Conjunction && First && Second)
      Facts.push_back({std::max(*First, *Second), false});
    break;
  }
  case X86::BEXTR64rr:
  case X86::BEXTR64rm: {
    if (!IsResult(-2))
      break;
    // The control has a start and a length byte.
    const Operation *Control = Source(1)->getDefiningOperation();
    if (!Control || Control->Name->Namespace != OperationName::X86)
      break;
    unsigned ControlOpcode = Control->Name->MCOpcode;
    if ((ControlOpcode == X86::MOV32ri || ControlOpcode == X86::MOV64ri32 ||
         ControlOpcode == X86::MOV64ri) &&
        getImmediate(*Control, Immediate)) {
      unsigned Start = Immediate & 255;
      unsigned Length = (Immediate >> 8) & 255;
      unsigned Bits = Start < 64 ? std::min(Length, 64 - Start) : 0;
      if (Bits < 64)
        Facts.push_back({Bits, false});
    }
    break;
  }
  case X86::MOV32ri:
  case X86::MOV64ri32:
  case X86::MOV64ri: {
    if (!getImmediate(Op, Immediate))
      break;
    // A constant is extended from as few bits as it needs.
    Width = Opcode == X86::MOV32ri ? 32 : 64;
    uint64_t Mask = Width == 32 ? 0xFFFFFFFF : ~uint64_t(0);
    Immediate &= Mask;
    if (Immediate < uint64_t(1) << (Width - 1))
      Facts.push_back({bitLength(Immediate), false});
    else
      Facts.push_back({bitLength(~Immediate & Mask) + 1, true, Width});
    break;
  }
  case X86::AND32ri:
  case X86::AND64ri32:
    if (IsResult(0) && getImmediate(Op, Immediate)) {
      if (Opcode == X86::AND32ri)
        Immediate &= 0xFFFFFFFF;
      if (Opcode == X86::AND32ri || Immediate < uint64_t(1) << 31)
        Facts.push_back({bitLength(Immediate), false});
    }
    break;
  case X86::IMUL32rr:
  case X86::IMUL32rri:
  case X86::ADD32rr:
  case X86::ADD32ri: {
    if (!IsResult(0))
      break;
    // A product fits in the sum of the widths of its factors; a sum needs at
    // most one bit more than its widest input.
    std::optional<unsigned> Left = zeroBits(Source(0), 32);
    std::optional<unsigned> Right;
    if (Opcode == X86::IMUL32rri || Opcode == X86::ADD32ri) {
      if (getImmediate(Op, Immediate))
        Right = bitLength(Immediate & 0xFFFFFFFF);
    } else {
      Right = zeroBits(Source(1), 32);
    }
    if (Left && Right) {
      bool Product = Opcode == X86::IMUL32rr || Opcode == X86::IMUL32rri;
      unsigned Bits = Product ? *Left + *Right : std::max(*Left, *Right) + 1;
      if (Bits < 32)
        Facts.push_back({Bits, false});
    }
    break;
  }
  case X86::SHR32ri:
  case X86::SHR64ri: {
    if (!IsResult(0) || !getImmediate(Op, Immediate))
      break;
    Width = Opcode == X86::SHR32ri ? 32 : 64;
    unsigned Count = Immediate % Width;
    // The shift clears the bits it shifts in and moves a zero extension of
    // its operand down.
    std::optional<unsigned> Bits = zeroBits(Source(0), Width);
    if (Bits)
      Bits = *Bits > Count ? *Bits - Count : 0;
    if (Count && (!Bits || *Bits > Width - Count))
      Bits = Width - Count;
    if (Bits && *Bits < Width)
      Facts.push_back({*Bits, false});
    break;
  }
  case X86::SHL32ri:
  case X86::SHL64ri: {
    if (!IsResult(0) || !getImmediate(Op, Immediate))
      break;
    Width = Opcode == X86::SHL32ri ? 32 : 64;
    unsigned Count = Immediate % Width;
    std::optional<unsigned> Bits = zeroBits(Source(0), Width);
    if (Bits && *Bits + Count < Width)
      Facts.push_back({*Bits + Count, false});
    break;
  }
  case X86::LEA64_32r:
  case X86::LEA64r: {
    Width = Opcode == X86::LEA64_32r ? 32 : 64;
    const AddressMode &Mode =
        Op.Props[Op.Name->findSpec(OperandSpec::Address)->Field].Address;
    std::optional<unsigned> Bits = leaZeroBits(Op, Mode, Width);
    if (Bits && *Bits < Width)
      Facts.push_back({*Bits, false});
    break;
  }
  case X86::CRC32r64r8:
  case X86::CRC32r64m8:
  case X86::CRC32r64r64:
  case X86::CRC32r64m64:
    // The 32-bit CRC in 64 bits.
    if (IsResult(-1))
      Facts.push_back({32, false});
    break;
  // One bit per lane.
  case X86::MOVMSKPDrr:
  case X86::VMOVMSKPDrr:
    Facts.push_back({2, false});
    break;
  case X86::MOVMSKPSrr:
  case X86::VMOVMSKPSrr:
  case X86::VMOVMSKPDYrr:
    Facts.push_back({4, false});
    break;
  case X86::VMOVMSKPSYrr:
    Facts.push_back({8, false});
    break;
  case X86::PMOVMSKBrr:
  case X86::VPMOVMSKBrr:
    Facts.push_back({16, false});
    break;
  case X86::PEXTRBrri:
  case X86::VPEXTRBrri:
    Facts.push_back({8, false});
    break;
  case X86::PEXTRWrri:
  case X86::VPEXTRWrri:
    Facts.push_back({16, false});
    break;
  case X86::SAR32ri:
  case X86::SAR64ri:
    if (IsResult(0) && getImmediate(Op, Immediate)) {
      Width = Opcode == X86::SAR32ri ? 32 : 64;
      if (unsigned Count = Immediate % Width)
        Facts.push_back({Width - Count, true, Width});
    }
    break;
  default:
    break;
  }
  return Facts;
}

void lindwurm::widenSignExtendedX86Arguments(MIFunction &F) {
  KnownExtensions Known;
  for (Block *B : F.Blocks)
    for (Value *Argument : B->Arguments) {
      Constraint &Type = Argument->Type;
      if (Type.Kind != Constraint::RegClass)
        continue;
      switch (Type.SubReg) {
      case X86::sub_8bit:
      case X86::sub_8bit_hi:
      case X86::sub_16bit:
      case X86::sub_32bit:
        break;
      default:
        continue;
      }
      if (any_of(Known.facts(*Argument), [](const Extension &Fact) {
            return Fact.Sign && Fact.Bits <= 32 && 32 < Fact.Width;
          }))
        Type.SubReg = 0;
    }
}

void lindwurm::dumpX86Extensions(MIFunction &F, raw_ostream &OS) {
  F.numberValues(printedOperations(F));
  KnownExtensions Known;
  OS << "func @" << F.Name << '\n';
  auto Print = [&](const Value &V) {
    if (!V.Type.isRegister())
      return;
    OS << "  ";
    F.printValueName(OS, V);
    OS << ':';
    for (const Extension &Fact : Known.facts(V))
      OS << ' ' << (Fact.Sign ? "sign" : "zero") << '@' << Fact.Bits << '/'
         << Fact.Width;
    OS << '\n';
  };
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      Print(*Argument);
    for (Operation *Op : B->Operations)
      for (Value *Result : Op->Results)
        Print(*Result);
  }
}
