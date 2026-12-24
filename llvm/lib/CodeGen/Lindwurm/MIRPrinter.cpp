//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isIdentifierStart(char C) {
  return isAlpha(C) || C == '_' || C == '.';
}

// Name between quotes, with every byte but plain characters as `\HH`.
static std::string formatString(StringRef Data) {
  std::string Result = "\"";
  for (unsigned char C : Data) {
    if (C >= 0x20 && C < 0x7F && C != '"' && C != '\\') {
      Result += C;
    } else {
      Result += '\\';
      Result += hexdigit(C >> 4);
      Result += hexdigit(C & 15);
    }
  }
  return Result + '"';
}

std::string lindwurm::formatName(StringRef Name) {
  auto IsPlain = [](char C) {
    return isAlpha(C) || C == '-' || C == '$' || C == '.' || C == '_';
  };
  if (!Name.empty() && IsPlain(Name[0]) &&
      all_of(Name, [&](char C) { return IsPlain(C) || isDigit(C); }))
    return Name.str();
  return formatString(Name);
}

// Name between quotes unless it is an identifier of MIR's.
static std::string quoteName(StringRef Name) {
  if (!Name.empty() && isIdentifierStart(Name[0]) &&
      all_of(Name, [](char C) { return isIdentifierStart(C) || isDigit(C); }))
    return Name.str();
  return formatString(Name);
}

namespace {
class Printer {
  raw_ostream &OS;
  MIFunction &F;
  const Target &Tgt;
  const RegisterTable &Regs;

public:
  Printer(raw_ostream &OS, MIFunction &F)
      : OS(OS), F(F), Tgt(F.Tgt), Regs(Tgt.getRegisters()) {}

  void printFunction();
  void printOperation(const Operation &Op);

private:
  std::string slotName(StackObject &Slot) {
    return quoteName(F.getStackObjectName(Slot));
  }
  void printBlockName(const Block &B) {
    OS << '^';
    if (B.Name == "frame" || B.Name == "jump_tables")
      OS << formatString(B.Name);
    else
      OS << quoteName(B.Name);
  }
  void printSubReg(unsigned SubReg) {
    if (SubReg)
      OS << '<' << Regs.getSubRegIndexName(SubReg) << '>';
  }
  void printType(const Constraint &C);
  void printOperandConstraint(const Constraint &C);
  void printConstantAddress(const ConstantAddress &Address,
                            std::string &Result);
  std::string formatField(const PropertyField &Field, const Property &P);
  void printProperties(const Operation &Op);
  void printBlock(const Block &B, ArrayRef<Operation *> Operations);
  void printFrame();
};
} // namespace

void Printer::printType(const Constraint &C) {
  switch (C.Kind) {
  case Constraint::None:
    break;
  case Constraint::State:
    OS << ":state";
    break;
  case Constraint::FixedReg:
    OS << ":x." << Regs.getName(C.Reg);
    printSubReg(C.SubReg);
    if (C.EarlyClobber)
      OS << "<early_clobber>";
    break;
  case Constraint::RegClass:
    OS << ":x." << Regs.getClassName(C.Class);
    printSubReg(C.SubReg);
    if (C.EarlyClobber)
      OS << "<early_clobber>";
    if (C.Reg)
      OS << "[x." << Regs.getName(C.Reg) << ']';
    break;
  }
}

void Printer::printOperandConstraint(const Constraint &C) {
  switch (C.Kind) {
  case Constraint::None:
    break;
  case Constraint::State:
    OS << ":state";
    break;
  case Constraint::FixedReg:
    OS << ":x." << Regs.getName(C.Reg);
    printSubReg(C.SubReg);
    break;
  case Constraint::RegClass:
    OS << ":x." << Regs.getClassName(C.Class);
    printSubReg(C.SubReg);
    if (C.OuterClass != NoClass)
      OS << "<in x." << Regs.getClassName(C.OuterClass) << '>';
    break;
  }
}

static StringRef segmentName(Segment S) {
  switch (S) {
  case Segment::None:
    break;
  case Segment::FS:
    return "fs";
  case Segment::GS:
    return "gs";
  case Segment::SS:
    return "ss";
  }
  llvm_unreachable("no segment");
}

void Printer::printConstantAddress(const ConstantAddress &Address,
                                   std::string &Result) {
  bool ShowRelocation = Address.Reloc != Relocation::Absolute;
  switch (Address.SymbolKind) {
  case ConstantAddress::NoSymbol:
    break;
  case ConstantAddress::Global:
    Result += '@' + formatName(Address.Symbol);
    break;
  case ConstantAddress::Slot:
    // The name already says that this is a frame slot.
    Result += slotName(*Address.Object);
    ShowRelocation = Address.Reloc != Relocation::StackAddress;
    break;
  case ConstantAddress::JumpTable: {
    unsigned Number = 0;
    for (Block *B : F.Blocks) {
      if (B == Address.TableBlock)
        break;
      Number += B->Props.HasJumpTable;
    }
    Result += "jt(" + utostr(Number) + ")";
    break;
  }
  }
  if (ShowRelocation)
    Result += ("@" + relocationName(Address.Reloc)).str();
  if (Result.empty())
    Result = itostr(Address.Offset);
  else if (Address.Offset)
    Result += (Address.Offset > 0 ? " +" : " ") + itostr(Address.Offset);
}

static std::string formatProbabilities(ArrayRef<uint32_t> Probabilities) {
  std::string Result = "probabilities=(";
  raw_string_ostream OS(Result);
  ListSeparator LS;
  for (uint32_t Numerator : Probabilities)
    OS << LS << format_hex(Numerator, 10);
  OS << ')';
  return Result;
}

std::string Printer::formatField(const PropertyField &Field,
                                 const Property &P) {
  std::string Result;
  raw_string_ostream OS(Result);
  switch (Field.Kind) {
  case PropertyKind::IntOrConstantAddress:
    if (P.IsAddress) {
      printConstantAddress(P.Address.Address, Result);
      break;
    }
    if (P.Reg) {
      OS << F.Tgt.getRegisters().getName(P.Reg);
      break;
    }
    [[fallthrough]];
  case PropertyKind::Int:
    OS << P.Int;
    break;
  case PropertyKind::ConstantAddress:
    printConstantAddress(P.Address.Address, Result);
    break;
  case PropertyKind::Address: {
    const AddressMode &A = P.Address;
    if (A.HasAddress)
      printConstantAddress(A.Address, Result);
    if (A.Seg != Segment::None)
      Result = ("$x.segment." + segmentName(A.Seg) + ":" +
                (Result.empty() ? "0" : Result))
                   .str();
    if (A.Base < 0 && A.Index < 0) {
      if (Result.empty())
        Result = "()";
      break;
    }
    OS << '(';
    if (A.Base >= 0)
      OS << '#' << A.Base;
    if (A.Index >= 0) {
      OS << ",#" << A.Index;
      if (A.Scale)
        OS << ',' << (1u << A.Scale);
    }
    OS << ')';
    break;
  }
  case PropertyKind::ConditionCode:
    OS << "$x." << Tgt.getConditionCodeName(P.ConditionCode);
    break;
  case PropertyKind::Clobbers:
    P.Units.print(OS);
    break;
  case PropertyKind::RegClass:
    if (P.RegClass == NoClass)
      OS << "state";
    else
      OS << "x." << Regs.getClassName(P.RegClass);
    break;
  }
  return Result;
}

void Printer::printProperties(const Operation &Op) {
  SmallVector<std::string, 4> Parts;
  ArrayRef<PropertyField> Fields = Op.Name->Fields;
  for (unsigned I = 0, E = Fields.size(); I != E; ++I)
    Parts.push_back(formatField(Fields[I], Op.Props[I]));
  if (Op.hasTrait(Trait::Terminator) && Op.Parent) {
    const BlockProperties &Props = Op.Parent->Props;
    if (Props.HasProbabilities)
      Parts.push_back(formatProbabilities(Props.Probabilities));
  }
  if (!Parts.empty())
    OS << " [" << join(Parts, ", ") << ']';
}

void Printer::printOperation(const Operation &Op) {
  ListSeparator ResultSeparator;
  for (Value *Result : Op.Results) {
    OS << ResultSeparator;
    F.printValueName(OS, *Result);
    printType(Result->Type);
  }
  if (!Op.Results.empty())
    OS << " = ";
  OS << (Op.Name->Namespace == OperationName::Generic ? "g." : "x.")
     << Op.Name->Name;
  printProperties(Op);
  ListSeparator OperandSeparator;
  if (!Op.Operands.empty())
    OS << ' ';
  for (Operand *O : Op.Operands) {
    OS << OperandSeparator;
    if (!O->get()) {
      OS << "$INVALID_VALUE";
      continue;
    }
    F.printValueName(OS, *O->get());
    printOperandConstraint(O->C);
  }
}

void Printer::printBlock(const Block &B, ArrayRef<Operation *> Operations) {
  OS << "  ";
  printBlockName(B);
  if (!B.Arguments.empty()) {
    OS << '(';
    ListSeparator LS;
    for (Value *Argument : B.Arguments) {
      OS << LS;
      F.printValueName(OS, *Argument);
      printType(Argument->Type);
    }
    OS << ')';
  }
  if (B.Props.LandingPad)
    OS << " landing_pad";
  OS << ":\n";

  for (Operation *Op : Operations) {
    OS << "    ";
    printOperation(*Op);
    OS << '\n';
  }
  for (BlockEdge *Edge : B.Outs) {
    OS << "    > ";
    printBlockName(*Edge->Dest);
    const char *Separator = " ";
    for (Operand *O : Edge->Operands) {
      OS << Separator;
      Separator = ", ";
      if (O->get())
        F.printValueName(OS, *O->get());
      else
        OS << "$INVALID_VALUE";
    }
    OS << '\n';
  }
}

// Behind the blocks: a slot is named the first time something that refers to
// it prints.
void Printer::printFrame() {
  if (F.StackObjects.empty())
    return;
  OS << "  frame {\n";
  // Naming a slot appends to the list.
  for (unsigned I = 0; I != F.StackObjects.size(); ++I) {
    StackObject &Slot = *F.StackObjects[I];
    OS << "    " << slotName(Slot) << ": size=" << Slot.Size
       << ", align=" << Slot.Alignment;
    if (Slot.HasIncomingOffset)
      OS << ", incoming=" << Slot.IncomingOffset;
    if (Slot.HasOutgoingOffset)
      OS << ", outgoing=" << Slot.OutgoingOffset;
    OS << '\n';
  }
  OS << "  }\n";
}

static const std::pair<unsigned, StringLiteral> PropertyKeywords[] = {
    {FunctionProperty::Scheduled, "scheduled"},
    {FunctionProperty::RegistersAssigned, "registers_assigned"},
    {FunctionProperty::FramePointer, "frame_pointer"},
};

unsigned lindwurm::lookupFunctionProperty(StringRef Keyword) {
  for (auto &[Property, Name] : PropertyKeywords)
    if (Name == Keyword)
      return Property;
  return 0;
}

void Printer::printFunction() {
  std::vector<std::vector<Operation *>> Order = printedOperations(F);
  F.numberValues(Order);
  OS << "func @" << formatName(F.Name);
  for (auto &[Property, Keyword] : PropertyKeywords)
    if (F.hasProperty(Property))
      OS << ' ' << Keyword;
  OS << " {\n";
  for (unsigned I = 0, E = F.Blocks.size(); I != E; ++I)
    printBlock(*F.Blocks[I], Order[I]);
  printFrame();
  bool HasTables = false;
  unsigned Number = 0;
  for (Block *B : F.Blocks) {
    if (!B->Props.HasJumpTable)
      continue;
    if (!HasTables)
      OS << "  jump_tables {\n";
    HasTables = true;
    OS << "    " << Number++ << ": ";
    printBlockName(*B);
    for (unsigned Slot : B->Props.JumpTable)
      OS << ", " << Slot;
    OS << '\n';
  }
  if (HasTables)
    OS << "  }\n";
  OS << "}\n";
}

void lindwurm::printFunction(raw_ostream &OS, MIFunction &F) {
  Printer(OS, F).printFunction();
}

void lindwurm::printOperation(raw_ostream &OS, const Operation &Op) {
  Printer(OS, Op.getFunction()).printOperation(Op);
}
