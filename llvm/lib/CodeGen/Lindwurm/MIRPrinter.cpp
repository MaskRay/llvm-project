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
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isIdentifierStart(char C) {
  return isAlpha(C) || C == '_' || C == '.';
}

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

std::string lindwurm::quoteString(StringRef Name) {
  std::string Result = "\"";
  for (char C : Name) {
    switch (C) {
    case '\\':
      Result += "\\\\";
      break;
    case '"':
      Result += "\\\"";
      break;
    case '\n':
      Result += "\\n";
      break;
    case '\r':
      Result += "\\r";
      break;
    case '\t':
      Result += "\\t";
      break;
    default:
      Result += C;
    }
  }
  return Result + '"';
}

std::string lindwurm::quoteName(StringRef Name) {
  if (!Name.empty() && isIdentifierStart(Name[0]) &&
      all_of(Name, [](char C) { return isIdentifierStart(C) || isDigit(C); }))
    return Name.str();
  return quoteString(Name);
}

namespace {
class Printer {
  raw_ostream &OS;
  MIFunction &F;
  const Target &Tgt;
  const RegisterTable &Regs;

public:
  Printer(raw_ostream &OS, MIFunction &F)
      : OS(OS), F(F), Tgt(F.Module->Tgt), Regs(Tgt.getRegisters()) {}

  void printFunction();
  void printOperation(const Operation &Op);

private:
  std::string slotName(StackObject &Slot) {
    StringRef Name = F.getStackObjectName(Slot);
    if (all_of(Name, [](unsigned char C) { return C < 0x80; }))
      return quoteName(Name);
    return formatString(Name);
  }
  void printBlockName(const Block &B) {
    OS << '^';
    if (B.Name == "frame" || B.Name == "jump_tables")
      OS << quoteString(B.Name);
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
  case Constraint::StackContents:
    OS << ":contents(" << slotName(*C.Slot) << ')';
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
  case Constraint::StackContents:
    OS << ":contents(" << slotName(*C.Slot) << ')';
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
    [[fallthrough]];
  case PropertyKind::Int:
    if (P.IntIsUnsigned)
      OS << uint64_t(P.Int);
    else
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
  case PropertyKind::String:
    OS << quoteString(P.String);
    break;
  case PropertyKind::SelectHints: {
    ListSeparator LS;
    if (P.Hints.HasProbabilities) {
      OS << LS << formatProbabilities(P.Hints.Probabilities);
      if (P.Hints.Profiled)
        OS << LS << "profiled=true";
    }
    if (P.Hints.Unpredictable)
      OS << LS << "unpredictable=true";
    break;
  }
  case PropertyKind::KeptSlots: {
    ListSeparator LS;
    for (auto &[Position, Slot] : P.Slots)
      OS << LS << Position << ": " << slotName(*Slot);
    break;
  }
  case PropertyKind::AsmOperands: {
    OS << '(';
    ListSeparator LS;
    for (StringRef Entry : P.AsmOperands)
      OS << LS << quoteString(Entry);
    OS << ')';
    if (P.AsmTies.empty())
      break;
    OS << ", ties=(";
    ListSeparator TieSeparator;
    for (auto &[Operand, Result] : P.AsmTies)
      OS << TieSeparator << Operand << ": " << Result;
    OS << ')';
    break;
  }
  case PropertyKind::IntelDialect:
    if (P.Flag)
      OS << "intel";
    break;
  }
  return Result;
}

void Printer::printProperties(const Operation &Op) {
  SmallVector<std::string, 4> Parts;
  ArrayRef<PropertyField> Fields = Op.Name->Fields;
  for (unsigned I = 0, E = Fields.size(); I != E; ++I) {
    std::string Part = formatField(Fields[I], Op.Props[I]);
    // Hints and kept slots are written only when there are any.
    if (!Part.empty())
      Parts.push_back(std::move(Part));
  }
  if (Op.hasTrait(Trait::Terminator) && Op.Parent) {
    const BlockProperties &Props = Op.Parent->Props;
    if (Props.HasProbabilities) {
      Parts.push_back(formatProbabilities(Props.Probabilities));
      if (Props.ProfiledProbabilities)
        Parts.back() += ", profiled=true";
    }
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
  const BlockProperties &Props = B.Props;
  if (Props.Alignment != 1)
    OS << " align=" << Props.Alignment;
  if (Props.LineRun)
    OS << " line_run=" << Props.LineRun;
  if (Props.LandingPad) {
    OS << " landing_pad";
    if (const LandingPadActions *Actions = Props.Actions) {
      OS << '(';
      ListSeparator LS;
      auto TypeInfo = [](StringRef Name) {
        return Name.data() ? "@" + formatName(Name) : "null";
      };
      if (Actions->Cleanup)
        OS << LS << "cleanup";
      for (const LandingPadClause &Clause : Actions->Clauses) {
        OS << LS;
        if (!Clause.IsFilter) {
          OS << "catch " << TypeInfo(Clause.TypeInfos[0]);
          continue;
        }
        OS << "filter [";
        ListSeparator InfoSeparator;
        for (StringRef Info : Clause.TypeInfos)
          OS << InfoSeparator << TypeInfo(Info);
        OS << ']';
      }
      OS << ')';
    }
  }
  if (Props.NoEdgeHoist)
    OS << " no_edge_hoist";
  if (Props.AbnormalEntry)
    OS << " abnormal_entry";
  if (Props.HasBlockAddress)
    OS << " block_address=" << quoteString(Props.BlockAddress);
  if (Props.HasIrrLoopWeight)
    OS << " irr_loop_weight=" << Props.IrrLoopWeight;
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
  if (F.StackObjects.empty() && !F.FrameSize)
    return;
  OS << "  frame {\n";
  // Naming a slot appends to the list.
  for (unsigned I = 0; I != F.StackObjects.size(); ++I) {
    StackObject &Slot = *F.StackObjects[I];
    OS << "    " << slotName(Slot) << ": size=" << Slot.Size
       << ", align=" << Slot.Alignment;
    if (Slot.DoesNotEscape)
      OS << ", does_not_escape=true";
    if (Slot.LifetimeScoped)
      OS << ", lifetime_scoped=true";
    if (Slot.Model != StackModel::Opaque)
      OS << ", model="
         << (Slot.Model == StackModel::DirectAccesses ? "direct" : "ssa");
    if (Slot.HasIncomingOffset)
      OS << ", incoming=" << Slot.IncomingOffset;
    if (Slot.HasOutgoingOffset)
      OS << ", outgoing=" << Slot.OutgoingOffset;
    if (Slot.HasOffset)
      OS << ", offset=" << Slot.Offset;
    if (Slot.Pushed)
      OS << ", pushed=$x." << Regs.getName(Slot.Pushed);
    if (Slot.PushedStore)
      OS << ", pushed_store=true";
    if (Slot.Protector)
      OS << ", protector=true";
    OS << '\n';
  }
  if (F.FrameSize)
    OS << "    size=" << F.FrameSize << '\n';
  OS << "  }\n";
}

static const std::pair<unsigned, StringLiteral> PropertyKeywords[] = {
    {FunctionProperty::Scheduled, "scheduled"},
    {FunctionProperty::RegistersAssigned, "registers_assigned"},
    {FunctionProperty::FrameLayouted, "frame_layouted"},
    {FunctionProperty::FrameLowered, "frame_lowered"},
    {FunctionProperty::BlocksLayouted, "blocks_layouted"},
    {FunctionProperty::DynamicStack, "dynamic_stack"},
    {FunctionProperty::FrameAddressTaken, "frame_address_taken"},
    {FunctionProperty::Profiled, "profiled"},
    {FunctionProperty::HotEntry, "hot_entry"},
    {FunctionProperty::Cold, "cold"},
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
  if (F.HasSectionPrefix)
    OS << "  section_prefix " << formatString(F.SectionPrefix) << '\n';
  if (F.HasProfile)
    OS << "  profile entry=" << F.ProfileEntry << " cold=" << F.ProfileCold
       << '\n';
  if (!F.Attributes.empty())
    OS << "  attributes " << F.Attributes << '\n';
  if (!F.Personality.empty())
    OS << "  personality " << F.Personality << '\n';
  if (F.HasTypeInfos) {
    OS << "  type_infos [";
    ListSeparator LS;
    for (StringRef Info : F.TypeInfos)
      OS << LS << (Info.data() ? "@" + formatName(Info) : "null");
    OS << "]\n";
  }
  if (!F.Debug.empty())
    OS << "  debug " << F.Debug << '\n';
  if (!F.BlockAddresses.empty()) {
    OS << "  block_addresses [";
    ListSeparator LS;
    for (StringRef Label : F.BlockAddresses)
      OS << LS << quoteString(Label);
    OS << "]\n";
  }
  if (F.HasConstantPool)
    OS << "  constant_pool {\n" << F.ConstantPool << "  }\n";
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

// Call Visit with the name of each global that the LLVM text Text mentions.
static void forEachGlobalName(StringRef Text,
                              function_ref<void(StringRef)> Visit) {
  auto IsNameChar = [](char C) {
    return isAlnum(C) || C == '-' || C == '$' || C == '.' || C == '_';
  };
  std::string Unescaped;
  while (!Text.empty()) {
    char C = Text.front();
    Text = Text.drop_front();
    if (C != '@' && C != '"')
      continue;
    bool IsName = C == '@';
    if (IsName && !Text.consume_front("\"")) {
      StringRef Name = Text.take_while(IsNameChar);
      Visit(Name);
      Text = Text.drop_front(Name.size());
      continue;
    }
    // A quoted name, or a string to skip; `\HH` is a byte.
    Unescaped.clear();
    while (!Text.empty() && Text.front() != '"') {
      if (Text.size() >= 3 && Text.front() == '\\' && isHexDigit(Text[1]) &&
          isHexDigit(Text[2])) {
        Unescaped += char(hexDigitValue(Text[1]) * 16 + hexDigitValue(Text[2]));
        Text = Text.drop_front(3);
      } else {
        Unescaped += Text.front();
        Text = Text.drop_front();
      }
    }
    Text = Text.drop_front(std::min<size_t>(1, Text.size()));
    if (IsName)
      Visit(Unescaped);
  }
}

// The part of the module's data that its functions need: the lines of the
// globals they refer to, and of those that the initializers and declarations
// of these refer to in turn, with every line that defines no global.
static std::string referencedData(const MIModule &M) {
  struct Global {
    StringRef Line;
    std::string Name;
    bool Needed = false;
  };
  if (M.Data.empty())
    return std::string();
  std::vector<Global> Lines;
  StringMap<unsigned> LineOfGlobal;
  bool HasModuleAsm = false;
  for (StringRef Line : split(StringRef(M.Data).rtrim('\n'), '\n')) {
    Global &G = Lines.emplace_back();
    G.Line = Line;
    HasModuleAsm |= Line.starts_with("module asm");
    // `@name = ...` or `declare ... @name(...)`.
    bool Defines = Line.starts_with("@") || Line.starts_with("declare ");
    if (!Defines)
      continue;
    bool First = true;
    forEachGlobalName(Line, [&](StringRef Name) {
      if (First)
        G.Name = Name.str();
      First = false;
    });
    LineOfGlobal[G.Name] = Lines.size() - 1;
  }

  SmallVector<unsigned, 16> Worklist;
  auto Need = [&](StringRef Name) {
    auto It = LineOfGlobal.find(Name);
    if (It != LineOfGlobal.end() && !Lines[It->second].Needed) {
      Lines[It->second].Needed = true;
      Worklist.push_back(It->second);
    }
  };
  for (const std::string &Name : M.Addrsig)
    Need(Name);
  for (auto &F : M.Functions) {
    Need(F->Name);
    forEachGlobalName(F->Personality, Need);
    for (StringRef Info : F->TypeInfos)
      Need(Info);
    // The symbols that the names of new constant pool entries step around.
    std::string PoolPrefix = "const." + F->Name + ".";
    for (Global &G : Lines)
      if (StringRef(G.Name).starts_with(PoolPrefix))
        Need(G.Name);
    for (Block *B : F->Blocks) {
      if (const LandingPadActions *Actions = B->Props.Actions)
        for (const LandingPadClause &Clause : Actions->Clauses)
          for (StringRef Info : Clause.TypeInfos)
            Need(Info);
      for (Operation *Op : B->Operations)
        for (unsigned I = 0, E = Op->Name->Fields.size(); I != E; ++I) {
          const ConstantAddress &Address = Op->Props[I].Address.Address;
          if (Address.SymbolKind == ConstantAddress::Global)
            Need(Address.Symbol);
          // `s4:64:symbol`
          for (StringRef Entry : Op->Props[I].AsmOperands)
            if (Entry.consume_front("s"))
              Need(Entry.split(':').second.split(':').second);
        }
    }
  }
  while (!Worklist.empty()) {
    const Global &G = Lines[Worklist.pop_back_val()];
    forEachGlobalName(G.Line, Need);
  }

  std::string Result;
  for (const Global &G : Lines) {
    // Assembler text can name any symbol.
    if (!G.Name.empty() && !G.Needed && !HasModuleAsm)
      continue;
    Result += G.Line;
    Result += '\n';
  }
  return Result;
}

void lindwurm::printModule(raw_ostream &OS, MIModule &M) {
  OS << "target triple = " << quoteString(M.Triple) << '\n';
  OS << "target datalayout = " << quoteString(M.DataLayout) << '\n';
  if (M.HasAddrsig) {
    OS << "addrsig [";
    ListSeparator LS;
    for (const std::string &Name : M.Addrsig)
      OS << LS << formatString(Name);
    OS << "]\n";
  }
  std::string Data = referencedData(M);
  if (!Data.empty())
    OS << "data {\n" << Data << "}\n";

  // A file imports the dialects it uses. Registers are the x86 dialect's.
  bool UsesGeneric = false, UsesX86 = false;
  auto UsesRegister = [](const Constraint &Type) {
    return Type.Kind == Constraint::FixedReg ||
           (Type.Kind == Constraint::RegClass && Type.Reg);
  };
  for (auto &F : M.Functions) {
    for (Block *B : F->Blocks) {
      for (Value *Argument : B->Arguments)
        UsesX86 |= UsesRegister(Argument->Type);
      for (Operation *Op : B->Operations) {
        (Op->Name->Namespace == OperationName::Generic ? UsesGeneric
                                                       : UsesX86) = true;
        for (Value *Result : Op->Results)
          UsesX86 |= UsesRegister(Result->Type);
        for (Operand *O : Op->Operands)
          UsesX86 |= O->C.Kind == Constraint::FixedReg;
      }
    }
  }
  if (UsesGeneric)
    OS << "g = import generic\n";
  if (UsesX86)
    OS << "x = import x86\n";
  for (auto &F : M.Functions)
    printFunction(OS, *F);
}
