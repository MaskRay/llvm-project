//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The checks that need neither dominance nor liveness: the links of the
// graph, each operation against what its opcode declares, register
// constraints and ties, terminators and their edges.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
class Verifier {
  const MIFunction &F;
  const RegisterTable &Regs;
  bool RegistersAssigned;
  DenseSet<const Block *> BlocksOfFunction;
  std::string Problem;
  // Where the checks are, for the message.
  const Block *CurrentBlock = nullptr;
  const Operation *CurrentOperation = nullptr;
  DenseMap<const Value *, DenseSet<const Operand *>> LongUseLists;

public:
  explicit Verifier(const MIFunction &F)
      : F(F), Regs(F.Module->Tgt.getRegisters()),
        RegistersAssigned(F.hasProperty(FunctionProperty::RegistersAssigned)) {}
  std::string run();

private:
  void error(const Twine &Message) {
    if (!Problem.empty())
      return;
    raw_string_ostream OS(Problem);
    if (CurrentBlock)
      OS << "block ^" << CurrentBlock->Name << ": ";
    if (CurrentOperation) {
      OS << '`';
      printOperation(OS, *CurrentOperation);
      OS << "`: ";
    }
    OS << Message;
  }
  std::string className(unsigned Class) const {
    return ("x." + Regs.getClassName(Class)).str();
  }
  bool sharesMember(unsigned ClassA, unsigned ClassB) const {
    return any_of(Regs.getMembers(ClassA),
                  [&](MCPhysReg Reg) { return Regs.contains(ClassB, Reg); });
  }
  bool hasUse(const Value &V, const Operand &O) {
    if (V.getNumUses() <= 8) {
      for (Operand &Use : V.uses())
        if (&Use == &O)
          return true;
      return false;
    }
    // A long list is walked once, not once per operand.
    auto [It, Inserted] = LongUseLists.try_emplace(&V);
    if (Inserted)
      for (Operand &Use : V.uses())
        It->second.insert(&Use);
    return It->second.contains(&O);
  }
  void checkSubRegister(unsigned Reg, unsigned SubReg) {
    if (SubReg && !Regs.getSubRegister(Reg, SubReg))
      error("no subregister " + Regs.getSubRegIndexName(SubReg) + " for " +
            Regs.getName(Reg));
  }
  void checkValueType(const Value &V);
  void checkOperandConstraint(const Operand &O);
  void checkSpecConstraint(const Twine &What, const Constraint &C,
                           const RegUnits &Expected);
  void checkSpecs(const Operation &Op);
  void checkTies(const Operation &Op);
  void checkOperation(const Block &B, const Operation &Op, bool IsLast);
  void checkEdgeOperand(const Value &Argument, const Value &V);
  void checkLandingPad(const Block &B);
  void checkEdges(const Block &B);
  void checkControlFlow(const Block &B);
  void checkBlock(const Block &B, bool IsExit);
  void checkDominance();
  void checkRegisterLifetimes();
};
} // namespace

void Verifier::checkValueType(const Value &V) {
  const Constraint &Type = V.Type;
  switch (Type.Kind) {
  case Constraint::None:
    error("a value has no type");
    break;
  case Constraint::State:
    break;
  case Constraint::StackContents:
    if (Type.Slot->Model != StackModel::ContentsSSA)
      error("stack contents value requires contents-SSA object model");
    break;
  case Constraint::FixedReg:
    checkSubRegister(Type.Reg, Type.SubReg);
    break;
  case Constraint::RegClass:
    if (!Type.Reg) {
      if (RegistersAssigned && !isArbitrary(&V))
        error("no register assigned");
      break;
    }
    checkSubRegister(Type.Reg, Type.SubReg);
    if (!Regs.contains(Type.Class, Type.Reg))
      error("register " + Regs.getName(Type.Reg) + " is not a member of " +
            className(Type.Class));
    break;
  }
}

void Verifier::checkOperandConstraint(const Operand &O) {
  const Value &V = *O.get();
  const Constraint &C = O.C;
  const Constraint &Type = V.Type;
  // An arbitrary value has no register: emission reads any that the operand
  // allows.
  unsigned Reg = Type.assignedReg();
  auto CheckRegisterValue = [&] {
    if (!Type.isRegister())
      error("value of operand " + Twine(O.Number) + " is not a register value");
    else if (!Reg && RegistersAssigned && !isArbitrary(&V))
      error("no register assigned to the value of operand " + Twine(O.Number));
  };
  switch (C.Kind) {
  case Constraint::None:
    error("operand " + Twine(O.Number) + " has no constraint");
    break;
  case Constraint::State:
    if (!Type.isState())
      error("expected a state value for operand " + Twine(O.Number));
    break;
  case Constraint::StackContents:
    if (Type.Kind != Constraint::StackContents || Type.Slot != C.Slot)
      error("stack contents operand must refer to the same stack object");
    break;
  case Constraint::FixedReg:
    checkSubRegister(C.Reg, C.SubReg);
    CheckRegisterValue();
    if (Reg && RegistersAssigned &&
        Regs.getValueRegister(Reg, C.SubReg) !=
            Regs.getValueRegister(C.Reg, C.SubReg))
      error("expected the value of operand " + Twine(O.Number) +
            " in register " + Regs.getName(C.Reg) + ", got " +
            Regs.getName(Reg));
    break;
  case Constraint::RegClass:
    CheckRegisterValue();
    // The operand reads the value's register itself, so the value's class and
    // the operand's have a register in common, or a fixed register is a
    // member or part of one.
    if (Type.Kind == Constraint::RegClass && !sharesMember(Type.Class, C.Class))
      error("value of " + className(Type.Class) + " read by an operand of " +
            className(C.Class));
    if (Type.Kind == Constraint::FixedReg &&
        !Regs.getOuterRegister(Type.Reg, C.Class))
      error("value in " + Regs.getName(Type.Reg) + " read by an operand of " +
            className(C.Class));
    if (Reg && RegistersAssigned) {
      if (!Regs.contains(C.Class, Reg))
        error("register " + Regs.getName(Reg) + " is not a member of " +
              className(C.Class));
      checkSubRegister(Reg, C.SubReg);
      if (C.OuterClass != NoClass && !Regs.getOuterRegister(Reg, C.OuterClass))
        error("no register of " + className(C.OuterClass) + " around " +
              Regs.getName(Reg));
    }
    break;
  }
}

// C, of an operand or a result, names registers that share units with what
// the opcode declares.
void Verifier::checkSpecConstraint(const Twine &What, const Constraint &C,
                                   const RegUnits &Expected) {
  if (!C.isRegister())
    return error(What + " must be a register");
  const RegUnits &Units = C.Kind == Constraint::FixedReg
                              ? Regs.getUnits(C.Reg)
                              : Regs.getClassUnits(C.Class);
  if (!Units.intersects(Expected))
    error(What + " is in none of the registers the opcode declares");
}

// Each operand the opcode describes, and each result of it that the operation
// has, is of the kind described. So are the base and index of an address.
// Any other operand, as an argument of a call, is in a fixed register, or is a
// state or stack contents.
void Verifier::checkSpecs(const Operation &Op) {
  SmallVector<bool, 16> Described(Op.Operands.size());
  auto SpecUnits = [&](const OperandSpec &Spec) -> const RegUnits & {
    return Spec.IsFixedReg ? Regs.getUnits(Spec.RegOrClass)
                           : Regs.getClassUnits(Spec.RegOrClass);
  };
  for (const OperandSpec &Spec : Op.Name->Specs) {
    unsigned Index = Spec.Index;
    switch (Spec.Kind) {
    case OperandSpec::ReadState:
    case OperandSpec::ReadRegister:
      if (Index >= Op.Operands.size()) {
        error("missing operand " + Twine(Index));
        break;
      }
      Described[Index] = true;
      if (Spec.Kind == OperandSpec::ReadRegister)
        checkSpecConstraint("operand " + Twine(Index), Op.Operands[Index]->C,
                            SpecUnits(Spec));
      else if (!Op.Operands[Index]->C.isState())
        error("operand " + Twine(Index) + " must be a state");
      break;
    case OperandSpec::WriteState:
    case OperandSpec::AntiDependencyState:
    case OperandSpec::WriteRegister: {
      if (Index >= Op.Results.size()) {
        if (!Spec.Omissible)
          error("missing result " + Twine(Index));
        break;
      }
      const Constraint &Type = Op.Results[Index]->Type;
      if (Spec.Kind != OperandSpec::WriteRegister) {
        if (!Type.isState())
          error("result " + Twine(Index) + " must be a state");
        break;
      }
      checkSpecConstraint("result " + Twine(Index), Type, SpecUnits(Spec));
      if (Spec.EarlyClobber && !Type.EarlyClobber)
        error("result " + Twine(Index) +
              " is written before the operands are read: it must be "
              "early_clobber");
      break;
    }
    case OperandSpec::Address: {
      const PropertyField &Field = Op.Name->Fields[Spec.Field];
      const AddressMode &Address = Op.Props[Spec.Field].Address;
      for (auto [Operand, Class] :
           {std::pair(Address.Base, Field.BaseClass),
            std::pair(Address.Index, Field.IndexClass)}) {
        if (Operand < 0)
          continue;
        if (unsigned(Operand) >= Op.Operands.size()) {
          error("an address refers to operand " + Twine(Operand) +
                ", which the operation does not have");
          continue;
        }
        Described[Operand] = true;
        checkSpecConstraint("operand " + Twine(Operand) + " (of an address)",
                            Op.Operands[Operand]->C, Regs.getClassUnits(Class));
      }
      break;
    }
    case OperandSpec::AsmOperands:
      for (const PropertyField &Field : Op.Name->Fields) {
        if (Field.Kind != PropertyKind::AsmOperands)
          continue;
        const Property &P = Op.Props[&Field - Op.Name->Fields.begin()];
        auto Describe = [&](unsigned Operand) {
          if (Operand < Described.size())
            Described[Operand] = true;
          else
            error("inline asm refers to operand " + Twine(Operand) +
                  ", which the operation does not have");
        };
        for (StringRef Entry : P.AsmOperands) {
          unsigned Operand;
          if (!Entry.empty() && StringRef("oma").contains(Entry[0]) &&
              !Entry.drop_front().split(':').first.getAsInteger(10, Operand))
            Describe(Operand);
        }
        for (auto &[Operand, Result] : P.AsmTies)
          Describe(Operand);
      }
      break;
    default:
      break;
    }
  }
  for (unsigned I = 0, E = Op.Operands.size(); I != E; ++I)
    if (!Described[I] && Op.Operands[I]->C.Kind == Constraint::RegClass)
      error("operand " + Twine(I) +
            " is none the opcode describes, so it must be in a fixed "
            "register");
}

void Verifier::checkTies(const Operation &Op) {
  for (Value *Result : Op.Results) {
    int Tied = Result->Type.TiedTo;
    if (Tied < 0)
      continue;
    if (unsigned(Tied) >= Op.Operands.size())
      return error("result tied_to index is out of range");
    const Operand &O = *Op.Operands[Tied];
    if (O.C.Kind == Constraint::FixedReg &&
        Result->Type.Kind == Constraint::FixedReg)
      continue;
    if (O.C.Kind != Constraint::RegClass || O.C.TiedTo != int(Result->Number))
      return error("result " + Twine(Result->Number) +
                   " is tied to an operand that is not tied to it");
    if (!RegistersAssigned || !O.get())
      continue;
    unsigned OperandReg =
        Regs.getValueRegister(O.get()->Type.assignedReg(), O.C.SubReg);
    unsigned ResultReg =
        Regs.getValueRegister(Result->Type.Reg, Result->Type.SubReg);
    if (OperandReg && ResultReg && OperandReg != ResultReg)
      error("registers on tied operands do not match: " +
            Regs.getName(OperandReg) + ", " + Regs.getName(ResultReg));
  }
}

void Verifier::checkOperation(const Block &B, const Operation &Op,
                              bool IsLast) {
  CurrentOperation = &Op;
  if (Op.Parent != &B)
    error("bad block link");
  if (Op.hasTrait(Trait::Terminator) != IsLast)
    error(IsLast ? "the last operation of a block is not a terminator"
                 : "a terminator must be the last operation of its block");
  for (unsigned I = 0, E = Op.Results.size(); I != E; ++I) {
    const Value &Result = *Op.Results[I];
    if (Result.Owner != &Op || Result.Number != I)
      error("bad link or number of result " + Twine(I));
    for (Operand &Use : Result.uses())
      if (Use.get() != &Result)
        error("a use of result " + Twine(I) + " has another value");
    checkValueType(Result);
  }
  for (unsigned I = 0, E = Op.Operands.size(); I != E; ++I) {
    const Operand &O = *Op.Operands[I];
    if (O.getOperation() != &Op || O.Number != I)
      error("bad link or number of operand " + Twine(I));
    if (!O.get()) {
      error("operand " + Twine(I) + " has no value");
      continue;
    }
    if (!hasUse(*O.get(), O))
      error("operand " + Twine(I) + " is missing in the use list");
    checkOperandConstraint(O);
  }
  if (Op.Name == &GenericOp::StateJoin) {
    if (Op.Operands.empty())
      error("g.state_join requires at least one state input");
    for (Operand *O : Op.Operands)
      if (!O->C.isState())
        error("g.state_join requires state operand constraints");
    if (Op.Results.size() != 1)
      error("g.state_join requires exactly one state result");
  }
  checkSpecs(Op);
  checkTies(Op);
  CurrentOperation = nullptr;
}

// What an edge passes to Argument. An arbitrary value transfers nothing: the
// argument takes what its register holds.
void Verifier::checkEdgeOperand(const Value &Argument, const Value &V) {
  const Constraint &Type = Argument.Type;
  if (Type.Kind == Constraint::StackContents) {
    if (V.Type.Kind != Constraint::StackContents || V.Type.Slot != Type.Slot)
      error("an edge passes argument " + Twine(Argument.Number) +
            " the contents of another stack object");
    return;
  }
  if (isArbitrary(&V))
    return;
  if (Type.isState() != V.Type.isState() ||
      !Type.isRegister() != !V.Type.isRegister())
    return error("an edge passes argument " + Twine(Argument.Number) +
                 " a value of another kind");
  if (!Type.isRegister())
    return;
  auto Units = [&](const Constraint &C) -> const RegUnits & {
    return C.Kind == Constraint::FixedReg ? Regs.getUnits(C.Reg)
                                          : Regs.getClassUnits(C.Class);
  };
  if (!RegistersAssigned) {
    // The allocator copies a value to another register of the argument's
    // kind, but no copy puts a vector into an integer argument.
    bool BothFixed = Type.Kind == Constraint::FixedReg &&
                     V.Type.Kind == Constraint::FixedReg;
    if (!BothFixed && !Units(Type).intersects(Units(V.Type)))
      error("an edge passes argument " + Twine(Argument.Number) +
            " a value of registers it cannot be copied from");
    return;
  }
  if (!V.Type.Reg)
    return error("no register assigned to a value that an edge passes");
  unsigned Expected = Regs.getValueRegister(Type.Reg, Type.SubReg);
  unsigned Actual = Regs.getValueRegister(V.Type.Reg, Type.SubReg);
  if (Expected && Actual != Expected)
    error("an edge passes argument " + Twine(Argument.Number) + " in " +
          Regs.getName(Actual) + ", expected " + Regs.getName(Expected));
}

// The unwinder lands here from the invoke that ends the only predecessor, on
// the second of its edges, with the arguments in fixed registers set: the
// edge passes exactly those arbitrary values.
void Verifier::checkLandingPad(const Block &B) {
  if (B.Ins.size() != 1)
    return error("a landing pad has exactly one predecessor, its invoke");
  const BlockEdge &Edge = *B.Ins[0];
  ArrayRef<BlockEdge *> Outs = Edge.Source->Outs;
  if ((Outs.size() != 2 && Outs.size() != 3) || Outs[1] != &Edge)
    return error("a landing pad is entered by the second edge of its invoke");
  for (unsigned I = 0, E = std::min(B.Arguments.size(), Edge.Operands.size());
       I != E; ++I)
    if ((B.Arguments[I]->Type.Kind == Constraint::FixedReg) !=
        isArbitrary(Edge.Operands[I]->get()))
      error("a landing pad's fixed-register arguments, and only those, are "
            "set by the unwinder");
}

void Verifier::checkEdges(const Block &B) {
  for (BlockEdge *Edge : B.Ins) {
    if (Edge->Dest != &B)
      error("an incoming edge has another destination");
    else if (count(Edge->Source->Outs, Edge) != 1 || count(B.Ins, Edge) != 1)
      error("an incoming edge must occur once at each of its ends");
    else if (!BlocksOfFunction.count(Edge->Source))
      error("a predecessor is outside the function");
    if (Edge->Operands.size() != B.Arguments.size()) {
      error("an edge from ^" + Edge->Source->Name + " passes " +
            Twine(Edge->Operands.size()) + " values to " +
            Twine(B.Arguments.size()) + " arguments");
      continue;
    }
    for (unsigned I = 0, E = Edge->Operands.size(); I != E; ++I) {
      const Operand &O = *Edge->Operands[I];
      if (O.getEdge() != Edge || O.Number != I)
        error("bad link or number of an edge operand");
      if (!O.get()) {
        error("an edge from ^" + Edge->Source->Name +
              " passes no value to "
              "argument " +
              Twine(I));
        continue;
      }
      if (!hasUse(*O.get(), O))
        error("an edge operand is missing in the use list");
      checkEdgeOperand(*B.Arguments[I], *O.get());
    }
  }
  if (B.Props.LandingPad)
    checkLandingPad(B);
  for (BlockEdge *Edge : B.Outs) {
    if (Edge->Source != &B)
      error("an outgoing edge has another source");
    else if (count(Edge->Dest->Ins, Edge) != 1 || count(B.Outs, Edge) != 1)
      error("an outgoing edge must occur once at each of its ends");
    else if (!BlocksOfFunction.count(Edge->Dest))
      error("a successor is outside the function");
  }
}

static bool isDispatch(const Block &B) {
  return !B.Operations.empty() &&
         B.Operations.back()->Name == &GenericOp::AbnormalDispatch;
}

void Verifier::checkControlFlow(const Block &B) {
  CurrentOperation = B.getTerminator();
  ControlFlow Shape = CurrentOperation->Name->Shape;
  unsigned NumEdges = B.Outs.size();
  auto ExpectEdges = [&](unsigned Expected) {
    if (NumEdges != Expected)
      error("the terminator requires " + Twine(Expected) +
            " outgoing edges, got " + Twine(NumEdges));
    return NumEdges == Expected;
  };
  const Block *Exit = &F.getExit();
  auto NoEdgeTo = [&](function_ref<bool(const Block &)> Is, const Twine &What,
                      unsigned First = 0) {
    for (unsigned I = First; I < NumEdges; ++I)
      if (Is(*B.Outs[I]->Dest))
        error("an edge of the terminator must not lead to " + What);
  };
  auto IsExit = [&](const Block &Dest) { return &Dest == Exit; };
  auto IsLandingPad = [](const Block &Dest) { return Dest.Props.LandingPad; };
  switch (Shape) {
  case ControlFlow::None:
    break;
  case ControlFlow::Exit:
    if (ExpectEdges(1) && B.Outs[0]->Dest != Exit)
      error("an EXIT edge must lead to the function's exit block");
    break;
  case ControlFlow::NoReturn:
    ExpectEdges(0);
    break;
  case ControlFlow::Dispatch:
    // Entered only by the last edges of invokes, left only to where a second
    // return arrives; emission leaves the block out.
    if (!B.Props.AbnormalEntry)
      error("the dispatch block must be abnormal_entry");
    if (!NumEdges)
      error("DISPATCH requires at least one outgoing edge");
    for (BlockEdge *Edge : B.Ins) {
      ArrayRef<BlockEdge *> Outs = Edge->Source->Outs;
      if ((Outs.size() != 2 && Outs.size() != 3) || Outs.back() != Edge)
        error("the dispatch block is entered by the last edge of invokes");
    }
    for (Operation *Op : B.Operations)
      if (!Op->hasTrait(Trait::Terminator | Trait::Unscheduled) &&
          Op->Name != &GenericOp::Arbitrary)
        error("the dispatch block holds code, which is never emitted");
    for (BlockEdge *Edge : B.Outs)
      if (!Edge->Dest->Props.AbnormalEntry || isDispatch(*Edge->Dest))
        error("a DISPATCH edge must lead to an abnormal_entry arrival");
    break;
  case ControlFlow::Invoke: {
    // A normal successor, then a landing pad, the dispatch block or both.
    bool Abnormal = NumEdges == 3 && isDispatch(*B.Outs[2]->Dest);
    if (!Abnormal && !ExpectEdges(2))
      break;
    NoEdgeTo(IsExit, "the function's exit block");
    const Block &Second = *B.Outs[1]->Dest;
    if (IsLandingPad(*B.Outs[0]->Dest) || isDispatch(*B.Outs[0]->Dest) ||
        !(IsLandingPad(Second) || (!Abnormal && isDispatch(Second))))
      error("INVOKE needs a normal successor, then a landing pad");
    break;
  }
  case ControlFlow::Jump:
  case ControlFlow::Conditional:
  case ControlFlow::ConditionalFixed:
  case ControlFlow::Always:
  case ControlFlow::Indirect:
  case ControlFlow::AsmGoto:
    if (Shape == ControlFlow::Indirect || Shape == ControlFlow::AsmGoto) {
      if (!NumEdges)
        error("the terminator requires at least one outgoing edge");
    } else if (!ExpectEdges(Shape == ControlFlow::Jump ? 1 : 2)) {
      break;
    }
    NoEdgeTo(IsExit, "the function's exit block");
    NoEdgeTo(isDispatch, "the dispatch block");
    NoEdgeTo(IsLandingPad, "a landing pad");
    if (Shape == ControlFlow::Always) {
      // Nothing may move to where the never-taken edge leads, as it never
      // runs: a block of its own that holds a trap and nothing else.
      const Block &Never = *B.Outs[1]->Dest;
      unsigned NumOperations =
          count_if(Never.Operations, [](const Operation *Op) {
            return !Op->hasTrait(Trait::Unscheduled) &&
                   Op->Name != &GenericOp::Arbitrary;
          });
      if (Never.Ins.size() != 1 || NumOperations != 1 || !Never.Outs.empty())
        error("the never-taken ALWAYS edge must lead to a block of its own "
              "that holds a trap and nothing else");
    }
    break;
  }
  CurrentOperation = nullptr;

  const BlockProperties &Props = B.Props;
  if (!Props.HasProbabilities)
    return;
  uint64_t Sum = 0;
  for (uint32_t Numerator : Props.Probabilities)
    Sum += Numerator;
  // Rounding permits one numerator of error per edge.
  uint64_t One = uint64_t(1) << 31;
  if (Props.Probabilities.size() != NumEdges || NumEdges < 2)
    error(Twine(Props.Probabilities.size()) + " successor probabilities for " +
          Twine(NumEdges) + " outgoing edges");
  else if (Sum + NumEdges < One || Sum > One + NumEdges)
    error("successor probabilities do not sum to 1");
}

void Verifier::checkBlock(const Block &B, bool IsExit) {
  CurrentBlock = &B;
  for (unsigned I = 0, E = B.Arguments.size(); I != E; ++I) {
    const Value &Argument = *B.Arguments[I];
    if (Argument.Owner != &B || Argument.Number != I)
      error("bad link or number of argument " + Twine(I));
    checkValueType(Argument);
  }
  checkEdges(B);
  if (IsExit) {
    if (!B.Operations.empty())
      error("the exit block must be empty");
    if (!B.Outs.empty())
      error("the exit block must have no outgoing edges");
  } else if (B.Operations.empty()) {
    error("a block should not be empty");
  } else {
    DenseSet<const Operation *> Listed;
    for (Operation *Op : B.Operations) {
      if (!Listed.insert(Op).second)
        error("x." + Op->Name->Name + " is listed twice");
      checkOperation(B, *Op, Op == B.Operations.back());
    }
    if (Problem.empty())
      checkControlFlow(B);
  }
  CurrentBlock = nullptr;
}

// Every use has to be dominated by its definition: across blocks by the
// dominator tree, within a block by the order once the function is scheduled.
// A use on an edge is at the end of the edge's source. Nothing dominates code
// that never runs, so blocks the entry does not reach are left out.
void Verifier::checkDominance() {
  DomTree DT;
  computeDominatorTree(DT, const_cast<MIFunction &>(F));
  bool Scheduled = F.hasProperty(FunctionProperty::Scheduled);
  DenseMap<const Operation *, unsigned> Positions;
  auto IsInvokeResult = [](const Value &V) {
    Operation *Def = V.getDefiningOperation();
    return Def && !V.Type.isState() && Def->Name->Shape == ControlFlow::Invoke;
  };
  auto Check = [&](const Value *V, const Block &B, unsigned Position) {
    if (!V)
      return;
    const Block *DefBlock = V->getBlock();
    if (IsInvokeResult(*V) && DefBlock != &B &&
        !DT.dominates(DefBlock->Outs[0]->Dest, &B))
      error("an invoke's results exist only on its normal edge");
    if (!DT.getNode(DefBlock))
      error("defined in unreachable block ^" + DefBlock->Name);
    else if (DefBlock != &B) {
      if (!DT.dominates(DefBlock, &B))
        error("defined in block ^" + DefBlock->Name +
              ", which does not dominate the use");
    } else if (Operation *Def = V->getDefiningOperation();
               Def && (Scheduled || Def->hasTrait(Trait::Terminator)) &&
               Positions.lookup(Def) >= Position) {
      error("used before x." + Def->Name->Name + " defines it");
    }
  };
  for (Block *B : F.Blocks) {
    if (!DT.getNode(B))
      continue;
    CurrentBlock = B;
    Positions.clear();
    for (unsigned I = 0, E = B->Operations.size(); I != E; ++I)
      Positions[B->Operations[I]] = I;
    for (unsigned I = 0, E = B->Operations.size(); I != E; ++I) {
      CurrentOperation = B->Operations[I];
      for (Operand *O : CurrentOperation->Operands)
        Check(O->get(), *B, I);
    }
    CurrentOperation = nullptr;
    for (unsigned I = 0, E = B->Outs.size(); I != E; ++I)
      for (Operand *O : B->Outs[I]->Operands) {
        const Value *V = O->get();
        Check(V, *B, B->Operations.size());
        if (I && V && IsInvokeResult(*V) && V->getBlock() == B)
          error("an invoke's results exist only on its normal edge");
      }
  }
  CurrentBlock = nullptr;
}

// Values that are in registers at the same time have to be in registers that
// share no unit. Reads come before writes, so a result may take the register
// of an operand that dies there, but every result is a write, read or not. A
// clobber mask says what a value living across the operation loses, not what
// the results of the operation are in.
void Verifier::checkRegisterLifetimes() {
  Liveness Live(F);
  // The live values with a register, and which one holds each unit.
  IdSet Values(F.getNumValueIds());
  RegUnits Occupied;
  const Value *Owners[RegUnits::NumBits];
  auto UnitsOf = [&](const Value &V) -> const RegUnits & {
    return Regs.getUnits(V.Type.assignedReg());
  };
  auto Occupy = [&](const Value &V, const char *When) {
    const RegUnits &Units = UnitsOf(V);
    if (Occupied.intersects(Units))
      forEachUnit(Units & Occupied, [&](unsigned Unit) {
        error("two live values in $" +
              Regs.getName(Owners[Unit]->Type.assignedReg()) + " and $" +
              Regs.getName(V.Type.assignedReg()) + " " + When);
      });
    forEachUnit(Units, [&](unsigned Unit) { Owners[Unit] = &V; });
    Occupied |= Units;
  };
  auto Add = [&](const Value *V, const char *When) {
    if (V && V->Type.assignedReg() && Values.insert(V))
      Occupy(*V, When);
  };
  for (Block *B : F.Blocks) {
    CurrentBlock = B;
    Values.clear();
    Occupied = RegUnits();
    for (const Value *V : Live.getLiveOut(*B))
      Add(V, "at the end of the block");
    for (Operation *Op : reverse(B->Operations)) {
      CurrentOperation = Op;
      for (const Value *R : Op->Results) {
        if (!R->Type.assignedReg())
          continue;
        Add(R, "behind the operation");
        // Written before the operands are read.
        if (R->Type.EarlyClobber)
          for (const Operand *O : Op->Operands)
            if (int(O->Number) != R->Type.TiedTo && O->get() &&
                O->get()->Type.assignedReg() &&
                UnitsOf(*R).intersects(UnitsOf(*O->get())))
              error("early-clobber result in $" +
                    Regs.getName(R->Type.assignedReg()) +
                    " shares a register with operand " + Twine(O->Number));
      }
      for (const Value *R : Op->Results)
        if (Values.erase(R))
          Occupied &= ~UnitsOf(*R);
      if (Op->hasTrait(Trait::Clobbers))
        forEachUnit(getClobberMask(*Op) & Occupied, [&](unsigned Unit) {
          error("clobbers the live value in $" +
                Regs.getName(Owners[Unit]->Type.assignedReg()));
        });
      for (const Operand *O : Op->Operands)
        Add(O->get(), "in front of the operation");
    }
    CurrentOperation = nullptr;
  }
  CurrentBlock = nullptr;
}

std::string Verifier::run() {
  if (F.Blocks.empty())
    return "function has no blocks";
  for (Block *B : F.Blocks)
    if (!BlocksOfFunction.insert(B).second)
      return "block ^" + B->Name.str() + " is listed twice";
  for (Block *B : F.Blocks) {
    checkBlock(*B, B == F.Blocks.back());
    if (!Problem.empty())
      break;
  }
  // Only what is well formed has a dominator tree worth asking.
  if (Problem.empty())
    checkDominance();
  if (Problem.empty() && RegistersAssigned)
    checkRegisterLifetimes();
  return Problem;
}

std::string lindwurm::verifyFunction(const MIFunction &F) {
  return Verifier(F).run();
}
