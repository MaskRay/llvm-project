//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::lindwurm;

static constexpr OperandSpec stateSpec(OperandSpec::KindTy Kind) {
  OperandSpec Spec;
  Spec.Kind = Kind;
  Spec.Index = 0;
  return Spec;
}

static constexpr OperandSpec FrameSetupSpecs[] = {
    stateSpec(OperandSpec::ReadState), stateSpec(OperandSpec::WriteState)};
static constexpr OperandSpec StateJoinSpecs[] = {
    stateSpec(OperandSpec::WriteState)};
static constexpr PropertyField ArbitraryFields[] = {{PropertyKind::RegClass}};

static constexpr OperationName genericOp(StringRef Name, unsigned Traits,
                                         ControlFlow Shape = ControlFlow::None,
                                         ArrayRef<OperandSpec> Specs = {},
                                         ArrayRef<PropertyField> Fields = {}) {
  OperationName Op;
  Op.Name = Name;
  Op.Namespace = OperationName::Generic;
  Op.Traits = Traits;
  Op.Shape = Shape;
  Op.Specs = Specs;
  Op.Fields = Fields;
  return Op;
}

constexpr OperationName GenericOp::ArbitraryState =
    genericOp("arbitrary_state", Trait::Keep | Trait::Unscheduled);
constexpr OperationName GenericOp::Arbitrary =
    genericOp("arbitrary", Trait::NoCode | Trait::Distinct, ControlFlow::None,
              {}, ArbitraryFields);
constexpr OperationName GenericOp::StateJoin =
    genericOp("state_join", Trait::NoCode, ControlFlow::None, StateJoinSpecs);
constexpr OperationName GenericOp::FrameSetup =
    genericOp("frame_setup", Trait::Unscheduled | Trait::Keep,
              ControlFlow::None, FrameSetupSpecs);
static const StringLiteral RelocationNames[] = {
    "ABSOLUTE", "RIPREL", "GOTPCREL", "STACK_ADDRESS",
    "PLT",      "TPOFF",  "GOTTPOFF"};

StringRef lindwurm::relocationName(Relocation R) {
  return RelocationNames[unsigned(R)];
}

bool lindwurm::parseRelocation(StringRef Name, Relocation &R) {
  const StringLiteral *It = find(RelocationNames, Name);
  if (It == std::end(RelocationNames))
    return false;
  R = Relocation(It - RelocationNames);
  return true;
}

Target::~Target() = default;

Block &MIFunction::createBlock(StringRef Name) {
  auto *B = new (Alloc) Block(*this, NumBlockNumbers++);
  std::string Unique = Name.str();
  if (BlockNames.count(Unique)) {
    unsigned &Suffix = BlockNameSuffixes[Name];
    do
      Unique = (Name + "." + Twine(Suffix++)).str();
    while (BlockNames.count(Unique));
  }
  B->Name = BlockNames.insert(Unique).first->getKey();
  return *B;
}

Operation &MIFunction::createOperation(const OperationName &Name) {
  auto *Op = new (Alloc) Operation(*this, NumOperationIds++, &Name);
  if (size_t N = Name.Fields.size()) {
    Op->Props = Alloc.Allocate<Property>(N);
    std::uninitialized_default_construct_n(Op->Props, N);
  }
  return *Op;
}

Operation &MIFunction::cloneOperation(const Operation &Op) {
  Operation &Clone = createOperation(*Op.Name);
  std::copy_n(Op.Props, Op.Name->Fields.size(), Clone.Props);
  Clone.MemRefs = Op.MemRefs;
  for (Operand *O : Op.Operands)
    Clone.addOperand(O->C, O->get());
  for (Value *R : Op.Results)
    Clone.addResult(R->Type);
  return Clone;
}

StackObject &MIFunction::createStackObject(uint64_t Size, uint64_t Alignment) {
  auto *Slot = new (Alloc) StackObject;
  Slot->Size = Size;
  Slot->Alignment = Alignment;
  return *Slot;
}

static StringRef uniqueName(StringSet<> &Names, StringRef Name) {
  std::string Unique = Name.str();
  for (unsigned Suffix = 0; Names.count(Unique); ++Suffix)
    Unique = (Name + "." + Twine(Suffix)).str();
  return Names.insert(Unique).first->getKey();
}

StringRef MIFunction::setValueName(Value &V, StringRef Name) {
  StringRef Unique = uniqueName(Names, Name);
  ValueName &Entry = ValueNames[&V];
  Entry = ValueName();
  Entry.Name = Unique;
  return Unique;
}

void MIFunction::setValueNumber(Value &V, unsigned Number) {
  ValueNames[&V] = {StringRef(), Number, true};
}

void MIFunction::numberValues(ArrayRef<std::vector<Operation *>> Order) {
  unsigned Number = 0;
  auto Visit = [&](Value *V) {
    auto It = ValueNames.find(V);
    if (It == ValueNames.end() || It->second.Numbered)
      setValueNumber(*V, Number++);
  };
  for (unsigned I = 0, E = Blocks.size(); I != E; ++I) {
    for (Value *Argument : Blocks[I]->Arguments)
      Visit(Argument);
    for (Operation *Op : Order[I])
      for (Value *Result : Op->Results)
        Visit(Result);
  }
}

void MIFunction::printValueName(raw_ostream &OS, const Value &V) const {
  auto It = ValueNames.find(&V);
  if (It == ValueNames.end())
    OS << "%$unnamed";
  else if (It->second.Numbered)
    OS << '%' << It->second.Number;
  else
    OS << '%' << formatName(It->second.Name);
}

StringRef MIFunction::getStackObjectName(StackObject &Slot) {
  if (Slot.Name.empty()) {
    Slot.Name = uniqueName(Names, "stack");
    StackObjects.push_back(&Slot);
  }
  return Slot.Name;
}

void MIFunction::registerStackObject(StackObject &Slot, StringRef Name) {
  Slot.Name = Names.insert(Name).first->getKey();
  StackObjects.push_back(&Slot);
}

static bool isUncommitted(const Value &V) {
  if (V.Type.Kind == Constraint::RegClass && V.Type.Reg)
    return false;
  if (!V.hasUses())
    return true;
  Operand *Use = V.getSingleUse();
  return Use && Use->getReaderBlock() == V.getBlock();
}

bool lindwurm::isFrameReady(const Value *V) {
  const Operation *Def = V ? V->getDefiningOperation() : nullptr;
  return Def && Def->Name == &GenericOp::FrameSetup;
}

Value &lindwurm::makeFrameState(MIFunction &F) {
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Op->Name == &GenericOp::FrameSetup)
        return *Op->Results[0];
  Block &Entry = F.getEntry();
  Value *State = nullptr;
  for (Value *Argument : Entry.Arguments)
    if (Argument->Type.isState()) {
      State = Argument;
      break;
    }
  if (!State) {
    for (Operation *Op : Entry.Operations)
      if (Op->Name == &GenericOp::ArbitraryState)
        State = Op->Results[0];
    if (!State) {
      Operation &Arbitrary = F.createOperation(GenericOp::ArbitraryState);
      State = &Arbitrary.addResult(Constraint::state());
      Entry.Operations.insert(F.Alloc, 0, &Arbitrary);
      Arbitrary.Parent = &Entry;
    }
  }
  Operation &Setup = F.createOperation(GenericOp::FrameSetup);
  Setup.addOperand(Constraint::state(), State);
  Value &FrameState = Setup.addResult(Constraint::state());
  unsigned Position = 0;
  while (Position != Entry.Operations.size() &&
         Entry.Operations[Position]->hasTrait(Trait::Unscheduled))
    ++Position;
  Entry.Operations.insert(F.Alloc, Position, &Setup);
  Setup.Parent = &Entry;
  return FrameState;
}

bool lindwurm::isArbitrary(const Value *V) {
  if (!V)
    return false;
  Operation *Def = V->getDefiningOperation();
  if (!Def)
    return false;
  return Def->Name == &GenericOp::ArbitraryState ||
         (Def->Name == &GenericOp::Arbitrary && isUncommitted(*V));
}

RegUnits lindwurm::getClobberedUnits(const Operation &Op,
                                     const RegisterTable &Regs) {
  RegUnits Units;
  for (const Value *R : Op.Results)
    if (R->Type.Kind == Constraint::FixedReg)
      Units |= Regs.getUnits(R->Type.Reg);
  return Units |= getClobberMask(Op);
}

RegUnits lindwurm::getClobberMask(const Operation &Op) {
  RegUnits Units;
  ArrayRef<PropertyField> Fields = Op.Name->Fields;
  for (unsigned I = 0, E = Fields.size(); I != E; ++I)
    if (Fields[I].Kind == PropertyKind::Clobbers)
      Units |= Op.Props[I].Units;
  return Units;
}

namespace {
// Walks what an operation reads, states first; a terminator also reads what
// its block hands to the edges.
class ReadCursor {
  bool InStates = true;
  // The edge whose operands are being read, behind those of the operation.
  unsigned Edge = 0;
  unsigned Next = 0;

  ArrayRef<Operand *> operands() const {
    return Edge == 0
               ? ArrayRef<Operand *>(Op->Operands)
               : ArrayRef<Operand *>(Op->Parent->Outs[Edge - 1]->Operands);
  }

public:
  Operation *Op;

  explicit ReadCursor(Operation *Op) : Op(Op) {}
  // Null at the end.
  Value *next() {
    unsigned NumEdges =
        Op->hasTrait(Trait::Terminator) ? Op->Parent->Outs.size() : 0;
    while (true) {
      while (Next != operands().size()) {
        Value *V = operands()[Next++]->get();
        if (V && V->Type.isState() == InStates)
          return V;
      }
      Next = 0;
      if (Edge != NumEdges) {
        ++Edge;
        continue;
      }
      if (!InStates)
        return nullptr;
      InStates = false;
      Edge = 0;
    }
  }
};
} // namespace

static std::vector<std::vector<Operation *>>
definitionOrder(const MIFunction &F) {
  // By block number.
  std::vector<std::vector<Operation *>> Order(F.getNumBlockNumbers());
  for (Block *B : F.Blocks)
    Order[B->Number].reserve(B->Operations.size());
  BitVector Seen(F.getNumOperationIds());
  auto IsNew = [&](const Operation &Op) {
    if (Seen.test(Op.Id))
      return false;
    Seen.set(Op.Id);
    return true;
  };
  auto IsLast = [](const Operation &Op) {
    return Op.hasTrait(Trait::Terminator) && Op.Parent->getTerminator() == &Op;
  };

  // Add Root and what it reads to the lists of their blocks, each behind
  // everything it reads. Terminators are held back for the end.
  SmallVector<ReadCursor, 16> Stack;
  auto Walk = [&](Operation *Root) {
    if (!IsNew(*Root))
      return;
    Stack.emplace_back(Root);
    while (!Stack.empty()) {
      Value *V = Stack.back().next();
      if (!V) {
        Operation *Op = Stack.pop_back_val().Op;
        if (!IsLast(*Op))
          Order[Op->Parent->Number].push_back(Op);
        continue;
      }
      Operation *Def = V->getDefiningOperation();
      if (Def && Def->Parent && IsNew(*Def))
        Stack.emplace_back(Def);
    }
  };
  for (Block *B : F.Blocks)
    if (!B->Operations.empty() && IsLast(*B->Operations.back()))
      Walk(B->Operations.back());
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      Walk(Op);
  std::vector<std::vector<Operation *>> Result;
  Result.reserve(F.Blocks.size());
  for (Block *B : F.Blocks) {
    Result.push_back(std::move(Order[B->Number]));
    if (!B->Operations.empty() && IsLast(*B->Operations.back()))
      Result.back().push_back(B->Operations.back());
  }
  return Result;
}

std::vector<std::vector<Operation *>>
lindwurm::printedOperations(const MIFunction &F) {
  if (!F.hasProperty(FunctionProperty::Scheduled))
    return definitionOrder(F);
  std::vector<std::vector<Operation *>> Order;
  for (Block *B : F.Blocks)
    Order.emplace_back(B->Operations.begin(), B->Operations.end());
  return Order;
}

void lindwurm::sortIntoDefinitionOrder(MIFunction &F) {
  std::vector<std::vector<Operation *>> Order = definitionOrder(F);
  for (unsigned I = 0, E = F.Blocks.size(); I != E; ++I) {
    assert(Order[I].size() == F.Blocks[I]->Operations.size());
    std::copy(Order[I].begin(), Order[I].end(),
              F.Blocks[I]->Operations.begin());
  }
}

void lindwurm::sortIncomingEdges(MIFunction &F) {
  for (Block *B : F.Blocks)
    B->Ins.clear();
  for (Block *B : F.Blocks)
    for (BlockEdge *Edge : B->Outs)
      Edge->Dest->Ins.push_back(F.Alloc, Edge);
}

Block &lindwurm::splitEdge(MIFunction &F, BlockEdge &Edge) {
  Block &Source = *Edge.Source;
  Block &Dest = *Edge.Dest;
  Block &New = F.createBlock((Source.Name + "_" + Dest.Name).str());
  auto *Replacement = new (F.Alloc) BlockEdge(&Source, &New);
  *find(Source.Outs, &Edge) = Replacement;
  New.Ins.push_back(F.Alloc, Replacement);
  Edge.Source = &New;
  New.Outs.push_back(F.Alloc, &Edge);
  F.Blocks.insert(find(reverse(F.Blocks), &Source).base(), &New);

  // It is read on the edge alone and stays uncommitted in the block of its
  // reader.
  for (Operand *O : Edge.Operands) {
    Value *V = O->get();
    Operation *Def = V ? V->getDefiningOperation() : nullptr;
    if (!Def || Def->Name != &GenericOp::Arbitrary || Def->Parent != &Source ||
        V->getNumUses() != 1)
      continue;
    Source.Operations.erase(find(Source.Operations, Def) -
                            Source.Operations.begin());
    New.Operations.insert(F.Alloc, 0, Def);
    Def->Parent = &New;
  }
  return New;
}

void lindwurm::splitCriticalEdges(MIFunction &F, const OperationName &Jump) {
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
      if (Edge->Dest->Ins.size() > 1 ||
          any_of(Edge->Dest->Arguments, [](const Value *Argument) {
            return Argument->Type.Kind == Constraint::RegClass;
          }))
        Critical.push_back(Edge);
    for (BlockEdge *Edge : Critical) {
      Block &New = splitEdge(F, *Edge);
      insertAtEnd(New, F.createOperation(Jump));
    }
  }
  sortIncomingEdges(F);
}
