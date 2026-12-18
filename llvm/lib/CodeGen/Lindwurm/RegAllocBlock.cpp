//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: the walk over one block, with reads folded into
// their operations where a value is only in its slot, and what follows the
// walk over all blocks: where the stores of spilled values go, the folding
// of reloads and constants that allocation left, and the driver.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Read an operand straight from its slot instead of reloading it, where its
// value is in memory only, nothing else in the block reads it and the target
// has a memory form. A tied operand has none; where the operation commutes
// it with an untied operand whose value dies here, the two swap. Returns the
// operation that stands in the block now.
Operation &Allocator::foldReload(RegAllocState &S, OperandSet &LastUses,
                                 Operation &Op) {
  if (Op.hasTrait(Trait::Unscheduled) || Op.Name == &GenericOp::Arbitrary)
    return Op;
  for (unsigned Index = 0, E = Op.Operands.size(); Index != E; ++Index) {
    const Constraint &C = Op.Operands[Index]->C;
    if (C.Kind != Constraint::RegClass || C.TiedTo >= 0)
      continue;
    if (Operation *Folded = foldOperandReload(S, LastUses, Op, Index))
      return *Folded;
  }
  SmallVector<Commutation, 4> Swaps;
  Target.getCommutations(Op, Swaps);
  for (const Commutation &Swap : Swaps) {
    // Swapping back must restore the operation.
    if (!Swap.Plain)
      continue;
    for (auto [Tied, Untied] : {std::pair(Swap.Index0, Swap.Index1),
                                std::pair(Swap.Index1, Swap.Index0)}) {
      const Constraint &TiedC = Op.Operands[Tied]->C;
      const Constraint &UntiedC = Op.Operands[Untied]->C;
      if (TiedC.Kind != Constraint::RegClass || TiedC.TiedTo < 0 ||
          UntiedC.Kind != Constraint::RegClass || UntiedC.TiedTo >= 0 ||
          !LastUses.contains(Op.Operands[Untied]))
        continue;
      commuteReload(Swap, Op, LastUses);
      if (Operation *Folded = foldOperandReload(S, LastUses, Op, Untied))
        return *Folded;
      commuteReload(Swap, Op, LastUses);
    }
  }
  return Op;
}

// Swap the operands of Swap; whether an operand is the last use of a value
// goes with the value.
void Allocator::commuteReload(const Commutation &Swap, Operation &Op,
                              OperandSet &LastUses) {
  Operand *First = Op.Operands[Swap.Index0];
  Operand *Second = Op.Operands[Swap.Index1];
  bool FirstDies = LastUses.contains(First);
  bool SecondDies = LastUses.contains(Second);
  Target.commute(Op, Swap);
  if (FirstDies == SecondDies)
    return;
  LastUses.erase(FirstDies ? First : Second);
  LastUses.insert(FirstDies ? Second : First);
}

// Op with operand Index read from its slot, or null.
Operation *Allocator::foldOperandReload(RegAllocState &S, OperandSet &LastUses,
                                        Operation &Op, unsigned Index) {
  Value *V = Op.Operands[Index]->get();
  if (isArbitrary(V))
    return nullptr;
  Value *Original = origin(V);
  if (S.Register.contains(Original) || !S.InMemory.contains(Original) ||
      !SpillInfos.contains(Original) || isRematerializable(Original))
    return nullptr;
  // Repeated inputs must die here: folding would otherwise only move their
  // reload to a successor.
  unsigned NumSame = 0;
  bool SomeDies = false;
  for (Operand *O : Op.Operands) {
    if (origin(O->get()) != Original)
      continue;
    if (O->get() != V)
      return nullptr;
    ++NumSame;
    SomeDies |= LastUses.contains(O);
  }
  if (NumSame > 1 && !SomeDies)
    return nullptr;
  if (readLater(Original, Op))
    return nullptr;
  SmallVector<unsigned, 4> Dying;
  SmallVector<Operand *, 4> DyingOperands;
  for (unsigned I = 0, E = Op.Operands.size(); I != E; ++I)
    if (LastUses.contains(Op.Operands[I])) {
      Dying.push_back(I);
      DyingOperands.push_back(Op.Operands[I]);
    }
  DenseMap<unsigned, unsigned> Moved;
  Operation *Replacement =
      Target.foldReload(Op, Index, *SpillInfos.find(Original)->second, Dying,
                        registersLivingOn(S, Op, LastUses), Moved);
  if (!Replacement)
    return nullptr;
  // Reading the slot may have set up the frame in front of everything.
  S.InstructionsInserted = true;
  // The operands that were last uses are those of the replacement now.
  for (unsigned I = 0, E = Dying.size(); I != E; ++I) {
    LastUses.erase(DyingOperands[I]);
    auto It = Moved.find(Dying[I]);
    if (It != Moved.end())
      LastUses.insert(Replacement->Operands[It->second]);
  }
  return Replacement;
}

// The registers whose values live on past Op: everything in a register now
// but what Op reads last.
SmallVector<unsigned, 16>
Allocator::registersLivingOn(RegAllocState &S, Operation &Op,
                             const OperandSet &LastUses) {
  ValueSet Dying;
  for (Operand *O : Op.Operands)
    if (LastUses.contains(O))
      Dying.insert(origin(O->get()));
  SmallVector<unsigned, 16> LivingOn;
  for (auto &[V, Reg] : S.Register)
    if (!Dying.contains(V))
      LivingOn.push_back(Reg);
  return LivingOn;
}

void Allocator::allocateBlock(RegAllocState &S, Block &B) {
  const LiveValues &LiveOut = Live->getLiveOut(B);
  OperandSet LastUses = computeLastUses(B, LiveOut);
  inheritTiedPreferences(S, LastUses);

  // An argument nothing reads would hold its register to the end of the
  // block and be spilled across calls on the way.
  for (Value *Argument : B.Arguments) {
    unsigned Reg = S.getRegister(Argument);
    if (Reg && !Argument->hasUses() && !LiveOut.contains(Argument))
      freeRegister(S, Argument, Reg);
  }

  for (unsigned Index = 0; Index < B.Operations.size(); ++Index) {
    Operation *Op = B.Operations[Index];
    S.NextUses.move(*Op);
    // One operand at a time: a trap may read several from their slots.
    while (true) {
      Operation &Folded = foldReload(S, LastUses, *Op);
      if (&Folded == Op)
        break;
      Op = &Folded;
    }
    allocateOperation(S, LastUses, *Op);
    if (S.InstructionsInserted) {
      Index = indexOf(*Op);
      S.InstructionsInserted = false;
    }
  }
  AllocatedBlocks.insert(&B);
}

// Start the allocation of a block from the state its edges agreed on. A
// value that lives in gets an argument of the block that names it there.
void Allocator::seedState(RegAllocState &S, AllocState &Entry) {
  Block &B = S.B;
  S.InMemory = Entry.InMemory;
  for (auto &[V, Reg] : Entry.Register) {
    Value *Current = V;
    if (V->getBlock() != &B) {
      unsigned Class = V->Type.Kind == Constraint::RegClass
                           ? V->Type.Class
                           : Target.getCopyClass(*V);
      Constraint Type =
          Class != NoClass ? Target.getStandInType(*V, Class) : V->Type;
      Current = &B.addArgument(Type);
      for (BlockEdge *Edge : B.Ins)
        Edge->addOperand();
      standIn(Current, V);
      BoundaryParameters[&B][V] = Current;
    }
    Entry.Current[V] = Current;
    assignRegister(S, Current, Reg);
  }
}

// The operation to insert in front of to land right behind the definition
// of V: the top of its block for an argument; behind a terminator, which
// defines results only for its first edge, the top of the block of that
// edge.
Operation &Allocator::afterDefinition(Value *V) {
  if (auto *B = dyn_cast<Block>(V->Owner))
    return topOf(*B);
  Operation *Op = cast<Operation>(V->Owner);
  Block &B = *Op->Parent;
  unsigned Index = indexOf(*Op) + 1;
  if (Index < B.Operations.size())
    return *B.Operations[Index];
  assert(!(Op->Name->Shape == ControlFlow::AsmGoto && B.Outs.size() > 1));
  Block &Successor = *B.Outs[0]->Dest;
  assert(Successor.Ins.size() == 1);
  return topOf(Successor);
}

// The least frequent block top that serves every point of Needs: its block
// dominates all of them, lies below the definition of V and has V in its
// register on entry. Of equally frequent ones the deepest.
std::optional<Allocator::StorePlace>
Allocator::dominatingTop(const DomTree &DT, Value *V,
                         ArrayRef<SpillPoint> Needs) {
  Block *Definition = V->getBlock();
  Block *B = Needs[0].B;
  for (const SpillPoint &Need : Needs.drop_front())
    B = DT.findNearestCommonDominator(B, Need.B);
  std::optional<StorePlace> Best;
  while (B != Definition) {
    AllocState *State = entryState(*B);
    if (State && State->Register.contains(V) && !State->InMemory.contains(V) &&
        (!Best || weight(*B) < Best->Weight))
      Best = StorePlace{&topOf(*B), weight(*B), State->representative(V)};
    auto *Parent = DT.getNode(B)->getIDom();
    if (!Parent)
      break;
    B = Parent->getBlock();
  }
  return Best;
}

// The needs whose block the block of no other need strictly dominates.
std::vector<SpillPoint> Allocator::firstNeeds(const DomTree &DT,
                                              ArrayRef<SpillPoint> Needs) {
  std::vector<SpillPoint> First;
  for (const SpillPoint &Need : Needs)
    if (none_of(Needs, [&](const SpillPoint &Other) {
          return DT.properlyDominates(Other.B, Need.B);
        }))
      First.push_back(Need);
  return First;
}

// Fill the slot of every value that was evicted, now that all points are
// known. The store has to come before every eviction point and before every
// edge that displaced the value at a boundary while it was still in its
// register. The least frequent of these serves:
// * the one eviction point, when that is all there is;
// * a store at each eviction point, or at each recorded edge;
// * a store at each of both, without those another of them dominates;
// * the top of a block below the definition that dominates all of them and
//   has the value in its register;
// * the definition, which dominates every point.
// On ties the later point wins. An eviction point whose block was taken to
// memory afterwards has no register to store from; it drops out where every
// edge into its block brings the slot filled, else only the definition and
// the dominating top remain.
void Allocator::emitDeferredSpills() {
  DomTree DT;
  computeDominatorTree(DT, F);
  // Sorted, since the displaced values are a set.
  std::vector<Value *> Values;
  for (auto &Entry : SpillPoints)
    Values.push_back(Entry.first);
  std::vector<Value *> DisplacedOnly;
  for (Value *V : Displaced)
    if (!SpillPoints.contains(V) && !FilledOnEntry.contains(V))
      DisplacedOnly.push_back(V);
  sort(DisplacedOnly, [&](Value *L, Value *R) {
    return ValueOrder.find(L)->second < ValueOrder.find(R)->second;
  });
  append_range(Values, DisplacedOnly);

  using Positions = std::vector<std::pair<Operation *, Value *>>;
  struct Choice {
    double Weight;
    // A later position has a lower number.
    int Preference;
    Positions Places;
  };
  auto PlacesOf = [](ArrayRef<SpillPoint> Needs) {
    Positions Places;
    for (const SpillPoint &Need : Needs)
      Places.push_back({&Need.getInsertionPoint(), Need.V});
    return Places;
  };
  auto WeightOf = [&](ArrayRef<SpillPoint> Needs) {
    CompensatedSum Sum;
    for (const SpillPoint &Need : Needs)
      Sum.add(weight(*Need.B));
    return Sum.get();
  };
  for (Value *V : Values) {
    std::vector<SpillPoint> Points;
    auto PointsIt = SpillPoints.find(V);
    if (PointsIt != SpillPoints.end())
      Points = PointsIt->second;
    std::vector<SpillPoint> Edges;
    if (Displaced.contains(V)) {
      auto EdgesIt = DisplacedEdges.find(V);
      if (EdgesIt != DisplacedEdges.end())
        Edges = EdgesIt->second;
    }
    std::vector<SpillPoint> Available, Unavailable;
    for (const SpillPoint &Point : Points)
      (pointAvailable(V, Point) ? Available : Unavailable).push_back(Point);
    bool Lifted = false;
    if (!Unavailable.empty() &&
        all_of(Unavailable, [&](const SpillPoint &Point) {
          return enteredFilled(V, *Point.B, Edges);
        })) {
      // Their blocks are entered with the slot filled: the needs on the way
      // in stand for them.
      Points = Available;
      Unavailable.clear();
      Lifted = true;
    }
    bool AvailablePoints = Unavailable.empty();
    std::vector<Choice> Choices;
    Choices.push_back({weight(*V->getBlock()), 3, {{&afterDefinition(V), V}}});
    // A carried argument and its entering value have the same bits: where
    // they share a slot, filling it at the entering definition serves every
    // eviction of the argument, and so on through the loops around.
    Value *Entering = V;
    for (auto It = Carried.find(Entering); It != Carried.end();
         It = Carried.find(Entering)) {
      Value *Source = It->second.V;
      if (leaderOf(Source) != leaderOf(V))
        break;
      Choices.push_back({weight(*Source->getBlock()),
                         3,
                         {{&afterDefinition(Source), Source}}});
      Entering = Source;
    }
    if (AvailablePoints && Points.size() == 1 && !Displaced.contains(V))
      Choices.push_back({weight(*Points[0].B), 0, PlacesOf(Points)});
    if (Points.empty() && !Edges.empty()) {
      Choices.push_back({WeightOf(Edges), 1, PlacesOf(Edges)});
    } else if (AvailablePoints && !Points.empty() && !Edges.empty()) {
      // Below the definition only when strictly less frequent: the factor
      // keeps sums of rounded weights from winning a tie.
      std::vector<SpillPoint> Needs = Points;
      append_range(Needs, Edges);
      std::vector<SpillPoint> First = firstNeeds(DT, Needs);
      Choices.push_back({WeightOf(First) * (1 + 1e-9), 4, PlacesOf(First)});
    } else if (AvailablePoints && Points.size() > 1 && Edges.empty()) {
      // A store where each need arises.
      Choices.push_back({WeightOf(Points), 1, PlacesOf(Points)});
    }
    std::vector<SpillPoint> Needs = Points;
    append_range(Needs, Edges);
    if (!Needs.empty())
      if (auto Top = dominatingTop(DT, V, Needs))
        Choices.push_back({Top->Weight, 2, {{Top->At, Top->V}}});
    // Stores below the definition and the dominating top only where they
    // are strictly cheaper.
    if (Lifted)
      for (Choice &C : Choices)
        if (C.Preference == 0 || C.Preference == 1 || C.Preference == 4)
          C.Weight *= 1 + 1e-9;
    const Choice *Best = &Choices.front();
    for (const Choice &C : Choices)
      if (std::make_pair(C.Weight, C.Preference) <
          std::make_pair(Best->Weight, Best->Preference))
        Best = &C;
    StackObject *Slot = SpillInfos.find(V)->second;
    for (auto &[At, Representative] : Best->Places)
      Target.spill(*At, *Representative, *Slot);
  }
}

// Whether the representative of Point still holds V in a register: a block
// argument does only while the entry of its block has the value in one.
bool Allocator::pointAvailable(Value *V, const SpillPoint &Point) {
  Value *Representative = Point.V;
  auto *B = dyn_cast<Block>(Representative->Owner);
  return !Origin.contains(Representative) || !B ||
         entryState(*B)->Register.contains(V);
}

// Whether every edge into B brings V with its slot filled: from a
// predecessor that has it in memory, or across an edge whose need the
// placement of stores serves. A block made for an edge after the walk stands
// for its one predecessor.
bool Allocator::enteredFilled(Value *V, Block &B, ArrayRef<SpillPoint> Edges) {
  auto IsNeed = [&](Block *Candidate) {
    return any_of(Edges,
                  [&](const SpillPoint &Need) { return Need.B == Candidate; });
  };
  for (BlockEdge *Edge : B.Ins) {
    Block *Source = Edge->Source;
    if (!exitState(*Source)) {
      if (Source->Ins.size() != 1)
        return false;
      if (IsNeed(Source))
        continue;
      Source = Source->Ins[0]->Source;
    }
    AllocState *Exit = exitState(*Source);
    if (!Exit)
      return false;
    if (Exit->InMemory.contains(V) || IsNeed(Source))
      continue;
    return false;
  }
  return !B.Ins.empty();
}

AllocState Allocator::snapshot(const RegAllocState &S) {
  AllocState Result;
  Result.Register = S.Register;
  Result.InMemory = S.InMemory;
  Result.Current = S.Current;
  return Result;
}

// The inputs other than Skip whose register a result of Op takes: they
// cannot live on past it.
static SmallVector<unsigned, 4> inputsDyingIntoResults(Operation &Op,
                                                       unsigned Skip) {
  SmallVector<unsigned, 4> ResultRegs;
  for (Value *Result : Op.Results)
    if (unsigned Reg = Result->Type.assignedReg())
      ResultRegs.push_back(Reg);
  SmallVector<unsigned, 4> Dying;
  for (unsigned Index = 0, E = Op.Operands.size(); Index != E; ++Index) {
    unsigned Reg = Op.Operands[Index]->get()->Type.assignedReg();
    if (Index != Skip && Reg && is_contained(ResultRegs, Reg))
      Dying.push_back(Index);
  }
  return Dying;
}

// Fold the restores that ended up with one reader, the operation right
// behind them, into that reader. The first fold keeps a restore when a later
// instruction reads the same value; allocation may have evicted that
// register before the later read. The hook must not write a register that
// holds a value living on: where another input of the reader has the
// register of one of its results, that input dies there, and the hook hears
// so with the registers live behind the reader; elsewhere every assigned
// register counts as living on.
void Allocator::foldAllocatedReloads() {
  if (LocalReloads.empty())
    return;
  SmallVector<unsigned, 32> Assigned;
  RegUnits AllAssigned;
  auto Note = [&](Value *V) {
    unsigned Reg = V->Type.assignedReg();
    if (Reg && !is_contained(Assigned, Reg)) {
      Assigned.push_back(Reg);
      AllAssigned |= units(Reg);
    }
  };
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      Note(Argument);
    for (Operation *Op : B->Operations)
      for (Value *Result : Op->Results)
        Note(Result);
  }
  DenseMap<Block *, DenseMap<Operation *, RegUnits>> LiveAfter;
  for (auto &[Reloaded, Slot] : LocalReloads) {
    Operand *Use = Reloaded->getSingleUse();
    if (!Use || !Use->getOperation())
      continue;
    Operation *Op = Use->getOperation();
    Operation *Load = Reloaded->getDefiningOperation();
    Block *B = Op->Parent;
    if (!B || B != Load->Parent)
      continue;
    unsigned Index = indexOf(*Op);
    if ((Index ? B->Operations[Index - 1] : B->Operations.back()) != Load)
      continue;
    if (Use->C.Kind != Constraint::RegClass || Use->C.TiedTo >= 0)
      continue;
    SmallVector<unsigned, 4> Dying = inputsDyingIntoResults(*Op, Use->Number);
    SmallVector<unsigned, 32> LivingOn = Assigned;
    if (!Dying.empty()) {
      auto [It, New] = LiveAfter.try_emplace(B);
      if (New) {
        // With every assigned register live at the end of the block.
        RegUnits LiveUnits = AllAssigned;
        for (Operation *Later : reverse(B->Operations)) {
          It->second[Later] = LiveUnits;
          for (Value *Result : Later->Results)
            if (unsigned Reg = Result->Type.assignedReg())
              LiveUnits &= ~units(Reg);
          if (Later->hasTrait(Trait::Clobbers))
            LiveUnits &= ~getClobberMask(*Later);
          for (Operand *O : Later->Operands)
            if (unsigned Reg = O->get()->Type.assignedReg())
              LiveUnits |= units(Reg);
        }
      }
      auto Units = It->second.find(Op);
      if (Units == It->second.end()) {
        // An earlier fold replaced the reader after the walk.
        Dying.clear();
      } else {
        LivingOn.clear();
        for (unsigned Reg : Assigned)
          if (clobbered(Units->second, Reg))
            LivingOn.push_back(Reg);
      }
    }
    DenseMap<unsigned, unsigned> Moved;
    Target.foldReload(*Op, Use->Number, *Slot, Dying, LivingOn, Moved);
  }
}

// Fold each rematerializable value that ended up with one untied reader in
// its block into that reader, where the target can read it from where its
// definition reads it. Returns whether anything folded.
bool Allocator::foldAllocatedConstants() {
  bool Folded = false;
  for (Block *B : F.Blocks) {
    std::vector<Operation *> Operations(B->Operations.begin(),
                                        B->Operations.end());
    for (Operation *Op : Operations) {
      if (Op->Parent != B)
        continue;
      for (Value *V : Op->Results) {
        Operand *Use = V->getSingleUse();
        if (!Use || !Use->getOperation() || Use->getOperation()->Parent != B ||
            !isRematerializable(V))
          continue;
        Operation &Reader = *Use->getOperation();
        if (Use->C.Kind == Constraint::RegClass && Use->C.TiedTo < 0) {
          DenseMap<unsigned, unsigned> Moved;
          Folded |=
              Target.foldConstant(Reader, Use->Number, *V, Moved) != nullptr;
        }
        break;
      }
    }
  }
  return Folded;
}

// Note that Definitions are made while Live, themselves included, are live.
static void conflictAtDefinition(DenseMap<Value *, ValueSet> &Conflicts,
                                 ArrayRef<Value *> Definitions,
                                 const ValueSet &LiveSet) {
  for (Value *V : Definitions) {
    ValueSet &Others = Conflicts[V];
    Others.insert(LiveSet.begin(), LiveSet.end());
    Others.erase(V);
  }
  for (Value *V : LiveSet) {
    ValueSet &Others = Conflicts[V];
    Others.insert(Definitions.begin(), Definitions.end());
    Others.erase(V);
  }
}

// Let the values that an edge passes into an argument share a slot with it
// where their lives do not interfere. Definitions count as well as reads: a
// result that is unused locally can overwrite a slot when its store is placed
// at the definition.
void Allocator::coalesceSpillSlots() {
  // A carried argument goes first into the slot of the value it stands in
  // for: the same bits, and the slot is filled before the loop.
  std::vector<std::pair<Value *, Value *>> Pairs;
  for (auto &[Argument, CarriedArgument] : Carried)
    Pairs.push_back({CarriedArgument.V, Argument});
  for (Block *B : F.Blocks)
    for (BlockEdge *Edge : B->Outs)
      for (unsigned I = 0, E = Edge->Operands.size(); I != E; ++I) {
        Value *Source = Edge->Operands[I]->get();
        Value *Argument = Edge->Dest->Arguments[I];
        if (Source != Argument && !Carried.contains(Argument) &&
            Source->Type.Kind == Constraint::RegClass &&
            Argument->Type.Kind == Constraint::RegClass &&
            Source->Type.Class == Argument->Type.Class &&
            !isRematerializable(Source))
          Pairs.push_back({Source, Argument});
      }
  ValueSet Candidates;
  for (auto &[First, Second] : Pairs) {
    Candidates.insert(First);
    Candidates.insert(Second);
  }
  DenseMap<Value *, ValueSet> Conflicts;
  for (Block *B : F.Blocks) {
    ValueSet LiveSet;
    for (Value *V : Live->getLiveOut(*B))
      if (Candidates.contains(V))
        LiveSet.insert(V);
    SmallVector<Value *, 4> Definitions;
    for (Operation *Op : reverse(B->Operations)) {
      Definitions.clear();
      for (Value *Result : Op->Results)
        if (Candidates.contains(Result))
          Definitions.push_back(Result);
      if (!Definitions.empty()) {
        LiveSet.insert(Definitions.begin(), Definitions.end());
        conflictAtDefinition(Conflicts, Definitions, LiveSet);
        for (Value *V : Definitions)
          LiveSet.erase(V);
      }
      for (Operand *O : Op->Operands)
        if (Candidates.contains(O->get()))
          LiveSet.insert(O->get());
    }
    Definitions.clear();
    for (Value *Argument : B->Arguments)
      if (Candidates.contains(Argument))
        Definitions.push_back(Argument);
    if (!Definitions.empty()) {
      LiveSet.insert(Definitions.begin(), Definitions.end());
      conflictAtDefinition(Conflicts, Definitions, LiveSet);
    }
  }
  for (auto &[Argument, CarriedArgument] : Carried) {
    Conflicts[Argument].erase(CarriedArgument.V);
    Conflicts[CarriedArgument.V].erase(Argument);
  }

  DenseMap<Value *, ValueSet> Groups;
  for (Value *V : Candidates) {
    Groups[V].insert(V);
    SpillLeader[V] = V;
  }
  for (auto &[First, Second] : Pairs) {
    Value *Left = SpillLeader[First];
    Value *Right = SpillLeader[Second];
    if (Left == Right)
      continue;
    ValueSet &LeftGroup = Groups[Left];
    ValueSet &RightGroup = Groups[Right];
    if (any_of(LeftGroup, [&](Value *V) {
          const ValueSet &Others = Conflicts[V];
          return any_of(RightGroup,
                        [&](Value *Other) { return Others.contains(Other); });
        }))
      continue;
    for (Value *V : RightGroup) {
      SpillLeader[V] = Left;
      LeftGroup.insert(V);
    }
    RightGroup.clear();
  }
  // Members in the order of the pairs: the slot of the first largest member
  // is made.
  ValueSet Seen;
  for (auto &[First, Second] : Pairs)
    for (Value *V : {First, Second}) {
      if (!Seen.insert(V).second)
        continue;
      Value *Leader = SpillLeader[V];
      if (Groups[Leader].size() > 1)
        SpillGroups[Leader].push_back(V);
    }
}

// Number every value by where it appears, to break ties by.
void Allocator::computeValueOrder() {
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      ValueOrder[Argument] = ValueOrder.size();
    for (Operation *Op : B->Operations)
      for (Value *Result : Op->Results)
        ValueOrder[Result] = ValueOrder.size();
  }
}

// Remove the arguments that allocation added and whose incoming values other
// than themselves are one value, replacing each by that value; the
// parameters its uses on edges feed are looked at again, the last fed first.
void Allocator::simplifyBoundaryParameters() {
  std::vector<Value *> Pending;
  for (auto &[B, Values] : BoundaryParameters)
    for (auto &[V, Parameter] : Values)
      if (entryState(*B)->Register.contains(V))
        Pending.push_back(Parameter);
  ValueSet Parameters;
  Parameters.insert(Pending.begin(), Pending.end());
  using Counts = MapVector<Value *, unsigned>;
  // Add to the count of a key and move it to the end.
  auto Bump = [](Counts &Map, Value *Key, unsigned By) {
    auto It = Map.find(Key);
    unsigned Count = By;
    if (It != Map.end()) {
      Count += It->second;
      Map.erase(It);
    }
    Map[Key] = Count;
  };
  // Only a lone incoming value is ever taken, so their order does not matter.
  DenseMap<Value *, SmallDenseMap<Value *, unsigned, 2>> Incoming;
  DenseMap<Value *, Counts> Feeds;
  for (Value *Parameter : Pending) {
    Block &B = *cast<Block>(Parameter->Owner);
    auto &Count = Incoming[Parameter];
    for (BlockEdge *Edge : B.Ins) {
      Value *V = Edge->Operands[Parameter->Number]->get();
      if (V != Parameter)
        ++Count[V];
    }
    Counts &Fed = Feeds[Parameter];
    for (Operand &Use : Parameter->uses())
      if (BlockEdge *Edge = Use.getEdge()) {
        Value *Other = Edge->Dest->Arguments[Use.Number];
        if (Parameters.contains(Other))
          Bump(Fed, Other, 1);
      }
  }
  // A parameter whose incoming values did not change since it was last
  // looked at would be found as it was then.
  ValueSet Changed = Parameters;
  std::vector<std::pair<Value *, Value *>> Steps;
  while (!Pending.empty()) {
    Value *Parameter = Pending.back();
    Pending.pop_back();
    if (!Changed.contains(Parameter) || !Parameters.contains(Parameter))
      continue;
    Changed.erase(Parameter);
    auto &Count = Incoming[Parameter];
    if (Count.size() != 1)
      continue;
    Value *Replacement = Count.begin()->first;
    Counts Fed = std::move(Feeds[Parameter]);
    Feeds.erase(Parameter);
    for (auto &[Other, N] : Fed) {
      if (!Parameters.contains(Other))
        continue;
      Pending.push_back(Other);
      Changed.insert(Other);
      if (Other == Parameter)
        continue;
      auto &OtherCounts = Incoming[Other];
      auto It = OtherCounts.find(Parameter);
      if (It->second == N)
        OtherCounts.erase(It);
      else
        It->second -= N;
      if (Replacement != Other)
        OtherCounts[Replacement] += N;
    }
    auto Into = Feeds.find(Replacement);
    if (Into != Feeds.end())
      // The uses of the parameter go behind those of its replacement.
      for (auto &[Other, N] : Fed)
        if (Parameters.contains(Other) && Other != Parameter &&
            Other != Replacement)
          Bump(Into->second, Other, N);
    Steps.push_back({Parameter, Replacement});
    Parameters.erase(Parameter);
    Incoming.erase(Parameter);
  }
  for (auto &[Parameter, Replacement] : Steps) {
    Parameter->replaceAllUsesWith(*Replacement);
    removeBlockArgument(*Parameter);
  }
}
