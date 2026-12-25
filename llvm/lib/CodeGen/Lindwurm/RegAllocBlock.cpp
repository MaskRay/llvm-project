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
Operation &Allocator::foldReload(RegAllocState &S,
                                 Operation &Op) {
  if (Op.hasTrait(Trait::Unscheduled) || Op.Name == &GenericOp::Arbitrary)
    return Op;
  for (unsigned Index = 0, E = Op.Operands.size(); Index != E; ++Index) {
    const Constraint &C = Op.Operands[Index]->C;
    if (C.Kind != Constraint::RegClass || C.TiedTo >= 0)
      continue;
    if (Operation *Folded = foldOperandReload(S, Op, Index))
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
          !Op.Operands[Untied]->LastUse)
        continue;
      commuteReload(Swap, Op);
      if (Operation *Folded = foldOperandReload(S, Op, Untied))
        return *Folded;
      commuteReload(Swap, Op);
    }
  }
  return Op;
}

// Swap the operands of Swap; whether an operand is the last use of a value
// goes with the value.
void Allocator::commuteReload(const Commutation &Swap, Operation &Op) {
  Operand *First = Op.Operands[Swap.Index0];
  Operand *Second = Op.Operands[Swap.Index1];
  bool FirstDies = First->LastUse;
  bool SecondDies = Second->LastUse;
  Target.commute(Op, Swap);
  if (FirstDies == SecondDies)
    return;
  std::swap(First->LastUse, Second->LastUse);
}

// Op with operand Index read from its slot, or null.
Operation *Allocator::foldOperandReload(RegAllocState &S,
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
    SomeDies |= O->LastUse;
  }
  if (NumSame > 1 && !SomeDies)
    return nullptr;
  if (readLater(Original, Op))
    return nullptr;
  SmallVector<unsigned, 4> Dying;
  SmallVector<Operand *, 4> DyingOperands;
  for (unsigned I = 0, E = Op.Operands.size(); I != E; ++I)
    if (Op.Operands[I]->LastUse) {
      Dying.push_back(I);
      DyingOperands.push_back(Op.Operands[I]);
    }
  DenseMap<unsigned, unsigned> Moved;
  Operation *Replacement =
      Target.foldReload(Op, Index, *SpillInfos.find(Original)->second, Dying,
                        registersLivingOn(S, Op), Moved);
  if (!Replacement)
    return nullptr;
  // Reading the slot may have set up the frame in front of everything.
  S.InstructionsInserted = true;
  // The operands that were last uses are those of the replacement now.
  for (unsigned I = 0, E = Dying.size(); I != E; ++I) {
    DyingOperands[I]->LastUse = false;
    auto It = Moved.find(Dying[I]);
    if (It != Moved.end())
      Replacement->Operands[It->second]->LastUse = true;
  }
  return Replacement;
}

// The registers whose values live on past Op: everything in a register now
// but what Op reads last.
SmallVector<unsigned, 16>
Allocator::registersLivingOn(RegAllocState &S, Operation &Op) {
  SortedValueSet Dying;
  for (Operand *O : Op.Operands)
    if (O->LastUse)
      Dying.insert(origin(O->get()));
  SmallVector<unsigned, 16> LivingOn;
  for (auto &[V, Reg] : S.Register)
    if (!Dying.contains(V))
      LivingOn.push_back(Reg);
  return LivingOn;
}

void Allocator::allocateBlock(RegAllocState &S, Block &B) {
  markLastUses(B);
  inheritTiedPreferences(S);
  findCarriedHomes(B);

  // An argument nothing reads would hold its register to the end of the
  // block and be spilled across calls on the way.
  for (Value *Argument : B.Arguments) {
    unsigned Reg = S.getRegister(Argument);
    if (Reg && !Argument->hasUses() && !Live->isLiveOut(B, *Argument))
      freeRegister(S, Argument, Reg);
  }

  for (unsigned Index = 0; Index < B.Operations.size(); ++Index) {
    Operation *Op = B.Operations[Index];
    S.NextUses.move(*Op);
    // One operand at a time: a trap may read several from their slots.
    while (true) {
      Operation &Folded = foldReload(S, *Op);
      if (&Folded == Op)
        break;
      Op = &Folded;
    }
    allocateOperation(S, *Op);
    if (S.InstructionsInserted) {
      Index = indexOf(*Op);
      S.InstructionsInserted = false;
    }
  }
  assert(all_of(S.Register,
                [&](const auto &Entry) {
                  return Live->isLiveOut(B, *Entry.first);
                }) &&
         "a register holds a value that dies in the block");
  AllocatedBlocks.insert(&B);
}

// Start the allocation of a block from the state its edges agreed on. A
// value that lives in gets an argument of the block that names it there.
void Allocator::seedState(RegAllocState &S, AllocState &Entry) {
  Block &B = S.B;
  S.InMemory = Entry.InMemory;
  auto &Parameters = BoundaryParameters[B.Number];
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
      Parameters[V] = Current;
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
  Block &Successor = *B.Outs[0]->Dest;
  assert(Successor.Ins.size() == 1);
  return topOf(Successor);
}

// The least frequent block top that serves every point of Needs: its block
// dominates all of them, lies below the definition of V and has V in its
// register on entry. Of equally frequent ones the deepest.
std::optional<Allocator::StorePlace>
Allocator::dominatingTop(Value *V,
                         ArrayRef<SpillPoint> Needs) {
  Block *Definition = V->getBlock();
  Block *B = Needs[0].B;
  for (const SpillPoint &Need : Needs.drop_front())
    B = Dominators.findNearestCommonDominator(B, Need.B);
  std::optional<StorePlace> Best;
  while (B != Definition) {
    AllocState *State = entryState(*B);
    if (State && State->Register.contains(V) && !State->InMemory.contains(V) &&
        (!Best || weight(*B) < Best->Weight))
      Best = StorePlace{&topOf(*B), weight(*B), State->representative(V)};
    auto *Parent = Dominators.getNode(B)->getIDom();
    if (!Parent)
      break;
    B = Parent->getBlock();
  }
  return Best;
}

// The needs whose block the block of no other need strictly dominates.
std::vector<SpillPoint> Allocator::firstNeeds(ArrayRef<SpillPoint> Needs) {
  std::vector<SpillPoint> First;
  for (const SpillPoint &Need : Needs)
    if (none_of(Needs, [&](const SpillPoint &Other) {
          return Dominators.properlyDominates(Other.B, Need.B);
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
  std::vector<Value *> Values;
  for (auto &Entry : SpillPoints)
    Values.push_back(Entry.first);
  unsigned NumSpilled = Values.size();
  for (auto &Entry : SpillInfos) {
    Value *V = Entry.first;
    if (Displaced.contains(V) && !SpillPoints.contains(V) &&
        !FilledOnEntry.contains(V))
      Values.push_back(V);
  }
  llvm::sort(Values.begin() + NumSpilled, Values.end(), [&](Value *L, Value *R) {
    return ValueOrder.lookup(L) < ValueOrder.lookup(R);
  });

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
    double Sum = 0;
    for (const SpillPoint &Need : Needs)
      Sum += weight(*Need.B);
    return Sum;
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
      std::vector<SpillPoint> First = firstNeeds(Needs);
      Choices.push_back({WeightOf(First) * (1 + 1e-9), 4, PlacesOf(First)});
    } else if (AvailablePoints && Points.size() > 1 && Edges.empty()) {
      // A store where each need arises.
      Choices.push_back({WeightOf(Points), 1, PlacesOf(Points)});
    }
    std::vector<SpillPoint> Needs = Points;
    append_range(Needs, Edges);
    if (!Needs.empty())
      if (auto Top = dominatingTop(V, Needs))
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
  return !Origin.lookup(Representative) || !B ||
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
  if (Pairs.empty())
    return;
  // Number the candidates in the order of the pairs.
  IdMap<unsigned> Numbers(F.getNumValueIds(), ~0u);
  std::vector<Value *> Candidates;
  for (auto &[First, Second] : Pairs)
    for (Value *V : {First, Second})
      if (Numbers.lookup(V) == ~0u) {
        Numbers[V] = Candidates.size();
        Candidates.push_back(V);
      }

  // The pairs of candidates of which one is defined while the other is live,
  // the lower number first.
  DenseSet<std::pair<unsigned, unsigned>> Conflicts;
  std::vector<unsigned> LiveNumbers, Places(Candidates.size(), ~0u);
  auto Enter = [&](Value *V) {
    unsigned N = Numbers.lookup(V);
    if (N == ~0u || Places[N] != ~0u)
      return;
    Places[N] = LiveNumbers.size();
    LiveNumbers.push_back(N);
  };
  auto Leave = [&](unsigned N) {
    if (Places[N] == ~0u)
      return;
    LiveNumbers[Places[N]] = LiveNumbers.back();
    Places[LiveNumbers.back()] = Places[N];
    LiveNumbers.pop_back();
    Places[N] = ~0u;
  };
  auto Define = [&](ArrayRef<Value *> Definitions) {
    for (Value *V : Definitions)
      Enter(V);
    for (Value *V : Definitions)
      if (unsigned N = Numbers.lookup(V); N != ~0u)
        for (unsigned Other : LiveNumbers)
          if (Other != N)
            Conflicts.insert(std::minmax(N, Other));
    for (Value *V : Definitions)
      if (unsigned N = Numbers.lookup(V); N != ~0u)
        Leave(N);
  };
  for (Block *B : F.Blocks) {
    for (Value *V : Live->getLiveOut(*B))
      Enter(V);
    for (Operation *Op : reverse(B->Operations)) {
      Define(Op->Results);
      for (Operand *O : Op->Operands)
        Enter(O->get());
    }
    Define(B->Arguments);
    while (!LiveNumbers.empty())
      Leave(LiveNumbers.back());
  }
  for (auto &[Argument, CarriedArgument] : Carried) {
    unsigned N = Numbers.lookup(Argument);
    unsigned Other = Numbers.lookup(CarriedArgument.V);
    Conflicts.erase(std::minmax(N, Other));
  }

  std::vector<unsigned> Leaders(Candidates.size());
  std::vector<SmallVector<unsigned, 4>> Groups(Candidates.size());
  for (unsigned N = 0, E = Candidates.size(); N != E; ++N) {
    Leaders[N] = N;
    Groups[N].push_back(N);
  }
  for (auto &[First, Second] : Pairs) {
    unsigned Left = Leaders[Numbers.lookup(First)];
    unsigned Right = Leaders[Numbers.lookup(Second)];
    if (Left == Right || any_of(Groups[Left], [&](unsigned N) {
          return any_of(Groups[Right], [&](unsigned Other) {
            return Conflicts.contains(std::minmax(N, Other));
          });
        }))
      continue;
    for (unsigned N : Groups[Right])
      Leaders[N] = Left;
    append_range(Groups[Left], Groups[Right]);
    Groups[Right].clear();
  }
  for (unsigned N = 0, E = Candidates.size(); N != E; ++N) {
    Value *Leader = Candidates[Leaders[N]];
    SpillLeader[Candidates[N]] = Leader;
    // In the order of the pairs: the slot of the first largest member is
    // made.
    if (Groups[Leaders[N]].size() > 1)
      SpillGroups[Leader].push_back(Candidates[N]);
  }
}

// Number every value by where it appears, to break ties by.
void Allocator::computeValueOrder() {
  ValueOrder.reset(F.getNumValueIds());
  unsigned Next = 0;
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      ValueOrder[Argument] = Next++;
    for (Operation *Op : B->Operations)
      for (Value *Result : Op->Results)
        ValueOrder[Result] = Next++;
  }
}

// Remove the arguments that allocation added and whose incoming values other
// than themselves are one value, replacing each by that value.
//
// An argument that has to stay for now has two different incoming values, and
// stays while both do: only when one of them is replaced is it looked at
// again.
void Allocator::simplifyBoundaryParameters() {
  std::vector<Value *> Pending;
  IdSet Added(F.getNumValueIds());
  for (Block *B : ReversePostOrder)
    for (auto &[V, Parameter] : BoundaryParameters[B->Number])
      if (entryState(*B)->Register.contains(V)) {
        Pending.push_back(Parameter);
        Added.insert(Parameter);
      }
  if (Pending.empty())
    return;
  IdMap<Value *> Replacements(F.getNumValueIds());
  auto Resolve = [&](Value *V) {
    Value *Root = V;
    while (Value *Next = Replacements.lookup(Root))
      Root = Next;
    while (V != Root)
      V = std::exchange(Replacements[V], Root);
    return Root;
  };
  // Per argument, those to look at again when it is replaced.
  DenseMap<Value *, SmallVector<Value *, 4>> Watching;
  std::vector<Value *> Removed;
  std::reverse(Pending.begin(), Pending.end());
  while (!Pending.empty()) {
    Value *Parameter = Pending.back();
    Pending.pop_back();
    if (Replacements.lookup(Parameter))
      continue;
    Value *Only = nullptr, *Another = nullptr;
    for (BlockEdge *Edge : cast<Block>(Parameter->Owner)->Ins) {
      Value *V = Resolve(Edge->Operands[Parameter->Number]->get());
      if (V == Parameter || V == Only)
        continue;
      if (Only) {
        Another = V;
        break;
      }
      Only = V;
    }
    if (Another) {
      for (Value *V : {Only, Another})
        if (Added.contains(V))
          Watching[V].push_back(Parameter);
      continue;
    }
    if (!Only)
      continue;
    Replacements[Parameter] = Only;
    Removed.push_back(Parameter);
    auto Waiting = Watching.find(Parameter);
    if (Waiting != Watching.end()) {
      append_range(Pending, Waiting->second);
      Watching.erase(Waiting);
    }
  }
  for (Value *Parameter : Removed)
    Parameter->replaceAllUsesWith(*Resolve(Parameter));
  for (Block *B : F.Blocks)
    if (!BoundaryParameters[B->Number].empty())
      removeBlockArguments(*B, [&](const Value &Argument) {
        return Replacements.lookup(&Argument) != nullptr;
      });
}

// A loop can carry a constant in a register for what is behind it only and
// recreate it on the way to the back edge, as the loop needs the register.
// Recreate it in front of each reader in the loop and at each exit instead
// where these run less often. What carried it is dead then.
void Allocator::sinkRecreations() {
  for (unsigned Number = 1; Number != Loops.getNumLoops(); ++Number) {
    const Loop &L = Loops.getLoop(Number);
    for (Value *Argument : L.getHeader()->Arguments)
      if (Value *V = origin(Argument); V != Argument && isRematerializable(V))
        sinkRecreations(L, V, Argument);
  }
}

void Allocator::sinkRecreations(const Loop &L, Value *V, Value *Argument) {
  double Saved = 0.0;
  SetVector<Value *> Carrying;
  SmallSetVector<Operation *, 4> Readers;
  SmallSetVector<Block *, 4> Exits;
  SmallVector<std::pair<Operand *, Block *>, 8> Outside;
  Carrying.insert(Argument);
  for (unsigned I = 0; I != Carrying.size(); ++I) {
    Value *Current = Carrying[I];
    if (Operation *Definition = Current->getDefiningOperation()) {
      Saved += weight(*Definition->Parent);
    } else {
      for (BlockEdge *Edge : cast<Block>(Current->Owner)->Ins) {
        Value *Passed = Edge->Operands[Current->Number]->get();
        if (!Loops.contains(L, *Passed->getBlock()))
          continue;
        if (origin(Passed) != V)
          return;
        Carrying.insert(Passed);
      }
    }
    for (Operand &Use : Current->uses()) {
      BlockEdge *Edge = Use.getEdge();
      Block *User = Edge ? Edge->Source : Use.getOperation()->Parent;
      if (Loops.contains(L, *User)) {
        if (!Edge) {
          Readers.insert(Use.getOperation());
          continue;
        }
        Value *Next = Edge->Dest->Arguments[Use.Number];
        if (origin(Next) != V || !Loops.contains(L, *Edge->Dest))
          return;
        Carrying.insert(Next);
        continue;
      }
      // Critical edges are split, so an exit is entered from the loop only.
      while (User->Ins.size() != 1 ||
             !Loops.contains(L, *User->Ins[0]->Source)) {
        auto *Above = Dominators.getNode(User)->getIDom();
        if (!Above || Loops.contains(L, *Above->getBlock()))
          return;
        User = Above->getBlock();
      }
      Exits.insert(User);
      Outside.push_back({&Use, User});
    }
  }
  for (Operation *Reader : Readers)
    Saved -= weight(*Reader->Parent);
  for (Block *Exit : Exits)
    Saved -= weight(*Exit);
  if (Saved <= 0.0)
    return;
  unsigned Reg = Argument->Type.Reg;
  for (Operation *Reader : Readers) {
    Value *Recreated = emitRestore(*Reader, V, Reg);
    for (Operand *O : Reader->Operands)
      if (Carrying.contains(O->get()))
        O->set(Recreated);
  }
  SmallDenseMap<Block *, Value *, 4> AtExit;
  for (Block *Exit : Exits)
    AtExit[Exit] = emitRestore(topOf(*Exit), V, Reg);
  for (auto &[Use, Exit] : Outside)
    Use->set(AtExit.lookup(Exit));
}
