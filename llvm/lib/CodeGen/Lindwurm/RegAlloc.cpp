//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation of scheduled MIR in one walk over the blocks, with a
// lookahead that never changes and local decisions about what to spill. This
// file holds the bookkeeping of registers and the preferences of a
// definition: the register its uses vote for and the registers it should
// keep clear of.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"
#include "llvm/ADT/PostOrderIterator.h"

using namespace llvm;
using namespace llvm::lindwurm;

RegAllocTarget::~RegAllocTarget() = default;

// The parts of their values that two swapped operands read go with the
// values; a tie stays with its position.
static void swapViews(Operation &Op, unsigned Index0, unsigned Index1) {
  Constraint &First = Op.Operands[Index0]->C;
  Constraint &Second = Op.Operands[Index1]->C;
  if (First.Kind != Constraint::RegClass || Second.Kind != Constraint::RegClass)
    return;
  if (First.SubReg == Second.SubReg && First.OuterClass == Second.OuterClass)
    return;
  std::swap(First.Class, Second.Class);
  std::swap(First.SubReg, Second.SubReg);
  std::swap(First.OuterClass, Second.OuterClass);
}

void RegAllocTarget::commute(Operation &Op, const Commutation &Swap) {
  Operand &Operand0 = *Op.Operands[Swap.Index0];
  Operand &Operand1 = *Op.Operands[Swap.Index1];
  Value *Value0 = Operand0.get();
  Value *Value1 = Operand1.get();
  Operand0.set(Value1);
  Operand1.set(Value0);
  swapViews(Op, Swap.Index0, Swap.Index1);
}

Constraint RegAllocTarget::getStandInType(const Value &V, unsigned Class) {
  Constraint Result = Constraint::regClass(Class);
  if (V.Type.isRegister())
    Result.SubReg = V.Type.SubReg;
  return Result;
}

std::vector<Block *> lindwurm::cfgRPO(MIFunction &F) {
  ReversePostOrderTraversal<MIFunction *> Order(&F);
  return std::vector<Block *>(Order.begin(), Order.end());
}

Operation &lindwurm::topOf(Block &B) {
  for (Operation *Op : B.Operations)
    if (!Op->hasTrait(Trait::Unscheduled))
      return *Op;
  llvm_unreachable("block holds no instruction");
}

Operation &SpillPoint::getInsertionPoint() const {
  // Frame setup may have been inserted since this point was saved.
  if (!After || After->hasTrait(Trait::Unscheduled))
    return topOf(*B);
  return *B->Operations[indexOf(*After) + 1];
}

unsigned lindwurm::indexOf(const Operation &Op) {
  auto &Operations = Op.Parent->Operations;
  return find(Operations, &Op) - Operations.begin();
}

// Whether an operation behind Op in its block reads Original or a value that
// stands in for it.
bool Allocator::readLater(Value *Original, Operation &Op) {
  Block *B = Op.Parent;
  DenseSet<Operation *> Readers;
  auto Add = [&](Value *V) {
    if (origin(V) != Original)
      return;
    for (Operand &Use : V->uses())
      if (Operation *Reader = Use.getOperation())
        if (Reader != &Op && Reader->Parent == B)
          Readers.insert(Reader);
  };
  Add(Original);
  auto It = StandIns.find(Original);
  if (It != StandIns.end())
    for (Value *V : It->second)
      Add(V);
  if (Readers.empty())
    return false;
  for (Operation *Later :
       ArrayRef<Operation *>(B->Operations).drop_front(indexOf(Op) + 1))
    if (Readers.contains(Later))
      return true;
  return false;
}

// Whether Op reads a slot that values are spilled to: by the time Op would be
// repeated another value may be there. Taking the address of a slot is no read.
static bool readsSpillSlot(const Operation &Op) {
  if (!Op.Name->findSpec(OperandSpec::ReadState))
    return false;
  return any_of(Op.Name->Specs, [&](const OperandSpec &Spec) {
    if (Spec.Kind != OperandSpec::Address)
      return false;
    const AddressMode &Mode = Op.Props[Spec.Field].Address;
    return Mode.HasAddress && Mode.Address.Object &&
           !Mode.Address.Object->HasIncomingOffset;
  });
}

// Whether recreating V is cheaper and safer than storing it: one register
// result, no other result that is read, and no operand but a state that
// orders nothing.
bool lindwurm::isRematerializable(const Value *V) {
  const Operation *Op = V->getDefiningOperation();
  if (!Op || V->Type.Kind != Constraint::RegClass ||
      Op->hasTrait(Trait::Clobbers) || Op->hasTrait(Trait::Distinct))
    return false;
  for (Value *Result : Op->Results) {
    if (Result == V)
      continue;
    if (Result->hasUses() ||
        !(Result->Type.isState() || Op->hasTrait(Trait::Rematerializable)))
      return false;
  }
  for (Operand *O : Op->Operands) {
    Value *Read = O->get();
    if (!Read || !Read->Type.isState() ||
        !(isArbitrary(Read) || isFrameReady(Read)))
      return false;
  }
  return Op->Operands.empty() || !readsSpillSlot(*Op);
}

void Allocator::assignRegister(RegAllocState &S, Value *V, unsigned Reg) {
  const RegUnits &Units = units(Reg);
  assert(!S.AssignedUnits.intersects(Units));
  Value *Original = origin(V);
  forEachUnit(Units, [&](unsigned Unit) {
    assert(!S.RegUnit2Value[Unit]);
    S.RegUnit2Value[Unit] = Original;
  });
  S.AssignedUnits |= Units;
  S.Register[Original] = Reg;
  S.Current[Original] = V;
  Constraint &Type = V->Type;
  if (Type.Kind == Constraint::RegClass) {
    // A value keeps one register for its whole life.
    assert(Type.Reg == 0 || Type.Reg == Reg);
    if (Original != V) {
      keepClass(Type, Original, Reg);
      setRegister(V, Reg);
    } else {
      Type.Reg = Reg;
    }
  } else {
    assert(Type.Kind == Constraint::FixedReg && Type.Reg == Reg);
  }
}

// A restore or copy of a value that was narrowed to a smaller class stays in
// that class where its register lies in it.
void Allocator::keepClass(Constraint &Type, Value *Original, unsigned Reg) {
  const Constraint &OriginalType = Original->Type;
  if (OriginalType.Kind == Constraint::RegClass &&
      OriginalType.Class != Type.Class &&
      Regs.contains(OriginalType.Class, Reg) &&
      Regs.isSubClass(OriginalType.Class, Type.Class))
    Type.Class = OriginalType.Class;
}

// Where an operand of Class reloads Original: in the value's own class where
// that is smaller.
unsigned Allocator::reloadClass(Value *Original, unsigned Class) {
  unsigned Home = Target.getCopyClass(*Original);
  if (Home != NoClass && Home != Class && Regs.isSubClass(Home, Class))
    return Home;
  return Class;
}

// Copy V from Reg, outside the class an operand asks for, into a register
// inside it, in front of the operation. The copy lives for this operand only.
std::pair<Value *, unsigned>
Allocator::copyIntoClass(RegAllocState &S, Operation &Op,
                         ArrayRef<Operand *> Operands, Operand &O, Value *V,
                         unsigned Reg, unsigned Class, SortedValueSet &Pinned,
                         std::vector<std::pair<Value *, unsigned>> &Dying) {
  unsigned TargetReg = takeRegister(S, Class, Op, Pinned);
  Value *Copy = copyValue(S, V, Op, Class);
  if (O.LastUse) {
    // By origin: an operand in no register yet may name the value as it was
    // before a reload.
    Operand *Remaining = nullptr;
    for (Operand *Other : Operands)
      if (Other != &O && Other->get()->Type.isRegister() &&
          origin(Other->get()) == origin(V))
        Remaining = Other;
    // The value dies at a later operand that reads it instead. The earlier
    // ones are in place: with them only, it dies once every operand is.
    if (!Remaining)
      freeRegister(S, V, Reg);
    else if (Remaining->Number > O.Number)
      Remaining->LastUse = true;
    else
      Dying.push_back({V, Reg});
  }
  O.set(Copy);
  readCopyWhole(O, Copy);
  assignRegister(S, Copy, TargetReg);
  Pinned.insert(Copy);
  O.LastUse = true;
  return {Copy, TargetReg};
}

void Allocator::freeRegister(RegAllocState &S, Value *V, unsigned Reg) {
  const RegUnits &Units = units(Reg);
  assert(contains(S.AssignedUnits, Units));
  Value *Original = origin(V);
  forEachUnit(Units, [&](unsigned Unit) {
    assert(S.RegUnit2Value[Unit] == Original);
    S.RegUnit2Value[Unit] = nullptr;
  });
  S.AssignedUnits &= ~Units;
  if (S.getRegister(Original) == Reg) {
    S.Register.erase(Original);
    S.Current.erase(Original);
  }
}

// Move the mark of each last use to a tied operand that reads the value too.
static void preferTiedLastUses(Operation &Op) {
  for (Operand *O : Op.Operands) {
    const Constraint &C = O->C;
    if (C.Kind != Constraint::RegClass || C.TiedTo < 0 || O->LastUse)
      continue;
    const Constraint &Tied = Op.Results[C.TiedTo]->Type;
    if (Tied.Kind != Constraint::RegClass || Tied.EarlyClobber)
      continue;
    for (Operand *Other : Op.Operands)
      if (Other->LastUse && Other->get() == O->get()) {
        Other->LastUse = false;
        O->LastUse = true;
        break;
      }
  }
}

// Mark the operands that read their value for the last time in B. Of several
// operands of one operation that read the same value the rightmost is marked,
// unless one of them is tied to a result that is not early clobber: then that
// one is, so that the result may take the register over.
void Allocator::markLastUses(Block &B) {
  SeenBelow.clear();
  for (Value *V : Live->getLiveOut(B))
    SeenBelow.insert(V);
  for (Operation *Op : reverse(B.Operations)) {
    bool Repeated = false;
    for (Operand *O : reverse(Op->Operands)) {
      Value *V = O->get();
      O->LastUse = V && SeenBelow.insert(V);
      Repeated |= V && !O->LastUse;
    }
    if (Repeated && Op->Operands.size() > 1)
      preferTiedLastUses(*Op);
  }
}

unsigned Allocator::desiredRegister(RegAllocState &S, Value *Result) {
  return desire(S, Result).first;
}

// The register Result would best be in and how strongly its uses vote for
// it, in weighted uses: infinite for a fixed result.
std::pair<unsigned, double> Allocator::desire(RegAllocState &S, Value *Result) {
  const Constraint &C = Result->Type;
  if (C.Kind == Constraint::FixedReg)
    return {C.Reg, Infinity};
  if (C.Kind != Constraint::RegClass)
    return {0, 0.0};
  FlowSummary Ahead = S.NextUses.lookahead(*Result);
  SmallMapVector<unsigned, double, 4> EdgeVotes;
  bool ThroughHeader = false;
  for (Operand &Use : Result->uses()) {
    BlockEdge *Edge = Use.getEdge();
    if (!Edge)
      continue;
    AllocState *Boundary = entryState(*Edge->Dest);
    Value *TargetValue = Edge->Dest->Arguments[Use.Number];
    unsigned TargetReg = Boundary ? Boundary->getRegister(TargetValue)
                                  : JoinPreferences.lookup(TargetValue);
    if (TargetReg && Regs.contains(C.Class, TargetReg)) {
      EdgeVotes[TargetReg] += weight(*Edge->Source);
      ThroughHeader |= Boundary && Edge->Source == &S.B && isBackEdge(*Edge);
    } else if (!Boundary && !TargetReg && Edge->Dest->Ins.size() > 1 &&
               TargetValue->Type.Kind == Constraint::RegClass) {
      // The home of a join is not known until its first arm is allocated; the
      // loop header behind it, or behind the block it passes the value on
      // to, guides the definitions before that.
      FlowSummary TargetAhead = cursor(*Edge->Dest).lookahead(*TargetValue);
      for (const FlowHint &Hint :
           allocatedHeaderPreferences(TargetValue, true)) {
        if (Regs.contains(C.Class, Hint.Reg) &&
            !clobbered(TargetAhead.MayClobber, Hint.Reg)) {
          EdgeVotes[Hint.Reg] += std::min(edgeWeight(*Edge), Hint.Weight);
          ThroughHeader |= Edge->Source == &S.B;
        }
      }
    }
  }
  // The uses past the block are the header argument's, which the header has
  // weighed when it chose its register.
  int64_t ToEnd = S.NextUses.getDistanceToEnd();
  SmallMapVector<unsigned, double, 4> Votes;
  SmallDenseMap<unsigned, int64_t, 4> Distances;
  for (const FlowHint &Hint : Ahead.Hints) {
    if (ThroughHeader && Hint.Distance >= ToEnd)
      continue;
    if (Regs.contains(C.Class, Hint.Reg))
      Votes[Hint.Reg] = Hint.Weight;
    Distances[Hint.Reg] = Hint.Distance;
  }
  for (auto &[Reg, Weight] : EdgeVotes)
    Votes[Reg] += Weight;
  unsigned Best = 0;
  double BestVotes = 0.0;
  for (auto &[Reg, Weight] : Votes) {
    if (Best) {
      int64_t Distance = Distances.lookup(Reg);
      int64_t BestDistance = Distances.lookup(Best);
      if (std::make_tuple(-Weight, Distance, Regs.getName(Reg)) >=
          std::make_tuple(-BestVotes, BestDistance, Regs.getName(Best)))
        continue;
    }
    Best = Reg;
    BestVotes = Weight;
  }
  auto Inherited = S.TiedPreferences.find(Result);
  if (Inherited != S.TiedPreferences.end() &&
      Inherited->second.second >= BestVotes)
    return Inherited->second;
  if (Best && Regs.contains(C.Class, Best))
    return {Best, BestVotes};
  return {0, 0.0};
}

// Pass known edge destinations backwards through dying tied operands, and
// through the dying operands that the tied one commutes with.
void Allocator::inheritTiedPreferences(RegAllocState &S) {
  double Weight = weight(S.B);
  for (Operation *Op : reverse(S.B.Operations)) {
    for (unsigned Index = 0, E = Op->Operands.size(); Index != E; ++Index) {
      const Constraint &C = Op->Operands[Index]->C;
      if (C.Kind != Constraint::RegClass || C.TiedTo < 0)
        continue;
      SmallVector<Operand *, 3> Candidates = {Op->Operands[Index]};
      SmallVector<Commutation, 4> Swaps;
      Target.getCommutations(*Op, Swaps);
      for (const Commutation &Swap : Swaps) {
        if (Swap.Index0 == Index)
          Candidates.push_back(Op->Operands[Swap.Index1]);
        else if (Swap.Index1 == Index)
          Candidates.push_back(Op->Operands[Swap.Index0]);
      }
      unsigned Reg = 0;
      double Strength = 0.0;
      for (Operand *O : Candidates) {
        if (!O->LastUse)
          continue;
        Value *V = O->get();
        if (V->Type.Kind != Constraint::RegClass)
          continue;
        if (!Reg) {
          std::tie(Reg, Strength) = desire(S, Op->Results[C.TiedTo]);
          if (!Reg)
            break;
        }
        if (Regs.contains(V->Type.Class, Reg))
          S.TiedPreferences[V] = {Reg, std::min(Strength, Weight)};
      }
    }
  }
}

// The ways to commute Op, one that puts an operand dying in the desired
// register in place of the tied operand Index first.
SmallVector<Commutation, 4>
Allocator::commutations(RegAllocState &S, Operation &Op, unsigned Index,
                        unsigned DesiredReg) {
  SmallVector<Commutation, 4> Swaps;
  Target.getCommutations(Op, Swaps);
  if (!DesiredReg || Swaps.size() < 2)
    return Swaps;
  SmallVector<Commutation, 4> Preferred;
  for (const Commutation &Swap : Swaps) {
    unsigned Other = Swap.Index0 == Index ? Swap.Index1 : Swap.Index0;
    Operand *O = Op.Operands[Other];
    Value *Current =
        (Index == Swap.Index0 || Index == Swap.Index1) && O->LastUse
            ? currentValue(S, O->get())
            : nullptr;
    if (Current && Current->Type.Reg == DesiredReg)
      Preferred.push_back(Swap);
  }
  for (const Commutation &Swap : Swaps)
    if (!is_contained(Preferred, Swap))
      Preferred.push_back(Swap);
  return Preferred;
}

// Whether a tied result can just take over the register of its operand, which
// dies here. A copy is only worth making when it lands the result somewhere
// better: in a register the operand may not stay in, or in the one a later
// fixed use wants and can still have.
bool Allocator::tieCoalesces(RegAllocState &S, const Constraint &Tied,
                             const RegUnits &TiedAvoidUnits,
                             unsigned CurrentReg, unsigned DesiredReg,
                             double DesiredWeight) {
  if (!CurrentReg)
    return false;
  if (clobbered(TiedAvoidUnits, CurrentReg) &&
      survivorExists(TiedAvoidUnits, Tied.Class))
    return false;
  if (!Regs.contains(Tied.Class, CurrentReg))
    return false;
  if (!DesiredReg || DesiredReg == CurrentReg)
    return true;
  // The copy runs as often as the operation: a use that wants the result
  // elsewhere has to run as often to pay for it.
  if (DesiredWeight < weight(S.B))
    return true;
  return !available(S.AssignedUnits, DesiredReg);
}

bool Allocator::survivorExists(const RegUnits &AvoidUnits, unsigned Class) {
  for (MCPhysReg Reg : Regs.getMembers(Class))
    if (!clobbered(AvoidUnits, Reg))
      return true;
  return false;
}

// The units a definition of V should keep clear of. Most constants are cheap
// to recreate; one that a loop entry would recreate every time is not.
RegUnits Allocator::avoidUnits(RegAllocState &S, Value *V) {
  Value *Original = origin(V);
  bool Rematerializable = isRematerializable(Original);
  if (Rematerializable && (!LoopRematerialization.contains(Original) ||
                           rematerializationCost(S, Original) <=
                               4.0 * weight(*Original->getBlock())))
    return RegUnits();
  FlowSummary Ahead = S.NextUses.lookahead(*Original);
  return Rematerializable ? Ahead.MayClobber : Ahead.AffinityClobbers;
}

// What the results that V hands its register to must avoid: a value read
// once, by a tied operand of an operation of this block, passes its register
// to that result, and that one perhaps on to the next.
RegUnits Allocator::tiedChainAvoidUnits(RegAllocState &S, Value *V) {
  constexpr unsigned TiedChainDepth = 4;
  RegUnits Units;
  Value *Current = V;
  auto PositionOf = [&](Operation *Op) {
    return std::max<int64_t>(Flow->getPosition(*Op), 0);
  };
  for (unsigned I = 0; I != TiedChainDepth; ++I) {
    Operand *Last = nullptr;
    for (Operand &Use : Current->uses()) {
      Operation *Reader = Use.getOperation();
      if (!Reader || Reader->Parent != &S.B) {
        Last = nullptr;
        break;
      }
      if (!Last || PositionOf(Reader) > PositionOf(Last->getOperation()))
        Last = &Use;
    }
    if (!Last)
      break;
    Operation *Op = Last->getOperation();
    const Constraint &C = Last->C;
    if (C.Kind != Constraint::RegClass || C.TiedTo < 0)
      break;
    if (any_of(Current->uses(), [&](Operand &Use) {
          return &Use != Last && Use.getOperation() == Op;
        }))
      break;
    Current = Op->Results[C.TiedTo];
    if (Current->Type.Kind != Constraint::RegClass)
      break;
    Units |= S.NextUses.lookahead(*Current).AffinityClobbers;
  }
  return Units;
}

// Keep survival across block arguments from evicting a loop invariant: if no
// preferred survivor is free, use a free register that is safe for this
// value's own life.
RegUnits Allocator::fallbackClobbers(RegAllocState &S, Value *V, unsigned Class,
                                     const RegUnits &AvoidUnits) {
  if (!AvoidUnits.any() || getLoop(S.B)->Depth == 0)
    return AvoidUnits;
  unsigned Free =
      availableFromClass(S.AssignedUnits, Class, AvoidUnits, getCheaper(Class));
  if (!Free || !clobbered(AvoidUnits, Free))
    return AvoidUnits;
  RegUnits Actual = S.NextUses.lookahead(*V).MayClobber;
  unsigned Fallback =
      availableFromClass(S.AssignedUnits, Class, Actual, getCheaper(Class));
  if (Fallback && !clobbered(Actual, Fallback))
    return Actual;
  return AvoidUnits;
}

// Of Clobbers, those inside the loop being allocated: a value defined in a
// loop may take a register that is only clobbered after the loop is left.
RegUnits Allocator::loopLocalClobbers(RegAllocState &S,
                                      const RegUnits &Clobbers) {
  Loop *L = getLoop(S.B);
  if (!L)
    return Clobbers;
  return Clobbers & loopClobbers(*L);
}

// The registers of the other arguments of the blocks Result feeds: of a block
// whose entry state is known, and of a join in front of a loop header by the
// registers the header holds their values in.
RegUnits Allocator::argumentUnits(RegAllocState &S, Value *Result) {
  RegUnits Units;
  for (Operand &Use : Result->uses()) {
    BlockEdge *Edge = Use.getEdge();
    if (!Edge)
      continue;
    Block &Dest = *Edge->Dest;
    AllocState *Boundary = entryState(Dest);
    if (!Boundary) {
      if (Dest.Ins.size() > 1)
        Units |= joinArgumentUnits(Dest, Use.Number);
      continue;
    }
    for (unsigned Number = 0, E = Dest.Arguments.size(); Number != E;
         ++Number) {
      if (Number == Use.Number)
        continue;
      if (unsigned Reg = Boundary->getRegister(Dest.Arguments[Number]))
        Units |= units(Reg);
    }
  }
  return Units;
}

RegUnits Allocator::joinArgumentUnits(Block &Join, unsigned Skip) {
  RegUnits Units;
  for (unsigned Number = 0, E = Join.Arguments.size(); Number != E; ++Number) {
    Value *Argument = Join.Arguments[Number];
    if (Number == Skip || Argument->Type.Kind != Constraint::RegClass)
      continue;
    unsigned Reg = JoinPreferences.lookup(Argument);
    if (!Reg) {
      SmallVector<FlowHint, 2> Hints = allocatedHeaderPreferences(Argument);
      const FlowHint *Heaviest = nullptr;
      for (const FlowHint &Hint : Hints)
        if (!Heaviest || Hint.Weight > Heaviest->Weight)
          Heaviest = &Hint;
      if (Heaviest)
        Reg = Heaviest->Reg;
    }
    if (Reg)
      Units |= units(Reg);
  }
  return Units;
}

// A free register that is no other argument's, for a value that feeds a block
// argument but cannot have that argument's register; 0 leaves the choice to
// takeRegister().
unsigned Allocator::freeBesideArguments(RegAllocState &S, Value *Result,
                                        unsigned Class,
                                        const RegUnits &AvoidUnits) {
  RegUnits Units = argumentUnits(S, Result);
  if (!Units.any())
    return 0;
  RegUnits Avoid = AvoidUnits | Units;
  unsigned Reg =
      availableFromClass(S.AssignedUnits, Class, Avoid, getCheaper(Class));
  if (!Reg || clobbered(Avoid, Reg))
    return 0;
  return Reg;
}

// The registers Op takes from a value living across it: those it clobbers and
// those it reads or writes as fixed operands.
RegUnits Allocator::operationClobbers(Operation &Op) {
  RegUnits Clobbers = getClobberedUnits(Op, Regs);
  for (Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::FixedReg)
      Clobbers |= units(O->C.Reg);
  return Clobbers;
}

// A free register of Class, one outside AvoidUnits if there is one. With
// Cheaper, a subclass and a count, those of the subclass come first while
// more than the count of them are free, and the others first once fewer are.
unsigned
Allocator::availableFromClass(const RegUnits &AssignedUnits, unsigned Class,
                              const RegUnits &AvoidUnits,
                              const std::pair<unsigned, unsigned> *Cheaper) {
  unsigned Fallback = 0;
  auto Try = [&](unsigned Reg) {
    if (!available(AssignedUnits, Reg))
      return false;
    if (!clobbered(AvoidUnits, Reg))
      return true;
    if (!Fallback)
      Fallback = Reg;
    return false;
  };
  ArrayRef<MCPhysReg> Members = Regs.getMembers(Class);
  if (Cheaper) {
    auto [SubClass, Reserve] = *Cheaper;
    ArrayRef<MCPhysReg> SubMembers = Regs.getMembers(SubClass);
    unsigned Free = count_if(SubMembers, [&](MCPhysReg Reg) {
      return available(AssignedUnits, Reg);
    });
    if (Free <= Reserve) {
      for (MCPhysReg Reg : Members)
        if (!Regs.contains(SubClass, Reg) && Try(Reg))
          return Reg;
      for (MCPhysReg Reg : SubMembers)
        if (Try(Reg))
          return Reg;
      return Fallback;
    }
  }
  for (MCPhysReg Reg : Members)
    if (Try(Reg))
      return Reg;
  return Fallback;
}

// The value that names the register of V right now, which may be a reload or
// a recreation; null if V is in its slot or has to be recreated.
Value *Allocator::currentValue(RegAllocState &S, Value *V) {
  return S.Current.lookup(origin(V));
}

// A new value with the contents of V in front of Before, for a register of
// Class: a copy, or the definition executed again where that is no dearer
// than a move. A class of smaller registers takes a copy of the part they
// hold.
Value *Allocator::duplicateValue(Operation &Before, Value *V, unsigned Class) {
  Value *Original = origin(V);
  Operation *Owner = Original->getDefiningOperation();
  if (Owner && Owner->hasTrait(Trait::AsCheapAsMove) &&
      isRematerializable(Original) && !narrower(Original, Class))
    return &Target.rematerialize(Before, *Original);
  return &Target.makeCopy(Before, *V, Class);
}

// Whether the registers of Class are smaller than those of the class of V.
bool Allocator::narrower(Value *V, unsigned Class) {
  return Class != NoClass && V->Type.Kind == Constraint::RegClass &&
         classUnits(Class) < classUnits(V->Type.Class);
}

// How many register units a register of Class has.
unsigned Allocator::classUnits(unsigned Class) {
  auto [It, New] = ClassUnitCounts.try_emplace(Class, 0);
  if (New)
    for (MCPhysReg Reg : Regs.getMembers(Class))
      It->second = std::max(It->second, popcount(units(Reg)));
  return It->second;
}
