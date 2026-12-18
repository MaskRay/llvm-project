//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: what the walk over the blocks leaves to do. Spilled
// values that a loop does not read lose their registers in it, the joins of
// small conditionals get a shared home for their arguments, a loop header
// shares a spare register with the value its back edge carries, and the
// driver.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Whether only the edge of an endless loop that is never taken leads to B.
static bool neverReached(Block &B) {
  if (B.Ins.size() != 1)
    return false;
  BlockEdge *Edge = B.Ins[0];
  Block &Source = *Edge->Source;
  return !Source.Operations.empty() &&
         Source.Operations.back()->Name == &GenericOp::LoopInfinite &&
         Source.Outs[1] == Edge;
}

namespace {
// Drops the register obligations of spilled values that a loop does not
// read. Allocation may have reserved their registers, but no instruction of
// the loop depends on them: the store has to dominate every path through the
// loop, and reconciliation restores them on the way to a use outside.
struct UnusedLoopValues {
  Allocator &A;
  DenseMap<Block *, ValueSet> Reads;
  std::vector<std::pair<Block *, Value *>> Propagated;
  // Per join with a register to drop, its predecessors that still bring one.
  DenseMap<Block *, DenseMap<Value *, int>> Blocked;
  // The states that name a boundary parameter as the holder of a value.
  using ParameterUsers =
      DenseMap<std::pair<Value *, Value *>, std::vector<AllocState *>>;
  std::optional<ParameterUsers> Users;

  explicit UnusedLoopValues(Allocator &A) : A(A) {}

  bool forget(Block &B, Value *V) {
    AllocState &Entry = *A.entryState(B);
    AllocState &Exit = *A.exitState(B);
    bool Exited = Exit.Register.contains(V);
    bool Entered = Entry.Register.contains(V);
    if (Entered) {
      Entry.Register.erase(V);
      Entry.InMemory.insert(V);
    }
    if (Exited) {
      Exit.Register.erase(V);
      Exit.InMemory.insert(V);
    }
    if (Entered || Exited)
      for (BlockEdge *Edge : B.Outs) {
        auto Waiting = Blocked.find(Edge->Dest);
        if (Exited && Waiting != Blocked.end()) {
          auto Missing = Waiting->second.find(V);
          if (Missing != Waiting->second.end() && Missing->second > 0)
            --Missing->second;
        }
        Propagated.push_back({Edge->Dest, V});
      }
    return Entered || Exited;
  }

  // Whether another edge out of the source of Edge leads to a block that
  // does not expect V in a register.
  bool siblingEdgeLacks(BlockEdge &Edge, Value *V) {
    for (BlockEdge *Other : Edge.Source->Outs) {
      AllocState *Entry = A.entryState(*Other->Dest);
      if (Entry && Other != &Edge && !Entry->Register.contains(V))
        return true;
    }
    return false;
  }

  void indexUsers() {
    Users.emplace();
    ValueSet Parameters;
    for (auto &[B, Originals] : A.BoundaryParameters)
      for (auto &[Original, Parameter] : Originals)
        Parameters.insert(Parameter);
    auto Index = [&](AllocState &Boundary) {
      for (auto &[Original, Representative] : Boundary.Current)
        if (Parameters.contains(Representative))
          (*Users)[{Original, Representative}].push_back(&Boundary);
    };
    for (auto &Entry : A.EntryStates)
      Index(*Entry.second);
    for (auto &Entry : A.ExitStates)
      Index(*Entry.second);
  }

  // Reload V at the top of B instead of on its one incoming edge, which
  // holds it only in memory. The reads of the block were allocated against
  // the parameter that carries the value in; they read the reload instead,
  // which takes the register of the parameter.
  void restoreAtEntry(Block &B, Value *V) {
    AllocState &Entry = *A.entryState(B);
    unsigned Reg = Entry.getRegister(V);
    Value *Parameter = nullptr;
    auto Parameters = A.BoundaryParameters.find(&B);
    if (Parameters != A.BoundaryParameters.end())
      Parameter = Parameters->second.lookup(V);
    if (!Reg || !Parameter)
      return;
    auto Forget = [&] {
      Entry.Register.erase(V);
      Entry.InMemory.insert(V);
      Entry.Current.erase(V);
    };
    if (neverReached(B) && A.SpillInfos.contains(V)) {
      // The trap reads this value only to keep its home live for unwinding:
      // it names the slot, without code.
      Operation *Terminator = B.getTerminator();
      StackObject *Slot = A.SpillInfos.find(V)->second;
      while (Parameter->hasUses()) {
        Operand &Use = *Parameter->uses().begin();
        assert(Use.getOperation() == Terminator);
        DenseMap<unsigned, unsigned> Moved;
        Terminator =
            A.Target.foldReload(*Terminator, Use.Number, *Slot, {}, {}, Moved);
        assert(Terminator);
      }
      Forget();
      return;
    }
    Value *Reloaded = A.emitRestore(topOf(B), V, Reg);
    A.standIn(Reloaded, V);
    Parameter->replaceAllUsesWith(*Reloaded);
    Forget();
    if (!Users)
      indexUsers();
    auto It = Users->find({V, Parameter});
    if (It == Users->end())
      return;
    for (AllocState *Boundary : It->second) {
      auto Current = Boundary->Current.find(V);
      if (Current != Boundary->Current.end() && Current->second == Parameter)
        Current->second = Reloaded;
    }
    Users->erase(It);
  }

  void run() {
    for (auto &Entry : A.EntryStates) {
      Block *B = Entry.first;
      ValueSet &Read = Reads[B];
      for (Operation *Op : B->Operations)
        for (Operand *O : Op->Operands)
          Read.insert(A.origin(O->get()));
      for (BlockEdge *Edge : B->Outs) {
        for (Operand *O : Edge->Operands)
          Read.insert(A.origin(O->get()));
        auto Pending = A.PendingTransfers.find(Edge);
        if (Pending != A.PendingTransfers.end())
          for (const Transfer &T : Pending->second)
            Read.insert(A.origin(T.Source));
      }
    }
    std::vector<Loop *> Pending = {&A.Loops->getRoot()};
    while (!Pending.empty()) {
      Loop *L = Pending.back();
      Pending.pop_back();
      for (Loop::Member M : L->Members)
        if (auto *Child = dyn_cast<Loop *>(M))
          Pending.push_back(Child);
      if (L->Depth == 0)
        continue;
      auto &Members = A.LoopMembers.find(L)->second;
      ValueSet Used;
      CompensatedSum EntryWeight;
      MapVector<Value *, std::vector<Block *>> RegisterBlocks;
      for (Block *B : Members) {
        auto &Read = Reads[B];
        Used.insert(Read.begin(), Read.end());
        for (BlockEdge *Edge : B->Ins)
          if (!Members.contains(Edge->Source))
            EntryWeight.add(A.edgeWeight(*Edge));
        AllocState &Entry = *A.entryState(*B);
        for (auto &[V, Reg] : Entry.Register)
          RegisterBlocks[V].push_back(B);
        for (auto &[V, Reg] : A.exitState(*B)->Register)
          if (!Entry.Register.contains(V))
            RegisterBlocks[V].push_back(B);
      }
      // Only actual register obligations are visited.
      for (auto &Info : A.SpillInfos) {
        Value *V = Info.first;
        auto Retaining = RegisterBlocks.find(V);
        if (Retaining == RegisterBlocks.end() || Used.contains(V) ||
            is_contained(A.DemotedArguments, V) ||
            Members.contains(V->getBlock()))
          continue;
        if (none_of(Members, [&](Block *B) {
              return A.exitState(*B)->InMemory.contains(V);
            }))
          continue;
        bool HasPoints = false;
        CompensatedSum PointWeight;
        auto Points = A.SpillPoints.find(V);
        if (Points != A.SpillPoints.end())
          for (const SpillPoint &Point : Points->second)
            if (Members.contains(Point.B)) {
              HasPoints = true;
              PointWeight.add(A.weight(*Point.B));
            }
        // Evicted only on paths rarer than the entry of the loop: the store
        // there and the restore on the way back to the header cost less
        // than a store on every entry and a reload behind the loop.
        if (HasPoints && PointWeight.get() < EntryWeight.get())
          continue;
        // Nothing in this loop took its register: there is nothing to
        // restore on the back edges.
        if (all_of(Members, [&](Block *B) {
              return A.entryState(*B)->Register.contains(V) &&
                     A.exitState(*B)->Register.contains(V);
            }))
          continue;
        bool Changed = false;
        for (Block *B : Retaining->second)
          Changed |= forget(*B, V);
        if (Changed)
          A.Displaced.insert(V);
      }
    }

    // Go on through exit blocks that do not read the value, so that restores
    // come near the first real use, not on the branch that leaves the loop.
    // Paths that bypass the loop stay in registers if any predecessor still
    // supplies one. The block that reads the value gets its reload at its top
    // when it has one predecessor whose branch has another successor that
    // does not want the value in a register.
    while (!Propagated.empty()) {
      auto [B, V] = Propagated.back();
      Propagated.pop_back();
      if (V->getBlock() == B)
        continue;
      bool Read = Reads[B].contains(V);
      if (B->Ins.size() == 1) {
        AllocState &Boundary = *A.exitState(*B->Ins[0]->Source);
        if (!Boundary.InMemory.contains(V) || Boundary.Register.contains(V))
          continue;
        if (Read) {
          if (siblingEdgeLacks(*B->Ins[0], V))
            restoreAtEntry(*B, V);
          continue;
        }
      } else if (!B->Ins.empty()) {
        if (Read || (!A.entryState(*B)->Register.contains(V) &&
                     !A.exitState(*B)->Register.contains(V)))
          continue;
        auto &Waiting = Blocked[B];
        auto [Missing, New] = Waiting.try_emplace(V, 0);
        if (New)
          for (BlockEdge *Edge : B->Ins) {
            AllocState &Boundary = *A.exitState(*Edge->Source);
            if (Boundary.Register.contains(V)) {
              ++Missing->second;
            } else if (!Boundary.InMemory.contains(V)) {
              Missing->second = -1;
              break;
            }
          }
        if (Missing->second)
          continue;
      } else if (Read) {
        continue;
      }
      forget(*B, V);
    }
  }
};
} // namespace

void Allocator::keepUnusedLoopValuesInMemory() {
  UnusedLoopValues(*this).run();
}

// The joins of small conditional regions whose only exit they are: every
// edge of the region goes to the join or to a block that the head strictly
// dominates, and an edge back in the order is the back edge of a loop inside
// the region. At most 32 blocks are walked.
DenseSet<Block *> Allocator::hammockJoins() {
  std::vector<Block *> Order = cfgRPO(F);
  DenseMap<Block *, unsigned> Positions;
  for (unsigned I = 0, E = Order.size(); I != E; ++I)
    Positions[Order[I]] = I;
  const DomTree &DT = *Dominators;
  DenseSet<Block *> Joins;
  for (Block *Join : Order) {
    if (Join->Ins.size() < 2 || Join->Ins.size() > 8)
      continue;
    auto *HeadNode = DT.getNode(Join)->getIDom();
    Block *Head = HeadNode ? HeadNode->getBlock() : nullptr;
    if (!Head || Head->Outs.size() != 2)
      continue;
    if (any_of(Join->Ins, [&](BlockEdge *Edge) {
          return DT.dominates(Join, Edge->Source);
        }))
      continue;
    std::vector<Block *> Pending = {Head};
    DenseSet<Block *> Seen;
    bool Valid = true;
    while (!Pending.empty() && Valid) {
      Block *B = Pending.back();
      Pending.pop_back();
      if (B == Join || !Seen.insert(B).second)
        continue;
      if (Seen.size() > 32 || B->Outs.empty()) {
        Valid = false;
        break;
      }
      for (BlockEdge *Edge : B->Outs) {
        Block *Dest = Edge->Dest;
        if (Dest == Join) {
          if (Positions[B] < Positions[Join])
            continue;
          Valid = false;
          break;
        }
        if (Dest == Head || !DT.dominates(Head, Dest) ||
            (Positions[Dest] <= Positions[B] && !DT.dominates(Dest, B))) {
          Valid = false;
          break;
        }
        Pending.push_back(Dest);
      }
    }
    if (Valid)
      Joins.insert(Join);
  }
  return Joins;
}

// The first allocated edge into such a join gives its arguments a home that
// later definitions consult before they choose a register.
void Allocator::recordJoinPreferences(Block &B,
                                      const DenseSet<Block *> &Joins) {
  AllocState &Boundary = *exitState(B);
  for (BlockEdge *Outgoing : B.Outs) {
    BlockEdge *Edge = Outgoing;
    // A block that only jumps on the other arm need not be allocated first:
    // it changes no registers.
    Block *Bypass = Edge->Dest;
    bool Bypassed = false;
    if (!Joins.contains(Bypass) && Bypass->Ins.size() == 1 &&
        Bypass->Outs.size() == 1 && Bypass->Operations.size() == 1 &&
        Bypass->getTerminator()->Results.empty() &&
        Bypass->getTerminator()->Name->Shape == ControlFlow::Jump) {
      Edge = Bypass->Outs[0];
      Bypassed = true;
    }
    if (!Joins.contains(Edge->Dest))
      continue;
    for (unsigned I = 0, E = Edge->Operands.size(); I != E; ++I) {
      Value *V = Edge->Operands[I]->get();
      Value *Argument = Edge->Dest->Arguments[I];
      if (Bypassed && V->Owner == Bypass)
        V = Outgoing->Operands[V->Number]->get();
      // A fixed argument is at home in its own register.
      unsigned Reg = Argument->Type.Kind == Constraint::FixedReg
                         ? Argument->Type.Reg
                         : Boundary.getRegister(origin(V));
      if (!Reg)
        continue;
      // An arm that brings the argument in the home of the next join, which
      // this one passes it on to, saves the copy between the two.
      auto [It, Inserted] = JoinPreferences.try_emplace(Argument, Reg);
      if (!Inserted && It->second != Reg &&
          any_of(Argument->uses(), [&](Operand &Use) {
            BlockEdge *Onward = Use.getEdge();
            return Onward && Onward->Source == Edge->Dest &&
                   JoinPreferences.lookup(
                       Onward->Dest->Arguments[Use.Number]) == Reg;
          }))
        It->second = Reg;
    }
  }
}

// The classes that Reads ask for; false if one of them is tied or fixed.
static bool untiedReadClasses(ArrayRef<Operand *> Reads,
                              SmallVectorImpl<unsigned> &Classes) {
  for (Operand *Use : Reads) {
    if (Use->C.Kind != Constraint::RegClass || Use->C.TiedTo >= 0)
      return false;
    Classes.push_back(Use->C.Class);
  }
  return true;
}

// Let an argument that only the header reads and the value its back edges
// carry, which is defined behind its last read, share a register nothing
// else in the header uses: that saves the copy on the back edge for one on
// the entry.
void Allocator::coalesceHeaderRegisters(RegAllocState &S, Block &B) {
  Loop *L = getLoop(B);
  if (L->Depth == 0 || L->getHeader() != &B)
    return;
  auto &Members = LoopMembers.find(L)->second;
  SmallVector<BlockEdge *, 4> BackEdges;
  CompensatedSum BackWeight, EntryWeight;
  for (BlockEdge *Edge : B.Ins)
    if (Members.contains(Edge->Source)) {
      BackEdges.push_back(Edge);
      BackWeight.add(edgeWeight(*Edge));
    }
  for (BlockEdge *Edge : B.Ins)
    if (!Members.contains(Edge->Source))
      EntryWeight.add(edgeWeight(*Edge));
  if (BackWeight.get() <= EntryWeight.get())
    return;
  DenseMap<Operation *, unsigned> Positions;
  AllocState &Entry = *entryState(B);
  RegUnits Occupied = assignedUnits(Entry) | UnallocatableUnits;
  for (unsigned I = 0, E = B.Operations.size(); I != E; ++I) {
    Operation *Op = B.Operations[I];
    Positions[Op] = I;
    Occupied |= operationClobbers(*Op);
    for (Value *Result : Op->Results)
      if (unsigned Reg = Result->Type.assignedReg())
        Occupied |= units(Reg);
    for (Operand *O : Op->Operands)
      if (unsigned Reg = O->get()->Type.assignedReg())
        Occupied |= units(Reg);
  }
  auto ReadsIn = [&](Value *V, SmallVectorImpl<Operand *> &Reads) {
    for (Operand &Use : V->uses())
      if (Use.getOperation() && Use.getOperation()->Parent == &B)
        Reads.push_back(&Use);
  };
  ValueSet MovedSources;
  for (Value *Argument : blockArguments(B)) {
    Constraint &Type = Argument->Type;
    if (Type.Kind != Constraint::RegClass ||
        !Entry.Register.contains(Argument) || SpillInfos.contains(Argument) ||
        S.Register.contains(Argument))
      continue;
    SmallVector<Operand *, 4> Reads;
    ReadsIn(Argument, Reads);
    if (Reads.empty() || Reads.size() != Argument->getNumUses())
      continue;
    SmallVector<unsigned, 8> Classes;
    if (!untiedReadClasses(Reads, Classes))
      continue;
    Value *Source = nullptr;
    bool OneSource = !BackEdges.empty();
    for (BlockEdge *Edge : BackEdges) {
      Value *Passed = Edge->Operands[Argument->Number]->get();
      if (Source && Source != Passed)
        OneSource = false;
      Source = Passed;
    }
    if (!OneSource)
      continue;
    Constraint &SourceType = Source->Type;
    Operation *Definition = Source->getDefiningOperation();
    if (MovedSources.contains(Source) || !Definition ||
        Definition->Parent != &B)
      continue;
    unsigned LastRead = 0;
    for (Operand *Use : Reads)
      LastRead = std::max(LastRead, Positions[Use->getOperation()]);
    if (Positions[Definition] <= LastRead ||
        SourceType.Kind != Constraint::RegClass || SourceType.TiedTo >= 0 ||
        SpillInfos.contains(Source) || S.Current.lookup(Source) != Source ||
        S.Register.find(Source)->second == Entry.getRegister(Argument))
      continue;
    SmallVector<Operand *, 4> SourceReads;
    ReadsIn(Source, SourceReads);
    if (!untiedReadClasses(SourceReads, Classes))
      continue;
    for (MCPhysReg Reg : Regs.getMembers(Type.Class)) {
      if (!available(Occupied, Reg) || !Regs.contains(SourceType.Class, Reg) ||
          any_of(Classes,
                 [&](unsigned Class) { return !Regs.contains(Class, Reg); }))
        continue;
      freeRegister(S, Source, S.Register.find(Source)->second);
      Type.Reg = Reg;
      Entry.Register[Argument] = Reg;
      SourceType.Reg = Reg;
      assignRegister(S, Source, Reg);
      Occupied |= units(Reg);
      MovedSources.insert(Source);
      break;
    }
  }
}

Allocator::Allocator(MIFunction &F, RegAllocTarget &Target)
    : F(F), Target(Target), Regs(F.Module->Tgt.getRegisters()),
      UnallocatableUnits(Target.Unallocatable),
      UnallocatableModeled(Target.UnallocatableModeled) {}

double Allocator::weight(Block &B) {
  return std::min(CurrentFrequencies->get(B), 1000000.0);
}

void Allocator::run() {
  assert(F.hasProperty(FunctionProperty::Scheduled));
  Live = std::make_unique<Liveness>(F);
  Loops = std::make_unique<LoopTree>(F);
  NumLoopBlocks = F.getNumBlockNumbers();
  Probabilities = std::make_unique<BranchProbabilities>(*Loops);
  Frequencies = std::make_unique<BlockFrequencies>(*Loops, *Probabilities);
  CurrentProbabilities = Probabilities.get();
  CurrentFrequencies = Frequencies.get();
  // Only loops ask for the pressure, of their own blocks.
  DenseSet<const Block *> InLoops;
  for (Block *B : F.Blocks)
    if (Loop *L = getLoop(*B); L && L->Depth)
      InLoops.insert(B);
  std::optional<RegisterPressure> Pressure;
  if (!Target.PressureBanks.empty() && !InLoops.empty())
    Pressure = computeRegisterPressure(F, Target.PressureBanks, InLoops);
  if (Pressure && Target.CarryLoopInvariants &&
      carryLoopInvariants(
          F, *Pressure, *Loops, *Frequencies, Target,
          [](const Value &V) { return isRematerializable(&V); }, Carried)) {
    Live = std::make_unique<Liveness>(F);
    Pressure = computeRegisterPressure(F, Target.PressureBanks, InLoops);
  }
  Flow = std::make_unique<FlowInfo>(
      F, *Live, *Loops, *Frequencies,
      [&](const Value &V) { return Target.getCopyClass(V); });
  computeValueOrder();
  prepareLoopCosts(Pressure ? &*Pressure : nullptr);
  callReloads();
  coalesceSpillSlots();

  std::vector<BlockEdge *> Edges;
  DenseSet<Block *> Joins = hammockJoins();
  for (Block *B : cfgRPO(F)) {
    FlowCursor NextUses = cursor(*B);
    AllocState &Entry = setEntryState(*B, computeEntryState(*B, NextUses));
    // Each edge is recorded once, when both of its ends are allocated.
    for (BlockEdge *Edge : B->Ins)
      if (AllocatedBlocks.contains(Edge->Source))
        Edges.push_back(Edge);

    RegAllocState State(*this, *B, UnallocatableUnits, NextUses);
    seedState(State, Entry);
    allocateBlock(State, *B);
    coalesceHeaderRegisters(State, *B);
    setExitState(*B, snapshot(State));
    recordJoinPreferences(*B, Joins);
    for (BlockEdge *Edge : B->Outs)
      if (AllocatedBlocks.contains(Edge->Dest))
        Edges.push_back(Edge);
  }

  keepUnusedLoopValuesInMemory();
  isolateEdgeMoves(Edges);
  for (BlockEdge *Edge : Edges)
    reconcileFrom(*Edge);

  // Last, so that every eviction point is on record before the stores that
  // have to reach them are placed.
  emitDeferredSpills();
  for (Value *Argument : DemotedArguments) {
    (void)Argument;
    assert(!Argument->hasUses() && "argument in memory is still read");
  }
  for (auto &[B, Parameters] : BoundaryParameters)
    for (auto &[V, Parameter] : Parameters)
      if (!entryState(*B)->Register.contains(V)) {
        assert(!Parameter->hasUses());
        removeBlockArgument(*Parameter);
      }
  simplifyBoundaryParameters();
  // Before the folds: a restore that the store which goes read as well may
  // fold into its other reader.
  DenseSet<StackObject *> Slots;
  for (auto &Info : SpillInfos)
    Slots.insert(Info.second);
  removeFilledStores(F, Slots, Target);
  foldAllocatedReloads();
  // Allocation leaves values nobody reads: a chain of preservation copies
  // that a later spill made unnecessary, a definition every use of which got
  // its own recreation, and block arguments for restored values that the
  // block evicted before reading.
  removeDeadCode(F);
  if (foldAllocatedConstants())
    removeDeadCode(F);
}

void lindwurm::allocateRegisters(MIFunction &F, RegAllocTarget &Target) {
  Allocator(F, Target).run();
}
