//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: the moves, stores and loads on an edge that turn the
// state its source block ends in into the state its destination starts
// from, and which edges need a block of their own for them.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Store the register of V into the slot of TargetValue. Unlike the store of
// an eviction this one cannot move: it belongs to one edge.
void Allocator::emitStore(Operation &At, Value *V, Value *TargetValue) {
  Target.spill(At, *V, *stackObject(TargetValue));
}

// Restore Source into Reg from its slot or by its definition.
Value *Allocator::emitRestore(Operation &At, Value *Source, unsigned Reg) {
  Value *Reloaded = isRematerializable(Source)
                        ? &Target.rematerialize(At, *Source)
                        : &Target.reload(At, *SpillInfos.find(Source)->second);
  setRegister(Reloaded, Reg);
  return Reloaded;
}

// Give a value that edge code or a restore made the register it is in. It
// starts in the class of the value it stands for, which the readers of that
// one may have narrowed; they do not read the new value, so it may be in any
// register its instruction writes.
void Allocator::setRegister(Value *V, unsigned Reg) {
  Constraint &Type = V->Type;
  assert(Type.Kind == Constraint::RegClass);
  if (!Regs.contains(Type.Class, Reg)) {
    unsigned Wider = Target.getWiderResult(*V);
    Type.Class = Wider != NoClass ? Wider : Target.getWrittenClass(*V);
  }
  assert(Regs.contains(Type.Class, Reg));
  Type.Reg = Reg;
}

// Copy V into Reg as a new value.
Value *Allocator::emitMove(Operation &At, Value *V, unsigned Reg) {
  Value *Copy = duplicateValue(At, V);
  setRegister(Copy, Reg);
  return Copy;
}

namespace {
// Pending transfers by the register they end in, in the order they were
// first entered.
class RegTransfers {
  SmallVector<std::pair<unsigned, Transfer>, 8> Entries;

public:
  auto begin() const { return Entries.begin(); }
  auto end() const { return Entries.end(); }
  bool empty() const { return Entries.empty(); }
  const Transfer *find(unsigned Reg) const {
    for (auto &Entry : Entries)
      if (Entry.first == Reg)
        return &Entry.second;
    return nullptr;
  }
  void set(unsigned Reg, const Transfer &T) {
    for (auto &Entry : Entries)
      if (Entry.first == Reg) {
        Entry.second = T;
        return;
      }
    Entries.push_back({Reg, T});
  }
  bool take(unsigned Reg, Transfer &T) {
    for (auto &Entry : Entries)
      if (Entry.first == Reg) {
        T = Entry.second;
        Entries.erase(&Entry);
        return true;
      }
    return false;
  }
};

// The parallel copy of one edge. Registers and slots both take part: stack
// writes come behind all pending reads of the old contents of their slot,
// a cycle of slots is broken with a temporary slot or an early load, stack
// copies finish before the permutation of the registers, and the final loads
// read the preserved sources.
struct EdgeReconciler {
  Allocator &A;
  AllocState &Source;
  AllocState &Target;
  Operation &At;
  RegUnits ReservedUnits;

  std::vector<Transfer> Stores, MemoryMoves;
  std::vector<std::pair<Transfer, unsigned>> Loads;
  RegTransfers Moves;
  // Values that are in the register the target wants them in already.
  RegTransfers InPlace;
  // Copies made to break a cycle, and the registers they are in.
  SmallDenseMap<Value *, unsigned, 4> Copied;
  // The registers that moves have filled, which no scratch use may touch.
  RegUnits ArrivedUnits;
  // Physical slots: distinct values can share one, and a loop argument
  // overwrites its old instance.
  DenseSet<StackObject *> WrittenSlots;
  DenseMap<StackObject *, StackObject *> SavedSlots;
  DenseMap<Value *, StackObject *> Parked;

  EdgeReconciler(Allocator &A, AllocState &Source, AllocState &Target,
                 Operation &At, const RegUnits &ReservedUnits)
      : A(A), Source(Source), Target(Target), At(At),
        ReservedUnits(ReservedUnits) {}

  Value *leader(Value *V) const {
    auto It = A.SpillLeader.find(V);
    return It == A.SpillLeader.end() ? V : It->second;
  }
  SpillPoint pointInFront() const {
    unsigned Index = indexOf(At);
    return {At.Parent, Index ? At.Parent->Operations[Index - 1] : nullptr,
            nullptr};
  }
  unsigned holder(Value *V) const {
    if (unsigned Reg = Copied.lookup(V))
      return Reg;
    return Source.getRegister(V);
  }

  // Satisfy the stack copy of the destination independently of its register:
  // a join can inherit both copies from one predecessor where another has
  // only the register.
  void transferMemory(const Transfer &T, unsigned SourceReg) {
    bool SameSlot = leader(T.Source) == leader(T.Target);
    if (Source.InMemory.contains(T.Source) && SameSlot) {
      A.stackObject(T.Target);
      return;
    }
    bool Rematerializable = isRematerializable(T.Source);
    if (T.Source == T.Target &&
        (Source.InMemory.contains(T.Source) || A.Displaced.contains(T.Source) ||
         Rematerializable)) {
      // The slot is filled, by this point or from the definition for a value
      // some boundary displaced, or the successor can recreate the value.
      if (A.Displaced.contains(T.Source) && SourceReg &&
          !Source.InMemory.contains(T.Source) && !Rematerializable) {
        // The edge needs a valid stack copy here, whether or not it keeps
        // the register.
        SpillPoint Point = pointInFront();
        Point.V = Source.representative(T.Source);
        A.DisplacedEdges[T.Source].push_back(Point);
      }
      return;
    }
    if (SourceReg && !A.FilledOnEntry.contains(T.Source) && !Rematerializable &&
        SameSlot) {
      // The value's own slot, which it may share with the argument it is
      // passed to and which another path may fill. A store that dominates
      // this edge serves it as well, so the edge is one more place the slot
      // is needed by, not the place of a store of its own.
      A.stackObject(T.Target);
      A.stackObject(T.Source);
      A.Displaced.insert(T.Source);
      SpillPoint Point = pointInFront();
      Point.V = Source.representative(T.Source);
      A.DisplacedEdges[T.Source].push_back(Point);
      return;
    }
    if (SourceReg)
      Stores.push_back(T);
    else
      MemoryMoves.push_back(T);
  }

  StackObject *readSlot(Value *V) const {
    if (isRematerializable(V))
      return nullptr;
    StackObject *Slot = Parked.lookup(V);
    if (!Slot)
      Slot = A.SpillInfos.find(V)->second;
    auto Saved = SavedSlots.find(Slot);
    return Saved == SavedSlots.end() ? Slot : Saved->second;
  }

  Value *restore(Value *V, unsigned Reg) {
    StackObject *Slot = readSlot(V);
    if (!Slot)
      return A.emitRestore(At, V, Reg);
    Value *Loaded = &A.Target.reload(At, *Slot);
    A.setRegister(Loaded, Reg);
    return Loaded;
  }

  void finishLoad(const Transfer &T, unsigned Reg) {
    Value *Loaded = restore(T.Source, Reg);
    if (T.EdgeOperand)
      T.EdgeOperand->set(Loaded);
  }

  // Preserve a register source without overwriting another value of the
  // edge.
  void park(Value *V) {
    if (Parked.contains(V) || isRematerializable(V))
      return;
    if (Source.InMemory.contains(V)) {
      StackObject *Slot = A.SpillInfos.find(V)->second;
      if (!WrittenSlots.contains(Slot)) {
        Parked[V] = Slot;
        return;
      }
    }
    // A private slot also keeps a completed stack destination intact when a
    // later cycle of registers parks a source.
    StackObject &Slot = A.Target.makeSpillSlot(*V);
    A.Target.spill(At, *Source.representative(V), Slot);
    Parked[V] = &Slot;
  }

  // The registers that may not be overwritten right now: what another
  // successor still needs, what is where the target wants it, and what a
  // pending move has yet to read.
  RegUnits blockedRegisters() const {
    RegUnits Blocked = ReservedUnits | ArrivedUnits;
    for (const Transfer &T : Stores)
      Blocked |= A.units(holder(T.Source));
    for (auto &[Reg, T] : InPlace)
      Blocked |= A.units(Reg);
    for (auto &[Reg, T] : Moves)
      if (unsigned Held = holder(T.Source))
        Blocked |= A.units(Held);
    return Blocked;
  }

  // Swap the value bound for TargetReg with the one in it, which another
  // pending move reads, if the target can swap the two.
  bool swapInto(unsigned TargetReg) {
    Transfer T = *Moves.find(TargetReg);
    unsigned SourceReg = holder(T.Source);
    unsigned OtherReg = 0;
    Transfer Other;
    for (auto &[Reg, Candidate] : Moves)
      if (holder(Candidate.Source) == TargetReg) {
        OtherReg = Reg;
        Other = Candidate;
        break;
      }
    if (!SourceReg || !OtherReg)
      return false;
    std::pair<Value *, Value *> Swapped;
    if (!A.Target.swap(At, *Source.representative(T.Source),
                       *Source.representative(Other.Source), Swapped))
      return false;
    auto [Arrived, DisplacedValue] = Swapped;
    A.setRegister(Arrived, TargetReg);
    A.setRegister(DisplacedValue, SourceReg);
    Transfer Taken;
    Moves.take(TargetReg, Taken);
    ArrivedUnits |= A.units(TargetReg);
    if (T.EdgeOperand)
      T.EdgeOperand->set(Arrived);
    if (OtherReg == SourceReg) {
      // A cycle of two: the occupant has arrived as well.
      Moves.take(OtherReg, Taken);
      ArrivedUnits |= A.units(OtherReg);
      if (Other.EdgeOperand)
        Other.EdgeOperand->set(DisplacedValue);
      return true;
    }
    // The occupant now waits in the register this one left.
    Copied[DisplacedValue] = SourceReg;
    Moves.set(OtherReg, {DisplacedValue, Other.Target, Other.EdgeOperand});
    return true;
  }

  // A register to take one value of a cycle out of the way: one that no
  // pending register move writes either. Final loads run behind the
  // permutation, so their destinations can be borrowed until then.
  unsigned cycleRegister(const Transfer &T) const {
    const Constraint &TargetType = T.Target->Type;
    if (TargetType.Kind != Constraint::RegClass)
      return 0;
    RegUnits Busy = blockedRegisters() | ArrivedUnits | A.UnallocatableUnits;
    for (auto &[Reg, Move] : Moves)
      Busy |= A.units(Reg);
    for (MCPhysReg Reg : A.Regs.getMembers(TargetType.Class))
      if (!A.clobbered(Busy, Reg))
        return Reg;
    return 0;
  }

  // Free a register source, then restore its transfer behind the moves.
  void viaMemory(unsigned TargetReg) {
    Transfer T;
    if (!Moves.take(TargetReg, T))
      InPlace.take(TargetReg, T);
    park(T.Source);
    Loads.push_back({T, TargetReg});
  }

  // A fixed argument can pass through any register a copy may use.
  unsigned scratchClass(const Transfer &T) const {
    const Constraint &Type = T.Source->Type;
    unsigned Class = Type.Kind == Constraint::RegClass
                         ? Type.Class
                         : A.Target.getCopyClass(*T.Source);
    assert(Class != NoClass);
    return Class;
  }

  // Do not occupy the last scratch register of a bank while stack copies or
  // other endangered loads may still need it.
  bool canLoadEarly(const Transfer *T, unsigned Reg) const {
    RegUnits Busy =
        A.UnallocatableUnits | ReservedUnits | ArrivedUnits | A.units(Reg);
    auto HasScratch = [&](const Transfer &Remaining) {
      return any_of(A.Regs.getMembers(scratchClass(Remaining)),
                    [&](MCPhysReg R) { return !A.clobbered(Busy, R); });
    };
    for (const Transfer &Remaining : MemoryMoves)
      if (!HasScratch(Remaining))
        return false;
    for (auto &[Load, LoadReg] : Loads)
      if (&Load != T && WrittenSlots.contains(readSlot(Load.Source)) &&
          !HasScratch(Load))
        return false;
    return true;
  }

  // A register free to clobber, for a value that has to pass through one.
  unsigned scratchRegister(const Transfer &T) {
    unsigned Class = scratchClass(T);
    ArrayRef<MCPhysReg> Members = A.Regs.getMembers(Class);
    while (true) {
      RegUnits Blocked = blockedRegisters();
      for (MCPhysReg Reg : Members)
        if (!A.clobbered(A.UnallocatableUnits, Reg) &&
            !A.clobbered(Blocked, Reg))
          return Reg;
      // Save a source in this bank. Stores are still pending, so they too
      // can keep a register busy and may need a memory source.
      RegUnits UsableUnits;
      for (MCPhysReg Reg : Members)
        if (!A.clobbered(A.UnallocatableUnits | ReservedUnits, Reg))
          UsableUnits |= A.units(Reg);
      auto Occupies = [&](const Transfer &Candidate) {
        unsigned Occupied = holder(Candidate.Source);
        return Occupied && A.clobbered(UsableUnits, Occupied);
      };
      unsigned Victim = 0;
      for (auto &[Reg, Candidate] : Moves)
        if (!Victim && Occupies(Candidate))
          Victim = Reg;
      for (auto &[Reg, Candidate] : InPlace)
        if (!Victim && Occupies(Candidate))
          Victim = Reg;
      if (Victim) {
        viaMemory(Victim);
        continue;
      }
      auto Store = find_if(Stores, Occupies);
      if (Store == Stores.end())
        report_fatal_error("no register to move memory through");
      Transfer Candidate = *Store;
      Stores.erase(Store);
      park(Candidate.Source);
      MemoryMoves.push_back(Candidate);
    }
  }

  void run(ArrayRef<Transfer> Transfers) {
    for (const Transfer &T : Transfers) {
      unsigned SourceReg = Source.getRegister(T.Source);
      unsigned TargetReg = Target.getRegister(T.Target);
      if (T.Source->Owner == &At) {
        // Defined by the terminator itself, behind all edge moves: the
        // registers must agree already.
        assert(SourceReg == TargetReg && TargetReg);
        if (T.EdgeOperand)
          T.EdgeOperand->set(Source.representative(T.Source));
        continue;
      }
      if (!TargetReg || Target.InMemory.contains(T.Target))
        transferMemory(T, SourceReg);
      if (!TargetReg)
        continue;
      if (SourceReg == TargetReg) {
        // Matching registers still need the incoming definition.
        if (T.EdgeOperand)
          T.EdgeOperand->set(Source.representative(T.Source));
        InPlace.set(TargetReg, T);
        continue;
      }
      assert(!A.clobbered(ReservedUnits, TargetReg) &&
             "register is reserved at the terminator");
      if (!SourceReg) {
        Loads.push_back({T, TargetReg});
      } else {
        assert(!Moves.find(TargetReg) && "two values into one register");
        Moves.set(TargetReg, T);
      }
    }

    for (const Transfer &T : Stores)
      WrittenSlots.insert(A.stackObject(T.Target));
    for (const Transfer &T : MemoryMoves)
      WrittenSlots.insert(A.stackObject(T.Target));

    while (!Stores.empty() || !MemoryMoves.empty()) {
      DenseSet<StackObject *> Reads;
      for (const Transfer &T : MemoryMoves)
        if (StackObject *Slot = readSlot(T.Source))
          Reads.insert(Slot);
      for (auto &[T, Reg] : Loads)
        if (StackObject *Slot = readSlot(T.Source))
          Reads.insert(Slot);
      auto ReadyStore = find_if(Stores, [&](const Transfer &T) {
        return !Reads.contains(A.stackObject(T.Target));
      });
      if (ReadyStore != Stores.end()) {
        Transfer T = *ReadyStore;
        Stores.erase(ReadyStore);
        A.emitStore(At, Source.representative(T.Source), T.Target);
        continue;
      }
      auto ReadyMemory = find_if(MemoryMoves, [&](const Transfer &T) {
        StackObject *Slot = A.stackObject(T.Target);
        return !Reads.contains(Slot) || Slot == readSlot(T.Source);
      });
      if (ReadyMemory != MemoryMoves.end()) {
        Transfer T = *ReadyMemory;
        MemoryMoves.erase(ReadyMemory);
        StackObject *Slot = A.stackObject(T.Target);
        if (Slot == readSlot(T.Source))
          continue;
        if (isRematerializable(T.Source) &&
            A.Target.spillConstant(At, *T.Source, *Slot))
          continue;
        unsigned Scratch = scratchRegister(T);
        Value *Loaded = restore(T.Source, Scratch);
        A.emitStore(At, Loaded, T.Target);
        continue;
      }
      // A final load may be the last reader that blocks a stack write.
      // Loading early costs nothing if its register is no longer a source.
      RegUnits Blocked = blockedRegisters();
      auto Early = find_if(Loads, [&](const auto &Load) {
        return WrittenSlots.contains(readSlot(Load.first.Source)) &&
               !A.clobbered(Blocked, Load.second) &&
               canLoadEarly(&Load.first, Load.second);
      });
      if (Early != Loads.end()) {
        auto [T, Reg] = *Early;
        Loads.erase(Early);
        finishLoad(T, Reg);
        ArrivedUnits |= A.units(Reg);
        continue;
      }
      // A cycle of slots, or a load whose register still feeds a pending
      // store: preserve one old slot and redirect every remaining read of it.
      DenseSet<StackObject *> Destinations;
      for (const Transfer &T : Stores)
        Destinations.insert(A.stackObject(T.Target));
      for (const Transfer &T : MemoryMoves)
        Destinations.insert(A.stackObject(T.Target));
      const Transfer *Reader = nullptr;
      for (const Transfer &T : MemoryMoves)
        if (!Reader && Destinations.contains(readSlot(T.Source)))
          Reader = &T;
      for (auto &[T, Reg] : Loads)
        if (!Reader && Destinations.contains(readSlot(T.Source)))
          Reader = &T;
      assert(Reader);
      Transfer T = *Reader;
      StackObject *Slot = readSlot(T.Source);
      unsigned Scratch = scratchRegister(T);
      Value *Loaded = &A.Target.reload(At, *Slot);
      A.setRegister(Loaded, Scratch);
      StackObject &Temporary = A.Target.makeSpillSlot(*T.Source);
      A.Target.spill(At, *Loaded, Temporary);
      SavedSlots[Slot] = &Temporary;
    }

    while (!Moves.empty()) {
      RegUnits Blocked = blockedRegisters();
      SmallVector<unsigned, 8> Ready;
      for (auto &[Reg, T] : Moves)
        if (!A.clobbered(Blocked, Reg))
          Ready.push_back(Reg);
      if (Ready.empty()) {
        // Ordinary copies through a free register come before a swap, which
        // can decode to several dependent micro-operations.
        unsigned TargetReg = Moves.begin()->first;
        Transfer T = Moves.begin()->second;
        if (unsigned Scratch = cycleRegister(T)) {
          Value *Copy =
              A.emitMove(At, Source.representative(T.Source), Scratch);
          Copied[Copy] = Scratch;
          Moves.set(TargetReg, {Copy, T.Target, T.EdgeOperand});
          continue;
        }
        if (swapInto(TargetReg))
          continue;
        viaMemory(TargetReg);
        continue;
      }
      for (unsigned TargetReg : Ready) {
        Transfer T;
        Moves.take(TargetReg, T);
        Value *Moved =
            A.emitMove(At, Source.representative(T.Source), TargetReg);
        ArrivedUnits |= A.units(TargetReg);
        if (T.EdgeOperand)
          T.EdgeOperand->set(Moved);
      }
    }

    for (auto &[T, TargetReg] : Loads)
      finishLoad(T, TargetReg);
  }
};
} // namespace

// Emit what turns Source into TargetState along one edge, in front of At,
// the terminator of the source block. Reserved names the registers that the
// terminator still reads or another successor needs.
void Allocator::reconcileEdge(AllocState &Source, AllocState &TargetState,
                              ArrayRef<Transfer> Transfers, Operation &At,
                              const RegUnits &Reserved) {
  EdgeReconciler(*this, Source, TargetState, At, Reserved).run(Transfers);
}

// Whether allocation places V at all: not a state, and not a value in a
// register that is modeled but never handed out.
bool Allocator::tracked(const Value *V) {
  const Constraint &Type = V->Type;
  if (Type.Kind == Constraint::RegClass)
    return true;
  return Type.Kind == Constraint::FixedReg && !isModeled(Type.Reg);
}

// The arguments of B that need a place.
SmallVector<Value *, 8> Allocator::blockArguments(Block &B) {
  SmallVector<Value *, 8> Arguments;
  for (Value *Argument : B.Arguments)
    if (tracked(Argument) && !Origin.contains(Argument))
      Arguments.push_back(Argument);
  return Arguments;
}

// Everything that has to arrive at the destination of Edge through it. A
// value that lives straight through transfers to itself; a block argument is
// a rename from the operand that feeds it. An argument that went to memory
// kept its transfer when its operand was removed.
std::vector<Transfer> Allocator::edgeTransfers(BlockEdge &Edge) {
  Block &B = *Edge.Dest;
  std::vector<Transfer> Transfers;
  auto Pending = PendingTransfers.find(&Edge);
  if (Pending != PendingTransfers.end())
    Transfers = Pending->second;
  auto Parameters = BoundaryParameters.find(&B);
  for (Value *V : Live->getLiveIn(B)) {
    if (!tracked(V))
      continue;
    Operand *O = nullptr;
    if (Parameters != BoundaryParameters.end()) {
      auto Parameter = Parameters->second.find(V);
      if (Parameter != Parameters->second.end())
        O = Edge.Operands[Parameter->second->Number];
    }
    Transfers.push_back({V, V, O});
  }
  for (Value *Argument : blockArguments(B)) {
    Operand *O = Edge.Operands[Argument->Number];
    // Any bits will do: the argument keeps what its register holds.
    if (isArbitrary(O->get()))
      continue;
    Transfers.push_back({O->get(), Argument, O});
  }
  return Transfers;
}

// The registers at the end of the source of Edge that it may not touch: the
// inputs of the terminator, which edge moves run in front of, and the values
// of the other successors.
RegUnits Allocator::reservedRegisters(BlockEdge &Edge) {
  Block &Predecessor = *Edge.Source;
  RegUnits Reserved;
  for (Operand *O : Predecessor.getTerminator()->Operands)
    if (O->get()->Type.isRegister() && !isArbitrary(O->get()))
      Reserved |= units(O->get()->Type.Reg);
  if (Predecessor.Outs.size() <= 1)
    return Reserved;
  AllocState *Exit = exitState(Predecessor);
  if (!Exit)
    return Reserved;
  ValueSet Keep;
  for (BlockEdge *Other : Predecessor.Outs) {
    if (Other == &Edge)
      continue;
    auto &LiveIn = Live->getLiveIn(*Other->Dest);
    Keep.insert(LiveIn.begin(), LiveIn.end());
    for (Operand *O : Other->Operands)
      Keep.insert(O->get());
  }
  for (auto &[V, Reg] : Exit->Register)
    if (Keep.contains(V))
      Reserved |= units(Reg);
  return Reserved;
}

// Emit the code for Edge in front of the terminator of its source.
void Allocator::reconcileFrom(BlockEdge &Edge) {
  Block &Predecessor = *Edge.Source;
  Block &B = *Edge.Dest;
  AllocState &Source = *exitState(Predecessor);
  reconcileEdge(Source, *entryState(B), edgeTransfers(Edge),
                *Predecessor.getTerminator(), reservedRegisters(Edge));

  // Transfers run in front of the shared branch, so the restore of a value
  // that lives through one successor is there for its siblings too: they
  // reuse that definition instead of defining the register twice.
  if (Predecessor.Outs.size() <= 1)
    return;
  auto Parameters = BoundaryParameters.find(&B);
  if (Parameters == BoundaryParameters.end())
    return;
  for (auto &[V, Parameter] : Parameters->second) {
    unsigned Reg = entryState(B)->getRegister(V);
    if (Reg && !Source.Register.contains(V)) {
      Source.Register[V] = Reg;
      Source.Current[V] = Edge.Operands[Parameter->Number]->get();
    }
  }
}

// A reload of a value that lives through may come in front of the branch if
// every edge agrees, the homes of values that are in no register at the
// branch included.
bool Allocator::canShareRestore(BlockEdge &Edge, Value *V, unsigned Reg) {
  if (clobbered(reservedRegisters(Edge), Reg))
    return false;
  for (BlockEdge *Other : Edge.Source->Outs) {
    AllocState &TargetState = *entryState(*Other->Dest);
    for (const Transfer &T : edgeTransfers(*Other)) {
      unsigned Wanted = TargetState.getRegister(T.Target);
      if (Wanted && clobbered(units(Reg), Wanted) && T.Source != V)
        return false;
    }
  }
  return true;
}

// Whether Edge needs transfers that cannot share the branch of its source.
// No slot is made just to test whether contents agree.
bool Allocator::edgeNeedsPrivateBlock(AllocState &Source,
                                      AllocState &TargetState,
                                      BlockEdge &Edge) {
  auto LeaderOf = [&](Value *Member) {
    auto It = SpillLeader.find(Member);
    return It == SpillLeader.end() ? Member : It->second;
  };
  for (const Transfer &T : edgeTransfers(Edge)) {
    Value *V = T.Source;
    Value *Argument = T.Target;
    unsigned Incoming = Source.getRegister(V);
    unsigned Wanted = TargetState.getRegister(Argument);
    if (Wanted && Wanted != Incoming &&
        !(V == Argument && !Incoming && canShareRestore(Edge, V, Wanted)))
      return true;
    if (Wanted && !TargetState.InMemory.contains(Argument))
      continue;
    if (Source.InMemory.contains(V) && LeaderOf(V) == LeaderOf(Argument))
      continue;
    if (V == Argument &&
        (isRematerializable(V) || (Displaced.contains(V) && !Incoming)))
      continue;
    return true;
  }
  return false;
}

// Give the transfers that cannot run in front of a shared branch a position
// behind it: a block without arguments on the edge, whose locations at both
// ends are those the source block ends with. The lookahead is not rebuilt;
// only the frequencies for placing spills and the liveness of the new blocks
// are needed.
void Allocator::isolateEdgeMoves(ArrayRef<BlockEdge *> Edges) {
  bool Changed = false;
  for (BlockEdge *Edge : Edges) {
    Block &Source = *Edge->Source;
    if (Source.Outs.size() <= 1 || Edge->Dest->Props.LandingPad ||
        isDispatchBlock(Source) || isDispatchBlock(*Edge->Dest))
      continue;
    // The successor that is never taken stays a block that only traps.
    if (Source.getTerminator()->Name->Shape == ControlFlow::Always &&
        Source.Outs[1] == Edge)
      continue;
    AllocState &Locations = *exitState(Source);
    if (!edgeNeedsPrivateBlock(Locations, *entryState(*Edge->Dest), *Edge))
      continue;
    LiveValues LiveThrough = Live->getLiveIn(*Edge->Dest);
    for (Operand *O : Edge->Operands)
      if (tracked(O->get()) && !isArbitrary(O->get()))
        LiveThrough.insert(O->get());
    Block &B = splitEdge(F, *Edge);
    Target.makeJump(B);
    AllocState Snapshot = snapshot(Locations);
    setEntryState(B, Snapshot);
    setExitState(B, std::move(Snapshot));
    Live->set(B, LiveThrough, LiveThrough);
    AllocatedBlocks.insert(&B);
    Changed = true;
  }
  if (Changed) {
    FinalLoops = std::make_unique<LoopTree>(F);
    FinalProbabilities = std::make_unique<BranchProbabilities>(*FinalLoops);
    FinalFrequencies =
        std::make_unique<BlockFrequencies>(*FinalLoops, *FinalProbabilities);
    CurrentProbabilities = FinalProbabilities.get();
    CurrentFrequencies = FinalFrequencies.get();
  }
}

// Decide that a block argument lives in memory. A value in memory needs no
// block argument: the slot is the same on every path into the block. What
// each predecessor has to store is recorded before the argument goes, since
// that takes the operands that name the values with it.
void Allocator::demoteArgument(Block &B, Value *Argument) {
  stackObject(Argument);
  unsigned Index = Argument->Number;
  for (BlockEdge *Edge : B.Ins) {
    Value *Passed = Edge->Operands[Index]->get();
    if (isArbitrary(Passed))
      continue;
    PendingTransfers[Edge].push_back({Passed, Argument});
  }
  removeBlockArgument(*Argument);
  DemotedArguments.push_back(Argument);
  // Incoming transfers define this value in memory.
  FilledOnEntry.insert(Argument);
}

// Choose the locations a join starts from as a whole, those of one incoming
// edge: registers and stack copies stay together, since a vote per value can
// make a permutation of registers that no predecessor has.
BlockEdge &Allocator::joinModelEdge(Block &B, ArrayRef<Value *> LiveIns,
                                    const FlowCursor &NextUses) {
  BlockEdge &Voted = votedModelEdge(B, LiveIns);
  SmallVector<BlockEdge *, 4> Edges;
  for (BlockEdge *Edge : B.Ins)
    if (AllocatedBlocks.contains(Edge->Source))
      Edges.push_back(Edge);
  if (BlockEdge *Cheapest =
          callFreeJoinModel(B, LiveIns, Edges, Voted, NextUses))
    return *Cheapest;
  return Voted;
}

// The bundle of the most frequent edges; of equals, that of the hottest
// single edge.
BlockEdge &Allocator::votedModelEdge(Block &B, ArrayRef<Value *> LiveIns) {
  SmallVector<BlockEdge *, 4> Edges;
  for (BlockEdge *Edge : B.Ins)
    if (AllocatedBlocks.contains(Edge->Source))
      Edges.push_back(Edge);
  BlockEdge *Hottest = Edges.front();
  for (BlockEdge *Edge : Edges)
    if (edgeWeight(*Edge) > edgeWeight(*Hottest))
      Hottest = Edge;
  // With at most two edges the sum cannot change the bundle. The memory
  // promises of a loop entry stay until every edge is known.
  if (Edges.size() < 3 || Edges.size() != B.Ins.size() || LiveIns.empty())
    return *Hottest;
  stable_sort(Edges, [&](BlockEdge *A, BlockEdge *B) {
    return edgeWeight(*A) > edgeWeight(*B);
  });
  struct Bundle {
    SmallVector<std::pair<unsigned, bool>, 16> Locations;
    double Weight;
    BlockEdge *Representative;
  };
  std::vector<Bundle> Bundles;
  for (BlockEdge *Edge : Edges) {
    AllocState &Incoming = *exitState(*Edge->Source);
    SmallVector<std::pair<unsigned, bool>, 16> Locations;
    for (Value *V : LiveIns)
      Locations.push_back(
          {Incoming.getRegister(V), Incoming.InMemory.contains(V)});
    auto It = find_if(Bundles, [&](const Bundle &Candidate) {
      return Candidate.Locations == Locations;
    });
    if (It == Bundles.end()) {
      Bundles.push_back({std::move(Locations), 0.0, Edge});
      It = std::prev(Bundles.end());
    }
    It->Weight += edgeWeight(*Edge);
  }
  const Bundle *Best = &Bundles.front();
  for (const Bundle &Candidate : Bundles)
    if (Candidate.Weight > Best->Weight)
      Best = &Candidate;
  return *Best->Representative;
}

// Whether a call or a loop is reachable from the start of B.
bool Allocator::reachesCallOrLoop(Block &B) {
  if (!ReachingCalls) {
    ReachingCalls.emplace();
    std::vector<Block *> Work;
    for (Block *Candidate : F.Blocks) {
      Loop *L = getLoop(*Candidate);
      if (L &&
          (L->Depth > 0 || any_of(Candidate->Operations, [](Operation *Op) {
             return Op->hasTrait(Trait::Call);
           }))) {
        ReachingCalls->insert(Candidate);
        Work.push_back(Candidate);
      }
    }
    while (!Work.empty()) {
      Block *Reached = Work.back();
      Work.pop_back();
      for (BlockEdge *Edge : Reached->Ins)
        if (ReachingCalls->insert(Edge->Source).second)
          Work.push_back(Edge->Source);
    }
  }
  return ReachingCalls->contains(&B);
}

// The edge whose bundle of locations B had better take, where B is a join
// outside loops from which neither a call nor a loop is reachable: the one
// that costs the least reconciliation; null to keep that of the vote.
// Without a call ahead every live value is read in a register before the
// function returns. A bundle that keeps a value in a register costs a restore
// or a copy on each edge that brings it elsewhere; one that keeps it in
// memory costs a store on each edge that brings it only in a register and a
// restore before its next use. A bundle may not keep in a register an
// ordinary value that the vote keeps only in memory.
BlockEdge *Allocator::callFreeJoinModel(Block &B, ArrayRef<Value *> LiveIns,
                                        ArrayRef<BlockEdge *> Edges,
                                        BlockEdge &Voted,
                                        const FlowCursor &NextUses) {
  if (Edges.size() < 2 || Edges.size() != B.Ins.size() || LiveIns.empty() ||
      reachesCallOrLoop(B))
    return nullptr;
  DenseMap<Value *, double> Restores;
  for (Value *V : LiveIns)
    Restores[V] = std::min(weight(B), NextUses.lookahead(*V).UseWeight);
  SmallVector<std::pair<BlockEdge *, double>, 4> Weights;
  for (BlockEdge *Edge : Edges)
    Weights.push_back({Edge, edgeWeight(*Edge)});
  AllocState &VotedBundle = *exitState(*Voted.Source);
  SmallVector<Value *, 16> Others;
  for (Value *V : LiveIns)
    if (!waitsForReturn(V) && !isRematerializable(V))
      Others.push_back(V);
  BlockEdge *Cheapest = nullptr;
  double CheapestCost = 0, CheapestWeight = 0, VotedCost = 0;
  for (auto &[Edge, Weight] : Weights) {
    AllocState &Bundle = *exitState(*Edge->Source);
    if (!all_of(Others, [&](Value *V) {
          return VotedBundle.Register.contains(V) ||
                 !Bundle.Register.contains(V);
        }))
      continue;
    double Cost = joinBundleCost(*Edge, LiveIns, Weights, Restores);
    if (Edge == &Voted)
      VotedCost = Cost;
    if (!Cheapest || std::make_pair(Cost, -Weight) <
                         std::make_pair(CheapestCost, -CheapestWeight)) {
      Cheapest = Edge;
      CheapestCost = Cost;
      CheapestWeight = Weight;
    }
  }
  return CheapestCost < VotedCost ? Cheapest : nullptr;
}

// The reconciliation a join costs with the bundle of Model; Restores holds
// what restoring or recreating a value that the bundle keeps in no register
// costs.
double
Allocator::joinBundleCost(BlockEdge &Model, ArrayRef<Value *> LiveIns,
                          ArrayRef<std::pair<BlockEdge *, double>> Weights,
                          const DenseMap<Value *, double> &Restores) {
  AllocState &Bundle = *exitState(*Model.Source);
  double Total = 0.0;
  for (Value *V : LiveIns) {
    unsigned Reg = Bundle.getRegister(V);
    bool InMemory = Bundle.InMemory.contains(V);
    if (!Reg)
      Total += Restores.find(V)->second;
    for (auto &[Edge, Weight] : Weights) {
      if (Edge == &Model)
        continue;
      AllocState &Incoming = *exitState(*Edge->Source);
      if (Reg && Incoming.getRegister(V) != Reg)
        Total += Weight;
      if (InMemory && !Incoming.InMemory.contains(V) &&
          Incoming.Register.contains(V))
        Total += Weight;
    }
  }
  return Total;
}
