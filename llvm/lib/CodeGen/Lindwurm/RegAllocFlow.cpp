//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The lookahead of register allocation, see RegAlloc.h.
//
// Each block is walked once for the events of its values. What a block does to
// the lookahead of a value then has a closed form but for the hints, so that
// a change at the end of a block costs time for the values that changed, and
// what lies in front of each event is written down once the ends are known.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include <queue>

using namespace llvm;
using namespace llvm::lindwurm;

unsigned FlowInfo::UnitSets::get(const RegUnits &Units) {
  auto [It, New] = Numbers.try_emplace(Units, Sets.size());
  if (New)
    Sets.push_back(Units);
  return It->second;
}

unsigned FlowInfo::UnitSets::unite(unsigned A, unsigned B) {
  if (A == B || !B)
    return A;
  if (!A)
    return B;
  auto [It, New] = Unions.try_emplace(std::minmax(A, B), 0);
  if (New)
    It->second = get(Sets[A] | Sets[B]);
  return It->second;
}

//===----------------------------------------------------------------------===//
// Hints
//===----------------------------------------------------------------------===//

// The better of two hints for one register: by weight, then by distance.
static bool isBetter(const FlowHint &A, const FlowHint &B) {
  return A.Weight > B.Weight ||
         (A.Weight == B.Weight && A.Distance < B.Distance);
}

// The best hint of each register.
FlowHints FlowInfo::mergeHints(FlowHints A, FlowHints B) {
  if (B.empty() || A == B)
    return A;
  if (A.empty())
    return B;
  SmallVector<FlowHint, 8> Merged;
  bool IsA = true, IsB = true;
  auto ItA = A.begin(), ItB = B.begin();
  while (ItA != A.end() || ItB != B.end()) {
    int Order = ItA == A.end()   ? 1
                : ItB == B.end() ? -1
                                 : int(Regs.getNameRank((*ItA).Reg)) -
                                       int(Regs.getNameRank((*ItB).Reg));
    bool TakeB = Order > 0 || (Order == 0 && isBetter(*ItB, *ItA));
    Merged.push_back(TakeB ? *ItB : *ItA);
    IsA &= !TakeB;
    IsB &= TakeB || (Order == 0 && *ItA == *ItB);
    if (Order <= 0)
      ++ItA;
    if (Order >= 0)
      ++ItB;
  }
  if (IsA)
    return A;
  if (IsB)
    return B;
  FlowHint *Data = HintAlloc.Allocate<FlowHint>(Merged.size());
  std::uninitialized_copy(Merged.begin(), Merged.end(), Data);
  return FlowHints(Data, Merged.size(), 0);
}

FlowHints FlowInfo::mergeHint(FlowHints Hints, FlowHint New) {
  if (Hints == FlowHints(&New, 1, 0))
    return Hints;
  FlowHints Merged = mergeHints(Hints, FlowHints(&New, 1, 0));
  // New is a temporary.
  if (Merged == FlowHints(&New, 1, 0))
    return FlowHints(new (HintAlloc) FlowHint(New), 1, 0);
  return Merged;
}

// The hints whose registers do not touch the set.
FlowHints FlowInfo::dropHints(FlowHints Hints, unsigned Units) {
  auto IsDropped = [&](const FlowHint &H) {
    return Regs.getUnits(H.Reg).intersects(Sets[Units]);
  };
  if (none_of(Hints, IsDropped))
    return Hints;
  SmallVector<FlowHint, 8> Kept;
  for (const FlowHint &H : Hints)
    if (!IsDropped(H))
      Kept.push_back(H);
  if (Kept.empty())
    return FlowHints();
  FlowHint *Data = HintAlloc.Allocate<FlowHint>(Kept.size());
  std::uninitialized_copy(Kept.begin(), Kept.end(), Data);
  return FlowHints(Data, Kept.size(), 0);
}

//===----------------------------------------------------------------------===//
// Events
//===----------------------------------------------------------------------===//

// The walk up each block that finds the events of its values.
class FlowInfo::Collector {
  // A live value, and the units written since its last read: a write of units
  // all written already adds nothing.
  struct LiveValue {
    unsigned Slot;
    RegUnits Written;
  };
  // Those that may be in the same registers.
  struct Bank {
    const RegUnits *Domain;
    std::vector<LiveValue> Values;
  };

  FlowInfo &Flow;
  SmallVector<Bank, 8> Banks;
  // In the current block: the slot of each value, and its bank and place there
  // while it is live.
  IdMap<int> SlotOf;
  struct Place {
    int Bank = -1;
    unsigned Index = 0;
  };
  std::vector<Place> Places;
  unsigned FirstSlot = 0;

  unsigned getSlot(const Value *V) {
    int &Slot = SlotOf[V];
    if (Slot < 0) {
      Slot = Flow.Slots.size();
      Flow.Slots.emplace_back();
      Flow.Slots.back().V = V;
      Places.emplace_back();
    }
    return Slot;
  }
  void read(const Value *V);
  void end(unsigned Slot);
  void clobber(int64_t Position, const RegUnits &Units,
               const Value *Reader = nullptr);

public:
  Collector(FlowInfo &Flow, unsigned NumValues)
      : Flow(Flow), SlotOf(NumValues, -1) {}
  void run(const Block &B, const Liveness &Live);
};

void FlowInfo::Collector::read(const Value *V) {
  const RegUnits *Domain = Flow.Domains.lookup(V);
  if (!Domain)
    return;
  unsigned Slot = getSlot(V);
  Place &At = Places[Slot - FirstSlot];
  if (At.Bank >= 0) {
    Banks[At.Bank].Values[At.Index].Written = RegUnits();
    return;
  }
  At.Bank = find_if(Banks, [&](const Bank &B) { return B.Domain == Domain; }) -
            Banks.begin();
  if (At.Bank == int(Banks.size()))
    Banks.push_back({Domain, {}});
  At.Index = Banks[At.Bank].Values.size();
  Banks[At.Bank].Values.push_back({Slot, RegUnits()});
}

void FlowInfo::Collector::end(unsigned Slot) {
  Place &At = Places[Slot - FirstSlot];
  if (At.Bank < 0)
    return;
  std::vector<LiveValue> &Values = Banks[At.Bank].Values;
  Values[At.Index] = Values.back();
  Places[Values.back().Slot - FirstSlot].Index = At.Index;
  Values.pop_back();
  At.Bank = -1;
}

void FlowInfo::Collector::clobber(int64_t Position, const RegUnits &Units,
                                  const Value *Reader) {
  unsigned Set = 0;
  for (Bank &B : Banks) {
    if (B.Values.empty() || !Units.intersects(*B.Domain))
      continue;
    for (LiveValue &L : B.Values) {
      Slot &S = Flow.Slots[L.Slot];
      if (S.V == Reader || !(Units & ~L.Written).any())
        continue;
      L.Written |= Units;
      // The whole mask: a value in a fixed register may be copied elsewhere
      // to survive the instruction.
      if (!Set)
        Set = Flow.Sets.get(Units);
      S.Clobbered = Flow.Sets.unite(S.Clobbered, Set);
      Flow.Events.push_back(
          {L.Slot, int32_t(Position), Event::Clobber, Set, 0, -1});
    }
  }
}

// The events, last first: per instruction the conflicts of its fixed inputs,
// its reads, its writes and its definitions.
void FlowInfo::Collector::run(const Block &B, const Liveness &Live) {
  BlockInfo &Info = Flow.Blocks[B.Number];
  Info.B = &B;
  Info.SlotsBegin = FirstSlot = Flow.Slots.size();
  Info.EventsBegin = Flow.Events.size();
  Places.clear();
  for (Bank &Other : Banks)
    Other.Values.clear();
  for (const Value *V : Live.getLiveOut(B))
    read(V);
  // An operation that is no instruction takes no room.
  for (const Operation *Op : B.Operations) {
    Flow.Positions[Op] = Info.End;
    if (!Op->hasTrait(Trait::NoCode))
      Info.End += 4;
  }
  for (const Operation *Op : reverse(B.Operations)) {
    int32_t Position = Flow.Positions.lookup(Op);
    for (const Value *R : Op->Results)
      if (Flow.Domains.lookup(R)) {
        unsigned Slot = getSlot(R);
        end(Slot);
        Flow.Slots[Slot].Defined = true;
        Flow.Events.push_back(
            {Slot, Position + 3, Event::Define, 0, 0, -1});
      }
    clobber(Position + 2, getClobberedUnits(*Op, Flow.Regs));
    SmallVector<std::pair<const Value *, unsigned>, 4> FixedReads;
    for (const Operand *O : Op->Operands) {
      const Value *V = O->get();
      if (!Flow.Domains.lookup(V) || isArbitrary(V))
        continue;
      read(V);
      unsigned Slot = getSlot(V);
      unsigned Fixed = 0;
      int Tied = -1;
      if (O->C.Kind == Constraint::FixedReg) {
        Fixed = O->C.Reg;
        FixedReads.push_back({V, Fixed});
      } else if (O->C.Kind == Constraint::RegClass && O->C.TiedTo >= 0) {
        const Value *Result = Op->Results[O->C.TiedTo];
        if (Flow.Domains.lookup(Result)) {
          Tied = getSlot(Result);
          Flow.Slots[Tied].TiedSource = Slot;
        }
      }
      Flow.Slots[Slot].ChangesHints |= Fixed || Tied >= 0;
      Flow.Events.push_back({Slot, Position + 1, Event::Use, 0, Fixed, Tied});
    }
    for (auto [Reader, Reg] : FixedReads)
      clobber(Position, Flow.Regs.getUnits(Reg), Reader);
    // Written before the reads: no input can stay in it.
    for (const Value *R : Op->Results)
      if (R->Type.Kind == Constraint::FixedReg && R->Type.EarlyClobber)
        clobber(Position, Flow.Regs.getUnits(R->Type.Reg));
  }
  for (const Value *Argument : B.Arguments)
    if (Flow.Domains.lookup(Argument))
      getSlot(Argument);

  auto Events = Flow.Events.begin() + Info.EventsBegin;
  auto IsLater = [](const Event &A, const Event &C) {
    return A.Position > C.Position;
  };
  if (!std::is_sorted(Events, Flow.Events.end(), IsLater))
    std::stable_sort(Events, Flow.Events.end(), IsLater);
  Info.SlotsEnd = Flow.Slots.size();
  Info.EventsEnd = Flow.Events.size();

  // Group the events by slot.
  MutableArrayRef<Slot> Slots(Flow.Slots.data() + Info.SlotsBegin,
                              Info.SlotsEnd - Info.SlotsBegin);
  ArrayRef<Event> BlockEvents(Flow.Events.data() + Info.EventsBegin,
                              Info.EventsEnd - Info.EventsBegin);
  for (const Event &E : BlockEvents) {
    Slot &S = Flow.Slots[E.Slot];
    ++S.EventsEnd;
    if (E.Kind == Event::Use)
      S.FirstUse = E.Position;
  }
  unsigned Next = Info.EventsBegin;
  for (Slot &S : Slots) {
    S.EventsBegin = Next;
    Next += S.EventsEnd;
    S.EventsEnd = S.EventsBegin;
    SlotOf[S.V] = -1;
  }
  Flow.EventLists.resize(Info.EventsEnd);
  for (unsigned I = Info.EventsBegin; I != Info.EventsEnd; ++I)
    Flow.EventLists[Flow.Slots[Flow.Events[I].Slot].EventsEnd++] = I;
}

//===----------------------------------------------------------------------===//
// Propagation
//===----------------------------------------------------------------------===//

double FlowInfo::getWeight(const Block &B) const {
  return std::min(Frequencies.get(B), 1000000.0);
}

// What leaving a loop adds to a distance, four positions an instruction.
int64_t FlowInfo::getPenalty(const Block &Source, const Block &Target) const {
  const Loop *L = Loops.getLoopFor(Source);
  const Loop *Other = Loops.getLoopFor(Target);
  if (!L)
    L = &Loops.getRoot();
  if (!Other)
    Other = &Loops.getRoot();
  while (Other->Depth > L->Depth)
    Other = Other->Parent;
  return Other == L ? 0 : 4 * LoopExitPenalty;
}

int FlowInfo::findSlot(const Block &B, const Value &V) const {
  if (V.Id + 1 >= SlotRefsBegin.size())
    return -1;
  ArrayRef<SlotRef> Refs(SlotRefs.data() + SlotRefsBegin[V.Id],
                         SlotRefsBegin[V.Id + 1] - SlotRefsBegin[V.Id]);
  // By the order in which the blocks were collected.
  unsigned Order = Blocks[B.Number].SlotsBegin;
  const SlotRef *It = Refs.size() == 1 ? Refs.begin()
                                       : partition_point(Refs, [&](SlotRef R) {
                                           return R.Slot < Order;
                                         });
  return It != Refs.end() && It->Block == B.Number ? int(It->Slot) : -1;
}

// Merge A, a path on from the end of the block, into what lies ahead there;
// whether that changed anything. Losing the register costs a restore before
// the first use on every path, so the weight is that of the hottest. A
// clobber on one path only is one the value cannot avoid.
bool FlowInfo::mergeExit(Slot &S, const Ahead &A) {
  Ahead &Exit = S.Exit;
  Ahead Old = Exit;
  Exit.NextUse = std::min(Exit.NextUse, A.NextUse);
  Exit.Transfer = std::min(Exit.Transfer, A.Transfer);
  Exit.UseWeight = std::max(Exit.UseWeight, A.UseWeight);
  Exit.MayClobber = Sets.unite(Exit.MayClobber, A.MayClobber);
  Exit.Affinity = Sets.unite(Exit.Affinity, A.Affinity);
  Exit.Hints = mergeHints(Exit.Hints, A.Hints);
  bool First = !S.Reached;
  S.Reached = true;
  return First || Exit.NextUse != Old.NextUse ||
         Exit.Transfer != Old.Transfer || Exit.UseWeight != Old.UseWeight ||
         Exit.MayClobber != Old.MayClobber || Exit.Affinity != Old.Affinity ||
         !(Exit.Hints == Old.Hints);
}

// What lies ahead of the value of S in front of its first event. Source gets
// the slot whose hints this changes too, or -1.
FlowInfo::Ahead FlowInfo::front(Slot &S, double Weight, int &Source) {
  Ahead A = S.Exit;
  Source = -1;
  if (S.FirstUse >= 0) {
    A.NextUse = S.FirstUse;
    A.UseWeight = Weight;
  }
  A.MayClobber = Sets.unite(A.MayClobber, S.Clobbered);
  A.Affinity = Sets.unite(A.Affinity, S.Clobbered);
  if (A.Hints.empty() && !S.ChangesHints)
    return A;
  for (unsigned I = S.EventsBegin; I != S.EventsEnd; ++I) {
    const Event &E = Events[EventLists[I]];
    switch (E.Kind) {
    case Event::Clobber:
      A.Hints = dropHints(A.Hints, E.Units);
      break;
    case Event::Use:
      if (E.Fixed)
        A.Hints = mergeHint(A.Hints, {E.Fixed, E.Position, Weight});
      if (E.Tied >= 0)
        A.Hints = mergeHints(A.Hints, Slots[E.Tied].AtDefinition);
      break;
    case Event::Define:
      if (S.TiedSource >= 0 && !(S.AtDefinition == A.Hints))
        Source = S.TiedSource;
      S.AtDefinition = A.Hints;
      break;
    }
  }
  return A;
}

// Take what lies ahead of V at the start of B to the ends of the blocks in
// front of B, in whose positions it is further away.
void FlowInfo::propagate(
    const Block &B, const Value &V, const Ahead &Front,
    function_ref<void(unsigned Block, unsigned Slot)> Changed) {
  bool IsArgument = V.Owner == &B;
  for (const BlockEdge *Edge : B.Ins) {
    const Value *Incoming =
        IsArgument ? Edge->Operands[V.Number]->get() : &V;
    if (isArbitrary(Incoming))
      continue;
    const Block &Source = *Edge->Source;
    int Index = hasBlock(Source) ? findSlot(Source, *Incoming) : -1;
    if (Index < 0)
      continue;
    int64_t End = Blocks[Source.Number].End;
    int64_t Shift = End + getPenalty(Source, B);
    Ahead A = Front;
    if (A.NextUse < FlowSummary::Never)
      A.NextUse += Shift;
    if (A.Transfer < FlowSummary::Never)
      A.Transfer += Shift;
    A.Hints = A.Hints.shifted(Shift);
    if (IsArgument) {
      // The register may change at the edge, so a clobber in the life of
      // the argument does not bind the register of what feeds it.
      A.Transfer = End;
      A.MayClobber = 0;
      if (V.Type.Kind == Constraint::FixedReg) {
        A.NextUse = End;
        A.UseWeight = getWeight(Source);
        A.Hints = mergeHint(A.Hints, {V.Type.Reg, End, A.UseWeight});
      }
    }
    if (mergeExit(Slots[Index], A))
      Changed(Source.Number, Index);
  }
}

// A backward analysis: successors before predecessors, whatever the order of
// the blocks, and blocks nothing reaches as well. The pending block first in
// that order goes next, so that a loop settles before the blocks in front of
// it are looked at again. Better paths replace worse ones, so what a block
// was told before need not be looked at again.
void FlowInfo::solve(const MIFunction &F) {
  std::vector<const Block *> Order;
  std::vector<bool> Seen(Blocks.size());
  for (Block *Root : F.Blocks) {
    if (Seen[Root->Number])
      continue;
    // The order of a depth-first search that takes successors as listed.
    SmallVector<std::pair<Block *, unsigned>, 16> Stack;
    Seen[Root->Number] = true;
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      auto &[B, Next] = Stack.back();
      if (Next == B->Outs.size()) {
        Blocks[B->Number].Order = Order.size();
        Order.push_back(B);
        Stack.pop_back();
        continue;
      }
      Block *Successor = B->Outs[Next++]->Dest;
      if (!Seen[Successor->Number]) {
        Seen[Successor->Number] = true;
        Stack.push_back({Successor, 0});
      }
    }
  }
  // The slots of each block whose ends changed since it was looked at.
  std::vector<std::vector<unsigned>> Dirty(Order.size());
  std::priority_queue<unsigned, std::vector<unsigned>, std::greater<unsigned>>
      Worklist;
  auto MarkDirty = [&](unsigned Number, unsigned Index) {
    if (Slots[Index].Dirty)
      return;
    Slots[Index].Dirty = true;
    unsigned Place = Blocks[Number].Order;
    if (Dirty[Place].empty())
      Worklist.push(Place);
    Dirty[Place].push_back(Index);
  };
  for (unsigned I = 0, E = Order.size(); I != E; ++I) {
    const BlockInfo &Info = Blocks[Order[I]->Number];
    if (Info.SlotsBegin != Info.SlotsEnd) {
      Worklist.push(I);
      for (unsigned Index = Info.SlotsBegin; Index != Info.SlotsEnd; ++Index) {
        Slots[Index].Dirty = true;
        Dirty[I].push_back(Index);
      }
    }
  }
  while (!Worklist.empty()) {
    unsigned Place = Worklist.top();
    Worklist.pop();
    const Block &B = *Order[Place];
    double Weight = getWeight(B);
    // It may grow by values tied to those in it, and by a loop of one block.
    std::vector<unsigned> &Pending = Dirty[Place];
    for (unsigned I = 0; I != Pending.size(); ++I) {
      unsigned Index = Pending[I];
      Slots[Index].Dirty = false;
      int Source;
      Ahead Front = front(Slots[Index], Weight, Source);
      if (Source >= 0 && !Slots[Source].Dirty) {
        Slots[Source].Dirty = true;
        Pending.push_back(Source);
      }
      if (!Slots[Index].Defined)
        propagate(B, *Slots[Index].V, Front, MarkDirty);
    }
    Pending.clear();
  }
}

// Write down what lies ahead in front of each event of the block.
void FlowInfo::record(const BlockInfo &Info) {
  double Weight = getWeight(*Info.B);
  for (unsigned Index = Info.SlotsBegin; Index != Info.SlotsEnd; ++Index) {
    Slot &S = Slots[Index];
    S.RecordsBegin = Records.size();
    Ahead A = S.Exit;
    for (unsigned I = S.EventsBegin; I != S.EventsEnd; ++I) {
      const Event &E = Events[EventLists[I]];
      switch (E.Kind) {
      case Event::Clobber:
        A.MayClobber = Sets.unite(A.MayClobber, E.Units);
        A.Affinity = Sets.unite(A.Affinity, E.Units);
        A.Local = Sets.unite(A.Local, E.Units);
        A.Hints = dropHints(A.Hints, E.Units);
        break;
      case Event::Use:
        if (E.Fixed)
          A.Hints = mergeHint(A.Hints, {E.Fixed, E.Position, Weight});
        // A tied result passes its preferences on.
        if (E.Tied >= 0)
          A.Hints = mergeHints(A.Hints, Slots[E.Tied].AtDefinition);
        A.NextUse = E.Position;
        A.UseWeight = Weight;
        A.Local = 0;
        break;
      case Event::Define:
        break;
      }
      // Repeated operands at one position give one answer.
      if (Records.size() != S.RecordsBegin &&
          Records.back().Position == E.Position)
        Records.back().A = A;
      else
        Records.push_back({E.Position, A});
    }
    S.RecordsEnd = Records.size();
    std::reverse(Records.begin() + S.RecordsBegin, Records.end());
  }
}

FlowInfo::FlowInfo(const MIFunction &F, const Liveness &Live,
                   const LoopTree &Loops, const BlockFrequencies &Frequencies,
                   function_ref<unsigned(const Value &)> CopyClass)
    : Regs(F.Module->Tgt.getRegisters()), Loops(Loops),
      Frequencies(Frequencies), Domains(F.getNumValueIds(), nullptr),
      Positions(F.getNumOperationIds(), -1), Blocks(F.getNumBlockNumbers()) {
  // A fixed result fixes its definition, not every later representative:
  // include the registers a copy may use, so that it sees their clobbers too.
  auto AddDomain = [&](const Value *V) {
    if (V->Type.Kind == Constraint::RegClass) {
      Domains[V] = &Regs.getClassUnits(V->Type.Class);
    } else if (V->Type.Kind == Constraint::FixedReg) {
      unsigned Class = CopyClass(*V);
      Domains[V] = Class != NoClass ? &Regs.getClassUnits(Class)
                                    : &Regs.getUnits(V->Type.Reg);
    }
  };
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      AddDomain(Argument);
    for (Operation *Op : B->Operations)
      for (Value *R : Op->Results)
        AddDomain(R);
  }
  Collector Events(*this, F.getNumValueIds());
  for (Block *B : F.Blocks)
    Events.run(*B, Live);

  SlotRefsBegin.assign(F.getNumValueIds() + 1, 0);
  for (const Slot &S : Slots)
    ++SlotRefsBegin[S.V->Id + 1];
  for (unsigned I = 0, E = F.getNumValueIds(); I != E; ++I)
    SlotRefsBegin[I + 1] += SlotRefsBegin[I];
  SlotRefs.resize(Slots.size());
  std::vector<unsigned> Next(SlotRefsBegin.begin(), SlotRefsBegin.end() - 1);
  for (Block *B : F.Blocks) {
    const BlockInfo &Info = Blocks[B->Number];
    for (unsigned I = Info.SlotsBegin; I != Info.SlotsEnd; ++I)
      SlotRefs[Next[Slots[I].V->Id]++] = {B->Number, I};
  }

  solve(F);
  Records.reserve(this->Events.size());
  for (Block *B : F.Blocks)
    record(Blocks[B->Number]);
}

//===----------------------------------------------------------------------===//
// Queries
//===----------------------------------------------------------------------===//

FlowSummary FlowInfo::summarize(const Ahead &A, int64_t Position) const {
  auto Distance = [&](int64_t At) {
    return At >= FlowSummary::Never ? FlowSummary::Never : At - Position;
  };
  return {Distance(A.NextUse), Distance(A.Transfer),
          A.UseWeight,         Sets[A.MayClobber],
          Sets[A.Affinity],    Sets[A.Local],
          A.Hints.shifted(-Position)};
}

FlowSummary FlowInfo::lookahead(const Block &B, int64_t Position,
                                const Value &V) const {
  int Index = findSlot(B, V);
  if (Index < 0)
    return summarize(Ahead(), Position);
  const Slot &S = Slots[Index];
  ArrayRef<Record> List(Records.data() + S.RecordsBegin,
                        S.RecordsEnd - S.RecordsBegin);
  const Record *At = partition_point(
      List, [&](const Record &R) { return R.Position < Position; });
  return summarize(At != List.end() ? At->A : S.Exit, Position);
}

void FlowInfo::printSummary(raw_ostream &OS, const FlowSummary &S) const {
  auto Distance = [&](int64_t D) {
    if (D >= FlowSummary::Never)
      OS << "never";
    else
      OS << D;
  };
  OS << "use=";
  Distance(S.NextUse);
  OS << " transfer=";
  Distance(S.Transfer);
  OS << " weight=" << format("%.17g", S.UseWeight) << " clobber=";
  auto Units = [&](const RegUnits &U) {
    SmallString<128> Text;
    raw_svector_ostream TextOS(Text);
    U.print(TextOS);
    OS << StringRef(Text).substr(2);
  };
  Units(S.MayClobber);
  OS << " affinity=";
  Units(S.AffinityClobbers);
  OS << " local=";
  Units(S.LocalBeforeUse);
  OS << " hints=[";
  ListSeparator LS(",");
  for (const FlowHint &H : S.Hints) {
    OS << LS << StringRef(Regs.getName(H.Reg)).upper() << '@';
    Distance(H.Distance);
    OS << '*' << format("%.17g", H.Weight);
  }
  OS << "]\n";
}

void FlowInfo::print(raw_ostream &OS, const MIFunction &F,
                     const Liveness &Live) const {
  auto Name = [&](const Value *V) {
    SmallString<16> Text;
    raw_svector_ostream TextOS(Text);
    F.printValueName(TextOS, *V);
    return std::string(Text);
  };
  OS << "func @" << F.Name << '\n';
  for (const Block *B : F.Blocks) {
    const BlockInfo &Info = Blocks[B->Number];
    OS << "  ^" << B->Name << " in:";
    if (Live.getLiveIn(*B).empty())
      OS << ' ';
    for (const Value *V : Live.getLiveIn(*B))
      OS << ' ' << Name(V);
    OS << "\n  ^" << B->Name << " out:";
    if (Live.getLiveOut(*B).empty())
      OS << ' ';
    for (const Value *V : Live.getLiveOut(*B))
      OS << ' ' << Name(V);
    OS << '\n';
    // By the number the print gives a value, names behind numbers.
    std::vector<std::pair<std::string, const Slot *>> Sorted;
    for (unsigned I = Info.SlotsBegin; I != Info.SlotsEnd; ++I)
      Sorted.push_back({Name(Slots[I].V), &Slots[I]});
    sort(Sorted, [](const auto &A, const auto &B) {
      unsigned long long NA, NB;
      bool IsNameA = StringRef(A.first).substr(1).getAsInteger(10, NA);
      bool IsNameB = StringRef(B.first).substr(1).getAsInteger(10, NB);
      if (IsNameA != IsNameB)
        return IsNameB;
      return IsNameA ? A.first < B.first : NA < NB;
    });
    for (auto &[Text, S] : Sorted) {
      if (S->Defined)
        continue;
      OS << "  ^" << B->Name << " entry " << Text << ": ";
      printSummary(OS, summarize(S->RecordsBegin != S->RecordsEnd
                                     ? Records[S->RecordsBegin].A
                                     : S->Exit,
                                 0));
    }
    for (auto &[Text, S] : Sorted)
      for (unsigned I = S->RecordsBegin; I != S->RecordsEnd; ++I) {
        int64_t Position = Records[I].Position;
        OS << "  ^" << B->Name << ' ' << Text << '@' << Position << ": ";
        printSummary(OS, summarize(Records[I].A, Position));
      }
    for (auto &[Text, S] : Sorted) {
      if (!S->Reached)
        continue;
      OS << "  ^" << B->Name << " exit " << Text << ": ";
      printSummary(OS, summarize(S->Exit, Info.End));
    }
  }
}
