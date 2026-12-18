//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The lookahead of register allocation.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include <queue>

using namespace llvm;
using namespace llvm::lindwurm;

// The best hint of each register, by weight and then by distance, in the
// order of the registers' names.
static void mergeHints(const RegisterTable &Regs,
                       SmallVectorImpl<FlowHint> &Hints,
                       ArrayRef<FlowHint> More) {
  for (const FlowHint &New : More) {
    FlowHint *Old =
        find_if(Hints, [&](const FlowHint &H) { return H.Reg == New.Reg; });
    if (Old == Hints.end())
      Hints.push_back(New);
    else if (New.Weight > Old->Weight ||
             (New.Weight == Old->Weight && New.Distance < Old->Distance))
      *Old = New;
  }
  sort(Hints, [&](const FlowHint &A, const FlowHint &B) {
    return Regs.getName(A.Reg) < Regs.getName(B.Reg);
  });
}

unsigned FlowSummary::getDesiredRegister(const RegisterTable &Regs) const {
  const FlowHint *Best = nullptr;
  for (const FlowHint &H : Hints)
    if (!Best || H.Weight > Best->Weight ||
        (H.Weight == Best->Weight && H.Distance < Best->Distance))
      Best = &H;
  return Best ? Best->Reg : 0;
}

static FlowSummary shift(FlowSummary S, int64_t Distance) {
  if (!Distance)
    return S;
  S.NextUse = std::min(S.NextUse + Distance, FlowSummary::Never);
  S.Transfer = std::min(S.Transfer + Distance, FlowSummary::Never);
  for (FlowHint &H : S.Hints)
    H.Distance = std::min(H.Distance + Distance, FlowSummary::Never);
  return S;
}

// What holds on either of two paths. Losing the register costs a restore
// before the first use on every path, so the weight is that of the hottest.
// A clobber on one path only is not one the value cannot avoid.
static FlowSummary merge(const RegisterTable &Regs, const FlowSummary &A,
                         const FlowSummary &B) {
  bool TakeB = B.NextUse < A.NextUse ||
               (B.NextUse == A.NextUse && B.UseWeight > A.UseWeight);
  FlowSummary S;
  S.NextUse = (TakeB ? B : A).NextUse;
  S.Transfer = std::min(A.Transfer, B.Transfer);
  S.UseWeight = std::max(A.UseWeight, B.UseWeight);
  S.MayClobber = A.MayClobber | B.MayClobber;
  S.AffinityClobbers = A.AffinityClobbers | B.AffinityClobbers;
  mergeHints(Regs, S.Hints, A.Hints);
  mergeHints(Regs, S.Hints, B.Hints);
  return S;
}

// In the walk up a block, the units written since the last read of each live
// value: a write of units all written already adds nothing.
namespace {
struct LiveClobbers {
  const DenseMap<const Value *, RegUnits> &Domains;
  std::vector<FlowInfo::Event> &Events;
  MapVector<const Value *, RegUnits> Covered;

  void addRead(const Value *V) {
    if (!Domains.count(V))
      return;
    auto It = Covered.find(V);
    if (It == Covered.end())
      Covered.insert({V, RegUnits()});
    else
      It->second = RegUnits();
  }
  void clobber(int64_t Position, const RegUnits &Units,
               const Value *Reader = nullptr) {
    if (!Units.any())
      return;
    for (auto &[V, Done] : Covered) {
      if (V == Reader || !Units.intersects(Domains.find(V)->second) ||
          !(Units & ~Done).any())
        continue;
      Done |= Units;
      // The whole mask: a value in a fixed register may be copied elsewhere
      // to survive the instruction.
      Events.push_back(
          {V, Position, FlowInfo::Event::Clobber, Units, 0, nullptr});
    }
  }
};
} // namespace

FlowInfo::FlowInfo(const MIFunction &F, const Liveness &Live,
                   const LoopTree &Loops, const BlockFrequencies &Frequencies,
                   function_ref<unsigned(const Value &)> CopyClass)
    : Regs(F.Module->Tgt.getRegisters()), Loops(Loops),
      Frequencies(Frequencies) {
  // A fixed result fixes its definition, not every later representative:
  // include the registers a copy may use, so that it sees their clobbers too.
  auto AddDomain = [&](const Value *V) {
    if (V->Type.Kind == Constraint::RegClass) {
      Domains[V] = Regs.getClassUnits(V->Type.Class);
    } else if (V->Type.Kind == Constraint::FixedReg) {
      unsigned Class = CopyClass(*V);
      Domains[V] = Class != NoClass ? Regs.getClassUnits(Class)
                                    : Regs.getUnits(V->Type.Reg);
    }
  };
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      AddDomain(Argument);
    for (Operation *Op : B->Operations)
      for (Value *R : Op->Results)
        AddDomain(R);
  }
  for (Block *B : F.Blocks)
    collectEvents(*B, Live);

  // A backward analysis: successors before predecessors, whatever the order of
  // the blocks, and blocks nothing reaches as well. The pending block first in
  // that order goes next, so that a loop settles before the blocks in front of
  // it are looked at again.
  std::vector<Block *> Order;
  DenseMap<const Block *, unsigned> Index;
  DenseSet<const Block *> Seen, Pending;
  for (Block *Root : F.Blocks) {
    if (Seen.count(Root))
      continue;
    // The order of a depth-first search that takes successors as listed.
    SmallVector<std::pair<Block *, unsigned>, 16> Stack;
    Seen.insert(Root);
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      auto &[B, Next] = Stack.back();
      if (Next == B->Outs.size()) {
        Index[B] = Order.size();
        Order.push_back(B);
        Stack.pop_back();
        continue;
      }
      Block *Successor = B->Outs[Next++]->Dest;
      if (Seen.insert(Successor).second)
        Stack.push_back({Successor, 0});
    }
  }
  for (Block *B : F.Blocks)
    Pending.insert(B);
  std::priority_queue<unsigned, std::vector<unsigned>, std::greater<unsigned>>
      Worklist;
  for (unsigned I = 0, E = Order.size(); I != E; ++I)
    Worklist.push(I);
  while (!Worklist.empty()) {
    Block *B = Order[Worklist.top()];
    Worklist.pop();
    Pending.erase(B);
    BlockFlow &Flow = Blocks[B];
    MapVector<const Value *, FlowSummary> Entry = summarize(Flow);
    auto Same = [&] {
      if (Entry.size() != Flow.Entry.size())
        return false;
      for (auto &[V, S] : Entry) {
        auto It = Flow.Entry.find(V);
        if (It == Flow.Entry.end() || !(It->second == S))
          return false;
      }
      return true;
    };
    if (Same())
      continue;
    Flow.Entry = std::move(Entry);
    for (Block *Predecessor : B->predecessors())
      if (Pending.insert(Predecessor).second)
        Worklist.push(Index.lookup(Predecessor));
  }
}

// The events of a block, last first: per instruction the conflicts of its
// fixed inputs, its reads, its writes and its definitions.
void FlowInfo::collectEvents(const Block &B, const Liveness &Live) {
  BlockFlow &Flow = Blocks[&B];
  Flow.B = &B;
  LiveClobbers Clobbers{Domains, Flow.Events, {}};
  for (const Value *V : Live.getLiveOut(B))
    Clobbers.addRead(V);
  // An operation that is no instruction takes no room.
  for (const Operation *Op : B.Operations) {
    Flow.Positions[Op] = Flow.End;
    if (!Op->hasTrait(Trait::NoCode))
      Flow.End += 4;
  }
  for (const Operation *Op : reverse(B.Operations)) {
    int64_t Position = Flow.Positions[Op];
    for (const Value *R : Op->Results)
      if (Domains.count(R)) {
        Clobbers.Covered.erase(R);
        Flow.Events.push_back({R, Position + 3, Event::Define, {}, 0, nullptr});
      }
    Clobbers.clobber(Position + 2, getClobberedUnits(*Op, Regs));
    SmallVector<std::pair<const Value *, unsigned>, 4> FixedReads;
    for (const Operand *O : Op->Operands) {
      const Value *V = O->get();
      if (!Domains.count(V) || isArbitrary(V))
        continue;
      Clobbers.addRead(V);
      unsigned Fixed = 0;
      const Value *Tied = nullptr;
      if (O->C.Kind == Constraint::FixedReg) {
        Fixed = O->C.Reg;
        FixedReads.push_back({V, Fixed});
      } else if (O->C.Kind == Constraint::RegClass && O->C.TiedTo >= 0) {
        Tied = Op->Results[O->C.TiedTo];
      }
      Flow.Events.push_back({V, Position + 1, Event::Use, {}, Fixed, Tied});
    }
    for (auto [Reader, Reg] : FixedReads)
      Clobbers.clobber(Position, Regs.getUnits(Reg), Reader);
    // Written before the reads: no input can stay in it.
    for (const Value *R : Op->Results)
      if (R->Type.Kind == Constraint::FixedReg && R->Type.EarlyClobber)
        Clobbers.clobber(Position, Regs.getUnits(R->Type.Reg));
  }
  stable_sort(Flow.Events, [](const Event &A, const Event &C) {
    return A.Position > C.Position;
  });
  for (const BlockEdge *Edge : B.Outs) {
    Flow.Outgoing.emplace_back();
    Flow.Outgoing.back().first = Edge->Dest;
    for (unsigned I = 0, E = Edge->Operands.size(); I != E; ++I) {
      const Value *Argument = Edge->Dest->Arguments[I];
      if (Domains.count(Argument) && !isArbitrary(Edge->Operands[I]->get()))
        Flow.Outgoing.back().second.push_back(
            {Edge->Operands[I]->get(), Argument});
    }
  }
  for (const Value *V : Live.getLiveIn(B))
    if (Domains.count(V))
      Flow.LiveIn.push_back(V);
  for (const Value *Argument : B.Arguments)
    if (Domains.count(Argument))
      Flow.Arguments.push_back(Argument);
}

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

// The summaries at the end of a block, of what its successors need.
MapVector<const Value *, FlowSummary>
FlowInfo::summarizeExit(const BlockFlow &Flow) {
  MapVector<const Value *, FlowSummary> Result;
  for (auto &[Target, Transfers] : Flow.Outgoing) {
    int64_t Penalty = getPenalty(*Flow.B, *Target);
    const BlockFlow &TargetFlow = Blocks[Target];
    auto Add = [&](const Value *Source, const Value *Destination,
                   bool IsTransfer) {
      auto It = TargetFlow.Entry.find(Destination);
      FlowSummary S = shift(
          It == TargetFlow.Entry.end() ? FlowSummary() : It->second, Penalty);
      if (IsTransfer) {
        // The register may change at the edge, so a clobber in the life of
        // the argument does not bind the register of what feeds it.
        S.Transfer = 0;
        S.MayClobber = RegUnits();
        if (Destination->Type.Kind == Constraint::FixedReg) {
          S.NextUse = 0;
          S.UseWeight = getWeight(*Flow.B);
          mergeHints(Regs, S.Hints,
                     FlowHint{Destination->Type.Reg, 0, S.UseWeight});
        }
      }
      FlowSummary &Slot = Result[Source];
      Slot = merge(Regs, Slot, S);
    };
    for (const Value *V : TargetFlow.LiveIn)
      Add(V, V, false);
    for (auto [Source, Destination] : Transfers)
      Add(Source, Destination, true);
  }
  return Result;
}

MapVector<const Value *, FlowSummary> FlowInfo::summarize(BlockFlow &Flow) {
  Flow.AtExit = summarizeExit(Flow);
  // The summary of each value at the event last seen, and its position.
  DenseMap<const Value *, std::pair<FlowSummary, int64_t>> Current;
  for (auto &[V, S] : Flow.AtExit)
    Current[V] = {S, Flow.End};
  DenseMap<const Value *, FlowSummary> Definitions;
  Flow.Suffixes.clear();
  double Weight = getWeight(*Flow.B);
  for (const Event &E : Flow.Events) {
    auto It = Current.find(E.V);
    FlowSummary S = It == Current.end() ? FlowSummary()
                                        : shift(It->second.first,
                                                It->second.second - E.Position);
    switch (E.Kind) {
    case Event::Clobber:
      S.MayClobber |= E.Units;
      S.AffinityClobbers |= E.Units;
      S.LocalBeforeUse |= E.Units;
      erase_if(S.Hints, [&](const FlowHint &H) {
        return Regs.getUnits(H.Reg).intersects(E.Units);
      });
      break;
    case Event::Use:
      if (E.Fixed)
        mergeHints(Regs, S.Hints, FlowHint{E.Fixed, 0, Weight});
      // A tied result passes its preferences on; its definition came first
      // in this walk.
      if (E.Tied)
        mergeHints(Regs, S.Hints, shift(Definitions.lookup(E.Tied), 2).Hints);
      S.NextUse = 0;
      S.UseWeight = Weight;
      S.LocalBeforeUse = RegUnits();
      break;
    case Event::Define:
      Definitions[E.V] = S;
      break;
    }
    Current[E.V] = {S, E.Position};
    auto &Suffix = Flow.Suffixes[E.V];
    // Repeated operands at one position give one answer.
    if (!Suffix.empty() && Suffix.back().first == E.Position)
      Suffix.back().second = std::move(S);
    else
      Suffix.push_back({E.Position, std::move(S)});
  }
  for (auto &Entry : Flow.Suffixes)
    std::reverse(Entry.second.begin(), Entry.second.end());
  MapVector<const Value *, FlowSummary> Entry;
  auto AddEntry = [&](const Value *V) {
    auto It = Current.find(V);
    Entry[V] = It == Current.end() ? FlowSummary()
                                   : shift(It->second.first, It->second.second);
  };
  for (const Value *V : Flow.LiveIn)
    AddEntry(V);
  for (const Value *V : Flow.Arguments)
    AddEntry(V);
  return Entry;
}

FlowSummary FlowCursor::lookahead(const Value &V) const {
  auto It = Flow.Suffixes.find(&V);
  if (It != Flow.Suffixes.end()) {
    auto &Suffix = It->second;
    auto At = partition_point(
        Suffix, [&](const auto &Entry) { return Entry.first < Position; });
    if (At != Suffix.end())
      return shift(At->second, At->first - Position);
  }
  auto Exit = Flow.AtExit.find(&V);
  return Exit == Flow.AtExit.end() ? FlowSummary()
                                   : shift(Exit->second, Flow.End - Position);
}

static void printSummary(raw_ostream &OS, const RegisterTable &Regs,
                         const FlowSummary &S) {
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
  // By the number the print gives a value, names behind numbers.
  auto Name = [&](const Value *V) {
    SmallString<16> Text;
    raw_svector_ostream TextOS(Text);
    F.printValueName(TextOS, *V);
    return std::string(Text);
  };
  auto Sorted = [&](auto &&Range) {
    std::vector<std::pair<std::string, const Value *>> Result;
    for (auto &Entry : Range)
      Result.push_back({Name(Entry.first), Entry.first});
    sort(Result, [](const auto &A, const auto &B) {
      unsigned long long NA, NB;
      bool IsNameA = StringRef(A.first).substr(1).getAsInteger(10, NA);
      bool IsNameB = StringRef(B.first).substr(1).getAsInteger(10, NB);
      if (IsNameA != IsNameB)
        return IsNameB;
      return IsNameA ? A.first < B.first : NA < NB;
    });
    return Result;
  };
  OS << "func @" << F.Name << '\n';
  for (const Block *B : F.Blocks) {
    const BlockFlow &Flow = Blocks.find(B)->second;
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
    for (auto &[Text, V] : Sorted(Flow.Entry)) {
      OS << "  ^" << B->Name << " entry " << Text << ": ";
      printSummary(OS, Regs, Flow.Entry.find(V)->second);
    }
    for (auto &[Text, V] : Sorted(Flow.Suffixes))
      for (auto &[Position, S] : Flow.Suffixes.find(V)->second) {
        OS << "  ^" << B->Name << ' ' << Text << '@' << Position << ": ";
        printSummary(OS, Regs, S);
      }
    for (auto &[Text, V] : Sorted(Flow.AtExit)) {
      OS << "  ^" << B->Name << " exit " << Text << ": ";
      printSummary(OS, Regs, Flow.AtExit.find(V)->second);
    }
  }
}
