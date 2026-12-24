//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/GenericDomTreeConstruction.h"
#include <cmath>
#include <limits>

using namespace llvm;
using namespace llvm::lindwurm;

template void
llvm::DomTreeBuilder::Calculate<lindwurm::DomTree>(lindwurm::DomTree &DT);

void lindwurm::computeDominatorTree(DomTree &DT, MIFunction &F) {
  DT.recalculate(F);
  DT.updateDFSNumbers();
}

std::vector<Block *> lindwurm::domTreePreorder(const DomTree &DT) {
  std::vector<Block *> Order;
  SmallVector<const DomTreeNodeBase<Block> *, 16> Stack = {DT.getRootNode()};
  while (!Stack.empty()) {
    const DomTreeNodeBase<Block> *Node = Stack.pop_back_val();
    Order.push_back(Node->getBlock());
    unsigned Size = Stack.size();
    append_range(Stack, Node->children());
    std::reverse(Stack.begin() + Size, Stack.end());
  }
  return Order;
}

// A depth-first walk from Roots, each in turn, along the successors that
// Allowed admits. Seen marks the blocks reached, by number.
template <typename AllowedT>
static void walkDepthFirst(ArrayRef<Block *> Roots, AllowedT Allowed,
                           std::vector<bool> &Seen, std::vector<Block *> *Pre,
                           std::vector<Block *> *Post) {
  SmallVector<std::pair<Block *, unsigned>, 16> Stack;
  for (Block *Root : Roots) {
    if (Seen[Root->Number])
      continue;
    Seen[Root->Number] = true;
    if (Pre)
      Pre->push_back(Root);
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      Block *B = Stack.back().first;
      unsigned &Next = Stack.back().second;
      Block *Found = nullptr;
      while (Next != B->Outs.size()) {
        Block *Succ = B->Outs[Next++]->Dest;
        if (!Seen[Succ->Number] && Allowed(*Succ)) {
          Found = Succ;
          break;
        }
      }
      if (!Found) {
        if (Post)
          Post->push_back(B);
        Stack.pop_back();
        continue;
      }
      Seen[Found->Number] = true;
      if (Pre)
        Pre->push_back(Found);
      Stack.push_back({Found, 0});
    }
  }
}

LoopTree::LoopTree(const MIFunction &F) {
  unsigned NumNumbers = F.getNumBlockNumbers();
  BlockLoops.assign(NumNumbers, nullptr);
  std::vector<bool> Seen(NumNumbers);
  std::vector<Block *> Reachable;
  walkDepthFirst(
      &F.getEntry(), [](Block &) { return true; }, Seen, &Reachable, nullptr);

  // The component of each block of the set that is being split.
  constexpr unsigned NoComponent = ~0u;
  std::vector<unsigned> Component(NumNumbers, NoComponent);
  std::vector<bool> Allowed(NumNumbers);
  std::vector<Block *> Post, Stack;
  std::vector<std::pair<Loop *, std::vector<Block *>>> Worklist;
  Loops.emplace_back();
  Worklist.push_back({&Loops.front(), std::move(Reachable)});
  while (!Worklist.empty()) {
    Loop *Parent = Worklist.back().first;
    std::vector<Block *> Remaining = std::move(Worklist.back().second);
    Worklist.pop_back();
    for (Block *B : Remaining) {
      Allowed[B->Number] = true;
      Seen[B->Number] = false;
    }
    Post.clear();
    walkDepthFirst(
        Remaining, [&](Block &B) { return Allowed[B.Number]; }, Seen, nullptr,
        &Post);
    // Kosaraju: against the edges, in reverse postorder.
    std::vector<std::vector<Block *>> Components;
    for (Block *Root : reverse(Post)) {
      if (Component[Root->Number] != NoComponent)
        continue;
      Component[Root->Number] = Components.size();
      Stack.push_back(Root);
      while (!Stack.empty()) {
        Block *B = Stack.back();
        Stack.pop_back();
        for (Block *Pred : B->predecessors()) {
          if (!Allowed[Pred->Number] || Component[Pred->Number] != NoComponent)
            continue;
          Component[Pred->Number] = Components.size();
          Stack.push_back(Pred);
        }
      }
      Components.emplace_back();
    }
    SmallVector<unsigned, 16> Order;
    for (Block *B : Remaining) {
      std::vector<Block *> &Blocks = Components[Component[B->Number]];
      if (Blocks.empty())
        Order.push_back(Component[B->Number]);
      Blocks.push_back(B);
    }
    for (Block *B : Remaining) {
      Allowed[B->Number] = false;
      Component[B->Number] = NoComponent;
    }
    for (unsigned I : Order) {
      std::vector<Block *> &Members = Components[I];
      Block *Header = Members.front();
      Blocks.push_back(Header);
      if (Members.size() == 1 && !is_contained(Header->successors(), Header)) {
        Parent->Members.push_back(Header);
        BlockLoops[Header->Number] = Parent;
        continue;
      }
      Loop &L = Loops.emplace_back();
      L.Depth = Parent->Depth + 1;
      L.Parent = Parent;
      L.Number = Loops.size() - 1;
      L.Members.push_back(Header);
      Parent->Members.push_back(&L);
      BlockLoops[Header->Number] = &L;
      Members.erase(Members.begin());
      Worklist.push_back({&L, std::move(Members)});
    }
  }

  Positions.assign(NumNumbers, ~0u);
  Nested.reserve(Blocks.size());
  SmallVector<std::pair<Loop *, unsigned>, 8> Around = {{&Loops.front(), 0}};
  while (!Around.empty()) {
    auto &[L, Next] = Around.back();
    if (Next == L->Members.size()) {
      L->End = Nested.size();
      Around.pop_back();
    } else if (auto *Child = dyn_cast<Loop *>(L->Members[Next++])) {
      Child->Begin = Nested.size();
      Around.push_back({Child, 0});
    } else {
      auto *B = cast<Block *>(L->Members[Next - 1]);
      Positions[B->Number] = Nested.size();
      Nested.push_back(B);
    }
  }
}

BranchProbabilities::BranchProbabilities(const LoopTree &LT) {
  // The weights of LLVM's BranchProbabilityInfo.
  constexpr uint64_t Default = 0xFFFFF, Lowest = 1, TripCount = 124 / 4;
  SmallVector<uint64_t, 8> Weights;
  Probabilities.resize(LT.Blocks.front()->getFunction().getNumBlockNumbers());
  for (Block *B : LT.Blocks) {
    std::vector<double> &Result = Probabilities[B->Number];
    unsigned NumOuts = B->Outs.size();
    if (NumOuts < 2) {
      Result.assign(NumOuts, 1.0);
      continue;
    }
    Weights.clear();
    if (B->Props.HasProbabilities) {
      Weights.append(B->Props.Probabilities.begin(),
                     B->Props.Probabilities.end());
    } else {
      const Loop &Source = *LT.getLoopFor(*B);
      const Block &Exit = B->getFunction().getExit();
      for (Block *Target : B->successors()) {
        uint64_t Weight = Default;
        // Unwinding, and a block that control does not leave.
        if (Target->Props.LandingPad || isDispatchBlock(*Target) ||
            (Target->Outs.empty() && Target != &Exit))
          Weight = Lowest;
        if (Source.Depth && !LT.contains(Source, *Target))
          Weight = std::max(Lowest, Weight / TripCount);
        Weights.push_back(Weight);
      }
    }
    uint64_t Total = 0;
    for (uint64_t &Weight : Weights) {
      Weight = std::max(Weight, Lowest);
      Total += Weight;
    }
    for (uint64_t Weight : Weights)
      Result.push_back(double(Weight) / double(Total));
  }
}

// The correctly rounded sum (Shewchuk's exact partials, as Python's fsum).
static double sumExactly(ArrayRef<double> Values) {
  SmallVector<double, 16> Partials;
  double Plain = 0.0;
  bool Finite = true;
  for (double X : Values) {
    Plain += X;
    Finite &= std::isfinite(X);
    unsigned Kept = 0;
    for (double Y : Partials) {
      if (std::fabs(X) < std::fabs(Y))
        std::swap(X, Y);
      double High = X + Y;
      double Low = Y - (High - X);
      if (Low != 0.0)
        Partials[Kept++] = Low;
      X = High;
    }
    Partials.truncate(Kept);
    Partials.push_back(X);
  }
  if (!Finite || !std::isfinite(Plain))
    return Plain;
  unsigned N = Partials.size();
  if (!N)
    return 0.0;
  double High = Partials[--N], Low = 0.0;
  while (N) {
    double X = High, Y = Partials[--N];
    High = X + Y;
    Low = Y - (High - X);
    if (Low != 0.0)
      break;
  }
  // Round half to even across the partials below.
  if (N && ((Low < 0.0 && Partials[N - 1] < 0.0) ||
            (Low > 0.0 && Partials[N - 1] > 0.0))) {
    double Y = Low * 2.0;
    double X = High + Y;
    if (Y == X - High)
      High = X;
  }
  return High;
}

template <typename KeyT>
static double sumExactly(const MapVector<KeyT, double> &M) {
  SmallVector<double, 16> Values;
  for (const auto &Entry : M)
    Values.push_back(Entry.second);
  return sumExactly(Values);
}

namespace {
using Member = Loop::Member;
using MemberEdges = MapVector<Member, MapVector<Member, double>>;

// What one entry at the header of a loop amounts to.
struct LoopSummary {
  // Visits of the blocks and entries into the child loops.
  MapVector<Member, double> Visits;
  // The probability of leaving for each block outside.
  MapVector<Block *, double> Exits;
};

class FrequencySolver {
  // An irreducible top-level loop of at most this many blocks is solved
  // exactly, in cubic time; a larger one is approximated as LLVM does.
  static constexpr unsigned ExactIrreducibleLimit = 2000;
  // LLVM's bound on the power iteration of an irreducible loop.
  static constexpr unsigned IrreducibleIterations = 16;

  const LoopTree &LT;
  const BranchProbabilities &BP;
  DenseMap<const Loop *, std::vector<Block *>> Scopes;
  DenseMap<const Loop *, LoopSummary> Summaries;
  // Loops entered at a block other than their header.
  DenseSet<const Loop *> Entered;

  // The member of L that B belongs to, or null.
  Member ownerIn(const Loop &L, Block &B) const {
    Loop *X = LT.getLoopFor(B);
    if (X == &L)
      return &B;
    while (X && X->Depth > L.Depth + 1)
      X = X->Parent;
    if (X && X->Parent == &L)
      return X;
    return nullptr;
  }

  // Where control goes from M, a block or a summarized loop.
  template <typename CallbackT>
  void forEachTarget(Member M, CallbackT Callback) {
    if (auto *L = dyn_cast<Loop *>(M)) {
      for (const auto &[Target, Probability] : Summaries[L].Exits)
        Callback(Target, Probability);
      return;
    }
    Block *B = cast<Block *>(M);
    ArrayRef<double> Probabilities = BP.get(*B);
    for (unsigned I = 0, E = B->Outs.size(); I != E; ++I)
      Callback(B->Outs[I]->Dest, Probabilities[I]);
  }

  static std::vector<Member> topologicalOrder(const MemberEdges &Edges) {
    DenseMap<Member, unsigned> InDegree;
    for (const auto &Entry : Edges)
      for (const auto &Target : Entry.second)
        ++InDegree[Target.first];
    std::vector<Member> Order;
    for (const auto &Entry : Edges)
      if (!InDegree.lookup(Entry.first))
        Order.push_back(Entry.first);
    for (unsigned I = 0; I != Order.size(); ++I)
      for (const auto &Target : Edges.find(Order[I])->second)
        if (!--InDegree[Target.first])
          Order.push_back(Target.first);
    assert(Order.size() == Edges.size() && "a layer of the loop tree cycles");
    return Order;
  }

  [[noreturn]] static void underflow() {
    report_fatal_error("the exit probability of a loop underflowed");
  }

  LoopSummary summarize(const Loop &L) {
    Block *Header = L.getHeader();
    MemberEdges Edges;
    MapVector<Member, MapVector<Block *, double>> Exits;
    for (Member M : L.Members) {
      Edges[M];
      Exits[M];
    }
    for (Member M : L.Members) {
      MapVector<Member, double> &Inside = Edges[M];
      MapVector<Block *, double> &Outside = Exits[M];
      forEachTarget(M, [&](Block *Target, double Probability) {
        // The scale below accounts for the iterations.
        if (Target == Header)
          return;
        if (Member Owner = ownerIn(L, *Target))
          Inside[Owner] += Probability;
        else
          Outside[Target] += Probability;
      });
    }
    LoopSummary Summary;
    for (Member M : L.Members)
      Summary.Visits[M] = 0.0;
    Summary.Visits[Header] = 1.0;
    for (Member M : topologicalOrder(Edges)) {
      double Mass = Summary.Visits[M];
      for (const auto &[Target, Probability] : Edges[M])
        Summary.Visits[Target] += Mass * Probability;
      for (const auto &[Target, Probability] : Exits[M])
        Summary.Exits[Target] += Mass * Probability;
    }
    // What leaves is 1 minus what comes back; summing it avoids cancellation.
    double Escape = sumExactly(Summary.Exits);
    if (!(Escape > 0))
      underflow();
    for (auto &Entry : Summary.Visits)
      Entry.second /= Escape;
    for (auto &Entry : Summary.Exits)
      Entry.second /= Escape;
    return Summary;
  }

  // The members of L with the child loops that are entered elsewhere than at
  // their header replaced by their members: only natural loops stay packaged.
  std::vector<Member> flattened(const Loop &L) const {
    if (!Entered.count(&L))
      return L.Members;
    std::vector<Member> Result;
    std::vector<Member> Stack(L.Members.rbegin(), L.Members.rend());
    while (!Stack.empty()) {
      Member M = Stack.back();
      Stack.pop_back();
      auto *Child = dyn_cast<Loop *>(M);
      if (Child && Entered.count(Child))
        Stack.insert(Stack.end(), Child->Members.rbegin(),
                     Child->Members.rend());
      else
        Result.push_back(M);
    }
    return Result;
  }

  struct InternalEdge {
    unsigned Source, Dest;
    double Probability;
  };

  // The shares of an irreducible loop's members when a profile counted some
  // of them: those keep their counts and the others settle around them.
  static std::vector<double>
  pinnedShares(ArrayRef<std::optional<uint64_t>> Weights,
               ArrayRef<InternalEdge> Internal) {
    unsigned Size = Weights.size();
    std::vector<double> Current(Size, 0.0);
    for (unsigned I = 0; I != Size; ++I)
      if (Weights[I])
        Current[I] = double(*Weights[I]);
    double Total = sumExactly(Current);
    for (unsigned Round = 0; Round != IrreducibleIterations; ++Round) {
      std::vector<double> Following(Size, 0.0);
      for (const InternalEdge &E : Internal)
        Following[E.Dest] += Current[E.Source] * E.Probability;
      for (unsigned I = 0; I != Size; ++I)
        if (Weights[I])
          Following[I] = Current[I];
      double NewTotal = sumExactly(Following);
      if (!(NewTotal > 0))
        break;
      double Ratio = NewTotal / Total;
      std::vector<double> Changes(Size);
      for (unsigned I = 0; I != Size; ++I)
        Changes[I] = std::fabs(Following[I] - Ratio * Current[I]);
      double Change = sumExactly(Changes);
      Current = std::move(Following);
      Total = NewTotal;
      if (Change < NewTotal * 0x1p-32)
        break;
    }
    for (double &Share : Current)
      Share /= Total;
    return Current;
  }

  // Summarize L and the loops it packages, approximating each irreducible
  // one as LLVM's solveIrreducibleMass() does: power iteration of the chain
  // among its members from a uniform split, or around the members whose
  // counts a profile gives.
  void summarizeEntered(const Loop &L) {
    std::vector<Member> Members = flattened(L);
    for (Member M : Members)
      if (auto *Child = dyn_cast<Loop *>(M))
        if (!Summaries.count(Child))
          summarizeEntered(*Child);
    if (!Entered.count(&L)) {
      LoopSummary Summary = summarize(L);
      Summaries[&L] = std::move(Summary);
      return;
    }
    DenseMap<Block *, unsigned> Owners;
    for (unsigned I = 0, E = Members.size(); I != E; ++I) {
      if (auto *Child = dyn_cast<Loop *>(Members[I]))
        for (Block *B : Scopes[Child])
          Owners[B] = I;
      else
        Owners[cast<Block *>(Members[I])] = I;
    }
    std::vector<InternalEdge> Internal;
    struct ExitEdge {
      unsigned Source;
      Block *Target;
      double Probability;
    };
    std::vector<ExitEdge> ExitEdges;
    for (unsigned I = 0, E = Members.size(); I != E; ++I)
      forEachTarget(Members[I], [&](Block *Target, double Probability) {
        auto It = Owners.find(Target);
        if (It != Owners.end())
          Internal.push_back({I, It->second, Probability});
        else
          ExitEdges.push_back({I, Target, Probability});
      });
    unsigned Size = Members.size();
    std::vector<std::optional<uint64_t>> Weights(Size);
    bool AnyWeight = false;
    for (unsigned I = 0; I != Size; ++I) {
      auto *Child = dyn_cast<Loop *>(Members[I]);
      Block *B = Child ? Child->getHeader() : cast<Block *>(Members[I]);
      if (B->Props.HasIrrLoopWeight) {
        Weights[I] = B->Props.IrrLoopWeight;
        AnyWeight |= B->Props.IrrLoopWeight != 0;
      }
    }
    std::vector<double> Shares;
    if (AnyWeight) {
      Shares = pinnedShares(Weights, Internal);
    } else {
      Shares.assign(Size, 1.0 / Size);
      for (unsigned Round = 0; Round != IrreducibleIterations; ++Round) {
        std::vector<double> Following(Size, 0.0);
        for (const InternalEdge &E : Internal)
          Following[E.Dest] += Shares[E.Source] * E.Probability;
        double Total = sumExactly(Following);
        // Nothing circulates: keep the uniform split.
        if (!(Total > 0))
          break;
        std::vector<double> Changes(Size);
        for (unsigned I = 0; I != Size; ++I) {
          Following[I] /= Total;
          Changes[I] = std::fabs(Following[I] - Shares[I]);
        }
        Shares = std::move(Following);
        if (sumExactly(Changes) < 0x1p-32)
          break;
      }
    }
    LoopSummary Summary;
    for (const ExitEdge &E : ExitEdges)
      Summary.Exits[E.Target] += Shares[E.Source] * E.Probability;
    double Escape = sumExactly(Summary.Exits);
    if (!(Escape > 0))
      underflow();
    for (unsigned I = 0; I != Size; ++I)
      Summary.Visits[Members[I]] = Shares[I] / Escape;
    for (auto &Entry : Summary.Exits)
      Entry.second /= Escape;
    Summaries[&L] = std::move(Summary);
  }

  // Solve (I - P^T) f = Incoming over the blocks of one irreducible loop by
  // Gaussian elimination with partial pivoting.
  void solveIrreducible(ArrayRef<Block *> Nodes, ArrayRef<double> Incoming,
                        std::vector<double> &Frequencies) const {
    unsigned Size = Nodes.size();
    DenseMap<Block *, unsigned> Indices;
    for (unsigned I = 0; I != Size; ++I)
      Indices[Nodes[I]] = I;
    std::vector<std::vector<double>> Matrix(Size,
                                            std::vector<double>(Size + 1, 0.0));
    for (unsigned Column = 0; Column != Size; ++Column) {
      Block *B = Nodes[Column];
      Matrix[Column][Size] = Incoming[B->Number];
      ArrayRef<double> Probabilities = BP.get(*B);
      for (unsigned I = 0, E = B->Outs.size(); I != E; ++I) {
        Block *Target = B->Outs[I]->Dest;
        if (Target == B)
          continue;
        // The sum of what leaves, not 1 minus what stays.
        Matrix[Column][Column] += Probabilities[I];
        auto It = Indices.find(Target);
        if (It != Indices.end())
          Matrix[It->second][Column] -= Probabilities[I];
      }
    }
    for (unsigned Column = 0; Column != Size; ++Column) {
      unsigned Pivot = Column;
      for (unsigned Row = Column + 1; Row != Size; ++Row)
        if (std::fabs(Matrix[Row][Column]) > std::fabs(Matrix[Pivot][Column]))
          Pivot = Row;
      std::swap(Matrix[Column], Matrix[Pivot]);
      double Divisor = Matrix[Column][Column];
      if (Divisor == 0)
        report_fatal_error("singular frequency system of a loop with exits");
      for (unsigned Row = Column + 1; Row != Size; ++Row) {
        double Factor = Matrix[Row][Column] / Divisor;
        if (Factor == 0)
          continue;
        Matrix[Row][Column] = 0.0;
        for (unsigned I = Column + 1; I <= Size; ++I)
          Matrix[Row][I] -= Factor * Matrix[Column][I];
      }
    }
    std::vector<double> Result(Size, 0.0), Products;
    for (unsigned Row = Size; Row--;) {
      Products.clear();
      for (unsigned Column = Row + 1; Column != Size; ++Column)
        Products.push_back(Matrix[Row][Column] * Result[Column]);
      Result[Row] = std::max(0.0, (Matrix[Row][Size] - sumExactly(Products)) /
                                      Matrix[Row][Row]);
    }
    for (unsigned I = 0; I != Size; ++I)
      Frequencies[Nodes[I]->Number] = Result[I];
  }

public:
  FrequencySolver(const LoopTree &LT, const BranchProbabilities &BP)
      : LT(LT), BP(BP) {}

  void run(std::vector<double> &Frequencies) {
    const Loop &Root = LT.getRoot();
    for (Block *B : LT.Blocks)
      for (const Loop *L = LT.getLoopFor(*B); L->Depth; L = L->Parent)
        Scopes[L].push_back(B);
    std::vector<const Loop *> Loops, Worklist = {&Root};
    while (!Worklist.empty()) {
      const Loop *L = Worklist.back();
      Worklist.pop_back();
      Loops.push_back(L);
      for (Member M : L->Members)
        if (auto *Child = dyn_cast<Loop *>(M))
          Worklist.push_back(Child);
    }

    DenseMap<const Loop *, bool> Reducible;
    DenseSet<const Loop *> Closed;
    for (const Loop *L : reverse(drop_begin(Loops))) {
      const std::vector<Block *> &Scope = Scopes[L];
      Block *Header = L->getHeader();
      bool IsEntered = false, HasExit = false;
      for (Block *B : Scope) {
        if (B != Header)
          for (Block *Pred : B->predecessors())
            IsEntered |= LT.isReachable(*Pred) && !LT.contains(*L, *Pred);
        for (Block *Succ : B->successors())
          HasExit |= !LT.contains(*L, *Succ);
      }
      if (IsEntered)
        Entered.insert(L);
      bool IsReducible = !IsEntered;
      for (Member M : L->Members)
        if (auto *Child = dyn_cast<Loop *>(M))
          IsReducible &= Reducible.lookup(Child);
      Reducible[L] = IsReducible;
      if (!HasExit) {
        Closed.insert(L);
      } else if (IsReducible) {
        LoopSummary Summary = summarize(*L);
        Summaries[L] = std::move(Summary);
      }
    }

    MemberEdges Edges;
    MapVector<Member, std::vector<Block *>> ComponentNodes;
    for (Member M : Root.Members) {
      Edges[M];
      ComponentNodes[M];
    }
    for (Block *B : LT.Blocks) {
      Member Source = ownerIn(Root, *B);
      ComponentNodes[Source].push_back(B);
      for (Block *Target : B->successors()) {
        Member Dest = ownerIn(Root, *Target);
        if (Dest != Source)
          Edges[Source][Dest] = 1.0;
      }
    }
    std::vector<double> Incoming(Frequencies.size(), 0.0);
    Incoming[LT.Blocks.front()->Number] = 1.0;
    std::vector<double> Entries;
    for (Member M : topologicalOrder(Edges)) {
      const std::vector<Block *> &Nodes = ComponentNodes[M];
      auto *L = dyn_cast<Loop *>(M);
      if (!L) {
        Block *B = cast<Block *>(M);
        Frequencies[B->Number] = Incoming[B->Number];
      } else if (Closed.count(L)) {
        bool Reached =
            any_of(Nodes, [&](Block *B) { return Incoming[B->Number] > 0; });
        for (Block *B : Nodes)
          Frequencies[B->Number] =
              Reached ? std::numeric_limits<double>::infinity() : 0.0;
      } else if (!Reducible.lookup(L) &&
                 Nodes.size() <= ExactIrreducibleLimit) {
        solveIrreducible(Nodes, Incoming, Frequencies);
      } else {
        if (!Reducible.lookup(L))
          summarizeEntered(*L);
        Entries.clear();
        for (Block *B : Nodes)
          Entries.push_back(Incoming[B->Number]);
        std::vector<std::pair<const Loop *, double>> Pending = {
            {L, sumExactly(Entries)}};
        while (!Pending.empty()) {
          auto [Current, Count] = Pending.back();
          Pending.pop_back();
          for (const auto &[Child, LocalVisits] : Summaries[Current].Visits) {
            double Visits = Count ? Count * LocalVisits : 0.0;
            if (auto *ChildLoop = dyn_cast<Loop *>(Child))
              Pending.push_back({ChildLoop, Visits});
            else
              Frequencies[cast<Block *>(Child)->Number] = Visits;
          }
        }
      }
      for (Block *B : Nodes) {
        ArrayRef<double> Probabilities = BP.get(*B);
        for (unsigned I = 0, E = B->Outs.size(); I != E; ++I) {
          Block *Target = B->Outs[I]->Dest;
          if (ownerIn(Root, *Target) != M)
            Incoming[Target->Number] +=
                Frequencies[B->Number] * Probabilities[I];
        }
      }
    }
  }
};
} // namespace

BlockFrequencies::BlockFrequencies(const LoopTree &LT,
                                   const BranchProbabilities &BP) {
  Frequencies.assign(LT.Blocks.front()->getFunction().getNumBlockNumbers(),
                     0.0);
  FrequencySolver(LT, BP).run(Frequencies);
}
