//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Code placement: decide which block each operation belongs in.
//
// Where an operation may go is a matter of the values it reads and of who
// reads its own: anywhere on the path of the dominator tree from the deepest
// definition among its operands down to the nearest common dominator of its
// uses. This is the global code motion of Click's "Global Code Motion / Global
// Value Numbering": hoist everything as far as it goes, then sink it to the
// best block that is still above all uses. Between the two, operations with
// equal operands share a block, which is when common subexpressions are
// found.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include <cmath>
#include <map>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
using OperationSet = DenseSet<const Operation *>;
using BlockUses = std::vector<Operand *>;

// How much less often than the definitions below it a block has to run to
// hold one definition for them: sums of estimated frequencies that describe
// the same paths differ by rounding.
constexpr double SiteTolerance = 1e-9;
// Blocks that the searches for a path past the definitions may visit in one
// placement. Beyond this the estimated frequencies decide alone.
constexpr int SearchBudget = 1000000;
// How often placement hoists and merges again after replacing equal block
// arguments.
constexpr unsigned MergeRounds = 4;

struct Placement {
  MIFunction &F;
  const RegisterTable &Regs;
  RegUnits Unspillable;
  function_ref<bool(const Operation &)> Reconsider;
  function_ref<bool(const Operation &)> LongLatency;
  DomTree DT;
  std::vector<Block *> Preorder;
  // The index of each block in Preorder, by number.
  std::vector<unsigned> Pre;
  std::unique_ptr<BlockFrequencies> Frequencies;
  // Uncommitted arbitrary values, kept in the entry block while their readers
  // move.
  OperationSet Parked;

  Placement(MIFunction &F, const RegUnits &Unspillable,
            function_ref<bool(const Operation &)> Reconsider,
            function_ref<bool(const Operation &)> LongLatency)
      : F(F), Regs(F.Module->Tgt.getRegisters()), Unspillable(Unspillable),
        Reconsider(Reconsider), LongLatency(LongLatency) {}

  bool isReachable(const Block *B) const { return DT.getNode(B); }
  unsigned depth(const Block *B) const { return DT.getNode(B)->getLevel(); }
  Block *idom(const Block *B) const {
    auto *IDom = DT.getNode(B)->getIDom();
    return IDom ? IDom->getBlock() : nullptr;
  }
  double frequency(const Block *B) const { return Frequencies->get(*B); }

  bool isUnspillable(const Constraint &Type) const {
    return Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(Type.Reg).intersects(Unspillable);
  }
  bool isPinned(const Operation &Op) const;
  Block *commonDominator(ArrayRef<Block *> Blocks) const {
    Block *Late = Blocks.front();
    for (Block *B : Blocks.drop_front())
      Late = DT.findNearestCommonDominator(Late, B);
    return Late;
  }
  // Whether a path from Top, which dominates Sites, reaches none of them
  // before Top again or the end of the function.
  bool avoids(Block *Top, ArrayRef<Block *> Sites, int &Budget) const;

  void hoist();
};
} // namespace

// Whether Op has to stay in its block. Anything that takes part in the state
// chain does: every block has a state argument of its own, and what orders
// against memory, may trap or has an effect must not run on paths it was not
// on. The arbitrary state and a state result nobody reads order nothing, nor
// does the frame-ready state, which holds everywhere. A reader of an
// unspillable register stays because that value cannot follow it across a
// block boundary; its definition is brought to it instead.
bool Placement::isPinned(const Operation &Op) const {
  if (Op.hasTrait(Trait::Terminator | Trait::Unscheduled) || Parked.count(&Op))
    return true;
  for (Operand *O : Op.Operands) {
    Value *V = O->get();
    if (!V)
      return true;
    if (V->Type.isState()) {
      if (!isArbitrary(V) && !isFrameReady(V))
        return true;
    } else if (isUnspillable(V->Type)) {
      return true;
    }
  }
  return any_of(Op.Results, [](const Value *R) {
    return R->Type.isState() && R->hasUses();
  });
}

bool Placement::avoids(Block *Top, ArrayRef<Block *> Sites, int &Budget) const {
  // A path that leaves the blocks Top dominates can only come back through
  // Top, so leaving already decides.
  DenseSet<Block *> Seen(Sites.begin(), Sites.end());
  Seen.insert(Top);
  SmallVector<Block *, 16> Stack = {Top};
  while (!Stack.empty()) {
    Block *B = Stack.pop_back_val();
    if (B->Outs.empty())
      return true;
    for (Block *Succ : B->successors()) {
      if (Succ == Top || !DT.dominates(Top, Succ))
        return true;
      if (Seen.count(Succ))
        continue;
      if (--Budget < 0)
        return false;
      Seen.insert(Succ);
      Stack.push_back(Succ);
    }
  }
  return false;
}

// The operations that define the operands of Op.
static SmallVector<Operation *, 8> definitions(const Operation &Op) {
  SmallVector<Operation *, 8> Result;
  for (Operand *O : Op.Operands)
    if (Operation *Def = O->get() ? O->get()->getDefiningOperation() : nullptr)
      Result.push_back(Def);
  return Result;
}

// The operations that read the results of Op.
static SmallVector<Operation *, 8> readers(const Operation &Op) {
  SmallVector<Operation *, 8> Result;
  for (Value *R : Op.Results)
    for (Operand &Use : R->uses())
      if (Operation *Reader = Use.getOperation())
        Result.push_back(Reader);
  return Result;
}

namespace {
// A depth-first walk that hands out every operation behind its neighbours.
struct WalkFrame {
  Operation *Op;
  SmallVector<Operation *, 8> Neighbours;
  unsigned Next = 0;
};
} // namespace

// Visit Start and what Neighbours leads to from it, each operation once and
// behind its neighbours.
template <typename NeighboursT, typename VisitT>
static void walkBehindNeighbours(Operation *Start, OperationSet &Visited,
                                 NeighboursT Neighbours, VisitT Visit) {
  if (!Visited.insert(Start).second)
    return;
  SmallVector<WalkFrame, 16> Stack;
  Stack.push_back({Start, Neighbours(*Start)});
  while (!Stack.empty()) {
    WalkFrame &Top = Stack.back();
    if (Top.Next != Top.Neighbours.size()) {
      Operation *Next = Top.Neighbours[Top.Next++];
      if (Visited.insert(Next).second)
        Stack.push_back({Next, Neighbours(*Next)});
      continue;
    }
    Operation *Op = Top.Op;
    Stack.pop_back();
    Visit(*Op);
  }
}

// Move every operation up to the deepest definition among its operands. They
// all dominate the operation, so they lie on one path of the tree. An
// operation without operands goes to the entry.
void Placement::hoist() {
  Block *Entry = &F.getEntry();
  OperationSet Visited;
  for (Block *StartBlock : Preorder) {
    SmallVector<Operation *, 32> Starts(StartBlock->Operations.begin(),
                                        StartBlock->Operations.end());
    for (Operation *Start : Starts)
      walkBehindNeighbours(Start, Visited, definitions, [&](Operation &Op) {
        if (!isReachable(Op.Parent) || isPinned(Op))
          return;
        Block *Early = Entry;
        for (Operand *O : Op.Operands) {
          Block *B = O->get()->getBlock();
          if (depth(B) > depth(Early))
            Early = B;
        }
        if (Early != Op.Parent)
          moveToEnd(Op, *Early);
      });
  }
}

namespace {
// Finds the least frequent block on a path of the dominator tree, the
// nearest to the lower end on a tie. Short paths are walked. Once long walks
// have covered a tree's worth of blocks, segments of power-of-two lengths are
// tabulated, each keeping the minimum nearest its start, as the walk does.
class PathMinimum {
  const Placement &P;
  int WalkBudget;
  bool HasLevels = false;
  // By index in the preorder.
  std::vector<double> Weights;
  struct Level {
    // The block this many steps up, and the least frequent on the way.
    std::vector<unsigned> Up, Minimum;
  };
  std::vector<Level> Levels;
  // By block number: the nearest block above that runs less often.
  std::vector<Block *> Rarer;

  void buildLevels() {
    HasLevels = true;
    unsigned Size = P.Preorder.size(), MaxDepth = 0;
    Level First;
    for (unsigned I = 0; I != Size; ++I) {
      Block *B = P.Preorder[I];
      Weights.push_back(P.frequency(B));
      if (std::isnan(Weights.back()))
        return;
      Block *IDom = P.idom(B);
      // The root points to itself; no query takes a segment beyond it.
      First.Up.push_back(IDom ? P.Pre[IDom->Number] : I);
      First.Minimum.push_back(I);
      MaxDepth = std::max(MaxDepth, P.depth(B));
    }
    Levels.push_back(std::move(First));
    for (unsigned Steps = 2; Steps <= MaxDepth + 1; Steps *= 2) {
      const Level &Last = Levels.back();
      Level Wider;
      for (unsigned I = 0; I != Size; ++I) {
        unsigned Near = Last.Minimum[I], Far = Last.Minimum[Last.Up[I]];
        Wider.Minimum.push_back(Weights[Far] < Weights[Near] ? Far : Near);
        Wider.Up.push_back(Last.Up[Last.Up[I]]);
      }
      Levels.push_back(std::move(Wider));
    }
  }

public:
  explicit PathMinimum(const Placement &P)
      : P(P), WalkBudget(P.Preorder.size()) {}

  // The block for an operation that may be anywhere from Early down to Late.
  // Results in unspillable registers stay with their pinned readers.
  Block *sinkBelow(Block *Early, Block *Late, bool Unspillable) {
    unsigned Steps = P.depth(Late) - P.depth(Early);
    if (!Steps || Unspillable)
      return Late;
    if (Steps >= 32) {
      if (!HasLevels && (WalkBudget -= Steps) <= 0)
        buildLevels();
      if (!Levels.empty()) {
        unsigned At = P.Pre[Late->Number], Best = At;
        for (unsigned Count = Steps + 1, I = 0; Count; Count >>= 1, ++I) {
          if (!(Count & 1))
            continue;
          unsigned Candidate = Levels[I].Minimum[At];
          if (Weights[Candidate] < Weights[Best])
            Best = Candidate;
          At = Levels[I].Up[At];
        }
        return P.Preorder[Best];
      }
    }
    Block *Best = Late;
    double BestWeight = P.frequency(Late);
    for (Block *B = Late; B != Early;) {
      B = P.idom(B);
      double Weight = P.frequency(B);
      if (Weight < BestWeight) {
        BestWeight = Weight;
        Best = B;
      }
    }
    return Best;
  }

  // Move definitions that cost Cost together up from B towards Top, both
  // exclusive: each block that runs less often than what is below takes the
  // definition. Returns the last to do so, if any, and updates Cost.
  Block *climb(Block *B, Block *Top, double &Cost) {
    if (Rarer.empty()) {
      Rarer.resize(P.F.getNumBlockNumbers());
      for (Block *X : P.Preorder) {
        double Own = P.frequency(X);
        Block *Above = P.idom(X);
        while (Above && P.frequency(Above) >= Own)
          Above = Rarer[Above->Number];
        Rarer[X->Number] = Above;
      }
    }
    unsigned Last = P.depth(Top);
    Block *Site = nullptr;
    Block *Above = P.idom(B);
    while (Above && P.depth(Above) > Last) {
      double Own = P.frequency(Above);
      if (Own < Cost * (1.0 - SiteTolerance)) {
        Site = Above;
        Cost = Own;
        Above = P.idom(Above);
      } else {
        // Those between run at least as often as Above.
        Above = Rarer[Above->Number];
      }
    }
    return Site;
  }
};

// Whether Op computes its results from nothing, which register allocation
// recreates wherever it would otherwise spill them, and may be copied.
bool isConstant(const Operation &Op) {
  return Op.Operands.empty() &&
         !Op.hasTrait(Trait::Keep | Trait::Distinct | Trait::Clobbers) &&
         all_of(Op.Results, [](const Value *R) {
           return !R->hasUses() || R->Type.Kind == Constraint::RegClass;
         });
}

// Prices merges with a preview of where sinking would put the operations:
// that follows the readers to the blocks they will end up in, not those they
// were hoisted to. A merge changes where its survivor and the definitions of
// its operands go, so that part of the preview is dropped.
class PlacementCSE : public CSEPolicy {
  Placement &P;
  CSEPolicy &Policy;
  PathMinimum &Paths;
  // Where each operation would sink to; null if nothing needs it.
  DenseMap<const Operation *, Block *> Blocks;
  // For each of those that sinks: the nearest common dominator of the blocks
  // of its uses, and whether a use needs an unspillable register.
  DenseMap<const Operation *, std::pair<Block *, bool>> Lates;
  int Budget = SearchBudget;
  // Whether the last merge put its survivor elsewhere than Existing was
  // predicted to go.
  bool SurvivorMoved = false;

  Block *predict(Operation &Start);
  void invalidate(SmallVectorImpl<Operation *> &Operations);
  bool carriesPastReads(Operation &Existing, Operation &New, Block *Merged);

public:
  PlacementCSE(Placement &P, CSEPolicy &Policy, PathMinimum &Paths)
      : P(P), Policy(Policy), Paths(Paths) {}
  bool getKey(const Operation &Op, CSEKey &Key) const override {
    return Policy.getKey(Op, Key);
  }
  Operation *merge(Operation &Existing, Operation &New) override;
  bool moved(Operation &Survivor) const {
    return SurvivorMoved && P.Reconsider(Survivor);
  }
};
} // namespace

Block *PlacementCSE::predict(Operation &Start) {
  SmallVector<std::pair<Operation *, bool>, 16> Stack = {{&Start, false}};
  while (!Stack.empty()) {
    auto [Op, Ready] = Stack.pop_back_val();
    if (Blocks.count(Op))
      continue;
    if (!P.isReachable(Op->Parent)) {
      Blocks[Op] = nullptr;
    } else if (P.isPinned(*Op)) {
      Blocks[Op] = Op->Parent;
    } else if (!Ready) {
      Stack.push_back({Op, true});
      for (Operation *Reader : readers(*Op))
        Stack.push_back({Reader, false});
    } else {
      SmallVector<Block *, 8> Uses;
      bool Unspillable = false;
      for (Value *R : Op->Results)
        for (Operand &Use : R->uses()) {
          if (!P.isReachable(Use.getReaderBlock()))
            continue;
          Block *B = Use.getEdge() ? Use.getEdge()->Source
                                   : Blocks.find(Use.getOperation())->second;
          if (!B)
            continue;
          Uses.push_back(B);
          Unspillable |= P.isUnspillable(R->Type);
        }
      Block *Result = nullptr;
      if (!Uses.empty()) {
        Block *Late = P.commonDominator(Uses);
        Lates[Op] = {Late, Unspillable};
        Result = Paths.sinkBelow(Op->Parent, Late, Unspillable);
      }
      Blocks[Op] = Result;
    }
  }
  return Blocks.find(&Start)->second;
}

void PlacementCSE::invalidate(SmallVectorImpl<Operation *> &Operations) {
  while (!Operations.empty()) {
    Operation *Op = Operations.pop_back_val();
    // A previewed operation has had its readers previewed too, so one that
    // was not ends this branch.
    if (!Blocks.erase(Op))
      continue;
    Lates.erase(Op);
    append_range(Operations, definitions(*Op));
  }
}

// Whether merging into Merged makes a loop-carried value overlap the block
// argument it replaces: the pair computes the next value of an argument it
// reads, `i + 1` passed back for `i`, and the argument is still read below
// Merged. Apart, each computation sat behind those reads on its own path and
// could take the argument's register; merged, both are live at once and the
// edge that passes the value back needs a copy on every iteration.
bool PlacementCSE::carriesPastReads(Operation &Existing, Operation &New,
                                    Block *Merged) {
  DenseSet<const Value *> Carried;
  for (Operation *Op : {&Existing, &New})
    for (Value *R : Op->Results)
      for (Operand &Use : R->uses())
        if (BlockEdge *Edge = Use.getEdge())
          Carried.insert(Edge->Dest->Arguments[Use.Number]);
  for (Operand *O : Existing.Operands) {
    Value *Argument = O->get();
    if (!Carried.count(Argument))
      continue;
    for (Operand &Use : Argument->uses()) {
      Block *B;
      if (BlockEdge *Edge = Use.getEdge()) {
        B = Edge->Source;
      } else {
        Operation *Reader = Use.getOperation();
        if (Reader == &Existing || Reader == &New)
          continue;
        B = predict(*Reader);
      }
      if (B && B != Merged && P.DT.dominates(Merged, B))
        return true;
    }
  }
  return false;
}

Operation *PlacementCSE::merge(Operation &Existing, Operation &New) {
  // Sinking chooses the definitions of a constant for all its uses together,
  // which must not depend on how many definitions it came as.
  if (isConstant(Existing) && isConstant(New)) {
    SurvivorMoved = false;
    return Policy.merge(Existing, New);
  }
  Block *First = predict(Existing), *Second = predict(New);
  double Separate = 0.0;
  if (First)
    Separate += P.frequency(First);
  if (Second)
    Separate += P.frequency(Second);
  Block *Merged = nullptr;
  if (P.isPinned(Existing) || P.isPinned(New)) {
    Merged = Existing.Parent;
  } else {
    Block *Late = nullptr;
    bool Unspillable = false;
    for (Operation *Op : {&Existing, &New}) {
      auto It = Lates.find(Op);
      if (It == Lates.end())
        continue;
      Late = Late ? P.DT.findNearestCommonDominator(Late, It->second.first)
                  : It->second.first;
      Unspillable |= It->second.second;
    }
    if (Late)
      Merged = Paths.sinkBelow(Existing.Parent, Late, Unspillable);
  }
  // Equal cost is a gain in size. The tolerance keeps differently rounded
  // probabilities from rejecting it.
  if ((Merged ? P.frequency(Merged) : 0.0) > Separate * (1.0 + 1e-9))
    return nullptr;
  // Estimated probabilities make cold paths look likely: two assertion
  // failures of 0.6 each outweigh the entry. So the merged computation must
  // not run on a path where neither of the two would. That needs looking at
  // only when both lie below the merged one: one at or above it runs on every
  // path through it.
  if (Merged && First && Second && !P.DT.dominates(First, Merged) &&
      !P.DT.dominates(Second, Merged) &&
      (P.avoids(Merged, {First, Second}, Budget) ||
       carriesPastReads(Existing, New, Merged)))
    return nullptr;
  // The policy takes the operands of one of them away.
  SmallVector<Operation *, 16> Stale = {&Existing, &New};
  append_range(Stale, definitions(Existing));
  append_range(Stale, definitions(New));
  Operation *Survivor = Policy.merge(Existing, New);
  if (Survivor) {
    invalidate(Stale);
    SurvivorMoved = Merged && Merged != First;
  }
  return Survivor;
}

static bool hasCall(const Block &B) {
  return any_of(B.Operations,
                [](const Operation *Op) { return Op->hasTrait(Trait::Call); });
}

namespace {
// Sinks every operation towards its uses and out of loops.
class Sinker {
  Placement &P;
  PathMinimum &Paths;
  OperationSet Visited;
  // Whether an operation is slow or computes from one that is.
  DenseMap<const Operation *, bool> Chains;
  // The operations of such chains that are placed.
  OperationSet ChainPlaced;
  int Budget = SearchBudget;

  bool isLongLatencyChain(const Operation &Op, unsigned Depth = 16);
  bool hasLateCalls(const Operation &Op, Block *Late) const;
  Block *sinkBeforeCalls(Block *Early, Block *Late, bool LateCalls) const;
  using Site = std::pair<Block *, BlockUses>;
  std::vector<Site> constantSites(Operation &Op);
  void copyConstant(Operation &Op, ArrayRef<Site> Sites);
  void sink(Operation &Op);

public:
  Sinker(Placement &P, PathMinimum &Paths) : P(P), Paths(Paths) {}
  void run();
};
} // namespace

bool Sinker::isLongLatencyChain(const Operation &Op, unsigned Depth) {
  auto It = Chains.find(&Op);
  if (It != Chains.end())
    return It->second;
  bool Result = P.LongLatency(Op);
  if (!Result && Depth)
    for (Operand *O : Op.Operands) {
      Value *V = O->get();
      Operation *Def = V->getDefiningOperation();
      if (Def && !V->Type.isState() && isLongLatencyChain(*Def, Depth - 1)) {
        Result = true;
        break;
      }
    }
  Chains[&Op] = Result;
  return Result;
}

// Whether the calls of Late may be the last before a use of Op. Not for a
// use by a chain operation in Late that is placed, which the chain stays
// with, nor for a use behind a call in a block between Late and it.
bool Sinker::hasLateCalls(const Operation &Op, Block *Late) const {
  for (Value *R : Op.Results)
    for (Operand &Use : R->uses()) {
      Block *B = Use.getReaderBlock();
      if (Use.getEdge()) {
        // The value of an edge is read behind the calls of its source.
        if (B != Late && hasCall(*B))
          continue;
      } else if (B == Late && ChainPlaced.count(Use.getOperation())) {
        continue;
      }
      if (!P.isReachable(B))
        continue;
      bool CallBetween = false;
      while (B != Late && !CallBetween) {
        B = P.idom(B);
        CallBetween = B != Late && hasCall(*B);
      }
      if (!CallBetween)
        return true;
    }
  return false;
}

// As PathMinimum::sinkBelow(), but of the blocks that tie for the lowest
// frequency the latest above the last block with a call before a use: a chain
// that sinks below a call starts only when the call returns, where above it
// the two overlap. Higher still it would be live across the calls before as
// well. The calls of Late count if LateCalls.
Block *Sinker::sinkBeforeCalls(Block *Early, Block *Late,
                               bool LateCalls) const {
  SmallVector<Block *, 16> Path = {Late};
  while (Path.back() != Early)
    Path.push_back(P.idom(Path.back()));
  std::reverse(Path.begin(), Path.end());
  double Lowest = P.frequency(Path.front());
  for (Block *B : Path)
    Lowest = std::min(Lowest, P.frequency(B));
  // Within a block with a call the scheduler may put the chain behind it, so
  // that block must lie below the chosen one.
  int LastCall = -1;
  for (unsigned I = 0, E = Path.size() - 1; I != E; ++I)
    if (hasCall(*Path[I]))
      LastCall = I;
  if (LateCalls && hasCall(*Late))
    LastCall = Path.size() - 1;
  Block *LastTie = nullptr, *Above = nullptr;
  for (unsigned I = 0, E = Path.size(); I != E; ++I) {
    if (P.frequency(Path[I]) != Lowest)
      continue;
    LastTie = Path[I];
    if (int(I) < LastCall)
      Above = Path[I];
  }
  return Above ? Above : LastTie;
}

// The blocks to define the constant Op in, each with the uses its definition
// serves, in preorder; none if a use is unreachable.
//
// Only the blocks on the paths of the dominator tree down to the uses matter.
// From the uses up, each either holds a definition for everything below it or
// leaves the definitions below where they are: a block that uses the constant
// holds it; a block with one path below it holds the definition if it runs
// less often; and a block where the paths to several definitions part holds
// one for all of them if it runs less often than they do together and no path
// from it avoids them all. A definition then runs on no path that needs none,
// whatever the branch probabilities.
std::vector<Sinker::Site> Sinker::constantSites(Operation &Op) {
  Block *Early = Op.Parent;
  DenseMap<Block *, BlockUses> Own;
  for (Value *R : Op.Results)
    for (Operand &Use : R->uses()) {
      Block *B = Use.getReaderBlock();
      if (!P.isReachable(B))
        return {};
      Own[B].push_back(&Use);
    }
  // The paths as a tree of Early, the blocks with uses and those where paths
  // part: in preorder, each with the next one above.
  SmallVector<Block *, 16> Ends;
  for (auto &Entry : Own)
    if (Entry.first != Early)
      Ends.push_back(Entry.first);
  auto ByPreorder = [&](Block *A, Block *B) {
    return P.Pre[A->Number] < P.Pre[B->Number];
  };
  sort(Ends, ByPreorder);
  DenseMap<Block *, Block *> Parents = {{Early, nullptr}};
  SmallVector<Block *, 16> Path = {Early};
  for (Block *B : Ends) {
    Block *Join = P.DT.findNearestCommonDominator(Path.back(), B);
    Block *Below = nullptr;
    while (P.depth(Path.back()) > P.depth(Join))
      Below = Path.pop_back_val();
    if (Path.back() != Join) {
      Parents[Join] = Path.back();
      Parents[Below] = Join;
      Path.push_back(Join);
    }
    Parents[B] = Join;
    Path.push_back(B);
  }
  SmallVector<Block *, 16> Order;
  for (auto &Entry : Parents)
    Order.push_back(Entry.first);
  sort(Order, ByPreorder);
  // The children of each, the last in preorder first.
  DenseMap<Block *, SmallVector<Block *, 2>> Children;
  for (Block *B : reverse(Order))
    if (Block *Parent = Parents[B])
      Children[Parent].push_back(B);

  DenseMap<Block *, double> Cost;
  // The highest block with a definition on the path from each block up to the
  // next in Order, itself included; null if its definitions are below.
  DenseMap<Block *, Block *> Holder;
  SmallVector<Block *, 8> Sites, Stack;
  for (Block *B : reverse(Order)) {
    ArrayRef<Block *> Below = Children[B];
    double Copies = 0.0;
    for (Block *Child : Below)
      Copies += Cost[Child];
    bool Held = Own.count(B);
    if (!Held && P.frequency(B) < Copies * (1.0 - SiteTolerance)) {
      Held = Below.size() == 1;
      if (!Held) {
        // The highest blocks below B that hold a definition.
        Sites.clear();
        Stack.assign(Below.begin(), Below.end());
        while (!Stack.empty()) {
          Block *X = Stack.pop_back_val();
          if (Block *Site = Holder[X])
            Sites.push_back(Site);
          else
            append_range(Stack, Children[X]);
        }
        Held = !P.avoids(B, Sites, Budget);
      }
    }
    Block *Site = Held ? B : nullptr;
    double Total = Held ? P.frequency(B) : Copies;
    if (Block *Parent = Parents[B])
      if (Block *Higher = Paths.climb(B, Parent, Total))
        Site = Higher;
    Cost[B] = Total;
    Holder[B] = Site;
  }
  std::vector<Site> Result;
  for (Block *B : Order) {
    BlockUses &Uses = Own[B];
    // In preorder, what a site serves follows it directly.
    if (!Result.empty() && P.DT.dominates(Result.back().first, B))
      append_range(Result.back().second, Uses);
    else if (Block *Site = Holder[B])
      Result.push_back({Site, Uses});
  }
  return Result;
}

// Move the constant Op to the first of Sites and make a copy for each of the
// others. Each dominates its uses, so no block argument joins them, and each
// stays a definition that register allocation can recreate.
void Sinker::copyConstant(Operation &Op, ArrayRef<Site> Sites) {
  if (Sites.front().first != Op.Parent)
    moveToEnd(Op, *Sites.front().first);
  for (const Site &S : Sites.drop_front()) {
    Operation &Copy = P.F.cloneOperation(Op);
    insertAtEnd(*S.first, Copy);
    Visited.insert(&Copy);
    for (Operand *Use : S.second)
      Use->set(Copy.Results[Use->get()->Number]);
  }
}

void Sinker::sink(Operation &Op) {
  // Whatever is not pinned has no effect but its results.
  if (!Op.Parent || !P.isReachable(Op.Parent) || P.isPinned(Op))
    return;
  if (none_of(Op.Results, [](const Value *R) { return R->hasUses(); })) {
    removeOperation(Op);
    return;
  }
  SmallVector<Block *, 8> UseBlocks;
  bool Unspillable = false;
  for (Value *R : Op.Results) {
    Unspillable |= R->hasUses() && P.isUnspillable(R->Type);
    for (Operand &Use : R->uses())
      // Code the entry does not reach holds nothing in place.
      if (P.isReachable(Use.getReaderBlock()))
        UseBlocks.push_back(Use.getReaderBlock());
  }
  if (UseBlocks.empty())
    return;
  Block *Early = Op.Parent;
  Block *Late = P.commonDominator(UseBlocks);
  Block *Best;
  if (!Unspillable && isLongLatencyChain(Op)) {
    Best = sinkBeforeCalls(Early, Late, hasLateCalls(Op, Late));
    ChainPlaced.insert(&Op);
  } else {
    Best = Paths.sinkBelow(Early, Late, Unspillable);
  }
  if (!Unspillable && isConstant(Op)) {
    std::vector<Site> Sites = constantSites(Op);
    if (Sites.size() > 1) {
      copyConstant(Op, Sites);
      return;
    }
    if (Sites.size() == 1)
      Best = Sites.front().first;
  }
  if (Best != Early)
    moveToEnd(Op, *Best);
}

void Sinker::run() {
  // Readers first, since where they end up is what counts.
  for (Block *StartBlock : reverse(P.Preorder)) {
    SmallVector<Operation *, 32> Starts(StartBlock->Operations.begin(),
                                        StartBlock->Operations.end());
    for (Operation *Start : reverse(Starts))
      walkBehindNeighbours(Start, Visited, readers,
                           [&](Operation &Op) { sink(Op); });
  }
}

// Whether two values are the same bits of registers of one class, so that one
// holding what the other holds holds all of it.
static bool sameRegisterKind(const Value &A, const Value &B) {
  return A.Type.Kind == Constraint::RegClass &&
         B.Type.Kind == Constraint::RegClass && A.Type.Class == B.Type.Class &&
         A.Type.SubReg == B.Type.SubReg;
}

// An argument that every edge passes the same value is that value, and two
// arguments of a block that receive the same on every edge are one. "The
// same" counts the arguments found equal so far: the numbering is optimistic,
// so the relation follows cycles of them.
//
// Only arguments in a register class take part, each with a leader of the
// same class and bits; not those an edge passes an uncommitted arbitrary
// value, nor those of a block that Skip names.
std::vector<std::pair<Value *, Value *>>
lindwurm::equalArguments(MIFunction &F,
                         function_ref<Value *(const Value &)> GetMoved,
                         function_ref<bool(const Block &)> Skip, bool AnyBits) {
  auto SameKind = [&](const Value &A, const Value &B) {
    return AnyBits ? A.Type.Kind == Constraint::RegClass &&
                         B.Type.Kind == Constraint::RegClass &&
                         A.Type.Class == B.Type.Class
                   : sameRegisterKind(A, B);
  };
  ReversePostOrderTraversal<MIFunction *> Order(&F);
  std::vector<bool> Reachable(F.getNumBlockNumbers());
  unsigned NumReachable = 0;
  for (Block *B : Order) {
    Reachable[B->Number] = true;
    ++NumReachable;
  }
  std::vector<std::pair<Block *, std::vector<Value *>>> Joined;
  DenseSet<const Value *> Tracked;
  for (Block *B : Order) {
    if (B->Ins.empty() || (Skip && Skip(*B)))
      continue;
    std::vector<Value *> Arguments;
    for (Value *Argument : B->Arguments)
      if (Argument->Type.Kind == Constraint::RegClass &&
          none_of(B->Ins, [&](BlockEdge *Edge) {
            return isArbitrary(Edge->Operands[Argument->Number]->get());
          }))
        Arguments.push_back(Argument);
    Tracked.insert(Arguments.begin(), Arguments.end());
    if (!Arguments.empty())
      Joined.push_back({B, std::move(Arguments)});
  }
  // The leader of each argument so far, in the order they were first numbered.
  MapVector<Value *, Value *> Numbers;
  // A numbering that does not settle in this many walks proves nothing.
  for (unsigned Walk = 0, E = NumReachable + 16; Walk != E; ++Walk) {
    bool Changed = false;
    for (auto &[B, Arguments] : Joined) {
      // The arguments that receive the same on every edge; null stands for an
      // edge whose source no walk has numbered yet.
      std::map<std::vector<Value *>, std::vector<Value *>> Joins;
      for (Value *Argument : Arguments) {
        std::vector<Value *> Incoming;
        Value *First = nullptr;
        bool Agree = true;
        for (BlockEdge *Edge : B->Ins) {
          if (!Reachable[Edge->Source->Number])
            continue;
          Value *V = Edge->Operands[Argument->Number]->get();
          while (Value *Moved = GetMoved(*V))
            V = Moved;
          Value *Number = Tracked.count(V) ? Numbers.lookup(V) : V;
          Incoming.push_back(Number);
          if (!Number)
            continue;
          if (!First)
            First = Number;
          else if (Number != First)
            Agree = false;
        }
        Value *Leader = Argument;
        if (First && Agree && SameKind(*First, *Argument)) {
          Leader = First;
        } else {
          std::vector<Value *> &Same = Joins[Incoming];
          auto It = find_if(
              Same, [&](Value *Other) { return SameKind(*Other, *Argument); });
          if (It != Same.end())
            Leader = *It;
          else
            Same.push_back(Argument);
        }
        Value *&Number = Numbers[Argument];
        Changed |= Number != Leader;
        Number = Leader;
      }
    }
    if (Changed)
      continue;
    std::vector<std::pair<Value *, Value *>> Result;
    for (auto &[Argument, Leader] : Numbers)
      if (Leader != Argument)
        Result.push_back({Argument, Leader});
    return Result;
  }
  return {};
}

// Whether B takes the results of the function, or what the unwinder or a
// second return passes.
static bool hasFixedArguments(const Block &B) {
  return &B == &B.getFunction().getExit() || B.Props.LandingPad ||
         B.Props.AbnormalEntry;
}

// Whether two arguments of a block can be one: every edge passes both the same
// value or one of them an arbitrary value, and some edge the same.
static bool agreeButForArbitrary(const Value &A, const Value &B) {
  if (!sameRegisterKind(A, B))
    return false;
  bool Same = false;
  for (BlockEdge *Edge : cast<Block>(A.Owner)->Ins) {
    const Value *InA = Edge->Operands[A.Number]->get();
    const Value *InB = Edge->Operands[B.Number]->get();
    if (InA == InB)
      Same = true;
    else if (!isArbitrary(InA) && !isArbitrary(InB))
      return false;
  }
  return Same;
}

// The unrolled loop and its remainder pass the values of the last iteration
// both to the code after the loop and to the next loop. An edge around the
// first loop has a value for only one of the two, and an arbitrary one takes
// what the other argument gets, so that one register serves both.
static void joinArbitraryArguments(Block &B) {
  SmallVector<Value *, 8> Partial;
  for (Value *Argument : B.Arguments)
    if (Argument->Type.Kind == Constraint::RegClass &&
        any_of(B.Ins, [&](BlockEdge *Edge) {
          return isArbitrary(Edge->Operands[Argument->Number]->get());
        }))
      Partial.push_back(Argument);
  for (Value *Argument : Partial) {
    auto It = find_if(B.Arguments, [&](Value *Other) {
      return Other != Argument && agreeButForArbitrary(*Argument, *Other);
    });
    if (It == B.Arguments.end())
      continue;
    Value &Leader = **It;
    // Each arbitrary value has one reader, an edge into B.
    SmallVector<Operation *, 4> Unread;
    for (BlockEdge *Edge : B.Ins) {
      Operand &Into = *Edge->Operands[Leader.Number];
      Operand &From = *Edge->Operands[Argument->Number];
      if (Into.get() == From.get())
        continue;
      if (isArbitrary(Into.get())) {
        Unread.push_back(Into.get()->getDefiningOperation());
        Into.set(From.get());
      } else {
        Unread.push_back(From.get()->getDefiningOperation());
      }
    }
    Argument->replaceAllUsesWith(Leader);
    removeBlockArgument(*Argument);
    for (Operation *Op : Unread)
      removeOperation(*Op);
  }
}

// Replace every block argument that equals another value by that value and
// remove it; whether any went. What only fed a removed argument is left
// without a use.
static bool mergeEqualArguments(MIFunction &F, const CSEPolicy &Policy) {
  std::vector<std::pair<Value *, Value *>> Leaders = equalArguments(
      F, [&](const Value &V) { return Policy.getMoved(V); }, hasFixedArguments);
  for (auto [Argument, Leader] : Leaders)
    Argument->replaceAllUsesWith(*Leader);
  for (auto &Entry : Leaders)
    removeBlockArgument(*Entry.first);
  return !Leaders.empty();
}

void lindwurm::placeOperations(
    MIFunction &F, const RegUnits &Unspillable, CSEPolicy &Policy,
    function_ref<bool(const Operation &)> Reconsider,
    function_ref<bool(const Operation &)> LongLatency) {
  for (Block *B : F.Blocks)
    if (!hasFixedArguments(*B))
      joinArbitraryArguments(*B);

  Placement P(F, Unspillable, Reconsider, LongLatency);
  Block &Entry = F.getEntry();
  std::vector<std::vector<Operation *>> Original;
  for (Block *B : F.Blocks)
    Original.emplace_back(B->Operations.begin(), B->Operations.end());

  // An uncommitted arbitrary value is read once, in its block, and is never
  // live. Park each in the entry block, pinned, so that its reader moves as if
  // it read nothing.
  std::vector<Operation *> ParkedOrder;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Op->Name == &GenericOp::Arbitrary && !Op->Results.empty() &&
          Op->Results[0]->getNumUses() == 1 && isArbitrary(Op->Results[0]))
        ParkedOrder.push_back(Op);
  for (Operation *Op : ParkedOrder) {
    ArenaVector<Operation *> &Ops = Op->Parent->Operations;
    Ops.erase(find(Ops, Op) - Ops.begin());
    Entry.Operations.insert(F.Alloc, 0, Op);
    Op->Parent = &Entry;
    P.Parked.insert(Op);
  }

  computeDominatorTree(P.DT, F);
  P.Preorder = domTreePreorder(P.DT);
  P.Pre.resize(F.getNumBlockNumbers());
  for (unsigned I = 0, E = P.Preorder.size(); I != E; ++I)
    P.Pre[P.Preorder[I]->Number] = I;
  P.hoist();
  LoopTree LT(F);
  P.Frequencies =
      std::make_unique<BlockFrequencies>(LT, BranchProbabilities(LT));
  // Nothing is emitted for the dispatch block of abnormal edges, so it is
  // never the place for code, as rarely as it runs.
  for (Block *B : F.Blocks)
    if (isDispatchBlock(*B)) {
      P.Frequencies->set(*B, std::numeric_limits<double>::infinity());
      break;
    }
  // Code in a block that only passes on a critical edge runs its jump too,
  // which costs nothing while the block stays empty. Not for the one way into
  // a loop from outside, which layout puts in front of the loop.
  for (Block *B : F.Blocks) {
    if (B->Operations.size() != 1 ||
        B->getTerminator()->Name->Shape != ControlFlow::Jump ||
        B->Ins.size() != 1 || B->Ins[0]->Source->Outs.size() == 1)
      continue;
    Block *Dest = B->Outs[0]->Dest;
    if (any_of(Dest->Ins, [&](BlockEdge *In) {
          return In->Source != B && !P.DT.dominates(Dest, In->Source);
        }))
      P.Frequencies->set(*B, 2 * P.frequency(B));
  }
  PathMinimum Paths(P);
  for (unsigned Round = 0;; ++Round) {
    PlacementCSE CSE(P, Policy, Paths);
    eliminateCommonSubexpressions(
        P.DT, P.Preorder, CSE,
        [&](Operation &Survivor) { return CSE.moved(Survivor); });
    // Operations merged into one make the arguments they were passed to
    // equal, and an argument replaced by what it holds lets its readers go
    // further up and meet others.
    if (Round == MergeRounds || !mergeEqualArguments(F, Policy))
      break;
    P.hoist();
  }
  Sinker(P, Paths).run();

  // Each parked value joins its reader, wherever that went, and so stays
  // uncommitted; one whose reader is gone goes as well.
  for (Operation *Op : ParkedOrder) {
    Value &Result = *Op->Results[0];
    if (!Result.hasUses())
      removeOperation(*Op);
    else if (Operand *Use = Result.getSingleUse())
      moveToEnd(*Op, *Use->getReaderBlock());
  }

  // The scheduler keeps the order it finds where it has a choice, so what
  // stayed in its block gets its order back; what arrived follows.
  for (unsigned I = 0, E = F.Blocks.size(); I != E; ++I) {
    Block *B = F.Blocks[I];
    OperationSet Before(Original[I].begin(), Original[I].end());
    SmallVector<Operation *, 32> Order;
    for (Operation *Op : Original[I])
      if (Op->Parent == B && !Op->hasTrait(Trait::Terminator))
        Order.push_back(Op);
    for (Operation *Op : B->Operations)
      if (!Before.count(Op))
        Order.push_back(Op);
    for (Operation *Op : B->Operations)
      if (Op->hasTrait(Trait::Terminator))
        Order.push_back(Op);
    assert(Order.size() == B->Operations.size());
    std::copy(Order.begin(), Order.end(), B->Operations.begin());
  }
}
