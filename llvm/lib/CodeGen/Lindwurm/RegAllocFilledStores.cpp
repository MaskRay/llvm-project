//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Removing spill stores into slots that hold the stored value already.
//
// Runs on allocated MIR once every store, reload and edge transfer is in
// place. A store goes when, on every path to it, the last store into its slot
// wrote the same bits: the bytes of the frame stay what they were at every
// point, so nothing else changes.
//
// The same bits are proven by value numbering over the transfers that the
// target recognizes: a copy holds what its source holds, a reload what its
// slot holds, a block argument what its edges pass if they all pass the same,
// and so does a slot at the top of a block. Two of those in one block that
// receive the same on every edge hold the same, which is how a slot is found
// to hold the argument of a loop header. An immediate is known by its number.
// A slot nothing has stored to yet and every other value hold something of
// their own. The numbering is optimistic: an edge not visited yet does not
// speak against the others, and the walk repeats until nothing changes.
//
//===----------------------------------------------------------------------===//

#include "RegAllocParts.h"
#include "llvm/ADT/PostOrderIterator.h"
#include <deque>
#include <map>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// The walks allowed beyond one per block before the numbering counts as not
// settling.
constexpr unsigned SpareWalks = 16;
// The most pairs of incoming edges looked at to prove one equality that the
// numbers do not show.
constexpr int EqualityEdgeLimit = 128;
// The width of a whole register.
constexpr unsigned Whole = ~0u;

struct SlotJoin;

// What stands for everything proven to hold the same bits: a value, the
// contents of a slot before any store, the contents of a slot where stores
// meet, the low bits of another number, or a constant.
struct NumberNode {
  enum KindTy : uint8_t { OfValue, InitialSlot, OfJoin, Low, Constant };
  KindTy Kind;
  const Value *V = nullptr;
  SlotJoin *Join = nullptr;
  unsigned Bits = 0;
};
// Null for what an edge not visited yet passes.
using Number = const NumberNode *;

// What a slot holds at some point: what a store wrote, what meets at a join,
// or what it held on entry.
struct SlotDefinition {
  Operation *Store = nullptr;
  SlotJoin *Join = nullptr;
  StackObject *Initial = nullptr;
};

// The contents of one slot where its reaching stores meet.
struct SlotJoin {
  Block *B;
  // Per incoming edge of the block.
  SmallVector<SlotDefinition, 2> Incoming;
  NumberNode Own{NumberNode::OfJoin, nullptr, this};
  Number Current = nullptr;
  explicit SlotJoin(Block *B) : B(B) {}
};

struct Event {
  Operation *Op;
  ValueTransfer Transfer;
};

struct SlotAccesses {
  // The last store of each block, so far.
  DenseMap<Block *, Operation *> Stores;
  // The accesses in front of the first store of their block.
  std::vector<std::pair<Block *, Operation *>> ReadsAtEntry;
};

// The innermost block with a definition whose subtree of the dominator tree
// a position of its preorder lies in.
struct DefinitionRanges {
  std::vector<int> Positions;
  std::vector<Block *> Blocks;

  Block *at(const DomTreeNodeBase<Block> *Node) const {
    if (!Node)
      return nullptr;
    auto It = upper_bound(Positions, int(Node->getDFSNumIn()));
    return Blocks[It - Positions.begin() - 1];
  }
};

class Numbering {
  MIFunction &F;
  const RegisterTable &Regs;
  const DenseSet<StackObject *> &Slots;
  RegAllocTarget &Target;
  DomTree DT;

  // The reachable blocks in reverse postorder, and the edges into each from
  // a reachable block.
  std::vector<Block *> Blocks;
  DenseMap<const Block *, SmallVector<BlockEdge *, 2>> Edges;
  DenseMap<const Block *, std::vector<Event>> Events;
  // The register arguments that take what their edges pass.
  DenseMap<const Block *, SmallVector<Value *, 4>> Arguments;
  // The definition that each load and store finds in its slot.
  DenseMap<const Operation *, SlotDefinition> Reaching;
  DenseMap<const Block *, SmallVector<SlotJoin *, 2>> Joins;
  std::deque<SlotJoin> JoinStorage;
  // The values a walk numbers: the results of moves and reloads, and the
  // arguments above. Any other value is its own number.
  DenseSet<const Value *> Tracked;
  DenseMap<const Value *, Number> Numbers;
  // What a slot held in front of each store, and what the store writes.
  MapVector<Operation *, Number> Before;
  DenseMap<const Operation *, Number> Written;

  std::deque<NumberNode> Nodes;
  DenseMap<const Value *, Number> ValueNodes;
  DenseMap<const StackObject *, Number> SlotNodes;
  DenseMap<std::pair<unsigned, Number>, Number> LowNodes;
  std::map<uint64_t, Number> ConstantNodes;
  // The joins of one walk by their block and what its edges pass.
  std::map<std::vector<const void *>, Number> JoinNumbers;
  // How many low bits the number of a join holds: the most that an edge
  // passed in any walk so far.
  DenseMap<Number, unsigned> Widths;
  bool Changed = false;

  Number ofValue(const Value &V) {
    Number &N = ValueNodes[&V];
    if (!N)
      N = &Nodes.emplace_back(NumberNode{NumberNode::OfValue, &V});
    return N;
  }
  Number ofSlot(const StackObject &Slot) {
    Number &N = SlotNodes[&Slot];
    if (!N)
      N = &Nodes.emplace_back(NumberNode{NumberNode::InitialSlot});
    return N;
  }
  Number ofConstant(uint64_t Constant) {
    Number &N = ConstantNodes[Constant];
    if (!N)
      N = &Nodes.emplace_back(NumberNode{NumberNode::Constant});
    return N;
  }

  unsigned getBits(Number N) const;
  Number getLow(Number N, unsigned Bits);
  Number getNumber(const Value &V);
  void assign(const Value &V, Number N);
  Number join(const Block &B, Number Own, ArrayRef<Number> Incoming);
  Number getSlotNumber(const SlotDefinition &D);
  const Block *getJoinBlock(Number N) const;
  SmallVector<Number, 4> getEdgeNumbers(Number Join, const Block &B);
  bool isAvailableOnEntry(Number N, const Block &B) const;
  bool haveEqualReachingNumbers(Number Left, Number Right);
  unsigned getNumUnits(const Value &V) const;
  DenseSet<StackObject *> collectEvents();
  DefinitionRanges getDefinitionRanges(const SlotAccesses &Accesses,
                                       const DenseSet<Block *> &Frontier);
  void resolveSlots();
  void walk();

public:
  Numbering(MIFunction &F, const DenseSet<StackObject *> &Slots,
            RegAllocTarget &Target)
      : F(F), Regs(F.Module->Tgt.getRegisters()), Slots(Slots), Target(Target) {
  }
  unsigned run();
};
} // namespace

static bool isArbitraryInstance(const Value *V) {
  const Operation *Def = V ? V->getDefiningOperation() : nullptr;
  return Def && Def->Name == &GenericOp::Arbitrary;
}

// How many low bits N holds at most: a truncation, or a join of truncations.
unsigned Numbering::getBits(Number N) const {
  if (N->Kind == NumberNode::Low)
    return N->Bits;
  auto It = Widths.find(N);
  return It == Widths.end() ? Whole : It->second;
}

// What a transfer of the low Bits bits leaves of N: itself where it holds no
// more.
Number Numbering::getLow(Number N, unsigned Bits) {
  if (!Bits || !N || getBits(N) <= Bits)
    return N;
  Number &Low = LowNodes[{Bits, N}];
  if (!Low)
    Low = &Nodes.emplace_back(
        NumberNode{NumberNode::Low, nullptr, nullptr, Bits});
  return Low;
}

Number Numbering::getNumber(const Value &V) {
  if (Tracked.count(&V))
    return Numbers.lookup(&V);
  return ofValue(V);
}

void Numbering::assign(const Value &V, Number N) {
  Number &Known = Numbers[&V];
  if (Known == N)
    return;
  Known = N;
  Changed = true;
}

// The number of what B receives as Incoming on its edges: that of the edges
// if they agree, that of an earlier join of the block that receives the same,
// or Own.
//
// A join that every edge passes truncated holds no more bits than the widest
// of them. One of the edges may pass a truncation of the join itself, around
// a loop, so the width is kept from walk to walk and only grows: worked out
// anew in each walk, the join would be narrow in one and whole in the next
// without end.
Number Numbering::join(const Block &B, Number Own, ArrayRef<Number> Incoming) {
  Number First = nullptr;
  bool Agree = true;
  unsigned Widest = 0;
  for (Number N : Incoming) {
    if (!N)
      continue;
    Widest = std::max(Widest, getBits(N));
    if (!First)
      First = N;
    else if (N != First)
      Agree = false;
  }
  if (!First || Agree)
    return First;
  std::vector<const void *> Key = {&B};
  Key.insert(Key.end(), Incoming.begin(), Incoming.end());
  Number N = JoinNumbers.try_emplace(std::move(Key), Own).first->second;
  auto It = Widths.find(N);
  if (It != Widths.end()) {
    Widest = std::max(Widest, It->second);
    if (Widest == It->second)
      return N;
    Changed = true;
  }
  Widths[N] = Widest;
  return N;
}

Number Numbering::getSlotNumber(const SlotDefinition &D) {
  if (D.Store)
    return Written.lookup(D.Store);
  if (D.Join)
    return D.Join->Current;
  return ofSlot(*D.Initial);
}

// The block where N is what its edges pass, if it is that of a join.
const Block *Numbering::getJoinBlock(Number N) const {
  if (N->Kind == NumberNode::OfJoin)
    return N->Join->B;
  if (N->Kind == NumberNode::OfValue && Tracked.count(N->V))
    return dyn_cast<Block>(N->V->Owner);
  return nullptr;
}

SmallVector<Number, 4> Numbering::getEdgeNumbers(Number Join, const Block &B) {
  SmallVector<Number, 4> Result;
  if (Join->Kind == NumberNode::OfJoin) {
    for (const SlotDefinition &Source : Join->Join->Incoming)
      Result.push_back(getSlotNumber(Source));
    return Result;
  }
  for (BlockEdge *Edge : Edges[&B])
    Result.push_back(getNumber(*Edge->Operands[Join->V->Number]->get()));
  return Result;
}

bool Numbering::isAvailableOnEntry(Number N, const Block &B) const {
  const Block *Definition = nullptr;
  switch (N->Kind) {
  case NumberNode::OfValue:
    Definition = N->V->getBlock();
    break;
  case NumberNode::OfJoin:
    Definition = N->Join->B;
    break;
  case NumberNode::InitialSlot:
  case NumberNode::Constant:
    return true;
  case NumberNode::Low:
    return false;
  }
  return Definition != &B && DT.dominates(Definition, &B);
}

// Prove at a store that two numbers hold the same by comparing what the edges
// into their joins pass. A slot can pass through a join of registers where its
// own stores do not meet: the later join is taken apart into its edges while
// the earlier number, which dominates it, stays; joins of one block advance
// together. A back edge may repeat a pair, but every path into the cycle has
// to agree as well.
bool Numbering::haveEqualReachingNumbers(Number Left, Number Right) {
  SmallVector<std::pair<Number, Number>, 8> Pending = {{Left, Right}};
  DenseSet<std::pair<Number, Number>> Seen;
  int Remaining = EqualityEdgeLimit;
  while (!Pending.empty()) {
    std::pair<Number, Number> Pair = Pending.pop_back_val();
    std::tie(Left, Right) = Pair;
    if (!Left || !Right)
      return false;
    if (Left == Right || !Seen.insert(Pair).second)
      continue;
    const Block *LeftBlock = getJoinBlock(Left);
    const Block *RightBlock = getJoinBlock(Right);
    const Block *B;
    bool SplitLeft, SplitRight;
    if (LeftBlock && LeftBlock == RightBlock) {
      B = LeftBlock;
      SplitLeft = SplitRight = true;
    } else if (LeftBlock && isAvailableOnEntry(Right, *LeftBlock)) {
      B = LeftBlock;
      SplitLeft = true;
      SplitRight = false;
    } else if (RightBlock && isAvailableOnEntry(Left, *RightBlock)) {
      B = RightBlock;
      SplitLeft = false;
      SplitRight = true;
    } else {
      return false;
    }
    unsigned NumEdges = Edges[B].size();
    Remaining -= NumEdges;
    if (Remaining < 0)
      return false;
    SmallVector<Number, 4> Lefts(NumEdges, Left), Rights(NumEdges, Right);
    if (SplitLeft)
      Lefts = getEdgeNumbers(Left, *B);
    if (SplitRight)
      Rights = getEdgeNumbers(Right, *B);
    assert(Lefts.size() == NumEdges && Rights.size() == NumEdges);
    for (unsigned I = 0; I != NumEdges; ++I)
      Pending.push_back({Lefts[I], Rights[I]});
  }
  return true;
}

// How many register units the registers of V have, 0 for none.
unsigned Numbering::getNumUnits(const Value &V) const {
  auto Count = [&](unsigned Reg) {
    unsigned N = 0;
    for (uint64_t Word : Regs.getUnits(Reg).Words)
      N += popcount(Word);
    return N;
  };
  if (V.Type.Kind == Constraint::FixedReg)
    return Count(V.Type.Reg);
  unsigned Most = 0;
  if (V.Type.Kind == Constraint::RegClass)
    for (MCPhysReg Reg : Regs.getMembers(V.Type.Class))
      Most = std::max(Most, Count(Reg));
  return Most;
}

// Collect the transfers of each block and return the slots that a store may
// be removed from: those stored to more than once, by transfers of one width,
// of values in registers of one size. A copy of a 128-bit value need not copy
// all that a store of a 256-bit one in the same slot writes.
DenseSet<StackObject *> Numbering::collectEvents() {
  MapVector<StackObject *, unsigned> Stores;
  DenseMap<StackObject *, unsigned> SlotWidths, Units;
  DenseSet<StackObject *> Mixed;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations) {
      ValueTransfer Transfer;
      if (!Target.classify(*Op, Transfer))
        continue;
      if (Transfer.Kind != ValueTransfer::Move) {
        StackObject *Slot = Transfer.Slot;
        if (!Slots.count(Slot))
          continue;
        if (Transfer.Kind != ValueTransfer::SlotLoad)
          ++Stores[Slot];
        if (SlotWidths.try_emplace(Slot, Transfer.Bits).first->second !=
            Transfer.Bits)
          Mixed.insert(Slot);
        if (Transfer.Kind != ValueTransfer::SlotConstant) {
          const Value *Moved =
              Transfer.Kind == ValueTransfer::SlotStore
                  ? Op->Operands[Transfer.Moves[0].first]->get()
                  : Op->Results[Transfer.Moves[0].second];
          unsigned Size = getNumUnits(*Moved);
          if (Units.try_emplace(Slot, Size).first->second != Size)
            Mixed.insert(Slot);
        }
      }
      Events[B].push_back({Op, std::move(Transfer)});
    }
  DenseSet<StackObject *> Candidates;
  for (auto &[Slot, Count] : Stores)
    if (Count > 1 && !Mixed.count(Slot))
      Candidates.insert(Slot);
  return Candidates;
}

DefinitionRanges
Numbering::getDefinitionRanges(const SlotAccesses &Accesses,
                               const DenseSet<Block *> &Frontier) {
  // The subtree of each definition covers one interval of the preorder. At
  // its end the nearest definition around it resumes.
  SmallVector<const DomTreeNodeBase<Block> *, 8> Defining;
  for (auto &Store : Accesses.Stores)
    Defining.push_back(DT.getNode(Store.first));
  for (Block *B : Frontier)
    if (!Accesses.Stores.count(B))
      Defining.push_back(DT.getNode(B));
  sort(Defining,
       [](const DomTreeNodeBase<Block> *A, const DomTreeNodeBase<Block> *B) {
         return A->getDFSNumIn() < B->getDFSNumIn();
       });
  DefinitionRanges Ranges;
  Ranges.Positions.push_back(-1);
  Ranges.Blocks.push_back(nullptr);
  SmallVector<const DomTreeNodeBase<Block> *, 8> Enclosing;
  auto Leave = [&] {
    Ranges.Positions.push_back(Enclosing.pop_back_val()->getDFSNumOut());
    Ranges.Blocks.push_back(Enclosing.empty() ? nullptr
                                              : Enclosing.back()->getBlock());
  };
  for (const DomTreeNodeBase<Block> *Node : Defining) {
    while (!Enclosing.empty() &&
           Enclosing.back()->getDFSNumOut() <= Node->getDFSNumIn())
      Leave();
    Ranges.Positions.push_back(Node->getDFSNumIn());
    Ranges.Blocks.push_back(Node->getBlock());
    Enclosing.push_back(Node);
  }
  while (!Enclosing.empty())
    Leave();
  return Ranges;
}

// Find for each access the store that reaches it, the join where several
// meet, or the contents of the slot on entry.
void Numbering::resolveSlots() {
  MapVector<StackObject *, SlotAccesses> Accesses;
  for (Block *B : Blocks)
    for (const Event &E : Events[B]) {
      if (E.Transfer.Kind == ValueTransfer::Move)
        continue;
      SlotAccesses &Slot = Accesses[E.Transfer.Slot];
      auto Previous = Slot.Stores.find(B);
      if (Previous == Slot.Stores.end())
        Slot.ReadsAtEntry.push_back({B, E.Op});
      else
        Reaching[E.Op].Store = Previous->second;
      if (E.Transfer.Kind != ValueTransfer::SlotLoad)
        Slot.Stores[B] = E.Op;
    }

  // The dominance frontier of each block: from each predecessor of a block
  // up the tree to its immediate dominator.
  DenseMap<const Block *, SmallPtrSet<Block *, 2>> Frontiers;
  for (Block *B : Blocks) {
    const DomTreeNodeBase<Block> *Stop = DT.getNode(B)->getIDom();
    for (BlockEdge *Edge : Edges[B])
      for (const DomTreeNodeBase<Block> *Runner = DT.getNode(Edge->Source);
           Runner && Runner != Stop; Runner = Runner->getIDom())
        Frontiers[Runner->getBlock()].insert(B);
  }

  for (auto &Entry : Accesses) {
    StackObject *Slot = Entry.first;
    SlotAccesses &SlotAccess = Entry.second;
    DenseMap<Block *, Operation *> &Stores = SlotAccess.Stores;
    DenseSet<Block *> Frontier;
    SmallVector<Block *, 8> PendingBlocks;
    for (auto &Store : Stores)
      PendingBlocks.push_back(Store.first);
    while (!PendingBlocks.empty())
      for (Block *Join : Frontiers.lookup(PendingBlocks.pop_back_val()))
        if (Frontier.insert(Join).second && !Stores.count(Join))
          PendingBlocks.push_back(Join);
    DefinitionRanges Ranges = getDefinitionRanges(SlotAccess, Frontier);

    DenseMap<Block *, SlotJoin *> SlotJoins;
    SmallVector<SlotJoin *, 8> PendingJoins;
    auto GetJoin = [&](Block *B) {
      SlotJoin *&Join = SlotJoins[B];
      if (!Join) {
        Join = &JoinStorage.emplace_back(B);
        Joins[B].push_back(Join);
        PendingJoins.push_back(Join);
      }
      return Join;
    };
    auto AtExit = [&](const DomTreeNodeBase<Block> *Node) {
      SlotDefinition D;
      Block *B = Ranges.at(Node);
      if (!B)
        D.Initial = Slot;
      else if (Operation *Store = Stores.lookup(B))
        D.Store = Store;
      else
        D.Join = GetJoin(B);
      return D;
    };
    for (auto [B, Op] : SlotAccess.ReadsAtEntry) {
      if (Frontier.count(B))
        Reaching[Op].Join = GetJoin(B);
      else
        Reaching[Op] = AtExit(DT.getNode(B)->getIDom());
    }
    // A join exists only once an access or another join reads it.
    while (!PendingJoins.empty()) {
      SlotJoin *Join = PendingJoins.pop_back_val();
      for (BlockEdge *Edge : Edges[Join->B])
        Join->Incoming.push_back(AtExit(DT.getNode(Edge->Source)));
    }
  }
}

// Number every tracked value and every slot once.
void Numbering::walk() {
  JoinNumbers.clear();
  SmallVector<Number, 4> Incoming;
  for (Block *B : Blocks) {
    ArrayRef<BlockEdge *> BlockEdges = Edges[B];
    if (auto It = Arguments.find(B); It != Arguments.end())
      for (Value *Argument : It->second) {
        Incoming.clear();
        for (BlockEdge *Edge : BlockEdges)
          Incoming.push_back(
              getNumber(*Edge->Operands[Argument->Number]->get()));
        assign(*Argument, join(*B, ofValue(*Argument), Incoming));
      }
    if (auto It = Joins.find(B); It != Joins.end())
      for (SlotJoin *Join : It->second) {
        Incoming.clear();
        for (const SlotDefinition &Source : Join->Incoming)
          Incoming.push_back(getSlotNumber(Source));
        Number N = join(*B, &Join->Own, Incoming);
        if (N != Join->Current) {
          Join->Current = N;
          Changed = true;
        }
      }
    for (const Event &E : Events[B]) {
      Operation &Op = *E.Op;
      const ValueTransfer &Transfer = E.Transfer;
      switch (Transfer.Kind) {
      case ValueTransfer::Move: {
        // Every operand is read before any result is written.
        SmallVector<Number, 2> Moved;
        for (auto [From, To] : Transfer.Moves)
          Moved.push_back(
              getLow(getNumber(*Op.Operands[From]->get()), Transfer.Bits));
        for (unsigned I = 0, Size = Moved.size(); I != Size; ++I)
          assign(*Op.Results[Transfer.Moves[I].second], Moved[I]);
        break;
      }
      case ValueTransfer::SlotLoad:
        assign(
            *Op.Results[Transfer.Moves[0].second],
            getLow(getSlotNumber(Reaching.find(&Op)->second), Transfer.Bits));
        break;
      case ValueTransfer::SlotStore:
      case ValueTransfer::SlotConstant: {
        Number Stored =
            Transfer.Kind == ValueTransfer::SlotConstant
                ? ofConstant(Transfer.Constant)
                : getNumber(*Op.Operands[Transfer.Moves[0].first]->get());
        Number N = getLow(Stored, Transfer.Bits);
        Before[&Op] = getSlotNumber(Reaching.find(&Op)->second);
        Number &Known = Written[&Op];
        if (Known != N)
          Changed = true;
        Known = N;
        break;
      }
      }
    }
  }
}

unsigned Numbering::run() {
  DenseSet<StackObject *> Candidates = collectEvents();
  if (Candidates.empty())
    return 0;
  ReversePostOrderTraversal<MIFunction *> Order(&F);
  Blocks.assign(Order.begin(), Order.end());
  DenseSet<const Block *> Reachable(Blocks.begin(), Blocks.end());
  for (Block *B : Blocks) {
    SmallVector<BlockEdge *, 2> &BlockEdges = Edges[B];
    for (BlockEdge *Edge : B->Ins)
      if (Reachable.count(Edge->Source))
        BlockEdges.push_back(Edge);
  }
  for (Block *B : Blocks) {
    std::vector<Event> &BlockEvents = Events[B];
    erase_if(BlockEvents, [&](const Event &E) {
      const ValueTransfer &Transfer = E.Transfer;
      if (Transfer.Kind == ValueTransfer::Move) {
        if (any_of(Transfer.Moves, [&](std::pair<unsigned, unsigned> Move) {
              return isArbitraryInstance(E.Op->Operands[Move.first]->get());
            }))
          return true;
        for (auto [From, To] : Transfer.Moves)
          Tracked.insert(E.Op->Results[To]);
        return false;
      }
      if (!Candidates.count(Transfer.Slot))
        return true;
      if (Transfer.Kind == ValueTransfer::SlotLoad)
        Tracked.insert(E.Op->Results[Transfer.Moves[0].second]);
      return false;
    });
  }
  for (Block *B : Blocks) {
    if (B->Ins.empty())
      continue;
    SmallVector<Value *, 4> Joined;
    for (Value *Argument : B->Arguments)
      if (Argument->Type.isRegister() && none_of(B->Ins, [&](BlockEdge *Edge) {
            return isArbitraryInstance(Edge->Operands[Argument->Number]->get());
          }))
        Joined.push_back(Argument);
    if (Joined.empty())
      continue;
    Tracked.insert(Joined.begin(), Joined.end());
    Arguments[B] = std::move(Joined);
  }
  computeDominatorTree(DT, F);
  resolveSlots();

  for (unsigned Walks = 0;; ++Walks) {
    Changed = false;
    walk();
    if (!Changed)
      break;
    // A handful of walks is the rule. Without an end to them a number goes
    // back and forth.
    assert(Walks < Blocks.size() + SpareWalks && "numbering does not settle");
  }

  unsigned Removed = 0;
  for (auto &[Op, Held] : Before) {
    Number WrittenNumber = Written.lookup(Op);
    if (!Held || (Held != WrittenNumber &&
                  !haveEqualReachingNumbers(Held, WrittenNumber)))
      continue;
    ValueTransfer Transfer;
    Target.classify(*Op, Transfer);
    if (Transfer.Kind == ValueTransfer::SlotStore &&
        isArbitraryInstance(Op->Operands[Transfer.Moves[0].first]->get()))
      continue;
    Value *State = nullptr;
    for (Operand *O : Op->Operands)
      if (O->get()->Type.isState()) {
        State = O->get();
        break;
      }
    for (Value *Result : Op->Results) {
      assert(Result->Type.isState());
      Result->replaceAllUsesWith(*State);
    }
    removeOperation(*Op);
    ++Removed;
  }
  return Removed;
}

unsigned lindwurm::removeFilledStores(MIFunction &F,
                                      const DenseSet<StackObject *> &Slots,
                                      RegAllocTarget &Target) {
  return Numbering(F, Slots, Target).run();
}
