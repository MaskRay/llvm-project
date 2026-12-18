//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Critical edge splitting gives an edge from a conditional branch a block of
// its own, and register allocation puts the moves of the edge there, so the
// block has to jump to the join. Moved in front of the branch, they leave the
// block empty for block layout to forward; the other successor then executes
// them too, so only blocks that run often enough qualify, and only where
// LLVM's passes behind would leave the jump: they duplicate small joins into
// the block and merge blocks with the same moves. Nor may the moves widen what
// shrink-wrapping saves.
//
// Liveness is of register units, with a cached transfer per block; a hoist
// refreshes the transfers of the blocks it changed and solves again the units
// that can depend on them.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/Passes.h"
#include <cmath>
#include <deque>
#include <queue>

using namespace llvm;
using namespace llvm::lindwurm;

// An edge block has to run at least this share of what the other successor
// of its predecessor runs: the moves cost that path less than the jump costs
// the edge.
constexpr double MinShare = 1.0 / 3;
// The weight of a block in a cycle without a way out, and the largest weight.
constexpr double MaxWeight = 1000000.0;

static bool emitsInstruction(const Operation &Op) {
  return !Op.hasTrait(Trait::NoCode | Trait::Unscheduled);
}

// The block that B is entered from only, where that ends in a conditional
// branch.
static Block *getConditionalSource(const Block &B) {
  if (B.Ins.size() != 1)
    return nullptr;
  Block *P = B.Ins[0]->Source;
  Operation *Branch = P->getTerminator();
  return Branch && Branch->Name->Shape == ControlFlow::Conditional ? P
                                                                   : nullptr;
}

// Whether everything in B but its jump reads and writes registers only.
static bool isMovable(const Block &B) {
  if (B.Operations.size() < 2 || B.Props.NoEdgeHoist ||
      B.getTerminator()->Name->Shape != ControlFlow::Jump)
    return false;
  for (Operation *Op : ArrayRef<Operation *>(B.Operations).drop_back()) {
    if (Op->hasTrait(Trait::Unscheduled | Trait::Clobbers))
      return false;
    if (any_of(Op->Operands,
               [](const Operand *O) { return O->get()->Type.isState(); }))
      return false;
    // An uncommitted arbitrary value has no register; it goes with its reader.
    for (Value *R : Op->Results)
      if (R->Type.isState() || (!R->Type.assignedReg() && !isArbitrary(R)))
        return false;
  }
  return true;
}

// An uncommitted arbitrary value that the edge out of its block reads, which
// stays in that block.
static bool isReadByEdge(const Operation &Op) {
  return Op.Results.size() == 1 && isArbitrary(Op.Results[0]) &&
         any_of(Op.Results[0]->uses(),
                [](const Operand &O) { return !O.getOperation(); });
}

static unsigned countInstructions(const Block &B) {
  return count_if(B.Operations,
                  [](const Operation *Op) { return emitsInstruction(*Op); });
}

// Whether another block of one predecessor jumps to the join of B with the
// same instructions: branch folding merges the two, so the jump is shared.
static bool hasTwin(const Block &B) {
  CSEKey Key, OtherKey;
  auto IsSame = [&](const Operation *Op, const Operation *Other) {
    auto SameRegs = [](ArrayRef<Value *> A, ArrayRef<Value *> B) {
      return equal(A, B, [](const Value *X, const Value *Y) {
        return X->Type.assignedReg() == Y->Type.assignedReg();
      });
    };
    SmallVector<Value *, 4> Reads, OtherReads;
    for (const Operand *O : Op->Operands)
      Reads.push_back(O->get());
    for (const Operand *O : Other->Operands)
      OtherReads.push_back(O->get());
    Key.clear();
    OtherKey.clear();
    Key.addOpcodeAndProperties(*Op);
    OtherKey.addOpcodeAndProperties(*Other);
    return Key.str() == OtherKey.str() && SameRegs(Reads, OtherReads) &&
           SameRegs(Op->Results, Other->Results);
  };
  for (const BlockEdge *In : B.Outs[0]->Dest->Ins) {
    const Block &Other = *In->Source;
    if (&Other != &B && Other.Ins.size() == 1 &&
        Other.getTerminator()->Name->Shape == ControlFlow::Jump &&
        equal(B.Operations, Other.Operations, IsSame))
      return true;
  }
  return false;
}

namespace {
class EdgeMoveHoisting {
  // A block's backward transfer: Generated | (LiveOut & Preserved).
  struct Transfer {
    RegUnits Generated, Preserved;
  };

  MIFunction &F;
  const RegisterTable &Regs;
  ShouldScheduleAdjacent Policy;
  RegUnits CalleeSaved;
  LoopTree Loops;
  BlockFrequencies Frequencies;
  DomTree DT;
  double Largest = 0;
  // By block number: whether the block uses the frame or a callee-saved
  // register, which shrink-wrapping saves around.
  std::vector<bool> UsesFrame;
  // Whether any block does, and where shrink-wrapping saves: null for the
  // entry, or where it cannot.
  bool HasFrame = false;
  Block *Save = nullptr;
  // By block number.
  std::vector<Transfer> Transfers;
  std::vector<RegUnits> LiveIn;

  // The blocks that may be hoisted, by index, and for each block the
  // candidates it judges: a candidate that failed can only succeed once its
  // block, its predecessor or a successor of that changed. The first that
  // succeeds in function order goes first.
  std::vector<Block *> Candidates;
  DenseMap<const Block *, SmallVector<unsigned, 4>> Dependents;
  std::priority_queue<unsigned, std::vector<unsigned>, std::greater<unsigned>>
      Queue;
  std::vector<bool> Queued;

  RegUnits units(const Value *V) const {
    unsigned Reg = V ? V->Type.assignedReg() : 0;
    return Reg ? Regs.getUnits(Reg) : RegUnits();
  }
  double getWeight(const Block &B) const;
  bool usesFrame(const Block &B) const;
  void updateSave();
  bool isTailDuplicated(const Block &J) const;
  void stepBackward(const Operation &Op, RegUnits &Live) const;
  Transfer getTransfer(const Block &B) const;
  void solve(std::deque<Block *> Pending);
  void refresh(ArrayRef<Block *> Changed, SmallVectorImpl<Block *> &Dirty);
  void touch(const Block &B);
  Operation &getInsertionPoint(Block &P, Operation &Branch,
                               ArrayRef<Value *> Reads,
                               const RegUnits &Written) const;
  bool endsFusedPair(const Block &P, const Operation &Branch) const;
  void mergeDuplicates(ArrayRef<Operation *> Moves, const Block &P,
                       ArrayRef<BlockEdge *> Others,
                       SmallVectorImpl<Block *> &Changed);
  bool hoist(Block &B, SmallVectorImpl<Block *> &Changed);

public:
  EdgeMoveHoisting(MIFunction &F, ShouldScheduleAdjacent Policy,
                   const RegUnits &CalleeSaved)
      : F(F), Regs(F.Module->Tgt.getRegisters()), Policy(Policy),
        CalleeSaved(CalleeSaved), Loops(F),
        Frequencies(Loops, BranchProbabilities(Loops)) {}
  void run();
};
} // namespace

// The frequency, scaled down with all others where the largest is above
// MaxWeight, so that a profiled hot loop keeps its ratios.
double EdgeMoveHoisting::getWeight(const Block &B) const {
  double Frequency = Frequencies.get(B);
  if (!std::isfinite(Frequency))
    return MaxWeight;
  if (Largest > MaxWeight)
    return Frequency * (MaxWeight / Largest);
  return Frequency;
}

bool EdgeMoveHoisting::usesFrame(const Block &B) const {
  for (const Operation *Op : B.Operations) {
    for (const Operand *O : Op->Operands)
      if (isFrameReady(O->get()) || units(O->get()).intersects(CalleeSaved))
        return true;
    for (const Value *R : Op->Results)
      if (units(R).intersects(CalleeSaved))
        return true;
  }
  return false;
}

// Shrink-wrapping saves in the nearest common dominator of the blocks that use
// the frame, where control leaves what that dominates through one block, which
// restores.
void EdgeMoveHoisting::updateSave() {
  Save = nullptr;
  for (Block *B : F.Blocks)
    if (UsesFrame[B->Number] && DT.getNode(B))
      Save = Save ? DT.findNearestCommonDominator(Save, B) : B;
  HasFrame = Save;
  if (Save == &F.getEntry()) {
    Save = nullptr;
    return;
  }
  Block *Restore = nullptr;
  for (Block *B : F.Blocks)
    if (Save && DT.getNode(B) && DT.dominates(Save, B) &&
        any_of(B->successors(),
               [&](Block *S) { return !DT.dominates(Save, S); })) {
      if (Restore)
        Save = nullptr;
      Restore = B;
    }
}

// Whether tail duplication copies J into the blocks that jump to it: LLVM's
// pass after allocation one of at most two instructions that jumps or returns,
// block placement one that branches, but neither a loop of one block. A jump
// to the next block is deleted, and a block that falls through is not copied.
// A return has the epilogue in front unless shrink-wrapping leaves J out.
bool EdgeMoveHoisting::isTailDuplicated(const Block &J) const {
  if (countInstructions(J) > 2 || any_of(J.successors(), [&](const Block *S) {
        return S == &J || (S->Operations.size() == 1 && S->Outs.size() == 1 &&
                           S->Outs[0]->Dest == &J);
      }))
    return false;
  switch (J.getTerminator()->Name->Shape) {
  case ControlFlow::Jump: {
    auto Next = std::next(find(F.Blocks, &J));
    return Next == F.Blocks.end() || *Next != J.Outs[0]->Dest;
  }
  case ControlFlow::Conditional:
    return true;
  case ControlFlow::Exit:
    return !HasFrame || (Save && !DT.dominates(Save, &J));
  default:
    return false;
  }
}

// Writes kill, clobbers too, before reads add: tied sources and call
// arguments stay live in front of Op. Whole assigned registers count.
void EdgeMoveHoisting::stepBackward(const Operation &Op, RegUnits &Live) const {
  for (const Value *R : Op.Results)
    Live &= ~units(R);
  if (Op.hasTrait(Trait::Clobbers))
    Live &= ~getClobberMask(Op);
  for (const Operand *O : Op.Operands)
    Live |= units(O->get());
}

// The transfer distributes over union, so it is that of the empty and of the
// full set. Edge operands are read behind the terminator; block arguments are
// written at the top.
EdgeMoveHoisting::Transfer EdgeMoveHoisting::getTransfer(const Block &B) const {
  Transfer T;
  for (const BlockEdge *Edge : B.Outs)
    for (const Operand *O : Edge->Operands)
      if (!isArbitrary(O->get()))
        T.Generated |= units(O->get());
  T.Preserved = ~RegUnits();
  for (const Operation *Op : reverse(B.Operations)) {
    stepBackward(*Op, T.Generated);
    stepBackward(*Op, T.Preserved);
  }
  for (const Value *Arg : B.Arguments) {
    RegUnits Kept = ~units(Arg);
    T.Generated &= Kept;
    T.Preserved &= Kept;
  }
  return T;
}

void EdgeMoveHoisting::solve(std::deque<Block *> Pending) {
  std::vector<bool> InQueue(F.getNumBlockNumbers());
  for (Block *B : Pending)
    InQueue[B->Number] = true;
  while (!Pending.empty()) {
    Block *B = Pending.front();
    Pending.pop_front();
    InQueue[B->Number] = false;
    RegUnits Live;
    for (Block *S : B->successors())
      Live |= LiveIn[S->Number];
    const Transfer &T = Transfers[B->Number];
    Live = T.Generated | (Live & T.Preserved);
    if (Live == LiveIn[B->Number])
      continue;
    LiveIn[B->Number] = Live;
    for (Block *P : B->predecessors())
      if (!InQueue[P->Number]) {
        InQueue[P->Number] = true;
        Pending.push_back(P);
      }
  }
}

// Clear the units of the live-in sets that can depend on a changed transfer
// and solve them again; a cycle would otherwise keep a unit live after its
// last read went. Dirty gets the blocks whose live-in units may have changed.
void EdgeMoveHoisting::refresh(ArrayRef<Block *> Changed,
                               SmallVectorImpl<Block *> &Dirty) {
  std::deque<std::pair<Block *, RegUnits>> Pending;
  for (Block *B : Changed) {
    Transfer New = getTransfer(*B);
    Transfer &Old = Transfers[B->Number];
    RegUnits Units =
        (Old.Generated & ~New.Generated) | (New.Generated & ~Old.Generated) |
        (Old.Preserved & ~New.Preserved) | (New.Preserved & ~Old.Preserved);
    Old = New;
    if (Units.any())
      Pending.push_back({B, Units});
  }
  DenseMap<const Block *, RegUnits> Cleared;
  while (!Pending.empty()) {
    auto [B, Units] = Pending.front();
    Pending.pop_front();
    RegUnits &Previous = Cleared[B];
    Units &= ~Previous;
    if (!Units.any())
      continue;
    if (!Previous.any())
      Dirty.push_back(B);
    Previous |= Units;
    LiveIn[B->Number] &= ~Units;
    for (Block *P : B->predecessors()) {
      const Transfer &T = Transfers[P->Number];
      RegUnits Affected = Units & T.Preserved & ~T.Generated;
      if (Affected.any())
        Pending.push_back({P, Affected});
    }
  }
  solve(std::deque<Block *>(Dirty.begin(), Dirty.end()));
}

void EdgeMoveHoisting::touch(const Block &B) {
  auto It = Dependents.find(&B);
  if (It == Dependents.end())
    return;
  for (unsigned Index : It->second)
    if (!Queued[Index]) {
      Queued[Index] = true;
      Queue.push(Index);
    }
}

// In front of what sets the flags of the branch, so that the two stay
// adjacent for macro-fusion, where the moves neither read its other results
// nor write what it reads or writes; in front of the branch otherwise. A
// result nothing reads counts: a move in front would be overwritten.
Operation &EdgeMoveHoisting::getInsertionPoint(Block &P, Operation &Branch,
                                               ArrayRef<Value *> Reads,
                                               const RegUnits &Written) const {
  Value *Flags = Branch.Operands.empty() ? nullptr : Branch.Operands[0]->get();
  Operation *Producer = Flags ? Flags->getDefiningOperation() : nullptr;
  if (!Producer || Producer->Parent != &P)
    return Branch;
  ArrayRef<Operation *> Ops = P.Operations;
  auto Start = find(Ops, Producer), End = find(Ops, &Branch);
  for (Operation *Op : make_range(std::next(Start), End))
    if (!Op->hasTrait(Trait::NoCode))
      return Branch;
  for (Value *V : Reads)
    if (std::find(Start, End, V->getDefiningOperation()) != End)
      return Branch;
  for (const Operand *O : Producer->Operands)
    if (units(O->get()).intersects(Written))
      return Branch;
  for (const Value *R : Producer->Results)
    if (units(R).intersects(Written))
      return Branch;
  return *Producer;
}

// Whether Policy wants the branch fused with the instruction right in front of
// it that computes its flags.
bool EdgeMoveHoisting::endsFusedPair(const Block &P,
                                     const Operation &Branch) const {
  if (!emitsInstruction(Branch))
    return false;
  for (const Operand *O : Branch.Operands) {
    Operation *First = O->get()->getDefiningOperation();
    if (!First || First->Parent != &P || !emitsInstruction(*First) ||
        !Policy(*First, Branch))
      continue;
    ArrayRef<Operation *> Ops = P.Operations;
    auto Start = find(Ops, First), End = find(Ops, &Branch);
    return Start < End &&
           none_of(
               make_range(std::next(Start), End),
               [](const Operation *Op) { return emitsInstruction(*Op); });
  }
  return false;
}

// Drop what repeats a hoisted move at the top of another successor that has
// no other predecessor: its register was not live into that successor, or the
// hoist would not have happened, and its operands are the same values. A
// hoisted move that a later one overwrites no longer holds its value at the
// branch.
void EdgeMoveHoisting::mergeDuplicates(ArrayRef<Operation *> Moves,
                                       const Block &P,
                                       ArrayRef<BlockEdge *> Others,
                                       SmallVectorImpl<Block *> &Changed) {
  SmallVector<Operation *, 8> Kept;
  RegUnits Later;
  for (Operation *Move : reverse(Moves)) {
    RegUnits Units;
    for (const Value *R : Move->Results)
      Units |= units(R);
    if (!Units.intersects(Later))
      Kept.push_back(Move);
    Later |= Units | getClobberedUnits(*Move, Regs);
  }
  CSEKey MoveKey, OpKey;
  auto IsTwin = [&](const Operation &Move, const Operation &Op) {
    if (Move.Name != Op.Name || Move.hasTrait(Trait::Distinct) ||
        Move.Results.size() != 1 || !Move.Results[0]->Type.assignedReg() ||
        Move.Results[0]->Type.assignedReg() !=
            Op.Results[0]->Type.assignedReg())
      return false;
    MoveKey.clear();
    OpKey.clear();
    MoveKey.addOpcodeAndProperties(Move);
    OpKey.addOpcodeAndProperties(Op);
    return MoveKey.str() == OpKey.str() &&
           equal(Move.Operands, Op.Operands,
                 [](const Operand *A, const Operand *B) {
                   return A->get() == B->get();
                 });
  };
  for (BlockEdge *Edge : Others) {
    Block &S = *Edge->Dest;
    if (S.Ins.size() != 1 || &S == &P)
      continue;
    RegUnits Written;
    SmallVector<Operation *, 8> Ops(S.Operations.begin(), S.Operations.end());
    Ops.pop_back();
    for (Operation *Op : Ops) {
      Operation *Twin = nullptr;
      if (Op->Results.size() == 1)
        for (Operation *Move : Kept)
          if (IsTwin(*Move, *Op)) {
            Twin = Move;
            break;
          }
      if (Twin && !Written.intersects(units(Op->Results[0]))) {
        replaceOperation(*Op, *Twin);
        if (!is_contained(Changed, &S))
          Changed.push_back(&S);
        continue;
      }
      for (const Value *R : Op->Results)
        Written |= units(R);
      Written |= getClobberedUnits(*Op, Regs);
    }
  }
}

// Hoist the moves of B if it qualifies; Changed gets the blocks this changed.
bool EdgeMoveHoisting::hoist(Block &B, SmallVectorImpl<Block *> &Changed) {
  Block *P = getConditionalSource(B);
  if (!P || !isMovable(B))
    return false;
  BlockEdge &Edge = *B.Ins[0];
  Operation &Branch = *P->getTerminator();
  SmallVector<BlockEdge *, 2> Others;
  double OtherWeight = 0;
  for (BlockEdge *Other : P->Outs) {
    if (Other == &Edge)
      continue;
    if (Other->Dest == &B)
      return false;
    Others.push_back(Other);
    OtherWeight += getWeight(*Other->Dest);
  }
  if (Others.empty() || getWeight(B) < MinShare * OtherWeight)
    return false;

  // What the other paths still need at the end of P.
  RegUnits Blocked;
  for (const Operand *O : Branch.Operands)
    Blocked |= units(O->get());
  for (BlockEdge *Other : Others) {
    Blocked |= LiveIn[Other->Dest->Number];
    for (const Operand *O : Other->Operands)
      if (!isArbitrary(O->get()))
        Blocked |= units(O->get());
  }
  SmallVector<Operation *, 8> Moves;
  for (Operation *Op : ArrayRef<Operation *>(B.Operations).drop_back())
    if (!isReadByEdge(*Op))
      Moves.push_back(Op);
  if (Moves.empty())
    return false;
  RegUnits Written;
  for (Operation *Op : Moves)
    for (const Value *R : Op->Results)
      Written |= units(R);
  if (Written.intersects(Blocked))
    return false;

  // Operands naming the arguments of B take what the edge passes.
  auto Passed = [&](Value *V) {
    return V->Owner == &B ? Edge.Operands[V->Number]->get() : V;
  };
  SmallVector<Value *, 8> Reads;
  for (Operation *Op : Moves)
    for (Operand *O : Op->Operands)
      Reads.push_back(Passed(O->get()));
  Operation &Before = getInsertionPoint(*P, Branch, Reads, Written);
  // Moves that cannot go in front of the flags producer stay out of its pair
  // with the branch.
  if (&Before == &Branch && Policy && endsFusedPair(*P, Branch))
    return false;
  // Keep B where LLVM's passes remove its jump anyway, or where the moves would
  // widen the saves of shrink-wrapping.
  if (isTailDuplicated(*B.Outs[0]->Dest) || hasTwin(B) ||
      (Written.intersects(CalleeSaved) && Save && !DT.dominates(Save, P)))
    return false;

  for (Operation *Op : Moves) {
    for (Operand *O : Op->Operands)
      if (O->get()->Owner == &B)
        O->set(Passed(O->get()));
    B.Operations.erase(find(B.Operations, Op) - B.Operations.begin());
    Op->Parent = nullptr;
    insertBefore(Before, *Op);
  }
  // Arguments only the moves read are dead now, and so is what the edge
  // passes them, which would otherwise stay live across the moves.
  for (unsigned I = B.Arguments.size(); I-- != 0;)
    if (!B.Arguments[I]->hasUses())
      removeBlockArgument(*B.Arguments[I]);
  Changed.push_back(P);
  Changed.push_back(&B);
  mergeDuplicates(Moves, *P, Others, Changed);
  return true;
}

void EdgeMoveHoisting::run() {
  for (Block *B : F.Blocks) {
    double Frequency = Frequencies.get(*B);
    if (std::isfinite(Frequency))
      Largest = std::max(Largest, Frequency);
  }
  computeDominatorTree(DT, F);
  Transfers.resize(F.getNumBlockNumbers());
  LiveIn.resize(F.getNumBlockNumbers());
  UsesFrame.resize(F.getNumBlockNumbers());
  for (Block *B : F.Blocks) {
    Transfers[B->Number] = getTransfer(*B);
    UsesFrame[B->Number] = usesFrame(*B);
  }
  updateSave();
  solve(std::deque<Block *>(F.Blocks.rbegin(), F.Blocks.rend()));

  for (Block *B : F.Blocks) {
    Block *P = getConditionalSource(*B);
    if (!P || !isMovable(*B))
      continue;
    unsigned Index = Candidates.size();
    Candidates.push_back(B);
    SmallVector<const Block *, 4> JudgedBy = {B, P};
    for (Block *S : P->successors())
      JudgedBy.push_back(S);
    for (unsigned I = 0, E = JudgedBy.size(); I != E; ++I)
      if (!is_contained(ArrayRef(JudgedBy).take_front(I), JudgedBy[I]))
        Dependents[JudgedBy[I]].push_back(Index);
  }
  Queued.assign(Candidates.size(), true);
  for (unsigned I = 0, E = Candidates.size(); I != E; ++I)
    Queue.push(I);

  SmallVector<Block *, 8> Changed, Dirty;
  while (!Queue.empty()) {
    unsigned Index = Queue.top();
    Queue.pop();
    Queued[Index] = false;
    Changed.clear();
    if (!hoist(*Candidates[Index], Changed))
      continue;
    bool FrameMoved = false;
    for (Block *B : Changed) {
      bool Uses = usesFrame(*B);
      FrameMoved |= Uses != UsesFrame[B->Number];
      UsesFrame[B->Number] = Uses;
      touch(*B);
    }
    if (FrameMoved)
      updateSave();
    Dirty.clear();
    refresh(Changed, Dirty);
    for (Block *B : Dirty)
      touch(*B);
  }
}

void lindwurm::hoistEdgeMoves(MIFunction &F, ShouldScheduleAdjacent Policy,
                              const RegUnits &CalleeSaved) {
  EdgeMoveHoisting(F, Policy, CalleeSaved).run();
}
