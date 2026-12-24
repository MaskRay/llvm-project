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
// shrink-wrapping saves. A reload from a spill slot goes along where it is the
// only one on the back edge of a loop.
//
// First, a copy on an edge of a value that nothing else reads takes the
// operation that computes the value in its place, where that runs no more often
// there and finds what it reads.
//
// The copies on a back edge that stay go to the top of the loop where that is
// cheaper: the loop takes each value in the register that the back edge has it
// in and copies it itself. The edges into the loop, which run less often, then
// provide the values in those registers.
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

// Whether everything in B but its jump reads registers or, as IsReload says, a
// spill slot, and writes registers only.
static bool isMovable(const Block &B,
                      function_ref<bool(const Operation &)> IsReload) {
  if (B.Operations.size() < 2 ||
      B.getTerminator()->Name->Shape != ControlFlow::Jump)
    return false;
  for (Operation *Op : ArrayRef<Operation *>(B.Operations).drop_back()) {
    if (Op->hasTrait(Trait::Unscheduled | Trait::Clobbers))
      return false;
    if (IsReload && IsReload(*Op))
      continue;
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
class EdgeMoveMotion {
  // A block's backward transfer: Generated | (LiveOut & Preserved).
  struct Transfer {
    RegUnits Generated, Preserved;
  };

  MIFunction &F;
  const RegisterTable &Regs;
  ShouldScheduleAdjacent Policy;
  RegUnits CalleeSaved;
  const RegisterCopies &Copying;
  const LoopTree &Loops;
  const BlockFrequencies &Frequencies;
  const DomTree &DT;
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
  void update(ArrayRef<Block *> Changed);

  // A copy that a back edge makes: argument Index of the loop takes the value
  // of register From in register To.
  struct CarriedCopy {
    unsigned Index;
    unsigned From, To;
    Constraint Type;
  };
  // What an edge into the loop does for a copy instead of passing its value in
  // To: pass what its own copy reads, have the value defined in From, or copy
  // it there.
  enum class Provision { Source, Retarget, Copy };
  bool getCarriedCopies(const Block &B, const Block &Header,
                        SmallVectorImpl<CarriedCopy> &Copies) const;
  bool isWrittenBehind(const Operation &Op, const RegUnits &Units,
                       bool OrRead) const;
  Provision getProvision(const BlockEdge &In, const CarriedCopy &Copy,
                         const RegUnits &Targets) const;
  bool keepsUnits(const Operation &Def, const Operation &At,
                  const RegUnits &Units) const;
  bool sinkIntoCopy(Operation &Copy, SmallVectorImpl<Block *> &Changed);
  bool fallsIntoLoop(const Block &B, const Block &Header) const;
  bool sink(Block &Header, const Block &Latch,
            SmallVectorImpl<Block *> &Changed);

public:
  EdgeMoveMotion(MIFunction &F, const CFGInfo &CFG,
                 ShouldScheduleAdjacent Policy, const RegUnits &CalleeSaved,
                 const RegisterCopies &Copying)
      : F(F), Regs(F.Tgt.getRegisters()), Policy(Policy),
        CalleeSaved(CalleeSaved), Copying(Copying), Loops(CFG.Loops),
        Frequencies(CFG.Frequencies), DT(CFG.Dominators) {}
  void run();
};
} // namespace

// The frequency, scaled down with all others where the largest is above
// MaxWeight, so that a profiled hot loop keeps its ratios.
double EdgeMoveMotion::getWeight(const Block &B) const {
  double Frequency = Frequencies.get(B);
  if (Largest > MaxWeight)
    return Frequency * (MaxWeight / Largest);
  return Frequency;
}

bool EdgeMoveMotion::usesFrame(const Block &B) const {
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
void EdgeMoveMotion::updateSave() {
  Save = nullptr;
  for (Block *B : F.Blocks)
    if (UsesFrame[B->Number])
      Save = Save ? DT.findNearestCommonDominator(Save, B) : B;
  HasFrame = Save;
  if (Save == &F.getEntry()) {
    Save = nullptr;
    return;
  }
  Block *Restore = nullptr;
  for (Block *B : F.Blocks)
    if (Save && DT.dominates(Save, B) &&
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
bool EdgeMoveMotion::isTailDuplicated(const Block &J) const {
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
void EdgeMoveMotion::stepBackward(const Operation &Op, RegUnits &Live) const {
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
EdgeMoveMotion::Transfer EdgeMoveMotion::getTransfer(const Block &B) const {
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

void EdgeMoveMotion::solve(std::deque<Block *> Pending) {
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
void EdgeMoveMotion::refresh(ArrayRef<Block *> Changed,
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

void EdgeMoveMotion::touch(const Block &B) {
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
Operation &EdgeMoveMotion::getInsertionPoint(Block &P, Operation &Branch,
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
  // The result of a call may be what the branch tests.
  if (getClobberMask(*Producer).intersects(Written))
    return Branch;
  // It could store what a move loads.
  if (Producer->hasTrait(Trait::MayStore) &&
      any_of(Reads, [](const Value *V) { return V->Type.isState(); }))
    return Branch;
  return *Producer;
}

// Whether Policy wants the branch fused with the instruction right in front of
// it that computes its flags.
bool EdgeMoveMotion::endsFusedPair(const Block &P,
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
void EdgeMoveMotion::mergeDuplicates(ArrayRef<Operation *> Moves,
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
bool EdgeMoveMotion::hoist(Block &B, SmallVectorImpl<Block *> &Changed) {
  Block *P = getConditionalSource(B);
  if (!P || !isMovable(B, Copying.IsReload))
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
  if (unsigned Reloads = count_if(B.Operations, [&](const Operation *Op) {
        return Copying.IsReload(*Op);
      })) {
    // A reload costs the other path as much as the jump costs this one. One on
    // the back edge of a loop pays from the second iteration on, and the
    // estimated frequency does not tell how many there are. Another block may
    // fall through into the join.
    const Block &Join = *B.Outs[0]->Dest;
    const Loop *L = Loops.getLoopFor(Join);
    if (Reloads > 1 || L->getHeader() != &Join ||
        !Loops.contains(*L, B) || getWeight(B) < OtherWeight ||
        fallsIntoLoop(B, Join))
      return false;
  }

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

// Whether nothing on the way from Def to At, which it dominates, writes Units.
bool EdgeMoveMotion::keepsUnits(const Operation &Def, const Operation &At,
                                const RegUnits &Units) const {
  constexpr unsigned MaxBlocks = 16;
  SmallVector<const Block *, 8> Pending;
  SmallPtrSet<const Block *, 16> Seen;
  // Scan the operations from the last of Ops up to Def or the block's top.
  auto Scan = [&](const Block &B, ArrayRef<Operation *> Ops) {
    for (const Operation *Op : reverse(Ops)) {
      if (Op == &Def)
        return true;
      if (getClobberedUnits(*Op, Regs).intersects(Units) ||
          any_of(Op->Results,
                 [&](const Value *R) { return units(R).intersects(Units); }))
        return false;
    }
    if (any_of(B.Arguments,
               [&](const Value *A) { return units(A).intersects(Units); }))
      return false;
    for (const Block *P : B.predecessors())
      if (Seen.insert(P).second)
        Pending.push_back(P);
    return true;
  };
  ArrayRef<Operation *> Ops = At.Parent->Operations;
  if (!Scan(*At.Parent, Ops.take_front(find(Ops, &At) - Ops.begin())))
    return false;
  while (!Pending.empty()) {
    if (Seen.size() > MaxBlocks)
      return false;
    const Block &B = *Pending.pop_back_val();
    if (!Scan(B, B.Operations))
      return false;
  }
  return true;
}

// Compute the value that only Copy reads in the place of Copy, which an edge
// passes on. An operation that overwrites a copy of what it reads takes that
// copy along, or does without it where the register is the same. Changed gets
// the blocks this changed.
bool EdgeMoveMotion::sinkIntoCopy(Operation &Copy,
                                  SmallVectorImpl<Block *> &Changed) {
  constexpr unsigned Immovable =
      Trait::Keep | Trait::Clobbers | Trait::Unscheduled | Trait::Distinct |
      Trait::SideEffects | Trait::MayLoad | Trait::MayStore;
  Value &V = *Copy.Operands[0]->get(), &Result = *Copy.Results[0];
  Operation *Def = V.getDefiningOperation();
  const Operand *Use = Result.getSingleUse();
  if (!Def || !V.getSingleUse() || !Use || !Use->getEdge() ||
      Copying.Is(*Def) || !emitsInstruction(*Def) || isArbitrary(&V) ||
      Def->hasTrait(Immovable))
    return false;
  // Equal frequencies differ by rounding.
  Block &From = *Def->Parent, &To = *Copy.Parent;
  if (getWeight(To) > 1.0001 * getWeight(From))
    return false;
  unsigned Reg = Result.Type.assignedReg();
  if (V.Type.Kind != Constraint::RegClass || V.Type.EarlyClobber || !Reg ||
      V.Type.SubReg != Result.Type.SubReg || !Regs.contains(V.Type.Class, Reg))
    return false;

  Operation *Input = nullptr;
  RegUnits Read;
  for (const Operand *O : Def->Operands) {
    const Value *Source = O->get();
    if (O->C.Kind != Constraint::RegClass || !Source->Type.assignedReg())
      return false;
    if (V.Type.TiedTo == int(O->Number)) {
      Input = Source->getDefiningOperation();
      if (!Input || Input->Parent != &From || !Copying.Is(*Input) ||
          !Source->getSingleUse() || !Regs.contains(O->C.Class, Reg) ||
          Source->Type.Kind != Constraint::RegClass ||
          !Regs.contains(Source->Type.Class, Reg))
        return false;
      Source = Input->Operands[0]->get();
      if (!Source->Type.assignedReg())
        return false;
    } else if (V.Type.TiedTo >= 0 &&
               units(Source).intersects(Regs.getUnits(Reg))) {
      return false;
    }
    Read |= units(Source);
  }
  // What it writes besides, the flags, must be free there.
  RegUnits Written;
  for (const Value *R : Def->Results) {
    if (R == &V)
      continue;
    if (R->hasUses())
      return false;
    Written |= units(R);
  }
  if (Written.any()) {
    const BlockEdge &Out = *To.Outs[0];
    RegUnits Live = LiveIn[Out.Dest->Number];
    for (const Operand *O : Out.Operands)
      Live |= units(O->get());
    for (const Operation *Op : reverse(To.Operations)) {
      if (Op == &Copy)
        break;
      stepBackward(*Op, Live);
    }
    if (Live.intersects(Written))
      return false;
  }
  if (!keepsUnits(Input ? *Input : *Def, Copy, Read))
    return false;

  auto MoveHere = [&](Operation &Op) {
    From.Operations.erase(find(From.Operations, &Op) - From.Operations.begin());
    Op.Parent = nullptr;
    insertBefore(Copy, Op);
  };
  if (Input) {
    Value &Source = *Input->Operands[0]->get();
    if (Source.Type.assignedReg() == Reg) {
      Def->Operands[V.Type.TiedTo]->set(&Source);
      removeOperation(*Input);
    } else {
      Input->Results[0]->Type.Reg = Reg;
      MoveHere(*Input);
    }
  }
  MoveHere(*Def);
  V.Type.Reg = Reg;
  Result.replaceAllUsesWith(V);
  removeOperation(Copy);
  Changed.push_back(&From);
  if (&From != &To)
    Changed.push_back(&To);
  return true;
}

// Bring the liveness, the use of the frame and the queue up to date.
void EdgeMoveMotion::update(ArrayRef<Block *> Changed) {
  bool FrameMoved = false;
  for (Block *B : Changed) {
    bool Uses = usesFrame(*B);
    FrameMoved |= Uses != UsesFrame[B->Number];
    UsesFrame[B->Number] = Uses;
    touch(*B);
  }
  if (FrameMoved)
    updateSave();
  SmallVector<Block *, 8> Dirty;
  refresh(Changed, Dirty);
  for (Block *B : Dirty)
    touch(*B);
}

// Whether B consists of plain copies into arguments of Header, and which.
bool EdgeMoveMotion::getCarriedCopies(
    const Block &B, const Block &Header,
    SmallVectorImpl<CarriedCopy> &Copies) const {
  for (Operation *Op : ArrayRef<Operation *>(B.Operations).drop_back()) {
    if (Op->hasTrait(Trait::NoCode))
      continue;
    if (!Copying.Is(*Op))
      return false;
    const Operand *Use = Op->Results[0]->getSingleUse();
    const Value &Source = *Op->Operands[0]->get();
    if (!Use || Use->getEdge() != B.Outs[0] || !Source.Type.assignedReg())
      return false;
    const Constraint &Type = Header.Arguments[Use->Number]->Type;
    if (Type.Kind != Constraint::RegClass ||
        Type.Reg != Op->Results[0]->Type.assignedReg())
      return false;
    Constraint New = Type;
    New.Reg = Source.Type.assignedReg();
    if (!Regs.contains(New.Class, New.Reg))
      return false;
    Copies.push_back({Use->Number, New.Reg, Type.Reg, New});
  }
  return !Copies.empty();
}

// Whether an operation behind Op in its block writes any of Units, or with
// OrRead also reads one.
bool EdgeMoveMotion::isWrittenBehind(const Operation &Op, const RegUnits &Units,
                                     bool OrRead) const {
  for (const Operation *Later : reverse(Op.Parent->Operations)) {
    if (Later == &Op)
      return false;
    if (getClobberedUnits(*Later, Regs).intersects(Units))
      return true;
    for (const Value *R : Later->Results)
      if (units(R).intersects(Units))
        return true;
    if (OrRead)
      for (const Operand *O : Later->Operands)
        if (units(O->get()).intersects(Units))
          return true;
  }
  llvm_unreachable("the operation is not in its block");
}

// Targets has the registers of all copies that the loop will write.
EdgeMoveMotion::Provision
EdgeMoveMotion::getProvision(const BlockEdge &In, const CarriedCopy &Copy,
                             const RegUnits &Targets) const {
  const Value &V = *In.Operands[Copy.Index]->get();
  const Operation *Def = V.getDefiningOperation();
  if (!Def || Def->Parent != In.Source || !V.getSingleUse())
    return Provision::Copy;
  const RegUnits &From = Regs.getUnits(Copy.From);
  if (Copying.Is(*Def) &&
      Def->Operands[0]->get()->Type.assignedReg() == Copy.From &&
      !isWrittenBehind(*Def, From, /*OrRead=*/false))
    return Provision::Source;
  // Another value that the edge still passes in From, or copies out of it,
  // keeps this one from being there early.
  if (V.Type.Kind != Constraint::RegClass || V.Type.TiedTo >= 0 ||
      !Regs.contains(V.Type.Class, Copy.From) || Targets.intersects(From) ||
      isWrittenBehind(*Def, From, /*OrRead=*/true))
    return Provision::Copy;
  // An early clobber must differ from what the operation reads.
  if (V.Type.EarlyClobber)
    return Provision::Copy;
  for (const Value *R : Def->Results)
    if (R != &V && units(R).intersects(From))
      return Provision::Copy;
  return Provision::Retarget;
}

// Whether LLVM's passes behind spare the jump of B, the block of a back edge
// to Header. Block placement puts B in front of the loop, where it falls
// through, unless that takes B from behind a branch whose other way leaves the
// loop, or takes Header from behind a block that falls into the loop.
bool EdgeMoveMotion::fallsIntoLoop(const Block &B, const Block &Header) const {
  if (isTailDuplicated(Header))
    return true;
  const Loop &L = *Loops.getLoopFor(Header);
  for (const BlockEdge *Out : B.Ins[0]->Source->Outs)
    if (Out->Dest != &B && Loops.contains(L, *Out->Dest))
      return true;
  return none_of(Header.predecessors(), [&](const Block *P) {
    // Where a branch enters the loop, its other way may as well fall through.
    return !Loops.contains(L, *P) &&
           (!getConditionalSource(*P) || countInstructions(*P) > 1);
  });
}

// Have Header copy what Latch copies on its back edge, if that is cheaper.
bool EdgeMoveMotion::sink(Block &Header, const Block &Latch,
                          SmallVectorImpl<Block *> &Changed) {
  if (!isMovable(Latch, nullptr))
    return false;
  SmallVector<CarriedCopy, 4> Copies;
  if (!getCarriedCopies(Latch, Header, Copies))
    return false;

  // The registers the loop takes the values in must be free at its top, and
  // so on every edge into it.
  RegUnits Occupied = LiveIn[Header.Number], Sources, Targets;
  for (const Value *Arg : Header.Arguments)
    if (none_of(Copies,
                [&](const CarriedCopy &C) { return C.Index == Arg->Number; }))
      Occupied |= units(Arg);
  for (const CarriedCopy &C : Copies) {
    const RegUnits &From = Regs.getUnits(C.From);
    if (From.intersects(Occupied) || From.intersects(Sources))
      return false;
    Sources |= From;
    Targets |= Regs.getUnits(C.To);
  }

  struct Entry {
    BlockEdge *In;
    SmallVector<Provision, 4> Provisions;
    // Of Copies, in an order in which none overwrites what a later one reads.
    SmallVector<unsigned, 4> Order;
  };
  SmallVector<Entry, 4> Entries;
  // The copies move from the edges to the top of the loop; what changes is the
  // number of those and of the jumps.
  double Gain = 0, Heaviest = 0;
  const Block *Last = nullptr;
  for (BlockEdge *In : Header.Ins) {
    const Block &P = *In->Source;
    double Weight = getWeight(P);
    if (P.getTerminator()->Name->Shape != ControlFlow::Jump)
      return false;
    Entry &E = Entries.emplace_back();
    E.In = In;
    SmallVector<CarriedCopy, 4> Own;
    bool IsSame = &P == &Latch;
    if (!IsSame && getConditionalSource(P) && isMovable(P, nullptr) &&
        getCarriedCopies(P, Header, Own))
      IsSame =
          equal(Own, Copies, [](const CarriedCopy &A, const CarriedCopy &B) {
            return A.Index == B.Index && A.From == B.From;
          });
    if (IsSame) {
      E.Provisions.assign(Copies.size(), Provision::Source);
      // Without its copies the block is empty, and its jump goes too.
      Gain += Weight;
      if (Weight > Heaviest) {
        Heaviest = Weight;
        Last = &P;
      }
      continue;
    }
    SmallVector<unsigned, 4> Pending;
    for (const CarriedCopy &C : Copies) {
      const Value &V = *In->Operands[C.Index]->get();
      // Only a value that has no register needs nothing.
      if (!V.Type.assignedReg())
        return false;
      E.Provisions.push_back(getProvision(*In, C, Targets));
      if (E.Provisions.back() != Provision::Source)
        Gain -= Weight;
      if (E.Provisions.back() == Provision::Copy)
        Pending.push_back(&C - Copies.data());
    }
    while (!Pending.empty()) {
      auto *Next = find_if(Pending, [&](unsigned I) {
        return none_of(Pending, [&](unsigned J) {
          return I != J && Regs.getUnits(Copies[I].From)
                               .intersects(Regs.getUnits(Copies[J].To));
        });
      });
      if (Next == Pending.end())
        return false;
      E.Order.push_back(*Next);
      Pending.erase(Next);
    }
    if (Sources.intersects(CalleeSaved) && Save && !DT.dominates(Save, &P) &&
        any_of(E.Provisions,
               [](Provision K) { return K != Provision::Source; }))
      return false;
  }
  if (Last && fallsIntoLoop(*Last, Header))
    Gain -= Heaviest;
  if (Gain <= 0)
    return false;

  for (Entry &E : Entries) {
    Block &P = *E.In->Source;
    for (auto [C, How] : zip(Copies, E.Provisions)) {
      Operand &Passed = *E.In->Operands[C.Index];
      Operation *Def = Passed.get()->getDefiningOperation();
      if (How == Provision::Source) {
        Passed.set(Def->Operands[0]->get());
        removeOperation(*Def);
      } else if (How == Provision::Retarget) {
        Passed.get()->Type.Reg = C.From;
      }
    }
    for (unsigned I : E.Order) {
      Operand &Passed = *E.In->Operands[Copies[I].Index];
      Value &New =
          Copying.Make(*P.getTerminator(), *Passed.get(), Copies[I].From);
      Passed.set(&New);
    }
    Changed.push_back(&P);
  }
  Operation &Top = *Header.Operations[0];
  for (const CarriedCopy &C : Copies) {
    Value &Arg = *Header.Arguments[C.Index];
    Arg.Type = C.Type;
    if (!Arg.hasUses())
      continue;
    Value &New = Copying.Make(Top, Arg, C.To);
    Operation &Copy = *New.getDefiningOperation();
    Arg.replaceAllUsesWith(New);
    Copy.Operands[0]->set(&Arg);
  }
  if (!is_contained(Changed, &Header))
    Changed.push_back(&Header);
  return true;
}

void EdgeMoveMotion::run() {
  for (Block *B : F.Blocks)
    Largest = std::max(Largest, Frequencies.get(*B));
  Transfers.resize(F.getNumBlockNumbers());
  LiveIn.resize(F.getNumBlockNumbers());
  UsesFrame.resize(F.getNumBlockNumbers());
  for (Block *B : F.Blocks) {
    Transfers[B->Number] = getTransfer(*B);
    UsesFrame[B->Number] = usesFrame(*B);
  }
  updateSave();
  solve(std::deque<Block *>(F.Blocks.rbegin(), F.Blocks.rend()));

  SmallVector<Block *, 8> Changed;
  for (Block *B : F.Blocks) {
    if (B->Operations.empty() ||
        B->getTerminator()->Name->Shape != ControlFlow::Jump)
      continue;
    SmallVector<Operation *, 16> Ops(B->Operations.begin(),
                                     B->Operations.end());
    for (Operation *Op : Ops) {
      Changed.clear();
      if (Copying.Is(*Op) && sinkIntoCopy(*Op, Changed))
        update(Changed);
    }
  }

  for (Block *B : F.Blocks) {
    Block *P = getConditionalSource(*B);
    if (!P || !isMovable(*B, Copying.IsReload))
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

  while (!Queue.empty()) {
    unsigned Index = Queue.top();
    Queue.pop();
    Queued[Index] = false;
    Changed.clear();
    if (!hoist(*Candidates[Index], Changed))
      continue;
    update(Changed);
  }

  // Inner loops run more often than those around them, but take their values
  // from those: the order does not matter much.
  for (Block *Header : F.Blocks) {
    const Loop *L = Loops.getLoopFor(*Header);
    if (Header->Ins.size() < 2 || !L->Parent || L->getHeader() != Header)
      continue;
    SmallVector<Block *, 4> Latches;
    for (Block *P : Header->predecessors())
      if (Loops.contains(*L, *P) && getConditionalSource(*P))
        Latches.push_back(P);
    stable_sort(Latches, [&](const Block *A, const Block *B) {
      return getWeight(*A) > getWeight(*B);
    });
    for (Block *Latch : Latches) {
      Changed.clear();
      if (sink(*Header, *Latch, Changed)) {
        update(Changed);
        break;
      }
    }
  }
}

void lindwurm::hoistEdgeMoves(MIFunction &F, const CFGInfo &CFG,
                              ShouldScheduleAdjacent Policy,
                              const RegUnits &CalleeSaved,
                              const RegisterCopies &Copying) {
  EdgeMoveMotion(F, CFG, Policy, CalleeSaved, Copying).run();
}
