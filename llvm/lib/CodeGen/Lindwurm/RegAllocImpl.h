//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The state of register allocation, shared by the files that implement it.
//
// Locations are keyed by the value a function had before allocation: a copy,
// a reload or an argument that allocation adds stands in for one of those,
// its origin, and liveness and spill slots only know origins.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_CODEGEN_LINDWURM_REGALLOCIMPL_H
#define LLVM_LIB_CODEGEN_LINDWURM_REGALLOCIMPL_H

#include "RegAllocParts.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include <limits>
#include <optional>

namespace llvm::lindwurm {

using RegMap = SmallScanMap<Value, unsigned>;

constexpr double Infinity = std::numeric_limits<double>::infinity();
// Successors from which a block counts as a dispatch.
constexpr unsigned DispatchSuccessors = 8;

// Where values are at a block boundary: the register of each, the value that
// holds its bits there, and whether its stack slot is valid.
struct AllocState {
  RegMap Register;
  SortedValueSet InMemory;
  SmallScanMap<Value, Value *> Current;

  Value *representative(Value *V) const {
    auto It = Current.find(V);
    return It == Current.end() ? V : It->second;
  }
  unsigned getRegister(Value *V) const {
    auto It = Register.find(V);
    return It == Register.end() ? 0 : It->second;
  }
};

// The states of the blocks, by number.
class BlockStates {
  std::vector<std::unique_ptr<AllocState>> States;
  unsigned Count = 0;

public:
  // Null for a block that has none yet.
  AllocState *get(const Block &B) const {
    return B.Number < States.size() ? States[B.Number].get() : nullptr;
  }
  AllocState &set(const Block &B, AllocState State) {
    if (B.Number >= States.size())
      States.resize(B.getFunction().getNumBlockNumbers());
    Count += !States[B.Number];
    States[B.Number] = std::make_unique<AllocState>(std::move(State));
    return *States[B.Number];
  }
  unsigned size() const { return Count; }
};

// Which blocks read each value, by the position of the block in a LoopTree.
class BlockReads {
  std::vector<unsigned> Begin, Positions;

public:
  // Reads holds the values with the positions that read them, ascending.
  BlockReads() = default;
  BlockReads(unsigned NumValues,
             ArrayRef<std::pair<const Value *, unsigned>> Reads);
  // Whether a block of L reads V.
  bool isReadIn(const Value &V, const Loop &L) const;
};

// Where a value left its register: the operation a store of it would follow,
// null for the top of the block, and the value that still names the register
// there.
struct SpillPoint {
  Block *B;
  Operation *After;
  Value *V;

  Operation &getInsertionPoint() const;
};

// The first operation of B with a scheduled position.
Operation &topOf(Block &B);
// The position of Op in its block.
unsigned indexOf(const Operation &Op);
bool isRematerializable(const Value *V);

inline unsigned popcount(const RegUnits &Units) {
  unsigned N = 0;
  for (uint64_t W : Units.Words)
    N += llvm::popcount(W);
  return N;
}
// Whether Units has all of Part.
inline bool contains(const RegUnits &Units, const RegUnits &Part) {
  return (Units & Part) == Part;
}

// One value that has to arrive on the other side of an edge: Source in the
// source block, Target in the destination, and the edge operand to repoint
// at what ends up in the target's register, if there is one.
struct Transfer {
  Value *Source;
  Value *Target;
  Operand *EdgeOperand = nullptr;
};

struct Allocator;

// What a loop entry may still admit, per pressure bank: the registers left
// beside the demand of the loop.
struct LoopEntryBudget {
  std::vector<int> Remaining;

  bool fits(Allocator &A, ArrayRef<unsigned> Banks, const FlowCursor &NextUses,
            Value *V) const;
  void consume(ArrayRef<unsigned> Banks);
};

// The view while walking one block.
struct RegAllocState {
  Allocator &Ctx;
  Block &B;
  RegUnits AssignedUnits;
  FlowCursor NextUses;
  Value *RegUnit2Value[RegUnits::NumBits] = {};
  RegMap Register;
  SmallScanMap<Value, Value *> Current;
  SortedValueSet InMemory;
  bool InstructionsInserted = false;
  DenseMap<Value *, std::pair<unsigned, double>> TiedPreferences;
  // Source and position in front of the first local preservation move of a
  // value, for the store if it later needs one.
  DenseMap<Value *, SpillPoint> PreservationPoints;

  RegAllocState(Allocator &Ctx, Block &B, const RegUnits &AssignedUnits,
                const FlowCursor &NextUses)
      : Ctx(Ctx), B(B), AssignedUnits(AssignedUnits), NextUses(NextUses) {}
  unsigned getRegister(Value *V) const {
    auto It = Register.find(V);
    return It == Register.end() ? 0 : It->second;
  }
};

struct Allocator {
  MIFunction &F;
  const CFGInfo &CFG;
  RegAllocTarget &Target;
  const RegisterTable &Regs;
  ArrayRef<Block *> ReversePostOrder;
  const DomTree &Dominators;
  const LoopTree &Loops;
  const BranchProbabilities &Probabilities;
  const BlockFrequencies &Frequencies;
  std::unique_ptr<Liveness> Live;
  std::unique_ptr<FlowInfo> Flow;
  RegUnits UnallocatableUnits;
  SmallVector<unsigned, 2> UnallocatableModeled;

  DenseMap<Value *, MapVector<const Loop *, double>> LoopRematerialization;
  // The reads as they were before the walk; empty without loops.
  BlockReads ReadsBefore;
  // The units some operation of each loop overwrites, by number.
  std::vector<RegUnits> LoopClobbers;
  // The same of each block.
  std::vector<RegUnits> BlockClobbers;
  IdSet AllocatedBlocks;
  // Scratch space of markLastUses().
  IdSet SeenBelow;
  // One slot per value the function had before allocation.
  MapVector<Value *, StackObject *> SpillInfos;
  // Values that an argument connects and that do not interfere share a slot.
  // Null for one that shares no slot.
  IdMap<Value *> SpillLeader;
  DenseMap<Value *, std::vector<Value *>> SpillGroups;
  // Where each value left its register, in allocation order.
  MapVector<Value *, std::vector<SpillPoint>> SpillPoints;
  MapVector<Value *, StackObject *> LocalReloads;
  // The value that each value allocation made stands in for, and per value
  // those that stand in for it.
  IdMap<Value *> Origin;
  DenseMap<Value *, SmallVector<Value *, 2>> StandIns;
  BlockStates EntryStates;
  BlockStates ExitStates;
  // allocatedHeaderPreferences() with Onward, per argument, and the number of
  // entry states it was computed from.
  DenseMap<Value *, std::pair<unsigned, SmallVector<FlowHint, 2>>>
      OnwardPreferences;
  // What feeds a block argument that went to memory, per edge.
  MapVector<BlockEdge *, std::vector<Transfer>> PendingTransfers;
  std::vector<Value *> DemotedArguments;
  // Values a boundary turned out of their register: stored at the definition.
  IdSet Displaced;
  MapVector<Value *, std::vector<SpillPoint>> DisplacedEdges;
  // The position of each value in the function, to break ties by.
  IdMap<unsigned> ValueOrder;
  // Per block, the arguments that name the values living through it at its
  // entry.
  std::vector<SmallScanMap<Value, Value *>> BoundaryParameters;
  // The peak demand of each loop per pressure bank, nested loops included;
  // empty where it is not known.
  std::vector<SmallVector<unsigned, 2>> LoopPressure;
  // Header arguments that stand in for a value throughout a loop.
  MapVector<Value *, CarriedValue> Carried;
  // Arguments whose slot is filled by what comes in.
  IdSet FilledOnEntry;
  DenseMap<Block *, DenseMap<Value *, double>> DispatchReads;
  // The calls of each block by position, as they were before the walk, and the
  // reads of each value.
  std::vector<std::vector<unsigned>> CallsOf;
  struct Read {
    Block *B;
    unsigned Position;
    // Of a reload for this read, in instructions.
    double ReloadCost;
  };
  IdMap<SmallVector<Read, 2>> Reads;
  // The position of each operation, -1 for one that allocation added.
  IdMap<int> Positions;
  // What the reloads of a value from some place on cost, if it is only in memory
  // there or also in a register that the next call clobbers.
  struct FutureReloads {
    double InMemory = 0.0, InRegister = 0.0;
  };
  // Per value asked for, those from the entry of each block on.
  DenseMap<Value *, DenseMap<unsigned, FutureReloads>> EntryReloads;
  // The blocks by postorder.
  std::vector<Block *> Postorder;
  std::vector<unsigned> PostorderOf;
  // The blocks with a call, or with one in a block reachable from them.
  DenseSet<Block *> CallsAhead;
  DenseMap<unsigned, unsigned> ClassUnitCounts;

  Allocator(MIFunction &F, const CFGInfo &CFG, RegAllocTarget &Target);

  // Null for the operand of an edge that reconciliation has yet to fill.
  Value *origin(Value *V) const {
    Value *Original = V ? Origin.lookup(V) : nullptr;
    return Original ? Original : V;
  }
  void standIn(Value *V, Value *Original) {
    Origin[V] = Original;
    StandIns[Original].push_back(V);
  }
  bool isModeled(unsigned Reg) const {
    return is_contained(UnallocatableModeled, Reg);
  }
  const RegUnits &units(unsigned Reg) const { return Regs.getUnits(Reg); }
  bool clobbered(const RegUnits &Units, unsigned Reg) const {
    return Units.intersects(Regs.getUnits(Reg));
  }
  bool available(const RegUnits &Assigned, unsigned Reg) const {
    return !Assigned.intersects(Regs.getUnits(Reg));
  }
  const std::pair<unsigned, unsigned> *getCheaper(unsigned Class) const {
    auto It = Target.CheaperRegisters.find(Class);
    return It == Target.CheaperRegisters.end() ? nullptr : &It->second;
  }
  // The innermost loop around B.
  const Loop *getLoop(Block &B) const { return Loops.getLoopFor(B); }
  FlowCursor cursor(Block &B) const { return FlowCursor(*Flow, B); }
  AllocState *entryState(Block &B) { return EntryStates.get(B); }
  AllocState *exitState(Block &B) { return ExitStates.get(B); }
  const RegUnits &loopClobbers(const Loop &L) const {
    return LoopClobbers[L.Number];
  }

  void run();

  // By the file that defines them, in the order of their definitions.
  // RegAlloc.cpp
  bool readLater(Value *Original, Operation &Op);
  void assignRegister(RegAllocState &S, Value *V, unsigned Reg);
  void keepClass(Constraint &Type, Value *Original, unsigned Reg);
  unsigned reloadClass(Value *Original, unsigned Class);
  std::pair<Value *, unsigned>
  copyIntoClass(RegAllocState &S, Operation &Op, ArrayRef<Operand *> Operands,
                Operand &O, Value *V, unsigned Reg, unsigned Class,
                SortedValueSet &Pinned,
                std::vector<std::pair<Value *, unsigned>> &Dying);
  void freeRegister(RegAllocState &S, Value *V, unsigned Reg);
  void markLastUses(Block &B);
  // The register of a loop header argument that the block being allocated
  // defines the next value of, and where in the block it does.
  struct CarriedHome {
    Value *Next;
    int64_t Position;
    RegUnits Units;
  };
  SmallVector<CarriedHome, 4> CarriedHomes;
  void findCarriedHomes(Block &B);
  RegUnits homesTakenOver(RegAllocState &S, Operation &Op, Value *Result);
  unsigned desiredRegister(RegAllocState &S, Value *Result);
  std::pair<unsigned, double> desire(RegAllocState &S, Value *Result);
  void inheritTiedPreferences(RegAllocState &S);
  SmallVector<Commutation, 4> commutations(RegAllocState &S, Operation &Op,
                                           unsigned Index, unsigned DesiredReg);
  bool tieCoalesces(RegAllocState &S, const Constraint &Tied,
                    const RegUnits &TiedAvoidUnits, unsigned CurrentReg,
                    unsigned DesiredReg, double DesiredWeight = Infinity);
  bool survivorExists(const RegUnits &AvoidUnits, unsigned Class);
  bool outlastsCalls(RegAllocState &S, Value *V);
  RegUnits avoidUnits(RegAllocState &S, Value *V);
  RegUnits tiedChainAvoidUnits(RegAllocState &S, Value *V);
  RegUnits fallbackClobbers(RegAllocState &S, Value *V, unsigned Class,
                            const RegUnits &AvoidUnits);
  RegUnits loopLocalClobbers(RegAllocState &S, const RegUnits &Clobbers);
  RegUnits operationClobbers(Operation &Op);
  unsigned
  availableFromClass(const RegUnits &AssignedUnits, unsigned Class,
                     const RegUnits &AvoidUnits = RegUnits(),
                     const std::pair<unsigned, unsigned> *Cheaper = nullptr);
  Value *currentValue(RegAllocState &S, Value *V);
  Value *duplicateValue(Operation &Before, Value *V, unsigned Class = NoClass);
  bool narrower(Value *V, unsigned Class);
  unsigned classUnits(unsigned Class);
  // RegAllocSpill.cpp
  void readCopyWhole(Operand &O, Value *Copy);
  Value *copyValue(RegAllocState &S, Value *V, Operation &Before,
                   unsigned Class = NoClass);
  StackObject *stackObject(Value *V);
  void spillValue(RegAllocState &S, Value *Original, Operation &Before);
  Value *restoreValue(RegAllocState &S, Value *Original, Operation &Before,
                      unsigned Reg);
  Value *registerOccupant(RegAllocState &S, unsigned Reg);
  SmallVector<Value *, 2> registerOccupants(RegAllocState &S, unsigned Reg);
  int64_t nextUseDistance(const FlowCursor &NextUses, Value *V);
  bool doomed(RegAllocState &S, Value *V);
  double weight(unsigned Number);
  double weight(const Block &B) { return weight(B.Number); }
  void collectReads();
  void prepareLoopCosts(const RegisterPressure *Pressure);
  bool tiesOtherOperand(const Operand &Use, const Loop *L);
  bool readsInPlace(Value *V, const Loop *L);
  bool hasRoom(Value *V, const Loop *L);
  double rematerializationCost(RegAllocState &S, Value *V);
  double spillStoreCost(RegAllocState &S, Value *V);
  unsigned evictRegister(RegAllocState &S, unsigned Class, Operation &Before,
                         const SortedValueSet &Keep,
                         const RegUnits &AvoidUnits = RegUnits(),
                         int64_t FartherThan = -1, const Loop *L = nullptr,
                         double MaxCost = HUGE_VAL);
  double clobberWeight(RegAllocState &S, Value *V, unsigned Reg);
  double twoPartCost(RegAllocState &S, Value *V, int64_t Distance);
  void findCallerValues();
  // Whether V is a value of the caller that waits in its register for the
  // return.
  bool waitsForReturn(const Value *V) const { return CallerValues.contains(V); }
  bool paysForCallerValue(RegAllocState &S, Value *Waiting, double Cost);
  unsigned countSaves(Value *Added = nullptr) const;
  // Whether V is a value of the caller that the function saves already, or
  // that it saves with the same instruction as another one.
  bool isSavedForFree(Value *V) const {
    return waitsForReturn(V) && countSaves(V) == countSaves();
  }
  double callerValueCost(RegAllocState &S, Value *V);
  void noteCallerValueSpill(Block &B, Value *V);
  void noteFrameUse(Block &B);
  Block &aboveLoops(Block &B);
  // What the function has spent on turning out other values since a caller's
  // value was last turned out.
  double SpentBesideCaller = 0.0;
  SmallPtrSet<const Value *, 8> CallerValues;
  // The caller's values that were turned out, and the block that dominates
  // each place where one was.
  SmallPtrSet<const Value *, 8> SavedCallerValues;
  Block *SaveRegion = nullptr;
  // The block being allocated.
  Block *CurrentBlock = nullptr;
  unsigned takeRegister(RegAllocState &S, unsigned Class, Operation &Before,
                        const SortedValueSet &Keep,
                        const RegUnits &AvoidUnits = RegUnits(),
                        int64_t Distance = 0, const Loop *L = nullptr,
                        Value *Placed = nullptr);
  double spillRestoreCost(RegAllocState &S, Value *V);
  bool tryPreserve(RegAllocState &S, Value *Original, Operation &Before,
                   unsigned Preferred = 0, unsigned Class = NoClass);
  unsigned exchangeEntryValue(RegAllocState &S, Operation &Before,
                              unsigned Class, const RegUnits &Forbidden,
                              double Benefit);
  double laterReloads(RegAllocState &S, Value *V, Operation &Op);
  double reloadsBehindCalls(Block &B, Value *V, unsigned Position,
                            const DenseMap<unsigned, FutureReloads> &Entries);
  double successorReloads(Block &B, bool InRegister,
                          const DenseMap<unsigned, FutureReloads> &Entries);
  const DenseMap<unsigned, FutureReloads> &entryReloads(Value *V);
  void findCalls();
  void displaceRegister(RegAllocState &S, unsigned Reg, Operation &Before);
  void maybeFreeUnusedValue(RegAllocState &S, Value *V);
  void spillAcrossCall(RegAllocState &S, Operation &Op);
  std::pair<Value *, unsigned> remapOperand(RegAllocState &S, Operand &O);
  // RegAllocOperation.cpp
  void
  pinFixedAndTied(RegAllocState &S, Operation &Op, unsigned NumConstraints,
                  SortedValueSet &Pinned,
                  const SmallMapVector<unsigned, unsigned, 2> &EarlyFixedTies);
  void placeArbitraryTie(RegAllocState &S, Operation &Op, Value *Result,
                         SortedValueSet &Pinned);
  std::vector<std::pair<Value *, unsigned>>
  resolveOperands(RegAllocState &S, Operation &Op, unsigned NumConstraints,
                  SortedValueSet &Pinned, bool KeepDying,
                  const RegUnits &ExclusiveUnits);
  bool carriedBack(RegAllocState &S, Value *Result, Value *Dying);
  bool isReadBehind(RegAllocState &S, Value *V, Operation &Op);
  bool moveHome(RegAllocState &S, Operation &Op, Value *Carried,
                BlockEdge &Edge, AllocState &Boundary, unsigned MaxDepth);
  bool moveCarriedValue(RegAllocState &S, Operation &Op, Value *Result,
                        unsigned Reg);
  void claimDesired(RegAllocState &S, Operation &Op, Value *Result,
                    unsigned Reg, const SortedValueSet &Pinned,
                    bool OperandsRead = false);
  void assignResults(RegAllocState &S, Operation &Op, ArrayRef<Value *> Results,
                     SortedValueSet &Pinned,
                     ArrayRef<std::pair<Value *, unsigned>> Vacated);
  void allocateOperation(RegAllocState &S, Operation &Op);
  void reservedAssign(RegAllocState &S, Operation &Op,
                      ArrayRef<Value *> Results, SortedValueSet &Pinned,
                      ArrayRef<std::pair<Value *, unsigned>> Vacated,
                      ArrayRef<Value *> Fixed);
  // RegAllocEdges.cpp
  void emitStore(Operation &At, Value *V, Value *TargetValue);
  Value *emitRestore(Operation &At, Value *Source, unsigned Reg);
  void setRegister(Value *V, unsigned Reg);
  Value *emitMove(Operation &At, Value *V, unsigned Reg);
  void reconcileEdge(AllocState &Source, AllocState &TargetState,
                     ArrayRef<Transfer> Transfers, Operation &At,
                     const RegUnits &Reserved = RegUnits());
  bool tracked(const Value *V);
  SmallVector<Value *, 8> blockArguments(Block &B);
  SmallVector<Transfer, 16> edgeTransfers(BlockEdge &Edge);
  void reconcileFrom(BlockEdge &Edge);
  void demoteArgument(Block &B, Value *Argument);
  BlockEdge &joinModelEdge(Block &B, ArrayRef<Value *> LiveIns);
  // RegAllocEntry.cpp
  RegUnits assignedUnits(const AllocState &State);
  Value *leaderOf(Value *V);
  AllocState computeEntryState(Block &B, const FlowCursor &NextUses);
  bool lostBeforeUse(Block &B, Value *V, unsigned Reg,
                     const FlowSummary &Ahead);
  bool recreatesBehindJoin(Block &B, Value *V, unsigned Reg,
                           const FlowSummary &Ahead);
  bool loopCalls(const Loop *L);
  bool headerKeeps(Block &B, const Loop *L, Value *V, unsigned Reg);
  RegUnits loopEntryClobbers(Block &B, const RegUnits &Clobbers);
  std::tuple<int64_t, bool, unsigned>
  loopEntryPriority(const FlowCursor &NextUses, const RegUnits &Assigned,
                    Value *V);
  MapVector<Value *, RegUnits> loopEntryLocations(Block &B,
                                                  ArrayRef<Value *> Entries,
                                                  const FlowCursor &NextUses);
  LoopEntryBudget loopEntryBudgets(Block &B, ArrayRef<Value *> Entries);
  // RegAllocLoops.cpp
  RegUnits incomingUnits(Block &B, Value *V, ArrayRef<Block *> Allocated);
  unsigned incomingHome(Block &B, Value *V, ArrayRef<Block *> Allocated);
  const DenseMap<Value *, double> &dispatchReads(Block &B);
  bool rarelyReadAfterDispatch(Block &B, AllocState &State, Value *V);
  void placeLoopLiveIn(Block &B, AllocState &State, Value *V,
                       ArrayRef<Block *> Allocated, const FlowCursor &NextUses,
                       LoopEntryBudget &Budgets, const RegUnits &ReservedUnits,
                       const RegUnits &ReservedHomes);
  bool slotServesLoop(AllocState &State, Value *V, Value *Source, const Loop *L,
                      unsigned Reg);
  unsigned
  loopEntryRegister(ArrayRef<unsigned> Candidates, const RegUnits &AvoidUnits,
                    const SmallDenseMap<unsigned, double, 4> &Uses,
                    const SmallMapVector<unsigned, double, 4> &Incoming,
                    const RegUnits &ReservedUnits);
  std::optional<std::pair<Value *, unsigned>>
  displacedLiveIn(AllocState &State, const FlowCursor &NextUses, unsigned Class,
                  const RegUnits &AssignedUnits, const RegUnits &AvoidUnits,
                  int64_t Distance,
                  const RegUnits &PreferredUnits = RegUnits());
  double memoryWrites(Block &B, Value *Argument, Value *V, double Weight,
                      unsigned Depth);
  double argumentMemoryCost(Block &B, Value *Argument,
                            const FlowCursor &NextUses,
                            ArrayRef<Block *> Allocated);
  double dormantEvictionCost(Block &B, AllocState &State,
                             const FlowCursor &NextUses, Value *V);
  void exchangeLoopEntryRegisters(Block &B, AllocState &State,
                                  const FlowCursor &NextUses,
                                  ArrayRef<Block *> Allocated);
  unsigned exchangeDormantLiveIn(Block &B, AllocState &State,
                                 const FlowCursor &NextUses, Value *Argument,
                                 unsigned Class, const RegUnits &AssignedUnits,
                                 ArrayRef<Block *> Allocated);
  void yieldRegister(AllocState &State, Value *V);
  std::pair<RegUnits, SmallVector<FlowHint, 4>>
  carriedPreferences(Block &B, Value *Argument, ArrayRef<Block *> Allocated);
  double edgeWeight(BlockEdge &Edge);
  bool isBackEdge(BlockEdge &Edge);
  SmallVector<std::pair<unsigned, double>, 2> headerRegisters(Value *Argument);
  SmallVector<FlowHint, 2> allocatedHeaderPreferences(Value *Argument,
                                                      bool Onward = false);
  unsigned argumentRegister(Block &B, Value *Argument,
                            const RegUnits &AssignedUnits,
                            ArrayRef<Block *> Allocated,
                            const RegUnits &ReservedUnits = RegUnits());
  bool storedOnSomeEdge(Block &B, Value *Argument, ArrayRef<Block *> Allocated);
  // RegAllocBlock.cpp
  Operation &foldReload(RegAllocState &S, Operation &Op);
  void commuteReload(const Commutation &Swap, Operation &Op);
  Operation *foldOperandReload(RegAllocState &S,
                               Operation &Op, unsigned Index);
  SmallVector<unsigned, 16> registersLivingOn(RegAllocState &S, Operation &Op);
  void allocateBlock(RegAllocState &S, Block &B);
  void seedState(RegAllocState &S, AllocState &Entry);
  Operation &afterDefinition(Value *V);
  struct StorePlace {
    Operation *At;
    double Weight;
    Value *V;
  };
  std::optional<StorePlace> dominatingTop(Value *V,
                                          ArrayRef<SpillPoint> Needs);
  std::vector<SpillPoint> firstNeeds(ArrayRef<SpillPoint> Needs);
  void emitDeferredSpills();
  bool pointAvailable(Value *V, const SpillPoint &Point);
  bool enteredFilled(Value *V, Block &B, ArrayRef<SpillPoint> Edges);
  AllocState snapshot(const RegAllocState &S);
  void foldAllocatedReloads();
  bool foldAllocatedConstants();
  void coalesceSpillSlots();
  void computeValueOrder();
  void simplifyBoundaryParameters();
  void sinkRecreations();
  void sinkRecreations(const Loop &L, Value *V, Value *Argument);
  // RegAllocFinish.cpp
  void coalesceHeaderRegisters(RegAllocState &S, Block &B);
};

} // namespace llvm::lindwurm

#endif
