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
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include <limits>
#include <optional>

namespace llvm::lindwurm {

using ValueSet = DenseSet<Value *>;
using OperandSet = DenseSet<Operand *>;
using RegMap = MapVector<Value *, unsigned>;

constexpr double Infinity = std::numeric_limits<double>::infinity();
// Successors from which a block counts as a dispatch.
constexpr unsigned DispatchSuccessors = 8;

// Where values are at a block boundary: the register of each, the value that
// holds its bits there, and whether its stack slot is valid.
struct AllocState {
  RegMap Register;
  ValueSet InMemory;
  DenseMap<Value *, Value *> Current;

  Value *representative(Value *V) const {
    auto It = Current.find(V);
    return It == Current.end() ? V : It->second;
  }
  unsigned getRegister(Value *V) const {
    auto It = Register.find(V);
    return It == Register.end() ? 0 : It->second;
  }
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
// The reachable blocks in reverse postorder.
std::vector<Block *> cfgRPO(MIFunction &F);
bool isRematerializable(const Value *V);

template <typename Fn> void forEachUnit(const RegUnits &Units, Fn F) {
  for (unsigned W = 0; W != RegUnits::NumWords; ++W)
    for (uint64_t Bits = Units.Words[W]; Bits; Bits &= Bits - 1)
      F(W * 64 + llvm::countr_zero(Bits));
}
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
// beside the demand of the loop, and those the header block leaves for the
// arguments it does not read, where that is known.
struct LoopEntryBudget {
  std::vector<int> Remaining;
  std::vector<std::optional<int>> Header;

  bool headerFits(ArrayRef<unsigned> Banks) const;
  bool fits(Allocator &A, ArrayRef<unsigned> Banks, const FlowCursor &NextUses,
            Value *V) const;
  void consume(ArrayRef<unsigned> Banks);
  void consumeHeader(ArrayRef<unsigned> Banks);
};

// The view while walking one block.
struct RegAllocState {
  Allocator &Ctx;
  Block &B;
  RegUnits AssignedUnits;
  FlowCursor NextUses;
  Value *RegUnit2Value[RegUnits::NumBits] = {};
  RegMap Register;
  DenseMap<Value *, Value *> Current;
  ValueSet InMemory;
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
  RegAllocTarget &Target;
  const RegisterTable &Regs;
  std::unique_ptr<Liveness> Live;
  // What the lookahead was built with.
  std::unique_ptr<LoopTree> Loops;
  std::unique_ptr<BranchProbabilities> Probabilities;
  std::unique_ptr<BlockFrequencies> Frequencies;
  std::unique_ptr<FlowInfo> Flow;
  // Above the numbers of the blocks Loops knows.
  unsigned NumLoopBlocks = 0;
  // With the blocks that edges got after the walk.
  std::unique_ptr<LoopTree> FinalLoops;
  std::unique_ptr<BranchProbabilities> FinalProbabilities;
  std::unique_ptr<BlockFrequencies> FinalFrequencies;
  const BranchProbabilities *CurrentProbabilities = nullptr;
  const BlockFrequencies *CurrentFrequencies = nullptr;
  RegUnits UnallocatableUnits;
  SmallVector<unsigned, 2> UnallocatableModeled;

  DenseMap<Value *, MapVector<Loop *, double>> LoopRematerialization;
  // The blocks of each loop, those of nested loops included, in tree order.
  DenseMap<Loop *, SetVector<Block *>> LoopMembers;
  DenseMap<Loop *, ValueSet> LoopUses;
  // The units some operation of each loop overwrites.
  DenseMap<Loop *, RegUnits> LoopClobbers;
  DenseSet<Block *> AllocatedBlocks;
  // One slot per value the function had before allocation.
  MapVector<Value *, StackObject *> SpillInfos;
  // Values that an argument connects and that do not interfere share a slot.
  DenseMap<Value *, Value *> SpillLeader;
  DenseMap<Value *, std::vector<Value *>> SpillGroups;
  // Where each value left its register, in allocation order.
  MapVector<Value *, std::vector<SpillPoint>> SpillPoints;
  MapVector<Value *, StackObject *> LocalReloads;
  DenseMap<Value *, Value *> Origin;
  DenseMap<Value *, std::vector<Value *>> StandIns;
  MapVector<Block *, std::unique_ptr<AllocState>> EntryStates;
  MapVector<Block *, std::unique_ptr<AllocState>> ExitStates;
  DenseMap<Value *, unsigned> JoinPreferences;
  // Per join, the registers its arguments are expected in and the number of
  // exit states they were computed from.
  DenseMap<Block *, std::pair<unsigned, DenseMap<Value *, RegUnits>>>
      JoinClaims;
  // allocatedHeaderPreferences() with Onward, per argument, and the number of
  // entry states it was computed from.
  DenseMap<Value *, std::pair<unsigned, SmallVector<FlowHint, 2>>>
      OnwardPreferences;
  // What feeds a block argument that went to memory, per edge.
  MapVector<BlockEdge *, std::vector<Transfer>> PendingTransfers;
  std::vector<Value *> DemotedArguments;
  // Values a boundary turned out of their register: stored at the definition.
  ValueSet Displaced;
  MapVector<Value *, std::vector<SpillPoint>> DisplacedEdges;
  // The position of each value in the function, to break ties by.
  DenseMap<Value *, unsigned> ValueOrder;
  // The arguments that name the values living through a block at its entry.
  MapVector<Block *, MapVector<Value *, Value *>> BoundaryParameters;
  // The peak demand of each loop per pressure bank, nested loops included.
  DenseMap<Loop *, SmallVector<unsigned, 2>> LoopPressure;
  // Header arguments that stand in for a value throughout a loop.
  MapVector<Value *, CarriedValue> Carried;
  // Arguments whose slot is filled by what comes in.
  ValueSet FilledOnEntry;
  DenseMap<Block *, DenseMap<Value *, double>> DispatchReads;
  // Per value, the calls after which it is read before the next call: block,
  // position, and how often a reload for a read that needs a register runs.
  struct CallReload {
    Block *B;
    unsigned Position;
    double Reloads;
  };
  DenseMap<Value *, std::vector<CallReload>> CallReloads;
  DenseMap<Operation *, unsigned> CallPositions;
  // The blocks with a call, or with one in a block reachable from them.
  DenseSet<Block *> CallsAhead;
  std::unique_ptr<DomTree> Dominators;
  // The blocks from which a call or a loop is reachable, made when asked for.
  std::optional<DenseSet<Block *>> ReachingCalls;
  DenseMap<unsigned, unsigned> ClassUnitCounts;

  Allocator(MIFunction &F, RegAllocTarget &Target);

  Value *origin(Value *V) const {
    auto It = Origin.find(V);
    return It == Origin.end() ? V : It->second;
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
  // The innermost loop around B; null for a block the entry does not reach
  // and for one made after the loops were found.
  Loop *getLoop(Block &B) const {
    return B.Number < NumLoopBlocks ? Loops->getLoopFor(B) : nullptr;
  }
  FlowCursor cursor(Block &B) const { return FlowCursor(Flow->getBlock(B)); }
  AllocState *entryState(Block &B) {
    auto It = EntryStates.find(&B);
    return It == EntryStates.end() ? nullptr : It->second.get();
  }
  AllocState *exitState(Block &B) {
    auto It = ExitStates.find(&B);
    return It == ExitStates.end() ? nullptr : It->second.get();
  }
  AllocState &setEntryState(Block &B, AllocState State) {
    auto &Slot = EntryStates[&B];
    Slot = std::make_unique<AllocState>(std::move(State));
    return *Slot;
  }
  AllocState &setExitState(Block &B, AllocState State) {
    auto &Slot = ExitStates[&B];
    Slot = std::make_unique<AllocState>(std::move(State));
    return *Slot;
  }

  void run();

  // By the file that defines them, in the order of their definitions.
  // RegAlloc.cpp
  bool readLater(Value *Original, Operation &Op);
  void assignRegister(RegAllocState &S, Value *V, unsigned Reg);
  void keepClass(Constraint &Type, Value *Original, unsigned Reg);
  unsigned reloadClass(Value *Original, unsigned Class);
  std::pair<Value *, unsigned> copyIntoClass(RegAllocState &S, Operation &Op,
                                             ArrayRef<Operand *> Operands,
                                             Operand &O, Value *V, unsigned Reg,
                                             unsigned Class, ValueSet &Pinned,
                                             OperandSet &LastUses);
  void freeRegister(RegAllocState &S, Value *V, unsigned Reg);
  OperandSet computeLastUses(Block &B, const LiveValues &LiveOuts);
  unsigned desiredRegister(RegAllocState &S, Value *Result);
  std::pair<unsigned, double> desire(RegAllocState &S, Value *Result);
  void inheritTiedPreferences(RegAllocState &S, const OperandSet &LastUses);
  SmallVector<Commutation, 4> commutations(RegAllocState &S, Operation &Op,
                                           unsigned Index, unsigned DesiredReg,
                                           const OperandSet &LastUses);
  bool tieCoalesces(RegAllocState &S, const Constraint &Tied,
                    const RegUnits &TiedAvoidUnits, unsigned CurrentReg,
                    unsigned DesiredReg, double DesiredWeight = Infinity);
  bool survivorExists(const RegUnits &AvoidUnits, unsigned Class);
  RegUnits avoidUnits(RegAllocState &S, Value *V);
  RegUnits tiedChainAvoidUnits(RegAllocState &S, Value *V);
  RegUnits fallbackClobbers(RegAllocState &S, Value *V, unsigned Class,
                            const RegUnits &AvoidUnits);
  RegUnits loopLocalClobbers(RegAllocState &S, const RegUnits &Clobbers);
  RegUnits argumentUnits(RegAllocState &S, Value *Result);
  RegUnits joinArgumentUnits(Block &Join, unsigned Skip);
  unsigned freeBesideArguments(RegAllocState &S, Value *Result, unsigned Class,
                               const RegUnits &AvoidUnits);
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
  double weight(Block &B);
  void prepareLoopCosts(const RegisterPressure *Pressure);
  bool readsInPlace(Value *V, Loop *L);
  bool hasRoom(Value *V, Loop *L);
  double rematerializationCost(RegAllocState &S, Value *V);
  double spillStoreCost(RegAllocState &S, Value *V);
  unsigned evictRegister(RegAllocState &S, unsigned Class, Operation &Before,
                         const ValueSet &Keep,
                         const RegUnits &AvoidUnits = RegUnits(),
                         int64_t FartherThan = -1, Loop *L = nullptr);
  double twoPartCost(RegAllocState &S, Value *V, int64_t Distance);
  bool waitsForReturn(Value *V);
  unsigned takeRegister(RegAllocState &S, unsigned Class, Operation &Before,
                        const ValueSet &Keep,
                        const RegUnits &AvoidUnits = RegUnits(),
                        int64_t Distance = 0, Loop *L = nullptr);
  double spillRestoreCost(RegAllocState &S, Value *V);
  bool tryPreserve(RegAllocState &S, Value *Original, Operation &Before,
                   unsigned Preferred = 0);
  unsigned exchangeEntryValue(RegAllocState &S, Value *Original,
                              Operation &Before, unsigned Class,
                              const RegUnits &Forbidden);
  Block &saveBlock(RegAllocState &S, Value *Victim);
  double laterCallReloads(RegAllocState &S, Value *V, Operation &Before);
  std::pair<ValueSet, DenseMap<Value *, double>> readsBeforeCall(
      Block &B,
      DenseMap<Block *, std::pair<ValueSet, DenseMap<Value *, double>>>
          &Entries,
      bool Record);
  void callReloads();
  void displaceRegister(RegAllocState &S, unsigned Reg, Operation &Before);
  void maybeFreeUnusedValue(RegAllocState &S, Value *V);
  void spillAcrossCall(RegAllocState &S, Operation &Op);
  std::pair<Value *, unsigned> remapOperand(RegAllocState &S, Operand &O);
  // RegAllocOperation.cpp
  void
  pinFixedAndTied(RegAllocState &S, Operation &Op, unsigned NumConstraints,
                  ValueSet &Pinned, OperandSet &LastUses,
                  const SmallMapVector<unsigned, unsigned, 2> &EarlyFixedTies);
  void placeArbitraryTie(RegAllocState &S, Operation &Op, Value *Result,
                         ValueSet &Pinned);
  std::vector<std::pair<Value *, unsigned>>
  resolveOperands(RegAllocState &S, Operation &Op, unsigned NumConstraints,
                  ValueSet &Pinned, OperandSet &LastUses, bool KeepDying,
                  const RegUnits &ExclusiveUnits);
  bool carriedBack(RegAllocState &S, Value *Result, Value *Dying);
  bool moveCarriedValue(RegAllocState &S, Operation &Op, Value *Result,
                        unsigned Reg);
  void claimDesired(RegAllocState &S, Operation &Op, Value *Result,
                    unsigned Reg, const ValueSet &Pinned);
  bool onlyStoredAhead(RegAllocState &S, Value *V);
  std::optional<bool> storedOn(BlockEdge &Edge, Value *V,
                               const SetVector<Block *> &Members,
                               unsigned Depth);
  void assignResults(RegAllocState &S, Operation &Op, ArrayRef<Value *> Results,
                     ValueSet &Pinned,
                     ArrayRef<std::pair<Value *, unsigned>> Vacated);
  void allocateOperation(RegAllocState &S, OperandSet &LastUses, Operation &Op);
  void reservedAssign(RegAllocState &S, Operation &Op,
                      ArrayRef<Value *> Results, ValueSet &Pinned,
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
  std::vector<Transfer> edgeTransfers(BlockEdge &Edge);
  RegUnits reservedRegisters(BlockEdge &Edge);
  void reconcileFrom(BlockEdge &Edge);
  bool canShareRestore(BlockEdge &Edge, Value *V, unsigned Reg);
  bool edgeNeedsPrivateBlock(AllocState &Source, AllocState &TargetState,
                             BlockEdge &Edge);
  void isolateEdgeMoves(ArrayRef<BlockEdge *> Edges);
  void demoteArgument(Block &B, Value *Argument);
  BlockEdge &joinModelEdge(Block &B, ArrayRef<Value *> LiveIns,
                           const FlowCursor &NextUses);
  BlockEdge &votedModelEdge(Block &B, ArrayRef<Value *> LiveIns);
  bool reachesCallOrLoop(Block &B);
  BlockEdge *callFreeJoinModel(Block &B, ArrayRef<Value *> LiveIns,
                               ArrayRef<BlockEdge *> Edges, BlockEdge &Voted,
                               const FlowCursor &NextUses);
  double joinBundleCost(BlockEdge &Model, ArrayRef<Value *> LiveIns,
                        ArrayRef<std::pair<BlockEdge *, double>> Weights,
                        const DenseMap<Value *, double> &Restores);
  // RegAllocEntry.cpp
  RegUnits assignedUnits(const AllocState &State);
  Value *leaderOf(Value *V);
  AllocState computeEntryState(Block &B, const FlowCursor &NextUses);
  bool joinKeepsSlot(Block &B, Value *Argument);
  double storeWeight(BlockEdge &Edge, double Weight);
  std::pair<double, double> slotNeededAfter(Block &B, Value *Argument,
                                            Value *Leader);
  double chainJoinCost(Value *TargetValue, const SetVector<Value *> &Chain,
                       const ValueSet &Reaching, Value *Leader);
  bool exchangedOnEntry(Block &B, ArrayRef<Block *> Allocated, Value *V);
  bool lostBeforeUse(Block &B, Value *V, unsigned Reg,
                     const FlowSummary &Ahead);
  bool loopCalls(Loop *L);
  bool headerKeeps(Block &B, Loop *L, Value *V, unsigned Reg);
  bool arrivesInMemory(Block &B, Value *V);
  RegUnits loopEntryClobbers(Block &B, const RegUnits &Clobbers);
  std::tuple<int64_t, bool, unsigned>
  loopEntryPriority(const FlowCursor &NextUses, const RegUnits &Assigned,
                    Value *V);
  bool takesPendingHome(Block &B, Value *Argument, unsigned Reg,
                        const MapVector<Value *, RegUnits> &PendingLocations,
                        ArrayRef<Block *> Allocated, const FlowCursor &NextUses,
                        const RegUnits &AssignedUnits);
  MapVector<Value *, RegUnits> loopEntryLocations(Block &B,
                                                  ArrayRef<Value *> Entries,
                                                  const FlowCursor &NextUses);
  Value *entering(Value *V);
  bool readInBlock(Block &B, Value *V);
  LoopEntryBudget loopEntryBudgets(Block &B, ArrayRef<Value *> Entries);
  // RegAllocLoops.cpp
  std::optional<int> headerDemand(Block &B, const PressureBank &Bank);
  MapVector<Value *, RegUnits> loopEntryClaims(Block &B,
                                               ArrayRef<Value *> Entries,
                                               const FlowCursor &NextUses,
                                               ArrayRef<Block *> Allocated,
                                               bool ClobberedToo);
  RegUnits incomingUnits(Block &B, Value *V, ArrayRef<Block *> Allocated);
  unsigned incomingHome(Block &B, Value *V, ArrayRef<Block *> Allocated);
  const DenseMap<Value *, double> &dispatchReads(Block &B);
  bool rarelyReadAfterDispatch(Block &B, AllocState &State, Value *V);
  void placeLoopLiveIn(Block &B, AllocState &State, Value *V,
                       ArrayRef<Block *> Allocated, const FlowCursor &NextUses,
                       LoopEntryBudget &Budgets, const RegUnits &ReservedUnits,
                       const RegUnits &ClaimedUnits,
                       const RegUnits &ReservedHomes);
  bool slotServesLoop(AllocState &State, Value *V, Loop *L);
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
  unsigned exchangeDormantLiveIn(Block &B, AllocState &State,
                                 const FlowCursor &NextUses, Value *Argument,
                                 unsigned Class, const RegUnits &AssignedUnits,
                                 ArrayRef<Block *> Allocated);
  void yieldRegister(AllocState &State, Value *V);
  std::pair<RegUnits, SmallVector<FlowHint, 4>>
  carriedPreferences(Block &B, Value *Argument, ArrayRef<Block *> Allocated);
  double edgeWeight(BlockEdge &Edge);
  SmallVector<std::pair<unsigned, double>, 2> definedRegisters(Value *V);
  bool joinRegisterConflicts(Value *Argument, unsigned Reg);
  DenseMap<Value *, RegUnits> joinClaims(Block &B);
  bool isBackEdge(BlockEdge &Edge);
  SmallVector<std::pair<unsigned, double>, 2> headerRegisters(Value *Argument);
  SmallVector<FlowHint, 2> allocatedHeaderPreferences(Value *Argument,
                                                      bool Onward = false);
  unsigned argumentRegister(Block &B, Value *Argument,
                            const RegUnits &AssignedUnits,
                            ArrayRef<Block *> Allocated,
                            const RegUnits &ReservedUnits = RegUnits());
  bool rematerializedOnEveryEdge(Block &B, Value *Argument);
  bool storedOnSomeEdge(Block &B, Value *Argument, ArrayRef<Block *> Allocated);
  // RegAllocBlock.cpp
  Operation &foldReload(RegAllocState &S, OperandSet &LastUses, Operation &Op);
  void commuteReload(const Commutation &Swap, Operation &Op,
                     OperandSet &LastUses);
  Operation *foldOperandReload(RegAllocState &S, OperandSet &LastUses,
                               Operation &Op, unsigned Index);
  SmallVector<unsigned, 16> registersLivingOn(RegAllocState &S, Operation &Op,
                                              const OperandSet &LastUses);
  void allocateBlock(RegAllocState &S, Block &B);
  void seedState(RegAllocState &S, AllocState &Entry);
  Operation &afterDefinition(Value *V);
  struct StorePlace {
    Operation *At;
    double Weight;
    Value *V;
  };
  std::optional<StorePlace> dominatingTop(const DomTree &DT, Value *V,
                                          ArrayRef<SpillPoint> Needs);
  std::vector<SpillPoint> firstNeeds(const DomTree &DT,
                                     ArrayRef<SpillPoint> Needs);
  void emitDeferredSpills();
  bool pointAvailable(Value *V, const SpillPoint &Point);
  bool enteredFilled(Value *V, Block &B, ArrayRef<SpillPoint> Edges);
  AllocState snapshot(const RegAllocState &S);
  AllocState snapshot(const AllocState &S) { return S; }
  void foldAllocatedReloads();
  bool foldAllocatedConstants();
  void coalesceSpillSlots();
  void computeValueOrder();
  void simplifyBoundaryParameters();
  // RegAllocFinish.cpp
  void keepUnusedLoopValuesInMemory();
  DenseSet<Block *> hammockJoins();
  void recordJoinPreferences(Block &B, const DenseSet<Block *> &Joins);
  void coalesceHeaderRegisters(RegAllocState &S, Block &B);
};

} // namespace llvm::lindwurm

#endif
