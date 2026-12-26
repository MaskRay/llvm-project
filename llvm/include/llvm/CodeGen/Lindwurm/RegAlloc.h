//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What register allocation of a scheduled function looks ahead with: for each
// value at each point, how far its next use is, which registers its later
// uses want and which are overwritten on the way. The lookahead is built
// before allocation changes the function and is asked by the original
// operations, so that what allocation inserts does not move its positions.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_REGALLOC_H
#define LLVM_CODEGEN_LINDWURM_REGALLOC_H

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include <deque>

namespace llvm::lindwurm {

// A register a later use wants a value in, how far that use is and how often
// it runs.
struct FlowHint {
  unsigned Reg;
  int64_t Distance;
  double Weight;
  bool operator==(const FlowHint &RHS) const {
    return Reg == RHS.Reg && Distance == RHS.Distance && Weight == RHS.Weight;
  }
};

// Hints at positions of a block, read as distances from a place in it: at most
// one per register, in the order of the registers' names.
class FlowHints {
  const FlowHint *Data = nullptr;
  unsigned Size = 0;
  int64_t Shift = 0;

public:
  class iterator {
    const FlowHint *H;
    int64_t Shift;

  public:
    using iterator_category = std::input_iterator_tag;
    using value_type = FlowHint;
    using difference_type = ptrdiff_t;
    using pointer = const FlowHint *;
    using reference = FlowHint;
    iterator(const FlowHint *H, int64_t Shift) : H(H), Shift(Shift) {}
    inline FlowHint operator*() const;
    iterator &operator++() {
      ++H;
      return *this;
    }
    iterator operator++(int) { return iterator(H++, Shift); }
    bool operator==(const iterator &RHS) const { return H == RHS.H; }
    bool operator!=(const iterator &RHS) const { return H != RHS.H; }
  };
  FlowHints() = default;
  FlowHints(const FlowHint *Data, unsigned Size, int64_t Shift)
      : Data(Data), Size(Size), Shift(Shift) {}
  iterator begin() const { return iterator(Data, Shift); }
  iterator end() const { return iterator(Data + Size, Shift); }
  bool empty() const { return Size == 0; }
  unsigned size() const { return Size; }
  // The same hints from a place N positions further up.
  FlowHints shifted(int64_t N) const {
    return FlowHints(Data, Size, Shift + N);
  }
  bool operator==(const FlowHints &RHS) const {
    return Size == RHS.Size && ((Data == RHS.Data && Shift == RHS.Shift) ||
                                std::equal(begin(), end(), RHS.begin()));
  }
};

// What lies ahead of a value. Distances count four positions an instruction:
// the conflicts of its fixed inputs, its reads, its writes, its definitions.
// The sets belong to the FlowInfo.
struct FlowSummary {
  static constexpr int64_t Never = int64_t(4) << 30;
  // To the next read by an instruction, and to the next edge that passes the
  // value to a block argument.
  int64_t NextUse;
  int64_t Transfer;
  // How often the hottest next use runs.
  double UseWeight;
  // The units written during this life in a register, on some path.
  const RegUnits &MayClobber;
  // The same, continued through block arguments: a preference only.
  const RegUnits &AffinityClobbers;
  // The units written in this block before the next use.
  const RegUnits &LocalBeforeUse;
  FlowHints Hints;

  // The distance in instructions.
  int64_t getDistance() const { return NextUse / 4; }
};

inline FlowHint FlowHints::iterator::operator*() const {
  return {H->Reg, std::min(H->Distance + Shift, FlowSummary::Never), H->Weight};
}

// The lookahead of a whole function. Within a block it is kept by position
// instead of distance, so that what lies ahead of a value changes at the
// events of that value only: where it is read or defined, or where units it
// could be in are written. Sets of units are shared by number.
class FlowInfo {
public:
  // What leaving a loop adds to a distance, in instructions.
  static constexpr int64_t LoopExitPenalty = int64_t(1) << 20;

private:
  // Sets of register units, each once, numbered from 0, the empty one.
  class UnitSets {
    struct Info : DenseMapInfo<RegUnits> {
      static unsigned getHashValue(const RegUnits &Units) {
        return hash_combine_range(Units.Words,
                                  Units.Words + RegUnits::NumWords);
      }
      static bool isEqual(const RegUnits &A, const RegUnits &B) {
        return A == B;
      }
    };
    std::deque<RegUnits> Sets;
    DenseMap<RegUnits, unsigned, Info> Numbers;
    DenseMap<std::pair<unsigned, unsigned>, unsigned> Unions;

  public:
    UnitSets() : Sets(1) { Numbers[RegUnits()] = 0; }
    const RegUnits &operator[](unsigned Number) const { return Sets[Number]; }
    unsigned get(const RegUnits &Units);
    unsigned unite(unsigned A, unsigned B);
  };

  // What lies ahead of a value from some place in a block, by the positions of
  // that block and the numbers of the sets.
  struct Ahead {
    int64_t NextUse = FlowSummary::Never;
    int64_t Transfer = FlowSummary::Never;
    double UseWeight = 0;
    FlowHints Hints;
    unsigned MayClobber = 0;
    unsigned Affinity = 0;
    unsigned Local = 0;
  };
  struct Event {
    enum KindTy : uint8_t { Define, Use, Clobber };
    unsigned Slot;
    int32_t Position;
    KindTy Kind;
    // The set that a clobber writes.
    unsigned Units;
    // The register a read needs the value in, 0 for none.
    unsigned Fixed;
    // The slot of the result a read is tied to, or -1.
    int Tied;
  };
  // A value in a block that it lives in.
  static constexpr int NotPending = -2;
  struct Slot {
    const Value *V;
    // At the end of the block. Reached says whether an edge leads on.
    Ahead Exit;
    bool Reached = false;
    bool Defined = false;
    // What the block does to the value: its first read, the union of what is
    // written during its life, and whether the hints change on the way.
    bool ChangesHints = false;
    int32_t FirstUse = -1;
    unsigned Clobbered = 0;
    // The value whose operand is tied to this one, or -1.
    int TiedSource = -1;
    // The next slot to look at in the block, while this one is to be.
    int NextPending = NotPending;
    // The hints at the definition.
    FlowHints AtDefinition;
    // Its events, last first, in EventLists.
    unsigned EventsBegin = 0, EventsEnd = 0;
    // What is ahead in front of each event, in ascending order, in Records.
    unsigned RecordsBegin = 0, RecordsEnd = 0;
  };
  struct Record {
    int64_t Position;
    Ahead A;
  };
  struct BlockInfo {
    const Block *B = nullptr;
    int64_t End = 0;
    unsigned SlotsBegin = 0, SlotsEnd = 0;
    unsigned EventsBegin = 0, EventsEnd = 0;
  };

  const RegisterTable &Regs;
  const LoopTree &Loops;
  const BlockFrequencies &Frequencies;
  UnitSets Sets;
  BumpPtrAllocator HintAlloc;
  // The units of the registers each value may be in; null for none.
  IdMap<const RegUnits *> Domains;
  IdMap<int32_t> Positions;
  // By block number.
  std::vector<BlockInfo> Blocks;
  std::vector<Slot> Slots;
  std::vector<Event> Events;
  // Per block, the events of each of its slots together.
  std::vector<unsigned> EventLists;
  std::vector<Record> Records;
  // The slots of each value, in the order in which the blocks were collected.
  struct SlotRef {
    unsigned Block;
    unsigned Slot;
  };
  std::vector<SlotRef> SlotRefs;
  std::vector<unsigned> SlotRefsBegin;

  class Collector;
  FlowHints mergeHints(FlowHints A, FlowHints B);
  FlowHints mergeHint(FlowHints Hints, FlowHint New);
  FlowHints dropHints(FlowHints Hints, unsigned Units);
  void solve(ArrayRef<Block *> ReversePostOrder);
  Ahead front(Slot &S, double Weight, int &Source);
  bool mergeExit(Slot &S, const Ahead &A);
  void propagate(const Block &B, const Value &V, const Ahead &Front,
                 function_ref<void(unsigned Block, unsigned Slot)> Changed);
  void record(const BlockInfo &Info);
  int findSlot(const Block &B, const Value &V) const;
  int64_t getPenalty(const Block &Source, const Block &Target) const;
  FlowSummary summarize(const Ahead &A, int64_t Position) const;
  void printSummary(raw_ostream &OS, const FlowSummary &S) const;

public:
  // CopyClass says which registers a copy of a value in a fixed register may
  // use: the value has to see the clobbers of all of them.
  FlowInfo(const MIFunction &F, const Liveness &Live, const CFGInfo &CFG,
           function_ref<unsigned(const Value &)> CopyClass);
  // The frequency of a block, bounded, as the weight of what runs in it.
  double getWeight(const Block &B) const;
  double getFrequency(const Block &B) const { return Frequencies.get(B); }
  // Where the operation was when the lookahead was built; -1 for a later one.
  int64_t getPosition(const Operation &Op) const {
    return Positions.lookup(&Op);
  }
  int64_t getEnd(const Block &B) const { return Blocks[B.Number].End; }
  // From Position in B on.
  FlowSummary lookahead(const Block &B, int64_t Position, const Value &V) const;
  void print(raw_ostream &OS, const MIFunction &F, const Liveness &Live) const;
};

// A place in a block to look ahead from. It moves by the operations the
// function had when the lookahead was built.
class FlowCursor {
  const FlowInfo *Flow;
  const Block *B;
  int64_t Position = 0;

public:
  FlowCursor(const FlowInfo &Flow, const Block &B) : Flow(&Flow), B(&B) {}
  void move(const Operation &Op) {
    if (int64_t New = Flow->getPosition(Op); New >= 0)
      Position = New;
  }
  // Go from the operation moved to past its reads, to its clobbers.
  void passReads() { Position += 2; }
  FlowSummary lookahead(const Value &V) const {
    return Flow->lookahead(*B, Position, V);
  }
  // Positions from here to the end of the block.
  int64_t getDistanceToEnd() const { return Flow->getEnd(*B) - Position; }
  const Block &getBlock() const { return *B; }
};

// One swap of two operands that an operation allows.
struct Commutation {
  unsigned Index0, Index1;
  // Swapping the operands is all it takes: doing it twice restores the
  // operation.
  bool Plain = true;
  bool operator==(const Commutation &RHS) const {
    return Index0 == RHS.Index0 && Index1 == RHS.Index1;
  }
};

// What an operation that allocation inserted does with values: moves between
// registers, a store into a slot or a load from one.
struct ValueTransfer {
  enum KindTy : uint8_t { Move, SlotStore, SlotConstant, SlotLoad };
  KindTy Kind = Move;
  // The low bits moved, 0 for all.
  unsigned Bits = 0;
  StackObject *Slot = nullptr;
  // Operand and result of each move; for a store only the operand, for a load
  // only the result, in the first entry.
  SmallVector<std::pair<unsigned, unsigned>, 2> Moves;
  uint64_t Constant = 0;
};

// What register allocation asks of a target. The operations a hook makes go
// in front of the one it is given.
// What a load from constant memory reads: a symbol or the incoming slot of an
// argument, the offset and the bytes, 0 for a slot.
struct ConstantKey {
  StringRef Symbol;
  const StackObject *Slot = nullptr;
  int64_t Offset = 0;
  unsigned Size = 0;
  bool operator<(const ConstantKey &RHS) const {
    return std::tie(Symbol, Slot, Offset, Size) <
           std::tie(RHS.Symbol, RHS.Slot, RHS.Offset, RHS.Size);
  }
};

// Where an operation that replaced another reads an operand of that one: its
// own operand Index, the low Bits bits (0 for all) of a spill slot, constant
// memory, or nowhere.
struct OperandSource {
  enum KindTy : uint8_t { None, Operand, SlotRead, ConstantRead };
  KindTy Kind = None;
  unsigned Index = 0;
  unsigned Bits = 0;
  StackObject *Slot = nullptr;
  ConstantKey Key;
};

class RegAllocTarget {
public:
  virtual ~RegAllocTarget();

  // The units of the registers that are never allocated, and those among
  // them that the function still has values in, such as the stack pointer.
  RegUnits Unallocatable;
  SmallVector<unsigned, 2> UnallocatableModeled;
  // Banks to measure the demand of a loop in.
  std::vector<PressureBank> PressureBanks;
  // Per class, a subclass whose registers are cheaper to use and how many of
  // them to keep free for the values that need them.
  DenseMap<unsigned, std::pair<unsigned, unsigned>> CheaperRegisters;
  // How many callee-saved registers of a bank one instruction saves.
  unsigned CallerValuesPerSave = 1;
  // Where each callee-saved register can only share its save with a certain
  // one, or is saved along with that anyway, the other register of the pair.
  DenseMap<unsigned, unsigned> SavedTogether;
  // What a copy between registers costs, in loads from the stack.
  double CopyCost = 1.0;
  // Whether a value that lives across a call may take a register from a value
  // of the caller where it is defined, rather than by a copy at the call. That
  // saves the copy, but the register is also saved on the way to no call.
  bool DefineInCallerRegisters = false;
  // Whether to split the values that live through a loop unread at its
  // header.
  bool CarryLoopInvariants = true;

  // A copy of V for a register of Class, or of the class of V with NoClass.
  virtual Value &makeCopy(Operation &Before, Value &V, unsigned Class) = 0;
  // Recreate the rematerializable V without writing the other results of its
  // definition.
  virtual Value &rematerialize(Operation &Before, Value &V) = 0;
  // The swaps Op allows, the most natural first.
  virtual void getCommutations(const Operation &Op,
                               SmallVectorImpl<Commutation> &Swaps) {}
  // Swap the two operands, with what the instruction needs changed for it.
  virtual void commute(Operation &Op, const Commutation &Swap);
  virtual StackObject &makeSpillSlot(const Value &V) = 0;
  // Store V into Slot; the state the store defines.
  virtual Value &spill(Operation &Before, Value &V, StackObject &Slot) = 0;
  virtual Value &reload(Operation &Before, StackObject &Slot) = 0;
  // Store the rematerializable V without a register, as an immediate; false
  // and no change where there is no such store.
  virtual bool spillConstant(Operation &Before, Value &V, StackObject &Slot) {
    return false;
  }
  // Exchange the registers of two values: First comes out in the register of
  // Second and the other way round, as new values in that order. False where
  // there is no swap for them.
  virtual bool swap(Operation &Before, Value &First, Value &Second,
                    std::pair<Value *, Value *> &Swapped) {
    return false;
  }
  // Read operand Index of Op from Slot instead of a register: the memory
  // form, which has replaced Op, with the new index of each other operand in
  // Moved; null and no change where there is none. Dying are the operands
  // whose values Op reads last, LivingOn the registers that hold a value
  // beyond it, which a memory form must not overwrite.
  virtual Operation *foldReload(Operation &Op, unsigned Index,
                                StackObject &Slot, ArrayRef<unsigned> Dying,
                                ArrayRef<unsigned> LivingOn,
                                DenseMap<unsigned, unsigned> &Moved) {
    return nullptr;
  }
  // Whether foldReload() has a memory form, without building it.
  virtual bool foldsReload(const Operation &Op, unsigned Index) {
    return false;
  }
  // As foldReload(), reading from where the definition of the
  // rematerializable Constant reads it, such as the constant pool.
  virtual Operation *foldConstant(Operation &Op, unsigned Index,
                                  Value &Constant,
                                  DenseMap<unsigned, unsigned> &Moved) {
    return nullptr;
  }
  virtual bool isConstantPoolLoad(const Operation &Op) { return false; }
  // What an operation that the hooks above inserted does with values; false
  // for any other.
  virtual bool classify(const Operation &Op, ValueTransfer &Transfer) {
    return false;
  }
  // The registers a copy of V may use; NoClass if it cannot be copied. A
  // value in a fixed register is not bound to it.
  virtual unsigned getCopyClass(const Value &V) { return NoClass; }
  // The class of all registers that a copy of V can be in, whatever its readers
  // ask for; NoClass as above.
  virtual unsigned getWidestCopyClass(const Value &V) {
    return getCopyClass(V);
  }
  // What recreating the rematerializable V costs; a copy that the processor
  // executes costs 1.
  virtual double getRecreationCost(const Value &V) { return 1.0; }
  // A wider class than its opcode declares that the definition of a new
  // value can write in another encoding; NoClass if there is none.
  virtual unsigned getWiderResult(const Value &V) { return NoClass; }
  // The class that the opcode defining V declares for it.
  virtual unsigned getWrittenClass(const Value &V) = 0;
  // The type of a value that allocation adds to hold V in Class: of the same
  // bits, if V is only a subregister.
  virtual Constraint getStandInType(const Value &V, unsigned Class);

  // What ValueFlowCheck asks beyond classify() and getCommutations().
  // Where Op, which took the results of an operation named Original, such as
  // a memory form reading a spill slot, may read each operand of that one:
  // one list per possibility.
  virtual void
  getReplacementOperands(const OperationName &Original, const Operation &Op,
                         std::vector<std::vector<OperandSource>> &Mappings) {}
  // The other opcodes whose register results an inserted Op recreates.
  virtual void getRecreated(const Operation &Op,
                            SmallVectorImpl<const OperationName *> &Names) {}
  // How many low bits of its register V is, and how many operand Index of
  // Op reads; 0 for all of them.
  virtual unsigned getValueBits(const Value &V) { return 0; }
  // How many of them a move, spill or reload has to carry for the register of V
  // to be as it was, whether they are bits of V or not; where V is no
  // subregister, for the bits of V to be. 0 for all.
  virtual unsigned getMovedBits(const Value &V) { return getValueBits(V); }
  virtual unsigned getOperandBits(const Operation &Op, unsigned Index) {
    return 0;
  }
  // What Op, without register operands, loads whole from constant memory.
  virtual bool getConstantRead(const Operation &Op, ConstantKey &Key) {
    return false;
  }
  // The whole register that Op, without register operands, sets to an
  // integer, as an unsigned number.
  virtual bool getRegisterConstant(const Operation &Op, uint64_t &Constant) {
    return false;
  }
};

// Proves that allocation kept the value flow of a function: that every
// register operand and every argument of a block still receives the value it
// referred to, however it travelled through copies, exchanges, spill slots,
// rematerializations and added or removed block arguments. It reads only the
// function, so it checks any allocator that keeps the identity of the
// operations, blocks and edges it found. Register assignments and lifetimes
// are the verifier's.
class ValueFlowCheck {
public:
  struct Snapshot;

private:
  MIFunction &F;
  RegAllocTarget &Target;
  std::unique_ptr<Snapshot> Before;

public:
  // Record the value flow of F; call before allocation.
  ValueFlowCheck(MIFunction &F, RegAllocTarget &Target);
  ~ValueFlowCheck();
  // One message per read that finds another value; call after allocation.
  // Values are named as F printed before allocation, added ones as it prints
  // now, with a prime.
  std::vector<std::string> check();
};

// Have the entry of F take, and its exit take back, the caller's value of each
// of Registers that is not an argument or a result, so that allocation knows
// what it costs to use one.
void addCallerValues(MIFunction &F, ArrayRef<MCPhysReg> Registers);
// Copy V, allocated, into Reg in front of Before.
using CopyIntoRegister =
    function_ref<Value &(Operation &Before, Value &V, unsigned Reg)>;
// Take out of the allocated F the caller's values, which are the arguments of
// the entry from NumArguments on, with the code that keeps them. False if
// something else reads one, which is not to happen.
bool removeCallerValues(MIFunction &F, unsigned NumArguments,
                        RegAllocTarget &Target, CopyIntoRegister Copy);

// Give every register value of the scheduled F a register, with the copies,
// spills and reloads that takes. Critical edges have to be split and the
// lives of unspillable values repaired.
void allocateRegisters(MIFunction &F, const CFGInfo &CFG,
                       RegAllocTarget &Target);

} // namespace llvm::lindwurm

#endif
