//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The target-independent analyses and passes on MIR.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_PASSES_H
#define LLVM_CODEGEN_LINDWURM_PASSES_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include <functional>
#include <optional>

namespace llvm::lindwurm {

// Live values in an order that depends on the function alone.
using LiveValues = SetVector<Value *>;

// The values live at the boundaries of each block: SSA liveness, which looks
// at neither physical registers nor frame slots. An edge operand is read
// behind the terminator of its source. An arbitrary value is never live.
class Liveness {
  // The live-ins of the block numbered N are Values[Begin[2N]..Begin[2N+1]],
  // and the live-outs follow up to Begin[2N+2].
  std::vector<Value *> Values;
  std::vector<unsigned> Begin;
  // Per value, the boundaries it is live at, numbered as the lists above.
  std::vector<unsigned> BlocksOf;
  std::vector<unsigned> BlocksBegin;
  // Of the blocks made after the analysis.
  DenseMap<unsigned, std::pair<LiveValues, LiveValues>> Added;

  ArrayRef<Value *> get(unsigned Index) const {
    return ArrayRef<Value *>(Values).slice(Begin[Index],
                                           Begin[Index + 1] - Begin[Index]);
  }
  bool isKnown(const Block &B) const { return 2 * B.Number + 2 < Begin.size(); }
  bool isLive(const Block &B, const Value &V, bool Out) const;

public:
  explicit Liveness(const MIFunction &F);
  ArrayRef<Value *> getLiveIn(const Block &B) const {
    return isKnown(B) ? get(2 * B.Number)
                      : Added.find(B.Number)->second.first.getArrayRef();
  }
  ArrayRef<Value *> getLiveOut(const Block &B) const {
    return isKnown(B) ? get(2 * B.Number + 1)
                      : Added.find(B.Number)->second.second.getArrayRef();
  }
  bool isLiveIn(const Block &B, const Value &V) const {
    return isLive(B, V, /*Out=*/false);
  }
  bool isLiveOut(const Block &B, const Value &V) const {
    return isLive(B, V, /*Out=*/true);
  }
  // The numbers of the blocks V is live into.
  template <typename Fn> void forEachLiveIn(const Value &V, Fn Visit) const {
    if (V.Id + 1 < BlocksBegin.size())
      for (unsigned I = BlocksBegin[V.Id], E = BlocksBegin[V.Id + 1]; I != E;
           ++I)
        if (BlocksOf[I] % 2 == 0)
          Visit(BlocksOf[I] / 2);
  }
  // For a block made after the analysis.
  void set(const Block &B, LiveValues LiveIn, LiveValues LiveOut) {
    Added[B.Number] = {std::move(LiveIn), std::move(LiveOut)};
  }
};

// From the values live behind Op to those live in front of it.
void livenessStepBackward(const Operation &Op, LiveValues &Live);

// Instructions since Units were last written, on the path into Op where that
// is closest, counted in the final block order; Limit where it is Limit or
// more, and 1 for a write by the instruction right in front. A call writes
// its results but not the rest of what it clobbers. A register that an entry
// argument arrives in counts as written just before the first instruction.
// Operations without code are not counted.
unsigned distanceToLastWrite(const MIFunction &F, const Operation &Op,
                             const RegUnits &Units, unsigned Limit);

// Where Clearance says that an operation writes Reg only in part and wants
// Preferred instructions between the last write of Reg and itself, and the
// last write is closer on some path, have InsertBreak put an instruction in
// front that writes Reg without reading it. Breaks go in block order and count
// as writes for what follows. Returns how many.
unsigned breakFalseDependencies(
    MIFunction &F,
    function_ref<bool(Operation &Op, unsigned &Reg, unsigned &Preferred)>
        Clearance,
    function_ref<void(Operation &Op, unsigned Reg)> InsertBreak);

// What makes operations equal for common subexpression elimination: those
// with the same bytes are candidates for merging.
class CSEKey {
  SmallString<128> Bytes;

public:
  void add(uint64_t V) {
    Bytes.append(reinterpret_cast<const char *>(&V),
                 reinterpret_cast<const char *>(&V) + sizeof(V));
  }
  void addPointer(const void *P) { add(uint64_t(uintptr_t(P))); }
  void addString(StringRef S) {
    add(S.size());
    Bytes += S;
  }
  void addProperties(const Operation &Op);
  // The opcode, the properties and the constraints of the operands.
  void addOpcodeAndProperties(const Operation &Op);
  void clear() { Bytes.clear(); }
  StringRef str() const { return Bytes; }
};

class CSEPolicy {
public:
  virtual ~CSEPolicy();
  // Put into Key what Op is equal by; false keeps Op out.
  virtual bool getKey(const Operation &Op, CSEKey &Key) const = 0;
  // Make one operation stand for both, redirecting the uses of the other and
  // removing it; the survivor, or null to decline. Existing was seen first
  // and is in a block that dominates that of New, or in the same one; New may
  // survive only in the same one.
  virtual Operation *merge(Operation &Existing, Operation &New) = 0;
  // The value of which V holds the same bits because a move defines V, as far
  // as the types of both say; null for any other V.
  virtual Value *getMoved(const Value &V) const { return nullptr; }
};

// Equal opcodes, operand values and properties make equal operations; the one
// seen first stays. Terminators, kept and distinct operations stay out.
class StructuralCSE : public CSEPolicy {
public:
  bool getKey(const Operation &Op, CSEKey &Key) const override;
  Operation *merge(Operation &Existing, Operation &New) override;
};

// Let every use of a result of Op read that result of Replacement instead,
// and remove Op.
void replaceOperation(Operation &Op, Operation &Replacement);

// Merge the operations that Policy finds equal. Blocks are visited in
// Preorder, that of the dominator tree, and an operation merges only with an
// earlier one whose block dominates its own. Reconsider says whether a merge
// changed its survivor enough to offer it again to the operations of its key
// that Policy declined before.
void eliminateCommonSubexpressions(
    const DomTree &DT, ArrayRef<Block *> Preorder, CSEPolicy &Policy,
    function_ref<bool(Operation &Survivor)> Reconsider = nullptr);

// Put every operation that is free to move into the block that suits it:
// hoist each to the deepest definition among its operands, merge common
// subexpressions with Policy and the block arguments that then hold what
// another value holds, and sink each to the least frequent block that still
// dominates its uses. A constant gets a definition for each group of its uses
// that one definition above would not serve on every path. Operations that
// nothing reads are removed.
//
// Values in the registers of Unspillable cannot cross a block boundary.
// Reconsider names the operations that CSE offers again once a merge has
// moved them. LongLatency names the operations that, with what computes from
// them, stay above the last call before their use where frequencies tie.
void placeOperations(MIFunction &F, const RegUnits &Unspillable,
                     CSEPolicy &Policy,
                     function_ref<bool(const Operation &)> Reconsider,
                     function_ref<bool(const Operation &)> LongLatency);

// Disjoint whole registers that the same values compete for.
struct PressureBank {
  StringRef Name;
  std::vector<MCPhysReg> Registers;

  // The registers that share a unit with Units, one bit each.
  uint64_t mask(const RegisterTable &Regs, const RegUnits &Units) const;
  // The registers a value of this type, or an operand with this constraint,
  // may be in.
  uint64_t domain(const RegisterTable &Regs, const Constraint &C) const;

private:
  // The domain of each register class and register asked for; Registers stay
  // as they are once one is.
  mutable std::vector<std::optional<uint64_t>> ClassDomains, RegDomains;
};

struct ScheduleOptions {
  // Registers the allocator cannot save, such as a flags register: no value
  // of one may be live across a write of it or, but for AcrossEdges, into
  // another block.
  ArrayRef<MCPhysReg> Unspillable;
  // Registers the allocator does not assign, such as the stack pointer: their
  // values pass between blocks, but every read of one comes before the next
  // definition.
  ArrayRef<MCPhysReg> SingleRegisters;
  // Insert in front of Before a cheaper, repeatable computation of the
  // unspillable result of Original; null, with nothing changed, if there is
  // none.
  function_ref<Operation *(Operation &Original, Operation &Before)> Recompute;
  // Turn the producer of Result into one that can be repeated, in its place,
  // and redirect the uses of the old results; the new value of Result, or
  // null with nothing changed.
  function_ref<Value *(Value &Result)> Prepare;
  // Let an unspillable value stay live into the block whose only predecessor
  // defines it, where nothing writes the register in between.
  bool AcrossEdges = false;
  // If given, a reader of a loop-carried value that its next value depends on
  // already stays where the order puts it when reading it first would leave
  // more values waiting than a bank holds.
  ArrayRef<PressureBank> CarriedReaderBanks;
};

// Order the operations of each block of the placed F so that register
// pressure stays low, with unscheduled operations first and the terminator
// last, and repair the lifetimes of the unspillable registers. Return why
// one could not be repaired, where the target has no way to compute its value
// again; F is of no use then.
[[nodiscard]] std::string scheduleFunction(MIFunction &F,
                                           const ScheduleOptions &Options);

// Whether the target wants Second, which reads a result of First in its
// block, right behind First: a pair such as a comparison and a branch that
// the processor fuses.
using ShouldScheduleAdjacent =
    function_ref<bool(const Operation &First, const Operation &Second)>;
// Make First, the first operation of such a pair or a reader of the old value
// of a carried update, read the result of Mover in place of the value Mover
// computes it from, so that First can come behind Mover, where the target can
// express the same access that way. Returns what undoes it, or null with
// nothing changed.
using RebaseRead =
    function_ref<std::function<void()>(Operation &First, Operation &Mover)>;
// The pairs of operands of an operation that register allocation may swap.
using CanCommute =
    function_ref<void(const Operation &Op,
                      SmallVectorImpl<std::pair<unsigned, unsigned>> &Swaps)>;

// In the scheduled F, move the first operation of each pair that Policy
// requests down to the second where no instruction between them reads it and
// the register demand allows: a bank that fits may fill up, one beyond its
// capacity keeps its peak, and no loop edge gets a copy.
void scheduleAdjacent(MIFunction &F, ArrayRef<PressureBank> Banks,
                      ArrayRef<MCPhysReg> Unspillable,
                      ShouldScheduleAdjacent Policy,
                      RebaseRead Rebase = nullptr);

// Reorder the blocks of the scheduled, unallocated F where a bounded search
// finds an order that needs fewer spills, copies or saved registers without
// raising the peak demand of a bank above that of the given order and its
// capacity, and where Rebase saves a loop edge its copy. Policy, Commute and
// Rebase may be null.
void schedulePressure(MIFunction &F, ArrayRef<PressureBank> Banks,
                      ArrayRef<MCPhysReg> Unspillable,
                      ShouldScheduleAdjacent Policy, CanCommute Commute,
                      RebaseRead Rebase);

// Where the reader of the flags of a producer waits for a chain of operations
// that the producer does not depend on, the producer would issue behind the
// chain. Move each producer of one of Registers that has no other result in
// use and touches neither the flags nor memory up past what its first reader
// in the block depends on, with the operations right in front of it that only
// feed it. Pairs that Policy wants adjacent stay.
void hoistFlagProducers(MIFunction &F, ArrayRef<MCPhysReg> Registers,
                        ShouldScheduleAdjacent Policy);

// How a target copies a value from one register to another, and reloads one.
struct RegisterCopies {
  // Whether an operation does nothing but copy its operand to its result.
  function_ref<bool(const Operation &)> Is;
  // Copy a value into Reg in front of Before.
  function_ref<Value &(Operation &Before, Value &V, unsigned Reg)> Make;
  // Whether an operation does nothing but load a spill slot into a register.
  function_ref<bool(const Operation &)> IsReload;
};

// After allocation, move the instructions of each block that a conditional
// branch alone enters and that ends in a jump in front of that branch, where
// they read and write registers only, write none that the branch or the other
// successor needs, and the block runs at least a third as often as the other
// successor. Moves that cannot precede the producer of the flags stay out of
// its pair with the branch, if Policy wants them adjacent. A block stays where
// LLVM's passes behind would remove its jump anyway, or where the moves would
// widen what shrink-wrapping saves of CalleeSaved.
//
// Then, where the copies that a back edge makes stay in a block with a jump,
// have the loop take the values in the registers they are copied from and copy
// them at its top, if the other edges into the loop run less often.
void hoistEdgeMoves(MIFunction &F, ShouldScheduleAdjacent Policy,
                    const RegUnits &CalleeSaved, const RegisterCopies &Copying);

// Abort unless no write of one of Registers falls into the live range of one
// of its values, and no value lives into another block but as AcrossEdges
// allows.
void checkUnspillableLifetimes(const MIFunction &F,
                               ArrayRef<MCPhysReg> Registers, bool AcrossEdges);

// Check the invariants of MIR that hold at every stage. Returns the first
// violation, or an empty string.
std::string verifyFunction(const MIFunction &F);

// Whether Op stays whoever reads its results: a terminator, a kept, unscheduled
// or clobbering operation, one without results, and whatever takes part in the
// state chain.
bool hasEffect(const Operation &Op);

// Remove the operations and block arguments that nothing with an effect
// needs, on scheduled or unscheduled MIR, before or after allocation; whether
// any went.
bool removeDeadCode(MIFunction &F);

// The block arguments that hold what another value holds wherever they are
// read, each with that value, its leader. The arguments of a block that Skip
// names keep to themselves. An edge that passes a value that GetMoved, as
// CSEPolicy::getMoved(), traces to another counts as passing that one. With
// AnyBits, those of different subregisters may be equal as well, in the bits
// that all of the equal ones and the values passed to them have.
std::vector<std::pair<Value *, Value *>>
equalArguments(MIFunction &F, function_ref<Value *(const Value &)> GetMoved,
               function_ref<bool(const Block &)> Skip = nullptr,
               bool AnyBits = false);

// A copy of V in front of Before for a register of Class, or of the class of
// V with NoClass.
using MakeCopy =
    function_ref<Value &(Operation &Before, Value &V, unsigned Class)>;
// The class whose registers a copy of V may be in; NoClass if it has none.
using CopyRegisterClass = function_ref<unsigned(const Value &V)>;

// Whether every register that V may get is one of Class.
bool fitsClass(const RegisterTable &Regs, const Value &V, unsigned Class);

// Before allocation, give each value that an operand reads in a smaller class
// than its own that class, or the operand a copy in it: the allocator keeps a
// value in its own class and has no copy for an operand. Only classes within
// the one a value is copied in count. Narrowing needs MinRegisters allocatable
// registers in the class; an entry argument, a value that lives beyond its
// block and one during whose life the narrowed values of the block fill the
// class take the copy.
void constrainOperandClasses(MIFunction &F, MakeCopy Copy,
                             CopyRegisterClass CopyClass,
                             const RegUnits &Unallocatable,
                             unsigned MinRegisters);

} // namespace llvm::lindwurm

#endif
