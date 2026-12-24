//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// x86-64 for the SSA machine IR of llvm/CodeGen/Lindwurm: its opcodes, derived
// from MCInstrInfo, and its passes.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_X86_LINDWURM_X86LINDWURM_H
#define LLVM_LIB_TARGET_X86_LINDWURM_X86LINDWURM_H

#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/Error.h"

namespace llvm::lindwurm {

class X86Target : public Target {
  struct Implementation;
  std::unique_ptr<Implementation> Impl;
  explicit X86Target(std::unique_ptr<Implementation> Impl);

public:
  static Expected<std::unique_ptr<X86Target>> create();
  ~X86Target() override;

  const RegisterTable &getRegisters() const override;
  const OperationName *lookupOperation(StringRef Name) const override;
  StringRef getConditionCodeName(unsigned CC) const override;
  bool lookupConditionCode(StringRef Name, unsigned &CC) const override;
  std::string finishOperation(Operation &Op) const override;

  const MCInstrInfo &getMCInstrInfo() const;
  // The operation of an LLVM opcode; null if MIR does not model it.
  const OperationName *getOperation(unsigned MCOpcode) const;
  // The subtarget that a function's `attributes` entry selects, made once.
  const MCSubtargetInfo &getSubtargetInfo(StringRef FunctionAttributes) const;

  // Whether RBP keeps the caller's value or a frame record in F, and so stays
  // out of allocation, by its "frame-pointer" attribute: always with a
  // dynamic stack or a read of the frame address, and for the kinds that keep
  // a record only in functions that call out, by whether F does.
  bool reservesFramePointer(const MIFunction &F) const;

  // For comparing the tables with another implementation's.
  void dumpOperations(raw_ostream &OS) const;
  void dumpReloadFolds(raw_ostream &OS) const;
  void dumpEvexForms(raw_ostream &OS) const;
};

// Condition codes: the low four bits are the condition an instruction
// encodes. Float marks one on the flags of a floating-point comparison, and
// with FloatParity it also tests the parity flag.
namespace X86Cond {
enum : unsigned {
  Overflow = 0x0,
  NotOverflow = 0x1,
  Below = 0x2,
  AboveEqual = 0x3,
  Equal = 0x4,
  NotEqual = 0x5,
  BelowEqual = 0x6,
  Above = 0x7,
  Sign = 0x8,
  NotSign = 0x9,
  Parity = 0xA,
  NotParity = 0xB,
  Less = 0xC,
  GreaterEqual = 0xD,
  LessEqual = 0xE,
  Greater = 0xF,
  Negated = 0x1,
  Float = 0x10,
  FloatParity = 0x20,
};
} // namespace X86Cond

// The condition that a branch, conditional move or SETcc tests, or null if Op
// tests none.
unsigned *getTestedCondition(Operation &Op);

// A detached operation of an LLVM opcode with all its results. Its register
// sources read Sources, in the order of its operands; State is the state it
// reads, if it reads one; Mode with Base and Index is its address, if it has
// one. Immediates and conditions are left to the caller.
Operation &buildX86Operation(const X86Target &Tgt, MIFunction &F,
                             unsigned Opcode, ArrayRef<Value *> Sources,
                             Value *State = nullptr,
                             const AddressMode *Mode = nullptr,
                             Value *Base = nullptr, Value *Index = nullptr);

// The type of a result that an opcode declares, as the register model has
// it: 8, 16 and 32-bit registers are subregisters of 64-bit ones, and scalar
// floating-point values are in XMM registers.
Constraint makeX86ResultConstraint(const OperandSpec &Spec);
// The same for a register that an opcode reads.
Constraint makeX86OperandConstraint(const OperandSpec &Spec);

// The EVEX opcode of the same instruction as the VEX opcode Name, with the same
// operands, if the subtarget has it; null if there is none. Needs AVX-512 F
// and VL.
const OperationName *getX86EvexForm(const X86Target &Tgt,
                                    const OperationName &Name,
                                    const MCSubtargetInfo &STI);

// Break the dependency of an instruction on the last value of a register that
// it writes only in part, or reads without needing it, where that value was
// written recently: zero the register in front, or read another one. Runs
// last before emission.
void breakFalseDependencies(MIFunction &F, const X86Target &Tgt);

// Put each operation into the block that suits it and merge common
// subexpressions; see placeOperations() of Passes.h.
void placeOperations(MIFunction &F, const X86Target &Tgt);

// The pairs of operands of Op that register allocation may swap, by changing
// what the instruction needs changed with them, the most natural first.
void getX86Commutations(const Operation &Op,
                        SmallVectorImpl<std::pair<unsigned, unsigned>> &Swaps);

// Whether an instruction with a tied source computes the same with its two
// register sources swapped and nothing else changed.
bool isX86TiedCommutative(const OperationName &Name);
// Have every reader of Flags test the condition for swapped operands, or with
// Apply false only tell whether all of them can.
bool swapX86ConditionsOfReaders(Value &Flags, bool Apply = true);

// Whether swapping the two operands of Op is all that commuting them takes.
bool isPlainX86Commutation(const Operation &Op, unsigned Index0,
                           unsigned Index1);
// Change what swapping the operands Index0 and Index1 of Op, one of the pairs
// of getX86Commutations(), needs changed with them: the condition of a
// conditional move, those that the readers of a comparison test, the opcode of
// a multiply-add or of a MOVSD, the mask of a blend.
void adjustX86Commutation(const X86Target &Tgt, const MCSubtargetInfo &STI,
                          Operation &Op, unsigned Index0, unsigned Index1);

// Order the operations of each block: the order of the normal scheduler,
// then, unless Kind says otherwise, an order found by register demand, with
// the pairs the processor fuses kept adjacent. Return why the flags could
// not be kept for a reader, if so; F is of no use then.
enum class X86ScheduleKind { Normal, Current, Pressure };
[[nodiscard]] std::string
scheduleOperations(MIFunction &F, const X86Target &Tgt,
                   X86ScheduleKind Kind = X86ScheduleKind::Pressure);

// Whether V is what an instruction wrote as 32 bits, which cleared the rest of
// its register. A block argument, the result of a call, or a value that is
// only read as 32 bits need not have.
bool clearsX86UpperHalf(const Value &V);

// Whether Op does nothing but copy a general purpose or vector register, as
// allocation makes such copies. A 32-bit move that clears the upper half for a
// reader does more.
bool isX86RegisterCopy(const Operation &Op);
// Copy V, allocated, into Reg in front of Before.
Value &makeX86RegisterCopy(MIFunction &F, const X86Target &Tgt,
                           Operation &Before, Value &V, unsigned Reg);

// Split a commutative instruction that reads memory, where the register source
// it overwrites is read again, into a load and the instruction on registers
// with its sources swapped. The load takes the place of a copy of the source.
void unfoldX86TiedReads(MIFunction &F, const X86Target &Tgt);

// Give each edge that leaves a block with several successors and enters one
// with several predecessors a block of its own, for the moves of the edge.
void splitX86CriticalEdges(MIFunction &F, const X86Target &Tgt);

// hoistEdgeMoves() with the pairs the processor fuses kept adjacent.
void hoistX86EdgeMoves(MIFunction &F, const X86Target &Tgt);

// What comes before register allocation proper: incoming edges in the order
// of their sources, the classes with xmm16 to xmm31 where AVX-512 has them,
// each value in the class its readers accept, block arguments that are read
// only as 32 bits made narrow, and copies for operands of a smaller class.
void prepareX86Allocation(MIFunction &F, const X86Target &Tgt);
// Prepare F for allocation and print the liveness and the lookahead that
// allocation then starts from, for comparing with another implementation's.
void dumpX86AllocationFlow(MIFunction &F, const X86Target &Tgt,
                           raw_ostream &OS);

// Insert in front of Before an instruction that sets the flags Op sets, as far
// as their readers look at them, and is cheaper than Op or can be repeated
// where Op cannot; null if there is none.
Operation *recomputeX86Flags(const X86Target &Tgt, Operation &Op,
                             Operation &Before);
// Turn the producer of Flags, which cannot be repeated as it is, into
// instructions in its place of which the one that sets the flags can; the new
// flags, which all readers then read, or null with nothing changed.
Value *prepareX86FlagRematerialization(const X86Target &Tgt, Value &Flags);

// Make each block argument of at most 32 bits whose register is known to
// hold its sign beyond bit 31 a value of the whole register: its readers take
// all of it, and a 32-bit copy, store or reload would clear the upper half.
void widenSignExtendedX86Arguments(MIFunction &F);
// Print what is known of the bits above each register value of F, for
// comparing with another implementation's.
void dumpX86Extensions(MIFunction &F, raw_ostream &OS);

// Give every register value of F a register: prepareX86Allocation(), the
// allocation itself, and the VEX and EVEX forms of what it inserted.
void allocateX86Registers(MIFunction &F, const X86Target &Tgt);

// Have the entry of F take, and its exit take back, the caller's value of each
// general purpose register of the null-terminated list CalleeSaved that is not
// an argument or a result, so that allocation knows what it costs to use one.
void addX86CallerValues(MIFunction &F, const X86Target &Tgt,
                        const MCPhysReg *CalleeSaved);
// Take out of the allocated F the caller's values, which are the arguments of
// the entry from NumArguments on, with the code that keeps them. False if
// something else reads one, which is not to happen.
bool removeX86CallerValues(MIFunction &F, const X86Target &Tgt,
                           unsigned NumArguments);

// Let spill slots of the allocated F share memory where they are not live at
// the same time.
void shareX86SpillSlots(MIFunction &F);

// The ValueFlowCheck of allocateX86Registers(): construct it before, and ask
// after for the reads that no longer find their value.
class X86ValueFlowCheck {
  struct Impl;
  std::unique_ptr<Impl> State;

public:
  X86ValueFlowCheck(MIFunction &F, const X86Target &Tgt);
  ~X86ValueFlowCheck();
  std::vector<std::string> check();
};

// Read operand Index of Op at Address, in State, instead of from a register:
// put the memory form in the place of Op and return it, or null with nothing
// changed if there is none that reads the value alone and whole. A register
// tested against itself becomes a comparison of memory with zero. The
// register results keep their identity. Moved gets the new index of each
// other register operand.
Operation *foldX86Operand(const X86Target &Tgt, Operation &Op, unsigned Index,
                          const ConstantAddress &Address, Value &State,
                          DenseMap<unsigned, unsigned> *Moved = nullptr);
// Whether foldX86Operand() has a form that reads operand Index of Op from a
// stack slot, also an integer comparison with its operands swapped.
bool foldsX86Reload(const X86Target &Tgt, const Operation &Op, unsigned Index);
// Whether a memory form of Name reads 64 bits in place of a register.
bool foldsX86WholeRegister(const X86Target &Tgt, const OperationName &Name);
// As foldX86Operand(), reading what the definition of Constant loads: an
// entry of the constant pool, where the form reads exactly it, or an argument
// in its incoming stack slot, where the form reads no more.
Operation *foldX86Constant(const X86Target &Tgt, Operation &Op, unsigned Index,
                           const Value &Constant,
                           DenseMap<unsigned, unsigned> &Moved);
// Whether Op is a whole load of an entry of the constant pool.
bool isX86ConstantPoolLoad(const Operation &Op);
// Make the address computation Op, the sum of two registers of which operand
// Index is read at Address instead, an addition of memory to the other
// register, which Dying has to name; null with nothing changed where it is
// none, or the flags live on across it.
Operation *foldX86Lea(const X86Target &Tgt, Operation &Op, unsigned Index,
                      const ConstantAddress &Address, Value &State,
                      ArrayRef<unsigned> Dying, bool FlagsLiveOn,
                      DenseMap<unsigned, unsigned> &Moved);
// Have Op, a trap that keeps the caller's values of the callee-saved registers
// alive, read Slot in place of its operand Index, which then reads nothing.
Operation &foldX86Trap(Operation &Op, unsigned Index, StackObject &Slot,
                       DenseMap<unsigned, unsigned> &Moved);

// A comparison of two integer registers.
bool isX86IntegerComparison(unsigned Opcode);
// The spill slot that the memory operand of Op addresses, if it is nothing
// else; null for an incoming slot of an argument, which nothing stores to.
StackObject *getX86SpillSlot(const Operation &Op);
// For ValueFlowCheck: what Op, a whole load from the constant pool or of an
// argument from its incoming slot, reads.
bool getX86ConstantRead(const Operation &Op, ConstantKey &Key);
// For ValueFlowCheck: where Op, which a fold made of an operation named
// Original, reads each operand of that one, one list per possibility.
void getX86ReplacementOperands(
    const X86Target &Tgt, const OperationName &Original, const Operation &Op,
    std::vector<std::vector<OperandSource>> &Mappings);

// Read a constant from the pool in the instruction that uses it where that is
// its only use and in its block, and a scalar one in all its readers in loops
// that clobber every XMM register.
void foldConstantLoads(MIFunction &F, const X86Target &Tgt);
// Read memory in the integer comparison that is the only reader of a load in
// its block.
void foldComparedLoads(MIFunction &F, const X86Target &Tgt);

} // namespace llvm::lindwurm

#endif
