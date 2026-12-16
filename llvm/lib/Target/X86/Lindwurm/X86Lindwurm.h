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

#include "llvm/CodeGen/Lindwurm/MIR.h"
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
  // The subtarget that a function's `attributes` entry selects.
  std::unique_ptr<MCSubtargetInfo>
  createSubtargetInfo(StringRef FunctionAttributes) const;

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

// Order the operations of each block: the order of the normal scheduler,
// then, unless Kind says otherwise, an order found by register demand, with
// the pairs the processor fuses kept adjacent.
enum class X86ScheduleKind { Normal, Current, Pressure };
void scheduleOperations(MIFunction &F, const X86Target &Tgt,
                        X86ScheduleKind Kind = X86ScheduleKind::Pressure);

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

// Read a constant from the pool in the instruction that uses it where that is
// its only use and in its block, and a scalar one in all its readers in loops
// that clobber every XMM register.
void foldConstantLoads(MIFunction &F, const X86Target &Tgt);
// Read memory in the integer comparison that is the only reader of a load in
// its block.
void foldComparedLoads(MIFunction &F, const X86Target &Tgt);

} // namespace llvm::lindwurm

#endif
