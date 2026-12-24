//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AArch64 for the SSA machine IR of llvm/CodeGen/Lindwurm: its opcodes,
// derived from TargetInstrInfo, its passes, and the way from a MachineFunction
// and back.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_LINDWURM_AARCH64LINDWURM_H
#define LLVM_LIB_TARGET_AARCH64_LINDWURM_AARCH64LINDWURM_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/Lindwurm/DebugInstrs.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/IR/DebugLoc.h"
#include <optional>

namespace llvm {
class BasicBlock;
class MachineBasicBlock;
class MachineFunction;
class MachineInstr;
class MCSymbol;
class TargetInstrInfo;
class TargetRegisterInfo;

namespace lindwurm {

// An explicit operand of an instruction to build: a value, an integer, a
// register that is not allocated, or a slot of the frame.
struct AArch64Source {
  Value *V = nullptr;
  int64_t Int = 0;
  MCRegister Reg;
  StackObject *Slot = nullptr;

  AArch64Source(Value &V) : V(&V) {}
  AArch64Source(int64_t Int) : Int(Int) {}
  AArch64Source(MCRegister Reg) : Reg(Reg) {}
  AArch64Source(StackObject &Slot) : Slot(&Slot) {}
};

// The opcodes of AArch64. An LLVM instruction becomes one opcode for each set
// of its explicit operands that are no virtual registers: those are properties,
// such as an immediate, a symbol, a frame index, the zero register or the stack
// pointer. An operand of consecutive vector registers is one too, and the
// registers in it are fixed ones that the instruction reads or defines in
// addition: the import chooses them. The other operands are a state if the
// instruction accesses memory or has other effects, the registers it uses
// implicitly and the explicit ones, in this order; the results are likewise.
class AArch64Target : public Target {
  struct Implementation;
  std::unique_ptr<Implementation> Impl;

public:
  AArch64Target(const TargetRegisterInfo &TRI, const TargetInstrInfo &TII);
  ~AArch64Target() override;

  const RegisterTable &getRegisters() const override;
  const TargetRegisterInfo &getRegisterInfo() const;
  // MIR text is not parsed for AArch64, and conditions are immediates.
  const OperationName *lookupOperation(StringRef Name) const override {
    return nullptr;
  }
  StringRef getConditionCodeName(unsigned CC) const override { return ""; }
  bool lookupConditionCode(StringRef Name, unsigned &CC) const override {
    return false;
  }
  const MCSubtargetInfo &getSubtargetInfo(StringRef CPU, StringRef TuneCPU,
                                          StringRef Features) const override;

  // The operation of an LLVM opcode of which the explicit operands in the set
  // Properties are no values, as the terminator an invoke is if IsInvoke; null
  // if MIR does not model it. OrdersFPEnvironment makes an effect of what
  // depends on the rounding mode or may raise an exception.
  const OperationName *getOperation(unsigned Opcode, uint32_t Properties = 0,
                                    bool IsInvoke = false,
                                    bool OrdersFPEnvironment = false) const;
  // The end of a block that control never reaches.
  const OperationName &getUnreachable() const;
  // The move of a value to the stack pointer or of that to a register, where
  // the function changes it. The first is an effect, and the second is ordered
  // against effects like a load.
  const OperationName &getStackPointerMove(bool Write) const;

  // What holds the values of the registers of an LLVM class: 32-bit registers
  // are parts of the 64-bit ones, and scalar floating-point values are in D
  // registers, the low halves of the Q registers, which calls preserve some
  // of. Nothing for a class that MIR has no values for.
  std::optional<Constraint> getConstraint(unsigned RegClass) const;
  // The same for a register.
  std::optional<Constraint> getConstraint(MCRegister Reg) const;
  // The class of D or Q registers that share their units with those of Class,
  // as Bits is 64 or 128; NoClass if there is none.
  unsigned getVectorClass(unsigned Class, unsigned Bits) const;
  // 64 for D and 128 for Q registers, 0 for others.
  unsigned getVectorBits(const Constraint &C) const;

  // A detached operation of an LLVM opcode with all its results and the
  // explicit operands Sources, those that it defines excluded; State is the
  // state it reads, if it reads one.
  Operation &build(MIFunction &F, unsigned Opcode,
                   ArrayRef<AArch64Source> Sources,
                   Value *State = nullptr) const;
  // A detached copy of V, all of its bits, into a register of Class.
  Operation &buildCopy(MIFunction &F, Value &V, unsigned Class) const;
};

// The result of Op in a register, for an operation with one.
Value &getAArch64Result(Operation &Op);

// An MIFunction made of a MachineFunction, and what leads back.
struct AArch64ImportedFunction {
  std::unique_ptr<MIFunction> F;
  // The frame index of each slot the MachineFunction has.
  DenseMap<const StackObject *, int> FrameIndices;
  // The operand that names each symbol, without its offset.
  StringMap<MachineOperand> Symbols;
  DenseMap<const Block *, const BasicBlock *> BasicBlocks;
  DenseMap<const Operation *, DebugLoc> Locations;
  // The instruction of each call, whose register mask, symbols, metadata and
  // call site information the export carries over.
  DenseMap<const Operation *, const MachineInstr *> Calls;
  // The jump table of each block that jumps through one, and where each edge
  // of the block led.
  struct JumpTable {
    unsigned Index;
    SmallVector<MachineBasicBlock *, 8> Dests;
  };
  DenseMap<const Block *, JumpTable> JumpTables;
  // The labels in front of and behind each invoke, and the pseudo instruction
  // that ends the frame of its call.
  struct Invoke {
    MCSymbol *Begin, *End;
    const MachineInstr *FrameEnd;
  };
  DenseMap<const Operation *, Invoke> Invokes;
  // The entry of MachineFunction::getLandingPads() that each landing pad stands
  // in for.
  DenseMap<const Block *, unsigned> LandingPads;
  // What the function returns in, in the order of the exit's arguments.
  SmallVector<MCRegister, 4> ReturnRegs;
  ImportedDebugInstrs Debug;
};

// Make MF, in SSA form, an MIFunction. Returns what in MF has no MIR yet, in
// which case Result is not to be used, or an empty string.
std::string importAArch64MachineFunction(MachineFunction &MF,
                                         const AArch64Target &Tgt,
                                         AArch64ImportedFunction &Result);

// Replace the body of MF with that of Imported.F, which has registers
// assigned: MF then has no virtual registers and no PHIs. Returns what in
// Imported.F has no machine instruction, with MF as it was, or an empty
// string.
std::string exportAArch64MachineFunction(AArch64ImportedFunction &Imported,
                                         const AArch64Target &Tgt,
                                         MachineFunction &MF);

// The allocation of a function and what surrounds it.
class AArch64Allocation {
  struct Implementation;
  std::unique_ptr<Implementation> Impl;

public:
  AArch64Allocation(MIFunction &F, const AArch64Target &Tgt,
                    const MachineFunction &MF, const CFGInfo &CFG);
  ~AArch64Allocation();

  // Order the operations of each block by register demand. Return why the
  // flags could not be kept for a reader, if so; the function is of no use
  // then.
  [[nodiscard]] std::string schedule();
  // Record the value flow of the scheduled function for checkValueFlow().
  void recordValueFlow();
  // Give every register value a register. False if the function is of no use
  // then, which is not to happen.
  [[nodiscard]] bool allocate();
  // The reads that no longer find their value.
  std::vector<std::string> checkValueFlow();
  // Move the moves of edges in front of branches, and let spill slots share
  // memory.
  void finish();
};

// The spill slot that Op, a plain load or store of a whole slot, accesses;
// null for any other operation.
StackObject *getAArch64SpillSlot(const Operation &Op);

} // namespace lindwurm
} // namespace llvm

#endif
