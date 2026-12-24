//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Between LLVM's machine IR in SSA form and the MIR of X86Lindwurm.h: a
// MachineFunction becomes an MIFunction for placement, scheduling and register
// allocation, and the allocated MIFunction becomes the MachineFunction again,
// with physical registers.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_X86_LINDWURM_X86MACHINEIR_H
#define LLVM_LIB_TARGET_X86_LINDWURM_X86MACHINEIR_H

#include "X86Lindwurm.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/IR/DebugLoc.h"
#include <array>
#include <optional>

namespace llvm {
class BasicBlock;
class MachineFunction;
class MachineInstr;
class MCSymbol;

namespace lindwurm {

// An MIFunction made of a MachineFunction, and what leads back.
struct X86ImportedFunction {
  std::unique_ptr<MIModule> Module;
  MIFunction *F = nullptr;
  // The frame index of each slot the MachineFunction has.
  DenseMap<const StackObject *, int> FrameIndices;
  // The operand that names each symbol, without its offset.
  StringMap<MachineOperand> Symbols;
  DenseMap<const Block *, const BasicBlock *> BasicBlocks;
  DenseMap<const Operation *, DebugLoc> Locations;
  // The registers each call preserves.
  DenseMap<const Operation *, const uint32_t *> CallMasks;
  // The operands of the pseudo instructions around each call that say how
  // many bytes of arguments it has in memory: three in front, two behind.
  // The third is how many of them the call's pushes store.
  DenseMap<const Operation *, std::array<int64_t, 5>> CallFrames;
  // The call of each slot of arguments in memory.
  DenseMap<const StackObject *, const Operation *> OutgoingCalls;
  // The CFI instruction behind each push, where the function has them.
  std::optional<unsigned> PushCFI;
  // The index of the jump table of each block that jumps through one.
  DenseMap<const Block *, unsigned> JumpTables;
  // The labels in front of and behind each invoke.
  DenseMap<const Operation *, std::pair<MCSymbol *, MCSymbol *>> InvokeLabels;
  // The entry of MachineFunction::getLandingPads() that each landing pad stands
  // in for.
  DenseMap<const Block *, unsigned> LandingPads;
  // What the function returns in, in the order of the exit's arguments.
  SmallVector<MCRegister, 2> ReturnRegs;
  // The instruction of each call, whose symbols, metadata and call site
  // information the export carries over.
  DenseMap<const Operation *, const MachineInstr *> Calls;
  // The value of each instruction number and operand that debug instructions
  // may refer to.
  DenseMap<std::pair<unsigned, unsigned>, const Value *> NumberedValues;
  // The debug instructions and the effects among them, in order, with the
  // block each went to. Undef says that the location of a debug value is
  // dropped.
  struct DebugEntry {
    const Block *B;
    const Operation *Op;
    const MachineInstr *Debug;
    bool Undef;
  };
  std::vector<DebugEntry> DebugOrder;
};

// Make MF, in SSA form, an MIFunction. Returns what in MF has no MIR yet, in
// which case Result is not to be used, or an empty string.
std::string importX86MachineFunction(MachineFunction &MF, const X86Target &Tgt,
                                     X86ImportedFunction &Result);

// Replace the body of MF with that of Imported.F, which has registers
// assigned: MF then has no virtual registers and no PHIs. Returns what in
// Imported.F has no machine instruction, with MF as it was, or an empty
// string.
std::string exportX86MachineFunction(X86ImportedFunction &Imported,
                                     MachineFunction &MF);

} // namespace lindwurm
} // namespace llvm

#endif
