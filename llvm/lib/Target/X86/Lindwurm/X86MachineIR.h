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
#include "llvm/CodeGen/Lindwurm/MachineImport.h"
#include <array>
#include <optional>

namespace llvm::lindwurm {

struct X86ImportedFunction : ImportedFunction {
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

} // namespace llvm::lindwurm

#endif
