//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What register allocation runs around its walk over the blocks: the register
// demand of each block, the split of values that live through a loop at its
// header, and the removal of spill stores into slots that hold the stored
// value already.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_CODEGEN_LINDWURM_REGALLOCPARTS_H
#define LLVM_LIB_CODEGEN_LINDWURM_REGALLOCPARTS_H

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"

namespace llvm::lindwurm {

// The most registers of each bank that each block in a loop needs at once, by
// the number of the block; empty for a block outside of loops. A count may
// exceed the size of its bank.
struct RegisterPressure {
  // What the demand is counted in. They have to outlive this.
  ArrayRef<PressureBank> Banks;
  std::vector<SmallVector<unsigned, 2>> Blocks;
};

// Of the scheduled, unallocated F. The registers of the banks have to be
// disjoint.
RegisterPressure computeRegisterPressure(const MIFunction &F,
                                         const Liveness &Live,
                                         const LoopTree &Loops,
                                         ArrayRef<PressureBank> Banks);

// A header argument that stands in for a value throughout a loop: V is what
// the edge into the loop passes it, the same bits.
struct CarriedValue {
  Value *V;
  const Loop *L;
};

// Give the values that a loop reads more often than it is entered a register
// of their own through the loop, as far as the demand of the loop leaves
// room: a new argument of the header that the entering edge passes the value
// and the other edges the argument, which the reads take from the header
// on. A value that IsRematerializable accepts gets a copy of its definition in
// front of the loop instead, in a loop that clobbers no register of its
// class, and where there is no room its reads in the loop take a memory form
// if the target has one. Loops with more than one entering edge
// are left alone. Pressure is that of the
// blocks in loops. Carried gets the new arguments, those of one value
// together in the order of its loops; returns whether F changed.
bool carryLoopInvariants(MIFunction &F, const Liveness &Live,
                         const RegisterPressure &Pressure,
                         const LoopTree &Loops,
                         const BlockFrequencies &Frequencies,
                         RegAllocTarget &Target,
                         function_ref<bool(const Value &)> IsRematerializable,
                         MapVector<Value *, CarriedValue> &Carried);

} // namespace llvm::lindwurm

#endif
