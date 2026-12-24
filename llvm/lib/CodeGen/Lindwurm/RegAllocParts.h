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
#include <cmath>

namespace llvm::lindwurm {

// A sum of weights that carries its rounding error along (Neumaier), so that
// the order of the terms hardly matters.
class CompensatedSum {
  double Sum = 0;
  double Error = 0;

public:
  void add(double X) {
    double T = Sum + X;
    Error += std::fabs(Sum) >= std::fabs(X) ? (Sum - T) + X : (X - T) + Sum;
    Sum = T;
  }
  double get() const {
    // An infinite sum stays infinite.
    return Error != 0 && std::isfinite(Error) ? Sum + Error : Sum;
  }
};

// The most registers of a bank that a block needs at once.
struct PressurePeak {
  unsigned Count = 0;
  // The first instruction that needs them, with its place in the block; null
  // where the values live out of the block are the peak.
  const Operation *Op = nullptr;
  unsigned Index = 0;
};

struct RegisterPressure {
  // What the demand is counted in. They have to outlive this.
  ArrayRef<PressureBank> Banks;
  // Per block, the peak of each bank.
  DenseMap<const Block *, SmallVector<PressurePeak, 2>> Blocks;
  // Per bank, the highest peak of a block.
  SmallVector<unsigned, 2> Maximum;
};

// The register demand of the blocks of Only in the scheduled, unallocated F.
// A count may exceed the size of its bank. The registers of the banks have to
// be disjoint.
RegisterPressure computeRegisterPressure(const MIFunction &F,
                                         const Liveness &Live,
                                         ArrayRef<PressureBank> Banks,
                                         const DenseSet<const Block *> &Only);

// A header argument that stands in for a value throughout a loop: V is what
// the edge into the loop passes it, the same bits.
struct CarriedValue {
  Value *V;
  Loop *L;
};

// Give the values that a loop reads more often than it is entered a register
// of their own through the loop, as far as the demand of the loop leaves
// room: a new argument of the header that the entering edge passes the value
// and the other edges the argument, which the reads take from the header
// on. A value that IsRematerializable accepts gets a copy of its definition in
// front of the loop instead, in a loop that clobbers no register of its
// class, and where there is no room its reads in the loop take a memory form
// if the target has one. Loops with more than one entering edge and
// functions with abnormal edges are left alone. Pressure is that of the
// blocks in loops. Carried gets the new arguments, those of one value
// together in the order of its loops; returns whether F changed.
bool carryLoopInvariants(MIFunction &F, const Liveness &Live,
                         const RegisterPressure &Pressure,
                         const LoopTree &Loops,
                         const BlockFrequencies &Frequencies,
                         RegAllocTarget &Target,
                         function_ref<bool(const Value &)> IsRematerializable,
                         MapVector<Value *, CarriedValue> &Carried);

// In the allocated F, remove each store into one of Slots that writes what the
// slot holds on every path to it, and return how many. Only operations that
// Target classifies as stores write Slots. What only fed a removed store
// stays.
unsigned removeFilledStores(MIFunction &F, const DenseSet<StackObject *> &Slots,
                            RegAllocTarget &Target);

} // namespace llvm::lindwurm

#endif
