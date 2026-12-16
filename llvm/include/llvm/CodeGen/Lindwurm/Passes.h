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

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"

namespace llvm::lindwurm {

// Live values in an order that depends on the function alone.
using LiveValues = SetVector<Value *>;

// The values live at the boundaries of each block: SSA liveness, which looks
// at neither physical registers nor frame slots. An edge operand is read
// behind the terminator of its source. An arbitrary value is never live.
class Liveness {
  struct BlockLiveness {
    LiveValues LiveIn, LiveOut;
  };
  DenseMap<const Block *, BlockLiveness> Blocks;
  void propagate(Value *V, Block *B, bool AtEnd);

public:
  explicit Liveness(const MIFunction &F);
  const LiveValues &getLiveOut(const Block &B) const {
    return Blocks.find(&B)->second.LiveOut;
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

// Check the invariants of MIR that hold at every stage. Returns the first
// violation, or an empty string.
std::string verifyFunction(const MIFunction &F);

} // namespace llvm::lindwurm

#endif
