//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Where control and values go between blocks and regions.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_CONTROLFLOW_H
#define CLANG_CIR_IR_CONTROLFLOW_H

#include "clang/CIR/IR/Operation.h"

namespace cir {

// The operands a branch passes to the arguments of a successor. The first
// `numProduced` arguments get values that the branch makes itself.
class SuccessorOperands {
  unsigned numProduced;
  MutableOperandRange forwarded;

public:
  explicit SuccessorOperands(MutableOperandRange forwarded)
      : SuccessorOperands(0, forwarded) {}
  SuccessorOperands(unsigned numProduced, MutableOperandRange forwarded)
      : numProduced(numProduced), forwarded(forwarded) {}
  unsigned size() const { return numProduced + forwarded.size(); }
  bool empty() const { return size() == 0; }
  unsigned getProducedOperandCount() const { return numProduced; }
  bool isOperandProduced(unsigned i) const { return i < numProduced; }
  // Null if the branch produces the operand.
  Value operator[](unsigned i) const {
    return isOperandProduced(i) ? Value() : forwarded[i - numProduced].get();
  }
  OperandRange getForwardedOperands() const { return forwarded; }
  MutableOperandRange getMutableForwardedOperands() const { return forwarded; }
  void append(ValueRange values) { forwarded.append(values); }
};

// Where control goes from an op with regions or from one of its regions: to a
// region, or out of the op.
class RegionSuccessor {
  Region *region = nullptr;

public:
  RegionSuccessor(Region *region) : region(region) { assert(region); }
  static RegionSuccessor parent() { return RegionSuccessor(); }
  bool isParent() const { return !region; }
  Region *getSuccessor() const { return region; }
  bool operator==(const RegionSuccessor &o) const { return region == o.region; }
  bool operator!=(const RegionSuccessor &o) const { return !(*this == o); }

private:
  RegionSuccessor() = default;
};

// Where control comes from: into the op, or the terminator of a region.
class RegionBranchPoint {
  Operation *terminator = nullptr;

public:
  RegionBranchPoint(Operation *terminator) : terminator(terminator) {
    assert(terminator);
  }
  static RegionBranchPoint parent() { return RegionBranchPoint(); }
  bool isParent() const { return !terminator; }
  Operation *getTerminatorPredecessorOrNull() const { return terminator; }
  // The region control leaves, null for parent().
  Region *getRegionOrNull() const {
    return terminator ? terminator->getParentRegion() : nullptr;
  }
  bool operator==(const RegionBranchPoint &o) const {
    return terminator == o.terminator;
  }
  bool operator!=(const RegionBranchPoint &o) const { return !(*this == o); }

private:
  RegionBranchPoint() = default;
};

} // namespace cir

#endif // CLANG_CIR_IR_CONTROLFLOW_H
