//===---------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//

#include "clang/CIR/Interfaces/CIRLoopOpInterface.h"

#include "llvm/Support/ErrorHandling.h"

namespace cir {

void LoopOpInterface::getLoopOpSuccessorRegions(
    LoopOpInterface op, RegionBranchPoint point,
    SmallVectorImpl<RegionSuccessor> &regions) {
  assert(point.isParent() || point.getTerminatorPredecessorOrNull());

  // Branching to first region: go to condition or body (do-while).
  if (point.isParent()) {
    regions.emplace_back(&op.getEntry());
    return;
  }

  Region *parentRegion =
      point.getTerminatorPredecessorOrNull()->getParentRegion();

  Region *step = op.maybeGetStep();
  Region *cleanup = op.maybeGetCleanup();

  // Branching from condition: go to body, or (on the false edge) route
  // through the cleanup region if present, otherwise exit the loop.
  if (&op.getCond() == parentRegion) {
    if (cleanup)
      regions.emplace_back(cleanup);
    else
      regions.push_back(RegionSuccessor::parent());
    regions.emplace_back(&op.getBody());
    return;
  }

  // Branching from body: go to step (for), otherwise route through the
  // cleanup region if present, otherwise go back to the condition.
  if (&op.getBody() == parentRegion) {
    // FIXME(cir): Should we consider break/continue statements here?
    if (step)
      regions.emplace_back(step);
    else if (cleanup)
      regions.emplace_back(cleanup);
    else
      regions.emplace_back(&op.getCond());
    return;
  }

  // Branching from step: route through the cleanup region if present,
  // otherwise go back to the condition.
  if (step == parentRegion) {
    if (cleanup)
      regions.emplace_back(cleanup);
    else
      regions.emplace_back(&op.getCond());
    return;
  }

  // Branching from cleanup: either loop back to the condition (normal
  // end-of-iteration) or exit the loop (condition-false edge).
  if (cleanup == parentRegion) {
    regions.emplace_back(&op.getCond());
    regions.push_back(RegionSuccessor::parent());
    return;
  }

  llvm_unreachable("unexpected branch origin");
}

ValueRange
LoopOpInterface::getLoopOpSuccessorInputs(LoopOpInterface op,
                                          RegionSuccessor successor) {
  if (successor.isParent())
    return op->getResults();
  return successor.getSuccessor()->getArguments();
}

} // namespace cir
