//===- CIRConstantFolding.h - Fold CIR values without rewriting -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares a folder that folds a CIR value to a constant by running
// the operation folders speculatively, leaving the IR unchanged, for analyses
// that must not rewrite what they inspect. Only the value asked about folds.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_ANALYSIS_CIRCONSTANTFOLDING_H
#define CLANG_CIR_DIALECT_ANALYSIS_CIRCONSTANTFOLDING_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace cir {

// Folds values to constants. Results are cached, so the IR must not change
// while a folder is in use.
class ConstantFolder {
public:
  explicit ConstantFolder(const Tables &tables) : tables(tables) {}

  // Fold `value` to a constant attribute, or return null. Operands fold
  // recursively, and region operations such as `cir.ternary` fold to what
  // the regions they may enter yield.
  cir::Attribute fold(cir::Value value) { return fold(value, /*depth=*/0); }

  // Fold a `!cir.bool` value to its constant value, if it has one.
  std::optional<bool> foldBool(cir::Value value);

private:
  cir::Attribute fold(cir::Value value, unsigned depth);
  cir::Attribute foldResult(cir::OpResult result, unsigned depth);
  cir::Attribute foldRegionBranchResult(cir::RegionBranchOpInterface branch,
                                        unsigned index,
                                        llvm::ArrayRef<cir::Attribute> operands,
                                        unsigned depth);

  const Tables &tables;

  // A value's fold and the depth it was computed at. A null fold also holds
  // deeper, where less of the depth limit is left.
  struct CachedFold {
    cir::Attribute attr;
    unsigned depth;
  };
  llvm::DenseMap<cir::Value, CachedFold> cache;
};

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRCONSTANTFOLDING_H
