//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIR_DIALECT_TRANSFORMS_PASSDETAIL_H
#define CIR_DIALECT_TRANSFORMS_PASSDETAIL_H

#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ABI/TargetInfo.h"

namespace cir {
class CIRDialect;
} // namespace cir

namespace cir {
// Forward declaration from Dialect.h
template <typename ConcreteDialect>
void registerDialect(DialectRegistry &registry);

} // namespace cir

#define GEN_PASS_DECL
#include "clang/CIR/Dialect/Passes.h.inc"

#endif // CIR_DIALECT_TRANSFORMS_PASSDETAIL_H
