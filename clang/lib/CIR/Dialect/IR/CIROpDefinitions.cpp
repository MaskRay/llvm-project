//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIROpDefinitions.h"

#include "clang/CIR/IR/Format.h"
#include "clang/CIR/IR/OpDefinition.h"
#include "clang/CIR/IR/SideEffects.h"

using namespace cir;

#define GET_OP_DEFS
#include "clang/CIR/Dialect/IR/CIROps.inc"
