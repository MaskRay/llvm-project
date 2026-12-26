//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Remarks of the analyses: diagnostics that the user selects by category.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_REMARK_H
#define CLANG_CIR_IR_REMARK_H

#include "clang/CIR/IR/Diagnostics.h"
#include <string>

namespace cir {

enum class RemarkKind { Missed, Analysis };

struct RemarkInfo {
  StringRef name;
  StringRef category;
  StringRef subCategory = {};
  StringRef function = {};
};

using RemarkArg = std::pair<StringRef, std::string>;

// Registers `--remarks-filter=<regex>`, `--remarks-filter-missed` and
// `--remarks-filter-analyse`. Without them, no remark is enabled.
void registerRemarkOptions();

bool isRemarkEnabled(RemarkKind kind, StringRef category);

// Reports `[Analysis] name | Category:category:subCategory | Function=function
// | key=value, ...` at `loc` if the category is enabled, with sorted keys.
void emitRemark(Location loc, RemarkKind kind, const RemarkInfo &info,
                ArrayRef<RemarkArg> args);

} // namespace cir

#endif // CLANG_CIR_IR_REMARK_H
