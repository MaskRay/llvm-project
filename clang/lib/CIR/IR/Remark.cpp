//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Remark.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Regex.h"

using namespace cir;

namespace {
struct RemarkOptions {
  llvm::cl::opt<std::string> all{
      "remarks-filter",
      llvm::cl::desc("Show the remarks whose category matches the regex")};
  llvm::cl::opt<std::string> missed{
      "remarks-filter-missed",
      llvm::cl::desc("Show the missed remarks whose category matches")};
  llvm::cl::opt<std::string> analysis{
      "remarks-filter-analyse",
      llvm::cl::desc("Show the analysis remarks whose category matches")};
};
} // namespace

static RemarkOptions *remarkOptions;

void cir::registerRemarkOptions() {
  static RemarkOptions options;
  remarkOptions = &options;
}

bool cir::isRemarkEnabled(RemarkKind kind, StringRef category) {
  if (!remarkOptions)
    return false;
  auto matches = [&](const std::string &filter) {
    return !filter.empty() && llvm::Regex("^(" + filter + ")$").match(category);
  };
  return matches(remarkOptions->all) ||
         matches(kind == RemarkKind::Missed ? remarkOptions->missed
                                            : remarkOptions->analysis);
}

void cir::emitRemark(Location loc, RemarkKind kind, const RemarkInfo &info,
                     ArrayRef<RemarkArg> args) {
  if (!isRemarkEnabled(kind, info.category))
    return;
  std::string message;
  llvm::raw_string_ostream os(message);
  os << (kind == RemarkKind::Missed ? "[Missed] " : "[Analysis] ") << info.name
     << " | Category:" << info.category;
  if (!info.subCategory.empty())
    os << ':' << info.subCategory;
  os << " | ";
  if (!info.function.empty())
    os << "Function=" << info.function << " | ";

  SmallVector<RemarkArg> sorted(args);
  llvm::stable_sort(sorted, llvm::less_first());
  llvm::ListSeparator separator;
  for (const auto &[key, value] : sorted) {
    os << separator << key << '=';
    if (value.find_first_of(" ,{}") != std::string::npos)
      os << '"' << value << '"';
    else
      os << value;
  }
  emitRemark(loc, message);
}
