//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The data layout as module text, `#dlti.dl_spec<...>`.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_DATALAYOUTSPEC_H
#define CLANG_CIR_IR_DATALAYOUTSPEC_H

#include "clang/CIR/IR/DataLayout.h"

namespace llvm {
class DataLayout;
}

namespace cir {

struct DataLayoutSpecStorage : AttributeStorage {
  using KeyTy = StringRef;
  StringRef value;
  // Parsed on first use.
  mutable std::unique_ptr<const TargetLayout> target;
  explicit DataLayoutSpecStorage(StringRef value) : value(value) {}
  bool operator==(StringRef key) const { return value == key; }
  static llvm::hash_code hashKey(StringRef key) { return hash_value(key); }
  static DataLayoutSpecStorage *construct(StorageAllocator &alloc,
                                          StringRef key) {
    return new (alloc.allocate<DataLayoutSpecStorage>())
        DataLayoutSpecStorage(alloc.copyInto(key));
  }
};

// The text between the angle brackets, a list of `key = value`. Most of it only
// describes the target to other tools. TargetLayout has what CIR needs.
class DataLayoutSpecAttr
    : public detail::StorageUser<DataLayoutSpecAttr, Attribute,
                                 DataLayoutSpecStorage> {
public:
  using Base::Base;
  using ValueType = StringRef;
  static const NodeInfo info;
  static constexpr AttrKey<DataLayoutSpecAttr> attrName = {"dlti.dl_spec"};

  // Normalizes spaces and entries spelled `#dlti.dl_entry<key, value>`. Null
  // after an error in the keys.
  static DataLayoutSpecAttr
  getChecked(function_ref<InFlightDiagnostic()> emitError, Context *ctx,
             StringRef body);
  static DataLayoutSpecAttr get(Context *ctx, StringRef body);

  StringRef getValue() const { return getStorage()->value; }
  // The text of the value of a key, e.g. `"dlti.endianness"` with the quotes.
  // Empty if there is no such key.
  StringRef lookup(StringRef key) const;
  // Checks the values of the entries that CIR uses.
  LogicalResult verify(function_ref<InFlightDiagnostic()> emitError) const;
  // Whether a module with this layout may be nested in one with `outer`.
  bool isCompatibleWith(DataLayoutSpecAttr outer) const;
};

// What CIRGen attaches to a module: the whole of `dl` for other tools, and the
// pointer, _BitInt, vector and vtable fields of `target`.
DataLayoutSpecAttr getDataLayoutSpec(Context *ctx, const llvm::DataLayout &dl,
                                     const TargetLayout &target);
// The llvm::DataLayout string that `spec` was made from.
std::string getLLVMDataLayout(DataLayoutSpecAttr spec);

} // namespace cir

#endif // CLANG_CIR_IR_DATALAYOUTSPEC_H
