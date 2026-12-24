//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// In-place conversion of the types of a module, including those nested in
// records.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_DIALECT_TRANSFORMS_RECORDTYPECONVERTER_H
#define CLANG_LIB_CIR_DIALECT_TRANSFORMS_RECORDTYPECONVERTER_H

#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace cir {

// Converts the types that a pass rewrites, wherever they are nested in
// pointers, arrays, functions and records.
//
// Identified records can't be modified in place, so each one that reaches a
// changing type is rebuilt under a temporary name (see
// RecordType::getABIConvertedName). Once the conversion is done,
// restoreRecordTypeNames() gives the rebuilt records their original names back.
class RecordRewritingTypeConverter {
public:
  RecordRewritingTypeConverter();
  virtual ~RecordRewritingTypeConverter() = default;

  Type convertType(Type type);
  // Converts the types nested in `attr`, e.g. the type of a constant.
  Attribute convertAttr(Attribute attr);

  // Folds the casts, selects and scopes whose types convertModuleTypes() would
  // change. The folded constants have unconverted types.
  void foldChangingOps(Module module);
  // Converts the results, block arguments and fields of the ops in `module`.
  // Extra attributes are kept verbatim.
  void convertModuleTypes(Module module);

  // Remove the temporary name of every record rebuilt by this converter.
  void restoreRecordTypeNames();

protected:
  // Whether `type` itself, ignoring nested types, changes.
  virtual bool typeMayChange(Type type) const = 0;
  // Converts a type for which typeMayChange() returns true.
  virtual Type convertChangingType(Type type) = 0;

  AttrTypeReplacer attrReplacer;

private:
  bool hasChangingType(Operation *op);
  bool recordNeedsConversion(RecordType type);
  bool reachesChangingType(Type type,
                           llvm::SmallPtrSetImpl<Type> &visiting) const;
  Type convertTypeImpl(Type type);
  RecordType convertRecordType(RecordType type);
  llvm::SmallVector<Type> convertTypes(llvm::ArrayRef<Type> types);

  llvm::DenseMap<Type, Type> convertedTypes;
  // Cached results of recordNeedsConversion().
  llvm::DenseMap<Type, bool> recordNeedsConversionCache;
  // The identified records being converted, innermost last. It resolves
  // recursive records.
  llvm::SmallVector<RecordType> recordStack;
  llvm::SmallVector<RecordType> convertedRecordTypes;
};

} // namespace cir

#endif // CLANG_LIB_CIR_DIALECT_TRANSFORMS_RECORDTYPECONVERTER_H
