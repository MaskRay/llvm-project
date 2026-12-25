//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the op classes that clang-tblgen generates have in common.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_IR_OPDEFINITION_H
#define CLANG_CIR_IR_OPDEFINITION_H

#include "clang/CIR/IR/Builder.h"
#include "llvm/ADT/bit.h"

namespace cir {

// A StringAttr or SymbolRefAttr parameter of a builder, which can also be given
// as text. Null by default.
template <typename AttrT> class TextArg {
  AttrT attr;
  std::optional<StringRef> text;

public:
  TextArg() = default;
  TextArg(AttrT attr) : attr(attr) {}
  TextArg(StringRef text) : text(text) {}
  TextArg(const char *text) : text(text) {}
  TextArg(const std::string &text LLVM_LIFETIME_BOUND) : text(text) {}
  TextArg(std::optional<StringRef> text) : text(text) {}
  AttrT get(Context *ctx) const { return text ? AttrT::get(ctx, *text) : attr; }
};

namespace detail {

// The entries of the `index`-th group, at most one of which is not single.
std::pair<unsigned, unsigned> getGroup(ArrayRef<ValueInfo> groups,
                                       unsigned index, unsigned total);
OperandRange getOperandGroup(Operation *op, unsigned index);
MutableOperandRange getMutableOperandGroup(Operation *op, unsigned index);

inline Attribute getSlotAttr(uint64_t slot) {
  return Attribute(reinterpret_cast<const AttributeStorage *>(slot));
}
inline std::optional<double> getSlotDouble(uint64_t slot) {
  if (slot == FieldInfo::Absent)
    return std::nullopt;
  return llvm::bit_cast<double>(slot);
}
inline uint64_t getDoubleSlot(std::optional<double> value) {
  return value ? llvm::bit_cast<uint64_t>(*value) : FieldInfo::Absent;
}

Operation *createOp(OpBuilder &builder, Location loc, const OpInfo &info,
                    function_ref<void(OperationState &)> build);
Operation *createOp(OpBuilder &builder, Location loc, const OpInfo &info,
                    TypeRange types, ValueRange operands,
                    ArrayRef<NamedAttribute> attrs);
// `attrs` can name fields.
void buildOp(OperationState &state, TypeRange types, ValueRange operands,
             ArrayRef<NamedAttribute> attrs);
void addRegions(OperationState &state, unsigned count);
void inferResultTypes(OperationState &state);
// Adds one operand group made of several, whose sizes go to `field`. Returns
// the total.
size_t addOperandGroups(OperationState &state, ArrayRef<ValueRange> groups,
                        unsigned field);

// Whether the sizes in `field` add up to the size of the operand group.
LogicalResult verifyOperandGroups(Operation *op, unsigned index,
                                  unsigned field);
// Whether the result types are the inferred ones.
LogicalResult verifyInferredTypes(Operation *op);
// Fails if `result` is null. Adds nothing if `op` was changed in place.
LogicalResult addFoldResult(Operation *op, OpFoldResult result,
                            SmallVectorImpl<OpFoldResult> &results);
// Names each result group after its declaration.
void nameResults(Operation *op, function_ref<void(Value, StringRef)> setName);
// Adds the terminator that the text of `op` may omit.
void ensureTerminator(const OpInfo &info, Region &region, Location loc);

} // namespace detail
} // namespace cir

#endif // CLANG_CIR_IR_OPDEFINITION_H
