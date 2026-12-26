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
OperandRange getOperandGroup(Operation op, unsigned index);
MutableOperandRange getMutableOperandGroup(Operation op, unsigned index);

inline Attribute getFieldAttr(uint64_t value) {
  return Attribute(reinterpret_cast<const AttributeStorage *>(value));
}
inline std::optional<double> getFieldDouble(uint64_t value) {
  if (value == FieldInfo::Absent)
    return std::nullopt;
  return llvm::bit_cast<double>(value);
}
inline uint64_t getDoubleField(std::optional<double> value) {
  return value ? llvm::bit_cast<uint64_t>(*value) : FieldInfo::Absent;
}

// The words that hold the fields of an operation that is to be created.
template <unsigned N> struct FieldWords {
  uint64_t words[N];
  FieldWords(const OpInfo &info) { std::copy_n(info.initialFields, N, words); }
  void set(FieldPos pos, uint64_t value) { pos.set(words, value); }
  void setNode(FieldPos pos, Attribute value) {
    set(pos, reinterpret_cast<uintptr_t>(value.getAsOpaquePointer()));
  }
};

template <typename AttrT>
AttrT getNodeField(const Tables &t, const uint64_t *fieldData, FieldPos pos) {
  return AttrT(reinterpret_cast<const typename AttrT::ImplType *>(
      pos.get(fieldData, Arena::getStart(&t))));
}

// Appends an operand group made of several. Returns their sizes.
DenseI32ArrayAttr addOperandGroups(Context *ctx,
                                   SmallVectorImpl<Value> &operands,
                                   ArrayRef<ValueRange> groups);

// Whether the sizes in `field` add up to the size of the operand group.
LogicalResult verifyOperandGroups(Operation op, unsigned index, unsigned field);
// Whether the result types are the inferred ones.
LogicalResult verifyInferredTypes(Operation op);
// Fails if `result` is null. Adds nothing if `op` was changed in place.
LogicalResult addFoldResult(Operation op, OpFoldResult result,
                            SmallVectorImpl<OpFoldResult> &results);
// Names each result group after its declaration.
void nameResults(Operation op, function_ref<void(Value, StringRef)> setName);
// Adds the terminator that the text of `op` may omit.
void ensureTerminator(const OpInfo &info, Region region, Location loc);

} // namespace detail
} // namespace cir

#endif // CLANG_CIR_IR_OPDEFINITION_H
