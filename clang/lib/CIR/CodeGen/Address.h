//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This class provides a simple wrapper for a pair of a pointer and an
// alignment.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_ADDRESS_H
#define CLANG_LIB_CIR_ADDRESS_H

#include "clang/AST/CharUnits.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/IR/Operation.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/Support/Casting.h"

namespace clang::CIRGen {

// Forward declaration to avoid a circular dependency
class CIRGenBuilderTy;

class Address {

  // The boolean flag indicates whether the pointer is known to be non-null.
  llvm::PointerIntPair<cir::Value, 1, bool> pointerAndKnownNonNull;

  // The expected CIR type of the pointer. Carrying accurate element type
  // information in Address makes it more convenient to work with Address
  // values and allows frontend assertions to catch simple mistakes.
  cir::Type elementType;

  clang::CharUnits alignment;

protected:
  Address(std::nullptr_t) : elementType(nullptr) {}

public:
  Address(cir::Value pointer, cir::Type elementType, clang::CharUnits alignment)
      : Address(pointer, elementType, alignment, false) {}

  Address(cir::Value pointer, cir::Type elementType, clang::CharUnits alignment,
          bool isKnownNonNull)
      : pointerAndKnownNonNull(pointer, isKnownNonNull),
        elementType(elementType), alignment(alignment) {
    assert(pointer && "Pointer cannot be null");
    assert(elementType && "Element type cannot be null");
    assert(!alignment.isZero() && "Alignment cannot be zero");

    assert(cir::isa<cir::PointerType>(pointer.getType()) &&
           "Expected cir.ptr type");

    assert(cir::cast<cir::PointerType>(pointer.getType()).getPointee() ==
           elementType);
  }

  Address(cir::Value pointer, clang::CharUnits alignment)
      : Address(pointer,
                cir::cast<cir::PointerType>(pointer.getType()).getPointee(),
                alignment) {
    assert((!alignment.isZero() || pointer == nullptr) &&
           "creating valid address with invalid alignment");
  }

  static Address invalid() { return Address(nullptr); }
  bool isValid() const {
    return pointerAndKnownNonNull.getPointer() != nullptr;
  }

  // Return address with different pointer, but same element type and
  // alignment.
  Address withPointer(cir::Value newPtr) const {
    return Address(newPtr, getElementType(), getAlignment());
  }

  // Return address with different alignment, but same pointer and element
  // type.
  Address withAlignment(clang::CharUnits newAlignment) const {
    return Address(getPointer(), getElementType(), newAlignment,
                   isKnownNonNull());
  }

  // Return address with different element type, a bitcast pointer, and
  // the same alignment.
  Address withElementType(CIRGenBuilderTy &builder, cir::Type ElemTy) const;

  cir::Value getPointer() const {
    assert(isValid());
    return pointerAndKnownNonNull.getPointer();
  }

  cir::Value getBasePointer() const {
    // TODO(cir): Remove the version above when we catchup with OG codegen on
    // ptr auth.
    assert(isValid() && "pointer isn't valid");
    return getPointer();
  }

  // Return the pointer contained in this class after authenticating it and
  // adding offset to it if necessary.
  cir::Value emitRawPointer() const {
    assert(!cir::MissingFeatures::addressPointerAuthInfo());
    return getBasePointer();
  }

  cir::Type getType() const {
    assert(cir::cast<cir::PointerType>(
               pointerAndKnownNonNull.getPointer().getType())
               .getPointee() == elementType);

    return cir::cast<cir::PointerType>(getPointer().getType());
  }

  cir::Type getElementType() const {
    assert(isValid());
    assert(cir::cast<cir::PointerType>(
               pointerAndKnownNonNull.getPointer().getType())
               .getPointee() == elementType);
    return elementType;
  }

  cir::ptr::MemorySpaceAttrInterface getAddressSpace() const {
    auto ptrTy = cir::dyn_cast<cir::PointerType>(getType());
    return ptrTy.getAddrSpace();
  }

  clang::CharUnits getAlignment() const { return alignment; }

  // Get the operation which defines this address.
  cir::Operation *getDefiningOp() const {
    if (!isValid())
      return nullptr;
    return getPointer().getDefiningOp();
  }

  template <typename OpTy> OpTy getDefiningOp() const {
    return cir::dyn_cast_or_null<OpTy>(getDefiningOp());
  }

  // Return the underlying alloca for this address, if any.
  cir::AllocaOp getUnderlyingAllocaOp() const {
    return cir::getUnderlyingAlloca(getPointer());
  }

  // Whether the pointer is known not to be null.
  bool isKnownNonNull() const {
    assert(isValid() && "Invalid address");
    return static_cast<bool>(pointerAndKnownNonNull.getInt());
  }

  // Set the non-null bit.
  Address setKnownNonNull() {
    assert(isValid() && "Invalid address");
    pointerAndKnownNonNull.setInt(true);
    return *this;
  }
};

} // namespace clang::CIRGen

#endif // CLANG_LIB_CIR_ADDRESS_H
