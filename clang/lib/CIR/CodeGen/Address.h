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
#include "llvm/Support/Casting.h"

namespace clang::CIRGen {

// Forward declaration to avoid a circular dependency
class CIRGenBuilderTy;

class Address {

  cir::Value pointer;
  // Whether the pointer is known to be non-null.
  bool knownNonNull = false;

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
      : pointer(pointer), knownNonNull(isKnownNonNull),
        elementType(elementType), alignment(alignment) {
    assert(pointer && "Pointer cannot be null");
    assert(elementType && "Element type cannot be null");
    assert(!alignment.isZero() && "Alignment cannot be zero");
  }

  Address(const cir::Tables &t, cir::Value pointer, clang::CharUnits alignment)
      : Address(pointer,
                cir::cast<cir::PointerType>(pointer.getType(t)).getPointee(),
                alignment) {}

  static Address invalid() { return Address(nullptr); }
  bool isValid() const { return bool(pointer); }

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
    return pointer;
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

  cir::PointerType getType(const cir::Tables &t) const {
    auto type = cir::cast<cir::PointerType>(getPointer().getType(t));
    assert(type.getPointee() == elementType);
    return type;
  }

  cir::Type getElementType() const {
    assert(isValid());
    return elementType;
  }

  cir::ptr::MemorySpaceAttrInterface
  getAddressSpace(const cir::Tables &t) const {
    return getType(t).getAddrSpace();
  }

  clang::CharUnits getAlignment() const { return alignment; }

  // Get the operation which defines this address.
  cir::Operation getDefiningOp(const cir::Tables &t) const {
    if (!isValid())
      return nullptr;
    return getPointer().getDefiningOp(t);
  }

  template <typename OpTy> OpTy getDefiningOp(const cir::Tables &t) const {
    return cir::dyn_cast_or_null<OpTy>(getDefiningOp(t));
  }

  // Return the underlying alloca for this address, if any.
  cir::AllocaOp getUnderlyingAllocaOp(const cir::Tables &t) const {
    return cir::getUnderlyingAlloca(t, getPointer());
  }

  // Whether the pointer is known not to be null.
  bool isKnownNonNull() const {
    assert(isValid() && "Invalid address");
    return knownNonNull;
  }

  // Set the non-null bit.
  Address setKnownNonNull() {
    assert(isValid() && "Invalid address");
    knownNonNull = true;
    return *this;
  }
};

} // namespace clang::CIRGen

#endif // CLANG_LIB_CIR_ADDRESS_H
