//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRAliasAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/MathExtras.h"

#define DEBUG_TYPE "cir-alias-analysis"

using namespace cir;

//===----------------------------------------------------------------------===//
// Results
//===----------------------------------------------------------------------===//

AliasResult AliasResult::merge(AliasResult other) const {
  if (kind == other.kind)
    return *this;
  if ((isPartial() && other.isMust()) || (other.isPartial() && isMust()))
    return PartialAlias;
  return MayAlias;
}

void AliasResult::print(raw_ostream &os) const {
  static constexpr StringLiteral names[] = {"NoAlias", "MayAlias",
                                            "PartialAlias", "MustAlias"};
  os << names[kind];
}

void ModRefResult::print(raw_ostream &os) const {
  static constexpr StringLiteral names[] = {"NoModRef", "Ref", "Mod", "ModRef"};
  os << names[kind];
}

//===----------------------------------------------------------------------===//
// Allocations
//===----------------------------------------------------------------------===//

static constexpr unsigned maxUnderlyingValueDepth = 10;

// Collect the values that `value` may be along the control flow edges, through
// the arguments of blocks and the results of region operations.
static void collectUnderlyingValues(const Tables &t, Value value,
                                    unsigned depth, DenseSet<Value> &visited,
                                    SmallVectorImpl<Value> &output) {
  if (!visited.insert(value).second)
    return;
  if (depth == maxUnderlyingValueDepth) {
    output.push_back(value);
    return;
  }
  ++depth;

  if (BlockArgument arg = value.getAsArgument(t)) {
    Block block = arg.getOwner(t);
    // The regions of CIR operations take no inputs, so the argument of an entry
    // block stands for itself.
    if (block.isEntryBlock()) {
      output.push_back(arg);
      return;
    }
    for (auto it = block.pred_begin(), e = block.pred_end(); it != e; ++it) {
      auto branch = dyn_cast<BranchOpInterface>((*it).getTerminator());
      Value operand;
      if (branch)
        operand = branch.getSuccessorOperands(
            it.getSuccessorIndex())[arg.getArgNumber(t)];
      if (!operand) {
        output.push_back(arg);
        return;
      }
      collectUnderlyingValues(t, operand, depth, visited, output);
    }
    return;
  }

  OpResult result(value);
  auto branch = dyn_cast<RegionBranchOpInterface>(result.getOwner(t));
  if (!branch) {
    output.push_back(result);
    return;
  }
  RegionSuccessor parent = RegionSuccessor::parent();
  SmallVector<RegionBranchPoint> predecessors;
  branch.getPredecessors(parent, predecessors);
  for (RegionBranchPoint point : predecessors)
    collectUnderlyingValues(
        t,
        branch.getSuccessorOperands(point, parent)[result.getResultNumber(t)],
        depth, visited, output);
}

// If the operation that defines `value` allocates the memory it points to, set
// `scope` to the operation that bounds the lifetime of the memory.
static bool isAllocation(const Tables &t, Value value, Operation &scope) {
  Operation op = value.getDefiningOp(t);
  SmallVector<MemoryEffects::EffectInstance> effects;
  if (!op || !getMemoryEffects(op, effects))
    return false;
  auto *alloc =
      llvm::find_if(effects, [&](const MemoryEffects::EffectInstance &effect) {
        return isa<MemoryEffects::Allocate>(effect.getEffect()) &&
               effect.getValue() == value;
      });
  if (alloc == effects.end())
    return false;

  if (alloc->getResource() ==
      SideEffects::AutomaticAllocationScopeResource::get()) {
    scope = op.getParentOp();
    while (scope && !scope.hasTrait(OpTrait::AutomaticAllocationScope))
      scope = scope.getParentOp();
  } else {
    // TODO: Check whether the memory is freed on all paths or not captured. For
    // now assume that a pointer does not escape the function.
    scope = op.getParentOfType<FunctionOpInterface>();
  }
  return true;
}

// Alias two underlying values, from what allocates them.
static AliasResult aliasUnderlying(const Tables &t, Value lhs, Value rhs) {
  if (lhs == rhs)
    return AliasResult::MustAlias;

  Operation lhsScope, rhsScope;
  bool lhsAlloc = isAllocation(t, lhs, lhsScope);
  bool rhsAlloc = isAllocation(t, rhs, rhsScope);
  if (lhsAlloc && rhsAlloc)
    return AliasResult::NoAlias;
  if (!lhsAlloc && !rhsAlloc)
    return AliasResult::MayAlias;
  if (rhsAlloc) {
    std::swap(lhs, rhs);
    lhsScope = rhsScope;
  }

  // An allocation is distinct from any constant address.
  Operation rhsOp = rhs.getDefiningOp(t);
  if (rhsOp && rhsOp.hasTrait(OpTrait::ConstantLike))
    return AliasResult::NoAlias;
  // It is also distinct from what exists before the scope is entered: a value
  // defined above the scope, or an argument of its entry block.
  if (lhsScope) {
    Operation rhsParentOp = rhs.getParentRegion(t).getParentOp();
    if (rhsParentOp.isProperAncestor(lhsScope))
      return AliasResult::NoAlias;
    if (rhsParentOp == lhsScope && rhs.isArgument(t) &&
        rhs.getParentBlock(t).isEntryBlock())
      return AliasResult::NoAlias;
  }
  return AliasResult::MayAlias;
}

static AliasResult aliasAllocations(const Tables &t, Value lhs, Value rhs) {
  SmallVector<Value, 8> lhsValues, rhsValues;
  DenseSet<Value> visited;
  collectUnderlyingValues(t, lhs, 0, visited, lhsValues);
  visited.clear();
  collectUnderlyingValues(t, rhs, 0, visited, rhsValues);

  // Nothing is collected for a value that only cycles through blocks.
  std::optional<AliasResult> result;
  for (Value l : lhsValues)
    for (Value r : rhsValues) {
      AliasResult next = aliasUnderlying(t, l, r);
      result = result ? result->merge(next) : next;
    }
  return result.value_or(AliasResult::MayAlias);
}

//===----------------------------------------------------------------------===//
// Pointer offsets
//===----------------------------------------------------------------------===//

static constexpr unsigned maxLookupDepth = 6;

// Return the size in bytes of type, or std::nullopt when that size isn't
// statically known (void, function types, incomplete records, ...).
static std::optional<int64_t> getTypeSizeInBytes(Type type,
                                                 const DataLayout &dataLayout) {
  if (!cir::isSized(type))
    return std::nullopt;

  llvm::TypeSize size = dataLayout.getTypeSize(type);
  if (size.isScalable())
    return std::nullopt;
  return size.getFixedValue();
}

// Return the number of bytes an access through `ptr` touches, that is, the
// size of its pointee type.
static std::optional<int64_t> getAccessSize(const Tables &t, Value ptr,
                                            const DataLayout &dataLayout) {
  auto ptrTy = dyn_cast<PointerType>(ptr.getType(t));
  if (!ptrTy)
    return std::nullopt;
  return getTypeSizeInBytes(ptrTy.getPointee(), dataLayout);
}

// If `val` is a constant integer that fits in an int64_t, return its value.
// The constant is interpreted according to the signedness of its type.
static std::optional<int64_t> getConstantIndex(const Tables &t, Value val) {
  auto constOp = dyn_cast_if_present<ConstantOp>(val.getDefiningOp(t));
  if (!constOp)
    return std::nullopt;

  auto intAttr = dyn_cast<IntAttr>(constOp.getValue());
  if (!intAttr)
    return std::nullopt;

  APInt value = intAttr.getValue();
  if (intAttr.isSigned())
    return value.trySExtValue();
  return value.tryZExtValue();
}

// Return `count * size`, or std::nullopt if either input is unknown or the
// product overflows.
static std::optional<int64_t> scaleOffset(std::optional<int64_t> count,
                                          std::optional<int64_t> size) {
  if (!count || !size)
    return std::nullopt;
  auto [product, overflow] = llvm::MulOverflow(*count, *size);
  if (overflow)
    return std::nullopt;
  return product;
}

// Add `delta` bytes to `offset`, making the offset unknown if `delta` is
// unknown or if the sum overflows.
static void addToOffset(std::optional<int64_t> &offset,
                        std::optional<int64_t> delta) {
  if (!offset)
    return;
  if (!delta) {
    offset.reset();
    return;
  }
  auto [sum, overflow] = llvm::AddOverflow(*offset, *delta);
  if (overflow)
    offset.reset();
  else
    offset = sum;
}

namespace {
// A pointer expressed as a byte offset into the object it points into.
struct PointerOffset {
  // The value the pointer was traced back to. This is an allocation, a block
  // argument, or the result of an operation this analysis cannot look through.
  Value base;

  // Byte offset of the pointer from the start of `base`. The offset can be
  // negative. If this is std::nullopt, the offset is not a compile-time
  // constant.
  std::optional<int64_t> offset;
};
} // namespace

// Trace `val` back to the object it points into, accumulating the byte offset
// of `val` from the start of that object.
//
// The walk stops at a block argument, at an allocation, or at any operation
// whose result cannot be described as an offset from one of its operands. The
// returned base and offset always describe `val`, even when the walk stops
// early because the depth limit was reached.
//
// Operations contributing an offset that isn't a compile-time constant (a
// dynamic cir.ptr_stride index, for example) are still traced through, leaving
// the offset unknown. Knowing which object a pointer points into is useful
// even when the offset within that object is not known.
static PointerOffset decomposePointer(const Tables &t, Value val,
                                      const DataLayout &dataLayout) {
  std::optional<int64_t> offset = 0;

  for (unsigned depth = 0; depth < maxLookupDepth; ++depth) {
    Operation defOp = val.getDefiningOp(t);
    if (!defOp)
      break; // Block argument, e.g. a function parameter.

    // Bitcasts and address-space casts don't change the address, and
    // array_to_ptrdecay produces a pointer to the first element of the array.
    if (auto castOp = dyn_cast<CastOp>(defOp)) {
      if (castOp.isAllocaPreservingCast() ||
          castOp.getKind() == CastKind::array_to_ptrdecay) {
        val = castOp.getSrc();
        continue;
      }
      break;
    }

    // A stride moves the pointer by `stride * sizeof(pointee)` bytes.
    if (auto strideOp = dyn_cast<PtrStrideOp>(defOp)) {
      addToOffset(offset,
                  scaleOffset(getConstantIndex(t, strideOp.getStride()),
                              getTypeSizeInBytes(strideOp.getElementType(),
                                                 dataLayout)));
      val = strideOp.getBase();
      continue;
    }

    // A record member sits at a fixed offset given by the record layout.
    if (auto memberOp = dyn_cast<GetMemberOp>(defOp)) {
      auto recordTy = cast<RecordType>(memberOp.getAddrTy().getPointee());
      std::optional<int64_t> memberOffset;
      if (!recordTy.isIncomplete())
        memberOffset =
            recordTy.getElementOffset(dataLayout, memberOp.getIndex());
      addToOffset(offset, memberOffset);
      val = memberOp.getAddr();
      continue;
    }

    // An array element sits at `index * sizeof(element)` bytes into the array.
    if (auto elementOp = dyn_cast<GetElementOp>(defOp)) {
      addToOffset(offset,
                  scaleOffset(getConstantIndex(t, elementOp.getIndex()),
                              getTypeSizeInBytes(elementOp.getElementType(),
                                                 dataLayout)));
      val = elementOp.getBase();
      continue;
    }

    // A base class subobject starts the given number of bytes into the derived
    // object. This may return null if the input is null, but accessing memory
    // based on that null pointer would be UB, so we always assume non-null
    // here.
    if (auto baseOp = dyn_cast<BaseClassAddrOp>(defOp)) {
      addToOffset(offset, int64_t(baseOp.getOffset()));
      val = baseOp.getSrcAddr();
      continue;
    }

    // Conversely, the derived object starts that many bytes before the base
    // subobject, so the offset is applied as a negative adjustment. This may
    // return null if the input is null, but accessing memory based on that null
    // pointer would be UB, so we always assume non-null here.
    if (auto derivedOp = dyn_cast<DerivedClassAddrOp>(defOp)) {
      addToOffset(offset, -int64_t(derivedOp.getOffset()));
      val = derivedOp.getSrcAddr();
      continue;
    }

    // The real part of a complex value is at offset zero, the imaginary part
    // right behind it.
    if (auto realOp = dyn_cast<ComplexRealPtrOp>(defOp)) {
      val = realOp.getOperand();
      continue;
    }
    if (auto imagOp = dyn_cast<ComplexImagPtrOp>(defOp)) {
      auto ptrTy = cast<PointerType>(imagOp.getOperand().getType(t));
      auto complexTy = cast<ComplexType>(ptrTy.getPointee());
      addToOffset(offset,
                  getTypeSizeInBytes(complexTy.getElementType(), dataLayout));
      val = imagOp.getOperand();
      continue;
    }

    break; // Not expressible as an offset from another pointer.
  }

  return {val, offset};
}

// Return true if `lhs` and `rhs` are provably different objects.
//
// TODO: Extend to cover global addresses, function arguments with noalias, and
// heap allocations.
static bool areDistinctObjects(const Tables &t, Value lhs, Value rhs) {
  // Distinct cir.alloca ops allocate distinct storage.
  return lhs != rhs && isa_and_present<AllocaOp>(lhs.getDefiningOp(t)) &&
         isa_and_present<AllocaOp>(rhs.getDefiningOp(t));
}

//===----------------------------------------------------------------------===//
// AliasAnalysis
//===----------------------------------------------------------------------===//

AliasAnalysis::AliasAnalysis(Operation op)
    : tables(op), dataLayout(isa<Module>(op) ? cast<Module>(op)
                                             : op.getParentOfType<Module>()) {}

AliasResult AliasAnalysis::alias(Value lhs, Value rhs) {
  LDBG() << "Checking alias between values " << lhs.getId() << " and "
         << rhs.getId();

  if (lhs == rhs)
    return AliasResult::MustAlias;
  AliasResult result = aliasAllocations(tables, lhs, rhs);
  if (!result.isMay())
    return result;

  PointerOffset lhsPtr = decomposePointer(tables, lhs, dataLayout);
  PointerOffset rhsPtr = decomposePointer(tables, rhs, dataLayout);
  if (lhsPtr.base != rhsPtr.base)
    return areDistinctObjects(tables, lhsPtr.base, rhsPtr.base)
               ? AliasResult::NoAlias
               : AliasResult::MayAlias;

  // Both pointers point into the same object, so their offsets can be compared
  // directly.
  if (!lhsPtr.offset || !rhsPtr.offset)
    return AliasResult::MayAlias;

  // Equal offsets means both pointers start at exactly the same address, which
  // is all MustAlias claims. How many bytes each access touches doesn't matter.
  if (*lhsPtr.offset == *rhsPtr.offset)
    return AliasResult::MustAlias;

  // The pointers start at different addresses, so whether they overlap depends
  // on how far each access reaches.
  std::optional<int64_t> lhsSize = getAccessSize(tables, lhs, dataLayout);
  std::optional<int64_t> rhsSize = getAccessSize(tables, rhs, dataLayout);
  if (!lhsSize || !rhsSize)
    return AliasResult::MayAlias;

  auto [lhsEnd, lhsOverflow] = llvm::AddOverflow(*lhsPtr.offset, *lhsSize);
  auto [rhsEnd, rhsOverflow] = llvm::AddOverflow(*rhsPtr.offset, *rhsSize);
  if (lhsOverflow || rhsOverflow)
    return AliasResult::MayAlias;
  if (lhsEnd <= *rhsPtr.offset || rhsEnd <= *lhsPtr.offset)
    return AliasResult::NoAlias;
  return AliasResult::PartialAlias;
}

ModRefResult AliasAnalysis::getModRef(Operation op, Value location) {
  // An operation whose effects are those of nested operations fails this too.
  SmallVector<MemoryEffects::EffectInstance> effects;
  if (!getMemoryEffects(op, effects))
    return ModRefResult::getModAndRef();

  ModRefResult result = ModRefResult::getNoModRef();
  for (const MemoryEffects::EffectInstance &effect : effects) {
    // Allocating or freeing memory neither reads nor writes it.
    bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
    if (!isRead && !isa<MemoryEffects::Write>(effect.getEffect()))
      continue;
    // An access through a pointer cannot touch a non-addressable resource.
    Value affected = effect.getValue();
    if (affected ? alias(affected, location).isNo()
                 : !effect.getResource()->isAddressable())
      continue;
    result =
        result.merge(isRead ? ModRefResult::getRef() : ModRefResult::getMod());
  }
  LDBG() << "getModRef: " << op.getName() << " on value " << location.getId()
         << ": " << result;
  return result;
}
