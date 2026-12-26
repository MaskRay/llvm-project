//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CIR attributes to LLVM constants. A constant is built from its elements up,
// and its type follows from theirs: it can differ from the declared one for
// flexible array members, unions, and arrays that end in many zeros.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/Constants.h"

using namespace cir;
using namespace cir::direct;
using llvm::Constant;

// The fewest trailing zeros of an array that become a member of their own.
static constexpr unsigned minSplitTrailingZeros = 8;

namespace {
class ConstantLowering {
public:
  // With `split`, an array that ends in many zeros becomes a struct of its
  // explicit elements and a zero-initialized array.
  ConstantLowering(ModuleLowering &m, Location loc, bool split)
      : m(m), dl(m.llvmModule.getDataLayout()), folder(dl), loc(loc),
        split(split) {}

  // Null after an error. Scalars have their type in memory if `inMemory`.
  Constant *lower(Attribute attr, bool inMemory);
  Constant *lowerRelativeVTables(VTableAttr attr, llvm::GlobalVariable &var,
                                 bool isLocal);

private:
  Constant *lowerInt(IntAttr attr, bool inMemory);
  Constant *lowerArray(ConstArrayAttr attr);
  Constant *lowerRecord(ConstRecordAttr attr);
  Constant *lowerStruct(llvm::StructType *type, ArrayRef<Constant *> members);
  Constant *lowerUnion(UnionType type, llvm::StructType *llvmType,
                       Constant *member);
  Constant *lowerVector(ConstVectorAttr attr, bool inMemory);
  Constant *lowerGlobalView(GlobalViewAttr attr);
  Constant *lowerGlobalOffset(GlobalOffsetAttr attr);
  Constant *castAddress(Constant *addr, Type type);
  // The struct of the type of `attr` that has `data`.
  Constant *lowerFields(Type type, ArrayAttr data);
  Constant *getRTTIProxy(llvm::GlobalValue *rtti, llvm::GlobalVariable &vtable,
                         bool isLocal);

  // Null after an error if the type is not supported.
  llvm::Type *convertType(Type type, bool inMemory) {
    llvm::Type *result =
        inMemory ? m.convertTypeForMemory(type) : m.convertType(type);
    if (!result)
      (void)m.typeError(loc, type);
    return result;
  }
  Constant *cast(llvm::Instruction::CastOps op, Constant *c, llvm::Type *type) {
    return c->getType() == type
               ? c
               : llvm::cast<Constant>(folder.FoldCast(op, c, type));
  }
  Constant *getBytes(uint64_t size) {
    return Constant::getNullValue(
        llvm::ArrayType::get(llvm::Type::getInt8Ty(m.ctx), size));
  }
  llvm::IntegerType *getIntPtrTy() {
    return llvm::IntegerType::get(m.ctx, dl.getPointerSizeInBits());
  }

  ModuleLowering &m;
  const llvm::DataLayout &dl;
  llvm::TargetFolder folder;
  Location loc;
  bool split;
};
} // namespace

Constant *ConstantLowering::lower(Attribute attr, bool inMemory) {
  using R = Constant *;
  auto fill = [&](Type type, auto get) -> R {
    llvm::Type *llvmType = convertType(type, inMemory);
    return llvmType ? get(llvmType) : nullptr;
  };
  return TypeSwitch<Attribute, R>(attr)
      .Case([&](IntAttr a) { return lowerInt(a, inMemory); })
      .Case([&](BoolAttr a) {
        return fill(a.getType(), [&](llvm::Type *type) {
          return llvm::ConstantInt::get(type, a.getValue());
        });
      })
      .Case([&](FPAttr a) {
        return fill(a.getType(), [&](llvm::Type *type) {
          return llvm::ConstantFP::get(type, a.getValue());
        });
      })
      .Case([&](ZeroAttr a) {
        return fill(a.getType(), [](llvm::Type *type) {
          return Constant::getNullValue(type);
        });
      })
      .Case([&](UndefAttr a) {
        return fill(a.getType(), [](llvm::Type *type) {
          return llvm::UndefValue::get(type);
        });
      })
      .Case([&](PoisonAttr a) {
        return fill(a.getType(), [](llvm::Type *type) {
          return llvm::PoisonValue::get(type);
        });
      })
      .Case([&](ConstComplexAttr a) -> R {
        Constant *real = lower(a.getReal(), /*inMemory=*/false);
        Constant *imag = lower(a.getImag(), /*inMemory=*/false);
        return real && imag ? llvm::ConstantStruct::getAnon({real, imag})
                            : nullptr;
      })
      .Case([&](ConstPtrAttr a) {
        return fill(a.getType(), [&](llvm::Type *type) {
          if (a.isNullValue())
            return Constant::getNullValue(type);
          return cast(llvm::Instruction::IntToPtr,
                      llvm::ConstantInt::getSigned(getIntPtrTy(),
                                                   a.getValue().getInt(),
                                                   /*ImplicitTrunc=*/true),
                      type);
        });
      })
      .Case([&](VTableOffsetAttr a) {
        return fill(a.getType(), [&](llvm::Type *type) {
          if (!a.getValue())
            return Constant::getNullValue(type);
          return cast(llvm::Instruction::IntToPtr,
                      llvm::ConstantInt::getSigned(getIntPtrTy(), a.getValue()),
                      type);
        });
      })
      .Case([&](BlockAddrInfoAttr a) -> R { return m.getBlockAddress(a, loc); })
      .Case([&](BlockAddrDiffAttr a) -> R {
        auto getAddress = [&](LabelAttr label) -> R {
          R addr = m.getBlockAddress(
              BlockAddrInfoAttr::get(a.getContext(), a.getFunc().getValue(),
                                     label),
              loc);
          return addr ? cast(llvm::Instruction::PtrToInt, addr, getIntPtrTy())
                      : nullptr;
        };
        R lhs = getAddress(a.getLhsLabel()), rhs = getAddress(a.getRhsLabel());
        if (!lhs || !rhs)
          return nullptr;
        // The backend only recognizes a truncation of the difference.
        return cast(llvm::Instruction::Trunc,
                    llvm::ConstantExpr::getSub(lhs, rhs),
                    m.convertType(a.getType()));
      })
      .Case([&](ConstArrayAttr a) { return lowerArray(a); })
      .Case([&](ConstRecordAttr a) { return lowerRecord(a); })
      .Case([&](ConstVectorAttr a) { return lowerVector(a, inMemory); })
      .Case([&](GlobalViewAttr a) { return lowerGlobalView(a); })
      .Case([&](GlobalOffsetAttr a) { return lowerGlobalOffset(a); })
      .Case(
          [&](TypeInfoAttr a) { return lowerFields(a.getType(), a.getData()); })
      .Case([&](VTableAttr a) { return lowerFields(a.getType(), a.getData()); })
      .Default([&](Attribute a) -> R {
        emitError(loc) << "unsupported initializer '" << a << "'";
        return nullptr;
      });
}

Constant *ConstantLowering::lowerInt(IntAttr attr, bool inMemory) {
  auto type = llvm::dyn_cast<IntType>(attr.getType());
  if (!inMemory || !type || !type.isBitInt()) {
    llvm::Type *llvmType = convertType(attr.getType(), inMemory);
    return llvmType ? llvm::ConstantInt::get(llvmType, attr.getValue())
                    : nullptr;
  }
  unsigned bits = type.getStorageTypeWidth(m.dl);
  APInt value =
      type.isSigned() ? attr.getValue().sext(bits) : attr.getValue().zext(bits);
  if (!m.isSplitStorageBitInt(type))
    return llvm::ConstantInt::get(m.ctx, value);
  if (dl.isBigEndian())
    value = value.byteSwap();
  SmallVector<uint8_t> bytes;
  for (unsigned i = 0; i != bits; i += 8)
    bytes.push_back(value.extractBitsAsZExtValue(8, i));
  return llvm::ConstantDataArray::get(m.ctx, bytes);
}

Constant *ConstantLowering::lowerArray(ConstArrayAttr attr) {
  auto type = llvm::cast<ArrayType>(attr.getType());
  llvm::Type *elementTy = convertType(type.getElementType(), /*inMemory=*/true);
  if (!elementTy)
    return nullptr;

  SmallVector<Constant *> elements;
  if (auto str = llvm::dyn_cast<StringAttr>(attr.getElts())) {
    if (elementTy->isIntegerTy(8)) {
      std::string bytes = str.str();
      bytes.resize(type.getSize());
      return llvm::ConstantDataArray::getString(m.ctx, bytes,
                                                /*AddNull=*/false);
    }
    for (unsigned char c : str.getValue())
      elements.push_back(llvm::ConstantInt::get(elementTy, c));
  } else {
    Type base = type;
    while (auto array = llvm::dyn_cast<ArrayType>(base))
      base = array.getElementType();
    bool zeroUndef = llvm::isa<IntType, BoolType, FPTypeInterface>(base);
    for (Attribute element : llvm::cast<ArrayAttr>(attr.getElts())) {
      if (zeroUndef && llvm::isa<UndefAttr>(element))
        element = ZeroAttr::get(llvm::cast<UndefAttr>(element).getType());
      elements.push_back(lower(element, /*inMemory=*/true));
      if (!elements.back())
        return nullptr;
    }
  }

  llvm::Type *commonTy = elementTy;
  auto getElementTy = [](Constant *c) { return c->getType(); };
  bool isUniform = llvm::all_equal(llvm::map_range(elements, getElementTy));
  if (!elements.empty())
    commonTy = isUniform ? elements[0]->getType() : nullptr;

  unsigned trailingZeros = attr.getTrailingZerosNum();
  if (split && !elements.empty() && trailingZeros >= minSplitTrailingZeros) {
    if (commonTy && elements.size() >= minSplitTrailingZeros)
      elements = {llvm::ConstantArray::get(
          llvm::ArrayType::get(commonTy, elements.size()), elements)};
    elements.push_back(Constant::getNullValue(
        llvm::ArrayType::get(commonTy ? commonTy : elementTy, trailingZeros)));
    return llvm::ConstantStruct::getAnon(elements, /*Packed=*/true);
  }

  // More elements than the type has initialize a flexible array member.
  uint64_t size = std::max<uint64_t>(type.getSize(), elements.size());
  if (elements.empty())
    return Constant::getNullValue(llvm::ArrayType::get(elementTy, size));
  if (elements.size() != size) {
    if (commonTy != elementTy)
      commonTy = nullptr;
    elements.resize(size, Constant::getNullValue(elementTy));
  }
  if (commonTy)
    return llvm::ConstantArray::get(llvm::ArrayType::get(commonTy, size),
                                    elements);
  return llvm::ConstantStruct::getAnon(elements, /*Packed=*/true);
}

Constant *ConstantLowering::lowerRecord(ConstRecordAttr attr) {
  auto *type = llvm::cast_or_null<llvm::StructType>(
      convertType(attr.getType(), /*inMemory=*/true));
  if (!type)
    return nullptr;
  SmallVector<Constant *> members;
  for (Attribute member : attr.getMembers()) {
    members.push_back(lower(member, /*inMemory=*/true));
    if (!members.back())
      return nullptr;
  }
  if (type->getNumElements() == 0)
    return Constant::getNullValue(type);
  if (auto unionTy = llvm::dyn_cast<UnionType>(attr.getType())) {
    assert(members.size() == 1 && "a union has one active member");
    return lowerUnion(unionTy, type, members[0]);
  }
  return lowerStruct(type, members);
}

// Whether packing a struct that ends in a flexible array member removes the
// padding at its end without moving a member.
static bool shouldPack(const llvm::DataLayout &dl,
                       ArrayRef<Constant *> members) {
  llvm::Align maxAlign;
  uint64_t size = 0;
  for (Constant *member : members) {
    llvm::Align align = dl.getABITypeAlign(member->getType());
    if (!llvm::isAligned(align, size))
      return false;
    maxAlign = std::max(maxAlign, align);
    size += dl.getTypeAllocSize(member->getType());
  }
  return !llvm::isAligned(maxAlign, size);
}

Constant *ConstantLowering::lowerStruct(llvm::StructType *type,
                                        ArrayRef<Constant *> members) {
  SmallVector<Constant *> body;
  uint64_t offset = 0;
  bool changed = false, packed = type->isPacked();
  for (auto [i, member] : llvm::enumerate(members)) {
    llvm::Align align =
        packed ? llvm::Align() : dl.getABITypeAlign(member->getType());
    if (member->getType() != type->getElementType(i)) {
      changed = true;
      // A union can be less aligned than its declared type.
      uint64_t declared = dl.getStructLayout(type)->getElementOffset(i);
      if (llvm::alignTo(offset, align) != declared) {
        body.push_back(getBytes(declared - offset));
        offset = declared;
      }
    }
    body.push_back(member);
    offset =
        llvm::alignTo(offset, align) + dl.getTypeAllocSize(member->getType());
  }
  for (unsigned i = members.size(), e = type->getNumElements(); i != e; ++i)
    body.push_back(Constant::getNullValue(type->getElementType(i)));
  if (!changed)
    return llvm::ConstantStruct::get(type, body);

  auto *last = llvm::dyn_cast<llvm::ArrayType>(type->elements().back());
  if (last && last->getNumElements() == 0 && body.back()->getType() != last) {
    // The initializer of the flexible array member extends the struct.
    packed |= shouldPack(dl, body);
  } else if (uint64_t size = dl.getTypeAllocSize(type); offset < size) {
    body.push_back(getBytes(size - offset));
  }
  return llvm::ConstantStruct::getAnon(m.ctx, body, packed);
}

// A union has the type of its most aligned member, but `member` can be another.
Constant *ConstantLowering::lowerUnion(UnionType type,
                                       llvm::StructType *llvmType,
                                       Constant *member) {
  SmallVector<Constant *, 2> body = {member};
  if (member->getType() == llvmType->getElementType(0)) {
    if (llvmType->getNumElements() == 2)
      body.push_back(Constant::getNullValue(llvmType->getElementType(1)));
    return llvm::ConstantStruct::get(llvmType, body);
  }
  uint64_t size = m.dl.getTypeSize(type);
  uint64_t memberSize = dl.getTypeAllocSize(member->getType());
  if (memberSize < size)
    body.push_back(getBytes(size - memberSize));
  return llvm::ConstantStruct::getAnon(m.ctx, body, type.getPacked());
}

Constant *ConstantLowering::lowerVector(ConstVectorAttr attr, bool inMemory) {
  auto type = llvm::cast<VectorType>(attr.getType());
  SmallVector<Constant *> elements;
  for (Attribute element : attr.getElts()) {
    elements.push_back(lower(element, /*inMemory=*/false));
    if (!elements.back())
      return nullptr;
  }
  if (inMemory && llvm::isa<BoolType>(type.getElementType())) {
    APInt bits(type.getBoolStorageWidth(), 0);
    for (auto [i, element] : llvm::enumerate(elements))
      if (element->isOneValue())
        bits.setBit(dl.isBigEndian() ? elements.size() - 1 - i : i);
    return llvm::ConstantInt::get(m.ctx, bits);
  }
  return llvm::ConstantVector::get(elements);
}

Constant *ConstantLowering::lowerFields(Type type, ArrayAttr data) {
  auto *llvmType = llvm::cast_or_null<llvm::StructType>(
      convertType(type, /*inMemory=*/true));
  if (!llvmType)
    return nullptr;
  SmallVector<Constant *> fields;
  for (Attribute field : data) {
    fields.push_back(lower(field, /*inMemory=*/true));
    if (!fields.back())
      return nullptr;
  }
  if (!llvm::equal(llvmType->elements(), fields,
                   [](llvm::Type *fieldTy, Constant *field) {
                     return fieldTy == field->getType();
                   })) {
    emitError(loc) << "the fields of the constant do not match its type "
                   << type;
    return nullptr;
  }
  return llvm::ConstantStruct::get(llvmType, fields);
}

//===----------------------------------------------------------------------===//
// Addresses
//===----------------------------------------------------------------------===//

Constant *ConstantLowering::castAddress(Constant *addr, Type type) {
  llvm::Type *llvmType = convertType(type, /*inMemory=*/false);
  if (!llvmType)
    return nullptr;
  // The Itanium ABI represents a method pointer by an integer.
  if (llvm::isa<IntType>(type))
    return cast(llvm::Instruction::PtrToInt, addr, llvmType);
  if (!llvm::isa<PointerType, VPtrType, VTableEntryType>(type)) {
    emitError(loc) << "unsupported constant type " << type;
    return nullptr;
  }
  if (llvm::isa<VPtrType>(type) || addr->getType() == llvmType)
    return addr;
  return cast(llvm::Instruction::AddrSpaceCast, addr, llvmType);
}

Constant *ConstantLowering::lowerGlobalView(GlobalViewAttr attr) {
  llvm::GlobalValue *global = attr.getAddressPoint()
                                  ? m.getVTable(attr.getSymbol(), loc)
                                  : m.getGlobalValue(attr.getSymbol(), loc);
  if (!global)
    return nullptr;
  if (!attr.getIndices())
    return castAddress(global, attr.getType());

  // The indices are those of the CIR type. The type of the initializer can
  // differ.
  Operation symbol = m.symbols.lookup(attr.getSymbol().getAttr());
  llvm::Type *type;
  if (auto var = llvm::dyn_cast<GlobalOp>(symbol))
    type = convertType(var.getSymType(), /*inMemory=*/true);
  else
    type = convertType(llvm::cast<FuncOp>(symbol).getFunctionType(),
                       /*inMemory=*/false);
  if (!type)
    return nullptr;

  auto *i32Ty = llvm::Type::getInt32Ty(m.ctx);
  SmallVector<Constant *> indices;
  if (type->isAggregateType())
    indices.push_back(llvm::ConstantInt::get(i32Ty, 0));
  for (Attribute index : attr.getIndices())
    indices.push_back(llvm::ConstantInt::getSigned(
        i32Ty, llvm::cast<IntegerAttr>(index).getInt()));

  Constant *addr;
  if (attr.getAddressPoint())
    addr = m.getVTableAddressPoint(
        type, global, llvm::cast<IntegerAttr>(attr.getIndices()[0]).getInt(),
        llvm::cast<IntegerAttr>(attr.getIndices()[1]).getInt(), loc);
  else if (llvm::GetElementPtrInst::getIndexedType(
               type, ArrayRef<Constant *>(indices)))
    addr = llvm::ConstantFoldConstant(
        llvm::ConstantExpr::getGetElementPtr(dl, type, global, indices), dl);
  else {
    // Only the largest member of a union is in its LLVM type.
    emitError(loc) << "cannot index "
                   << llvm::cast<SymbolOpInterface>(symbol).getNameAttr()
                   << " with " << attr.getIndices();
    return nullptr;
  }
  return addr ? castAddress(addr, attr.getType()) : nullptr;
}

llvm::Constant *ModuleLowering::getVTableAddressPoint(llvm::Type *groupTy,
                                                      llvm::GlobalValue *group,
                                                      uint64_t vtable,
                                                      int64_t slot,
                                                      Location loc) {
  auto *groupStruct = llvm::dyn_cast<llvm::StructType>(groupTy);
  auto *type =
      groupStruct && vtable < groupStruct->getNumElements()
          ? llvm::dyn_cast<llvm::ArrayType>(groupStruct->getElementType(vtable))
          : nullptr;
  if (!type || !type->getNumElements()) {
    emitError(loc) << "no vtable at index " << vtable << " of '"
                   << group->getName() << "'";
    return nullptr;
  }
  const llvm::DataLayout &layout = llvmModule.getDataLayout();
  int64_t slotSize = layout.getTypeAllocSize(type->getElementType());
  int64_t offset = slot * slotSize;
  int64_t size = type->getNumElements() * slotSize;
  unsigned bits = layout.getIndexSizeInBits(0);
  // The pointer can only access that one vtable of the group.
  llvm::ConstantRange inRange(APInt(bits, -offset, /*isSigned=*/true),
                              APInt(bits, size - offset, /*isSigned=*/true));
  auto *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Constant *indices[] = {llvm::ConstantInt::get(i32Ty, 0),
                               llvm::ConstantInt::get(i32Ty, vtable),
                               llvm::ConstantInt::getSigned(i32Ty, slot)};
  return llvm::ConstantFoldConstant(
      llvm::ConstantExpr::getGetElementPtr(layout, groupTy, group, indices,
                                           llvm::GEPNoWrapFlags::inBounds(),
                                           inRange),
      layout);
}

Constant *ConstantLowering::lowerGlobalOffset(GlobalOffsetAttr attr) {
  llvm::GlobalValue *global = m.getGlobalValue(attr.getSymbol(), loc);
  if (!global)
    return nullptr;
  Constant *offset = llvm::ConstantInt::getSigned(llvm::Type::getInt64Ty(m.ctx),
                                                  attr.getOffset());
  Constant *addr = llvm::ConstantExpr::getPtrAdd(
      global, offset,
      attr.getInbounds() ? llvm::GEPNoWrapFlags::inBounds()
                         : llvm::GEPNoWrapFlags::none());
  return castAddress(llvm::ConstantFoldConstant(addr, dl), attr.getType());
}

//===----------------------------------------------------------------------===//
// Relative layout vtables
//===----------------------------------------------------------------------===//

// The variable that holds the address of `rtti`. An RTTI object may be in
// another linkage unit, so a vtable refers to this local variable instead.
Constant *ConstantLowering::getRTTIProxy(llvm::GlobalValue *rtti,
                                         llvm::GlobalVariable &vtable,
                                         bool isLocal) {
  std::string name = (rtti->getName() + ".rtti_proxy").str();
  if (llvm::GlobalVariable *proxy = m.llvmModule.getNamedGlobal(name))
    return proxy;
  auto *proxy = new llvm::GlobalVariable(
      m.llvmModule, rtti->getType(), /*isConstant=*/true,
      isLocal ? llvm::GlobalValue::InternalLinkage
              : llvm::GlobalValue::LinkOnceODRLinkage,
      rtti, name, /*InsertBefore=*/&vtable, llvm::GlobalValue::NotThreadLocal,
      m.dl.target.globalsAddrSpace);
  proxy->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
  proxy->setDSOLocal(true);
  if (!isLocal) {
    proxy->setVisibility(llvm::GlobalValue::HiddenVisibility);
    proxy->setComdat(m.llvmModule.getOrInsertComdat(name));
  }
  // HWASan aliases can have different tags in each linkage unit, which would be
  // a duplicate symbol error.
  if (m.options && m.options.getSanitizeHwaddress()) {
    llvm::GlobalValue::SanitizerMetadata metadata;
    metadata.NoHWAddress = true;
    proxy->setSanitizerMetadata(metadata);
  }
  return proxy;
}

Constant *ConstantLowering::lowerRelativeVTables(VTableAttr attr,
                                                 llvm::GlobalVariable &var,
                                                 bool isLocal) {
  auto *type = llvm::cast_or_null<llvm::StructType>(
      convertType(attr.getType(), /*inMemory=*/true));
  if (!type)
    return nullptr;
  auto *i32Ty = llvm::Type::getInt32Ty(m.ctx);
  SmallVector<Constant *> vtables;
  for (auto [i, vtableAttr] : llvm::enumerate(attr.getData())) {
    auto vtable = llvm::cast<ConstArrayAttr>(vtableAttr);
    auto addrPoint = llvm::cast<AddressPointAttr>(attr.getAddressPoints()[i]);
    assert(addrPoint.getIndex() == int32_t(i) && "unordered address points");
    Constant *indices[] = {
        llvm::ConstantInt::get(i32Ty, 0), llvm::ConstantInt::get(i32Ty, i),
        llvm::ConstantInt::get(i32Ty, addrPoint.getOffset())};
    Constant *base =
        cast(llvm::Instruction::PtrToInt,
             llvm::ConstantExpr::getGetElementPtr(
                 dl, type, &var, indices, llvm::GEPNoWrapFlags::inBounds()),
             getIntPtrTy());

    SmallVector<Constant *> entries;
    for (Attribute entry : llvm::cast<ArrayAttr>(vtable.getElts())) {
      if (auto offset = llvm::dyn_cast<VTableOffsetAttr>(entry)) {
        entries.push_back(
            llvm::ConstantInt::getSigned(i32Ty, offset.getValue()));
        continue;
      }
      auto view = llvm::cast<GlobalViewAttr>(entry);
      assert(!view.getIndices() && "vtable entry refers into a symbol");
      llvm::GlobalValue *symbol = m.getGlobalValue(view.getSymbol(), loc);
      if (!symbol)
        return nullptr;
      while (auto *alias = llvm::dyn_cast<llvm::GlobalAlias>(symbol))
        symbol = llvm::cast<llvm::GlobalValue>(alias->getAliasee());
      Constant *target = llvm::isa<llvm::Function>(symbol)
                             ? llvm::DSOLocalEquivalent::get(symbol)
                             : getRTTIProxy(symbol, var, isLocal);
      entries.push_back(cast(
          llvm::Instruction::Trunc,
          llvm::ConstantExpr::getSub(
              cast(llvm::Instruction::PtrToInt, target, getIntPtrTy()), base),
          i32Ty));
    }
    auto *vtableTy = llvm::cast<llvm::ArrayType>(type->getElementType(i));
    entries.resize(vtableTy->getNumElements(),
                   Constant::getNullValue(vtableTy->getElementType()));
    vtables.push_back(llvm::ConstantArray::get(vtableTy, entries));
  }
  return llvm::ConstantStruct::get(type, vtables);
}

//===----------------------------------------------------------------------===//
// ModuleLowering
//===----------------------------------------------------------------------===//

llvm::Constant *ModuleLowering::lowerConstant(Attribute attr, Location loc) {
  return ConstantLowering(*this, loc, /*split=*/false)
      .lower(attr, /*inMemory=*/false);
}

llvm::Constant *ModuleLowering::lowerConstantForMemory(Attribute attr,
                                                       Location loc) {
  return ConstantLowering(*this, loc, /*split=*/false)
      .lower(attr, /*inMemory=*/true);
}

LogicalResult ModuleLowering::lowerGlobalInitializer(GlobalOp global) {
  auto &var = *llvm::cast<llvm::GlobalVariable>(
      getVTable(SymbolRefAttr::get(global.getSymNameAttr()), global.getLoc()));
  Attribute init = global.getInitialValueAttr();
  // An external variable without an initializer is a declaration, and an
  // extern_weak one cannot have an initializer.
  if (var.hasExternalWeakLinkage() || (!init && var.hasExternalLinkage()))
    return success();
  if (!init) {
    var.setInitializer(llvm::UndefValue::get(var.getValueType()));
    return success();
  }
  ConstantLowering lowering(*this, global.getLoc(), /*split=*/true);
  auto vtable = llvm::dyn_cast<VTableAttr>(init);
  llvm::Constant *c =
      vtable && dl.target.relativeVTables
          ? lowering.lowerRelativeVTables(vtable, var,
                                          isLocalLinkage(global.getLinkage()))
          : lowering.lower(init, /*inMemory=*/true);
  if (!c)
    return failure();
  // The type of a union or a split _BitInt can differ, and a flexible array
  // member adds to the size.
  const llvm::DataLayout &layout = llvmModule.getDataLayout();
  if (layout.getTypeAllocSize(c->getType()) <
      layout.getTypeAllocSize(var.getValueType()))
    return global.emitError("the initializer is smaller than type ")
           << global.getSymType();
  var.replaceInitializer(c);
  return success();
}
