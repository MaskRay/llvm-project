//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// OpenMP offloading. A target region is emitted as a function, the kernel,
// whose parameters are the captured variables. The compilation for the host
// also emits the maps of the region, which say what memory of the host a device
// needs a copy of. The one for a device emits only the kernels and what they
// use.
//
//===----------------------------------------------------------------------===//

#include "CIRGenOpenMPTarget.h"
#include "CIRGenCXXABI.h"
#include "CIRGenModule.h"

#include "clang/AST/DeclOpenMP.h"
#include "clang/AST/ExprOpenMP.h"
#include "clang/AST/StmtOpenMP.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/Frontend/OpenMP/OMPIRBuilder.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/VirtualFileSystem.h"

using namespace clang;
using namespace clang::CIRGen;
using llvm::omp::Directive;

//===----------------------------------------------------------------------===//
// Maps
//===----------------------------------------------------------------------===//

namespace {
using Components = OMPClauseMappableExprCommon::MappableExprComponentListRef;

class MapEmitter {
  CIRGenFunction &cgf;
  CIRGenModule &cgm;
  CIRGenBuilderTy &builder;
  // Null for a declare mapper.
  const OMPExecutableDirective *dir;
  OpenMPDirectiveKind kind;
  ArrayRef<OMPClause *> clauses;
  cir::Location loc;
  OMPMaps maps;

  struct Item {
    Components components;
    MapFlags flags;
    // Null for the default.
    const OMPDeclareMapperDecl *mapper;
  };
  // The items that are a part of the same variable or, with `attach`, of what
  // the same pointer points to.
  struct Group {
    // Null for `this`.
    const ValueDecl *vd;
    const Expr *attach;
    llvm::FoldingSetNodeID attachId;
    SmallVector<Item> items;
    // The first of its entries.
    std::optional<unsigned> entry;

    bool isAttachedTo(const VarDecl *var) const {
      const auto *ref = dyn_cast_or_null<DeclRefExpr>(
          attach ? attach->IgnoreParenImpCasts() : nullptr);
      return ref && ref->getDecl()->getCanonicalDecl() == var;
    }
  };
  SmallVector<Group> groups;

  void nyi(SourceLocation where, const Twine &what) {
    cgm.errorNYI(where, ("OpenMP " + what).str());
  }
  cir::Value getSize(uint64_t n) { return builder.getSInt64(n, loc); }
  cir::Value getPointerSize() {
    const ASTContext &ctx = cgm.getASTContext();
    return getSize(ctx.getTypeSizeInChars(ctx.VoidPtrTy).getQuantity());
  }
  cir::Value emitInt64(const Expr *e) {
    return builder.createIntCast(cgf.emitScalarExpr(e), cgf.sInt64Ty);
  }
  cir::Value toVoidPtr(cir::Value v) {
    // The parameters of a kernel have no address space.
    auto type = cir::cast<cir::PointerType>(v.getType());
    if (type.getAddrSpace())
      v = builder.createAddrSpaceCast(v,
                                      builder.getPointerTo(type.getPointee()));
    return builder.createPtrBitcast(v, builder.getVoidTy());
  }
  cir::Value getLiteral(cir::Value v) {
    return builder.createIntToPtr(v, builder.getVoidPtrTy());
  }
  static MapFlags getMemberOf(unsigned entry) {
    return static_cast<MapFlags>(uint64_t(entry + 1) << 48);
  }
  void addEntry(cir::Value base, cir::Value pointer, cir::Value size,
                MapFlags flags, const OMPDeclareMapperDecl *mapper = nullptr) {
    maps.mappers.push_back(mapper
                               ? cir::Attribute(cir::SymbolRefAttr::get(
                                     cgm.getOMPMapper(mapper).getSymNameAttr()))
                               : cir::Attribute(builder.getUnitAttr()));
    maps.bases.push_back(toVoidPtr(base));
    maps.pointers.push_back(toVoidPtr(pointer));
    maps.sizes.push_back(size);
    maps.types.push_back(static_cast<int64_t>(flags));
  }

  template <typename Clause> auto getClauses() {
    return OMPExecutableDirective::getClausesOfKind<Clause>(clauses);
  }
  void addItem(const ValueDecl *vd, Components components, MapFlags flags,
               const ValueDecl *mapper = nullptr);
  template <typename Clause>
  void collect(llvm::function_ref<MapFlags(const Clause &)> getFlags);
  void collectItems();
  cir::Value emitSize(QualType type);
  cir::Value emitSize(const Expr *e);
  std::pair<cir::Value, cir::Value>
  emitDescriptor(const Expr *e, const Expr *attach, unsigned &size);
  void emitGroup(Group &g, bool isParam);
  void emitGroups(const ValueDecl *vd, const CapturedStmt::Capture *capture,
                  const FieldDecl *field, const Expr *init);
  void emitDefault(const CapturedStmt::Capture &capture, const FieldDecl *field,
                   const Expr *init);
  void emitLambdaCaptures(const VarDecl *vd, const Expr *e, unsigned index);
  template <typename Clause> bool isListed(const ValueDecl *vd);
  bool isLiteralPointer(MapFlags flags);
  void addAttachedMembers(const CapturedStmt &cs);
  cir::Value emitCopy(const Expr *e, QualType type);
  template <typename Clause> void addDeviceVars(bool isPointer);

public:
  MapEmitter(CIRGenFunction &cgf, const OMPExecutableDirective &dir)
      : cgf(cgf), cgm(cgf.cgm), builder(cgf.getBuilder()), dir(&dir),
        kind(dir.getDirectiveKind()), clauses(dir.clauses()),
        loc(cgf.getLoc(dir.getSourceRange())) {}
  MapEmitter(CIRGenFunction &cgf, OMPDeclareMapperDecl &mapper)
      : cgf(cgf), cgm(cgf.cgm), builder(cgf.getBuilder()), dir(nullptr),
        kind(llvm::omp::OMPD_declare_mapper),
        clauses(mapper.clauselist_begin(), mapper.clauselist_size()),
        loc(cgf.getLoc(mapper.getSourceRange())) {}

  OMPMaps emitForKernel();
  OMPMaps emitForData();
};
} // namespace

static MapFlags getMotionFlags(OpenMPMapClauseKind kind) {
  switch (kind) {
  case OMPC_MAP_to:
    return MapFlags::OMP_MAP_TO;
  case OMPC_MAP_from:
    return MapFlags::OMP_MAP_FROM;
  case OMPC_MAP_tofrom:
    return MapFlags::OMP_MAP_TO | MapFlags::OMP_MAP_FROM;
  case OMPC_MAP_delete:
    return MapFlags::OMP_MAP_DELETE;
  default:
    return MapFlags::OMP_MAP_NONE;
  }
}

// The components of an item up to its variable or to `attach`.
static auto getPart(Components components, const Expr *attach) {
  return components.take_while([=](const auto &component) {
    return component.getAssociatedExpression() != attach;
  });
}

// Whether an item is a member of the variable or of what the pointer points to.
static bool isMember(Components components, const Expr *attach) {
  return llvm::any_of(getPart(components, attach), [](const auto &component) {
    return isa<MemberExpr>(component.getAssociatedExpression());
  });
}

void MapEmitter::addItem(const ValueDecl *vd, Components components,
                         MapFlags flags, const ValueDecl *mapper) {
  if (vd)
    vd = cast<ValueDecl>(vd->getCanonicalDecl());
  const Expr *attach =
      OMPClauseMappableExprCommon::findAttachPtrExpr(components, kind).first;
  llvm::FoldingSetNodeID id;
  if (attach)
    attach->IgnoreParenImpCasts()->Profile(id, cgm.getASTContext(),
                                           /*Canonical=*/true);
  auto it = llvm::find_if(groups, [&](const Group &g) {
    return g.vd == vd && !g.attach == !attach && g.attachId == id;
  });
  if (it == groups.end()) {
    groups.push_back({vd, attach, id, {}});
    it = std::prev(groups.end());
  }
  it->items.push_back(
      {components, flags, cast_or_null<OMPDeclareMapperDecl>(mapper)});
}

template <typename Clause>
void MapEmitter::collect(
    llvm::function_ref<MapFlags(const Clause &)> getFlags) {
  for (const auto *c : getClauses<Clause>())
    for (auto [vd, components, mapper] : c->component_lists())
      addItem(vd, components, getFlags(*c), mapper);
}

void MapEmitter::collectItems() {
  collect<OMPMapClause>([&](const OMPMapClause &c) {
    MapFlags flags = getMotionFlags(c.getMapType());
    if (c.isImplicit())
      flags |= MapFlags::OMP_MAP_IMPLICIT;
    for (OpenMPMapModifierKind modifier : c.getMapTypeModifiers())
      switch (modifier) {
      case OMPC_MAP_MODIFIER_always:
        flags |= MapFlags::OMP_MAP_ALWAYS;
        break;
      case OMPC_MAP_MODIFIER_close:
        flags |= MapFlags::OMP_MAP_CLOSE;
        break;
      case OMPC_MAP_MODIFIER_present:
        flags |= MapFlags::OMP_MAP_PRESENT;
        break;
      case OMPC_MAP_MODIFIER_ompx_hold:
        flags |= MapFlags::OMP_MAP_OMPX_HOLD;
        break;
      case OMPC_MAP_MODIFIER_unknown:
      case OMPC_MAP_MODIFIER_mapper:
        break;
      default:
        nyi(c.getBeginLoc(), "map modifier");
      }
    return flags;
  });
  auto getFlags = [&](const auto &c, MapFlags flags) {
    for (OpenMPMotionModifierKind modifier : c.getMotionModifiers())
      if (modifier == OMPC_MOTION_MODIFIER_present)
        flags |= MapFlags::OMP_MAP_PRESENT;
      else if (modifier == OMPC_MOTION_MODIFIER_iterator)
        nyi(c.getBeginLoc(), "motion modifier");
    return flags;
  };
  collect<OMPToClause>(
      [&](const OMPToClause &c) { return getFlags(c, MapFlags::OMP_MAP_TO); });
  collect<OMPFromClause>([&](const OMPFromClause &c) {
    return getFlags(c, MapFlags::OMP_MAP_FROM);
  });
}

cir::Value MapEmitter::emitSize(QualType type) {
  cir::Value count;
  if (const auto *vla = cgm.getASTContext().getAsVariableArrayType(type)) {
    CIRGenFunction::VlaSizePair size = cgf.getVLASize(vla);
    count = size.numElts;
    type = size.type;
  }
  uint64_t scale = cgm.getASTContext().getTypeSizeInChars(type).getQuantity();
  if (!count)
    return getSize(scale);
  return builder.createMul(loc, builder.createIntCast(count, cgf.sInt64Ty),
                           getSize(scale));
}

cir::Value MapEmitter::emitSize(const Expr *e) {
  e = e->IgnoreParenImpCasts();
  if (const auto *shaping = dyn_cast<OMPArrayShapingExpr>(e)) {
    cir::Value size = emitSize(shaping->getBase()->getType()->getPointeeType());
    for (const Expr *dimension : shaping->getDimensions())
      size = builder.createMul(loc, size, emitInt64(dimension));
    return size;
  }
  const auto *section = dyn_cast<ArraySectionExpr>(e);
  if (!section)
    return emitSize(e->getType().getNonReferenceType());

  QualType baseType = emitOMPSectionBaseType(cgf, section->getBase());
  const ArrayType *array = cgm.getASTContext().getAsArrayType(baseType);
  cir::Value elementSize =
      emitSize(array ? array->getElementType() : baseType->getPointeeType());
  if (section->getColonLocFirst().isInvalid())
    return elementSize;
  if (const Expr *length = section->getLength())
    return builder.createMul(loc, emitInt64(length), elementSize);
  // The rest of the array.
  cir::Value size = emitSize(baseType);
  const Expr *first = section->getLowerBound();
  if (!first)
    return size;
  cir::Value offset = builder.createMul(loc, emitInt64(first), elementSize);
  return builder.createSelect(
      loc, builder.createCompare(loc, cir::CmpOpKind::gt, size, offset),
      builder.createSub(loc, size, offset), getSize(0));
}

// Whether an item has a section with a stride or sections in several
// dimensions.
static bool isNonContiguous(Components components, const ASTContext &ctx) {
  if (components.back().isNonContiguous())
    return true;
  return llvm::any_of(components, [&](const auto &component) {
    const auto *section =
        dyn_cast<ArraySectionExpr>(component.getAssociatedExpression());
    if (!section || !section->getStride())
      return false;
    std::optional<llvm::APSInt> stride =
        section->getStride()->getIntegerConstantExpr(ctx);
    return !stride || !stride->isOne();
  });
}

// Describes the parts of an item that is not contiguous: the offset, count and
// stride in bytes for each dimension, from the outermost one to the bytes of an
// element. Returns the start of the array and the descriptor.
std::pair<cir::Value, cir::Value>
MapEmitter::emitDescriptor(const Expr *e, const Expr *attach, unsigned &size) {
  const ASTContext &ctx = cgm.getASTContext();
  SmallVector<std::array<cir::Value, 3>> dimensions;
  cir::Value start;
  for (e = e->IgnoreParenImpCasts(); !start;) {
    const auto *section = dyn_cast<ArraySectionExpr>(e);
    const auto *subscript = dyn_cast<ArraySubscriptExpr>(e);
    const Expr *base = (section ? section->getBase() : subscript->getBase())
                           ->IgnoreParenImpCasts();
    QualType baseType = emitOMPSectionBaseType(cgf, base);
    const ArrayType *array = ctx.getAsArrayType(baseType);
    cir::Value elementSize =
        emitSize(array ? array->getElementType() : baseType->getPointeeType());
    if (dimensions.empty())
      dimensions.push_back({getSize(0), elementSize, getSize(1)});
    cir::Value offset = getSize(0), count = getSize(1), stride = elementSize;
    if (subscript) {
      offset = builder.createMul(loc, emitInt64(subscript->getIdx()), stride);
    } else {
      cir::Value step =
          section->getStride() ? emitInt64(section->getStride()) : cir::Value();
      cir::Value first = section->getLowerBound()
                             ? emitInt64(section->getLowerBound())
                             : cir::Value();
      if (section->getLength()) {
        count = emitInt64(section->getLength());
      } else if (section->getColonLocFirst().isValid()) {
        // The elements up to the end of the array.
        count = builder.createDiv(loc, emitSize(baseType), elementSize);
        if (first)
          count = builder.createSub(loc, count, first);
        if (step)
          count = builder.createDiv(
              loc,
              builder.createSub(loc, builder.createAdd(loc, count, step),
                                getSize(1)),
              step);
      }
      if (first)
        offset = builder.createMul(loc, first, stride);
      if (step)
        stride = builder.createMul(loc, step, stride);
    }
    dimensions.push_back({offset, count, stride});
    if (isa<ArraySectionExpr, ArraySubscriptExpr>(base) && base != attach)
      e = base;
    else if (array)
      start = cgf.emitOMPListItem(base).getPointer();
    else
      start = cgf.emitScalarExpr(base);
  }
  size = dimensions.size();
  QualType type = ctx.getConstantArrayType(
      ctx.getIntTypeForBitwidth(64, /*Signed=*/true), llvm::APInt(64, size * 3),
      nullptr, ArraySizeModifier::Normal, 0);
  Address array = cgf.createMemTemp(type, loc, "dims");
  cir::Value first = builder.createPtrBitcast(array.getPointer(), cgf.sInt64Ty);
  unsigned i = 0;
  for (const auto &dimension : llvm::reverse(dimensions))
    for (cir::Value value : dimension)
      builder.createStore(
          loc, value,
          Address(builder.createPtrStride(loc, first, getSize(i++)),
                  cgf.sInt64Ty, CharUnits::fromQuantity(8)));
  return {start, first};
}

// The expression whose storage an item that is contiguous has. The sections in
// the dimensions after the first one with several elements are of all of them.
static const Expr *getStorage(Components components, const Expr *attach,
                              const ASTContext &ctx) {
  for (const auto &component : llvm::reverse(getPart(components, attach))) {
    const auto *section =
        dyn_cast<ArraySectionExpr>(component.getAssociatedExpression());
    if (!section || section->getColonLocFirst().isInvalid())
      continue;
    if (const Expr *length = section->getLength()) {
      Expr::EvalResult value;
      if (length->EvaluateAsInt(value, ctx) && value.Val.getInt() == 1)
        continue;
    } else if (const ConstantArrayType *array = ctx.getAsConstantArrayType(
                   getOMPSectionBaseType(section->getBase()));
               array && array->getSize() == 1) {
      continue;
    }
    return section;
  }
  return components.front().getAssociatedExpression();
}

// The member of an item that is a reference, or null.
static const MemberExpr *getReferenceMember(Components components,
                                            const Expr *attach) {
  for (const auto &component : llvm::reverse(getPart(components, attach)))
    if (const auto *member =
            dyn_cast<MemberExpr>(component.getAssociatedExpression());
        member && member->getMemberDecl()->getType()->isReferenceType())
      return member;
  return nullptr;
}

// The bytes from the start of `outer` that `inner`, a member of it, has.
static std::optional<std::pair<CharUnits, CharUnits>>
getMemberRange(Components outer, Components inner, const ASTContext &ctx) {
  if (outer.size() >= inner.size())
    return std::nullopt;
  for (auto [a, b] : llvm::zip(llvm::reverse(outer), llvm::reverse(inner)))
    if (a.getAssociatedExpression()->getStmtClass() !=
            b.getAssociatedExpression()->getStmtClass() ||
        a.getAssociatedDeclaration() != b.getAssociatedDeclaration())
      return std::nullopt;
  CharUnits begin, size;
  for (const auto &component : llvm::reverse(inner.drop_back(outer.size()))) {
    const auto *member =
        dyn_cast<MemberExpr>(component.getAssociatedExpression());
    if (!member)
      break;
    if (const auto *cast =
            dyn_cast<CastExpr>(member->getBase()->IgnoreParens())) {
      const CXXRecordDecl *rd =
          cast->getSubExpr()->getType()->getAsCXXRecordDecl();
      for (const CXXBaseSpecifier *base : cast->path()) {
        if (base->isVirtual())
          return std::nullopt;
        const CXXRecordDecl *baseDecl = base->getType()->getAsCXXRecordDecl();
        begin += ctx.getASTRecordLayout(rd).getBaseClassOffset(baseDecl);
        rd = baseDecl;
      }
    }
    const ValueDecl *field = member->getMemberDecl();
    begin += ctx.toCharUnitsFromBits(ctx.getFieldOffset(field));
    size = ctx.getTypeSizeInChars(field->getType());
    if (field->getType()->isReferenceType())
      break;
  }
  if (size.isZero())
    return std::nullopt;
  return std::make_pair(begin, begin + size);
}

void MapEmitter::emitGroup(Group &g, bool isParam) {
  g.entry = maps.types.size();
  cir::Value base, attachAddr;
  if (g.attach) {
    if (g.attach->isGLValue()) {
      LValue lv = cgf.emitLValue(g.attach);
      attachAddr = lv.getPointer();
      base = builder.createLoad(loc, lv.getAddress());
    } else {
      base = cgf.emitScalarExpr(g.attach);
    }
  } else if (g.vd) {
    base = cgf.emitLValue(
                  g.items.front().components.back().getAssociatedExpression())
               .getPointer();
  } else {
    base = cgf.loadCXXThis();
  }
  MapFlags param =
      isParam ? MapFlags::OMP_MAP_TARGET_PARAM : MapFlags::OMP_MAP_NONE;
  if (const auto *vd = dyn_cast_or_null<VarDecl>(g.vd);
      vd && !g.attach && cgm.isOMPLink(vd)) {
    base = builder.createGetGlobal(cgm.getOMPLinkPointer(vd));
    param |= MapFlags::OMP_MAP_PTR_AND_OBJ;
  }

  struct Part {
    cir::Value base, pointer, size;
    MapFlags flags;
    // What an entry for the variable has to contain.
    cir::Value begin, length;
    const OMPDeclareMapperDecl *mapper;
  };
  SmallVector<Part> parts;
  bool isUpdate = kind == llvm::omp::OMPD_target_update;
  bool hasReference = false;
  for (const Item &item : g.items) {
    if (isUpdate && isNonContiguous(item.components, cgm.getASTContext())) {
      unsigned size;
      auto [start, descriptor] = emitDescriptor(
          item.components.front().getAssociatedExpression(), g.attach, size);
      parts.push_back({start,
                       descriptor,
                       getSize(size),
                       item.flags | MapFlags::OMP_MAP_NON_CONTIG,
                       {},
                       {},
                       item.mapper});
      continue;
    }
    const Expr *e = getStorage(item.components, g.attach, cgm.getASTContext());
    cir::Value pointer = cgf.emitOMPListItem(e).getPointer();
    cir::Value size = emitSize(e);
    Part &part = parts.emplace_back(
        Part{base, pointer, size, item.flags, pointer, size, item.mapper});
    if (const MemberExpr *member =
            getReferenceMember(item.components, g.attach)) {
      // The variable only has the address of the item.
      hasReference = true;
      LValue object = member->isArrow()
                          ? cgf.makeNaturalAlignAddrLValue(
                                cgf.emitScalarExpr(member->getBase()),
                                member->getBase()->getType()->getPointeeType())
                          : cgf.emitLValue(member->getBase());
      part.base = part.begin =
          cgf.emitLValueForFieldInitialization(
                 object, cast<FieldDecl>(member->getMemberDecl()),
                 member->getMemberDecl()->getName())
              .getPointer();
      part.length = getPointerSize();
      part.flags |= MapFlags::OMP_MAP_PTR_AND_OBJ;
    }
  }

  cir::Value first = parts.front().pointer;
  if (!isUpdate &&
      (hasReference ||
       (parts.size() > 1 && llvm::any_of(g.items, [&](const Item &item) {
          return isMember(item.components, g.attach);
        })))) {
    // An entry that spans all the members keeps them together on the device.
    MapFlags flags = param;
    cir::Value begin, end;
    for (const Part &part : parts) {
      flags |= part.flags &
               (MapFlags::OMP_MAP_PRESENT | MapFlags::OMP_MAP_OMPX_HOLD);
      cir::Value partBegin =
          builder.createPtrToInt(toVoidPtr(part.begin), cgf.sInt64Ty);
      cir::Value partEnd = builder.createAdd(loc, partBegin, part.length);
      auto select = [&](cir::CmpOpKind kind, cir::Value a, cir::Value b) {
        return a ? builder.createSelect(
                       loc, builder.createCompare(loc, kind, a, b), a, b)
                 : b;
      };
      begin = select(cir::CmpOpKind::lt, begin, partBegin);
      end = select(cir::CmpOpKind::gt, end, partEnd);
    }
    first = getLiteral(begin);
    MapFlags memberOf = getMemberOf(maps.types.size());
    addEntry(base, first, builder.createSub(loc, end, begin), flags);
    for (auto [item, part] : llvm::zip(g.items, parts)) {
      const ASTContext &ctx = cgm.getASTContext();
      SmallVector<std::pair<CharUnits, CharUnits>> members;
      if (isOpenMPTargetExecutionDirective(kind))
        for (const Item &other : g.items)
          if (auto range =
                  getMemberRange(item.components, other.components, ctx))
            members.push_back(*range);
      if (members.empty()) {
        addEntry(part.base, part.pointer, part.size, part.flags | memberOf,
                 part.mapper);
        continue;
      }
      // Members with their own entries are not a part of this one.
      CharUnits size = ctx.getTypeSizeInChars(
          item.components.front().getAssociatedExpression()->getType());
      members.push_back({size, size});
      llvm::sort(members);
      cir::Value bytes = builder.createPtrBitcast(part.pointer, cgf.uInt8Ty);
      CharUnits offset;
      for (auto [begin, end] : members) {
        if (offset < begin)
          addEntry(part.base,
                   builder.createPtrStride(loc, bytes,
                                           getSize(offset.getQuantity())),
                   getSize((begin - offset).getQuantity()),
                   part.flags | memberOf);
        offset = std::max(offset, end);
      }
    }
  } else {
    for (const Part &part : parts) {
      addEntry(part.base, part.pointer, part.size, part.flags | param,
               part.mapper);
      param = MapFlags::OMP_MAP_NONE;
    }
  }
  if (g.attach)
    for (unsigned i = *g.entry, e = maps.types.size(); i != e; ++i)
      maps.attached.push_back(i);
  if (attachAddr && (!dir || isOpenMPTargetMapEnteringDirective(kind)))
    addEntry(attachAddr, first, getPointerSize(), MapFlags::OMP_MAP_ATTACH);
}

template <typename Clause> bool MapEmitter::isListed(const ValueDecl *vd) {
  for (const auto *c : getClauses<Clause>())
    for (auto list : c->component_lists())
      if (const ValueDecl *listed = std::get<0>(list);
          listed && listed->getCanonicalDecl() == vd)
        return true;
  return false;
}

// The value of a variable that the kernel has a copy of, whose type is `type`.
// It is widened to an integer with the size of a pointer unless it is one.
cir::Value MapEmitter::emitCopy(const Expr *e, QualType type) {
  Address addr = cgf.emitLValue(e).getAddress();
  cir::Value value = builder.createLoad(loc, addr);
  if (type->isAnyPointerType())
    return value;
  Address copy =
      cgf.createMemTemp(cgm.getASTContext().getUIntPtrType(), loc, "casted");
  builder.createStore(loc, value,
                      copy.withElementType(builder, addr.getElementType()));
  return builder.createLoad(loc, copy);
}

// Whether the kernel gets the value of a pointer that has a default entry.
bool MapEmitter::isLiteralPointer(MapFlags flags) {
  // An explicit firstprivate clause has the variable.
  if ((flags & MapFlags::OMP_MAP_IMPLICIT) == MapFlags::OMP_MAP_NONE)
    return true;
  return llvm::any_of(getClauses<OMPDefaultmapClause>(),
                      [](const OMPDefaultmapClause *c) {
                        return c->getDefaultmapModifier() ==
                                   OMPC_DEFAULTMAP_MODIFIER_firstprivate &&
                               c->getDefaultmapKind() !=
                                   OMPC_DEFAULTMAP_aggregate;
                      });
}

// A target region that maps `s.p[:n]` and captures `s` also maps `s.p`, not all
// of `s`.
void MapEmitter::addAttachedMembers(const CapturedStmt &cs) {
  SmallVector<std::pair<const ValueDecl *, Components>> members;
  for (const Group &g : groups) {
    const auto *member = dyn_cast_or_null<MemberExpr>(g.attach);
    if (!member)
      continue;
    const Expr *base = member->getBase()->IgnoreParenImpCasts();
    if (g.vd ? member->isArrow() || !isa<DeclRefExpr>(base)
             : !isa<CXXThisExpr>(base))
      continue;
    if (llvm::none_of(cs.captures(), [&](const CapturedStmt::Capture &capture) {
          return g.vd ? capture.capturesVariable() &&
                            capture.getCapturedVar()->getCanonicalDecl() == g.vd
                      : capture.capturesThis();
        }))
      continue;
    llvm::FoldingSetNodeID id;
    member->Profile(id, cgm.getASTContext(), /*Canonical=*/true);
    auto isMapped = [&](const Item &item) {
      const Expr *e = item.components.front().getAssociatedExpression();
      const auto *section = dyn_cast<ArraySectionExpr>(e);
      if (g.vd ? isa<DeclRefExpr>(e)
               : section && isa<CXXThisExpr>(
                                section->getBase()->IgnoreParenImpCasts()))
        return true;
      llvm::FoldingSetNodeID itemId;
      e->Profile(itemId, cgm.getASTContext(), /*Canonical=*/true);
      return itemId == id;
    };
    if (llvm::any_of(groups, [&](const Group &other) {
          return other.vd == g.vd && !other.attach &&
                 llvm::any_of(other.items, isMapped);
        }))
      continue;
    Components components = g.items.front().components;
    members.push_back({g.vd, components.drop_while([&](const auto &component) {
                         return component.getAssociatedExpression() != member;
                       })});
  }
  for (auto [vd, components] : members)
    addItem(vd, components,
            MapFlags::OMP_MAP_TO | MapFlags::OMP_MAP_FROM |
                MapFlags::OMP_MAP_IMPLICIT);
}

// An entry for a captured variable that no clause maps.
void MapEmitter::emitDefault(const CapturedStmt::Capture &capture,
                             const FieldDecl *field, const Expr *init) {
  MapFlags flags = MapFlags::OMP_MAP_TARGET_PARAM | MapFlags::OMP_MAP_IMPLICIT;
  if (capture.capturesThis()) {
    cir::Value value = cgf.loadCXXThis();
    return addEntry(value, value, emitSize(field->getType()->getPointeeType()),
                    flags | MapFlags::OMP_MAP_TO | MapFlags::OMP_MAP_FROM);
  }
  const VarDecl *vd = capture.getCapturedVar()->getCanonicalDecl();
  bool isFirstprivate = false;
  for (const auto *c : getClauses<OMPFirstprivateClause>())
    for (const Expr *e : c->varlist())
      if (const auto *ref = dyn_cast<DeclRefExpr>(e);
          ref && ref->getDecl()->getCanonicalDecl() == vd) {
        isFirstprivate = true;
        if (!c->isImplicit())
          flags = MapFlags::OMP_MAP_TARGET_PARAM;
      }
  if (capture.capturesVariableByCopy()) {
    QualType type = field->getType();
    cir::Value value = emitCopy(init, type);
    // The runtime replaces the address in other pointers.
    if (type->isAnyPointerType())
      return addEntry(
          value, value, getSize(0),
          isLiteralPointer(flags) ? flags | MapFlags::OMP_MAP_LITERAL : flags);
    value = getLiteral(value);
    return addEntry(value, value, emitSize(type),
                    flags | MapFlags::OMP_MAP_LITERAL);
  }
  cir::Value addr = cgf.emitLValue(init).getPointer();
  addEntry(addr, addr, emitSize(field->getType()->getPointeeType()),
           flags | MapFlags::OMP_MAP_TO |
               (isFirstprivate ? MapFlags::OMP_MAP_PRIVATE
                               : MapFlags::OMP_MAP_FROM));
}

// The members of a lambda object that point to captured variables have to point
// to the device's copies. `index` is that of the entry for the object.
void MapEmitter::emitLambdaCaptures(const VarDecl *vd, const Expr *e,
                                    unsigned index) {
  const auto *rd = vd->getType().getNonReferenceType()->getAsCXXRecordDecl();
  if (!rd || !rd->isLambda())
    return;
  llvm::DenseMap<const ValueDecl *, FieldDecl *> fields;
  FieldDecl *thisField = nullptr;
  rd->getCaptureFields(fields, thisField);
  LValue object = cgf.emitLValue(e);
  auto addField = [&](const FieldDecl *field, cir::Value size) {
    LValue lv =
        cgf.emitLValueForFieldInitialization(object, field, field->getName());
    addEntry(lv.getPointer(), builder.createLoad(loc, lv.getAddress()), size,
             MapFlags::OMP_MAP_PTR_AND_OBJ | MapFlags::OMP_MAP_LITERAL |
                 getMemberOf(index) | MapFlags::OMP_MAP_IMPLICIT);
  };
  if (thisField && thisField->getType()->isPointerType())
    addField(thisField, getPointerSize());
  for (const LambdaCapture &capture : rd->captures()) {
    if (!capture.capturesVariable())
      continue;
    const auto *captured = cast<VarDecl>(capture.getCapturedVar());
    const FieldDecl *field = fields.lookup(captured);
    if (capture.getCaptureKind() == LCK_ByRef)
      addField(field, emitSize(captured->getType().getNonReferenceType()));
    else if (captured->getType().getNonReferenceType()->isPointerType())
      addField(field, getSize(0));
  }
}

// Emits the entries for `vd`, the captured variable, or for `this` if null.
void MapEmitter::emitGroups(const ValueDecl *vd,
                            const CapturedStmt::Capture *capture,
                            const FieldDecl *field, const Expr *init) {
  // The kernel gets the address of the variable or, if it has a copy of a
  // pointer, the address that the pointer is attached to.
  Group *param = nullptr;
  for (Group &g : groups)
    if (g.vd == vd && !g.attach)
      param = &g;
  if (!param && capture->capturesVariableByCopy())
    for (Group &g : groups)
      if (g.isAttachedTo(cast<VarDecl>(vd)))
        param = &g;
  unsigned index = maps.types.size();
  if (param)
    emitGroup(*param, /*isParam=*/true);
  else
    emitDefault(*capture, field, init);
  if (capture->capturesVariable())
    emitLambdaCaptures(cast<VarDecl>(vd), init, index);
  for (Group &g : groups)
    if (g.vd == vd && !g.entry)
      emitGroup(g, /*isParam=*/false);
}

OMPMaps MapEmitter::emitForKernel() {
  const MapFlags literalParam =
      MapFlags::OMP_MAP_LITERAL | MapFlags::OMP_MAP_TARGET_PARAM;
  collectItems();
  const CapturedStmt &cs = *dir->getCapturedStmt(llvm::omp::OMPD_target);
  // The region uses these members of `this` as they are.
  auto addMembers = [&](const auto &c, MapFlags flags) {
    for (auto [vd, components, mapper] : c.component_lists())
      if (!vd)
        addItem(vd, components, flags | MapFlags::OMP_MAP_IMPLICIT);
  };
  for (const auto *c : getClauses<OMPIsDevicePtrClause>())
    addMembers(*c, MapFlags::OMP_MAP_TO);
  for (const auto *c : getClauses<OMPHasDeviceAddrClause>())
    addMembers(*c, MapFlags::OMP_MAP_TO | MapFlags::OMP_MAP_FROM);
  addAttachedMembers(cs);
  for (auto [capture, field, init] :
       llvm::zip(cs.captures(), cs.getCapturedRecordDecl()->fields(),
                 cs.capture_inits())) {
    if (capture.capturesVariableArrayType()) {
      cir::Value value = getLiteral(
          cgf.vlaSizeMap.lookup(field->getCapturedVLAType()->getSizeExpr()));
      addEntry(value, value, getSize(cgf.getSizeSize().getQuantity()),
               literalParam | MapFlags::OMP_MAP_IMPLICIT);
      continue;
    }
    const ValueDecl *vd = capture.capturesThis()
                              ? nullptr
                              : capture.getCapturedVar()->getCanonicalDecl();
    if (vd && (isListed<OMPIsDevicePtrClause>(vd) ||
               isListed<OMPHasDeviceAddrClause>(vd))) {
      cir::Value value = capture.capturesVariableByCopy()
                             ? emitCopy(init, field->getType())
                             : cgf.emitLValue(init).getPointer();
      addEntry(value, value, getPointerSize(), literalParam);
      continue;
    }
    emitGroups(vd, &capture, field, init);
  }
  for (Group &g : groups)
    if (!g.entry)
      emitGroup(g, /*isParam=*/false);
  // The environment that the runtime launches the kernel with.
  cir::Value null = builder.getNullPtr(builder.getVoidPtrTy(), loc);
  addEntry(null, null, getSize(0), literalParam);
  return std::move(maps);
}

const Expr *CIRGen::getOMPSectionBase(const Expr *e) {
  e = e->IgnoreParenImpCasts();
  while (isa<ArraySectionExpr, ArraySubscriptExpr>(e))
    e = (isa<ArraySectionExpr>(e) ? cast<ArraySectionExpr>(e)->getBase()
                                  : cast<ArraySubscriptExpr>(e)->getBase())
            ->IgnoreParenImpCasts();
  return e;
}

template <typename Clause> void MapEmitter::addDeviceVars(bool isPointer) {
  for (const auto *c : getClauses<Clause>()) {
    MapFlags flags = MapFlags::OMP_MAP_RETURN_PARAM;
    if constexpr (std::is_same_v<Clause, OMPUseDevicePtrClause>)
      if (c->getFallbackModifier() == OMPC_USE_DEVICE_PTR_FALLBACK_fb_nullify)
        flags |= MapFlags::OMP_MAP_FB_NULLIFY;
    for (const Expr *e : c->varlist()) {
      // The region uses the base of a section with its device address.
      e = e->IgnoreParenImpCasts();
      const Expr *base = getOMPSectionBase(e);
      const auto *ref = dyn_cast<DeclRefExpr>(base);
      const auto *vd = ref ? dyn_cast<VarDecl>(ref->getDecl()) : nullptr;
      if (!vd) {
        nyi(e->getExprLoc(), "device address of this expression");
        continue;
      }
      vd = vd->getCanonicalDecl();
      bool usesValue =
          isPointer || (base != e && base->getType()->isAnyPointerType());
      const auto *member = dyn_cast<OMPCapturedExprDecl>(vd);
      if (member)
        base = member->getInit()->IgnoreParenImpCasts();
      llvm::FoldingSetNodeID id;
      base->Profile(id, cgm.getASTContext(), /*Canonical=*/true);
      // Use an entry with the same base, or find what contains the address.
      auto it = llvm::find_if(groups, [&](const Group &g) {
        return usesValue ? g.attach && g.attachId == id
                         : g.vd == vd && !g.attach;
      });
      unsigned entry = maps.types.size();
      if (it != groups.end()) {
        entry = *it->entry;
      } else {
        LValue lv = cgf.emitLValue(base);
        cir::Value value = usesValue ? builder.createLoad(loc, lv.getAddress())
                                     : lv.getPointer();
        addEntry(value, value, getSize(0), MapFlags::OMP_MAP_NONE);
      }
      maps.types[entry] |= static_cast<int64_t>(flags);
      maps.deviceVars.push_back({vd, entry, usesValue});
    }
  }
}

OMPMaps MapEmitter::emitForData() {
  collectItems();
  // A pointer comes before what is attached to it.
  for (bool attaches : {false, true})
    for (Group &g : groups)
      if (!g.attach != attaches)
        emitGroup(g, /*isParam=*/false);
  addDeviceVars<OMPUseDevicePtrClause>(/*isPointer=*/true);
  addDeviceVars<OMPUseDeviceAddrClause>(/*isPointer=*/false);
  return std::move(maps);
}

OMPMaps CIRGen::emitOMPKernelMaps(CIRGenFunction &cgf,
                                  const OMPExecutableDirective &dir) {
  return MapEmitter(cgf, dir).emitForKernel();
}

OMPMaps CIRGen::emitOMPDataMaps(CIRGenFunction &cgf,
                                const OMPExecutableDirective &dir) {
  return MapEmitter(cgf, dir).emitForData();
}

cir::FuncOp CIRGenModule::getOMPMapper(const OMPDeclareMapperDecl *mapper) {
  if (cir::FuncOp fn = ompMappers.lookup(mapper))
    return fn;
  SmallString<64> name;
  llvm::raw_svector_ostream os(name);
  os << ".omp_mapper.";
  getCXXABI().getMangleContext().mangleCanonicalTypeName(mapper->getType(), os);
  os << '.' << mapper->getName();

  cir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(getModule().getBody());
  SourceLocation sloc = mapper->getLocation();
  // The default mapper of a type has no location.
  if (sloc.isInvalid())
    sloc = mapper->getType()->getAsTagDecl()->getLocation();
  cir::Location loc = getLoc(sloc);
  cir::Type type = getTypes().convertTypeForMem(mapper->getType());
  cir::FuncOp fn =
      cir::FuncOp::create(builder, loc, getUniqueGlobalName(name.str().str()),
                          builder.getVoidFnTy({builder.getPointerTo(type)}));
  insertGlobalSymbol(fn);
  ompMappers[mapper] = fn;
  fn.setLinkage(cir::GlobalLinkageKind::InternalLinkage);
  cir::Block *entry = fn.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  CIRGenFunction cgf(*this, builder);
  cgf.curFn = fn;
  CIRGenFunction::SourceLocRAIIObject fnLoc(cgf, sloc);
  CIRGenFunction::SymTableScopeTy varScope(cgf.symbolTable);
  CIRGenFunction::LexicalScope scope(cgf, loc, entry);
  const auto *vd =
      cast<VarDecl>(cast<DeclRefExpr>(mapper->getMapperVarRef())->getDecl());
  cgf.setAddrOfLocalVar(vd, Address(entry->getArgument(0), type,
                                    getASTContext().getDeclAlign(vd)));
  OMPMaps maps = MapEmitter(cgf, *const_cast<OMPDeclareMapperDecl *>(mapper))
                     .emitForData();
  cir::OmpMapperOp::create(
      builder, loc, builder.getDenseI64ArrayAttr(maps.attached),
      /*presentPointees=*/langOpts.OpenMP >= 60, maps.bases, maps.pointers,
      maps.sizes, builder.getDenseI64ArrayAttr(maps.types),
      maps.getMappers(builder));
  return fn;
}

//===----------------------------------------------------------------------===//
// Kernels
//===----------------------------------------------------------------------===//

static llvm::TargetRegionEntryInfo
getEntryInfo(CIRGenModule &cgm, SourceLocation loc, StringRef parent) {
  const SourceManager &sm = cgm.getASTContext().getSourceManager();
  llvm::vfs::FileSystem &vfs = sm.getFileManager().getVirtualFileSystem();
  return llvm::OpenMPIRBuilder::getTargetEntryUniqueInfo(
      [&]() -> std::tuple<std::string, uint64_t> {
        PresumedLoc ploc = sm.getPresumedLoc(loc);
        if (!vfs.exists(ploc.getFilename()))
          ploc = sm.getPresumedLoc(loc, /*UseLineDirectives=*/false);
        return {ploc.getFilename(), ploc.getLine()};
      },
      vfs, parent);
}

// The function that the target regions in `fd` are named after.
std::string CIRGenModule::getOMPKernelParentName(const FunctionDecl *fd) {
  if (const auto *parent =
          dyn_cast_or_null<FunctionDecl>(fd->getNonClosureContext()))
    fd = parent;
  if (const auto *ctor = dyn_cast<CXXConstructorDecl>(fd))
    return getMangledName(GlobalDecl(ctor, Ctor_Complete)).str();
  if (const auto *dtor = dyn_cast<CXXDestructorDecl>(fd))
    return getMangledName(GlobalDecl(dtor, Dtor_Complete)).str();
  return getMangledName(GlobalDecl(fd)).str();
}

const OMPExecutableDirective *
CIRGen::getOMPNestedDirective(const OMPExecutableDirective &target) {
  if (target.getDirectiveKind() != llvm::omp::OMPD_target)
    return nullptr;
  return dyn_cast<OMPExecutableDirective>(
      target.getCapturedStmt(llvm::omp::OMPD_target)
          ->getCapturedStmt()
          ->IgnoreContainers(/*IgnoreCaptured=*/true));
}

// The limits for the teams and threads of a kernel that are constant.
static std::pair<int, int> getKernelLimits(const OMPExecutableDirective &dir,
                                           const ASTContext &ctx) {
  int teams = -1, threads = -1;
  auto getConstant = [&](const Expr *e) -> int {
    std::optional<llvm::APSInt> n = e->getIntegerConstantExpr(ctx);
    return n ? n->getExtValue() : -1;
  };
  const OMPExecutableDirective *nested = getOMPNestedDirective(dir);
  const OMPExecutableDirective &inner = nested ? *nested : dir;
  if (isOpenMPTeamsDirective(inner.getDirectiveKind())) {
    const auto *c = inner.getSingleClause<OMPNumTeamsClause>();
    teams = c ? getConstant(c->getNumTeams().front()) : 0;
  } else if (inner.getDirectiveKind() != llvm::omp::OMPD_target) {
    teams = 1;
  }
  auto limit = [&](const Expr *e) {
    int n = getConstant(e);
    if (n > 0 && (threads <= 0 || n < threads))
      threads = n;
    else if (threads < 0)
      threads = 0;
  };
  if (const auto *c = inner.getSingleClause<OMPThreadLimitClause>())
    limit(c->getThreadLimit().front());
  if (const auto *c = dir.getSingleClause<OMPThreadLimitClause>())
    limit(c->getThreadLimit().front());
  if (const auto *c = dir.getSingleClause<OMPNumThreadsClause>())
    limit(c->getNumThreads().front());
  return {teams, threads};
}

// Whether all the work of a target region is in a `parallel` or `simd`.
static bool isSPMD(const OMPExecutableDirective &dir) {
  if (const auto *loop = dyn_cast<OMPTargetTeamsGenericLoopDirective>(&dir))
    return loop->canBeParallelFor();
  OpenMPDirectiveKind kind = dir.getDirectiveKind();
  if (kind == llvm::omp::OMPD_target || kind == llvm::omp::OMPD_target_teams ||
      kind == llvm::omp::OMPD_teams) {
    const auto *nested = dyn_cast<OMPExecutableDirective>(
        dir.getInnermostCapturedStmt()->getCapturedStmt()->IgnoreContainers(
            /*IgnoreCaptured=*/true));
    return nested && (isOpenMPParallelDirective(nested->getDirectiveKind()) ||
                      (kind == llvm::omp::OMPD_target &&
                       nested->getDirectiveKind() == llvm::omp::OMPD_teams &&
                       isSPMD(*nested)));
  }
  return isOpenMPParallelDirective(kind) || isOpenMPSimdDirective(kind) ||
         isOpenMPGenericLoopDirective(kind);
}

cir::FuncOp CIRGenModule::emitOMPKernel(const OMPExecutableDirective &dir,
                                        StringRef parentName, bool isEntry) {
  ASTContext &ctx = getASTContext();
  const CapturedStmt &cs = *dir.getCapturedStmt(llvm::omp::OMPD_target);
  SourceLocation loc = dir.getBeginLoc();
  FunctionArgList args;
  auto addParam = [&](StringRef name, QualType type) {
    args.push_back(ImplicitParamDecl::Create(ctx, /*DC=*/nullptr, loc,
                                             &ctx.Idents.get(name), type,
                                             ImplicitParamKind::Other));
  };
  for (auto [capture, field] :
       llvm::zip(cs.captures(), cs.getCapturedRecordDecl()->fields())) {
    QualType type = field->getType();
    if (capture.capturesVariableArrayType() ||
        (capture.capturesVariableByCopy() && !type->isAnyPointerType()))
      type = ctx.getUIntPtrType();
    else if (type->isVariablyModifiedType())
      type = ctx.VoidPtrTy;
    addParam(capture.capturesThis() ? "this"
             : capture.capturesVariableArrayType()
                 ? "vla"
                 : capture.getCapturedVar()->getName(),
             type);
  }
  addParam("dyn_ptr", ctx.VoidPtrTy);

  llvm::TargetRegionEntryInfo info = getEntryInfo(*this, loc, parentName);
  SmallString<128> name;
  auto setName = [&] {
    name.clear();
    llvm::TargetRegionEntryInfo::getTargetRegionEntryFnName(
        name, parentName, info.DeviceID, info.FileID, info.Line, info.Count);
  };
  setName();
  if (isEntry) {
    info.Count = ompKernelCounts[name]++;
    setName();
  }

  // The runtime calls the kernel of a CPU with pointers to the arguments.
  bool isGPU = getTriple().isGPU();
  FunctionArgList params;
  if (langOpts.OpenMPIsTargetDevice && !isGPU)
    params.push_back(ImplicitParamDecl::Create(
        ctx, /*DC=*/nullptr, loc, &ctx.Idents.get("__context"),
        ctx.getPointerType(ctx.VoidPtrTy), ImplicitParamKind::Other));
  else
    params = args;
  SmallVector<CanQualType> paramTypes;
  for (const VarDecl *param : params)
    paramTypes.push_back(ctx.getCanonicalParamType(param->getType()));
  const CIRGenFunctionInfo &fnInfo = getTypes().arrangeCIRFunctionInfo(
      ctx.VoidTy, /*isInstanceMethod=*/false, paramTypes,
      FunctionType::ExtInfo(isGPU ? CC_DeviceKernel : CC_C), RequiredArgs::All);
  cir::FuncOp fn = createCIRFunction(
      getLoc(dir.getSourceRange()),
      isEntry ? name.str().str() : getUniqueGlobalName(name.str().str()),
      getTypes().getFunctionType(fnInfo), /*funcDecl=*/nullptr);
  fn.setLinkage(cir::GlobalLinkageKind::InternalLinkage);
  if (isEntry) {
    auto [teams, threads] = getKernelLimits(dir, ctx);
    fn->setAttr(cir::OmpTargetRegionAttr::getMnemonic(),
                cir::OmpTargetRegionAttr::get(
                    &getCIRContext(), builder.getStringAttr(parentName),
                    info.DeviceID, info.FileID, info.Line, info.Count, teams,
                    threads, isSPMD(dir)));
  }
  setCIRFunctionAttributes(GlobalDecl(), fnInfo, fn, /*isThunk=*/false);
  setCIRFunctionAttributesForDefinition(cs.getCapturedDecl(), fn);

  cir::OpBuilder::InsertionGuard guard(builder);
  CIRGenFunction cgf(*this, builder);
  llvm::SaveAndRestore savedCGF(curCGF, &cgf);
  cgf.emitOMPKernel(dir, fn, params, args);
  return fn;
}

void CIRGenFunction::emitOMPKernel(const OMPExecutableDirective &dir,
                                   cir::FuncOp fn,
                                   const FunctionArgList &params,
                                   const FunctionArgList &args) {
  SourceLocation sloc = dir.getBeginLoc();
  SourceLocRAIIObject fnLoc{*this, sloc};
  cir::Block *entry = fn.addEntryBlock();
  {
    SymTableScopeTy varScope(symbolTable);
    LexicalScope lexScope(*this, getLoc(dir.getSourceRange()), entry);
    startFunction(GlobalDecl(), getContext().VoidTy, fn, fn.getFunctionType(),
                  params, sloc, sloc);
    cir::Location loc = getLoc(sloc);
    SmallVector<Address> addrs;
    for (auto [i, arg] : llvm::enumerate(args)) {
      if (params.size() == args.size() && params[i] == arg) {
        addrs.push_back(getAddrOfLocalVar(arg));
        continue;
      }
      cir::Type type = convertTypeForMem(arg->getType());
      cir::Value context =
          builder.createLoad(loc, getAddrOfLocalVar(params.front()));
      cir::Value slot =
          builder.createPtrStride(loc, context, builder.getSInt64(i, loc));
      cir::Value pointer = builder.createLoad(
          loc, Address(slot, builder.getVoidPtrTy(), getPointerAlign()));
      addrs.push_back(
          createMemTemp(arg->getType(), loc, arg->getName() + ".addr"));
      builder.createStore(
          loc,
          builder.createLoad(loc,
                             Address(builder.createPtrBitcast(pointer, type),
                                     type, getPointerAlign())),
          addrs.back());
    }
    emitOMPKernelBody(*this, dir, addrs);
    finishFunction(dir.getEndLoc());
  }
  eraseEmptyAndUnusedBlocks(fn);
}

//===----------------------------------------------------------------------===//
// Compilation for a device
//===----------------------------------------------------------------------===//

struct CIRGenModule::OMPHostEntries {
  llvm::LLVMContext ctx;
  llvm::Module module{"", ctx};
  llvm::OpenMPIRBuilder builder{module};
};

void CIRGenModule::loadOMPHostEntries() {
  ompHostEntries = std::make_shared<OMPHostEntries>();
  ompHostEntries->builder.Config.IsTargetDevice = true;
  ompHostEntries->builder.loadOffloadInfoMetadata(getASTContext()
                                                      .getSourceManager()
                                                      .getFileManager()
                                                      .getVirtualFileSystem(),
                                                  langOpts.OMPHostIRFile);
  if (!getTriple().isGPU() || langOpts.NoGPULib ||
      langOpts.OMPHostIRFile.empty())
    return;
  // The options that the runtime of the device reads.
  for (auto [name, value] : std::initializer_list<std::pair<StringRef, int>>{
           {"__omp_rtl_debug_kind", langOpts.OpenMPTargetDebug},
           {"__omp_rtl_assume_teams_oversubscription",
            langOpts.OpenMPTeamSubscription},
           {"__omp_rtl_assume_threads_oversubscription",
            langOpts.OpenMPThreadSubscription},
           {"__omp_rtl_assume_no_thread_state", langOpts.OpenMPNoThreadState},
           {"__omp_rtl_assume_no_nested_parallelism",
            langOpts.OpenMPNoNestedParallelism}}) {
    cir::GlobalOp gv = createGlobalOp(
        builder.getUnknownLoc(), name, uInt32Ty, /*isConstant=*/true,
        getGlobalCIRAddressSpace(getGlobalVarAddressSpace(nullptr)));
    gv.setInitialValueAttr(cir::IntAttr::get(uInt32Ty, value));
    gv.setLinkage(cir::GlobalLinkageKind::WeakODRLinkage);
    gv.setGlobalVisibility(cir::VisibilityKind::Hidden);
  }
}

// Emits the kernels of the target regions in `s`.
void CIRGenModule::emitOMPKernels(const Stmt *s, StringRef parentName) {
  if (!s)
    return;
  if (const auto *dir = dyn_cast<OMPExecutableDirective>(s)) {
    if (isOpenMPTargetExecutionDirective(dir->getDirectiveKind())) {
      // The host has an entry for each time that it emitted the region, such as
      // for the variants of a constructor.
      llvm::TargetRegionEntryInfo info =
          getEntryInfo(*this, dir->getBeginLoc(), parentName);
      llvm::OffloadEntriesInfoManager &entries =
          ompHostEntries->builder.OffloadInfoManager;
      if (entries.hasTargetRegionEntryInfo(info)) {
        entries.registerTargetRegionEntryInfo(
            info, /*Addr=*/nullptr, /*ID=*/nullptr,
            llvm::OffloadEntriesInfoManager::OMPTargetRegionEntryTargetRegion);
        emitOMPKernel(*dir, parentName, /*isEntry=*/true);
      }
    } else if (dir->hasAssociatedStmt() && dir->getAssociatedStmt()) {
      emitOMPKernels(dir->getRawStmt(), parentName);
    }
    return;
  }
  if (const auto *lambda = dyn_cast<LambdaExpr>(s))
    return emitOMPKernels(lambda->getBody(),
                          getOMPKernelParentName(lambda->getCallOperator()));
  for (const Stmt *child : s->children())
    emitOMPKernels(child, parentName);
}

void CIRGenModule::emitOMPKernels(const FunctionDecl *fd) {
  std::string parent = getOMPKernelParentName(fd);
  if (const auto *ctor = dyn_cast<CXXConstructorDecl>(fd))
    for (const CXXCtorInitializer *init : ctor->inits())
      emitOMPKernels(init->getInit(), parent);
  emitOMPKernels(fd->getBody(), parent);
}

// Whether device_type says that this compilation does not need `vd`.
static bool isForOtherDevice(const ValueDecl *vd, bool isDevice) {
  std::optional<OMPDeclareTargetDeclAttr::DevTypeTy> type =
      OMPDeclareTargetDeclAttr::getDeviceType(vd);
  return type == (isDevice ? OMPDeclareTargetDeclAttr::DT_Host
                           : OMPDeclareTargetDeclAttr::DT_NoHost);
}

// Returns true if a global declaration is not to be emitted, or later if
// something uses it.
bool CIRGenModule::handleOMPGlobal(GlobalDecl gd) {
  const auto *vd = cast<ValueDecl>(gd.getDecl());
  bool isDevice = langOpts.OpenMPIsTargetDevice;
  if (isDevice) {
    if (const auto *fd = dyn_cast<FunctionDecl>(vd)) {
      emitOMPKernels(fd);
    } else {
      const auto *var = cast<VarDecl>(vd);
      if (const CXXRecordDecl *rd =
              var->getType()->getBaseElementTypeUnsafe()->getAsCXXRecordDecl();
          rd && rd->hasDefinition()) {
        for (const CXXConstructorDecl *ctor : rd->ctors())
          if (const FunctionDecl *def = ctor->getDefinition())
            emitOMPKernels(def);
        if (const CXXDestructorDecl *dtor = rd->getDestructor())
          if (const FunctionDecl *def = dtor->getDefinition())
            emitOMPKernels(def);
      }
      emitOMPKernels(var->getInit(), getMangledName(gd));
    }
  }
  if (isForOtherDevice(vd, isDevice))
    return true;
  if (const auto *var = dyn_cast<VarDecl>(vd);
      var && isOMPLink(var) && (isDevice || !langOpts.OMPTargetTriples.empty()))
    getOMPLinkPointer(var);
  if (!isDevice)
    return false;
  std::optional<OMPDeclareTargetDeclAttr::MapTypeTy> mapType =
      OMPDeclareTargetDeclAttr::isDeclareTargetDeclaration(vd);
  if (isa<VarDecl>(vd))
    return !mapType || isOMPLink(cast<VarDecl>(vd));
  return !mapType && !ompDeviceFunctions.contains(vd->getCanonicalDecl());
}

bool CIRGenModule::isOMPLink(const VarDecl *vd) {
  std::optional<OMPDeclareTargetDeclAttr::MapTypeTy> mapType =
      OMPDeclareTargetDeclAttr::isDeclareTargetDeclaration(vd);
  return mapType == OMPDeclareTargetDeclAttr::MT_Link ||
         (mapType &&
          getModule()->hasAttr(cir::OmpUnifiedSharedMemoryAttr::getMnemonic()));
}

cir::GlobalOp CIRGenModule::getOMPLinkPointer(const VarDecl *vd) {
  SmallString<64> name = getMangledName(GlobalDecl(vd));
  if (!vd->isExternallyVisible())
    name += llvm::formatv(
                "_{0:x-}",
                getEntryInfo(*this, vd->getCanonicalDecl()->getBeginLoc(), "")
                    .FileID)
                .str();
  name += "_decl_tgt_ref_ptr";
  if (cir::Operation *op = getGlobalValue(name))
    return cir::cast<cir::GlobalOp>(op);
  auto type =
      cir::PointerType::get(getTypes().convertTypeForMem(vd->getType()));
  cir::GlobalOp gv = createGlobalOp(getLoc(vd->getLocation()), name, type);
  gv.setLinkage(cir::GlobalLinkageKind::WeakAnyLinkage);
  cir::SymbolTable::setSymbolVisibility(gv,
                                        cir::SymbolTable::Visibility::Public);
  gv.setAlignment(getPointerAlign().getQuantity());
  if (langOpts.OpenMPIsTargetDevice)
    gv.setInitialValueAttr(builder.getConstNullPtrAttr(type));
  else
    gv.setInitialValueAttr(cir::GlobalViewAttr::get(
        type, cir::SymbolRefAttr::get(
                  getOrCreateCIRGlobal(vd, /*ty=*/{}, NotForDefinition)
                      .getSymNameAttr())));
  if (OMPDeclareTargetDeclAttr::getDeviceType(vd) ==
      OMPDeclareTargetDeclAttr::DT_Any)
    gv->setAttr(cir::OmpDeclareTargetAttr::getMnemonic(),
                cir::OmpDeclareTargetAttr::get(&getCIRContext(), true));
  return gv;
}

void CIRGenModule::registerOMPVariable(const VarDecl *vd, cir::GlobalOp gv) {
  if (langOpts.OMPTargetTriples.empty() && !langOpts.OpenMPIsTargetDevice)
    return;
  std::optional<OMPDeclareTargetDeclAttr::MapTypeTy> mapType =
      OMPDeclareTargetDeclAttr::isDeclareTargetDeclaration(vd);
  if ((mapType == OMPDeclareTargetDeclAttr::MT_To ||
       mapType == OMPDeclareTargetDeclAttr::MT_Enter) &&
      !isOMPLink(vd) && !vd->hasExternalStorage() &&
      OMPDeclareTargetDeclAttr::getDeviceType(vd) ==
          OMPDeclareTargetDeclAttr::DT_Any)
    gv->setAttr(cir::OmpDeclareTargetAttr::getMnemonic(),
                cir::OmpDeclareTargetAttr::get(&getCIRContext(), false));
}

// Emits the definition of a function that the code for the device uses.
void CIRGenModule::emitOMPDeviceFunction(GlobalDecl gd) {
  const auto *fd = cast<FunctionDecl>(gd.getDecl());
  if (OMPDeclareTargetDeclAttr::isDeclareTargetDeclaration(fd) ||
      !ompDeviceFunctions.insert(fd->getCanonicalDecl()).second)
    return;
  if (const FunctionDecl *def = fd->getDefinition())
    emitGlobal(gd.getWithDecl(def));
}
