//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the attributes in the CIR dialect.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Dialect/IR/CIRTypesDetails.h"
#include "clang/CIR/IR/Asm.h"
#include "clang/CIR/IR/Attrs.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Module.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

//===-----------------------------------------------------------------===//
// RecordMembers
//===-----------------------------------------------------------------===//

static void printRecordMembers(cir::AsmPrinter &p, cir::ArrayAttr members);
static cir::ParseResult parseRecordMembers(cir::AsmParser &parser,
                                           cir::ArrayAttr &members);

//===-----------------------------------------------------------------===//
// IntLiteral
//===-----------------------------------------------------------------===//

static void printIntLiteral(cir::AsmPrinter &p, llvm::APInt value,
                            cir::IntTypeInterface ty);
static cir::ParseResult parseIntLiteral(cir::AsmParser &parser,
                                        llvm::APInt &value,
                                        cir::IntTypeInterface ty);
//===-----------------------------------------------------------------===//
// FloatLiteral
//===-----------------------------------------------------------------===//

static void printFloatLiteral(cir::AsmPrinter &p, llvm::APFloat value,
                              cir::Type ty);
static cir::ParseResult parseFloatLiteral(cir::AsmParser &parser,
                                          cir::FailureOr<llvm::APFloat> &value,
                                          cir::FPTypeInterface fpType);

static cir::ParseResult parseConstPtr(cir::AsmParser &parser,
                                      cir::IntegerAttr &value);

static void printConstPtr(cir::AsmPrinter &p, cir::IntegerAttr value);

static cir::ParseResult parseDataMemberPath(cir::AsmParser &parser,
                                            cir::DenseI32ArrayAttr &memberPath);

static void printDataMemberPath(cir::AsmPrinter &p,
                                cir::DenseI32ArrayAttr memberPath);

using namespace cir;

#define GET_ENUM_DEFS
#include "clang/CIR/Dialect/IR/CIREnums.inc"

#define GET_ATTR_DEFS
#include "clang/CIR/Dialect/IR/CIRAttrs.inc"

//===----------------------------------------------------------------------===//
// Aliases
//===----------------------------------------------------------------------===//

AliasKind cir::getAlias(Attribute attr, raw_ostream &os) {
  if (auto boolAttr = dyn_cast<BoolAttr>(attr)) {
    os << (boolAttr.getValue() ? "true" : "false");
    return AliasKind::Final;
  }
  if (auto bitfield = dyn_cast<BitfieldInfoAttr>(attr)) {
    os << "bfi_" << bitfield.getName().getValue();
    return AliasKind::Final;
  }
  if (auto info = dyn_cast<DynamicCastInfoAttr>(attr)) {
    os << info.getAlias();
    return AliasKind::Final;
  }
  if (auto info = dyn_cast<CmpThreeWayInfoAttr>(attr)) {
    os << info.getAlias();
    return AliasKind::Final;
  }

  if (isa<TBAAOmnipotentCharAttr>(attr))
    os << "tbaa_char";
  else if (isa<TBAAVTablePointerAttr>(attr))
    os << "tbaa_vptr";
  else if (auto scalar = dyn_cast<TBAAScalarAttr>(attr))
    os << "tbaa_scalar_" << scalar.getId();
  else if (auto record = dyn_cast<TBAAStructAttr>(attr))
    os << "tbaa_struct_" << record.getId();
  else if (isa<TBAATagAttr>(attr))
    os << "tbaa_tag";
  else if (isa<TBAAStructFieldAttr>(attr))
    os << "tbaa_field";
  else
    return AliasKind::None;
  return AliasKind::Overridable;
}

//===----------------------------------------------------------------------===//
// Enum parameters
//===----------------------------------------------------------------------===//

static InFlightDiagnostic emitUnknownEnumerator(AsmParser &parser, SMLoc loc,
                                                const EnumInfo &info,
                                                StringRef summary,
                                                StringRef keyword) {
  InFlightDiagnostic diag = parser.emitError(loc, "expected one of [");
  llvm::interleaveComma(info.cases, diag, [&](StringRef name) {
    if (name.contains(':'))
      diag << '"' << name << '"';
    else
      diag << name;
  });
  diag << "] for " << summary << ", got: " << keyword;
  return diag;
}

FailureOr<uint64_t> cir::detail::parseEnumValue(AsmParser &parser,
                                                const EnumInfo &info,
                                                StringRef summary,
                                                SeparatorParser separator) {
  uint64_t result = 0;
  do {
    SMLoc loc = parser.getCurrentLocation();
    std::string keyword;
    if (separator) {
      StringRef flag;
      if (failed(parser.parseOptionalKeyword(&flag)))
        return parser.emitError(loc, "expected keyword for ") << summary;
      keyword = flag.str();
    } else if (failed(parser.parseOptionalKeywordOrString(&keyword))) {
      return parser.emitError(loc, "expected keyword for ") << summary;
    }

    std::optional<uint64_t> value = info.symbolize(keyword);
    if (!value)
      return emitUnknownEnumerator(parser, loc, info, summary, keyword);
    result |= *value;
  } while (separator && succeeded((parser.*separator)()));
  return result;
}

FailureOr<std::optional<uint64_t>>
cir::detail::parseOptionalEnumValue(AsmParser &parser, const EnumInfo &info,
                                    StringRef summary) {
  SMLoc loc = parser.getCurrentLocation();
  std::string keyword;
  StringRef name;
  if (succeeded(parser.parseOptionalKeyword(
          &name, llvm::to_vector_of<StringRef>(info.cases))))
    keyword = name.str();
  else if (failed(parser.parseOptionalString(&keyword)))
    return std::optional<uint64_t>();

  if (std::optional<uint64_t> value = info.symbolize(keyword))
    return value;
  return emitUnknownEnumerator(parser, loc, info, summary, keyword);
}

FailureOr<bool> cir::detail::parseBool(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  IntegerAttr value;
  if (parser.parseAttribute(value))
    return failure();
  if (value.getType() != IntegerType::get(parser.getContext(), 1))
    return parser.emitError(loc, "invalid kind of attribute specified");
  return !value.getValue().isZero();
}

//===----------------------------------------------------------------------===//
// PtrSpecAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult PtrSpecAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  uint32_t size, uint32_t abi,
                                  uint32_t preferred, uint32_t index) {
  constexpr unsigned kBitsInByte = 8;
  if (size % kBitsInByte != 0)
    return emitError() << "size entry must be divisible by 8";
  if (abi % kBitsInByte != 0)
    return emitError() << "abi entry must be divisible by 8";
  if (preferred % kBitsInByte != 0)
    return emitError() << "preferred entry must be divisible by 8";
  if (index != kOptionalSpecValue && index % kBitsInByte != 0)
    return emitError() << "index entry must be divisible by 8";
  if (abi > preferred)
    return emitError() << "preferred alignment is expected to be at least "
                          "as large as ABI alignment";
  return success();
}

//===----------------------------------------------------------------------===//
// BitIntSpecAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
BitIntSpecAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       uint32_t maxAlign) {
  // TargetInfo::getBitIntMaxAlign() is a power of two, at least the char
  // width. Char width is 8 bits.
  if (maxAlign < 8 || !llvm::isPowerOf2_32(maxAlign))
    return emitError() << "max_align must be a power of two of at least 8";
  return success();
}

//===----------------------------------------------------------------------===//
// VectorSpecAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
VectorSpecAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       uint32_t maxAlign) {
  // TargetInfo::getMaxVectorAlign() is a power of two, at least the char
  // width, when the target imposes a cap. Char width is 8 bits.
  if (maxAlign < 8 || !llvm::isPowerOf2_32(maxAlign))
    return emitError() << "max_align must be a power of two of at least 8";
  return success();
}

//===----------------------------------------------------------------------===//
// BitFieldDeclAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
BitFieldDeclAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         cir::Type declaredType, uint64_t width,
                         bool isUnnamed) {
  if (width == 0 && !isUnnamed)
    return emitError() << "zero-width bit-field cannot be named";
  return success();
}

//===----------------------------------------------------------------------===//
// General CIR parsing / printing
//===----------------------------------------------------------------------===//

static void printRecordMembers(cir::AsmPrinter &printer,
                               cir::ArrayAttr members) {
  printer << '{';
  llvm::interleaveComma(members, printer);
  printer << '}';
}

static ParseResult parseRecordMembers(cir::AsmParser &parser,
                                      cir::ArrayAttr &members) {
  llvm::SmallVector<cir::Attribute, 4> elts;

  auto delimiter = AsmParser::Delimiter::Braces;
  auto result = parser.parseCommaSeparatedList(delimiter, [&]() {
    cir::TypedAttr attr;
    if (parser.parseAttribute(attr).failed())
      return cir::failure();
    elts.push_back(attr);
    return cir::success();
  });

  if (result.failed())
    return cir::failure();

  members = cir::ArrayAttr::get(parser.getContext(), elts);
  return cir::success();
}

//===----------------------------------------------------------------------===//
// ConstRecordAttr definitions
//===----------------------------------------------------------------------===//

static bool isValidFlexibleArrayInit(cir::Type memberType, cir::Type initType) {
  auto memberArrayType = cir::dyn_cast<cir::ArrayType>(memberType);
  auto initArrayType = cir::dyn_cast_if_present<cir::ArrayType>(initType);
  return memberArrayType && memberArrayType.getSize() == 0 && initArrayType &&
         memberArrayType.getElementType() == initArrayType.getElementType();
}

LogicalResult
ConstRecordAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                        cir::Type type, ArrayAttr members) {
  auto sTy = cir::dyn_cast_if_present<cir::RecordType>(type);
  if (!sTy)
    return emitError() << "expected !cir.struct or !cir.union type";

  // union record initializer is just a single element that has to match one of
  // the fields in the union (the new active member).
  if (sTy.isUnion()) {
    if (members.size() != 1)
      return emitError() << "union constant must have exactly one element, got "
                         << members.size();
    auto m = cir::cast<cir::TypedAttr>(members[0]);
    // A bit-field variant is initialized as the access unit it owns.
    if (!llvm::any_of(sTy.getMembers(), [&](cir::Type memberTy) {
          cir::Type storageType = cir::memberStorageType(memberTy);
          return storageType == m.getType() ||
                 isValidFlexibleArrayInit(storageType, m.getType());
        }))
      return emitError() << "union element type " << m.getType()
                         << " is not a member of " << sTy;
    return success();
  }

  // A member that owns no bytes is not stored, so it takes no element. A
  // bit-field's bits are packed into the element of the member that owns its
  // access unit, and a zero-width bit-field has no bits to store at all.
  llvm::SmallVector<cir::Type> storedMembers;
  for (cir::Type memberTy : sTy.getMembers())
    if (cir::memberOwnsBytes(memberTy))
      storedMembers.push_back(cir::memberStorageType(memberTy));

  if (storedMembers.size() != members.size())
    return emitError() << "number of elements must match";

  for (const auto &[attrIdx, member] : llvm::enumerate(storedMembers)) {
    auto m = cir::cast<cir::TypedAttr>(members[attrIdx]);

    // As a special case, we allow a flexible array member. This can only be the
    // last element, the rest of the array type has to match (that is, the
    // element type has to match), and the array member must be size zero.
    if (attrIdx == storedMembers.size() - 1) {
      auto memArrayTy = dyn_cast<cir::ArrayType>(member);
      if (memArrayTy && memArrayTy.getSize() == 0) {

        // The FAM must only match another array type initializer.
        if (!isa_and_present<cir::ArrayType>(m.getType()))
          return emitError()
                 << "element at index " << attrIdx << " has type "
                 << m.getType() << " but the expected type for this element is "
                 << member;

        cir::ArrayType initArrayTy = cast<cir::ArrayType>(m.getType());
        // The FAM only matches an equivalent array type.
        if (initArrayTy.getElementType() != memArrayTy.getElementType())
          return emitError()
                 << "flexible array member at index " << attrIdx << " has type "
                 << m.getType()
                 << " which doesn't match the expected element type of member "
                 << member;
        continue;
      }
    }

    if (member != m.getType())
      return emitError() << "element at index " << attrIdx << " has type "
                         << m.getType()
                         << " but the expected type for this element is "
                         << member;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// LoopHintAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult LoopHintAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, bool mustProgress,
    std::optional<bool> vectorizeEnable, uint32_t vectorizeWidth,
    std::optional<bool> vectorizeScalable,
    std::optional<bool> vectorizePredicate, uint32_t interleaveCount,
    std::optional<cir::LoopUnrollMode> unroll, uint32_t unrollCount,
    std::optional<cir::LoopUnrollMode> unrollAndJam, uint32_t unrollAndJamCount,
    std::optional<bool> distribute, bool pipelineDisabled,
    uint32_t pipelineInitiationInterval, bool licmDisabled, bool parallel,
    uint32_t codeAlign, bool vectorized, cir::Attribute unrollAndJamInner) {
  if (!unrollAndJamInner)
    return success();

  auto inner = cir::dyn_cast<LoopHintAttr>(unrollAndJamInner);
  if (!inner)
    return emitError() << "'unroll_and_jam_inner' must be a '#cir.loop_hint'";

  if (!unrollAndJam && !unrollAndJamCount)
    return emitError() << "'unroll_and_jam_inner' requires the loop to be "
                          "unrolled and jammed";

  if (inner.getUnrollAndJamInner())
    return emitError() << "'unroll_and_jam_inner' can't have its own "
                          "'unroll_and_jam_inner'";
  return success();
}

//===----------------------------------------------------------------------===//
// OptInfoAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult OptInfoAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  unsigned level, unsigned size) {
  if (level > 3)
    return emitError()
           << "optimization level must be between 0 and 3 inclusive";
  if (size > 2)
    return emitError()
           << "size optimization level must be between 0 and 2 inclusive";
  return success();
}

//===----------------------------------------------------------------------===//
// VScaleRangeAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
VScaleRangeAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                        uint32_t min, uint32_t max) {
  if (min == 0)
    return emitError() << "vscale_range minimum must be greater than 0";
  if (!llvm::isPowerOf2_32(min))
    return emitError() << "vscale_range minimum must be a power of two";
  if (max == 0)
    return success();
  if (min > max)
    return emitError() << "vscale_range minimum cannot be greater than maximum";
  if (!llvm::isPowerOf2_32(max))
    return emitError() << "vscale_range maximum must be a power of two";
  return success();
}

//===----------------------------------------------------------------------===//
// ConstPtrAttr definitions
//===----------------------------------------------------------------------===//

// TODO(CIR): Consider encoding the null value differently and use conditional
// assembly format instead of custom parsing/printing.
static ParseResult parseConstPtr(AsmParser &parser, cir::IntegerAttr &value) {

  if (parser.parseOptionalKeyword("null").succeeded()) {
    value = IntegerAttr::get(IntegerType::get(parser.getContext(), 64), 0);
    return success();
  }

  return parser.parseAttribute(value);
}

static void printConstPtr(AsmPrinter &p, cir::IntegerAttr value) {
  if (!value.getInt())
    p << "null";
  else
    p << value;
}

static ParseResult parseDataMemberPath(AsmParser &parser,
                                       cir::DenseI32ArrayAttr &memberPath) {
  if (parser.parseOptionalKeyword("null").succeeded())
    return success();

  // `[0, 1]`
  SMLoc loc = parser.getCurrentLocation();
  Attribute parsed = parser.parseStrippedAttr(
      [&]() -> Attribute {
        SmallVector<int32_t> path;
        if (parser.parseLSquare())
          return {};
        if (failed(parser.parseOptionalRSquare())) {
          ParseResult elements =
              parser.parseCommaSeparatedList([&]() -> ParseResult {
                return parser.parseInteger(path.emplace_back());
              });
          if (parser.parseRSquare() || elements)
            return {};
        }
        return DenseI32ArrayAttr::get(parser.getContext(), path);
      },
      {});
  if (!parsed)
    return failure();
  memberPath = dyn_cast<DenseI32ArrayAttr>(parsed);
  if (!memberPath)
    return parser.emitError(loc, "invalid kind of attribute specified");
  return success();
}

static void printDataMemberPath(AsmPrinter &p,
                                cir::DenseI32ArrayAttr memberPath) {
  if (!memberPath)
    p << "null";
  else
    p.printStrippedAttrOrType(memberPath);
}

//===----------------------------------------------------------------------===//
// IntAttr definitions
//===----------------------------------------------------------------------===//

cir::ParseResult parseIntLiteral(cir::AsmParser &parser, llvm::APInt &value,
                                 cir::IntTypeInterface ty) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  llvm::APInt parsed;
  cir::OptionalParseResult result = parser.parseOptionalInteger(parsed);
  if (!result.has_value() || failed(*result))
    return parser.emitError(loc, "expected integer value");

  const unsigned width = ty.getWidth();
  const bool fits =
      ty.isSigned() ? parsed.getSignificantBits() <= width
                    : !parsed.isNegative() && parsed.getActiveBits() <= width;
  if (!fits)
    return parser.emitError(loc, "integer value too large for the given type");

  value = ty.isSigned() ? parsed.sextOrTrunc(width) : parsed.zextOrTrunc(width);
  return success();
}

void printIntLiteral(cir::AsmPrinter &p, llvm::APInt value,
                     cir::IntTypeInterface ty) {
  llvm::SmallString<40> str;
  value.toString(str, /*radix=*/10, /*isSigned=*/ty.isSigned());
  p << str;
}

LogicalResult IntAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                              cir::IntTypeInterface type, llvm::APInt value) {
  if (value.getBitWidth() != type.getWidth())
    return emitError() << "type and value bitwidth mismatch: "
                       << type.getWidth() << " != " << value.getBitWidth();
  return success();
}

//===----------------------------------------------------------------------===//
// FPAttr definitions
//===----------------------------------------------------------------------===//

static void printFloatLiteral(AsmPrinter &p, APFloat value, Type ty) {
  p << value;
}

static ParseResult parseFloatLiteral(AsmParser &parser,
                                     FailureOr<APFloat> &value,
                                     cir::FPTypeInterface fpType) {

  APFloat parsedValue(0.0);
  if (parser.parseFloat(fpType.getFloatSemantics(), parsedValue))
    return failure();

  value.emplace(parsedValue);
  return success();
}

//===----------------------------------------------------------------------===//
// MemoryEffectsAttr definitions
//===----------------------------------------------------------------------===//

MemoryEffectsAttr MemoryEffectsAttr::none(Context *ctx) {
  return get(ctx, ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::readOnly(Context *ctx) {
  return get(ctx, ModRefInfo::Ref);
}

MemoryEffectsAttr MemoryEffectsAttr::writeOnly(Context *ctx) {
  return get(ctx, ModRefInfo::Mod);
}

MemoryEffectsAttr MemoryEffectsAttr::argMemOnly(Context *ctx, ModRefInfo mr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef, /*arg_mem=*/mr,
             /*inaccessible_mem=*/ModRefInfo::NoModRef,
             /*errno_mem=*/ModRefInfo::NoModRef,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::inaccessibleMemOnly(Context *ctx,
                                                         ModRefInfo mr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef,
             /*arg_mem=*/ModRefInfo::NoModRef, /*inaccessible_mem=*/mr,
             /*errno_mem=*/ModRefInfo::NoModRef,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::errnoMemOnly(Context *ctx, ModRefInfo mr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef,
             /*arg_mem=*/ModRefInfo::NoModRef,
             /*inaccessible_mem=*/ModRefInfo::NoModRef, /*errno_mem=*/mr,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::otherMemOnly(Context *ctx, ModRefInfo mr) {
  return get(ctx, /*other=*/mr, /*arg_mem=*/ModRefInfo::NoModRef,
             /*inaccessible_mem=*/ModRefInfo::NoModRef,
             /*errno_mem=*/ModRefInfo::NoModRef,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::inaccessibleOrArgMemOnly(Context *ctx,
                                                              ModRefInfo mr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef, /*arg_mem=*/mr,
             /*inaccessible_mem=*/mr, /*errno_mem=*/ModRefInfo::NoModRef,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::inaccessibleOrErrnoMemOnly(
    Context *ctx, ModRefInfo inaccessibleMr, ModRefInfo errnoMr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef,
             /*arg_mem=*/ModRefInfo::NoModRef,
             /*inaccessible_mem=*/inaccessibleMr, /*errno_mem=*/errnoMr,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr MemoryEffectsAttr::inaccessibleOrArgOrErrnoMemOnly(
    Context *ctx, ModRefInfo inaccessibleOrArgMr, ModRefInfo errnoMr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef,
             /*arg_mem=*/inaccessibleOrArgMr,
             /*inaccessible_mem=*/inaccessibleOrArgMr, /*errno_mem=*/errnoMr,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

MemoryEffectsAttr
MemoryEffectsAttr::argumentOrErrnoMemOnly(Context *ctx, ModRefInfo argMr,
                                          ModRefInfo errnoMr) {
  return get(ctx, /*other=*/ModRefInfo::NoModRef, /*arg_mem=*/argMr,
             /*inaccessible_mem=*/ModRefInfo::NoModRef, /*errno_mem=*/errnoMr,
             /*target_mem0=*/ModRefInfo::NoModRef,
             /*target_mem1=*/ModRefInfo::NoModRef);
}

FPAttr FPAttr::getZero(Type type) {
  return get(type,
             APFloat::getZero(
                 cir::cast<cir::FPTypeInterface>(type).getFloatSemantics()));
}

LogicalResult FPAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                             cir::FPTypeInterface fpType, APFloat value) {
  if (APFloat::SemanticsToEnum(fpType.getFloatSemantics()) !=
      APFloat::SemanticsToEnum(value.getSemantics()))
    return emitError() << "floating-point semantics mismatch";

  return success();
}

//===----------------------------------------------------------------------===//
// CmpThreeWayInfoAttr definitions
//===----------------------------------------------------------------------===//

std::string CmpThreeWayInfoAttr::getAlias() const {
  std::string alias = "cmpinfo";

  switch (getOrdering()) {
  case CmpOrdering::Strong:
    alias.append("_strong_");
    break;
  case CmpOrdering::Weak:
    alias.append("_weak_");
    break;
  case CmpOrdering::Partial:
    alias.append("_partial_");
    break;
  }

  auto appendInt = [&](int64_t value) {
    if (value < 0) {
      alias.push_back('n');
      value = -value;
    }
    alias.append(std::to_string(value));
  };

  alias.append("lt");
  appendInt(getLt());
  alias.append("eq");
  appendInt(getEq());
  alias.append("gt");
  appendInt(getGt());

  if (std::optional<int> unordered = getUnordered()) {
    alias.append("un");
    appendInt(unordered.value());
  }

  return alias;
}

LogicalResult
CmpThreeWayInfoAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            CmpOrdering ordering, int64_t lt, int64_t eq,
                            int64_t gt, std::optional<int64_t> unordered) {
  // The presence of unordered must match the value of ordering.
  if ((ordering == CmpOrdering::Strong || ordering == CmpOrdering::Weak) &&
      unordered) {
    emitError() << "strong and weak ordering do not include unordered";
    return failure();
  }
  if (ordering == CmpOrdering::Partial && !unordered) {
    emitError() << "partial ordering requires unordered value";
    return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ConstComplexAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
ConstComplexAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         cir::ComplexType type, cir::TypedAttr real,
                         cir::TypedAttr imag) {
  cir::Type elemType = type.getElementType();
  if (real.getType() != elemType)
    return emitError()
           << "type of the real part does not match the complex type";

  if (imag.getType() != elemType)
    return emitError()
           << "type of the imaginary part does not match the complex type";

  return success();
}

//===----------------------------------------------------------------------===//
// CIR_CUDAVarRegistrationInfoAttr definitions
//===----------------------------------------------------------------------===//

void CUDAVarRegistrationInfoAttr::print(AsmPrinter &p) const {
  p << "<" << getDeviceSideName();
  p << ", " << stringifyEnum(getKind());
  if (getIsExtern())
    p << ", extern";
  if (getIsConstant())
    p << ", constant";
  if (getIsManaged())
    p << ", managed";
  if (getKind() == CUDADeviceVarKind::Surface)
    p << ", surface_type = " << getSurfTexType();
  else if (getKind() == CUDADeviceVarKind::Texture) {
    p << ", texture_type = " << getSurfTexType();
    if (getNormalized())
      p << ", normalized";
  }
  p << ">";
}

Attribute CUDAVarRegistrationInfoAttr::parse(AsmParser &parser, Type odsType) {
  if (parser.parseLess())
    return {};

  std::string deviceSideName;
  if (parser.parseKeywordOrString(&deviceSideName)) {
    parser.emitError(parser.getCurrentLocation(),
                     "expected device variable name");
    return {};
  }

  if (parser.parseComma())
    return {};

  // Parse the device variable kind (Variable, Surface, Texture)
  StringRef kindStr;
  if (parser.parseKeyword(&kindStr))
    return {};

  std::optional<CUDADeviceVarKind> kind = symbolizeCUDADeviceVarKind(kindStr);
  if (!kind) {
    parser.emitError(parser.getCurrentLocation(),
                     "unknown device variable kind: ")
        << kindStr;
    return {};
  }

  // Parse optional flags: extern, constant, managed
  bool isExtern = false;
  bool isConstant = false;
  bool isManaged = false;
  int32_t surfTexType = 0;
  bool normalized = false;

  while (parser.parseOptionalGreater().failed()) {
    if (parser.parseComma())
      return {};

    StringRef flag;
    if (parser.parseKeyword(&flag))
      return {};

    if (flag == "extern")
      isExtern = true;
    else if (flag == "constant")
      isConstant = true;
    else if (flag == "managed")
      isManaged = true;
    else if (flag == "normalized") {
      if (*kind != CUDADeviceVarKind::Texture) {
        parser.emitError(parser.getCurrentLocation(),
                         "'normalized' is only valid for Texture");
        return {};
      }
      normalized = true;
    } else if (flag == "surface_type") {
      if (*kind != CUDADeviceVarKind::Surface) {
        parser.emitError(parser.getCurrentLocation(),
                         "'surface_type' is only valid for Surface");
        return {};
      }
      if (parser.parseEqual() || parser.parseInteger(surfTexType))
        return {};
    } else if (flag == "texture_type") {
      if (*kind != CUDADeviceVarKind::Texture) {
        parser.emitError(parser.getCurrentLocation(),
                         "'texture_type' is only valid for Texture");
        return {};
      }
      if (parser.parseEqual() || parser.parseInteger(surfTexType))
        return {};
    } else {
      parser.emitError(parser.getCurrentLocation(), "unknown flag: ") << flag;
      return {};
    }
  }

  return get(parser.getContext(), deviceSideName, *kind, isExtern, isConstant,
             isManaged, surfTexType, normalized);
}

//===----------------------------------------------------------------------===//
// DataMemberAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult
DataMemberAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       cir::DataMemberType ty,
                       cir::DenseI32ArrayAttr memberPath) {
  if (!memberPath)
    return success(); // null pointer — always valid

  if (memberPath.empty())
    return emitError() << "#cir.data_member path must not be empty";

  cir::Type currentTy = ty.getClassTy();
  for (auto [step, idx] : llvm::enumerate(memberPath.asArrayRef())) {
    auto recTy = cir::dyn_cast<cir::RecordType>(currentTy);
    if (!recTy)
      return emitError() << "#cir.data_member path step " << step
                         << " reaches a non-record type";

    if (recTy.isIncomplete())
      return success(); // cannot validate further; trust the builder

    if (idx < 0 || static_cast<unsigned>(idx) >= recTy.getNumElements())
      return emitError() << "#cir.data_member path index " << idx << " at step "
                         << step << " is out of range";

    currentTy = recTy.getMembers()[idx];
  }

  if (currentTy != ty.getMemberTy())
    return emitError()
           << "member type of a #cir.data_member attribute must match "
              "the attribute type";

  return success();
}

//===----------------------------------------------------------------------===//
// MethodAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult MethodAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                 cir::MethodType type,
                                 std::optional<SymbolRefAttr> symbol,
                                 std::optional<uint64_t> vtable_index) {
  if (symbol.has_value() && vtable_index.has_value())
    return emitError()
           << "at most one of symbol and vtable_index can be present "
              "in #cir.method";

  return success();
}

Attribute MethodAttr::parse(AsmParser &parser, Type odsType) {
  auto ty = cir::dyn_cast_if_present<cir::MethodType>(odsType);
  if (!ty) {
    parser.emitError(parser.getCurrentLocation(), "expected !cir.method type");
    return {};
  }

  if (parser.parseLess().failed())
    return {};

  // Try to parse the null pointer constant.
  if (parser.parseOptionalKeyword("null").succeeded()) {
    if (parser.parseGreater().failed())
      return {};
    return get(ty);
  }

  // Try to parse a flat symbol ref for a pointer to non-virtual member
  // function.
  SymbolRefAttr symbol;
  cir::OptionalParseResult parseSymbolRefResult =
      parser.parseOptionalAttribute(symbol);
  if (parseSymbolRefResult.has_value()) {
    if (parseSymbolRefResult.value().failed())
      return {};
    if (parser.parseGreater().failed())
      return {};
    return get(ty, symbol);
  }

  // Parse a uint64 that represents the vtable index.
  std::uint64_t vtableIndex = 0;
  if (parser.parseKeyword("vtable_index"))
    return {};
  if (parser.parseEqual())
    return {};
  if (parser.parseInteger(vtableIndex))
    return {};

  if (parser.parseGreater())
    return {};

  return get(ty, vtableIndex);
}

void MethodAttr::print(AsmPrinter &printer) const {
  auto symbol = getSymbol();
  auto vtableIndex = getVtableIndex();

  printer << '<';
  if (symbol.has_value()) {
    printer << *symbol;
  } else if (vtableIndex.has_value()) {
    printer << "vtable_index = " << *vtableIndex;
  } else {
    printer << "null";
  }
  printer << '>';
}

//===----------------------------------------------------------------------===//
// CIR ConstArrayAttr
//===----------------------------------------------------------------------===//

LogicalResult
ConstArrayAttr::verify(function_ref<InFlightDiagnostic()> emitError, Type type,
                       Attribute elts, int trailingZerosNum) {

  const auto arrayTy = cir::dyn_cast_if_present<ArrayType>(type);
  if (!arrayTy)
    return emitError() << "expected !cir.array type";
  if (!(cir::isa<ArrayAttr, StringAttr>(elts)))
    return emitError() << "constant array expects ArrayAttr or StringAttr";

  if (cir::isa<StringAttr>(elts)) {
    const auto intTy = cir::dyn_cast<IntType>(arrayTy.getElementType());

    // TODO: add CIR type for char.
    if (!intTy || intTy.getWidth() != 8)
      return emitError()
             << "constant array element for string literals expects "
                "!cir.int<u, 8> element type";
    return success();
  }

  assert(cir::isa<ArrayAttr>(elts));
  const auto arrayAttr = cir::cast<cir::ArrayAttr>(elts);

  // Make sure both number of elements and subelement types match type.
  if (arrayAttr.size() > arrayTy.getSize())
    return emitError() << "constant array has " << arrayAttr.size()
                       << " values but array type has size "
                       << arrayTy.getSize();
  if (arrayTy.getSize() != arrayAttr.size() + trailingZerosNum)
    return emitError() << "constant array size should match type size";
  return success();
}

Attribute ConstArrayAttr::parse(AsmParser &parser, Type type) {
  SMLoc loc = parser.getCurrentLocation();
  // Parse literal '<'
  if (parser.parseLess())
    return {};

  // Parse variable 'value'
  FailureOr<Attribute> resultVal = FieldParser<Attribute>::parse(parser);
  if (failed(resultVal)) {
    parser.emitError(
        parser.getCurrentLocation(),
        "failed to parse ConstArrayAttr parameter 'value' which is "
        "to be a `Attribute`");
    return {};
  }

  if (cir::isa<ArrayAttr>(*resultVal)) {
    // An array may repeat the type.
    if (succeeded(parser.parseOptionalColon()) &&
        failed(FieldParser<Type>::parse(parser))) {
      parser.emitError(
          parser.getCurrentLocation(),
          "failed to parse ConstArrayAttr parameter 'type' which is "
          "to be a `::cir::Type`");
      return {};
    }
  } else if (auto str = cir::dyn_cast<StringAttr>(*resultVal);
             str && !str.getType()) {
    parser.emitError(parser.getCurrentLocation(),
                     "expected type declaration for string literal");
    return {};
  }

  unsigned zeros = 0;
  if (parser.parseOptionalComma().succeeded()) {
    if (parser.parseKeyword("trailing_zeros"))
      return {};
    auto arrayTy = cir::dyn_cast_if_present<cir::ArrayType>(type);
    if (!arrayTy) {
      parser.emitError(loc, "expected !cir.array type");
      return {};
    }
    zeros = arrayTy.getSize();
    if (auto str = cir::dyn_cast<cir::StringAttr>(*resultVal))
      zeros -= str.size();
    else if (auto elts = cir::dyn_cast<cir::ArrayAttr>(*resultVal))
      zeros -= elts.size();
  }

  // Parse literal '>'
  if (parser.parseGreater())
    return {};

  return parser.getChecked<ConstArrayAttr>(parser.getCurrentLocation(),
                                           parser.getContext(), type,
                                           resultVal.value(), zeros);
}

void ConstArrayAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printer.printStrippedAttrOrType(getElts());
  if (getTrailingZerosNum())
    printer << ", trailing_zeros";
  printer << ">";
}

//===----------------------------------------------------------------------===//
// CIR ConstVectorAttr
//===----------------------------------------------------------------------===//

LogicalResult
cir::ConstVectorAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                             Type type, ArrayAttr elts) {

  const auto vecType = cir::dyn_cast_if_present<cir::VectorType>(type);
  if (!vecType) {
    InFlightDiagnostic diag = emitError();
    diag << "type of cir::ConstVectorAttr is not a cir::VectorType: ";
    if (type)
      return diag << type;
    return diag << "'none'";
  }

  if (vecType.isScalable())
    return emitError() << "scalable vector constants are not supported";

  if (vecType.getFixedSize() != elts.size())
    return emitError()
           << "number of constant elements should match vector size";

  // Check if the types of the elements match
  for (Attribute element : elts) {
    auto typedElement = cir::dyn_cast<TypedAttr>(element);
    if (!typedElement || typedElement.getType() != vecType.getElementType())
      return emitError() << "constant type should match vector element type";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// CIR VTableAttr
//===----------------------------------------------------------------------===//

LogicalResult
cir::VTableAttr::verify(llvm::function_ref<cir::InFlightDiagnostic()> emitError,
                        cir::Type type, cir::ArrayAttr data,
                        cir::ArrayAttr addressPoints) {
  auto sTy = cir::dyn_cast_if_present<cir::RecordType>(type);
  if (!sTy)
    return emitError() << "expected !cir.struct or !cir.union type result";
  if (sTy.getMembers().empty() || data.empty())
    return emitError() << "expected record type with one or more subtype";

  if (cir::ConstRecordAttr::verify(emitError, type, data).failed())
    return failure();

  if (addressPoints.size() != data.size())
    return emitError() << "expected one address point for each vtable, got "
                       << addressPoints.size() << " for " << data.size()
                       << " vtables";

  for (const auto &[idx, element] :
       llvm::enumerate(data.getAsRange<cir::Attribute>())) {
    const auto &constArrayAttr = cir::dyn_cast<cir::ConstArrayAttr>(element);
    if (!constArrayAttr)
      return emitError() << "expected constant array subtype";

    auto arrayTy = cir::cast<cir::ArrayType>(constArrayAttr.getType());
    auto addressPoint =
        cir::dyn_cast<cir::AddressPointAttr>(addressPoints[idx]);
    if (!addressPoint)
      return emitError() << "expected an address point for vtable " << idx;
    if (addressPoint.getIndex() != static_cast<int32_t>(idx))
      return emitError() << "address point " << idx << " refers to vtable "
                         << addressPoint.getIndex();
    if (addressPoint.getOffset() < 0 ||
        static_cast<uint64_t>(addressPoint.getOffset()) > arrayTy.getSize())
      return emitError() << "address point offset " << addressPoint.getOffset()
                         << " is out of range of vtable " << idx;

    auto arrayElts = cir::cast<ArrayAttr>(constArrayAttr.getElts());
    LogicalResult result = success();
    for (cir::Attribute attr : arrayElts) {
      // An offset is of the type of an entry by construction.
      if (cir::isa<VTableOffsetAttr>(attr))
        continue;
      auto view = cir::dyn_cast<GlobalViewAttr>(attr);
      if (!view)
        result = emitError() << "expected GlobalViewAttr or VTableOffsetAttr";
      else if (!cir::isa_and_present<VTableEntryType>(view.getType()))
        result = emitError()
                 << "expected !cir.vtable_entry, got " << view.getType();
      else if (view.getIndices())
        result = emitError() << "a vtable entry cannot refer into a symbol";
    }
    if (failed(result))
      return result;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// DynamicCastInfoAtttr definitions
//===----------------------------------------------------------------------===//

std::string DynamicCastInfoAttr::getAlias() const {
  // The alias looks like: `dyn_cast_info_<src>_<dest>`

  std::string alias = "dyn_cast_info_";

  alias.append(getSrcRtti().getSymbol().getValue());
  alias.push_back('_');
  alias.append(getDestRtti().getSymbol().getValue());

  return alias;
}

// TODO: Give type_info a distinct CIR type so we can verify that a
// SymbolRefAttr actually names a type_info global.
static bool isRttiPtr(cir::Type ty) {
  auto ptrTy = cir::dyn_cast_if_present<cir::PointerType>(ty);
  if (!ptrTy)
    return false;

  auto pointeeIntTy = cir::dyn_cast<cir::IntType>(ptrTy.getPointee());
  if (!pointeeIntTy)
    return false;

  return pointeeIntTy.isUnsigned() && pointeeIntTy.getWidth() == 8;
}

LogicalResult DynamicCastInfoAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, cir::GlobalViewAttr srcRtti,
    cir::GlobalViewAttr destRtti, cir::SymbolRefAttr runtimeFunc,
    cir::SymbolRefAttr badCastFunc, cir::IntAttr offsetHint) {
  if (!isRttiPtr(srcRtti.getType()))
    return emitError() << "srcRtti must be an RTTI pointer";

  if (!isRttiPtr(destRtti.getType()))
    return emitError() << "destRtti must be an RTTI pointer";

  return success();
}

//===----------------------------------------------------------------------===//
// EhFilterAttr definitions
//===----------------------------------------------------------------------===//

LogicalResult EhFilterAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                   cir::ArrayAttr permittedTypes) {
  for (cir::Attribute typeAttr : permittedTypes) {
    auto rtti = cir::dyn_cast<cir::GlobalViewAttr>(typeAttr);
    if (!rtti || !isRttiPtr(rtti.getType()))
      return emitError() << "permitted type list must contain only type info "
                            "symbols";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// RecordLayoutAttr
//===----------------------------------------------------------------------===//

Attribute RecordLayoutAttr::parse(AsmParser &parser, Type odsType) {
  (void)odsType;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess() || parser.parseKeyword("arg_passing_kind") ||
      parser.parseEqual())
    return {};

  FailureOr<ArgPassingKind> kind = detail::parseEnum<ArgPassingKind>(
      parser, ArgPassingKindInfo, "record argument passing eligibility");
  if (failed(kind))
    return {};

  if (parser.parseComma() || parser.parseKeyword("has_trivial_dtor") ||
      parser.parseEqual())
    return {};
  FailureOr<bool> hasTrivialDtor = FieldParser<bool>::parse(parser);
  if (failed(hasTrivialDtor))
    return {};

  if (parser.parseComma() || parser.parseKeyword("record_align") ||
      parser.parseEqual())
    return {};
  FailureOr<uint64_t> recordAlign = FieldParser<uint64_t>::parse(parser);
  if (failed(recordAlign))
    return {};

  // An omitted unadjusted_align stores the record alignment. The optional
  // fields may follow record_align in any order.
  uint64_t unadjustedAlign = *recordAlign;
  bool transparentUnion = false;
  bool flexibleArrayMember = false;
  while (succeeded(parser.parseOptionalComma())) {
    if (succeeded(parser.parseOptionalKeyword("unadjusted_align"))) {
      if (parser.parseEqual())
        return {};
      FailureOr<uint64_t> parsed = FieldParser<uint64_t>::parse(parser);
      if (failed(parsed))
        return {};
      unadjustedAlign = *parsed;
      continue;
    }
    if (succeeded(parser.parseOptionalKeyword("transparent_union"))) {
      if (parser.parseEqual())
        return {};
      FailureOr<bool> parsed = FieldParser<bool>::parse(parser);
      if (failed(parsed))
        return {};
      transparentUnion = *parsed;
      continue;
    }
    if (succeeded(parser.parseOptionalKeyword("flexible_array_member"))) {
      if (parser.parseEqual())
        return {};
      FailureOr<bool> parsed = FieldParser<bool>::parse(parser);
      if (failed(parsed))
        return {};
      flexibleArrayMember = *parsed;
      continue;
    }
    parser.emitError(parser.getCurrentLocation(),
                     "expected unadjusted_align, transparent_union or "
                     "flexible_array_member");
    return {};
  }

  if (parser.parseGreater())
    return {};
  return parser.getChecked<RecordLayoutAttr>(
      loc, parser.getContext(), *kind, *hasTrivialDtor, *recordAlign,
      unadjustedAlign, transparentUnion, flexibleArrayMember);
}

void RecordLayoutAttr::print(AsmPrinter &printer) const {
  printer << "<arg_passing_kind = ";
  printer.printStrippedAttrOrType(getArgPassingKind());
  printer << ", has_trivial_dtor = ";
  printer.printStrippedAttrOrType(getHasTrivialDtor());
  printer << ", record_align = ";
  printer.printStrippedAttrOrType(getRecordAlign());
  // Print unadjusted_align only when it differs from record_align.
  if (getUnadjustedAlign() != getRecordAlign()) {
    printer << ", unadjusted_align = ";
    printer.printStrippedAttrOrType(getUnadjustedAlign());
  }
  if (getTransparentUnion()) {
    printer << ", transparent_union = ";
    printer.printStrippedAttrOrType(getTransparentUnion());
  }
  if (getFlexibleArrayMember()) {
    printer << ", flexible_array_member = ";
    printer.printStrippedAttrOrType(getFlexibleArrayMember());
  }
  printer << '>';
}

//===----------------------------------------------------------------------===//
// RecordLayout lookup
//===----------------------------------------------------------------------===//

RecordLayoutAttr cir::tryGetRecordLayout(cir::Module mod,
                                         cir::StringAttr name) {
  if (!name)
    return {};
  auto dict = mod->getAttrOfType<cir::DictionaryAttr>(AttrName::RecordLayouts);
  if (!dict)
    return {};
  return dict.getAs<RecordLayoutAttr>(name);
}

RecordLayoutAttr cir::getRecordLayout(cir::Module mod, cir::StringAttr name) {
  RecordLayoutAttr attr = tryGetRecordLayout(mod, name);
  assert(attr && "record layout entry missing for named record");
  return attr;
}

//===----------------------------------------------------------------------===//
// TBAA attributes
//===----------------------------------------------------------------------===//

bool TBAATypeDescriptorAttr::classof(cir::Attribute attr) {
  return cir::isa<TBAAOmnipotentCharAttr, TBAAVTablePointerAttr, TBAAScalarAttr,
                  TBAAStructAttr>(attr);
}

LogicalResult
TBAAStructAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       llvm::StringRef id, ArrayRef<TBAAMemberAttr> members) {
  if (!llvm::is_sorted(members, [](TBAAMemberAttr a, TBAAMemberAttr b) {
        return a.getOffset() < b.getOffset();
      }))
    return emitError() << "expected the member offsets of TBAA struct '" << id
                       << "' to be non-decreasing";
  return success();
}

LogicalResult TBAATagAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  TBAATypeDescriptorAttr base,
                                  TBAATypeDescriptorAttr access,
                                  uint64_t offset) {
  if (cir::isa<TBAAStructAttr>(access))
    return emitError() << "expected the access type to be a scalar TBAA type "
                          "descriptor";
  if (!cir::isa<TBAAStructAttr>(base) && (base != access || offset != 0))
    return emitError() << "expected a non-struct base to match the access "
                          "type at offset zero";

  // Walk the access path like the LLVM TBAA verifier; the access type must be
  // on it.
  TBAATypeDescriptorAttr node = base;
  uint64_t remaining = offset;
  while (auto record = cir::dyn_cast<TBAAStructAttr>(node)) {
    ArrayRef<TBAAMemberAttr> members = record.getMembers();
    auto it = llvm::upper_bound(members, remaining,
                                [](uint64_t off, TBAAMemberAttr member) {
                                  return off < member.getOffset();
                                });
    if (it == members.begin())
      return emitError() << "TBAA struct '" << record.getId()
                         << "' has no member at offset " << remaining;
    --it;
    remaining -= it->getOffset();
    node = it->getTypeDesc();
  }
  if (remaining != 0)
    return emitError() << "TBAA access offset " << offset
                       << " does not point at the start of a scalar member";
  while (node != access) {
    auto scalar = cir::dyn_cast<TBAAScalarAttr>(node);
    if (!scalar)
      return emitError() << "TBAA access type is not on the access path of "
                            "the base type at offset "
                         << offset;
    node = scalar.getParent()
               ? TBAATypeDescriptorAttr(scalar.getParent())
               : TBAAOmnipotentCharAttr::get(scalar.getContext());
  }
  return success();
}
