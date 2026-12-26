//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the CIR dialect and its operations.
//
//===----------------------------------------------------------------------===//

#include "CIROpDefinitions.h"

#include "clang/CIR/IR/Builder.h"
#include "clang/CIR/IR/DataLayout.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/ParamAttrs.h"
#include "clang/CIR/IR/SideEffects.h"

#include "clang/Basic/TargetCXXABI.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// CIR Dialect
//===----------------------------------------------------------------------===//

static std::optional<APInt> getIntOrBoolConstant(cir::Attribute attr) {
  if (auto intAttr = cir::dyn_cast_if_present<cir::IntAttr>(attr))
    return intAttr.getValue();
  if (auto boolAttr = cir::dyn_cast_if_present<cir::BoolAttr>(attr))
    return APInt(1, boolAttr.getValue());
  return std::nullopt;
}

static cir::Attribute makeIntOrBoolConstant(cir::Type type,
                                            const APInt &value) {
  if (cir::isa<cir::BoolType>(type))
    return cir::BoolAttr::get(type.getContext(), !value.isZero());
  return cir::IntAttr::get(type, value);
}

// Fold an integer binary operator that has constant operands, using a functor
// to do the APInt math. If either operand is a poison, or if the functor fails
// at converting the operations, the result is a poison.
// If the inputs aren't constant int operands (or bool), this fails.
static cir::Attribute foldIntBinOp(
    cir::Attribute lhs, cir::Attribute rhs, cir::Type type,
    llvm::function_ref<std::optional<APInt>(const APInt &, const APInt &)>
        fold) {
  if (cir::isa_and_present<cir::PoisonAttr>(lhs) ||
      cir::isa_and_present<cir::PoisonAttr>(rhs))
    return cir::PoisonAttr::get(type);

  std::optional<APInt> lhsVal = getIntOrBoolConstant(lhs);
  if (!lhsVal)
    return {};

  std::optional<APInt> rhsVal = getIntOrBoolConstant(rhs);
  if (!rhsVal)
    return {};

  std::optional<APInt> result = fold(*lhsVal, *rhsVal);
  if (!result)
    return cir::PoisonAttr::get(type);

  return makeIntOrBoolConstant(type, *result);
}

using DivRemCheckTy = APInt (APInt::*)(const APInt &) const;
static cir::Attribute foldIntDivRemOp(cir::Attribute lhs, cir::Attribute rhs,
                                      cir::Type type,
                                      DivRemCheckTy signedFunctor,
                                      DivRemCheckTy unsignedFunctor) {
  auto intTy = cir::dyn_cast<cir::IntType>(type);
  bool isSigned = intTy && intTy.isSigned();

  auto functor = [isSigned, signedFunctor, unsignedFunctor](
                     const APInt &l, const APInt &r) -> std::optional<APInt> {
    // Div/rem by zero and INT_MIN / -1 are UB, and IRBuilder folds them to
    // poison, so do the same here.
    if (r.isZero() || (isSigned && l.isMinSignedValue() && r.isAllOnes()))
      return std::nullopt;

    return isSigned ? (l.*signedFunctor)(r) : (l.*unsignedFunctor)(r);
  };

  return foldIntBinOp(lhs, rhs, type, functor);
}

Operation cir::materializeConstant(OpBuilder &builder, Attribute value,
                                   Type type, Location loc) {
  return ConstantOp::create(builder, loc, type, cast<TypedAttr>(value));
}

static bool isOpenCLVersionAttrName(StringRef attrName) {
  return attrName == AttrName::OpenCLVersion ||
         attrName == AttrName::OpenCLCXXVersion ||
         attrName == AttrName::OpenCLSPIRVersion;
}

static LogicalResult verifyOpenCLVersionAttrPlacement(Operation op,
                                                      NamedAttribute attr) {
  StringRef attrName = attr.getName().getValue();
  if (isa<Module>(op))
    return success();

  return op.emitError() << attrName
                        << " attribute must be attached to a module";
}

static bool areOpenCLVersionsCompatible(cir::OpenCLVersionAttr openCLVersion,
                                        cir::OpenCLVersionAttr cxxVersion) {
  return (openCLVersion.getMajorVersion() == 2 &&
          openCLVersion.getMinorVersion() == 0 &&
          cxxVersion.getMajorVersion() == 1 &&
          cxxVersion.getMinorVersion() == 0) ||
         (openCLVersion.getMajorVersion() == 3 &&
          openCLVersion.getMinorVersion() == 0 &&
          cxxVersion.getMajorVersion() == 2021 &&
          cxxVersion.getMinorVersion() == 0);
}

static LogicalResult verifyOpenCLCXXVersion(Module module,
                                            cir::OpenCLVersionAttr cxxVersion) {
  Attribute openCLAttr = module->getAttrs().get(AttrName::OpenCLVersion);
  if (!openCLAttr)
    return module.emitError()
           << "module attribute '" << AttrName::OpenCLCXXVersion
           << "' requires the companion attribute '" << AttrName::OpenCLVersion
           << "'";

  auto openCLVersion = dyn_cast<cir::OpenCLVersionAttr>(openCLAttr);
  if (!openCLVersion)
    return success();

  if (!areOpenCLVersionsCompatible(openCLVersion, cxxVersion))
    return module.emitError("incompatible OpenCL and C++ for OpenCL versions");

  return success();
}

static LogicalResult verifyOpenCLVersionAttr(Operation op,
                                             NamedAttribute attr) {
  if (failed(verifyOpenCLVersionAttrPlacement(op, attr)))
    return failure();

  StringRef attrName = attr.getName().getValue();
  auto version = dyn_cast<cir::OpenCLVersionAttr>(attr.getValue());
  if (!version) {
    return op.emitError() << "expected " << attrName
                          << " to be #cir.cl.version";
  }

  if (attrName == AttrName::OpenCLCXXVersion)
    return verifyOpenCLCXXVersion(cast<Module>(op), version);

  return success();
}

// Checks the attributes of the arguments or results of a function.
static LogicalResult verifyArgOrResultAttrs(Operation op, ArrayAttr attrs) {
  if (attrs)
    for (Attribute dict : attrs)
      for (NamedAttribute attr : cast<DictionaryAttr>(dict))
        if (isOpenCLVersionAttrName(attr.getName().getValue()) &&
            failed(verifyOpenCLVersionAttrPlacement(op, attr)))
          return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// Named attributes
//===----------------------------------------------------------------------===//

static LogicalResult verifyOffloadKind(cir::Module module,
                                       cir::OffloadKind expected) {
  // The nested module has not been verified.
  auto attr = cir::dyn_cast_if_present<cir::OffloadKindAttr>(
      module->getAttrs().get(cir::AttrName::OffloadKind));
  if (!attr)
    return module.emitOpError() << "expects '" << cir::AttrName::OffloadKind
                                << "' offload kind attribute";
  if (attr.getValue() != expected)
    return module.emitOpError()
           << "expects '" << cir::AttrName::OffloadKind << "' value '"
           << cir::stringifyOffloadKind(expected) << "'";
  return success();
}

// A module marked with `cir.offload.container` holds the host module followed
// by one or more device modules, each tagged with `cir.offload.kind`. Keeping
// the host module first gives later offload passes a simple convention for
// finding the host side while iterating the remaining device modules.
static LogicalResult verifyOffloadContainer(cir::Module container) {
  cir::Block body = container.getBody();
  if (body.empty())
    return container.emitOpError()
           << "expects host module as the first nested op";

  auto host = cir::dyn_cast<cir::Module>(body.front());
  if (!host)
    return container.emitOpError()
           << "expects host module as the first nested op";
  if (failed(verifyOffloadKind(host, cir::OffloadKind::Host)))
    return failure();

  // At least one device module is required after the host module.
  if (std::next(body.begin()) == body.end())
    return container.emitOpError() << "expects at least one device module";

  for (auto op : llvm::drop_begin(body)) {
    auto module = cir::dyn_cast<cir::Module>(op);
    if (!module)
      return container.emitOpError()
             << "expects only nested builtin.module ops";
    if (failed(verifyOffloadKind(module, cir::OffloadKind::Device)))
      return failure();
  }
  return success();
}

namespace {
struct NamedAttrInfo {
  StringLiteral name;
  StringLiteral type;
  bool (*hasType)(Attribute);
  // The only op that can have the attribute, or null.
  const OpInfo *op;
};
} // namespace

#define GET_NAMED_ATTR_INFOS
#include "clang/CIR/Dialect/IR/CIREnums.inc"

static const NamedAttrInfo *findNamedAttr(StringRef name) {
  const NamedAttrInfo *info = llvm::lower_bound(
      namedAttrInfos, name,
      [](const NamedAttrInfo &i, StringRef name) { return i.name < name; });
  return info != std::end(namedAttrInfos) && info->name == name ? info
                                                                : nullptr;
}

bool cir::isNamedAttr(StringRef name) { return findNamedAttr(name); }

LogicalResult cir::verifyNamedAttribute(Operation op, NamedAttribute attr) {
  StringRef name = attr.getName();
  Attribute value = attr.getValue();
  const NamedAttrInfo *info = findNamedAttr(name);
  if (!info)
    return success();
  if (isOpenCLVersionAttrName(name))
    return verifyOpenCLVersionAttr(op, attr);
  if (info->op && &op.getInfo() != info->op)
    return op.emitOpError()
           << "expects '" << name << "' attribute to be attached to '"
           << info->op->name << "'";

  // LoweringPrepare uses this attribute directly as the fatbin global's
  // initializer, so it must be a valid #cir.const_array payload for its type.
  if (name == AttrName::CUDADeviceBinary) {
    auto bytes = cir::dyn_cast<cir::StringAttr>(value);
    auto arrayTy =
        bytes ? cir::dyn_cast_if_present<cir::ArrayType>(bytes.getType())
              : nullptr;
    if (!arrayTy || arrayTy.getSize() != bytes.size())
      return op.emitOpError()
             << "expects '" << name
             << "' to be a string typed as an array of its length";
    return cir::ConstArrayAttr::verify([&] { return op.emitOpError(); },
                                       arrayTy, bytes,
                                       /*trailingZerosNum=*/0);
  }
  if (name == AttrName::CUDAOffloadEntries) {
    auto entries = cir::dyn_cast<cir::ArrayAttr>(value);
    if (!entries ||
        !llvm::all_of(entries, llvm::IsaPred<cir::CUDAOffloadEntryAttr>))
      return op.emitOpError() << "expects '" << name
                              << "' to be an array of #cir.cu.offload_entry";
    return success();
  }

  if (!info->hasType(value)) {
    if (name == AttrName::OptInfo)
      return op.emitOpError() << "malformed " << name << " attribute";
    return op.emitOpError() << "expects '" << name << "' to be " << info->type;
  }

  if (auto abi = attr.getAs(AttrName::CXXABI)) {
    StringRef abival = abi.getValue();
    if (!clang::TargetCXXABI::isABI(abival))
      return op.emitOpError() << "unknown C++ ABI '" << abival << "'";
    clang::TargetCXXABI::Kind kind = clang::TargetCXXABI::getKind(abival);
    // The triple may not have been checked yet.
    if (auto triple = cir::dyn_cast_if_present<cir::StringAttr>(
            op.getAttrs().get(AttrName::Triple)))
      if (!clang::TargetCXXABI::isSupportedCXXABI(
              llvm::Triple(triple.getValue()), kind))
        return op.emitOpError()
               << "C++ ABI '" << abival << "' is not supported on target '"
               << triple.getValue() << "'";
  } else if (auto tripleStr = attr.getAs(AttrName::Triple)) {
    if (!op.hasTrait(OpTrait::SymbolTable))
      return op.emitOpError()
             << "expects '" << name << "' attribute to be attached to a module";
    // "Validate" our triple by checking if it has a known architecture;
    // although not all triples have a corresponding clang TargetInfo.
    if (llvm::Triple(tripleStr.getValue()).getArch() ==
        llvm::Triple::UnknownArch)
      return op.emitOpError() << "unknown triple '" << tripleStr.getValue()
                              << "' in '" << name << "' attribute";
  } else if (attr.getAs(AttrName::OffloadContainer)) {
    return verifyOffloadContainer(cir::cast<cir::Module>(op));
  } else if (attr.getAs(AttrName::CatchCopyThunk)) {
    // A catch-copy thunk runs in a terminate scope (C++ [except.terminate]), so
    // its body has no EH cleanups, handlers, or unwind edges.
    auto hasEHCleanup = [](cir::Operation nested) {
      if (auto cleanup = cir::dyn_cast<cir::CleanupOp>(nested))
        return cleanup.getCleanupKindAttr().isEH();
      if (auto loop = cir::dyn_cast<cir::LoopOpInterface>(nested))
        return loop.maybeGetCleanup() && loop.maybeGetCleanupKind().isEH();
      return false;
    };
    cir::WalkResult result = op.walk([&](cir::Operation nested) {
      if (cir::isa<cir::TryOp>(nested) || hasEHCleanup(nested)) {
        nested.emitOpError() << "not allowed in a function with the '"
                             << AttrName::CatchCopyThunk << "' attribute";
        return cir::WalkResult::interrupt();
      }
      return cir::WalkResult::advance();
    });
    return cir::failure(result.wasInterrupted());
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

// Parses one of the keywords provided in the list `keywords` and returns the
// position of the parsed keyword in the list. If none of the keywords from the
// list is parsed, returns -1.
static int parseOptionalKeywordAlternative(AsmParser &parser,
                                           ArrayRef<llvm::StringRef> keywords) {
  for (auto en : llvm::enumerate(keywords)) {
    if (succeeded(parser.parseOptionalKeyword(en.value())))
      return en.index();
  }
  return -1;
}

namespace {
template <typename Ty> struct EnumTraits {};

#define REGISTER_ENUM_TYPE(Ty)                                                 \
  template <> struct EnumTraits<cir::Ty> {                                     \
    static llvm::StringRef stringify(cir::Ty value) {                          \
      return stringify##Ty(value);                                             \
    }                                                                          \
    static unsigned getMaxEnumVal() { return cir::getMaxEnumValFor##Ty(); }    \
  }

REGISTER_ENUM_TYPE(GlobalLinkageKind);
REGISTER_ENUM_TYPE(VisibilityKind);
REGISTER_ENUM_TYPE(CallingConv);
} // namespace

// Parse an enum from the keyword, or default to the provided default value.
// The return type is the enum type by default, unless overriden with the
// second template argument.
template <typename EnumTy, typename RetTy = EnumTy>
static RetTy parseOptionalCIRKeyword(AsmParser &parser, EnumTy defaultValue) {
  llvm::SmallVector<llvm::StringRef, 10> names;
  for (unsigned i = 0, e = EnumTraits<EnumTy>::getMaxEnumVal(); i <= e; ++i)
    names.push_back(EnumTraits<EnumTy>::stringify(static_cast<EnumTy>(i)));

  int index = parseOptionalKeywordAlternative(parser, names);
  if (index == -1)
    return static_cast<RetTy>(defaultValue);
  return static_cast<RetTy>(index);
}

// Parse an enum from the keyword, return failure if the keyword is not found.
template <typename EnumTy, typename RetTy = EnumTy>
static ParseResult parseCIRKeyword(AsmParser &parser, RetTy &result) {
  llvm::SmallVector<llvm::StringRef, 10> names;
  for (unsigned i = 0, e = EnumTraits<EnumTy>::getMaxEnumVal(); i <= e; ++i)
    names.push_back(EnumTraits<EnumTy>::stringify(static_cast<EnumTy>(i)));

  int index = parseOptionalKeywordAlternative(parser, names);
  if (index == -1)
    return failure();
  result = static_cast<RetTy>(index);
  return success();
}

// Stores the entries of an attribute dictionary, some of which may be fields.
static ParseResult setFieldsAndAttrs(OpAsmParser &parser, SMLoc loc,
                                     OperationState &state,
                                     const NamedAttrList &attrs) {
  for (NamedAttribute attr : attrs.getAttrs()) {
    std::optional<unsigned> field = state.info.findField(attr.getName());
    if (!field)
      state.attributes.append(attr);
    else if (failed(setFieldFromAttr(state.info, *field, state.fieldData.data(),
                                     attr.getValue())))
      return parser.emitError(loc, "invalid value of attribute '")
             << attr.getName().getValue() << "': " << attr.getValue();
  }
  return success();
}

static ParseResult parseFieldsAndAttrDict(OpAsmParser &parser,
                                          OperationState &state) {
  NamedAttrList attrs;
  SMLoc loc = parser.getCurrentLocation();
  return failure(parser.parseOptionalAttrDict(attrs) ||
                 setFieldsAndAttrs(parser, loc, state, attrs));
}

// The named attributes of an op followed by its present fields by name.
static SmallVector<NamedAttribute>
getAttrsAndFields(Operation op, function_ref<bool(StringRef)> includeField) {
  SmallVector<NamedAttribute> attrs(op.getAttrs().begin(), op.getAttrs().end());
  size_t numNamed = attrs.size();
  const OpInfo &info = op.getInfo();
  for (auto [i, field] : llvm::enumerate(info.fields))
    if (field.kind != FieldInfo::Segments && includeField(field.name))
      if (Attribute attr = getFieldAsAttr(op, i))
        attrs.emplace_back(StringAttr::get(op.getContext(), field.name), attr);
  llvm::sort(attrs.begin() + numNamed, attrs.end(),
             [](NamedAttribute a, NamedAttribute b) {
               return a.getName().getValue() < b.getName().getValue();
             });
  return attrs;
}

// Check if a region's termination omission is valid and, if so, creates and
// inserts the omitted terminator into the region.
static LogicalResult ensureRegionTerm(OpAsmParser &parser, Region region,
                                      SMLoc errLoc) {
  Location eLoc = parser.getEncodedSourceLoc(parser.getCurrentLocation());
  OpBuilder builder(parser.getBuilder().getContext());

  // Insert empty block in case the region is empty to ensure the terminator
  // will be inserted
  if (region.empty())
    builder.createBlock(region);

  Block block = region.back();
  // Region is properly terminated: nothing to do.
  if (!block.empty() && block.back().hasTrait(OpTrait::IsTerminator))
    return success();

  // Check for invalid terminator omissions.
  if (!region.hasOneBlock())
    return parser.emitError(errLoc,
                            "multi-block region must not omit terminator");

  // Terminator was omitted correctly: recreate it.
  builder.setInsertionPointToEnd(block);
  cir::YieldOp::create(builder, eLoc);
  return success();
}

// True if the region's terminator should be omitted.
static bool omitRegionTerm(cir::Region r) {
  const auto singleNonEmptyBlock = r.hasOneBlock() && !r.back().empty();
  const auto yieldsNothing = [&r]() {
    auto y = dyn_cast<cir::YieldOp>(r.back().getTerminator());
    return y && y.getArgs().empty();
  };
  return singleNonEmptyBlock && yieldsNothing();
}

// Verifies that the given operand is produced by an operation of type
// ExpectedProducerOp.
template <typename ExpectedProducerOp>
static LogicalResult verifyProducedBy(Operation op, Value operand,
                                      StringRef operandName) {
  Operation producer = operand.getDefiningOp(op);
  if (!producer || !isa<ExpectedProducerOp>(producer))
    return op.emitOpError()
           << "operand '" << operandName << "' must be produced by '"
           << ExpectedProducerOp::getOperationName() << "'";
  return success();
}

std::optional<llvm::Triple> cir::getTripleFromModule(cir::Module mod) {
  auto tripleAttr = mod->getAttr(AttrName::Triple);
  if (!tripleAttr)
    return std::nullopt;

  // verifyNamedAttribute has rejected an unknown triple.
  return llvm::Triple{tripleAttr.getValue()};
}

//===----------------------------------------------------------------------===//
// InlineKindAttr (FIXME: remove once FuncOp uses assembly format)
//===----------------------------------------------------------------------===//

static ParseResult parseInlineKindAttr(OpAsmParser &parser,
                                       std::optional<cir::InlineKind> &result) {
  // Static list of possible inline kind keywords
  static constexpr llvm::StringRef keywords[] = {"no_inline", "always_inline",
                                                 "inline_hint"};

  // Parse the inline kind keyword (optional)
  llvm::StringRef keyword;
  if (parser.parseOptionalKeyword(&keyword, keywords).failed()) {
    return success();
  }

  // Parse the enum value from the keyword
  result = symbolizeInlineKind(keyword);
  if (!result) {
    return parser.emitError(parser.getCurrentLocation(), "expected one of [")
           << llvm::join(llvm::ArrayRef(keywords), ", ")
           << "] for inlineKind, got: " << keyword;
  }

  return success();
}

static void printInlineKindAttr(OpAsmPrinter &p,
                                std::optional<cir::InlineKind> inlineKind) {
  if (inlineKind)
    p << " " << stringifyInlineKind(*inlineKind);
}

//===----------------------------------------------------------------------===//
// CIR Custom Parsers/Printers
//===----------------------------------------------------------------------===//

cir::ParseResult cir::parseOmittedTerminatorRegion(cir::OpAsmParser &parser,
                                                   cir::Region region) {
  auto regionLoc = parser.getCurrentLocation();
  if (parser.parseRegion(region))
    return failure();
  if (ensureRegionTerm(parser, region, regionLoc).failed())
    return failure();
  return success();
}

void cir::printOmittedTerminatorRegion(cir::OpAsmPrinter &printer,
                                       cir::ScopeOp &op, cir::Region region) {
  printer.printRegion(region,
                      /*printEntryBlockArgs=*/false,
                      /*printBlockTerminators=*/!omitRegionTerm(region));
}

OptionalParseResult
cir::parseGlobalMemorySpace(AsmParser &p, ptr::MemorySpaceAttrInterface &attr) {
  SMLoc loc = p.getCurrentLocation();
  if (parseMemorySpace(p, attr).failed())
    return ParseResult(
        p.emitError(loc, "failed to parse Address Space Value for GlobalOp"));
  return ParseResult(success());
}

void cir::printGlobalMemorySpace(AsmPrinter &printer, cir::GlobalOp,
                                 ptr::MemorySpaceAttrInterface attr) {
  printMemorySpace(printer, attr);
}

//===----------------------------------------------------------------------===//
// AllocaOp
//===----------------------------------------------------------------------===//

bool cir::usesRelativeVTables(Module mod) {
  return DataLayout(mod).target.relativeVTables;
}

uint64_t cir::getVTableEntrySize(cir::Context *ctx,
                                 const cir::DataLayout &dataLayout) {
  return dataLayout.getTypeSize(cir::VTableEntryType::get(ctx));
}

AllocaOp cir::getUnderlyingAlloca(const Tables &t, Value addr) {
  cir::Value ptr = addr;
  while (cir::CastOp castOp = ptr.getDefiningOp<cir::CastOp>(t)) {
    if (!castOp.isAllocaPreservingCast())
      break;
    ptr = castOp.getSrc();
  }
  return ptr.getDefiningOp<cir::AllocaOp>(t);
}

//===----------------------------------------------------------------------===//
// ArrayCtor & ArrayDtor
//===----------------------------------------------------------------------===//

template <typename Op> static LogicalResult verifyArrayCtorDtor(Op op) {
  auto ptrTy = cir::cast<cir::PointerType>(op.getAddr().getType(op));
  cir::Type pointeeTy = ptrTy.getPointee();

  cir::Block body = op.getBody().front();
  if (body.getNumArguments() != 1)
    return op.emitOpError("body must have exactly one block argument");

  auto expectedEltPtrTy =
      cir::dyn_cast<cir::PointerType>(body.getArgument(0).getType(op));
  if (!expectedEltPtrTy)
    return op.emitOpError("block argument must be a !cir.ptr type");

  if (op.getNumElements()) {
    auto recTy = cir::dyn_cast<cir::RecordType>(pointeeTy);
    if (!recTy)
      return op.emitOpError(
          "when 'num_elements' is present, 'addr' must be a pointer to a "
          "!cir.struct or !cir.union type");

    if (expectedEltPtrTy != ptrTy)
      return op.emitOpError("when 'num_elements' is present, 'addr' type must "
                            "match the block argument type");
  } else {
    auto arrayTy = cir::dyn_cast<cir::ArrayType>(pointeeTy);
    if (!arrayTy)
      return op.emitOpError(
          "when 'num_elements' is absent, 'addr' must be a pointer to a "
          "!cir.array type");

    cir::Type innerEltTy = arrayTy.getElementType();
    while (auto nested = cir::dyn_cast<cir::ArrayType>(innerEltTy))
      innerEltTy = nested.getElementType();

    auto recTy = cir::dyn_cast<cir::RecordType>(innerEltTy);
    if (!recTy)
      return op.emitOpError("the block argument type must be a pointer to a "
                            "!cir.struct or !cir.union type");

    if (expectedEltPtrTy.getPointee() != innerEltTy)
      return op.emitOpError(
          "block argument pointee type must match the innermost array "
          "element type");

    if (expectedEltPtrTy.getAddrSpace() != ptrTy.getAddrSpace())
      return op.emitOpError(
          "block argument address space must match the 'addr' address space");
  }

  return success();
}

LogicalResult cir::ArrayCtor::verify() {
  if (failed(verifyArrayCtorDtor(*this)))
    return failure();

  cir::Region partialDtor = getPartialDtor();
  if (!partialDtor.empty()) {
    cir::Block dtorBlock = partialDtor.front();
    if (dtorBlock.getNumArguments() != 1)
      return emitOpError("partial_dtor must have exactly one block argument");

    auto bodyArgTy = getBody().front().getArgument(0).getType(*this);
    if (dtorBlock.getArgument(0).getType(*this) != bodyArgTy)
      return emitOpError("partial_dtor block argument type must match "
                         "the body block argument type");
  }
  return success();
}
LogicalResult cir::ArrayDtor::verify() { return verifyArrayCtorDtor(*this); }

//===----------------------------------------------------------------------===//
// DeleteArrayOp
//===----------------------------------------------------------------------===//

LogicalResult cir::DeleteArrayOp::verify() {
  if (getDtorMayThrow() && !getElementDtorAttr())
    return emitOpError(
        "'dtor_may_throw' requires an 'element_dtor' to be present");

  if (!getElementAlign() && hasArrayCookie())
    return emitOpError("'element_align' must be present if an 'element_dtor' "
                       "is present or 'delete_params' takes the size");
  return success();
}

//===----------------------------------------------------------------------===//
// NewArrayOp
//===----------------------------------------------------------------------===//

LogicalResult cir::NewArrayOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  auto fn = symbolTable.lookup<cir::FuncOp>(*this, getCalleeAttr());
  if (!fn)
    return emitOpError("'")
           << getCalleeAttr() << "' does not reference a valid "
           << "function";

  cir::FuncType fnType = fn.getFunctionType();
  if (fnType.getNumInputs() != getNumOperands() ||
      !llvm::equal(fnType.getInputs(), getOperandTypes()))
    return emitOpError("operand types must match the parameters of '")
           << getCalleeAttr() << "'";
  if (fnType.getReturnType() != getAllocation().getType(*this))
    return emitOpError("result type must match the return type of '")
           << getCalleeAttr() << "'";
  return success();
}

//===----------------------------------------------------------------------===//
// AssumeOp
//===----------------------------------------------------------------------===//

void cir::printAssumeBundle(OpAsmPrinter &p, cir::AssumeOp op,
                            cir::AssumeBundleKind kind, OperandRange bundleArgs,
                            TypeRange bundleArgTypes) {
  if (kind == cir::AssumeBundleKind::None)
    return;

  p << " " << cir::stringifyAssumeBundleKind(kind);
  if (bundleArgs.empty())
    return;

  p << "(";
  p.printOperands(bundleArgs);
  p << " : ";
  llvm::interleaveComma(bundleArgTypes, p);
  p << ")";
}

ParseResult cir::parseAssumeBundle(
    OpAsmParser &p, cir::AssumeBundleKind &bundleKind,
    llvm::SmallVector<cir::OpAsmParser::UnresolvedOperand, 4> &bundleArgs,
    llvm::SmallVector<cir::Type, 1> &bundleArgTypes) {
  StringRef keyword;
  auto loc = p.getCurrentLocation();
  if (failed(p.parseOptionalKeyword(&keyword))) {
    bundleKind = cir::AssumeBundleKind::None;
    return success();
  }

  std::optional<cir::AssumeBundleKind> parsedKind =
      cir::symbolizeAssumeBundleKind(keyword);
  if (!parsedKind)
    return p.emitError(loc, "unknown assume bundle kind '") << keyword << "'";

  bundleKind = *parsedKind;

  if (p.parseOptionalLParen())
    return success();

  if (p.parseOperandList(bundleArgs) || p.parseColon() ||
      p.parseTypeList(bundleArgTypes) || p.parseRParen())
    return failure();

  return success();
}

LogicalResult cir::AssumeOp::verify() {
  cir::AssumeBundleKind kind = getBundleKind();
  size_t numArgs = getBundleArgs().size();

  if (kind == cir::AssumeBundleKind::None) {
    if (numArgs != 0)
      return emitOpError("unexpected bundle operands for kind 'none'");
    return success();
  }

  if (numArgs == 0)
    return emitOpError("expected bundle operands for kind '")
           << cir::stringifyAssumeBundleKind(kind) << "'";

  switch (kind) {
  case cir::AssumeBundleKind::Align:
    if (numArgs != 2 && numArgs != 3)
      return emitOpError("align bundle expects 2 or 3 operands");
    break;
  case cir::AssumeBundleKind::SeparateStorage:
    if (numArgs != 2)
      return emitOpError("separate_storage bundle expects 2 operands");
    break;
  case cir::AssumeBundleKind::Dereferenceable:
    if (numArgs != 2)
      return emitOpError("dereferenceable bundle expects 2 operands");
    break;
  default:
    break;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// AnnotationOp
//===----------------------------------------------------------------------===//

LogicalResult cir::AnnotationOp::verify() {
  if (cir::ArrayAttr args = getAnnotation().getArgs(); args && !args.empty())
    return emitOpError("annotation must not have arguments");
  return cir::success();
}

//===----------------------------------------------------------------------===//
// LocalInitOp
//===----------------------------------------------------------------------===//

LogicalResult
cir::LocalInitOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  cir::GlobalOp global = getReferencedGlobal(symbolTable);
  if (!global)
    return emitOpError("'")
           << getGlobalName() << "' does not reference a valid cir.global";

  if (getTls() && !global.getTlsModel())
    return emitOpError("access to global not marked thread local");

  if (!global.getDynamicInitGuard().has_value())
    return emitOpError("static_local attribute mismatch");

  return success();
}

//===----------------------------------------------------------------------===//
// RegisterExitDtorOp
//===----------------------------------------------------------------------===//

// Returns true if \p op is nested in the ctor region of a cir.global or
// cir.local_init without crossing a cir.func or a cir.register_exit_dtor.
static bool isInVarCtorRegion(cir::Operation op) {
  for (cir::Operation parent = op.getParentOp(); parent;
       parent = parent.getParentOp()) {
    cir::Region ctorRegion = nullptr;
    if (auto global = cir::dyn_cast<cir::GlobalOp>(parent))
      ctorRegion = global.getCtorRegion();
    else if (auto localInit = cir::dyn_cast<cir::LocalInitOp>(parent))
      ctorRegion = localInit.getCtorRegion();
    else if (cir::isa<cir::FuncOp, cir::RegisterExitDtorOp>(parent))
      return false;
    if (ctorRegion)
      return ctorRegion.isAncestor(op.getParentRegion());
  }
  return false;
}

LogicalResult cir::RegisterExitDtorOp::verifyRegions() {
  cir::Block body = getBody().front();
  if (body.without_terminator().empty())
    return emitOpError("body must destroy the object");
  if (body.getTerminator().getNumOperands())
    return emitOpError("body must not yield a value");
  if (!isInVarCtorRegion(*this))
    return emitOpError("must be in the ctor region of a cir.global or "
                       "cir.local_init");
  return success();
}

LogicalResult
cir::RegisterExitDtorOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  auto global = symbolTable.lookup<cir::GlobalOp>(*this, getObjectAttr());
  if (!global)
    return emitOpError("'")
           << getObject() << "' does not reference a valid cir.global";
  if (!global.getCtorRegion().empty() || !global.getDtorRegion().empty())
    return emitOpError("object must not have ctor or dtor regions");
  return success();
}

//===----------------------------------------------------------------------===//
// ConditionOp
//===----------------------------------------------------------------------===//

//===----------------------------------
// BranchOpTerminatorInterface Methods
//===----------------------------------

// Return true if a cir.break may leave `loop`. A break nested in an inner
// loop or switch leaves that operation instead.
static bool mayBreakOutOf(cir::LoopOpInterface loop) {
  cir::Operation loopOp = loop;
  return loopOp
      .walk<cir::WalkOrder::PreOrder>([&](cir::Operation op) {
        if (op != loopOp && isa<cir::LoopOpInterface, cir::SwitchOp>(op))
          return cir::WalkResult::skip();
        if (isa<cir::BreakOp>(op))
          return cir::WalkResult::interrupt();
        return cir::WalkResult::advance();
      })
      .wasInterrupted();
}

void cir::ConditionOp::getSuccessorRegions(
    ArrayRef<Attribute> operands, SmallVectorImpl<RegionSuccessor> &regions) {
  // A constant condition selects only one of the successors below.
  FoldAdaptor adaptor(operands, *this);
  auto cond = cir::dyn_cast_if_present<cir::BoolAttr>(adaptor.getCondition());
  bool mayBeTrue = !cond || cond.getValue();
  bool mayBeFalse = !cond || !cond.getValue();

  // Parent is a loop: condition may branch to the body, or on the false edge
  // to the per-iteration cleanup region if present, otherwise to the parent op.
  // cir.break is not a region branch terminator (see the FIXME in
  // getLoopOpSuccessorRegions), so the false edge also stands for the loop
  // exit through a break and is kept when the loop may break.
  if (auto loopOp = dyn_cast<LoopOpInterface>((*this)->getParentOp())) {
    if (mayBeTrue)
      regions.emplace_back(loopOp.getBody());
    if (mayBeFalse || mayBreakOutOf(loopOp)) {
      if (cir::Region cleanup = loopOp.maybeGetCleanup())
        regions.emplace_back(cleanup);
      else
        regions.push_back(RegionSuccessor::parent());
    }
    return;
  }

  // Parent is an await: condition may branch to resume (true) or suspend
  // (false) regions.
  auto await = cast<AwaitOp>((*this)->getParentOp());
  if (mayBeTrue)
    regions.emplace_back(await.getResume());
  if (mayBeFalse)
    regions.emplace_back(await.getSuspend());
}

MutableOperandRange
cir::ConditionOp::getMutableSuccessorOperands(RegionSuccessor point) {
  // No values are yielded to the successor region.
  return MutableOperandRange(*this, 0, 0);
}

MutableOperandRange
cir::ResumeOp::getMutableSuccessorOperands(RegionSuccessor point) {
  // The eh_token operand is not modeled as forwarded to any successor.
  return MutableOperandRange(*this, 0, 0);
}

MutableOperandRange
cir::CoroSuspendPoint::getMutableSuccessorOperands(RegionSuccessor point) {
  // The condition operand is not forwarded to successor regions.
  return MutableOperandRange(*this, 0, 0);
}

LogicalResult cir::ConditionOp::verify() {
  if (!isa<LoopOpInterface, AwaitOp>((*this)->getParentOp()))
    return emitOpError("condition must be within a conditional region");
  return success();
}

//===----------------------------------------------------------------------===//
// WhileOp & ForOp
//===----------------------------------------------------------------------===//

template <typename LoopOpTy>
static LogicalResult verifyLoopCleanup(LoopOpTy op) {
  std::optional<cir::CleanupKind> cleanupKind = op.getCleanupKind();

  // The cleanup kind attribute must be present exactly when a (non-empty)
  // cleanup region is present.
  if (cleanupKind.has_value() == op.getCleanup().empty())
    return op.emitOpError("cleanup kind must be present if and only if the "
                          "cleanup region is non-empty");

  // A loop's per-iteration cleanup runs on every normal exit edge (loop exit,
  // end of iteration, break/continue), so an EH-only cleanup is meaningless.
  // Only 'normal' (exceptions disabled) and 'all' (normal + EH unwind) apply.
  if (cleanupKind == cir::CleanupKind::EH)
    return op.emitOpError("loop cleanup kind must be 'normal' or 'all', "
                          "not 'eh'");

  return success();
}

LogicalResult cir::WhileOp::verify() { return verifyLoopCleanup(*this); }

LogicalResult cir::ForOp::verify() { return verifyLoopCleanup(*this); }

//===----------------------------------------------------------------------===//
// OmpLoopOp
//===----------------------------------------------------------------------===//

LogicalResult cir::OmpLoopOp::verify() {
  if (getBody().empty() || getBody().getNumArguments() != 1 ||
      getBody().getArgument(0).getType(*this) !=
          getNumIterations().getType(*this))
    return emitOpError("body must have one argument, the iteration number");
  if (getKind() == OmpLoopKind::Simd &&
      (getSchedule() != OmpSchedule::Default || getChunk() || getOrdered() ||
       getLast()))
    return emitOpError("simd loop does not share its iterations");
  return success();
}

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

static LogicalResult checkConstantTypes(cir::Operation op, cir::Type opType,
                                        cir::Attribute attrType) {
  if (isa<cir::ConstPtrAttr>(attrType)) {
    if (!cir::isa<cir::PointerType>(opType))
      return op.emitOpError("pointer constant initializing a non-pointer type");
    return success();
  }

  if (isa<cir::DataMemberAttr, cir::DataMemberOffsetAttr, cir::MethodAttr>(
          attrType)) {
    // More detailed type verifications are already done in
    // DataMemberAttr::verify or MethodAttr::verify. Don't need to repeat here.
    return success();
  }

  if (isa<cir::ZeroAttr>(attrType)) {
    if (isa<cir::RecordType, cir::ArrayType, cir::MatrixType, cir::VectorType,
            cir::SveTupleType, cir::ComplexType>(opType) ||
        cir::isAnyOpaqueFloatingPointType(opType))
      return success();
    return op.emitOpError("zero expects struct, array, vector, SVE tuple, "
                          "complex, or opaque floating-point type");
  }

  if (cir::isa<cir::UndefAttr>(attrType)) {
    if (!cir::isa<cir::VoidType>(opType))
      return success();
    return op.emitOpError("undef expects non-void type");
  }

  if (cir::isa<cir::BoolAttr>(attrType)) {
    if (!cir::isa<cir::BoolType>(opType))
      return op.emitOpError("result type (")
             << opType << ") must be '!cir.bool' for '" << attrType << "'";
    return success();
  }

  if (cir::isa<cir::IntAttr, cir::FPAttr>(attrType)) {
    auto at = cast<TypedAttr>(attrType);
    if (at.getType() != opType) {
      return op.emitOpError("result type (")
             << opType << ") does not match value type (" << at.getType()
             << ")";
    }
    return success();
  }

  if (cir::isa<cir::BlockAddrDiffAttr, cir::BlockAddrInfoAttr,
               cir::ConstArrayAttr, cir::ConstVectorAttr, cir::ConstComplexAttr,
               cir::ConstRecordAttr, cir::GlobalOffsetAttr, cir::GlobalViewAttr,
               cir::PoisonAttr, cir::TypeInfoAttr, cir::VTableAttr>(attrType))
    return success();

  assert(isa<TypedAttr>(attrType) && "What else could we be looking at here?");
  return op.emitOpError("global with type ")
         << cast<TypedAttr>(attrType).getType() << " not yet supported";
}

LogicalResult cir::ConstantOp::verify() {
  // ODS already generates checks to make sure the result type is valid. We just
  // need to additionally check that the value's attribute type is consistent
  // with the result type.
  return checkConstantTypes(*this, getType(), getValue());
}

OpFoldResult cir::ConstantOp::fold(FoldAdaptor /*adaptor*/) {
  return getValue();
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

static bool isFloatingPointCastKind(cir::CastKind kind) {
  switch (kind) {
  case cir::CastKind::floating:
  case cir::CastKind::int_to_float:
  case cir::CastKind::float_to_int:
  case cir::CastKind::float_to_bool:
  case cir::CastKind::bool_to_float:
  case cir::CastKind::float_to_complex:
  case cir::CastKind::float_complex_to_real:
  case cir::CastKind::float_complex_to_bool:
  case cir::CastKind::float_complex:
  case cir::CastKind::float_complex_to_int_complex:
  case cir::CastKind::int_complex_to_float_complex:
    return true;
  default:
    return false;
  }
}

LogicalResult cir::CastOp::verify() {
  cir::Type resType = getType();
  cir::Type srcType = getSrc().getType(*this);
  cir::CastKind kind = getKind();
  if (getFenvAttr() && !isFloatingPointCastKind(kind))
    return emitOpError()
           << "'fenv' is only valid for floating-point cast kinds";

  // Verify address space casts for pointer types. given that
  // casts for within a different address space are illegal.
  auto srcPtrTy = cir::dyn_cast<cir::PointerType>(srcType);
  auto resPtrTy = cir::dyn_cast<cir::PointerType>(resType);
  if (srcPtrTy && resPtrTy && (kind != cir::CastKind::address_space))
    if (srcPtrTy.getAddrSpace() != resPtrTy.getAddrSpace()) {
      return emitOpError() << "result type address space does not match the "
                              "address space of the operand";
    }

  auto srcVTy = cir::dyn_cast<cir::VectorType>(srcType);
  auto resVTy = cir::dyn_cast<cir::VectorType>(resType);
  if (srcVTy && resVTy) {
    if (kind != cir::CastKind::bitcast &&
        srcVTy.getSize() != resVTy.getSize()) {
      return emitOpError() << "vector " << cir::stringifyCastKind(kind)
                           << " cast require source and destination vectors to "
                              "have the same number of "
                              "elements";
    }
    // A bitcast converts a scalable SVE vector to and from a fixed-length
    // vector that is either an SVE vector of the same kind or a generic
    // vector. A data vector keeps its element type. A predicate's fixed-length
    // form has 8-bit integer elements.
    if (kind == cir::CastKind::bitcast &&
        srcVTy.isScalable() != resVTy.isScalable()) {
      cir::VectorType fixedTy = srcVTy.isScalable() ? resVTy : srcVTy;
      cir::VectorType scalableTy = srcVTy.isScalable() ? srcVTy : resVTy;
      if (fixedTy.getKind() != scalableTy.getKind() &&
          fixedTy.getKind() != cir::VectorAbiKind::Generic)
        return emitOpError() << "bitcast between fixed-length and scalable "
                                "vectors requires a fixed-length vector that "
                                "is generic or of the same SVE kind";
      if (scalableTy.getKind() == cir::VectorAbiKind::SVEData &&
          fixedTy.getElementType() != scalableTy.getElementType())
        return emitOpError() << "bitcast between fixed-length and scalable "
                                "SVE data vectors requires the same element "
                                "type";
      auto fixedEltTy = cir::dyn_cast<cir::IntType>(fixedTy.getElementType());
      if (scalableTy.getKind() == cir::VectorAbiKind::SVEPredicate &&
          (!fixedEltTy || fixedEltTy.getWidth() != 8))
        return emitOpError() << "bitcast between fixed-length and scalable "
                                "SVE predicates requires 8-bit integer "
                                "elements in the fixed-length vector";
    }
    // Use the element type of the vector to verify the cast kind. (Except for
    // bitcast, see below.)
    srcType = srcVTy.getElementType();
    resType = resVTy.getElementType();
  }

  auto srcMatTy = cir::dyn_cast<cir::MatrixType>(srcType);
  auto resMatTy = cir::dyn_cast<cir::MatrixType>(resType);
  if (srcMatTy && resMatTy) {
    if (kind != cir::CastKind::bitcast &&
        (srcMatTy.getNumRows() != resMatTy.getNumRows() ||
         srcMatTy.getNumColumns() != resMatTy.getNumColumns())) {
      return emitOpError() << "matrix " << cir::stringifyCastKind(kind)
                           << " cast require source and destination matrices "
                              "to have the same number of "
                              "rows and columns";
    }

    srcType = srcMatTy.getElementType();
    resType = resMatTy.getElementType();
  }

  switch (kind) {
  case cir::CastKind::int_to_bool: {
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    if (!cir::isa<cir::IntType>(srcType))
      return emitOpError() << "requires !cir.int type for source";
    return success();
  }
  case cir::CastKind::ptr_to_bool: {
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    if (!cir::isa<cir::PointerType>(srcType))
      return emitOpError() << "requires !cir.ptr type for source";
    return success();
  }
  case cir::CastKind::integral: {
    if (!cir::isa<cir::IntType>(resType))
      return emitOpError() << "requires !cir.int type for result";
    if (!cir::isa<cir::IntType>(srcType))
      return emitOpError() << "requires !cir.int type for source";
    return success();
  }
  case cir::CastKind::array_to_ptrdecay: {
    const auto arrayPtrTy = cir::dyn_cast<cir::PointerType>(srcType);
    const auto flatPtrTy = cir::dyn_cast<cir::PointerType>(resType);
    if (!arrayPtrTy || !flatPtrTy)
      return emitOpError() << "requires !cir.ptr type for source and result";

    // TODO(CIR): Make sure the AddrSpace of both types are equals
    return success();
  }
  case cir::CastKind::bitcast: {
    // Handle the pointer types first.
    auto srcPtrTy = cir::dyn_cast<cir::PointerType>(srcType);
    auto resPtrTy = cir::dyn_cast<cir::PointerType>(resType);

    if (srcPtrTy && resPtrTy) {
      return success();
    }

    return success();
  }
  case cir::CastKind::floating: {
    if (!cir::isa<cir::FPTypeInterface>(srcType) ||
        !cir::isa<cir::FPTypeInterface>(resType))
      return emitOpError() << "requires !cir.float type for source and result";
    return success();
  }
  case cir::CastKind::float_to_int: {
    if (!cir::isa<cir::FPTypeInterface>(srcType))
      return emitOpError() << "requires !cir.float type for source";
    if (!cir::dyn_cast<cir::IntType>(resType))
      return emitOpError() << "requires !cir.int type for result";
    return success();
  }
  case cir::CastKind::int_to_ptr: {
    if (!cir::dyn_cast<cir::IntType>(srcType))
      return emitOpError() << "requires !cir.int type for source";
    if (!cir::dyn_cast<cir::PointerType>(resType))
      return emitOpError() << "requires !cir.ptr type for result";
    return success();
  }
  case cir::CastKind::ptr_to_int: {
    if (!cir::dyn_cast<cir::PointerType>(srcType))
      return emitOpError() << "requires !cir.ptr type for source";
    if (!cir::dyn_cast<cir::IntType>(resType))
      return emitOpError() << "requires !cir.int type for result";
    return success();
  }
  case cir::CastKind::float_to_bool: {
    if (!cir::isa<cir::FPTypeInterface>(srcType))
      return emitOpError() << "requires !cir.float type for source";
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    return success();
  }
  case cir::CastKind::bool_to_int: {
    if (!cir::isa<cir::BoolType>(srcType))
      return emitOpError() << "requires !cir.bool type for source";
    if (!cir::isa<cir::IntType>(resType))
      return emitOpError() << "requires !cir.int type for result";
    return success();
  }
  case cir::CastKind::int_to_float: {
    if (!cir::isa<cir::IntType>(srcType))
      return emitOpError() << "requires !cir.int type for source";
    if (!cir::isa<cir::FPTypeInterface>(resType))
      return emitOpError() << "requires !cir.float type for result";
    return success();
  }
  case cir::CastKind::bool_to_float: {
    if (!cir::isa<cir::BoolType>(srcType))
      return emitOpError() << "requires !cir.bool type for source";
    if (!cir::isa<cir::FPTypeInterface>(resType))
      return emitOpError() << "requires !cir.float type for result";
    return success();
  }
  case cir::CastKind::address_space: {
    auto srcPtrTy = cir::dyn_cast<cir::PointerType>(srcType);
    auto resPtrTy = cir::dyn_cast<cir::PointerType>(resType);
    if (!srcPtrTy || !resPtrTy)
      return emitOpError() << "requires !cir.ptr type for source and result";
    if (srcPtrTy.getPointee() != resPtrTy.getPointee())
      return emitOpError() << "requires two types differ in addrspace only";
    return success();
  }
  case cir::CastKind::float_to_complex: {
    if (!cir::isa<cir::FPTypeInterface>(srcType))
      return emitOpError() << "requires !cir.float type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy)
      return emitOpError() << "requires !cir.complex type for result";
    if (srcType != resComplexTy.getElementType())
      return emitOpError() << "requires source type match result element type";
    return success();
  }
  case cir::CastKind::int_to_complex: {
    if (!cir::isa<cir::IntType>(srcType))
      return emitOpError() << "requires !cir.int type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy)
      return emitOpError() << "requires !cir.complex type for result";
    if (srcType != resComplexTy.getElementType())
      return emitOpError() << "requires source type match result element type";
    return success();
  }
  case cir::CastKind::float_complex_to_real: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy)
      return emitOpError() << "requires !cir.complex type for source";
    if (!cir::isa<cir::FPTypeInterface>(resType))
      return emitOpError() << "requires !cir.float type for result";
    if (srcComplexTy.getElementType() != resType)
      return emitOpError() << "requires source element type match result type";
    return success();
  }
  case cir::CastKind::int_complex_to_real: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy)
      return emitOpError() << "requires !cir.complex type for source";
    if (!cir::isa<cir::IntType>(resType))
      return emitOpError() << "requires !cir.int type for result";
    if (srcComplexTy.getElementType() != resType)
      return emitOpError() << "requires source element type match result type";
    return success();
  }
  case cir::CastKind::float_complex_to_bool: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isFloatingPointComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for source";
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    return success();
  }
  case cir::CastKind::int_complex_to_bool: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isIntegerComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for source";
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    return success();
  }
  case cir::CastKind::float_complex: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isFloatingPointComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy || !resComplexTy.isFloatingPointComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for result";
    return success();
  }
  case cir::CastKind::float_complex_to_int_complex: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isFloatingPointComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy || !resComplexTy.isIntegerComplex())
      return emitOpError() << "requires integer !cir.complex type for result";
    return success();
  }
  case cir::CastKind::int_complex: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isIntegerComplex())
      return emitOpError() << "requires integer !cir.complex type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy || !resComplexTy.isIntegerComplex())
      return emitOpError() << "requires integer !cir.complex type for result";
    return success();
  }
  case cir::CastKind::int_complex_to_float_complex: {
    auto srcComplexTy = cir::dyn_cast<cir::ComplexType>(srcType);
    if (!srcComplexTy || !srcComplexTy.isIntegerComplex())
      return emitOpError() << "requires integer !cir.complex type for source";
    auto resComplexTy = cir::dyn_cast<cir::ComplexType>(resType);
    if (!resComplexTy || !resComplexTy.isFloatingPointComplex())
      return emitOpError()
             << "requires floating point !cir.complex type for result";
    return success();
  }
  case cir::CastKind::member_ptr_to_bool: {
    if (!cir::isa<cir::DataMemberType, cir::MethodType>(srcType))
      return emitOpError()
             << "requires !cir.data_member or !cir.method type for source";
    if (!cir::isa<cir::BoolType>(resType))
      return emitOpError() << "requires !cir.bool type for result";
    return success();
  }
  }
  llvm_unreachable("Unknown CastOp kind?");
}

static bool isIntOrBoolCast(cir::CastOp op) {
  auto kind = op.getKind();
  return kind == cir::CastKind::bool_to_int ||
         kind == cir::CastKind::int_to_bool || kind == cir::CastKind::integral;
}

static bool isCirFunctionPointerType(cir::Type ty) {
  const auto ptrTy = cir::dyn_cast<cir::PointerType>(ty);
  return ptrTy && cir::isa<cir::FuncType>(ptrTy.getPointee());
}

static Value tryFoldCastChain(cir::CastOp op) {
  cir::CastOp head = op, tail = op;

  while (op) {
    if (!isIntOrBoolCast(op))
      break;
    head = op;
    op = head.getSrc().getDefiningOp<cir::CastOp>(op);
  }

  if (head != tail) {
    // if bool_to_int -> ...  -> int_to_bool: take the bool
    // as we had it was before all casts
    if (head.getKind() == cir::CastKind::bool_to_int &&
        tail.getKind() == cir::CastKind::int_to_bool)
      return head.getSrc();

    // if int_to_bool -> ...  -> int_to_bool: take the result
    // of the first one, as no other casts (and ext casts as well)
    // don't change the first result
    if (head.getKind() == cir::CastKind::int_to_bool &&
        tail.getKind() == cir::CastKind::int_to_bool)
      return head.getResult();

    return {};
  }

  // Bitcast round-trip on function pointers: T0 -> T1 -> T0 (e.g. no-proto
  // redeclaration vs. actual prototype). Restrict to function pointers so
  // other pointer bitcast chains are unchanged.
  if (tail.getKind() == cir::CastKind::bitcast) {
    auto inner = tail.getSrc().getDefiningOp(tail);
    if (inner && isCirFunctionPointerType(tail.getType())) {
      auto innerCast = cir::dyn_cast<cir::CastOp>(inner);
      if (innerCast && innerCast.getKind() == cir::CastKind::bitcast &&
          innerCast.getSrc().getType(tail) == tail.getType() &&
          innerCast.getType() == tail.getSrc().getType(tail)) {
        return innerCast.getSrc();
      }
    }
  }

  return {};
}

// Returns `#cir.undef` or `#cir.poison` of type \p type when \p attr is that
// constant, and null otherwise.
static cir::Attribute propagateUndefOrPoison(cir::Attribute attr,
                                             cir::Type type) {
  if (cir::isa_and_present<cir::UndefAttr>(attr))
    return cir::UndefAttr::get(type);
  if (cir::isa_and_present<cir::PoisonAttr>(attr))
    return cir::PoisonAttr::get(type);
  return {};
}

OpFoldResult cir::CastOp::fold(FoldAdaptor adaptor) {
  if (cir::Attribute result =
          propagateUndefOrPoison(adaptor.getSrc(), getType()))
    return result;

  if (getSrc().getType(*this) == getType()) {
    switch (getKind()) {
    case cir::CastKind::integral:
    case cir::CastKind::bitcast:
    case cir::CastKind::address_space:
    case cir::CastKind::float_complex:
    case cir::CastKind::int_complex: {
      return getSrc();
    }
    default:
      return {};
    }
  }

  // Handle cases where a chain of casts cancel out.
  Value result = tryFoldCastChain(*this);
  if (result)
    return result;

  // Handle simple constant casts.
  if (cir::Attribute src = adaptor.getSrc()) {
    switch (getKind()) {
    case cir::CastKind::integral: {
      cir::Type srcTy = getSrc().getType(*this);
      // Don't try to fold vector casts for now.
      assert(cir::isa<cir::VectorType>(srcTy) ==
             cir::isa<cir::VectorType>(getType()));
      if (cir::isa<cir::VectorType>(srcTy))
        break;

      auto srcIntTy = cir::cast<cir::IntType>(srcTy);
      auto dstIntTy = cir::cast<cir::IntType>(getType());
      auto constIntAttr = cir::dyn_cast<cir::IntAttr>(src);
      if (!constIntAttr)
        return {};

      APInt srcValue = constIntAttr.getValue();
      APInt newVal = srcIntTy.isSigned()
                         ? srcValue.sextOrTrunc(dstIntTy.getWidth())
                         : srcValue.zextOrTrunc(dstIntTy.getWidth());
      return cir::IntAttr::get(dstIntTy, newVal);
    }
    case cir::CastKind::int_to_bool:
      if (auto intAttr = cir::dyn_cast<cir::IntAttr>(src))
        return cir::BoolAttr::get(getContext(), !intAttr.getValue().isZero());
      break;
    case cir::CastKind::bool_to_int:
      // Zero-extend the bit, which also fits a signed one-bit integer.
      if (auto boolAttr = cir::dyn_cast<cir::BoolAttr>(src))
        return cir::IntAttr::get(
            getType(),
            llvm::APInt(cir::cast<cir::IntType>(getType()).getWidth(),
                        boolAttr.getValue()));
      break;
    default:
      break;
    }
  }
  return {};
}

//===----------------------------------------------------------------------===//
// DynamicCastOp
//===----------------------------------------------------------------------===//

LogicalResult cir::DynamicCastOp::verify() {
  // Only a cast to void pointer is lowered to a vtable pointer load.
  if (getTbaa() && !isCastToVoid())
    return emitOpError("TBAA access tag is only allowed on a cast to a void "
                       "pointer");
  return success();
}

//===----------------------------------------------------------------------===//
// BuiltinIntCastOp
//===----------------------------------------------------------------------===//

LogicalResult cir::BuiltinIntCastOp::verify() {
  cir::Type srcType = getSrc().getType(*this);
  cir::Type resType = getType();

  auto srcCirInt = cir::dyn_cast<cir::IntType>(srcType);
  auto resCirInt = cir::dyn_cast<cir::IntType>(resType);

  // One side must be a CIR integer the other must be a builtin
  // integer or index type.
  if (static_cast<bool>(srcCirInt) == static_cast<bool>(resCirInt))
    return emitOpError()
           << "requires exactly one '!cir.int' operand or result; the other "
              "must be a builtin integer or 'index' type";

  cir::Type builtinType = srcCirInt ? resType : srcType;
  auto builtinInt = cir::dyn_cast<cir::IntegerType>(builtinType);
  if (!builtinInt)
    return emitOpError() << "requires a builtin integer or 'index' type on the "
                            "non-CIR side";

  // The cast preserves bit width. 'index' has no fixed width, so only check
  // when the builtin side is a fixed-width integer.
  if (!builtinInt.isIndex()) {
    cir::IntType cirInt = srcCirInt ? srcCirInt : resCirInt;
    if (cirInt.getWidth() != builtinInt.getWidth())
      return emitOpError()
             << "requires the CIR and builtin integer types to have the same "
                "width; use 'cir.cast' for width conversions";
  }

  return success();
}

OpFoldResult cir::BuiltinIntCastOp::fold(FoldAdaptor adaptor) {
  // Fold: builtin_int_cast(builtin_int_cast(x)) -> x
  // Inner source type must match the cast's result type.
  if (auto inner = getSrc().getDefiningOp<cir::BuiltinIntCastOp>(*this))
    if (inner.getSrc().getType(*this) == getType())
      return inner.getSrc();
  return {};
}

//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

cir::OperandRange cir::CallOp::getArgOperands() {
  if (isIndirect())
    return getArgs().drop_front(1);
  return getArgs();
}

cir::MutableOperandRange cir::CallOp::getArgOperandsMutable() {
  cir::MutableOperandRange args = getArgsMutable();
  if (isIndirect())
    return args.slice(1, args.size() - 1);
  return args;
}

cir::Value cir::CallOp::getIndirectCall() {
  assert(isIndirect());
  return getOperand(0);
}

// Return the operand at index 'i'.
Value cir::CallOp::getArgOperand(unsigned i) {
  if (isIndirect())
    ++i;
  return getOperand(i);
}

// Return the number of operands.
unsigned cir::CallOp::getNumArgOperands() {
  if (isIndirect())
    return (*this)->getNumOperands() - 1;
  return (*this)->getNumOperands();
}

static ParseResult
parseTypeAndAttrList(OpAsmParser &parser, SmallVectorImpl<Type> &types,
                     SmallVectorImpl<DictionaryAttr> &attrs) {
  return parser.parseCommaSeparatedList([&]() -> ParseResult {
    types.emplace_back();
    attrs.emplace_back();
    NamedAttrList attrList;
    if (parser.parseType(types.back()) ||
        parser.parseOptionalAttrDict(attrList))
      return failure();
    attrs.back() = attrList.getDictionary(parser.getContext());
    return success();
  });
}

static ParseResult
parseFunctionResultList(OpAsmParser &parser, SmallVectorImpl<Type> &types,
                        SmallVectorImpl<DictionaryAttr> &attrs) {
  if (failed(parser.parseOptionalLParen())) {
    Type ty;
    if (parser.parseType(ty))
      return failure();
    types.push_back(ty);
    attrs.emplace_back();
    return success();
  }
  if (succeeded(parser.parseOptionalRParen()))
    return success();
  return failure(parseTypeAndAttrList(parser, types, attrs) ||
                 parser.parseRParen());
}

// Prints `types` with their attributes. `attrs` is null or has a dictionary
// per type.
static void printTypeAndAttrList(OpAsmPrinter &p, TypeRange types,
                                 ArrayAttr attrs) {
  assert((!attrs || attrs.size() == types.size()) &&
         "invalid number of attributes");
  llvm::interleaveComma(
      llvm::seq<size_t>(0, types.size()), p.getStream(), [&](size_t i) {
        p.printType(types[i]);
        if (attrs)
          p.printOptionalAttrDict(cast<DictionaryAttr>(attrs[i]).getValue());
      });
}

static void printFunctionResultList(OpAsmPrinter &p, TypeRange types,
                                    ArrayAttr attrs) {
  bool needsParens = types.size() > 1 || isa<FuncType>(types[0]) ||
                     (attrs && !cast<DictionaryAttr>(attrs[0]).empty());
  if (needsParens)
    p << '(';
  printTypeAndAttrList(p, types, attrs);
  if (needsParens)
    p << ')';
}

ParseResult cir::CallOp::parse(OpAsmParser &parser, OperationState &result) {
  llvm::SmallVector<cir::OpAsmParser::UnresolvedOperand, 4> ops;
  llvm::SMLoc opsLoc;
  cir::SymbolRefAttr calleeAttr;

  // If we cannot parse a string callee, it means this is an indirect call.
  OptionalParseResult parsedCallee = parser.parseOptionalAttribute(calleeAttr);
  if (parsedCallee.has_value()) {
    if (failed(*parsedCallee))
      return failure();
    result.setNodeField(calleeField, calleeAttr);
  } else {
    OpAsmParser::UnresolvedOperand indirectVal;
    // Do not resolve right now, since we need to figure out the type
    if (parser.parseOperand(indirectVal).failed())
      return failure();
    ops.push_back(indirectVal);
  }

  if (parser.parseLParen())
    return cir::failure();

  opsLoc = parser.getCurrentLocation();
  if (parser.parseOperandList(ops))
    return cir::failure();
  if (parser.parseRParen())
    return cir::failure();

  if (parser.parseOptionalKeyword("cc").succeeded()) {
    cir::CallingConv callingConv;
    if (parser.parseLParen().failed())
      return failure();
    if (parseCIRKeyword<cir::CallingConv>(parser, callingConv).failed())
      return parser.emitError(parser.getCurrentLocation(),
                              "unknown calling convention");
    if (parser.parseRParen().failed())
      return failure();
    result.setField(callingConvField, uint64_t(callingConv));
  }

  // The `none` kind is the default, so it is not spelled.
  llvm::StringRef tailCallKindKeyword;
  if (parser
          .parseOptionalKeyword(&tailCallKindKeyword,
                                {"tail", "musttail", "notail"})
          .succeeded())
    result.setField(tailCallKindField,
                    uint64_t(*symbolizeTailCallKind(tailCallKindKeyword)));

  if (parser.parseOptionalKeyword("nothrow").succeeded())
    result.setField(nothrowField, true);

  if (parser.parseOptionalKeyword("nounwind").succeeded())
    result.setField(nounwindField, true);

  if (parser.parseOptionalKeyword("willreturn").succeeded())
    result.setField(willreturnField, true);

  llvm::SMLoc attrsLoc = parser.getCurrentLocation();
  NamedAttrList attrs;
  if (parser.parseOptionalAttrDict(attrs) ||
      setFieldsAndAttrs(parser, attrsLoc, result, attrs))
    return failure();

  if (parser.parseColon())
    return ::cir::failure();

  SmallVector<Type> argTypes;
  SmallVector<DictionaryAttr> argAttrs;
  SmallVector<Type> resultTypes;
  SmallVector<DictionaryAttr> resultAttrs;
  if (parser.parseLParen())
    return failure();
  if (failed(parser.parseOptionalRParen()) &&
      (parseTypeAndAttrList(parser, argTypes, argAttrs) ||
       parser.parseRParen()))
    return failure();
  if (parser.parseArrow() ||
      parseFunctionResultList(parser, resultTypes, resultAttrs))
    return failure();

  if (resultTypes.size() > 1 || resultAttrs.size() > 1)
    return parser.emitError(
        parser.getCurrentLocation(),
        "functions with multiple return types are not supported");

  llvm::append_range(result.types, resultTypes);

  if (parser.resolveOperands(ops, argTypes, opsLoc, result.operands))
    return cir::failure();

  if (!resultAttrs.empty() && resultAttrs[0] && !resultAttrs[0].empty())
    result.setNodeField(resAttrsField,
                        ArrayAttr::get(parser.getContext(), {resultAttrs[0]}));

  // ArrayAttr requires a vector of 'Attribute', so we have to do the conversion
  // here into a separate collection.
  llvm::SmallVector<Attribute> convertedArgAttrs;
  bool argAttrsEmpty = true;

  llvm::transform(argAttrs, std::back_inserter(convertedArgAttrs),
                  [&](DictionaryAttr da) -> cir::Attribute {
                    if (da)
                      argAttrsEmpty = false;
                    return da;
                  });

  if (!argAttrsEmpty) {
    llvm::ArrayRef argAttrsRef = convertedArgAttrs;
    if (!calleeAttr) {
      // Fixup for indirect calls, which get an extra entry in the 'args' for
      // the indirect type, which doesn't get attributes.
      argAttrsRef = argAttrsRef.drop_front();
    }
    result.setNodeField(argAttrsField,
                        ArrayAttr::get(parser.getContext(), argAttrsRef));
  }

  return cir::success();
}

void cir::CallOp::print(OpAsmPrinter &printer) {
  printer << ' ';
  if (isIndirect())
    printer << getIndirectCall();
  else
    printer.printAttributeWithoutType(getCalleeAttr());
  printer << "(" << getArgOperands() << ")";

  if (getCallingConv() != CallingConv::C)
    printer << " cc(" << stringifyCallingConv(getCallingConv()) << ")";
  if (getTailCallKind() != TailCallKind::None)
    printer << " " << stringifyTailCallKind(getTailCallKind());
  if (getNothrow())
    printer << " nothrow";
  if (getNounwind())
    printer << " nounwind";
  if (getWillreturn())
    printer << " willreturn";

  // Fields without syntax of their own.
  SmallVector<NamedAttribute> attrs =
      getAttrsAndFields(*this, [](StringRef name) {
        return name == "inline_kind" || name == AttrName::MemoryEffects;
      });
  llvm::sort(attrs, [](NamedAttribute a, NamedAttribute b) {
    return a.getName().getValue() < b.getName().getValue();
  });
  printer.printOptionalAttrDict(attrs);

  // An indirect callee has a type but no entry in `arg_attrs`.
  ArrayAttr argAttrs = getArgAttrsAttr();
  if (isIndirect() && argAttrs) {
    SmallVector<Attribute> padded = {DictionaryAttr::get(getContext(), {})};
    padded.append(argAttrs.begin(), argAttrs.end());
    argAttrs = ArrayAttr::get(getContext(), padded);
  }
  printer << " : (";
  printTypeAndAttrList(printer, (*this)->getOperandTypes(), argAttrs);
  printer << ") -> ";
  if ((*this)->getNumResults())
    printFunctionResultList(printer, (*this)->getResultTypes(),
                            getResAttrsAttr());
  else
    printer << "()";
}

static LogicalResult verifyExtensionAttrs(Operation op, Type type,
                                          DictionaryAttr attrs,
                                          StringRef valueKind) {
  bool hasSignExt = static_cast<bool>(attrs.get(ParamAttrName::SExt));
  bool hasZeroExt = static_cast<bool>(attrs.get(ParamAttrName::ZExt));

  if (!hasSignExt && !hasZeroExt)
    return success();

  if (hasSignExt && hasZeroExt)
    return op.emitOpError()
           << valueKind << " cannot have both llvm.signext and llvm.zeroext";

  if (isa<cir::BoolType>(type)) {
    if (hasSignExt)
      return op.emitOpError() << "llvm.signext is incompatible with a boolean "
                              << valueKind << " type";
    return success();
  }

  auto intType = dyn_cast<cir::IntType>(type);
  if (!intType)
    return op.emitOpError()
           << "extension attributes are incompatible with a non-integer "
           << valueKind << " type";

  if (hasSignExt && intType.isUnsigned())
    return op.emitOpError() << "llvm.signext is incompatible with an unsigned "
                            << valueKind << " type";

  if (hasZeroExt && intType.isSigned())
    return op.emitOpError() << "llvm.zeroext is incompatible with a signed "
                            << valueKind << " type";

  return success();
}

static LogicalResult verifyResultExtensionAttrs(Operation op, Type resultType,
                                                ArrayAttr resAttrs) {
  if (!resAttrs || resAttrs.empty())
    return success();

  return verifyExtensionAttrs(op, resultType, cast<DictionaryAttr>(resAttrs[0]),
                              "result");
}

static LogicalResult verifyArgumentExtensionAttrs(Operation op,
                                                  TypeRange argTypes,
                                                  ArrayAttr argAttrs) {
  if (!argAttrs)
    return success();

  if (argAttrs.size() != argTypes.size())
    return op.emitOpError(
        "argument attribute count does not match argument count");

  for (unsigned i = 0, e = argTypes.size(); i != e; ++i) {
    if (failed(verifyExtensionAttrs(
            op, argTypes[i], cast<DictionaryAttr>(argAttrs[i]), "argument")))
      return failure();
  }

  return success();
}

template <typename OpT>
static LogicalResult verifyCallCommInSymbolUses(OpT callIf,
                                                SymbolTableCache &symbolTable) {
  Operation op = callIf;

  // An indirect call is checked against the function type its callee pointer
  // points to, and a direct call against its callee's declaration.
  cir::FuncType fnType;
  bool hasPrototype = true;
  SymbolRefAttr fnAttr = callIf.getCalleeAttr();
  if (!fnAttr) {
    if (op.getNumOperands() == 0)
      return op.emitOpError("indirect call requires a callee operand");
    cir::Type calleeTy = callIf.getIndirectCall().getType(op);
    if (auto ptrTy = cir::dyn_cast<cir::PointerType>(calleeTy))
      fnType = cir::dyn_cast<cir::FuncType>(ptrTy.getPointee());
    if (!fnType)
      return op.emitOpError()
             << "indirect callee must be a pointer to a function, but has type "
             << calleeTy;
  } else {
    auto fn = symbolTable.lookup<cir::FuncOp>(op, fnAttr);
    if (!fn)
      return op.emitOpError() << "'" << fnAttr.getValue()
                              << "' does not reference a valid function";
    fnType = fn.getFunctionType();
    hasPrototype = !fn.getNoProto();
  }

  // Verify that the operand and result types match the callee.  Operands are
  // not checked for a direct call to a function declared no_proto.
  if (hasPrototype) {
    unsigned numCallOperands = callIf.getNumArgOperands();
    unsigned numFnOpOperands = fnType.getNumInputs();

    if (!fnType.isVarArg() && numCallOperands != numFnOpOperands)
      return op.emitOpError("incorrect number of operands for callee");
    if (fnType.isVarArg() && numCallOperands < numFnOpOperands)
      return op.emitOpError("too few operands for callee");

    for (unsigned i = 0, e = numFnOpOperands; i != e; ++i)
      if (callIf.getArgOperand(i).getType(op) != fnType.getInput(i))
        return op.emitOpError("operand type mismatch: expected operand type ")
               << fnType.getInput(i) << ", but provided "
               << callIf.getArgOperand(i).getType(op) << " for operand number "
               << i;
  }

  assert(!cir::MissingFeatures::opCallCallConv());

  // Void function must not return any results.
  if (fnType.hasVoidReturn() && op.getNumResults() != 0)
    return op.emitOpError("callee returns void but call has results");

  // Non-void function calls must return exactly one result.
  if (!fnType.hasVoidReturn() && op.getNumResults() != 1)
    return op.emitOpError("incorrect number of results for callee");

  // Parent function and return value types must match.
  if (!fnType.hasVoidReturn() &&
      op.getResultTypes().front() != fnType.getReturnType()) {
    return op.emitOpError("result type mismatch: expected ")
           << fnType.getReturnType() << ", but provided "
           << op.getResult(0).getType(op);
  }

  if (failed(verifyArgumentExtensionAttrs(
          op, callIf.getArgOperands().getTypes(op), callIf.getArgAttrsAttr())))
    return failure();

  if (op.getNumResults() == 1)
    return verifyResultExtensionAttrs(op, op.getResult(0).getType(op),
                                      callIf.getResAttrsAttr());

  return success();
}

LogicalResult cir::CallOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  return verifyCallCommInSymbolUses(*this, symbolTable);
}

//===----------------------------------------------------------------------===//
// ReturnOp
//===----------------------------------------------------------------------===//

static cir::LogicalResult checkReturnAndFunction(cir::ReturnOp op,
                                                 cir::FuncOp function) {
  // ReturnOps currently only have a single optional operand.
  if (op.getNumOperands() > 1)
    return op.emitOpError() << "expects at most 1 return operand";

  // Ensure returned type matches the function signature.
  auto expectedTy = function.getFunctionType().getReturnType();
  auto actualTy =
      (op.getNumOperands() == 0 ? cir::VoidType::get(op.getContext())
                                : op.getOperand(0).getType(op));
  if (actualTy != expectedTy)
    return op.emitOpError() << "returns " << actualTy
                            << " but enclosing function returns " << expectedTy;

  return cir::success();
}

cir::LogicalResult cir::ReturnOp::verify() {
  // Returns can be present in multiple different scopes, get the
  // wrapping function and start from there.
  auto fnOp = (*this)->getParentOp();
  while (!isa<cir::FuncOp>(fnOp))
    fnOp = fnOp.getParentOp();

  // Make sure return types match function return type.
  if (checkReturnAndFunction(*this, cast<cir::FuncOp>(fnOp)).failed())
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// IfOp
//===----------------------------------------------------------------------===//

ParseResult cir::IfOp::parse(OpAsmParser &parser, OperationState &result) {
  // create the regions for 'then'.
  result.regions.reserve(2);
  Region thenRegion = result.addRegion();
  Region elseRegion = result.addRegion();

  cir::Builder &builder = parser.getBuilder();
  OpAsmParser::UnresolvedOperand cond;
  Type boolType = cir::BoolType::get(builder.getContext());

  if (parser.parseOperand(cond) ||
      parser.resolveOperand(cond, boolType, result.operands))
    return failure();

  // Parse 'then' region.
  cir::SMLoc parseThenLoc = parser.getCurrentLocation();
  if (parser.parseRegion(thenRegion, /*arguments=*/{}, /*argTypes=*/{}))
    return failure();

  if (ensureRegionTerm(parser, thenRegion, parseThenLoc).failed())
    return failure();

  // If we find an 'else' keyword, parse the 'else' region.
  if (!parser.parseOptionalKeyword("else")) {
    cir::SMLoc parseElseLoc = parser.getCurrentLocation();
    if (parser.parseRegion(elseRegion, /*arguments=*/{}, /*argTypes=*/{}))
      return failure();
    if (ensureRegionTerm(parser, elseRegion, parseElseLoc).failed())
      return failure();
  }

  // Parse the optional attribute list.
  if (parseFieldsAndAttrDict(parser, result))
    return failure();
  return success();
}

void cir::IfOp::print(OpAsmPrinter &p) {
  p << " " << getCondition() << " ";
  cir::Region thenRegion = this->getThenRegion();
  p.printRegion(thenRegion,
                /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/!omitRegionTerm(thenRegion));

  // Print the 'else' regions if it exists and has a block.
  cir::Region elseRegion = this->getElseRegion();
  if (!elseRegion.empty()) {
    p << " else ";
    p.printRegion(elseRegion,
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/!omitRegionTerm(elseRegion));
  }

  p.printOptionalAttrDict((*this)->getAttrs().getValue());
}

// Default callback for IfOp builders.
void cir::buildTerminatedBody(OpBuilder &builder, Location loc) {
  // add cir.yield to end of the block
  cir::YieldOp::create(builder, loc);
}

void cir::walkBlockAddressLabels(
    cir::Operation op,
    llvm::function_ref<void(cir::StringAttr, cir::LabelAttr)> callback) {
  if (auto blockAddr = cir::dyn_cast<BlockAddressOp>(op)) {
    BlockAddrInfoAttr info = blockAddr.getBlockAddrInfo();
    callback(info.getFunc().getAttr(), info.getLabel());
    return;
  }
  if (!cir::isa<GlobalOp, ConstantOp>(op) ||
      !op.getContext()->hasCreated<BlockAddrInfoAttr, BlockAddrDiffAttr>())
    return;
  AttrTypeWalker walker;
  walker.addWalk([&](Attribute attr) {
    if (auto info = cir::dyn_cast<BlockAddrInfoAttr>(attr)) {
      callback(info.getFunc().getAttr(), info.getLabel());
    } else if (auto diff = cir::dyn_cast<BlockAddrDiffAttr>(attr)) {
      callback(diff.getFunc().getAttr(), diff.getLhsLabel());
      callback(diff.getFunc().getAttr(), diff.getRhsLabel());
    }
  });
  for (auto [i, field] : llvm::enumerate(op.getInfo().fields)) {
    if (field.kind != FieldInfo::Node)
      continue;
    if (auto attr = op.getNodeField<Attribute>(i))
      walker.walk(attr);
  }
}

// Given the region at `index`, or the parent operation if `index` is None,
// return the successor regions. These are the regions that may be selected
// during the flow of control. `operands` is a set of optional attributes that
// correspond to a constant value for each operand, or null if that operand is
// not a constant.
void cir::IfOp::getSuccessorRegions(cir::RegionBranchPoint point,
                                    SmallVectorImpl<RegionSuccessor> &regions) {
  // The `then` and the `else` region branch back to the parent operation.
  if (!point.isParent()) {
    regions.push_back(RegionSuccessor::parent());
    return;
  }

  // Don't consider the else region if it is empty.
  Region elseRegion = this->getElseRegion();
  if (elseRegion.empty())
    elseRegion = nullptr;

  // If the condition isn't constant, both regions may be executed.
  regions.push_back(RegionSuccessor(getThenRegion()));
  if (elseRegion)
    regions.push_back(RegionSuccessor(elseRegion));
  else
    regions.push_back(RegionSuccessor::parent());
}

void cir::IfOp::getEntrySuccessorRegions(
    ArrayRef<Attribute> operands, SmallVectorImpl<RegionSuccessor> &regions) {
  FoldAdaptor adaptor(operands, *this);
  auto cond = cir::dyn_cast_if_present<cir::BoolAttr>(adaptor.getCondition());
  if (!cond) {
    getSuccessorRegions(cir::RegionBranchPoint::parent(), regions);
    return;
  }

  // A constant condition selects one region. Without an else region, a false
  // condition skips straight to the parent operation, the same parent edge
  // getSuccessorRegions reports for an unknown condition.
  if (cond.getValue())
    regions.emplace_back(getThenRegion());
  else if (!getElseRegion().empty())
    regions.emplace_back(getElseRegion());
  else
    regions.push_back(RegionSuccessor::parent());
}

cir::IfOp cir::IfOp::create(OpBuilder &builder, Location loc, Value cond,
                            bool withElseRegion, BuilderCallbackRef thenBuilder,
                            BuilderCallbackRef elseBuilder) {
  assert(thenBuilder && "the builder callback for 'then' must be present");
  Owning<Region> thenRegion = builder.buildRegion(loc, thenBuilder);
  Owning<Region> elseRegion;
  if (withElseRegion)
    elseRegion = builder.buildRegion(loc, elseBuilder);
  return create(builder, loc, cond, std::move(thenRegion),
                std::move(elseRegion));
}

//===----------------------------------------------------------------------===//
// ScopeOp
//===----------------------------------------------------------------------===//

cir::ScopeOp cir::ScopeOp::create(
    OpBuilder &builder, Location loc,
    function_ref<void(OpBuilder &, Type &, Location)> scopeBuilder) {
  assert(scopeBuilder && "the builder callback for 'then' must be present");
  assert(!cir::MissingFeatures::opScopeCleanupRegion());
  cir::Type yieldTy;
  Owning<Region> region = builder.buildRegion(
      loc, [&](OpBuilder &b, Location l) { scopeBuilder(b, yieldTy, l); });
  return create(builder, loc, yieldTy, std::move(region));
}

cir::ScopeOp
cir::ScopeOp::create(OpBuilder &builder, Location loc,
                     function_ref<void(OpBuilder &, Location)> scopeBuilder) {
  assert(scopeBuilder && "the builder callback for 'then' must be present");
  assert(!cir::MissingFeatures::opScopeCleanupRegion());
  return create(builder, loc, Type(), builder.buildRegion(loc, scopeBuilder));
}

LogicalResult cir::ScopeOp::verify() {
  if (getRegion().empty()) {
    return emitOpError() << "cir.scope must not be empty since it should "
                            "include at least an implicit cir.yield ";
  }

  cir::Block lastBlock = getRegion().back();
  if (lastBlock.empty() || !lastBlock.mightHaveTerminator() ||
      !lastBlock.getTerminator().hasTrait(OpTrait::IsTerminator))
    return emitOpError() << "last block of cir.scope must be terminated";
  return success();
}

LogicalResult cir::ScopeOp::fold(FoldAdaptor /*adaptor*/,
                                 SmallVectorImpl<OpFoldResult> &results) {
  // Only fold "trivial" scopes: a single block containing only a `cir.yield`.
  if (!getRegion().hasOneBlock())
    return failure();
  Block block = getRegion().front();
  if (block.size() != 1)
    return failure();

  auto yield = dyn_cast<cir::YieldOp>(block.front());
  if (!yield)
    return failure();

  // Only fold when the scope produces a value.
  if (getNumResults() != 1 || yield.getNumOperands() != 1)
    return failure();

  results.push_back(yield.getOperand(0));
  return success();
}

//===----------------------------------------------------------------------===//
// CleanupScopeOp
//===----------------------------------------------------------------------===//

static bool isRedundantBeforeReturn(cir::Region cleanupRegion) {
  for (cir::Block block : cleanupRegion) {
    for (cir::Operation op : block) {
      if (isa<cir::YieldOp, cir::LifetimeEndOp, cir::StackRestoreOp>(op))
        continue;
      // The stack restore reloads the pointer saved before the VLA.
      auto loadOp = dyn_cast<cir::LoadOp>(op);
      auto restoreOp =
          dyn_cast_if_present<cir::StackRestoreOp>(op.getNextNode());
      if (loadOp && loadOp.getResult().hasOneUse(op) && restoreOp &&
          restoreOp->getOperand(0) == loadOp.getResult())
        continue;
      return false;
    }
  }
  return true;
}

// A musttail call skips the cleanups that cover it, so they must be redundant
// before a return, such as the end of a lifetime or a stack restore.
LogicalResult cir::CleanupScopeOp::verify() {
  cir::CleanupOp required;
  for (cir::Block block : getBodyRegion()) {
    for (cir::Operation op : block) {
      if (auto cleanup = dyn_cast<cir::CleanupOp>(op)) {
        if (!required && !isRedundantBeforeReturn(cleanup.getCleanupRegion()))
          required = cleanup;
        continue;
      }
      if (!required)
        continue;
      cir::CallOp mustTailCall;
      op.walk([&](cir::CallOp callOp) {
        if (callOp.getTailCallKind() != cir::TailCallKind::MustTail)
          return WalkResult::advance();
        mustTailCall = callOp;
        return WalkResult::interrupt();
      });
      if (!mustTailCall)
        continue;
      InFlightDiagnostic diag =
          required.emitOpError("is not redundant before a return, so it cannot "
                               "be skipped by a musttail call");
      diag.attachNote(mustTailCall.getLoc()) << "musttail call is here";
      return diag;
    }
  }
  return success();
}

void cir::CleanupScopeOp::getSuccessorRegions(
    cir::RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent())
    regions.emplace_back(getBodyRegion());
  else
    regions.push_back(RegionSuccessor::parent());
}

cir::CleanupScopeOp cir::CleanupScopeOp::create(
    OpBuilder &builder, Location loc, CleanupKind cleanupKind,
    function_ref<void(OpBuilder &, Location)> bodyBuilder,
    function_ref<void(OpBuilder &, Location)> cleanupBuilder) {
  Owning<Region> bodyRegion = builder.buildRegion(loc, bodyBuilder);
  Owning<Region> cleanupRegion = builder.buildRegion(loc, cleanupBuilder);
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart((*bodyRegion).front());
    CleanupOp::create(builder, loc, cleanupKind, std::move(cleanupRegion));
  }
  return create(builder, loc, std::move(bodyRegion));
}

//===----------------------------------------------------------------------===//
// CleanupOp
//===----------------------------------------------------------------------===//

void cir::CleanupOp::getSuccessorRegions(
    cir::RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  // The region runs when the scope is left, from anywhere after the operation.
  // As if it ran here or not is the closest that there is.
  if (point.isParent())
    regions.emplace_back(getCleanupRegion());
  regions.push_back(RegionSuccessor::parent());
}

//===----------------------------------------------------------------------===//
// BrOp
//===----------------------------------------------------------------------===//

cir::SuccessorOperands cir::BrOp::getSuccessorOperands(unsigned index) {
  assert(index == 0 && "invalid successor index");
  return cir::SuccessorOperands(getDestOperandsMutable());
}

Block cir::BrOp::getSuccessorForOperands(ArrayRef<Attribute>) {
  return getDest();
}

//===----------------------------------------------------------------------===//
// BrCondOp
//===----------------------------------------------------------------------===//

cir::SuccessorOperands cir::BrCondOp::getSuccessorOperands(unsigned index) {
  assert(index < getNumSuccessors() && "invalid successor index");
  return SuccessorOperands(index == 0 ? getDestOperandsTrueMutable()
                                      : getDestOperandsFalseMutable());
}

Block cir::BrCondOp::getSuccessorForOperands(ArrayRef<Attribute> operands) {
  if (IntegerAttr condAttr = dyn_cast_if_present<IntegerAttr>(operands.front()))
    return condAttr.getValue().isOne() ? getDestTrue() : getDestFalse();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// CaseOp
//===----------------------------------------------------------------------===//

cir::CaseOp cir::CaseOp::create(OpBuilder &builder, Location loc,
                                ArrayAttr value, CaseOpKind kind,
                                OpBuilder::InsertPoint &insertPoint) {
  Owning<Region> region = builder.buildRegion(loc, [&](OpBuilder &b, Location) {
    insertPoint = b.saveInsertionPoint();
  });
  return create(builder, loc, value, kind, std::move(region));
}

//===----------------------------------------------------------------------===//
// SwitchOp
//===----------------------------------------------------------------------===//

cir::SwitchOp cir::SwitchOp::create(OpBuilder &builder, Location loc,
                                    Value cond,
                                    BuilderCallbackRef switchBuilder) {
  assert(switchBuilder && "the builder callback for regions must be present");
  return create(builder, loc, cond, /*all_enum_cases_covered=*/false,
                builder.buildRegion(loc, switchBuilder));
}

void cir::SwitchOp::collectCases(llvm::SmallVectorImpl<CaseOp> &cases) {
  walk<cir::WalkOrder::PreOrder>([&](cir::Operation op) {
    // Don't walk in nested switch op.
    if (isa<cir::SwitchOp>(op) && op != *this)
      return WalkResult::skip();

    if (auto caseOp = dyn_cast<cir::CaseOp>(op))
      cases.push_back(caseOp);

    return WalkResult::advance();
  });
}

bool cir::SwitchOp::isSimpleForm(llvm::SmallVectorImpl<CaseOp> &cases) {
  collectCases(cases);

  if (getBody().empty())
    return false;

  if (!isa<YieldOp>(getBody().front().back()))
    return false;

  if (!llvm::all_of(getBody().front(),
                    [](Operation op) { return isa<CaseOp, YieldOp>(op); }))
    return false;

  return llvm::all_of(cases, [this](CaseOp op) {
    return op->getParentOfType<SwitchOp>() == *this;
  });
}

//===----------------------------------------------------------------------===//
// GlobalOp
//===----------------------------------------------------------------------===//

static ParseResult parseConstantValue(OpAsmParser &parser,
                                      cir::Attribute &valueAttr) {
  return parser.parseAttribute(valueAttr);
}

static void printConstant(OpAsmPrinter &p, Attribute value) {
  p.printAttribute(value);
}

cir::LogicalResult cir::GlobalOp::verify() {
  // A function is not an object, so it cannot be the type of a global.  A
  // global that holds a function's address carries a pointer type instead.
  if (cir::isa<cir::FuncType>(getSymType()))
    return emitOpError("global type cannot be a function type");

  // Verify that the initial value, if present, is either a unit attribute or
  // an attribute CIR supports.
  if (getInitialValue().has_value()) {
    if (checkConstantTypes(*this, getSymType(), *getInitialValue()).failed())
      return failure();
  }

  // The initial value can't be recomputed from the type once the ctor is
  // lowered (e.g. a null member pointer becomes -1 after CXXABILowering).
  if (!getCtorRegion().empty() && !getInitialValue().has_value())
    return emitOpError(
        "cannot have a constructor region without an initial value");

  std::optional<DynamicInitInfoAttr> info = getDynamicInitInfo();

  if ((getDynamicInitGuard().has_value()) && (!info || info->getLocal()) &&
      (!getCtorRegion().empty() || !getDtorRegion().empty()))
    return emitOpError(
        "Cannot have a static-local global-op with a constructor or "
        "destructor, they require in-function initialization via LocalInitOp");

  // CIRGen emits 'dynamic_init_guard' and 'dynamic_init_info' together and
  // they are only meaningful together: the guard drives lowering, which reads
  // the info. Require both or neither so malformed .cir can carry neither a
  // guard without info nor a dangling info nothing will read.
  if (getDynamicInitGuard().has_value() != getDynamicInitInfo().has_value())
    return emitOpError("'dynamic_init_guard' and 'dynamic_init_info' must be "
                       "present together");

  if (getTlsRefs()) {
    // 'Unordered' TLS globals (variable template instantiations) legitimately
    // carry both: they can't use the shared __tls_init guard, so CIRGen also
    // gives them their own dynamic-init guard, mangled the same as
    // 'tls_refs's own guard name. 'Ordered' TLS globals share __tls_init and
    // have no per-variable guard name, so a dynamic-init guard there would be
    // a mismatch.
    if (getDynamicInitGuard().has_value() && !getTlsRefs()->getGuardName())
      return emitOpError("cannot have a dynamic-init guard combined with "
                         "ordered tls references");
    if (!getTlsModel())
      return emitOpError("'tls_refs' only valid for tls");
  }

  if (getAliasee().has_value()) {
    if (getInitialValue().has_value() || !getCtorRegion().empty() ||
        !getDtorRegion().empty())
      return emitOpError("global alias shall not have an initializer or "
                         "constructor/destructor regions");
    if (getTypeMetadata())
      return emitOpError("global alias shall not have type metadata");
    if (getVcallVisibility())
      return emitOpError("global alias shall not have vcall visibility");
  }

  // TODO(CIR): Many other checks for properties that haven't been upstreamed
  // yet.

  return success();
}

cir::GlobalOp
cir::GlobalOp::create(OpBuilder &builder, Location loc,
                      llvm::StringRef sym_name, cir::Type sym_type,
                      bool isConstant,
                      cir::ptr::MemorySpaceAttrInterface addrSpace,
                      cir::GlobalLinkageKind linkage) {
  return create(builder, loc, sym_name, VisibilityKind::Default,
                /*sym_visibility=*/{}, TypeAttr::get(sym_type), linkage,
                normalizeDefaultAddressSpace(addrSpace), /*tls_model=*/{},
                /*tls_refs=*/{}, /*initial_value=*/{}, /*comdat=*/{},
                isConstant);
}

// Given the region at `index`, or the parent operation if `index` is None,
// return the successor regions. These are the regions that may be selected
// during the flow of control. `operands` is a set of optional attributes that
// correspond to a constant value for each operand, or null if that operand is
// not a constant.
void cir::GlobalOp::getSuccessorRegions(
    cir::RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  // The `ctor` and `dtor` regions always branch back to the parent operation.
  if (!point.isParent()) {
    regions.push_back(RegionSuccessor::parent());
    return;
  }

  // Don't consider the ctor region if it is empty.
  Region ctorRegion = this->getCtorRegion();
  if (ctorRegion.empty())
    ctorRegion = nullptr;

  // Don't consider the dtor region if it is empty.
  Region dtorRegion = this->getDtorRegion();
  if (dtorRegion.empty())
    dtorRegion = nullptr;

  // If the condition isn't constant, both regions may be executed.
  if (ctorRegion)
    regions.push_back(RegionSuccessor(ctorRegion));
  if (dtorRegion)
    regions.push_back(RegionSuccessor(dtorRegion));
}

static void printComdatName(OpAsmPrinter &p, StringAttr comdat) {
  if (!comdat)
    return;
  p << "comdat";
  if (!comdat.getValue().empty())
    p << "(\"" << comdat.getValue() << "\")";
}

void cir::printComdatName(OpAsmPrinter &p, cir::GlobalOp op,
                          StringAttr comdat) {
  ::printComdatName(p, comdat);
}

ParseResult cir::parseComdatName(OpAsmParser &parser, StringAttr &comdatAttr) {
  if (parser.parseOptionalKeyword("comdat").failed())
    return success();
  std::string comdatKey;
  if (succeeded(parser.parseOptionalLParen())) {
    if (parser.parseString(&comdatKey).failed() ||
        parser.parseRParen().failed())
      return failure();
  }
  comdatAttr = parser.getBuilder().getStringAttr(comdatKey);
  return success();
}

void cir::printGlobalOpTypeAndInitialValue(OpAsmPrinter &p, cir::GlobalOp op,
                                           TypeAttr type, Attribute initAttr,
                                           cir::Region ctorRegion,
                                           cir::Region dtorRegion) {
  auto printType = [&]() { p << ": " << type; };
  // Aliases are definitions but they have no initial value or ctor/dtor; the
  // assembly prints them like declarations (`: type`).
  if (op.isDeclaration() || op.getAliasee()) {
    printType();
    return;
  }

  p << "= ";
  if (initAttr)
    printConstant(p, initAttr);

  if (!ctorRegion.empty()) {
    p << " ctor ";
    p.printRegion(ctorRegion,
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/false);
  }

  if (!dtorRegion.empty()) {
    p << " dtor ";
    p.printRegion(dtorRegion,
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/false);
  }
}

ParseResult cir::parseGlobalOpTypeAndInitialValue(OpAsmParser &parser,
                                                  TypeAttr &typeAttr,
                                                  Attribute &initialValueAttr,
                                                  cir::Region ctorRegion,
                                                  cir::Region dtorRegion) {
  cir::Type opTy;
  if (parser.parseOptionalEqual().failed()) {
    // Absence of equal means a declaration, so we need to parse the type.
    //  cir.global @a : !cir.int<s, 32>
    if (parser.parseColonType(opTy))
      return failure();
  } else {
    // Parse constant with initializer, examples:
    //  cir.global @y = 3.400000e+00 : f32
    //  cir.global @rgb = #cir.const_array<[...] : !cir.array<!s8i x 3>>
    SMLoc valueLoc = parser.getCurrentLocation();
    if (parseConstantValue(parser, initialValueAttr).failed())
      return failure();

    if (auto typed = cir::dyn_cast<cir::TypedAttr>(initialValueAttr))
      opTy = typed.getType();
    if (!opTy)
      return parser.emitError(valueLoc,
                              "expected an initial value with a type");

    // Parse constructor, example:
    //  cir.global @rgb = #cir.zero : type ctor { ... }
    if (!parser.parseOptionalKeyword("ctor")) {
      auto parseLoc = parser.getCurrentLocation();
      if (parser.parseRegion(ctorRegion, /*arguments=*/{}, /*argTypes=*/{}))
        return failure();
      if (ensureRegionTerm(parser, ctorRegion, parseLoc).failed())
        return failure();
    }

    // Parse destructor, example:
    //   dtor { ... }
    if (!parser.parseOptionalKeyword("dtor")) {
      auto parseLoc = parser.getCurrentLocation();
      if (parser.parseRegion(dtorRegion, /*arguments=*/{}, /*argTypes=*/{}))
        return failure();
      if (ensureRegionTerm(parser, dtorRegion, parseLoc).failed())
        return failure();
    }
  }

  typeAttr = TypeAttr::get(opTy);
  return success();
}

//===----------------------------------------------------------------------===//
// GetGlobalOp
//===----------------------------------------------------------------------===//

LogicalResult
cir::GetGlobalOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  // Verify that the result type underlying pointer type matches the type of
  // the referenced cir.global or cir.func op.
  cir::Operation op = symbolTable.lookup(*this, getNameAttr());
  if (op == nullptr || !(isa<GlobalOp>(op) || isa<FuncOp>(op)))
    return emitOpError("'")
           << getName()
           << "' does not reference a valid cir.global or cir.func";

  cir::Type symTy;
  cir::ptr::MemorySpaceAttrInterface symAddrSpaceAttr{};
  if (auto g = dyn_cast<GlobalOp>(op)) {
    symTy = g.getSymType();
    symAddrSpaceAttr = g.getAddrSpaceAttr();
    // Verify that for thread local global access, the global needs to
    // be marked with tls bits.
    if (getTls() && !g.getTlsModel())
      return emitOpError("access to global not marked thread local");

    // Verify that the static_local attribute on GetGlobalOp matches the
    // dynamic_init_guard attribute on GlobalOp. GetGlobalOp uses a UnitAttr,
    // GlobalOp uses DynamicInitGuardAttr. Both should be present, or neither.
    bool getGlobalIsStaticLocal = getStaticLocal();
    bool globalIsStaticLocal =
        g.getDynamicInitGuard().has_value() &&
        (!g.getDynamicInitInfo() || g.getDynamicInitInfo()->getLocal());

    if (getGlobalIsStaticLocal != globalIsStaticLocal &&
        !(*this)->getParentOfType<cir::GlobalOp>())
      return emitOpError("static_local attribute mismatch");
  } else if (auto f = dyn_cast<FuncOp>(op)) {
    symTy = f.getFunctionType();
  } else {
    llvm_unreachable("Unexpected operation for GetGlobalOp");
  }

  auto resultType = dyn_cast<PointerType>(getAddr().getType(*this));
  if (!resultType || symTy != resultType.getPointee())
    return emitOpError("result type pointee type '")
           << resultType.getPointee() << "' does not match type " << symTy
           << " of the global @" << getName();

  // A function address may also be taken in the program address space.
  auto targetAS =
      dyn_cast_if_present<TargetAddressSpaceAttr>(resultType.getAddrSpace());
  bool isProgramAS =
      isa<FuncOp>(op) && targetAS &&
      targetAS.getValue() == DataLayout((*this)->getParentOfType<Module>())
                                 .getProgramAddressSpace();
  if (!isProgramAS && symAddrSpaceAttr != resultType.getAddrSpace()) {
    return emitOpError()
           << "result type address space does not match the address "
              "space of the global @"
           << getName();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// VTableTypeTestOp
//===----------------------------------------------------------------------===//

LogicalResult cir::VTableTypeTestOp::verify() {
  if (getPublicVisibility() && getInternal())
    return emitOpError("type id of an internal type cannot be public");
  return success();
}

//===----------------------------------------------------------------------===//
// VTableAddrPointOp
//===----------------------------------------------------------------------===//

LogicalResult
cir::VTableAddrPointOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  StringRef name = getName();

  // Verify that the result type underlying pointer type matches the type of
  // the referenced cir.global.
  auto op = symbolTable.lookup<cir::GlobalOp>(*this, getNameAttr());
  if (!op)
    return emitOpError("'")
           << name << "' does not reference a valid cir.global";
  std::optional<cir::Attribute> init = op.getInitialValue();
  if (!init)
    return success();
  auto vtable = dyn_cast<cir::VTableAttr>(*init);
  if (!vtable)
    return emitOpError("Expected #cir.vtable in initializer for global '")
           << name << "'";

  // The address point has to be the one that the vtable records for the
  // array that it points into.
  cir::AddressPointAttr addressPoint = getAddressPoint();
  cir::ArrayAttr addressPoints = vtable.getAddressPoints();
  if (addressPoint.getIndex() < 0 ||
      static_cast<size_t>(addressPoint.getIndex()) >= addressPoints.size())
    return emitOpError("address point refers to vtable ")
           << addressPoint.getIndex() << ", but '" << name << "' has "
           << addressPoints.size() << " vtables";
  if (addressPoint != addressPoints[addressPoint.getIndex()])
    return emitOpError("address point ")
           << addressPoint << " does not match the address point "
           << addressPoints[addressPoint.getIndex()] << " of '" << name << "'";
  return success();
}

//===----------------------------------------------------------------------===//
// VTTAddrPointOp
//===----------------------------------------------------------------------===//

LogicalResult
cir::VTTAddrPointOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  // VTT ptr is not coming from a symbol.
  if (!getName())
    return success();
  StringRef name = *getName();

  // Verify that the result type underlying pointer type matches the type of
  // the referenced cir.global op.
  auto op = symbolTable.lookup<cir::GlobalOp>(*this, getNameAttr());
  if (!op)
    return emitOpError("'")
           << name << "' does not reference a valid cir.global";
  auto resultType = cir::cast<cir::PointerType>(getAddr().getType(*this));
  if (op.getAddrSpaceAttr() != resultType.getAddrSpace())
    return emitOpError()
           << "result type address space does not match the address "
              "space of the global @"
           << name;
  std::optional<cir::Attribute> init = op.getInitialValue();
  if (!init)
    return success();
  if (!isa<cir::ConstArrayAttr>(*init))
    return emitOpError(
               "Expected constant array in initializer for global VTT '")
           << name << "'";
  return success();
}

LogicalResult cir::VTTAddrPointOp::verify() {
  // The operation uses either a symbol or a value to operate, but not both
  if (getName() && getSymAddr())
    return emitOpError("should use either a symbol or value, but not both");

  // If not a symbol, stick with the concrete type used for getSymAddr.
  if (getSymAddr())
    return success();

  // Both pointer levels may carry an address space.
  auto resultType = cir::cast<cir::PointerType>(getAddr().getType(*this));
  auto eltTy = cir::dyn_cast<cir::PointerType>(resultType.getPointee());
  cir::Type resTy = cir::PointerType::get(
      cir::PointerType::get(cir::VoidType::get(getContext()),
                            eltTy ? eltTy.getAddrSpace() : nullptr),
      resultType.getAddrSpace());

  if (resultType != resTy)
    return emitOpError("result type must be ")
           << resTy << ", but provided result type is " << resultType;
  return success();
}

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

// Declared cir.func attributes with no dedicated syntax, which print in and
// parse from the attribute dictionary instead.
static bool isFuncAttrInDict(llvm::StringRef name) {
  return name == AttrName::MemoryEffects || name == AttrName::Uwtable ||
         name == AttrName::FramePointer || name == AttrName::VScaleRange ||
         name == AttrName::Partition;
}

cir::FuncOp cir::FuncOp::create(OpBuilder &builder, Location loc,
                                StringRef name, FuncType type,
                                GlobalLinkageKind linkage,
                                CallingConv callingConv) {
  // A function starts out written in source-level types, and CallConvLowering
  // rewrites it to the target ABI later.
  return create(builder, loc, name, VisibilityKind::Default,
                TypeAttr::get(type), /*builtin=*/false, /*coroutine=*/false,
                /*inline_kind=*/{}, /*lambda=*/false, /*no_proto=*/false,
                /*requires_call_conv_lowering=*/true, /*dso_local=*/false,
                /*unnamed_addr=*/false, linkage, callingConv);
}

//===----------------------------------------------------------------------===//
// AnnotationAttr
//===----------------------------------------------------------------------===//

LogicalResult
cir::AnnotationAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            cir::StringAttr name, cir::ArrayAttr args) {
  if (!args)
    return success();
  for (cir::Attribute arg : args) {
    if (!isa<cir::StringAttr, cir::IntegerAttr>(arg))
      return emitError() << "annotation args must be StringAttr or IntegerAttr,"
                         << " got " << arg;
  }
  return success();
}

// Parses `(%a: type {attrs}, ...)`, or a list of types without names.
static ParseResult
parseFunctionArgumentList(OpAsmParser &parser,
                          SmallVectorImpl<OpAsmParser::Argument> &arguments,
                          bool &isVariadic) {
  isVariadic = false;
  return parser.parseCommaSeparatedList(
      OpAsmParser::Delimiter::Paren, [&]() -> ParseResult {
        if (isVariadic)
          return parser.emitError(
              parser.getCurrentLocation(),
              "variadic arguments must be in the end of the argument list");
        if (succeeded(parser.parseOptionalEllipsis())) {
          isVariadic = true;
          return success();
        }
        OpAsmParser::Argument argument;
        OptionalParseResult argPresent = parser.parseOptionalArgument(
            argument, /*allowType=*/true, /*allowAttrs=*/true);
        if (argPresent.has_value()) {
          if (failed(*argPresent))
            return failure();
          if (!arguments.empty() && arguments.back().ssaName.name.empty())
            return parser.emitError(argument.ssaName.location,
                                    "expected type instead of SSA identifier");
        } else {
          argument.ssaName.location = parser.getCurrentLocation();
          if (!arguments.empty() && !arguments.back().ssaName.name.empty())
            return parser.emitError(argument.ssaName.location,
                                    "expected SSA identifier");
          NamedAttrList attrs;
          if (parser.parseType(argument.type) ||
              parser.parseOptionalAttrDict(attrs) ||
              parser.parseOptionalLocationSpecifier(argument.sourceLoc))
            return failure();
          argument.attrs = attrs.getDictionary(parser.getContext());
        }
        arguments.push_back(argument);
        return success();
      });
}

ParseResult cir::FuncOp::parse(OpAsmParser &parser, OperationState &state) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  cir::Builder &builder = parser.getBuilder();

  auto parseFlag = [&](StringRef keyword, unsigned field) {
    if (succeeded(parser.parseOptionalKeyword(keyword)))
      state.setField(field, true);
  };
  parseFlag("builtin", builtinField);

  parseFlag("coroutine", coroutineField);

  // Parse optional inline kind attribute
  std::optional<cir::InlineKind> inlineKind;
  if (failed(parseInlineKindAttr(parser, inlineKind)))
    return failure();
  if (inlineKind)
    state.setField(inlineKindField, uint64_t(*inlineKind));

  parseFlag("lambda", lambdaField);
  parseFlag("no_proto", noProtoField);

  {
    StringAttr comdatAttr;
    if (parseComdatName(parser, comdatAttr).failed())
      return failure();
    state.setNodeField(comdatField, comdatAttr);
  }

  auto parseAlignmentBody = [&](int64_t &value) {
    if (parser.parseLParen().failed() || parser.parseInteger(value).failed() ||
        parser.parseRParen().failed())
      return failure();

    if (value <= 0 || !llvm::isPowerOf2_64(static_cast<uint64_t>(value)))
      return static_cast<LogicalResult>(parser.emitError(
          loc, "function alignment must be a positive power of 2"));

    return success();
  };

  if (parser.parseOptionalKeyword("alignment").succeeded()) {
    int64_t value;
    if (parseAlignmentBody(value).failed())
      return failure();
    state.setField(alignmentField, value);
  }

  if (parser.parseOptionalKeyword("preferred_alignment").succeeded()) {
    int64_t value;
    if (parseAlignmentBody(value).failed())
      return failure();
    state.setField(preferredAlignmentField, value);
  }

  // Default to external linkage if no keyword is provided.
  state.setField(linkageField,
                 uint64_t(parseOptionalCIRKeyword<GlobalLinkageKind>(
                     parser, GlobalLinkageKind::ExternalLinkage)));

  ::llvm::StringRef visAttrStr;
  if (parser.parseOptionalKeyword(&visAttrStr, {"private", "public", "nested"})
          .succeeded())
    state.setNodeField(symVisibilityField, builder.getStringAttr(visAttrStr));

  state.setField(globalVisibilityField, uint64_t(parseOptionalCIRKeyword(
                                            parser, VisibilityKind::Default)));
  parseFlag("dso_local", dsoLocalField);
  parseFlag("unnamed_addr", unnamedAddrField);

  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr))
    return failure();
  state.setNodeField(symNameField, nameAttr);
  llvm::SmallVector<OpAsmParser::Argument, 8> arguments;
  llvm::SmallVector<cir::Type> resultTypes;
  llvm::SmallVector<DictionaryAttr> resultAttrs;
  bool isVariadic = false;
  if (parseFunctionArgumentList(parser, arguments, isVariadic))
    return failure();
  if (succeeded(parser.parseOptionalArrow()) &&
      parseFunctionResultList(parser, resultTypes, resultAttrs))
    return failure();
  llvm::SmallVector<cir::Type> argTypes;
  llvm::SmallVector<cir::Attribute> argAttrs;
  bool argAttrsEmpty = true;
  for (OpAsmParser::Argument &arg : arguments) {
    argTypes.push_back(arg.type);
    // Add the 'empty' attribute anyway to make sure the arity matches, but we
    // only want to 'set' the attribute at the top level if there is SOME data
    // along the way.
    argAttrs.push_back(arg.attrs);
    if (arg.attrs)
      argAttrsEmpty = false;
  }

  // These should be in sync anyway, but test both of them anyway.
  if (resultTypes.size() > 1 || resultAttrs.size() > 1)
    return parser.emitError(
        loc, "functions with multiple return types are not supported");

  cir::Type returnType =
      (resultTypes.empty() ? cir::VoidType::get(builder.getContext())
                           : resultTypes.front());

  cir::FuncType fnType =
      cir::FuncType::getChecked([&]() { return parser.emitError(loc); },
                                argTypes, returnType, isVariadic);
  if (!fnType)
    return failure();

  state.setNodeField(functionTypeField, TypeAttr::get(fnType));

  if (!resultAttrs.empty() && resultAttrs[0] && !resultAttrs[0].empty())
    state.setNodeField(resAttrsField,
                       ArrayAttr::get(parser.getContext(), {resultAttrs[0]}));

  if (!argAttrsEmpty)
    state.setNodeField(argAttrsField,
                       ArrayAttr::get(parser.getContext(), argAttrs));

  bool hasAlias = false;
  if (parser.parseOptionalKeyword("alias").succeeded()) {
    if (parser.parseLParen().failed())
      return failure();
    cir::StringAttr aliaseeAttr;
    if (parser.parseOptionalSymbolName(aliaseeAttr).failed())
      return failure();
    state.setNodeField(aliaseeField, SymbolRefAttr::get(aliaseeAttr));
    if (parser.parseRParen().failed())
      return failure();
    hasAlias = true;
  }

  if (parser.parseOptionalKeyword("personality").succeeded()) {
    if (parser.parseLParen().failed())
      return failure();
    cir::StringAttr personalityAttr;
    if (parser.parseOptionalSymbolName(personalityAttr).failed())
      return failure();
    state.setNodeField(personalityField, SymbolRefAttr::get(personalityAttr));
    if (parser.parseRParen().failed())
      return failure();
  }

  // Default to C calling convention if no keyword is provided.
  cir::CallingConv callConv = cir::CallingConv::C;
  if (parser.parseOptionalKeyword("cc").succeeded()) {
    if (parser.parseLParen().failed())
      return failure();
    if (parseCIRKeyword<cir::CallingConv>(parser, callConv).failed())
      return parser.emitError(loc) << "unknown calling convention";
    if (parser.parseRParen().failed())
      return failure();
  }
  state.setField(callingConvField, uint64_t(callConv));

  auto parseGlobalDtorCtor = [&](StringRef keyword,
                                 unsigned field) -> ParseResult {
    if (failed(parser.parseOptionalKeyword(keyword)))
      return success();
    int priority = 65535;
    if (succeeded(parser.parseOptionalLParen())) {
      FailureOr<int> parsedPriority = FieldParser<int>::parse(parser);
      if (failed(parsedPriority))
        return parser.emitError(parser.getCurrentLocation(),
                                "failed to parse 'priority', of type 'int'");
      priority = *parsedPriority;
      if (parser.parseRParen())
        return failure();
    }
    state.setField(field, uint32_t(priority));
    return success();
  };

  // Parse the func_info attribute
  if (parser.parseOptionalKeyword("func_info").succeeded()) {
    if (parser.parseLess().failed())
      return failure();

    llvm::SMLoc attrLoc = parser.getCurrentLocation();
    cir::Attribute attr;
    if (parser.parseAttribute(attr).failed())
      return failure();
    if (!cir::isa<cir::CXXCtorAttr, cir::CXXDtorAttr, cir::CXXAssignAttr,
                  cir::FuncIdentityAttr>(attr))
      return parser.emitError(attrLoc,
                              "expected a function info attribute, got ")
             << attr;
    state.setNodeField(funcInfoField, attr);

    if (parser.parseGreater().failed())
      return failure();
  }

  if (parseGlobalDtorCtor("global_ctor", globalCtorPriorityField) ||
      parseGlobalDtorCtor("global_dtor", globalDtorPriorityField))
    return failure();

  // Parse optional annotations attribute (an ArrayAttr of AnnotationAttr).
  cir::ArrayAttr annotationsAttr;
  if (OptionalParseResult r = parser.parseOptionalAttribute(annotationsAttr);
      r.has_value() && failed(*r))
    return failure();
  state.setNodeField(annotationsField, annotationsAttr);
  parseFlag("requires_call_conv_lowering", requiresCallConvLoweringField);

  // Parse the rest of the attributes.
  NamedAttrList parsedAttrs;
  llvm::SMLoc attrsLoc = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDictWithKeyword(parsedAttrs))
    return failure();

  // Every other declared attribute has dedicated syntax above.
  for (NamedAttribute attr : parsedAttrs)
    if (!isFuncAttrInDict(attr.getName()) &&
        state.info.findField(attr.getName()))
      return parser.emitError(loc, "attribute '")
             << attr.getName().getValue()
             << "' should not be specified in the explicit attribute list";

  if (setFieldsAndAttrs(parser, attrsLoc, state, parsedAttrs))
    return failure();

  // Parse the optional function body.
  auto body = state.addRegion();
  OptionalParseResult parseResult = parser.parseOptionalRegion(
      body, arguments, /*enableNameShadowing=*/false);
  if (parseResult.has_value()) {
    if (hasAlias)
      return parser.emitError(loc, "function alias shall not have a body");
    if (failed(*parseResult))
      return failure();
    // Function body was parsed, make sure its not empty.
    if (body.empty())
      return parser.emitError(loc, "expected non-empty function body");
  }

  return success();
}

// This function corresponds to `llvm::GlobalValue::isDeclaration` and should
// have a similar implementation. We don't currently ifuncs or materializable
// functions, but those should be handled here as they are implemented.
bool cir::FuncOp::isDeclaration() {
  assert(!cir::MissingFeatures::supportIFuncAttr());

  std::optional<StringRef> aliasee = getAliasee();
  if (!aliasee)
    return getFunctionBody().empty();

  // Aliases are always definitions.
  return false;
}

bool cir::FuncOp::isCXXSpecialMemberFunction() {
  // The func_info union can grow forms that are not special members, so the
  // check names the concrete forms rather than testing for presence.
  cir::Attribute attr = getFuncInfoAttr();
  return attr && cir::isa<CXXCtorAttr, CXXDtorAttr, CXXAssignAttr>(attr);
}

bool cir::FuncOp::isCxxConstructor() {
  auto attr = getFuncInfoAttr();
  return attr && dyn_cast<CXXCtorAttr>(attr);
}

bool cir::FuncOp::isCxxDestructor() {
  auto attr = getFuncInfoAttr();
  return attr && dyn_cast<CXXDtorAttr>(attr);
}

bool cir::FuncOp::isCxxSpecialAssignment() {
  auto attr = getFuncInfoAttr();
  return attr && dyn_cast<CXXAssignAttr>(attr);
}

std::optional<CtorKind> cir::FuncOp::getCxxConstructorKind() {
  cir::Attribute attr = getFuncInfoAttr();
  if (attr) {
    if (auto ctor = dyn_cast<CXXCtorAttr>(attr))
      return ctor.getCtorKind();
  }
  return std::nullopt;
}

std::optional<AssignKind> cir::FuncOp::getCxxSpecialAssignKind() {
  cir::Attribute attr = getFuncInfoAttr();
  if (attr) {
    if (auto assign = dyn_cast<CXXAssignAttr>(attr))
      return assign.getAssignKind();
  }
  return std::nullopt;
}

bool cir::FuncOp::isCxxTrivialMemberFunction() {
  cir::Attribute attr = getFuncInfoAttr();
  if (attr) {
    if (auto ctor = dyn_cast<CXXCtorAttr>(attr))
      return ctor.getIsTrivial();
    if (auto dtor = dyn_cast<CXXDtorAttr>(attr))
      return dtor.getIsTrivial();
    if (auto assign = dyn_cast<CXXAssignAttr>(attr))
      return assign.getIsTrivial();
  }
  return false;
}

cir::Region cir::FuncOp::getCallableRegion() {
  // Declarations and aliases have no body to analyze or inline. Returning the
  // empty region would make interprocedural analyses (e.g. SCCP) treat calls
  // to them as having no returns, leaving their results uninitialized.
  if (getBody().empty())
    return nullptr;
  return getBody();
}

void cir::FuncOp::print(OpAsmPrinter &p) {
  if (getBuiltin())
    p << " builtin";

  if (getCoroutine())
    p << " coroutine";

  printInlineKindAttr(p, getInlineKind());

  if (getLambda())
    p << " lambda";

  if (getNoProto())
    p << " no_proto";

  if (getComdatAttr()) {
    p << ' ';
    ::printComdatName(p, getComdatAttr());
  }

  if (getAlignment())
    p << " alignment(" << *getAlignment() << ')';

  if (getPreferredAlignment())
    p << " preferred_alignment(" << *getPreferredAlignment() << ')';

  if (getLinkage() != GlobalLinkageKind::ExternalLinkage)
    p << ' ' << stringifyGlobalLinkageKind(getLinkage());

  if (std::optional<StringRef> vis = getSymVisibility();
      vis && *vis != "public")
    p << ' ' << *vis;

  if (getGlobalVisibility() != cir::VisibilityKind::Default)
    p << ' ' << stringifyVisibilityKind(getGlobalVisibility());

  if (getDsoLocal())
    p << " dso_local";

  if (getUnnamedAddr())
    p << " unnamed_addr";

  p << ' ';
  p.printSymbolName(getSymName());
  cir::FuncType fnType = getFunctionType();
  p << '(';
  if (getBody().empty())
    printTypeAndAttrList(p, fnType.getInputs(), getArgAttrsAttr());
  else
    llvm::interleaveComma(
        getBody().getArguments(), p.getStream(), [&](BlockArgument arg) {
          ArrayRef<NamedAttribute> attrs;
          if (ArrayAttr all = getArgAttrsAttr())
            attrs = cast<DictionaryAttr>(all[arg.getArgNumber(getBody())])
                        .getValue();
          p.printRegionArgument(arg, attrs);
        });
  if (fnType.isVarArg())
    p << (fnType.getInputs().empty() ? "..." : ", ...");
  p << ')';
  if (!fnType.getReturnTypes().empty()) {
    p << " -> ";
    printFunctionResultList(p, fnType.getReturnTypes(), getResAttrsAttr());
  }

  if (std::optional<StringRef> aliaseeName = getAliasee()) {
    p << " alias(";
    p.printSymbolName(*aliaseeName);
    p << ")";
  }

  if (getCallingConv() != cir::CallingConv::C) {
    p << " cc(";
    p << stringifyCallingConv(getCallingConv());
    p << ")";
  }

  if (std::optional<StringRef> personalityName = getPersonality()) {
    p << " personality(";
    p.printSymbolName(*personalityName);
    p << ")";
  }

  if (cir::Attribute funcInfo = getFuncInfoAttr()) {
    p << " func_info<";
    p.printAttribute(funcInfo);
    p << '>';
  }

  if (auto globalCtorPriority = getGlobalCtorPriority()) {
    p << " global_ctor";
    if (globalCtorPriority.value() != 65535)
      p << "(" << globalCtorPriority.value() << ")";
  }

  if (auto globalDtorPriority = getGlobalDtorPriority()) {
    p << " global_dtor";
    if (globalDtorPriority.value() != 65535)
      p << "(" << globalDtorPriority.value() << ")";
  }

  if (cir::ArrayAttr annotations = getAnnotationsAttr()) {
    p << ' ';
    p.printAttribute(annotations);
  }

  if (getRequiresCallConvLowering())
    p << " requires_call_conv_lowering";

  p.printOptionalAttrDictWithKeyword(
      getAttrsAndFields(*this, isFuncAttrInDict));

  // Print the body if this is not an external function.
  Region body = (*this)->getRegion(0);
  if (!body.empty()) {
    p << ' ';
    p.printRegion(body, /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/true);
  }
}

LogicalResult cir::FuncOp::verify() {
  if (failed(verifyArgOrResultAttrs(*this, getArgAttrsAttr())) ||
      failed(verifyArgOrResultAttrs(*this, getResAttrsAttr())))
    return failure();

  if (failed(verifyResultExtensionAttrs(
          *this, getFunctionType().getReturnType(), getResAttrsAttr())))
    return failure();

  if (failed(verifyArgumentExtensionAttrs(*this, getArgumentTypes(),
                                          getArgAttrsAttr())))
    return failure();

  if (!isDeclaration() && getCoroutine()) {
    int coroutineOpCount = 0;
    this->walk([&](Operation op) {
      if (isa<CoroutineOp>(op)) {
        coroutineOpCount++;
        if (coroutineOpCount > 1) {
          return cir::WalkResult::interrupt();
        }
      }
      return cir::WalkResult::advance();
    });
    if (coroutineOpCount != 1)
      return emitOpError()
             << "coroutine function must have exactly one cir.coroutine op";
  }

  llvm::SmallDenseSet<cir::LabelAttr, 16> labels;
  llvm::SmallVector<cir::GotoOp> gotos;
  llvm::SmallDenseSet<cir::LabelAttr, 16> blockAddresses;
  bool invalidBlockAddress = false;
  cir::WalkResult walk = (*this)->walk([&](cir::Operation op) {
    if (auto lab = dyn_cast<cir::LabelOp>(op)) {
      if (!labels.insert(lab.getLabel()).second) {
        lab.emitOpError() << "duplicate label";
        return cir::WalkResult::interrupt();
      }
    } else if (auto goTo = dyn_cast<cir::GotoOp>(op)) {
      gotos.push_back(goTo);
    } else {
      // Block addresses in cir.block_address and in cir.const attributes.
      cir::walkBlockAddressLabels(
          op, [&](cir::StringAttr func, cir::LabelAttr label) {
            invalidBlockAddress |= func != getSymNameAttr();
            blockAddresses.insert(label);
          });
    }
    return cir::WalkResult::advance();
  });

  if (walk.wasInterrupted())
    return failure();

  if (invalidBlockAddress)
    return emitOpError() << "blockaddress references a different function";

  for (cir::GotoOp goTo : gotos) {
    if (!labels.contains(goTo.getLabel()))
      return goTo.emitOpError()
             << "references a missing label " << goTo.getLabel().getName();
  }

  if (!llvm::set_is_subset(blockAddresses, labels))
    return emitOpError()
           << "expects an existing label target in the referenced function";

  return success();
}

//===----------------------------------------------------------------------===//
// TernaryOp
//===----------------------------------------------------------------------===//

cir::TernaryOp
cir::TernaryOp::create(OpBuilder &builder, Location loc, Value cond,
                       function_ref<void(OpBuilder &, Location)> trueBuilder,
                       function_ref<void(OpBuilder &, Location)> falseBuilder) {
  Owning<Region> trueRegion = builder.buildRegion(loc, trueBuilder);
  Owning<Region> falseRegion = builder.buildRegion(loc, falseBuilder);

  // Get result type from whichever branch has a yield (the other may have
  // unreachable from a throw expression)
  cir::YieldOp yield;
  if (trueRegion.get().back().mightHaveTerminator())
    yield =
        dyn_cast_or_null<cir::YieldOp>(trueRegion.get().back().getTerminator());
  if (!yield && falseRegion.get().back().mightHaveTerminator())
    yield = dyn_cast_or_null<cir::YieldOp>(
        falseRegion.get().back().getTerminator());

  assert((!yield || yield.getNumOperands() <= 1) &&
         "expected zero or one result type");
  Type type;
  if (yield && yield.getNumOperands() == 1)
    type = yield.getOperandTypes().front();
  return create(builder, loc, type, cond, std::move(trueRegion),
                std::move(falseRegion));
}

void cir::TernaryOp::getEntrySuccessorRegions(
    ArrayRef<Attribute> operands, SmallVectorImpl<RegionSuccessor> &regions) {
  // A constant condition selects one region.
  FoldAdaptor adaptor(operands, *this);
  auto cond = cir::dyn_cast_if_present<cir::BoolAttr>(adaptor.getCond());
  if (!cond || cond.getValue())
    regions.emplace_back(getTrueRegion());
  if (!cond || !cond.getValue())
    regions.emplace_back(getFalseRegion());
}

//===----------------------------------------------------------------------===//
// SelectOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::SelectOp::fold(FoldAdaptor adaptor) {
  if (auto condition =
          cir::dyn_cast_if_present<cir::BoolAttr>(adaptor.getCondition()))
    return condition.getValue() ? getTrueValue() : getFalseValue();

  // cir.select if %0 then x else x -> x
  cir::Attribute trueValue = adaptor.getTrueValue();
  cir::Attribute falseValue = adaptor.getFalseValue();
  if (trueValue == falseValue)
    return trueValue;
  if (getTrueValue() == getFalseValue())
    return getTrueValue();

  return {};
}

LogicalResult cir::SelectOp::verify() {
  // AllTypesMatch already guarantees trueVal and falseVal have matching types.
  auto condTy = dyn_cast<cir::VectorType>(getCondition().getType(*this));

  // If condition is not a vector, no further checks are needed.
  if (!condTy)
    return success();

  // When condition is a vector, both other operands must also be vectors.
  if (!isa<cir::VectorType>(getTrueValue().getType(*this)) ||
      !isa<cir::VectorType>(getFalseValue().getType(*this))) {
    return emitOpError()
           << "expected both true and false operands to be vector types "
              "when the condition is a vector boolean type";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::AddOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l + r; });
}

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::SubOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l - r; });
}

//===----------------------------------------------------------------------===//
// MulOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::MulOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l * r; });
}

//===----------------------------------------------------------------------===//
// DivOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::DivOp::fold(FoldAdaptor adaptor) {
  return foldIntDivRemOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                         &APInt::sdiv, &APInt::udiv);
}

//===----------------------------------------------------------------------===//
// RemOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::RemOp::fold(FoldAdaptor adaptor) {
  return foldIntDivRemOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                         &APInt::srem, &APInt::urem);
}

//===----------------------------------------------------------------------===//
// AndOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::AndOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l & r; });
}

//===----------------------------------------------------------------------===//
// OrOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::OrOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l | r; });
}

//===----------------------------------------------------------------------===//
// XorOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::XorOp::fold(FoldAdaptor adaptor) {
  return foldIntBinOp(adaptor.getLhs(), adaptor.getRhs(), getType(),
                      [](const APInt &l, const APInt &r) { return l ^ r; });
}

//===----------------------------------------------------------------------===//
// ShiftOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ShiftOp::verify() {
  cir::Operation op = *this;
  auto op0VecTy = cir::dyn_cast<cir::VectorType>(op.getOperand(0).getType(op));
  auto op1VecTy = cir::dyn_cast<cir::VectorType>(op.getOperand(1).getType(op));
  if (!op0VecTy ^ !op1VecTy)
    return emitOpError() << "input types cannot be one vector and one scalar";

  if (op0VecTy) {
    if (op0VecTy.getSize() != op1VecTy.getSize())
      return emitOpError() << "input vector types must have the same size";

    auto opResultTy = cir::dyn_cast<cir::VectorType>(getType());
    if (!opResultTy)
      return emitOpError() << "the type of the result must be a vector "
                           << "if it is vector shift";

    auto op0VecEleTy = cir::cast<cir::IntType>(op0VecTy.getElementType());
    auto op1VecEleTy = cir::cast<cir::IntType>(op1VecTy.getElementType());
    if (op0VecEleTy.getWidth() != op1VecEleTy.getWidth())
      return emitOpError()
             << "vector operands do not have the same elements sizes";

    auto resVecEleTy = cir::cast<cir::IntType>(opResultTy.getElementType());
    if (op0VecEleTy.getWidth() != resVecEleTy.getWidth())
      return emitOpError() << "vector operands and result type do not have the "
                              "same elements sizes";
  }

  return cir::success();
}

OpFoldResult cir::ShiftOp::fold(FoldAdaptor adaptor) {
  // Only fold integral shifts.
  auto intTy = cir::dyn_cast<cir::IntType>(getType());
  if (!intTy)
    return {};

  bool isLeft = getIsShiftleft();
  bool isSigned = intTy.isSigned();

  auto functor = [isLeft,
                  isSigned](const APInt &value,
                            const APInt &amount) -> std::optional<APInt> {
    // Shifting by greater/equal to the bit-size of the value is UB (as is
    // negative shift amounts!), so replace this with poison.
    if (amount.uge(value.getBitWidth()))
      return std::nullopt;

    unsigned amountVal = amount.getZExtValue();

    if (isLeft)
      return value.shl(amountVal);
    if (isSigned)
      return value.ashr(amountVal);
    return value.lshr(amountVal);
  };

  return foldIntBinOp(adaptor.getValue(), adaptor.getAmount(), getType(),
                      functor);
}

//===----------------------------------------------------------------------===//
// GlobalOp block addresses
//===----------------------------------------------------------------------===//

LogicalResult cir::GlobalOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  // FuncOp::verify checks block addresses inside a function. Those in a global
  // name another function's labels; group them by function to walk each once.
  llvm::SmallDenseMap<cir::StringAttr, llvm::SmallDenseSet<cir::LabelAttr>, 1>
      missing;
  (*this)->walk([&](cir::Operation op) {
    walkBlockAddressLabels(op, [&](cir::StringAttr func, cir::LabelAttr label) {
      missing[func].insert(label);
    });
  });
  for (auto &entry : missing) {
    // Not a structured binding: the walk lambda below captures `labels`.
    auto &labels = entry.second;
    auto func =
        symbolTable.lookup<cir::FuncOp>(*this, SymbolRefAttr::get(entry.first));
    if (func) {
      func.walk([&](cir::LabelOp op) {
        labels.erase(op.getLabel());
        return labels.empty() ? cir::WalkResult::interrupt()
                              : cir::WalkResult::advance();
      });
    }
    if (!func || !labels.empty())
      return emitOpError()
             << "expects an existing label target in the referenced function";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// LabelOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::LabelOp::verify() {
  cir::Operation op = *this;
  cir::Block blk = op.getBlock();
  if (blk.front() != op)
    return emitError() << "must be the first operation in a block";

  return cir::success();
}

//===----------------------------------------------------------------------===//
// IncOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::IncOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()))
    return adaptor.getInput();
  return {};
}

//===----------------------------------------------------------------------===//
// DecOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::DecOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()))
    return adaptor.getInput();
  return {};
}

//===----------------------------------------------------------------------===//
// MinusOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::MinusOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()))
    return adaptor.getInput();

  // Fold with constant inputs. Floating-point negation is handled by
  // cir::FNegOp.
  if (auto intAttr =
          cir::dyn_cast_if_present<cir::IntAttr>(adaptor.getInput())) {
    APInt val = intAttr.getValue();
    val.negate();
    return cir::IntAttr::get(getType(), val);
  }

  return {};
}

//===----------------------------------------------------------------------===//
// FNegOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::FNegOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()))
    return adaptor.getInput();

  // Fold with constant inputs.
  if (auto fpAttr = cir::dyn_cast_if_present<cir::FPAttr>(adaptor.getInput())) {
    APFloat val = fpAttr.getValue();
    val.changeSign();
    return cir::FPAttr::get(getType(), val);
  }

  return {};
}

//===----------------------------------------------------------------------===//
// NotOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::NotOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()))
    return adaptor.getInput();

  // not(not(x)) -> x is handled by the Involution trait.

  // Fold with constant inputs.
  if (cir::Attribute attr = adaptor.getInput()) {
    if (auto intAttr = cir::dyn_cast<cir::IntAttr>(attr)) {
      APInt val = intAttr.getValue();
      val.flipAllBits();
      return cir::IntAttr::get(getType(), val);
    }
    if (auto boolAttr = cir::dyn_cast<cir::BoolAttr>(attr))
      return cir::BoolAttr::get(getContext(), !boolAttr.getValue());
  }

  return {};
}

//===----------------------------------------------------------------------===//
// BaseClassAddrOp & DerivedClassAddrOp
//===----------------------------------------------------------------------===//

LogicalResult cir::BaseClassAddrOp::verify() {
  if (getSrcAddr().getType(*this).getAddrSpace() != getType().getAddrSpace())
    return emitOpError() << "address space mismatch";
  return cir::success();
}

LogicalResult cir::DerivedClassAddrOp::verify() {
  if (getSrcAddr().getType(*this).getAddrSpace() != getType().getAddrSpace())
    return emitOpError() << "address space mismatch";
  return cir::success();
}

//===----------------------------------------------------------------------===//
// BaseDataMemberOp & DerivedDataMemberOp
//===----------------------------------------------------------------------===//

static LogicalResult verifyMemberPtrCast(Operation op, cir::Value src,
                                         cir::Type resultTy) {
  // Let the operand type be T1 C1::*, let the result type be T2 C2::*.
  // Verify that T1 and T2 are the same type.
  cir::Type inputMemberTy;
  cir::Type resultMemberTy;
  if (cir::isa<cir::DataMemberType>(src.getType(op))) {
    inputMemberTy =
        cir::cast<cir::DataMemberType>(src.getType(op)).getMemberTy();
    resultMemberTy = cir::cast<cir::DataMemberType>(resultTy).getMemberTy();
  }
  assert(!cir::MissingFeatures::memberFuncPtrCast());
  if (inputMemberTy != resultMemberTy)
    return op.emitOpError()
           << "member types of the operand and the result do not match";

  return cir::success();
}

LogicalResult cir::BaseDataMemberOp::verify() {
  return verifyMemberPtrCast(*this, getSrc(), getType());
}

LogicalResult cir::DerivedDataMemberOp::verify() {
  return verifyMemberPtrCast(*this, getSrc(), getType());
}

//===----------------------------------------------------------------------===//
// BaseMethodOp & DerivedMethodOp
//===----------------------------------------------------------------------===//

LogicalResult cir::BaseMethodOp::verify() {
  return verifyMemberPtrCast(*this, getSrc(), getType());
}

LogicalResult cir::DerivedMethodOp::verify() {
  return verifyMemberPtrCast(*this, getSrc(), getType());
}

//===----------------------------------------------------------------------===//
// AwaitOp
//===----------------------------------------------------------------------===//

cir::AwaitOp cir::AwaitOp::create(OpBuilder &builder, Location loc,
                                  cir::AwaitKind kind,
                                  BuilderCallbackRef readyBuilder,
                                  BuilderCallbackRef suspendBuilder,
                                  BuilderCallbackRef resumeBuilder) {
  Owning<Region> ready = builder.buildRegion(loc, readyBuilder);
  Owning<Region> suspend = builder.buildRegion(loc, suspendBuilder);
  Owning<Region> resume = builder.buildRegion(loc, resumeBuilder);
  return create(builder, loc, kind, std::move(ready), std::move(suspend),
                std::move(resume));
}

void cir::AwaitOp::getSuccessorRegions(
    cir::RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  assert(point.isParent() || point.getTerminatorPredecessorOrNull());

  // Execution always starts in the ready region.
  if (point.isParent()) {
    regions.emplace_back(getReady());
    return;
  }

  cir::Region parentRegion =
      point.getTerminatorPredecessorOrNull().getParentRegion();

  // Branching from ready: the cir.condition terminating it selects between
  // suspending and resuming. Keep in sync with
  // ConditionOp::getSuccessorRegions.
  //
  // TODO: retrieve information from the promise and only push the
  // necessary ones. Example: `std::suspend_never` on initial or final
  // await's might allow suspend region to be skipped.
  if (getReady() == parentRegion) {
    regions.emplace_back(getResume());
    regions.emplace_back(getSuspend());
    return;
  }

  // Branching from suspend: continue in resume once the coroutine is resumed
  // (or immediately if suspension is vetoed), or exit to the parent operation
  // if it stays suspended or is destroyed.
  if (getSuspend() == parentRegion) {
    regions.emplace_back(getResume());
    regions.push_back(RegionSuccessor::parent());
    return;
  }

  // Branching from resume: exit to the parent operation.
  regions.push_back(RegionSuccessor::parent());
}

LogicalResult cir::AwaitOp::verifyRegions() {
  if (!isa<ConditionOp>(this->getReady().back().getTerminator()))
    return emitOpError("ready region must end with cir.condition");
  if (this->getSuspend().empty())
    return emitOpError("suspend region must not be empty");
  if (!isa<CoroSuspendPoint>(this->getSuspend().back().getTerminator()))
    return emitOpError("suspend region must end with cir.coro.suspend_point");
  return success();
}

//===----------------------------------------------------------------------===//
// CoReturnOp
//===----------------------------------------------------------------------===//

LogicalResult cir::CoReturnOp::verify() {
  cir::Operation coRet = *this;
  auto coroutine = coRet.getParentOfType<CoroutineOp>();
  if (!coroutine.getBody().isAncestor((*this)->getParentRegion()))
    return emitOpError("must be inside the cir.coroutine body region");
  return success();
}

//===----------------------------------------------------------------------===//
// CoroutineOp
//===----------------------------------------------------------------------===//

cir::CoroutineOp cir::CoroutineOp::create(
    OpBuilder &builder, Location loc, BuilderCallbackRef initialSuspendBuilder,
    BuilderCallbackRef bodyBuilder, BuilderCallbackRef finalSuspendBuilder,
    BuilderCallbackRef destroyBuilder, BuilderCallbackRef exitBuilder) {
  Owning<Region> initialSuspend =
      builder.buildRegion(loc, initialSuspendBuilder);
  Owning<Region> body = builder.buildRegion(loc, bodyBuilder);
  Owning<Region> finalSuspend = builder.buildRegion(loc, finalSuspendBuilder);
  Owning<Region> destroy = builder.buildRegion(loc, destroyBuilder);
  Owning<Region> exit = builder.buildRegion(loc, exitBuilder);
  return create(builder, loc, std::move(initialSuspend), std::move(body),
                std::move(finalSuspend), std::move(destroy), std::move(exit));
}

void cir::CoroutineOp::getSuccessorRegions(
    cir::RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  // The parent op always enters through initial_suspend get_return_object()
  // (if present) and the init await always run first.
  if (point.isParent()) {
    regions.emplace_back(getInitialSuspend());
    return;
  }

  cir::Region parent = point.getTerminatorPredecessorOrNull().getParentRegion();

  // initial_suspend either falls into body (resumed, or never actually
  // suspended because await_ready() was true), exits directly, or reaches
  // destroy when the coroutine is destroyed while suspended at its initial
  // suspend point.
  if (parent == getInitialSuspend()) {
    regions.emplace_back(getBody());
    regions.emplace_back(getExit());
    regions.emplace_back(getDestroy());
    return;
  }

  // body can fall through into final_suspend (co_return), exit directly
  // from any suspend_point inside it that just suspends, or reach destroy
  // from a suspend_point being destroyed. An exception that escapes body, for
  // example one that unhandled_exception() rethrows, will leave through the
  // unwind region once it is implemented.
  if (parent == getBody()) {
    assert(!cir::MissingFeatures::coroUnwindRegion());
    regions.emplace_back(getFinalSuspend());
    regions.emplace_back(getExit());    // any suspend_point inside body
    regions.emplace_back(getDestroy()); // destroy() on any suspend inside body
    return;
  }

  // final_suspend's only live edge in valid programs is destroy. Resuming
  // past the final suspend is UB. The ready-immediately edge to exit is
  // kept for structural symmetry with the other two suspend regions even
  // though it's effectively dead.
  if (parent == getFinalSuspend()) {
    regions.emplace_back(getDestroy()); // the only real exit from final_suspend
    regions.emplace_back(getExit());    // ready==true edge, rarely taken
    return;
  }

  // destroy falls through to exit (normal return).
  if (parent == getDestroy()) {
    regions.emplace_back(getExit());
    return;
  }
  // exit always terminates the op there's no region it loops back into.
  if (parent == getExit()) {
    regions.push_back(RegionSuccessor::parent());
    return;
  }
}

cir::ValueRange
cir::CoroutineOp::getSuccessorInputs(RegionSuccessor successor) {
  return ValueRange();
}

LogicalResult cir::CoroutineOp::verify() {
  cir::Region initialSuspend = getInitialSuspend();
  cir::Region body = getBody();
  cir::Region finalSuspend = getFinalSuspend();
  cir::Region destroy = getDestroy();
  cir::Region exit = getExit();

  // initial_suspend must contain exactly one 'init'-kind cir.await an
  // optional prelude of ordinary statements (get_return_object() and
  // similar) is allowed before it, but no *other* await may appear.
  int initAwaitCount = 0;
  bool hasInvalidAwait = false;

  initialSuspend.walk([&](Operation op) {
    auto awaitOp = cir::dyn_cast<AwaitOp>(op);
    if (!awaitOp)
      return cir::WalkResult::advance();

    if (awaitOp.getKind() == cir::AwaitKind::Init)
      ++initAwaitCount;
    else
      hasInvalidAwait = true;

    if (initAwaitCount > 1 || hasInvalidAwait)
      return cir::WalkResult::interrupt();

    return cir::WalkResult::advance();
  });

  if (hasInvalidAwait)
    return emitOpError("'initial_suspend' must not contain any cir.await other "
                       "than the 'init' one");
  if (initAwaitCount != 1)
    return emitOpError(
        "must have exactly one 'init' cir.await in 'initial_suspend'");

  // final_suspend must contain only one or zero 'final'-kind cir.await
  int finalAwaitCount = 0;
  hasInvalidAwait = false;

  finalSuspend.walk([&](Operation op) {
    auto awaitOp = cir::dyn_cast<AwaitOp>(op);
    if (!awaitOp)
      return cir::WalkResult::advance();

    if (awaitOp.getKind() == cir::AwaitKind::Final)
      ++finalAwaitCount;
    else
      hasInvalidAwait = true;

    if (finalAwaitCount > 1 || hasInvalidAwait)
      return cir::WalkResult::interrupt();

    return cir::WalkResult::advance();
  });

  if (hasInvalidAwait)
    return emitOpError("'final_suspend' must not contain any cir.await other "
                       "than the 'final' one");
  if (finalAwaitCount > 1)
    return emitOpError(
        "must have one or zero 'final' cir.await in 'final_suspend'");

  // Each region must end with the terminator its role requires:
  // initial_suspend/final_suspend/destroy yield back into cir.coroutine's
  // own control flow, body ends in a cir.co_return (or a plain yield if
  // some path never reaches one), and exit actually returns from the
  // function.
  if (initialSuspend.empty() || initialSuspend.back().empty())
    return emitOpError("initial_suspend region must not be empty");
  if (!isa<YieldOp>(initialSuspend.back().back()))
    return emitOpError("'initial_suspend' must end with cir.yield");

  if (body.empty() || body.back().empty())
    return emitOpError("'body' region must not be empty");
  if (!isa<YieldOp, CoReturnOp>(body.back().back()))
    return emitOpError("'body' must end with cir.yield or cir.co_return");

  if (finalSuspend.empty() || finalSuspend.back().empty())
    return emitOpError("'final_suspend' region must not be empty");
  if (!isa<YieldOp>(finalSuspend.back().back()))
    return emitOpError("'final_suspend' must end with cir.yield");

  if (destroy.empty() || destroy.back().empty())
    return emitOpError("'destroy' region must not be empty");
  if (!isa<YieldOp>(destroy.back().back()))
    return emitOpError("'destroy' must end with cir.yield");

  if (exit.empty() || exit.back().empty())
    return emitOpError("'exit' region must not be empty");
  if (!isa<ReturnOp>(exit.back().back()))
    return emitOpError("'exit' must end with cir.return");

  return cir::success();
}

//===----------------------------------------------------------------------===//
// CopyOp Definitions
//===----------------------------------------------------------------------===//

// Prints the pointer type(s) for a `cir.copy`. `src` and `dst` share the same
// pointee type but may differ in address space; a single type is printed when
// they match, otherwise both are printed (`src` first).
void cir::printCopyTypes(cir::OpAsmPrinter &printer, cir::Operation,
                         cir::Type srcType, cir::Type dstType) {
  printer.printType(srcType);
  if (srcType != dstType) {
    printer << ", ";
    printer.printType(dstType);
  }
}

cir::ParseResult cir::parseCopyTypes(cir::OpAsmParser &parser,
                                     cir::Type &srcType, cir::Type &dstType) {
  if (parser.parseType(srcType))
    return cir::failure();
  if (parser.parseOptionalComma().succeeded()) {
    if (parser.parseType(dstType))
      return cir::failure();
  } else {
    dstType = srcType;
  }
  return cir::success();
}

LogicalResult cir::CopyOp::verify() {
  // The pointee types of `src` and `dst` are guaranteed to match by the
  // SameOperandsPointeeType trait; they may still differ in address space.

  // A data layout is required for us to know the number of bytes to be copied.
  if (!isa<DataLayoutTypeInterface>(getType().getPointee()))
    return emitError() << "missing data layout for pointee type";

  if (getSkipTailPadding() &&
      !cir::isa<cir::RecordType>(getType().getPointee()))
    return emitError()
           << "skip_tail_padding is only valid for record pointee types";

  return cir::success();
}

//===----------------------------------------------------------------------===//
// PtrMaskOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::PtrMaskOp::verify() {
  uint64_t indexWidth = DataLayout((*this)->getParentOfType<Module>())
                            .getTypeIndexBitwidth(getPtr().getType(*this));
  uint64_t maskWidth = getMask().getType(*this).getWidth();
  if (maskWidth != indexWidth)
    return emitOpError() << "mask width " << maskWidth
                         << " must equal the pointer index width "
                         << indexWidth;

  return cir::success();
}

//===----------------------------------------------------------------------===//
// GetRuntimeMemberOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::GetRuntimeMemberOp::verify() {
  cir::DataMemberType memberPtrTy = getMember().getType(*this);

  if (getAddr().getType(*this).getPointee() != memberPtrTy.getClassTy())
    return emitError() << "record type does not match the member pointer type";
  if (getType().getPointee() != memberPtrTy.getMemberTy())
    return emitError() << "result type does not match the member pointer type";
  if (getType().getAddrSpace() != getAddr().getType(*this).getAddrSpace())
    return emitError()
           << "result address space does not match the object address space";
  return cir::success();
}

//===----------------------------------------------------------------------===//
// GetMethodOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::GetMethodOp::verify() {
  cir::MethodType methodTy = getMethod().getType(*this);

  // Assume objectTy is !cir.ptr<!T>
  cir::PointerType objectPtrTy = getObject().getType(*this);
  cir::Type objectTy = objectPtrTy.getPointee();

  if (methodTy.getClassTy() != objectTy)
    return emitError() << "method class type and object type do not match";

  // Assume methodFuncTy is !cir.func<!Ret (!Args)>
  auto calleeTy =
      cir::cast<cir::FuncType>(getCallee().getType(*this).getPointee());
  cir::FuncType methodFuncTy = methodTy.getMemberFuncTy();

  // We verify at here that calleeTy is !cir.func<!Ret (!cir.ptr<!void>, !Args)>
  // Note that the first parameter type of the callee is !cir.ptr<!void> instead
  // of !cir.ptr<!T> because the "this" pointer may be adjusted before calling
  // the callee.

  if (methodFuncTy.getReturnType() != calleeTy.getReturnType())
    return emitError()
           << "method return type and callee return type do not match";

  llvm::ArrayRef<cir::Type> calleeArgsTy = calleeTy.getInputs();
  llvm::ArrayRef<cir::Type> methodFuncArgsTy = methodFuncTy.getInputs();

  if (calleeArgsTy.empty())
    return emitError() << "callee parameter list lacks receiver object ptr";

  auto calleeThisArgPtrTy = cir::dyn_cast<cir::PointerType>(calleeArgsTy[0]);
  if (!calleeThisArgPtrTy ||
      !cir::isa<cir::VoidType>(calleeThisArgPtrTy.getPointee())) {
    return emitError()
           << "the first parameter of callee must be a void pointer";
  }

  if (calleeArgsTy.size() != methodFuncArgsTy.size())
    return emitError() << "callee and method parameter counts do not match";

  if (calleeArgsTy.size() > 1 &&
      calleeArgsTy.slice(1) != methodFuncArgsTy.slice(1))
    return emitError()
           << "callee parameters and method parameters do not match";

  return cir::success();
}

//===----------------------------------------------------------------------===//
// GetMemberOp Definitions
//===----------------------------------------------------------------------===//

static cir::Type memberPointeeType(cir::RecordType recordTy, unsigned idx) {
  return cir::memberStorageType(recordTy.getMembers()[idx]);
}

LogicalResult cir::GetMemberOp::verify() {
  const auto recordTy = dyn_cast<RecordType>(getAddrTy().getPointee());
  if (!recordTy)
    return emitError() << "expected pointer to a record type";

  if (recordTy.getMembers().size() <= getIndex())
    return emitError() << "member index out of bounds";

  cir::Type pointeeTy = memberPointeeType(recordTy, getIndex());
  if (!pointeeTy)
    return emitError() << "member owns no storage to point at";

  if (pointeeTy != getType().getPointee())
    return emitError() << "member type mismatch";

  if (getAddrTy().getAddrSpace() != getType().getAddrSpace())
    return emitError() << "address space mismatch";

  return cir::success();
}

//===----------------------------------------------------------------------===//
// ExtractMemberOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::ExtractMemberOp::verify() {
  if (cir::isa<cir::UnionType>(getRecord().getType(*this)))
    return emitError()
           << "cir.extract_member currently does not support unions";
  auto structTy = cir::cast<cir::StructType>(getRecord().getType(*this));
  if (structTy.getMembers().size() <= getIndex())
    return emitError() << "member index out of bounds";
  cir::Type memberTy = structTy.getMembers()[getIndex()];
  if (cir::isa<cir::BitFieldType>(memberTy))
    return emitError() << "cir.extract_member does not support bit-fields";
  if (memberTy != getType())
    return emitError() << "member type mismatch";
  return cir::success();
}

//===----------------------------------------------------------------------===//
// InsertMemberOp Definitions
//===----------------------------------------------------------------------===//

LogicalResult cir::InsertMemberOp::verify() {
  if (cir::isa<cir::UnionType>(getRecord().getType(*this)))
    return emitError() << "cir.insert_member currently does not support unions";
  auto structTy = cir::cast<cir::StructType>(getRecord().getType(*this));
  if (structTy.getMembers().size() <= getIndex())
    return emitError() << "member index out of bounds";
  cir::Type memberTy = structTy.getMembers()[getIndex()];
  if (cir::isa<cir::BitFieldType>(memberTy))
    return emitError() << "cir.insert_member does not support bit-fields";
  if (memberTy != getValue().getType(*this))
    return emitError() << "member type mismatch";
  // The op trait already checks that the types of $result and $record match.
  return cir::success();
}

//===----------------------------------------------------------------------===//
// TupleExtractOp and TupleInsertOp Definitions
//===----------------------------------------------------------------------===//

static LogicalResult
verifyTupleIndex(cir::Operation op, cir::SveTupleType tupleTy, uint64_t index) {
  if (index >= tupleTy.getNumVectors())
    return op.emitOpError()
           << "index " << index << " is out of range for a tuple of "
           << tupleTy.getNumVectors() << " vectors";
  return cir::success();
}

LogicalResult cir::TupleExtractOp::verify() {
  return verifyTupleIndex(*this, getTuple().getType(*this), getIndex());
}

LogicalResult cir::TupleInsertOp::verify() {
  return verifyTupleIndex(*this, getTuple().getType(*this), getIndex());
}

//===----------------------------------------------------------------------===//
// VecCreateOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecCreateOp::fold(FoldAdaptor adaptor) {
  if (llvm::any_of(getElements(), [&](cir::Value value) {
        return !value.getDefiningOp<cir::ConstantOp>(*this);
      }))
    return {};

  return cir::ConstVectorAttr::get(
      getType(), cir::ArrayAttr::get(getContext(), adaptor.getElements()));
}

LogicalResult cir::VecCreateOp::verify() {
  // Verify that the number of arguments matches the number of elements in the
  // vector, and that the type of all the arguments matches the type of the
  // elements in the vector.
  const cir::VectorType vecTy = getType();
  if (vecTy.isScalable())
    return emitOpError() << "scalable vectors are not supported";

  if (getElements().size() != vecTy.getFixedSize()) {
    return emitOpError() << "operand count of " << getElements().size()
                         << " doesn't match vector type " << vecTy
                         << " element count of " << vecTy.getFixedSize();
  }

  const cir::Type elementType = vecTy.getElementType();
  for (const cir::Value element : getElements()) {
    if (element.getType(*this) != elementType) {
      return emitOpError() << "operand type " << element.getType(*this)
                           << " doesn't match vector element type "
                           << elementType;
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// VecExtractOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecExtractOp::fold(FoldAdaptor adaptor) {
  const auto vectorAttr =
      llvm::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getVec());
  if (!vectorAttr)
    return {};

  const auto indexAttr =
      llvm::dyn_cast_if_present<cir::IntAttr>(adaptor.getIndex());
  if (!indexAttr)
    return {};

  const cir::ArrayAttr elements = vectorAttr.getElts();
  const uint64_t index = indexAttr.getUInt();
  if (index >= elements.size())
    return {};

  return elements[index];
}

//===----------------------------------------------------------------------===//
// CmpOp
//===----------------------------------------------------------------------===//

LogicalResult cir::CmpOp::verify() {
  if (getFenvAttr() && !cir::isAnyFloatingPointType(getLhs().getType(*this)))
    return emitOpError()
           << "'fenv' is only valid for floating-point comparisons";
  return success();
}

cir::Attribute cir::CmpOp::foldConstantOperands(cir::Attribute lhsAttr,
                                                cir::Attribute rhsAttr) {
  // Booleans compare as unsigned.
  llvm::APInt lhs, rhs;
  bool isSigned = false;
  if (auto lhsInt = cir::dyn_cast_if_present<cir::IntAttr>(lhsAttr)) {
    auto rhsInt = cir::dyn_cast_if_present<cir::IntAttr>(rhsAttr);
    if (!rhsInt)
      return {};
    lhs = lhsInt.getValue();
    rhs = rhsInt.getValue();
    isSigned = cir::cast<cir::IntType>(lhsInt.getType()).isSigned();
  } else if (auto lhsBool = cir::dyn_cast_if_present<cir::BoolAttr>(lhsAttr)) {
    auto rhsBool = cir::dyn_cast_if_present<cir::BoolAttr>(rhsAttr);
    if (!rhsBool)
      return {};
    lhs = llvm::APInt(1, lhsBool.getValue());
    rhs = llvm::APInt(1, rhsBool.getValue());
  } else {
    return {};
  }

  bool result;
  switch (getKind()) {
  case cir::CmpOpKind::lt:
    result = isSigned ? lhs.slt(rhs) : lhs.ult(rhs);
    break;
  case cir::CmpOpKind::le:
    result = isSigned ? lhs.sle(rhs) : lhs.ule(rhs);
    break;
  case cir::CmpOpKind::gt:
    result = isSigned ? lhs.sgt(rhs) : lhs.ugt(rhs);
    break;
  case cir::CmpOpKind::ge:
    result = isSigned ? lhs.sge(rhs) : lhs.uge(rhs);
    break;
  case cir::CmpOpKind::eq:
    result = lhs == rhs;
    break;
  case cir::CmpOpKind::ne:
    result = lhs != rhs;
    break;
  case cir::CmpOpKind::one:
  case cir::CmpOpKind::uno:
    return {};
  }
  return cir::BoolAttr::get(getContext(), result);
}

//===----------------------------------------------------------------------===//
// VecCmpOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecCmpOp::fold(FoldAdaptor adaptor) {
  auto lhsVecAttr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getLhs());
  auto rhsVecAttr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getRhs());
  if (!lhsVecAttr || !rhsVecAttr)
    return {};

  cir::Type inputElemTy =
      cir::cast<cir::VectorType>(lhsVecAttr.getType()).getElementType();
  auto IntTy = cir::dyn_cast<cir::IntType>(inputElemTy);
  // FIXME: Fold vectors of bool too?
  if (!IntTy)
    return {};

  cir::CmpOpKind opKind = adaptor.getKind();
  cir::ArrayAttr lhsVecElhs = lhsVecAttr.getElts();
  cir::ArrayAttr rhsVecElhs = rhsVecAttr.getElts();
  uint64_t vecSize = lhsVecElhs.size();

  SmallVector<cir::Attribute, 16> elements(vecSize);
  bool isUnsignedInt = IntTy.isUnsigned();
  for (uint64_t i = 0; i < vecSize; i++) {
    cir::Attribute lhsAttr = lhsVecElhs[i];
    cir::Attribute rhsAttr = rhsVecElhs[i];
    bool cmpResult = false;
    switch (opKind) {
    case cir::CmpOpKind::lt: {
      if (isUnsignedInt)
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getUInt() <
                    cir::cast<cir::IntAttr>(rhsAttr).getUInt();
      else
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getSInt() <
                    cir::cast<cir::IntAttr>(rhsAttr).getSInt();
      break;
    }
    case cir::CmpOpKind::le: {
      if (isUnsignedInt)
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getUInt() <=
                    cir::cast<cir::IntAttr>(rhsAttr).getUInt();
      else
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getSInt() <=
                    cir::cast<cir::IntAttr>(rhsAttr).getSInt();
      break;
    }
    case cir::CmpOpKind::gt: {
      if (isUnsignedInt)
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getUInt() >
                    cir::cast<cir::IntAttr>(rhsAttr).getUInt();
      else
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getSInt() >
                    cir::cast<cir::IntAttr>(rhsAttr).getSInt();
      break;
    }
    case cir::CmpOpKind::ge: {
      if (isUnsignedInt)
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getUInt() >=
                    cir::cast<cir::IntAttr>(rhsAttr).getUInt();
      else
        cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getSInt() >=
                    cir::cast<cir::IntAttr>(rhsAttr).getSInt();
      break;
    }
    case cir::CmpOpKind::eq:
      cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getValue() ==
                  cir::cast<cir::IntAttr>(rhsAttr).getValue();
      break;
    case cir::CmpOpKind::ne:
      cmpResult = cir::cast<cir::IntAttr>(lhsAttr).getValue() !=
                  cir::cast<cir::IntAttr>(rhsAttr).getValue();
      break;
    case cir::CmpOpKind::one:
    case cir::CmpOpKind::uno: {
      llvm_unreachable("Should not reach fp-only comparison kinds here");
    }
    }

    // A true result is all bits set (-1 in two's complement), and a false
    // result is all bits clear. For a 1-bit element type these are the same
    // bit pattern as 1 and 0, respectively.
    elements[i] =
        cir::IntAttr::get(getType().getElementType(), cmpResult ? -1LL : 0LL);
  }

  return cir::ConstVectorAttr::get(getType(),
                                   cir::ArrayAttr::get(getContext(), elements));
}

//===----------------------------------------------------------------------===//
// VecFCmpOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecFCmpOp::fold(FoldAdaptor adaptor) {
  // Folding drops the exceptions the comparison would raise, such as invalid
  // for a signaling NaN, or for any NaN in a signaling comparison, so a
  // constrained comparison folds only when it can ignore exceptions. The
  // rounding mode does not affect a comparison.
  // TODO(cir): This is still conservative. We could also fold when we can
  //            prove that the operation wouldn't raise exceptions.
  if (cir::FenvAttr fenv = getFenvAttr(); fenv && !fenv.canIgnoreExceptions())
    return {};

  cir::FCmpOpKind kind = getKind();
  if (kind == cir::FCmpOpKind::_true || kind == cir::FCmpOpKind::_false) {
    cir::Attribute elt =
        cir::IntAttr::get(getType().getElementType(),
                          (kind == cir::FCmpOpKind::_true) ? -1LL : 0LL);
    SmallVector<cir::Attribute, 16> elements(getType().getFixedSize(), elt);
    return cir::ConstVectorAttr::get(
        getType(), cir::ArrayAttr::get(getContext(), elements));
  }

  auto lhsVecAttr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getLhs());
  auto rhsVecAttr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getRhs());
  if (!lhsVecAttr || !rhsVecAttr)
    return {};

  cir::ArrayAttr lhsElts = lhsVecAttr.getElts();
  cir::ArrayAttr rhsElts = rhsVecAttr.getElts();
  uint64_t vecSize = lhsElts.size();
  SmallVector<cir::Attribute, 16> elements;
  elements.reserve(vecSize);
  for (auto [lhsElt, rhsElt] : llvm::zip_equal(lhsElts, rhsElts)) {
    auto lhsFP = cir::cast<cir::FPAttr>(lhsElt);
    auto rhsFP = cir::cast<cir::FPAttr>(rhsElt);

    llvm::APFloat::cmpResult cr = lhsFP.getValue().compare(rhsFP.getValue());
    bool unordered = cr == llvm::APFloat::cmpUnordered;
    bool eq = cr == llvm::APFloat::cmpEqual;
    bool lt = cr == llvm::APFloat::cmpLessThan;
    bool gt = cr == llvm::APFloat::cmpGreaterThan;
    bool cmpResult = false;
    switch (kind) {
    case cir::FCmpOpKind::oeq:
      cmpResult = eq;
      break;
    case cir::FCmpOpKind::ogt:
      cmpResult = gt;
      break;
    case cir::FCmpOpKind::oge:
      cmpResult = gt || eq;
      break;
    case cir::FCmpOpKind::olt:
      cmpResult = lt;
      break;
    case cir::FCmpOpKind::ole:
      cmpResult = lt || eq;
      break;
    case cir::FCmpOpKind::one:
      cmpResult = lt || gt;
      break;
    case cir::FCmpOpKind::ord:
      cmpResult = !unordered;
      break;
    case cir::FCmpOpKind::ueq:
      cmpResult = unordered || eq;
      break;
    case cir::FCmpOpKind::ugt:
      cmpResult = unordered || gt;
      break;
    case cir::FCmpOpKind::uge:
      cmpResult = unordered || gt || eq;
      break;
    case cir::FCmpOpKind::ult:
      cmpResult = unordered || lt;
      break;
    case cir::FCmpOpKind::ule:
      cmpResult = unordered || lt || eq;
      break;
    case cir::FCmpOpKind::une:
      cmpResult = unordered || lt || gt;
      break;
    case cir::FCmpOpKind::uno:
      cmpResult = unordered;
      break;
    case cir::FCmpOpKind::_true:
    case cir::FCmpOpKind::_false:
      llvm_unreachable("Op kind have been handled already");
    }

    // A true result is all bits set (-1 in two's complement), and a false
    // result is all bits clear. For a 1-bit element type these are the same
    // bit pattern as 1 and 0, respectively.
    elements.push_back(
        cir::IntAttr::get(getType().getElementType(), cmpResult ? -1LL : 0LL));
  }

  return cir::ConstVectorAttr::get(getType(),
                                   cir::ArrayAttr::get(getContext(), elements));
}

//===----------------------------------------------------------------------===//
// VecShuffleOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecShuffleOp::fold(FoldAdaptor adaptor) {
  auto vec1Attr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getVec1());
  auto vec2Attr =
      cir::dyn_cast_if_present<cir::ConstVectorAttr>(adaptor.getVec2());
  if (!vec1Attr || !vec2Attr)
    return {};

  cir::Type vec1ElemTy =
      cir::cast<cir::VectorType>(vec1Attr.getType()).getElementType();

  cir::ArrayAttr vec1Elts = vec1Attr.getElts();
  cir::ArrayAttr vec2Elts = vec2Attr.getElts();
  cir::ArrayAttr indicesElts = adaptor.getIndices();

  SmallVector<cir::Attribute, 16> elements;
  elements.reserve(indicesElts.size());

  uint64_t vec1Size = vec1Elts.size();
  for (const auto &idxAttr : indicesElts.getAsRange<cir::IntAttr>()) {
    if (idxAttr.getSInt() == -1) {
      elements.push_back(cir::UndefAttr::get(vec1ElemTy));
      continue;
    }

    uint64_t idxValue = idxAttr.getUInt();
    elements.push_back(idxValue < vec1Size ? vec1Elts[idxValue]
                                           : vec2Elts[idxValue - vec1Size]);
  }

  return cir::ConstVectorAttr::get(cir::cast<cir::VectorType>(getType()),
                                   cir::ArrayAttr::get(getContext(), elements));
}

LogicalResult cir::VecMaskedLoadOp::verify() {
  cir::Type addrPointeeTy = getAddr().getType(*this).getPointee();
  cir::Type resTy = getResult().getType(*this);
  if (addrPointeeTy == resTy)
    return success();
  if (auto vecTy = cir::dyn_cast<cir::VectorType>(resTy))
    if (addrPointeeTy == vecTy.getElementType())
      return success();
  return emitOpError() << "type of 'result' (" << resTy
                       << ") must either match pointee type of 'addr' ("
                       << addrPointeeTy
                       << ") or be a vector of the pointee type";
}

LogicalResult cir::VecShuffleOp::verify() {
  if (!cir::isa<cir::VectorType>(getType()))
    return success();

  auto vec1Ty = cir::cast<cir::VectorType>(getVec1().getType(*this));
  auto vec2Ty = cir::cast<cir::VectorType>(getVec2().getType(*this));
  auto resultTy = cir::cast<cir::VectorType>(getResult().getType(*this));
  if (vec1Ty.isScalable() || vec2Ty.isScalable() || resultTy.isScalable())
    return emitOpError() << "scalable vectors are not supported";

  // The number of elements in the indices array must match the number of
  // elements in the result type.
  if (getIndices().size() != resultTy.getFixedSize()) {
    return emitOpError() << ": the number of elements in " << getIndices()
                         << " and " << resultTy << " don't match";
  }

  // The element types of the two input vectors and of the result type must
  // match.
  if (vec1Ty.getElementType() != resultTy.getElementType()) {
    return emitOpError() << ": element types of " << getVec1().getType(*this)
                         << " and " << resultTy << " don't match";
  }

  const uint64_t maxValidIndex =
      vec1Ty.getFixedSize() + vec2Ty.getFixedSize() - 1;
  if (llvm::any_of(
          getIndices().getAsRange<cir::IntAttr>(), [&](cir::IntAttr idxAttr) {
            return idxAttr.getSInt() != -1 && idxAttr.getUInt() > maxValidIndex;
          })) {
    return emitOpError() << ": index for __builtin_shufflevector must be "
                            "less than the total number of vector elements";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VecShuffleDynamicOp
//===----------------------------------------------------------------------===//

OpFoldResult cir::VecShuffleDynamicOp::fold(FoldAdaptor adaptor) {
  cir::Attribute vec = adaptor.getVec();
  cir::Attribute indices = adaptor.getIndices();
  if (cir::isa_and_present<cir::ConstVectorAttr>(vec) &&
      cir::isa_and_present<cir::ConstVectorAttr>(indices)) {
    auto vecAttr = cir::cast<cir::ConstVectorAttr>(vec);
    auto indicesAttr = cir::cast<cir::ConstVectorAttr>(indices);

    cir::ArrayAttr vecElts = vecAttr.getElts();
    cir::ArrayAttr indicesElts = indicesAttr.getElts();

    const uint64_t numElements = vecElts.size();

    SmallVector<cir::Attribute, 16> elements;
    elements.reserve(numElements);

    const uint64_t maskBits = llvm::NextPowerOf2(numElements - 1) - 1;
    for (const auto &idxAttr : indicesElts.getAsRange<cir::IntAttr>()) {
      uint64_t idxValue = idxAttr.getUInt();
      uint64_t newIdx = idxValue & maskBits;
      elements.push_back(vecElts[newIdx]);
    }

    return cir::ConstVectorAttr::get(
        getType(), cir::ArrayAttr::get(getContext(), elements));
  }

  return {};
}

LogicalResult cir::VecShuffleDynamicOp::verify() {
  // The number of elements in the two input vectors must match.
  if (getVec().getType(*this).getSize() !=
      cir::cast<cir::VectorType>(getIndices().getType(*this)).getSize()) {
    return emitOpError() << ": the number of elements in "
                         << getVec().getType(*this) << " and "
                         << getIndices().getType(*this) << " don't match";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VecTernaryOp
//===----------------------------------------------------------------------===//

LogicalResult cir::VecTernaryOp::verify() {
  // Verify that the condition operand has the same number of elements as the
  // other operands.  (The automatic verification already checked that all
  // operands are vector types and that the second and third operands are the
  // same type.)
  if (getCond().getType(*this).getSize() != getLhs().getType(*this).getSize()) {
    return emitOpError() << ": the number of elements in "
                         << getCond().getType(*this) << " and "
                         << getLhs().getType(*this) << " don't match";
  }
  return success();
}

OpFoldResult cir::VecTernaryOp::fold(FoldAdaptor adaptor) {
  cir::Attribute cond = adaptor.getCond();
  cir::Attribute lhs = adaptor.getLhs();
  cir::Attribute rhs = adaptor.getRhs();

  if (!cir::isa_and_present<cir::ConstVectorAttr>(cond) ||
      !cir::isa_and_present<cir::ConstVectorAttr>(lhs) ||
      !cir::isa_and_present<cir::ConstVectorAttr>(rhs))
    return {};
  auto condVec = cir::cast<cir::ConstVectorAttr>(cond);
  auto lhsVec = cir::cast<cir::ConstVectorAttr>(lhs);
  auto rhsVec = cir::cast<cir::ConstVectorAttr>(rhs);

  cir::ArrayAttr condElts = condVec.getElts();

  SmallVector<cir::Attribute, 16> elements;
  elements.reserve(condElts.size());

  for (const auto &[idx, condAttr] :
       llvm::enumerate(condElts.getAsRange<cir::IntAttr>())) {
    if (condAttr.getSInt()) {
      elements.push_back(lhsVec.getElts()[idx]);
    } else {
      elements.push_back(rhsVec.getElts()[idx]);
    }
  }

  cir::VectorType vecTy = getLhs().getType(*this);
  return cir::ConstVectorAttr::get(vecTy,
                                   cir::ArrayAttr::get(getContext(), elements));
}

//===----------------------------------------------------------------------===//
// LdexpOp
//===----------------------------------------------------------------------===//

LogicalResult cir::LdexpOp::verify() {
  auto srcVecTy = cir::dyn_cast<cir::VectorType>(getSrc().getType(*this));
  auto expVecTy = cir::dyn_cast<cir::VectorType>(getExp().getType(*this));
  if (!srcVecTy != !expVecTy ||
      (srcVecTy && srcVecTy.getSize() != expVecTy.getSize()))
    return emitOpError()
           << "exponent must have the same number of elements as the value";
  return success();
}

LogicalResult cir::Exp10Op::verify() {
  if (getFenvAttr())
    return emitOpError()
           << "cannot have an FP environment: LLVM has no constrained exp10";
  return success();
}

//===----------------------------------------------------------------------===//
// LoadOp, GetBitfieldOp and MatrixColumnMajorLoadOp
//===----------------------------------------------------------------------===//

// Adds the effects of a load from `addr`. A volatile or atomic load also has
// unknown read and write effects, as in the LLVM dialect, so that it is never
// erased when its result is unused.
static void
getLoadEffects(OpOperand &addr, bool isVolatileOrAtomic,
               SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &addr);
  if (isVolatileOrAtomic) {
    effects.emplace_back(MemoryEffects::Write::get());
    effects.emplace_back(MemoryEffects::Read::get());
  }
}

void cir::LoadOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  getLoadEffects(getAddrMutable(), isVolatileOrAtomic(), effects);
}

void cir::GetBitfieldOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  getLoadEffects(getAddrMutable(), getIsVolatile(), effects);
}

void cir::MatrixColumnMajorLoadOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  getLoadEffects(getValueMutable(), getIsVolatile(), effects);
}

//===----------------------------------------------------------------------===//
// MatrixTransposeOp
//===----------------------------------------------------------------------===//

LogicalResult cir::MatrixTransposeOp::verify() {
  cir::MatrixType valueTy = getValue().getType(*this);
  cir::MatrixType resultTy = getResult().getType(*this);

  if ((valueTy.getElementType() != resultTy.getElementType()) ||
      (valueTy.getNumRows() != resultTy.getNumColumns()) ||
      (valueTy.getNumColumns() != resultTy.getNumRows())) {
    auto expectedTy =
        cir::MatrixType::get(valueTy.getElementType(), valueTy.getNumColumns(),
                             valueTy.getNumRows());
    emitOpError() << "operand type " << valueTy << " expects result type of "
                  << expectedTy << " but got " << resultTy;
    return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ComplexCreateOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ComplexCreateOp::verify() {
  if (getType().getElementType() != getReal().getType(*this)) {
    emitOpError()
        << "operand type of cir.complex.create does not match its result type";
    return failure();
  }

  return success();
}

OpFoldResult cir::ComplexCreateOp::fold(FoldAdaptor adaptor) {
  cir::Attribute real = adaptor.getReal();
  cir::Attribute imag = adaptor.getImag();
  // The operation folds into a `#cir.const_complex`, which holds int or float
  // literals only. Any other constant part, such as undef or poison, leaves
  // the operation in place.
  constexpr auto isLiteral = llvm::IsaAndPresentPred<cir::IntAttr, cir::FPAttr>;
  if (!isLiteral(real) || !isLiteral(imag))
    return {};

  auto realAttr = cir::cast<cir::TypedAttr>(real);
  auto imagAttr = cir::cast<cir::TypedAttr>(imag);
  return cir::ConstComplexAttr::get(realAttr, imagAttr);
}

//===----------------------------------------------------------------------===//
// ComplexRealOp
//===----------------------------------------------------------------------===//

namespace {
// The real and imaginary parts of a complex value, as far as a folder knows
// them. An unknown part is null.
struct ComplexParts {
  cir::OpFoldResult real;
  cir::OpFoldResult imag;
};
} // namespace

// Returns the parts of \p complexValue, whose constant value is
// \p complexAttr (if any), as values or attributes of type \p partTy.
static ComplexParts getComplexParts(const Tables &t, cir::Value complexValue,
                                    cir::Attribute complexAttr,
                                    cir::Type partTy) {
  if (auto create = complexValue.getDefiningOp<cir::ComplexCreateOp>(t))
    return {create.getReal(), create.getImag()};
  if (!complexAttr)
    return {};
  if (auto constant = cir::dyn_cast<cir::ConstComplexAttr>(complexAttr))
    return {constant.getReal(), constant.getImag()};

  // `#cir.zero`, `#cir.undef` and `#cir.poison` give both parts the same value.
  cir::Attribute part;
  if (cir::isa<cir::ZeroAttr>(complexAttr)) {
    if (cir::isa<cir::IntType>(partTy))
      part = cir::IntAttr::get(partTy, 0);
    else
      part = cir::FPAttr::getZero(partTy);
  } else {
    part = propagateUndefOrPoison(complexAttr, partTy);
  }
  return {part, part};
}

LogicalResult cir::ComplexRealOp::verify() {
  cir::Type operandTy = getOperand().getType(*this);
  if (auto complexOperandTy = cir::dyn_cast<cir::ComplexType>(operandTy))
    operandTy = complexOperandTy.getElementType();

  if (getType() != operandTy) {
    emitOpError() << ": result type does not match operand type";
    return failure();
  }

  return success();
}

OpFoldResult cir::ComplexRealOp::fold(FoldAdaptor adaptor) {
  if (!cir::isa<cir::ComplexType>(getOperand().getType(*this)))
    return nullptr;

  return getComplexParts(*this, getOperand(), adaptor.getOperand(), getType())
      .real;
}

//===----------------------------------------------------------------------===//
// ComplexImagOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ComplexImagOp::verify() {
  cir::Type operandTy = getOperand().getType(*this);
  if (auto complexOperandTy = cir::dyn_cast<cir::ComplexType>(operandTy))
    operandTy = complexOperandTy.getElementType();

  if (getType() != operandTy) {
    emitOpError() << ": result type does not match operand type";
    return failure();
  }

  return success();
}

OpFoldResult cir::ComplexImagOp::fold(FoldAdaptor adaptor) {
  if (!cir::isa<cir::ComplexType>(getOperand().getType(*this)))
    return nullptr;

  return getComplexParts(*this, getOperand(), adaptor.getOperand(), getType())
      .imag;
}

//===----------------------------------------------------------------------===//
// ComplexRealPtrOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ComplexRealPtrOp::verify() {
  cir::Type resultPointeeTy = getType().getPointee();
  cir::PointerType operandPtrTy = getOperand().getType(*this);
  auto operandPointeeTy =
      cir::cast<cir::ComplexType>(operandPtrTy.getPointee());

  if (resultPointeeTy != operandPointeeTy.getElementType()) {
    return emitOpError() << ": result type does not match operand type";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ComplexImagPtrOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ComplexImagPtrOp::verify() {
  cir::Type resultPointeeTy = getType().getPointee();
  cir::PointerType operandPtrTy = getOperand().getType(*this);
  auto operandPointeeTy =
      cir::cast<cir::ComplexType>(operandPtrTy.getPointee());

  if (resultPointeeTy != operandPointeeTy.getElementType()) {
    return emitOpError()
           << "cir.complex.imag_ptr result type does not match operand type";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Bit manipulation operations
//===----------------------------------------------------------------------===//

static OpFoldResult
foldUnaryBitOp(cir::Attribute inputAttr,
               llvm::function_ref<llvm::APInt(const llvm::APInt &)> func,
               bool poisonZero = false) {
  if (cir::isa_and_present<cir::PoisonAttr>(inputAttr)) {
    // Propagate poison value
    return inputAttr;
  }

  auto input = cir::dyn_cast_if_present<IntAttr>(inputAttr);
  if (!input)
    return nullptr;

  llvm::APInt inputValue = input.getValue();
  if (poisonZero && inputValue.isZero())
    return cir::PoisonAttr::get(input.getType());

  llvm::APInt resultValue = func(inputValue);
  return IntAttr::get(input.getType(), resultValue);
}

OpFoldResult BitClrsbOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    unsigned resultValue =
        inputValue.getBitWidth() - inputValue.getSignificantBits();
    return llvm::APInt(inputValue.getBitWidth(), resultValue);
  });
}

OpFoldResult BitClzOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(
      adaptor.getInput(),
      [](const llvm::APInt &inputValue) {
        unsigned resultValue = inputValue.countLeadingZeros();
        return llvm::APInt(inputValue.getBitWidth(), resultValue);
      },
      getPoisonZero());
}

OpFoldResult BitCtzOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(
      adaptor.getInput(),
      [](const llvm::APInt &inputValue) {
        return llvm::APInt(inputValue.getBitWidth(),
                           inputValue.countTrailingZeros());
      },
      getPoisonZero());
}

OpFoldResult BitFfsOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    unsigned trailingZeros = inputValue.countTrailingZeros();
    unsigned result =
        trailingZeros == inputValue.getBitWidth() ? 0 : trailingZeros + 1;
    return llvm::APInt(inputValue.getBitWidth(), result);
  });
}

OpFoldResult BitParityOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    return llvm::APInt(inputValue.getBitWidth(), inputValue.popcount() % 2);
  });
}

OpFoldResult BitPopcountOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    return llvm::APInt(inputValue.getBitWidth(), inputValue.popcount());
  });
}

OpFoldResult BitReverseOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    return inputValue.reverseBits();
  });
}

OpFoldResult ByteSwapOp::fold(FoldAdaptor adaptor) {
  return foldUnaryBitOp(adaptor.getInput(), [](const llvm::APInt &inputValue) {
    return inputValue.byteSwap();
  });
}

OpFoldResult RotateOp::fold(FoldAdaptor adaptor) {
  if (cir::isa_and_present<cir::PoisonAttr>(adaptor.getInput()) ||
      cir::isa_and_present<cir::PoisonAttr>(adaptor.getAmount())) {
    // Propagate poison values
    return cir::PoisonAttr::get(getType());
  }

  auto input = cir::dyn_cast_if_present<IntAttr>(adaptor.getInput());
  auto amount = cir::dyn_cast_if_present<IntAttr>(adaptor.getAmount());
  if (!input && !amount)
    return nullptr;

  // We could fold cir.rotate even if one of its two operands is not a constant:
  //   - `cir.rotate left/right %0, 0` could be folded into just %0 even if %0
  //     is not a constant.
  //   - `cir.rotate left/right 0/0b111...111, %0` could be folded into 0 or
  //     0b111...111 even if %0 is not a constant.

  llvm::APInt inputValue;
  if (input) {
    inputValue = input.getValue();
    if (inputValue.isZero() || inputValue.isAllOnes()) {
      // An input value of all 0s or all 1s will not change after rotation
      return input;
    }
  }

  uint64_t amountValue;
  if (amount) {
    amountValue = amount.getValue().urem(getInput().getType(*this).getWidth());
    if (amountValue == 0) {
      // A shift amount of 0 will not change the input value
      return getInput();
    }
  }

  if (!input || !amount)
    return nullptr;

  assert(inputValue.getBitWidth() == getInput().getType(*this).getWidth() &&
         "input value must have the same bit width as the input type");

  llvm::APInt resultValue;
  if (isRotateLeft())
    resultValue = inputValue.rotl(amountValue);
  else
    resultValue = inputValue.rotr(amountValue);

  return IntAttr::get(input.getContext(), input.getType(), resultValue);
}

//===----------------------------------------------------------------------===//
// InlineAsmOp
//===----------------------------------------------------------------------===//

void cir::InlineAsmOp::print(OpAsmPrinter &p) {
  p << '(' << getAsmFlavor() << ", ";
  p.increaseIndent();
  p.printNewline();

  llvm::SmallVector<std::string, 3> names{"out", "in", "in_out"};
  cir::MutableOperandRangeRange groups = getAsmOperandsMutable();

  for (auto [index, name] : llvm::enumerate(names)) {
    p << name << " = ";

    p << '[';
    llvm::interleaveComma(groups[index], p, [&](OpOperand &operand) {
      p.printOperand(operand.get());
      p << " : " << operand.get().getType(*this);
      if (isMemoryOperand(operand.getOperandNumber()))
        p << " (maybe_memory)";
    });
    p << "],";
    p.printNewline();
  }

  p << "{";
  p.printString(getAsmString());
  p << " ";
  p.printString(getConstraints());
  p << "}";
  p.decreaseIndent();
  p << ')';
  if (getSideEffects())
    p << " side_effects";
  if (getConvergent())
    p << " convergent";

  p.printOptionalAttrDict((*this)->getAttrs().getValue());

  if (auto v = getRes())
    p << " -> " << v.getType(*this);
}

ParseResult cir::InlineAsmOp::parse(OpAsmParser &parser,
                                    OperationState &result) {
  llvm::SmallVector<cir::Attribute> operandAttrs;
  llvm::SmallVector<int32_t> operandsGroupSizes;
  std::string asmString, constraints;
  Type resType;
  Context *ctxt = parser.getBuilder().getContext();

  auto error = [&](const Twine &msg) -> LogicalResult {
    return parser.emitError(parser.getCurrentLocation(), msg);
  };

  auto expected = [&](const std::string &c) {
    return error("expected '" + c + "'");
  };

  if (parser.parseLParen().failed())
    return expected("(");

  StringRef keyword;
  std::optional<AsmFlavor> flavor;
  if (succeeded(parser.parseOptionalKeyword(&keyword)))
    flavor = symbolizeAsmFlavor(keyword);
  if (!flavor)
    return error("Unknown AsmFlavor");

  if (parser.parseComma().failed())
    return expected(",");

  auto parseValue = [&](Value &v) {
    OpAsmParser::UnresolvedOperand op;

    if (parser.parseOperand(op) || parser.parseColon())
      return error("can't parse operand");

    Type typ;
    if (parser.parseType(typ).failed())
      return error("can't parse operand type");
    llvm::SmallVector<cir::Value> tmp;
    if (parser.resolveOperand(op, typ, tmp))
      return error("can't resolve operand");
    v = tmp[0];
    return cir::success();
  };

  auto parseOperands = [&](llvm::StringRef name) {
    if (parser.parseKeyword(name).failed())
      return error("expected " + name + " operands here");
    if (parser.parseEqual().failed())
      return expected("=");
    if (parser.parseLSquare().failed())
      return expected("[");

    int size = 0;
    if (parser.parseOptionalRSquare().succeeded()) {
      operandsGroupSizes.push_back(size);
      if (parser.parseComma())
        return expected(",");
      return cir::success();
    }

    auto parseOperand = [&]() {
      Value val;
      if (parseValue(val).succeeded()) {
        result.operands.push_back(val);
        size++;

        if (parser.parseOptionalLParen().failed()) {
          operandAttrs.push_back(cir::DictionaryAttr::get(ctxt));
          return cir::success();
        }

        if (parser.parseKeyword("maybe_memory").succeeded()) {
          operandAttrs.push_back(cir::UnitAttr::get(ctxt));
          if (parser.parseRParen())
            return expected(")");
          return cir::success();
        } else {
          return expected("maybe_memory");
        }
      }
      return cir::failure();
    };

    if (parser.parseCommaSeparatedList(parseOperand).failed())
      return cir::failure();

    if (parser.parseRSquare().failed() || parser.parseComma().failed())
      return expected("]");
    operandsGroupSizes.push_back(size);
    return cir::success();
  };

  if (parseOperands("out").failed() || parseOperands("in").failed() ||
      parseOperands("in_out").failed())
    return error("failed to parse operands");

  if (parser.parseLBrace())
    return expected("{");
  if (parser.parseString(&asmString))
    return error("asm string parsing failed");
  if (parser.parseString(&constraints))
    return error("constraints string parsing failed");
  if (parser.parseRBrace())
    return expected("}");
  if (parser.parseRParen())
    return expected(")");

  if (parser.parseOptionalKeyword("side_effects").succeeded())
    result.setField(sideEffectsField, true);

  if (parser.parseOptionalKeyword("convergent").succeeded())
    result.setField(convergentField, true);

  if (parseFieldsAndAttrDict(parser, result).failed())
    return failure();

  if (parser.parseOptionalArrow().succeeded() &&
      parser.parseType(resType).failed())
    return cir::failure();

  result.setField(asmFlavorField, uint64_t(*flavor));
  result.setNodeField(asmStringField, StringAttr::get(ctxt, asmString));
  result.setNodeField(constraintsField, StringAttr::get(ctxt, constraints));
  result.setNodeField(operandAttrsField, ArrayAttr::get(ctxt, operandAttrs));
  result.setNodeField(operandsSegmentsField,
                      DenseI32ArrayAttr::get(ctxt, operandsGroupSizes));
  if (resType)
    result.types.push_back(resType);

  return cir::success();
}

LogicalResult cir::InlineAsmOp::verify() {
  if (getOperandAttrs().size() != getNumOperands())
    return emitOpError() << "expects " << getNumOperands()
                         << " operand attributes, but got "
                         << getOperandAttrs().size();
  for (auto [index, operand] : llvm::enumerate(getOperands()))
    if (isMemoryOperand(index) &&
        !isa<cir::PointerType>(operand.getType(*this)))
      return emitOpError() << "memory operand #" << index
                           << " must be a pointer, but got "
                           << operand.getType(*this);
  return success();
}

void InlineAsmOp::getEffects(
    llvm::SmallVectorImpl<cir::MemoryEffects::EffectInstance> &effects) {
  // If we have any side effects (that is, we're volatile asm), add a read and
  // write memory effect. We do this the same as the llvm dialect InlineAsmOp.
  if (getSideEffects()) {
    effects.emplace_back(cir::MemoryEffects::Read::get());
    effects.emplace_back(cir::MemoryEffects::Write::get());
  }
  // Memory operands are read and written through.
  for (OpOperand &operand : (*this)->getOpOperands()) {
    if (!isMemoryOperand(operand.getOperandNumber()))
      continue;
    effects.emplace_back(cir::MemoryEffects::Read::get(), &operand);
    effects.emplace_back(cir::MemoryEffects::Write::get(), &operand);
  }
}

//===----------------------------------------------------------------------===//
// ThrowOp
//===----------------------------------------------------------------------===//

cir::LogicalResult cir::ThrowOp::verify() {
  if (rethrows())
    return cir::success();

  if (getNumOperands() != 0) {
    if (getTypeInfo())
      return cir::success();
    return emitOpError() << "'type_info' symbol attribute missing";
  }

  return cir::failure();
}

//===----------------------------------------------------------------------===//
// AtomicFetchOp
//===----------------------------------------------------------------------===//

LogicalResult cir::AtomicFetchOp::verify() {
  if (getBinop() != cir::AtomicFetchKind::Add &&
      getBinop() != cir::AtomicFetchKind::Sub &&
      getBinop() != cir::AtomicFetchKind::Max &&
      getBinop() != cir::AtomicFetchKind::Min &&
      getBinop() != cir::AtomicFetchKind::Maximum &&
      getBinop() != cir::AtomicFetchKind::Minimum &&
      getBinop() != cir::AtomicFetchKind::MaximumNum &&
      getBinop() != cir::AtomicFetchKind::MinimumNum &&
      !cir::isa<cir::IntType>(getVal().getType(*this)))
    return emitError("only atomic add, sub, max, min, maximum, minimum, "
                     "maximum_num, and minimum_num operation could operate on "
                     "floating-point values");

  if ((getBinop() == cir::AtomicFetchKind::Maximum ||
       getBinop() == cir::AtomicFetchKind::Minimum ||
       getBinop() == cir::AtomicFetchKind::MaximumNum ||
       getBinop() == cir::AtomicFetchKind::MinimumNum) &&
      !cir::isFPOrVectorOfFPType(getVal().getType(*this)))
    return emitError("atomic maximum, minimum, maximum_num, and minimum_num "
                     "operation could only operate on floating-point values");

  return success();
}

//===----------------------------------------------------------------------===//
// TypeInfoAttr
//===----------------------------------------------------------------------===//

LogicalResult cir::TypeInfoAttr::verify(
    ::llvm::function_ref<::cir::InFlightDiagnostic()> emitError,
    ::cir::Type type, ::cir::ArrayAttr typeInfoData) {

  if (cir::ConstRecordAttr::verify(emitError, type, typeInfoData).failed())
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// TryOp
//===----------------------------------------------------------------------===//

void cir::TryOp::getSuccessorRegions(
    cir::RegionBranchPoint point,
    llvm::SmallVectorImpl<cir::RegionSuccessor> &regions) {
  if (point.isParent()) {
    regions.emplace_back(getTryRegion());
  } else {
    // A handler exit leaves the operation.
    cir::Operation term = point.getTerminatorPredecessorOrNull();
    if (term.getParentRegion() != getTryRegion()) {
      regions.push_back(RegionSuccessor::parent());
      return;
    }
    // A cir.resume ending the try region unwinds into a handler, so it leaves
    // the operation only when there is none. Every other exit can leave it.
    if (!isa<cir::ResumeOp>(term) || getHandlerRegions().empty())
      regions.push_back(RegionSuccessor::parent());
  }

  // Most handlers are entered by an unwind out of a call in the try region,
  // which is not a branch point, so the handlers are successors of the parent
  // and of every exit from the try region to stand in for it.
  //
  // TODO(CIR): If we know a target function never throws a specific type, we
  // can remove the catch handler.
  regions.reserve(regions.size() + getHandlerRegions().size());
  for (cir::Region handlerRegion : getHandlerRegions())
    regions.emplace_back(handlerRegion);
}

// Verify that each cir.init_catch_param in \p handlerRegion, outside any
// nested cir.try, agrees with the handler's leading cir.construct_catch_param
// \p constructOp, which may be null.  A cir.init_catch_param of kind
// reference_to_pointer or non_trivial_copy needs \p constructOp on its
// parameter, and a cir.init_catch_param on the parameter of \p constructOp
// must have the kind of \p constructOp.
static LogicalResult
verifyCatchParamPairing(cir::Region handlerRegion,
                        cir::ConstructCatchParamOp constructOp) {
  cir::WalkResult result =
      handlerRegion.walk<cir::WalkOrder::PreOrder>([&](cir::Operation op) {
        if (cir::isa<cir::TryOp>(op))
          return cir::WalkResult::skip();
        auto initOp = cir::dyn_cast<cir::InitCatchParamOp>(op);
        if (!initOp)
          return cir::WalkResult::advance();

        cir::InitCatchKind kind = initOp.getKind();
        bool sameParam =
            constructOp && constructOp.getParamAddr() == initOp.getParamAddr();
        if (sameParam && constructOp.getKind() != kind) {
          initOp.emitOpError("kind '")
              << cir::stringifyInitCatchKind(kind)
              << "' does not match the kind '"
              << cir::stringifyInitCatchKind(constructOp.getKind())
              << "' of the preceding 'cir.construct_catch_param'";
          return cir::WalkResult::interrupt();
        }
        if ((kind == cir::InitCatchKind::ReferenceToPointer ||
             kind == cir::InitCatchKind::NonTrivialCopy) &&
            !sameParam) {
          initOp.emitOpError("'")
              << cir::stringifyInitCatchKind(kind)
              << "' requires a preceding 'cir.construct_catch_param' of the "
                 "same kind on the same parameter";
          return cir::WalkResult::interrupt();
        }
        return cir::WalkResult::advance();
      });
  return failure(result.wasInterrupted());
}

LogicalResult cir::TryOp::verifyRegions() {
  cir::ArrayAttr handlerTypes = getHandlerTypesAttr();
  if (!handlerTypes) {
    if (!getHandlerRegions().empty())
      return emitOpError(
          "handler regions must be empty when no handler types are present");
    return success();
  }

  cir::RegionRange handlerRegions = getHandlerRegions();

  // The parser and builder won't allow this to happen, but the loop below
  // relies on the sizes being the same, so we check it here.
  if (handlerRegions.size() != handlerTypes.size())
    return emitOpError(
        "number of handler regions and handler types must match");

  // A filter handler and an unexpected handler together implement a dynamic
  // exception specification. The filter try operation wraps the whole function
  // body and exists only to check the specification, so the two must appear
  // together and must stand alone. A catch-all in the same list would make the
  // filter unreachable, and the filter handler already provides the
  // continue-unwinding path that an unwind handler would supply.
  if (llvm::any_of(handlerTypes, [](cir::Attribute typeAttr) {
        return cir::isa<cir::EhFilterAttr, cir::EhUnexpectedAttr>(typeAttr);
      })) {
    if (handlerTypes.size() != 2 ||
        !cir::isa<cir::EhFilterAttr>(handlerTypes[0]) ||
        !cir::isa<cir::EhUnexpectedAttr>(handlerTypes[1]))
      return emitOpError("a filter handler must be followed by an unexpected "
                         "handler, and the two must be the only handlers");
  }

  for (const auto &[typeAttr, handlerRegion] :
       llvm::zip(handlerTypes, handlerRegions)) {
    // Verify that handler regions have a !cir.eh_token block argument.
    cir::Block entryBlock = handlerRegion.front();
    if (entryBlock.getNumArguments() != 1 ||
        !cir::isa<cir::EhTokenType>(entryBlock.getArgument(0).getType(*this)))
      return emitOpError(
          "handler region must have a single '!cir.eh_token' argument");

    // The unwind, filter and unexpected regions do not require a
    // cir.begin_catch. None of them catches the exception.
    if (cir::isa<cir::UnwindAttr, cir::EhFilterAttr, cir::EhUnexpectedAttr>(
            typeAttr))
      continue;

    if (entryBlock.empty())
      return emitOpError("catch handler region must not be empty");

    // A terminate scope, which wraps the body of a function that cannot throw,
    // is a catch-all handler that only terminates the program. The exception is
    // caught by the runtime helper that cir.eh.terminate lowers to, so the
    // handler region has no cir.begin_catch of its own.
    if (cir::isa<cir::EhTerminateOp>(entryBlock.front())) {
      if (!cir::isa<cir::CatchAllAttr>(typeAttr))
        return emitOpError("'cir.eh.terminate' is only allowed in a catch-all "
                           "handler region");
      continue;
    }

    // Nothing may run in a catch handler before cir.begin_catch, so it has to
    // be the handler region's first operation, with two exceptions.
    //
    // When lifetime markers are enabled, the catch parameter's storage can be
    // marked by a cir.lifetime.start. That parameter is the only variable
    // whose lifetime begins before the catch is entered, so there is at most
    // one such marker. Its lifetime-end cleanup has to run after the catch
    // handler is finished (or exited by an exception unwind), so if there is a
    // lifetime begin marker, it is followed by a cir.cleanup.scope that
    // encloses the rest of the handler and starts with a cir.cleanup for the
    // cir.lifetime.end.
    //
    // A cir.construct_catch_param may also precede cir.begin_catch, to
    // perform any pre-begin_catch initialization of the catch parameter.
    cir::Operation firstOp = entryBlock.front();
    if (cir::isa<cir::LifetimeStartOp>(firstOp)) {
      cir::Operation next = firstOp.getNextNode();
      cir::CleanupOp cleanup;
      if (auto scope = cir::dyn_cast_if_present<cir::CleanupScopeOp>(next))
        if (cir::Region body = scope.getBodyRegion();
            !body.empty() && !body.front().empty())
          cleanup = cir::dyn_cast<cir::CleanupOp>(body.front().front());
      if (!cleanup)
        return emitOpError("'cir.lifetime.start' in a catch handler region "
                           "must be followed by a 'cir.cleanup.scope' that "
                           "starts with its lifetime-end cleanup");
      firstOp = cleanup.getNextNode();
    }

    auto constructOp =
        cir::dyn_cast_if_present<cir::ConstructCatchParamOp>(firstOp);
    if (constructOp)
      firstOp = firstOp.getNextNode();
    if (!cir::isa_and_present<cir::BeginCatchOp>(firstOp))
      return emitOpError(
          "catch handler region must start with 'cir.begin_catch'");

    if (failed(verifyCatchParamPairing(handlerRegion, constructOp)))
      return failure();
  }

  return success();
}

void cir::printTryHandlerRegions(cir::OpAsmPrinter &printer, cir::TryOp op,
                                 cir::RegionRange handlerRegions,
                                 cir::ArrayAttr handlerTypes) {
  if (!handlerTypes)
    return;

  for (const auto [typeIdx, typeAttr] : llvm::enumerate(handlerTypes)) {
    if (typeIdx)
      printer << " ";

    if (cir::isa<cir::CatchAllAttr>(typeAttr)) {
      printer << "catch all ";
    } else if (cir::isa<cir::UnwindAttr>(typeAttr)) {
      printer << "unwind ";
    } else if (auto filterAttr = cir::dyn_cast<cir::EhFilterAttr>(typeAttr)) {
      printer << "filter [";
      llvm::interleaveComma(
          filterAttr.getPermittedTypes(), printer,
          [&](cir::Attribute sym) { printer.printAttribute(sym); });
      printer << "] ";
    } else if (cir::isa<cir::EhUnexpectedAttr>(typeAttr)) {
      printer << "unexpected ";
    } else {
      printer << "catch [type ";
      printer.printAttribute(typeAttr);
      printer << "] ";
    }

    // Print the handler region's !cir.eh_token block argument.
    cir::Region region = handlerRegions[typeIdx];
    if (!region.empty() && region.front().getNumArguments() > 0) {
      printer << "(";
      printer.printRegionArgument(region.front().getArgument(0));
      printer << ") ";
    }

    printer.printRegion(region,
                        /*printEntryBLockArgs=*/false,
                        /*printBlockTerminators=*/true);
  }
}

cir::ParseResult cir::parseTryHandlerRegions(
    cir::OpAsmParser &parser,
    llvm::SmallVectorImpl<cir::Owning<cir::Region>> &handlerRegions,
    cir::ArrayAttr &handlerTypes) {

  auto parseCheckedCatcherRegion = [&]() -> cir::ParseResult {
    handlerRegions.emplace_back(cir::Region::create(parser.getContext()));

    cir::Region currRegion = *handlerRegions.back();

    // Parse the required region argument: (%eh_token : !cir.eh_token)
    llvm::SmallVector<cir::OpAsmParser::Argument> regionArgs;
    if (parser.parseLParen())
      return failure();
    cir::OpAsmParser::Argument arg;
    if (parser.parseArgument(arg, /*allowType=*/true))
      return failure();
    regionArgs.push_back(arg);
    if (parser.parseRParen())
      return failure();

    cir::SMLoc regionLoc = parser.getCurrentLocation();
    if (parser.parseRegion(currRegion, regionArgs)) {
      handlerRegions.clear();
      return failure();
    }

    if (currRegion.empty())
      return parser.emitError(regionLoc, "handler region shall not be empty");

    if (!(currRegion.back().mightHaveTerminator() &&
          currRegion.back().getTerminator()))
      return parser.emitError(
          regionLoc, "blocks are expected to be explicitly terminated");

    return success();
  };

  bool hasCatchAll = false;
  llvm::SmallVector<cir::Attribute, 4> catcherAttrs;
  while (parser.parseOptionalKeyword("catch").succeeded()) {
    bool hasLSquare = parser.parseOptionalLSquare().succeeded();

    llvm::StringRef attrStr;
    if (parser.parseOptionalKeyword(&attrStr, {"all", "type"}).failed())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected 'all' or 'type' keyword");

    bool isCatchAll = attrStr == "all";
    if (isCatchAll) {
      if (hasCatchAll)
        return parser.emitError(parser.getCurrentLocation(),
                                "can't have more than one catch all");
      hasCatchAll = true;
    }

    cir::Attribute exceptionRTTIAttr;
    if (!isCatchAll && parser.parseAttribute(exceptionRTTIAttr).failed())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected valid RTTI info attribute");

    catcherAttrs.push_back(isCatchAll
                               ? cir::CatchAllAttr::get(parser.getContext())
                               : exceptionRTTIAttr);

    if (hasLSquare && isCatchAll)
      return parser.emitError(parser.getCurrentLocation(),
                              "catch all dosen't need RTTI info attribute");

    if (hasLSquare && parser.parseRSquare().failed())
      return parser.emitError(parser.getCurrentLocation(),
                              "expected `]` after RTTI info attribute");

    if (parseCheckedCatcherRegion().failed())
      return cir::failure();
  }

  // A filter handler carries the type info symbols permitted by the enclosing
  // function's dynamic exception specification. TryOp::verifyRegions enforces
  // that it is paired with an unexpected handler and that the two stand alone.
  if (parser.parseOptionalKeyword("filter").succeeded()) {
    cir::SMLoc filterLoc = parser.getCurrentLocation();
    llvm::SmallVector<cir::Attribute, 4> permittedTypes;
    auto parsePermittedType = [&]() -> cir::ParseResult {
      cir::SMLoc typeLoc = parser.getCurrentLocation();
      cir::Attribute rtti;
      if (parser.parseAttribute(rtti).failed())
        return cir::failure();
      if (!cir::isa<cir::GlobalViewAttr>(rtti))
        return parser.emitError(typeLoc, "expected a type info symbol naming a "
                                         "permitted exception type");
      permittedTypes.push_back(rtti);
      return cir::success();
    };
    if (parser
            .parseCommaSeparatedList(cir::OpAsmParser::Delimiter::Square,
                                     parsePermittedType)
            .failed())
      return cir::failure();

    auto filterAttr = cir::EhFilterAttr::getChecked(
        [&]() { return parser.emitError(filterLoc); }, parser.getContext(),
        parser.getBuilder().getArrayAttr(permittedTypes));
    if (!filterAttr)
      return cir::failure();
    catcherAttrs.push_back(filterAttr);
    if (parseCheckedCatcherRegion().failed())
      return cir::failure();
  }

  if (parser.parseOptionalKeyword("unexpected").succeeded()) {
    catcherAttrs.push_back(cir::EhUnexpectedAttr::get(parser.getContext()));
    if (parseCheckedCatcherRegion().failed())
      return cir::failure();
  }

  if (parser.parseOptionalKeyword("unwind").succeeded()) {
    if (hasCatchAll)
      return parser.emitError(parser.getCurrentLocation(),
                              "unwind can't be used with catch all");

    catcherAttrs.push_back(cir::UnwindAttr::get(parser.getContext()));
    if (parseCheckedCatcherRegion().failed())
      return cir::failure();
  }

  handlerTypes = parser.getBuilder().getArrayAttr(catcherAttrs);
  return cir::success();
}

//===----------------------------------------------------------------------===//
// LifetimeStartOp & LifetimeEndOp
//===----------------------------------------------------------------------===//

LogicalResult cir::LifetimeStartOp::verify() {
  return verifyProducedBy<cir::AllocaOp>(*this, getPtr(), "ptr");
}

LogicalResult cir::LifetimeEndOp::verify() {
  return verifyProducedBy<cir::AllocaOp>(*this, getPtr(), "ptr");
}

//===----------------------------------------------------------------------===//
// MemChrOp
//===----------------------------------------------------------------------===//

// Reads a fundamental integer width from a signless i32 attribute.
static std::optional<unsigned> getRecordedIntegerWidth(cir::Attribute attr) {
  auto intAttr = cir::dyn_cast<cir::IntegerAttr>(attr);
  if (!intAttr || intAttr.getType() != IntegerType::get(attr.getContext(), 32))
    return std::nullopt;
  int64_t width = intAttr.getInt();
  if (width < 0 ||
      !cir::isValidFundamentalIntWidth(static_cast<unsigned>(width)))
    return std::nullopt;
  return static_cast<unsigned>(width);
}

LogicalResult cir::MemChrOp::verify() {
  auto moduleOp = (*this)->getParentOfType<cir::Module>();
  if (!moduleOp)
    return emitOpError("expects an enclosing module");

  // libc memchr uses pointers in the target's default address space.
  if (cir::cast<cir::PointerType>(getSrc().getType(*this)).getAddrSpace())
    return emitOpError("src must be in the default address space");

  auto checkWidth = [&](cir::IntType type, llvm::StringRef operandName,
                        AttrKey<IntegerAttr> attrName) -> LogicalResult {
    cir::Attribute attr = moduleOp->getAttr(attrName);
    if (!attr)
      return emitOpError("expects the module to record ") << attrName;
    std::optional<unsigned> width = getRecordedIntegerWidth(attr);
    if (!width)
      return emitOpError("requires ")
             << attrName
             << " to be a signless i32 holding a fundamental integer width";
    if (type.getWidth() != *width)
      return emitOpError() << operandName << " must have the width recorded in "
                           << attrName;
    return success();
  };

  if (failed(checkWidth(getPattern().getType(*this), "pattern",
                        cir::AttrName::IntTypeWidth)))
    return failure();
  return checkWidth(getLen().getType(*this), "len",
                    cir::AttrName::SizeTypeWidth);
}

//===----------------------------------------------------------------------===//
// InitCatchParamOp
//===----------------------------------------------------------------------===//

// For the reference_to_pointer and reference_to_record_pointer kinds, emit an
// error on \p op unless \p paramAddrType is the type of the address of a
// reference to a pointer.  Any other \p kind is accepted.
static LogicalResult verifyCatchParamAddr(cir::Operation op,
                                          cir::InitCatchKind kind,
                                          cir::PointerType paramAddrType) {
  if (kind != cir::InitCatchKind::ReferenceToPointer &&
      kind != cir::InitCatchKind::ReferenceToRecordPointer)
    return success();

  auto refType = cir::dyn_cast<cir::PointerType>(paramAddrType.getPointee());
  if (!refType || !cir::isa<cir::PointerType>(refType.getPointee()))
    return op.emitOpError("'")
           << cir::stringifyInitCatchKind(kind)
           << "' requires 'param_addr' to be the address of a reference to a "
              "pointer";
  return success();
}

LogicalResult cir::InitCatchParamOp::verify() {
  return verifyCatchParamAddr(*this, getKind(), getParamAddr().getType(*this));
}

//===----------------------------------------------------------------------===//
// ConstructCatchParamOp
//===----------------------------------------------------------------------===//

LogicalResult cir::ConstructCatchParamOp::verify() {
  return verifyCatchParamAddr(*this, getKind(), getParamAddr().getType(*this));
}

LogicalResult
cir::ConstructCatchParamOp::verifySymbolUses(SymbolTableCache &symbolTable) {
  auto copyFnAttr = getCopyFnAttr();
  if (!copyFnAttr)
    return success();
  auto fn = symbolTable.lookup<cir::FuncOp>(*this, getCopyFnAttr());
  if (!fn)
    return emitOpError("'")
           << *getCopyFn() << "' does not reference a valid cir.func";

  if (!fn->hasAttr(cir::AttrName::CatchCopyThunk))
    return emitOpError("catch-init copy_fn must be tagged with the ")
           << cir::AttrName::CatchCopyThunk << " attribute";

  cir::FuncType fnType = fn.getFunctionType();
  if (fnType.getNumInputs() != 2 || !fnType.hasVoidReturn())
    return emitOpError("catch-init copy_fn must take two pointer arguments and "
                       "return void");

  if (fnType.getInput(0) != getParamAddr().getType(*this))
    return emitOpError("first argument of catch-init copy_fn must match the "
                       "type of 'param_addr'");

  if (fnType.getInput(1) != getParamAddr().getType(*this))
    return emitOpError(
        "second argument of catch-init copy_fn must be a pointer "
        "to the catch type");

  return success();
}

//===----------------------------------------------------------------------===//
// Hooks of the IR library
//===----------------------------------------------------------------------===//

LogicalResult cir::verifySymbolUses(Operation op,
                                    SymbolTableCache &symbolTables) {
  if (auto user = dyn_cast<SymbolUserOpInterface>(op))
    return user.verifySymbolUses(symbolTables);
  return success();
}

bool cir::getMemoryEffects(
    Operation op, SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return false;
  iface.getEffects(effects);
  return true;
}

Speculation::Speculatability cir::getSpeculatability(Operation op) {
  auto iface = dyn_cast<ConditionallySpeculatable>(op);
  return iface ? iface.getSpeculatability() : Speculation::NotSpeculatable;
}

//===----------------------------------------------------------------------===//
// Standard library op signature matching
//===----------------------------------------------------------------------===//

bool cir::StdFindOp::signatureMatches(cir::TypeRange operands,
                                      cir::TypeRange results) {
  if (operands.size() != getNumArgs() || results.size() != 1)
    return false;
  cir::Type iterTy = operands[0];
  return iterTy == operands[1] && iterTy == operands[2] && iterTy == results[0];
}
