//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Module attributes, declarations of symbols, and their attributes and
// metadata.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "clang/CIR/IR/DataLayoutSpec.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/Support/CodeGen.h"

using namespace cir;
using namespace cir::direct;

//===----------------------------------------------------------------------===//
// Enums
//===----------------------------------------------------------------------===//

llvm::GlobalValue::LinkageTypes
cir::direct::convertLinkage(GlobalLinkageKind linkage) {
  using GV = llvm::GlobalValue;
  switch (linkage) {
  case GlobalLinkageKind::AppendingLinkage:
    return GV::AppendingLinkage;
  case GlobalLinkageKind::AvailableExternallyLinkage:
    return GV::AvailableExternallyLinkage;
  case GlobalLinkageKind::CommonLinkage:
    return GV::CommonLinkage;
  case GlobalLinkageKind::ExternalLinkage:
    return GV::ExternalLinkage;
  case GlobalLinkageKind::ExternalWeakLinkage:
    return GV::ExternalWeakLinkage;
  case GlobalLinkageKind::InternalLinkage:
    return GV::InternalLinkage;
  case GlobalLinkageKind::LinkOnceAnyLinkage:
    return GV::LinkOnceAnyLinkage;
  case GlobalLinkageKind::LinkOnceODRLinkage:
    return GV::LinkOnceODRLinkage;
  case GlobalLinkageKind::PrivateLinkage:
    return GV::PrivateLinkage;
  case GlobalLinkageKind::WeakAnyLinkage:
    return GV::WeakAnyLinkage;
  case GlobalLinkageKind::WeakODRLinkage:
    return GV::WeakODRLinkage;
  }
  llvm_unreachable("unknown linkage");
}

llvm::GlobalValue::VisibilityTypes
cir::direct::convertVisibility(VisibilityKind visibility) {
  switch (visibility) {
  case VisibilityKind::Default:
    return llvm::GlobalValue::DefaultVisibility;
  case VisibilityKind::Hidden:
    return llvm::GlobalValue::HiddenVisibility;
  case VisibilityKind::Protected:
    return llvm::GlobalValue::ProtectedVisibility;
  }
  llvm_unreachable("unknown visibility");
}

llvm::CallingConv::ID cir::direct::convertCallingConv(CallingConv cc) {
  switch (cc) {
  case CallingConv::C:
    return llvm::CallingConv::C;
  case CallingConv::PreserveNone:
    return llvm::CallingConv::PreserveNone;
  case CallingConv::SpirKernel:
    return llvm::CallingConv::SPIR_KERNEL;
  case CallingConv::SpirFunction:
    return llvm::CallingConv::SPIR_FUNC;
  case CallingConv::PTXKernel:
    return llvm::CallingConv::PTX_Kernel;
  case CallingConv::AMDGPUKernel:
    return llvm::CallingConv::AMDGPU_KERNEL;
  case CallingConv::AArch64VectorCall:
    return llvm::CallingConv::AArch64_VectorCall;
  }
  llvm_unreachable("unknown calling convention");
}

llvm::MemoryEffects
cir::direct::convertMemoryEffects(MemoryEffectsAttr effects) {
  auto convert = [](ModRefInfo info) {
    switch (info) {
    case ModRefInfo::NoModRef:
      return llvm::ModRefInfo::NoModRef;
    case ModRefInfo::Ref:
      return llvm::ModRefInfo::Ref;
    case ModRefInfo::Mod:
      return llvm::ModRefInfo::Mod;
    case ModRefInfo::ModRef:
      return llvm::ModRefInfo::ModRef;
    }
    llvm_unreachable("unknown ModRefInfo");
  };
  using ME = llvm::MemoryEffects;
  return ME(ME::Location::Other, convert(effects.getOther())) |
         ME(ME::Location::ArgMem, convert(effects.getArgMem())) |
         ME(ME::Location::InaccessibleMem,
            convert(effects.getInaccessibleMem())) |
         ME(ME::Location::ErrnoMem, convert(effects.getErrnoMem())) |
         ME(ME::Location::TargetMem0, convert(effects.getTargetMem0())) |
         ME(ME::Location::TargetMem1, convert(effects.getTargetMem1()));
}

llvm::FastMathFlags cir::direct::convertFastMathFlags(FastMathFlags flags) {
  auto has = [&](FastMathFlags flag) {
    return bitEnumContainsAny(flags, flag);
  };
  llvm::FastMathFlags result;
  result.setNoNaNs(has(FastMathFlags::nnan));
  result.setNoInfs(has(FastMathFlags::ninf));
  result.setNoSignedZeros(has(FastMathFlags::nsz));
  result.setAllowReciprocal(has(FastMathFlags::arcp));
  result.setAllowContract(has(FastMathFlags::contract));
  result.setApproxFunc(has(FastMathFlags::afn));
  result.setAllowReassoc(has(FastMathFlags::reassoc));
  return result;
}

static llvm::FramePointerKind convertFramePointer(FramePointerKind kind) {
  switch (kind) {
  case FramePointerKind::None:
    return llvm::FramePointerKind::None;
  case FramePointerKind::NonLeaf:
    return llvm::FramePointerKind::NonLeaf;
  case FramePointerKind::All:
    return llvm::FramePointerKind::All;
  case FramePointerKind::Reserved:
    return llvm::FramePointerKind::Reserved;
  case FramePointerKind::NonLeafNoReserve:
    return llvm::FramePointerKind::NonLeafNoReserve;
  }
  llvm_unreachable("unknown frame pointer kind");
}

static StringRef getFramePointerValue(FramePointerKind kind) {
  switch (kind) {
  case FramePointerKind::None:
    return "none";
  case FramePointerKind::NonLeaf:
    return "non-leaf";
  case FramePointerKind::All:
    return "all";
  case FramePointerKind::Reserved:
    return "reserved";
  case FramePointerKind::NonLeafNoReserve:
    return "non-leaf-no-reserve";
  }
  llvm_unreachable("unknown frame pointer kind");
}

static llvm::UWTableKind convertUnwindTable(UnwindTableKind kind) {
  switch (kind) {
  case UnwindTableKind::None:
    return llvm::UWTableKind::None;
  case UnwindTableKind::Sync:
    return llvm::UWTableKind::Sync;
  case UnwindTableKind::Async:
    return llvm::UWTableKind::Async;
  }
  llvm_unreachable("unknown unwind table kind");
}

static llvm::CodeModel::Model convertCodeModel(CodeModel model) {
  switch (model) {
  case CodeModel::Tiny:
    return llvm::CodeModel::Tiny;
  case CodeModel::Small:
    return llvm::CodeModel::Small;
  case CodeModel::Kernel:
    return llvm::CodeModel::Kernel;
  case CodeModel::Medium:
    return llvm::CodeModel::Medium;
  case CodeModel::Large:
    return llvm::CodeModel::Large;
  }
  llvm_unreachable("unknown code model");
}

static llvm::GlobalValue::ThreadLocalMode
convertTLSModel(std::optional<TLSModel> model) {
  using GV = llvm::GlobalValue;
  if (!model)
    return GV::NotThreadLocal;
  switch (*model) {
  case TLSModel::GeneralDynamic:
    return GV::GeneralDynamicTLSModel;
  case TLSModel::LocalDynamic:
    return GV::LocalDynamicTLSModel;
  case TLSModel::InitialExec:
    return GV::InitialExecTLSModel;
  case TLSModel::LocalExec:
    return GV::LocalExecTLSModel;
  }
  llvm_unreachable("unknown TLS model");
}

//===----------------------------------------------------------------------===//
// Module attributes
//===----------------------------------------------------------------------===//

static llvm::MDNode *getI32Node(llvm::LLVMContext &ctx,
                                ArrayRef<unsigned> values) {
  auto *i32Ty = llvm::Type::getInt32Ty(ctx);
  SmallVector<llvm::Metadata *> operands;
  for (unsigned value : values)
    operands.push_back(
        llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, value)));
  return llvm::MDNode::get(ctx, operands);
}

LogicalResult ModuleLowering::lowerModuleAttrs() {
  llvmModule.setTargetTriple(llvm::Triple(module.getTriple()));
  auto addError = [&](StringRef name, auto value) {
    llvmModule.addModuleFlag(llvm::Module::Error, name, value);
  };
  for (NamedAttribute attr : module->getAttrs()) {
    StringRef name = attr.getName();
    Attribute value = attr.getValue();
    // Nothing else checks the attributes of a module.
    bool isValid =
        llvm::StringSwitch<bool>(name)
            .Case(AttrName::ModuleLevelAsm,
                  llvm::isa<ArrayAttr>(value) &&
                      llvm::all_of(llvm::cast<ArrayAttr>(value),
                                   llvm::IsaPred<StringAttr>))
            .Case(AttrName::ModuleFramePointer,
                  llvm::isa<FramePointerKindAttr>(value))
            .Case(AttrName::ErrnoTBAA, llvm::isa<TBAATagAttr>(value))
            .Case(AttrName::AMDGPUPrintfKind, llvm::isa<StringAttr>(value))
            .Case(AttrName::CodeModel, llvm::isa<CodeModelAttr>(value))
            .Cases({AttrName::AMDGPUCodeObjectVersion, AttrName::AMDGPUXnack,
                    AttrName::AMDGPUSramEcc, AttrName::VirtualFunctionElim,
                    AttrName::LargeDataThreshold, AttrName::OpenMPVersion},
                   llvm::isa<IntegerAttr>(value))
            .Default(true);
    if (!isValid)
      return module.emitError("unexpected value of the module attribute ")
             << attr.getName() << ": " << value;
    auto getInt = [&] {
      return uint32_t(llvm::cast<IntegerAttr>(value).getInt());
    };
    if (name == AttrName::ModuleLevelAsm) {
      for (auto line : llvm::cast<ArrayAttr>(value).getAsRange<StringAttr>())
        llvmModule.appendModuleInlineAsm(line.getValue());
    } else if (name == AttrName::ModuleFramePointer) {
      llvmModule.setFramePointer(convertFramePointer(
          llvm::cast<FramePointerKindAttr>(value).getValue()));
    } else if (name == AttrName::ErrnoTBAA) {
      llvmModule.getOrInsertNamedMetadata("llvm.errno.tbaa")
          ->addOperand(lowerTBAATag(llvm::cast<TBAATagAttr>(value)));
    } else if (name == AttrName::AMDGPUCodeObjectVersion) {
      addError("amdhsa_code_object_version", getInt());
    } else if (name == AttrName::AMDGPUPrintfKind) {
      addError("amdgpu_printf_kind",
               llvm::MDString::get(ctx, llvm::cast<StringAttr>(value)));
    } else if (name == AttrName::AMDGPUXnack) {
      addError("amdgpu.xnack", getInt());
    } else if (name == AttrName::AMDGPUSramEcc) {
      addError("amdgpu.sramecc", getInt());
    } else if (name == AttrName::VirtualFunctionElim) {
      addError("Virtual Function Elim", getInt() & 1);
    } else if (name == AttrName::S390xVisibleVectorABI) {
      llvmModule.addModuleFlag(llvm::Module::Warning,
                               "s390x-visible-vector-ABI", 1);
    } else if (name == AttrName::OpenMPVersion) {
      llvmModule.addModuleFlag(llvm::Module::Max, "openmp", getInt());
      if (options && options.getOpenmpIsTargetDevice())
        llvmModule.addModuleFlag(llvm::Module::Max, "openmp-device", getInt());
    } else if (name == AttrName::CodeModel) {
      llvmModule.setCodeModel(
          convertCodeModel(llvm::cast<CodeModelAttr>(value).getValue()));
    } else if (name == AttrName::LargeDataThreshold) {
      llvmModule.setLargeDataThreshold(
          llvm::cast<IntegerAttr>(value).getUInt());
    }
  }

  static constexpr std::pair<StringRef, StringRef> openCLVersions[] = {
      {AttrName::OpenCLVersion, "opencl.ocl.version"},
      {AttrName::OpenCLCXXVersion, "opencl.cxx.version"},
      {AttrName::OpenCLSPIRVersion, "opencl.spir.version"}};
  for (auto [name, metadataName] : openCLVersions)
    if (auto version = module->getAttrOfType<OpenCLVersionAttr>(name))
      llvmModule.getOrInsertNamedMetadata(metadataName)
          ->addOperand(getI32Node(ctx, {unsigned(version.getMajorVersion()),
                                        unsigned(version.getMinorVersion())}));
  return success();
}

LogicalResult ModuleLowering::lowerOffloadEntries() {
  auto entries = module->getAttrOfType<ArrayAttr>(AttrName::CUDAOffloadEntries);
  if (!entries)
    return success();
  for (auto entry : entries.getAsRange<CUDAOffloadEntryAttr>()) {
    SymbolRefAttr aux = entry.getAuxAddr();
    llvm::GlobalValue *addr =
        llvmModule.getNamedValue(entry.getAddr().getValue());
    llvm::GlobalValue *auxAddr =
        aux ? llvmModule.getNamedValue(aux.getValue()) : nullptr;
    if (!addr || (aux && !auxAddr))
      return module.emitError("offloading entry refers to undefined symbol ")
             << (addr ? aux : entry.getAddr());
    llvm::offloading::emitOffloadingEntry(
        llvmModule, llvm::object::OffloadKind(entry.getKind()), addr,
        entry.getName(), entry.getSize(), entry.getFlags(), entry.getData(),
        auxAddr);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Global variables
//===----------------------------------------------------------------------===//

static void setComdat(llvm::Module &llvmModule, llvm::GlobalObject &object,
                      std::optional<StringRef> comdat) {
  if (comdat)
    object.setComdat(llvmModule.getOrInsertComdat(
        comdat->empty() ? object.getName() : *comdat));
}

// Local symbols always have the default visibility.
static void setVisibility(llvm::GlobalValue &value, VisibilityKind visibility) {
  if (!value.hasLocalLinkage())
    value.setVisibility(convertVisibility(visibility));
}

LogicalResult ModuleLowering::declareGlobal(GlobalOp global) {
  ptr::MemorySpaceAttrInterface as = global.getAddrSpaceAttr();
  if (llvm::isa_and_present<LangAddressSpaceAttr>(as))
    return global.emitError()
           << "cannot lower a global with a language address space";
  if (!global.getCtorRegion().empty() || !global.getDtorRegion().empty())
    return global.emitError()
           << "GlobalOp ctor and dtor regions should be removed in "
              "LoweringPrepare";
  llvm::Type *type = convertTypeForMemory(global.getSymType());
  if (!type || !llvm::PointerType::isValidElementType(type) ||
      type->isFunctionTy())
    return typeError(global.getLoc(), global.getSymType());

  auto targetAS = llvm::dyn_cast_if_present<TargetAddressSpaceAttr>(as);
  auto *var = new llvm::GlobalVariable(
      llvmModule, type, global.getConstant(),
      convertLinkage(global.getLinkage()), /*Initializer=*/nullptr,
      global.getSymName(), /*InsertBefore=*/nullptr,
      convertTLSModel(global.getTlsModel()), targetAS ? targetAS.getValue() : 0,
      bool(global->getAttr(CUDAExternallyInitializedAttr::getMnemonic())));
  setComdat(llvmModule, *var, global.getComdat());
  if (global.getDsoLocal())
    var->setDSOLocal(true);
  if (global.getUnnamedAddr())
    var->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
  if (std::optional<uint64_t> align = global.getAlignment())
    var->setAlignment(llvm::MaybeAlign(*align));
  if (std::optional<StringRef> section = global.getSection())
    var->setSection(*section);
  if (std::optional<StringRef> partition = global.getPartition())
    var->setPartition(*partition);
  setVisibility(*var, global.getGlobalVisibility());

  if (ArrayAttr types = global.getTypeMetadataAttr())
    for (auto entry : types.getAsRange<TypeMetadataAttr>())
      var->addTypeMetadata(entry.getOffset(),
                           getTypeId(entry.getTypeId(), entry.getInternal()));
  if (std::optional<VCallVisibility> visibility = global.getVcallVisibility();
      visibility && *visibility != VCallVisibility::Public)
    var->setVCallVisibilityMetadata(
        llvm::GlobalObject::VCallVisibility(*visibility));
  if (SanitizerMetadataAttr attr = global.getSanitizerMetadataAttr()) {
    llvm::GlobalValue::SanitizerMetadata metadata;
    metadata.NoAddress = attr.getNoAddress();
    metadata.NoHWAddress = attr.getNoHwAddress();
    var->setSanitizerMetadata(metadata);
  }

  // The assembler computes the offsets in a relative layout vtable, which it
  // cannot do against a symbol that may be preempted. Define such a vtable
  // under a local name and make its own name an alias.
  if (!dl.target.relativeVTables || global.getDsoLocal() ||
      !llvm::isa_and_present<VTableAttr>(global.getInitialValueAttr()) ||
      global.getLinkage() == GlobalLinkageKind::AvailableExternallyLinkage)
    return success();
  std::string name = var->getName().str();
  var->setName(name + ".local");
  auto *alias = llvm::GlobalAlias::create(
      type, var->getAddressSpace(), var->getLinkage(), name, var, &llvmModule);
  alias->setVisibility(var->getVisibility());
  alias->setUnnamedAddr(var->getUnnamedAddr());
  // The comdat may need the definition to stay visible.
  if (var->hasComdat()) {
    var->setVisibility(llvm::GlobalValue::HiddenVisibility);
  } else {
    var->setVisibility(llvm::GlobalValue::DefaultVisibility);
    var->setLinkage(llvm::GlobalValue::InternalLinkage);
  }
  var->setDSOLocal(true);
  return success();
}

LogicalResult ModuleLowering::lowerAliases() {
  // An aliasee can be another alias.
  SmallVector<std::tuple<llvm::GlobalAlias *, SymbolRefAttr, Location>> aliases;
  auto create = [&](auto op, llvm::Type *type, unsigned addrSpace) {
    auto *alias = llvm::GlobalAlias::create(
        type, addrSpace, convertLinkage(op.getLinkage()), op.getSymName(),
        /*Aliasee=*/nullptr, &llvmModule);
    if (op.getDsoLocal())
      alias->setDSOLocal(true);
    if (op.getUnnamedAddr())
      alias->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
    setVisibility(*alias, op.getGlobalVisibility());
    aliases.push_back({alias, op.getAliaseeAttr(), op.getLoc()});
    return alias;
  };
  for (Operation &op : *module.getBody()) {
    if (auto global = llvm::dyn_cast<GlobalOp>(op);
        global && global.getAliaseeAttr()) {
      llvm::Type *type = convertTypeForMemory(global.getSymType());
      if (!type)
        return typeError(global.getLoc(), global.getSymType());
      auto as = llvm::dyn_cast_if_present<TargetAddressSpaceAttr>(
          global.getAddrSpaceAttr());
      create(global, type, as ? as.getValue() : 0)
          ->setThreadLocalMode(convertTLSModel(global.getTlsModel()));
    } else if (auto func = llvm::dyn_cast<FuncOp>(op);
               func && func.getAliaseeAttr()) {
      llvm::Type *type = convertType(func.getFunctionType());
      if (!type)
        return typeError(func.getLoc(), func.getFunctionType());
      create(func, type, dl.getProgramAddressSpace());
    }
  }
  for (auto [alias, aliasee, loc] : aliases) {
    llvm::GlobalValue *value = getGlobalValue(aliasee, loc);
    if (!value)
      return failure();
    alias->setAliasee(llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(
        value, alias->getType()));
  }
  return success();
}

LogicalResult ModuleLowering::lowerCtorDtorList(StringRef attrName,
                                                StringRef globalName) {
  auto entries = module->getAttrOfType<ArrayAttr>(attrName);
  if (!entries || entries.empty())
    return success();
  llvm::PointerType *ptrTy = getPtrTy(dl.getProgramAddressSpace());
  SmallVector<llvm::Constant *> structs;
  auto getAddr = [&](SymbolRefAttr name) -> llvm::Constant * {
    llvm::GlobalValue *value = getGlobalValue(name, module.getLoc());
    return value ? llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(value,
                                                                        ptrTy)
                 : nullptr;
  };
  auto add = [&](auto entry) {
    SymbolRefAttr associated = entry.getAssociated();
    llvm::Constant *fn =
        getAddr(SymbolRefAttr::get(module->getContext(), entry.getName()));
    llvm::Constant *data =
        associated ? getAddr(associated) : llvm::Constant::getNullValue(ptrTy);
    if (!fn || !data)
      return failure();
    structs.push_back(llvm::ConstantStruct::getAnon(
        {llvm::ConstantInt::getSigned(llvm::Type::getInt32Ty(ctx),
                                      entry.getPriority()),
         fn, data}));
    return success();
  };
  for (Attribute entry : entries) {
    auto ctor = llvm::dyn_cast<GlobalCtorAttr>(entry);
    if (failed(ctor ? add(ctor) : add(llvm::cast<GlobalDtorAttr>(entry))))
      return failure();
  }
  auto *type = llvm::ArrayType::get(structs[0]->getType(), structs.size());
  new llvm::GlobalVariable(llvmModule, type, /*isConstant=*/false,
                           llvm::GlobalValue::AppendingLinkage,
                           llvm::ConstantArray::get(type, structs), globalName);
  return success();
}

//===----------------------------------------------------------------------===//
// Annotations
//===----------------------------------------------------------------------===//

// The number of earlier globals of the same kind makes a name unique.
static std::string getAnnotationName(StringRef prefix, size_t count,
                                     StringRef suffix) {
  std::string name = prefix.str();
  if (count)
    name += "." + llvm::utostr(count);
  return name + suffix.str();
}

llvm::GlobalVariable *
ModuleLowering::createAnnotationGlobal(llvm::Constant *init,
                                       const Twine &name) {
  auto *var = new llvm::GlobalVariable(
      llvmModule, init->getType(), /*isConstant=*/true,
      llvm::GlobalValue::PrivateLinkage, init, name, /*InsertBefore=*/nullptr,
      llvm::GlobalValue::NotThreadLocal, dl.target.globalsAddrSpace);
  var->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
  var->setSection("llvm.metadata");
  return var;
}

llvm::Constant *ModuleLowering::getAnnotationString(StringRef str, bool isArg) {
  llvm::StringMap<llvm::Constant *> &strings =
      isArg ? annotationArgStrings : annotationStrings;
  size_t count = strings.size();
  llvm::Constant *&entry = strings[str];
  if (entry)
    return entry;
  llvm::GlobalVariable *var = createAnnotationGlobal(
      llvm::ConstantDataArray::getString(ctx, str),
      getAnnotationName(".str", count,
                        isArg ? ".annotation.arg" : ".annotation"));
  if (isArg) {
    var->setSection("");
    var->setAlignment(llvm::Align(1));
  }
  return entry = var;
}

llvm::Constant *ModuleLowering::getAnnotationArgs(ArrayAttr args) {
  if (!args || args.empty())
    return llvm::Constant::getNullValue(getPtrTy(dl.target.globalsAddrSpace));
  size_t count = annotationArgs.size();
  llvm::Constant *&entry = annotationArgs[args];
  if (entry)
    return entry;
  SmallVector<llvm::Constant *> fields;
  for (Attribute arg : args) {
    if (auto str = llvm::dyn_cast<StringAttr>(arg))
      fields.push_back(getAnnotationString(str, /*isArg=*/true));
    else
      fields.push_back(
          llvm::ConstantInt::get(ctx, llvm::cast<IntegerAttr>(arg).getValue()));
  }
  return entry = createAnnotationGlobal(
             llvm::ConstantStruct::getAnon(ctx, fields),
             getAnnotationName(".args", count, ".annotation"));
}

std::array<llvm::Constant *, 4>
ModuleLowering::getAnnotationOperands(AnnotationAttr attr, Location loc) {
  LocationAttr first = loc.resolve();
  if (auto fused = llvm::dyn_cast<FusedLoc>(first);
      fused && !fused.getLocations().empty())
    first = fused.getLocations()[0];
  auto fileLoc = llvm::dyn_cast<FileLineColLoc>(first);
  llvm::Constant *name = getAnnotationString(attr.getName(), /*isArg=*/false);
  llvm::Constant *file = getAnnotationString(
      fileLoc ? fileLoc.getFilename().getValue() : "", /*isArg=*/false);
  return {name, file,
          llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx),
                                 fileLoc ? fileLoc.getLine() : 0),
          getAnnotationArgs(attr.getArgs())};
}

void ModuleLowering::lowerGlobalAnnotations() {
  llvm::PointerType *ptrTy = getPtrTy(dl.target.globalsAddrSpace);
  SmallVector<llvm::Constant *> entries;
  auto add = [&](auto op) {
    ArrayAttr annotations = op.getAnnotationsAttr();
    if (!annotations)
      return;
    for (auto attr : annotations.template getAsRange<AnnotationAttr>()) {
      auto [name, file, line, args] = getAnnotationOperands(attr, op.getLoc());
      llvm::Constant *symbol = llvmModule.getNamedValue(op.getSymName());
      entries.push_back(llvm::ConstantStruct::getAnon(
          {llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(symbol, ptrTy),
           name, file, line, args}));
    }
  };
  for (GlobalOp global : module.getOps<GlobalOp>())
    add(global);
  for (FuncOp func : module.getOps<FuncOp>())
    add(func);
  if (entries.empty())
    return;
  auto *type = llvm::ArrayType::get(entries[0]->getType(), entries.size());
  auto *var = new llvm::GlobalVariable(
      llvmModule, type, /*isConstant=*/false,
      llvm::GlobalValue::AppendingLinkage,
      llvm::ConstantArray::get(type, entries), "llvm.global.annotations",
      /*InsertBefore=*/nullptr, llvm::GlobalValue::NotThreadLocal,
      dl.target.globalsAddrSpace);
  var->setSection("llvm.metadata");
}

//===----------------------------------------------------------------------===//
// Functions
//===----------------------------------------------------------------------===//

void ModuleLowering::addFnAttr(llvm::AttrBuilder &attrs, NamedAttribute attr) {
  StringRef name = attr.getName();
  Attribute value = attr.getValue();
  if (name.starts_with("cir."))
    return;
  if (name == AttrName::DefaultFuncAttrs) {
    for (NamedAttribute entry : llvm::cast<DictionaryAttr>(value)) {
      if (auto str = llvm::dyn_cast<StringAttr>(entry.getValue()))
        attrs.addAttribute(entry.getName(), str.getValue());
      else if (llvm::isa<UnitAttr>(entry.getValue()))
        attrs.addAttribute(entry.getName().getValue());
    }
  } else if (name == AttrName::NoBuiltins) {
    auto builtins = llvm::dyn_cast<ArrayAttr>(value);
    if (!builtins)
      return;
    if (builtins.empty())
      attrs.addAttribute("no-builtins");
    for (auto builtin : builtins.getAsRange<StringAttr>())
      attrs.addAttribute(("no-builtin-" + builtin.getValue()).str());
  } else if (name == AttrName::AllocSize) {
    auto sizes = llvm::dyn_cast<DenseI32ArrayAttr>(value);
    if (sizes && !sizes.empty())
      attrs.addAllocSizeAttr(sizes[0], sizes.size() > 1
                                           ? std::optional<unsigned>(sizes[1])
                                           : std::nullopt);
  } else if (name == AttrName::ModularFormat ||
             name == AttrName::ZeroCallUsedRegs ||
             name == AttrName::TrapFuncName) {
    std::string llvmName = name.str();
    llvm::replace(llvmName, '_', '-');
    if (auto str = llvm::dyn_cast<StringAttr>(value))
      attrs.addAttribute(llvmName, str);
  } else if (name == AttrName::SYCLModuleId ||
             name == AttrName::DontCallError ||
             name == AttrName::DontCallWarn) {
    if (auto str = llvm::dyn_cast<StringAttr>(value))
      attrs.addAttribute(name, str);
  } else if (std::optional<UnitAttrKind> kind = symbolizeUnitAttrKind(name)) {
    switch (*kind) {
    case UnitAttrKind::RuntimeFunc:
      break;
    case UnitAttrKind::NoThrow:
      attrs.addAttribute(llvm::Attribute::NoUnwind);
      break;
    case UnitAttrKind::SaveRegParams:
      attrs.addAttribute("save-reg-params");
      break;
    case UnitAttrKind::UniformWorkGroupSize:
      attrs.addAttribute("uniform-work-group-size");
      break;
    default:
      // Everything else has the name that it has in LLVM.
      if (auto llvmKind = llvm::Attribute::getAttrKindFromName(name);
          llvmKind != llvm::Attribute::None)
        attrs.addAttribute(llvmKind);
      else
        attrs.addAttribute(name);
    }
  }
}

FailureOr<llvm::AttributeList>
ModuleLowering::lowerParamAttrs(ArrayAttr argAttrs, ArrayAttr resAttrs,
                                Location loc) {
  if (auto it = paramAttrs.find({argAttrs, resAttrs}); it != paramAttrs.end())
    return it->second;
  auto convert = [&](DictionaryAttr dict) -> FailureOr<llvm::AttributeSet> {
    llvm::AttrBuilder attrs(ctx);
    for (NamedAttribute attr : dict) {
      StringRef name = attr.getName();
      if (!name.consume_front("llvm."))
        continue;
      if (name == "nocapture" ||
          (name == "captures" && llvm::isa<UnitAttr>(attr.getValue()))) {
        attrs.addCapturesAttr(llvm::CaptureInfo::none());
        continue;
      }
      auto kind = llvm::Attribute::getAttrKindFromName(name);
      if (kind == llvm::Attribute::None || kind == llvm::Attribute::ImmArg ||
          !llvm::Attribute::canUseAsParamAttr(kind))
        continue;
      auto mismatch = [&](StringRef expected) {
        return emitError(loc)
               << attr.getName() << " should be " << expected << " attribute";
      };
      if (llvm::Attribute::isTypeAttrKind(kind)) {
        auto type = llvm::dyn_cast<TypeAttr>(attr.getValue());
        if (!type)
          return mismatch("a type");
        llvm::Type *llvmType = convertTypeForMemory(type.getValue());
        if (!llvmType)
          return typeError(loc, type.getValue());
        attrs.addTypeAttr(kind, llvmType);
      } else if (llvm::Attribute::isIntAttrKind(kind)) {
        auto value = llvm::dyn_cast<IntegerAttr>(attr.getValue());
        if (!value)
          return mismatch("an integer");
        attrs.addRawIntAttr(kind, value.getInt());
      } else if (llvm::Attribute::isEnumAttrKind(kind)) {
        if (!llvm::isa<UnitAttr>(attr.getValue()))
          return mismatch("a unit");
        attrs.addAttribute(kind);
      }
    }
    return llvm::AttributeSet::get(ctx, attrs);
  };

  llvm::AttributeSet result;
  if (resAttrs && !resAttrs.empty()) {
    FailureOr<llvm::AttributeSet> set =
        convert(llvm::cast<DictionaryAttr>(resAttrs[0]));
    if (failed(set))
      return failure();
    result = *set;
  }
  SmallVector<llvm::AttributeSet> params;
  if (argAttrs)
    for (auto dict : argAttrs.getAsRange<DictionaryAttr>()) {
      FailureOr<llvm::AttributeSet> set = convert(dict);
      if (failed(set))
        return failure();
      params.push_back(*set);
    }
  return paramAttrs[{argAttrs, resAttrs}] = llvm::AttributeList::get(
             ctx, llvm::AttributeSet(), result, params);
}

static void addKernelArgMetadata(llvm::Function &fn,
                                 OpenCLKernelArgMetadataAttr attr) {
  llvm::LLVMContext &ctx = fn.getContext();
  auto getOpenCLAddrSpace = [](LangAddressSpace as) -> unsigned {
    switch (as) {
    case LangAddressSpace::Default:
    case LangAddressSpace::OffloadPrivate:
      return 0;
    case LangAddressSpace::OffloadGlobal:
      return 1;
    case LangAddressSpace::OffloadConstant:
      return 2;
    case LangAddressSpace::OffloadLocal:
      return 3;
    case LangAddressSpace::OffloadGeneric:
      return 4;
    case LangAddressSpace::OffloadGlobalDevice:
      return 5;
    case LangAddressSpace::OffloadGlobalHost:
      return 6;
    }
    llvm_unreachable("unknown language address space");
  };
  SmallVector<unsigned> addrSpaces;
  for (auto as : attr.getAddrSpace().getAsRange<LangAddressSpaceAttr>())
    addrSpaces.push_back(getOpenCLAddrSpace(as.getValue()));
  fn.setMetadata("kernel_arg_addr_space", getI32Node(ctx, addrSpaces));

  auto addStrings = [&](StringRef name, ArrayAttr strings) {
    SmallVector<llvm::Metadata *> operands;
    for (auto str : strings.getAsRange<StringAttr>())
      operands.push_back(llvm::MDString::get(ctx, str.getValue()));
    fn.setMetadata(name, llvm::MDNode::get(ctx, operands));
  };
  addStrings("kernel_arg_access_qual", attr.getAccessQual());
  addStrings("kernel_arg_type", attr.getType());
  addStrings("kernel_arg_base_type", attr.getBaseType());
  addStrings("kernel_arg_type_qual", attr.getTypeQual());
  if (ArrayAttr names = attr.getName())
    addStrings("kernel_arg_name", names);
}

void ModuleLowering::addLoweringOptionAttrs(llvm::Function &fn) {
  llvm::AttrBuilder attrs(ctx);
  // A strictfp function can observe exceptions.
  if (options.getNoTrappingMath() &&
      !fn.hasFnAttribute(llvm::Attribute::StrictFP))
    attrs.addAttribute("no-trapping-math", "true");
  attrs.addAttribute("stack-protector-buffer-size",
                     llvm::utostr(options.getSspBufferSize()));
  if (uint32_t align = options.getLoopAlignment())
    attrs.addAttribute("align-loops", llvm::utostr(align));
  fn.addFnAttrs(attrs);
}

LogicalResult ModuleLowering::declareFunction(FuncOp func) {
  llvm::FunctionType *type = convertFunctionType(func.getFunctionType());
  if (!type)
    return typeError(func.getLoc(), func.getFunctionType());
  if (getOMPMapperOp(func)) {
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx),
               *i64 = llvm::Type::getInt64Ty(ctx);
    type = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx),
                                   {ptr, ptr, ptr, i64, i64, ptr}, false);
  }
  llvm::Function *fn = llvm::Function::Create(
      type, convertLinkage(func.getLinkage()), dl.getProgramAddressSpace(),
      func.getSymName(), &llvmModule);
  fn->setCallingConv(convertCallingConv(func.getCallingConv()));
  setComdat(llvmModule, *fn, func.getComdat());
  if (func.getDsoLocal())
    fn->setDSOLocal(true);
  setVisibility(*fn, func.getGlobalVisibility());
  if (func.getUnnamedAddr())
    fn->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
  if (std::optional<StringRef> partition = func.getPartition())
    fn->setPartition(*partition);
  if (std::optional<uint64_t> align = func.getAlignment())
    fn->setAlignment(llvm::MaybeAlign(*align));

  FailureOr<llvm::AttributeList> params = lowerParamAttrs(
      func.getArgAttrsAttr(), func.getResAttrsAttr(), func.getLoc());
  if (failed(params))
    return failure();
  // Intrinsics have attributes already.
  fn->setAttributes(
      llvm::AttributeList::get(ctx, {fn->getAttributes(), *params}));

  llvm::AttrBuilder attrs(ctx);
  for (NamedAttribute attr : func->getAttrs()) {
    addFnAttr(attrs, attr);
    if (auto args =
            llvm::dyn_cast<OpenCLKernelArgMetadataAttr>(attr.getValue()))
      addKernelArgMetadata(*fn, args);
    else if (auto size = llvm::dyn_cast<MaxWorkGroupSizeAttr>(attr.getValue()))
      fn->setMetadata("max_work_group_size",
                      getI32Node(ctx, {size.getX(), size.getY(), size.getZ()}));
    else if (attr.getName().getValue() == "section")
      fn->setSection(llvm::cast<StringAttr>(attr.getValue()).getValue());
    else if (auto str = llvm::dyn_cast<StringAttr>(attr.getValue());
             str && attr.getName().getValue().starts_with("cir."))
      attrs.addAttribute(attr.getName().getValue().drop_front(4),
                         str.getValue());
  }
  if (std::optional<InlineKind> kind = func.getInlineKind()) {
    switch (*kind) {
    case InlineKind::NoInline:
      attrs.addAttribute(llvm::Attribute::NoInline);
      break;
    case InlineKind::AlwaysInline:
      attrs.addAttribute(llvm::Attribute::AlwaysInline);
      break;
    case InlineKind::InlineHint:
      attrs.addAttribute(llvm::Attribute::InlineHint);
      break;
    }
  }
  if (std::optional<UnwindTableKind> kind = func.getUwtable())
    attrs.addUWTableAttr(convertUnwindTable(*kind));
  if (std::optional<FramePointerKind> kind = func.getFramePointer())
    attrs.addAttribute("frame-pointer", getFramePointerValue(*kind));
  if (VScaleRangeAttr range = func.getVscaleRangeAttr())
    attrs.addAttribute(llvm::Attribute::getWithVScaleRangeArgs(
        ctx, range.getMin(), range.getMax()));
  if (func.getCoroutine())
    attrs.addAttribute(llvm::Attribute::PresplitCoroutine);
  fn->addFnAttrs(attrs);
  if (options && !hasUnitAttr(func, UnitAttrKind::RuntimeFunc))
    addLoweringOptionAttrs(*fn);
  if (MemoryEffectsAttr effects = func.getMemoryEffectsAttr())
    fn->setMemoryEffects(convertMemoryEffects(effects));
  return success();
}

llvm::BlockAddress *ModuleLowering::getBlockAddress(BlockAddrInfoAttr label,
                                                    Location loc) {
  auto func = symbols.lookup<FuncOp>(label.getFunc().getAttr());
  if (func && !func.isDeclaration() && labeledFuncs.insert(func).second)
    func.getBody().walk([&](LabelOp op) {
      labels[BlockAddrInfoAttr::get(label.getContext(), func.getSymName(),
                                    op.getLabelAttr())] = op->getBlock();
    });
  Block *block = labels.lookup(label);
  if (!block) {
    emitError(loc) << "undefined label " << label;
    return nullptr;
  }
  llvm::BasicBlock *&result = blocks[block];
  if (!result) {
    result = llvm::BasicBlock::Create(ctx);
    addressedBlocks.insert(block);
  }
  // Only a block in a function has an address.
  if (!result->getParent())
    result->insertInto(llvm::cast<llvm::Function>(
        llvmModule.getNamedValue(func.getSymName())));
  return llvm::BlockAddress::get(result);
}

//===----------------------------------------------------------------------===//
// Metadata
//===----------------------------------------------------------------------===//

llvm::MDNode *ModuleLowering::lowerTBAAType(TBAATypeDescriptorAttr type) {
  if (llvm::MDNode *cached = tbaaTypes.lookup(type))
    return cached;
  llvm::MDBuilder builder(ctx);
  auto createRootChild = [&](StringRef name) {
    auto lang =
        module->getAttrOfType<SourceLanguageAttr>(AttrName::SourceLanguage);
    bool isCXX = lang && (lang.isCXX() || lang.isOpenCLCXX());
    return builder.createTBAAScalarTypeNode(
        name, builder.createTBAARoot(isCXX ? "Simple C++ TBAA"
                                           : "Simple C/C++ TBAA"));
  };
  llvm::MDNode *node;
  if (llvm::isa<TBAAOmnipotentCharAttr>(type)) {
    node = createRootChild("omnipotent char");
  } else if (llvm::isa<TBAAVTablePointerAttr>(type)) {
    node = createRootChild("vtable pointer");
  } else if (auto scalar = llvm::dyn_cast<TBAAScalarAttr>(type)) {
    TBAATypeDescriptorAttr parent = scalar.getParent();
    if (!parent)
      parent = TBAAOmnipotentCharAttr::get(type.getContext());
    node =
        builder.createTBAAScalarTypeNode(scalar.getId(), lowerTBAAType(parent));
  } else {
    auto record = llvm::cast<TBAAStructAttr>(type);
    SmallVector<std::pair<llvm::MDNode *, uint64_t>> members;
    for (TBAAMemberAttr member : record.getMembers())
      members.push_back(
          {lowerTBAAType(member.getTypeDesc()), member.getOffset()});
    node = builder.createTBAAStructTypeNode(record.getId(), members);
  }
  return tbaaTypes[type] = node;
}

llvm::MDNode *ModuleLowering::lowerTBAATag(TBAATagAttr tag) {
  return llvm::MDBuilder(ctx).createTBAAStructTagNode(
      lowerTBAAType(tag.getBase()), lowerTBAAType(tag.getAccess()),
      tag.getOffset());
}

llvm::MDNode *ModuleLowering::lowerTBAAStruct(ArrayAttr fields) {
  SmallVector<llvm::MDBuilder::TBAAStructField> llvmFields;
  for (auto field : fields.getAsRange<TBAAStructFieldAttr>())
    llvmFields.push_back(
        {field.getOffset(), field.getSize(), lowerTBAATag(field.getTag())});
  return llvm::MDBuilder(ctx).createTBAAStructNode(llvmFields);
}

llvm::Metadata *ModuleLowering::getTypeId(StringAttr id, bool internal) {
  if (!internal)
    return llvm::MDString::get(ctx, id.getValue());
  llvm::MDNode *&node = internalTypeIds[id];
  if (!node)
    node = llvm::MDNode::getDistinct(ctx, {});
  return node;
}
