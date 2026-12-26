//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the cir-target-lowering pass.
//
//===----------------------------------------------------------------------===//

#include "RecordTypeConverter.h"
#include "TargetLowering/LowerModule.h"
#include "TargetLowering/TargetLoweringInfo.h"

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace cir;

namespace {
struct TargetLoweringPass : Pass {
  TargetLoweringPass() : Pass("TargetLowering", "cir-target-lowering") {}
  void runOnModule() override;
};

// Converts LangAddressSpaceAttr → TargetAddressSpaceAttr inside types,
// rebuilding only records that reach a language address space.
class TargetLoweringTypeConverter : public RecordRewritingTypeConverter {
public:
  explicit TargetLoweringTypeConverter(const TargetLoweringInfo &targetInfo)
      : targetInfo(targetInfo) {}

  ptr::MemorySpaceAttrInterface
  lowerAddrSpace(ptr::MemorySpaceAttrInterface addrSpace) const {
    auto langAS = llvm::dyn_cast_if_present<LangAddressSpaceAttr>(addrSpace);
    if (!langAS)
      return addrSpace;
    unsigned targetAS =
        targetInfo.getTargetAddrSpaceFromCIRAddrSpace(langAS.getValue());
    if (targetAS == 0)
      return {};
    return TargetAddressSpaceAttr::get(langAS.getContext(), targetAS);
  }

private:
  bool typeMayChange(Type type) const override {
    auto ptrTy = llvm::dyn_cast<PointerType>(type);
    return ptrTy &&
           llvm::isa_and_present<LangAddressSpaceAttr>(ptrTy.getAddrSpace());
  }
  Type convertChangingType(Type type) override {
    auto ptrTy = llvm::cast<PointerType>(type);
    return PointerType::get(convertType(ptrTy.getPointee()),
                            lowerAddrSpace(ptrTy.getAddrSpace()));
  }

  const TargetLoweringInfo &targetInfo;
};
} // namespace

static void convertSyncScope(Operation op,
                             const TargetLoweringInfo &targetInfo) {
  llvm::TypeSwitch<Operation>(op)
      .Case<LoadOp, StoreOp>([&](auto access) {
        if (std::optional<SyncScopeKind> scope = access.getSyncScope())
          access.setSyncScope(targetInfo.convertSyncScope(*scope));
      })
      .Case<AtomicXchgOp, AtomicCmpXchgOp, AtomicFetchOp>([&](auto atomic) {
        atomic.setSyncScope(targetInfo.convertSyncScope(atomic.getSyncScope()));
      });
}

void TargetLoweringPass::runOnModule() {
  Module mod = getModule();

  std::unique_ptr<LowerModule> lowerModule = createLowerModule(mod);
  assert(lowerModule && "LowerModule shouldn't be null");
  if (!lowerModule->hasTarget()) {
    mod->emitError() << getArgument() << " requires a module with a supported '"
                     << AttrName::Triple << "' attribute";
    return signalPassFailure();
  }

  const TargetLoweringInfo &targetInfo = lowerModule->getTargetLoweringInfo();
  TargetLoweringTypeConverter typeConverter(targetInfo);
  if (getContext().hasNested<LangAddressSpaceAttr>()) {
    typeConverter.foldChangingOps(mod);
    typeConverter.convertModuleTypes(mod);
  }

  Operation::forEachIn(&getContext(), [&](Operation op) {
    convertSyncScope(op, targetInfo);
    // The address space of a global is not inside a type.
    if (auto global = llvm::dyn_cast<GlobalOp>(op))
      global.setAddrSpaceAttr(
          typeConverter.lowerAddrSpace(global.getAddrSpaceAttr()));
  });

  typeConverter.restoreRecordTypeNames();
}

std::unique_ptr<Pass> cir::createTargetLoweringPass() {
  return std::make_unique<TargetLoweringPass>();
}
