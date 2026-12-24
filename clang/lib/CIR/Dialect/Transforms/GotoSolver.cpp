//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"

using namespace cir;

static void process(FuncOp func, ArrayRef<LabelAttr> globalBlockAddrLabels) {
  OpBuilder builder(func.getContext());
  DenseMap<LabelAttr, Block *> labels;
  SmallVector<GotoOp, 4> gotos;
  SmallVector<IndirectGotoOp> indirectGotos;
  // Address-taken labels in a deterministic order: those referenced from global
  // initializers first (in initializer order), then those taken by a
  // cir.block_address op (in IR order).  A label may be named more than once (a
  // dispatch table can list it twice); a block only needs to be a successor
  // once, so keep the first occurrence.
  llvm::SmallSetVector<LabelAttr, 4> addrTakenLabels(llvm::from_range,
                                                     globalBlockAddrLabels);

  func.getBody().walk([&](Operation *op) {
    if (auto lab = dyn_cast<LabelOp>(op))
      labels.try_emplace(lab.getLabel(), lab->getBlock());
    else if (auto goTo = dyn_cast<GotoOp>(op))
      gotos.push_back(goTo);
    else if (auto indirect = dyn_cast<IndirectGotoOp>(op))
      indirectGotos.push_back(indirect);
    else if (auto blockAddr = dyn_cast<BlockAddressOp>(op))
      addrTakenLabels.insert(blockAddr.getBlockAddrInfo().getLabel());
  });

  // Drop LabelOps whose address is never taken; the rest may be indirect-branch
  // successors and must survive.
  for (auto [label, block] : labels)
    if (!addrTakenLabels.contains(label))
      if (auto labelOp = dyn_cast<LabelOp>(&block->front()))
        labelOp.erase();

  // Resolve regular symbolic gotos to direct branches.
  for (GotoOp goTo : gotos) {
    builder.setInsertionPoint(goTo);
    BrOp::create(builder, goTo.getLoc(), labels[goTo.getLabel()]);
    goTo.erase();
  }

  // A label whose address is merely taken still emits its address constant; an
  // indirect branch is only needed when the function actually branches with a
  // `goto *expr`.
  if (indirectGotos.empty())
    return;

  // Resolve indirect gotos.  FlattenCFG has already merged the nested scopes
  // into one region, so the shared indirect-branch block and its successors all
  // live in func's body now.
  // The shared block represents every `goto *expr` that funnels into it, so
  // fuse their locations.
  SmallVector<Location> gotoLocs;
  for (IndirectGotoOp indirect : indirectGotos)
    gotoLocs.push_back(indirect.getLoc());
  Location loc = builder.getFusedLoc(gotoLocs);
  Type addrType = indirectGotos.front().getAddr().getType();
  Block *indirectGotoBlock = builder.createBlock(
      &func.getBody(), func.getBody().end(), {addrType}, {loc});

  SmallVector<Block *> successors;
  SmallVector<ValueRange> succOperands;
  for (LabelAttr name : addrTakenLabels) {
    Block *dest = labels[name];
    assert(dest && "address-taken label has no cir.label in this function");
    successors.push_back(dest);
    succOperands.push_back(dest->getArguments());
  }
  IndirectBrOp::create(builder, loc, indirectGotoBlock->getArgument(0),
                       /*poison=*/false, succOperands, successors);

  for (IndirectGotoOp indirect : indirectGotos) {
    builder.setInsertionPoint(indirect);
    BrOp::create(builder, indirect.getLoc(), indirectGotoBlock,
                 indirect.getAddr());
    indirect.erase();
  }
}

namespace {
struct GotoSolverPass : Pass {
  GotoSolverPass() : Pass("GotoSolver", "cir-goto-solver") {}
  void runOnModule() override;
};
} // namespace

void GotoSolverPass::runOnModule() {
  if (!getContext()
           .hasCreated<LabelOp, GotoOp, IndirectGotoOp, BlockAddressOp>())
    return;
  // Block addresses also appear in attributes: global initializers and
  // cir.const values. Collect, per target function and in walk order, the
  // labels referenced this way so their LabelOps survive and join the
  // indirect branch's successors.
  //
  // process() collects cir.block_address ops in IR order; this scan covers
  // only attribute-carried addresses. BlockAddressOp stays out so op labels
  // keep their IR-order phase instead of sorting with the attributes.
  DenseMap<StringAttr, llvm::SmallSetVector<LabelAttr, 4>>
      globalBlockAddrLabels;
  if (getContext().hasCreated<BlockAddrInfoAttr, BlockAddrDiffAttr>())
    getModule().walk([&](Operation *op) {
      if (isa<BlockAddressOp>(op))
        return;
      walkBlockAddressLabels(op, [&](StringAttr func, LabelAttr label) {
        globalBlockAddrLabels[func].insert(label);
      });
    });

  for (FuncOp func : getModule().getOps<FuncOp>()) {
    auto it = globalBlockAddrLabels.find(func.getSymNameAttr());
    process(func, it == globalBlockAddrLabels.end() ? ArrayRef<LabelAttr>()
                                                    : it->second.getArrayRef());
  }
}

std::unique_ptr<Pass> cir::createGotoSolverPass() {
  return std::make_unique<GotoSolverPass>();
}
