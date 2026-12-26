//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowering of the operations with regions: control flow, cleanups, exception
// handling for the Itanium C++ ABI and coroutines. The blocks of a region are
// emitted where the operation is. What its terminators, throwing calls and
// exceptions reach is found in the enclosing scopes.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"

#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/IR/SideEffects.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/Local.h"
#include <deque>

using namespace cir;
using namespace cir::direct;
namespace Intrinsic = llvm::Intrinsic;

//===----------------------------------------------------------------------===//
// Blocks and regions
//===----------------------------------------------------------------------===//

llvm::BasicBlock *FunctionLowering::createBlock() {
  return llvm::BasicBlock::Create(m.ctx);
}

void FunctionLowering::startBlock(llvm::BasicBlock *block) {
  if (block->getParent())
    block->removeFromParent();
  fn.insert(insertBefore ? insertBefore->getIterator() : fn.end(), block);
  b.SetInsertPoint(block);
}

llvm::BasicBlock *FunctionLowering::getBlock(Block block) {
  llvm::BasicBlock *&result = m.blocks[block];
  if (!result)
    result = createBlock();
  return result;
}

// The LLVM block that `block` is about to be lowered to. It exists if a goto or
// the address of a label refers to it. A cleanup is lowered twice, to different
// blocks.
llvm::BasicBlock *FunctionLowering::getNewBlock(Block block) {
  llvm::BasicBlock *&result = m.blocks[block];
  if (!result || (result->getParent() && !m.addressedBlocks.erase(block)))
    result = createBlock();
  return result;
}

// Continues in `block`, the continuation of `op`. That is the end of its
// predecessor if it has only one.
void FunctionLowering::continueIn(llvm::BasicBlock *block, Operation op) {
  llvm::BasicBlock *pred = block->getSinglePredecessor();
  auto *br = pred ? llvm::dyn_cast<llvm::UncondBrInst>(pred->getTerminator())
                  : nullptr;
  // A goto may reach an empty block later.
  if (!br || br == &pred->front() ||
      br->hasMetadata(llvm::LLVMContext::MD_loop)) {
    startBlock(block);
    return;
  }
  if (op)
    for (Value result : op.getResults())
      values[result] =
          llvm::cast<llvm::PHINode>(get(result))->getIncomingValue(0);
  br->eraseFromParent();
  delete block;
  b.SetInsertPoint(pred);
}

// Falls through to `block`, which starts with a label or a case.
void FunctionLowering::enterBlock(llvm::BasicBlock *block) {
  llvm::BasicBlock *pred = b.GetInsertBlock();
  if (pred == deadBlock) {
    pred->eraseFromParent();
    deadBlock = nullptr;
  } else {
    b.CreateBr(block);
  }
  startBlock(block);
}

LogicalResult FunctionLowering::lowerBlock(Block block) {
  for (Operation op : block) {
    if (op.getNumRegions() == 0) {
      if (failed(lowerOp(op)))
        return failure();
      deadBlock = nullptr;
      continue;
    }
    // The operation may erase the block.
    llvm::WeakVH before(b.GetInsertBlock());
    if (failed(lowerOp(op)))
      return failure();
    deadBlock = nullptr;
    llvm::BasicBlock *after = b.GetInsertBlock();
    if (after == before || !after->use_empty() ||
        after->getFirstNonPHIIt() != after->end())
      continue;
    // The operation does not complete. Only a jump reaches what follows it.
    for (Value result : op.getResults())
      values[result] = nullptr;
    while (!after->empty())
      after->front().eraseFromParent();
    if (llvm::none_of(
            llvm::make_range(std::next(op.getIterator()), block.end()),
            [&](Operation o) {
              return jumpTargets.contains(o.getAsOpaquePointer());
            })) {
      after->eraseFromParent();
      b.ClearInsertionPoint();
      return success();
    }
    deadBlock = after;
  }
  return success();
}

// Lowers `region` at the insertion point.
LogicalResult FunctionLowering::lowerRegion(Region region) {
  if (region.hasOneBlock())
    return lowerBlock(region.front());

  // Preorder visits a block after its dominators.
  llvm::df_iterator_default_set<Block> visited;
  SmallVector<Block> order;
  for (Block root : region)
    if (root.isEntryBlock() || jumpTargets.contains(root.getAsOpaquePointer()))
      llvm::append_range(order, llvm::depth_first_ext(root, visited));

  llvm::BasicBlock *end = insertBefore;
  llvm::BasicBlock *entry = b.GetInsertBlock();
  for (Block block : llvm::drop_begin(region)) {
    if (!visited.contains(block))
      continue;
    startBlock(getNewBlock(block));
    for (BlockArgument arg : block.getArguments()) {
      llvm::Type *type = m.convertType(arg.getType(func.getBody()));
      if (!type)
        return m.typeError(arg.getLoc(func.getBody()),
                           arg.getType(func.getBody()));
      values[arg] = b.CreatePHI(type, 0);
    }
  }

  for (Block block : order) {
    Block next = block.getNextNode();
    while (next && !visited.contains(next))
      next = next.getNextNode();
    insertBefore = next ? get(next) : end;
    b.SetInsertPoint(block.isEntryBlock() ? entry : get(block));
    if (Scope *start = blockScopes.lookup(block))
      scope = start;
    if (failed(lowerBlock(block)))
      return failure();
  }
  insertBefore = end;
  return success();
}

// Creates a block with a phi for each result of `op`.
FailureOr<llvm::BasicBlock *>
FunctionLowering::createContinuation(Operation op) {
  llvm::BasicBlock *block = createBlock();
  for (Value result : op.getResults()) {
    llvm::Type *type = m.convertType(result.getType(op));
    if (!type)
      return m.typeError(op.getLoc(), result.getType(op));
    values[result] = llvm::PHINode::Create(type, 2, "", block);
  }
  return block;
}

//===----------------------------------------------------------------------===//
// Scopes
//===----------------------------------------------------------------------===//

// Whether the cleanup need not run when control goes from what it covers to
// `op`.
bool FunctionLowering::covers(const Scope &cleanup, Operation op) {
  if (!isa<CleanupOp>(cleanup.op))
    return cleanup.op.isProperAncestor(op) &&
           !cleanup.cleanup.isAncestor(op.getParentRegion());
  Operation child = cleanup.op.getParentRegion().findAncestorOpInRegion(op);
  if (!child)
    return false;
  if (child.getBlock() == cleanup.op.getBlock())
    return cleanup.op.isBeforeInBlock(child);
  const Scope *start = blockScopes.lookup(child.getBlock());
  return start && start->depth >= cleanup.depth;
}

// Leaves the current region by a terminator, through the cleanups in between.
void FunctionLowering::emitExit(const Exit &exit) {
  LabelOp label = exit.label ? labels.lookup(exit.label) : LabelOp();
  for (Scope *s = scope; s; s = s->parent) {
    if (s->kind == Scope::Cleanup && s->runsOnExit &&
        !(label && covers(*s, label))) {
      s->exits.push_back({exit, b.GetInsertBlock()});
      return;
    }
    if (llvm::BasicBlock *dest = s->dests[exit.kind]) {
      llvm::Instruction *br = b.CreateBr(dest);
      if (dest == s->loopHead)
        br->setMetadata(llvm::LLVMContext::MD_loop, s->loopHints);
      return;
    }
  }
  if (exit.kind == Exit::Goto) {
    b.CreateBr(getBlock(label->getBlock()));
    return;
  }
  assert(exit.kind == Exit::Return && "terminator without a target");
  returns.push_back({exit, b.GetInsertBlock()});
}

LogicalResult FunctionLowering::lower(YieldOp op) {
  llvm::BasicBlock *block = b.GetInsertBlock();
  if (scope->resumed) {
    // The end of a cleanup that an exception entered.
    Exception e = *scope->resumed;
    llvm::SaveAndRestore outer(scope, scope->parent);
    emitResume(e);
    return success();
  }
  if (op.getArgs().empty()) {
    emitExit({Exit::Yield});
    return success();
  }
  if (scope->trueDest && isa<TernaryOp>(op->getParentOp()))
    return emitCondBr(op.getArgs().front(), scope->trueDest, scope->falseDest);
  for (auto [result, arg] :
       llvm::zip_equal(op->getParentOp().getResults(), op.getArgs()))
    llvm::cast<llvm::PHINode>(get(result))->addIncoming(get(arg), block);
  b.CreateBr(scope->dests[Exit::Yield]);
  return success();
}

LogicalResult FunctionLowering::lower(BreakOp op) {
  emitExit({Exit::Break});
  return success();
}

LogicalResult FunctionLowering::lower(ContinueOp op) {
  emitExit({Exit::Continue});
  return success();
}

LogicalResult FunctionLowering::lower(CoReturnOp op) {
  emitExit({Exit::CoReturn});
  return success();
}

LogicalResult FunctionLowering::lower(GotoOp op) {
  Exit exit{Exit::Goto};
  exit.label = op.getLabelAttr();
  emitExit(exit);
  return success();
}

static void emitReturn(llvm::IRBuilderBase &b, llvm::Value *value) {
  if (value)
    b.CreateRet(value);
  else
    b.CreateRetVoid();
}

LogicalResult FunctionLowering::lower(ReturnOp op) {
  Exit exit{Exit::Return};
  if (op.hasOperand()) {
    exit.value = get(op->getOperand(0));
    exit.operand = &op->getOpOperand(0);
  }
  // LLVM requires a musttail call and the return to be adjacent. The frame that
  // cleanups would run in is gone.
  auto call = llvm::dyn_cast_if_present<CallOp>(op->getPrevNode());
  if (call && call.getTailCallKind() == TailCallKind::MustTail)
    emitReturn(b, exit.value);
  else
    emitExit(exit);
  return success();
}

bool cir::direct::isBranchCondition(Operation op) {
  Operation user = op.getNextNode();
  if (!user || op.getNumResults() == 0 || !op.getResult(0).hasOneUse(op) ||
      !llvm::is_contained(user.getOperands(), op.getResult(0)))
    return false;
  if (auto ternary = dyn_cast<TernaryOp>(user))
    return ternary.getCond() == op.getResult(0);
  if (isa<YieldOp>(user))
    return isa<TernaryOp>(user.getParentOp()) &&
           isBranchCondition(user.getParentOp());
  return isa<IfOp, ConditionOp>(user) ||
         (isa<NotOp>(user) && isBranchCondition(user));
}

// The constant that `region` of a cir.ternary yields if it does nothing else.
static std::optional<bool> getYieldedConstant(Region region) {
  Block block = region.front();
  auto constant = dyn_cast<ConstantOp>(block.front());
  if (!constant || !isa<YieldOp>(constant->getNextNode()))
    return std::nullopt;
  return cast<BoolAttr>(constant.getValue()).getValue();
}

// Branches on `cond` without computing the value of its operators, as
// EmitBranchOnBoolExpr in clang/lib/CodeGen/CodeGenFunction.cpp does.
LogicalResult FunctionLowering::emitCondBr(Value cond,
                                           llvm::BasicBlock *trueDest,
                                           llvm::BasicBlock *falseDest) {
  Operation def = cond.getDefiningOp(func.getBody());
  if (auto notOp = dyn_cast_if_present<NotOp>(def);
      notOp && isBranchCondition(notOp))
    return emitCondBr(notOp.getInput(), falseDest, trueDest);
  if (auto ternary = dyn_cast_if_present<TernaryOp>(def);
      ternary && isBranchCondition(ternary)) {
    auto getArm = [&](Region region) {
      std::optional<bool> constant = getYieldedConstant(region);
      return !constant ? createBlock() : *constant ? trueDest : falseDest;
    };
    Region trueRegion = ternary.getTrueRegion();
    Region falseRegion = ternary.getFalseRegion();
    llvm::BasicBlock *trueArm = getArm(trueRegion);
    llvm::BasicBlock *falseArm = getArm(falseRegion);
    if (failed(emitCondBr(ternary.getCond(), trueArm, falseArm)))
      return failure();
    Scope s(*this);
    s.trueDest = trueDest;
    s.falseDest = falseDest;
    if (s.parent) {
      s.loopHead = s.parent->loopHead;
      s.loopHints = s.parent->loopHints;
    }
    if (!getYieldedConstant(trueRegion) &&
        failed(lowerReachable(trueRegion, trueArm)))
      return failure();
    return getYieldedConstant(falseRegion)
               ? success()
               : lowerReachable(falseRegion, falseArm);
  }
  llvm::Instruction *br;
  llvm::Value *v = get(cond);
  if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(v))
    br = b.CreateBr(constant->isOne() ? trueDest : falseDest);
  else
    br = b.CreateCondBr(v, trueDest, falseDest);
  if (scope && scope->loopHead &&
      llvm::is_contained(llvm::successors(br->getParent()), scope->loopHead))
    br->setMetadata(llvm::LLVMContext::MD_loop, scope->loopHints);
  return success();
}

LogicalResult FunctionLowering::lower(ConditionOp op) {
  return emitCondBr(op.getCondition(), scope->trueDest, scope->falseDest);
}

//===----------------------------------------------------------------------===//
// Labels
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(LabelOp op) {
  // A label at the start of a region needs a block of its own.
  if (op->getBlock().isEntryBlock())
    enterBlock(getNewBlock(op->getBlock()));
  return success();
}

LogicalResult FunctionLowering::lower(BlockAddressOp op) {
  if (allocaBlock) {
    auto label = labels.find(op.getBlockAddrInfo().getLabel());
    if (label == labels.end())
      return op.emitError("undefined label");
    llvm::Type *ptr = b.getPtrTy();
    llvm::Value *addr = b.CreateFreeze(llvm::PoisonValue::get(ptr));
    m.ompBlockAddresses.push_back({addr, getBlock(label->second->getBlock())});
    return set(op, addr);
  }
  llvm::BlockAddress *addr =
      m.getBlockAddress(op.getBlockAddrInfoAttr(), op.getLoc());
  return addr ? set(op, addr) : failure();
}

// All of them share one indirectbr.
LogicalResult FunctionLowering::lower(IndirectGotoOp op) {
  if (allocaBlock)
    return op.emitError("NYI: indirect goto in an OpenMP region");
  llvm::Value *addr = get(op.getAddr());
  if (!indirectGoto)
    indirectGoto = llvm::PHINode::Create(addr->getType(), 1, "", createBlock());
  indirectGoto->addIncoming(addr, b.GetInsertBlock());
  b.CreateBr(indirectGoto->getParent());
  return success();
}

// Records `op`, a label or a case, and what is around it.
void FunctionLowering::addJumpTarget(Operation op) {
  for (Operation o = op; o != func; o = o.getParentOp())
    if (!jumpTargets.insert(o.getAsOpaquePointer()).second ||
        !jumpTargets.insert(o.getBlock().getAsOpaquePointer()).second)
      return;
}

// Collects the labels of the function and the ones whose address is taken.
void FunctionLowering::collectLabels() {
  if (!m.funcsWithLabels.contains(func))
    return;
  auto it = m.addressedLabels.find(func.getSymNameAttr());
  if (it != m.addressedLabels.end())
    addressedLabels = it->second;
  func.getBody().walk([&](Operation op) {
    if (auto label = llvm::dyn_cast<LabelOp>(op)) {
      labels.try_emplace(label.getLabelAttr(), label);
      addJumpTarget(label);
    } else if (auto addr = llvm::dyn_cast<BlockAddressOp>(op)) {
      addressedLabels.insert(addr.getBlockAddrInfo().getLabel());
    }
  });
}

void FunctionLowering::emitIndirectBranch() {
  if (!indirectGoto)
    return;
  startBlock(indirectGoto->getParent());
  llvm::IndirectBrInst *br =
      b.CreateIndirectBr(indirectGoto, addressedLabels.size());
  for (LabelAttr label : addressedLabels)
    br->addDestination(getBlock(labels.lookup(label)->getBlock()));
}

//===----------------------------------------------------------------------===//
// Structured control flow
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(IfOp op) {
  llvm::BasicBlock *end = createBlock();
  llvm::BasicBlock *thenBlock = createBlock();
  bool hasElse = !op.getElseRegion().empty();
  llvm::BasicBlock *elseBlock = hasElse ? createBlock() : end;
  if (failed(emitCondBr(op.getCondition(), thenBlock, elseBlock)))
    return failure();

  Scope s(*this);
  s.dests[Exit::Yield] = end;
  if (failed(lowerReachable(op.getThenRegion(), thenBlock)) ||
      (hasElse && failed(lowerReachable(op.getElseRegion(), elseBlock))))
    return failure();
  continueIn(end);
  return success();
}

// Lowers an operation that only runs `body`.
LogicalResult FunctionLowering::lowerInScope(Operation op, Region body) {
  FailureOr<llvm::BasicBlock *> end = createContinuation(op);
  if (failed(end))
    return failure();
  Scope s(*this);
  s.dests[Exit::Yield] = *end;
  if (failed(lowerRegion(body)))
    return failure();
  continueIn(*end, op);
  return success();
}

LogicalResult FunctionLowering::lower(ScopeOp op) {
  return op.isEmpty() ? success() : lowerInScope(op, op.getScopeRegion());
}

LogicalResult FunctionLowering::lower(TernaryOp op) {
  if (isBranchCondition(op))
    return success();
  FailureOr<llvm::BasicBlock *> end = createContinuation(op);
  if (failed(end))
    return failure();
  llvm::BasicBlock *trueBlock = createBlock();
  llvm::BasicBlock *falseBlock = createBlock();
  if (failed(emitCondBr(op.getCond(), trueBlock, falseBlock)))
    return failure();

  Scope s(*this);
  s.dests[Exit::Yield] = *end;
  if (failed(lowerReachable(op.getTrueRegion(), trueBlock)) ||
      failed(lowerReachable(op.getFalseRegion(), falseBlock)))
    return failure();
  continueIn(*end, op);
  return success();
}

// Lowers `region` in `entry`, whose predecessors are known, unless nothing
// reaches it.
LogicalResult FunctionLowering::lowerReachable(Region region,
                                               llvm::BasicBlock *entry) {
  if (entry->use_empty() && llvm::none_of(region, [&](Block block) {
        return jumpTargets.contains(block.getAsOpaquePointer());
      })) {
    delete entry;
    return success();
  }
  continueIn(entry);
  return lowerRegion(region);
}

LogicalResult FunctionLowering::lowerLoop(LoopOpInterface op) {
  Region cond = op.getCond(), body = op.getBody(), step = op.maybeGetStep();
  llvm::BasicBlock *end = createBlock();
  llvm::MDNode *hints =
      m.lowerLoopHints(op.getLoopHintsAttr(), op.getLoopIdAttr());

  if (Region cleanup = op.maybeGetCleanup()) {
    // The cleanup runs after each iteration, which includes the evaluation of
    // the condition and the step.
    llvm::BasicBlock *head = createBlock();
    llvm::BasicBlock *latch = step ? createBlock() : head;
    b.CreateBr(head);
    startBlock(head);

    Scope s(*this);
    s.loopHead = head;
    s.loopHints = hints;
    s.dests[Exit::Break] = end;
    s.dests[Exit::Continue] = latch;
    s.dests[Exit::Yield] = latch;
    Scope cleanupScope(*this, Scope::Cleanup);
    enterCleanup(cleanupScope, op, op.maybeGetCleanupKind(), cleanup);
    {
      Scope s(*this);
      llvm::BasicBlock *bodyBlock = createBlock();
      llvm::BasicBlock *stepBlock = step ? createBlock() : nullptr;
      s.trueDest = bodyBlock;
      s.falseDest = createBlock();
      if (failed(lowerRegion(cond)))
        return failure();
      s.dests[Exit::Yield] = s.dests[Exit::Continue] = stepBlock;
      if (failed(lowerReachable(body, bodyBlock)))
        return failure();
      s.dests[Exit::Yield] = nullptr;
      if (step && failed(lowerReachable(step, stepBlock)))
        return failure();
      if (s.falseDest->use_empty()) {
        delete s.falseDest;
      } else {
        startBlock(s.falseDest);
        emitExit({Exit::Break});
      }
    }
    if (failed(leaveCleanup(cleanupScope)))
      return failure();
    continueIn(cleanupScope.end);
    if (b.GetInsertBlock()->use_empty())
      b.GetInsertBlock()->eraseFromParent();
    else
      emitExit({Exit::Yield});
    if (step && latch->use_empty()) {
      delete latch;
    } else if (step) {
      startBlock(latch);
      b.CreateBr(head)->setMetadata(llvm::LLVMContext::MD_loop, hints);
    }
    continueIn(end);
    return success();
  }

  llvm::BasicBlock *condBlock = createBlock(), *bodyBlock = createBlock();
  llvm::BasicBlock *stepBlock = step ? createBlock() : nullptr;
  Scope s(*this);
  s.loopHead = op.getEntry() == body ? bodyBlock : condBlock;
  s.loopHints = hints;
  s.trueDest = bodyBlock;
  s.falseDest = end;
  b.CreateBr(s.loopHead);
  startBlock(condBlock);
  if (failed(lowerRegion(cond)))
    return failure();

  s.dests[Exit::Break] = end;
  s.dests[Exit::Continue] = s.dests[Exit::Yield] = step ? stepBlock : condBlock;
  // The body may have been merged into another block.
  if (s.loopHead == bodyBlock)
    s.loopHead = nullptr;
  if (failed(lowerReachable(body, bodyBlock)))
    return failure();
  s.dests[Exit::Yield] = condBlock;
  if (step && failed(lowerReachable(step, stepBlock)))
    return failure();
  continueIn(end);
  return success();
}

LogicalResult FunctionLowering::lower(ForOp op) { return lowerLoop(op); }
LogicalResult FunctionLowering::lower(WhileOp op) { return lowerLoop(op); }
LogicalResult FunctionLowering::lower(DoWhileOp op) { return lowerLoop(op); }

//===----------------------------------------------------------------------===//
// cir.switch
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lower(SwitchOp op) {
  Region body = op.getBody();
  if (body.hasOneBlock() && body.front().without_terminator().empty())
    return success();

  llvm::BasicBlock *end = createBlock(), *defaultDest = end;
  SmallVector<std::pair<APInt, llvm::BasicBlock *>, 8> values;
  struct Range {
    APInt low, high;
    llvm::BasicBlock *dest;
  };
  SmallVector<Range> ranges;
  SmallVector<CaseOp> cases;
  op.collectCases(cases);
  for (CaseOp caseOp : cases) {
    llvm::BasicBlock *dest = createBlock();
    caseBlocks[caseOp] = dest;
    addJumpTarget(caseOp);
    auto labels = caseOp.getValue().getAsRange<IntAttr>();
    switch (caseOp.getKind()) {
    case CaseOpKind::Default:
      defaultDest = dest;
      break;
    case CaseOpKind::Range:
      ranges.push_back({(*labels.begin()).getValue(),
                        (*std::next(labels.begin())).getValue(), dest});
      break;
    case CaseOpKind::Anyof:
    case CaseOpKind::Equal:
      for (IntAttr label : labels)
        values.push_back({label.getValue(), dest});
      break;
    }
  }

  llvm::Value *cond = get(op.getCondition());
  llvm::SwitchInst *inst = b.CreateSwitch(cond, defaultDest, values.size());

  // Compare with the ranges that are too large for the switch.
  bool isSigned = op.getCondition().getType(op).isSigned();
  for (const auto &[low, high, dest] : ranges) {
    if (isSigned ? low.sgt(high) : low.ugt(high))
      continue;
    // The threshold of classic codegen.
    APInt size = high - low;
    if (size.ult(64)) {
      APInt value = low;
      for (uint64_t n = size.getZExtValue() + 1; n != 0; --n)
        values.push_back({value++, dest});
      continue;
    }
    startBlock(createBlock());
    llvm::Value *inRange =
        b.CreateICmpULE(b.CreateSub(cond, b.getInt(low)), b.getInt(size));
    b.CreateCondBr(inRange, dest, inst->getDefaultDest());
    inst->setDefaultDest(b.GetInsertBlock());
  }
  for (const auto &[value, dest] : values)
    inst->addCase(b.getInt(value), dest);

  Scope s(*this);
  s.dests[Exit::Yield] = s.dests[Exit::Break] = end;
  // Nothing before the first case is reachable.
  deadBlock = createBlock();
  startBlock(deadBlock);
  if (failed(lowerRegion(body)))
    return failure();
  startBlock(end);
  return success();
}

LogicalResult FunctionLowering::lower(CaseOp op) {
  enterBlock(caseBlocks.lookup(op));
  llvm::BasicBlock *end = createBlock();
  Scope s(*this);
  s.dests[Exit::Yield] = end;
  if (failed(lowerRegion(op.getCaseRegion())))
    return failure();
  continueIn(end);
  return success();
}

//===----------------------------------------------------------------------===//
// Cleanups
//===----------------------------------------------------------------------===//

const FunctionLowering::SlotWrites &FunctionLowering::getWrites(Value slot) {
  auto [it, inserted] = slotWrites.try_emplace(slot);
  SlotWrites &writes = it->second;
  if (!inserted)
    return writes;
  for (OpOperand *use : users.getUses(slot)) {
    Operation user = use->getOwner();
    if (isa<LoadOp>(user))
      continue;
    auto store = dyn_cast<StoreOp>(user);
    if (store ? store.getValue() == slot
              : !isa<LifetimeStartOp, LifetimeEndOp>(user)) {
      writes.escapes = true;
      break;
    }
    // If a block has an entry, the blocks around it have one for it.
    for (Operation op = user; !isa<FuncOp>(op); op = op.getParentOp()) {
      auto [last, isFirst] = writes.last.try_emplace(op.getBlock(), op);
      if (!isFirst) {
        if (last->second.isBeforeInBlock(op))
          last->second = op;
        break;
      }
    }
  }
  return writes;
}

// Whether the slot that `load` reads may change before the end of `cleanup`:
// its address escapes, or a store or lifetime marker on it runs after the load.
bool FunctionLowering::mayChangeBeforeEnd(LoadOp load, Region cleanup) {
  const SlotWrites &writes = getWrites(load.getAddr());
  if (writes.escapes || llvm::any_of(cleanup, [&](Block block) {
        return writes.last.contains(block);
      }))
    return true;
  Operation last = writes.last.lookup(load->getBlock());
  return last && load->isBeforeInBlock(last);
}

// The load of the returned value if it is a simple one from a static alloca, in
// the block that returns, and has no other use.
static LoadOp getSlotLoad(OpOperand *operand) {
  auto load = operand->get().getDefiningOp<LoadOp>(operand->getOwner());
  if (!load || load.isVolatileOrAtomic() || !operand->get().hasOneUse(load) ||
      load->getBlock() != operand->getOwner().getBlock())
    return {};
  auto alloca = load.getAddr().getDefiningOp<AllocaOp>(load);
  return alloca && !alloca.isDynamic() ? load : LoadOp();
}

// Erases a load that is repeated elsewhere, with the conversion of its result.
static void eraseLoad(llvm::Value *value) {
  auto *inst = llvm::cast<llvm::Instruction>(value);
  while (!llvm::isa<llvm::LoadInst>(inst)) {
    auto *operand = llvm::cast<llvm::Instruction>(inst->getOperand(0));
    inst->eraseFromParent();
    inst = operand;
  }
  inst->eraseFromParent();
}

// Joins `exits` that have the same destination into one that leaves after
// `cleanup`. A value to return that does not dominate the end of the cleanup is
// kept in a slot.
FunctionLowering::Exit FunctionLowering::mergeExits(ArrayRef<PendingExit> exits,
                                                    Region cleanup) {
  Exit exit = exits.front().exit;
  if (!exit.value ||
      (exits.size() == 1 && llvm::isa<llvm::Constant>(exit.value)))
    return exit;
  if (exits.size() == 1 && exit.slot) {
    eraseLoad(exit.value);
    exit.value = nullptr;
    return exit;
  }
  // Several returns usually load the same slot.
  if (llvm::all_of(exits, [&](const PendingExit &pending) {
        if (pending.exit.slot)
          return false;
        LoadOp load = getSlotLoad(pending.exit.operand);
        return load && !mayChangeBeforeEnd(load, cleanup) &&
               load.getAddr() == exit.operand->get()
                                     .getDefiningOp<LoadOp>(func.getBody())
                                     .getAddr();
      })) {
    for (const PendingExit &pending : exits)
      eraseLoad(pending.exit.value);
    exit.value = nullptr;
    return exit;
  }
  Type type = exit.operand->get().getType(func.getBody());
  exit.slot = createEntryAlloca(m.convertTypeForMemory(type),
                                m.dl.getABITypeAlign(type));
  for (const PendingExit &pending : exits) {
    b.SetInsertPoint(pending.from);
    b.CreateAlignedStore(emitToMemory(pending.exit.value, type), exit.slot,
                         getMemoryAlign(type));
  }
  return exit;
}

// Emits `exit`, which mergeExits returned, after the cleanup.
LogicalResult FunctionLowering::emitMergedExit(Exit exit) {
  if (exit.slot) {
    Type type = exit.operand->get().getType(func.getBody());
    exit.value =
        emitFromMemory(b.CreateAlignedLoad(m.convertTypeForLoadStore(type),
                                           exit.slot, getMemoryAlign(type)),
                       type);
  } else if (exit.operand && !exit.value) {
    if (failed(lowerOp(exit.operand->get().getDefiningOp(func.getBody()))))
      return failure();
    exit.value = get(exit.operand->get());
  }
  emitExit(exit);
  return success();
}

// Emits `body` with a cleanup that runs, depending on `kind`, when control or
// an exception leaves it.
//
//   body -> normal cleanup -> dispatch, if the exits have several destinations
//      \--> landing pad -> cleanup -> enclosing handler or resume
void FunctionLowering::enterCleanup(Scope &s, Operation op,
                                    CleanupKindAttr kind, Region cleanup) {
  s.end = createBlock();
  s.op = op;
  s.cleanup = cleanup;
  s.runsOnExit = kind.isNormal();
  if (!s.runsOnExit)
    s.dests[Exit::Yield] = s.end;
  s.isEH = kind.isEH();
  // Lifetime markers alone are not worth a landing pad.
  s.catches |= s.isEH && !isLifetimeMarkerOnly(cleanup);
  s.invokes = s.isEH && s.catches;
}

// Emits the cleanup and continues in `s.end`.
LogicalResult FunctionLowering::leaveCleanup(Scope &s) {
  Region cleanup = s.cleanup;
  s.pop();

  if (!s.exits.empty()) {
    // As in classic codegen, only exits to different places need a dispatch.
    SmallVector<SmallVector<PendingExit, 2>> groups;
    llvm::stable_sort(s.exits, [](const PendingExit &x, const PendingExit &y) {
      return x.exit.kind == Exit::Yield && y.exit.kind != Exit::Yield;
    });
    for (const PendingExit &pending : s.exits) {
      auto *it = llvm::find_if(groups, [&](ArrayRef<PendingExit> group) {
        return group.front().exit.kind == pending.exit.kind &&
               group.front().exit.label == pending.exit.label;
      });
      if (it == groups.end())
        it = groups.insert(it, SmallVector<PendingExit, 2>());
      it->push_back(pending);
    }

    llvm::BasicBlock *cleanupBlock = createBlock();
    llvm::BasicBlock *dispatch = createBlock();
    llvm::AllocaInst *slot = groups.size() > 1 ? getCleanupDestSlot() : nullptr;
    SmallVector<Exit> exits;
    for (auto [i, group] : llvm::enumerate(groups)) {
      exits.push_back(mergeExits(group, cleanup));
      for (const PendingExit &pending : group) {
        b.SetInsertPoint(pending.from);
        if (slot)
          b.CreateAlignedStore(b.getInt32(i), slot, slot->getAlign());
        b.CreateBr(cleanupBlock);
      }
    }
    continueIn(cleanupBlock);
    {
      Scope s(*this);
      s.dests[Exit::Yield] = dispatch;
      if (failed(lowerRegion(cleanup)))
        return failure();
    }

    continueIn(dispatch);
    auto emit = [&](const Exit &exit) -> LogicalResult {
      if (exit.kind != Exit::Yield)
        return emitMergedExit(exit);
      b.CreateBr(s.end);
      return success();
    };
    if (!slot) {
      if (failed(emit(exits.front())))
        return failure();
    } else {
      SmallVector<llvm::BasicBlock *> dests;
      for (size_t i = 0; i != exits.size(); ++i)
        dests.push_back(createBlock());
      llvm::SwitchInst *inst = b.CreateSwitch(
          b.CreateAlignedLoad(b.getInt32Ty(), slot, slot->getAlign()),
          dests.back(), exits.size() - 1);
      for (auto [i, dest] : llvm::enumerate(llvm::drop_end(dests)))
        inst->addCase(b.getInt32(i), dest);
      for (auto [exit, dest] : llvm::zip(exits, dests)) {
        startBlock(dest);
        if (failed(emit(exit)))
          return failure();
      }
    }
  }

  if (failed(emitLandingPad(s)))
    return failure();
  if (s.handler.block) {
    startHandler(s.handler);
    // An exception that leaves a cleanup during unwinding calls std::terminate.
    Scope terminate(*this, Scope::Terminate);
    terminate.resumed = &s.handler.exception;
    if (failed(lowerRegion(cleanup)))
      return failure();
  }
  return success();
}

LogicalResult FunctionLowering::lower(CleanupOp op) {
  if (Scope *s = cleanupScopes.lookup(op))
    scope = s;
  return success();
}

LogicalResult FunctionLowering::lower(CleanupScopeOp op) {
  // Deactivated cleanups leave dead scopes.
  if (scope && scope->kind == Scope::Cleanup && isOpTriviallyDead(op))
    return success();
  // A jump may enter a block before the cleanups that cover it are visited, so
  // enter them all.
  Region body = op.getBodyRegion();
  llvm::SaveAndRestore outer(scope);
  Scope plain(*this);
  std::deque<Scope> cleanups;
  SmallVector<std::pair<Block, Scope *>, 0> starts;
  for (Block block : body) {
    if (!block.isEntryBlock())
      starts.push_back({block, scope});
    for (Operation o : block) {
      auto cleanup = dyn_cast<CleanupOp>(o);
      if (!cleanup || isa<YieldOp>(cleanup.getCleanupRegion().front().front()))
        continue;
      Scope &s = cleanups.emplace_back(*this, Scope::Cleanup);
      enterCleanup(s, cleanup, cleanup.getCleanupKindAttr(),
                   cleanup.getCleanupRegion());
      cleanupScopes[cleanup] = &s;
    }
  }
  if (cleanups.empty()) {
    plain.pop();
    return lowerInScope(op, body);
  }
  blockScopes.insert(starts.begin(), starts.end());
  llvm::BasicBlock *end = plain.dests[Exit::Yield] = cleanups.front().end;
  scope = &plain;
  if (failed(lowerRegion(body)))
    return failure();

  for (Scope &s : llvm::reverse(cleanups)) {
    if (failed(leaveCleanup(s)))
      return failure();
    if (s.end == end) {
      continueIn(end);
    } else if (s.end->use_empty()) {
      delete s.end;
      b.ClearInsertionPoint();
    } else {
      continueIn(s.end);
      emitExit({Exit::Yield});
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Exceptions
//===----------------------------------------------------------------------===//

// Where a call that throws unwinds to. Null if that is the caller.
llvm::BasicBlock *FunctionLowering::getUnwindDest() {
  Scope *s = !scope || scope->invokes ? scope : scope->outerInvokes;
  if (!s)
    return nullptr;
  llvm::BasicBlock *&landingPad =
      s->kind == Scope::Terminate ? terminateLandingPad : s->landingPad;
  if (!landingPad)
    landingPad = createBlock();
  return landingPad;
}

FunctionLowering::ExceptionBlock
FunctionLowering::createExceptionBlock(llvm::BasicBlock *block) {
  auto *ptr = llvm::PHINode::Create(m.getPtrTy(), 2, "", block);
  auto *typeId = llvm::PHINode::Create(b.getInt32Ty(), 2, "", block);
  return {block, {ptr, typeId}};
}

void FunctionLowering::addPredecessor(const ExceptionBlock &dest,
                                      const Exception &e) {
  llvm::BasicBlock *from = b.GetInsertBlock();
  llvm::cast<llvm::PHINode>(dest.exception.ptr)->addIncoming(e.ptr, from);
  llvm::cast<llvm::PHINode>(dest.exception.typeId)->addIncoming(e.typeId, from);
}

// Continues in `handler`, which gets no more predecessors.
void FunctionLowering::startHandler(ExceptionBlock &handler) {
  if (handler.block == b.GetInsertBlock())
    return;
  if (llvm::BasicBlock *pred = handler.block->getSinglePredecessor())
    for (llvm::Value **value :
         {&handler.exception.ptr, &handler.exception.typeId}) {
      auto *phi = llvm::cast<llvm::PHINode>(*value);
      *value = phi->getIncomingValueForBlock(pred);
      phi->eraseFromParent();
    }
  continueIn(handler.block);
}

// Continues with the next handler or cleanup, or in the caller.
void FunctionLowering::emitResume(const Exception &e) {
  for (Scope *s = scope; s; s = s->parent) {
    if (!s->isEH)
      continue;
    ExceptionBlock &handler =
        s->kind == Scope::Terminate ? terminateHandler : s->handler;
    if (!handler.block)
      handler = createExceptionBlock(createBlock());
    addPredecessor(handler, e);
    b.CreateBr(handler.block);
    return;
  }
  llvm::Value *pad = llvm::PoisonValue::get(
      llvm::StructType::get(m.getPtrTy(), b.getInt32Ty()));
  pad = b.CreateInsertValue(pad, e.ptr, 0);
  pad = b.CreateInsertValue(pad, e.typeId, 1);
  b.CreateResume(pad);
}

// Creates a landing pad for the exceptions that `s` and the scopes around it
// are interested in.
FailureOr<FunctionLowering::Exception>
FunctionLowering::createLandingPad(const Scope &from) {
  if (fn.getParent()->getTargetTriple().isWindowsMSVCEnvironment())
    return func.emitError(
        "exception handling is not yet implemented for the Microsoft ABI");
  bool cleanup = false, catchAll = false, hasFilter = false;
  SmallVector<llvm::Constant *> clauses, filter;
  auto addTypeInfo = [&](Attribute type, auto &infos) {
    infos.push_back(m.getGlobalValue(cast<GlobalViewAttr>(type).getSymbol(),
                                     func.getLoc()));
    return infos.back() != nullptr;
  };
  for (const Scope *s = &from; s && !catchAll;
       s = cleanup ? s->outerHandler : s->parent) {
    if (!s->isEH)
      continue;
    if (s->kind == Scope::Terminate) {
      catchAll = !hasFilter;
      break;
    }
    if (s->kind == Scope::Cleanup) {
      cleanup = true;
      continue;
    }
    auto tryOp = cast<TryOp>(s->op);
    cleanup |= s == &from && tryOp.getCleanup();
    for (Attribute type : tryOp.getHandlerTypesAttr()) {
      if (isa<CatchAllAttr>(type)) {
        catchAll = true;
      } else if (hasFilter) {
        // Nothing gets past the filter.
      } else if (auto permitted = dyn_cast<EhFilterAttr>(type)) {
        hasFilter = true;
        for (Attribute type : permitted.getPermittedTypes())
          if (!addTypeInfo(type, filter))
            return failure();
      } else if (isa<GlobalViewAttr>(type) && !addTypeInfo(type, clauses)) {
        return failure();
      }
    }
  }
  if (hasFilter)
    clauses.push_back(llvm::ConstantArray::get(
        llvm::ArrayType::get(m.getPtrTy(), filter.size()), filter));
  else if (catchAll || (clauses.empty() && !cleanup))
    clauses.push_back(llvm::ConstantPointerNull::get(m.getPtrTy()));

  llvm::LandingPadInst *pad = b.CreateLandingPad(
      llvm::StructType::get(m.getPtrTy(), b.getInt32Ty()), clauses.size());
  for (llvm::Constant *clause : clauses)
    pad->addClause(clause);
  // The catch-all clause already stops the search in this frame.
  pad->setCleanup(cleanup && !catchAll);
  hasLandingPad = true;
  Exception e;
  e.ptr = b.CreateExtractValue(pad, 0);
  e.typeId = b.CreateExtractValue(pad, 1);
  return e;
}

// Emits the landing pad of `s`, if a call uses it, with a branch to the
// handler.
LogicalResult FunctionLowering::emitLandingPad(Scope &s) {
  if (!s.landingPad)
    return success();
  startBlock(s.landingPad);
  FailureOr<Exception> e = createLandingPad(s);
  if (failed(e))
    return failure();
  if (!s.handler.block) {
    s.handler = {b.GetInsertBlock(), *e};
    return success();
  }
  addPredecessor(s.handler, *e);
  b.CreateBr(s.handler.block);
  return success();
}

void FunctionLowering::emitTerminateCall(const Exception &e) {
  llvm::CallInst *call = b.CreateCall(m.getTerminateFunction(fn), e.ptr);
  call->setDoesNotThrow();
  call->setDoesNotReturn();
  b.CreateUnreachable();
}

// Emits what the exceptions of all terminate scopes reach.
LogicalResult FunctionLowering::emitTerminateBlocks() {
  if (terminateLandingPad) {
    startBlock(terminateLandingPad);
    FailureOr<Exception> e = createLandingPad(Scope(*this, Scope::Terminate));
    if (failed(e))
      return failure();
    emitTerminateCall(*e);
  }
  if (terminateHandler.block) {
    startHandler(terminateHandler);
    emitTerminateCall(terminateHandler.exception);
  }
  return success();
}

LogicalResult FunctionLowering::lower(TryOp op) {
  ArrayAttr types = op.getHandlerTypesAttr();
  llvm::BasicBlock *end = createBlock();
  Scope s(*this, Scope::Try);
  s.op = op;
  s.dests[Exit::Yield] = end;
  s.isEH = s.invokes = types && !types.empty();
  s.catches |= s.isEH && !llvm::all_of(types, llvm::IsaPred<UnwindAttr>);
  if (failed(lowerRegion(op.getTryRegion())))
    return failure();
  s.pop();
  if (failed(emitLandingPad(s)))
    return failure();
  // Without an exception to handle, the handlers are dead.
  if (!s.handler.block) {
    continueIn(end);
    return success();
  }

  SmallVector<ExceptionBlock> handlers;
  for (unsigned i = 0; i != types.size(); ++i)
    handlers.push_back(createExceptionBlock(createBlock()));

  // Compare the type with that of each handler.
  ExceptionBlock *defaultDest = nullptr, *filterDest = nullptr;
  EhFilterAttr filter;
  SmallVector<std::pair<GlobalViewAttr, ExceptionBlock *>> typed;
  for (auto [type, handler] : llvm::zip_equal(types, handlers)) {
    if (isa<CatchAllAttr, UnwindAttr>(type)) {
      defaultDest = &handler;
    } else if (auto permitted = dyn_cast<EhFilterAttr>(type)) {
      filter = permitted;
      defaultDest = &handler;
    } else if (isa<EhUnexpectedAttr>(type)) {
      filterDest = &handler;
    } else {
      typed.push_back({cast<GlobalViewAttr>(type), &handler});
    }
  }
  startHandler(s.handler);
  Exception e = s.handler.exception;
  auto branchTo = [&](const ExceptionBlock &dest) {
    addPredecessor(dest, e);
    return dest.block;
  };
  for (auto [i, typedHandler] : llvm::enumerate(typed)) {
    llvm::Value *info =
        m.getGlobalValue(typedHandler.first.getSymbol(), op.getLoc());
    if (!info)
      return failure();
    llvm::Value *id =
        allocaBlock ? m.createOMPTypeId(b, info)
                    : b.CreateIntrinsicWithoutFolding(
                          Intrinsic::eh_typeid_for, {info->getType()}, {info});
    llvm::Value *isCaught = b.CreateICmpEQ(e.typeId, id);
    llvm::BasicBlock *dest = branchTo(*typedHandler.second);
    if (i + 1 == typed.size() && !filter) {
      b.CreateCondBr(isCaught, dest, branchTo(*defaultDest));
      break;
    }
    llvm::BasicBlock *next = createBlock();
    b.CreateCondBr(isCaught, dest, next);
    startBlock(next);
  }
  if (filter) {
    if (filter.getPermittedTypes().empty()) {
      b.CreateBr(branchTo(*filterDest));
    } else {
      llvm::Value *isUnexpected = b.CreateICmpSLT(e.typeId, b.getInt32(0));
      llvm::BasicBlock *dest = branchTo(*filterDest);
      b.CreateCondBr(isUnexpected, dest, branchTo(*defaultDest));
    }
  } else if (typed.empty()) {
    b.CreateBr(branchTo(*defaultDest));
  }

  Scope handlerScope(*this);
  handlerScope.dests[Exit::Yield] = end;
  for (auto [region, handler] :
       llvm::zip_equal(op.getHandlerRegions(), handlers)) {
    // Every exception matches an empty filter or a type.
    if (handler.block->use_empty()) {
      delete handler.block;
      continue;
    }
    startHandler(handler);
    exceptions[region.front().getArgument(0)] = handler.exception;
    if (failed(lowerRegion(region)))
      return failure();
  }
  startBlock(end);
  return success();
}

LogicalResult FunctionLowering::lower(ResumeOp op) {
  emitResume(exceptions.lookup(op.getEhToken()));
  return success();
}

LogicalResult FunctionLowering::lower(EhTerminateOp op) {
  emitTerminateCall(exceptions.lookup(op.getEhToken()));
  return success();
}

LogicalResult FunctionLowering::lower(EhUnexpectedOp op) {
  llvm::CallInst *call = b.CreateCall(
      m.getRuntimeFunction(
          fn, "__cxa_call_unexpected",
          llvm::FunctionType::get(b.getVoidTy(), m.getPtrTy(), false)),
      exceptions.lookup(op.getEhToken()).ptr);
  call->setDoesNotReturn();
  b.CreateUnreachable();
  return success();
}

LogicalResult FunctionLowering::lower(BeginCatchOp op) {
  values[op.getExnPtr()] =
      b.CreateCall(m.getRuntimeFunction(fn, "__cxa_begin_catch",
                                        llvm::FunctionType::get(
                                            m.getPtrTy(), m.getPtrTy(), false)),
                   exceptions.lookup(op.getEhToken()).ptr);
  return success();
}

LogicalResult FunctionLowering::lower(EndCatchOp op) {
  b.CreateCall(m.getRuntimeFunction(
      fn, "__cxa_end_catch", llvm::FunctionType::get(b.getVoidTy(), false)));
  return success();
}

LogicalResult FunctionLowering::lower(InitCatchParamOp op) {
  llvm::Value *exn = get(op.getExnPtr()), *param = get(op.getParamAddr());
  Type type = cast<PointerType>(op.getParamAddr().getType(op)).getPointee();
  llvm::Align ptrAlign = m.llvmModule.getDataLayout().getPointerABIAlignment(0);
  switch (op.getKind()) {
  case InitCatchKind::Reference:
  case InitCatchKind::Pointer:
    b.CreateAlignedStore(exn, param, ptrAlign);
    return success();
  case InitCatchKind::ReferenceToPointer:
  case InitCatchKind::NonTrivialCopy:
    // cir.construct_catch_param has initialized it.
    return success();
  case InitCatchKind::ReferenceToRecordPointer: {
    // Bind the reference to a copy of the adjusted pointer.
    llvm::AllocaInst *copy = createEntryAlloca(m.getPtrTy(), ptrAlign);
    b.CreateAlignedStore(exn, copy, ptrAlign);
    b.CreateAlignedStore(copy, param, ptrAlign);
    return success();
  }
  case InitCatchKind::TrivialCopy: {
    llvm::Align align(m.dl.getTypeLanguageAlignment(type));
    b.CreateMemCpy(param, align, exn, align,
                   b.getInt64(m.dl.getTypeSize(type).getFixedValue()));
    return success();
  }
  case InitCatchKind::Scalar: {
    llvm::Align align = getMemoryAlign(type);
    llvm::Value *value = emitFromMemory(
        b.CreateAlignedLoad(m.convertTypeForLoadStore(type), exn, align), type);
    b.CreateAlignedStore(emitToMemory(value, type), param, align);
    return success();
  }
  case InitCatchKind::Objc:
    break;
  }
  llvm_unreachable("InitCatchParam: ObjCLifetime is NYI");
}

LogicalResult FunctionLowering::lower(ConstructCatchParamOp op) {
  llvm::Value *exn = exceptions.lookup(op.getEhToken()).ptr;
  if (op.getKind() == InitCatchKind::ReferenceToPointer) {
    // The reference binds to the pointer in the exception object, which follows
    // the _Unwind_Exception header.
    assert(!MissingFeatures::sizeOfUnwindException());
    b.CreateAlignedStore(
        b.CreateConstGEP1_32(b.getInt8Ty(), exn, 32), get(op.getParamAddr()),
        m.llvmModule.getDataLayout().getPointerABIAlignment(0));
    return success();
  }
  if (op.getKind() != InitCatchKind::NonTrivialCopy)
    return op.emitOpError("only reference_to_pointer and non_trivial_copy "
                          "kinds are supported");

  // Emit the body of the function that copies the exception object here. An
  // exception in it calls std::terminate.
  auto thunk = m.symbols.lookup<FuncOp>(op.getCopyFnAttr().getAttr());
  if (!thunk)
    return op.emitError("could not resolve catch-copy thunk symbol");
  if (thunk.isDeclaration())
    return op.emitError("catch-copy thunk has no body to inline");
  llvm::CallInst *object =
      b.CreateCall(m.getRuntimeFunction(fn, "__cxa_get_exception_ptr",
                                        llvm::FunctionType::get(
                                            m.getPtrTy(), m.getPtrTy(), false)),
                   exn);
  object->setDoesNotThrow();
  values[thunk.getArgument(0)] = get(op.getParamAddr());
  values[thunk.getArgument(1)] = object;

  llvm::BasicBlock *end = createBlock();
  Scope s(*this, Scope::Terminate);
  s.dests[Exit::Return] = end;
  llvm::SaveAndRestore inlining(isInlining, true);
  if (failed(lowerRegion(thunk.getBody())))
    return failure();
  s.pop();
  continueIn(end);
  return success();
}

//===----------------------------------------------------------------------===//
// Coroutines
//===----------------------------------------------------------------------===//

// The regions follow each other:
//
//   initial suspend -> body -> final suspend -> destroy -> exit
//
// cir.co_return continues at the final suspend. A suspended coroutine that is
// destroyed continues at the destroy region, which frees the frame, and one
// that stays suspended at the exit region.
LogicalResult FunctionLowering::lower(CoroutineOp op) {
  assert(!MissingFeatures::coroUnwindRegion());
  assert(!MissingFeatures::coroGetRetObjManager());
  Region regions[] = {op.getInitialSuspend(), op.getBody(),
                      op.getFinalSuspend(), op.getDestroy(), op.getExit()};
  llvm::BasicBlock *blocks[6];
  for (llvm::BasicBlock *&block : llvm::drop_begin(blocks))
    block = createBlock();

  Scope s(*this);
  s.dests[Exit::CoReturn] = blocks[2];
  s.dests[Exit::CoroDestroy] = blocks[3];
  s.coroutineExit = blocks[4];
  for (auto [i, region] : llvm::enumerate(regions)) {
    s.dests[Exit::Yield] = blocks[i + 1];
    if (failed(lowerRegion(region)))
      return failure();
    continueIn(blocks[i + 1]);
  }
  return success();
}

// The regions are `ready`, `suspend` and `resume`. The coroutine is resumed
// right away if the awaiter is ready. Otherwise the result of
// llvm.coro.suspend says what happens to it: 0 resumes it, 1 destroys it, and
// anything else leaves it suspended.
LogicalResult FunctionLowering::lower(AwaitOp op) {
  llvm::BasicBlock *suspend = createBlock();
  llvm::BasicBlock *resume = createBlock(), *end = createBlock();
  Scope s(*this);
  s.trueDest = resume;
  s.falseDest = suspend;
  if (failed(lowerRegion(op.getReady())))
    return failure();

  // The coroutine counts as suspended before await_suspend() runs, which may
  // resume it.
  startBlock(suspend);
  s.op = op;
  s.coroutineSave = b.CreateIntrinsicWithoutFolding(
      Intrinsic::coro_save, {}, {llvm::ConstantPointerNull::get(m.getPtrTy())});
  if (failed(lowerRegion(op.getSuspend())))
    return failure();

  s.dests[Exit::Yield] = end;
  startBlock(resume);
  if (failed(lowerRegion(op.getResume())))
    return failure();
  startBlock(end);
  return success();
}

LogicalResult FunctionLowering::lower(CoroSuspendPoint op) {
  Scope &await = *scope;
  if (Value cond = op.getCond()) {
    llvm::BasicBlock *suspend = createBlock();
    b.CreateCondBr(get(cond), suspend, await.trueDest);
    startBlock(suspend);
  }
  // A coroutine at its final suspend point can only be destroyed.
  bool isFinal = cast<AwaitOp>(await.op).getKind() == AwaitKind::Final;
  llvm::Value *result = b.CreateIntrinsicWithoutFolding(
      Intrinsic::coro_suspend, {}, {await.coroutineSave, b.getInt1(isFinal)});
  llvm::BasicBlock *destroy = createBlock(), *suspended = createBlock();
  llvm::SwitchInst *inst = b.CreateSwitch(result, suspended, 2);
  inst->addCase(b.getInt8(0), await.trueDest);
  inst->addCase(b.getInt8(1), destroy);
  startBlock(destroy);
  emitExit({Exit::CoroDestroy});
  startBlock(suspended);
  Scope *coroutine = scope;
  while (!coroutine->coroutineExit)
    coroutine = coroutine->parent;
  b.CreateBr(coroutine->coroutineExit);
  return success();
}

//===----------------------------------------------------------------------===//
// Functions
//===----------------------------------------------------------------------===//

// Creates an alloca at the start of the function.
llvm::AllocaInst *FunctionLowering::createEntryAlloca(llvm::Type *type,
                                                      llvm::Align align) {
  llvm::BasicBlock &entry = getAllocaBlock();
  auto *alloca = new llvm::AllocaInst(
      type, m.llvmModule.getDataLayout().getAllocaAddrSpace(), nullptr, align,
      "", entry.begin());
  if (!lastAlloca)
    lastAlloca = alloca;
  return alloca;
}

// The slot for the number of the exit that runs a cleanup.
llvm::AllocaInst *FunctionLowering::getCleanupDestSlot() {
  if (!cleanupDestSlot)
    cleanupDestSlot = createEntryAlloca(b.getInt32Ty(), llvm::Align(4));
  return cleanupDestSlot;
}

// Allocas belong in the entry block, where SROA looks for them. The ones that
// start the function come first.
LogicalResult FunctionLowering::lower(AllocaOp op) {
  if (op.isDynamic())
    return emitAlloca(op);
  // A cleanup is lowered twice.
  if (values.lookup(op.getResult()))
    return success();
  if (ompSharesMemory && emitOMPSharedVariable(op))
    return success();
  if (op->getBlock() == func.getBody().front() && !isPastRegion) {
    if (failed(emitAlloca(op)))
      return failure();
    if (!isPastAllocas)
      lastAlloca = llvm::cast<llvm::AllocaInst>(values.lookup(op.getResult()));
    return success();
  }
  llvm::IRBuilderBase::InsertPointGuard guard(b);
  llvm::BasicBlock &entry = getAllocaBlock();
  b.SetInsertPoint(lastAlloca ? std::next(lastAlloca->getIterator())
                              : entry.begin());
  if (failed(emitAlloca(op)))
    return failure();
  lastAlloca = llvm::cast<llvm::AllocaInst>(values.lookup(op.getResult()));
  return success();
}

// Whether `store` reaches `load` through single predecessors, which is the
// quick dominance check of classic codegen.
static bool reaches(llvm::StoreInst *store, llvm::LoadInst *load) {
  if (store->getParent() == load->getParent())
    return store->comesBefore(load);
  llvm::SmallPtrSet<llvm::BasicBlock *, 4> visited;
  for (llvm::BasicBlock *block = load->getParent(); block != store->getParent();
       block = block->getSinglePredecessor())
    if (!block || !visited.insert(block).second)
      return false;
  return true;
}

// Returns the value that is stored to the return slot directly, as
// findDominatingStoreToReturnValue in clang/lib/CodeGen/CGCall.cpp does.
void FunctionLowering::forwardReturnSlot() {
  if (!returnSlot)
    return;
  llvm::ReturnInst *ret = nullptr;
  for (llvm::BasicBlock &block : fn)
    if (auto *other = llvm::dyn_cast_or_null<llvm::ReturnInst>(
            block.empty() ? nullptr : &block.back())) {
      if (ret)
        return;
      ret = other;
    }
  if (!ret || !ret->getReturnValue())
    return;

  llvm::Value *result = ret->getReturnValue();
  auto *load =
      llvm::cast_or_null<llvm::LoadInst>(returnSlotAccesses.lookup(result));
  if (!load || !load->hasOneUse() || !result->hasOneUse() ||
      load->getParent() != ret->getParent() || !load->isSimple())
    return;

  auto asStore = [&](llvm::User *user) -> llvm::StoreInst * {
    auto *store = llvm::dyn_cast_or_null<llvm::StoreInst>(user);
    return store && store->getPointerOperand() == returnSlot &&
                   store->isSimple()
               ? store
               : nullptr;
  };
  llvm::StoreInst *store = nullptr;
  if (returnSlot->hasNUses(2)) {
    for (llvm::User *user : returnSlot->users())
      if (user != load)
        store = asStore(user);
    if (store && !reaches(store, load))
      return;
  } else {
    // The store is erased, so nothing may read the slot after the load.
    for (llvm::User *user : returnSlot->users()) {
      auto *inst = llvm::cast<llvm::Instruction>(user);
      if (inst->getParent() == load->getParent() && load->comesBefore(inst))
        return;
    }
    store = asStore(load->getPrevNode());
  }
  if (!store)
    return;

  // The slot may have been accessed with another type.
  llvm::Value *value = returnSlotAccesses.lookup(store);
  if (!value || value->getType() != ret->getOperand(0)->getType())
    return;
  ret->setOperand(0, value);
  llvm::Value *stored = store->getValueOperand();
  store->eraseFromParent();
  llvm::RecursivelyDeleteTriviallyDeadInstructions(stored);
  llvm::RecursivelyDeleteTriviallyDeadInstructions(result);
}

// Erases `block` if it only branches to a block that has no phis or no other
// predecessors. The branch may be the back edge of a loop, whose metadata is
// kept.
static bool foldEmptyBlock(llvm::BasicBlock &block) {
  auto *br = llvm::dyn_cast<llvm::UncondBrInst>(&block.front());
  if (!br || block.isEntryBlock() || block.hasAddressTaken() ||
      br->hasMetadata(llvm::LLVMContext::MD_loop))
    return false;
  llvm::BasicBlock *dest = br->getSuccessor(0);
  if (dest == &block ||
      (!dest->phis().empty() && dest->getSinglePredecessor() != &block))
    return false;
  SmallVector<llvm::BasicBlock *> preds(llvm::predecessors(&block));
  for (llvm::PHINode &phi : dest->phis()) {
    llvm::Value *value = phi.getIncomingValueForBlock(&block);
    phi.removeIncomingValue(&block, /*DeletePHIIfEmpty=*/false);
    for (llvm::BasicBlock *pred : preds)
      phi.addIncoming(value, pred);
  }
  br->eraseFromParent();
  block.replaceAllUsesWith(dest);
  block.eraseFromParent();
  return true;
}

// Returns from the blocks in `returns`. As in classic codegen, they share one
// block unless their values differ.
LogicalResult FunctionLowering::emitReturns() {
  if (returns.empty())
    return success();
  LoadOp slotLoad;
  if (OpOperand *operand = returns.front().exit.operand)
    slotLoad = getSlotLoad(operand);
  bool canShare =
      returns.size() > 1 && llvm::all_of(returns, [&](const PendingExit &r) {
        if (!r.exit.operand)
          return true;
        LoadOp load = getSlotLoad(r.exit.operand);
        return !r.exit.slot && load &&
               load->getNextNode() == r.exit.operand->getOwner() &&
               load.getAddr() == slotLoad.getAddr();
      });
  if (!canShare) {
    for (const PendingExit &r : returns) {
      b.SetInsertPoint(r.from);
      leaveOMPDeviceFunction();
      emitReturn(b, r.exit.value);
    }
    return success();
  }

  llvm::BasicBlock *block = createBlock();
  for (const PendingExit &r : returns) {
    if (slotLoad)
      eraseLoad(r.exit.value);
    b.SetInsertPoint(r.from);
    b.CreateBr(block);
  }
  startBlock(block);
  if (slotLoad && failed(lowerOp(slotLoad)))
    return failure();
  leaveOMPDeviceFunction();
  emitReturn(b, slotLoad ? get(slotLoad) : nullptr);
  return success();
}

LogicalResult FunctionLowering::run() {
  Region body = func.getBody();
  // The blocks of labels whose address is in an initializer exist already.
  llvm::BasicBlock *entry = createBlock();
  fn.insert(fn.begin(), entry);
  b.SetInsertPoint(entry);
  for (auto [arg, llvmArg] :
       llvm::zip_equal(body.front().getArguments(), fn.args()))
    values[arg] = &llvmArg;
  collectLabels();
  enterOMPDeviceFunction();
  if (failed(lowerRegion(body)))
    return failure();
  emitIndirectBranch();
  if (failed(emitReturns()) || failed(emitTerminateBlocks()))
    return failure();
  if (hasLandingPad) {
    llvm::Constant *personality;
    if (SymbolRefAttr name = func.getPersonalityAttr())
      personality = m.getGlobalValue(name, func.getLoc());
    else
      personality = llvm::cast<llvm::Constant>(
          m.getRuntimeFunction(fn, "__gxx_personality_v0",
                               llvm::FunctionType::get(b.getInt32Ty(), true))
              .getCallee());
    if (!personality)
      return failure();
    fn.setPersonalityFn(personality);
  }
  m.extractOMPRegions(fn);

  bool changed;
  do {
    changed = false;
    for (llvm::BasicBlock &block : llvm::make_early_inc_range(fn))
      changed |= foldEmptyBlock(block);
  } while (changed);
  forwardReturnSlot();

  // As in classic codegen, which considers this cheap enough for -O0.
  if (!fn.isInterposable() &&
      llvm::none_of(llvm::instructions(fn),
                    [](llvm::Instruction &inst) { return inst.mayThrow(); }))
    fn.setDoesNotThrow();
  return success();
}
