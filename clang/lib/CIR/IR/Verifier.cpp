//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/Dominance.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/IR/SymbolTable.h"

using namespace cir;

//===----------------------------------------------------------------------===//
// Counts
//===----------------------------------------------------------------------===//

static LogicalResult verifyRegionCount(Operation op) {
  const ValueGroups &groups = op.getInfo().regions;
  if (groups.accepts(op.getNumRegions()))
    return success();
  if (groups.isVariable())
    return op.emitOpError()
           << "expected " << groups.numSingle << " or more regions";
  if (groups.numSingle == 0)
    return op.emitOpError("requires zero regions");
  if (groups.numSingle == 1)
    return op.emitOpError("requires one region");
  return op.emitOpError() << "expected " << groups.numSingle << " regions";
}

static LogicalResult verifyResultCount(Operation op) {
  const ValueGroups &groups = op.getInfo().results;
  if (groups.accepts(op.getNumResults()))
    return success();
  if (groups.isVariable())
    return op.emitOpError()
           << "expected " << groups.numSingle << " or more results";
  if (groups.numSingle == 0)
    return op.emitOpError("requires zero results");
  if (groups.numSingle == 1)
    return op.emitOpError("requires one result");
  return op.emitOpError() << "expected " << groups.numSingle << " results";
}

static LogicalResult verifySuccessors(Operation op) {
  const ValueGroups &groups = op.getInfo().successors;
  size_t found = op.getNumSuccessors();
  if (!groups.accepts(found)) {
    if (groups.isVariable())
      return op.emitOpError() << "requires at least " << groups.numSingle
                              << " successors but found " << found;
    return op.emitOpError()
           << "requires " << groups.numSingle
           << (groups.numSingle == 1 ? " successor" : " successors")
           << " but found " << found;
  }
  if (groups.numSingle == 0)
    return success();
  for (Block successor : op.getSuccessors())
    if (successor.getParent() != op.getParentRegion())
      return op.emitError("reference to block defined in another region");
  return success();
}

static LogicalResult verifyOperandCount(Operation op) {
  const ValueGroups &groups = op.getInfo().operands;
  size_t found = op.getNumOperands();
  if (!groups.accepts(found)) {
    if (groups.isVariable())
      return op.emitOpError() << "expected " << groups.numSingle
                              << " or more operands, but found " << found;
    if (groups.numSingle == 0)
      return op.emitOpError("requires zero operands");
    if (groups.numSingle == 1)
      return op.emitOpError("requires a single operand");
    return op.emitOpError() << "expected " << groups.numSingle
                            << " operands, but found " << found;
  }
  return success();
}

static LogicalResult verifyOperandSegments(Operation op) {
  const OpInfo &info = op.getInfo();
  if (!info.hasOperandSegments())
    return success();
  StringRef name = info.fields.back().name;
  size_t total = 0;
  for (int32_t size : ArrayRef(info.getOperandSegments(op.getFieldData()),
                               info.operands.size())) {
    if (size < 0)
      return op.emitOpError()
             << "'" << name << "' attribute cannot have negative elements";
    total += size;
  }
  if (total != op.getNumOperands())
    return op.emitOpError() << "operand count (" << op.getNumOperands()
                            << ") does not match with the total size (" << total
                            << ") specified in attribute '" << name << "'";
  return success();
}

//===----------------------------------------------------------------------===//
// Constraints
//===----------------------------------------------------------------------===//

static LogicalResult verifyFields(Operation op) {
  const OpInfo &info = op.getInfo();
  auto isAbsent = [&](const FieldInfo &field) {
    return op.getFieldValue(field.pos) ==
           (field.kind == FieldInfo::Node ? 0 : FieldInfo::Absent);
  };
  bool ok = true;
  for (const FieldInfo &field : info.fields) {
    if (isAbsent(field))
      ok &= field.optional;
    else if (field.check)
      ok &= field.check(op.getFieldValue(field.pos));
  }
  if (ok)
    return success();
  const FieldInfo *missing = nullptr;
  for (const FieldInfo &field : info.fields) {
    bool absent = isAbsent(field);
    if (absent && !field.optional && (!missing || field.name < missing->name))
      missing = &field;
  }
  if (missing)
    return op.emitOpError() << "requires attribute '" << missing->name << "'";
  for (const FieldInfo &field : info.fields)
    if (field.check && !isAbsent(field) &&
        !field.check(op.getFieldValue(field.pos)))
      return op.emitOpError()
             << "attribute '" << field.name
             << "' failed to satisfy constraint: " << field.summary;
  return success();
}

// `segments` are the sizes of the groups, or null if at most one is variable.
static LogicalResult verifyValues(Operation op, StringRef what,
                                  ArrayRef<ValueInfo> groups, TypeRange types,
                                  const int32_t *segments) {
  size_t variableSize = types.size() + 1 - groups.size();
  unsigned index = 0;
  for (auto [i, group] : llvm::enumerate(groups)) {
    size_t size = segments                          ? segments[i]
                  : group.kind == ValueInfo::Single ? 1
                                                    : variableSize;
    if (group.kind == ValueInfo::Optional && size > 1)
      return op.emitOpError() << what << " group starting at #" << index
                              << " requires 0 or 1 element, but found " << size;
    for (size_t end = index + size; index != end; ++index)
      if (group.check && !group.check(types[index]))
        return op.emitOpError()
               << what << " #" << index << " must be " << group.summary
               << ", but got " << types[index];
  }
  return success();
}

static LogicalResult verifyRegionConstraints(Operation op) {
  ArrayRef<ValueInfo> groups = op.getInfo().regions;
  size_t variableSize = op.getNumRegions() + 1 - groups.size();
  unsigned index = 0;
  for (const ValueInfo &group : groups) {
    size_t size = group.kind == ValueInfo::Single ? 1 : variableSize;
    for (size_t end = index + size; index != end; ++index)
      if (group.checkRegion && !group.checkRegion(op.getRegion(index))) {
        InFlightDiagnostic diag = op.emitOpError("region #");
        diag << index << ' ';
        if (!group.name.empty())
          diag << "('" << group.name << "') ";
        return diag << "failed to verify constraint: " << group.summary;
      }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Traits
//===----------------------------------------------------------------------===//

static LogicalResult verifyNoRegionArguments(Operation op) {
  for (auto [i, region] : llvm::enumerate(op.getRegions())) {
    if (region.args_empty())
      continue;
    if (op.getNumRegions() > 1)
      return op.emitOpError() << "region #" << i << " should have no arguments";
    return op.emitOpError("region should have no arguments");
  }
  return success();
}

static LogicalResult verifyParents(Operation op) {
  const OpInfo &info = op.getInfo();
  if (info.parents.empty())
    return success();
  for (Operation parent = op.getParentOp(); parent;
       parent = parent.getParentOp()) {
    if (llvm::is_contained(info.parents, &parent.getInfo()))
      return success();
    if (!info.anyAncestor)
      break;
  }
  InFlightDiagnostic diag = op.emitOpError(
      info.anyAncestor ? "expects ancestor op " : "expects parent op ");
  diag << (info.parents.size() == 1 ? "'" : "to be one of '");
  for (auto [i, parent] : llvm::enumerate(info.parents))
    diag << (i ? ", " : "") << parent->name;
  return diag << "'";
}

static LogicalResult verifySingleBlock(Operation op) {
  for (auto [i, region] : llvm::enumerate(op.getRegions())) {
    if (region.empty())
      continue;
    if (!region.hasOneBlock())
      return op.emitOpError()
             << "expects region #" << i << " to have 0 or 1 blocks";
    if (region.front().empty() && !op.hasTrait(OpTrait::NoTerminator))
      return op.emitOpError("expects a non-empty block");
  }
  return success();
}

static LogicalResult verifySameType(Operation op, bool withResults) {
  TypeRange operands = op.getOperandTypes(), results = op.getResultTypes();
  if (withResults) {
    if (operands.empty())
      return op.emitOpError("expected 1 or more operands, but found 0");
    if (results.empty())
      return op.emitOpError("expected 1 or more results");
    if (!llvm::all_equal(results) || !llvm::all_equal(operands) ||
        operands[0] != results[0])
      return op.emitOpError(
          "requires the same type for all operands and results");
  } else if (!llvm::all_equal(operands)) {
    return op.emitOpError("requires all operands to have the same type");
  }
  return success();
}

// Operands that are used in the regions of `isolated` must be defined there. In
// a module, each operation is isolated: Users and BodyMemory rely on it.
static LogicalResult verifyIsolated(Operation isolated) {
  if (llvm::isa<Module>(isolated)) {
    for (Operation op : isolated.getRegion(0).getOps()) {
      if (op.getNumOperands())
        return op.emitOpError("cannot have operands in a module");
      if (!op.hasTrait(OpTrait::IsIsolatedFromAbove) &&
          failed(verifyIsolated(op)))
        return failure();
    }
    return success();
  }
  for (Region region : isolated.getRegions()) {
    SmallVector<Region, 8> worklist = {region};
    while (!worklist.empty())
      for (Operation op : worklist.pop_back_val().getOps()) {
        for (Value operand : op.getOperands()) {
          Region definedIn = operand.getParentRegion(op);
          if (!definedIn)
            return op.emitError("operation's operand is unlinked");
          if (region.isAncestor(definedIn))
            continue;
          InFlightDiagnostic diag =
              op.emitOpError("using value defined outside the region");
          diag.attachNote(isolated.getLoc())
              << "required by region isolation constraints";
          return diag;
        }
        // An isolated op checks its own regions.
        if (!op.hasTrait(OpTrait::IsIsolatedFromAbove))
          for (Region nested : op.getRegions())
            worklist.push_back(nested);
      }
  }
  return success();
}

static LogicalResult verifyImplicitTerminator(Operation op) {
  const OpInfo *expected = op.getInfo().implicitTerminator;
  if (!expected)
    return success();
  for (Region region : op.getRegions()) {
    if (region.empty())
      continue;
    Operation found = region.front().back();
    if (&found.getInfo() == expected)
      continue;
    InFlightDiagnostic diag =
        op.emitOpError() << "expects regions to end with '" << expected->name
                         << "', found '" << found.getName() << "'";
    diag.attachNote() << "in custom textual format, the absence of terminator "
                         "implies '"
                      << expected->name << "'";
    return diag;
  }
  return success();
}

static LogicalResult verifySymbolTable(Operation op) {
  if (!op.hasTrait(OpTrait::SymbolTable))
    return success();
  if (op.getNumRegions() != 1)
    return op.emitOpError(
        "Operations with a 'SymbolTable' must have exactly one region");
  if (!op.getRegion(0).hasOneBlock())
    return op.emitOpError(
        "Operations with a 'SymbolTable' must have exactly one block");

  DenseMap<StringAttr, Operation> symbols;
  for (Operation nested : op.getRegion(0).front()) {
    StringAttr name = SymbolTable::getNameIfSymbol(nested);
    if (!name)
      continue;
    auto [it, inserted] = symbols.try_emplace(name, nested);
    if (inserted)
      continue;
    InFlightDiagnostic diag = nested.emitError()
                              << "redefinition of symbol named '"
                              << name.getValue() << "'";
    diag.attachNote(it->second.getLoc())
        << "see existing symbol definition here";
    return diag;
  }

  // An op that uses symbols is checked by the innermost table around it.
  SymbolTableCache tables;
  SmallVector<Region> worklist = {op.getRegion(0)};
  while (!worklist.empty())
    for (Operation nested : worklist.pop_back_val().getOps()) {
      if (failed(verifySymbolUses(nested, tables)))
        return failure();
      if (!nested.hasTrait(OpTrait::SymbolTable))
        for (Region region : nested.getRegions())
          worklist.push_back(region);
    }
  return success();
}

LogicalResult cir::detail::verifySymbol(Operation op, bool isDeclaration) {
  const OpInfo &info = op.getInfo();
  unsigned nameField = *info.findField(SymbolTable::getSymbolAttrName());
  if (!SymbolTable::getNameIfSymbol(op)) {
    if (info.fields[nameField].optional)
      return success();
    return op.emitOpError("requires a symbol name");
  }
  StringRef visName = SymbolTable::getVisibilityAttrName();
  Attribute vis;
  if (std::optional<unsigned> field = info.findField(visName))
    vis = op.getNodeField<Attribute>(*field);
  if (vis) {
    auto str = llvm::dyn_cast<StringAttr>(vis);
    if (!str)
      return op.emitOpError() << "requires visibility attribute '" << visName
                              << "' to be a string attribute, but got " << vis;
    if (!llvm::is_contained({"public", "private", "nested"}, str.getValue()))
      return op.emitOpError() << "visibility expected to be one of "
                                 "[\"public\", \"private\", \"nested\"], but "
                                 "got "
                              << vis;
  }
  if (isDeclaration &&
      SymbolTable::getSymbolVisibility(op) == SymbolTable::Visibility::Public)
    return op.emitOpError("symbol declaration cannot have public visibility");
  if (op.getNumResults() != 0)
    return op.emitOpError("symbols must not have results");
  Operation parent = op.getParentOp();
  if (parent && !parent.hasTrait(OpTrait::SymbolTable))
    return op.emitOpError("symbol's parent must have the SymbolTable trait");
  return success();
}

//===----------------------------------------------------------------------===//
// Operations and blocks
//===----------------------------------------------------------------------===//

static LogicalResult verifyLayoutAttribute(Operation op, NamedAttribute attr) {
  StringRef name = attr.getName().getValue();
  auto spec = llvm::dyn_cast<DataLayoutSpecAttr>(attr.getValue());
  if (name == DataLayoutSpecAttr::attrName) {
    if (!spec)
      return op.emitError()
             << "'" << name << "' is expected to be a #dlti.dl_spec attribute";
  } else if (name.starts_with("dlti.")) {
    return op.emitError() << "attribute '" << name
                          << "' not supported by dialect";
  }
  if (!spec || !llvm::isa<Module>(op))
    return success();
  if (failed(spec.verify([&] { return emitError(op.getLoc()); })))
    return failure();

  SmallVector<Location> enclosing;
  bool compatible = true;
  for (Operation parent = op.getParentOp(); parent;
       parent = parent.getParentOp())
    if (auto module = llvm::dyn_cast<Module>(parent)) {
      DataLayoutSpecAttr outer = module.getDataLayoutSpec();
      compatible &= !outer || spec.isCompatibleWith(outer);
      // The parser may have added the outermost module, which has no location.
      if (outer || parent.getParentOp())
        enclosing.push_back(parent.getLoc());
    }
  if (compatible)
    return success();
  InFlightDiagnostic diag =
      op.emitError("data layout does not combine with layouts of enclosing "
                   "ops");
  for (Location loc : enclosing)
    diag.attachNote(loc) << "enclosing op with data layout";
  return diag;
}

// What must hold before the operations in the regions are looked at. The order
// decides which error is reported, so that later checks can rely on earlier
// ones.
static LogicalResult verifyBeforeRegions(Operation op) {
  const OpInfo &info = op.getInfo();
  for (Value operand : op.getOperands())
    if (!operand)
      return op.emitError("null operand found");
  for (NamedAttribute attr : op.getAttrs())
    if (failed(verifyLayoutAttribute(op, attr)) ||
        failed(verifyNamedAttribute(op, attr)))
      return failure();

  if (failed(verifyRegionCount(op)) || failed(verifyResultCount(op)) ||
      failed(verifySuccessors(op)) || failed(verifyOperandCount(op)))
    return failure();
  bool hasRegions = op.getNumRegions();
  if (hasRegions && op.hasTrait(OpTrait::NoRegionArguments) &&
      failed(verifyNoRegionArguments(op)))
    return failure();
  if (failed(verifyParents(op)) || failed(verifyOperandSegments(op)))
    return failure();
  if (hasRegions && op.hasTrait(OpTrait::SingleBlock) &&
      failed(verifySingleBlock(op)))
    return failure();

  const int32_t *segments = info.hasOperandSegments()
                                ? info.getOperandSegments(op.getFieldData())
                                : nullptr;
  if (failed(verifyFields(op)) ||
      failed(verifyValues(op, "operand", info.operands, op.getOperandTypes(),
                          segments)) ||
      failed(verifyValues(op, "result", info.results, op.getResultTypes(),
                          nullptr)) ||
      (info.verifyInvariants && failed(info.verifyInvariants(op))) ||
      (hasRegions && failed(verifyRegionConstraints(op))))
    return failure();

  if (op.hasTrait(OpTrait::IsTerminator) &&
      (!op.getBlock() || op.getBlock().back() != op))
    return op.emitOpError("must be the last operation in the parent block");
  if (op.hasTrait(OpTrait::SameOperandsAndResultType) &&
      failed(verifySameType(op, /*withResults=*/true)))
    return failure();
  if (op.hasTrait(OpTrait::SameTypeOperands) &&
      failed(verifySameType(op, /*withResults=*/false)))
    return failure();
  if (info.verify && failed(info.verify(op)))
    return failure();

  for (Region region : op.getRegions())
    if (!region.empty() && !region.front().hasNoPredecessors())
      return op.emitError("entry block of region may not have predecessors");
  return success();
}

static bool mayLackTerminator(Block block) {
  Region region = block.getParent();
  return region.hasOneBlock() &&
         region.getParentOp().hasTrait(OpTrait::NoTerminator);
}

static LogicalResult verifyBeforeOps(Block block) {
  for (BlockArgument arg : block.getArguments())
    if (arg.getOwner(block) != block)
      return emitError(arg.getLoc(block), "block argument not owned by block");
  if (block.empty()) {
    if (mayLackTerminator(block))
      return success();
    return emitError(block.getParent().getLoc(),
                     "empty block: expect at least a terminator");
  }
  for (Operation op : block)
    if (op.hasSuccessors() && op != block.back())
      return op.emitError(
          "operation with block successors must terminate its parent block");
  return success();
}

static LogicalResult verifyAfterOps(Block block) {
  if (block.empty())
    return success();
  Operation last = block.back();
  for (Block successor : block.getSuccessors())
    if (successor.getParent() != block.getParent())
      return last.emitOpError("branching to block of a different region");
  if (!last.hasTrait(OpTrait::IsTerminator) && !mayLackTerminator(block))
    return last.emitError("block with no terminator, has ") << last;
  return success();
}

static bool isIsolated(Operation op) {
  return op.getNumRegions() && op.hasTrait(OpTrait::IsIsolatedFromAbove);
}

// Verifies `op` and what is nested in it. Isolated operations are verified
// after the others, separately.
static LogicalResult verifyStructure(Operation op) {
  if (failed(verifyBeforeRegions(op)))
    return failure();
  if (!op.getNumRegions())
    return success(!op.getInfo().verifyRegions ||
                   succeeded(op.getInfo().verifyRegions(op)));
  SmallVector<Operation> isolated;
  for (Region region : op.getRegions())
    for (Block block : region) {
      if (failed(verifyBeforeOps(block)))
        return failure();
      for (Operation nested : block)
        if (isIsolated(nested))
          isolated.push_back(nested);
        else if (failed(verifyStructure(nested)))
          return failure();
      if (failed(verifyAfterOps(block)))
        return failure();
    }
  // Report the errors of every isolated op.
  bool ok = true;
  for (Operation nested : isolated)
    ok &= succeeded(verify(nested));
  if (!ok)
    return failure();
  if (failed(verifyImplicitTerminator(op)) ||
      (op.hasTrait(OpTrait::IsIsolatedFromAbove) &&
       failed(verifyIsolated(op))) ||
      failed(verifySymbolTable(op)))
    return failure();
  return success(!op.getInfo().verifyRegions ||
                 succeeded(op.getInfo().verifyRegions(op)));
}

//===----------------------------------------------------------------------===//
// Dominance
//===----------------------------------------------------------------------===//

static LogicalResult reportNotDominating(Operation op, OpOperand &operand) {
  InFlightDiagnostic diag = op.emitError()
                            << "operand #" << operand.getOperandNumber()
                            << " does not dominate this use";
  Value value = operand.get();
  Block useBlock = op.getBlock(), defBlock = value.getParentBlock(op);
  Region useRegion = useBlock.getParent(), defRegion = defBlock.getParent();
  if (!defRegion) {
    diag.attachNote(UnknownLoc::get(op.getContext()))
        << " (block without parent)";
    return diag;
  }
  StringRef where = useRegion == defRegion ? "in the same region)"
                    : defRegion.isProperAncestor(useRegion)
                        ? "in a parent region)"
                    : useRegion.isProperAncestor(defRegion)
                        ? "in a child region)"
                        : "neither in a parent nor in a child region)";
  if (Operation def = value.getDefiningOp(op)) {
    if (useBlock == defBlock)
      where = "in the same block)";
    diag.attachNote(def.getLoc())
        << "operand defined here (op "
        << (where.starts_with("neither") ? "is " : "") << where;
    return diag;
  }
  unsigned number =
      std::distance(defRegion.begin(), Region::iterator(defBlock));
  diag.attachNote(defRegion.getLoc())
      << "operand defined as a block argument (block #" << number << ' '
      << where;
  return diag;
}

static LogicalResult verifyDominance(Operation op) {
  DominanceInfo dominance;
  SmallVector<Operation, 8> worklist = {op};
  while (!worklist.empty())
    for (Region region : worklist.pop_back_val().getRegions())
      for (Block block : region) {
        // Dominance has no meaning in an unreachable block.
        bool reachable = dominance.isReachableFromEntry(block);
        for (Operation nested : block) {
          if (reachable)
            for (OpOperand &operand : nested.getOpOperands())
              if (!dominance.properlyDominates(operand.get(), nested))
                return reportNotDominating(nested, operand);
          if (nested.getNumRegions() && !isIsolated(nested))
            worklist.push_back(nested);
        }
      }
  return success();
}

LogicalResult cir::verify(Operation op) {
  Context *ctx = op.getContext();
  if (ctx->verifiedOp == op.getImpl() &&
      ctx->numChangesAtVerify == ctx->numChanges)
    return success();
  // A malformed control flow graph would break the dominator trees.
  if (failed(verifyStructure(op)) ||
      (op.getNumRegions() && failed(verifyDominance(op))))
    return failure();
  ctx->verifiedOp = op.getImpl();
  ctx->numChangesAtVerify = ctx->numChanges;
  return success();
}

//===----------------------------------------------------------------------===//
// Consistency
//===----------------------------------------------------------------------===//

[[noreturn]] static void reportInconsistent(Operation op, const Twine &what) {
  llvm::report_fatal_error("inconsistent CIR: '" + op.getName() + "' " + what);
}

static void checkBody(Operation body) {
  llvm::DenseMap<unsigned, unsigned> numUses;
  llvm::DenseMap<Block, unsigned> numPredecessors;
  body.walk([&](Operation op) {
    for (OpOperand &operand : op.getOpOperands()) {
      if (operand.getOwner() != op)
        reportInconsistent(op, "does not own its operand");
      if (operand.get())
        ++numUses[operand.get().getId()];
    }
    for (Block successor : op.getSuccessors())
      ++numPredecessors[successor];
  });
  auto checkUses = [&](Value value, Operation op) {
    unsigned id = value.getId();
    if (!value.hasNUses(op, numUses.lookup(id)))
      reportInconsistent(op, "has a value with a wrong number of uses");
    numUses.erase(id);
  };
  body.walk([&](Operation op) {
    for (Value result : op.getResults()) {
      if (result.getDefiningOp(op) != op)
        reportInconsistent(op, "does not own its result");
      checkUses(result, op);
    }
    for (Region region : op.getRegions())
      for (Block block : region) {
        for (BlockArgument arg : block.getArguments()) {
          if (arg.isArgument(block) && arg.getOwner(block) == block)
            checkUses(arg, op);
          else
            reportInconsistent(op,
                               "has a block that does not own its argument");
        }
        if (size_t(llvm::range_size(block.getPredecessors())) !=
            numPredecessors.lookup(block))
          reportInconsistent(op, "has a block with wrong predecessors");
      }
  });
  if (!numUses.empty())
    reportInconsistent(body, "uses a value that is defined elsewhere");
}

void cir::checkConsistency(Operation module) {
  for (Operation body : module.getRegion(0).front())
    checkBody(body);
}
