//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation on the SSA graph: a function becomes MIR, whose passes
// place, schedule and allocate it, and comes back with physical registers,
// so that the passes of LLVM between here and its register allocator find
// nothing to do. A function with something that MIR does not have yet is left
// to them as it is.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86.h"
#include "X86MachineIR.h"
#include "X86Subtarget.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/CodeGen/MachineFunctionPass.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define DEBUG_TYPE "x86-lindwurm"

STATISTIC(NumAllocated, "Number of functions allocated on the SSA graph");
STATISTIC(NumRefused, "Number of functions left to the register allocator");

namespace {
class X86LindwurmAllocationLegacy : public MachineFunctionPass {
  std::unique_ptr<X86Target> Tgt;

public:
  static char ID;
  X86LindwurmAllocationLegacy() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override {
    return "X86 register allocation on the SSA graph";
  }
  bool runOnMachineFunction(MachineFunction &MF) override;
};
} // namespace

char X86LindwurmAllocationLegacy::ID = 0;
char &llvm::X86LindwurmAllocationLegacyID = X86LindwurmAllocationLegacy::ID;

INITIALIZE_PASS(X86LindwurmAllocationLegacy, DEBUG_TYPE,
                "X86 register allocation on the SSA graph", false, false)

FunctionPass *llvm::createX86LindwurmAllocationLegacyPass() {
  return new X86LindwurmAllocationLegacy();
}

// Give each edge that leaves a block with several successors and enters one
// with several predecessors a block of its own, for the moves of the edge.
static void splitCriticalEdges(MIFunction &F, const X86Target &Tgt) {
  // Refilled block by block, so that the blocks of a source's edges go in at
  // the end of the list.
  std::vector<Block *> Blocks = std::move(F.Blocks);
  F.Blocks.clear();
  for (Block *B : Blocks) {
    F.Blocks.push_back(B);
    if (B->Outs.size() <= 1)
      continue;
    SmallVector<BlockEdge *, 8> Critical;
    for (BlockEdge *Edge : B->Outs)
      if (Edge->Dest->Ins.size() > 1)
        Critical.push_back(Edge);
    for (BlockEdge *Edge : Critical) {
      Block &New = splitEdge(F, *Edge);
      Operation &Jump = F.createOperation(*Tgt.getOperation(X86::JMP_1));
      insertAtEnd(New, Jump);
    }
  }
}

bool X86LindwurmAllocationLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()) || !MF.getProperties().hasIsSSA())
    return false;
  if (!Tgt)
    Tgt = cantFail(X86Target::create());
  const X86Options &Options = MF.getSubtarget<X86Subtarget>().getCLOpts();

  auto Refuse = [&](const Twine &Why) {
    ++NumRefused;
    if (Options.lindwurm_report)
      errs() << "lindwurm: @" << MF.getName() << ": " << Why << '\n';
    return false;
  };
  X86ImportedFunction Imported;
  std::string Why = importX86MachineFunction(MF, *Tgt, Imported);
  if (!Why.empty())
    return Refuse(Why);
  MIFunction &F = *Imported.F;
  if (Options.lindwurm_print)
    printModule(errs(), *Imported.Module);

  // MF is as it was until the export, so whatever a stage leaves wrong
  // leaves the function to the allocator of LLVM.
  auto Wrong = [&](StringRef Stage) {
    std::string Problem = verifyFunction(F);
    if (Problem.empty())
      return false;
    Refuse("after " + Stage + ": " + Problem);
    return true;
  };
  if (Wrong("import"))
    return false;
  splitCriticalEdges(F, *Tgt);
  placeOperations(F, *Tgt);
  if (Wrong("placement"))
    return false;
  if (std::string Problem = scheduleOperations(F, *Tgt); !Problem.empty())
    return Refuse(Problem);
  if (Wrong("scheduling"))
    return false;
  std::optional<X86ValueFlowCheck> ValueFlow;
  if (Options.lindwurm_check)
    ValueFlow.emplace(F, *Tgt);
  allocateX86Registers(F, *Tgt);
  if (Wrong("allocation"))
    return false;
  hoistX86EdgeMoves(F, *Tgt);
  if (Wrong("hoisting edge moves"))
    return false;
  if (ValueFlow) {
    std::vector<std::string> Problems = ValueFlow->check();
    if (!Problems.empty())
      report_fatal_error(
          "@" + Twine(MF.getName()) +
          ": value flow differs after allocation: " + Problems.front());
  }
  Why = exportX86MachineFunction(Imported, MF);
  if (!Why.empty())
    return Refuse(Why);
  ++NumAllocated;
  return true;
}
