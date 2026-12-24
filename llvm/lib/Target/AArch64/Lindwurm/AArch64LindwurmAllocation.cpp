//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Code placement, scheduling and register allocation of a machine function as
// one SSA graph, in place of LLVM's passes from the coalescer on. A function
// with something that MIR lacks is left as it is, to LLVM's allocator.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64InstrInfo.h"
#include "AArch64Lindwurm.h"
#include "AArch64Subtarget.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define DEBUG_TYPE "aarch64-lindwurm"

STATISTIC(NumAllocated, "Number of functions allocated on the SSA graph");
STATISTIC(NumRefused, "Number of functions left to the register allocator");

namespace {
class AArch64LindwurmAllocation : public MachineFunctionPass {
  std::unique_ptr<AArch64Target> Tgt;

public:
  static char ID;
  AArch64LindwurmAllocation() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override {
    return "AArch64 register allocation on the SSA graph";
  }
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<AAResultsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
  bool runOnMachineFunction(MachineFunction &MF) override;
};
} // namespace

char AArch64LindwurmAllocation::ID = 0;
char &llvm::AArch64LindwurmAllocationID = AArch64LindwurmAllocation::ID;

// opt has an option for the name of each pass, so that name cannot be that of
// -aarch64-lindwurm.
INITIALIZE_PASS(AArch64LindwurmAllocation, "aarch64-lindwurm-allocation",
                "AArch64 register allocation on the SSA graph", false, false)

FunctionPass *llvm::createAArch64LindwurmAllocationPass() {
  return new AArch64LindwurmAllocation();
}

// Whether the two access adjacent memory in a way that one instruction can.
static bool isPair(const MachineInstr &X, const MachineInstr &Y) {
  if (X.getOpcode() != Y.getOpcode() ||
      !X.getOperand(1).isIdenticalTo(Y.getOperand(1)))
    return false;
  int64_t Distance = Y.getOperand(2).getImm() - X.getOperand(2).getImm();
  return std::abs(Distance) ==
         (AArch64InstrInfo::hasUnscaledLdStOffset(X.getOpcode())
              ? AArch64InstrInfo::getMemScale(X)
              : 1);
}

// Bring the two accesses of each pair together where others are between them
// that touch other memory. The state on the SSA graph is a single one, which
// keeps the order of all of them, and the load/store optimizer knows less: it
// cannot rely on types behind the allocation of stack slots.
static bool clusterAccesses(MachineFunction &MF, const AArch64InstrInfo &TII,
                            AAResults &AA) {
  // How far apart the two may be.
  constexpr unsigned Window = 32;
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  auto IsCandidate = [&](const MachineInstr &MI) {
    return AArch64InstrInfo::isPairableLdStInst(MI) &&
           !AArch64InstrInfo::isPreLdSt(MI) && MI.getOperand(1).isReg() &&
           MI.getOperand(1).getReg().isVirtual() &&
           (MI.getOperand(0).getReg().isVirtual() ||
            MRI.isConstantPhysReg(MI.getOperand(0).getReg())) &&
           !MI.getOperand(0).getSubReg() && TII.isCandidateToMergeOrPair(MI);
  };
  bool Changed = false;
  SmallPtrSet<const MachineInstr *, 16> Paired;
  SmallVector<const MachineInstr *, 8> Between;
  for (MachineBasicBlock &MBB : MF) {
    Paired.clear();
    for (MachineInstr &First : make_early_inc_range(MBB)) {
      if (Paired.contains(&First) || !IsCandidate(First))
        continue;
      Between.clear();
      MachineInstr *Second = nullptr;
      unsigned Distance = 0;
      for (MachineInstr &MI :
           make_range(std::next(First.getIterator()), MBB.instr_end())) {
        if (MI.isDebugInstr())
          continue;
        if (++Distance > Window || MI.isCall() || MI.isTerminator() ||
            MI.hasUnmodeledSideEffects() || MI.hasOrderedMemoryRef())
          break;
        if (!MI.mayLoadOrStore())
          continue;
        if (!Paired.contains(&MI) && IsCandidate(MI) && isPair(First, MI)) {
          Second = &MI;
          break;
        }
        Between.push_back(&MI);
      }
      if (!Second)
        continue;
      Paired.insert(&First);
      Paired.insert(Second);
      auto CanPass = [&](const MachineInstr &MI) {
        return none_of(Between, [&](const MachineInstr *Other) {
          return MI.mayAlias(&AA, *Other, /*UseTBAA=*/true);
        });
      };
      if (Between.empty())
        continue;
      if (First.mayStore() && CanPass(First)) {
        // SSA form keeps what it reads available, but not the kill flags right.
        MBB.splice(Second->getIterator(), &MBB, First.getIterator());
      } else if (First.mayLoad() && CanPass(*Second)) {
        MBB.splice(std::next(First.getIterator()), &MBB, Second->getIterator());
      } else {
        continue;
      }
      for (const MachineInstr *MI : {&First, Second})
        for (const MachineOperand &MO : MI->uses())
          if (MO.isReg() && MO.getReg().isVirtual())
            MRI.clearKillFlags(MO.getReg());
      Changed = true;
    }
  }
  return Changed;
}

bool AArch64LindwurmAllocation::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()) || !MF.getProperties().hasIsSSA())
    return false;
  const auto &STI = MF.getSubtarget<AArch64Subtarget>();
  if (!Tgt)
    Tgt = std::make_unique<AArch64Target>(*STI.getRegisterInfo(),
                                          *STI.getInstrInfo());
  const AArch64Options &Options = STI.getCLOpts();

  bool Changed =
      clusterAccesses(MF, *STI.getInstrInfo(),
                      getAnalysis<AAResultsWrapperPass>().getAAResults());
  auto Refuse = [&](const Twine &Why) {
    ++NumRefused;
    if (Options.lindwurm_report)
      errs() << "lindwurm: @" << MF.getName() << ": " << Why << '\n';
    return Changed;
  };
  // Whether the function has a base pointer depends on its frame, which has
  // changed since instruction selection.
  MF.getRegInfo().freezeReservedRegs();
  AArch64ImportedFunction Imported;
  std::string Why = importAArch64MachineFunction(MF, *Tgt, Imported);
  if (!Why.empty())
    return Refuse(Why);
  MIFunction &F = *Imported.F;
  if (Options.lindwurm_print)
    printFunction(errs(), F);

  // MF stays as it is until the export, so what is found to be wrong with the
  // result leaves the function to the allocator of LLVM.
  auto Wrong = [&](StringRef Stage) {
#ifdef NDEBUG
    if (!Options.lindwurm_check)
      return false;
#endif
    std::string Problem = verifyFunction(F);
    if (Problem.empty())
      return false;
    Refuse("after " + Stage + ": " + Problem);
    if (Options.lindwurm_print)
      printFunction(errs(), F);
    return true;
  };
  if (Wrong("import"))
    return Changed;
  splitCriticalEdges(F, *Tgt->getOperation(AArch64::B));
  CFGInfo CFG(F);
  StructuralCSE Policy;
  // The flags cannot be saved across a block boundary.
  placeOperations(F, CFG, Tgt->getRegisters().getUnits(AArch64::NZCV), Policy);
  if (Wrong("placement"))
    return Changed;
  AArch64Allocation Allocation(F, *Tgt, MF, CFG);
  if (std::string Problem = Allocation.schedule(); !Problem.empty())
    return Refuse(Problem);
  if (Wrong("scheduling"))
    return Changed;
  if (Options.lindwurm_check)
    Allocation.recordValueFlow();
  if (!Allocation.allocate())
    return Refuse("a caller's value of a register is read");
  if (Wrong("allocation"))
    return Changed;
  Allocation.finish();
  if (Wrong("hoisting edge moves"))
    return Changed;
  if (std::vector<std::string> Problems = Allocation.checkValueFlow();
      !Problems.empty()) {
    if (Options.lindwurm_print)
      printFunction(errs(), F);
    report_fatal_error(
        "@" + Twine(MF.getName()) +
        ": value flow differs after allocation: " + Problems.front());
  }
  Why = exportAArch64MachineFunction(Imported, *Tgt, MF);
  if (!Why.empty())
    return Refuse(Why);
  ++NumAllocated;
  return true;
}
