//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Reads a `.mi` file of x86 MIR, runs passes on it and prints the result.
//
//===----------------------------------------------------------------------===//

#include "Lindwurm/X86Lindwurm.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/CodeGen/Lindwurm/MIRText.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::lindwurm;

static cl::opt<std::string> InputFilename(cl::Positional, cl::desc("<input>"),
                                          cl::init("-"));
static cl::list<std::string>
    RunPass("run-pass", cl::CommaSeparated,
            cl::desc("Run the passes of these names, in this order"));
static cl::opt<bool>
    Check("check",
          cl::desc("Compare each function with the `// ```output` block "
                   "behind it instead of printing the module"));
static cl::opt<bool> NoVerify("no-verify", cl::desc("Do not verify the MIR"));
static cl::opt<bool>
    DumpOperations("dump-operations",
                   cl::desc("Print the table of x86 opcodes and exit"));
static cl::opt<bool>
    DumpRegisters("dump-registers",
                  cl::desc("Print the table of registers and exit"));

static cl::opt<bool> DumpReloadFolds(
    "dump-reload-folds",
    cl::desc("Print each register form with the memory form that reads one "
             "of its sources from memory, and exit"));
static cl::opt<bool> DumpEvexForms(
    "dump-evex-forms",
    cl::desc("Print each VEX opcode with its EVEX form and exit"));
static cl::opt<bool> DumpFlow(
    "dump-flow",
    cl::desc("Prepare each function for register allocation and print its "
             "liveness and lookahead instead of the module"));
static cl::opt<bool> DumpExtensions(
    "dump-extensions",
    cl::desc("Print what is known of the bits above each value in its "
             "register instead of the module"));
static cl::opt<bool> DumpAnalysis(
    "dump-analysis",
    cl::desc("Print the place in the dominator tree, the loop and the "
             "frequency of each block instead of the module"));

static cl::opt<bool> CheckRegAlloc(
    "check-regalloc",
    cl::desc("Check that x86_allocate_registers, and hoist_edge_moves behind "
             "it, keep the value that every register operand and block "
             "argument receives"));
// For testing --check-regalloc: `operand:N` makes the N-th register operand
// of the allocated function read what the one before it reads, `edge:N` does
// that to the operands of edges, and `remove:N` removes the N-th operation
// whose results nothing reads.
static cl::opt<std::string> BreakAllocation("break-allocation", cl::Hidden);

static cl::opt<X86ScheduleKind> Scheduler(
    "scheduler", cl::desc("What x86_schedule runs:"),
    cl::init(X86ScheduleKind::Pressure),
    cl::values(clEnumValN(X86ScheduleKind::Normal, "normal",
                          "the normal scheduler and the flag repair"),
               clEnumValN(X86ScheduleKind::Current, "current",
                          "also adjacent pairs and hoisted flag producers"),
               clEnumValN(X86ScheduleKind::Pressure, "pressure",
                          "also the order by register demand (default)")));

using PassFn = void (*)(MIFunction &, const X86Target &);
// The names are those of the passes in Lindwurm, whose driver also takes the
// part behind the last dot.
static const std::pair<StringLiteral, PassFn> Passes[] = {
    {"x86.false_dependencies.x86_break_false_dependencies",
     breakFalseDependencies},
    // Done as part of the import in Lindwurm.
    {"x86.passes.x86_split_critical_edges", splitX86CriticalEdges},
    {"x86.passes.x86_place_operations", placeOperations},
    {"x86.passes.x86_schedule",
     [](MIFunction &F, const X86Target &Tgt) {
       if (std::string Problem = scheduleOperations(F, Tgt, Scheduler);
           !Problem.empty())
         report_fatal_error(Twine(Problem));
     }},
    // A stage of x86.regalloc.x86_allocate_registers.
    {"x86.regalloc.x86_prepare_allocation", prepareX86Allocation},
    {"x86.regalloc.x86_allocate_registers", allocateX86Registers},
    {"scheduler.edge_moves.hoist_edge_moves", hoistX86EdgeMoves},
};

static PassFn lookupPass(StringRef Name) {
  for (auto &[PassName, Fn] : Passes)
    if (PassName == Name || PassName.rsplit('.').second == Name)
      return Fn;
  return nullptr;
}

static bool isRegisterValue(const Value *V) {
  return V->Type.isRegister() && !isArbitrary(V);
}

static void breakAllocation(MIFunction &F) {
  StringRef Kind, Number;
  std::tie(Kind, Number) = StringRef(BreakAllocation).split(':');
  unsigned N = 0, Seen = 0;
  Number.getAsInteger(10, N);
  Value *Previous = nullptr;
  auto Redirect = [&](Operand &O) {
    if (!isRegisterValue(O.get()))
      return;
    if (Seen++ == N && Previous)
      O.set(Previous);
    else
      Previous = O.get();
  };
  for (Block *B : F.Blocks) {
    for (Operation *Op :
         std::vector<Operation *>(B->Operations.begin(), B->Operations.end())) {
      if (Kind == "operand") {
        for (Operand *O : Op->Operands)
          Redirect(*O);
      } else if (Kind == "remove" && !Op->Results.empty() &&
                 none_of(Op->Results, [](Value *R) { return R->hasUses(); }) &&
                 Seen++ == N) {
        removeOperation(*Op);
      }
    }
    if (Kind == "edge")
      for (BlockEdge *Edge : B->Outs)
        for (Operand *O : Edge->Operands)
          Redirect(*O);
  }
}

// The expected output of each function that has some: the lines of the
// comment block that follows it, without their `// `.
static StringMap<std::string> expectedOutputs(StringRef Text) {
  StringMap<std::string> Expected;
  StringRef Function;
  std::string *Block = nullptr;
  for (StringRef Line : split(Text, '\n')) {
    if (Block) {
      if (Line == "// ```") {
        Block = nullptr;
        continue;
      }
      Line.consume_front("//");
      Line.consume_front(" ");
      // The import of a dialect that the next function is the first to use.
      if (Line.contains(" = import "))
        continue;
      *Block += Line;
      *Block += '\n';
    } else if (Line == "// ```output") {
      Block = &Expected[Function];
    } else if (Line.consume_front("func @")) {
      // As written, quotes included.
      size_t End = Line.starts_with("\"") ? Line.find('"', 1) + 1 : 0;
      Function = Line.take_front(Line.find(' ', End));
    }
  }
  return Expected;
}

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86TargetMC();
  cl::ParseCommandLineOptions(argc, argv, "x86 MIR pass driver\n");
  ExitOnError ExitOnErr(std::string(argv[0]) + ": ");

  std::unique_ptr<X86Target> Tgt = ExitOnErr(X86Target::create());
  if (DumpOperations || DumpRegisters || DumpReloadFolds || DumpEvexForms) {
    if (DumpOperations)
      Tgt->dumpOperations(outs());
    else if (DumpRegisters)
      Tgt->getRegisters().dump(outs());
    else if (DumpReloadFolds)
      Tgt->dumpReloadFolds(outs());
    else
      Tgt->dumpEvexForms(outs());
    return 0;
  }

  std::unique_ptr<MemoryBuffer> Buffer =
      ExitOnErr(errorOrToExpected(MemoryBuffer::getFileOrSTDIN(InputFilename)));
  ExitOnErr.setBanner(InputFilename + ": ");
  std::unique_ptr<MIModule> M =
      ExitOnErr(parseModule(Buffer->getBuffer(), *Tgt));
  // The first problem of each function.
  auto Verify = [&](const Twine &When) {
    if (NoVerify)
      return;
    bool Failed = false;
    for (auto &F : M->Functions) {
      std::string Problem = verifyFunction(*F);
      if (Problem.empty())
        continue;
      WithColor::error() << InputFilename << ": @" << F->Name << ' ' << When
                         << ": " << Problem << '\n';
      Failed = true;
    }
    if (Failed)
      exit(1);
  };
  Verify("as read");
  // The value flow of each function in front of allocation, checked behind it
  // and behind the hoisting of edge moves.
  std::vector<std::optional<X86ValueFlowCheck>> ValueFlows(M->Functions.size());
  for (const std::string &Name : RunPass) {
    PassFn Fn = lookupPass(Name);
    if (!Fn)
      ExitOnErr(createStringError(inconvertibleErrorCode(),
                                  "unknown pass '" + Name + "'"));
    bool Allocate = Fn == allocateX86Registers;
    bool Check = CheckRegAlloc && (Allocate || Fn == hoistX86EdgeMoves);
    if (Check && !Allocate && none_of(ValueFlows, [](const auto &ValueFlow) {
          return ValueFlow.has_value();
        }))
      ExitOnErr(createStringError(inconvertibleErrorCode(),
                                  "--check-regalloc checks '" + Name +
                                      "' only behind the allocation"));
    bool Failed = false;
    for (auto [F, ValueFlow] : zip_equal(M->Functions, ValueFlows)) {
      if (Check && Allocate)
        ValueFlow.emplace(*F, *Tgt);
      Fn(*F, *Tgt);
      if (!Check || !ValueFlow)
        continue;
      if (Allocate && !BreakAllocation.empty())
        breakAllocation(*F);
      std::vector<std::string> Problems = ValueFlow->check();
      if (Problems.empty())
        continue;
      WithColor::error() << InputFilename << ": @" << F->Name
                         << ": value flow differs after " << Name << ":\n";
      for (const std::string &Problem : Problems)
        errs() << "  " << Problem << '\n';
      Failed = true;
    }
    // A broken allocation is not worth verifying.
    if (Failed || (Check && !BreakAllocation.empty()))
      return Failed;
    Verify("after " + Name);
  }

  if (DumpFlow) {
    for (auto &F : M->Functions)
      dumpX86AllocationFlow(*F, *Tgt, outs());
    return 0;
  }
  if (DumpExtensions) {
    for (auto &F : M->Functions)
      dumpX86Extensions(*F, outs());
    return 0;
  }
  if (DumpAnalysis) {
    for (auto &F : M->Functions) {
      DomTree DT;
      computeDominatorTree(DT, *F);
      LoopTree LT(*F);
      BlockFrequencies Frequencies(LT, BranchProbabilities(LT));
      DenseMap<const Block *, unsigned> Pre;
      for (Block *B : domTreePreorder(DT))
        Pre[B] = Pre.size();
      outs() << "func @" << F->Name << '\n';
      for (Block *B : F->Blocks) {
        outs() << "  " << B->Name;
        if (!LT.isReachable(*B)) {
          outs() << " unreachable\n";
          continue;
        }
        auto *IDom = DT.getNode(B)->getIDom();
        const Loop *L = LT.getLoopFor(*B);
        outs() << " pre=" << Pre.lookup(B)
               << " idom=" << (IDom ? IDom->getBlock()->Name : "-")
               << " depth=" << L->Depth
               << " header=" << (L->Depth ? L->getHeader()->Name : "-")
               << " frequency=" << format("%.17g", Frequencies.get(*B)) << '\n';
      }
    }
    return 0;
  }
  if (!Check) {
    printModule(outs(), *M);
    return 0;
  }
  StringMap<std::string> Expected = expectedOutputs(Buffer->getBuffer());
  int Result = 0;
  for (auto &F : M->Functions) {
    std::string Actual;
    raw_string_ostream OS(Actual);
    printFunction(OS, *F);
    auto It = Expected.find(formatName(F->Name));
    if (It == Expected.end()) {
      WithColor::error() << "@" << F->Name << " has no output block\n";
      Result = 1;
    } else if (It->second != Actual) {
      WithColor::error() << "@" << F->Name << " differs from its output "
                         << "block; got:\n"
                         << Actual;
      Result = 1;
    }
  }
  return Result;
}
