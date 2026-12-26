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
                   "behind it instead of printing it"));
static cl::opt<bool> NoVerify("no-verify", cl::desc("Do not verify the MIR"));
static cl::opt<bool> DumpFlow(
    "dump-flow",
    cl::desc("Prepare each function for register allocation and print its "
             "liveness and lookahead instead of the function"));
static cl::opt<bool> DumpAnalysis(
    "dump-analysis",
    cl::desc("Print the place in the dominator tree, the loop and the "
             "frequency of each block instead of the function"));

static cl::opt<bool> CheckRegAlloc(
    "check-regalloc",
    cl::desc("Check that allocate, and hoist-edge-moves behind it, keep the "
             "value that every register operand and block "
             "argument receives"));
// For testing --check-regalloc: `operand:N` makes the N-th register operand
// of the allocated function read what the one before it reads, `edge:N` does
// that to the operands of edges, and `remove:N` removes the N-th operation
// whose results nothing reads.
static cl::opt<std::string> BreakAllocation("break-allocation", cl::Hidden);

static void allocate(MIFunction &F, const X86Target &Tgt, const CFGInfo &CFG) {
  if (!allocateX86Registers(F, Tgt, CFG))
    report_fatal_error("allocation failed");
}

using PassFn = void (*)(MIFunction &, const X86Target &, const CFGInfo &);
static const std::pair<StringLiteral, PassFn> Passes[] = {
    {"split-critical-edges",
     [](MIFunction &F, const X86Target &Tgt, const CFGInfo &) {
       splitCriticalEdges(F, *Tgt.lookupOperation("JMP_1"));
     }},
    {"place", placeOperations},
    {"schedule",
     [](MIFunction &F, const X86Target &Tgt, const CFGInfo &CFG) {
       if (std::string Problem = scheduleOperations(F, Tgt, CFG);
           !Problem.empty())
         report_fatal_error(Twine(Problem));
     }},
    // The first stage of allocate.
    {"prepare-allocation",
     [](MIFunction &F, const X86Target &Tgt, const CFGInfo &) {
       prepareX86Allocation(F, Tgt);
     }},
    {"allocate", allocate},
    {"hoist-edge-moves", hoistX86EdgeMoves},
};

static PassFn lookupPass(StringRef Name) {
  auto *It = find_if(Passes, [&](const auto &P) { return P.first == Name; });
  return It == std::end(Passes) ? nullptr : It->second;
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
  std::unique_ptr<MemoryBuffer> Buffer =
      ExitOnErr(errorOrToExpected(MemoryBuffer::getFileOrSTDIN(InputFilename)));
  ExitOnErr.setBanner(InputFilename + ": ");
  MIFunctions Functions = ExitOnErr(parseFunctions(Buffer->getBuffer(), *Tgt));
  // The first problem of each function.
  auto Verify = [&](const Twine &When) {
    if (NoVerify)
      return;
    bool Failed = false;
    for (auto &F : Functions) {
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
  std::vector<std::optional<X86ValueFlowCheck>> ValueFlows(Functions.size());
  for (const std::string &Name : RunPass) {
    PassFn Fn = lookupPass(Name);
    if (!Fn)
      ExitOnErr(createStringError(inconvertibleErrorCode(),
                                  "unknown pass '" + Name + "'"));
    bool Allocate = Fn == allocate;
    bool Check = CheckRegAlloc && (Allocate || Fn == hoistX86EdgeMoves);
    if (Check && !Allocate && none_of(ValueFlows, [](const auto &ValueFlow) {
          return ValueFlow.has_value();
        }))
      ExitOnErr(createStringError(inconvertibleErrorCode(),
                                  "--check-regalloc checks '" + Name +
                                      "' only behind the allocation"));
    bool Failed = false;
    for (auto [F, ValueFlow] : zip_equal(Functions, ValueFlows)) {
      if (Check && Allocate)
        ValueFlow.emplace(*F, *Tgt);
      Fn(*F, *Tgt, CFGInfo(*F));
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
    for (auto &F : Functions)
      dumpX86AllocationFlow(*F, *Tgt, outs());
    return 0;
  }
  if (DumpAnalysis) {
    for (auto &F : Functions) {
      CFGInfo CFG(*F);
      const DomTree &DT = CFG.Dominators;
      const LoopTree &LT = CFG.Loops;
      DenseMap<const Block *, unsigned> Pre;
      for (Block *B : domTreePreorder(DT))
        Pre[B] = Pre.size();
      outs() << "func @" << F->Name << '\n';
      for (Block *B : F->Blocks) {
        outs() << "  " << B->Name;
        if (!DT.getNode(B)) {
          outs() << " unreachable\n";
          continue;
        }
        auto *IDom = DT.getNode(B)->getIDom();
        const Loop *L = LT.getLoopFor(*B);
        outs() << " pre=" << Pre.lookup(B)
               << " idom=" << (IDom ? IDom->getBlock()->Name : "-")
               << " depth=" << L->Depth
               << " header=" << (L->Depth ? L->getHeader()->Name : "-")
               << " frequency=" << format("%.17g", CFG.Frequencies.get(*B))
               << '\n';
      }
    }
    return 0;
  }
  if (!Check) {
    for (auto &F : Functions)
      printFunction(outs(), *F);
    return 0;
  }
  StringMap<std::string> Expected = expectedOutputs(Buffer->getBuffer());
  int Result = 0;
  for (auto &F : Functions) {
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
