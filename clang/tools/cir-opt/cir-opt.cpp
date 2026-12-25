//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//
// Runs passes on a CIR module. A pass is an option, which may have options of
// its own: -cir-lib-opt, -cir-call-conv-lowering="target=x86_64". The passes
// run in the order of the command line.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Diagnostics.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Remark.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"

using namespace cir;
namespace cl = llvm::cl;

#ifdef CLANG_INCLUDE_TESTS
namespace cir::test {
ArrayRef<PassInfo> getTestPassInfos();
} // namespace cir::test
#endif

static cl::opt<std::string> inputFilename(cl::Positional, cl::init("-"),
                                          cl::desc("<input file>"));
static cl::opt<std::string> outputFilename("o", cl::init("-"),
                                           cl::desc("Output file"));
static cl::opt<bool> splitInputFile(
    "split-input-file",
    cl::desc("Process each chunk between '// -----' lines on its own"));
static cl::opt<bool> verifyDiagnostics(
    "verify-diagnostics",
    cl::desc("Check diagnostics against expected-* comments"));
static cl::opt<bool>
    verifyRoundtrip("verify-roundtrip",
                    cl::desc("Check that the module survives printing and "
                             "parsing"));
static cl::opt<std::string>
    passPipeline("pass-pipeline",
                 cl::desc("Passes to run, as in 'builtin.module(a,b{x=1})'"));

static const PassInfo *findPass(StringRef argument) {
  for (const PassInfo &info : getPassInfos())
    if (info.argument == argument)
      return &info;
#ifdef CLANG_INCLUDE_TESTS
  for (const PassInfo &info : test::getTestPassInfos())
    if (info.argument == argument)
      return &info;
#endif
  return nullptr;
}

static bool addPass(PassList &passes, StringRef argument, StringRef options) {
  const PassInfo *info = findPass(argument);
  if (!info) {
    llvm::WithColor::error() << "unknown pass '" << argument << "'\n";
    return false;
  }
  std::unique_ptr<Pass> pass = info->create();
  SmallVector<StringRef> settings;
  options.split(settings, ' ', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef setting : settings) {
    auto [key, value] = setting.split('=');
    if (failed(pass->setOption(key, value))) {
      llvm::WithColor::error() << "invalid option '" << setting << "' of pass '"
                               << argument << "'\n";
      return false;
    }
  }
  passes.push_back(std::move(pass));
  return true;
}

// Parses a list of `pass{options}` and `op(list)`, up to an unmatched `)`.
static bool parsePipeline(PassList &passes, StringRef &text) {
  do {
    text = text.ltrim();
    size_t end = text.find_first_of("{(),");
    StringRef name = text.take_front(end).rtrim();
    text = text.drop_front(name.size()).ltrim();
    if (text.consume_front("(")) {
      if (!parsePipeline(passes, text))
        return false;
      if (!text.consume_front(")")) {
        llvm::WithColor::error() << "expected ')' in the pass pipeline\n";
        return false;
      }
    } else {
      StringRef options;
      if (text.consume_front("{")) {
        options = text.take_until([](char c) { return c == '}'; });
        text = text.drop_front(options.size());
        if (!text.consume_front("}")) {
          llvm::WithColor::error() << "expected '}' in the pass pipeline\n";
          return false;
        }
      }
      if (!addPass(passes, name, options))
        return false;
    }
    text = text.ltrim();
  } while (text.consume_front(","));
  return true;
}

static std::string print(Operation *op, bool generic, bool locations) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, OpPrintingFlags().printGenericOpForm(generic).enableDebugInfo(
                    locations));
  return text;
}

// The locations of implicit terminators survive in the generic form only.
static LogicalResult checkRoundTrip(Operation *op) {
  for (bool generic : {true, false}) {
    Context context;
    OwningOpRef<Module> parsed(
        Module(parseModule(print(op, generic, /*locations=*/true), &context)));
    if (!parsed)
      return op->emitOpError("failed to parse the printed module");
    std::string reference = print(op, /*generic=*/true, /*locations=*/generic);
    std::string printed =
        print(*parsed, /*generic=*/true, /*locations=*/generic);
    if (printed != reference)
      return op->emitOpError()
             << "module differs after printing and parsing:\n<<<<<<Reference\n"
             << reference << "\n=====\n"
             << printed << "\n>>>>>roundtripped\n";
  }
  return success();
}

static LogicalResult process(llvm::SourceMgr &sourceMgr, Context &context,
                             const PassList &passes, raw_ostream &os) {
  OwningOpRef<Module> module(Module(parseModule(sourceMgr, &context)));
  if (!module)
    return failure();
  if (verifyRoundtrip && failed(checkRoundTrip(*module)))
    return failure();
  if (failed(runPasses(*module, passes, /*verifyEach=*/true)))
    return failure();
  (*module)->print(os);
  os << '\n';
  return success();
}

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);

  // Take the passes out before cl::opt sees the arguments.
  PassList passes;
  SmallVector<const char *> args = {argv[0]};
  for (StringRef arg : llvm::ArrayRef(argv, argc).drop_front()) {
    auto [name, options] = arg.ltrim('-').split('=');
    if (!arg.starts_with("-") || !findPass(name))
      args.push_back(arg.data());
    else if (!addPass(passes, name, options))
      return 1;
  }
  registerPassPrintingOptions();
  registerRemarkOptions();
  cl::ParseCommandLineOptions(args.size(), args.data(),
                              "CIR analysis and optimization tool\n");
  StringRef pipeline = passPipeline;
  if (!pipeline.empty() && !parsePipeline(passes, pipeline))
    return 1;
  if (!pipeline.empty()) {
    llvm::WithColor::error()
        << "unexpected '" << pipeline << "' in the pass pipeline\n";
    return 1;
  }

  auto input = llvm::MemoryBuffer::getFileOrSTDIN(inputFilename);
  if (std::error_code ec = input.getError()) {
    llvm::WithColor::error() << inputFilename << ": " << ec.message() << '\n';
    return 1;
  }
  std::error_code ec;
  llvm::ToolOutputFile output(outputFilename, ec, llvm::sys::fs::OF_Text);
  if (ec) {
    llvm::WithColor::error() << outputFilename << ": " << ec.message() << '\n';
    return 1;
  }

  if (failed(processInput(
          **input, splitInputFile, verifyDiagnostics, output.os(),
          [&](llvm::SourceMgr &sourceMgr, Context &context) {
            return process(sourceMgr, context, passes, output.os());
          })))
    return 1;
  output.keep();
  return 0;
}
