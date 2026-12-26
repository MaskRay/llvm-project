//===--- CIRGenAction.cpp - LLVM Code generation Frontend Action ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/FrontendAction/CIRGenAction.h"
#include "CIRDiagnosticHandler.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Basic/DiagnosticCodeGen.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/CIR/CIRToCIRPasses.h"
#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Context.h"
#include "clang/CIR/IR/Hooks.h"
#include "clang/CIR/IR/Module.h"
#include "clang/CIR/LowerToLLVM.h"
#include "clang/CodeGen/BackendUtil.h"
#include "clang/CodeGen/ModuleLinker.h"
#include "clang/CodeGenUtils/BackendDiagnosticHandler.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaConsumer.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/BuryPointer.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/raw_ostream.h"

using namespace cir;
using namespace clang;

namespace cir {

static BackendAction
getBackendActionFromOutputType(CIRGenAction::OutputType Action) {
  switch (Action) {
  case CIRGenAction::OutputType::EmitCIR:
  case CIRGenAction::OutputType::EmitCIRBC:
    assert(false &&
           "Unsupported output type for getBackendActionFromOutputType!");
    break; // Unreachable, but fall through to report that
  case CIRGenAction::OutputType::EmitAssembly:
    return BackendAction::Backend_EmitAssembly;
  case CIRGenAction::OutputType::EmitBC:
    return BackendAction::Backend_EmitBC;
  case CIRGenAction::OutputType::EmitLLVM:
    return BackendAction::Backend_EmitLL;
  case CIRGenAction::OutputType::EmitObj:
    return BackendAction::Backend_EmitObj;
  }
  // We should only get here if a non-enum value is passed in or we went through
  // the assert(false) case above
  llvm_unreachable("Unsupported output type!");
}

// Print \p CIRModule the way -emit-cir does, so that CIR emitted from source
// and CIR printed back from ClangIR input use the same form.
static void printCIRModule(cir::Module CIRModule, raw_ostream &OS) {
  cir::OpPrintingFlags Flags;
  Flags.enableDebugInfo(/*enable=*/true, /*prettyForm=*/false);
  CIRModule->print(OS, Flags);
}

// Reads the device binary named by -foffload-include-binary and embeds it
// into the host module. wrapSYCLBinaries also appends the registration ctor
// at priority 101 when no registration-function out-param is supplied.
static void embedSYCLDeviceBinary(CompilerInstance &CI, llvm::Module &M) {
  StringRef fileName = CI.getCodeGenOpts().OffloadBinaryToEmbedFile;
  auto bufferOrErr = CI.getVirtualFileSystem().getBufferForFile(fileName);
  if (std::error_code ec = bufferOrErr.getError()) {
    CI.getDiagnostics().Report(diag::err_cannot_open_file)
        << fileName << ec.message();
    return;
  }
  std::unique_ptr<llvm::MemoryBuffer> buffer = std::move(bufferOrErr.get());
  if (llvm::Error err = llvm::offloading::wrapSYCLBinaries(
          M, ArrayRef<char>(buffer->getBufferStart(), buffer->getBufferSize()),
          /*IsFinalizedImage=*/true)) {
    CI.getDiagnostics().Report(diag::err_fe_error_backend)
        << llvm::toString(std::move(err));
    return;
  }
}

// Whether to verify the CIR that CIRGen and the passes produce.
static bool shouldVerifyCIR(const FrontendOptions &FEOpts,
                            const CodeGenOptions &CGO) {
  return CGO.VerifyModule && !FEOpts.ClangIRDisableCIRVerifier;
}

// Runs the CIR-to-CIR pipeline on \p CIRModule unless -clangir-disable-passes
// is given.
static cir::LogicalResult runCIRPipeline(const FrontendOptions &FEOpts,
                                         const LangOptions &LangOpts,
                                         const CodeGenOptions &CGO,
                                         CIRGenAction::OutputType Action,
                                         cir::Module CIRModule) {
  if (FEOpts.ClangIRDisablePasses)
    return cir::success();
  const bool EnableLibOpt =
      FEOpts.ClangIRLibOptEnabled && (CGO.OptimizationLevel > 0);
  // Lowering to LLVM IR folds operations and merges blocks as well.
  const bool EnableCanonicalize =
      Action == CIRGenAction::OutputType::EmitCIR || CGO.OptimizationLevel > 0;
  return runCIRToCIRPasses(
      CIRModule, shouldVerifyCIR(FEOpts, CGO),
      LangOpts.getTrivialAutoVarInit() !=
          LangOptions::TrivialAutoVarInitKind::Uninitialized,
      EnableCanonicalize, FEOpts.ClangIREnableIdiomRecognizer,
      CGO.OptimizationLevel > 0, EnableLibOpt, FEOpts.ClangIRLibOptOptions,
      FEOpts.ClangIRCallConvLowering);
}

// Emits the output requested by \p Action for \p CIRModule, a CIR module that
// has been through the CIR-to-CIR pipeline. Language facts are read from the
// module's #cir.lowering_options and target facts from \p CI, so this
// does not need an ASTContext and can also run on CIR loaded from a file.
// \p ReleaseCIR, if set, runs after the lowering. \p CIRModule is not used
// after that.
static void
emitCIRModuleOutput(CIRGenAction::OutputType Action, CompilerInstance &CI,
                    cir::Module CIRModule, llvm::LLVMContext &LLVMCtx,
                    SmallVectorImpl<::clang::LinkModule> &LinkModules,
                    BackendDiagnosticConsumer &DiagConsumer,
                    std::unique_ptr<raw_pwrite_stream> OutputStream,
                    llvm::function_ref<void()> ReleaseCIR = {}) {
  CodeGenOptions &CGO = CI.getCodeGenOpts();
  switch (Action) {
  case CIRGenAction::OutputType::EmitCIR:
    if (OutputStream && CIRModule)
      printCIRModule(CIRModule, *OutputStream);
    break;
  case CIRGenAction::OutputType::EmitCIRBC:
    CI.getDiagnostics().Report(diag::err_cir_bc_write_failed);
    break;
  case CIRGenAction::OutputType::EmitLLVM:
  case CIRGenAction::OutputType::EmitBC:
  case CIRGenAction::OutputType::EmitObj:
  case CIRGenAction::OutputType::EmitAssembly: {
    StringRef saveTempsPrefix = CGO.SaveTempsFilePrefix;
    std::string cirSaveTempsOutFile;
    if (!saveTempsPrefix.empty()) {
      SmallString<128> stem(saveTempsPrefix);
      llvm::sys::path::replace_extension(stem, "cir");
      cirSaveTempsOutFile = std::string(stem);
    }

    if (!cirSaveTempsOutFile.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream out(cirSaveTempsOutFile, ec);
      if (!ec)
        CIRModule->print(out);
    }

    // If errors occurred during codegen, stop before running the backend.
    if (CI.getDiagnostics().hasErrorOccurred())
      return;

    // Route LLVM backend diagnostics (optimization remarks, unsupported
    // features, inline-asm errors, etc.) through clang diagnostics for
    // the remainder of the LLVM-emitting pipeline.
    std::unique_ptr<llvm::DiagnosticHandler> OldDiagnosticHandler =
        LLVMCtx.getDiagnosticHandler();
    llvm::scope_exit RestoreDiagnosticHandler([&]() {
      LLVMCtx.setDiagnosticHandler(std::move(OldDiagnosticHandler));
    });
    LLVMCtx.setDiagnosticHandler(DiagConsumer.createDiagnosticHandler());

    // Backend components (e.g. the inline-asm parser) reach the filesystem
    // through the context's VFS, which must be set to stay within the IO
    // sandbox.
    LLVMCtx.setVirtualFileSystem(CI.getVirtualFileSystemPtr());

    std::unique_ptr<llvm::Module> LLVMModule =
        direct::lowerDirectlyFromCIRToLLVMIR(
            CIRModule, LLVMCtx, &CI.getVirtualFileSystem(),
            /*disableVerification=*/!CGO.VerifyModule,
            /*releaseBodies=*/bool(ReleaseCIR));
    if (!LLVMModule) {
      // Lowering errors are already routed through CIRDiagnosticHandler.
      // Only emit the generic error if nothing was reported.
      if (!CI.getDiagnostics().hasErrorOccurred())
        CI.getDiagnostics().Report(diag::err_cir_to_llvm_lowering_failed);
      return;
    }

    LLVMModule->setDataLayout(CI.getTarget().getDataLayoutString());

    if (ReleaseCIR)
      ReleaseCIR();

    if (linkInModules(*LLVMModule, LinkModules, CGO, CI.getLangOpts(),
                      CI.getTargetOpts(), DiagConsumer))
      return;

    const LangOptions &LangOpts = CI.getLangOpts();

    // Embed the offloaded SYCL device binary into the host module.
    if (LangOpts.SYCLIsHost && !CGO.OffloadBinaryToEmbedFile.empty())
      embedSYCLDeviceBinary(CI, *LLVMModule);

    // Nothing registers embedded objects for OpenMP or non-RDC CUDA yet.
    // LangOptions::CUDA is also set for HIP.
    if (!CGO.OffloadObjects.empty() &&
        ((LangOpts.CUDA && !LangOpts.GPURelocatableDeviceCode) ||
         !LangOpts.OMPTargetTriples.empty())) {
      DiagnosticsEngine &Diags = CI.getDiagnostics();
      Diags.Report(Diags.getCustomDiagID(
          DiagnosticsEngine::Error,
          "ClangIR code gen Not Yet Implemented: embedding offload objects "
          "for CUDA, HIP or OpenMP offloading"));
      return;
    }

    // If there is device offloading code embed it in the host now.
    EmbedObject(LLVMModule.get(), CGO, CI.getVirtualFileSystem(),
                CI.getDiagnostics());

    EmbedBitcode(LLVMModule.get(), CGO, llvm::MemoryBufferRef());

    BackendAction BEAction = getBackendActionFromOutputType(Action);
    emitBackendOutput(CI, CGO, LLVMModule.get(), BEAction,
                      CI.getVirtualFileSystemPtr(), std::move(OutputStream));
    if (CI.getFrontendOpts().DisableFree)
      llvm::BuryPointer(std::move(LLVMModule));
    break;
  }
  }
}

// Whether the last statement of `fd` calls a function Sema inferred to always
// throw, which Sema exempts from -Wreturn-type. Like Sema, this does not look
// into coroutine bodies.
// TODO: CIRGen does not carry InferredNoReturnAttr yet, so this reads the AST.
// Once a FuncOp attribute records it, check the call on CIR in the analysis
// and remove this helper.
static bool endsInThrowingCall(const FunctionDecl *fd) {
  const auto *cs = dyn_cast<CompoundStmt>(fd->getBody());
  if (!cs || cs->body_empty())
    return false;
  const Stmt *last = cs->body_back();
  if (const auto *ewc = dyn_cast<ExprWithCleanups>(last))
    last = ewc->getSubExpr();
  const auto *call = dyn_cast<CallExpr>(last);
  const FunctionDecl *callee = call ? call->getDirectCallee() : nullptr;
  return callee && callee->hasAttr<InferredNoReturnAttr>();
}

// The diag::FalloffFunctionKind of `func`.
static unsigned getFalloffKind(cir::FuncOp func) {
  if (func.getLambda())
    return diag::FalloffFunctionKind::Lambda;
  if (func.getCoroutine())
    return diag::FalloffFunctionKind::Coroutine;
  return diag::FalloffFunctionKind::Function;
}

// Issue -Wreturn-type from ClangIR's function exit analysis.
static void issueReturnTypeWarnings(CompilerInstance &ci, CIRGenerator &gen) {
  llvm::TimeTraceScope scope("ClangIR return-type warnings");
  DiagnosticsEngine &diags = ci.getDiagnostics();
  const LangOptions &langOpts = ci.getLangOpts();
  auto getDiagID = [&](cir::FuncOp func, const FunctionDecl *fd) -> unsigned {
    if (!func.getLambda() && !langOpts.CPlusPlus && !langOpts.C99 &&
        fd->isMain())
      return diag::ext_main_no_return;
    return diag::warn_falloff_nonvoid;
  };

  // Like Sema, analyze only the functions that can get the warning. A
  // constructor or destructor may have several CIR functions, so only the
  // first one is analyzed.
  cir::Module module = gen.getModule();
  llvm::SmallVector<cir::FuncOp> funcs;
  llvm::SmallVector<const FunctionDecl *> decls;
  llvm::SmallPtrSet<const FunctionDecl *, 8> seen;
  for (cir::FuncOp func : module.getOps<cir::FuncOp>()) {
    if (func.getBody().empty() || !mustReturnValue(func))
      continue;
    const auto *fd = dyn_cast_or_null<FunctionDecl>(
        gen.getDeclForMangledName(func.getSymName()));
    if (!fd || diags.isIgnored(getDiagID(func, fd), fd->getLocation()) ||
        endsInThrowingCall(fd) || !seen.insert(fd).second)
      continue;
    funcs.push_back(func);
    decls.push_back(fd);
  }

  llvm::SmallVector<FunctionExitResult> results =
      analyzeFunctionExits(module, funcs);
  for (auto [fd, result] : llvm::zip_equal(decls, results)) {
    if (!result.mayReachEndWithoutValue())
      continue;
    diags.Report(fd->getBody()->getEndLoc(), getDiagID(result.func, fd))
        << getFalloffKind(result.func)
        << (result.kind == FunctionExitKind::MayReachEnd);

    // The CFG check runs while the function is instantiated, so its
    // diagnostic carries this note.
    if (fd->isTemplateInstantiation())
      diags.Report(fd->getPointOfInstantiation(),
                   fd->getPrimaryTemplate()
                       ? diag::note_function_template_spec_here
                       : diag::note_template_member_function_here)
          << fd;
  }
}

class CIRGenConsumer : public clang::SemaConsumer {

  void anchor() override;

  CIRGenAction::OutputType Action;

  CompilerInstance &CI;

  std::unique_ptr<raw_pwrite_stream> OutputStream;

  ASTContext *Context{nullptr};
  IntrusiveRefCntPtr<llvm::vfs::FileSystem> FS;
  std::unique_ptr<CIRGenerator> Gen;
  const FrontendOptions &FEOptions;
  CodeGenOptions &CGO;

  llvm::LLVMContext &LLVMCtx;
  SmallVectorImpl<::clang::LinkModule> &LinkModules;

  std::optional<CIRDiagnosticHandler> DiagHandler;

  // Translates LLVM backend diagnostics (raised while lowering CIR to LLVM
  // IR and while running emitBackendOutput) into clang diagnostics; shared
  // with classic CodeGen's BackendConsumer.
  BackendDiagnosticConsumer DiagConsumer;

  // The analysis-based warnings Sema left to this consumer.
  ClangIRAnalysisWarningSet IssuedAnalysisWarnings;

public:
  CIRGenConsumer(CIRGenAction::OutputType Action, CompilerInstance &CI,
                 CodeGenOptions &CGO, std::unique_ptr<raw_pwrite_stream> OS,
                 llvm::LLVMContext &LLVMCtx,
                 SmallVectorImpl<::clang::LinkModule> &LinkModules)
      : Action(Action), CI(CI), OutputStream(std::move(OS)),
        FS(&CI.getVirtualFileSystem()),
        Gen(std::make_unique<CIRGenerator>(CI.getDiagnostics(), std::move(FS),
                                           CI.getCodeGenOpts())),
        FEOptions(CI.getFrontendOpts()), CGO(CGO), LLVMCtx(LLVMCtx),
        LinkModules(LinkModules),
        DiagConsumer(CI.getDiagnostics(), CI.getCodeGenOpts()) {}

  ~CIRGenConsumer() override {
    if (FEOptions.DisableFree)
      llvm::BuryPointer(std::move(Gen));
  }

  void Initialize(ASTContext &Ctx) override {
    assert(!Context && "initialized multiple times");
    Context = &Ctx;
    DiagConsumer.setSourceManager(&Ctx.getSourceManager());
    Gen->Initialize(Ctx);
    // Install the CIR diagnostic handler now that CIRGenerator owns its
    // Context. Lifetime is tied to this consumer, which spans CIRGen,
    // CIR-to-CIR passes, and CIR-to-LLVM lowering.
    DiagHandler.emplace(&Gen->getCIRContext(), CI.getDiagnostics(),
                        CI.getSourceManager(), CI.getFileManager());
  }

  void InitializeSema(Sema &S) override {
    // Sema leaves these warnings to this consumer.
    S.AnalysisWarnings.setIssuedByClangIR(FEOptions.ClangIRAnalysisWarnings);
    IssuedAnalysisWarnings = FEOptions.ClangIRAnalysisWarnings;
  }

  bool HandleTopLevelDecl(DeclGroupRef D) override {
    Gen->HandleTopLevelDecl(D);
    return true;
  }

  void HandleCXXStaticMemberVarInstantiation(clang::VarDecl *VD) override {
    Gen->HandleCXXStaticMemberVarInstantiation(VD);
  }

  void HandleOpenACCRoutineReference(const FunctionDecl *FD,
                                     const OpenACCRoutineDecl *RD) override {
    Gen->HandleOpenACCRoutineReference(FD, RD);
  }

  void HandleInlineFunctionDefinition(FunctionDecl *D) override {
    Gen->HandleInlineFunctionDefinition(D);
  }

  void HandleTranslationUnit(ASTContext &C) override {
    Gen->HandleTranslationUnit(C);

    if (shouldVerifyCIR(FEOptions, CGO)) {
      if (!Gen->verifyModule()) {
        // Verifier output already routed through ClangIRDiagnosticHandler.
        // Only emit the generic fatal if nothing more specific was reported.
        if (!CI.getDiagnostics().hasErrorOccurred())
          CI.getDiagnostics().Report(
              diag::err_cir_verification_failed_pre_passes);
        llvm::report_fatal_error(
            "CIR codegen: module verification error before running CIR passes");
        return;
      }
    }

    // The analysis needs CIRGen output, before passes rewrite it. Like a Sema
    // error, a warning promoted to an error stops compilation here.
    if (IssuedAnalysisWarnings.contains(ClangIRAnalysisWarning::ReturnType) &&
        !CI.getDiagnostics().hasErrorOccurred()) {
      issueReturnTypeWarnings(CI, *Gen);
      if (CI.getDiagnostics().hasErrorOccurred())
        return;
    }

    cir::Module CIRModule = Gen->getModule();

    // Map the emitted functions back to their source declarations so backend
    // diagnostics point at the original source.
    for (cir::FuncOp Func : CIRModule.getOps<cir::FuncOp>())
      if (const Decl *FD = Gen->getDeclForMangledName(Func.getSymName()))
        DiagConsumer.addFunctionSourceLocation(Func.getSymName(),
                                               C.getFullLoc(FD->getLocation()));

    // The passes and the lowering only use CIR.
    Gen->finishCodeGen();
    if (CGO.ClearASTBeforeBackend) {
      C.cleanup();
      C.getAllocator().Reset();
    }

    if (runCIRPipeline(FEOptions, CI.getLangOpts(), CGO, Action, CIRModule)
            .failed()) {
      // Pass-side errors already routed through ClangIRDiagnosticHandler.
      // Skip the generic catch-all if a specific diagnostic was emitted.
      if (!CI.getDiagnostics().hasErrorOccurred())
        CI.getDiagnostics().Report(diag::err_cir_to_cir_transform_failed);
      return;
    }

    auto ReleaseCIR = [&] {
      // Free the CIR, so that it does not add to the peak memory use of the
      // backend.
      DiagHandler.reset();
      Gen.reset();
    };
    emitCIRModuleOutput(Action, CI, CIRModule, LLVMCtx, LinkModules,
                        DiagConsumer, std::move(OutputStream), ReleaseCIR);
  }

  void HandleTagDeclDefinition(TagDecl *D) override {
    PrettyStackTraceDecl CrashInfo(D, SourceLocation(),
                                   Context->getSourceManager(),
                                   "CIR generation of declaration");
    Gen->HandleTagDeclDefinition(D);
  }

  void HandleTagDeclRequiredDefinition(const TagDecl *D) override {
    Gen->HandleTagDeclRequiredDefinition(D);
  }

  void CompleteTentativeDefinition(VarDecl *D) override {
    Gen->CompleteTentativeDefinition(D);
  }

  void HandleVTable(CXXRecordDecl *RD) override { Gen->HandleVTable(RD); }
};
} // namespace cir

void CIRGenConsumer::anchor() {}

CIRGenAction::CIRGenAction(OutputType Act) : Action(Act) {}

CIRGenAction::~CIRGenAction() = default;

bool CIRGenAction::BeginSourceFileAction(CompilerInstance &CI) {
  Ctx = std::make_unique<llvm::LLVMContext>(&CI.getLibraryOptions());
  Ctx->setVirtualFileSystem(CI.getVirtualFileSystemPtr());
  if (clang::loadLinkModules(CI, *Ctx, LinkModules,
                             /*OnlyInternalized=*/false))
    return false;
  return ASTFrontendAction::BeginSourceFileAction(CI);
}

static std::unique_ptr<raw_pwrite_stream>
getOutputStream(CompilerInstance &CI, StringRef InFile,
                CIRGenAction::OutputType Action);

void CIRGenAction::ExecuteAction() {
  if (getCurrentFileKind().getLanguage() != Language::CIR) {
    ASTFrontendAction::ExecuteAction();
    return;
  }

  CompilerInstance &CI = getCompilerInstance();
  DiagnosticsEngine &Diags = CI.getDiagnostics();
  SourceManager &SM = CI.getSourceManager();

  std::unique_ptr<raw_pwrite_stream> OS = CI.takeOutputStream();
  if (!OS)
    OS = getOutputStream(CI, getCurrentFileOrBufferName(), Action);
  if (!OS)
    return;

  std::optional<llvm::MemoryBufferRef> MainFile =
      SM.getBufferOrNone(SM.getMainFileID());
  if (!MainFile)
    return;

  cir::Context Context;

  // Route parser and verifier errors through clang's diagnostics. Parse
  // errors point into the .cir input. Verifier errors use the location of
  // the failing op, which for CIR emitted by CIRGen is a location in the
  // original source file; that file is not loaded in the SourceManager, so
  // the handler reports such errors with the original location as text.
  // TODO: Decide where errors in CIRGen-produced input should point: at the
  // .cir text, or at the original source.
  CIRDiagnosticHandler DiagHandler(&Context, Diags, SM, CI.getFileManager());

  llvm::SourceMgr ParserSM;
  ParserSM.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(MainFile->getBuffer(),
                                       MainFile->getBufferIdentifier()),
      llvm::SMLoc());
  cir::Owning<cir::Module> Module(cir::parseModule(ParserSM, &Context));
  if (!Module) {
    if (!Diags.hasErrorOccurred())
      Diags.Report(diag::err_invalid_cir);
    return;
  }

  // CIR is lowered for the target ABI of its own triple, so a module emitted
  // for a different target cannot be retargeted by overriding its triple.
  auto ModuleTriple = cir::dyn_cast_if_present<cir::StringAttr>(
      (*Module)->getAttr(cir::AttrName::Triple));
  if (!ModuleTriple) {
    Diags.Report(diag::err_cir_input_missing_triple);
    return;
  }
  const std::string &TargetTriple = CI.getTarget().getTriple().str();
  if (ModuleTriple.getValue() != TargetTriple) {
    Diags.Report(diag::err_cir_input_triple_mismatch)
        << ModuleTriple.getValue() << TargetTriple;
    return;
  }

  // ClangIR input may already have been through the pipeline in an earlier
  // invocation (e.g. -emit-cir). Its passes are safe to rerun, so run it whole.
  if (runCIRPipeline(CI.getFrontendOpts(), CI.getLangOpts(),
                     CI.getCodeGenOpts(), Action, *Module)
          .failed()) {
    if (!Diags.hasErrorOccurred())
      Diags.Report(diag::err_cir_to_cir_transform_failed);
    return;
  }
  BackendDiagnosticConsumer DiagConsumer(Diags, CI.getCodeGenOpts());
  DiagConsumer.setSourceManager(&SM);
  emitCIRModuleOutput(Action, CI, *Module, *Ctx, LinkModules, DiagConsumer,
                      std::move(OS));
}

static std::unique_ptr<raw_pwrite_stream>
getOutputStream(CompilerInstance &CI, StringRef InFile,
                CIRGenAction::OutputType Action) {
  switch (Action) {
  case CIRGenAction::OutputType::EmitAssembly:
    return CI.createDefaultOutputFile(false, InFile, "s");
  case CIRGenAction::OutputType::EmitCIR:
    return CI.createDefaultOutputFile(false, InFile, "cir");
  case CIRGenAction::OutputType::EmitCIRBC:
    return CI.createDefaultOutputFile(true, InFile, "cirbc");
  case CIRGenAction::OutputType::EmitLLVM:
    return CI.createDefaultOutputFile(false, InFile, "ll");
  case CIRGenAction::OutputType::EmitBC:
    return CI.createDefaultOutputFile(true, InFile, "bc");
  case CIRGenAction::OutputType::EmitObj:
    return CI.createDefaultOutputFile(true, InFile, "o");
  }
  llvm_unreachable("Invalid CIRGenAction::OutputType");
}

std::unique_ptr<ASTConsumer>
CIRGenAction::CreateASTConsumer(CompilerInstance &CI, StringRef InFile) {
  std::unique_ptr<llvm::raw_pwrite_stream> Out = CI.takeOutputStream();

  if (!Out)
    Out = getOutputStream(CI, InFile, Action);

  auto Result = std::make_unique<cir::CIRGenConsumer>(
      Action, CI, CI.getCodeGenOpts(), std::move(Out), *Ctx, LinkModules);

  return Result;
}

void EmitAssemblyAction::anchor() {}
EmitAssemblyAction::EmitAssemblyAction()
    : CIRGenAction(OutputType::EmitAssembly) {}

void EmitCIRAction::anchor() {}
EmitCIRAction::EmitCIRAction() : CIRGenAction(OutputType::EmitCIR) {}

void EmitCIRBCAction::anchor() {}
EmitCIRBCAction::EmitCIRBCAction() : CIRGenAction(OutputType::EmitCIRBC) {}

void EmitLLVMAction::anchor() {}
EmitLLVMAction::EmitLLVMAction() : CIRGenAction(OutputType::EmitLLVM) {}

void EmitBCAction::anchor() {}
EmitBCAction::EmitBCAction() : CIRGenAction(OutputType::EmitBC) {}

void EmitObjAction::anchor() {}
EmitObjAction::EmitObjAction() : CIRGenAction(OutputType::EmitObj) {}
