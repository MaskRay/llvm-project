set(LLVM_LINK_COMPONENTS
  Core
  FrontendOffloading
  ipo
  Linker
  Support
  )

add_clang_library(clangCIRFrontendAction
  CIRGenAction.cpp
  CIRDiagnosticHandler.cpp
  CIRPasses.cpp

  LINK_LIBS
  clangAST
  clangBasic
  clangFrontend
  clangCIR
  clangCIRAnalysis
  clangCIRIR
  clangCIRLoweringDirectToLLVM
  clangCIRTransforms
  clangCodeGen
  clangCodeGenUtils
  clangSema
  )
