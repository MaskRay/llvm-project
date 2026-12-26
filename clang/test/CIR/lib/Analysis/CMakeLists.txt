set(LLVM_LINK_COMPONENTS
  Support
  )

add_clang_library(CIRTestAnalysis
  TestCIRAnalysis.cpp

  LINK_LIBS
  clangCIRAnalysis
  clangCIRIR
  clangCIRTransforms
  )
