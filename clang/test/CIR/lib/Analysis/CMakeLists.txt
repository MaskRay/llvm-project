add_clang_library(CIRTestAnalysis
  TestCIRAnalysis.cpp

  LINK_LIBS
  clangCIRAnalysis
  clangCIRIR
  clangCIRTransforms
  )
