add_clang_library(clangCIRAnalysis
  CIRAliasAnalysis.cpp
  CIRConstantFolding.cpp
  CIRFunctionExitAnalysis.cpp
  CIRPointsToAnalysis.cpp

  LINK_COMPONENTS
  Support

  LINK_LIBS
  clangCIRIR
  )
