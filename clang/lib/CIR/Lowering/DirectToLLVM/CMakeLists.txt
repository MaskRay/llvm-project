add_clang_library(clangCIRLoweringDirectToLLVM
  LowerConstants.cpp
  LowerControl.cpp
  LowerMemory.cpp
  LowerModule.cpp
  LowerOffloadPrintf.cpp
  LowerOpenMP.cpp
  LowerRegions.cpp
  LowerScalar.cpp
  LowerToLLVM.cpp
  LowerTypes.cpp
  LowerVector.cpp

  LINK_COMPONENTS
  Analysis
  Core
  FrontendOffloading
  FrontendOpenMP
  Support
  TargetParser
  TransformUtils

  LINK_LIBS
  clangCIRIR
  clangCIRTransforms
  )
