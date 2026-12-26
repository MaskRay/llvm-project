set(
  LLVM_LINK_COMPONENTS
  Core
  FrontendOpenMP
  Support
  TargetParser
)

add_clang_library(clangCIR
  CIRDataLayoutSpec.cpp
  CIRGenerator.cpp
  CIRGenAsm.cpp
  CIRGenAtomic.cpp
  CIRGenBuilder.cpp
  CIRGenBuiltin.cpp
  CIRGenBuiltinAArch64.cpp
  CIRGenBuiltinAMDGPU.cpp
  CIRGenBuiltinNVPTX.cpp
  CIRGenAMDGPU.cpp
  CIRGenBuiltinRISCV.cpp
  CIRGenBuiltinSPIRV.cpp
  CIRGenBuiltinX86.cpp
  CIRGenCall.cpp
  CIRGenClass.cpp
  CIRGenCleanup.cpp
  CIRGenCoroutine.cpp
  CIRGenCUDANV.cpp
  CIRGenCUDARuntime.cpp
  CIRGenCXX.cpp
  CIRGenCXXABI.cpp
  CIRGenDecl.cpp
  CIRGenDeclCXX.cpp
  CIRGenException.cpp
  CIRGenExpr.cpp
  CIRGenExprAggregate.cpp
  CIRGenExprComplex.cpp
  CIRGenExprConstant.cpp
  CIRGenExprCXX.cpp
  CIRGenExprScalar.cpp
  CIRGenFunction.cpp
  CIRGenItaniumCXXABI.cpp
  CIRGenMicrosoftCXXABI.cpp
  CIRGenModule.cpp
  CIRGenOpenMP.cpp
  CIRGenOpenMPTarget.cpp
  CIRGenPointerAuth.cpp
  CIRGenRecordLayoutBuilder.cpp
  CIRGenStmt.cpp
  CIRGenSYCL.cpp
  CIRGenTBAA.cpp
  CIRGenTypes.cpp
  CIRGenVTables.cpp
  SanitizerMetadata.cpp
  TargetInfo.cpp
  Targets/AArch64.cpp
  Targets/AMDGPU.cpp
  Targets/NVPTX.cpp
  Targets/SPIRV.cpp
  Targets/SystemZ.cpp

  DISABLE_PCH_REUSE # PCH contains private headers
  PRECOMPILE_HEADERS
  [["pch.h"]]

  LINK_LIBS
  clangAST
  clangBasic
  clangCIRAnalysis
  clangCIRIR
  clangCodeGenUtils
  clangLex
)

# MSVC treats the anonymous namespace forward declaration of ScalarExprEmitter
# in CIRGenFunction.h (compiled into the PCH) as distinct from the one in
# CIRGenExprScalar.cpp, causing error C2872 ('ScalarExprEmitter': ambiguous
# symbol).
if (MSVC)
  set_source_files_properties(CIRGenExprScalar.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
endif()
