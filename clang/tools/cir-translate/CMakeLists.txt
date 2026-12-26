set(LLVM_LINK_COMPONENTS
  Core
  Support
  TargetParser
  )

add_clang_tool(cir-translate
  cir-translate.cpp
  )

clang_target_link_libraries(cir-translate
  PRIVATE
  clangBasic
  clangCIR
  clangCIRIR
  clangCIRLoweringDirectToLLVM
  clangCIRTransforms
  )
