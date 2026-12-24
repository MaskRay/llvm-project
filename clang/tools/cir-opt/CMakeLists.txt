set(LLVM_LINK_COMPONENTS
  Support
  )

add_clang_tool(cir-opt
  cir-opt.cpp
  )

if(CLANG_INCLUDE_TESTS)
  target_compile_definitions(cir-opt PRIVATE CLANG_INCLUDE_TESTS)
  set(cir_opt_test_libs CIRTestAnalysis)
endif()

clang_target_link_libraries(cir-opt
  PRIVATE
  ${cir_opt_test_libs}
  clangCIRIR
  clangCIRTransforms
  )
