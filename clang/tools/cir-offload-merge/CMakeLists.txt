set(LLVM_LINK_COMPONENTS
  Option
  Support
  )

set(LLVM_TARGET_DEFINITIONS Opts.td)
llvm_tablegen(Opts.inc -gen-opt-parser-defs)
add_public_tablegen_target(CIROffloadMergeOptsTableGen)

add_clang_tool(cir-offload-merge
  cir-offload-merge.cpp

  DEPENDS
  CIROffloadMergeOptsTableGen
  )

clang_target_link_libraries(cir-offload-merge
  PRIVATE
  clangCIRIR
  )
