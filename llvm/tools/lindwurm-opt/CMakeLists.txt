if(NOT "X86" IN_LIST LLVM_TARGETS_TO_BUILD)
  return()
endif()

set(LLVM_LINK_COMPONENTS
  Lindwurm
  MC
  Support
  TargetParser
  X86Desc
  X86Info
  X86Lindwurm
  )

add_llvm_tool(lindwurm-opt
  lindwurm-opt.cpp
  )

target_include_directories(lindwurm-opt PRIVATE
  ${LLVM_MAIN_SRC_DIR}/lib/Target/X86
  ${LLVM_BINARY_DIR}/lib/Target/X86
  )
