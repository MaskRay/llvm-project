add_llvm_component_library(LLVMX86Lindwurm
  X86FalseDependencies.cpp
  X86Operations.cpp

  LINK_COMPONENTS
  Lindwurm
  MC
  Support
  TargetParser
  X86Desc
  X86Info
  )
