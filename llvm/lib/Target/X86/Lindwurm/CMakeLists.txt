add_llvm_component_library(LLVMX86Lindwurm
  X86FalseDependencies.cpp
  X86Flags.cpp
  X86Folds.cpp
  X86Operations.cpp
  X86Placement.cpp
  X86Schedule.cpp

  LINK_COMPONENTS
  Lindwurm
  MC
  Support
  TargetParser
  X86CodeGen
  X86Desc
  X86Info
  )
