add_llvm_component_library(LLVMLindwurm
  FalseDependencies.cpp
  IR.cpp
  Liveness.cpp
  MIR.cpp
  MIRParser.cpp
  MIRPrinter.cpp
  Registers.cpp
  Verifier.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/CodeGen/Lindwurm

  LINK_COMPONENTS
  MC
  Support
  )
