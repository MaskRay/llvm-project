add_llvm_component_library(LLVMLindwurm
  Analysis.cpp
  ClassConstraints.cpp
  CSE.cpp
  FalseDependencies.cpp
  IR.cpp
  Liveness.cpp
  MIR.cpp
  MIRParser.cpp
  MIRPrinter.cpp
  Placement.cpp
  Pressure.cpp
  RegAllocFlow.cpp
  Registers.cpp
  Scheduler.cpp
  Verifier.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/CodeGen/Lindwurm

  LINK_COMPONENTS
  MC
  Support
  )
