include(CheckCXXCompilerFlag)

add_llvm_component_library(LLVMLindwurm
  Analysis.cpp
  ClassConstraints.cpp
  CSE.cpp
  DeadCode.cpp
  EdgeMoves.cpp
  FalseDependencies.cpp
  IR.cpp
  Liveness.cpp
  MIR.cpp
  MIRParser.cpp
  MIRPrinter.cpp
  Placement.cpp
  Pressure.cpp
  RegAlloc.cpp
  RegAllocBlock.cpp
  RegAllocCheck.cpp
  RegAllocEdges.cpp
  RegAllocEntry.cpp
  RegAllocFilledStores.cpp
  RegAllocFinish.cpp
  RegAllocFlow.cpp
  RegAllocLoopInvariants.cpp
  RegAllocLoops.cpp
  RegAllocOperation.cpp
  RegAllocSpill.cpp
  Registers.cpp
  Scheduler.cpp
  Verifier.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/CodeGen/Lindwurm

  LINK_COMPONENTS
  MC
  Support
  )

# Block frequencies must not depend on whether the host fuses multiply-adds.
check_cxx_compiler_flag("-ffp-contract=off" CXX_SUPPORTS_FFP_CONTRACT_OFF)
if(CXX_SUPPORTS_FFP_CONTRACT_OFF)
  target_compile_options(LLVMLindwurm PRIVATE -ffp-contract=off)
endif()
