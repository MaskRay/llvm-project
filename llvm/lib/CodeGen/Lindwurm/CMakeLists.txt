include(CheckCXXCompilerFlag)

add_llvm_component_library(LLVMLindwurm
  Analysis.cpp
  CallerValues.cpp
  ClassConstraints.cpp
  CSE.cpp
  DeadCode.cpp
  DebugInstrs.cpp
  EdgeMoves.cpp
  IR.cpp
  Liveness.cpp
  MachineExport.cpp
  MachineImport.cpp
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
  RegAllocFinish.cpp
  RegAllocFlow.cpp
  RegAllocLoopInvariants.cpp
  RegAllocLoops.cpp
  RegAllocOperation.cpp
  RegAllocSpill.cpp
  Registers.cpp
  Scheduler.cpp
  SpillSlots.cpp
  Verifier.cpp

  # The header of CodeGen has a Value of its own.
  DISABLE_PCH_REUSE

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/CodeGen/Lindwurm

  LINK_COMPONENTS
  CodeGen
  Core
  MC
  Support
  )

# Block frequencies must not depend on whether the host fuses multiply-adds.
check_cxx_compiler_flag("-ffp-contract=off" CXX_SUPPORTS_FFP_CONTRACT_OFF)
if(CXX_SUPPORTS_FFP_CONTRACT_OFF)
  target_compile_options(LLVMLindwurm PRIVATE -ffp-contract=off)
endif()
