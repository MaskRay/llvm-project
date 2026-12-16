//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// x86-64 for the SSA machine IR of llvm/CodeGen/Lindwurm: its opcodes, derived
// from MCInstrInfo, and its passes.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_X86_LINDWURM_X86LINDWURM_H
#define LLVM_LIB_TARGET_X86_LINDWURM_X86LINDWURM_H

#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/Error.h"

namespace llvm::lindwurm {

class X86Target : public Target {
  struct Implementation;
  std::unique_ptr<Implementation> Impl;
  explicit X86Target(std::unique_ptr<Implementation> Impl);

public:
  static Expected<std::unique_ptr<X86Target>> create();
  ~X86Target() override;

  const RegisterTable &getRegisters() const override;
  const OperationName *lookupOperation(StringRef Name) const override;
  StringRef getConditionCodeName(unsigned CC) const override;
  bool lookupConditionCode(StringRef Name, unsigned &CC) const override;
  std::string finishOperation(Operation &Op) const override;

  const MCInstrInfo &getMCInstrInfo() const;
  // The operation of an LLVM opcode; null if MIR does not model it.
  const OperationName *getOperation(unsigned MCOpcode) const;
  // The subtarget that a function's `attributes` entry selects.
  std::unique_ptr<MCSubtargetInfo>
  createSubtargetInfo(StringRef FunctionAttributes) const;

  // For comparing the tables with another implementation's.
  void dumpOperations(raw_ostream &OS) const;
};

// The type of a result that an opcode declares, as the register model has
// it: 8, 16 and 32-bit registers are subregisters of 64-bit ones, and scalar
// floating-point values are in XMM registers.
Constraint makeX86ResultConstraint(const OperandSpec &Spec);

// Break the dependency of an instruction on the last value of a register that
// it writes only in part, or reads without needing it, where that value was
// written recently: zero the register in front, or read another one. Runs
// last before emission.
void breakFalseDependencies(MIFunction &F, const X86Target &Tgt);

} // namespace llvm::lindwurm

#endif
