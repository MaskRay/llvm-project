//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The debug instructions of a MachineFunction across its time as an MIFunction:
// the importer notes them with the effects that they are among, and the export
// places them among the instructions that these became.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_DEBUGINSTRS_H
#define LLVM_CODEGEN_LINDWURM_DEBUGINSTRS_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/Lindwurm/IR.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/Support/Compiler.h"
#include <vector>

namespace llvm {
class MachineBasicBlock;
class MachineFunction;
class MachineInstr;
class TargetInstrInfo;

namespace lindwurm {
class RegisterTable;

struct ImportedDebugInstrs {
  // The value of each instruction number and operand that debug instructions
  // may refer to.
  DenseMap<std::pair<unsigned, unsigned>, const Value *> NumberedValues;
  // The debug instructions and the effects among them, in order, with the
  // block each went to. Undef says that the location of a debug value is
  // dropped. Locations, if there are any, take the place of its operands: they
  // are immediates and references to instructions.
  struct Entry {
    const Block *B;
    const Operation *Op;
    const MachineInstr *Debug;
    bool Undef;
    SmallVector<MachineOperand, 0> Locations = {};
  };
  std::vector<Entry> Order;
};

class DebugInstrExporter {
  using Reference = std::pair<unsigned, unsigned>;
  using BlockMap = DenseMap<const Block *, MachineBasicBlock *>;
  using BlockSet = SmallPtrSetImpl<const Block *>;

  const ImportedDebugInstrs &Imported;
  MachineFunction &MF;
  const RegisterTable &Regs;
  const TargetInstrInfo &TII;
  // The operation of each instruction, if debug instructions have to find
  // their places among them, and the number and operand of the definition of
  // each value that they refer to.
  DenseMap<const MachineInstr *, const Operation *> Origins;
  DenseMap<const Value *, Reference> Numbers, NumberedDefs;
  const unsigned NumberingCount;

  MCRegister getResultRegister(const Value &V) const;
  MachineInstr &createInstr(const ImportedDebugInstrs::Entry &E) const;
  void placeInstrs(const MIFunction &F, const BlockMap &Blocks);
  void dropSupersededValues(const MIFunction &F, const BlockMap &Blocks,
                            const BlockSet &BarePads);
  void dropOvertakenReferences(const MIFunction &F, const BlockMap &Blocks,
                               const BlockSet &BarePads);

public:
  LLVM_ABI DebugInstrExporter(const ImportedDebugInstrs &Imported,
                              MachineFunction &MF, const RegisterTable &Regs);
  // MI is what Op becomes, or the last of several.
  void setOrigin(const MachineInstr &MI, const Operation &Op) {
    if (!Imported.Order.empty())
      Origins[&MI] = &Op;
  }
  // New takes the place of Old.
  LLVM_ABI void replaceInstr(const MachineInstr &Old, MachineInstr &New);
  // MI goes away.
  void forgetInstr(const MachineInstr &MI) { Origins.erase(&MI); }
  // Number the definitions of the values of Op that debug instructions refer
  // to: with the number of the instruction that Op was made of where each is
  // the same operand of MI as of that instruction, else with a new one.
  LLVM_ABI void numberResults(const Operation &Op, MachineInstr &MI);
  // Put the debug instructions into the blocks that those of F became. BarePads
  // are those that share the block of their successor.
  LLVM_ABI void run(const MIFunction &F, const BlockMap &Blocks,
                    const BlockSet &BarePads);
  // Take back the numbers, where the function stays as it was.
  LLVM_ABI void abandon();
};
} // namespace lindwurm
} // namespace llvm

#endif
