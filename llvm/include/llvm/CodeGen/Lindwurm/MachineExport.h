//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the targets share of replacing the body of a MachineFunction with that
// of the MIFunction made of it, which has registers assigned.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_MACHINEEXPORT_H
#define LLVM_CODEGEN_LINDWURM_MACHINEEXPORT_H

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/CodeGen/Lindwurm/MachineImport.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"

namespace llvm::lindwurm {

class LLVM_ABI MachineExporter {
public:
  virtual ~MachineExporter();
  // Returns what in R.F has no machine instruction, with MF as it was, or an
  // empty string. MF has no virtual registers and no PHIs then.
  std::string run();

protected:
  ImportedFunction &R;
  MIFunction &F;
  MachineFunction &MF;
  const RegisterTable &Regs;
  const TargetInstrInfo &TII;
  MachineFrameInfo &MFI;
  std::string Problem;

  // The block that each block becomes, and the one being filled.
  DenseMap<const Block *, MachineBasicBlock *> Blocks;
  MachineBasicBlock *MBB = nullptr;
  DebugInstrExporter Debug;

  MachineExporter(ImportedFunction &R, MachineFunction &MF);

  // Once Blocks has the empty blocks.
  virtual void startBlocks() {}
  // Append what Op becomes to MBB; false with a problem noted.
  virtual bool exportOperation(const Operation &Op) = 0;
  // Complete the filled blocks New, with their live-in registers.
  virtual bool finishBlocks(ArrayRef<MachineBasicBlock *> New) = 0;
  // Undo what startBlocks() changed, after a problem.
  virtual void abandon() {}
  // Lead the jump tables to the new blocks.
  virtual void exportJumpTables() = 0;
  // Have MIB define all of the register of which Result is a part, where
  // something reads more, as far as liveness goes.
  virtual void addWholeRegister(MachineInstrBuilder &MIB,
                                const Value &Result) = 0;

  bool fail(const Operation &Op, const Twine &Why);
  // Whether V is bits nobody chose that no register holds.
  static bool isUnheldArbitrary(const Value &V);
  int getFrameIndex(const StackObject &Slot);
  MCRegister getResultRegister(const Value &V) const;
  // The register that O reads, 0 with a problem noted. Undef says that it
  // reads bits nobody chose.
  MCRegister getOperandRegister(const Operation &Op, const Operand &O,
                                bool &Undef);
  // Add what the explicit operands of MIB, made of Op, do not say: which fixed
  // registers hold nothing that is read, and which results are wider.
  void completeDefs(MachineInstrBuilder &MIB, const Operation &Op);
  // Add to the call MIB what the call that Op was made of has attached, and
  // the registers of the arguments and, where it returns here, the results.
  bool completeCall(MachineInstrBuilder &MIB, const Operation &Op);
  // Add what a return reads.
  void addReturnRegisters(MachineInstrBuilder &MIB, const Operation &Op);
  // Compute the registers live into Of, blocks in the order of the function.
  static void computeLiveIns(ArrayRef<MachineBasicBlock *> Of);

private:
  DenseMap<const StackObject *, int> FrameIndices;
  SmallVector<int, 8> NewFrameIndices;
  // The label of each landing pad: that of the entry of getLandingPads() for
  // the first one that stands in for it, a new one for the others.
  DenseMap<const Block *, MCSymbol *> PadLabels;
  SmallDenseSet<unsigned, 4> LabeledPads;
  // The landing pads that are the block they jump to, which only they enter.
  SmallPtrSet<const Block *, 8> BarePads;
  // The calls with what they carry over.
  SmallVector<std::pair<const MachineInstr *, MachineInstr *>, 8> Calls;

  void defineArbitraryArguments(const BlockEdge &Edge);
  bool startPad(const Block &B);
  bool exportBlock(const Block &B);
  void exportLandingPads();
};

} // namespace llvm::lindwurm

#endif
