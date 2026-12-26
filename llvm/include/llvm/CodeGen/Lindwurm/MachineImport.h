//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the targets share of making a MachineFunction in SSA form an
// MIFunction. A virtual register becomes the value of its definition, and a
// copy, also of a part or into a wider register, another name of the value it
// copies. What a physical register holds is followed through each block, so
// that the instructions that read and write fixed registers read and define
// values. A PHI is a block argument.
//
// Memory and other effects are ordered by state: an effect reads the state
// after the effect in front of it and after the loads in between, each of
// which reads the state of that effect alone. A load of memory that nothing
// writes reads the arbitrary state, and an access to the frame also reads
// the frame-ready state.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_MACHINEIMPORT_H
#define LLVM_CODEGEN_LINDWURM_MACHINEIMPORT_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/Lindwurm/DebugInstrs.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/Support/Compiler.h"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class BasicBlock;
class MachineBasicBlock;
class MachineFrameInfo;
class MachineFunction;
class MachineInstr;
class MachineRegisterInfo;
class MCSymbol;
class TargetInstrInfo;

namespace lindwurm {

// An MIFunction made of a MachineFunction, and what leads back.
struct ImportedFunction {
  std::unique_ptr<MIFunction> F;
  // The frame index of each slot the MachineFunction has.
  DenseMap<const StackObject *, int> FrameIndices;
  // The operand that names each symbol, without its offset.
  StringMap<MachineOperand> Symbols;
  DenseMap<const Block *, const BasicBlock *> BasicBlocks;
  DenseMap<const Operation *, DebugLoc> Locations;
  // The instruction of each call, whose register mask, symbols, metadata and
  // call site information the export carries over.
  DenseMap<const Operation *, const MachineInstr *> Calls;
  // The labels in front of and behind each invoke.
  DenseMap<const Operation *, std::pair<MCSymbol *, MCSymbol *>> InvokeLabels;
  // The entry of MachineFunction::getLandingPads() that each landing pad stands
  // in for.
  DenseMap<const Block *, unsigned> LandingPads;
  // What the function returns in, in the order of the exit's arguments.
  SmallVector<MCRegister, 4> ReturnRegs;
  ImportedDebugInstrs Debug;
};

class LLVM_ABI MachineImporter {
public:
  virtual ~MachineImporter();
  // Fill the empty R.F. Returns what in MF has no MIR yet, or an empty string.
  std::string run();

protected:
  struct TargetTraits {
    const OperationName &Jump, &Unreachable;
    unsigned ReturnOpcode;
    MCRegister Flags;
    // What the unwinder sets for a landing pad, and a class for it.
    MCRegister UnwindRegs[2];
    unsigned UnwindClass;
    // What the offsets of incoming slots are from, relative to the stack
    // pointer at the entry.
    int64_t IncomingBase;
    // Whether finish() deals with debug values in virtual registers, which are
    // dropped otherwise.
    bool LocatesDebugValues;
  };

  MachineFunction &MF;
  ImportedFunction &R;
  MIFunction &F;
  const TargetTraits Traits;
  const TargetRegisterInfo &TRI;
  const TargetInstrInfo &TII;
  const MachineRegisterInfo &MRI;
  const MachineFrameInfo &MFI;
  const bool HasDebugInfo;

  DenseMap<const MachineBasicBlock *, Block *> Blocks;
  DenseMap<Register, Value *> VRegs;
  Block *Exit = nullptr;

  // Of the block being read: the state after its last effect, the states of
  // the loads since, and what the physical registers hold.
  Block *B = nullptr;
  Value *Effect = nullptr;
  SmallVector<Value *, 4> Loads;
  SmallVector<std::pair<MCRegister, Value *>, 8> Phys;
  // The registers among them that a copy wrote and nothing has read yet,
  // and whether one was overwritten so: MIR would not have that copy.
  SmallVector<MCRegister, 4> UnreadCopies;
  bool LostCopy = false;
  // The first label of the invoke of the block while it is open, and its call
  // once it was read.
  MCSymbol *InvokeBegin = nullptr;
  const Operation *Invoked = nullptr;

  MachineImporter(MachineFunction &MF, ImportedFunction &R,
                  const TargetTraits &Traits);

  // Whether the target reads functions such as MF.
  virtual bool checkTarget() = 0;
  // The constraint of a result in a register of RC, and that of a value in Reg
  // that the function is entered or left with; none if MIR has none.
  virtual std::optional<Constraint>
  getClassConstraint(const TargetRegisterClass &RC) = 0;
  virtual std::optional<Constraint> getFixedConstraint(MCRegister Reg) = 0;
  // Whether V, in Held, which overlaps Reg, is also what Reg holds.
  virtual bool holds(MCRegister Held, const Value &V, MCRegister Reg) const = 0;
  // Add the arguments of New between the state and those of the PHIs of MBB,
  // and what Edge passes them.
  virtual void addTargetArguments(const MachineBasicBlock &MBB, Block &New) {}
  virtual void addTargetOperands(BlockEdge &Edge,
                                 const MachineBasicBlock &Source,
                                 const MachineBasicBlock &Dest) {}
  // Create the blocks with their arguments.
  virtual bool createBlocks();
  // Before the instructions of MBB, and behind those but its terminators.
  virtual void startBlock(const MachineBasicBlock &MBB) {}
  virtual bool finishBlock(const MachineBasicBlock &MBB) { return true; }
  virtual bool importInstruction(const MachineInstr &MI) = 0;
  // Other terminators than none and a jump. End is the last state, and
  // Successors are those that MBB leads to itself.
  virtual bool importTerminators(const MachineBasicBlock &MBB,
                                 ArrayRef<const MachineInstr *> Terminators,
                                 ArrayRef<const MachineBasicBlock *> Successors,
                                 Value &End) = 0;
  // What an edge to a PHI with the operand MO passes, at the end of Source;
  // null if it has no definition.
  virtual Value *getPhiOperand(const MachineOperand &MO, Block &Source);
  // Once every operand has its value.
  virtual bool finish() = 0;

  // For matchVectorWidths(): the width of the vector registers of C, 0 for
  // other registers; let the untied operand of C, Bits wide, read a value of
  // ValueBits; and a move of V to a register Bits wide.
  virtual unsigned getVectorBits(const Constraint &C) const = 0;
  virtual bool readAtWidth(Constraint &C, unsigned Bits,
                           unsigned ValueBits) const = 0;
  virtual Operation &makeWidthMove(Value &V, unsigned Bits) = 0;

  // Note why the function has no MIR; false.
  bool refuse(const Twine &Why);
  bool refuse(const MachineInstr &MI, const Twine &Why);
  // Put Op, made of MI if that is given, at the end of the block.
  Operation &append(Operation &Op, const MachineInstr *MI = nullptr);
  Value &makeArbitrary(const Constraint &C, Block &In);
  Value &getFrameState();
  Value &getArbitraryState();
  // The state an effect reads, after the loads since the last one.
  Value &flushLoads();
  Value *findPhys(MCRegister Reg);
  void forgetPhys(MCRegister Reg);
  void setPhys(MCRegister Reg, Value &V);
  StackObject &getSlot(int FrameIndex);
  // End the block with Call, made of MI, as an operation of Invoke.
  bool importInvoke(const MachineInstr &MI, Operation &Call,
                    const OperationName *Invoke);
  BlockEdge &addEdge(const MachineBasicBlock &Source,
                     const MachineBasicBlock &Dest);
  // The edges of a conditional branch, and of the jump MI through Table.
  void addBranchEdges(const MachineBasicBlock &MBB,
                      const MachineBasicBlock &Taken,
                      const MachineBasicBlock &Other);
  bool addTableEdges(const MachineInstr &MI, unsigned Table);
  // A vector read at another width than its own: an untied operand of a class
  // reads the low part of a wider value in place, or a narrower value as the
  // register around it, whose bits above it nobody chose; a tied or fixed
  // operand and an edge read a move of the value to their width.
  bool matchVectorWidths();

private:
  struct PendingEdge {
    BlockEdge *Edge;
    const MachineBasicBlock *Source, *Dest;
  };

  std::string Refusal;
  DenseMap<int, StackObject *> Slots;
  // The state and the flags that each block ends with.
  DenseMap<const MachineBasicBlock *, Value *> EndStates, EndFlags;
  // The entry of MF.getLandingPads() of each landing pad, and the landing pad
  // and end label of the invoke that each label begins.
  DenseMap<const MachineBasicBlock *, unsigned> PadInfos;
  DenseMap<const MCSymbol *, std::pair<const MachineBasicBlock *, MCSymbol *>>
      InvokeRanges;
  // The block behind the invoke of each block that has one.
  DenseMap<const MachineBasicBlock *, Block *> Continuations;
  std::vector<PendingEdge> Edges;
  Value *FrameState = nullptr;
  Value *ArbitraryState = nullptr;
  // The end label and the landing pad of the invoke of the block.
  MCSymbol *InvokeEnd = nullptr;
  const MachineBasicBlock *InvokePad = nullptr;
  // Whether nothing but copies out of physical registers was read since the
  // start of the entry.
  bool AtEntry = false;

  bool checkFunction();
  bool findLandingPad(const MachineBasicBlock &MBB);
  bool importBlock(const MachineBasicBlock &MBB);
  bool importLabel(const MachineInstr &MI);
  void importDebug(const MachineInstr &MI);
  void noteNumbers(const MachineInstr &MI);
  bool readTerminators(const MachineBasicBlock &MBB);
  bool fillEdges();
};

} // namespace lindwurm
} // namespace llvm

#endif
