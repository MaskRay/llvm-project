//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Narrow values to the register classes of the operands that read them.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

// Whether every register that V may get is one of Class.
static bool fitsClass(const RegisterTable &Regs, const Value &V,
                      unsigned Class) {
  if (V.Type.Kind == Constraint::FixedReg)
    return Regs.contains(Class, V.Type.Reg);
  if (V.Type.Kind == Constraint::RegClass)
    return Regs.isSubClass(V.Type.Class, Class);
  return true;
}

namespace {
// Where a value lives in its block, half-open, with the class it is narrowed
// to. A position is twice the index of an operation; a copy takes the odd one
// in front of its reader.
struct Range {
  int Start, End;
  unsigned Class;
};
} // namespace

void lindwurm::constrainOperandClasses(MIFunction &F, MakeCopy Copy,
                                       CopyRegisterClass CopyClass,
                                       const RegUnits &Unallocatable,
                                       unsigned MinRegisters) {
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  for (Block *B : F.Blocks) {
    std::vector<Operation *> Operations(B->Operations.begin(),
                                        B->Operations.end());
    DenseMap<const Operation *, int> Positions;
    for (unsigned I = 0, E = Operations.size(); I != E; ++I)
      Positions[Operations[I]] = 2 * I;
    int BlockEnd = 2 * Operations.size();
    std::vector<Range> Ranges;

    // Where V lives in B; false if it lives beyond it.
    auto LocalRange = [&](const Value &V, Range &Live) {
      if (V.Owner == B)
        Live.Start = -1;
      else if (Operation *Def = V.getDefiningOperation();
               Def && Def->Parent == B)
        Live.Start = Positions.lookup(Def);
      else
        return false;
      Live.End = Live.Start + 1;
      for (Operand &Use : V.uses()) {
        if (Use.getReaderBlock() != B)
          return false;
        Live.End = std::max(Live.End, Use.getOperation()
                                          ? Positions.lookup(Use.getOperation())
                                          : BlockEnd);
      }
      return true;
    };
    // The most ranges in registers of Class live at once at a position of Live.
    auto MostLive = [&](const Range &Live, unsigned Class) {
      SmallVector<Range, 8> Within;
      for (const Range &R : Ranges)
        if (R.Start < Live.End && Live.Start < R.End &&
            Regs.isSubClass(R.Class, Class))
          Within.push_back(R);
      unsigned Most = 0;
      for (const Range &R : Within) {
        int Position = std::max(R.Start, Live.Start);
        Most =
            std::max<unsigned>(Most, count_if(Within, [&](const Range &O) {
                                 return O.Start <= Position && Position < O.End;
                               }));
      }
      return Most;
    };

    for (Operation *Op : Operations) {
      for (Operand *O : Op->Operands) {
        if (O->C.Kind != Constraint::RegClass)
          continue;
        Value &V = *O->get();
        unsigned Class = O->C.Class;
        if (isArbitrary(&V) || fitsClass(Regs, V, Class))
          continue;
        unsigned Home = CopyClass(V);
        if (Home == NoClass || !Regs.isSubClass(Class, Home))
          continue;
        unsigned Allocatable =
            count_if(Regs.getMembers(Class), [&](MCPhysReg R) {
              return !Regs.getUnits(R).intersects(Unallocatable);
            });
        Range Live;
        Live.Class = Class;
        if (V.Type.Kind == Constraint::RegClass && V.Owner != F.Blocks[0] &&
            Regs.isSubClass(Class, V.Type.Class) &&
            Allocatable >= MinRegisters && LocalRange(V, Live) &&
            MostLive(Live, Class) < Allocatable) {
          V.Type.Class = Class;
          Ranges.push_back(Live);
          continue;
        }
        Value &New = Copy(*Op, V, Class);
        assert(New.Type.Kind == Constraint::RegClass &&
               New.Type.Class == Class && "copy is not in the class asked for");
        O->set(&New);
        int Position = Positions.lookup(Op);
        Positions[New.getDefiningOperation()] = Position - 1;
        Ranges.push_back({Position - 1, Position, Class});
      }
    }
  }
}
