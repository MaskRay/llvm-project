//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// After BreakFalseDeps and the reaching-definition analysis it uses. The
// distance is found by walking back from each instruction instead, with the
// clearance as the bound of the walk.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isInstruction(const Operation *Op) {
  return !Op->hasTrait(Trait::Unscheduled | Trait::NoCode);
}

static bool writes(const Operation &Op, const RegUnits &Units,
                   const RegisterTable &Regs) {
  for (Value *Result : Op.Results)
    if (unsigned Reg = Result->Type.assignedReg())
      if (Regs.getUnits(Reg).intersects(Units))
        return true;
  return false;
}

unsigned lindwurm::distanceToLastWrite(const MIFunction &F, const Operation &Op,
                                       const RegUnits &Units, unsigned Limit) {
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  unsigned Best = Limit;
  struct Walk {
    Block *B;
    // The operations of B to walk back through, from the last.
    unsigned End;
    // How many instructions lie between them and Op.
    unsigned Distance;
  };
  // First what is in front of Op in its own block, then whole predecessors,
  // which may be its block again.
  Block *Start = Op.Parent;
  SmallVector<Walk, 8> Pending;
  Pending.push_back(
      {Start,
       unsigned(find(Start->Operations, &Op) - Start->Operations.begin()), 0});
  DenseMap<Block *, unsigned> Entered;
  Block *Entry = &F.getEntry();
  while (!Pending.empty()) {
    Walk Current = Pending.pop_back_val();
    unsigned Distance = Current.Distance;
    bool Written = false;
    for (unsigned I = Current.End; I-- != 0;) {
      Operation *Candidate = Current.B->Operations[I];
      if (!isInstruction(Candidate))
        continue;
      ++Distance;
      if (Distance < Best && !writes(*Candidate, Units, Regs))
        continue;
      Best = std::min(Best, Distance);
      Written = true;
      break;
    }
    if (Written)
      continue;
    if (Current.B == Entry && Entry->Ins.empty()) {
      for (Value *Argument : Entry->Arguments)
        if (unsigned Reg = Argument->Type.assignedReg())
          if (Regs.getUnits(Reg).intersects(Units))
            Best = std::min(Best, Distance + 1);
      continue;
    }
    for (BlockEdge *Edge : Current.B->Ins) {
      Block *Source = Edge->Source;
      auto [It, Inserted] = Entered.try_emplace(Source, Distance);
      if (!Inserted) {
        if (It->second <= Distance)
          continue;
        It->second = Distance;
      }
      Pending.push_back({Source, Source->Operations.size(), Distance});
    }
  }
  return Best;
}

unsigned lindwurm::breakFalseDependencies(
    MIFunction &F,
    function_ref<bool(Operation &, unsigned &, unsigned &)> Clearance,
    function_ref<void(Operation &, unsigned)> InsertBreak) {
  assert(F.hasProperty(FunctionProperty::RegistersAssigned) &&
         F.hasProperty(FunctionProperty::BlocksLayouted));
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  unsigned Count = 0;
  for (Block *B : F.Blocks) {
    SmallVector<Operation *, 32> Operations(B->Operations.begin(),
                                            B->Operations.end());
    for (Operation *Op : Operations) {
      unsigned Reg, Preferred;
      if (!Clearance(*Op, Reg, Preferred) ||
          distanceToLastWrite(F, *Op, Regs.getUnits(Reg), Preferred) >=
              Preferred)
        continue;
      InsertBreak(*Op, Reg);
      ++Count;
    }
  }
  return Count;
}
