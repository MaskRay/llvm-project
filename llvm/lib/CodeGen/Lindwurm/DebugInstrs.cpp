//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/DebugInstrs.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/CodeGen/Lindwurm/MIR.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define DEBUG_TYPE "lindwurm"

STATISTIC(NumDebugKept, "Number of debug instructions kept");
STATISTIC(NumDebugPhis, "Number of DBG_PHIs made of PHIs");
STATISTIC(NumRefsDropped,
          "Number of instruction references made undef: no definition left");
STATISTIC(NumSuperseded, "Number of debug values dropped: another of the "
                         "variable follows at the same place");
STATISTIC(NumRefsOvertaken, "Number of instruction references made undef: "
                            "defined behind the next location of the variable");
STATISTIC(NumLocationsDropped,
          "Number of register locations of debug values made undef or of "
          "DBG_PHIs dropped");

DebugInstrExporter::DebugInstrExporter(const ImportedDebugInstrs &Imported,
                                       MachineFunction &MF,
                                       const RegisterTable &Regs)
    : Imported(Imported), MF(MF), Regs(Regs),
      TII(*MF.getSubtarget().getInstrInfo()),
      NumberingCount(MF.DebugInstrNumberingCount) {
  for (auto [Number, V] : Imported.NumberedValues)
    Numbers[V] = Number;
}

MCRegister
DebugInstrExporter::getResultRegister(const lindwurm::Value &V) const {
  return Regs.getValueRegister(V.Type.Reg, V.Type.SubReg);
}

void DebugInstrExporter::abandon() {
  MF.setDebugInstrNumberingCount(NumberingCount);
}

void DebugInstrExporter::replaceInstr(const MachineInstr &Old,
                                      MachineInstr &New) {
  // The results are the same operands of both.
  New.setDebugInstrNum(Old.peekDebugInstrNum());
  if (const Operation *Op = Origins.lookup(&Old))
    setOrigin(New, *Op);
  Origins.erase(&Old);
}

void DebugInstrExporter::numberResults(const Operation &Op, MachineInstr &MI) {
  SmallVector<std::pair<const lindwurm::Value *, unsigned>, 2> Defs;
  unsigned Number = 0;
  bool Same = true;
  for (const lindwurm::Value *Result : Op.Results) {
    auto It = Numbers.find(Result);
    MCRegister Reg = getResultRegister(*Result);
    if (It == Numbers.end() || !Reg)
      continue;
    for (const MachineOperand &MO : MI.all_defs()) {
      if (MO.getReg() != Reg)
        continue;
      Defs.push_back({Result, MO.getOperandNo()});
      Same &= It->second.second == MO.getOperandNo() &&
              (!Number || Number == It->second.first);
      Number = It->second.first;
      break;
    }
  }
  if (Defs.empty())
    return;
  if (Same)
    MI.setDebugInstrNum(Number);
  for (auto [Result, Index] : Defs)
    NumberedDefs[Result] = {MI.getDebugInstrNum(), Index};
}

MachineInstr &
DebugInstrExporter::createInstr(const ImportedDebugInstrs::Entry &E) const {
  const MachineInstr &Old = *E.Debug;
  if (E.Undef || none_of(E.Locations, [](const MachineOperand &MO) {
        return MO.isDbgInstrRef();
      })) {
    MachineInstr &Debug = *MF.CloneMachineInstr(&Old);
    if (!E.Undef && !E.Locations.empty())
      for (auto [MO, New] : zip(Debug.debug_operands(), E.Locations))
        if (MO.isReg())
          MO.ChangeToImmediate(New.getImm());
    return Debug;
  }
  // As InstrEmitter does it.
  const DIExpression *Expr = Old.getDebugExpression();
  if (Old.isIndirectDebugValue())
    Expr = DIExpression::append(Expr, dwarf::DW_OP_deref);
  if (!Old.isDebugValueList())
    Expr = DIExpression::convertToVariadicExpression(Expr);
  return *BuildMI(MF, Old.getDebugLoc(), TII.get(TargetOpcode::DBG_INSTR_REF),
                  /*IsIndirect=*/false, E.Locations, Old.getDebugVariable(),
                  Expr);
}

// Each debug instruction goes behind the instruction of the last effect in
// front of it in its block, whose order the schedule keeps, else behind the
// labels at the block start; in front of the terminators and never in front
// of the debug instruction before it. A definition behind it in the block is
// a use before the definition, which starts the location there. A reference
// to a value that no instruction defines any more becomes undef; a PHI that
// one refers to is a DBG_PHI of the register that its block argument is in.
void DebugInstrExporter::placeInstrs(const MIFunction &F,
                                     const BlockMap &Blocks) {
  DenseSet<Reference> Defined;
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *Dest = Blocks.lookup(B);
    for (const lindwurm::Value *Argument : B->Arguments) {
      auto It = Numbers.find(Argument);
      MCRegister Reg = getResultRegister(*Argument);
      if (It == Numbers.end() || !Dest || !Reg || !Argument->hasUses())
        continue;
      BuildMI(*Dest, Dest->SkipPHIsLabelsAndDebug(Dest->begin()), DebugLoc(),
              TII.get(TargetOpcode::DBG_PHI))
          .addReg(Reg)
          .addImm(It->second.first);
      Defined.insert(It->second);
      ++NumDebugPhis;
    }
  }
  SmallVector<MachineFunction::DebugSubstitution, 8> Added;
  for (auto [Number, V] : Imported.NumberedValues) {
    auto It = NumberedDefs.find(V);
    if (It == NumberedDefs.end())
      continue;
    Defined.insert(Number);
    if (It->second != Number)
      Added.push_back({Number, It->second, 0});
  }
  for (const ImportedDebugInstrs::Entry &E : Imported.Order)
    if (E.Debug && E.Debug->isDebugPHI() && !E.Undef)
      Defined.insert({E.Debug->getOperand(1).getImm(), 0});
  DenseMap<Reference, Reference> Substitutions;
  for (const MachineFunction::DebugSubstitution &S : MF.DebugValueSubstitutions)
    Substitutions[S.Src] = S.Dest;
  auto IsDefined = [&](Reference P) {
    for (auto It = Substitutions.find(P); It != Substitutions.end();
         It = Substitutions.find(P))
      P = It->second;
    return Defined.contains(P);
  };

  DenseMap<const Operation *, const MachineInstr *> Placed;
  for (auto [MI, Op] : Origins)
    Placed[Op] = MI;
  const Block *B = nullptr;
  MachineBasicBlock *MBB = nullptr;
  SmallVector<MachineInstr *, 32> Instrs;
  DenseMap<const MachineInstr *, unsigned> Order;
  // Indices into Instrs: the first that a debug instruction may go in front
  // of, the first terminator, behind the last effect, the last place.
  unsigned Start = 0, End = 0, Behind = 0, Last = 0;
  for (const ImportedDebugInstrs::Entry &E : Imported.Order) {
    if (E.B != B) {
      B = E.B;
      MBB = Blocks.lookup(B);
      Instrs.clear();
      Order.clear();
      for (MachineInstr &MI : *MBB)
        if (!MI.isDebugInstr()) {
          Order[&MI] = Instrs.size();
          Instrs.push_back(&MI);
        }
      Start = 0;
      while (Start != Instrs.size() && Instrs[Start]->isLabel())
        ++Start;
      Behind = Last = Start;
      auto Terminator = MBB->getFirstTerminator();
      End = Terminator == MBB->end() ? Instrs.size() : Order[&*Terminator];
    }
    if (E.Op) {
      if (const MachineInstr *MI = Placed.lookup(E.Op);
          MI && MI->getParent() == MBB)
        Behind = std::max(Order[MI] + 1, Start);
      continue;
    }
    bool Undef = E.Undef;
    if (Undef && E.Debug->isDebugPHI()) {
      ++NumLocationsDropped;
      continue;
    }
    MachineInstr &Debug = createInstr(E);
    if (Debug.isDebugRef() &&
        any_of(Debug.debug_operands(), [&](const MachineOperand &MO) {
          return MO.isDbgInstrRef() && !IsDefined({MO.getInstrRefInstrIndex(),
                                                   MO.getInstrRefOpIndex()});
        })) {
      Undef = true;
      ++NumRefsDropped;
    } else if (Undef) {
      ++NumLocationsDropped;
    } else {
      ++NumDebugKept;
    }
    Last = std::min(std::max(Behind, Last), End);
    MBB->insert(Last < Instrs.size() ? Instrs[Last]->getIterator() : MBB->end(),
                &Debug);
    if (!Undef)
      continue;
    if (Debug.isDebugRef())
      Debug.setDesc(TII.get(TargetOpcode::DBG_VALUE_LIST));
    for (MachineOperand &MO : Debug.debug_operands())
      if (MO.isReg() || MO.isDbgInstrRef())
        MO.ChangeToRegister(Register(), /*isDef=*/false, /*isImp=*/false,
                            /*isKill=*/false, /*isDead=*/false,
                            /*isUndef=*/false, /*isDebug=*/true);
  }
  erase_if(MF.DebugValueSubstitutions,
           [&](const MachineFunction::DebugSubstitution &S) {
             return !IsDefined(S.Src);
           });
  llvm::sort(Added);
  append_range(MF.DebugValueSubstitutions, Added);
}

// A debug value that another of its variable follows with nothing but debug
// instructions between has an empty range; LiveDebugVariables may emit the two
// at one slot index in the other order, so it is dropped.
void DebugInstrExporter::dropSupersededValues(const MIFunction &F,
                                              const BlockMap &Blocks,
                                              const BlockSet &BarePads) {
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *DebugMBB = Blocks.lookup(B);
    if (!DebugMBB || BarePads.contains(B))
      continue;
    DenseMap<DebugVariable, MachineInstr *> Last;
    for (MachineInstr &MI : make_early_inc_range(*DebugMBB)) {
      if (!MI.isDebugInstr()) {
        Last.clear();
        continue;
      }
      if (!MI.isDebugValueLike())
        continue;
      MachineInstr *&Previous =
          Last[{MI.getDebugVariable(), MI.getDebugExpression(),
                MI.getDebugLoc()->getInlinedAt()}];
      if (Previous) {
        Previous->eraseFromParent();
        ++NumSuperseded;
      }
      Previous = &MI;
    }
  }
}

// InstrRefBasedLDV starts the location of a reference to a value defined
// behind it in its block at the definition, also where a later debug
// instruction of the variable comes first: such a reference is made undef.
void DebugInstrExporter::dropOvertakenReferences(const MIFunction &F,
                                                 const BlockMap &Blocks,
                                                 const BlockSet &BarePads) {
  DenseMap<Reference, Reference> Substitutions;
  for (const MachineFunction::DebugSubstitution &S : MF.DebugValueSubstitutions)
    Substitutions[S.Src] = S.Dest;
  for (const Block *B : F.Blocks) {
    MachineBasicBlock *DebugMBB = Blocks.lookup(B);
    if (!DebugMBB || BarePads.contains(B))
      continue;
    DenseMap<unsigned, unsigned> Defined;
    SmallVector<MachineInstr *, 32> Instrs(make_pointer_range(*DebugMBB));
    for (unsigned I = 0, E = Instrs.size(); I != E; ++I)
      if (unsigned Number = Instrs[I]->peekDebugInstrNum())
        Defined[Number] = I;
    // The position of the next debug instruction of the same variable.
    DenseMap<DebugVariable, unsigned> Next;
    for (unsigned I = Instrs.size(); I--;) {
      MachineInstr &MI = *Instrs[I];
      if (!MI.isDebugValueLike())
        continue;
      DebugVariable Var(MI.getDebugVariable(), MI.getDebugExpression(),
                        MI.getDebugLoc()->getInlinedAt());
      auto [It, New] = Next.try_emplace(Var, I);
      unsigned Later = It->second;
      It->second = I;
      if (New || !MI.isDebugRef() ||
          none_of(MI.debug_operands(), [&](const MachineOperand &MO) {
            if (!MO.isDbgInstrRef())
              return false;
            Reference P(MO.getInstrRefInstrIndex(), MO.getInstrRefOpIndex());
            for (auto S = Substitutions.find(P); S != Substitutions.end();
                 S = Substitutions.find(P))
              P = S->second;
            return Defined.lookup(P.first) > Later;
          }))
        continue;
      ++NumRefsOvertaken;
      MI.setDesc(TII.get(TargetOpcode::DBG_VALUE_LIST));
      for (MachineOperand &MO : MI.debug_operands())
        if (MO.isDbgInstrRef())
          MO.ChangeToRegister(Register(), /*isDef=*/false, /*isImp=*/false,
                              /*isKill=*/false, /*isDead=*/false,
                              /*isUndef=*/false, /*isDebug=*/true);
    }
  }
}

void DebugInstrExporter::run(const MIFunction &F, const BlockMap &Blocks,
                             const BlockSet &BarePads) {
  placeInstrs(F, Blocks);
  dropSupersededValues(F, Blocks, BarePads);
  dropOvertakenReferences(F, Blocks, BarePads);
}
