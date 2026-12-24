//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation: the driver, and the register that a loop header shares
// with the value its back edge carries.
//
//===----------------------------------------------------------------------===//

#include "RegAllocImpl.h"

using namespace llvm;
using namespace llvm::lindwurm;

// The classes that Reads ask for; false if one of them is tied or fixed.
static bool untiedReadClasses(ArrayRef<Operand *> Reads,
                              SmallVectorImpl<unsigned> &Classes) {
  for (Operand *Use : Reads) {
    if (Use->C.Kind != Constraint::RegClass || Use->C.TiedTo >= 0)
      return false;
    Classes.push_back(Use->C.Class);
  }
  return true;
}

// Let an argument that only the header reads and the value its back edges
// carry, which is defined behind its last read, share a register nothing
// else in the header uses: that saves the copy on the back edge for one on
// the entry.
void Allocator::coalesceHeaderRegisters(RegAllocState &S, Block &B) {
  const Loop *L = getLoop(B);
  if (L->Depth == 0 || L->getHeader() != &B)
    return;
  SmallVector<BlockEdge *, 4> BackEdges;
  double BackWeight = 0, EntryWeight = 0;
  for (BlockEdge *Edge : B.Ins)
    if (Loops.contains(*L, *Edge->Source)) {
      BackEdges.push_back(Edge);
      BackWeight += edgeWeight(*Edge);
    }
  for (BlockEdge *Edge : B.Ins)
    if (!Loops.contains(*L, *Edge->Source))
      EntryWeight += edgeWeight(*Edge);
  if (BackWeight <= EntryWeight)
    return;
  DenseMap<Operation *, unsigned> Positions;
  AllocState &Entry = *entryState(B);
  RegUnits Occupied = assignedUnits(Entry) | UnallocatableUnits;
  for (unsigned I = 0, E = B.Operations.size(); I != E; ++I) {
    Operation *Op = B.Operations[I];
    Positions[Op] = I;
    Occupied |= operationClobbers(*Op);
    for (Value *Result : Op->Results)
      if (unsigned Reg = Result->Type.assignedReg())
        Occupied |= units(Reg);
    for (Operand *O : Op->Operands)
      if (unsigned Reg = O->get()->Type.assignedReg())
        Occupied |= units(Reg);
  }
  auto ReadsIn = [&](Value *V, SmallVectorImpl<Operand *> &Reads) {
    for (Operand &Use : V->uses())
      if (Use.getOperation() && Use.getOperation()->Parent == &B)
        Reads.push_back(&Use);
  };
  SortedValueSet MovedSources;
  for (Value *Argument : blockArguments(B)) {
    Constraint &Type = Argument->Type;
    if (Type.Kind != Constraint::RegClass ||
        !Entry.Register.contains(Argument) || SpillInfos.contains(Argument) ||
        S.Register.contains(Argument))
      continue;
    SmallVector<Operand *, 4> Reads;
    ReadsIn(Argument, Reads);
    if (Reads.empty() || Reads.size() != Argument->getNumUses())
      continue;
    SmallVector<unsigned, 8> Classes;
    if (!untiedReadClasses(Reads, Classes))
      continue;
    Value *Source = nullptr;
    bool OneSource = !BackEdges.empty();
    for (BlockEdge *Edge : BackEdges) {
      Value *Passed = Edge->Operands[Argument->Number]->get();
      if (Source && Source != Passed)
        OneSource = false;
      Source = Passed;
    }
    if (!OneSource)
      continue;
    Constraint &SourceType = Source->Type;
    Operation *Definition = Source->getDefiningOperation();
    if (MovedSources.contains(Source) || !Definition ||
        Definition->Parent != &B)
      continue;
    unsigned LastRead = 0;
    for (Operand *Use : Reads)
      LastRead = std::max(LastRead, Positions[Use->getOperation()]);
    if (Positions[Definition] <= LastRead ||
        SourceType.Kind != Constraint::RegClass || SourceType.TiedTo >= 0 ||
        SpillInfos.contains(Source) || S.Current.lookup(Source) != Source ||
        S.Register.find(Source)->second == Entry.getRegister(Argument))
      continue;
    SmallVector<Operand *, 4> SourceReads;
    ReadsIn(Source, SourceReads);
    if (!untiedReadClasses(SourceReads, Classes))
      continue;
    for (MCPhysReg Reg : Regs.getMembers(Type.Class)) {
      if (!available(Occupied, Reg) || !Regs.contains(SourceType.Class, Reg) ||
          any_of(Classes,
                 [&](unsigned Class) { return !Regs.contains(Class, Reg); }))
        continue;
      freeRegister(S, Source, S.Register.find(Source)->second);
      Type.Reg = Reg;
      Entry.Register[Argument] = Reg;
      SourceType.Reg = Reg;
      assignRegister(S, Source, Reg);
      Occupied |= units(Reg);
      MovedSources.insert(Source);
      break;
    }
  }
}

Allocator::Allocator(MIFunction &F, const CFGInfo &CFG, RegAllocTarget &Target)
    : F(F), Target(Target), Regs(F.Tgt.getRegisters()),
      ReversePostOrder(CFG.ReversePostOrder), Dominators(CFG.Dominators),
      Loops(CFG.Loops),
      Probabilities(CFG.Probabilities), Frequencies(CFG.Frequencies),
      UnallocatableUnits(Target.Unallocatable),
      UnallocatableModeled(Target.UnallocatableModeled) {}

double Allocator::weight(unsigned Number) {
  return std::min(Frequencies.get(Number), 1000000.0);
}

void Allocator::run() {
  assert(F.hasProperty(FunctionProperty::Scheduled));
  Live = std::make_unique<Liveness>(F);
  // Only loops ask for the pressure, of their own blocks.
  DenseSet<const Block *> InLoops;
  for (Block *B : F.Blocks)
    if (getLoop(*B)->Depth)
      InLoops.insert(B);
  std::optional<RegisterPressure> Pressure;
  if (!Target.PressureBanks.empty() && !InLoops.empty())
    Pressure = computeRegisterPressure(F, *Live, Target.PressureBanks, InLoops);
  if (Pressure && Target.CarryLoopInvariants &&
      carryLoopInvariants(
          F, *Live, *Pressure, Loops, Frequencies, Target,
          [](const Value &V) { return isRematerializable(&V); }, Carried)) {
    Live = std::make_unique<Liveness>(F);
    Pressure = computeRegisterPressure(F, *Live, Target.PressureBanks, InLoops);
  }
  Flow = std::make_unique<FlowInfo>(
      F, *Live, Loops, Frequencies,
      [&](const Value &V) { return Target.getCopyClass(V); });
  computeValueOrder();
  SpillLeader.reset(F.getNumValueIds());
  Origin.reset(F.getNumValueIds());
  BoundaryParameters.resize(F.getNumBlockNumbers());
  prepareLoopCosts(Pressure ? &*Pressure : nullptr);
  findCalls();
  findCallerValues();
  coalesceSpillSlots();

  std::vector<BlockEdge *> Edges;
  for (Block *B : ReversePostOrder) {
    CurrentBlock = B;
    FlowCursor NextUses = cursor(*B);
    AllocState &Entry = EntryStates.set(*B, computeEntryState(*B, NextUses));
    // Each edge is recorded once, when both of its ends are allocated.
    for (BlockEdge *Edge : B->Ins)
      if (AllocatedBlocks.contains(Edge->Source))
        Edges.push_back(Edge);

    RegAllocState State(*this, *B, UnallocatableUnits, NextUses);
    seedState(State, Entry);
    allocateBlock(State, *B);
    coalesceHeaderRegisters(State, *B);
    ExitStates.set(*B, snapshot(State));
    for (BlockEdge *Edge : B->Outs)
      if (AllocatedBlocks.contains(Edge->Dest))
        Edges.push_back(Edge);
  }

  for (BlockEdge *Edge : Edges)
    reconcileFrom(*Edge);

  // Last, so that every eviction point is on record before the stores that
  // have to reach them are placed.
  emitDeferredSpills();
  for (Value *Argument : DemotedArguments) {
    (void)Argument;
    assert(!Argument->hasUses() && "argument in memory is still read");
  }
  for (Block *B : F.Blocks)
    for (auto &[V, Parameter] : BoundaryParameters[B->Number])
      if (!entryState(*B)->Register.contains(V)) {
        assert(!Parameter->hasUses());
        removeBlockArgument(*Parameter);
      }
  simplifyBoundaryParameters();
  foldAllocatedReloads();
  // Allocation leaves values nobody reads: a chain of preservation copies
  // that a later spill made unnecessary, a definition every use of which got
  // its own recreation, and block arguments for restored values that the
  // block evicted before reading.
  removeDeadCode(F);
  if (foldAllocatedConstants())
    removeDeadCode(F);
}

void lindwurm::allocateRegisters(MIFunction &F, const CFGInfo &CFG,
                                 RegAllocTarget &Target) {
  Allocator(F, CFG, Target).run();
}
