//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Register allocation for x86: the classes values and operands get before it,
// and the moves it inserts.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include "llvm/MC/MCSubtargetInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

static bool isMaskClass(unsigned Class) {
  switch (Class) {
  case X86::VK1RegClassID:
  case X86::VK2RegClassID:
  case X86::VK4RegClassID:
  case X86::VK8RegClassID:
  case X86::VK16RegClassID:
  case X86::VK32RegClassID:
  case X86::VK64RegClassID:
  case X86::VK1WMRegClassID:
  case X86::VK2WMRegClassID:
  case X86::VK4WMRegClassID:
  case X86::VK8WMRegClassID:
  case X86::VK16WMRegClassID:
  case X86::VK32WMRegClassID:
  case X86::VK64WMRegClassID:
    return true;
  default:
    return false;
  }
}

namespace {
// What the moves have to know of a function: its registers and which of its
// values are read only as 32 bits.
struct X86Moves {
  const X86Target &Tgt;
  const RegisterTable &Regs;
  MIFunction &F;
  // Whether the mask registers hold more than 16 lanes (AVX-512 BW).
  bool WideMasks;
  // The results that are whole registers but read only narrow.
  DenseSet<const Value *> Narrow;

  X86Moves(const X86Target &Tgt, MIFunction &F, const MCSubtargetInfo &STI)
      : Tgt(Tgt), Regs(Tgt.getRegisters()), F(F),
        WideMasks(STI.hasFeature(X86::FeatureBWI)) {}

  bool isMask(const Value &V) const {
    if (V.Type.Kind == Constraint::FixedReg)
      return Regs.contains(X86::VK64RegClassID, V.Type.Reg);
    return V.Type.Kind == Constraint::RegClass && isMaskClass(V.Type.Class);
  }
  // The bytes of the vector register of V: 16, 32 or 64, 0 for any other.
  unsigned getVectorBytes(const Value &V) const {
    if (V.Type.Kind == Constraint::FixedReg) {
      unsigned Reg = V.Type.Reg;
      if (Regs.contains(X86::VR512RegClassID, Reg))
        return 64;
      if (Regs.contains(X86::VR256XRegClassID, Reg))
        return 32;
      return Regs.contains(X86::VR128XRegClassID, Reg) ? 16 : 0;
    }
    switch (V.Type.Class) {
    case X86::VR512RegClassID:
    case X86::VR512_0_15RegClassID:
      return 64;
    case X86::VR256RegClassID:
    case X86::VR256XRegClassID:
      return 32;
    case X86::VR128RegClassID:
    case X86::VR128XRegClassID:
      return 16;
    default:
      return 0;
    }
  }
  // The registers a copy of V may be in: those of its class for a general
  // purpose, vector or mask value, and for one in a fixed register the whole
  // class of that kind. Flags have none.
  unsigned getCopyClass(const Value &V) const {
    if (V.Type.Kind == Constraint::RegClass) {
      unsigned Class = V.Type.Class;
      switch (Class) {
      case X86::GR64RegClassID:
      case X86::VR128RegClassID:
      case X86::VR256RegClassID:
      case X86::VR128XRegClassID:
      case X86::VR256XRegClassID:
      case X86::VR512RegClassID:
      case X86::VR512_0_15RegClassID:
        return Class;
      default:
        return isMaskClass(Class) || Regs.isSubClass(Class, X86::GR64RegClassID)
                   ? Class
                   : NoClass;
      }
    }
    if (V.Type.Kind == Constraint::FixedReg)
      for (unsigned Class :
           {X86::GR64RegClassID, X86::VR128RegClassID, X86::VR256RegClassID,
            X86::VR512RegClassID, X86::VK64RegClassID})
        if (Regs.contains(Class, V.Type.Reg))
          return Class;
    return NoClass;
  }
  // Whether V is a general purpose value of at most 32 bits by its own type:
  // a 32-bit move then moves all of it.
  static bool isNarrow(const Value &V) {
    if (!V.Type.isRegister())
      return false;
    switch (V.Type.SubReg) {
    case X86::sub_8bit:
    case X86::sub_8bit_hi:
    case X86::sub_16bit:
    case X86::sub_32bit:
      return true;
    default:
      return false;
    }
  }

  // A copy of V in front of Before. One for a class of XMM registers takes
  // the low half of a YMM value; one for a smaller class of the registers of
  // its own is in that class.
  Value &makeCopy(Operation &Before, Value &V, unsigned Class) {
    unsigned Opcode;
    unsigned Extended = NoClass;
    bool LowHalf = false;
    if (isMask(V)) {
      Opcode = WideMasks ? X86::KMOVQkk : X86::KMOVWkk;
    } else if (Class != NoClass && getVectorBytes(V) == 32 &&
               Regs.isSubClass(Class, X86::VR128XRegClassID)) {
      Opcode = X86::VMOVAPSrr;
      LowHalf = true;
    } else {
      if (V.Type.Kind == Constraint::RegClass &&
          (V.Type.Class == X86::VR128XRegClassID ||
           V.Type.Class == X86::VR256XRegClassID))
        Extended = V.Type.Class;
      if (Narrow.count(&V) || isNarrow(V))
        Opcode = X86::MOV32rr;
      else if (Extended != NoClass)
        Opcode = Extended == X86::VR256XRegClassID ? X86::VMOVAPSYrr
                                                   : X86::VMOVAPSrr;
      else
        switch (getVectorBytes(V)) {
        case 0:
          Opcode = X86::MOV64rr;
          break;
        case 16:
          Opcode = X86::MOVAPSrr;
          break;
        case 32:
          Opcode = X86::VMOVAPSYrr;
          break;
        default:
          Opcode = X86::VMOVAPSZrr;
          break;
        }
    }
    Operation &Op = buildX86Operation(Tgt, F, Opcode, {&V});
    Constraint &Source = Op.Operands[0]->C;
    Constraint &Result = Op.Results[0]->Type;
    if (isMask(V)) {
      Result.Class = Class != NoClass ? Class
                     : V.Type.Kind == Constraint::RegClass
                         ? V.Type.Class
                         : X86::VK64RegClassID;
    } else if (LowHalf) {
      Source.Class = V.Type.Kind == Constraint::RegClass ? V.Type.Class
                     : Regs.contains(X86::VR256RegClassID, V.Type.Reg)
                         ? X86::VR256RegClassID
                         : X86::VR256XRegClassID;
      Source.SubReg = X86::sub_xmm;
      Result.Class = Class;
    } else {
      if (Extended != NoClass)
        Source.Class = Result.Class = Extended;
      if (Class != NoClass && Class != Result.Class &&
          Regs.isSubClass(Class, Result.Class))
        Result.Class = Class;
    }
    insertBefore(Before, Op);
    return *Op.Results[0];
  }
};
} // namespace

// The classes that add xmm16 to xmm31 to those VEX instructions reach.
static unsigned getWideClass(unsigned Class) {
  switch (Class) {
  case X86::VR128RegClassID:
    return X86::VR128XRegClassID;
  case X86::VR256RegClassID:
    return X86::VR256XRegClassID;
  default:
    return NoClass;
  }
}

// The class with xmm16 to xmm31 that an EVEX opcode declares for an operand or
// result, as the register model has it: scalars are in XMM registers.
static unsigned getModeledClass(const OperandSpec &Spec) {
  if (Spec.IsFixedReg)
    return NoClass;
  switch (Spec.RegOrClass) {
  case X86::FR32XRegClassID:
  case X86::FR64XRegClassID:
  case X86::VR128XRegClassID:
    return X86::VR128XRegClassID;
  case X86::VR256XRegClassID:
    return X86::VR256XRegClassID;
  default:
    return NoClass;
  }
}

// The wide class of Class if the EVEX opcode declares it for Spec.
static unsigned getWideClass(unsigned Class, const OperandSpec &Spec) {
  unsigned Wide = getWideClass(Class);
  return Wide != NoClass && getModeledClass(Spec) == Wide ? Wide : NoClass;
}

static void widenValue(Value &V) {
  if (V.Type.Kind == Constraint::RegClass && !V.Type.SubReg)
    if (unsigned Wide = getWideClass(V.Type.Class); Wide != NoClass)
      V.Type.Class = Wide;
}

// The zero and all-ones pseudos, which have AVX-512 forms of their own.
static bool isEvexConstant(const OperationName &Name) {
  switch (Name.MCOpcode) {
  case X86::V_SET0:
  case X86::V_SETALLONES:
  case X86::AVX2_SETALLONES:
    return true;
  default:
    return Name.Name == "AVX_SET0";
  }
}

// Give the operands and results of Op the classes that its EVEX form has.
static void widenOperation(Operation &Op, const OperationName &Evex) {
  for (const OperandSpec &Spec : Evex.Specs) {
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.Index >= 0) {
      Constraint &C = Op.Operands[Spec.Index]->C;
      if (C.Kind != Constraint::RegClass)
        continue;
      if (C.Class == X86::VR512_0_15RegClassID && C.SubReg) {
        // The low part of a ZMM register read in place.
        if (getModeledClass(Spec) != NoClass)
          C.Class = X86::VR512RegClassID;
      } else if (!C.SubReg && C.OuterClass == NoClass) {
        if (unsigned Wide = getWideClass(C.Class, Spec); Wide != NoClass)
          C.Class = Wide;
      }
    } else if (Spec.Kind == OperandSpec::WriteRegister && Spec.Index >= 0 &&
               unsigned(Spec.Index) < Op.Results.size()) {
      Constraint &Type = Op.Results[Spec.Index]->Type;
      if (Type.Kind == Constraint::RegClass && !Type.SubReg)
        if (unsigned Wide = getWideClass(Type.Class, Spec); Wide != NoClass)
          Type.Class = Wide;
    }
  }
}

// With AVX-512 F and VL, let the operands and results of instructions with an
// EVEX form take xmm16 to xmm31 as well, and block arguments, which no
// instruction limits.
static void widenEvexClasses(MIFunction &F, const X86Target &Tgt,
                             const MCSubtargetInfo &STI) {
  if (!STI.hasFeature(X86::FeatureAVX512) || !STI.hasFeature(X86::FeatureVLX))
    return;
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      widenValue(*Argument);
    for (Operation *Op : B->Operations) {
      if (const OperationName *Evex = getX86EvexForm(Tgt, *Op->Name, STI))
        widenOperation(*Op, *Evex);
      else if (isEvexConstant(*Op->Name) || Op->Name == &GenericOp::Arbitrary)
        for (Value *R : Op->Results)
          widenValue(*R);
    }
  }
}

// Whether V is a block argument that may be in xmm16 to xmm31.
static bool isWideArgument(const Value &V) {
  return isa<Block>(V.Owner) && V.Type.Kind == Constraint::RegClass &&
         !V.Type.SubReg &&
         (V.Type.Class == X86::VR128XRegClassID ||
          V.Type.Class == X86::VR256XRegClassID);
}

// The VEX opcode of an SSE move that allocation inserts; 0 for any other.
static unsigned getVexMove(unsigned Opcode) {
  switch (Opcode) {
#define MOVE(NAME)                                                             \
  case X86::NAME:                                                              \
    return X86::V##NAME;
    MOVE(MOVAPSrr)
    MOVE(MOVSSrr)
    MOVE(MOVSDrr)
    MOVE(MOVSSrm)
    MOVE(MOVSDrm)
    MOVE(MOVUPSrm)
    MOVE(MOVSSmr)
    MOVE(MOVSDmr)
    MOVE(MOVUPSmr)
    MOVE(MOVHPSmr)
    MOVE(MOVLPSmr)
    MOVE(MOVPDI2DImr)
    MOVE(MOV64toPQIrr)
    MOVE(MOVPQIto64rr)
    MOVE(MOVDI2PDIrr)
    MOVE(MOVPDI2DIrr)
#undef MOVE
  default:
    return 0;
  }
}

// The class with xmm16 to xmm31 for V, a result in a class without them, if
// the EVEX form of its instruction writes it there.
static unsigned getWiderResult(const X86Target &Tgt, const Value &V,
                               const MCSubtargetInfo &STI) {
  Operation *Def = V.getDefiningOperation();
  if (!Def || V.Type.Kind != Constraint::RegClass || V.Type.SubReg)
    return NoClass;
  unsigned Wide = getWideClass(V.Type.Class);
  if (Wide == NoClass || !STI.hasFeature(X86::FeatureAVX512) ||
      !STI.hasFeature(X86::FeatureVLX))
    return NoClass;
  if (isEvexConstant(*Def->Name))
    return Wide;
  // The moves of allocation are SSE ones until VEX ones are selected.
  const OperationName *Name = Def->Name;
  if (unsigned Vex = getVexMove(Name->MCOpcode))
    Name = Tgt.getOperation(Vex);
  const OperationName *Evex = getX86EvexForm(Tgt, *Name, STI);
  if (!Evex)
    return NoClass;
  for (const OperandSpec &Spec : Evex->Specs)
    if (Spec.Kind == OperandSpec::WriteRegister && Spec.Index == int(V.Number))
      return getWideClass(V.Type.Class, Spec);
  return NoClass;
}

// The class of V if recreating it can only write xmm0 to xmm15: its
// instruction reads no register, which is what allocation recreates instead
// of copying, and has no EVEX form.
static unsigned getRecreatedLow(const X86Target &Tgt, const Value &V,
                                const MCSubtargetInfo &STI) {
  Operation *Def = V.getDefiningOperation();
  if (!Def || V.Type.Kind != Constraint::RegClass ||
      getWideClass(V.Type.Class) == NoClass ||
      Def->Name == &GenericOp::Arbitrary ||
      any_of(Def->Operands,
             [](const Operand *O) { return O->C.isRegister(); }) ||
      getWiderResult(Tgt, V, STI) != NoClass)
    return NoClass;
  return V.Type.Class;
}

// The smallest class that the readers of V ask for or Bounds names, if it
// lies within Class and within every other of them; NoClass if that is Class.
static unsigned getUseClass(const RegisterTable &Regs, const Value &V,
                            unsigned Class, ArrayRef<unsigned> Bounds) {
  SmallVector<unsigned, 8> Classes;
  Classes.push_back(Class);
  Classes.append(Bounds.begin(), Bounds.end());
  for (Operand &Use : V.uses()) {
    if (BlockEdge *Edge = Use.getEdge()) {
      const Constraint &Type = Edge->Dest->Arguments[Use.Number]->Type;
      if (Type.Kind == Constraint::RegClass && !Type.SubReg)
        Classes.push_back(Type.Class);
      continue;
    }
    // A part of a value in xmm0 to xmm15 counts as well, such as a source
    // that is the XMM register inside a YMM one.
    const Constraint &C = Use.C;
    if (C.Kind == Constraint::RegClass && C.OuterClass == NoClass &&
        (!C.SubReg || C.Class == X86::VR128RegClassID ||
         C.Class == X86::VR256RegClassID))
      Classes.push_back(C.Class);
  }
  unsigned Smallest = Classes[0];
  for (unsigned C : Classes)
    if (Regs.getMembers(C).size() < Regs.getMembers(Smallest).size())
      Smallest = C;
  if (Smallest == Class || !all_of(Classes, [&](unsigned C) {
        return Regs.isSubClass(Smallest, C);
      }))
    return NoClass;
  return Smallest;
}

// Give a value the class that its readers all accept, where that is a
// subclass of its own: an EVEX instruction defines a value in xmm0 to xmm31
// that a VEX instruction reads only from xmm0 to xmm15. A tied operand
// narrows with its result, and an argument with what its edges recreate.
static void narrowToUseClasses(MIFunction &F, const X86Target &Tgt,
                               const MCSubtargetInfo &STI) {
  const RegisterTable &Regs = Tgt.getRegisters();
  std::vector<Value *> Pending;
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      if (isWideArgument(*Argument))
        Pending.push_back(Argument);
    for (Operation *Op : B->Operations)
      Pending.insert(Pending.end(), Op->Results.begin(), Op->Results.end());
  }
  while (!Pending.empty()) {
    Value &V = *Pending.back();
    Pending.pop_back();
    if (V.Type.Kind != Constraint::RegClass || V.Type.SubReg)
      continue;
    auto *OwnerBlock = dyn_cast<Block>(V.Owner);
    SmallVector<Value *, 4> Incoming;
    if (OwnerBlock && isWideArgument(V))
      for (BlockEdge *Edge : OwnerBlock->Ins)
        Incoming.push_back(Edge->Operands[V.Number]->get());
    SmallVector<unsigned, 4> Bounds;
    for (Value *In : Incoming)
      if (unsigned Low = getRecreatedLow(Tgt, *In, STI); Low != NoClass)
        Bounds.push_back(Low);
    unsigned Narrowed = getUseClass(Regs, V, V.Type.Class, Bounds);
    if (Narrowed == NoClass)
      continue;
    V.Type.Class = Narrowed;
    Pending.insert(Pending.end(), Incoming.begin(), Incoming.end());
    for (Operand &Use : V.uses())
      if (BlockEdge *Edge = Use.getEdge())
        if (Value *Argument = Edge->Dest->Arguments[Use.Number];
            isWideArgument(*Argument))
          Pending.push_back(Argument);
    if (OwnerBlock || V.Type.TiedTo < 0)
      continue;
    Operand &Tied = *cast<Operation>(V.Owner)->Operands[V.Type.TiedTo];
    if (Tied.C.Kind == Constraint::RegClass && Tied.C.Class != Narrowed &&
        Regs.isSubClass(Narrowed, Tied.C.Class)) {
      Tied.C.Class = Narrowed;
      Pending.push_back(Tied.get());
    }
  }
}

// How many low bits of its register an operand reads; 0 for all of them.
static unsigned getOperandBits(const Operand &O) {
  const Operation &Op = *O.getOperation();
  switch (Op.Name->MCOpcode) {
  case X86::LEA64_32r:
    // The low 32 bits of the sum depend on those of each register alone.
    return 32;
  case X86::CRC32r64r8:
  case X86::CRC32r64m8:
  case X86::CRC32r64r64:
  case X86::CRC32r64m64: {
    // Only the low 32 bits of the CRC that it continues.
    const OperandSpec *Crc = Op.Name->findMCOperand(1);
    return Crc && Crc->Index == int(O.Number) ? 32 : 0;
  }
  default:
    break;
  }
  if (!O.C.isRegister() || !O.C.SubReg ||
      (O.C.Kind == Constraint::RegClass && O.C.OuterClass != NoClass))
    return 0;
  switch (O.C.SubReg) {
  case X86::sub_8bit:
    return 8;
  case X86::sub_8bit_hi:
  case X86::sub_16bit:
    return 16;
  case X86::sub_32bit:
    return 32;
  default:
    return 0;
  }
}

// The values that are whole general purpose registers by their type and
// whose readers all read 32 bits or fewer: operands of a subregister, and
// edges into arguments that are narrow or such values themselves. What the
// function returns is read whole. A 32-bit move then moves all that is read.
static DenseSet<const Value *> findNarrowReads(const X86Moves &Moves,
                                               MIFunction &F) {
  DenseSet<const Value *> Candidates;
  auto IsWholeRegister = [&](const Value &V) {
    return V.Type.isRegister() && !V.Type.SubReg && !isArbitrary(&V) &&
           Moves.getCopyClass(V) != NoClass && !Moves.getVectorBytes(V);
  };
  std::vector<const Value *> Order;
  for (Block *B : F.Blocks) {
    if (B != F.Blocks.back())
      for (Value *Argument : B->Arguments)
        if (IsWholeRegister(*Argument))
          Order.push_back(Argument);
    for (Operation *Op : B->Operations)
      for (Value *R : Op->Results)
        if (IsWholeRegister(*R))
          Order.push_back(R);
  }
  Candidates.insert(Order.begin(), Order.end());
  auto IsReadNarrow = [&](const Value &V) {
    for (Operand &Use : V.uses()) {
      if (Use.getOperation()) {
        if (!getOperandBits(Use))
          return false;
        continue;
      }
      const Value *Argument = Use.getEdge()->Dest->Arguments[Use.Number];
      if (!X86Moves::isNarrow(*Argument) && !Candidates.count(Argument))
        return false;
    }
    return true;
  };
  // Take out what is read whole, then what reaches an argument taken out.
  std::vector<const Value *> Wide;
  for (const Value *V : Order)
    if (!IsReadNarrow(*V))
      Wide.push_back(V);
  while (!Wide.empty()) {
    const Value *V = Wide.back();
    Wide.pop_back();
    if (!Candidates.erase(V))
      continue;
    if (auto *B = dyn_cast<Block>(V->Owner))
      for (BlockEdge *Edge : B->Ins)
        if (const Value *In = Edge->Operands[V->Number]->get();
            Candidates.count(In))
          Wide.push_back(In);
  }
  return Candidates;
}

void lindwurm::prepareX86Allocation(MIFunction &F, const X86Target &Tgt) {
  const RegisterTable &Regs = Tgt.getRegisters();
  std::unique_ptr<MCSubtargetInfo> STI = Tgt.createSubtargetInfo(F.Attributes);
  // Of edges that run equally often, a join takes the first.
  sortIncomingEdges(F);
  widenEvexClasses(F, Tgt, *STI);
  narrowToUseClasses(F, Tgt, *STI);

  X86Moves Moves(Tgt, F, *STI);
  // An argument that is read only narrow is a narrow value from here on; of
  // the results, their types say what their instructions write.
  for (const Value *V : findNarrowReads(Moves, F)) {
    if (isa<Block>(V->Owner))
      const_cast<Value *>(V)->Type.SubReg = X86::sub_32bit;
    else
      Moves.Narrow.insert(V);
  }

  // R16 to R31 are APX, which no supported processor has.
  RegUnits Unallocatable = Regs.getUnits(X86::RSP) | Regs.getUnits(X86::RIP);
  for (unsigned Reg = X86::R16; Reg <= X86::R31; ++Reg)
    Unallocatable |= Regs.getUnits(Reg);
  if (Tgt.reservesFramePointer(F))
    Unallocatable |= Regs.getUnits(X86::RBP);
  // High-byte reads and addresses that take no REX prefix.
  constrainOperandClasses(
      F,
      [&](Operation &Before, Value &V, unsigned Class) -> Value & {
        return Moves.makeCopy(Before, V, Class);
      },
      [&](const Value &V) { return Moves.getCopyClass(V); }, Unallocatable, 4);
}

void lindwurm::dumpX86AllocationFlow(MIFunction &F, const X86Target &Tgt,
                                     raw_ostream &OS) {
  prepareX86Allocation(F, Tgt);
  F.numberValues(printedOperations(F));
  std::unique_ptr<MCSubtargetInfo> STI = Tgt.createSubtargetInfo(F.Attributes);
  X86Moves Moves(Tgt, F, *STI);
  Liveness Live(F);
  LoopTree Loops(F);
  BlockFrequencies Frequencies(Loops, BranchProbabilities(Loops));
  FlowInfo Flow(F, Live, Loops, Frequencies,
                [&](const Value &V) { return Moves.getCopyClass(V); });
  Flow.print(OS, F, Live);
}
