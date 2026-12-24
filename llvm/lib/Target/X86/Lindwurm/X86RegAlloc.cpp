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
    MOVE(MOVSSrm_alt)
    MOVE(MOVSDrm_alt)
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

// The bits of a general purpose register that a subregister reaches up to; 0
// for any other.
static unsigned getSubRegBits(unsigned SubReg) {
  switch (SubReg) {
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
  if (!O.C.isRegister() ||
      (O.C.Kind == Constraint::RegClass && O.C.OuterClass != NoClass))
    return 0;
  return getSubRegBits(O.C.SubReg);
}

bool lindwurm::clearsX86UpperHalf(const Value &V) {
  const Operation *Def = V.getDefiningOperation();
  return Def && Def->Name != &GenericOp::Arbitrary &&
         !Def->hasTrait(Trait::Call) && V.Type.SubReg == X86::sub_32bit;
}

// Whether a reader of V, 32 bits, may depend on the rest of its register.
static bool isReadWhole(const Value &V) {
  return any_of(V.uses(), [](const Operand &O) {
    if (const BlockEdge *Edge = O.getEdge())
      return !X86Moves::isNarrow(*Edge->Dest->Arguments[O.Number]);
    return !getOperandBits(O);
  });
}

bool lindwurm::isX86RegisterCopy(const Operation &Op) {
  switch (Op.Name->MCOpcode) {
  case X86::MOV32rr:
    if (!clearsX86UpperHalf(*Op.Operands[0]->get()) &&
        isReadWhole(*Op.Results[0]))
      return false;
    [[fallthrough]];
  case X86::MOV64rr:
  case X86::MOVAPSrr:
  case X86::VMOVAPSrr:
  case X86::VMOVAPSYrr:
  case X86::VMOVAPSZ128rr:
  case X86::VMOVAPSZ256rr:
  case X86::VMOVAPSZrr:
    // A copy of the low half has a result of fewer bits.
    return Op.Operands.size() == 1 && Op.Results.size() == 1 &&
           Op.Operands[0]->C.SubReg == Op.Results[0]->Type.SubReg;
  default:
    return false;
  }
}

// The low bits of an XMM register that a scalar register class stands for; 0
// for any other class.
static unsigned getScalarBits(const OperandSpec &Spec) {
  if (Spec.IsFixedReg)
    return 0;
  switch (Spec.RegOrClass) {
  case X86::FR32RegClassID:
  case X86::FR32XRegClassID:
    return 32;
  case X86::FR64RegClassID:
  case X86::FR64XRegClassID:
    return 64;
  default:
    return 0;
  }
}

// The XMM values of which only the low 32 or 64 bits mean anything, with that
// number: what an instruction writes as a scalar has unspecified bits above,
// and what all readers read as a scalar needs none.
static DenseMap<const Value *, unsigned> findScalars(const X86Moves &Moves,
                                                     MIFunction &F) {
  constexpr unsigned All = 128;
  // The bits written and those read, both grown from none.
  DenseMap<const Value *, unsigned> Written, Read;
  auto IsVector = [&](const Value &V) {
    return V.Type.isRegister() && Moves.getVectorBytes(V) == 16;
  };
  SmallVector<const Value *, 32> Pending;
  auto Grow = [&](DenseMap<const Value *, unsigned> &Bits, const Value &V,
                  unsigned New) {
    unsigned &Old = Bits[&V];
    if (New <= Old)
      return;
    Old = New;
    Pending.push_back(&V);
  };
  for (Block *B : F.Blocks) {
    if (B == &F.getEntry() || B->Ins.empty())
      for (const Value *Arg : B->Arguments)
        if (IsVector(*Arg))
          Grow(Written, *Arg, All);
    for (const Operation *Op : B->Operations) {
      SmallVector<unsigned, 4> Results(Op->Results.size(), All);
      for (const OperandSpec &Spec : Op->Name->Specs)
        if (Spec.Kind == OperandSpec::WriteRegister && Spec.Index >= 0 &&
            unsigned(Spec.Index) < Results.size())
          if (unsigned Bits = getScalarBits(Spec))
            Results[Spec.Index] = Bits;
      for (const Value *R : Op->Results)
        if (IsVector(*R) && !isArbitrary(R))
          Grow(Written, *R, Results[R->Number]);
    }
  }
  if (Pending.empty())
    return {};
  while (!Pending.empty()) {
    const Value *V = Pending.pop_back_val();
    for (const Operand &Use : V->uses())
      if (const BlockEdge *Edge = Use.getEdge())
        if (const Value *Arg = Edge->Dest->Arguments[Use.Number];
            IsVector(*Arg))
          Grow(Written, *Arg, Written.lookup(V));
  }

  for (Block *B : F.Blocks) {
    if (B == F.Blocks.back())
      for (const Value *Arg : B->Arguments)
        if (IsVector(*Arg))
          Grow(Read, *Arg, All);
    for (const Operation *Op : B->Operations) {
      SmallVector<unsigned, 8> Operands(Op->Operands.size(), All);
      for (const OperandSpec &Spec : Op->Name->Specs)
        if (Spec.Kind == OperandSpec::ReadRegister && Spec.Index >= 0 &&
            unsigned(Spec.Index) < Operands.size())
          if (unsigned Bits = getScalarBits(Spec))
            Operands[Spec.Index] = Bits;
      for (const Operand *O : Op->Operands)
        if (IsVector(*O->get()))
          Grow(Read, *O->get(), Operands[O->Number]);
    }
  }
  while (!Pending.empty()) {
    const Value *Arg = Pending.pop_back_val();
    if (auto *B = dyn_cast<Block>(Arg->Owner))
      for (const BlockEdge *Edge : B->Ins)
        if (const Value *V = Edge->Operands[Arg->Number]->get(); IsVector(*V))
          Grow(Read, *V, Read.lookup(Arg));
  }

  DenseMap<const Value *, unsigned> Scalars;
  for (auto [V, Bits] : Written)
    if (unsigned Needed = std::min(Bits, Read.lookup(V));
        Needed && Needed < All)
      Scalars[V] = Needed;
  return Scalars;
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

// Incoming edges in the order of their sources, the classes with xmm16 to
// xmm31, each value in the class its readers accept, and the values that are
// read only as 32 bits: an argument becomes a narrow value, a result goes
// into Moves, since its type says what its instruction writes.
static void narrowValues(MIFunction &F, const X86Target &Tgt,
                         const MCSubtargetInfo &STI, X86Moves &Moves) {
  // Of edges that run equally often, a join takes the first.
  sortIncomingEdges(F);
  widenEvexClasses(F, Tgt, STI);
  narrowToUseClasses(F, Tgt, STI);
  widenSignExtendedX86Arguments(F);
  for (const Value *V : findNarrowReads(Moves, F)) {
    if (isa<Block>(V->Owner))
      const_cast<Value *>(V)->Type.SubReg = X86::sub_32bit;
    else
      Moves.Narrow.insert(V);
  }
}

// The units of the registers that allocation hands out none of.
static RegUnits getUnallocatable(const MIFunction &F, const X86Target &Tgt) {
  const RegisterTable &Regs = Tgt.getRegisters();
  // R16 to R31 are APX, which no supported processor has.
  RegUnits Unallocatable = Regs.getUnits(X86::RSP) | Regs.getUnits(X86::RIP);
  for (unsigned Reg = X86::R16; Reg <= X86::R31; ++Reg)
    Unallocatable |= Regs.getUnits(Reg);
  if (Tgt.reservesFramePointer(F))
    Unallocatable |= Regs.getUnits(X86::RBP);
  return Unallocatable;
}

// Copies for high-byte reads and addresses that take no REX prefix.
static void constrainClasses(MIFunction &F, X86Moves &Moves,
                             const RegUnits &Unallocatable) {
  constrainOperandClasses(
      F,
      [&](Operation &Before, Value &V, unsigned Class) -> Value & {
        return Moves.makeCopy(Before, V, Class);
      },
      [&](const Value &V) { return Moves.getCopyClass(V); }, Unallocatable, 4);
}

void lindwurm::prepareX86Allocation(MIFunction &F, const X86Target &Tgt) {
  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  X86Moves Moves(Tgt, F, STI);
  narrowValues(F, Tgt, STI, Moves);
  constrainClasses(F, Moves, getUnallocatable(F, Tgt));
}

// The value of the register that Op, an instruction without register
// operands, sets to an integer, as an unsigned number; false for any other.
static bool getRegisterConstant(const Operation &Op, uint64_t &Constant) {
  bool Wide = false;
  switch (Op.Name->MCOpcode) {
  // The constants of instructions that clobber the flags.
  case X86::MOV32r0:
    Constant = 0;
    return true;
  case X86::MOV32r1:
    Constant = 1;
    return true;
  case X86::MOV32r_1:
    Constant = 0xFFFFFFFF;
    return true;
  case X86::MOV64ri32:
  case X86::MOV64ri:
    Wide = true;
    [[fallthrough]];
  case X86::MOV32ri: {
    const Property &Source =
        Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field];
    // The address of a symbol is no number yet.
    if (Source.IsAddress)
      return false;
    Constant = Wide ? uint64_t(Source.Int) : uint32_t(Source.Int);
    return true;
  }
  default:
    return false;
  }
}

static unsigned getSlotStore(uint64_t Bytes) {
  switch (Bytes) {
  case 4:
    return X86::MOV32mr;
  case 8:
    return X86::MOV64mr;
  case 16:
    return X86::MOVUPSmr;
  case 32:
    return X86::VMOVUPSYmr;
  case 64:
    return X86::VMOVUPSZmr;
  default:
    llvm_unreachable("no store for a slot of this size");
  }
}

static unsigned getSlotLoad(uint64_t Bytes) {
  switch (Bytes) {
  case 4:
    return X86::MOV32rm;
  case 8:
    return X86::MOV64rm;
  case 16:
    return X86::MOVUPSrm;
  case 32:
    return X86::VMOVUPSYrm;
  case 64:
    return X86::VMOVUPSZrm;
  default:
    llvm_unreachable("no load for a slot of this size");
  }
}

// Let the register operands and results of a move take Class.
static void widenMoved(Operation &Op, unsigned Class) {
  if (Class == NoClass)
    return;
  for (Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::RegClass)
      O->C.Class = Class;
  for (Value *R : Op.Results)
    if (R->Type.Kind == Constraint::RegClass)
      R->Type.Class = Class;
}

namespace {
class X86RegAllocTarget : public RegAllocTarget {
  const X86Target &Tgt;
  const RegisterTable &Regs;
  MIFunction &F;
  const MCSubtargetInfo &STI;
  X86Moves Moves;
  // The narrow values that an instruction reads as a whole register, which
  // it could read from their slot instead: the slot keeps 8 bytes.
  DenseSet<const Value *> Whole;
  // The XMM values that are scalars, with their bits.
  const DenseMap<const Value *, unsigned> Scalars;
  // The class of the values each slot holds.
  DenseMap<const StackObject *, unsigned> SlotClasses;
  // The frame-ready state, which the stack accesses read.
  Value *FrameState = nullptr;
  // The traps that keep the caller's values of the callee-saved registers.
  const OperationName *TrapKeep, *UnreachableKeep;

  Value &getFrameState();
  bool isNarrowMove(const Value &V) const {
    return Moves.Narrow.count(&V) || X86Moves::isNarrow(V);
  }
  // The class of V if it reaches xmm16 to xmm31.
  static unsigned getExtendedClass(const Value &V) {
    if (V.Type.Kind == Constraint::RegClass &&
        (V.Type.Class == X86::VR128XRegClassID ||
         V.Type.Class == X86::VR256XRegClassID))
      return V.Type.Class;
    return NoClass;
  }
  static AddressMode getSlotAddress(StackObject &Slot) {
    AddressMode Mode;
    Mode.HasAddress = true;
    Mode.Address.Reloc = Relocation::StackAddress;
    Mode.Address.SymbolKind = ConstantAddress::Slot;
    Mode.Address.Object = &Slot;
    return Mode;
  }

public:
  X86RegAllocTarget(const X86Target &Tgt, MIFunction &F,
                    const MCSubtargetInfo &STI);
  // Narrow the values and constrain the classes of F for allocation.
  void prepare();

  Value &makeCopy(Operation &Before, Value &V, unsigned Class) override {
    return Moves.makeCopy(Before, V, Class);
  }
  Value &rematerialize(Operation &Before, Value &V) override;
  void getCommutations(const Operation &Op,
                       SmallVectorImpl<Commutation> &Swaps) override {
    SmallVector<std::pair<unsigned, unsigned>, 2> Pairs;
    getX86Commutations(Op, Pairs);
    for (auto [Index0, Index1] : Pairs)
      Swaps.push_back(
          {Index0, Index1, isPlainX86Commutation(Op, Index0, Index1)});
  }
  void commute(Operation &Op, const Commutation &Swap) override {
    RegAllocTarget::commute(Op, Swap);
    adjustX86Commutation(Tgt, STI, Op, Swap.Index0, Swap.Index1);
  }
  StackObject &makeSpillSlot(const Value &V) override;
  Value &spill(Operation &Before, Value &V, StackObject &Slot) override;
  Value &reload(Operation &Before, StackObject &Slot) override;
  bool spillConstant(Operation &Before, Value &V, StackObject &Slot) override;
  bool swap(Operation &Before, Value &First, Value &Second,
            std::pair<Value *, Value *> &Swapped) override;
  Operation *foldReload(Operation &Op, unsigned Index, StackObject &Slot,
                        ArrayRef<unsigned> Dying, ArrayRef<unsigned> LivingOn,
                        DenseMap<unsigned, unsigned> &Moved) override;
  bool foldsReload(const Operation &Op, unsigned Index) override {
    return foldsX86Reload(Tgt, Op, Index);
  }
  Operation *foldConstant(Operation &Op, unsigned Index, Value &Constant,
                          DenseMap<unsigned, unsigned> &Moved) override {
    return foldX86Constant(Tgt, Op, Index, Constant, Moved);
  }
  bool isConstantPoolLoad(const Operation &Op) override {
    return isX86ConstantPoolLoad(Op);
  }
  bool classify(const Operation &Op, ValueTransfer &Transfer) override;
  unsigned getCopyClass(const Value &V) override {
    return Moves.getCopyClass(V);
  }
  unsigned getWidestCopyClass(const Value &V) override {
    unsigned Class = Moves.getCopyClass(V);
    return Class != NoClass && Regs.isSubClass(Class, X86::GR64RegClassID)
               ? X86::GR64RegClassID
               : Class;
  }
  // A 64-bit immediate: `movabs` takes ten bytes, a copy three.
  bool isCopyCheaper(const Value &V) override {
    const Operation *Def = V.getDefiningOperation();
    return Def && Def->Name->MCOpcode == X86::MOV64ri;
  }
  unsigned getWiderResult(const Value &V) override {
    return ::getWiderResult(Tgt, V, STI);
  }
  unsigned getWrittenClass(const Value &V) override {
    for (const OperandSpec &Spec : V.getDefiningOperation()->Name->Specs)
      if (Spec.Kind == OperandSpec::WriteRegister &&
          Spec.Index == int(V.Number))
        return makeX86ResultConstraint(Spec).Class;
    llvm_unreachable("the opcode declares no register for this result");
  }
  Constraint getStandInType(const Value &V, unsigned Class) override {
    Constraint Type = RegAllocTarget::getStandInType(V, Class);
    if (Moves.Narrow.count(&V))
      Type.SubReg = X86::sub_32bit;
    return Type;
  }
  Operation &makeJump(Block &B) override {
    Operation &Jump = buildX86Operation(Tgt, F, X86::JMP_1, {});
    B.Operations.push_back(F.Alloc, &Jump);
    Jump.Parent = &B;
    return Jump;
  }

  void getReplacementOperands(
      const OperationName &Original, const Operation &Op,
      std::vector<std::vector<OperandSource>> &Mappings) override;
  void getRecreated(const Operation &Op,
                    SmallVectorImpl<const OperationName *> &Names) override;
  unsigned getValueBits(const Value &V) override {
    if (unsigned Bits = Scalars.lookup(&V))
      return Bits;
    return V.Type.isRegister() ? getSubRegBits(V.Type.SubReg) : 0;
  }
  // A 32-bit move clears the upper half.
  unsigned getMovedBits(const Value &V) override {
    return X86Moves::isNarrow(V) && !clearsX86UpperHalf(V) ? 0
                                                           : getValueBits(V);
  }
  unsigned getOperandBits(const Operation &Op, unsigned Index) override {
    return ::getOperandBits(*Op.Operands[Index]);
  }
  bool getConstantRead(const Operation &Op, ConstantKey &Key) override {
    return getX86ConstantRead(Op, Key);
  }
  bool getRegisterConstant(const Operation &Op, uint64_t &Constant) override {
    return ::getRegisterConstant(Op, Constant);
  }
};
} // namespace

X86RegAllocTarget::X86RegAllocTarget(const X86Target &Tgt, MIFunction &F,
                                     const MCSubtargetInfo &STI)
    : Tgt(Tgt), Regs(Tgt.getRegisters()), F(F), STI(STI), Moves(Tgt, F, STI),
      Scalars(findScalars(Moves, F)),
      TrapKeep(Tgt.lookupOperation("TRAP_KEEP")),
      UnreachableKeep(Tgt.lookupOperation("UNREACHABLE_KEEP")) {
  Unallocatable = getUnallocatable(F, Tgt);
  UnallocatableModeled.push_back(X86::RSP);
  if (Tgt.reservesFramePointer(F))
    UnallocatableModeled.push_back(X86::RBP);

  bool HasEvex =
      STI.hasFeature(X86::FeatureAVX512) && STI.hasFeature(X86::FeatureVLX);
  // What allocation hands out, to measure the room of a loop in.
  PressureBanks.resize(2);
  PressureBanks[0].Name = "GPR";
  for (MCPhysReg Reg : Regs.getMembers(X86::GR64RegClassID))
    if (!Regs.getUnits(Reg).intersects(Unallocatable))
      PressureBanks[0].Registers.push_back(Reg);
  PressureBanks[1].Name = "XMM";
  PressureBanks[1].Registers =
      Regs.getMembers(HasEvex ? X86::VR128XRegClassID : X86::VR128RegClassID);
  // VEX encodes xmm0 to xmm15 in fewer bytes: a value that may be in xmm16 to
  // xmm31 as well takes one of them until four are left for the values that
  // only VEX instructions read.
  if (HasEvex) {
    CheaperRegisters[X86::VR128XRegClassID] = {X86::VR128RegClassID, 4};
    CheaperRegisters[X86::VR256XRegClassID] = {X86::VR256RegClassID, 4};
  }
}

Value &X86RegAllocTarget::getFrameState() {
  if (FrameState)
    return *FrameState;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Op->Name == &GenericOp::FrameSetup)
        return *(FrameState = Op->Results[0]);
  Block &Entry = F.getEntry();
  Value *State = nullptr;
  for (Value *Argument : Entry.Arguments)
    if (Argument->Type.isState()) {
      State = Argument;
      break;
    }
  if (!State) {
    for (Operation *Op : Entry.Operations)
      if (Op->Name == &GenericOp::ArbitraryState)
        State = Op->Results[0];
    if (!State) {
      Operation &Arbitrary = F.createOperation(GenericOp::ArbitraryState);
      State = &Arbitrary.addResult(Constraint::state());
      Entry.Operations.insert(F.Alloc, 0, &Arbitrary);
      Arbitrary.Parent = &Entry;
    }
  }
  Operation &Setup = F.createOperation(GenericOp::FrameSetup);
  Setup.addOperand(Constraint::state(), State);
  FrameState = &Setup.addResult(Constraint::state());
  unsigned Position = 0;
  while (Position != Entry.Operations.size() &&
         Entry.Operations[Position]->hasTrait(Trait::Unscheduled))
    ++Position;
  Entry.Operations.insert(F.Alloc, Position, &Setup);
  Setup.Parent = &Entry;
  return *FrameState;
}

Value &X86RegAllocTarget::rematerialize(Operation &Before, Value &V) {
  const Operation &Def = *V.getDefiningOperation();
  // The flags may be live here: a constant whose instruction clobbers them
  // comes back as `mov $imm`.
  switch (Def.Name->MCOpcode) {
  case X86::MOV32r0:
  case X86::MOV32r1:
  case X86::MOV32r_1: {
    uint64_t Constant;
    getRegisterConstant(Def, Constant);
    Operation &Op = buildX86Operation(Tgt, F, X86::MOV32ri, {});
    Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field].Int =
        int32_t(Constant);
    insertBefore(Before, Op);
    return *Op.Results[0];
  }
  default:
    break;
  }
  Operation &Clone = F.cloneOperation(Def);
  Value &Result = *Clone.Results[V.Number];
  Result.Type.Reg = 0;
  insertBefore(Before, Clone);
  return Result;
}

StackObject &X86RegAllocTarget::makeSpillSlot(const Value &V) {
  // The whole register as it is modeled, the upper lanes of an XMM register
  // included unless it holds a scalar; a general purpose value that is read
  // only narrow takes 4 bytes.
  uint64_t Size = Moves.getVectorBytes(V);
  if (unsigned Bits = Scalars.lookup(&V))
    Size = Bits / 8;
  if (!Size)
    Size = isNarrowMove(V) && !Whole.count(&V) ? 4 : 8;
  // AVX-512 F alone stores 16 lanes.
  if (!Moves.WideMasks && Moves.isMask(V))
    Size = 2;
  StackObject &Slot = F.createStackObject(Size, std::min<uint64_t>(Size, 16));
  Slot.DoesNotEscape = true;
  Slot.IsSpillSlot = true;
  Slot.Model = StackModel::DirectAccesses;
  if (unsigned Class = Moves.getCopyClass(V); Class != NoClass)
    SlotClasses[&Slot] = Class;
  return Slot;
}

Value &X86RegAllocTarget::spill(Operation &Before, Value &V,
                                StackObject &Slot) {
  // The size of the slot says how much is stored: one of 4 bytes belongs to a
  // narrow value, and whatever else is stored there carries its bits.
  unsigned Extended = getExtendedClass(V);
  unsigned Opcode;
  if (Moves.isMask(V))
    Opcode = Slot.Size == 2 ? X86::KMOVWmk : X86::KMOVQmk;
  else if (Moves.getVectorBytes(V) && Slot.Size <= 8)
    Opcode = Extended != NoClass
                 ? (Slot.Size == 4 ? X86::VMOVSSmr : X86::VMOVSDmr)
                 : (Slot.Size == 4 ? X86::MOVSSmr : X86::MOVSDmr);
  else if (Extended != NoClass)
    Opcode =
        Extended == X86::VR256XRegClassID ? X86::VMOVUPSYmr : X86::VMOVUPSmr;
  else
    Opcode = getSlotStore(Slot.Size);
  AddressMode Mode = getSlotAddress(Slot);
  Operation &Op =
      buildX86Operation(Tgt, F, Opcode, {&V}, &getFrameState(), &Mode);
  widenMoved(Op, Extended);
  insertBefore(Before, Op);
  return *Op.Results[Op.Name->findSpec(OperandSpec::WriteState)->Index];
}

Value &X86RegAllocTarget::reload(Operation &Before, StackObject &Slot) {
  // In the class of the values the slot holds: xmm16 to xmm31 for those that
  // may be there, a mask register for a mask.
  unsigned Class = NoClass;
  bool IsVector = false;
  if (auto It = SlotClasses.find(&Slot); It != SlotClasses.end()) {
    IsVector = It->second == X86::VR128RegClassID ||
               It->second == X86::VR128XRegClassID;
    if (isMaskClass(It->second) || It->second == X86::VR128XRegClassID ||
        It->second == X86::VR256XRegClassID)
      Class = It->second;
  }
  unsigned Opcode;
  if (IsVector && Slot.Size <= 8)
    Opcode = Class != NoClass
                 ? (Slot.Size == 4 ? X86::VMOVSSrm_alt : X86::VMOVSDrm_alt)
                 : (Slot.Size == 4 ? X86::MOVSSrm_alt : X86::MOVSDrm_alt);
  else if (Class == NoClass)
    Opcode = getSlotLoad(Slot.Size);
  else if (isMaskClass(Class))
    Opcode = Slot.Size == 2 ? X86::KMOVWkm : X86::KMOVQkm;
  else
    Opcode = Class == X86::VR256XRegClassID ? X86::VMOVUPSYrm : X86::VMOVUPSrm;
  // The order of instructions is final, so the load depends on the frame
  // alone, not on the store that filled the slot.
  AddressMode Mode = getSlotAddress(Slot);
  Operation &Op =
      buildX86Operation(Tgt, F, Opcode, {}, &getFrameState(), &Mode);
  widenMoved(Op, Class);
  insertBefore(Before, Op);
  return *Op.Results[Op.Name->findSpec(OperandSpec::WriteRegister)->Index];
}

bool X86RegAllocTarget::spillConstant(Operation &Before, Value &V,
                                      StackObject &Slot) {
  uint64_t Constant;
  if (!getRegisterConstant(*V.getDefiningOperation(), Constant))
    return false;
  // An immediate of 32 bits, sign-extended for a slot of 8 bytes.
  unsigned Opcode;
  int64_t Source;
  if (Slot.Size == 4) {
    Opcode = X86::MOV32mi;
    Source = int32_t(Constant);
  } else if (Slot.Size == 8) {
    Opcode = X86::MOV64mi32;
    Source = int64_t(Constant);
    if (!isInt<32>(Source))
      return false;
  } else {
    return false;
  }
  AddressMode Mode = getSlotAddress(Slot);
  Operation &Op =
      buildX86Operation(Tgt, F, Opcode, {}, &getFrameState(), &Mode);
  Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field].Int = Source;
  insertBefore(Before, Op);
  return true;
}

bool X86RegAllocTarget::swap(Operation &Before, Value &First, Value &Second,
                             std::pair<Value *, Value *> &Swapped) {
  // Vector and mask registers have no exchange.
  if (Moves.isMask(First) || Moves.isMask(Second) ||
      Moves.getVectorBytes(First) || Moves.getVectorBytes(Second))
    return false;
  unsigned Opcode = isNarrowMove(First) && isNarrowMove(Second) ? X86::XCHG32rr
                                                                : X86::XCHG64rr;
  Operation &Op = buildX86Operation(Tgt, F, Opcode, {&First, &Second});
  insertBefore(Before, Op);
  // Each result is tied to the register of its operand: the first holds what
  // the second operand did.
  Swapped = {Op.Results[Op.Name->findMCOperand(1)->Index],
             Op.Results[Op.Name->findMCOperand(0)->Index]};
  return true;
}

Operation *X86RegAllocTarget::foldReload(Operation &Op, unsigned Index,
                                         StackObject &Slot,
                                         ArrayRef<unsigned> Dying,
                                         ArrayRef<unsigned> LivingOn,
                                         DenseMap<unsigned, unsigned> &Moved) {
  if (Op.Name == TrapKeep || Op.Name == UnreachableKeep)
    return &foldX86Trap(Op, Index, Slot, Moved);
  // The slot is read at the operation, as a reload in front of it would have.
  ConstantAddress Address = getSlotAddress(Slot).Address;
  Value &State = getFrameState();
  if (Operation *Folded =
          foldX86Operand(Tgt, Op, Index, Address, State, &Moved))
    return Folded;
  unsigned Opcode = Op.Name->MCOpcode;
  if (Opcode == X86::LEA64_32r || Opcode == X86::LEA64r)
    return foldX86Lea(Tgt, Op, Index, Address, State, Dying,
                      is_contained(LivingOn, unsigned(X86::EFLAGS)), Moved);
  // An integer comparison reads its left operand from memory with its
  // operands swapped, where every reader of the flags has a condition for
  // that.
  if (!isX86IntegerComparison(Opcode))
    return nullptr;
  SmallVector<Commutation, 2> Swaps;
  getCommutations(Op, Swaps);
  if (Swaps.empty() || (Index != Swaps[0].Index0 && Index != Swaps[0].Index1))
    return nullptr;
  Commutation Swap = Swaps[0];
  unsigned Other = Index == Swap.Index0 ? Swap.Index1 : Swap.Index0;
  commute(Op, Swap);
  DenseMap<unsigned, unsigned> Swapped;
  Operation *Folded = foldX86Operand(Tgt, Op, Other, Address, State, &Swapped);
  if (!Folded) {
    commute(Op, Swap);
    return nullptr;
  }
  // The indices are those of the operation as it was.
  for (auto [Old, New] : Swapped)
    Moved[Old == Swap.Index0   ? Swap.Index1
          : Old == Swap.Index1 ? Swap.Index0
                               : Old] = New;
  return Folded;
}

bool X86RegAllocTarget::classify(const Operation &Op, ValueTransfer &Transfer) {
  const OperationName &Name = *Op.Name;
  auto Source = [&] {
    return find_if(Name.Specs,
                   [](const OperandSpec &S) {
                     return S.Kind == OperandSpec::ReadRegister &&
                            S.MCOperand >= 0;
                   })
        ->Index;
  };
  auto Result = [&] {
    return Name.findSpec(OperandSpec::WriteRegister)->Index;
  };
  Transfer = ValueTransfer();
  switch (Name.MCOpcode) {
  case X86::VMOVAPSrr:
  case X86::VMOVAPSYrr: {
    // In a wider register the result has zeros above what is moved.
    unsigned Moved = Name.MCOpcode == X86::VMOVAPSrr ? 128 : 256;
    const Constraint &To = Op.Results[Result()]->Type;
    if (To.Kind == Constraint::RegClass &&
        Regs.getClassSizeInBits(To.Class) > Moved)
      Transfer.Bits = Moved;
    Transfer.Kind = ValueTransfer::Move;
    Transfer.Moves.push_back({Source(), Result()});
    return true;
  }
  case X86::MOV32rr:
    Transfer.Bits = 32;
    [[fallthrough]];
  case X86::MOV64rr:
  case X86::MOVAPSrr:
  case X86::VMOVAPSZrr:
  case X86::KMOVQkk:
  case X86::KMOVWkk:
    Transfer.Kind = ValueTransfer::Move;
    Transfer.Moves.push_back({Source(), Result()});
    return true;
  case X86::XCHG32rr:
    Transfer.Bits = 32;
    [[fallthrough]];
  case X86::XCHG64rr:
    // The first result gets what the second operand held.
    Transfer.Kind = ValueTransfer::Move;
    Transfer.Moves.push_back(
        {Name.findMCOperand(2)->Index, Name.findMCOperand(1)->Index});
    Transfer.Moves.push_back(
        {Name.findMCOperand(3)->Index, Name.findMCOperand(0)->Index});
    return true;
  case X86::MOVSDmr:
  case X86::VMOVSDmr:
  case X86::VMOVSDZmr:
    Transfer.Bits = 64;
    Transfer.Kind = ValueTransfer::SlotStore;
    Transfer.Slot = getX86SpillSlot(Op);
    Transfer.Moves.push_back({Source(), 0});
    return Transfer.Slot;
  case X86::MOV32mr:
  case X86::MOVSSmr:
  case X86::VMOVSSmr:
  case X86::VMOVSSZmr:
    Transfer.Bits = 32;
    [[fallthrough]];
  case X86::MOV64mr:
  case X86::MOVUPSmr:
  case X86::VMOVUPSmr:
  case X86::VMOVUPSYmr:
  case X86::VMOVUPSZmr:
  case X86::KMOVQmk:
  case X86::KMOVWmk:
    Transfer.Kind = ValueTransfer::SlotStore;
    Transfer.Slot = getX86SpillSlot(Op);
    Transfer.Moves.push_back({Source(), 0});
    return Transfer.Slot;
  case X86::MOV32mi:
    Transfer.Bits = 32;
    [[fallthrough]];
  case X86::MOV64mi32: {
    const Property &Constant =
        Op.Props[Name.findSpec(OperandSpec::Immediate)->Field];
    Transfer.Kind = ValueTransfer::SlotConstant;
    Transfer.Slot = getX86SpillSlot(Op);
    Transfer.Constant =
        Transfer.Bits ? uint32_t(Constant.Int) : uint64_t(Constant.Int);
    return Transfer.Slot && !Constant.IsAddress;
  }
  case X86::MOVSDrm_alt:
  case X86::VMOVSDrm_alt:
  case X86::VMOVSDZrm_alt:
    Transfer.Bits = 64;
    Transfer.Kind = ValueTransfer::SlotLoad;
    Transfer.Slot = getX86SpillSlot(Op);
    Transfer.Moves.push_back({0, Result()});
    return Transfer.Slot;
  case X86::MOV32rm:
  case X86::MOVSSrm_alt:
  case X86::VMOVSSrm_alt:
  case X86::VMOVSSZrm_alt:
    Transfer.Bits = 32;
    [[fallthrough]];
  case X86::MOV64rm:
  case X86::MOVUPSrm:
  case X86::VMOVUPSrm:
  case X86::VMOVUPSYrm:
  case X86::VMOVUPSZrm:
  case X86::KMOVQkm:
  case X86::KMOVWkm:
    Transfer.Kind = ValueTransfer::SlotLoad;
    Transfer.Slot = getX86SpillSlot(Op);
    Transfer.Moves.push_back({0, Result()});
    return Transfer.Slot;
  default:
    return false;
  }
}

// Give an SSE copy or stack access its VEX form, whose destination is untied.
static void useVexMove(Operation &Op, const X86Target &Tgt) {
  unsigned Vex = getVexMove(Op.Name->MCOpcode);
  if (!Vex)
    return;
  Op.Name = Tgt.getOperation(Vex);
  for (Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::RegClass)
      O->C.TiedTo = -1;
  for (Value *R : Op.Results)
    if (R->Type.Kind == Constraint::RegClass)
      R->Type.TiedTo = -1;
}

// Give those that allocation inserted their VEX forms where the function has
// AVX.
static void useVexMoves(MIFunction &F, const X86Target &Tgt,
                        const MCSubtargetInfo &STI) {
  if (!STI.hasFeature(X86::FeatureAVX))
    return;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      useVexMove(*Op, Tgt);
}

// The AVX-512 form of a zero or all-ones pseudo, which reaches xmm16 to
// xmm31; null for any other opcode.
static const OperationName *getEvexConstant(const X86Target &Tgt,
                                            const OperationName &Name) {
  switch (Name.MCOpcode) {
  case X86::V_SET0:
    return Tgt.getOperation(X86::AVX512_128_SET0);
  case X86::V_SETALLONES:
    return Tgt.getOperation(X86::AVX512_128_SETALLONES);
  case X86::AVX2_SETALLONES:
    return Tgt.getOperation(X86::AVX512_256_SETALLONES);
  default:
    return Name.Name == "AVX_SET0" ? Tgt.lookupOperation("AVX512_256_SET0")
                                   : nullptr;
  }
}

void X86RegAllocTarget::getReplacementOperands(
    const OperationName &Original, const Operation &Op,
    std::vector<std::vector<OperandSource>> &Mappings) {
  if (Op.Name != TrapKeep && Op.Name != UnreachableKeep)
    return getX86ReplacementOperands(Tgt, Original, Op, Mappings);
  // The trap reads the slots in place of the operands it folded.
  if (&Original != TrapKeep && &Original != UnreachableKeep)
    return;
  std::vector<OperandSource> &Mapping = Mappings.emplace_back();
  for (const Operand *O : Op.Operands) {
    OperandSource &Read = Mapping.emplace_back();
    Read.Kind = OperandSource::Operand;
    Read.Index = O->Number;
  }
  for (auto [Index, Slot] : Op.Props[0].Slots) {
    Mapping[Index] = OperandSource();
    Mapping[Index].Kind = OperandSource::SlotRead;
    Mapping[Index].Slot = Slot;
  }
}

void X86RegAllocTarget::getRecreated(
    const Operation &Op, SmallVectorImpl<const OperationName *> &Names) {
  // The pseudo that an AVX-512 zero or all-ones stands in for in xmm16 to
  // xmm31.
  for (const OperationName *Vex :
       {Tgt.getOperation(X86::V_SET0), Tgt.getOperation(X86::V_SETALLONES),
        Tgt.getOperation(X86::AVX2_SETALLONES),
        Tgt.lookupOperation("AVX_SET0")})
    if (Vex && getEvexConstant(Tgt, *Vex) == Op.Name)
      return Names.push_back(Vex);
  // A constant whose instruction clobbers the flags comes back as
  // `mov $imm`.
  if (Op.Name->MCOpcode != X86::MOV32ri)
    return;
  static constexpr std::pair<unsigned, uint32_t> Clobbering[] = {
      {X86::MOV32r0, 0}, {X86::MOV32r1, 1}, {X86::MOV32r_1, 0xFFFFFFFF}};
  uint64_t Constant;
  if (!::getRegisterConstant(Op, Constant))
    return;
  for (auto [Opcode, Made] : Clobbering)
    if (Made == Constant)
      Names.push_back(Tgt.getOperation(Opcode));
}

// Give Op the classes of its EVEX form if one of its values is in xmm16 to
// xmm31 outside its class.
static void admitExtendedRegisters(Operation &Op, const X86Target &Tgt,
                                   const MCSubtargetInfo &STI) {
  const RegisterTable &Regs = Tgt.getRegisters();
  // The registers that only EVEX instructions reach.
  RegUnits Extended = (Regs.getClassUnits(X86::VR128XRegClassID) |
                       Regs.getClassUnits(X86::VR256XRegClassID)) &
                      ~(Regs.getClassUnits(X86::VR128RegClassID) |
                        Regs.getClassUnits(X86::VR256RegClassID));
  auto IsExtended = [&](unsigned Reg) {
    return Reg && Regs.getUnits(Reg).intersects(Extended);
  };
  auto IsOutside = [&](const Constraint &C, const Value &V) {
    unsigned Reg = V.Type.assignedReg();
    return C.Kind == Constraint::RegClass && IsExtended(Reg) &&
           !Regs.contains(C.Class, Reg);
  };
  if (const OperationName *Constant = getEvexConstant(Tgt, *Op.Name)) {
    // The class of the result may be the wide one already.
    if (any_of(Op.Results, [&](const Value *R) {
          return IsExtended(R->Type.assignedReg());
        })) {
      Op.Name = Constant;
      for (Value *R : Op.Results)
        widenValue(*R);
    }
    return;
  }
  if (none_of(Op.Operands,
              [&](const Operand *O) { return IsOutside(O->C, *O->get()); }) &&
      none_of(Op.Results,
              [&](const Value *R) { return IsOutside(R->Type, *R); }))
    return;
  if (const OperationName *Evex = getX86EvexForm(Tgt, *Op.Name, STI))
    widenOperation(Op, *Evex);
}

// Do so for the instructions that allocation inserted: its copies, reloads and
// recreated values take their class from the value they stand in for, but a
// register from where they go. Runs when the moves are VEX ones.
static void admitExtendedRegisters(MIFunction &F, const X86Target &Tgt,
                                   const MCSubtargetInfo &STI) {
  if (!STI.hasFeature(X86::FeatureAVX512) || !STI.hasFeature(X86::FeatureVLX))
    return;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      admitExtendedRegisters(*Op, Tgt, STI);
}

Value &lindwurm::makeX86RegisterCopy(MIFunction &F, const X86Target &Tgt,
                                     Operation &Before, Value &V,
                                     unsigned Reg) {
  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  Value &Copy = X86Moves(Tgt, F, STI).makeCopy(Before, V, NoClass);
  Copy.Type.Reg = Reg;
  Operation &Op = *Copy.getDefiningOperation();
  if (STI.hasFeature(X86::FeatureAVX))
    useVexMove(Op, Tgt);
  if (STI.hasFeature(X86::FeatureAVX512) && STI.hasFeature(X86::FeatureVLX))
    admitExtendedRegisters(Op, Tgt, STI);
  return Copy;
}

void X86RegAllocTarget::prepare() {
  narrowValues(F, Tgt, STI, Moves);
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (foldsX86WholeRegister(Tgt, *Op->Name))
        for (Operand *O : Op->Operands)
          if (O->C.Kind == Constraint::RegClass && !O->C.SubReg &&
              X86Moves::isNarrow(*O->get()))
            Whole.insert(O->get());
  constrainClasses(F, Moves, Unallocatable);
}

void lindwurm::allocateX86Registers(MIFunction &F, const X86Target &Tgt) {
  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  X86RegAllocTarget Target(Tgt, F, STI);
  Target.prepare();
  allocateRegisters(F, Target);
  useVexMoves(F, Tgt, STI);
  admitExtendedRegisters(F, Tgt, STI);
  F.Properties |= FunctionProperty::RegistersAssigned;
}

void lindwurm::dumpX86AllocationFlow(MIFunction &F, const X86Target &Tgt,
                                     raw_ostream &OS) {
  prepareX86Allocation(F, Tgt);
  F.numberValues(printedOperations(F));
  const MCSubtargetInfo &STI = Tgt.getSubtargetInfo(F.Attributes);
  X86Moves Moves(Tgt, F, STI);
  Liveness Live(F);
  LoopTree Loops(F);
  BlockFrequencies Frequencies(Loops, BranchProbabilities(Loops));
  FlowInfo Flow(F, Live, Loops, Frequencies,
                [&](const Value &V) { return Moves.getCopyClass(V); });
  Flow.print(OS, F, Live);
}

struct X86ValueFlowCheck::Impl {
  const MCSubtargetInfo &STI;
  X86RegAllocTarget Target;
  ValueFlowCheck Check;
  Impl(MIFunction &F, const X86Target &Tgt)
      : STI(Tgt.getSubtargetInfo(F.Attributes)), Target(Tgt, F, STI),
        Check(F, Target) {}
};

X86ValueFlowCheck::X86ValueFlowCheck(MIFunction &F, const X86Target &Tgt)
    : State(std::make_unique<Impl>(F, Tgt)) {}

X86ValueFlowCheck::~X86ValueFlowCheck() = default;

std::vector<std::string> X86ValueFlowCheck::check() {
  return State->Check.check();
}
