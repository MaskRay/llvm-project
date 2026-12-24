//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Setting EFLAGS again where the scheduler finds them overwritten between an
// instruction and a reader of its flags, or read in another block.
//
// * recomputeX86Flags() offers something cheaper than a copy of the producer:
//   for a `sub` the `cmp` of the same operands, for an instruction whose flags
//   describe its result the `test` of that result, for an `add` whose carry
//   alone is read the `cmp` of the sum with its first operand.
// * prepareX86FlagRematerialization() makes a producer repeatable that reads
//   memory: a load and the register form, with a store behind where it wrote
//   memory. A producer that cannot be repeated at all, a locked instruction or
//   the last `sbb` of a wide subtraction, keeps the one condition its readers
//   test in a byte with a SETcc, and a comparison of that byte sets the flags
//   again.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// A memory form as a load of its exact width and a register form, with the
// store of the result where the memory form wrote it.
struct Unfolded {
  unsigned Load = 0, Register = 0, Store = 0;
  // The memory operand is the left operand of the register form.
  bool MemoryLeft = true;
};
} // namespace

// A comparison or bit test of memory, or arithmetic or logic with an operand in
// memory.
static Unfolded unfoldRead(unsigned Opcode, bool &Arithmetic) {
  Arithmetic = false;
#define X86_LINDWURM_COMPARE(Bits, Load, Imm)                                  \
  case X86::CMP##Bits##rm:                                                     \
    return {X86::Load, X86::CMP##Bits##rr, 0, false};                          \
  case X86::CMP##Bits##mr:                                                     \
    return {X86::Load, X86::CMP##Bits##rr, 0, true};                           \
  case X86::CMP##Bits##mi##Imm:                                                \
    return {X86::Load, X86::CMP##Bits##ri##Imm, 0, true};                      \
  case X86::TEST##Bits##mr:                                                    \
    return {X86::Load, X86::TEST##Bits##rr, 0, true};                          \
  case X86::TEST##Bits##mi##Imm:                                               \
    return {X86::Load, X86::TEST##Bits##ri##Imm, 0, true};
  switch (Opcode) {
    X86_LINDWURM_COMPARE(8, MOVZX32rm8, )
    X86_LINDWURM_COMPARE(16, MOVZX32rm16, )
    X86_LINDWURM_COMPARE(32, MOV32rm, )
    X86_LINDWURM_COMPARE(64, MOV64rm, 32)
  case X86::BT16mi8:
    return {X86::MOVZX32rm16, X86::BT16ri8, 0, true};
  case X86::BT32mi8:
    return {X86::MOV32rm, X86::BT32ri8, 0, true};
  case X86::BT64mi8:
    return {X86::MOV64rm, X86::BT64ri8, 0, true};
    // An _Int form compares the low elements of two vectors.
#define X86_LINDWURM_SCALAR_COMPARE(Name, Type, Suffix, Load)                  \
  case X86::Name##Type##rm##Suffix:                                            \
    return {X86::MOV##Type##Load, X86::Name##Type##rr##Suffix, 0, false};      \
  case X86::V##Name##Type##rm##Suffix:                                         \
    return {X86::VMOV##Type##Load, X86::V##Name##Type##rr##Suffix, 0, false};  \
  case X86::V##Name##Type##Zrm##Suffix:                                        \
    return {X86::VMOV##Type##Z##Load, X86::V##Name##Type##Zrr##Suffix, 0,      \
            false};
    X86_LINDWURM_SCALAR_COMPARE(UCOMI, SS, , rm)
    X86_LINDWURM_SCALAR_COMPARE(UCOMI, SD, , rm)
    X86_LINDWURM_SCALAR_COMPARE(UCOMI, SS, _Int, rm_alt)
    X86_LINDWURM_SCALAR_COMPARE(UCOMI, SD, _Int, rm_alt)
    X86_LINDWURM_SCALAR_COMPARE(COMI, SS, _Int, rm_alt)
    X86_LINDWURM_SCALAR_COMPARE(COMI, SD, _Int, rm_alt)
#undef X86_LINDWURM_SCALAR_COMPARE
  default:
    break;
  }
#undef X86_LINDWURM_COMPARE
  Arithmetic = true;
#define X86_LINDWURM_ARITHMETIC(Name)                                          \
  case X86::Name##8rm:                                                         \
    return {X86::MOVZX32rm8, X86::Name##8rr, 0, false};                        \
  case X86::Name##16rm:                                                        \
    return {X86::MOVZX32rm16, X86::Name##16rr, 0, false};                      \
  case X86::Name##32rm:                                                        \
    return {X86::MOV32rm, X86::Name##32rr, 0, false};                          \
  case X86::Name##64rm:                                                        \
    return {X86::MOV64rm, X86::Name##64rr, 0, false};
  switch (Opcode) {
    X86_LINDWURM_ARITHMETIC(ADD)
    X86_LINDWURM_ARITHMETIC(SUB)
    X86_LINDWURM_ARITHMETIC(AND)
    X86_LINDWURM_ARITHMETIC(OR)
    X86_LINDWURM_ARITHMETIC(XOR)
  default:
    return {};
  }
#undef X86_LINDWURM_ARITHMETIC
}

// An instruction that updates memory. A narrow load zero-extends its
// register, but the computation and the store keep the width of the memory
// form, so the flags stay exact.
static Unfolded unfoldReadModifyWrite(unsigned Opcode) {
#define X86_LINDWURM_UPDATE(Name)                                              \
  case X86::Name##8mi:                                                         \
    return {X86::MOVZX32rm8, X86::Name##8ri, X86::MOV8mr};                     \
  case X86::Name##8mr:                                                         \
    return {X86::MOVZX32rm8, X86::Name##8rr, X86::MOV8mr};                     \
  case X86::Name##16mi:                                                        \
    return {X86::MOVZX32rm16, X86::Name##16ri, X86::MOV16mr};                  \
  case X86::Name##16mr:                                                        \
    return {X86::MOVZX32rm16, X86::Name##16rr, X86::MOV16mr};                  \
  case X86::Name##32mi:                                                        \
    return {X86::MOV32rm, X86::Name##32ri, X86::MOV32mr};                      \
  case X86::Name##32mr:                                                        \
    return {X86::MOV32rm, X86::Name##32rr, X86::MOV32mr};                      \
  case X86::Name##64mi32:                                                      \
    return {X86::MOV64rm, X86::Name##64ri32, X86::MOV64mr};                    \
  case X86::Name##64mr:                                                        \
    return {X86::MOV64rm, X86::Name##64rr, X86::MOV64mr};
  switch (Opcode) {
    X86_LINDWURM_UPDATE(ADD)
    X86_LINDWURM_UPDATE(SUB)
    X86_LINDWURM_UPDATE(AND)
    X86_LINDWURM_UPDATE(OR)
    X86_LINDWURM_UPDATE(XOR)
  default:
    return {};
  }
#undef X86_LINDWURM_UPDATE
}

// Whether the flags of Op describe its result the way `test r, r` would: all
// of them, as after `and`, `or` and `xor`, or just ZF and SF; and the width.
// An immediate shift sets them only where its masked count is not zero.
static bool flagProducerKind(const Operation &Op, bool &Logic,
                             unsigned &Width) {
  Logic = false;
#define X86_LINDWURM_BOTH(Name)                                                \
  case X86::Name##32rr:                                                        \
  case X86::Name##32rm:                                                        \
    Width = 32;                                                                \
    return true;                                                               \
  case X86::Name##64rr:                                                        \
  case X86::Name##64rm:                                                        \
    Width = 64;                                                                \
    return true;
#define X86_LINDWURM_WITH_IMMEDIATE(Name)                                      \
  X86_LINDWURM_BOTH(Name)                                                      \
  case X86::Name##32ri:                                                        \
    Width = 32;                                                                \
    return true;                                                               \
  case X86::Name##64ri32:                                                      \
    Width = 64;                                                                \
    return true;
  switch (Op.Name->MCOpcode) {
    // The carry of these tests the input or the index, and PF is undefined.
    X86_LINDWURM_BOTH(BLSR)
    X86_LINDWURM_BOTH(BLSI)
    X86_LINDWURM_BOTH(BLSMSK)
    X86_LINDWURM_BOTH(BZHI)
    X86_LINDWURM_BOTH(ANDN)
    X86_LINDWURM_WITH_IMMEDIATE(ADD)
    X86_LINDWURM_WITH_IMMEDIATE(SUB)
  case X86::NEG32r:
  case X86::INC32r:
  case X86::DEC32r:
  // After `sbb $0` ZF and SF can be had from the difference; CF and OF not.
  case X86::SBB32ri:
    Width = 32;
    return true;
  case X86::NEG64r:
  case X86::INC64r:
  case X86::DEC64r:
  case X86::SBB64ri32:
    Width = 64;
    return true;
  case X86::SHL32ri:
  case X86::SHR32ri:
  case X86::SAR32ri:
    Width = 32;
    return Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field].Int & 31;
  case X86::SHL64ri:
  case X86::SHR64ri:
  case X86::SAR64ri:
    Width = 64;
    return Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field].Int & 63;
  default:
    break;
  }
  Logic = true;
  switch (Op.Name->MCOpcode) {
  // The byte forms are those of boolean logic.
  case X86::AND8rr:
  case X86::AND8ri:
  case X86::OR8rr:
  case X86::OR8ri:
  case X86::XOR8rr:
  case X86::XOR8ri:
    Width = 8;
    return true;
    X86_LINDWURM_WITH_IMMEDIATE(AND)
    X86_LINDWURM_WITH_IMMEDIATE(OR)
    X86_LINDWURM_WITH_IMMEDIATE(XOR)
  default:
    return false;
  }
#undef X86_LINDWURM_BOTH
#undef X86_LINDWURM_WITH_IMMEDIATE
}

static const Property &immediateOf(const Operation &Op) {
  return Op.Props[Op.Name->findSpec(OperandSpec::Immediate)->Field];
}

// Readers of the carry flag alone.
static bool readsCarry(const Operation &Op) {
  StringRef Name = Op.Name->Name;
  return Op.Name->Namespace == OperationName::Machine &&
         (Name.starts_with("ADC") || Name.starts_with("SBB") ||
          Name.starts_with("SETB_C"));
}

// The register result that the flags of a producer describe.
static Value &producedValue(const Operation &Op) {
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::WriteRegister && Spec.MCOperand >= 0)
      return *Op.Results[Spec.Index];
  llvm_unreachable("a flag producer without a register result");
}

// A detached comparison of Opcode with Sources, and Immediate if it takes one.
static Operation &makeComparison(const X86Target &Tgt, MIFunction &F,
                                 unsigned Opcode, ArrayRef<Value *> Sources,
                                 const Property *Immediate = nullptr) {
  Operation &New = buildX86Operation(Tgt, F, Opcode, Sources);
  if (Immediate)
    New.Props[New.Name->findSpec(OperandSpec::Immediate)->Field] = *Immediate;
  return New;
}

// `cmp sum, a` for `sum = add a, b` whose flags are read for their carry
// alone: the sum is below `a` exactly when the addition carried. The memory
// operand of `add a, (p)` is not read again.
static Operation *carryOfSum(const X86Target &Tgt, Operation &Op) {
  unsigned Compare;
  bool HasImmediate = false;
  switch (Op.Name->MCOpcode) {
  case X86::ADD64rr:
  case X86::ADD64rm:
    Compare = X86::CMP64rr;
    break;
  case X86::ADD64ri32:
    Compare = X86::CMP64ri32;
    HasImmediate = true;
    break;
  case X86::ADD32rr:
  case X86::ADD32rm:
    Compare = X86::CMP32rr;
    break;
  case X86::ADD32ri:
    Compare = X86::CMP32ri;
    HasImmediate = true;
    break;
  default:
    return nullptr;
  }
  for (Operand &Use : Op.Results.back()->uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader)
      return nullptr;
    if (readsCarry(*Reader))
      continue;
    unsigned *CC = getTestedCondition(*Reader);
    if (!CC || (*CC != X86Cond::Below && *CC != X86Cond::AboveEqual))
      return nullptr;
  }
  Value &Sum = producedValue(Op);
  if (HasImmediate)
    return &makeComparison(Tgt, Op.getFunction(), Compare, {&Sum},
                           &immediateOf(Op));
  const OperandSpec *First = nullptr;
  for (const OperandSpec &Spec : Op.Name->Specs)
    if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0 &&
        (!First || Spec.MCOperand < First->MCOperand))
      First = &Spec;
  return &makeComparison(Tgt, Op.getFunction(), Compare,
                         {&Sum, Op.Operands[First->Index]->get()});
}

// `cmp expected, old` for `lock cmpxchg`, which compares RAX, the expected
// value, with memory and leaves what memory held in RAX either way: every
// flag is that of the comparison.
static Operation *comparisonOfExchange(const X86Target &Tgt, Operation &Op) {
  unsigned Compare;
  switch (Op.Name->MCOpcode) {
  case X86::LCMPXCHG8:
    Compare = X86::CMP8rr;
    break;
  case X86::LCMPXCHG16:
    Compare = X86::CMP16rr;
    break;
  case X86::LCMPXCHG32:
    Compare = X86::CMP32rr;
    break;
  case X86::LCMPXCHG64:
    Compare = X86::CMP64rr;
    break;
  default:
    return nullptr;
  }
  Value *Expected = nullptr, *Old = nullptr;
  for (Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::FixedReg)
      Expected = O->get();
  for (Value *R : Op.Results)
    if (R->Type.Kind == Constraint::FixedReg && R->Type.Reg == X86::RAX)
      Old = R;
  if (!Expected || !Old)
    return nullptr;
  return &makeComparison(Tgt, Op.getFunction(), Compare, {Expected, Old});
}

// `test result, result` for an instruction whose flags describe its result,
// as far as their readers look at them.
static Operation *testOfResult(const X86Target &Tgt, Operation &Op) {
  bool Logic;
  unsigned Width;
  if (!flagProducerKind(Op, Logic, Width))
    return nullptr;
  if (!Logic)
    for (Operand &Use : Op.Results.back()->uses()) {
      unsigned *CC = Use.getOperation()
                         ? getTestedCondition(*Use.getOperation())
                         : nullptr;
      // Arithmetic leaves the carry and the overflow of the operation.
      if (!CC || (*CC != X86Cond::Equal && *CC != X86Cond::NotEqual &&
                  *CC != X86Cond::Sign && *CC != X86Cond::NotSign))
        return nullptr;
    }
  unsigned Test = Width == 8    ? X86::TEST8rr
                  : Width == 32 ? X86::TEST32rr
                                : X86::TEST64rr;
  Value &Result = producedValue(Op);
  return &makeComparison(Tgt, Op.getFunction(), Test, {&Result, &Result});
}

namespace {
// How to set the flags a condition reads again from the result `v` of its
// SETcc, 0 or 1, so that the condition holds exactly where `v` is 1: with
// `test v, v`, or with Opcode and Immediate.
struct Restore {
  unsigned Condition;
  unsigned Opcode;
  bool HasImmediate;
  int64_t Immediate;
};
} // namespace

// From the byte.
static const Restore ByteRestores[] = {
    // ZF = v, ZF = !v.
    {X86Cond::Equal, X86::CMP8ri, true, 1},
    {X86Cond::NotEqual, X86::TEST8rr, false, 0},
    // CF = !v.
    {X86Cond::AboveEqual, X86::CMP8ri, true, 1},
    // SF = v: 1 + 127 is negative, 0 + 127 is not; SF = !v: 0 - 1 is.
    {X86Cond::Sign, X86::CMP8ri, true, -127},
    {X86Cond::NotSign, X86::CMP8ri, true, 1},
    // OF = v: 1 + 127 overflows, 0 + 127 does not.
    {X86Cond::Overflow, X86::CMP8ri, true, -127},
    // CF = 0, ZF = !v.
    {X86Cond::Above, X86::TEST8rr, false, 0},
    // SF = OF = 0, ZF = !v.
    {X86Cond::Greater, X86::TEST8rr, false, 0},
    // 1 - 1 is zero, 0 - 1 negative without overflow: SF != OF = !v.
    {X86Cond::GreaterEqual, X86::CMP8ri, true, 1},
    // One set bit is odd parity: PF = !v.
    {X86Cond::NotParity, X86::TEST8rr, false, 0},
};

// From the byte zero-extended to 32 bits, as the result of a SETcc often is.
static const Restore WordRestores[] = {
    // CF = v, CF = !v.
    {X86Cond::Below, X86::BT32ri8, true, 0},
    {X86Cond::AboveEqual, X86::CMP32ri, true, 1},
    {X86Cond::Equal, X86::CMP32ri, true, 1},
    {X86Cond::NotEqual, X86::TEST32rr, false, 0},
    // SF = v: 1 + (2^31 - 1) is negative, 0 + (2^31 - 1) is not.
    {X86Cond::Sign, X86::CMP32ri, true, -((int64_t(1) << 31) - 1)},
    {X86Cond::NotSign, X86::CMP32ri, true, 1},
};

static const Restore *findRestore(ArrayRef<Restore> Restores,
                                  unsigned Condition) {
  for (const Restore &R : Restores)
    if (R.Condition == Condition)
      return &R;
  return nullptr;
}

static Operation &makeRestore(const X86Target &Tgt, MIFunction &F,
                              const Restore &R, Value &V) {
  if (!R.HasImmediate)
    return makeComparison(Tgt, F, R.Opcode, {&V, &V});
  Property Immediate;
  Immediate.Int = R.Immediate;
  return makeComparison(Tgt, F, R.Opcode, {&V}, &Immediate);
}

// The condition pair that all readers of Flags test, by its even member: one
// condition or its negation, the carry of ADC and SBB being "below". -1 where
// they read other flags too, or read them otherwise.
static int conditionPair(const Value &Flags) {
  int Pair = -1;
  for (Operand &Use : Flags.uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader)
      return -1;
    unsigned Condition = X86Cond::Below;
    if (!readsCarry(*Reader)) {
      unsigned *CC = getTestedCondition(*Reader);
      if (!CC || *CC >= X86Cond::Float)
        return -1;
      Condition = *CC & ~X86Cond::Negated;
    }
    if (Pair >= 0 && Pair != int(Condition))
      return -1;
    Pair = Condition;
  }
  return Pair;
}

// Whether Op cannot be repeated to set its flags again: it stores, has other
// effects, or reads flags itself, which are gone where its own are.
static bool needsCapture(const Operation &Op) {
  return Op.hasTrait(Trait::MayStore | Trait::SideEffects) ||
         any_of(Op.Operands, [](const Operand *O) {
           return O->get() && O->get()->Type.assignedReg() == X86::EFLAGS;
         });
}

// For an instruction that cannot be repeated whose flags are read for one
// condition or its negation alone, by a SETcc among others: an instruction
// that sets those flags from the result of the SETcc again.
static Operation *flagOfSetcc(const X86Target &Tgt, Operation &Op) {
  if (!needsCapture(Op))
    return nullptr;
  Value &Flags = *Op.Results.back();
  if (conditionPair(Flags) < 0)
    return nullptr;
  MIFunction &F = Op.getFunction();
  for (Operand &Use : Flags.uses()) {
    Operation *Reader = Use.getOperation();
    if (!Reader || Reader->Name->MCOpcode != X86::SETCCr)
      continue;
    unsigned Condition = *getTestedCondition(*Reader);
    Value &Byte = *Reader->Results[0];
    if (const Restore *R = findRestore(WordRestores, Condition))
      for (Operand &ByteUse : Byte.uses())
        if (Operation *Extension = ByteUse.getOperation();
            Extension && Extension->Name->MCOpcode == X86::MOVZX32rr8)
          return &makeRestore(Tgt, F, *R, *Extension->Results[0]);
    if (const Restore *R = findRestore(ByteRestores, Condition))
      return &makeRestore(Tgt, F, *R, Byte);
  }
  return nullptr;
}

Operation *lindwurm::recomputeX86Flags(const X86Target &Tgt, Operation &Op,
                                       Operation &Before) {
  Operation *New;
  unsigned Compare = 0;
  switch (Op.Name->MCOpcode) {
  case X86::SUB32rr:
    Compare = X86::CMP32rr;
    break;
  case X86::SUB32ri:
    Compare = X86::CMP32ri;
    break;
  case X86::SUB64rr:
    Compare = X86::CMP64rr;
    break;
  case X86::SUB64ri32:
    Compare = X86::CMP64ri32;
    break;
  default:
    break;
  }
  if (Compare) {
    // The comparison that sets the same flags without the difference.
    SmallVector<Value *, 2> Sources;
    for (Operand *O : Op.Operands)
      Sources.push_back(O->get());
    New = &makeComparison(Tgt, Op.getFunction(), Compare, Sources,
                          Sources.size() == 1 ? &immediateOf(Op) : nullptr);
  } else {
    New = carryOfSum(Tgt, Op);
    if (!New)
      New = comparisonOfExchange(Tgt, Op);
    if (!New)
      New = testOfResult(Tgt, Op);
    if (!New)
      New = flagOfSetcc(Tgt, Op);
    if (!New)
      return nullptr;
  }
  insertBefore(Before, *New);
  return New;
}

// Keep the flags of Op, which cannot be repeated, in a byte: a SETcc right
// behind it of the one condition pair its readers test, and a comparison of
// that byte which sets those flags again and which all readers read instead.
// That comparison can be repeated wherever the flags are overwritten.
static Value *captureFlags(const X86Target &Tgt, Operation &Op, Value &Flags) {
  if (Op.hasTrait(Trait::Terminator) || !needsCapture(Op) ||
      &Flags != Op.Results.back())
    return nullptr;
  int Pair = conditionPair(Flags);
  if (Pair < 0)
    return nullptr;
  // The member of each pair that a byte restores.
  unsigned Capture = Pair == X86Cond::Overflow || Pair == X86Cond::Sign
                         ? Pair
                         : Pair | X86Cond::Negated;
  MIFunction &F = Op.getFunction();
  Block &B = *Op.Parent;
  Operation &Following =
      *B.Operations[find(B.Operations, &Op) - B.Operations.begin() + 1];
  // The readers move to the restored flags before the SETcc reads the old.
  Operation &Setcc = buildX86Operation(Tgt, F, X86::SETCCr, {nullptr});
  *getTestedCondition(Setcc) = Capture;
  Operation &Test = makeRestore(Tgt, F, *findRestore(ByteRestores, Capture),
                                *Setcc.Results[0]);
  Value &Restored = *Test.Results.back();
  Flags.replaceAllUsesWith(Restored);
  Setcc.Operands[0]->set(&Flags);
  insertBefore(Following, Setcc);
  insertBefore(Following, Test);
  return &Restored;
}

Value *lindwurm::prepareX86FlagRematerialization(const X86Target &Tgt,
                                                 Value &Flags) {
  Operation &Op = *Flags.getDefiningOperation();
  MIFunction &F = Op.getFunction();
  const OperationName &Name = *Op.Name;
  auto AddressOf = [&](Value *&Base, Value *&Index) -> const AddressMode & {
    const AddressMode &Mode =
        Op.Props[Name.findSpec(OperandSpec::Address)->Field].Address;
    Base = Mode.Base >= 0 ? Op.Operands[Mode.Base]->get() : nullptr;
    Index = Mode.Index >= 0 ? Op.Operands[Mode.Index]->get() : nullptr;
    return Mode;
  };
  auto StateOf = [&] {
    return Op.Operands[Name.findSpec(OperandSpec::ReadState)->Index]->get();
  };
  // The register that the memory form reads besides the address.
  auto OtherSource = [&]() -> Value * {
    for (const OperandSpec &Spec : Name.Specs)
      if (Spec.Kind == OperandSpec::ReadRegister && Spec.MCOperand >= 0)
        return Op.Operands[Spec.Index]->get();
    return nullptr;
  };
  auto SetImmediate = [&](Operation &New) {
    if (const OperandSpec *Spec = New.Name->findSpec(OperandSpec::Immediate))
      New.Props[Spec->Field] = immediateOf(Op);
  };

  if (Unfolded Form = unfoldReadModifyWrite(Name.MCOpcode); Form.Load) {
    if (Op.Results.size() != 2 || &Flags != Op.Results[1])
      return nullptr;
    Value *Base, *Index;
    const AddressMode &Mode = AddressOf(Base, Index);
    Operation &Load =
        buildX86Operation(Tgt, F, Form.Load, {}, StateOf(), &Mode, Base, Index);
    Value &Loaded = *Load.Results[1];
    SmallVector<Value *, 2> Sources = {&Loaded};
    if (Value *Other = OtherSource())
      Sources.push_back(Other);
    Operation &Compute = buildX86Operation(Tgt, F, Form.Register, Sources);
    SetImmediate(Compute);
    Operation &Store =
        buildX86Operation(Tgt, F, Form.Store, {Compute.Results[0]},
                          Load.Results[0], &Mode, Base, Index);
    Load.MemRefs = Store.MemRefs = Op.MemRefs;
    insertBefore(Op, Load);
    insertBefore(Op, Compute);
    insertBefore(Op, Store);
    Op.Results[0]->replaceAllUsesWith(*Store.Results[0]);
    Flags.replaceAllUsesWith(*Compute.Results.back());
    removeOperation(Op);
    return Compute.Results.back();
  }

  bool Arithmetic;
  Unfolded Form = unfoldRead(Name.MCOpcode, Arithmetic);
  if (!Form.Load)
    return captureFlags(Tgt, Op, Flags);
  if (Op.Results.size() != (Arithmetic ? 3u : 2u) ||
      &Flags != Op.Results.back())
    return nullptr;
  Value *Base, *Index;
  const AddressMode &Mode = AddressOf(Base, Index);
  Operation &Load =
      buildX86Operation(Tgt, F, Form.Load, {}, StateOf(), &Mode, Base, Index);
  Value &Loaded = *Load.Results[1];
  SmallVector<Value *, 2> Sources = {&Loaded};
  if (Value *Other = OtherSource())
    Sources.insert(Form.MemoryLeft ? Sources.end() : Sources.begin(), Other);
  Operation &Compare = buildX86Operation(Tgt, F, Form.Register, Sources);
  SetImmediate(Compare);
  if (Arithmetic)
    Op.Results[1]->replaceAllUsesWith(*Compare.Results[0]);
  Load.MemRefs = Op.MemRefs;
  insertBefore(Op, Load);
  insertBefore(Op, Compare);
  Op.Results[0]->replaceAllUsesWith(*Load.Results[0]);
  Flags.replaceAllUsesWith(*Compare.Results.back());
  removeOperation(Op);
  return Compare.Results.back();
}
