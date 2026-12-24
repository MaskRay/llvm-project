//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/DirectCodeGen.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/Analysis.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/StackProtector.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DebugProgramInstruction.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/LegacyPassManagers.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PseudoProbe.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

#define DEBUG_TYPE "direct-codegen"

STATISTIC(NumFunctions,
          "Number of functions emitted by the direct code generator");
STATISTIC(NumFallback, "Number of functions left to the regular pipeline");
STATISTIC(NumDroppedDbg,
          "Number of debug records the direct code generator drops");

//===----------------------------------------------------------------------===//
// Gates
//===----------------------------------------------------------------------===//

// The gates below are allowlists: anything they do not know sends the function
// (or the module) to the regular pipeline.

bool DirectCodeGen::isHandledAttr(Attribute A) const {
  if (A.isStringAttribute()) {
    StringRef K = A.getKindAsString();
    static const StringRef Known[] = {"alloc-family",
                                      "frame-pointer",
                                      "min-legal-vector-width",
                                      "no-trapping-math",
                                      "stack-protector-buffer-size",
                                      "target-cpu",
                                      "target-features",
                                      "tune-cpu",
                                      "no-builtins",
                                      "no-infs-fp-math",
                                      "no-nans-fp-math",
                                      "no-signed-zeros-fp-math",
                                      "approx-func-fp-math",
                                      "unsafe-fp-math",
                                      "less-precise-fpmad",
                                      "disable-tail-calls",
                                      "no-jump-tables",
                                      "no-inline-line-tables",
                                      "sample-profile-suffix-elision-policy",
                                      "warn-stack-size"};
    return is_contained(Known, K) || K.starts_with("no-builtin-") ||
           (K == "probe-stack" && A.getValueAsString() == "inline-asm");
  }
  // No default: a new attribute must be classified here.
  switch (A.getKindAsEnum()) {
  // Hints for optimizations and markers for IR instrumentation, which do not
  // change unoptimized code. Scalable types are rejected wherever they
  // appear, so vscale_range is one of them.
  case Attribute::Alignment:
  case Attribute::AllocAlign:
  case Attribute::AllocatedPointer:
  case Attribute::AllocKind:
  case Attribute::AllocSize:
  case Attribute::AlwaysInline:
  case Attribute::Builtin:
  case Attribute::Captures:
  case Attribute::Cold:
  case Attribute::CoroDestroyOnlyWhenComplete:
  case Attribute::CoroElideSafe:
  case Attribute::DeadOnReturn:
  case Attribute::DeadOnUnwind:
  case Attribute::Dereferenceable:
  case Attribute::DereferenceableOrNull:
  case Attribute::DisableSanitizerInstrumentation:
  case Attribute::ElementType:
  case Attribute::Flatten:
  case Attribute::Hot:
  case Attribute::ImmArg:
  case Attribute::Initializes:
  case Attribute::InlineHint:
  case Attribute::LikelyModuleLocal:
  case Attribute::Memory:
  case Attribute::MinSize:
  case Attribute::MustProgress:
  case Attribute::NoAlias:
  case Attribute::NoBuiltin:
  case Attribute::NoCallback:
  case Attribute::NoCreateUndefOrPoison:
  case Attribute::NoDivergenceSource:
  case Attribute::NoDuplicate:
  case Attribute::NoFPClass:
  case Attribute::NoFree:
  case Attribute::NoFreeObj:
  case Attribute::NoInline:
  case Attribute::NoIPA:
  case Attribute::NoMerge:
  case Attribute::NonNull:
  case Attribute::NoOutline:
  case Attribute::NoProfile:
  case Attribute::NoRecurse:
  case Attribute::NoSanitizeBounds:
  case Attribute::NoSanitizeCoverage:
  case Attribute::NoSync:
  case Attribute::NoUndef:
  case Attribute::NullPointerIsValid:
  case Attribute::OptForFuzzing:
  case Attribute::OptimizeForDebugging:
  case Attribute::OptimizeForSize:
  case Attribute::OptimizeNone:
  case Attribute::Range:
  case Attribute::ReadNone:
  case Attribute::ReadOnly:
  case Attribute::Returned:
  case Attribute::SanitizeAddress:
  case Attribute::SanitizeAllocToken:
  case Attribute::SanitizeConcurrency:
  case Attribute::SanitizeHWAddress:
  case Attribute::SanitizeMemory:
  case Attribute::SanitizeNumericalStability:
  case Attribute::SanitizeRealtime:
  case Attribute::SanitizeRealtimeBlocking:
  case Attribute::SanitizeThread:
  case Attribute::SanitizeType:
  case Attribute::SkipProfile:
  case Attribute::Speculatable:
  case Attribute::VScaleRange:
  case Attribute::WillReturn:
  case Attribute::Writable:
  case Attribute::WriteOnly:
  // Implemented.
  case Attribute::ByVal:
  case Attribute::NoExt:
  case Attribute::NonLazyBind:
  case Attribute::NoRedZone:
  case Attribute::NoReturn:
  case Attribute::NoUnwind:
  case Attribute::ReturnsTwice:
  case Attribute::SExt:
  case Attribute::StackProtect:
  case Attribute::StackProtectReq:
  case Attribute::StackProtectStrong:
  case Attribute::StructRet:
  case Attribute::UWTable:
  case Attribute::ZExt:
    return true;
  // Left to the regular pipeline, unless the target overrides this.
  case Attribute::AlwaysUniform:
  case Attribute::ByRef:
  case Attribute::Convergent:
  case Attribute::DenormalFPEnv:
  case Attribute::FnRetThunkExtern:
  case Attribute::HybridPatchable:
  case Attribute::InAlloca:
  case Attribute::InReg:
  case Attribute::JumpTable:
  case Attribute::Naked:
  case Attribute::Nest:
  case Attribute::NoCfCheck:
  case Attribute::NoImplicitFloat:
  case Attribute::Preallocated:
  case Attribute::PresplitCoroutine:
  case Attribute::SafeStack:
  case Attribute::SanitizeMemTag:
  case Attribute::ShadowCallStack:
  case Attribute::SpeculativeLoadHardening:
  case Attribute::StackAlignment:
  case Attribute::StrictFP:
  case Attribute::SwiftAsync:
  case Attribute::SwiftError:
  case Attribute::SwiftSelf:
  // Not attributes.
  case Attribute::None:
  case Attribute::EndAttrKinds:
    return false;
  }
  llvm_unreachable("covered switch");
}

bool DirectCompiler::ModuleState::attrsHandled(AttributeList AL) {
  auto [It, Inserted] = AttrVerdicts.try_emplace(AL.getRawPointer(), true);
  if (Inserted)
    for (AttributeSet AS : AL)
      for (Attribute A : AS)
        It->second &= Pass->isHandledAttr(A);
  return It->second;
}

// Instruction selection diagnoses "dontcall-*".
bool DirectCompiler::ModuleState::calleeHandled(AttributeList AL) {
  auto [It, Inserted] = CalleeVerdicts.try_emplace(AL.getRawPointer(), true);
  if (!Inserted)
    return It->second;
  bool OK = !AL.hasFnAttr("dontcall-error") && !AL.hasFnAttr("dontcall-warn");
  for (unsigned Idx : AL.indexes())
    for (Attribute A : AL.getAttributes(Idx))
      OK &= Idx == AttributeList::FunctionIndex ? !Pass->changesCalls(A)
                                                : Pass->isHandledAttr(A);
  return It->second = OK;
}

bool DirectCompiler::checkFunction() {
  if (F.hasPersonalityFn()) {
    EHPersonality Per = classifyEHPersonality(F.getPersonalityFn());
    if ((Per != EHPersonality::GNU_CXX && Per != EHPersonality::GNU_C &&
         Per != EHPersonality::Rust) ||
        !F.needsUnwindTableEntry() ||
        G.AP->getModuleExceptionModel() != ExceptionHandling::DwarfCFI)
      fail("personality");
  }
  if (F.getCallingConv() != CallingConv::C || F.hasGC() || F.hasPrefixData() ||
      F.hasPrologueData())
    fail("function kind");
  if (!G.attrsHandled(F.getAttributes()))
    for (AttributeSet AS : F.getAttributes())
      for (Attribute A : AS)
        if (!G.Pass->isHandledAttr(A))
          fail("function attribute " + A.getAsString());
  if (F.hasMetadata(LLVMContext::MD_pcsections) ||
      F.hasMetadata(LLVMContext::MD_kcfi_type))
    fail("function metadata");
  return !failed();
}

//===----------------------------------------------------------------------===//
// Registers
//===----------------------------------------------------------------------===//

DirectCompiler::RegLock DirectCompiler::take(RegId R) {
  assert(!(Used & bit(R)) && "register in use");
  Used |= bit(R);
  ZExt &= ~bit(R);
  return RegLock(*this, R);
}

DirectCompiler::RegLock DirectCompiler::alloc(bool FP, RegId Hint) {
  if (Hint != NoReg && isFP(Hint) == FP && !(Used & bit(Hint)))
    return take(Hint);
  ArrayRef<RegId> Regs = FP ? FPOrder : GPOrder;
  for (RegId R : Regs)
    if (!(Used & bit(R)))
      return take(R);
  // Prefer a register that needs no store, then the oldest value.
  RegId Victim = NoReg;
  for (RegId R : Regs) {
    if (Locks[R] || (OnEdge && !(Clean & bit(R))))
      continue;
    if (Clean & bit(R)) {
      Victim = R;
      break;
    }
    if (Victim == NoReg || Owner[R] < Owner[Victim])
      Victim = R;
  }
  if (Victim == NoReg) {
    fail("out of registers");
    return RegLock(*this, Regs[0]);
  }
  evict(Victim);
  return take(Victim);
}

DirectCompiler::RegLock DirectCompiler::claim(RegId R) {
  if (!(Used & bit(R)))
    return take(R);
  if (Locks[R]) {
    fail("register conflict");
    return RegLock(*this, R);
  }
  if (!(Clean & bit(R)))
    for (RegId Free : isFP(R) ? FPOrder : GPOrder) {
      if (Used & bit(Free))
        continue;
      move(Free, R);
      uint32_t O = Owner[R];
      bool Z = ZExt & bit(R);
      detach(R);
      ZExt &= ~bit(Free);
      bind(Vals[O / 2], O % 2, Free);
      ZExt |= Z ? bit(Free) : 0;
      return take(R);
    }
  evict(R);
  return take(R);
}

void DirectCompiler::bind(ValInfo &VI, unsigned Part, RegId R) {
  assert(Owner[R] == NoOwner && VI.Reg[Part] == NoReg);
  Owner[R] = (&VI - Vals.data()) * 2 + Part;
  VI.Reg[Part] = R;
  Used |= bit(R);
  if (VI.Stored >> Part & 1)
    Clean |= bit(R);
  else
    Clean &= ~bit(R);
}

void DirectCompiler::detach(RegId R) {
  Vals[Owner[R] / 2].Reg[Owner[R] % 2] = NoReg;
  Owner[R] = NoOwner;
  if (!Locks[R])
    Used &= ~bit(R);
}

void DirectCompiler::evict(RegId R) {
  if (!(Clean & bit(R))) {
    ValInfo &VI = Vals[Owner[R] / 2];
    unsigned Part = Owner[R] % 2;
    store(R, PartTy{8, isFP(R), false}, Addr::frame(slotFor(VI, Part)));
    VI.Stored |= 1 << Part;
  }
  detach(R);
}

void DirectCompiler::dropRegisters() {
  for (uint64_t Regs = Used; Regs; Regs &= Regs - 1) {
    RegId R = llvm::countr_zero(Regs);
    if (Owner[R] != NoOwner)
      detach(R);
  }
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

void DirectCompiler::fail(StringRef Reason, const Type &Ty) {
  std::string S;
  raw_string_ostream(S) << Reason << ' ' << Ty;
  fail(S);
}

bool DirectCompiler::classify(Type *T, PartTy &Ty) {
  switch (T->getTypeID()) {
  case Type::PointerTyID:
    Ty = I64;
    return T->getPointerAddressSpace() == 0;
  case Type::FloatTyID:
    Ty = {4, true, false};
    return true;
  case Type::DoubleTyID:
    Ty = {8, true, false};
    return true;
  case Type::IntegerTyID: {
    unsigned Bits = T->getIntegerBitWidth();
    Ty = {uint8_t(Bits == 1 ? 1 : Bits / 8), false, Bits == 1};
    return Bits == 1 || (Bits <= 64 && Bits % 8 == 0);
  }
  default:
    return false;
  }
}

bool DirectCompiler::classify(Type *T, ValueTy &Ty) const {
  Ty.NumParts = 1;
  if (classify(T, Ty.Parts[0]))
    return true;
  Ty.NumParts = 2;
  if (T->isIntegerTy(128)) {
    Ty.Parts[0] = Ty.Parts[1] = I64;
    Ty.Offsets[1] = 8;
    return DL.isLittleEndian();
  }
  if (auto *STy = dyn_cast<StructType>(T)) {
    Ty.NumParts = STy->getNumElements();
    if (!Ty.NumParts || STy->getNumElements() > 2)
      return false;
    const StructLayout *SL = DL.getStructLayout(STy);
    for (unsigned P = 0; P != Ty.NumParts; ++P) {
      if (!classify(STy->getElementType(P), Ty.Parts[P]))
        return false;
      Ty.Offsets[P] = SL->getElementOffset(P).getFixedValue();
    }
    return true;
  }
  if (auto *ATy = dyn_cast<ArrayType>(T)) {
    Ty.NumParts = ATy->getNumElements();
    if (!Ty.NumParts || ATy->getNumElements() > 2 ||
        !classify(ATy->getElementType(), Ty.Parts[0]))
      return false;
    Ty.Parts[1] = Ty.Parts[0];
    Ty.Offsets[1] = DL.getTypeAllocSize(ATy->getElementType()).getFixedValue();
    return true;
  }
  return false;
}

DirectCompiler::PartTy DirectCompiler::scalarTy(const Value *V, bool AllowOdd) {
  PartTy Ty;
  if (!classify(V->getType(), Ty) || (Ty.isOdd() && !AllowOdd)) {
    fail("type", *V->getType());
    return I64;
  }
  return Ty;
}

int32_t DirectCompiler::slotFor(ValInfo &VI, unsigned Part) {
  if (VI.Slot == NoSlot)
    VI.Slot = allocFrame(VI.TwoParts ? 16 : 8, Align(8));
  return VI.Slot + 8 * Part;
}

void DirectCompiler::constantInto(RegId R, const Constant *C, unsigned Part) {
  if (failed() || isa<UndefValue>(C))
    return;
  if (auto *CI = dyn_cast<ConstantInt>(C)) {
    moveImm(R, CI->getValue().extractBitsAsZExtValue(
                   std::min(CI->getBitWidth(), 64u), 64 * Part));
    ZExt |= bit(R);
    return;
  }
  if (auto *CFP = dyn_cast<ConstantFP>(C)) {
    PartTy Ty = scalarTy(C);
    if (failed())
      return;
    return moveFPImm(R, CFP->getValueAPF().bitcastToAPInt().getZExtValue(), Ty);
  }
  if (C->isNullValue())
    return isFP(R) ? moveFPImm(R, 0, {8, true, false}) : moveImm(R, 0);
  if (C->getType()->isAggregateType()) {
    if (const Constant *E = C->getAggregateElement(Part))
      return constantInto(R, E, 0);
    return fail("constant aggregate");
  }
  if (auto *GV = dyn_cast<GlobalValue>(C)) {
    if (GV->isThreadLocal())
      return fail("thread-local variable");
    Addr A;
    A.Base = Addr::Global;
    A.GV = GV;
    return lea(R, A);
  }
  if (isa<GEPOperator>(C))
    return lea(R, address(C));
  if (auto *CE = dyn_cast<ConstantExpr>(C)) {
    PartTy Ty;
    if (!classify(CE->getOperand(0)->getType(), Ty) || Ty.FP || isFP(R) ||
        CE->getType()->isIntegerTy(128))
      return fail("constant expression");
    switch (CE->getOpcode()) {
    case Instruction::PtrToInt:
    case Instruction::PtrToAddr:
    case Instruction::IntToPtr:
    case Instruction::BitCast:
    case Instruction::Trunc:
      constantInto(R, CE->getOperand(0), 0);
      if (CE->getOpcode() == Instruction::IntToPtr)
        zext(R, Ty);
      else
        ZExt &= ~bit(R);
      return;
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Xor: {
      constantInto(R, CE->getOperand(0), 0);
      RegLock Rhs = allocGP();
      constantInto(Rhs, CE->getOperand(1), 0);
      ZExt &= ~bit(R);
      return binary64(CE->getOpcode(), R, R, Rhs);
    }
    default:
      break;
    }
  }
  fail("constant");
}

// Deferred values may be evaluated more than once, so this does not take over
// the registers of their operands.
void DirectCompiler::readInto(RegId R, const Value *V, unsigned Part) {
  if (auto *C = dyn_cast<Constant>(V))
    return constantInto(R, C, Part);
  ValInfo *VI = lookup(V);
  if (!VI)
    return fail("operand kind");
  switch (VI->Kind) {
  case ValInfo::FrameObject:
  case ValInfo::Address:
    return lea(R, address(V));
  case ValInfo::Compare:
    if (setCC(R, condition(V)))
      ZExt |= bit(R);
    return;
  case ValInfo::Load: {
    auto *L = cast<LoadInst>(V);
    load(R, scalarTy(L), address(L->getPointerOperand()));
    ZExt |= bit(R);
    return;
  }
  case ValInfo::Normal:
    break;
  }
  if (RegId Src = VI->Reg[Part]; Src != NoReg) {
    move(R, Src);
    if (ZExt & bit(Src))
      ZExt |= bit(R);
    return;
  }
  if (!(VI->Stored >> Part & 1))
    return fail("value is not available");
  load(R, PartTy{8, isFP(R), false}, Addr::frame(slotFor(*VI, Part)));
}

static bool isFPPart(Type *T, unsigned Part) {
  if (T->isStructTy())
    T = T->getStructElementType(Part);
  else if (T->isArrayTy())
    T = T->getArrayElementType();
  return T->isFloatingPointTy();
}

DirectCompiler::RegLock DirectCompiler::use(const Value *V, unsigned Part) {
  ValInfo *VI = lookup(V);
  bool Normal = VI && VI->Kind == ValInfo::Normal;
  if (Normal && VI->Reg[Part] != NoReg)
    return RegLock(*this, VI->Reg[Part]);
  RegLock R = alloc(isFPPart(V->getType(), Part));
  readInto(R, V, Part);
  if (Normal && !OnEdge && !failed())
    bind(*VI, Part, R);
  return R;
}

DirectCompiler::RegLock DirectCompiler::useMut(const Value *V, unsigned Part,
                                               RegId Hint) {
  if (ValInfo *VI = lookup(V); VI && VI->Kind == ValInfo::Normal) {
    RegId R = VI->Reg[Part];
    if (R != NoReg && VI->Uses == 1 && !OnEdge && !Locks[R]) {
      RegLock L(*this, R);
      detach(R);
      return L;
    }
  }
  RegLock R = alloc(isFPPart(V->getType(), Part), Hint);
  readInto(R, V, Part);
  return R;
}

DirectCompiler::RegLock DirectCompiler::useIn(const Value *V, unsigned Part,
                                              RegId R) {
  ValInfo *VI = lookup(V);
  if (VI && VI->Kind == ValInfo::Normal && VI->Reg[Part] == R &&
      VI->Uses == 1 && !Locks[R]) {
    RegLock L(*this, R);
    detach(R);
    return L;
  }
  RegLock L = claim(R);
  readInto(L, V, Part);
  // The last use leaves no reason to keep the source.
  if (VI && VI->Kind == ValInfo::Normal && VI->Uses == 1 && !OnEdge &&
      VI->Reg[Part] != NoReg && !Locks[VI->Reg[Part]])
    detach(VI->Reg[Part]);
  return L;
}

int32_t DirectCompiler::slotOnly(const Value *V, unsigned Part) {
  ValInfo *VI = lookup(V);
  if (!VI || VI->Kind != ValInfo::Normal || VI->Reg[Part] != NoReg ||
      !(VI->Stored >> Part & 1))
    return NoSlot;
  return slotFor(*VI, Part);
}

void DirectCompiler::def(const Value &I, RegLock R, bool IsZExt,
                         unsigned Part) {
  ValInfo &VI = info(&I);
  if (IsZExt)
    ZExt |= bit(R);
  else
    ZExt &= ~bit(R);
  // The uses of a Global value may come earlier in the layout.
  if ((!VI.Uses && !VI.Global) || failed())
    return;
  if (VI.Global)
    store(R, PartTy{8, isFP(R), false}, Addr::frame(slotFor(VI, Part)));
  bind(VI, Part, R);
}

void DirectCompiler::zext(RegId R, PartTy Ty) {
  if (Ty.Size == 8 || (ZExt & bit(R)))
    return;
  extend(R, R, Ty, /*Signed=*/false);
  ZExt |= bit(R);
}

void DirectCompiler::sext(RegId R, PartTy Ty) {
  if (Ty.Size == 8)
    return;
  extend(R, R, Ty, /*Signed=*/true);
  ZExt &= ~bit(R);
}

void DirectCompiler::consume(const Value *V) {
  ValInfo *VI = lookup(V);
  if (!VI || VI->Uses == MaxUses)
    return;
  assert(VI->Uses && "more uses than counted");
  if (--VI->Uses)
    return;
  if (VI->Kind == ValInfo::Normal) {
    for (RegId R : VI->Reg)
      if (R != NoReg)
        detach(R);
  } else if (auto *I = dyn_cast<Instruction>(V)) {
    for (const Value *Op : I->operands())
      consume(Op);
  }
}

void DirectCompiler::consumeOperands(const Instruction &I) {
  OperandsConsumed = true;
  for (const Value *Op : I.operands())
    consume(Op);
}

bool DirectCompiler::decompose(
    const GEPOperator &GEP, int64_t &Disp,
    SmallVectorImpl<std::pair<const Value *, int64_t>> &Vars) {
  if (GEP.getType()->isVectorTy())
    return false;
  uint64_t Off = Disp;
  for (gep_type_iterator GTI = gep_type_begin(GEP), E = gep_type_end(GEP);
       GTI != E; ++GTI) {
    const Value *Idx = GTI.getOperand();
    if (StructType *STy = GTI.getStructTypeOrNull()) {
      Off += DL.getStructLayout(STy)
                 ->getElementOffset(cast<ConstantInt>(Idx)->getZExtValue())
                 .getFixedValue();
      continue;
    }
    TypeSize Stride = GTI.getSequentialElementStride(DL);
    PartTy Ty;
    if (Stride.isScalable() || !classify(Idx->getType(), Ty))
      return false;
    if (auto *CI = dyn_cast<ConstantInt>(Idx))
      Off += CI->getSExtValue() * Stride.getFixedValue();
    else if (Stride.getFixedValue())
      Vars.push_back({Idx, int64_t(Stride.getFixedValue())});
  }
  Disp = Off;
  return true;
}

DirectCompiler::Addr DirectCompiler::address(const Value *P) {
  Addr A;
  if (P->getType()->getPointerAddressSpace()) {
    fail("address space");
    A.BaseReg = allocGP();
    return A;
  }
  for (;;) {
    ValInfo *VI = lookup(P);
    if (VI && VI->Kind == ValInfo::FrameObject) {
      A.Base = Addr::Frame;
      // A target may give incoming arguments offsets far from other objects.
      if (!isInt<27>(A.Disp))
        fail("displacement");
      A.Disp += VI->Slot;
      break;
    }
    if (auto *GV = dyn_cast<GlobalValue>(P);
        GV && A.Index == NoReg && isDirectGlobal(*GV)) {
      A.Base = Addr::Global;
      A.GV = GV;
      break;
    }
    if (!(VI && VI->Kind == ValInfo::Address) &&
        !(isa<Constant>(P) && isa<GEPOperator>(P))) {
      A.BaseReg = use(P);
      break;
    }
    auto &GEP = *cast<GEPOperator>(P);
    SmallVector<std::pair<const Value *, int64_t>, 1> Vars;
    int64_t Disp = A.Disp;
    if (!decompose(GEP, Disp, Vars)) {
      fail("gep");
      A.BaseReg = allocGP();
      break;
    }
    if (!Vars.empty()) {
      if (A.Index != NoReg) {
        A.BaseReg = allocGP();
        lea(A.BaseReg, address(P));
        break;
      }
      auto [Idx, Stride] = Vars[0];
      PartTy Ty = scalarTy(Idx);
      RegLock X = use(Idx);
      if (Ty.Size == 8) {
        A.Index = std::move(X);
      } else {
        A.Index = allocGP();
        extend(A.Index, X, Ty, /*Signed=*/true);
      }
      A.Scale = Stride;
    }
    A.Disp = Disp;
    P = GEP.getPointerOperand();
  }
  return A;
}

//===----------------------------------------------------------------------===//
// Code
//===----------------------------------------------------------------------===//

DirectCompiler::EncodingCache::Entry *
DirectCompiler::EncodingCache::find(const MCInst &I, const MCSubtargetInfo &STI,
                                    Entry &Key) {
  if (I.getNumOperands() > MaxOps)
    return nullptr;
  if (!Table)
    Table.reset(new Entry[Size]);
  Key.STI = &STI;
  Key.Opcode = I.getOpcode();
  Key.Flags = I.getFlags();
  Key.NumOps = I.getNumOperands();
  Key.ImmMask = 0;
  uint64_t H = Key.Opcode * 0x9E3779B97F4A7C15ULL;
  for (unsigned Idx = 0; Idx != Key.NumOps; ++Idx) {
    const MCOperand &Op = I.getOperand(Idx);
    if (Op.isReg()) {
      Key.Ops[Idx] = Op.getReg().id();
    } else if (Op.isImm()) {
      Key.Ops[Idx] = Op.getImm();
      Key.ImmMask |= 1u << Idx;
    } else {
      return nullptr;
    }
    H = (H ^ uint64_t(Key.Ops[Idx])) * 0x9E3779B97F4A7C15ULL;
  }
  return &Table[(H >> 40) % Size];
}

bool DirectCompiler::EncodingCache::matches(const Entry &E, const Entry &Key) {
  return E.STI == Key.STI && E.Opcode == Key.Opcode && E.Flags == Key.Flags &&
         E.NumOps == Key.NumOps && E.ImmMask == Key.ImmMask &&
         std::equal(Key.Ops, Key.Ops + Key.NumOps, E.Ops);
}

void DirectCompiler::EncodingCache::clear() { Table.reset(); }

void DirectCompiler::emit(const MCInst &I) {
  // The operands may be invalid.
  if (failed())
    return;
  size_t Start = Code.size(), FirstFixup = Fixups.size();
  if (RecordInsts)
    Encoded.Insts.emplace_back(Start, I);
  EncodingCache::Entry Key;
  EncodingCache::Entry *E = G.Encodings.find(I, STI, Key);
  if (E && EncodingCache::matches(*E, Key)) {
    // Copying a fixed size is faster.
    Code.resize_for_overwrite(Start + sizeof(E->Bytes));
    memcpy(Code.data() + Start, E->Bytes, sizeof(E->Bytes));
    Code.truncate(Start + E->Size);
    return;
  }
  G.Emitter->encodeInstruction(I, Code, Fixups, STI);
  size_t Size = Code.size() - Start;
  for (MCFixup &Fixup : MutableArrayRef(Fixups).drop_front(FirstFixup))
    Fixup.setOffset(Fixup.getOffset() + Start);
  if (E && Fixups.size() == FirstFixup && Size <= EncodingCache::MaxSize) {
    *E = Key;
    E->Size = Size;
    memcpy(E->Bytes, Code.data() + Start, Size);
  }
}

MCSymbol *DirectCompiler::symbol(const GlobalValue &GV, bool PreferLocal) {
  MCSymbol *&Sym = G.Symbols[{&GV, PreferLocal}];
  if (!Sym)
    Sym = PreferLocal ? G.AP->getSymbolPreferLocal(GV) : TM.getSymbol(&GV);
  return Sym;
}

void DirectCompiler::remapOffsets(function_ref<uint32_t(uint32_t)> NewOffset) {
  for (Event &E : Events)
    E.Offset = NewOffset(E.Offset);
  for (MCFixup &Fixup : Fixups)
    Fixup.setOffset(NewOffset(Fixup.getOffset()));
  for (auto &[Offset, I] : Encoded.Insts)
    Offset = NewOffset(Offset);
}

DirectCompiler::TextInst *DirectCompiler::instAt(uint32_t Offset) {
  return llvm::lower_bound(
      Encoded.Insts, Offset,
      [](const TextInst &I, uint32_t Off) { return I.first < Off; });
}

void DirectCompiler::labelTarget(TextInst &I, unsigned OpIdx, uint32_t Target) {
  MCSymbol *&Sym = TargetLabels[Target];
  if (!Sym)
    Sym = Ctx.createTempSymbol();
  I.second.getOperand(OpIdx) =
      MCOperand::createExpr(MCSymbolRefExpr::create(Sym, Ctx));
}

DirectCompiler::Cond DirectCompiler::invert(Cond C) const {
  switch (C.Combine) {
  case Cond::One:
    return {Cond::One, invertCC(C.CC)};
  case Cond::Or:
    return {Cond::And, invertCC(C.CC), invertCC(C.CC2)};
  case Cond::And:
    return {Cond::Or, invertCC(C.CC), invertCC(C.CC2)};
  }
  llvm_unreachable("covered switch");
}

size_t DirectCompiler::jump(const BasicBlock *BB) {
  Branches.push_back({offset(), 0, BB, /*Conditional=*/false});
  emitJump();
  return Branches.size() - 1;
}

size_t DirectCompiler::jumpIf(Cond C, const BasicBlock *BB) {
  auto Emit = [&](unsigned CC, const BasicBlock *Dest) {
    Branches.push_back({offset(), 0, Dest, /*Conditional=*/true});
    emitJump(CC);
    return Branches.size() - 1;
  };
  if (C.Combine == Cond::And) {
    size_t Skip = Emit(invertCC(C.CC), nullptr);
    size_t First = Emit(C.CC2, BB);
    bindBranches(Skip, Skip + 1);
    return First;
  }
  size_t First = Emit(C.CC, BB);
  if (C.Combine == Cond::Or)
    Emit(C.CC2, BB);
  return First;
}

void DirectCompiler::bindBranches(size_t First, size_t Last) {
  for (Branch &B : MutableArrayRef(Branches).slice(First, Last - First))
    B.Target = offset();
}

void DirectCompiler::jumpTo(const BasicBlock &BB, bool Force) {
  if (Force || &BB != NextBB)
    jump(&BB);
}

static bool hasPhis(const BasicBlock &BB) { return isa<PHINode>(BB.front()); }

void DirectCompiler::reserveForEdges() {
  for (auto [Regs, Need] : {std::pair(GPOrder, 3u), std::pair(FPOrder, 2u)}) {
    unsigned Available = 0;
    for (RegId R : Regs)
      Available += !Locks[R] && (!(Used & bit(R)) || (Clean & bit(R)));
    for (RegId R : Regs) {
      if (Available >= Need)
        break;
      if (Locks[R] || !(Used & bit(R)) || (Clean & bit(R)))
        continue;
      evict(R);
      ++Available;
    }
  }
}

// Store the inputs of the PHIs of Succ. An input that is a PHI of Succ, whose
// slot has been written by then, is copied first.
void DirectCompiler::edge(const BasicBlock &Pred, const BasicBlock &Succ) {
  if (!hasPhis(Succ))
    return;
  struct Move {
    const PHINode *PN;
    const Value *In;
    int64_t Copy;
  };
  SmallVector<Move, 8> Moves;
  SmallPtrSet<const Value *, 8> Written;
  for (const PHINode &PN : Succ.phis()) {
    const Value *In = PN.getIncomingValueForBlock(&Pred);
    if (PN.use_empty() || In == &PN || isa<UndefValue>(In))
      continue;
    int64_t Copy = NoSlot;
    if (Written.contains(In)) {
      ValInfo &VI = info(In);
      Copy = allocFrame(VI.TwoParts ? 16 : 8, Align(8));
      for (unsigned P = 0; P != 1u + VI.TwoParts; ++P) {
        RegLock R = use(In, P);
        store(R, PartTy{8, isFP(R), false}, Addr::frame(Copy + 8 * P));
      }
    }
    Moves.push_back({&PN, In, Copy});
    Written.insert(&PN);
  }
  for (auto [PN, In, Copy] : Moves) {
    ValInfo &VI = info(PN);
    for (unsigned P = 0; P != 1u + VI.TwoParts; ++P) {
      Addr Slot = Addr::frame(slotFor(VI, P));
      if (Copy != NoSlot) {
        PartTy Ty{8, isFPPart(PN->getType(), P), false};
        RegLock R = alloc(Ty.FP);
        load(R, Ty, Addr::frame(Copy + 8 * P));
        store(R, Ty, Slot);
        continue;
      }
      if (auto *CI = dyn_cast<ConstantInt>(In);
          CI && CI->getBitWidth() <= 64 &&
          storeImm(CI->getZExtValue(), I64, Slot))
        continue;
      RegLock R = use(In, P);
      store(R, PartTy{8, isFP(R), false}, Slot);
    }
  }
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

void DirectCompiler::computeSignature(Signature &S, ArrayRef<Type *> Args,
                                      Type *Ret, AttributeList AL,
                                      CallingConv::ID CC, bool IsVarArg) {
  LLVMContext &C = F.getContext();
  auto Fail = [&](const char *Reason) { S.Unsupported = Reason; };
  SmallVector<CCValAssign, 16> Locs;
  CCState State(CC, IsVarArg, MF, Locs, C);
  SmallVector<ABIPart, 8> Parts;
  CCAssignFn *AssignArg = argAssignFn(CC, IsVarArg);
  for (auto [Idx, Ty] : enumerate(Args)) {
    ISD::ArgFlagsTy Flags;
    if (AL.hasParamAttr(Idx, Attribute::SExt))
      Flags.setSExt();
    if (AL.hasParamAttr(Idx, Attribute::ZExt))
      Flags.setZExt();
    if (AL.hasParamAttr(Idx, Attribute::StructRet))
      Flags.setSRet();
    Flags.setOrigAlign(DL.getABITypeAlign(Ty));
    ValueTy VT;
    if (!classify(Ty, VT))
      return Fail("argument type");
    std::optional<uint32_t> ByVal;
    if (Type *ByValTy = AL.getParamByValType(Idx)) {
      ByVal = DL.getTypeAllocSize(ByValTy);
      MaybeAlign A = AL.getParamStackAlignment(Idx);
      if (!A)
        A = AL.getParamAlignment(Idx);
      Flags.setByVal();
      Flags.setByValSize(*ByVal);
      Flags.setMemAlign(A ? *A : TLI.getByValTypeAlignment(ByValTy, DL));
      if (Flags.getNonZeroMemAlign() > STI.getFrameLowering()->getStackAlign())
        return Fail("argument alignment");
    }
    bool Split = Ty->isIntegerTy() && VT.NumParts == 2;
    bool Consecutive =
        TLI.functionArgumentNeedsConsecutiveRegisters(Ty, CC, IsVarArg, DL);
    for (unsigned P = 0; P != VT.NumParts; ++P) {
      PartTy PT = VT.Parts[P];
      EVT PartVT = PT.FP ? EVT(PT.Size == 4 ? MVT::f32 : MVT::f64)
                         : EVT::getIntegerVT(C, PT.I1 ? 1 : PT.Size * 8);
      MVT RegVT = TLI.getRegisterTypeForCallingConv(C, CC, PartVT);
      ISD::ArgFlagsTy PF = Flags;
      if (P && Split)
        PF.setOrigAlign(Align(1));
      if (Split)
        P ? PF.setSplitEnd() : PF.setSplit();
      if (Consecutive) {
        PF.setInConsecutiveRegs();
        if (P + 1 == VT.NumParts)
          PF.setInConsecutiveRegsLast();
      }
      Parts.push_back({uint16_t(Idx), uint8_t(P), NoReg, PT});
      Parts.back().ByValSize = ByVal;
      if (Flags.isSExt())
        Parts.back().Ext = CCValAssign::SExt;
      else if (PT.I1 || Flags.isZExt())
        Parts.back().Ext = CCValAssign::ZExt;
      if (AssignArg(Parts.size() - 1, RegVT, RegVT, CCValAssign::Full, PF, Ty,
                    State))
        return Fail("argument assignment");
    }
  }
  if (Locs.size() != Parts.size())
    return Fail("argument assignment");
  // A custom assignment may add the locations of a group out of order.
  for (const CCValAssign &VA : Locs) {
    ABIPart &P = Parts[VA.getValNo()];
    if (VA.needsCustom() || VA.getLocInfo() == CCValAssign::Indirect ||
        VA.getLocInfo() == CCValAssign::BCvt)
      return Fail("argument location");
    if (VA.isRegLoc())
      P.Reg = regId(VA.getLocReg());
    else
      P.StackOff = VA.getLocMemOffset();
    P.StoreSize = VA.getLocVT().getStoreSize();
    if (VA.isRegLoc() && P.Reg == NoReg)
      return Fail("argument register");
  }
  S.Args.assign(Parts.begin(), Parts.end());
  S.StackSize = State.getStackSize();

  if (Ret->isVoidTy())
    return;
  ValueTy VT;
  if (!classify(Ret, VT))
    return Fail("return type");
  SmallVector<ISD::OutputArg, 2> Outs;
  GetReturnInfo(CC, Ret, AL, Outs, TLI, DL);
  if (Outs.size() != VT.NumParts ||
      !TLI.CanLowerReturn(CC, MF, IsVarArg, Outs, C, Ret))
    return Fail("return assignment");
  SmallVector<CCValAssign, 2> RetLocs;
  CCState RetState(CC, IsVarArg, MF, RetLocs, C);
  RetState.AnalyzeReturn(Outs, retAssignFn(CC));
  for (auto [P, VA] : enumerate(RetLocs)) {
    S.Rets.push_back({0, uint8_t(P), NoReg, VT.Parts[P]});
    if (VA.isRegLoc() && !VA.needsCustom())
      S.Rets.back().Reg = regId(VA.getLocReg());
    if (S.Rets.back().Reg == NoReg)
      return Fail("return register");
    if (Outs[P].Flags.isSExt())
      S.Rets.back().Ext = CCValAssign::SExt;
    else if (VT.Parts[P].I1 || Outs[P].Flags.isZExt())
      S.Rets.back().Ext = CCValAssign::ZExt;
  }
}

const DirectCompiler::Signature &DirectCompiler::signature(FunctionType *FT,
                                                           AttributeList AL,
                                                           CallingConv::ID CC) {
  std::unique_ptr<Signature> &S = G.Signatures[{{FT, AL.getRawPointer()}, CC}];
  if (!S) {
    S = std::make_unique<Signature>();
    computeSignature(*S, FT->params(), FT->getReturnType(), AL, CC,
                     FT->isVarArg());
  }
  return *S;
}

void DirectCompiler::loadPart(RegId R, PartTy Ty, const Addr &A, int64_t Off) {
  uint8_t Done = llvm::bit_floor(Ty.Size);
  load(R, {Done, Ty.FP, Ty.I1}, A, Off);
  while (Done != Ty.Size) {
    uint8_t N = llvm::bit_floor(uint8_t(Ty.Size - Done));
    RegLock T = allocGP();
    load(T, {N, false, false}, A, Off + Done);
    addScaled(R, R, T, int64_t(1) << 8 * Done);
    Done += N;
  }
}

void DirectCompiler::storePart(RegId R, PartTy Ty, const Addr &A, int64_t Off) {
  uint8_t Done = llvm::bit_floor(Ty.Size);
  store(R, {Done, Ty.FP, Ty.I1}, A, Off);
  while (Done != Ty.Size) {
    uint8_t N = llvm::bit_floor(uint8_t(Ty.Size - Done));
    RegLock T = allocGP();
    shiftRight(T, R, 8 * Done);
    store(T, {N, false, false}, A, Off + Done);
    Done += N;
  }
}

void DirectCompiler::copyMemory(const Addr &Dst, const Addr &Src,
                                uint64_t Size) {
  for (uint64_t Off = 0; Off != Size;) {
    uint8_t N = std::min<uint64_t>(8, llvm::bit_floor(Size - Off));
    RegLock R = allocGP();
    load(R, {N, false, false}, Src, Off);
    store(R, {N, false, false}, Dst, Off);
    Off += N;
  }
}

void DirectCompiler::lowerCall(const Signature &S, ArrayRef<const Value *> Args,
                               const Value *Callee, const char *Library,
                               const Instruction &I, bool IsVarArg,
                               bool MayThrow, uint32_t Pad) {
  if (S.Unsupported)
    return fail(Twine("call ") + S.Unsupported);
  if (DynamicStack && S.StackSize) {
    // The unwinder would not remove the arguments.
    if (Pad != Event::NoPad)
      return fail("stack arguments of an invoke after a dynamic alloca");
    adjustStack(-int64_t(alignTo(S.StackSize, 16)));
  }
  SmallVector<RegLock, 8> Held;
  for (const ABIPart &P : S.Args) {
    if (P.Reg != NoReg)
      continue;
    const Value *V = Args[P.Val];
    Addr Dst;
    Dst.Base = Addr::Stack;
    Dst.Disp = P.StackOff;
    if (P.ByValSize) {
      if (*P.ByValSize > 256)
        return fail("large byval argument");
      copyMemory(Dst, address(V), *P.ByValSize);
      continue;
    }
    if (auto *CI = dyn_cast<ConstantInt>(V);
        CI && CI->getBitWidth() <= 64 &&
        storeImm(P.Ext == CCValAssign::SExt ? CI->getSExtValue()
                                            : CI->getZExtValue(),
                 {P.StoreSize, false, false}, Dst))
      continue;
    RegLock R = P.Ext == CCValAssign::Full ? use(V, P.Part) : useMut(V, P.Part);
    if (P.Ext == CCValAssign::ZExt)
      zext(R, P.Ty);
    else if (P.Ext == CCValAssign::SExt)
      sext(R, P.Ty);
    store(R, {P.StoreSize, P.Ty.FP, false}, Dst);
  }
  auto *GV = dyn_cast_or_null<GlobalValue>(Callee);
  RegId Target = NoReg;
  if (Callee && !GV) {
    Target = calleeReg();
    Held.push_back(useIn(Callee, 0, Target));
  }
  for (const ABIPart &P : S.Args) {
    if (P.Reg == NoReg)
      continue;
    RegLock R = useIn(Args[P.Val], P.Part, P.Reg);
    if (P.Ext == CCValAssign::ZExt)
      zext(R, P.Ty);
    else if (P.Ext == CCValAssign::SExt)
      sext(R, P.Ty);
    Held.push_back(std::move(R));
  }
  if (IsVarArg)
    prepareVarArgCall(S, Held);
  consumeOperands(I);
  for (uint64_t Regs = Used; Regs; Regs &= Regs - 1)
    if (RegId R = llvm::countr_zero(Regs); Owner[R] != NoOwner)
      evict(R);
  if (failed())
    return;
  HasCalls = true;
  if (!DynamicStack)
    MaxCallFrame = std::max(MaxCallFrame, S.StackSize);
  if (Pad != Event::NoPad)
    Events.push_back({offset(), Event::Invoke, Pad});
  else if (MayThrow)
    Events.push_back({offset(), Event::Throw});
  emitCall(GV, Library, Target);
  // setjmp returns a second time through an indirect jump.
  if (auto *CB = dyn_cast<CallBase>(&I);
      CB && CB->hasFnAttr(Attribute::ReturnsTwice))
    emitLandingPad();
  if (Pad != Event::NoPad)
    Events.push_back({offset(), Event::InvokeEnd});
  if (DynamicStack && S.StackSize)
    adjustStack(alignTo(S.StackSize, 16));
  Held.clear();
  if (I.getType()->isVoidTy())
    return;
  // Take all registers first, as def may not use them.
  for (const ABIPart &P : S.Rets)
    Held.push_back(take(P.Reg));
  for (auto [P, R] : zip_equal(S.Rets, Held))
    def(I, std::move(R), false, P.Part);
}

void DirectCompiler::callLibrary(const char *Name, ArrayRef<const Value *> Args,
                                 const Instruction &I, Type *Ret) {
  SmallVector<Type *, 4> Types;
  for (const Value *V : Args)
    Types.push_back(V->getType());
  lowerCall(signature(FunctionType::get(Ret, Types, false), {}, CallingConv::C),
            Args, nullptr, Name, I, /*IsVarArg=*/false, /*MayThrow=*/false,
            Event::NoPad);
}

void DirectCompiler::compileCall(const CallBase &I) {
  // Call-site attributes such as "trap-func-name" also apply to intrinsics.
  if (!G.attrsHandled(I.getAttributes()))
    return fail("call attribute");
  auto *II = dyn_cast<IntrinsicInst>(&I);
  if (I.hasOperandBundles() &&
      !(II && II->getIntrinsicID() == Intrinsic::assume))
    return fail("operand bundle");
  if (II)
    return compileIntrinsic(*II);
  if (auto *IA = dyn_cast<InlineAsm>(I.getCalledOperand()))
    return compileInlineAsm(I, *IA);
  auto *Invoke = dyn_cast<InvokeInst>(&I);
  if (I.getCallingConv() != CallingConv::C || I.isMustTailCall() ||
      (!Invoke && !isa<CallInst>(I)) ||
      (Invoke && I.getCalledFunction() && I.getCalledFunction()->isIntrinsic()))
    return fail("call kind");
  const Value *Callee = I.getCalledOperand()->stripPointerCasts();
  SmallVector<const Value *, 8> Args(I.args());
  if (auto *CalleeF = dyn_cast<Function>(Callee)) {
    AttributeList CalleeAL = CalleeF->getAttributes(), AL = I.getAttributes();
    if (!G.calleeHandled(CalleeAL))
      return fail("callee attribute");
    // An attribute that changes how an argument is passed may appear only on
    // the declaration.
    for (unsigned Idx = 0, E = Args.size(); Idx != E; ++Idx) {
      AttributeSet CalleeAS = CalleeAL.getParamAttrs(Idx),
                   AS = AL.getParamAttrs(Idx);
      if (CalleeAS != AS)
        for (auto Kind : {Attribute::SExt, Attribute::ZExt, Attribute::ByVal,
                          Attribute::StructRet})
          if (CalleeAS.hasAttribute(Kind) && !AS.hasAttribute(Kind))
            return fail("callee attribute");
    }
  }
  FunctionType *FT = I.getFunctionType();
  const Signature *S;
  Signature VarArgS;
  if (FT->isVarArg()) {
    SmallVector<Type *, 8> Types;
    for (const Value *V : Args)
      Types.push_back(V->getType());
    computeSignature(VarArgS, Types, FT->getReturnType(), I.getAttributes(),
                     CallingConv::C, true);
    S = &VarArgS;
  } else {
    S = &signature(FT, I.getAttributes(), CallingConv::C);
  }
  // Unwinding also uses the return address.
  if (GuardSlot != NoSlot && I.doesNotReturn() && !I.doesNotThrow())
    checkGuard();
  uint32_t Pad = Event::NoPad;
  if (Invoke) {
    const BasicBlock *Unwind = Invoke->getUnwindDest();
    if (hasPhis(*Unwind)) {
      Pad = Pads.size();
      Pads.push_back(Unwind);
    } else {
      auto [It, New] = PadIndex.try_emplace(Unwind, Pads.size());
      if (New)
        Pads.push_back(Unwind);
      Pad = It->second;
    }
  }
  lowerCall(*S, Args, Callee, nullptr, I, FT->isVarArg(), !I.doesNotThrow(),
            Pad);
  if (Invoke && !failed())
    compileInvokeEdges(*Invoke, Pad);
}

MCRegister DirectCompiler::inClass(const TargetRegisterClass &RC,
                                   RegId R) const {
  for (MCPhysReg P : RC)
    if (TRI.regsOverlap(P, fullReg(R)))
      return P;
  return MCRegister();
}

DirectCompiler::RegLock DirectCompiler::allocIn(const TargetRegisterClass &RC) {
  for (bool Free : {true, false})
    for (ArrayRef<RegId> Regs : {GPOrder, FPOrder})
      for (RegId R : Regs)
        if (!(Free ? Used & bit(R) : Locks[R]) && inClass(RC, R))
          return claim(R);
  fail("inline asm registers");
  return RegLock();
}

// Whether the inline asm I has more results than a value has parts. They are
// then stored to a slot with 8 bytes for each.
static bool hasAsmResultSlot(const Value *I) {
  auto *CI = dyn_cast<CallInst>(I);
  return CI && CI->isInlineAsm() && CI->getType()->isStructTy() &&
         CI->getType()->getStructNumElements() > 2;
}

// Handle operands that are scalars in registers, memory or integer constants.
// Everything else, including any error, is left to the regular pipeline.
void DirectCompiler::compileInlineAsm(const CallBase &I, const InlineAsm &IA) {
  if (!isa<CallInst>(I) || IA.canThrow())
    return fail("inline asm that may unwind");
  struct AsmOperand {
    InlineAsm::Kind Kind = InlineAsm::Kind::Clobber;
    // Of a register operand. A tied input has the class of its output.
    const TargetRegisterClass *RC = nullptr;
    MCRegister Phys;
    RegId Fixed = NoReg;
    PartTy Ty;
    RegLock R;
    int Tied = -1; // the output of a tied input
    bool HasTied = false;
    SmallVector<MachineOperand, 5> Ops; // unless a register
    InlineAsm::ConstraintCode Mem = InlineAsm::ConstraintCode::Unknown;
    const Value *V = nullptr;
  };
  TargetLowering::AsmOperandInfoVector Infos =
      TLI.ParseConstraints(DL, &TRI, I);
  // A statement that only computes unused results is dropped.
  if (!IA.hasSideEffects() && !I.getType()->isVoidTy() && I.use_empty() &&
      none_of(Infos, [](const TargetLowering::AsmOperandInfo &Info) {
        return Info.isIndirect || is_contained(Info.Codes, "{memory}");
      }))
    return;
  SmallVector<AsmOperand, 8> Operands(Infos.size());
  SmallVector<AsmOperand *, 4> Results;
  SmallVector<RegLock, 8> Hold;
  SmallVector<RegId, 4> Saved;
  uint64_t FixedOutputs = 0, FixedInputs = 0, Clobbers = 0;
  auto IsAllocated = [&](RegId R) {
    return is_contained(GPOrder, R) || is_contained(FPOrder, R);
  };
  // Account for a register that the asm names.
  auto UseFixed = [&](RegId R, uint64_t &Set, bool IsClobber) {
    if (!IsAllocated(R)) {
      OtherReg Other = otherReg(R);
      if (Other == OtherReg::Fixed ||
          (Other == OtherReg::Scratch && !IsClobber))
        return fail("inline asm register");
      if (Other == OtherReg::CalleeSaved && !is_contained(Saved, R))
        Saved.push_back(R);
    }
    Set |= bit(R);
  };

  // Choose the constraints, and find the registers that the asm names.
  Type *ResTy = I.getType();
  unsigned ArgNo = 0, ResNo = 0;
  for (unsigned Idx = 0, E = Infos.size(); Idx != E; ++Idx) {
    TargetLowering::AsmOperandInfo &Info = Infos[Idx];
    AsmOperand &Op = Operands[Idx];
    if (Info.Type == InlineAsm::isLabel)
      return fail("inline asm label");
    if (Info.Type == InlineAsm::isClobber) {
      Op.Phys =
          TLI.getRegForInlineAsmConstraint(&TRI, Info.Codes[0], MVT::Other)
              .first;
      if (Op.Phys)
        for (RegId R = 0; R != NumRegs; ++R)
          if (MCRegister Full = fullReg(R);
              Full && TRI.regsOverlap(Op.Phys, Full))
            UseFixed(R, Clobbers, true);
      continue;
    }
    bool IsOutput = Info.Type == InlineAsm::isOutput;
    if (Info.hasArg())
      Op.V = I.getArgOperand(ArgNo++);
    auto CodeOf = [&](auto Pred) -> const std::string * {
      for (const std::string &Code : Info.Codes)
        if (Pred(TLI.getConstraintType(Code)))
          return &Code;
      return nullptr;
    };
    if (Info.isIndirect) {
      const std::string *Code = CodeOf([](TargetLowering::ConstraintType T) {
        return T == TargetLowering::C_Memory;
      });
      if (!Code)
        return fail("inline asm constraint");
      Op.Kind = InlineAsm::Kind::Mem;
      Op.Mem = TLI.getInlineAsmMemConstraint(*Code);
      continue;
    }
    if (IsOutput) {
      auto *STy = dyn_cast<StructType>(ResTy);
      if (!classify(STy ? STy->getElementType(ResNo) : ResTy, Op.Ty) ||
          Op.Ty.I1 || Op.Ty.isOdd())
        return fail("inline asm result");
      ++ResNo;
      Op.Kind = Info.isEarlyClobber ? InlineAsm::Kind::RegDefEarlyClobber
                                    : InlineAsm::Kind::RegDef;
      Results.push_back(&Op);
    } else {
      Op.Ty = scalarTy(Op.V);
      if (failed())
        return;
      if (Op.Ty.I1)
        return fail("inline asm operand");
      Op.Kind = InlineAsm::Kind::RegUse;
      Info.ConstraintCode = Info.Codes[0];
      if (Info.isMatchingInputConstraint()) {
        Op.Tied = Info.getMatchedOperand();
        AsmOperand &Out = Operands[Op.Tied];
        if (!Out.RC || Out.HasTied || Out.Ty.Size != Op.Ty.Size)
          return fail("inline asm tied operand");
        Out.HasTied = true;
        Op.RC = Out.RC;
        Op.Fixed = Out.Fixed;
        if (Op.Fixed != NoReg)
          UseFixed(Op.Fixed, FixedInputs, false);
        continue;
      }
    }
    const std::string *Code = CodeOf([](TargetLowering::ConstraintType T) {
      return T == TargetLowering::C_Register ||
             T == TargetLowering::C_RegisterClass;
    });
    if (!Code) {
      // A register is preferred as it can hold any constant.
      auto *CI = IsOutput ? nullptr : dyn_cast<ConstantInt>(Op.V);
      if (!CI ||
          !(is_contained(Info.Codes, "i") || is_contained(Info.Codes, "n")))
        return fail("inline asm constraint");
      Op.Kind = InlineAsm::Kind::Imm;
      Op.Ops.push_back(MachineOperand::CreateImm(CI->getSExtValue()));
      continue;
    }
    std::tie(Op.Phys, Op.RC) = TLI.getRegForInlineAsmConstraint(
        &TRI, *Code,
        Op.Ty.FP ? MVT::getFloatingPointVT(8 * Op.Ty.Size)
                 : MVT::getIntegerVT(8 * Op.Ty.Size));
    if (!Op.RC)
      return fail("inline asm constraint");
    if (!Op.Phys)
      continue;
    for (RegId R = 0; R != NumRegs && Op.Fixed == NoReg; ++R)
      if (fullReg(R) && TRI.regsOverlap(Op.Phys, fullReg(R)))
        Op.Fixed = R;
    // This rejects ah.
    if (Op.Fixed == NoReg || inClass(*Op.RC, Op.Fixed) != Op.Phys)
      return fail("inline asm register");
    uint64_t &Set = IsOutput ? FixedOutputs : FixedInputs;
    if (Set & bit(Op.Fixed))
      return fail("inline asm register");
    UseFixed(Op.Fixed, Set, false);
  }
  if (Clobbers & (FixedInputs | FixedOutputs))
    return fail("inline asm register");
  for (const AsmOperand &Op : Operands)
    if (Op.Fixed != NoReg && isFP(Op.Fixed) != Op.Ty.FP)
      return fail("inline asm register");
  if (failed())
    return;

  // The slot keeps the caller's value, which is only elsewhere within the asm.
  auto DwarfReg = [&](RegId R) { return TRI.getDwarfRegNum(fullReg(R), true); };
  for (RegId R : Saved) {
    auto [It, New] = SaveSlots.try_emplace(R);
    if (New)
      It->second = allocFrame(8, Align(8));
    store(R, PartTy{8, isFP(R), false}, Addr::frame(It->second));
    cfi(MCCFIInstruction::createRelOffset(nullptr, DwarfReg(R), It->second));
  }

  // Named registers come first, so that the others avoid them. An output takes
  // over the register from an input that names the same one.
  for (AsmOperand &Op : Operands)
    if (Op.Kind == InlineAsm::Kind::RegUse && Op.Fixed != NoReg)
      Op.R = useIn(Op.V, 0, Op.Fixed);
  for (uint64_t Regs = Clobbers; Regs; Regs &= Regs - 1)
    if (RegId R = llvm::countr_zero(Regs);
        IsAllocated(R) || is_contained(Saved, R))
      Hold.push_back(claim(R));
  for (AsmOperand *Out : Results) {
    if (Out->Fixed == NoReg)
      continue;
    auto *In = find_if(Operands, [&](const AsmOperand &Op) {
      return Op.Kind == InlineAsm::Kind::RegUse && Op.Fixed == Out->Fixed;
    });
    if (In == Operands.end())
      Out->R = claim(Out->Fixed);
    else if (In->Tied < 0 && Out->Kind == InlineAsm::Kind::RegDefEarlyClobber)
      return fail("inline asm register");
    else
      Out->R = std::move(In->R);
  }
  for (AsmOperand &Op : Operands) {
    if (failed())
      return;
    bool IsUse = Op.Kind == InlineAsm::Kind::RegUse;
    if (Op.Kind == InlineAsm::Kind::Mem) {
      asmMemory(address(Op.V), Op.Ops, Hold);
    } else if (Op.RC && Op.Fixed == NoReg && (IsUse || !Op.HasTied)) {
      if (IsUse)
        Op.R = Op.Tied < 0 ? use(Op.V) : useMut(Op.V);
      if (!IsUse || !inClass(*Op.RC, Op.R)) {
        RegLock R = allocIn(*Op.RC);
        if (IsUse && !failed())
          move(R, Op.R);
        Op.R = std::move(R);
      }
    }
  }
  if (failed())
    return;
  // An output is in the register of its tied input.
  for (AsmOperand &Op : Operands)
    if (Op.Tied >= 0 && Op.Fixed == NoReg)
      Operands[Op.Tied].R = std::move(Op.R);
  for (AsmOperand &Op : Operands)
    if (Op.RC && Op.Tied < 0)
      Op.Phys = inClass(*Op.RC, Op.Fixed != NoReg ? Op.Fixed : RegId(Op.R));

  // An empty statement only names registers.
  if (!IA.getAsmString().empty()) {
    MachineInstrBuilder MIB =
        BuildMI(MF, MIMetadata(),
                STI.getInstrInfo()->get(TargetOpcode::INLINEASM))
            .addExternalSymbol(IA.getAsmString().data())
            .addImm(
                (IA.hasSideEffects() ? InlineAsm::Extra_HasSideEffects : 0) |
                (IA.isAlignStack() ? InlineAsm::Extra_IsAlignStack : 0) |
                IA.getDialect() * InlineAsm::Extra_AsmDialect);
    for (const AsmOperand &Op : Operands) {
      if (Op.Kind == InlineAsm::Kind::Clobber && !Op.Phys)
        continue;
      InlineAsm::Flag Flag(Op.Kind, Op.Ops.empty() ? 1 : Op.Ops.size());
      if (Op.Kind == InlineAsm::Kind::Mem)
        Flag.setMemConstraint(Op.Mem);
      if (Op.Tied >= 0)
        Flag.setMatchingOp(Op.Tied);
      MIB.addImm(Flag);
      if (!Op.Ops.empty()) {
        for (const MachineOperand &MO : Op.Ops)
          MIB.add(MO);
        continue;
      }
      switch (Op.Kind) {
      case InlineAsm::Kind::RegUse:
        MIB.addReg(Op.Tied < 0 ? Op.Phys : Operands[Op.Tied].Phys);
        break;
      case InlineAsm::Kind::RegDef:
        MIB.addReg(Op.Phys, RegState::ImplicitDefine);
        break;
      default:
        MIB.addReg(Op.Phys, RegState::ImplicitDefine | RegState::EarlyClobber);
        break;
      }
    }
    if (const MDNode *Loc = I.getMetadata("srcloc"))
      MIB.addMetadata(Loc);
    // Leave room for the asm to keep branches in range. This is an estimate, as
    // in the regular pipeline: directives may emit more. It is not zero, so
    // that no other event has the same offset.
    unsigned Size = STI.getInstrInfo()->getInlineAsmLength(
        IA.getAsmString().data(), TM.getMCAsmInfo());
    Size = alignTo(std::max(Size, 1u), 4);
    Events.push_back({offset(), Event::Asm, Size, MIB.getInstr()});
    Code.append(Size, 0);
    // The asm may call or push.
    HasCalls = true;
    MF.setHasInlineAsm(true);
  }

  for (AsmOperand &Op : Operands)
    if (Op.Kind == InlineAsm::Kind::RegUse)
      Op.R.reset();
  for (auto [Idx, Res] : enumerate(Results)) {
    RegLock &Src = Res->R;
    if (hasAsmResultSlot(&I)) {
      ValInfo &VI = info(&I);
      if (VI.Slot == NoSlot)
        VI.Slot = allocFrame(8 * Results.size(), Align(8));
      PartTy Ty{8, isFP(Src), false};
      store(Src, Ty, Addr::frame(VI.Slot + 8 * int64_t(Idx)));
      continue;
    }
    if (isFP(Src) == Res->Ty.FP && IsAllocated(Src)) {
      def(I, std::move(Src), false, Idx);
      continue;
    }
    RegLock R = alloc(Res->Ty.FP);
    move(R, Src);
    def(I, std::move(R), false, Idx);
  }
  for (RegId R : Saved) {
    load(R, PartTy{8, isFP(R), false}, Addr::frame(SaveSlots[R]));
    cfi(MCCFIInstruction::createRestore(nullptr, DwarfReg(R)));
  }
}

// If the landing pad has PHIs, their moves go in a stub that keeps the
// exception pointer and selector registers intact.
void DirectCompiler::compileInvokeEdges(const InvokeInst &I, uint32_t Pad) {
  const BasicBlock &BB = *I.getParent(), &Unwind = *I.getUnwindDest();
  bool Stub = hasPhis(Unwind);
  edge(BB, *I.getNormalDest());
  jumpTo(*I.getNormalDest(), /*Force=*/Stub);
  if (!Stub)
    return;
  dropRegisters();
  Events.push_back({offset(), Event::LandingPad, Pad});
  emitLandingPad();
  RegLock Ptr = take(ExceptionRegs[0]), Sel = take(ExceptionRegs[1]);
  // The next block is not reached from here, so do not cache values for it.
  OnEdge = true;
  edge(BB, Unwind);
  OnEdge = false;
  jumpTo(Unwind, /*Force=*/true);
}

void DirectCompiler::compileLandingPad(const LandingPadInst &I) {
  ValueTy VT;
  if (!classify(I.getType(), VT) || VT.NumParts != 2 || VT.Parts[0].FP ||
      VT.Parts[1].FP)
    return fail("landing pad type");
  if (!hasPhis(*I.getParent())) {
    // No invoke compiled so far may unwind to it, but a later one can.
    auto [It, New] = PadIndex.try_emplace(I.getParent(), Pads.size());
    if (New)
      Pads.push_back(I.getParent());
    Events.push_back({offset(), Event::LandingPad, It->second});
    emitLandingPad();
  }
  RegLock Ptr = take(ExceptionRegs[0]), Sel = take(ExceptionRegs[1]);
  def(I, std::move(Ptr), false, 0);
  def(I, std::move(Sel), false, 1);
}

void DirectCompiler::compileResume(const ResumeInst &I) {
  Type *PtrTy = PointerType::getUnqual(F.getContext());
  const Signature &S = signature(
      FunctionType::get(Type::getVoidTy(F.getContext()), PtrTy, false), {},
      CallingConv::C);
  if (GuardSlot != NoSlot)
    checkGuard();
  RegLock R = useIn(I.getValue(), 0, S.Args[0].Reg);
  HasCalls = true;
  Events.push_back({offset(), Event::Throw});
  emitCall(nullptr, "_Unwind_Resume", NoReg);
}

void DirectCompiler::compileRet(const ReturnInst &I) {
  SmallVector<RegLock, 2> Held;
  if (const Value *V = I.getReturnValue())
    for (const ABIPart &P : Sig->Rets) {
      RegLock R = useIn(V, P.Part, P.Reg);
      if (P.Ext == CCValAssign::ZExt)
        zext(R, P.Ty);
      else if (P.Ext == CCValAssign::SExt)
        sext(R, P.Ty);
      Held.push_back(std::move(R));
    }
  else if (RegId R = structRetReg(); R != NoReg && SRetArg)
    Held.push_back(useIn(SRetArg, 0, R));
  epilogue();
}

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

void DirectCompiler::compileAlloca(const AllocaInst &I) {
  std::optional<TypeSize> Size = I.getAllocationSize(DL);
  if (!Size || Size->isScalable() || Size->getFixedValue() > (1u << 28))
    return fail("alloca size");
  if (I.getAlign() > STI.getFrameLowering()->getStackAlign())
    return fail("over-aligned alloca");
  ValInfo &VI = info(&I);
  VI.Kind = ValInfo::FrameObject;
  VI.Slot =
      allocFrame(std::max<uint64_t>(Size->getFixedValue(), 1), I.getAlign());
}

void DirectCompiler::compileDynamicAlloca(const AllocaInst &I) {
  TypeSize Size = DL.getTypeAllocSize(I.getAllocatedType());
  if (Size.isScalable() || Size.getFixedValue() > (1u << 28) ||
      I.getAlign() > Align(1u << 28) || I.isUsedWithInAlloca())
    return fail("dynamic alloca");
  if (F.hasFnAttribute("probe-stack"))
    return fail("stack probe");
  PartTy Ty = scalarTy(I.getArraySize());
  if (failed())
    return;
  RegLock R = useMut(I.getArraySize(), 0, hint(I));
  zext(R, Ty);
  if (Size.getFixedValue() != 1) {
    RegLock Zero = allocGP();
    moveImm(Zero, 0);
    addScaled(R, Zero, R, Size.getFixedValue());
  }
  allocateStack(R, std::max(I.getAlign(), Align(16)));
  def(I, std::move(R));
}

void DirectCompiler::compileLoad(const LoadInst &I) {
  ValueTy VT;
  if (!classify(I.getType(), VT))
    return fail("load type", *I.getType());
  Addr A = address(I.getPointerOperand());
  for (unsigned P = 0; P != VT.NumParts; ++P) {
    RegLock R = alloc(VT.Parts[P].FP, P ? RegId(NoReg) : hint(I));
    loadPart(R, VT.Parts[P], A, VT.Offsets[P]);
    def(I, std::move(R), !VT.Parts[P].FP, P);
  }
}

void DirectCompiler::compileStore(const StoreInst &I) {
  const Value *V = I.getValueOperand();
  ValueTy VT;
  if (!classify(V->getType(), VT))
    return fail("store type", *V->getType());
  Addr A = address(I.getPointerOperand());
  if (isa<UndefValue>(V) && !I.isVolatile())
    return;
  if (auto *CI = dyn_cast<ConstantInt>(V);
      CI && VT.isScalar() && !VT.Parts[0].isOdd() &&
      storeImm(VT.Parts[0].I1 ? CI->getZExtValue() : CI->getSExtValue(),
               VT.Parts[0], A))
    return;
  if (isa<ConstantPointerNull>(V) && storeImm(0, I64, A))
    return;
  for (unsigned P = 0; P != VT.NumParts; ++P) {
    RegLock R = use(V, P);
    if (VT.Parts[P].I1)
      zext(R, VT.Parts[P]);
    storePart(R, VT.Parts[P], A, VT.Offsets[P]);
  }
}

void DirectCompiler::compileGEP(const GetElementPtrInst &I) {
  int64_t Disp = 0;
  SmallVector<std::pair<const Value *, int64_t>, 2> Vars;
  if (!decompose(cast<GEPOperator>(I), Disp, Vars))
    return fail("gep");
  const Value *Base = I.getPointerOperand();
  RegLock R = useMut(Base, 0, hint(I));
  for (auto [Idx, Stride] : Vars) {
    RegLock X = useExt(Idx, scalarTy(Idx), /*Signed=*/true);
    addScaled(R, R, X, Stride);
  }
  if (Disp) {
    Addr A;
    A.BaseReg = RegLock(*this, R);
    A.Disp = Disp;
    lea(R, A);
  }
  def(I, std::move(R));
}

DirectCompiler::RegLock DirectCompiler::useExt(const Value *V, PartTy Ty,
                                               bool Signed, RegId Hint) {
  ValInfo *VI = lookup(V);
  if (Signed && Ty.Size < 8 && !Ty.I1 && VI && VI->Kind == ValInfo::Load) {
    Addr A = address(cast<LoadInst>(V)->getPointerOperand());
    RegLock R = allocGP(Hint);
    loadSigned(R, Ty, A);
    ZExt &= ~bit(R);
    return R;
  }
  if (Ty.Size == 8 || !VI || VI->Kind != ValInfo::Normal || VI->Uses == 1) {
    RegLock R = useMut(V, 0, Hint);
    Signed ? sext(R, Ty) : zext(R, Ty);
    return R;
  }
  RegLock Src = use(V);
  RegLock R = allocGP(Hint);
  extend(R, Src, Ty, Signed);
  if (!Signed)
    ZExt |= bit(R);
  return R;
}

DirectCompiler::Cond DirectCompiler::condition(const Value *V) {
  if (!isDeferred(V, ValInfo::Compare))
    return testBit(use(V));
  auto &I = *cast<CmpInst>(V);
  if (I.getOperand(0)->getType()->isIntegerTy(128))
    return compareWide(cast<ICmpInst>(I));
  scalarTy(I.getOperand(0));
  return compare(I);
}

void DirectCompiler::compileCmp(const CmpInst &I) {
  RegLock R = allocGP(hint(I));
  bool Wide = I.getOperand(0)->getType()->isIntegerTy(128);
  if (!Wide)
    scalarTy(I.getOperand(0));
  if (failed())
    return;
  bool Z = setCC(R, Wide ? compareWide(cast<ICmpInst>(I)) : compare(I));
  def(I, std::move(R), Z);
}

void DirectCompiler::compileConversion(const CastInst &I) {
  const Value *Src = I.getOperand(0);
  bool WideSrc = Src->getType()->isIntegerTy(128);
  // compileCast rejects odd types.
  PartTy From = WideSrc ? I64 : scalarTy(Src, /*AllowOdd=*/true);
  if (I.getType()->isIntegerTy(128)) {
    if (!isa<ZExtInst>(I) && !isa<SExtInst>(I))
      return fail("cast to i128");
    bool Signed = isa<SExtInst>(I);
    RegLock Lo = useExt(Src, From, Signed, hint(I));
    RegLock Hi = allocGP();
    if (Signed)
      signWord(Hi, Lo);
    else
      moveImm(Hi, 0);
    def(I, std::move(Lo), false, 0);
    return def(I, std::move(Hi), false, 1);
  }
  PartTy To = scalarTy(&I, /*AllowOdd=*/true);
  if (failed())
    return;
  switch (I.getOpcode()) {
  case Instruction::BitCast:
    if (From.FP != To.FP) {
      RegLock R = alloc(To.FP, hint(I));
      move(R, use(Src));
      return def(I, std::move(R));
    }
    return def(I, useMut(Src, 0, hint(I)));
  case Instruction::Trunc:
    return def(I, useMut(Src, 0, hint(I)));
  case Instruction::PtrToInt:
  case Instruction::PtrToAddr:
  case Instruction::IntToPtr:
    if (To.Size <= From.Size)
      return def(I, useMut(Src, 0, hint(I)));
    [[fallthrough]];
  case Instruction::ZExt:
    return def(I, useExt(Src, From, /*Signed=*/false, hint(I)), /*ZExt=*/true);
  case Instruction::SExt:
    return def(I, useExt(Src, From, /*Signed=*/true, hint(I)));
  default:
    if (WideSrc)
      return fail("cast from i128");
    return compileCast(I);
  }
}

// The part of an aggregate that I accesses, or fail.
static std::optional<unsigned> partIndex(ArrayRef<unsigned> Indices) {
  if (Indices.size() == 1 && Indices[0] < 2)
    return Indices[0];
  return std::nullopt;
}

void DirectCompiler::compileExtractValue(const ExtractValueInst &I) {
  const Value *Agg = I.getAggregateOperand();
  if (hasAsmResultSlot(Agg)) {
    PartTy Ty = scalarTy(&I);
    // The use may come before the asm in the layout.
    ValInfo &VI = info(Agg);
    if (VI.Slot == NoSlot)
      VI.Slot =
          allocFrame(8 * Agg->getType()->getStructNumElements(), Align(8));
    RegLock R = alloc(Ty.FP, hint(I));
    load(R, Ty, Addr::frame(VI.Slot + 8 * int64_t(I.getIndices()[0])));
    return def(I, std::move(R));
  }
  ValueTy VT;
  std::optional<unsigned> Part = partIndex(I.getIndices());
  if (!Part || !classify(Agg->getType(), VT))
    return fail("extractvalue");
  // Take over the register if no other user needs this part.
  ValInfo *VI = lookup(Agg);
  if (VI && !VI->Global && VI->Reg[*Part] != NoReg && !Locks[VI->Reg[*Part]] &&
      all_of(Agg->users(), [&](const User *U) {
        auto *EV = dyn_cast<ExtractValueInst>(U);
        return EV && (EV == &I || EV->getIndices() != I.getIndices());
      })) {
    RegLock R(*this, VI->Reg[*Part]);
    detach(R);
    return def(I, std::move(R));
  }
  def(I, useMut(Agg, *Part, hint(I)));
}

void DirectCompiler::compileInsertValue(const InsertValueInst &I) {
  ValueTy VT;
  std::optional<unsigned> Part = partIndex(I.getIndices());
  if (!Part || !classify(I.getType(), VT))
    return fail("insertvalue");
  for (unsigned P = 0; P != VT.NumParts; ++P)
    def(I,
        P == *Part ? useMut(I.getInsertedValueOperand())
                   : useMut(I.getAggregateOperand(), P),
        false, P);
}

void DirectCompiler::compileIntrinsic(const IntrinsicInst &I) {
  switch (I.getIntrinsicID()) {
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
  case Intrinsic::donothing:
  case Intrinsic::assume:
  case Intrinsic::experimental_noalias_scope_decl:
  case Intrinsic::vaend:
    return;
  case Intrinsic::memcpy:
  case Intrinsic::memmove:
  case Intrinsic::memset: {
    auto *Len = dyn_cast<ConstantInt>(I.getArgOperand(2));
    if (isa<MemCpyInst>(I) && !cast<MemCpyInst>(I).isVolatile() && Len &&
        Len->getZExtValue() <= 32)
      return copyMemory(address(I.getArgOperand(0)),
                        address(I.getArgOperand(1)), Len->getZExtValue());
    if (!I.getArgOperand(2)->getType()->isIntegerTy(64))
      return fail("memory intrinsic length type");
    const Value *Args[] = {I.getArgOperand(0), I.getArgOperand(1),
                           I.getArgOperand(2)};
    return callLibrary(isa<MemSetInst>(I)    ? "memset"
                       : isa<MemMoveInst>(I) ? "memmove"
                                             : "memcpy",
                       Args, I, I.getType());
  }
  case Intrinsic::expect:
  case Intrinsic::expect_with_probability:
    scalarTy(&I);
    return def(I, useMut(I.getArgOperand(0), 0, hint(I)));
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::uadd_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::umul_with_overflow: {
    // Narrower operands would need extending first.
    PartTy Ty;
    if (!classify(I.getArgOperand(0)->getType(), Ty) || Ty.Size < 4)
      return fail("overflow intrinsic type");
    RegLock R;
    Cond C = compileOverflow(cast<WithOverflowInst>(I), R);
    if (failed())
      return;
    RegLock O = allocGP();
    bool Z = setCC(O, C);
    def(I, std::move(R), false, 0);
    return def(I, std::move(O), Z, 1);
  }
  case Intrinsic::smin:
  case Intrinsic::smax:
  case Intrinsic::umin:
  case Intrinsic::umax:
  case Intrinsic::abs: {
    PartTy Ty = scalarTy(&I);
    auto *MM = dyn_cast<MinMaxIntrinsic>(&I);
    bool Signed = !MM || MM->isSigned();
    RegLock L = useExt(I.getArgOperand(0), Ty, Signed, hint(I)), R;
    if (MM) {
      R = useExt(I.getArgOperand(1), Ty, Signed);
    } else {
      R = allocGP();
      moveImm(R, 0);
      binary64(Instruction::Sub, R, R, L);
    }
    minMax(L, R, MM ? MM->getPredicate() : CmpInst::ICMP_SGT);
    return def(I, std::move(L));
  }
  case Intrinsic::eh_typeid_for: {
    RegLock R = allocGP(hint(I));
    moveImm(R, MF.getTypeIDFor(dyn_cast<GlobalValue>(
                   I.getArgOperand(0)->stripPointerCasts())));
    return def(I, std::move(R), true);
  }
  case Intrinsic::copysign: {
    PartTy Ty = scalarTy(&I);
    if (failed())
      return;
    RegLock Mag = magnitude(I.getArgOperand(0), Ty), Sign = allocGP();
    // Bits above a float do not matter.
    unsigned SignBit = 8 * Ty.Size - 1;
    move(Sign, use(I.getArgOperand(1)));
    shiftRight(Sign, Sign, SignBit);
    addScaled(Mag, Mag, Sign, uint64_t(1) << SignBit);
    RegLock R = alloc(true, hint(I));
    move(R, Mag);
    return def(I, std::move(R));
  }
  case Intrinsic::is_fpclass: {
    PartTy Ty = scalarTy(I.getArgOperand(0));
    auto Mask = FPClassTest(
        cast<ConstantInt>(I.getArgOperand(1))->getZExtValue() & fcAllFlags);
    if (failed())
      return;
    // The magnitudes are ordered: finite, infinity, NaN.
    constexpr FPClassTest NotFinite = fcNan | fcInf;
    auto IsRange = [](FPClassTest M) {
      return M == fcNan || M == fcInf || M == NotFinite;
    };
    bool Inverted = !IsRange(Mask);
    if (Inverted)
      Mask = ~Mask & fcAllFlags;
    if (!IsRange(Mask))
      return fail("floating-point class");
    RegLock R = magnitude(I.getArgOperand(0), Ty);
    int64_t Inf = Ty.Size == 8 ? 0x7ffLL << 52 : 0x7f800000;
    Cond CC = compareImm(R, /*Is64=*/true, Mask == NotFinite ? Inf - 1 : Inf,
                         /*Greater=*/Mask != fcInf);
    bool ZExt = setCC(R, Inverted ? invert(CC) : CC);
    return def(I, std::move(R), ZExt);
  }
  case Intrinsic::trap:
    return emitTrap(/*Debug=*/false);
  case Intrinsic::debugtrap:
    return emitTrap(/*Debug=*/true);
  default:
    return compileTargetIntrinsic(I);
  }
}

DirectCompiler::RegLock DirectCompiler::magnitude(const Value *V, PartTy Ty) {
  RegLock R = allocGP(), Zero = allocGP();
  move(R, use(V));
  moveImm(Zero, 0);
  unsigned Shift = 65 - 8 * Ty.Size;
  addScaled(R, Zero, R, int64_t(1) << Shift);
  shiftRight(R, R, Shift);
  return R;
}

void DirectCompiler::compileTargetIntrinsic(const IntrinsicInst &I) {
  RTLIB::Libcall F32, F64;
  switch (I.getIntrinsicID()) {
#define LIBRARY(ID, NAME)                                                      \
  case Intrinsic::ID:                                                          \
    F32 = RTLIB::NAME##_F32;                                                   \
    F64 = RTLIB::NAME##_F64;                                                   \
    break;
    LIBRARY(ceil, CEIL)
    LIBRARY(cos, COS)
    LIBRARY(exp, EXP)
    LIBRARY(exp2, EXP2)
    LIBRARY(floor, FLOOR)
    LIBRARY(log, LOG)
    LIBRARY(log10, LOG10)
    LIBRARY(log2, LOG2)
    LIBRARY(nearbyint, NEARBYINT)
    LIBRARY(pow, POW)
    LIBRARY(rint, RINT)
    LIBRARY(round, ROUND)
    LIBRARY(roundeven, ROUNDEVEN)
    LIBRARY(sin, SIN)
    LIBRARY(trunc, TRUNC)
#undef LIBRARY
  default:
    return fail("intrinsic " + Intrinsic::getBaseName(I.getIntrinsicID()));
  }
  // SelectionDAG folds these and needs no library.
  if (is_contained({Intrinsic::ceil, Intrinsic::floor, Intrinsic::trunc},
                   I.getIntrinsicID()) &&
      isa<Constant>(I.getArgOperand(0)))
    return fail("rounding of a constant");
  PartTy Ty = scalarTy(&I);
  const char *Name = TLI.getLibcallName(Ty.Size == 8 ? F64 : F32);
  if (!Name)
    return fail("library function");
  SmallVector<const Value *, 2> Args(I.args());
  callLibrary(Name, Args, I, I.getType());
}

void DirectCompiler::compileCondBr(const CondBrInst &I) {
  const BasicBlock &BB = *I.getParent();
  const BasicBlock *T = I.getSuccessor(0), *E = I.getSuccessor(1);
  if (auto *CI = dyn_cast<ConstantInt>(I.getCondition()); CI || T == E) {
    const BasicBlock &Dest = CI && CI->isZero() ? *E : *T;
    edge(BB, Dest);
    return jumpTo(Dest);
  }
  if (hasPhis(*T) || hasPhis(*E))
    reserveForEdges();
  Cond C = branchCondition(I.getCondition());
  if (failed())
    return;
  OnEdge = true;
  // Branch straight to a successor without PHIs, preferably not the next block.
  if (hasPhis(*T) ? !hasPhis(*E) : T == NextBB && !hasPhis(*E)) {
    C = invert(C);
    std::swap(T, E);
  }
  if (!hasPhis(*T)) {
    jumpIf(C, T);
  } else {
    size_t First = jumpIf(invert(C), nullptr), Last = Branches.size();
    edge(BB, *T);
    jump(T);
    bindBranches(First, Last);
  }
  edge(BB, *E);
  jumpTo(*E);
  OnEdge = false;
}

void DirectCompiler::compileSwitch(const SwitchInst &I) {
  const BasicBlock &BB = *I.getParent(), &Default = *I.getDefaultDest();
  PartTy Ty = scalarTy(I.getCondition());
  if (failed())
    return;
  bool Is64 = Ty.Size == 8;
  RegLock R = use(I.getCondition());
  if (Ty.Size < 4)
    zext(R, Ty);
  if (any_of(successors(&BB), [](const BasicBlock *S) { return hasPhis(*S); }))
    reserveForEdges();
  OnEdge = true;
  // Case values as the compare sees them, so that their signed order is the
  // order of the compare.
  using Case = std::pair<int64_t, const BasicBlock *>;
  SmallVector<Case, 16> Cases;
  Cases.reserve(I.getNumCases());
  for (const auto &C : I.cases())
    Cases.emplace_back(Is64 ? C.getCaseValue()->getSExtValue()
                            : int32_t(C.getCaseValue()->getZExtValue()),
                       C.getCaseSuccessor());
  llvm::sort(Cases, less_first());
  // Jumps to the edge code of Default, emitted last.
  SmallVector<size_t, 8> DefaultJumps;
  // Search more than this many cases in halves: a chain of compares runs
  // through half the cases on average.
  constexpr size_t MaxChain = 4;
  auto Search = [&](auto &Self, ArrayRef<Case> Cs) -> void {
    if (Cs.size() > MaxChain) {
      size_t Mid = Cs.size() / 2;
      size_t Upper = jumpIf(
          compareImm(R, Is64, Cs[Mid - 1].first, /*Greater=*/true), nullptr);
      Self(Self, Cs.take_front(Mid));
      size_t J = jump(hasPhis(Default) ? nullptr : &Default);
      if (hasPhis(Default))
        DefaultJumps.push_back(J);
      bindBranches(Upper, Upper + 1);
      return Self(Self, Cs.drop_front(Mid));
    }
    for (auto [V, Succ] : Cs) {
      Cond C = compareImm(R, Is64, V, /*Greater=*/false);
      if (!hasPhis(*Succ)) {
        jumpIf(C, Succ);
        continue;
      }
      size_t Skip = jumpIf(invert(C), nullptr);
      edge(BB, *Succ);
      jump(Succ);
      bindBranches(Skip, Skip + 1);
    }
  };
  Search(Search, Cases);
  for (size_t J : DefaultJumps)
    bindBranches(J, J + 1);
  R.reset();
  edge(BB, Default);
  jumpTo(Default);
  OnEdge = false;
}

static bool isDead(const Instruction &I) {
  // An unused alloca may still hold a debug variable.
  return I.use_empty() && !I.getType()->isVoidTy() && !isa<AllocaInst>(I) &&
         wouldInstructionBeTriviallyDead(&I);
}

void DirectCompiler::compile(const Instruction &I) {
  // Other metadata is either an optimization hint or emitted only under an
  // option that is rejected elsewhere.
  if (I.hasMetadata(LLVMContext::MD_pcsections))
    return fail("instruction metadata");
  if (I.isAtomic())
    return compileAtomic(I);
  switch (I.getOpcode()) {
  case Instruction::Alloca:
    return compileDynamicAlloca(cast<AllocaInst>(I));
  case Instruction::Load:
    return compileLoad(cast<LoadInst>(I));
  case Instruction::Store:
    return compileStore(cast<StoreInst>(I));
  case Instruction::GetElementPtr:
    return compileGEP(cast<GetElementPtrInst>(I));
  case Instruction::ICmp:
  case Instruction::FCmp:
    return compileCmp(cast<CmpInst>(I));
  case Instruction::Select:
    scalarTy(&I);
    return failed() ? void() : compileSelect(cast<SelectInst>(I));
  case Instruction::FNeg:
    scalarTy(&I);
    return failed() ? void() : compileFNeg(cast<UnaryOperator>(I));
  case Instruction::Freeze: {
    ValueTy VT;
    if (!classify(I.getType(), VT))
      return fail("type", *I.getType());
    for (unsigned P = 0; P != VT.NumParts; ++P)
      def(I, useMut(I.getOperand(0), P), false, P);
    return;
  }
  case Instruction::ExtractValue:
    return compileExtractValue(cast<ExtractValueInst>(I));
  case Instruction::InsertValue:
    return compileInsertValue(cast<InsertValueInst>(I));
  case Instruction::Call:
  case Instruction::Invoke:
    return compileCall(cast<CallBase>(I));
  case Instruction::LandingPad:
    return compileLandingPad(cast<LandingPadInst>(I));
  case Instruction::Resume:
    return compileResume(cast<ResumeInst>(I));
  case Instruction::UncondBr: {
    const BasicBlock &Succ = *cast<UncondBrInst>(I).getSuccessor();
    edge(*I.getParent(), Succ);
    // As FastISel, keep a branch that is alone in its block, so that its line
    // has a location.
    return jumpTo(Succ, /*Force=*/&I.getParent()->front() == &I);
  }
  case Instruction::CondBr:
    return compileCondBr(cast<CondBrInst>(I));
  case Instruction::Switch:
    return compileSwitch(cast<SwitchInst>(I));
  case Instruction::Ret:
    return compileRet(cast<ReturnInst>(I));
  case Instruction::Unreachable:
    if (cast<UnreachableInst>(I).shouldLowerToTrap(
            TM.Options.TrapUnreachable, TM.Options.NoTrapAfterNoreturn))
      emitTrap(/*Debug=*/false);
    return;
  default:
    break;
  }
  if (auto *CI = dyn_cast<CastInst>(&I))
    return compileConversion(*CI);
  auto *BO = dyn_cast<BinaryOperator>(&I);
  if (!BO)
    return fail(I.getOpcodeName());
  if (BO->getType()->isIntegerTy(128)) {
    const char *Library = nullptr;
    switch (BO->getOpcode()) {
    case Instruction::UDiv:
      Library = "__udivti3";
      break;
    case Instruction::SDiv:
      Library = "__divti3";
      break;
    case Instruction::URem:
      Library = "__umodti3";
      break;
    case Instruction::SRem:
      Library = "__modti3";
      break;
    default:
      return compileWide(*BO);
    }
    return callLibrary(Library, {BO->getOperand(0), BO->getOperand(1)}, I,
                       I.getType());
  }
  scalarTy(BO);
  if (failed())
    return;
  // A defined i1 shift is by 0.
  if (BO->isShift() && BO->getType()->isIntegerTy(1))
    return def(I, useMut(BO->getOperand(0), 0, hint(I)));
  compileBinary(*BO);
}

//===----------------------------------------------------------------------===//
// Function
//===----------------------------------------------------------------------===//

// IR order without unreachable blocks, except that a block is followed by a
// successor whose only predecessor it is: the target of a br or the normal
// destination of an invoke, or for a conditional branch, if the next block in
// IR order is not a successor, one that does not end in unreachable, such as a
// panic.
void DirectCompiler::computeOrder() {
  // Reachable and not placed yet.
  SmallVector<bool, 32> Unplaced(F.getMaxBlockNumber());
  SmallVector<const BasicBlock *, 32> Worklist{&F.getEntryBlock()};
  Unplaced[F.getEntryBlock().getNumber()] = true;
  while (!Worklist.empty())
    for (const BasicBlock *Succ : successors(Worklist.pop_back_val()))
      if (!Unplaced[Succ->getNumber()]) {
        Unplaced[Succ->getNumber()] = true;
        Worklist.push_back(Succ);
      }
  auto CanFollow = [&](const BasicBlock *BB) {
    return Unplaced[BB->getNumber()] && BB->getSinglePredecessor();
  };
  Function::const_iterator It = F.begin();
  for (const BasicBlock *BB = &*It; BB;) {
    Unplaced[BB->getNumber()] = false;
    Order.push_back(BB);
    while (It != F.end() && !Unplaced[It->getNumber()])
      ++It;
    const BasicBlock *Next = It != F.end() ? &*It : nullptr;
    const Instruction *Term = BB->getTerminator();
    if (auto *Br = dyn_cast<UncondBrInst>(Term)) {
      if (CanFollow(Br->getSuccessor()))
        Next = Br->getSuccessor();
    } else if (auto *II = dyn_cast<InvokeInst>(Term)) {
      if (CanFollow(II->getNormalDest()))
        Next = II->getNormalDest();
    } else if (isa<CondBrInst>(Term) && !is_contained(successors(BB), Next)) {
      for (const BasicBlock *Succ : successors(BB))
        if (CanFollow(Succ) && !isa<UnreachableInst>(Succ->getTerminator())) {
          Next = Succ;
          break;
        }
    }
    BB = Next;
  }
}

// Whether the compare I is emitted where its only user needs the flags.
static bool defersCompare(const CmpInst &I) {
  if (!I.hasOneUse())
    return false;
  auto *U = cast<Instruction>(I.user_back());
  return U->getParent() == I.getParent() &&
         (isa<CondBrInst>(U) ||
          (isa<SelectInst>(U) && U->getOperand(0) == &I &&
           U->getOperand(1) != &I && !U->getType()->isVectorTy()));
}

void DirectCompiler::hintOperands(const Instruction &I) {
  const Signature *S = Sig;
  if (auto *CB = dyn_cast<CallBase>(&I)) {
    if (isa<IntrinsicInst>(CB) || CB->isInlineAsm() ||
        CB->getFunctionType()->isVarArg() ||
        CB->getCallingConv() != CallingConv::C)
      return;
    S = &signature(CB->getFunctionType(), CB->getAttributes(), CallingConv::C);
    for (const ABIPart &P : S->Args)
      if (auto *VI = lookup(CB->getArgOperand(P.Val)); VI && !P.Part)
        VI->Hint = P.Reg;
  } else if (auto *Ret = dyn_cast<ReturnInst>(&I);
             Ret && Ret->getReturnValue()) {
    if (auto *VI = lookup(Ret->getReturnValue()); VI && !S->Rets.empty())
      VI->Hint = S->Rets[0].Reg;
  }
}

// Decide how each value is kept and count its uses. Blocks are laid out in an
// order in which a use can come before the definition, so nothing that a use
// relies on may be decided in the second walk.
void DirectCompiler::analyze() {
  auto CountUse = [&](const Value *V, const BasicBlock *BB) {
    ValInfo *VI = lookup(V);
    if (!VI)
      return;
    if (VI->Uses != MaxUses)
      ++VI->Uses;
    auto *Def = dyn_cast<Instruction>(V);
    if (BB != (Def ? Def->getParent() : &F.getEntryBlock())) {
      VI->Global = true;
      VI->Stored = 3;
    }
  };
  auto IsWide = [&](Type *T) {
    return T->isIntegerTy(128) ||
           (T->isStructTy() && T->getStructNumElements() == 2) ||
           (T->isArrayTy() && T->getArrayNumElements() == 2);
  };
  for (const Argument &A : F.args()) {
    info(&A).TwoParts = IsWide(A.getType());
    if (A.hasByValAttr())
      info(&A).Kind = ValInfo::FrameObject;
    if (A.hasStructRetAttr() && structRetReg() != NoReg)
      SRetArg = &A;
  }
  // The entry block comes first, so allocas are known before any GEP.
  for (const Instruction &I : F.getEntryBlock())
    if (auto *AI = dyn_cast<AllocaInst>(&I);
        AI && AI->isStaticAlloca() && info(AI).Kind == ValInfo::Normal &&
        // An over-aligned object is allocated as a dynamic one.
        AI->getAlign() <= STI.getFrameLowering()->getStackAlign())
      compileAlloca(*AI);

  for (const BasicBlock *BB : Order) {
    for (const Instruction &I : *BB) {
      if (isDead(I))
        continue;
      ValInfo &VI = info(&I);
      if (auto *PN = dyn_cast<PHINode>(&I)) {
        ValueTy VT;
        if (!classify(PN->getType(), VT))
          return fail("phi type", *PN->getType());
        VI.TwoParts = IsWide(PN->getType());
        VI.Global = true;
        VI.Stored = 3;
        for (auto [In, Pred] : zip_equal(PN->incoming_values(), PN->blocks()))
          CountUse(In, Pred);
        continue;
      }
      for (const Value *Op : I.operands())
        CountUse(Op, BB);
      if (isa<ReturnInst>(I) && SRetArg)
        CountUse(SRetArg, BB);
      if (isa<CallBase, ReturnInst>(I))
        hintOperands(I);
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (auto *IA = dyn_cast<InlineAsm>(CB->getCalledOperand()))
          RecordInsts |= !IA->getAsmString().empty();
      if (I.getType()->isVoidTy())
        continue;
      if (isa<AllocaInst>(I) && VI.Kind == ValInfo::Normal) {
        DynamicStack = true;
        // A debug variable needs the slot, and code must not depend on it.
        VI.Global = true;
        VI.Stored = 3;
      }
      VI.TwoParts = IsWide(I.getType());
      if (auto *Cmp = dyn_cast<CmpInst>(&I)) {
        if (defersCompare(*Cmp))
          VI.Kind = ValInfo::Compare;
      } else if (auto *L = dyn_cast<LoadInst>(&I)) {
        // The load must not move past another instruction, and a deferred
        // compare is emitted with its user.
        const Instruction *Next = L->getNextNode();
        PartTy Ty;
        if (L->isSimple() && L->hasOneUse() && L->user_back() == Next &&
            classify(L->getType(), Ty) && !Ty.isOdd() && foldsLoad(*Next, *L) &&
            !(isa<CmpInst>(Next) && defersCompare(cast<CmpInst>(*Next)) &&
              Next->user_back() != Next->getNextNode()))
          VI.Kind = ValInfo::Load;
      } else if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
        if (defersGEP(*GEP))
          VI.Kind = ValInfo::Address;
      }
    }
  }
}

// Whether each user computes the address, usually as its memory operand.
bool DirectCompiler::defersGEP(const GetElementPtrInst &I) {
  int64_t Disp = 0;
  SmallVector<std::pair<const Value *, int64_t>, 2> Vars;
  if (!decompose(cast<GEPOperator>(I), Disp, Vars) || !isInt<31>(Disp))
    return false;
  const Value *Base = I.getPointerOperand();
  if (Vars.empty()) {
    // The address of a frame object or global is available everywhere.
    for (const Value *P = Base;;) {
      if (isDeferred(P, ValInfo::FrameObject))
        return true;
      if (auto *GV = dyn_cast<GlobalValue>(P))
        return isDirectGlobal(*GV);
      if (!isDeferred(P, ValInfo::Address))
        break;
      P = cast<GEPOperator>(P)->getPointerOperand();
    }
    return all_of(I.users(), [&](const User *U) {
      return !isa<PHINode>(U) &&
             cast<Instruction>(U)->getParent() == I.getParent();
    });
  }
  if (Vars.size() != 1 || !I.hasOneUse())
    return false;
  auto *U = cast<Instruction>(I.user_back());
  Type *AccessTy = nullptr;
  if (auto *L = dyn_cast<LoadInst>(U))
    AccessTy = L->getType();
  else if (auto *S = dyn_cast<StoreInst>(U); S && S->getValueOperand() != &I)
    AccessTy = S->getValueOperand()->getType();
  PartTy Ty;
  return AccessTy && U->getParent() == I.getParent() && !U->isAtomic() &&
         classify(AccessTy, Ty) && foldsIndex(Vars[0].second, Disp, Ty.Size);
}

// The guard goes at the frame-pointer end of the frame, followed by the
// objects an overflow is likely to start from, as in the regular pipeline.
void DirectCompiler::layoutStackProtector() {
  if (!F.hasStackProtectorFnAttr())
    return;
  DenseMap<const AllocaInst *, MachineFrameInfo::SSPLayoutKind> Layout;
  if (!SSPLayoutAnalysis::requiresStackProtector(const_cast<Function *>(&F),
                                                 &Layout))
    return;
  LayingOutGuarded = true;
  GuardSlot = allocFrame(8, Align(8));
  // "ssp" singles out only large character arrays, but an overflow of any
  // other object must not get past the guard either.
  for (auto Kind :
       {MachineFrameInfo::SSPLK_LargeArray, MachineFrameInfo::SSPLK_SmallArray,
        MachineFrameInfo::SSPLK_AddrOf})
    for (const Instruction &I : F.getEntryBlock())
      if (auto *AI = dyn_cast<AllocaInst>(&I);
          AI && AI->isStaticAlloca() && Layout.lookup(AI) == Kind)
        compileAlloca(*AI);
  LayingOutGuarded = false;
}

void DirectCompiler::assignArguments() {
  auto Incoming = [&](const ABIPart &P) { return incomingOffset(P.StackOff); };
  for (const ABIPart &P : Sig->Args) {
    ValInfo &VI = Vals[P.Val];
    if (P.ByValSize)
      VI.Slot = Incoming(P);
    else if (VI.Uses && P.Reg != NoReg)
      Used |= bit(P.Reg);
  }
  for (const ABIPart &P : Sig->Args) {
    ValInfo &VI = Vals[P.Val];
    if (P.ByValSize || !VI.Uses)
      continue;
    if (P.Reg == NoReg && !VI.TwoParts) {
      VI.Slot = Incoming(P);
      VI.Stored = 1;
      continue;
    }
    RegLock R = P.Reg == NoReg ? alloc(P.Ty.FP) : RegLock(*this, P.Reg);
    if (P.Reg == NoReg)
      load(R, {8, P.Ty.FP, false}, Addr::frame(Incoming(P)));
    def(*F.getArg(P.Val), std::move(R), false, P.Part);
  }
}

void DirectCompiler::compileBlock(const BasicBlock &BB) {
  BlockOffsets[BB.getNumber()] = offset();
  if (RecordDebug && (!BB.isEHPad() || hasPhis(BB)))
    Events.push_back({offset(), Event::Block, 0, &BB});
  LastLoc = nullptr;
  for (const Instruction &I : BB) {
    if (RecordDebug)
      recordDebugRecords(I);
    if (isa<PHINode>(I) || info(&I).Kind != ValInfo::Normal || isDead(I))
      continue;
    const DILocation *Loc = RecordDebug ? I.getDebugLoc().get() : nullptr;
    size_t Row = Events.size();
    uint32_t Start = offset();
    if (Loc != LastLoc)
      Events.push_back({Start, Event::Row, 0, Loc});
    OperandsConsumed = false;
    compile(I);
    if (failed())
      return;
    if (Loc != LastLoc) {
      if (offset() == Start && Events.size() == Row + 1)
        Events.pop_back();
      else
        LastLoc = Loc;
    }
    if (!OperandsConsumed && !I.isTerminator())
      consumeOperands(I);
  }
  // Only a block that this one is the only way into can rely on registers, and
  // values that are used only here are dead.
  if (!NextBB || NextBB->getSinglePredecessor() != &BB || NextBB->isEHPad())
    return dropRegisters();
  for (uint64_t Regs = Used; Regs; Regs &= Regs - 1)
    if (RegId R = llvm::countr_zero(Regs);
        Owner[R] != NoOwner && !Vals[Owner[R] / 2].Global)
      detach(R);
}

// Code must not depend on debug info, so a record that cannot be described
// from the code as generated is dropped, as FastISel does when it cannot lower
// one.
void DirectCompiler::recordDebugRecords(const Instruction &I) {
  for (const DbgRecord &DR : I.getDbgRecordRange()) {
    if (auto *DLR = dyn_cast<DbgLabelRecord>(&DR)) {
      Events.push_back({offset(), Event::Label, 0, DLR});
      continue;
    }
    auto *DVR = dyn_cast<DbgVariableRecord>(&DR);
    if (!DVR || !DVR->isDbgDeclare() || DVR->isKillLocation() ||
        DVR->hasArgList()) {
      ++NumDroppedDbg;
      continue;
    }
    // A variable lives in a frame object, or behind a pointer that has a slot.
    APInt Off(64, 0);
    const Value *Addr = DVR->getAddress()->stripAndAccumulateConstantOffsets(
        DL, Off, /*AllowNonInbounds=*/true);
    ValInfo *VI = lookup(Addr);
    if (VI && VI->Kind == ValInfo::FrameObject) {
      uint64_t Size =
          divideCeil(DVR->getVariable()->getSizeInBits().value_or(64), 8);
      Variables.push_back({DVR, VI->Slot + Off.getSExtValue(),
                           std::max<uint64_t>(Size, 1), false});
    } else if (VI && Off.isZero() && VI->Slot != NoSlot &&
               (isa<AllocaInst>(Addr) ||
                (isa<Argument>(Addr) && VI->Stored && VI->Uses))) {
      Variables.push_back({DVR, slotFor(*VI), 8, true});
    } else {
      ++NumDroppedDbg;
    }
  }
}

// Turn the code and events into machine instructions. A block begins at each
// landing pad, and with debug info at each IR block, as DwarfDebug relies on
// them.
void DirectCompiler::buildMachineFunction() {
  const TargetInstrInfo &TII = *STI.getInstrInfo();
  SmallVector<MachineBasicBlock *, 8> PadBlocks;
  for (const BasicBlock *BB : Pads) {
    MachineBasicBlock *MBB = MF.CreateMachineBasicBlock(BB);
    MBB->setIsEHPad();
    MF.addLandingPad(MBB);
    PadBlocks.push_back(MBB);
  }
  MachineBasicBlock *MBB = nullptr;
  uint32_t Flag = MachineInstr::NoFlags;
  auto Begin = [&](MachineBasicBlock *New) {
    MF.push_back(New);
    MBB = New;
    Flag = MachineInstr::NoFlags;
  };
  if (!RecordDebug)
    Begin(MF.CreateMachineBasicBlock(&F.getEntryBlock()));
  uint32_t Pos = 0;
  bool MayThrow = false;
  DebugLoc Loc;
  bool AfterAsm = false;
  auto Flush = [&](uint32_t End) {
    // Between inline asm and other inline asm or the end, there may be a label.
    if (End == Pos && !(AfterAsm && TargetLabels.count(End)))
      return;
    AfterAsm = false;
    BuildMI(MBB, Loc, TII.get(TargetOpcode::ENCODED_CODE))
        .addImm(Pos)
        .addImm(End)
        .addImm(MayThrow)
        .setMIFlags(Flag);
    Pos = End;
    MayThrow = false;
  };
  auto EmitLabel = [&](MCSymbol *Sym) {
    BuildMI(MBB, Loc, TII.get(TargetOpcode::EH_LABEL)).addSym(Sym);
  };
  MCSymbol *InvokeBegin = nullptr;
  uint32_t InvokePad = 0;
  for (const Event &E : Events) {
    if (E.Kind == Event::Throw) {
      MayThrow = true;
      continue;
    }
    Flush(E.Offset);
    switch (E.Kind) {
    case Event::Block:
      Begin(MF.CreateMachineBasicBlock(static_cast<const BasicBlock *>(E.Ptr)));
      Loc = DebugLoc();
      break;
    case Event::CFI:
      BuildMI(MBB, Loc, TII.get(TargetOpcode::CFI_INSTRUCTION))
          .addCFIIndex(E.Index)
          .setMIFlag(MachineInstr::FrameSetup);
      break;
    case Event::Row:
      Loc = DebugLoc(static_cast<const DILocation *>(E.Ptr));
      break;
    case Event::Label: {
      auto *DLR = static_cast<const DbgLabelRecord *>(E.Ptr);
      BuildMI(MBB, DLR->getDebugLoc(), TII.get(TargetOpcode::DBG_LABEL))
          .addMetadata(DLR->getLabel());
      break;
    }
    case Event::LandingPad:
      Begin(PadBlocks[E.Index]);
      Loc = DebugLoc();
      EmitLabel(MF.getOrCreateLandingPadInfo(MBB).LandingPadLabel);
      break;
    case Event::Invoke:
      InvokeBegin = Ctx.createTempSymbol();
      InvokePad = E.Index;
      EmitLabel(InvokeBegin);
      MayThrow = true;
      break;
    case Event::InvokeEnd: {
      MCSymbol *InvokeEnd = Ctx.createTempSymbol();
      EmitLabel(InvokeEnd);
      MF.addInvoke(PadBlocks[InvokePad], InvokeBegin, InvokeEnd);
      break;
    }
    case Event::Flag:
      Flag = E.Index;
      break;
    case Event::Asm: {
      auto *MI =
          const_cast<MachineInstr *>(static_cast<const MachineInstr *>(E.Ptr));
      MI->setDebugLoc(Loc);
      MBB->push_back(MI);
      Pos += E.Index;
      AfterAsm = true;
      break;
    }
    case Event::Throw:
      llvm_unreachable("handled above");
    }
  }
  Flush(Code.size());

  MachineFrameInfo &MFI = MF.getFrameInfo();
  MFI.setHasCalls(HasCalls);
  MFI.setAdjustsStack(HasCalls);
  if (DynamicStack)
    MFI.CreateVariableSizedObject(Align(16), nullptr);
  for (const Variable &V : Variables) {
    const DbgVariableRecord &R = *V.Record;
    int FI = MFI.CreateFixedObject(V.Size, fixedObjectOffset(V.Offset),
                                   /*IsImmutable=*/false);
    const DIExpression *Expr = R.getExpression();
    if (V.Indirect)
      Expr = DIExpression::prepend(Expr, DIExpression::DerefBefore);
    MF.setVariableDbgInfo(R.getVariable(), Expr, FI, R.getDebugLoc().get());
  }
  // As PrologEpilogInserter.
  if (Attribute A = F.getFnAttribute("warn-stack-size"); A.isValid()) {
    uint64_t Threshold;
    if (!A.getValueAsString().getAsInteger(10, Threshold) &&
        MFI.getStackSize() > Threshold)
      F.getContext().diagnose(DiagnosticInfoStackSize(F, MFI.getStackSize(),
                                                      Threshold, DS_Warning));
  }
  Encoded.Labels.assign(TargetLabels.begin(), TargetLabels.end());
  MF.getProperties().setNoVRegs().setNoPHIs().resetIsSSA();
  MF.setEncodedCode(&Encoded);
}

DirectCompiler::DirectCompiler(MachineFunction &MF, ModuleState &G,
                               ArrayRef<RegId> GPOrder, ArrayRef<RegId> FPOrder)
    : MF(MF), F(MF.getFunction()), TM(MF.getTarget()), STI(MF.getSubtarget()),
      TLI(*STI.getTargetLowering()), TRI(*STI.getRegisterInfo()),
      MII(*TM.getMCInstrInfo()), DL(F.getDataLayout()), Ctx(MF.getContext()),
      G(G), Code(G.Encoded.Code), Fixups(G.Encoded.Fixups), Encoded(G.Encoded),
      RecordInsts(G.Text), GPOrder(GPOrder), FPOrder(FPOrder),
      NumArgs(F.arg_size()) {
  Encoded.clear();
  llvm::fill(Owner, uint32_t(NoOwner));
}

DirectCompiler::~DirectCompiler() = default;

bool DirectCompiler::run() {
  if (!checkFunction())
    return false;
  // The AsmPrinter emits labels for address-taken blocks, even unreachable
  // ones.
  for (const BasicBlock &BB : F)
    if (BB.hasAddressTaken())
      fail("address-taken block");
  const DISubprogram *SP = F.getSubprogram();
  RecordDebug =
      SP && SP->getUnit()->getEmissionKind() != DICompileUnit::NoDebug;
  Vals.resize(NumArgs + F.getMaxInstructionNumber());
  Sig = &signature(F.getFunctionType(), F.getAttributes(), CallingConv::C);
  if (Sig->Unsupported)
    fail(Twine("function ") + Sig->Unsupported);
  if (F.hasPersonalityFn())
    for (unsigned P = 0; P != 2; ++P)
      ExceptionRegs[P] =
          regId(P ? TLI.getExceptionSelectorRegister(
                        ExceptionHandling::DwarfCFI, F.getPersonalityFn())
                  : TLI.getExceptionPointerRegister(ExceptionHandling::DwarfCFI,
                                                    F.getPersonalityFn()));
  if (failed())
    return false;
  computeOrder();
  layoutStackProtector();
  analyze();
  if (failed())
    return false;
  BlockOffsets.assign(F.getMaxBlockNumber(), 0);
  NextBB = Order[0];
  if (RecordDebug)
    Events.push_back({0, Event::Block, 0, Order[0]});
  Events.push_back({0, Event::Flag, MachineInstr::FrameSetup});
  prologue();
  assignArguments();
  Events.push_back({offset(), Event::Flag, MachineInstr::NoFlags});
  for (unsigned Idx = 0; Idx != Order.size() && !failed(); ++Idx) {
    NextBB = Idx + 1 != Order.size() ? Order[Idx + 1] : nullptr;
    compileBlock(*Order[Idx]);
  }
  if (!failed())
    finish();
  if (failed())
    return false;
  buildMachineFunction();
  return true;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

DirectCodeGen::DirectCodeGen(char &ID, TargetMachine &TM,
                             const DirectCodeGenOptions &Opts,
                             AnalysisID AsmPrinterID)
    : MachineFunctionPass(ID), TM(TM), Opts(Opts), AsmPrinterID(AsmPrinterID) {}

DirectCodeGen::~DirectCodeGen() = default;

void DirectCodeGen::getAnalysisUsage(AnalysisUsage &AU) const {
  AU.setPreservesAll();
  MachineFunctionPass::getAnalysisUsage(AU);
}

bool DirectCodeGen::doInitialization(Module &M) {
  G = DirectCompiler::ModuleState();
  ModuleVerdict.reset();
  return false;
}

// Skipping to the AsmPrinter requires it to be in the same pass manager.
static AsmPrinter *findAsmPrinter(PMDataManager &PM, AnalysisID ID) {
  if (PM.getPassManagerType() != PMT_FunctionPassManager)
    return nullptr;
  auto &FPM = static_cast<FPPassManager &>(PM);
  for (unsigned I = 0, E = FPM.getNumContainedPasses(); I != E; ++I)
    if (FunctionPass *P = FPM.getContainedPass(I); P->getPassID() == ID)
      return static_cast<AsmPrinter *>(P);
  return nullptr;
}

constexpr StringRef KnownModuleFlags[] = {"wchar_size",
                                          "PIC Level",
                                          "PIE Level",
                                          "uwtable",
                                          "frame-pointer",
                                          "Debug Info Version",
                                          "Dwarf Version",
                                          "DWARF64",
                                          "CodeView",
                                          "CodeViewGHash",
                                          "Code Model",
                                          "MaxTLSAlign",
                                          "RtLibUseGOT",
                                          "direct-access-external-data",
                                          "openmp",
                                          "ThinLTO",
                                          "EnableSplitLTOUnit",
                                          "min_enum_size",
                                          "SemanticInterposition",
                                          "debug-info-assignment-tracking",
                                          "long-double-type",
                                          "debugger-tuning",
                                          "EnableValueProfiling",
                                          "MemProfProfileFilename",
                                          "probe-stack"};

const char *DirectCodeGen::checkModule(const Module &M) {
  G.Pass = this;
  G.AP = findAsmPrinter(getResolver()->getPMDataManager(), AsmPrinterID);
  if (!G.AP)
    return "no AsmPrinter in the function pass manager";
  G.Text = !G.AP->OutStreamer->isObj();
  G.Emitter.reset(TM.getTarget().createMCCodeEmitter(*TM.getMCInstrInfo(),
                                                     G.AP->OutContext));
  const TargetOptions &O = TM.Options;
  if (O.EmitCallSiteInfo || O.EmitCallGraphSection || O.BBAddrMap ||
      O.BBSections != BasicBlockSection::None ||
      O.FunctionSplitting == FunctionSplittingMode::All ||
      O.ForceDwarfFrameSection || O.MCOptions.EmitSFrameUnwind)
    return "target option";
  if (const char *Reason = unsupportedModule(M))
    return Reason;
  if (EnableFSDiscriminator)
    return "codegen option";
  // Pre-encoded bytes bypass branch-alignment padding. Text and object output
  // must take the same decisions, so the backend is not the one of the
  // streamer, which only an object streamer has.
  std::unique_ptr<MCAsmBackend> MAB(TM.getTarget().createMCAsmBackend(
      TM.getMCSubtargetInfo(), TM.getMCRegisterInfo(), O.MCOptions));
  if (MAB && MAB->allowAutoPadding())
    return "branch alignment padding";
  if (M.getContext().getMainRemarkStreamer() ||
      M.getContext().getDiagHandlerPtr()->isAnyRemarkEnabled())
    return "remarks";
  if (M.getNamedMetadata(PseudoProbeDescMetadataName))
    return "pseudo probes";
  SmallVector<Module::ModuleFlagEntry, 8> Flags;
  M.getModuleFlagsMetadata(Flags);
  for (const Module::ModuleFlagEntry &Flag : Flags) {
    StringRef Key = Flag.Key->getString();
    // "nosanitize_*" marks a module a sanitizer has instrumented.
    if (!is_contained(KnownModuleFlags, Key) &&
        !Key.starts_with("nosanitize_") && !isHandledModuleFlag(Flag))
      return "module flag";
  }
  return nullptr;
}

bool DirectCodeGen::runOnMachineFunction(MachineFunction &MF) {
  bool Report = Opts.Report || Opts.Abort;
  if (!ModuleVerdict) {
    ModuleVerdict = checkModule(*MF.getFunction().getParent());
    if (*ModuleVerdict && Report)
      errs() << "direct-codegen: module not supported: " << *ModuleVerdict
             << '\n';
  }
  if (*ModuleVerdict || NumCompiled >= Opts.Limit)
    return false;
  std::string Reason;
  if (const char *R = unsupportedSubtarget(MF)) {
    Reason = R;
  } else {
    std::unique_ptr<DirectCompiler> C = createCompiler(MF, G);
    if (C->run()) {
      ++NumFunctions;
      ++NumCompiled;
      static_cast<FPPassManager &>(getResolver()->getPMDataManager())
          .skipPassesUntil(AsmPrinterID);
      return true;
    }
    Reason = std::move(C->FailReason);
    MF.reset();
    MF.initTargetMachineFunctionInfo(MF.getSubtarget());
  }
  ++NumFallback;
  if (Report)
    errs() << "direct-codegen: " << MF.getName() << ": " << Reason << '\n';
  if (Opts.Abort)
    reportFatalUsageError("direct code generation failed");
  return false;
}
