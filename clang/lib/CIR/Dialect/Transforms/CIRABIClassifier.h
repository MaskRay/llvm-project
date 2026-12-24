//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The ABI classification of a CIR signature, and CIRABIClassifier, the
// interface CallConvLowering obtains one through.
//
// CIRABIClassifier is the producer half of CIR's calling-convention lowering.
// The consumer half is CIRABIRewriteContext, which turns a classification into
// IR and needs to know nothing about where it came from.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_DIALECT_TRANSFORMS_CIRABICLASSIFIER_H
#define CLANG_LIB_CIR_DIALECT_TRANSFORMS_CIRABICLASSIFIER_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/DataLayout.h"
#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/IR/CallingConv.h"

#include <memory>

namespace cir {

// How a single argument or return value is passed.
enum class ArgKind : uint8_t {
  // Directly in registers, possibly coerced to a different type.
  Direct,

  // Like Direct, but with a sign/zero extension attribute.
  Extend,

  // Indirectly via a pointer (sret for returns, byval for args).
  Indirect,

  // A pointer to the caller's object with no copy implied (byref).  The callee
  // must not write through it.  Arguments only.
  IndirectAliased,

  // Not at all (void return, empty struct).
  Ignore,

  // As the constituent scalar fields of an aggregate.
  Expand,
};

// Describes how a single argument or return value is passed after ABI
// lowering.
class ArgClassification {
  ArgKind kind = ArgKind::Direct;
  Type coercedType;
  llvm::Align indirectAlign = llvm::Align(1);
  bool signExtend = false;
  bool conservative = false;
  bool canFlatten = true;
  bool byVal = false;
  bool inReg = false;
  bool sretAfterThis = false;
  unsigned indirectAddrSpace = 0;
  unsigned directOffset = 0;
  llvm::MaybeAlign directAlign;
  unsigned neededIntRegs = 0;
  unsigned neededSseRegs = 0;

public:
  ArgClassification() = default;

  ArgKind getKind() const { return kind; }

  // For Direct and Extend: the ABI-coerced type, if different from the
  // original.  Null means use the original type.
  Type getCoercedType() const {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend) &&
           "coercedType is valid only for Direct and Extend");
    return coercedType;
  }
  void setCoercedType(Type type) {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend) &&
           "coercedType is valid only for Direct and Extend");
    assert((!directOffset || type) &&
           "a direct offset needs a coerced type to read at it");
    coercedType = type;
  }

  // For Indirect and IndirectAliased: alignment of the pointed-to object.
  llvm::Align getIndirectAlign() const {
    assert((kind == ArgKind::Indirect || kind == ArgKind::IndirectAliased) &&
           "indirectAlign is valid only for Indirect and IndirectAliased");
    return indirectAlign;
  }

  // For Extend: whether to sign-extend (true) or zero-extend (false).
  bool isSignExtend() const {
    assert(kind == ArgKind::Extend && "signExtend is valid only for Extend");
    return signExtend;
  }

  // For Extend: Whether the extension is conservative, i.e. the sender
  // extends, but the receiver does not assume the extension. Currently only
  // supported for arguments, i.e. caller extends, but callee does not assume
  // extension.
  bool isConservative() const {
    assert(kind == ArgKind::Extend && "conservative is valid only for Extend");
    return conservative;
  }

  // For Direct: whether a struct or tuple coercion can be flattened into
  // individual register-width arguments.
  bool getCanFlatten() const {
    assert(kind == ArgKind::Direct && "canFlatten is valid only for Direct");
    return canFlatten;
  }
  void setCanFlatten(bool flatten) {
    assert(kind == ArgKind::Direct && "canFlatten is valid only for Direct");
    canFlatten = flatten;
  }

  // For Indirect: whether the callee gets ownership (byval).
  bool isByVal() const {
    assert(kind == ArgKind::Indirect && "byVal is valid only for Indirect");
    return byVal;
  }

  // For Direct, Extend, and Indirect: whether the value carries the inreg
  // attribute.
  bool isInReg() const {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend ||
            kind == ArgKind::Indirect) &&
           "inReg is valid only for Direct, Extend, and Indirect");
    return inReg;
  }
  void setInReg(bool value) {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend ||
            kind == ArgKind::Indirect) &&
           "inReg is valid only for Direct, Extend, and Indirect");
    inReg = value;
  }

  // For Indirect returns: whether the sret parameter follows the 'this'
  // pointer.
  bool isSRetAfterThis() const {
    assert(kind == ArgKind::Indirect &&
           "sretAfterThis is valid only for Indirect");
    return sretAfterThis;
  }
  void setSRetAfterThis(bool value) {
    assert(kind == ArgKind::Indirect &&
           "sretAfterThis is valid only for Indirect");
    sretAfterThis = value;
  }

  // For Indirect and IndirectAliased: target address space of the pointer
  // passed in place of the value.  Zero is the default address space.
  unsigned getIndirectAddrSpace() const {
    assert((kind == ArgKind::Indirect || kind == ArgKind::IndirectAliased) &&
           "indirectAddrSpace is valid only for Indirect and IndirectAliased");
    return indirectAddrSpace;
  }

  // For Direct and Extend: the byte offset within the original aggregate
  // at which the coerced value lives.  Non-zero when the low eightbyte is
  // NO_CLASS and the value is carried in a later eightbyte (x86-64 SysV).
  unsigned getDirectOffset() const {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend) &&
           "directOffset is valid only for Direct and Extend");
    return directOffset;
  }

  // For Direct and Extend: the alignment of the argument's stack slot when
  // the value is passed in memory, if the ABI sets one apart from the type's.
  llvm::MaybeAlign getDirectAlign() const {
    assert((kind == ArgKind::Direct || kind == ArgKind::Extend) &&
           "directAlign is valid only for Direct and Extend");
    return directAlign;
  }

  // How many integer and vector argument registers the value occupies.  Both
  // zero means it travels in memory, which is also what a target whose
  // classifier does not record the demand reports.
  unsigned getNeededIntRegs() const { return neededIntRegs; }
  unsigned getNeededSseRegs() const { return neededSseRegs; }
  void setNeededRegs(unsigned intRegs, unsigned sseRegs) {
    neededIntRegs = intRegs;
    neededSseRegs = sseRegs;
  }

  // Whether the value passes unchanged, so a rewriter can leave it alone.
  // Only an uncoerced Direct with no stack-slot alignment, no inreg flag, and
  // no sretAfterThis flag qualifies.
  bool isPassThrough() const {
    return kind == ArgKind::Direct && !coercedType && !directAlign && !inReg &&
           !sretAfterThis;
  }

  // Whether two classifications describe the same wire format.  Every field
  // participates, so a field added above must be added here as well.
  bool operator==(const ArgClassification &other) const {
    return kind == other.kind && coercedType == other.coercedType &&
           indirectAlign == other.indirectAlign &&
           signExtend == other.signExtend &&
           conservative == other.conservative &&
           canFlatten == other.canFlatten && byVal == other.byVal &&
           inReg == other.inReg && sretAfterThis == other.sretAfterThis &&
           indirectAddrSpace == other.indirectAddrSpace &&
           directOffset == other.directOffset &&
           directAlign == other.directAlign &&
           neededIntRegs == other.neededIntRegs &&
           neededSseRegs == other.neededSseRegs;
  }

  static ArgClassification getDirect() {
    return getDirect(/*coerced=*/{}, /*offset=*/0);
  }

  static ArgClassification getDirect(Type coerced, unsigned offset,
                                     llvm::MaybeAlign align = std::nullopt) {
    // isPassThrough ignores directOffset, so an offset with no coerced
    // type to read at it would be silently ignored.
    assert((!offset || coerced) &&
           "a direct offset needs a coerced type to read at it");
    ArgClassification c;
    c.kind = ArgKind::Direct;
    c.coercedType = coerced;
    c.directOffset = offset;
    c.directAlign = align;
    return c;
  }

  static ArgClassification getIgnore() {
    ArgClassification c;
    c.kind = ArgKind::Ignore;
    return c;
  }

  static ArgClassification getExpand() {
    ArgClassification c;
    c.kind = ArgKind::Expand;
    return c;
  }

  static ArgClassification getIndirect(llvm::Align align, bool byVal,
                                       unsigned addrSpace) {
    ArgClassification c;
    c.kind = ArgKind::Indirect;
    c.indirectAlign = align;
    c.byVal = byVal;
    c.indirectAddrSpace = addrSpace;
    return c;
  }

  static ArgClassification getIndirectAliased(llvm::Align align,
                                              unsigned addrSpace) {
    ArgClassification c;
    c.kind = ArgKind::IndirectAliased;
    c.indirectAlign = align;
    c.indirectAddrSpace = addrSpace;
    return c;
  }

  static ArgClassification getExtend(Type coerced, bool signExt,
                                     bool conservative = false) {
    ArgClassification c;
    c.kind = ArgKind::Extend;
    c.coercedType = coerced;
    c.signExtend = signExt;
    c.conservative = conservative;
    return c;
  }
};

// The classification of a function's return type and all its arguments.
struct FunctionClassification {
  ArgClassification returnInfo;
  SmallVector<ArgClassification> argInfos;

  // Whether the classified return type was the source language's void.
  //
  // A return the ABI drops, such as an empty record, classifies as Ignore
  // too, but has to be rewritten to void.  returnInfo alone cannot tell them
  // apart.
  bool returnsVoid = false;

  // Whether any value in the signature is passed differently from how it is
  // written, so a rewriter has work to do.
  bool needsRewrite() const {
    if (!returnsVoid && !returnInfo.isPassThrough())
      return true;
    return !llvm::all_of(argInfos, [](const ArgClassification &ac) {
      return ac.isPassThrough();
    });
  }
};

// The target-specific settings a classifier needs beyond what it can read
// from the module.  Every field names the target it belongs to, because a
// classifier for one target ignores the others' settings.
struct ABIClassifierOptions {
  // TODO: Make this class target-independent.

  // The AVX level the x86_64 classifier sizes a native vector at.
  llvm::abi::X86AVXABILevel x86AvxAbiLevel = llvm::abi::X86AVXABILevel::None;

  // Whether a function's own recorded target features may raise its x86_64
  // AVX level above x86AvxAbiLevel.
  bool allowsX86TargetAttrAvx = true;

  // The x86_64 flags whose value depends on the target and the requested ABI
  // compatibility version.
  llvm::abi::X86ABICompatInfo x86AbiCompat;
};

// Produces the classification CallConvLowering rewrites a signature from.
//
// A subclass supplies one target's rules, or one of the two test drivers that
// stand in for a target.  The pass holds a single instance for the whole
// module.  Each method returns failure after emitting an error on the
// operation it was given, including for an operation the subclass does not
// support yet.
class CIRABIClassifier {
public:
  virtual ~CIRABIClassifier() = default;

  // Classify \p func's declared signature.
  virtual FailureOr<FunctionClassification> classifyFunction(FuncOp func) = 0;

  // Classify a direct call to the variadic function \p callee that passes
  // arguments through the ellipsis.  The classification covers every operand
  // of \p call, and classifies the declared parameters the same way as
  // classifyFunction(callee).
  virtual FailureOr<FunctionClassification>
  classifyVariadicCall(CIRCallOpInterface call, FuncOp callee) = 0;

  // Classify \p call, whose callee is resolved at run time, from the
  // signature its callee pointer points to.
  virtual FailureOr<FunctionClassification>
  classifyIndirectCall(CIRCallOpInterface call) = 0;

  // Classify the type fetched by \p vaArg as an unnamed argument with a full
  // register budget.
  virtual FailureOr<ArgClassification> classifyVAArg(VAArgOp vaArg) = 0;
};

// Classifies through the LLVM ABI Lowering Library.  The signature's CIR types
// are mapped to llvm::abi types, the target's TargetInfo classifies them, and
// each llvm::abi::ArgInfo is converted to an ArgClassification.
//
// A subclass supplies the TargetInfo and classifies `cir.va_arg`, whose
// expansion is specific to each target.
class CIRABIClassifierCommon : public CIRABIClassifier {
public:
  FailureOr<FunctionClassification> classifyFunction(FuncOp func) override;

  // The call is classified at the callee's features, not the caller's,
  // because the pass rewrites the definition and its call sites from one
  // classification.  Classic instead arranges every call site from the
  // caller and reports a caller whose features disagree with its callee in
  // checkFunctionCallABI, which has no equivalent here yet.
  FailureOr<FunctionClassification>
  classifyVariadicCall(CIRCallOpInterface call, FuncOp callee) override;

  // A callee resolved at run time carries no features of its own, so the
  // call is classified at the features of the function containing it, which
  // is the declaration classic arranges every call site from.  A call that
  // passes arguments through an ellipsis is classified from its own
  // operands, as a direct one is.
  FailureOr<FunctionClassification>
  classifyIndirectCall(CIRCallOpInterface call) override;

protected:
  CIRABIClassifierCommon(const DataLayout &dl, Module modOp)
      : dl(dl), modOp(modOp) {}

  // The library classifier for a function whose recorded target features
  // may refine the ABI rules.
  virtual const llvm::abi::TargetInfo &getTargetInfo(FuncOp featureSource) = 0;

  // Whether the target's classifier has the SSEUP register class.
  virtual bool hasSseUpClass() const { return false; }

  // Whether the target has scalable vector types.
  virtual bool targetSupportsScalableVectors() const { return false; }

  // Classify \p ty, the type fetched by a `cir.va_arg`, as an unnamed
  // argument with every argument register free.
  FailureOr<ArgClassification>
  classifyVarArgType(Type ty, const llvm::abi::TargetInfo &targetInfo,
                     llvm::function_ref<InFlightDiagnostic()> emitError);

  const DataLayout &dl;
  Module modOp;
  llvm::BumpPtrAllocator typeAllocator;
  llvm::abi::TypeBuilder typeBuilder{typeAllocator};

private:
  // Map a CIR type to an llvm::abi::Type.  classifySignature pre-filters the
  // signature, so only the types isSupportedType accepts can reach this.
  const llvm::abi::Type *mapType(Type type);
  const llvm::abi::Type *mapRecordType(RecordType recTy);

  // Classify a signature returning \p retCIR and taking \p inputs, whose
  // first \p required entries are declared parameters, under \p callConv.
  FailureOr<FunctionClassification> classifySignature(
      Type retCIR, TypeRange inputs, llvm::abi::RequiredArgs required,
      const llvm::abi::TargetInfo &targetInfo, llvm::CallingConv::ID callConv,
      llvm::function_ref<InFlightDiagnostic()> emitError);

  // Classify \p call, which passes more operands than \p calleeTy declares,
  // from the call's operands.
  FailureOr<FunctionClassification>
  classifyVariadicCall(CIRCallOpInterface call, FuncType calleeTy,
                       const llvm::abi::TargetInfo &targetInfo,
                       llvm::CallingConv::ID callConv);
};

// The test ABI target's classifier, whose predictable rules approximate x86_64
// SysV.
std::unique_ptr<CIRABIClassifier>
createTestTargetABIClassifier(const DataLayout &dl);

// A classifier that reads each function's classification from the
// DictionaryAttr named \p attrName.
std::unique_ptr<CIRABIClassifier>
createInjectedABIClassifier(llvm::StringRef attrName);

// The x86_64 System V classifier.
std::unique_ptr<CIRABIClassifier>
createX86_64ABIClassifier(const DataLayout &dl, Module modOp,
                          const ABIClassifierOptions &options);

// The AMDGPU classifier.
std::unique_ptr<CIRABIClassifier>
createAMDGPUABIClassifier(const DataLayout &dl, Module modOp);

// The SPIR-V classifier.
std::unique_ptr<CIRABIClassifier> createSPIRVABIClassifier(const DataLayout &dl,
                                                           Module modOp);

// The AArch64 options used by the classifier.  The ABI variant, endianness,
// data model, and source language come from \p modOp's attributes.
llvm::abi::AArch64ABIOptions getAArch64ABIOptions(Module modOp);

// The AArch64 classifier, covering AAPCS64 and DarwinPCS, which classifies
// with \p opts.
std::unique_ptr<CIRABIClassifier>
createAArch64ABIClassifier(const DataLayout &dl, Module modOp,
                           const llvm::abi::AArch64ABIOptions &opts);

} // namespace cir

#endif // CLANG_LIB_CIR_DIALECT_TRANSFORMS_CIRABICLASSIFIER_H
