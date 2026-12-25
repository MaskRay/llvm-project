//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SSABuilder.h"
#include "CodeGenModule.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace CodeGen;

namespace {
/// Finds the local variables that are only loaded and stored as a whole. A
/// variable is a candidate from its declaration until a use needs its address.
class CandidateFinder {
public:
  CandidateFinder(CodeGenModule &CGM, SSABuilder &SSA,
                  llvm::DenseMap<const VarDecl *, unsigned> &Vars)
      : CGM(CGM), Ctx(CGM.getContext()), SSA(SSA), Vars(Vars) {}

  /// Return false if the function is unsupported.
  bool run(const FunctionDecl &FD, const Stmt *Body);

private:
  /// How the emission of the parent uses a glvalue.
  enum Use {
    // Needs an address.
    Address,
    // Forms an LValue and then loads from it, stores to it, or ignores it.
    Access,
    // Converts to a prvalue. This includes the arms of a conditional operator,
    // for which Access forms an address.
    Load,
  };

  void visit(const Stmt *S, Use U);
  void visitChildren(const Stmt *S, Use U) {
    for (const Stmt *Child : S->children())
      visit(Child, U);
  }
  void visitDecl(const Decl *D);
  void visitVarDecl(const VarDecl *VD);
  void visitType(QualType Ty);
  bool isEligible(const VarDecl *VD) const;
  bool isEligibleType(QualType Ty) const;

  CodeGenModule &CGM;
  ASTContext &Ctx;
  SSABuilder &SSA;
  llvm::DenseMap<const VarDecl *, unsigned> &Vars;
  // An OpaqueValueExpr is emitted once, but is referenced several times.
  llvm::SmallPtrSet<const OpaqueValueExpr *, 8> VisitedOpaqueValues;
  // The variable whose initializer is being visited.
  const VarDecl *InitializedVar = nullptr;
  bool Unsupported = false;
};
} // namespace

bool CandidateFinder::isEligibleType(QualType Ty) const {
  if (Ty->isReferenceType())
    return true;
  if (Ty.isVolatileQualified() || Ty.getObjCLifetime() ||
      Ty.getPointerAuth().isPresent() || Ty.hasAddressSpace())
    return false;
  const Type *T = Ty.getCanonicalType().getTypePtr();
  switch (T->getTypeClass()) {
  case Type::Builtin:
    return T->isArithmeticType() || T->isNullPtrType();
  case Type::Enum:
  case Type::BitInt:
  case Type::Pointer:
  case Type::BlockPointer:
  case Type::ObjCObjectPointer:
    return true;
  case Type::MemberPointer:
    // Other member pointers may be aggregates, which SROA would split.
    return T->isMemberDataPointerType() &&
           CGM.getTarget().getCXXABI().isItaniumFamily();
  case Type::Vector:
  case Type::ExtVector: {
    const auto *VT = cast<VectorType>(T);
    return !VT->getElementType()->isBooleanType() &&
           (VT->getVectorKind() == VectorKind::Generic ||
            VT->getVectorKind() == VectorKind::Neon ||
            VT->getVectorKind() == VectorKind::NeonPoly);
  }
  default:
    return false;
  }
}

bool CandidateFinder::isEligible(const VarDecl *VD) const {
  if (!VD->hasLocalStorage() || VD->isExceptionVariable() ||
      VD->isNRVOVariable() || VD->isEscapingByref() ||
      !isEligibleType(VD->getType()))
    return false;
  // The bindings refer to parts of the decomposed object.
  if (isa<DecompositionDecl>(VD) && !VD->getType()->isReferenceType())
    return false;
  if (VD->hasAttrs() &&
      (VD->hasAttr<AnnotateAttr>() || VD->hasAttr<CleanupAttr>() ||
       VD->hasAttr<AsmLabelAttr>() || VD->hasAttr<BlocksAttr>()))
    return false;
  return true;
}

void CandidateFinder::visitType(QualType Ty) {
  // Mirror CodeGenFunction::EmitVariablyModifiedType.
  while (Ty->isVariablyModifiedType()) {
    const Type *T = Ty.getTypePtr();
    if (const auto *ET = dyn_cast<TypeOfExprType>(T))
      return visit(ET->getUnderlyingExpr(), Access);
    if (const auto *AT = dyn_cast<ArrayType>(T)) {
      if (const auto *VAT = dyn_cast<VariableArrayType>(AT))
        visit(VAT->getSizeExpr(), Address);
      Ty = AT->getElementType();
    } else if (const auto *PT = dyn_cast<PointerType>(T)) {
      Ty = PT->getPointeeType();
    } else if (const auto *RT = dyn_cast<ReferenceType>(T)) {
      Ty = RT->getPointeeType();
    } else if (const auto *BT = dyn_cast<BlockPointerType>(T)) {
      Ty = BT->getPointeeType();
    } else if (const auto *MT = dyn_cast<MemberPointerType>(T)) {
      Ty = MT->getPointeeType();
    } else if (const auto *FT = dyn_cast<FunctionType>(T)) {
      Ty = FT->getReturnType();
    } else if (const auto *DT = dyn_cast<AdjustedType>(T)) {
      visitType(DT->getOriginalType());
      Ty = DT->getAdjustedType();
    } else {
      QualType Desugared = Ty.getSingleStepDesugaredType(Ctx);
      if (Desugared == Ty)
        return;
      Ty = Desugared;
    }
  }
}

void CandidateFinder::visitVarDecl(const VarDecl *VD) {
  visitType(VD->getType());
  if (isEligible(VD))
    SSA.addCandidate(VD);
  if (const Expr *Init = VD->getInit()) {
    llvm::SaveAndRestore Save(InitializedVar, VD);
    visit(Init, Address);
  } else if (CGM.getLangOpts().getTrivialAutoVarInit() !=
             LangOptions::TrivialAutoVarInitKind::Uninitialized) {
    Vars.erase(VD);
  }
}

void CandidateFinder::visitDecl(const Decl *D) {
  if (const auto *VD = dyn_cast<VarDecl>(D))
    visitVarDecl(VD);
  else if (const auto *TD = dyn_cast<TypedefNameDecl>(D))
    visitType(TD->getUnderlyingType());
  else if (const auto *ESD = dyn_cast<CXXExpansionStmtDecl>(D))
    visit(ESD->getInstantiations(), Access);
}

void CandidateFinder::visit(const Stmt *S, Use U) {
  if (!S || Unsupported)
    return;

  switch (S->getStmtClass()) {
  // Statements whose expression operands are ignored or are prvalues.
  case Stmt::CompoundStmtClass:
  case Stmt::IfStmtClass:
  case Stmt::WhileStmtClass:
  case Stmt::DoStmtClass:
  case Stmt::ForStmtClass:
  case Stmt::SwitchStmtClass:
  case Stmt::CaseStmtClass:
  case Stmt::DefaultStmtClass:
  case Stmt::LabelStmtClass:
  case Stmt::CXXForRangeStmtClass:
  case Stmt::CXXTryStmtClass:
    return visitChildren(S, Access);
  case Stmt::AttributedStmtClass:
    for (const Attr *A : cast<AttributedStmt>(S)->getAttrs())
      if (const auto *AA = dyn_cast<CXXAssumeAttr>(A))
        visit(AA->getAssumption(), Address);
    return visitChildren(S, Access);
  case Stmt::DeclStmtClass:
    for (const Decl *D : cast<DeclStmt>(S)->decls())
      visitDecl(D);
    return;
  case Stmt::CXXCatchStmtClass:
    // The exception variable is emitted by the C++ ABI.
    return visit(cast<CXXCatchStmt>(S)->getHandlerBlock(), Access);

  case Stmt::MSAsmStmtClass:
  case Stmt::SEHTryStmtClass:
  case Stmt::CapturedStmtClass:
  case Stmt::CoroutineBodyStmtClass:
  case Stmt::DeferStmtClass:
  case Stmt::ObjCAtTryStmtClass:
  case Stmt::ObjCForCollectionStmtClass:
  case Stmt::SYCLKernelCallStmtClass:
    Unsupported = true;
    return;
  default:
    break;
  }

  const auto *E = dyn_cast<Expr>(S);
  if (!E)
    return visitChildren(S, Address);

  switch (E->getStmtClass()) {
  case Stmt::DeclRefExprClass:
    if (const auto *VD = dyn_cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl())) {
      // A reference is loaded whatever the use of its referent is.
      bool NeedsAddress = U == Address && !VD->getType()->isReferenceType();
      // -ftrivial-auto-var-init initializes a variable that is used in its own
      // initializer.
      if (VD == InitializedVar &&
          CGM.getLangOpts().getTrivialAutoVarInit() !=
              LangOptions::TrivialAutoVarInitKind::Uninitialized)
        NeedsAddress = true;
      if (NeedsAddress)
        Vars.erase(VD);
    }
    return;

  // Expressions that forward an operand.
  case Stmt::ParenExprClass:
    return visit(cast<ParenExpr>(E)->getSubExpr(), U);
  case Stmt::ConstantExprClass:
  case Stmt::ExprWithCleanupsClass:
    return visit(cast<FullExpr>(E)->getSubExpr(), U);
  case Stmt::SubstNonTypeTemplateParmExprClass:
    return visit(cast<SubstNonTypeTemplateParmExpr>(E)->getReplacement(), U);
  case Stmt::GenericSelectionExprClass:
    return visit(cast<GenericSelectionExpr>(E)->getResultExpr(), U);
  case Stmt::ChooseExprClass:
    return visit(cast<ChooseExpr>(E)->getChosenSubExpr(), U);

  case Stmt::ImplicitCastExprClass:
  case Stmt::CStyleCastExprClass:
  case Stmt::CXXFunctionalCastExprClass:
  case Stmt::CXXStaticCastExprClass:
  case Stmt::CXXReinterpretCastExprClass:
  case Stmt::CXXConstCastExprClass:
  case Stmt::CXXDynamicCastExprClass: {
    const auto *CE = cast<CastExpr>(E);
    const Expr *Sub = CE->getSubExpr();
    if (const auto *ECE = dyn_cast<ExplicitCastExpr>(E))
      visitType(ECE->getTypeAsWritten());
    switch (CE->getCastKind()) {
    case CK_LValueToRValue:
      return visit(Sub, Sub->getType().isVolatileQualified() ? Address : Load);
    case CK_NoOp:
      return visit(Sub, CE->changesVolatileQualification() ? Address : U);
    case CK_ToVoid:
      return visit(Sub, Access);
    default:
      return visit(Sub, Address);
    }
  }

  case Stmt::BinaryOperatorClass:
  case Stmt::CompoundAssignOperatorClass: {
    const auto *BO = cast<BinaryOperator>(E);
    if (BO->isAssignmentOp()) {
      visit(BO->getRHS(), Address);
      return visit(BO->getLHS(),
                   E->isGLValue() && U == Address ? Address : Access);
    }
    if (BO->getOpcode() == BO_Comma) {
      visit(BO->getLHS(), Access);
      return visit(BO->getRHS(), U);
    }
    return visitChildren(E, Address);
  }
  case Stmt::UnaryOperatorClass: {
    const auto *UO = cast<UnaryOperator>(E);
    if (UO->getOpcode() == UO_Extension)
      return visit(UO->getSubExpr(), U);
    if (UO->isIncrementDecrementOp())
      return visit(UO->getSubExpr(),
                   E->isGLValue() && U == Address ? Address : Access);
    return visit(UO->getSubExpr(), Address);
  }
  case Stmt::ConditionalOperatorClass: {
    const auto *CO = cast<ConditionalOperator>(E);
    Use ArmUse = U == Load ? Load : Address;
    visit(CO->getCond(), Address);
    visit(CO->getTrueExpr(), ArmUse);
    return visit(CO->getFalseExpr(), ArmUse);
  }

  case Stmt::StmtExprClass: {
    const CompoundStmt *CS = cast<StmtExpr>(E)->getSubStmt();
    if (CS->body_empty())
      return;
    for (const Stmt *Child : llvm::drop_end(CS->body()))
      visit(Child, Access);
    // The last statement is emitted to a temporary if it is an expression.
    const Stmt *Last = CS->body_back();
    if (const auto *Result = dyn_cast<Expr>(Last->stripLabelLikeStatements()))
      return visit(Result, Address);
    return visit(Last, Access);
  }

  case Stmt::OpaqueValueExprClass: {
    const auto *OVE = cast<OpaqueValueExpr>(E);
    if (VisitedOpaqueValues.insert(OVE).second)
      visit(OVE->getSourceExpr(), Address);
    return;
  }
  case Stmt::InitListExprClass: {
    const auto *ILE = cast<InitListExpr>(E);
    if (const InitListExpr *Semantic = ILE->getSemanticForm())
      ILE = Semantic;
    visit(ILE->getArrayFiller(), Address);
    return visitChildren(ILE, Address);
  }

  case Stmt::LambdaExprClass:
    // The body is another function.
    for (const Expr *Init : cast<LambdaExpr>(E)->capture_inits())
      visit(Init, Address);
    return;
  case Stmt::BlockExprClass:
    for (const BlockDecl::Capture &C :
         cast<BlockExpr>(E)->getBlockDecl()->captures())
      Vars.erase(C.getVariable());
    return;

  case Stmt::UnaryExprOrTypeTraitExprClass: {
    const auto *UE = cast<UnaryExprOrTypeTraitExpr>(E);
    visitType(UE->getTypeOfArgument());
    if (!UE->isArgumentType())
      visit(UE->getArgumentExpr(), Address);
    return;
  }
  case Stmt::CompoundLiteralExprClass:
  case Stmt::VAArgExprClass:
    visitType(E->getType());
    return visitChildren(E, Address);

  default:
    return visitChildren(E, Address);
  }
}

bool CandidateFinder::run(const FunctionDecl &FD, const Stmt *Body) {
  const LangOptions &LO = CGM.getLangOpts();
  if (LO.OpenMP || LO.OpenACC || LO.OpenCL || LO.HLSL || LO.SYCLIsDevice ||
      LO.EHAsynch || LO.getGC() != LangOptions::NonGC)
    return false;
  // Extending the lifetime of a variable emits a cleanup that loads it.
  if (CGM.getCodeGenOpts().getExtendVariableLiveness() !=
      CodeGenOptions::ExtendVariableLivenessKind::None)
    return false;
  if (FD.usesSEHTry() || FD.hasAttr<NakedAttr>() ||
      FD.hasAttr<CUDAGlobalAttr>() || FD.hasAttr<DeviceKernelAttr>())
    return false;
  // GenerateVarArgsThunk clones the function and looks for the store of 'this'.
  if (const auto *MD = dyn_cast<CXXMethodDecl>(&FD);
      MD && MD->isVirtual() && MD->isVariadic())
    return false;

  for (const ParmVarDecl *PVD : FD.parameters()) {
    if (PVD->hasAttr<PassObjectSizeAttr>())
      return false;
    // A lambda finds its captures through the address of this parameter.
    if (isEligible(PVD) && !PVD->isExplicitObjectParameter())
      SSA.addCandidate(PVD);
  }
  for (const ParmVarDecl *PVD : FD.parameters())
    visitType(PVD->getOriginalType());
  if (const auto *CD = dyn_cast<CXXConstructorDecl>(&FD))
    for (const CXXCtorInitializer *Init : CD->inits())
      visit(Init->getInit(), Address);
  visit(Body, Access);
  return !Unsupported;
}

std::unique_ptr<SSABuilder> SSABuilder::create(CodeGenModule &CGM,
                                               const FunctionDecl &FD,
                                               const Stmt *Body) {
  auto SSA = std::make_unique<SSABuilder>();
  if (!CandidateFinder(CGM, *SSA, SSA->Vars).run(FD, Body))
    return nullptr;
  return SSA;
}

SSABuilder::VarID SSABuilder::declare(const VarDecl *VD, llvm::Type *Ty) {
  VarID &Var = Vars.find(VD)->second;
  if (Var == Undeclared)
    Var = createVariable(Ty, VD->getDeclName().isIdentifier() ? VD->getName()
                                                              : StringRef());
  return Var;
}

SSABuilder::VarID SSABuilder::createVariable(llvm::Type *Ty, StringRef Name) {
  VarInfos.push_back({Ty, Name});
  return VarInfos.size() - 1;
}

uint8_t &SSABuilder::getFlags(llvm::BasicBlock *BB) {
  unsigned Number = BB->getNumber();
  if (Number >= BlockFlags.size())
    BlockFlags.resize(llvm::NextPowerOf2(Number));
  return BlockFlags[Number];
}

void SSABuilder::define(VarID Var, llvm::BasicBlock *BB, llvm::Value *V) {
  getFlags(BB) |= HasValues;
  Defs[{BB->getNumber(), Var}] = V;
}

void SSABuilder::write(VarID Var, llvm::BasicBlock *BB, llvm::Value *V) {
  assert(V->getType() == VarInfos[Var].Ty && "wrong type");
  if (isa<llvm::Instruction>(V))
    Written.insert(V);
  define(Var, BB, V);
}

/// Look through the PHIs that have been replaced.
llvm::Value *SSABuilder::resolve(llvm::Value *V) const {
  while (isa<llvm::PHINode>(V)) {
    auto It = PhiInfos.find(V);
    if (It == PhiInfos.end() || !It->second.Replacement)
      break;
    V = It->second.Replacement;
  }
  return V;
}

llvm::PHINode *SSABuilder::createPhi(VarID Var, llvm::BasicBlock *BB) {
  const VarInfo &Info = VarInfos[Var];
  llvm::PHINode *Phi =
      llvm::PHINode::Create(Info.Ty, 2, Info.Name, BB->begin());
  PhiInfos.try_emplace(Phi, PhiInfo{Var});
  Phis.push_back(Phi);
  return Phi;
}

/// Find the definition of \p Var that reaches the end of \p BB, creating a PHI
/// if there may be several. The operands of the PHI are not added here, which
/// avoids recursion.
llvm::Value *SSABuilder::findDef(VarID Var, llvm::BasicBlock *BB) {
  SmallVector<llvm::BasicBlock *, 16> Path;
  llvm::Value *V;
  for (;;) {
    if (auto It = Defs.find({BB->getNumber(), Var}); It != Defs.end()) {
      V = resolve(It->second);
      break;
    }
    Path.push_back(BB);
    if (!isSealed(BB)) {
      V = createPhi(Var, BB);
      break;
    }
    llvm::BasicBlock *Pred = BB->getUniquePredecessor();
    if (!Pred) {
      if (llvm::pred_empty(BB)) {
        V = llvm::UndefValue::get(VarInfos[Var].Ty);
      } else {
        llvm::PHINode *Phi = createPhi(Var, BB);
        Pending.push_back(Phi);
        V = Phi;
      }
      break;
    }
    // Unreachable blocks may form a cycle without a definition.
    if (Path.size() > BB->getParent()->getMaxBlockNumber()) {
      V = llvm::UndefValue::get(VarInfos[Var].Ty);
      break;
    }
    BB = Pred;
  }
  for (llvm::BasicBlock *B : Path)
    define(Var, B, V);
  return V;
}

llvm::Value *SSABuilder::read(VarID Var, llvm::BasicBlock *BB) {
  llvm::Value *V = findDef(Var, BB);
  if (Pending.empty())
    return V;
  completePhis();
  return resolve(V);
}

/// Add operands to the pending PHIs and to the PHIs this creates, then remove
/// the redundant ones.
void SSABuilder::completePhis() {
  SmallVector<llvm::PHINode *, 16> Completed;
  while (!Pending.empty()) {
    llvm::PHINode *Phi = Pending.pop_back_val();
    VarID Var = PhiInfos.find(Phi)->second.Var;
    for (llvm::BasicBlock *Pred : llvm::predecessors(Phi->getParent()))
      Phi->addIncoming(findDef(Var, Pred), Pred);
    PhiInfos.find(Phi)->second.Complete = true;
    Completed.push_back(Phi);
  }
  for (llvm::PHINode *Phi : llvm::reverse(Completed))
    simplifyPhi(Phi);
}

/// Replace \p Phi if its operands are itself and at most one other value.
void SSABuilder::simplifyPhi(llvm::PHINode *Phi) {
  SmallVector<llvm::PHINode *, 8> Worklist{Phi};
  while (!Worklist.empty()) {
    Phi = Worklist.pop_back_val();
    auto It = PhiInfos.find(Phi);
    if (It == PhiInfos.end() || !It->second.Complete || It->second.Replacement)
      continue;

    llvm::Value *Same = nullptr;
    bool Redundant = true;
    for (llvm::Value *Op : Phi->incoming_values()) {
      if (Op == Phi || Op == Same)
        continue;
      if (Same) {
        Redundant = false;
        break;
      }
      Same = Op;
    }
    if (!Redundant)
      continue;
    if (!Same)
      Same = llvm::UndefValue::get(Phi->getType());

    // The PHIs that use this one may become redundant.
    for (llvm::User *U : Phi->users())
      if (auto *UserPhi = dyn_cast<llvm::PHINode>(U); UserPhi && UserPhi != Phi)
        Worklist.push_back(UserPhi);
    It->second.Replacement = Same;
    Phi->replaceAllUsesWith(Same);
    Phi->removeFromParent();
    Phi->dropAllReferences();
  }
}

void SSABuilder::eraseBlock(llvm::BasicBlock *BB) {
  for (llvm::PHINode &Phi : llvm::make_early_inc_range(BB->phis())) {
    auto It = PhiInfos.find(&Phi);
    if (It == PhiInfos.end())
      continue;
    It->second.Replacement = llvm::UndefValue::get(Phi.getType());
    Phi.replaceAllUsesWith(It->second.Replacement);
    Phi.removeFromParent();
    Phi.dropAllReferences();
  }
  BB->eraseFromParent();
}

void SSABuilder::finalize(
    llvm::function_ref<void(VarID, llvm::PHINode *)> OnPhi) {
  Finalizing = true;
  for (llvm::PHINode *Phi : Phis)
    if (const PhiInfo &Info = PhiInfos.find(Phi)->second;
        !Info.Complete && !Info.Replacement)
      Pending.push_back(Phi);
  completePhis();

  // Replace the uses added after the PHI was found to be redundant.
  for (llvm::PHINode *Phi : Phis)
    if (PhiInfos.find(Phi)->second.Replacement)
      Phi->replaceAllUsesWith(resolve(Phi));
  for (llvm::PHINode *Phi : Phis) {
    const PhiInfo &Info = PhiInfos.find(Phi)->second;
    if (Info.Replacement)
      Phi->deleteValue();
    else
      OnPhi(Info.Var, Phi);
  }
}
