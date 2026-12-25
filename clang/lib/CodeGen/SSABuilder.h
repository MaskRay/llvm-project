//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Construct SSA form for scalar local variables while their function is being
// emitted, instead of emitting allocas for mem2reg/SROA to promote.
//
// The algorithm is from Braun et al., "Simple and Efficient Construction of
// Static Single Assignment Form" (CC 2013). A block is sealed once no
// predecessor will be added to it. A read that reaches an unsealed block
// creates a PHI without operands there; finalize() completes it. Sealing is
// thus only an optimization that avoids temporary PHIs, but sealing a block too
// early is a miscompile.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_CODEGEN_SSABUILDER_H
#define LLVM_CLANG_LIB_CODEGEN_SSABUILDER_H

#include "clang/Basic/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instructions.h"
#include <memory>
#include <optional>

namespace clang {
class FunctionDecl;
class Stmt;
class VarDecl;

namespace CodeGen {
class CodeGenModule;

class SSABuilder {
public:
  using VarID = unsigned;

  /// Return a builder for \p FD, or null if the function uses a construct whose
  /// emission needs its variables to have addresses.
  static std::unique_ptr<SSABuilder>
  create(CodeGenModule &CGM, const FunctionDecl &FD, const Stmt *Body);

  /// Return true if every access to \p VD in the function is a load or store of
  /// the whole scalar.
  bool isCandidate(const VarDecl *VD) const { return Vars.contains(VD); }

  /// Make \p VD a candidate without analyzing its uses.
  void addCandidate(const VarDecl *VD) { Vars.try_emplace(VD, Undeclared); }

  /// Return the variable declared for \p VD, if any.
  std::optional<VarID> lookup(const VarDecl *VD) const {
    auto It = Vars.find(VD);
    if (It == Vars.end() || It->second == Undeclared)
      return std::nullopt;
    return It->second;
  }

  /// Create the variable for a candidate. Emitting a declaration again reuses
  /// the variable.
  VarID declare(const VarDecl *VD, llvm::Type *Ty);

  /// Create a variable without a declaration.
  VarID createVariable(llvm::Type *Ty, StringRef Name);

  llvm::Type *getType(VarID Var) const { return VarInfos[Var].Ty; }

  /// Set the value of \p Var at the end of \p BB, which is the block being
  /// emitted.
  void write(VarID Var, llvm::BasicBlock *BB, llvm::Value *V);

  /// Return the value of \p Var at the end of \p BB.
  llvm::Value *read(VarID Var, llvm::BasicBlock *BB);

  /// Promise that no predecessor will be added to \p BB.
  void seal(llvm::BasicBlock *BB) { getFlags(BB) |= Sealed; }

  /// Return true if a value has been recorded for \p BB, in which case the
  /// block cannot be merged into another one.
  bool hasValues(llvm::BasicBlock *BB) { return getFlags(BB) & HasValues; }

  /// Return true if \p V has been assigned to a variable. Such a value may look
  /// unused but must not be erased.
  bool isWritten(const llvm::Value *V) const { return Written.contains(V); }

  /// Erase the unreachable block \p BB, which has no terminator.
  void eraseBlock(llvm::BasicBlock *BB);

  /// Complete the PHIs. The CFG must be final. \p OnPhi is called for each PHI
  /// that is kept.
  void finalize(llvm::function_ref<void(VarID Var, llvm::PHINode *Phi)> OnPhi);

private:
  static constexpr VarID Undeclared = ~0u;
  enum : uint8_t { Sealed = 1, HasValues = 2 };

  struct VarInfo {
    llvm::Type *Ty;
    StringRef Name;
  };
  struct PhiInfo {
    VarID Var;
    bool Complete = false;
    // The value that replaced a redundant PHI. The PHI is unlinked but not
    // deleted until finalize(), since the caller of an earlier read() may still
    // hold a pointer to it.
    llvm::Value *Replacement = nullptr;
  };

  uint8_t &getFlags(llvm::BasicBlock *BB);
  bool isSealed(llvm::BasicBlock *BB) {
    return Finalizing || (getFlags(BB) & Sealed);
  }
  void define(VarID Var, llvm::BasicBlock *BB, llvm::Value *V);
  llvm::Value *resolve(llvm::Value *V) const;
  llvm::Value *findDef(VarID Var, llvm::BasicBlock *BB);
  llvm::PHINode *createPhi(VarID Var, llvm::BasicBlock *BB);
  void completePhis();
  void simplifyPhi(llvm::PHINode *Phi);

  llvm::DenseMap<const VarDecl *, VarID> Vars;
  SmallVector<VarInfo, 16> VarInfos;
  // The value of a variable at the end of a block, keyed by block number.
  llvm::DenseMap<std::pair<unsigned, VarID>, llvm::Value *> Defs;
  SmallVector<uint8_t, 32> BlockFlags;
  llvm::SmallPtrSet<const llvm::Value *, 16> Written;
  llvm::DenseMap<llvm::Value *, PhiInfo> PhiInfos;
  // All PHIs in creation order.
  SmallVector<llvm::PHINode *, 16> Phis;
  // PHIs in sealed blocks that need operands.
  SmallVector<llvm::PHINode *, 8> Pending;
  bool Finalizing = false;
};

} // namespace CodeGen
} // namespace clang

#endif
