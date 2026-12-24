//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Registers, register classes and register units over MCRegisterInfo.
//
// The units are finer than LLVM's: a register that its subregisters do not
// cover has a unit of its own, so that the upper half of a YMM register can be
// clobbered while the XMM register inside it stays live. MIR text writes sets
// of units as numbers, which fixes their numbering: registers in layers, a
// register behind its subregisters, each layer by name, and behind them the
// registers that a target has added since.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_REGISTERS_H
#define LLVM_CODEGEN_LINDWURM_REGISTERS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/MC/MCRegisterInfo.h"
#include <string>
#include <vector>

namespace llvm {
class raw_ostream;
}

namespace llvm::lindwurm {

// A set of register units.
struct RegUnits {
  static constexpr unsigned NumWords = 6;
  static constexpr unsigned NumBits = NumWords * 64;
  uint64_t Words[NumWords] = {};

  void set(unsigned I) { Words[I / 64] |= uint64_t(1) << (I % 64); }
  bool test(unsigned I) const { return Words[I / 64] >> (I % 64) & 1; }
  bool any() const {
    for (uint64_t W : Words)
      if (W)
        return true;
    return false;
  }
  bool intersects(const RegUnits &RHS) const { return (*this & RHS).any(); }
  bool operator==(const RegUnits &RHS) const {
    return std::equal(Words, Words + NumWords, RHS.Words);
  }
  RegUnits &operator|=(const RegUnits &RHS) {
    for (unsigned I = 0; I != NumWords; ++I)
      Words[I] |= RHS.Words[I];
    return *this;
  }
  RegUnits &operator&=(const RegUnits &RHS) {
    for (unsigned I = 0; I != NumWords; ++I)
      Words[I] &= RHS.Words[I];
    return *this;
  }
  RegUnits operator|(const RegUnits &RHS) const {
    return RegUnits(*this) |= RHS;
  }
  RegUnits operator&(const RegUnits &RHS) const {
    return RegUnits(*this) &= RHS;
  }
  RegUnits operator~() const {
    RegUnits R;
    for (unsigned I = 0; I != NumWords; ++I)
      R.Words[I] = ~Words[I];
    return R;
  }

  // As a hexadecimal number, `0x0` for the empty set.
  void print(raw_ostream &OS) const;
  // From the digits of a hexadecimal number; false if it has too many.
  bool parseHex(StringRef Digits);
};

template <typename Fn> void forEachUnit(const RegUnits &Units, Fn F) {
  for (unsigned W = 0; W != RegUnits::NumWords; ++W)
    for (uint64_t Bits = Units.Words[W]; Bits; Bits &= Bits - 1)
      F(W * 64 + llvm::countr_zero(Bits));
}

constexpr unsigned NoClass = 0xFFFF;

class RegisterTable {
  struct RegInfo {
    std::string Name;
    RegUnits Units;
    // The subregisters no other subregister contains, by index.
    SmallVector<std::pair<unsigned, MCPhysReg>, 2> SubRegs;
    // The place of the name among those of all registers.
    unsigned NameRank = 0;
  };
  struct ClassInfo {
    std::string Name;
    RegUnits Units;
  };
  const MCRegisterInfo &MRI;
  std::vector<RegInfo> Regs;
  std::vector<ClassInfo> Classes;
  std::vector<std::string> SubRegIndexNames;
  // The register that brought each unit in.
  std::vector<MCPhysReg> UnitOwners;
  StringMap<unsigned> RegsByName;
  StringMap<unsigned> ClassesByName;

public:
  // CoveredBySubRegs says whether a register with subregisters is no more than
  // them. SubRegIndexNames are those of the target's indices from 1. The units
  // of AddedRegisters follow all others.
  RegisterTable(const MCRegisterInfo &MRI,
                function_ref<bool(MCRegister)> CoveredBySubRegs,
                ArrayRef<StringRef> SubRegIndexNames,
                ArrayRef<MCPhysReg> AddedRegisters);

  // Names are in lower case, as MIR text spells them.
  StringRef getName(unsigned Reg) const { return Regs[Reg].Name; }
  // Orders registers as their names do.
  unsigned getNameRank(unsigned Reg) const { return Regs[Reg].NameRank; }
  unsigned lookupRegister(StringRef Name) const {
    return RegsByName.lookup(Name);
  }
  const RegUnits &getUnits(unsigned Reg) const { return Regs[Reg].Units; }
  StringRef getClassName(unsigned Class) const { return Classes[Class].Name; }
  unsigned lookupClass(StringRef Name) const {
    auto It = ClassesByName.find(Name);
    return It == ClassesByName.end() ? NoClass : It->second;
  }
  const RegUnits &getClassUnits(unsigned Class) const {
    return Classes[Class].Units;
  }
  // In allocation order.
  ArrayRef<MCPhysReg> getMembers(unsigned Class) const {
    const MCRegisterClass &RC = MRI.getRegClass(Class);
    return ArrayRef<MCPhysReg>(RC.begin(), RC.end());
  }
  unsigned getClassSizeInBits(unsigned Class) const {
    return MRI.getRegClass(Class).getSizeInBits();
  }
  bool contains(unsigned Class, unsigned Reg) const {
    return MRI.getRegClass(Class).contains(Reg);
  }
  // Whether every register of Narrow is one of Wide.
  bool isSubClass(unsigned Narrow, unsigned Wide) const {
    return Narrow == Wide || all_of(getMembers(Narrow), [&](MCPhysReg Reg) {
             return contains(Wide, Reg);
           });
  }

  StringRef getSubRegIndexName(unsigned Index) const {
    return SubRegIndexNames[Index];
  }
  // 0 if there is no such index.
  unsigned lookupSubRegIndex(StringRef Name) const;
  // The subregister of Reg at Index, also of a register inside it; 0 if none.
  unsigned getSubRegister(unsigned Reg, unsigned Index) const;
  // The member of Class that contains Reg, as YMM0 contains XMM0; 0 if none.
  unsigned getOuterRegister(unsigned Reg, unsigned Class) const;
  // The register a value of constraint (Reg, SubReg) is in.
  unsigned getValueRegister(unsigned Reg, unsigned SubReg) const {
    return Reg && SubReg ? getSubRegister(Reg, SubReg) : Reg;
  }

  // For comparing the table with another implementation's.
  void dump(raw_ostream &OS) const;
};

} // namespace llvm::lindwurm

#endif
