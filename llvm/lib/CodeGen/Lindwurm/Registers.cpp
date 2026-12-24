//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/Lindwurm/Registers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <numeric>

using namespace llvm;
using namespace llvm::lindwurm;

void RegUnits::print(raw_ostream &OS) const {
  OS << "0x";
  int Top = NumWords - 1;
  while (Top > 0 && !Words[Top])
    --Top;
  OS << format_hex_no_prefix(Words[Top], 1);
  for (int I = Top - 1; I >= 0; --I)
    OS << format_hex_no_prefix(Words[I], 16);
}

bool RegUnits::parseHex(StringRef Digits) {
  *this = RegUnits();
  Digits = Digits.ltrim('0');
  if (Digits.size() > NumBits / 4)
    return false;
  for (unsigned I = 0, E = Digits.size(); I != E; ++I) {
    uint64_t Nibble = hexDigitValue(Digits[E - 1 - I]);
    Words[I / 16] |= Nibble << (I % 16 * 4);
  }
  return true;
}

RegisterTable::RegisterTable(const MCRegisterInfo &MRI,
                             function_ref<bool(MCRegister)> CoveredBySubRegs,
                             ArrayRef<StringRef> IndexNames,
                             ArrayRef<MCPhysReg> AddedRegisters)
    : MRI(MRI), Regs(MRI.getNumRegs()), Classes(MRI.getNumRegClasses()) {
  SubRegIndexNames.emplace_back();
  for (StringRef Name : IndexNames)
    SubRegIndexNames.push_back(Name.str());

  unsigned NumRegs = MRI.getNumRegs();
  for (unsigned Reg = 1; Reg != NumRegs; ++Reg) {
    RegInfo &Info = Regs[Reg];
    Info.Name = StringRef(MRI.getName(Reg)).lower();
    RegsByName[Info.Name] = Reg;
    for (MCPhysReg Sub : MRI.subregs(Reg)) {
      bool Direct = none_of(MRI.subregs(Reg), [&](MCPhysReg Other) {
        return Other != Sub && MRI.isSubRegister(Other, Sub);
      });
      if (Direct)
        Info.SubRegs.emplace_back(MRI.getSubRegIndex(Reg, Sub), Sub);
    }
  }

  std::vector<unsigned> ByName(NumRegs);
  std::iota(ByName.begin(), ByName.end(), 0);
  sort(ByName, [&](unsigned A, unsigned B) {
    return Regs[A].Name < Regs[B].Name;
  });
  for (unsigned I = 0; I != NumRegs; ++I)
    Regs[ByName[I]].NameRank = I;

  // A register follows its subregisters; each layer is ordered by name.
  std::vector<bool> Numbered(NumRegs);
  auto Number = [&](unsigned Reg) {
    RegInfo &Info = Regs[Reg];
    if (Info.SubRegs.empty() || !CoveredBySubRegs(Reg)) {
      assert(UnitOwners.size() < RegUnits::NumBits && "too many units");
      Info.Units.set(UnitOwners.size());
      UnitOwners.push_back(Reg);
    }
    for (auto &Sub : Info.SubRegs)
      Info.Units |= Regs[Sub.second].Units;
    Numbered[Reg] = true;
  };
  for (;;) {
    SmallVector<unsigned, 64> Layer;
    for (unsigned Reg = 1; Reg != NumRegs; ++Reg)
      if (!Numbered[Reg] && !is_contained(AddedRegisters, Reg) &&
          all_of(Regs[Reg].SubRegs,
                 [&](auto &Sub) { return Numbered[Sub.second]; }))
        Layer.push_back(Reg);
    if (Layer.empty())
      break;
    sort(Layer, [&](unsigned A, unsigned B) {
      return StringRef(MRI.getName(A)) < StringRef(MRI.getName(B));
    });
    for_each(Layer, Number);
  }
  for_each(AddedRegisters, Number);

  for (unsigned Class = 0, E = Classes.size(); Class != E; ++Class) {
    const MCRegisterClass &RC = MRI.getRegClass(Class);
    ClassInfo &Info = Classes[Class];
    Info.Name = StringRef(MRI.getRegClassName(&RC)).lower();
    ClassesByName[Info.Name] = Class;
    for (MCPhysReg Reg : RC)
      Info.Units |= Regs[Reg].Units;
  }
}

unsigned RegisterTable::lookupSubRegIndex(StringRef Name) const {
  for (unsigned I = 1, E = SubRegIndexNames.size(); I != E; ++I)
    if (SubRegIndexNames[I] == Name)
      return I;
  return 0;
}

unsigned RegisterTable::getSubRegister(unsigned Reg, unsigned Index) const {
  for (;;) {
    const RegInfo &Info = Regs[Reg];
    for (auto &Sub : Info.SubRegs)
      if (Sub.first == Index)
        return Sub.second;
    if (Info.SubRegs.empty())
      return 0;
    Reg = Info.SubRegs.front().second;
  }
}

unsigned RegisterTable::getOuterRegister(unsigned Reg, unsigned Class) const {
  for (MCPhysReg Member : getMembers(Class))
    if (Member == Reg || MRI.isSubRegister(Member, Reg))
      return Member;
  return 0;
}

void RegisterTable::dump(raw_ostream &OS) const {
  for (unsigned Unit = 0, E = UnitOwners.size(); Unit != E; ++Unit)
    OS << "unit " << Unit << ' ' << Regs[UnitOwners[Unit]].Name << '\n';
  for (unsigned Reg = 1, E = Regs.size(); Reg != E; ++Reg) {
    OS << "reg " << Regs[Reg].Name << ' ';
    Regs[Reg].Units.print(OS);
    for (auto &Sub : Regs[Reg].SubRegs)
      OS << ' ' << SubRegIndexNames[Sub.first] << '=' << Regs[Sub.second].Name;
    OS << '\n';
  }
  for (unsigned Class = 0, E = Classes.size(); Class != E; ++Class) {
    OS << "class " << Classes[Class].Name << ' ';
    Classes[Class].Units.print(OS);
    for (MCPhysReg Reg : getMembers(Class))
      OS << ' ' << Regs[Reg].Name;
    OS << '\n';
  }
}
