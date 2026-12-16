//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// xmm16 to xmm31 under AVX-512: before allocation an instruction with an EVEX
// form keeps its VEX opcode, but its operands and results take the classes
// with those registers.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "X86Subtarget.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"

using namespace llvm;
using namespace llvm::lindwurm;

#define GET_X86_COMPRESS_EVEX_TABLE
#include "X86GenInstrMapping.inc"

// Split the name of an EVEX opcode into what is in front of its width, `Z`,
// `Z128` or `Z256`, and the operand kinds behind it; the VEX opcode of the
// same instruction has `Y` for `Z256` and nothing for the others.
static bool splitEvexName(StringRef Name, std::string &VexName) {
  if (!Name.starts_with("V"))
    return false;
  for (size_t I = Name.find('Z', 1); I != StringRef::npos;
       I = Name.find('Z', I + 1)) {
    StringRef Rest = Name.substr(I + 1);
    bool Is256 = Rest.consume_front("256");
    if (!Is256)
      Rest.consume_front("128");
    size_t Kinds = Rest.find_first_not_of("rmik");
    if (Kinds == 0)
      continue;
    StringRef Suffix = Kinds == StringRef::npos ? "" : Rest.substr(Kinds);
    bool SuffixOk = true;
    while (!Suffix.empty() && SuffixOk) {
      SuffixOk = Suffix.consume_front("_");
      size_t End = Suffix.find('_');
      StringRef Part = Suffix.substr(0, End);
      SuffixOk &= !Part.empty() && all_of(Part, isAlpha);
      Suffix = End == StringRef::npos ? "" : Suffix.substr(End);
    }
    if (!SuffixOk)
      continue;
    VexName = (Name.substr(0, I) + (Is256 ? "Y" : "") + Rest).str();
    return true;
  }
  return false;
}

// The pairs of LLVM's table for re-encoding EVEX as VEX whose names say they
// are one instruction, by VEX opcode.
static const DenseMap<unsigned, unsigned> &evexPairs(const MCInstrInfo &MII) {
  static const DenseMap<unsigned, unsigned> Pairs = [&] {
    (void)&checkPredicate;
    DenseMap<unsigned, unsigned> Result;
    std::string VexName;
    for (const X86TableEntry &Entry : X86CompressEVEXTable)
      if (splitEvexName(MII.getName(Entry.OldOpc), VexName) &&
          VexName == MII.getName(Entry.NewOpc))
        Result[Entry.NewOpc] = Entry.OldOpc;
    return Result;
  }();
  return Pairs;
}

// Whether the pair is left out although LLVM has it. The forms that need a
// feature beyond AVX-512 F, VL, BW and DQ are. The others are pairs whose
// operands LLVM names differently or whose memory operands differ in size;
// taking them in is sound and widens the choice of registers.
static bool isLeftOut(StringRef VexName) {
  for (StringRef Family : {"VAES", "VCVTNEPS2BF16", "VGF2P8", "VMPSADBW",
                           "VPCLMULQDQ", "VPDP", "VSM4"})
    if (VexName.starts_with(Family))
      return true;
  // A scalar read from memory by an intrinsic form.
  if (VexName.ends_with("m_Int") && !VexName.starts_with("VCVTSI"))
    return true;
  for (StringRef Prefix :
       {"VMOVDDUPY", "VMOVSHDUP", "VMOVSLDUP", "VPABSB", "VPABSD", "VPABSW"})
    if (VexName.starts_with(Prefix))
      return true;
  if (VexName.starts_with("VPBROADCAST") && VexName.ends_with("rm"))
    return true;
  return is_contained({"VMOVSSrr", "VMOVSDrr", "VMOVPQIto64mr"}, VexName);
}

// What exchanging the opcodes has to keep: operands and results by position
// and kind, their ties, the traits and the fields of the properties.
static bool haveSameLayout(const OperationName &A, const OperationName &B) {
  if (A.Traits != B.Traits || A.Shape != B.Shape ||
      A.Specs.size() != B.Specs.size() || A.Fields.size() != B.Fields.size())
    return false;
  for (unsigned I = 0, E = A.Specs.size(); I != E; ++I) {
    const OperandSpec &SA = A.Specs[I], &SB = B.Specs[I];
    if (SA.Kind != SB.Kind || SA.Index != SB.Index || SA.TiedTo != SB.TiedTo ||
        SA.Field != SB.Field)
      return false;
  }
  for (unsigned I = 0, E = A.Fields.size(); I != E; ++I)
    if (A.Fields[I].Kind != B.Fields[I].Kind)
      return false;
  return true;
}

// Whether an EVEX opcode works on bytes or words, which takes AVX-512 BW, or
// is one of those that take AVX-512 DQ.
static bool needsBWI(StringRef Stem) {
  return Stem.starts_with("VP") &&
         (Stem.ends_with("B") || Stem.ends_with("W") ||
          is_contained({"VPACKSSDW", "VPACKUSDW", "VPALIGNR", "VPMADDWD",
                        "VPSLLDQ", "VPSRLDQ", "VPUNPCKHWD", "VPUNPCKLWD"},
                       Stem));
}
static bool needsDQI(StringRef Stem) {
  for (StringRef Logic : {"VANDP", "VANDNP", "VORP", "VXORP"})
    if (Stem.size() == Logic.size() + 1 && Stem.starts_with(Logic))
      return true;
  return is_contained({"VPEXTRD", "VPEXTRQ", "VPINSRD", "VPINSRQ"}, Stem);
}

const OperationName *lindwurm::getX86EvexForm(const X86Target &Tgt,
                                              const OperationName &Name,
                                              const MCSubtargetInfo &STI) {
  if (!Name.MCOpcode || !STI.hasFeature(X86::FeatureAVX512) ||
      !STI.hasFeature(X86::FeatureVLX))
    return nullptr;
  const MCInstrInfo &MII = Tgt.getMCInstrInfo();
  const DenseMap<unsigned, unsigned> &Pairs = evexPairs(MII);
  // A form that only swaps which operand the ModRM byte encodes follows its
  // plain form, which is all LLVM's table has.
  StringRef VexName = MII.getName(Name.MCOpcode);
  StringRef Plain = VexName;
  bool IsReversed = Plain.consume_back("_REV");
  auto It = Pairs.end();
  if (!IsReversed) {
    It = Pairs.find(Name.MCOpcode);
  } else {
    for (auto I = Pairs.begin(), E = Pairs.end(); I != E && It == E; ++I)
      if (MII.getName(I->first) == Plain)
        It = I;
  }
  if (It == Pairs.end() || isLeftOut(VexName))
    return nullptr;
  StringRef EvexName = MII.getName(It->second);
  StringRef Stem = EvexName.substr(0, EvexName.rfind('Z'));
  if ((needsBWI(Stem) && !STI.hasFeature(X86::FeatureBWI)) ||
      (needsDQI(Stem) && !STI.hasFeature(X86::FeatureDQI)))
    return nullptr;
  const OperationName *Evex =
      IsReversed ? Tgt.lookupOperation((EvexName + "_REV").str())
                 : Tgt.getOperation(It->second);
  return Evex && haveSameLayout(Name, *Evex) ? Evex : nullptr;
}

void X86Target::dumpEvexForms(raw_ostream &OS) const {
  // Every feature, for every form.
  std::unique_ptr<MCSubtargetInfo> STI = createSubtargetInfo(
      "\"target-features\"=\"+avx512f,+avx512vl,+avx512bw,+avx512dq\"");
  const MCInstrInfo &MII = getMCInstrInfo();
  for (unsigned Opcode = 1, E = MII.getNumOpcodes(); Opcode != E; ++Opcode)
    if (const OperationName *Name = getOperation(Opcode))
      if (const OperationName *Evex = getX86EvexForm(*this, *Name, *STI))
        OS << Name->Name << ' ' << Evex->Name << '\n';
}
