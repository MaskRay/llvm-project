//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Allocation gives each value that it spills a slot of its own, except for
// those that edges pass on. Here slots whose contents are never live together
// become one, which keeps the frame small and its offsets short.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86Lindwurm.h"
#include "llvm/ADT/BitVector.h"

using namespace llvm;
using namespace llvm::lindwurm;

// The bytes that a plain store writes, 0 for any other operation.
static unsigned getStoredBytes(unsigned Opcode) {
  switch (Opcode) {
  case X86::KMOVWmk:
    return 2;
  case X86::MOV32mr:
  case X86::MOV32mi:
  case X86::MOVSSmr:
  case X86::VMOVSSmr:
  case X86::VMOVSSZmr:
    return 4;
  case X86::MOV64mr:
  case X86::MOV64mi32:
  case X86::MOVSDmr:
  case X86::VMOVSDmr:
  case X86::VMOVSDZmr:
  case X86::KMOVQmk:
    return 8;
  case X86::MOVUPSmr:
  case X86::VMOVUPSmr:
  case X86::VMOVUPSZ128mr:
    return 16;
  case X86::VMOVUPSYmr:
  case X86::VMOVUPSZ256mr:
    return 32;
  case X86::VMOVUPSZmr:
    return 64;
  default:
    return 0;
  }
}

namespace {
struct SpillSlots {
  struct Access {
    unsigned Slot;
    bool Writes;
    // All of the slot is written and nothing of it read.
    bool Fills;
  };
  struct BlockInfo {
    SmallVector<Access, 0> Accesses;
    BitVector LiveIn;
    // The slots read before the block fills them, and those it fills.
    BitVector Reads, Fills;
  };

  MIFunction &F;
  SmallVector<StackObject *, 0> Slots;
  DenseMap<const StackObject *, unsigned> Numbers;
  std::vector<unsigned> NumAccesses;
  std::vector<BlockInfo> Blocks;
  // Per slot, those that must not be in the same place.
  std::vector<BitVector> Conflicts;

  SpillSlots(MIFunction &F) : F(F) {}
  void find();
  void collect();
  void solve();
  void findConflicts();
  void merge();
};
} // namespace

static Property *getStackAddress(Operation &Op) {
  for (Property &P :
       MutableArrayRef<Property>(Op.Props, Op.Name->Fields.size()))
    if (P.Address.HasAddress &&
        P.Address.Address.Reloc == Relocation::StackAddress)
      return &P;
  return nullptr;
}

// Number the slots that allocation made. One in the list of a trap stays as it
// is.
void SpillSlots::find() {
  SmallPtrSet<const StackObject *, 8> Listed;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations) {
      for (const Property &P :
           ArrayRef<Property>(Op->Props, Op->Name->Fields.size()))
        for (auto [Index, Slot] : P.Slots)
          Listed.insert(Slot);
      if (const Property *P = getStackAddress(*Op))
        if (StackObject *Slot = P->Address.Address.Object;
            Slot && Slot->IsSpillSlot &&
            Numbers.try_emplace(Slot, Slots.size()).second)
          Slots.push_back(Slot);
    }
  if (Listed.empty())
    return;
  erase_if(Slots,
           [&](const StackObject *Slot) { return Listed.contains(Slot); });
  Numbers.clear();
  for (auto [I, Slot] : enumerate(Slots))
    Numbers[Slot] = I;
}

void SpillSlots::collect() {
  NumAccesses.resize(Slots.size());
  Blocks.resize(F.getNumBlockNumbers());
  for (Block *B : F.Blocks) {
    BlockInfo &Info = Blocks[B->Number];
    for (BitVector *Set : {&Info.LiveIn, &Info.Reads, &Info.Fills})
      Set->resize(Slots.size());
    for (Operation *Op : B->Operations) {
      const Property *P = getStackAddress(*Op);
      if (!P)
        continue;
      auto It = Numbers.find(P->Address.Address.Object);
      if (It == Numbers.end())
        continue;
      unsigned Slot = It->second;
      ++NumAccesses[Slot];
      bool Fills = getX86SpillSlot(*Op) &&
                   getStoredBytes(Op->Name->MCOpcode) == Slots[Slot]->Size;
      Info.Accesses.push_back({Slot, Op->hasTrait(Trait::MayStore), Fills});
      if (Fills)
        Info.Fills.set(Slot);
      else if (!Info.Fills.test(Slot))
        Info.Reads.set(Slot);
    }
  }
}

// Which slots are live into each block: something may read what they hold.
void SpillSlots::solve() {
  bool Changed;
  BitVector Live;
  do {
    Changed = false;
    for (Block *B : reverse(F.Blocks)) {
      BlockInfo &Info = Blocks[B->Number];
      Live = Info.LiveIn;
      for (BlockEdge *Edge : B->Outs)
        Live |= Blocks[Edge->Dest->Number].LiveIn;
      Live.reset(Info.Fills);
      Live |= Info.Reads;
      if (Live != Info.LiveIn) {
        Info.LiveIn = Live;
        Changed = true;
      }
    }
  } while (Changed);
}

void SpillSlots::findConflicts() {
  Conflicts.assign(Slots.size(), BitVector(Slots.size()));
  BitVector Live(Slots.size());
  for (Block *B : F.Blocks) {
    Live.reset();
    for (BlockEdge *Edge : B->Outs)
      Live |= Blocks[Edge->Dest->Number].LiveIn;
    for (const Access &A : reverse(Blocks[B->Number].Accesses)) {
      // What is written must not be where something is that is still read.
      if (A.Writes)
        Conflicts[A.Slot] |= Live;
      if (A.Fills)
        Live.reset(A.Slot);
      else
        Live.set(A.Slot);
    }
  }
  for (unsigned I = 0, E = Slots.size(); I != E; ++I)
    for (unsigned J : Conflicts[I].set_bits())
      Conflicts[J].set(I);
}

// Put each slot where the first one is that it can share with, the larger
// slots first, so that none has to grow, and of those the ones used most.
void SpillSlots::merge() {
  std::vector<unsigned> Order(Slots.size());
  std::iota(Order.begin(), Order.end(), 0);
  llvm::stable_sort(Order, [&](unsigned A, unsigned B) {
    return std::pair(Slots[A]->Size, NumAccesses[A]) >
           std::pair(Slots[B]->Size, NumAccesses[B]);
  });
  struct Place {
    StackObject *Slot;
    BitVector Conflicts;
  };
  std::vector<Place> Places;
  std::vector<StackObject *> PlaceOf(Slots.size());
  for (unsigned I : Order) {
    auto It = find_if(Places, [&](const Place &P) {
      return !P.Conflicts.test(I) && P.Slot->Alignment >= Slots[I]->Alignment;
    });
    if (It == Places.end()) {
      Places.push_back({Slots[I], Conflicts[I]});
      PlaceOf[I] = Slots[I];
    } else {
      It->Conflicts |= Conflicts[I];
      PlaceOf[I] = It->Slot;
    }
  }
  if (Places.size() == Slots.size())
    return;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations)
      if (Property *P = getStackAddress(*Op))
        if (auto It = Numbers.find(P->Address.Address.Object);
            It != Numbers.end())
          P->Address.Address.Object = PlaceOf[It->second];
}

void lindwurm::shareX86SpillSlots(MIFunction &F) {
  SpillSlots S(F);
  S.find();
  if (S.Slots.size() < 2)
    return;
  S.collect();
  S.solve();
  S.findConflicts();
  S.merge();
}
