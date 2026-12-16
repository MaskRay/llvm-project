//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What register allocation of a scheduled function looks ahead with: for each
// value at each point, how far its next use is, which registers its later
// uses want and which are overwritten on the way. The lookahead is built
// before allocation changes the function and is asked by the original
// operations, so that what allocation inserts does not move its positions.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_REGALLOC_H
#define LLVM_CODEGEN_LINDWURM_REGALLOC_H

#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/Lindwurm/Analysis.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"

namespace llvm::lindwurm {

// A register a later use wants a value in, how far that use is and how often
// it runs.
struct FlowHint {
  unsigned Reg;
  int64_t Distance;
  double Weight;
  bool operator==(const FlowHint &RHS) const {
    return Reg == RHS.Reg && Distance == RHS.Distance && Weight == RHS.Weight;
  }
};

// What lies ahead of a value. Distances count four positions an instruction:
// the conflicts of its fixed inputs, its reads, its writes, its definitions.
struct FlowSummary {
  static constexpr int64_t Never = int64_t(4) << 30;
  // To the next read by an instruction, and to the next edge that passes the
  // value to a block argument.
  int64_t NextUse = Never;
  int64_t Transfer = Never;
  // How often the hottest next use runs.
  double UseWeight = 0;
  // The units written during this life in a register, on some path.
  RegUnits MayClobber;
  // The same, continued through block arguments: a preference only.
  RegUnits AffinityClobbers;
  // The units written in this block before the next use.
  RegUnits LocalBeforeUse;
  // At most one per register, in the order of their names.
  SmallVector<FlowHint, 2> Hints;

  bool operator==(const FlowSummary &RHS) const {
    return NextUse == RHS.NextUse && Transfer == RHS.Transfer &&
           UseWeight == RHS.UseWeight && MayClobber == RHS.MayClobber &&
           AffinityClobbers == RHS.AffinityClobbers &&
           LocalBeforeUse == RHS.LocalBeforeUse && Hints == RHS.Hints;
  }
  // The distance in instructions.
  int64_t getDistance() const { return NextUse / 4; }
  // The register of the heaviest hint, the nearest of equals; 0 for none.
  unsigned getDesiredRegister(const RegisterTable &Regs) const;
};

class FlowInfo {
public:
  // What leaving a loop adds to a distance, in instructions.
  static constexpr int64_t LoopExitPenalty = int64_t(1) << 20;

  struct Event {
    enum KindTy : uint8_t { Define, Use, Clobber };
    const Value *V;
    int64_t Position;
    KindTy Kind;
    RegUnits Units;
    // The register a read needs the value in, 0 for none.
    unsigned Fixed;
    // The result a read is tied to.
    const Value *Tied;
  };
  struct BlockFlow {
    const Block *B = nullptr;
    DenseMap<const Operation *, int64_t> Positions;
    // Last first.
    std::vector<Event> Events;
    int64_t End = 0;
    // Per outgoing edge, each value with the argument it becomes.
    std::vector<std::pair<const Block *,
                          std::vector<std::pair<const Value *, const Value *>>>>
        Outgoing;
    std::vector<const Value *> LiveIn, Arguments;
    // Per value, the summary in front of each of its events, by position.
    MapVector<const Value *, std::vector<std::pair<int64_t, FlowSummary>>>
        Suffixes;
    MapVector<const Value *, FlowSummary> AtExit;
    MapVector<const Value *, FlowSummary> Entry;
  };

private:
  const RegisterTable &Regs;
  const LoopTree &Loops;
  const BlockFrequencies &Frequencies;
  // The units of the registers each value may be in.
  DenseMap<const Value *, RegUnits> Domains;
  DenseMap<const Block *, BlockFlow> Blocks;

  void collectEvents(const Block &B, const Liveness &Live);
  int64_t getPenalty(const Block &Source, const Block &Target) const;
  MapVector<const Value *, FlowSummary> summarizeExit(const BlockFlow &Flow);
  MapVector<const Value *, FlowSummary> summarize(BlockFlow &Flow);

public:
  // CopyClass says which registers a copy of a value in a fixed register may
  // use: the value has to see the clobbers of all of them.
  FlowInfo(const MIFunction &F, const Liveness &Live, const LoopTree &Loops,
           const BlockFrequencies &Frequencies,
           function_ref<unsigned(const Value &)> CopyClass);
  // The frequency of a block, bounded, as the weight of what runs in it.
  double getWeight(const Block &B) const;
  const BlockFlow &getBlock(const Block &B) const {
    return Blocks.find(&B)->second;
  }
  void print(raw_ostream &OS, const MIFunction &F, const Liveness &Live) const;
};

// A place in a block to look ahead from. It moves by the operations the
// function had when the lookahead was built.
class FlowCursor {
  const FlowInfo::BlockFlow &Flow;
  int64_t Position = 0;

public:
  explicit FlowCursor(const FlowInfo::BlockFlow &Flow) : Flow(Flow) {}
  void move(const Operation &Op) {
    auto It = Flow.Positions.find(&Op);
    if (It != Flow.Positions.end())
      Position = It->second;
  }
  FlowSummary lookahead(const Value &V) const;
};

} // namespace llvm::lindwurm

#endif
