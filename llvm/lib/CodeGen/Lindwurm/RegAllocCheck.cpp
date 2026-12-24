//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The check that register allocation kept the value flow of a function.
//
// Before allocation it records the value behind every register operand and,
// per edge, the value fed into each register argument of its target. After
// allocation a forward data flow maps each location, a value of the allocated
// function or a spill slot, to the original values it is known to hold:
//
// * An original operation defines its results as themselves. One without
//   register operands or ordering is invariant: it holds the results of every
//   original operation that computes the same, which edge moves may merge. So
//   does one without ordering that reads registers, until one of those is
//   defined again.
// * A copy or exchange passes on what its operands hold, a spill store passes
//   it into the slot and a reload out of it. A transfer of only the low bits
//   leaves a wider value truncated, which only a read of no more bits finds.
// * Anything else that was added is a rematerialization of the invariant
//   operations with its opcode and properties, or holds nothing known.
// * An operation that took over the results of an original one, such as a
//   memory form, reads the operands of that one where the target says.
//
// The semantics of rewritten instructions and memory other than spill slots
// are not checked.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/Lindwurm/RegAlloc.h"
#include <deque>
#include <map>
#include <set>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
// A value, or with Bits the low Bits bits of one that is wider: what a
// transfer of that many bits leaves of it.
struct Held {
  Value *V;
  unsigned Bits = 0;
  bool operator==(const Held &RHS) const {
    return V == RHS.V && Bits == RHS.Bits;
  }
  bool operator<(const Held &RHS) const {
    return std::tie(V, Bits) < std::tie(RHS.V, RHS.Bits);
  }
};

// The values a location is known to hold, sorted; empty for nothing known.
using Contents = SmallVector<Held, 2>;

struct FlowState {
  DenseMap<const Value *, Contents> Values;
  DenseMap<const StackObject *, Contents> Slots;
  bool operator==(const FlowState &RHS) const {
    return Values == RHS.Values && Slots == RHS.Slots;
  }
};

// The opcode, properties and results of an operation, apart from the
// operation: removing one that nothing reads clears it.
struct Recipe {
  CSEKey Properties;
  std::vector<Value *> Results;
};

// How an added value got its contents, to trace a loss back with.
struct Source {
  enum KindTy : uint8_t { Moved, Loaded, Joined };
  KindTy Kind;
  Value *From = nullptr;
  StackObject *Slot = nullptr;
  Block *B = nullptr;
  unsigned Index = 0;
};
} // namespace

static const Contents &unknown() {
  static const Contents Nothing;
  return Nothing;
}

static Contents only(Value *V) {
  return Contents{Held{V}};
}

static bool contains(const Contents &C, Held H) {
  return std::binary_search(C.begin(), C.end(), H);
}

static void add(Contents &C, Held H) {
  auto It = std::lower_bound(C.begin(), C.end(), H);
  if (It == C.end() || !(*It == H))
    C.insert(It, H);
}

static Contents intersect(const Contents &A, const Contents &B) {
  Contents Result;
  std::set_intersection(A.begin(), A.end(), B.begin(), B.end(),
                        std::back_inserter(Result));
  return Result;
}

static const Contents &get(const FlowState &State, const Value *V) {
  auto It = State.Values.find(V);
  return It == State.Values.end() ? unknown() : It->second;
}

static const Contents &get(const FlowState &State, const StackObject *Slot) {
  auto It = State.Slots.find(Slot);
  return It == State.Slots.end() ? unknown() : It->second;
}

static bool isRegisterValue(const Value *V) {
  return V->Type.isRegister() && !isArbitrary(V);
}

// No register operand and no ordering: the state operands are arbitrary or
// the state of frame setup, which holds everywhere. A distinct operation,
// such as a committed arbitrary value, may produce other bits each time.
static bool isInvariant(const Operation &Op) {
  return !Op.hasTrait(Trait::Distinct) &&
         all_of(Op.Operands, [](const Operand *O) {
           return isArbitrary(O->get()) || isFrameReady(O->get());
         });
}

static std::string describe(const OperationName &Name) {
  return ((Name.Namespace == OperationName::Generic ? "g." : "x.") + Name.Name)
      .str();
}

static std::string describe(const Operation &Op) { return describe(*Op.Name); }

struct ValueFlowCheck::Snapshot {
  // Per operation, the value each operand referred to; null where that is no
  // register or arbitrary.
  MapVector<const Operation *, std::vector<Value *>> Operands;
  DenseMap<const Operation *, SmallVector<std::pair<unsigned, unsigned>, 2>>
      Commutable;
  // The operation that defined each register result, and each other result:
  // a replacement takes the results over.
  DenseMap<const Value *, const Operation *> Definitions;
  DenseMap<const Value *, const Operation *> Producers;
  DenseMap<const Operation *, const OperationName *> OperationNames;
  // Per edge, the value it fed into each register argument of its target,
  // where that was not arbitrary.
  DenseMap<const BlockEdge *, DenseMap<const Value *, Value *>> Incoming;
  DenseMap<const Block *, std::vector<Value *>> Arguments;
  DenseMap<const Value *, Block *> ArgumentBlocks;
  DenseMap<const OperationName *, std::vector<Recipe>> Invariant;
  // The operations that may disappear.
  DenseSet<const Operation *> Removable;
  DenseSet<const Value *> InvariantValues;
  // The register results of the invariant loads from constant memory and of
  // the invariant operations that make an integer.
  std::map<ConstantKey, Contents> ConstantReads;
  std::map<uint64_t, Contents> RegisterConstants;
  // The results of the original narrow moves, by what they move, how many
  // bits and the opcode: an added move of the same computes the same.
  std::map<std::tuple<const Value *, unsigned, const OperationName *>,
           std::vector<Value *>>
      NarrowMoves;
  // What each of those results was moved from, and how many bits.
  DenseMap<const Value *, Held> NarrowSources;
  // For the results of operations that compute the same from the same values,
  // those of the others, and for what they read, all of their results.
  DenseMap<const Value *, SmallVector<Value *, 2>> Twins, Derived;
  DenseMap<const Value *, std::string> Names;
  // The block arguments that always hold what another value holds.
  DenseMap<const Value *, Value *> Leaders;
  // The leader of the values that always hold the same if not for their
  // subregisters, and in how many low bits; 0 for all.
  DenseMap<const Value *, Held> LowLeaders;
};

static std::string printedName(const MIFunction &F, const Value &V) {
  std::string Name;
  raw_string_ostream OS(Name);
  F.printValueName(OS, V);
  return Name;
}

// Find the operations of S that compute the same from the same registers.
static void findTwins(MIFunction &F, ValueFlowCheck::Snapshot &S) {
  auto LeaderOf = [&](const Value *V) -> const Value * {
    auto It = S.Leaders.find(V);
    return It == S.Leaders.end() ? V : It->second;
  };
  using Input = std::pair<const Value *, unsigned>;
  std::map<std::tuple<const OperationName *, std::string, std::vector<Input>>,
           SmallVector<Operation *, 2>>
      Groups;
  for (Block *B : F.Blocks)
    for (Operation *Op : B->Operations) {
      if (Op->hasTrait(Trait::Distinct | Trait::Clobbers) || isInvariant(*Op) ||
          none_of(Op->Results, isRegisterValue))
        continue;
      std::vector<Input> Inputs;
      for (const Operand *O : Op->Operands)
        if (isRegisterValue(O->get()))
          Inputs.push_back({LeaderOf(O->get()), O->C.SubReg});
        else if (!isArbitrary(O->get()) && !isFrameReady(O->get()))
          break;
        else
          Inputs.push_back({nullptr, 0});
      if (Inputs.size() != Op->Operands.size())
        continue;
      CSEKey Properties;
      Properties.addProperties(*Op);
      Groups[{Op->Name, Properties.str().str(), std::move(Inputs)}].push_back(
          Op);
    }
  for (auto &[Key, Ops] : Groups) {
    if (Ops.size() < 2)
      continue;
    for (Operation *Op : Ops)
      for (Value *Result : Op->Results) {
        if (!isRegisterValue(Result))
          continue;
        for (Operation *Other : Ops)
          if (Other != Op && Other->Results[Result->Number]->Type.SubReg ==
                                 Result->Type.SubReg)
            S.Twins[Result].push_back(Other->Results[Result->Number]);
        for (auto &[Read, SubReg] : std::get<2>(Key))
          if (Read)
            S.Derived[Read].push_back(Result);
      }
  }
}

ValueFlowCheck::ValueFlowCheck(MIFunction &F, RegAllocTarget &Target)
    : F(F), Target(Target), Before(std::make_unique<Snapshot>()) {
  Snapshot &S = *Before;
  F.numberValues(printedOperations(F));
  for (Block *B : F.Blocks) {
    for (Value *Argument : B->Arguments)
      S.Names[Argument] = printedName(F, *Argument);
    for (Operation *Op : B->Operations)
      for (Value *Result : Op->Results)
        S.Names[Result] = printedName(F, *Result);
  }

  for (Block *B : F.Blocks) {
    std::vector<Value *> &Arguments = S.Arguments[B];
    for (Value *Argument : B->Arguments)
      if (isRegisterValue(Argument)) {
        Arguments.push_back(Argument);
        S.ArgumentBlocks[Argument] = B;
      }
    for (BlockEdge *Edge : B->Ins) {
      DenseMap<const Value *, Value *> &Incoming = S.Incoming[Edge];
      for (Value *Argument : Arguments)
        if (Value *V = Edge->Operands[Argument->Number]->get();
            isRegisterValue(V))
          Incoming[Argument] = V;
    }
    for (Operation *Op : B->Operations) {
      std::vector<Value *> &Operands = S.Operands[Op];
      for (Operand *O : Op->Operands)
        Operands.push_back(isRegisterValue(O->get()) ? O->get() : nullptr);
      S.OperationNames[Op] = Op->Name;
      bool RegisterResult = false;
      for (Value *Result : Op->Results) {
        if (isRegisterValue(Result)) {
          S.Definitions[Result] = Op;
          RegisterResult = true;
        } else {
          S.Producers[Result] = Op;
        }
      }
      SmallVector<Commutation, 2> Swaps;
      Target.getCommutations(*Op, Swaps);
      for (const Commutation &Swap : Swaps)
        S.Commutable[Op].push_back({Swap.Index0, Swap.Index1});
      ValueTransfer Transfer;
      if (Target.classify(*Op, Transfer) &&
          Transfer.Kind == ValueTransfer::Move && Transfer.Bits)
        for (auto [Operand, Result] : Transfer.Moves) {
          Value *Source = Op->Operands[Operand]->get();
          S.NarrowMoves[{Source, Transfer.Bits, Op->Name}].push_back(
              Op->Results[Result]);
          S.NarrowSources[Op->Results[Result]] = {Source, Transfer.Bits};
        }
      // Without an effect an operation may go once nothing reads it; a read
      // that needed it would find the wrong value.
      bool Invariant = isInvariant(*Op);
      if (Invariant || !hasEffect(*Op))
        S.Removable.insert(Op);
      if (!Invariant || !RegisterResult)
        continue;
      Recipe &R = S.Invariant[Op->Name].emplace_back();
      R.Properties.addProperties(*Op);
      R.Results.assign(Op->Results.begin(), Op->Results.end());
      S.InvariantValues.insert(Op->Results.begin(), Op->Results.end());
      ConstantKey Key;
      uint64_t Constant;
      bool Read = Target.getConstantRead(*Op, Key);
      bool Number = Target.getRegisterConstant(*Op, Constant);
      for (Value *Result : Op->Results) {
        if (!isRegisterValue(Result))
          continue;
        if (Read)
          add(S.ConstantReads[Key], {Result});
        if (Number)
          add(S.RegisterConstants[Constant], {Result});
      }
    }
  }
  auto GetMoved = [&](const Value &V) -> Value * {
    const Operation *Def = V.getDefiningOperation();
    ValueTransfer Transfer;
    if (!Def || !Target.classify(*Def, Transfer) ||
        Transfer.Kind != ValueTransfer::Move || Transfer.Moves.size() != 1)
      return nullptr;
    // Both are the low bits that the move moves.
    const Operand &O = *Def->Operands[Transfer.Moves[0].first];
    return Transfer.Bits && V.Type.SubReg && O.C.SubReg == V.Type.SubReg &&
                   O.get()->Type.SubReg == V.Type.SubReg
               ? O.get()
               : nullptr;
  };
  for (auto [Argument, Leader] : equalArguments(F, GetMoved))
    S.Leaders[Argument] = Leader;
  auto Equal = equalArguments(F, GetMoved, /*Skip=*/nullptr, /*AnyBits=*/true);
  auto Narrow = [&](Held &H, const Value &V) {
    unsigned Bits = V.Type.SubReg ? 0 : Target.getMovedBits(V);
    if (Bits && (!H.Bits || Bits < H.Bits))
      H.Bits = Bits;
  };
  for (auto [Argument, Leader] : Equal) {
    Held &H = S.LowLeaders.try_emplace(Leader, Held{Leader}).first->second;
    Narrow(H, *Leader);
    Narrow(H, *Argument);
    for (const Value *V : {Argument, Leader})
      if (auto *B = dyn_cast<Block>(V->Owner))
        for (BlockEdge *Edge : B->Ins)
          for (const Value *In = Edge->Operands[V->Number]->get(); In;
               In = GetMoved(*In))
            Narrow(H, *In);
  }
  for (auto [Argument, Leader] : Equal)
    S.LowLeaders[Argument] = Held(S.LowLeaders.lookup(Leader));
  findTwins(F, S);
  if (S.Leaders.empty())
    return;
  // Locations hold leaders, and so the moves are looked up by them.
  decltype(S.NarrowMoves) Moves;
  for (auto &[Key, Results] : S.NarrowMoves) {
    auto [V, Bits, Name] = Key;
    auto It = S.Leaders.find(V);
    std::vector<Value *> &Same =
        Moves[{It == S.Leaders.end() ? V : It->second, Bits, Name}];
    Same.insert(Same.end(), Results.begin(), Results.end());
  }
  S.NarrowMoves = std::move(Moves);
}

ValueFlowCheck::~ValueFlowCheck() = default;

// The register values of the allocated function that live into each block.
static DenseMap<const Block *, DenseSet<Value *>>
computeLiveIns(MIFunction &F) {
  DenseMap<const Block *, DenseSet<Value *>> Uses, Definitions, LiveIn;
  for (Block *B : F.Blocks) {
    DenseSet<Value *> &Defined = Definitions[B], &Used = Uses[B];
    Defined.insert(B->Arguments.begin(), B->Arguments.end());
    auto Read = [&](Value *V) {
      if (!Defined.count(V) && isRegisterValue(V))
        Used.insert(V);
    };
    for (Operation *Op : B->Operations) {
      for (Operand *O : Op->Operands)
        Read(O->get());
      Defined.insert(Op->Results.begin(), Op->Results.end());
    }
    for (BlockEdge *Edge : B->Outs)
      for (Operand *O : Edge->Operands)
        Read(O->get());
    LiveIn[B];
  }
  std::deque<Block *> Worklist(F.Blocks.rbegin(), F.Blocks.rend());
  DenseSet<Block *> Queued(F.Blocks.begin(), F.Blocks.end());
  while (!Worklist.empty()) {
    Block *B = Worklist.front();
    Worklist.pop_front();
    Queued.erase(B);
    DenseSet<Value *> Live = Uses[B];
    for (Block *Successor : B->successors())
      for (Value *V : LiveIn[Successor])
        if (!Definitions[B].count(V))
          Live.insert(V);
    if (Live.size() == LiveIn[B].size())
      continue;
    LiveIn[B] = std::move(Live);
    for (Block *Predecessor : B->predecessors())
      if (Queued.insert(Predecessor).second)
        Worklist.push_back(Predecessor);
  }
  return LiveIn;
}

namespace {
// How far a lost value is traced back, in steps.
constexpr unsigned TraceLimit = 12;

struct Checker {
  MIFunction &F;
  const ValueFlowCheck::Snapshot &S;
  RegAllocTarget &Target;
  DenseMap<const Block *, DenseSet<Value *>> LiveIns;
  DenseMap<const Block *, FlowState> ExitStates;
  std::vector<std::string> Errors;
  // Where each value that holds no known value came from, for messages.
  DenseMap<const Value *, std::string> Origins;
  // The state being checked, for messages.
  FlowState *Current = nullptr;
  // The original operations that a replacement took the place of.
  DenseSet<const Operation *> Replaced;
  DenseMap<const Value *, Source> Sources;
  // The error reported for each wrong value, and how many more reads of it
  // there were.
  DenseMap<const Value *, unsigned> Reported;
  MapVector<const Value *, unsigned> Repeats;
  DenseSet<const Value *> Traced;
  // Every spill slot the function stores to.
  SetVector<StackObject *> Slots;
  // The widths of the narrow transfers that left a truncated value.
  std::set<unsigned> Truncations;
  // The values that a location of the block being walked may hold: the others
  // have no copy to make stale.
  DenseSet<const Value *> Present;
  bool Numbered = false;

  Checker(MIFunction &F, const ValueFlowCheck::Snapshot &S,
          RegAllocTarget &Target)
      : F(F), S(S), Target(Target), LiveIns(computeLiveIns(F)) {
    for (auto &Entry : S.LowLeaders)
      if (Entry.second.Bits)
        Truncations.insert(Entry.second.Bits);
    // Of every narrow move that may come, before the first join.
    for (Block *B : F.Blocks)
      for (Operation *Op : B->Operations) {
        ValueTransfer Transfer;
        if (Target.classify(*Op, Transfer) && Transfer.Bits)
          Truncations.insert(Transfer.Bits);
      }
  }

  std::string name(const Value *V) {
    auto It = S.Names.find(V);
    if (It != S.Names.end())
      return It->second;
    if (!Numbered)
      F.numberValues(printedOperations(F));
    Numbered = true;
    // The prime tells an added %5 from the %5 of before.
    return printedName(F, *V) + "'";
  }
  std::string name(Held H) {
    std::string Name = name(H.V);
    if (H.Bits)
      Name += " (low " + utostr(H.Bits) + " bits)";
    return Name;
  }

  Held truncated(Held H, unsigned Bits) {
    unsigned Width = Target.getMovedBits(*H.V);
    if (Width && Width <= Bits && (!H.Bits || H.Bits >= Width))
      return {H.V};
    if (H.Bits)
      return H.Bits <= Bits ? H : Held{H.V, Bits};
    Truncations.insert(Bits);
    return {H.V, Bits};
  }
  // What a transfer of the low Bits bits, all for 0, leaves of C.
  Contents truncate(const Contents &C, unsigned Bits) {
    if (!Bits)
      return C;
    Contents Result;
    for (Held H : C)
      add(Result, truncated(H, Bits));
    return Result;
  }
  // C, which an added move of Bits bits left, with the results of the
  // original moves of the same bits and opcode of each of them; for a store
  // or load, without Name, of any opcode.
  Contents narrowMoved(Contents C, unsigned Bits, const OperationName *Name) {
    if (!Bits || S.NarrowMoves.empty())
      return C;
    Contents Result = C;
    for (Held H : C) {
      if (H.Bits && H.Bits != Bits)
        continue;
      for (auto It = S.NarrowMoves.lower_bound({H.V, Bits, Name}),
                End = S.NarrowMoves.end();
           It != End && std::get<0>(It->first) == H.V &&
           std::get<1>(It->first) == Bits &&
           (!Name || std::get<2>(It->first) == Name);
           ++It)
        for (Value *Same : It->second) {
          add(Result, {Same});
          Present.insert(Same);
        }
    }
    return Result;
  }
  // Result was just moved from the low bits of another value: every location
  // that holds those holds the low bits of Result, but maybe not what the
  // move clears above them.
  void spreadNarrowMove(FlowState &State, Value *Result) {
    auto It = S.NarrowSources.find(Result);
    if (It == S.NarrowSources.end())
      return;
    Value *Source = leader(It->second.V);
    unsigned Bits = It->second.Bits;
    auto Spread = [&](Contents &C) {
      if (none_of(C, [&](Held H) {
            return H.V == Source && (!H.Bits || H.Bits >= Bits);
          }))
        return;
      add(C, {Result, Bits});
      Truncations.insert(Bits);
    };
    for (auto &Entry : State.Values)
      Spread(Entry.second);
    for (auto &Entry : State.Slots)
      Spread(Entry.second);
    Present.insert(Result);
  }
  // C and the truncations of each of them that it implies.
  Contents withLowBits(const Contents &C) {
    Contents Implied = C;
    for (Held H : C)
      for (unsigned Bits : Truncations) {
        if (!H.Bits)
          add(Implied, truncated(H, Bits));
        else if (Bits < H.Bits)
          add(Implied, {H.V, Bits});
      }
    return Implied;
  }

  // What an instruction that makes V anew leaves: maybe not the bits above it.
  Held remade(Value *V) {
    unsigned Bits = Target.getValueBits(*V);
    if (Bits == Target.getMovedBits(*V))
      return {V};
    Truncations.insert(Bits);
    return {V, Bits};
  }

  // The value that locations hold where they hold V.
  Value *leader(Value *V) const {
    auto It = S.Leaders.find(V);
    return It == S.Leaders.end() ? V : It->second;
  }

  // Whether a read of the low Bits bits, all for 0, of a location holding C
  // finds V.
  bool holds(const Contents &C, Value *V, unsigned Bits) const {
    V = leader(V);
    auto Reaches = [&](unsigned Width) {
      return !Width || (Bits && Width >= Bits);
    };
    Held Low = S.LowLeaders.lookup(V);
    return any_of(C, [&](Held H) {
      return Reaches(H.Bits) &&
             (H.V == V || (Low.V && Reaches(Low.Bits) &&
                           S.LowLeaders.lookup(H.V).V == Low.V));
    });
  }

  // The same for an instruction, which reads nothing of value above what V
  // has.
  bool finds(const Contents &C, Value *V, unsigned Bits) {
    unsigned Width = Target.getValueBits(*V);
    if (Width != Target.getMovedBits(*V) && (!Bits || Bits > Width))
      Bits = Width;
    return holds(C, V, Bits);
  }

  std::string describeContents(const Contents &C) {
    if (C.empty())
      return "nothing known";
    std::vector<std::string> Names;
    // Of each value the widest part, which comes first if whole, else last.
    for (unsigned I = 0, E = C.size(); I != E; ++I) {
      if (I && !C[I - 1].Bits && C[I - 1].V == C[I].V) {
        while (I + 1 != E && C[I + 1].V == C[I].V)
          ++I;
        continue;
      }
      while (C[I].Bits && I + 1 != E && C[I + 1].V == C[I].V)
        ++I;
      Names.push_back(name(C[I]));
    }
    sort(Names);
    return "{" + llvm::join(Names, ", ") + "}";
  }

  // Visit what is computed from V that a location may hold for a twin of it.
  void forEachDerived(const Value *V, function_ref<void(Value *)> Visit) {
    SmallVector<const Value *, 8> Pending = {V};
    SmallPtrSet<const Value *, 8> Seen = {V};
    while (!Pending.empty()) {
      auto It = S.Derived.find(Pending.pop_back_val());
      if (It == S.Derived.end())
        continue;
      for (Value *Result : It->second)
        if (Seen.insert(Result).second) {
          Visit(Result);
          Pending.push_back(Result);
        }
    }
  }

  // A new instance of V makes every copy of the old one stale, and what was
  // computed from it.
  void kill(FlowState &State, Value *V) {
    remove(State, V);
    forEachDerived(V, [&](Value *Result) { remove(State, Result); });
  }
  void remove(FlowState &State, Value *V) {
    if (S.InvariantValues.count(V) || !Present.count(V))
      return;
    auto Remove = [&](Contents &C) {
      auto First = std::lower_bound(C.begin(), C.end(), Held{V});
      auto Last = First;
      while (Last != C.end() && Last->V == V)
        ++Last;
      C.erase(First, Last);
    };
    for (auto &Entry : State.Values)
      Remove(Entry.second);
    for (auto &Entry : State.Slots)
      Remove(Entry.second);
  }

  // What a location holds at the top of B, given what it holds at the end of
  // each incoming edge, null where that is not known yet: what every edge
  // agrees on, less the original arguments of B, which reach their block again
  // as a previous instance, plus each original argument whose incoming value
  // every edge carries.
  Contents join(Block &B,
                function_ref<const Contents *(BlockEdge &)> GetContents) {
    auto OwnIt = S.Arguments.find(&B);
    ArrayRef<Value *> Own;
    if (OwnIt != S.Arguments.end())
      Own = OwnIt->second;
    bool Known = false;
    Contents Result;
    SmallVector<Value *, 4> Matched(Own.begin(), Own.end());
    // The same for the low bits of each.
    SmallVector<Held, 8> MatchedLow;
    for (Value *Argument : Own)
      for (unsigned Bits : Truncations)
        if (unsigned Width = Target.getMovedBits(*Argument);
            !Width || Bits < Width)
          MatchedLow.push_back({Argument, Bits});
    for (BlockEdge *Edge : B.Ins) {
      const Contents *At = GetContents(*Edge);
      if (!At)
        continue;
      Contents Incoming = Truncations.empty() ? *At : withLowBits(*At);
      Result = Known ? intersect(Result, Incoming) : Incoming;
      Known = true;
      auto Expected = S.Incoming.find(Edge);
      if (Expected == S.Incoming.end()) {
        Matched.clear();
        MatchedLow.clear();
        continue;
      }
      // An arbitrary incoming value leaves the argument undefined on that
      // edge: whatever the edge carries will do.
      erase_if(Matched, [&](Value *Argument) {
        auto It = Expected->second.find(Argument);
        return It != Expected->second.end() &&
               !holds(Incoming, It->second, Target.getMovedBits(*Argument));
      });
      erase_if(MatchedLow, [&](Held H) {
        auto It = Expected->second.find(H.V);
        return It != Expected->second.end() &&
               !holds(Incoming, It->second, H.Bits);
      });
    }
    SmallPtrSet<const Value *, 8> Stale(Own.begin(), Own.end());
    for (Value *Argument : Own)
      forEachDerived(Argument, [&](Value *V) { Stale.insert(V); });
    erase_if(Result, [&](Held H) { return Stale.contains(H.V); });
    for (Held H : MatchedLow)
      add(Result, {leader(H.V), H.Bits});
    for (Value *Argument : Matched)
      add(Result, {leader(Argument)});
    return Result;
  }

  FlowState entryState(Block &B) {
    FlowState State;
    auto OwnIt = S.Arguments.find(&B);
    ArrayRef<Value *> Own;
    if (OwnIt != S.Arguments.end())
      Own = OwnIt->second;
    if (&B == &F.getEntry()) {
      for (Value *Argument : Own)
        State.Values[Argument] = only(Argument);
      return State;
    }
    DenseMap<const BlockEdge *, const FlowState *> States;
    bool Known = false;
    for (BlockEdge *Edge : B.Ins) {
      auto It = ExitStates.find(Edge->Source);
      States[Edge] = It == ExitStates.end() ? nullptr : &It->second;
      Known |= It != ExitStates.end();
    }
    if (!Known)
      return State;
    for (Value *V : LiveIns[&B]) {
      Contents C = join(B, [&](BlockEdge &Edge) -> const Contents * {
        const FlowState *Exit = States[&Edge];
        return Exit ? &get(*Exit, V) : nullptr;
      });
      if (!C.empty())
        State.Values[V] = std::move(C);
    }
    // A slot that no predecessor has filled so far may still hold an
    // argument of this block: the edges not seen yet may fill it.
    SetVector<StackObject *> Filled;
    if (!Own.empty())
      Filled = Slots;
    else
      for (auto &Entry : States)
        if (Entry.second)
          for (auto &Slot : Entry.second->Slots)
            Filled.insert(const_cast<StackObject *>(Slot.first));
    for (StackObject *Slot : Filled) {
      Contents C = join(B, [&](BlockEdge &Edge) -> const Contents * {
        const FlowState *Exit = States[&Edge];
        return Exit ? &get(*Exit, Slot) : nullptr;
      });
      if (!C.empty())
        State.Slots[Slot] = std::move(C);
    }
    for (Value *Argument : B.Arguments) {
      if (!isRegisterValue(Argument))
        continue;
      unsigned Index = Argument->Number;
      auto Joined = [&] {
        return join(B, [&](BlockEdge &Edge) -> const Contents * {
          const FlowState *Exit = States[&Edge];
          return Exit ? &get(*Exit, Edge.Operands[Index]->get()) : nullptr;
        });
      };
      if (is_contained(Own, Argument)) {
        // checkEdges() has every edge pass the argument, but maybe not what is
        // above it in the register.
        Held H = remade(Argument);
        H.V = leader(Argument);
        if (H.Bits)
          for (Held In : Joined())
            if (In.V == H.V && H.Bits && (!In.Bits || In.Bits > H.Bits))
              H.Bits = In.Bits;
        State.Values[Argument] = {H};
        continue;
      }
      State.Values[Argument] = Joined();
      Origins[Argument] = ("argument of " + B.Name).str();
      Sources[Argument] = {Source::Joined, nullptr, nullptr, &B, Index};
    }
    return State;
  }

  // The values whose register holds what Store writes, as far as it writes
  // it.
  Contents storedConstant(const ValueTransfer &Store) {
    uint64_t Mask = Store.Bits && Store.Bits < 64
                        ? (uint64_t(1) << Store.Bits) - 1
                        : ~uint64_t(0);
    Contents Values;
    for (auto &[Constant, Results] : S.RegisterConstants)
      if ((Constant & Mask) == Store.Constant)
        for (Held H : Results)
          add(Values, remade(H.V));
    return truncate(Values, Store.Bits);
  }

  void rematerialized(Operation &Op, FlowState &State) {
    std::vector<const Recipe *> Candidates;
    if (isInvariant(Op)) {
      CSEKey Properties;
      Properties.addProperties(Op);
      auto It = S.Invariant.find(Op.Name);
      if (It != S.Invariant.end())
        for (const Recipe &R : It->second)
          if (R.Properties.str() == Properties.str() &&
              R.Results.size() == Op.Results.size())
            Candidates.push_back(&R);
      SmallVector<const OperationName *, 2> Recreated;
      Target.getRecreated(Op, Recreated);
      for (const OperationName *Name : Recreated)
        if (auto Other = S.Invariant.find(Name); Other != S.Invariant.end())
          for (const Recipe &R : Other->second)
            Candidates.push_back(&R);
    }
    for (Value *Result : Op.Results) {
      if (!isRegisterValue(Result))
        continue;
      Contents &C = State.Values[Result];
      C.clear();
      for (const Recipe *R : Candidates)
        C.push_back(remade(R->Results[Result->Number]));
      sort(C);
      C.erase(std::unique(C.begin(), C.end()), C.end());
      Origins[Result] = "inserted " + describe(Op);
    }
  }

  void transfer(Block &B, FlowState &State, bool Check) {
    Present.clear();
    for (auto &Entry : State.Values)
      for (Held H : Entry.second)
        Present.insert(H.V);
    for (auto &Entry : State.Slots)
      for (Held H : Entry.second)
        Present.insert(H.V);
    auto Define = [&](Operation &Op) {
      // Not isRegisterValue(): an arbitrary value read in several places
      // looks uncommitted once only its spill store, beside it, reads it.
      for (Value *Result : Op.Results)
        if (S.Definitions.count(Result)) {
          kill(State, Result);
          State.Values[Result] = only(Result);
          if (auto It = S.Twins.find(Result); It != S.Twins.end())
            for (Value *Twin : It->second) {
              add(State.Values[Result], Held{Twin});
              Present.insert(Twin);
            }
          spreadNarrowMove(State, Result);
        }
      // A move also leaves what its operand holds, as far as it moves it, and
      // so what other moves of the same leave: edge moves may merge them.
      ValueTransfer Transfer;
      if (!Target.classify(Op, Transfer) ||
          Transfer.Kind != ValueTransfer::Move)
        return;
      for (auto [Operand, Result] : Transfer.Moves) {
        Contents Moved =
            narrowMoved(truncate(get(State, Op.Operands[Operand]->get()),
                                 Transfer.Bits),
                        Transfer.Bits, Op.Name);
        for (Held H : Moved) {
          add(State.Values[Op.Results[Result]], H);
          Present.insert(H.V);
        }
      }
    };
    for (Operation *Op : B.Operations) {
      auto Expected = S.Operands.find(Op);
      if (Expected != S.Operands.end()) {
        if (Check)
          checkOperation(*Op, Expected->second, State);
        // Equal invariant operations compute equal values, and one may stand
        // in for others that edge moves merged.
        if (any_of(Op->Results,
                   [&](Value *R) { return S.InvariantValues.count(R); }))
          rematerialized(*Op, State);
        else
          Define(*Op);
        continue;
      }
      const Operation *Original = nullptr;
      for (Value *Result : Op->Results) {
        Original = S.Definitions.lookup(Result);
        if (!Original)
          Original = S.Producers.lookup(Result);
        if (Original)
          break;
      }
      if (Original) {
        Replaced.insert(Original);
        if (Check)
          checkReplacement(*Op, *Original, State);
        Define(*Op);
        continue;
      }
      ValueTransfer Transfer;
      if (!Target.classify(*Op, Transfer)) {
        rematerialized(*Op, State);
        continue;
      }
      switch (Transfer.Kind) {
      case ValueTransfer::Move: {
        // All operands are read before any result is written.
        SmallVector<Contents, 2> Moved;
        for (auto [Operand, Result] : Transfer.Moves)
          Moved.push_back(get(State, Op->Operands[Operand]->get()));
        for (auto [Move, C] : zip(Transfer.Moves, Moved)) {
          Value *Result = Op->Results[Move.second];
          State.Values[Result] =
              narrowMoved(truncate(C, Transfer.Bits), Transfer.Bits, Op->Name);
          Origins[Result] = describe(*Op);
          Sources[Result] = {Source::Moved, Op->Operands[Move.first]->get()};
        }
        break;
      }
      case ValueTransfer::SlotStore:
        State.Slots[Transfer.Slot] = narrowMoved(
            truncate(get(State, Op->Operands[Transfer.Moves[0].first]->get()),
                     Transfer.Bits),
            Transfer.Bits, nullptr);
        break;
      case ValueTransfer::SlotConstant:
        State.Slots[Transfer.Slot] = storedConstant(Transfer);
        break;
      case ValueTransfer::SlotLoad: {
        Value *Result = Op->Results[Transfer.Moves[0].second];
        State.Values[Result] =
            narrowMoved(truncate(get(State, Transfer.Slot), Transfer.Bits),
                        Transfer.Bits, nullptr);
        Origins[Result] = "reload by " + describe(*Op);
        Sources[Result] = {Source::Loaded, nullptr, Transfer.Slot, &B};
        break;
      }
      }
    }
  }

  void checkOperation(Operation &Op, ArrayRef<Value *> Expected,
                      FlowState &State) {
    std::string Where = (Op.Parent->Name + ": " + describe(Op)).str();
    unsigned NumOperands = Op.Operands.size();
    if (NumOperands != Expected.size()) {
      Errors.push_back(Where + " has " + utostr(NumOperands) + " operands, " +
                       utostr(Expected.size()) + " before allocation");
      return;
    }
    auto Finds = [&](unsigned Position, unsigned Index) {
      return !Expected[Position] ||
             finds(get(State, Op.Operands[Index]->get()), Expected[Position],
                   Target.getOperandBits(Op, Index));
    };
    auto HoldsSwapped = [&](unsigned First, unsigned Second) {
      for (unsigned I = 0, E = Expected.size(); I != E; ++I)
        if (!Finds(I, I == First ? Second : I == Second ? First : I))
          return false;
      return true;
    };
    if (HoldsSwapped(0, 0))
      return;
    if (auto It = S.Commutable.find(&Op); It != S.Commutable.end())
      for (auto [First, Second] : It->second)
        if (HoldsSwapped(First, Second))
          return;
    for (unsigned I = 0, E = Expected.size(); I != E; ++I)
      if (!Finds(I, I))
        mismatch(Where + " operand " + utostr(I), Expected[I],
                 Op.Operands[I]->get());
  }

  // Op took the place of Original and reads its operands from registers,
  // spill slots or constant memory.
  void checkReplacement(Operation &Op, const Operation &Original,
                        FlowState &State) {
    ArrayRef<Value *> Expected = S.Operands.find(&Original)->second;
    const OperationName &Name = *S.OperationNames.lookup(&Original);
    auto GetContents = [&](const OperandSource &Read) -> const Contents & {
      switch (Read.Kind) {
      case OperandSource::SlotRead:
        return get(State, Read.Slot);
      case OperandSource::ConstantRead: {
        auto It = S.ConstantReads.find(Read.Key);
        return It == S.ConstantReads.end() ? unknown() : It->second;
      }
      case OperandSource::Operand:
        if (Read.Index < Op.Operands.size())
          return get(State, Op.Operands[Read.Index]->get());
        return unknown();
      case OperandSource::None:
        return unknown();
      }
      llvm_unreachable("covered switch");
    };
    auto Found = [&](Value *V, const OperandSource &Read) {
      if (!V)
        return true;
      unsigned Bits = 0;
      if (Read.Kind == OperandSource::SlotRead)
        Bits = Read.Bits;
      else if (Read.Kind == OperandSource::Operand &&
               Read.Index < Op.Operands.size())
        Bits = Target.getOperandBits(Op, Read.Index);
      return finds(GetContents(Read), V, Bits);
    };
    std::vector<std::vector<OperandSource>> Mappings;
    Target.getReplacementOperands(Name, Op, Mappings);
    auto At = [](ArrayRef<OperandSource> Mapping, unsigned Index) {
      return Index < Mapping.size() ? Mapping[Index] : OperandSource();
    };
    for (ArrayRef<OperandSource> Mapping : Mappings) {
      bool All = true;
      for (unsigned I = 0, E = Expected.size(); I != E && All; ++I)
        All = Found(Expected[I], At(Mapping, I));
      if (All)
        return;
    }
    std::string Where =
        (Op.Parent->Name + ": " + describe(Op) + " replacing " + Name.Name)
            .str();
    if (Mappings.empty()) {
      Errors.push_back(Where + " is not a known replacement");
      return;
    }
    for (unsigned I = 0, E = Expected.size(); I != E; ++I) {
      OperandSource Read = At(Mappings[0], I);
      Value *V = Expected[I];
      if (Found(V, Read))
        continue;
      if (Read.Kind == OperandSource::Operand &&
          Read.Index >= Op.Operands.size())
        Read = OperandSource();
      std::string Start =
          Where + " operand " + utostr(I) + ": expected " + name(V) + ", ";
      switch (Read.Kind) {
      case OperandSource::SlotRead: {
        std::string Message = Start + "read from a slot holding " +
                              describeContents(GetContents(Read));
        for (const std::string &Line : traceSlot(*Read.Slot, *Op.Parent, V))
          Message += "\n    " + Line;
        Errors.push_back(std::move(Message));
        break;
      }
      case OperandSource::None:
        Errors.push_back(Start + "not read");
        break;
      case OperandSource::ConstantRead:
        Errors.push_back(Start + "read from constant memory holding " +
                         describeContents(GetContents(Read)));
        break;
      case OperandSource::Operand:
        mismatch(Where + " operand " + utostr(I), V,
                 Op.Operands[Read.Index]->get());
        break;
      }
    }
  }

  // Report that Actual does not hold Expected, with how it lost it: once per
  // wrong value, counting the other reads of it.
  void mismatch(const std::string &Where, Value *Expected, Value *Actual,
                const Contents *Holding = nullptr) {
    if (Reported.count(Actual)) {
      ++Repeats[Actual];
      return;
    }
    Contents C = Holding ? *Holding : get(*Current, Actual);
    Reported[Actual] = Errors.size();
    Value *Leader = leader(Expected);
    std::string Message = Where + ": expected " + name(Expected);
    if (Leader != Expected)
      Message += " (equal to " + name(Leader) + ")";
    Message += ", got " + name(Actual);
    if (auto It = Origins.find(Actual); It != Origins.end())
      Message += " (" + It->second + ")";
    Message += " holding " + describeContents(C);
    for (const std::string &Line : trace(Actual, Expected))
      Message += "\n    " + Line;
    Errors.push_back(std::move(Message));
  }

  // Where V should have received Expected and did not.
  std::vector<std::string> trace(Value *V, Value *Expected) {
    Expected = leader(Expected);
    std::vector<std::string> Lines;
    for (unsigned Step = 0; Step != TraceLimit; ++Step) {
      if (!Traced.insert(V).second) {
        Lines.push_back(name(V) + ": traced above");
        break;
      }
      auto It = Sources.find(V);
      if (It == Sources.end())
        break;
      const Source &From = It->second;
      if (From.Kind == Source::Moved) {
        V = From.From;
        continue;
      }
      if (From.Kind == Source::Loaded) {
        Lines.push_back((name(V) + " is reloaded in " + From.B->Name).str());
        append_range(Lines, traceSlot(*From.Slot, *From.B, Expected));
        break;
      }
      std::vector<std::string> Parts;
      Value *Lost = nullptr;
      for (BlockEdge *Edge : From.B->Ins) {
        Value *Incoming = Edge->Operands[From.Index]->get();
        auto Exit = ExitStates.find(Edge->Source);
        const Contents &C =
            Exit == ExitStates.end() ? unknown() : get(Exit->second, Incoming);
        Parts.push_back(("from " + Edge->Source->Name + " " + name(Incoming) +
                         " " + describeContents(C))
                            .str());
        if (!Lost && !contains(C, {Expected}))
          Lost = Incoming;
      }
      Lines.push_back((name(V) + " joins at " + From.B->Name + ": " +
                       llvm::join(Parts, ", "))
                          .str());
      if (!Lost || Lost == V)
        break;
      V = Lost;
    }
    return Lines;
  }

  Block *definitionBlock(Value *V) {
    if (isa<Block>(V->Owner))
      return S.ArgumentBlocks.lookup(V);
    const Operation *Definition = S.Definitions.lookup(V);
    return Definition ? Definition->Parent : nullptr;
  }

  // A path on which the slot read in B does not receive Expected: back from B
  // over predecessors that do not supply it, to where Expected is defined or
  // the function is entered.
  std::vector<std::string> traceSlot(StackObject &Slot, Block &B,
                                     Value *Expected) {
    Expected = leader(Expected);
    if (contains(get(entryState(B), &Slot), {Expected}))
      return {("the slot holds it at the top of " + B.Name +
               " and is overwritten before the read")
                  .str()};
    Block *Definition = definitionBlock(Expected);
    DenseMap<Block *, Block *> Previous;
    Previous[&B] = nullptr;
    std::deque<Block *> Worklist{&B};
    Block *Start = nullptr;
    while (!Worklist.empty()) {
      Block *Current = Worklist.front();
      Worklist.pop_front();
      if (Current == Definition || Current->Ins.empty()) {
        Start = Current;
        break;
      }
      for (BlockEdge *Edge : Current->Ins) {
        Block *From = Edge->Source;
        auto Exit = ExitStates.find(From);
        if (Previous.count(From) || Exit == ExitStates.end() ||
            contains(get(Exit->second, &Slot), {Expected}))
          continue;
        Previous[From] = Current;
        Worklist.push_back(From);
      }
    }
    if (!Start)
      return {"the slot loses it around a cycle"};
    std::vector<std::string> Names;
    for (Block *On = Start; On; On = Previous.lookup(On))
      Names.push_back(On->Name.str());
    std::string Where = (Start == Definition ? "from its definition in "
                                             : "from function entry ") +
                        Names[0];
    if (Names.size() > 8) {
      Names.erase(Names.begin() + 4, Names.end() - 3);
      Names.insert(Names.begin() + 4, "...");
    }
    return {"no store to the slot on the path " + Where + ": " +
            llvm::join(Names, " -> ")};
  }

  // Each original argument receives its original incoming value.
  void checkEdges(Block &B, FlowState &State) {
    for (BlockEdge *Edge : B.Outs) {
      auto Expected = S.Incoming.find(Edge);
      Block &Dest = *Edge->Dest;
      auto Arguments = S.Arguments.find(&Dest);
      if (Arguments == S.Arguments.end())
        continue;
      std::string Where = ("edge " + B.Name + " -> " + Dest.Name).str();
      for (Value *Argument : Arguments->second) {
        // The uses of a removed argument are checked instead.
        if (Argument->Number >= Dest.Arguments.size() ||
            Dest.Arguments[Argument->Number] != Argument)
          continue;
        if (Expected == S.Incoming.end()) {
          Errors.push_back(Where + " is new and feeds original argument " +
                           name(Argument));
          continue;
        }
        auto It = Expected->second.find(Argument);
        if (It == Expected->second.end())
          continue;
        Value *V = Edge->Operands[Argument->Number]->get();
        const Contents &C = get(State, V);
        if (!finds(C, It->second, Target.getValueBits(*Argument)))
          mismatch(Where + " argument " + name(Argument), It->second, V, &C);
      }
    }
  }

  void run() {
    for (Block *B : F.Blocks)
      for (Operation *Op : B->Operations) {
        ValueTransfer Transfer;
        if (!S.Operands.count(Op) && Target.classify(*Op, Transfer) &&
            (Transfer.Kind == ValueTransfer::SlotStore ||
             Transfer.Kind == ValueTransfer::SlotConstant))
          Slots.insert(Transfer.Slot);
      }
    ReversePostOrderTraversal<MIFunction *> Order(&F);
    std::deque<Block *> Worklist(Order.begin(), Order.end());
    DenseSet<Block *> Queued(Order.begin(), Order.end());
    while (!Worklist.empty()) {
      Block *B = Worklist.front();
      Worklist.pop_front();
      Queued.erase(B);
      FlowState State = entryState(*B);
      transfer(*B, State, false);
      auto Exit = ExitStates.find(B);
      if (Exit != ExitStates.end() && Exit->second == State)
        continue;
      ExitStates[B] = std::move(State);
      for (Block *Successor : B->successors())
        if (Queued.insert(Successor).second)
          Worklist.push_back(Successor);
    }
    for (Block *B : Order) {
      FlowState State = entryState(*B);
      Current = &State;
      transfer(*B, State, true);
      checkEdges(*B, State);
    }
    Current = nullptr;
    for (auto [V, Count] : Repeats) {
      std::string &Message = Errors[Reported[V]];
      Message.insert(std::min(Message.find('\n'), Message.size()),
                     "  (" + utostr(Count) + " more read" +
                         (Count > 1 ? "s" : "") + " of it)");
    }
    for (auto &Entry : S.Operands) {
      const Operation *Op = Entry.first;
      if (!Op->Parent && !S.Removable.count(Op) && !Replaced.count(Op))
        Errors.push_back(
            (S.OperationNames.lookup(Op)->Name +
             ", reading registers or ordered by state, was removed")
                .str());
    }
  }
};
} // namespace

std::vector<std::string> ValueFlowCheck::check() {
  Checker C(F, *Before, Target);
  C.run();
  return std::move(C.Errors);
}
