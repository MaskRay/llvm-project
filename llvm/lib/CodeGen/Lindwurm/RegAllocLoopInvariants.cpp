//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Carrying loop invariants in a register of their own through hot loops.
//
// Runs on scheduled MIR right before allocation. For each chosen value that a
// loop with one entering edge reads, the header gets a new argument that the
// entering edge passes the value and every other edge the argument itself,
// and the reads from the header on take the argument. Allocation places the
// argument like any other of a loop header, so the value is restored once on
// the way in and not at every read. The register demand of the loop bounds
// how many values it takes.
//
//===----------------------------------------------------------------------===//

#include "RegAllocParts.h"
#include <deque>

using namespace llvm;
using namespace llvm::lindwurm;

namespace {
using BlockSet = DenseSet<const Block *>;
using MemberCache = DenseMap<const Loop *, std::unique_ptr<BlockSet>>;

// Finds the definition of one variable that reaches a block, where every
// definition is written before the first read: a new block argument where a
// block has none, which goes again if its edges all pass one value. Only the
// blocks between the reads and the definitions are looked at.
class Reconstruction {
  Constraint Type;
  DenseMap<Block *, Value *> Values;
  std::deque<Value *> Pending, Trivial;
  // Per argument made, the values its edges pass other than itself, with the
  // number of edges passing each.
  DenseMap<Value *, SmallDenseMap<Value *, unsigned, 2>> Incoming;
  // Per value, the arguments its uses on edges feed, with the number of
  // such uses, in the order of the first of them.
  DenseMap<Value *, MapVector<Value *, unsigned>> Feeds;
  DenseMap<Value *, Value *> Replacements;

  Value *canonical(Value *V);
  Value *readLocal(Block &B);
  void fill(Value &Argument);
  void simplify(Value &Argument);

public:
  // Type is that of the arguments made.
  explicit Reconstruction(Constraint Type) : Type(Type) {}
  void write(Block &B, Value &V) { Values[&B] = canonical(&V); }
  Value &read(Block &B);
};
} // namespace

Value *Reconstruction::canonical(Value *V) {
  SmallVector<Value *, 4> Path;
  for (auto It = Replacements.find(V); It != Replacements.end();
       It = Replacements.find(V)) {
    Path.push_back(V);
    V = It->second;
  }
  for (Value *Previous : Path)
    Replacements[Previous] = V;
  return V;
}

Value *Reconstruction::readLocal(Block &B) {
  Value *&Known = Values[&B];
  if (Known)
    return Known = canonical(Known);
  Value &Argument = B.addArgument(Type);
  for (BlockEdge *Edge : B.Ins)
    while (Edge->Operands.size() < B.Arguments.size())
      Edge->addOperand();
  // Known before the predecessors are read, which may lead back here.
  Known = &Argument;
  Pending.push_back(&Argument);
  return &Argument;
}

void Reconstruction::fill(Value &Argument) {
  SmallDenseMap<Value *, unsigned, 2> Counts;
  for (BlockEdge *Edge : cast<Block>(Argument.Owner)->Ins) {
    Value *V = readLocal(*Edge->Source);
    Edge->Operands[Argument.Number]->set(V);
    ++Feeds[V][&Argument];
    if (V != &Argument)
      ++Counts[V];
  }
  Incoming[&Argument] = std::move(Counts);
  Trivial.push_back(&Argument);
}

// Replace Argument by the one value its edges pass besides itself, if that is
// so. The arguments it feeds may then be passed one value as well.
void Reconstruction::simplify(Value &Argument) {
  auto It = Incoming.find(&Argument);
  if (It == Incoming.end() || It->second.size() != 1)
    return;
  Value *Same = It->second.begin()->first;
  MapVector<Value *, unsigned> Fed;
  if (auto FedIt = Feeds.find(&Argument); FedIt != Feeds.end()) {
    Fed = std::move(FedIt->second);
    Feeds.erase(FedIt);
  }
  SmallVector<std::pair<Value *, unsigned>, 4> Users;
  for (auto &[User, Count] : Fed)
    if (User != &Argument && Incoming.count(User))
      Users.push_back({User, Count});
  MapVector<Value *, unsigned> &Into = Feeds[Same];
  for (auto [User, Count] : Users) {
    SmallDenseMap<Value *, unsigned, 2> &Counts = Incoming.find(User)->second;
    assert(Counts.lookup(&Argument) == Count);
    Counts.erase(&Argument);
    if (User != Same)
      Counts[Same] += Count;
    Into[User] += Count;
  }
  Argument.replaceAllUsesWith(*Same);
  removeBlockArgument(Argument);
  Replacements[&Argument] = Same;
  Incoming.erase(&Argument);
  for (auto &User : Users)
    Trivial.push_back(User.first);
}

Value &Reconstruction::read(Block &B) {
  Value *V = readLocal(B);
  while (!Pending.empty()) {
    Value *Argument = Pending.front();
    Pending.pop_front();
    fill(*Argument);
  }
  while (!Trivial.empty()) {
    Value *Argument = Trivial.front();
    Trivial.pop_front();
    simplify(*Argument);
  }
  return *canonical(V);
}

static double getWeight(const BlockFrequencies &Frequencies, const Block &B) {
  return std::min(Frequencies.get(B), 1000000.0);
}

// The blocks of L, those of the loops inside it included.
static const BlockSet &getMembers(const Loop &L, MemberCache &Cache) {
  auto It = Cache.find(&L);
  if (It != Cache.end())
    return *It->second;
  auto Members = std::make_unique<BlockSet>();
  for (Loop::Member M : L.Members) {
    if (auto *B = dyn_cast<Block *>(M)) {
      Members->insert(B);
      continue;
    }
    const BlockSet &Inner = getMembers(*cast<Loop *>(M), Cache);
    Members->insert(Inner.begin(), Inner.end());
  }
  return *(Cache[&L] = std::move(Members));
}

// The reads of V inside the loop, those of edges out of it included.
static SmallVector<Operand *, 8> getReads(const Value &V,
                                          const BlockSet &Members) {
  SmallVector<Operand *, 8> Reads;
  for (Operand &Use : V.uses())
    if (Members.count(Use.getReaderBlock()))
      Reads.push_back(&Use);
  return Reads;
}

// Whether the read wants one particular register.
static bool isFixed(const Operand &Use) {
  if (BlockEdge *Edge = Use.getEdge())
    return Edge->Dest->Arguments[Use.Number]->Type.Kind == Constraint::FixedReg;
  return Use.C.Kind == Constraint::FixedReg;
}

// Have the loop read a copy of the definition of V made on the way in.
static void rebuild(Value &V, const BlockSet &Members, BlockEdge &Entry,
                    RegAllocTarget &Target) {
  Value &Clone = Target.rematerialize(*Entry.Source->getTerminator(), V);
  for (Operand *Use : getReads(V, Members))
    Use->set(&Clone);
  if (!V.hasUses())
    removeOperation(*V.getDefiningOperation());
}

// Give V a new definition at the header of each of Loops and let every read
// take the nearest definition: after a loop its argument carries on where the
// loop is left, joined with the value by a new argument where a path around
// the loop meets it.
static void splitAtHeaders(Value &V, ArrayRef<Loop *> Loops,
                           RegAllocTarget &Target, MemberCache &Cache,
                           MapVector<Value *, CarriedValue> &Carried) {
  unsigned Class = Target.getCopyClass(V);
  assert(Class != NoClass);
  Constraint Type = Target.getStandInType(V, Class);
  SmallVector<Operand *, 16> Uses;
  for (Operand &Use : V.uses())
    Uses.push_back(&Use);
  Reconstruction SSA(Type);
  SSA.write(*V.getBlock(), V);
  SmallVector<std::pair<Loop *, Value *>, 4> Arguments;
  for (Loop *L : Loops) {
    Block &Header = *L->getHeader();
    Value &Argument = Header.addArgument(Type);
    for (BlockEdge *Edge : Header.Ins) {
      assert(Edge->Operands.size() == Argument.Number);
      Edge->addOperand();
    }
    SSA.write(Header, Argument);
    Arguments.push_back({L, &Argument});
  }
  for (Operand *Use : Uses)
    Use->set(&SSA.read(*Use->getReaderBlock()));
  for (auto [L, Argument] : Arguments) {
    const BlockSet &Members = getMembers(*L, Cache);
    Value *Entering = nullptr;
    for (BlockEdge *Edge : cast<Block>(Argument->Owner)->Ins) {
      Value &Incoming = SSA.read(*Edge->Source);
      Edge->Operands[Argument->Number]->set(&Incoming);
      if (&Incoming != Argument && !Members.count(Edge->Source))
        Entering = &Incoming;
    }
    assert(Entering && "nothing enters the loop");
    Carried[Argument] = {Entering, L};
  }
}

// Read V from memory in each instruction of Members that reads it and has a
// memory form for it; whether any did.
static bool foldReads(Value &V, const BlockSet &Members,
                      RegAllocTarget &Target) {
  SmallVector<Operand *, 8> Uses;
  for (Operand &Use : V.uses())
    Uses.push_back(&Use);
  bool Folded = false;
  for (Operand *Use : Uses) {
    Operation *Reader = Use->getOperation();
    if (!Reader || Use->get() != &V || !Members.count(Reader->Parent))
      continue;
    DenseMap<unsigned, unsigned> Moved;
    Folded |= Target.foldConstant(*Reader, Use->Number, V, Moved) != nullptr;
  }
  return Folded;
}

bool lindwurm::carryLoopInvariants(
    MIFunction &F, const Liveness &Live, const RegisterPressure &Pressure,
    const LoopTree &Loops,
    const BlockFrequencies &Frequencies, RegAllocTarget &Target,
    function_ref<bool(const Value &)> IsRematerializable,
    MapVector<Value *, CarriedValue> &Carried) {
  // A stand-in could flow along an abnormal edge into a block that is entered
  // with every register clobbered.
  for (const Block *B : F.Blocks)
    if (isDispatchBlock(*B))
      return false;
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  ArrayRef<PressureBank> Banks = Pressure.Banks;
  MemberCache Cache;
  DenseMap<const Value *, unsigned> Order;
  for (const Block *B : F.Blocks) {
    for (const Value *Argument : B->Arguments)
      Order.try_emplace(Argument, Order.size());
    for (const Operation *Op : B->Operations)
      for (const Value *Result : Op->Results)
        Order.try_emplace(Result, Order.size());
  }

  struct Choice {
    Loop *L;
    Value *V;
    bool Recipe;
    BlockEdge *Entry;
  };
  std::vector<Choice> Chosen, LeftOut;
  // The values that each loop or a loop around it carries.
  DenseMap<const Loop *, SmallPtrSet<const Value *, 4>> CarriedIn;
  DenseMap<const Loop *, RegUnits> LoopClobbers;

  // Outer loops choose first, of loops side by side the one nearest the
  // entry.
  SmallVector<Loop *, 8> Stack;
  auto PushInner = [&](const Loop &L) {
    unsigned Size = Stack.size();
    for (Loop::Member M : L.Members)
      if (auto *Inner = dyn_cast<Loop *>(M))
        Stack.push_back(Inner);
    std::reverse(Stack.begin() + Size, Stack.end());
  };
  PushInner(Loops.getRoot());
  while (!Stack.empty()) {
    Loop *L = Stack.pop_back_val();
    PushInner(*L);
    const BlockSet &Members = getMembers(*L, Cache);
    Block *Header = L->getHeader();
    SmallPtrSet<const Value *, 4> Outer = CarriedIn.lookup(L->Parent);
    CarriedIn[L] = Outer;
    BlockEdge *Entry = nullptr;
    unsigned NumEntries = 0;
    for (const Block *Member : Members)
      for (BlockEdge *Edge : Member->Ins)
        if (!Members.count(Edge->Source)) {
          Entry = Edge;
          ++NumEntries;
        }
    if (NumEntries != 1 || Entry->Dest != Header)
      continue;
    double EntryWeight = getWeight(Frequencies, *Entry->Source);
    if (getWeight(Frequencies, *Header) <= EntryWeight)
      continue;
    SmallVector<Value *, 16> LiveThrough;
    for (Value *V : Live.getLiveIn(*Header))
      if (V->Type.isRegister())
        LiveThrough.push_back(V);
    RegUnits Clobbered;
    for (const Block *Member : Members)
      for (const Operation *Op : Member->Operations)
        if (Op->hasTrait(Trait::Clobbers))
          Clobbered |= getClobberedUnits(*Op, Regs);
    LoopClobbers[L] = Clobbered;
    // The loop around L, if it passed the checks above and so carries values.
    auto Around = LoopClobbers.find(L->Parent);
    const BlockSet *Enclosing =
        Around != LoopClobbers.end() ? &getMembers(*L->Parent, Cache) : nullptr;

    struct Candidate {
      double Weight;
      unsigned Order;
      Value *V;
      bool Recipe;
    };
    SmallVector<Candidate, 8> Candidates;
    for (Value *V : LiveThrough) {
      if (Outer.count(V) || isArbitrary(V))
        continue;
      bool Recipe = IsRematerializable(*V);
      unsigned Class = Target.getCopyClass(*V);
      if (Class == NoClass)
        continue;
      // Allocation keeps the constants of a loop in registers that its calls
      // leave already. A copy made on the way in would get one they clobber
      // and be recreated on every round.
      const RegUnits &ClassUnits = Regs.getClassUnits(Class);
      if (Recipe && ClassUnits.intersects(Clobbered))
        continue;
      // An inner loop leaves a load from the constant pool in front of the
      // loop around it there, unless that loop clobbers its class: entering
      // the inner loop would repeat the load on every round of the outer one.
      const Operation *Def = V->getDefiningOperation();
      if (Recipe && Enclosing && Def && !Enclosing->count(Def->Parent) &&
          Target.isConstantPoolLoad(*Def) &&
          !ClassUnits.intersects(Around->second))
        continue;
      CompensatedSum Weight;
      for (Operand *Use : getReads(*V, Members))
        // A read in a fixed register of a value with a recipe gets a copy or
        // a definition of its own either way.
        if (!Recipe || !isFixed(*Use))
          Weight.add(getWeight(Frequencies, *Use->getReaderBlock()));
      if (Weight.get() > EntryWeight)
        Candidates.push_back({Weight.get(), Order.lookup(V), V, Recipe});
    }
    sort(Candidates, [](const Candidate &A, const Candidate &B) {
      return A.Weight != B.Weight ? A.Weight > B.Weight : A.Order < B.Order;
    });
    // The room of a loop is the size of the bank less the demand of what the
    // loop computes itself: its peak less the values living through it, of
    // which those that a loop around it carries keep their registers.
    for (unsigned Bank = 0, E = Banks.size(); Bank != E; ++Bank) {
      auto InBank = [&](const Value *V) {
        return Banks[Bank].domain(Regs, V->Type) != 0;
      };
      int Through = count_if(LiveThrough, InBank);
      int Peak = 0;
      for (const Block *Member : Members)
        Peak = std::max(Peak,
                        int(Pressure.Blocks.find(Member)->second[Bank].Count));
      int Room = int(Banks[Bank].Registers.size()) - (Peak - Through);
      for (const Value *V : LiveThrough)
        Room -= InBank(V) && Outer.count(V);
      for (const Candidate &C : Candidates) {
        if (!InBank(C.V))
          continue;
        if (Room <= 0) {
          if (C.Recipe)
            LeftOut.push_back({L, C.V, C.Recipe, Entry});
          continue;
        }
        Chosen.push_back({L, C.V, C.Recipe, Entry});
        CarriedIn[L].insert(C.V);
        --Room;
      }
    }
  }

  MapVector<Value *, SmallVector<Loop *, 2>> ByValue;
  for (const Choice &C : Chosen) {
    if (C.Recipe)
      rebuild(*C.V, getMembers(*C.L, Cache), *C.Entry, Target);
    else
      ByValue[C.V].push_back(C.L);
  }
  for (auto &[V, ValueLoops] : ByValue)
    splitAtHeaders(*V, ValueLoops, Target, Cache, Carried);
  bool Folded = false;
  for (const Choice &C : LeftOut)
    Folded |= foldReads(*C.V, getMembers(*C.L, Cache), Target);
  return !Chosen.empty() || Folded;
}
