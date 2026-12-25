//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Instruction scheduling: order the operations within each block.
//
// The order aims at low register pressure. It is libfirm's "normal" scheduler:
// evaluate an expression tree by computing the operand that needs the most
// registers first, and it needs as few registers as possible (Sethi-Ullman).
// Extra rules read the old value of a loop-carried block argument before its
// next value is computed, and keep chains of flags together.
//
// Afterwards no unspillable register such as EFLAGS is written while one of
// its values is live. Where reordering cannot achieve that, the value is
// computed again in front of its reader, by a hook of the target where it has
// something cheaper than a copy of the producer.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/Lindwurm/IdMap.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/Support/ErrorHandling.h"
#include <numeric>
#include <set>

using namespace llvm;
using namespace llvm::lindwurm;

uint64_t PressureBank::mask(const RegisterTable &Regs,
                            const RegUnits &Units) const {
  assert(Registers.size() <= 64);
  uint64_t Result = 0;
  for (unsigned I = 0, E = Registers.size(); I != E; ++I)
    if (Regs.getUnits(Registers[I]).intersects(Units))
      Result |= uint64_t(1) << I;
  return Result;
}

uint64_t PressureBank::domain(const RegisterTable &Regs,
                              const Constraint &C) const {
  bool Fixed = C.Kind == Constraint::FixedReg;
  if (!Fixed && C.Kind != Constraint::RegClass)
    return 0;
  auto &Domains = Fixed ? RegDomains : ClassDomains;
  unsigned Index = Fixed ? C.Reg : C.Class;
  if (Index >= Domains.size())
    Domains.resize(Index + 1);
  std::optional<uint64_t> &Domain = Domains[Index];
  if (!Domain)
    Domain = mask(Regs, Fixed ? Regs.getUnits(Index) : Regs.getClassUnits(Index));
  return *Domain;
}

namespace {
// Registers of each of which at most one value may be live: the allocator
// cannot save an unspillable one, and does not assign the others.
class RegisterSet {
  const RegisterTable &Regs;
  SmallVector<MCPhysReg, 2> Members;
  RegUnits Units;

public:
  RegisterSet(const RegisterTable &Regs, ArrayRef<MCPhysReg> List)
      : Regs(Regs), Members(List.begin(), List.end()) {
    // By name: the repairs of one register change what the next one sees.
    sort(Members, [&](MCPhysReg A, MCPhysReg B) {
      return Regs.getName(A) < Regs.getName(B);
    });
    for (MCPhysReg Reg : Members)
      Units |= Regs.getUnits(Reg);
  }
  const RegisterTable &getRegisters() const { return Regs; }
  ArrayRef<MCPhysReg> members() const { return Members; }
  bool empty() const { return Members.empty(); }

  // Whether a value of this type is in one of the registers.
  bool holds(const Constraint &Type) const {
    return Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(Type.Reg).intersects(Units);
  }
  // The members that share a unit with Other, one bit each.
  unsigned overlapping(const RegUnits &Other) const {
    unsigned Mask = 0;
    for (unsigned I = 0, E = Members.size(); I != E; ++I)
      if (Regs.getUnits(Members[I]).intersects(Other))
        Mask |= 1u << I;
    return Mask;
  }
  unsigned defined(const Operation &Op) const {
    RegUnits Defined;
    for (const Value *R : Op.Results)
      if (R->Type.Kind == Constraint::FixedReg)
        Defined |= Regs.getUnits(R->Type.Reg);
    return overlapping(Defined);
  }
  unsigned clobbered(const Operation &Op) const {
    return overlapping(getClobberedUnits(Op, Regs));
  }
};

// Where the operations of the block last looked at are in it.
class Positions {
  IdMap<unsigned> Index;

public:
  explicit Positions(const MIFunction &F) : Index(F.getNumOperationIds()) {}
  void setBlock(const Block &B) {
    for (unsigned I = 0, E = B.Operations.size(); I != E; ++I)
      Index[B.Operations[I]] = I;
  }
  void set(const Operation &Op, unsigned I) { Index[&Op] = I; }
  unsigned operator[](const Operation &Op) const { return Index.lookup(&Op); }
};
} // namespace

static std::string describeFailure(const Block &B, const Twine &Message) {
  return ("cannot schedule block ^" + B.Name + ": " + Message).str();
}

[[noreturn]] static void fail(const Block &B, const Twine &Message) {
  report_fatal_error(Twine(describeFailure(B, Message)));
}

static std::string describe(const Operation &Op) {
  std::string Text;
  raw_string_ostream OS(Text);
  for (const Value *R : Op.Results) {
    Op.getFunction().printValueName(OS, *R);
    OS << ' ';
  }
  OS << (Op.Results.empty() ? "" : "= ") << Op.Name->Name;
  return Text;
}

// The terminator of B, which need not be in last place yet.
static Operation &terminator(const Block &B) {
  for (Operation *Op : reverse(B.Operations))
    if (Op->hasTrait(Trait::Terminator))
      return *Op;
  fail(B, "a block with edges has no terminator");
}

// The operation that reads Use: an edge is read by the terminator.
static Operation &reader(const Operand &Use) {
  if (Operation *Op = Use.getOperation())
    return *Op;
  return terminator(*Use.getEdge()->Source);
}

static unsigned indexOf(const Block &B, const Operation &Op) {
  return find(B.Operations, &Op) - B.Operations.begin();
}

static void moveWithin(Block &B, unsigned From, unsigned To) {
  Operation *Op = B.Operations[From];
  B.Operations.erase(From);
  B.Operations.insert(B.getFunction().Alloc, To, Op);
}

// Where in B the results of Op are read; with InSet, only those that are in a
// register of Set, or only those that are not.
static SmallVector<unsigned, 8>
usePositions(const Block &B, const Operation &Op, const Positions &Index,
             const RegisterSet &Set, std::optional<bool> InSet) {
  SmallVector<unsigned, 8> Result;
  for (const Value *R : Op.Results) {
    if (InSet && Set.holds(R->Type) != *InSet)
      continue;
    for (Operand &Use : R->uses()) {
      Operation &Reader = reader(Use);
      if (Reader.Parent == &B)
        Result.push_back(Index[Reader]);
    }
  }
  return Result;
}

// Move an operation down, behind After, if nothing in between reads it.
static bool moveAfter(Block &B, unsigned Index, unsigned After,
                      const Positions &Pos, const RegisterSet &Set) {
  Operation *Op = B.Operations[Index];
  if (Op->hasTrait(Trait::Terminator) ||
      B.Operations[After]->hasTrait(Trait::Terminator))
    return false;
  for (unsigned Use : usePositions(B, *Op, Pos, Set, std::nullopt))
    if (Use <= After)
      return false;
  moveWithin(B, Index, After);
  return true;
}

// Move an operation up, in front of Before, if what it reads is there.
static bool moveEarlier(Block &B, unsigned Index, unsigned Before,
                        const Positions &Pos) {
  Operation *Op = B.Operations[Index];
  if (Op->hasTrait(Trait::Terminator))
    return false;
  for (Operand *O : Op->Operands) {
    Operation *Def = O->get()->getDefiningOperation();
    if (Def && Def->Parent == &B && Pos[*Def] >= Before)
      return false;
  }
  moveWithin(B, Index, Before);
  return true;
}

// Move the writes of a register of Set out of the live ranges of its values.
// The dependencies of the scheduler are those of SSA values; a definition of a
// physical register also must not come before the last use of the value
// before it.
static void fixRanges(Block &B, const RegisterSet &Set, Positions &Pos) {
  if (Set.empty())
    return;
  std::set<std::vector<Operation *>> SeenOrders;
  bool Moved = true;
  while (Moved) {
    Moved = false;
    Pos.setBlock(B);
    for (unsigned Index = 0, E = B.Operations.size(); Index != E && !Moved;
         ++Index) {
      Operation &Op = *B.Operations[Index];
      unsigned Fixed = Set.defined(Op);
      if (!Fixed)
        continue;
      SmallVector<unsigned, 8> Users = usePositions(B, Op, Pos, Set, true);
      if (Users.empty())
        continue;
      unsigned FirstUse = *min_element(Users), LastUse = *max_element(Users);
      unsigned Clobber = Index + 1;
      while (Clobber < LastUse &&
             !(Set.clobbered(*B.Operations[Clobber]) & Fixed))
        ++Clobber;
      if (Clobber >= LastUse)
        continue;
      // Preferably the definition goes right in front of its first use, which
      // also works where that is the terminator.
      if (Clobber < FirstUse && !Op.hasTrait(Trait::Terminator) &&
          none_of(
              usePositions(B, Op, Pos, Set, false),
              [&](unsigned Use) { return Use < FirstUse; })) {
        moveWithin(B, Index, FirstUse - 1);
        Moved = true;
        break;
      }
      // Where another result keeps the definition in its place, the clobber
      // waits until the value is dead.
      Moved = moveAfter(B, Clobber, LastUse, Pos, Set);
      if (Moved)
        break;
      // Two live values can also be put in a row by reading the older one
      // before the newer one is defined.
      sort(Users);
      const unsigned *Use =
          find_if(Users, [&](unsigned U) { return U > Clobber; });
      if (Use != Users.end())
        Moved = moveEarlier(B, *Use, Clobber, Pos);
    }
    // The moves of one value may undo those of another.
    if (Moved && !SeenOrders
                      .insert(std::vector<Operation *>(B.Operations.begin(),
                                                       B.Operations.end()))
                      .second)
      break;
  }
}

// Whether Op can be computed again where the flags it reads, if any, are
// still there: it has no effect, no state, and properties that are plain.
static bool isRepeatableLink(const Operation &Op) {
  if (Op.hasTrait(Trait::Terminator | Trait::Keep | Trait::Clobbers))
    return false;
  ArrayRef<PropertyField> Fields = Op.Name->Fields;
  for (unsigned I = 0, E = Fields.size(); I != E; ++I) {
    const Property &P = Op.Props[I];
    switch (Fields[I].Kind) {
    case PropertyKind::Int:
    case PropertyKind::ConditionCode:
    case PropertyKind::Clobbers:
      break;
    case PropertyKind::IntOrConstantAddress:
      if (P.IsAddress && P.Address.Address.TableBlock)
        return false;
      break;
    case PropertyKind::ConstantAddress:
    case PropertyKind::Address:
    case PropertyKind::RegClass:
      return false;
    }
  }
  return none_of(Op.Operands,
                 [](const Operand *O) {
                   return !O->get() || O->get()->Type.isState();
                 }) &&
         none_of(Op.Results, [](const Value *R) { return R->Type.isState(); });
}

// Whether the definition of Result can be repeated for its flags. Its other
// results may be live on the original.
static bool isRepeatable(const Value &Result, const RegisterSet &Set) {
  const Operation *Op = Result.getDefiningOperation();
  return Op && isRepeatableLink(*Op) &&
         all_of(Op->Results, [&](const Value *R) {
           return R == &Result || !Set.holds(R->Type);
         });
}

// Whether that takes no other operation: flag inputs would need a repair of the
// copy in turn.
static bool isClonableDefinition(const Value &Result, const RegisterSet &Set) {
  return isRepeatable(Result, Set) &&
         none_of(Result.getDefiningOperation()->Operands,
                 [&](const Operand *O) { return Set.holds(O->get()->Type); });
}

static Operation &cloneBefore(const Operation &Op, Operation &Before) {
  Operation &Clone = Op.getFunction().cloneOperation(Op);
  insertBefore(Before, Clone);
  return Clone;
}

namespace {
// Computes the flags again where a write of the register falls between a
// value and one of its readers.
class FlagRepair {
  MIFunction &F;
  const RegisterSet &Set;
  const ScheduleOptions &Options;
  Positions &Pos;
  const DomTree &DT;
  // Producers and their copies; those nothing reads any more go.
  MapVector<Operation *, Value *> Cleanup;
  // Readers that reach the start of their block with the producer in its
  // only predecessor.
  std::vector<std::pair<Block *, std::vector<Operand *>>> Deferred;
  // The first value that could not be computed again.
  std::string Problem;

  bool inputsAvailable(const Operation &Op, const Block &B,
                       unsigned Index) const;
  void restore(ArrayRef<Operand *> Uses, Block &B, Operation *After);
  void repair(Block &B, MCPhysReg Reg);

public:
  FlagRepair(MIFunction &F, const DomTree &DT, const RegisterSet &Set,
             const ScheduleOptions &Options, Positions &Pos)
      : F(F), Set(Set), Options(Options), Pos(Pos), DT(DT) {}
  // Return what could not be repaired, if anything.
  std::string run();
};
} // namespace

bool FlagRepair::inputsAvailable(const Operation &Op, const Block &B,
                                 unsigned Index) const {
  for (Operand *O : Op.Operands) {
    Value *V = O->get();
    Operation *Def = V->getDefiningOperation();
    if (Def && Def->Parent == &B) {
      if (indexOf(B, *Def) >= Index)
        return false;
      continue;
    }
    if (!DT.dominates(V->getBlock(), &B))
      return false;
  }
  return true;
}

// Whether V is defined in the source of the only edge into B, which is
// another block.
static bool isFromOnlyPredecessor(const Value &V, const Block &B) {
  const Operation *Def = V.getDefiningOperation();
  if (B.Ins.size() != 1 || !Def)
    return false;
  const Block *Source = B.Ins[0]->Source;
  return Source != &B && Def->Parent == Source;
}

static bool writesUnits(const Operation &Op, const RegUnits &Units,
                        const RegisterSet &Set) {
  const RegisterTable &Regs = Set.getRegisters();
  if (getClobberedUnits(Op, Regs).intersects(Units))
    return true;
  return any_of(Op.Results, [&](const Value *R) {
    return Set.holds(R->Type) && Regs.getUnits(R->Type.Reg).intersects(Units);
  });
}

// Whether the unspillable V may stay live into B: defined in the source of
// the only edge into B, with nothing behind it there and nothing in B before
// its last use that writes the register.
static bool survivesEdge(const Value &V, const Block &B,
                         const RegisterSet &Set) {
  if (!isFromOnlyPredecessor(V, B))
    return false;
  const Operation &Producer = *V.getDefiningOperation();
  const RegUnits &Units = Set.getRegisters().getUnits(V.Type.Reg);
  const Block &Source = *Producer.Parent;
  if (any_of(V.uses(), [](const Operand &Use) { return !Use.getOperation(); }))
    return false;
  unsigned LastUse = 0;
  bool Used = false;
  for (unsigned I = 0, E = B.Operations.size(); I != E; ++I)
    if (any_of(B.Operations[I]->Operands,
               [&](const Operand *O) { return O->get() == &V; })) {
      LastUse = I;
      Used = true;
    }
  if (!Used)
    return false;
  for (unsigned I = indexOf(Source, Producer) + 1, E = Source.Operations.size();
       I != E; ++I)
    if (writesUnits(*Source.Operations[I], Units, Set))
      return false;
  for (unsigned I = 0; I != LastUse; ++I)
    if (writesUnits(*B.Operations[I], Units, Set))
      return false;
  return true;
}

// Give Uses, which read one value, that value again behind After, the write
// that destroys it, or at the start of B.
void FlagRepair::restore(ArrayRef<Operand *> Uses, Block &B, Operation *After) {
  Value *Result = Uses[0]->get();
  auto Fail = [&](const Twine &Reason) {
    if (Problem.empty())
      Problem = describeFailure(
          B, "cannot restore " + describe(*Result->getDefiningOperation()) +
                 " for " + describe(*Uses[0]->getOperation()) + " after " +
                 (After ? describe(*After) : "block entry") + ": " + Reason);
  };
  if (After && After->hasTrait(Trait::Terminator))
    return Fail("clobber at terminator");

  // Move the producer behind the write, unless it reads the flags itself.
  auto TryMove = [&] {
    Operation &Op = *Result->getDefiningOperation();
    if (Op.Parent != &B || !After || Op.hasTrait(Trait::Terminator) ||
        any_of(Op.Operands, [&](const Operand *O) {
          return O->get() && Set.holds(O->get()->Type);
        }))
      return false;
    Pos.setBlock(B);
    unsigned Index = Pos[Op], AfterIndex = Pos[*After];
    return Index < AfterIndex && moveAfter(B, Index, AfterIndex, Pos, Set);
  };
  if (TryMove())
    return;
  auto RestorationIndex = [&] { return After ? indexOf(B, *After) + 1 : 0; };
  auto Redirect = [&](Value &New) {
    for (Operand *Use : Uses)
      Use->set(&New);
  };
  const RegUnits &Required = Set.getRegisters().getUnits(Result->Type.Reg);
  auto IsRequired = [&](const Value &V) {
    return V.Type.Kind == Constraint::FixedReg &&
           Set.getRegisters().getUnits(V.Type.Reg).intersects(Required);
  };
  if (Options.Recompute) {
    unsigned Index = RestorationIndex();
    Operation &Original = *Result->getDefiningOperation();
    // A replacement defines one register of the set.
    if (count_if(Original.Results,
                 [&](const Value *R) { return Set.holds(R->Type); }) == 1) {
      if (Operation *Cheaper =
              Options.Recompute(Original, *B.Operations[Index])) {
        Value &Replacement = *Cheaper->Results[0];
        if (IsRequired(Replacement) && isRepeatable(Replacement, Set) &&
            inputsAvailable(*Cheaper, B, indexOf(B, *Cheaper))) {
          Redirect(Replacement);
          Cleanup[&Original] = Result;
          Cleanup[Cheaper] = &Replacement;
          return;
        }
        // A test of a result may be unavailable where repeating the original
        // operands works.
        removeOperation(*Cheaper);
      }
    }
  }
  if (!isClonableDefinition(*Result, Set)) {
    Value *Replacement = Options.Prepare ? Options.Prepare(*Result) : nullptr;
    if (!Replacement)
      return Fail("clobber requires an unsupported rematerialization");
    Result = Replacement;
    if (!IsRequired(*Result))
      return Fail("rematerialization hook returned the wrong register family");
    if (any_of(Uses, [&](const Operand *Use) { return Use->get() != Result; }))
      return Fail("rematerialization hook did not redirect existing uses");
    if (!isClonableDefinition(*Result, Set))
      return Fail("rematerialization hook returned a nonrepeatable producer");
    if (TryMove())
      return;
  }
  unsigned Index = RestorationIndex();
  Operation &Producer = *Result->getDefiningOperation();
  if (!inputsAvailable(Producer, B, Index))
    return Fail("producer operands do not dominate the restoration point");
  Operation &Clone = cloneBefore(Producer, *B.Operations[Index]);
  Value &CloneResult = *Clone.Results[Result->Number];
  Cleanup[&Producer] = Result;
  Cleanup[&Clone] = &CloneResult;
  Redirect(CloneResult);
}

// Walk B from its end, restoring the value of Reg at each write that falls
// between it and readers below. Insertions go behind the cursor and read no
// flags. A hook may replace an earlier producer, so the cursor follows the
// identity of the current operation.
void FlagRepair::repair(Block &B, MCPhysReg Reg) {
  const RegisterTable &Regs = Set.getRegisters();
  const RegUnits &Units = Regs.getUnits(Reg);
  std::vector<Operand *> Pending;
  for (int Index = int(B.Operations.size()) - 1; Index >= 0;) {
    Operation &Op = *B.Operations[Index];
    if (!Pending.empty()) {
      if (Pending[0]->get()->getDefiningOperation() == &Op) {
        Pending.clear();
      } else if (getClobberedUnits(Op, Regs).intersects(Units)) {
        restore(Pending, B, &Op);
        Pending.clear();
      }
    }
    SmallVector<Operand *, 2> Inputs;
    for (Operand *O : Op.Operands)
      if (O->get() && O->get()->Type.Kind == Constraint::FixedReg &&
          Regs.getUnits(O->get()->Type.Reg).intersects(Units))
        Inputs.push_back(O);
    if (!Inputs.empty()) {
      Value *V = Inputs[0]->get();
      if (!V->getDefiningOperation())
        fail(B, "a block argument uses an unspillable register");
      if (any_of(Inputs, [&](const Operand *O) { return O->get() != V; }))
        fail(B, describe(Op) + " requires different values of " +
                    Regs.getName(Reg));
      if (!Pending.empty() && Pending[0]->get() != V) {
        restore(Pending, B, &Op);
        Pending.clear();
      }
      append_range(Pending, Inputs);
    }
    Index = int(indexOf(B, Op)) - 1;
  }
  if (Pending.empty())
    return;
  if (isFromOnlyPredecessor(*Pending[0]->get(), B))
    Deferred.push_back({&B, std::move(Pending)});
  else
    restore(Pending, B, nullptr);
}

std::string FlagRepair::run() {
  for (Block *B : F.Blocks)
    for (MCPhysReg Reg : Set.members())
      repair(*B, Reg);
  // Keep each deferred group reading the flags of the predecessor where they
  // survive the edge.
  for (auto &[B, Pending] : Deferred)
    if (!survivesEdge(*Pending[0]->get(), *B, Set))
      restore(Pending, *B, nullptr);
  for (bool Changed = true; Changed;) {
    Changed = false;
    SmallVector<Value *, 8> Results;
    for (auto &Entry : Cleanup)
      Results.push_back(Entry.second);
    for (Value *Result : Results) {
      Operation *Op = Result->getDefiningOperation();
      // A hook may have replaced the producer.
      if (!Op->Parent) {
        Cleanup.erase(Op);
        continue;
      }
      if (any_of(Op->Results, [](const Value *R) { return R->hasUses(); }) ||
          !isRepeatable(*Result, Set))
        continue;
      Cleanup.erase(Op);
      // What computed its flag inputs may have no other reader.
      for (Operand *O : Op->Operands)
        if (Set.holds(O->get()->Type) && O->get()->getDefiningOperation())
          Cleanup.insert({O->get()->getDefiningOperation(), O->get()});
      removeOperation(*Op);
      Changed = true;
    }
  }
  return Problem;
}

namespace {
// The order of the block looked at. Its operations go by their place in it when
// the scheduler starts.
class BlockScheduler {
  Block *B = nullptr;
  const RegisterSet &Set;
  ArrayRef<PressureBank> Banks;
  Positions &Pos;
  std::vector<Operation *> Operations;
  // What each operation waits for, in the order to compute it. Lists beyond
  // the operations of the block are left from others.
  std::vector<SmallVector<unsigned, 4>> Before;
  // What computing an operation, and what it waits for, comes behind.
  DenseMap<unsigned, BitVector> ReachedCache;

  // Whether V takes an allocatable register while it lives.
  bool holdsRegister(const Value &V) const {
    return !V.Type.isState() && !Set.holds(V.Type);
  }
  // Whether Op is null or not of the block.
  bool isOutside(const Operation *Op) const { return !Op || Op->Parent != B; }
  void findLocalDefinitions(const Operation &Op,
                            SmallVectorImpl<unsigned> &Result) const;
  unsigned registerNeed(const Operation &Op, ArrayRef<unsigned> Need) const;
  void orderDefinitions(unsigned Op, ArrayRef<unsigned> Need);
  BitVector reached(unsigned Op) const;
  SmallVector<unsigned, 4> readers(const Value &V) const;
  bool readsFirst(unsigned Reader, unsigned Definition) const;
  bool skipReached(const Value &Old, unsigned Reader, unsigned Definition);
  void putFirst(const Value &Old, unsigned Definition);
  void addTiedChainOrder(unsigned Definition, const Value &Argument);
  void addLoopCarriedOrder();
  Operation *flagInput(const Operation &Op) const;
  void addFlagChainOrder();
  std::vector<unsigned> postOrder(ArrayRef<unsigned> Roots) const;
  void splitFlagChains();

public:
  BlockScheduler(const RegisterSet &Set, ArrayRef<PressureBank> Banks,
                 Positions &Pos)
      : Set(Set), Banks(Banks), Pos(Pos) {}
  void run(Block &Current);
};
} // namespace

// The operations of the block whose results Op reads. The terminator also
// reads what its block passes along its edges: those have to exist when it
// branches.
void BlockScheduler::findLocalDefinitions(
    const Operation &Op, SmallVectorImpl<unsigned> &Result) const {
  Result.clear();
  auto Add = [&](ArrayRef<Operand *> Operands) {
    for (Operand *O : Operands) {
      Operation *Def = O->get() ? O->get()->getDefiningOperation() : nullptr;
      if (!isOutside(Def) && Def != &Op && !is_contained(Result, Pos[*Def]))
        Result.push_back(Pos[*Def]);
    }
  };
  Add(Op.Operands);
  if (Op.hasTrait(Trait::Terminator))
    for (BlockEdge *Edge : B->Outs)
      Add(Edge->Operands);
}

// The registers needed to compute Op with its operands of the block, by
// Sethi-Ullman: with the operands in descending order of their needs, the
// i-th is computed while i earlier results wait. Operands from other blocks
// are there already and count one. On a graph this is an estimate.
unsigned BlockScheduler::registerNeed(const Operation &Op,
                                      ArrayRef<unsigned> Need) const {
  SmallVector<unsigned, 8> Costs;
  SmallVector<const Value *, 8> Seen;
  for (Operand *O : Op.Operands) {
    const Value *V = O->get();
    if (!V || !holdsRegister(*V) || is_contained(Seen, V))
      continue;
    Seen.push_back(V);
    Operation *Def = V->getDefiningOperation();
    Costs.push_back(isOutside(Def) || Def == &Op ? 1 : Need[Pos[*Def]]);
  }
  sort(Costs, std::greater<unsigned>());
  unsigned Result = 0;
  for (unsigned I = 0, E = Costs.size(); I != E; ++I)
    Result = std::max(Result, Costs[I] + I);
  if (any_of(Op.Results, [&](const Value *R) { return holdsRegister(*R); }))
    Result = std::max(Result, 1u);
  return Result;
}

// The operations that Op has to come behind already.
BitVector BlockScheduler::reached(unsigned Op) const {
  BitVector Seen(Operations.size());
  SmallVector<unsigned, 16> Stack(Before[Op].begin(), Before[Op].end());
  while (!Stack.empty()) {
    unsigned Current = Stack.pop_back_val();
    if (!Seen.test(Current)) {
      Seen.set(Current);
      append_range(Stack, Before[Current]);
    }
  }
  return Seen;
}

// The operations of the block that read V, by their place in it: a use list
// holds the order its uses were made in, which says nothing.
SmallVector<unsigned, 4> BlockScheduler::readers(const Value &V) const {
  SmallVector<unsigned, 4> Result;
  for (Operand &Use : V.uses())
    if (!isOutside(Use.getOperation()))
      Result.push_back(Pos[*Use.getOperation()]);
  sort(Result);
  Result.erase(llvm::unique(Result), Result.end());
  return Result;
}

// Whether Reader of an old value may go in front of Definition of the new.
bool BlockScheduler::readsFirst(unsigned Reader, unsigned Definition) const {
  return Reader != Definition &&
         !Operations[Reader]->hasTrait(Trait::Terminator) &&
         !is_contained(Before[Definition], Reader) &&
         !reached(Reader).test(Definition);
}

// Whether to leave Reader of the old value where the walk puts it: one of a
// register value that the next value depends on already and that, put first,
// would compute more values for later readers than a bank holds.
bool BlockScheduler::skipReached(const Value &Old, unsigned Reader,
                                 unsigned Definition) {
  if (Banks.empty() || Old.Type.isState())
    return false;
  auto [It, New] = ReachedCache.try_emplace(Definition);
  if (New)
    It->second = reached(Definition);
  if (!It->second.test(Reader))
    return false;
  // The register values that computing Reader and what it needs leaves for
  // operations of the block, or its edges, that come later.
  BitVector Needed = reached(Reader);
  const RegisterTable &Regs = Set.getRegisters();
  SmallVector<unsigned, 4> Waiting(Banks.size(), 0);
  for (unsigned Op : Needed.set_bits())
    for (const Value *R : Operations[Op]->Results) {
      if (!holdsRegister(*R) || none_of(R->uses(), [&](const Operand &Use) {
            const Operation *User = Use.getOperation();
            return !User || (User->Parent == B && Pos[*User] != Reader &&
                             !Needed.test(Pos[*User]));
          }))
        continue;
      for (unsigned I = 0, E = Banks.size(); I != E; ++I)
        Waiting[I] += Banks[I].domain(Regs, R->Type) != 0;
    }
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    if (Waiting[I] > Banks[I].Registers.size())
      return true;
  return false;
}

// Put the readers of Old in front of Definition, which computes its next
// value, where that makes no cycle.
void BlockScheduler::putFirst(const Value &Old, unsigned Definition) {
  for (unsigned Reader : readers(Old))
    if (readsFirst(Reader, Definition) && !skipReached(Old, Reader, Definition))
      Before[Definition].insert(Before[Definition].begin(), Reader);
}

// The value that the result of Op overwrites in place: the first operand
// that is tied to a result.
static Value *tiedInput(const Operation &Op) {
  for (Operand *O : Op.Operands)
    if (O->C.Kind == Constraint::RegClass && O->C.TiedTo >= 0)
      return O->get();
  return nullptr;
}

// The next value of Argument comes out of a chain of two-address operations,
// each overwriting the result of the one before. Where another operation
// reads the input of a link and overwrites it as well, it goes before the
// link: behind it, the input lives on, the link takes a copy, and the chain
// moves to another register. At most 64 links are followed.
void BlockScheduler::addTiedChainOrder(unsigned Definition,
                                       const Value &Argument) {
  unsigned Link = Definition;
  for (unsigned I = 0; I != 64; ++I) {
    Value *V = tiedInput(*Operations[Link]);
    if (!V || V == &Argument)
      return;
    for (unsigned Reader : readers(*V))
      if (tiedInput(*Operations[Reader]) == V && readsFirst(Reader, Link) &&
          !skipReached(*V, Reader, Link))
        Before[Link].insert(Before[Link].begin(), Reader);
    Operation *Def = V->getDefiningOperation();
    if (isOutside(Def))
      return;
    Link = Pos[*Def];
  }
}

// Read the old value of a block argument before computing its next one. A
// block that passes the next value of argument `a` back along an edge while
// operations still read `a` holds both at once, in two registers, and the
// edge needs a copy. Critical edge splitting leaves the operands of a split
// edge on the edge out of its new block, so the edges of a successor that
// only this block reaches count as well.
void BlockScheduler::addLoopCarriedOrder() {
  SmallVector<BlockEdge *, 4> Edges(B->Outs.begin(), B->Outs.end());
  for (BlockEdge *Edge : B->Outs)
    if (Edge->Dest->Ins.size() == 1 && Edge->Dest != B)
      append_range(Edges, Edge->Dest->Outs);
  for (BlockEdge *Edge : Edges)
    for (Operand *O : Edge->Operands) {
      Operation *Definition = O->get()->getDefiningOperation();
      if (isOutside(Definition))
        continue;
      const Value &Argument = *Edge->Dest->Arguments[O->Number];
      putFirst(Argument, Pos[*Definition]);
      addTiedChainOrder(Pos[*Definition], Argument);
    }

  // An update may reach the argument it reads through several joins: follow
  // the results along edges into arguments, at most 64 values.
  for (Operation *Definition : Operations) {
    SmallPtrSet<const Value *, 4> Arguments;
    for (Operand *O : Definition->Operands)
      if (O->get() && O->get()->Owner == B)
        Arguments.insert(O->get());
    if (Arguments.empty())
      continue;
    SmallVector<const Value *, 8> Work(Definition->Results.begin(),
                                       Definition->Results.end());
    DenseSet<const Value *> Seen(Work.begin(), Work.end());
    while (!Work.empty() && Seen.size() <= 64) {
      const Value *V = Work.pop_back_val();
      for (Operand &Use : V->uses()) {
        BlockEdge *Edge = Use.getEdge();
        if (!Edge)
          continue;
        const Value *Argument = Edge->Dest->Arguments[Use.Number];
        if (Arguments.count(Argument))
          putFirst(*Argument, Pos[*Definition]);
        if (Seen.insert(Argument).second)
          Work.push_back(Argument);
      }
    }
  }
}

// The operation of the block whose unspillable result Op reads.
Operation *BlockScheduler::flagInput(const Operation &Op) const {
  for (Operand *O : Op.Operands) {
    Operation *Def = O->get() ? O->get()->getDefiningOperation() : nullptr;
    if (!isOutside(Def) && Set.holds(O->get()->Type))
      return Def;
  }
  return nullptr;
}

// Give every chain of flags links of its own. Two chains that start alike
// share their first links once CSE has run. The links behind a shared one
// each read its flags and overwrite them, so no order keeps both chains
// together: all but the first get a copy of the links in front of them.
void BlockScheduler::splitFlagChains() {
  SmallVector<Operation *, 32> Operations(B->Operations.begin(),
                                          B->Operations.end());
  for (Operation *Producer : Operations) {
    SmallVector<Value *, 2> Results(Producer->Results.begin(),
                                    Producer->Results.end());
    for (Value *Result : Results) {
      if (!Set.holds(Result->Type))
        continue;
      SmallVector<Operand *, 4> Links;
      for (Operand &Use : Result->uses()) {
        Operation *User = Use.getOperation();
        if (!isOutside(User) &&
            any_of(User->Results, [&](const Value *R) {
              return R->hasUses() && Set.holds(R->Type);
            }))
          Links.push_back(&Use);
      }
      if (Links.size() < 2)
        continue;
      SmallVector<Operation *, 4> Shared = {Producer};
      while (Operation *Link = flagInput(*Shared.back()))
        Shared.push_back(Link);
      if (!all_of(Shared,
                  [](Operation *Link) { return isRepeatableLink(*Link); }))
        continue;
      Pos.setBlock(*B);
      stable_sort(Links, [&](const Operand *A, const Operand *C) {
        return Pos[*A->getOperation()] < Pos[*C->getOperation()];
      });
      for (Operand *Use : drop_begin(Links)) {
        Operand *Reader = Use;
        for (Operation *Link : Shared) {
          Operation &Clone = cloneBefore(*Link, *Reader->getOperation());
          Reader->set(Clone.Results[Reader->get()->Number]);
          for (Operand *O : Clone.Operands)
            if (Set.holds(O->get()->Type)) {
              Reader = O;
              break;
            }
        }
      }
    }
  }
}

// Keep a chain of flags together where a link reads them and defines them
// again, as `adc` does: such a link cannot be repeated, so nothing that
// writes the flags may come between the links. A reader of another result of
// a link would reach the link first and start the chain early; it waits for
// the whole chain instead, so that the walk reaches the chain from its end.
void BlockScheduler::addFlagChainOrder() {
  MapVector<Operation *, SmallVector<Operation *, 2>> Readers;
  SmallVector<Operation *, 8> Carrying;
  for (Operation *Op : Operations) {
    Operation *Producer = flagInput(*Op);
    if (!Producer)
      continue;
    Readers[Producer].push_back(Op);
    if (any_of(Op->Results, [&](const Value *R) { return Set.holds(R->Type); }))
      Carrying.push_back(Op);
  }
  DenseSet<const Operation *> Chained;
  for (Operation *Link : Carrying) {
    if (Chained.count(Link))
      continue;
    Operation *Head = Link;
    while (Operation *Producer = flagInput(*Head))
      Head = Producer;
    SmallVector<Operation *, 8> Members, Work = {Head};
    while (!Work.empty()) {
      Operation *Member = Work.pop_back_val();
      if (!Chained.insert(Member).second)
        continue;
      Members.push_back(Member);
      auto It = Readers.find(Member);
      if (It != Readers.end())
        append_range(Work, It->second);
    }
    SmallVector<Operation *, 4> Ends;
    for (Operation *Member : Members)
      if (!Readers.count(Member))
        Ends.push_back(Member);
    for (Operation *Member : Members)
      for (Value *R : Member->Results) {
        if (Set.holds(R->Type))
          continue;
        for (Operand &Use : R->uses()) {
          Operation *Reader = Use.getOperation();
          if (isOutside(Reader) || is_contained(Members, Reader) ||
              Reader->hasTrait(Trait::Terminator))
            continue;
          for (Operation *End : Ends) {
            SmallVector<unsigned, 4> &List = Before[Pos[*Reader]];
            if (!is_contained(List, Pos[*End]) &&
                !reached(Pos[*End]).test(Pos[*Reader]))
              List.insert(List.begin(), Pos[*End]);
          }
        }
      }
  }
}

// The operations that Roots lead to, each behind what it waits for.
std::vector<unsigned>
BlockScheduler::postOrder(ArrayRef<unsigned> Roots) const {
  std::vector<unsigned> Order;
  Order.reserve(Operations.size());
  BitVector Seen(Operations.size());
  SmallVector<std::pair<unsigned, unsigned>, 16> Stack;
  for (unsigned Root : Roots) {
    if (Seen.test(Root))
      continue;
    Seen.set(Root);
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      auto &[Op, Next] = Stack.back();
      if (Next == Before[Op].size()) {
        Order.push_back(Op);
        Stack.pop_back();
        continue;
      }
      unsigned Found = Before[Op][Next++];
      if (!Seen.test(Found)) {
        Seen.set(Found);
        Stack.push_back({Found, 0});
      }
    }
  }
  return Order;
}

// Put what the operation at Index reads into the order to compute it in: what
// needs the most registers first.
void BlockScheduler::orderDefinitions(unsigned Index, ArrayRef<unsigned> Need) {
  SmallVector<unsigned, 4> &Definitions = Before[Index];
  if (Definitions.size() < 2)
    return;
  const Operation &Op = *Operations[Index];
  bool IsCall = Op.hasTrait(Trait::Call);
  struct Entry {
    unsigned Definition;
    // The definition of an unspillable register goes last, right in front of
    // its reader, so that nothing writes the register in between.
    bool IsUnspillable;
    // Ties go by the place in the block. For a call, definitions that feed
    // fixed-register operands follow the operand order first, which puts
    // independently computed arguments directly into their registers.
    unsigned Tie;
  };
  SmallVector<Entry, 8> Entries;
  for (unsigned Definition : Definitions) {
    Entry New = {Definition, false,
                 (IsCall ? Op.Operands.size() : 0) + Definition};
    for (Operand *O : Op.Operands) {
      if (!O->get() ||
          O->get()->getDefiningOperation() != Operations[Definition])
        continue;
      New.IsUnspillable |= Set.holds(O->get()->Type);
      if (IsCall && O->C.Kind == Constraint::FixedReg)
        New.Tie = std::min(New.Tie, O->Number);
    }
    Entries.push_back(New);
  }
  sort(Entries, [&](const Entry &A, const Entry &C) {
    return std::make_tuple(A.IsUnspillable, Need[C.Definition], A.Tie) <
           std::make_tuple(C.IsUnspillable, Need[A.Definition], C.Tie);
  });
  for (unsigned I = 0, E = Entries.size(); I != E; ++I)
    Definitions[I] = Entries[I].Definition;
}

void BlockScheduler::run(Block &Current) {
  B = &Current;
  if (!Set.empty())
    splitFlagChains();
  if (B->Operations.empty())
    return;
  if (any_of(B->Outs, [](const BlockEdge *E) { return !E->Operands.empty(); }))
    terminator(*B);
  Operations.assign(B->Operations.begin(), B->Operations.end());
  Pos.setBlock(*B);
  unsigned Size = Operations.size();
  if (Before.size() < Size)
    Before.resize(Size);
  for (unsigned I = 0; I != Size; ++I)
    findLocalDefinitions(*Operations[I], Before[I]);
  ReachedCache.clear();
  std::vector<unsigned> All(Size), Need(Size);
  std::iota(All.begin(), All.end(), 0);
  for (unsigned Op : postOrder(All))
    Need[Op] = registerNeed(*Operations[Op], Need);
  for (unsigned Op : All)
    orderDefinitions(Op, Need);
  addLoopCarriedOrder();
  if (!Set.empty())
    addFlagChainOrder();

  // The roots are the operations nothing waits for: the terminator last, and
  // those whose results leave the block behind those without any.
  BitVector Used(Size);
  for (ArrayRef<unsigned> List : ArrayRef(Before).take_front(Size))
    for (unsigned Op : List)
      Used.set(Op);
  std::vector<unsigned> Roots;
  for (unsigned Op : All)
    if (!Used.test(Op))
      Roots.push_back(Op);
  auto RootRank = [&](unsigned Op) {
    return (Operations[Op]->hasTrait(Trait::Terminator) ? 2 : 0) +
           any_of(Operations[Op]->Results,
                  [&](const Value *R) { return holdsRegister(*R); });
  };
  stable_sort(Roots, [&](unsigned A, unsigned C) {
    return RootRank(A) < RootRank(C);
  });
  append_range(Roots, All);
  std::vector<unsigned> Schedule = postOrder(Roots);
  stable_partition(Schedule.begin(), Schedule.end(), [&](unsigned Op) {
    return Operations[Op]->hasTrait(Trait::Unscheduled);
  });
  // Values that live through the block need not lead to the terminator.
  auto Terminator = find_if(Schedule, [&](unsigned Op) {
    return Operations[Op]->hasTrait(Trait::Terminator);
  });
  if (Terminator != Schedule.end())
    std::rotate(Terminator, Terminator + 1, Schedule.end());
  assert(Schedule.size() == Size);
  for (unsigned I = 0; I != Size; ++I)
    B->Operations[I] = Operations[Schedule[I]];
}

std::string lindwurm::scheduleFunction(MIFunction &F, const DomTree &DT,
                                       const ScheduleOptions &Options) {
  const RegisterTable &Regs = F.Tgt.getRegisters();
  RegisterSet Unspillable(Regs, Options.Unspillable);
  RegisterSet Single(Regs, Options.SingleRegisters);
  // Ties go by the place in the definition order of the function: where a
  // pass left an operation in its block says nothing.
  sortIntoDefinitionOrder(F);
  Positions Pos(F);
  BlockScheduler Scheduler(Unspillable, Options.CarriedReaderBanks, Pos);
  for (Block *B : F.Blocks) {
    Scheduler.run(*B);
    fixRanges(*B, Unspillable, Pos);
    fixRanges(*B, Single, Pos);
  }
  if (!Unspillable.empty() && !F.Blocks.empty()) {
    if (std::string Problem =
            FlagRepair(F, DT, Unspillable, Options, Pos).run();
        !Problem.empty())
      return Problem;
  }
  F.Properties |= FunctionProperty::Scheduled;
  return std::string();
}

static bool hasState(const Operation &Op) {
  return any_of(Op.Results, [](const Value *R) { return R->Type.isState(); }) ||
         any_of(Op.Operands,
                [](const Operand *O) { return O->get()->Type.isState(); });
}

// Whether V, a register value that Op reads, lives across the call at Index
// only for Op.
static bool crossesOnlyFor(const Value &V, const Operation &Op, unsigned Index,
                           const Liveness &Live, const Positions &Pos) {
  const Block &B = *Op.Parent;
  const Operation *Def = V.getDefiningOperation();
  if ((Def && Def->hasTrait(Trait::Rematerializable)) || Live.isLiveOut(B, V))
    return false;
  return all_of(V.uses(), [&](const Operand &Use) {
    const Operation *User = Use.getOperation();
    return User == &Op || (User && (User->Parent != &B || Pos[*User] <= Index));
  });
}

void lindwurm::hoistCallReaders(MIFunction &F, const Liveness &Live,
                                ArrayRef<PressureBank> Banks) {
  const RegisterTable &Regs = F.Tgt.getRegisters();
  Positions Pos(F);
  auto BankOf = [&](const Value &V) {
    return find_if(Banks,
                   [&](const PressureBank &Bank) {
                     return Bank.domain(Regs, V.Type) != 0;
                   }) -
           Banks.begin();
  };
  auto IsBetterInFront = [&](const Operation &Op, unsigned Index) {
    SmallVector<int, 4> Saved(Banks.size() + 1, 0);
    bool SavesCopy = false;
    SmallPtrSet<const Value *, 4> Seen;
    for (const Operand *O : Op.Operands) {
      const Value &V = *O->get();
      if (!V.Type.isRegister() || isArbitrary(&V) || !Seen.insert(&V).second ||
          !crossesOnlyFor(V, Op, Index, Live, Pos))
        continue;
      ++Saved[BankOf(V)];
      const Operation *Def = V.getDefiningOperation();
      SavesCopy |= Def && Def->hasTrait(Trait::Call);
    }
    for (const Value *R : Op.Results)
      if (R->Type.isRegister() && R->hasUses())
        --Saved[BankOf(*R)];
    if (any_of(Saved, [](int N) { return N < 0; }))
      return false;
    return SavesCopy || any_of(Saved, [](int N) { return N > 0; });
  };
  SmallVector<unsigned, 8> Calls;
  for (Block *B : F.Blocks) {
    Calls.clear();
    Pos.setBlock(*B);
    ArenaVector<Operation *> &Ops = B->Operations;
    for (unsigned Index = 0; Index != Ops.size(); ++Index) {
      Operation &Op = *Ops[Index];
      if (Op.hasTrait(Trait::Call)) {
        Calls.push_back(Index);
        continue;
      }
      if (Calls.empty() ||
          Op.hasTrait(Trait::Terminator | Trait::Clobbers | Trait::Unscheduled |
                      Trait::NoCode) ||
          any_of(Op.Results, [](const Value *R) {
            return R->Type.Kind == Constraint::FixedReg && R->hasUses();
          }))
        continue;
      // The first place that Op can have.
      unsigned Start = 0;
      for (const Operand *O : Op.Operands)
        if (const Operation *Def = O->get()->getDefiningOperation();
            Def && Def->Parent == B)
          Start = std::max(Start, Pos[*Def] + 1);
      // No flags are live next to a call.
      unsigned To = Index;
      for (unsigned Call : reverse(Calls)) {
        if (Start > Call || !IsBetterInFront(Op, Call))
          break;
        To = Call;
      }
      if (To == Index)
        continue;
      auto Previous = lower_bound(Calls, To);
      if (Previous != Calls.begin() && Start <= Previous[-1] + 1)
        To = Previous[-1] + 1;
      moveWithin(*B, Index, To);
      for (unsigned &Call : Calls)
        Call += Call >= To;
      for (unsigned I = To; I <= Index; ++I)
        Pos.set(*Ops[I], I);
    }
  }
}

void lindwurm::hoistFlagProducers(MIFunction &F, ArrayRef<MCPhysReg> Registers,
                                  ShouldScheduleAdjacent Policy) {
  const RegisterTable &Regs = F.Tgt.getRegisters();
  RegUnits Units;
  for (MCPhysReg Reg : Registers)
    Units |= Regs.getUnits(Reg);
  auto IsFlags = [&](const Value &V) {
    return V.Type.Kind == Constraint::FixedReg &&
           Regs.getUnits(V.Type.Reg).intersects(Units);
  };
  auto ReadsFlags = [&](const Operation &Op) {
    return any_of(Op.Operands,
                  [&](const Operand *O) { return IsFlags(*O->get()); });
  };
  auto Touches = [&](const Operation &Op) {
    return (Op.hasTrait(Trait::Clobbers) &&
            getClobberedUnits(Op, Regs).intersects(Units)) ||
           any_of(Op.Results, [&](const Value *R) { return IsFlags(*R); }) ||
           ReadsFlags(Op);
  };
  auto IsFixed = [&](const Operation &Op) {
    return Op.hasTrait(Trait::Terminator | Trait::Clobbers) || hasState(Op) ||
           ReadsFlags(Op);
  };
  for (Block *B : F.Blocks) {
    ArenaVector<Operation *> &Ops = B->Operations;
    for (unsigned Index = 0; Index < Ops.size(); ++Index) {
      Operation &Producer = *Ops[Index];
      // It defines the flags and has no other register result in use.
      if (IsFixed(Producer) ||
          none_of(Producer.Results,
                  [&](const Value *R) { return IsFlags(*R); }) ||
          any_of(Producer.Results,
                 [&](const Value *R) { return !IsFlags(*R) && R->hasUses(); }))
        continue;
      // The first reader of its flags in the block.
      SmallPtrSet<const Operation *, 4> Readers;
      for (const Value *R : Producer.Results)
        if (IsFlags(*R))
          for (Operand &Use : R->uses())
            if (Use.getOperation() && Use.getOperation()->Parent == B)
              Readers.insert(Use.getOperation());
      if (Readers.empty())
        continue;
      unsigned ReaderPosition = Index + 1;
      while (!Readers.count(Ops[ReaderPosition]))
        ++ReaderPosition;
      Operation &Reader = *Ops[ReaderPosition];
      if (Policy && Policy(Producer, Reader))
        continue;
      // The operations right in front of the producer that only feed it, as
      // the `andn` whose result an `or` that sets the flags reads, travel
      // with it: what they compute is read in the group or nowhere.
      unsigned Start = Index;
      SmallVector<Operation *, 4> Group = {&Producer};
      auto FeedsOnly = [&](const Operation &Op) {
        if (IsFixed(Op))
          return false;
        for (const Value *R : Op.Results)
          for (Operand &Use : R->uses())
            if (IsFlags(*R) || !is_contained(Group, Use.getOperation()))
              return false;
        return true;
      };
      while (Start > 0 && FeedsOnly(*Ops[Start - 1]))
        Group.insert(Group.begin(), Ops[--Start]);
      SmallPtrSet<const Operation *, 8> Inputs;
      for (Operation *Member : Group)
        for (Operand *O : Member->Operands)
          if (Operation *Def = O->get()->getDefiningOperation())
            Inputs.insert(Def);
      // Up to the last operation that computes an input or touches the flags
      // or memory.
      unsigned Passable = Start;
      while (Passable > 0 && !Inputs.count(Ops[Passable - 1]) &&
             !Touches(*Ops[Passable - 1]) && !hasState(*Ops[Passable - 1]))
        --Passable;
      if (Passable == Start)
        continue;
      // What the reader depends on, other than through the producer, from
      // there on.
      SmallPtrSet<const Operation *, 16> Window, Cone;
      for (unsigned I = Passable; I != ReaderPosition; ++I)
        Window.insert(Ops[I]);
      SmallVector<const Operation *, 8> Stack = {&Reader};
      while (!Stack.empty())
        for (Operand *O : Stack.pop_back_val()->Operands) {
          Operation *Def = O->get()->getDefiningOperation();
          if (Def && Window.count(Def) && Def != &Producer &&
              Cone.insert(Def).second)
            Stack.push_back(Def);
        }
      unsigned Position = Start;
      while (Position > Passable && Cone.count(Ops[Position - 1]))
        --Position;
      if (Position == Start)
        continue;
      // The group goes in front of what stood between.
      std::rotate(Ops.begin() + Position, Ops.begin() + Start,
                  Ops.begin() + Index + 1);
    }
  }
}
