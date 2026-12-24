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

#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/Lindwurm/Passes.h"
#include "llvm/Support/ErrorHandling.h"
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

using Positions = DenseMap<const Operation *, unsigned>;
using OperationLists = DenseMap<const Operation *, SmallVector<Operation *, 4>>;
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

static Positions positions(const Block &B) {
  Positions Result;
  for (unsigned I = 0, E = B.Operations.size(); I != E; ++I)
    Result[B.Operations[I]] = I;
  return Result;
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
        Result.push_back(Index.lookup(&Reader));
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
    if (Def && Def->Parent == &B && Pos.lookup(Def) >= Before)
      return false;
  }
  moveWithin(B, Index, Before);
  return true;
}

// Move the writes of a register of Set out of the live ranges of its values.
// The dependencies of the scheduler are those of SSA values; a definition of a
// physical register also must not come before the last use of the value
// before it.
static void fixRanges(Block &B, const RegisterSet &Set) {
  if (Set.empty())
    return;
  std::set<std::vector<Operation *>> SeenOrders;
  while (SeenOrders
             .insert(std::vector<Operation *>(B.Operations.begin(),
                                              B.Operations.end()))
             .second) {
    bool Moved = false;
    Positions Pos = positions(B);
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
    if (!Moved)
      break;
  }
}

static void checkRanges(const Block &B, const RegisterSet &Set) {
  Positions Pos = positions(B);
  for (unsigned Index = 0, E = B.Operations.size(); Index != E; ++Index) {
    const Operation &Op = *B.Operations[Index];
    unsigned Fixed = Set.defined(Op);
    if (!Fixed)
      continue;
    for (unsigned Use : usePositions(B, Op, Pos, Set, true))
      for (unsigned Between = Index + 1; Between < Use; ++Between)
        if (Set.clobbered(*B.Operations[Between]) & Fixed)
          fail(B, describe(*B.Operations[Between]) +
                      " writes a register between " + describe(Op) + " and " +
                      describe(*B.Operations[Use]));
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
    case PropertyKind::String:
    case PropertyKind::IntelDialect:
      break;
    case PropertyKind::IntOrConstantAddress:
      if (P.IsAddress && P.Address.Address.TableBlock)
        return false;
      break;
    case PropertyKind::SelectHints:
      if (P.Hints.HasProbabilities)
        return false;
      break;
    case PropertyKind::ConstantAddress:
    case PropertyKind::Address:
    case PropertyKind::RegClass:
    case PropertyKind::KeptSlots:
    case PropertyKind::AsmOperands:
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
// results may be live on the original. Flag inputs would need a repair of the
// copy in turn.
static bool isClonableDefinition(const Value &Result, const RegisterSet &Set) {
  const Operation *Op = Result.getDefiningOperation();
  return Op && isRepeatableLink(*Op) &&
         none_of(Op->Operands,
                 [&](const Operand *O) { return Set.holds(O->get()->Type); }) &&
         all_of(Op->Results, [&](const Value *R) {
           return R == &Result || !Set.holds(R->Type);
         });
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
  DomTree DT;
  // Producers and their copies; those nothing reads any more go.
  MapVector<Operation *, Value *> Cleanup;
  // Readers that reach the start of their block with the producer in its
  // only predecessor.
  std::vector<std::pair<Block *, std::vector<Operand *>>> Deferred;
  // The first value that could not be computed again.
  std::string Problem;

  bool dominates(const Block *Definition, const Block *B) const {
    return Definition == B || (DT.getNode(Definition) && DT.getNode(B) &&
                               DT.dominates(Definition, B));
  }
  bool inputsAvailable(const Operation &Op, const Block &B,
                       unsigned Index) const;
  void restore(ArrayRef<Operand *> Uses, Block &B, Operation *After);
  void repair(Block &B, MCPhysReg Reg);

public:
  FlagRepair(MIFunction &F, const RegisterSet &Set,
             const ScheduleOptions &Options)
      : F(F), Set(Set), Options(Options) {
    computeDominatorTree(DT, F);
  }
  // Return what could not be repaired, if anything.
  std::string run();
  static bool survivesEdge(const Value &V, const Block &B,
                           const RegisterSet &Set);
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
    if (!dominates(V->getBlock(), &B))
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
bool FlagRepair::survivesEdge(const Value &V, const Block &B,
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
    Positions Pos = positions(B);
    unsigned Index = Pos.lookup(&Op), AfterIndex = Pos.lookup(After);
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
        if (IsRequired(Replacement) && isClonableDefinition(Replacement, Set) &&
            inputsAvailable(*Cheaper, B, Index)) {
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
  if (Options.AcrossEdges && isFromOnlyPredecessor(*Pending[0]->get(), B))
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
          !isClonableDefinition(*Result, Set))
        continue;
      Cleanup.erase(Op);
      removeOperation(*Op);
      Changed = true;
    }
  }
  return Problem;
}

void lindwurm::checkUnspillableLifetimes(const MIFunction &F,
                                         ArrayRef<MCPhysReg> Registers,
                                         bool AcrossEdges) {
  RegisterSet Set(F.Module->Tgt.getRegisters(), Registers);
  for (Block *B : F.Blocks) {
    for (const Value *Argument : B->Arguments)
      if (Set.holds(Argument->Type))
        fail(*B, "block argument " + Twine(Argument->Number) +
                     " uses an unspillable register");
    for (const Operation *Op : B->Operations)
      for (const Value *R : Op->Results) {
        if (!Set.holds(R->Type))
          continue;
        for (Operand &Use : R->uses()) {
          const Block *UseBlock = reader(Use).Parent;
          if (UseBlock != B &&
              !(AcrossEdges && FlagRepair::survivesEdge(*R, *UseBlock, Set)))
            fail(*B, describe(*Op) + " defines an unspillable register that " +
                         describe(reader(Use)) + " in ^" + UseBlock->Name +
                         " reads");
        }
      }
    checkRanges(*B, Set);
  }
}

namespace {
// The order of one block.
class BlockScheduler {
  Block &B;
  const RegisterSet &Set;
  ArrayRef<PressureBank> Banks;
  Positions Index;
  // What each operation waits for, in the order to compute it.
  OperationLists Before;
  // What computing each operation, and what it waits for, comes behind.
  DenseMap<const Operation *, DenseSet<const Operation *>> ReachedCache;

  // Whether V takes an allocatable register while it lives.
  bool holdsRegister(const Value &V) const {
    return !V.Type.isState() && !Set.holds(V.Type);
  }
  SmallVector<Operation *, 4> localDefinitions(const Operation &Op) const;
  unsigned
  registerNeed(const Operation &Op, ArrayRef<Operation *> Definitions,
               const DenseMap<const Operation *, unsigned> &Need) const;
  bool dependsOn(const Operation &Op, const Operation &Definition) const;
  DenseSet<const Operation *> reached(const Operation &Op) const;
  SmallVector<Operation *, 4> readers(const Value &V) const;
  bool readsFirst(const Operation &Reader, const Operation &Definition) const;
  bool skipReached(const Value &Old, const Operation &Reader,
                   const Operation &Definition);
  void putFirst(const Value &Old, const Operation &Definition);
  void addTiedChainOrder(Operation &Definition, const Value &Argument);
  void addLoopCarriedOrder();
  Operation *flagInput(const Operation &Op) const;
  void addFlagChainOrder();

public:
  BlockScheduler(Block &B, const RegisterSet &Set, ArrayRef<PressureBank> Banks)
      : B(B), Set(Set), Banks(Banks) {}
  void splitFlagChains();
  void run();
};
} // namespace

// The values Op reads. The terminator also reads what its block passes along
// its edges: those have to exist when it branches.
static SmallVector<Value *, 8> operandValues(const Operation &Op) {
  SmallVector<Value *, 8> Values;
  for (Operand *O : Op.Operands)
    if (O->get())
      Values.push_back(O->get());
  if (Op.hasTrait(Trait::Terminator))
    for (BlockEdge *Edge : Op.Parent->Outs)
      for (Operand *O : Edge->Operands)
        if (O->get())
          Values.push_back(O->get());
  return Values;
}

SmallVector<Operation *, 4>
BlockScheduler::localDefinitions(const Operation &Op) const {
  SmallVector<Operation *, 4> Result;
  for (Value *V : operandValues(Op)) {
    Operation *Def = V->getDefiningOperation();
    if (Def && Def->Parent == &B && Def != &Op && !is_contained(Result, Def))
      Result.push_back(Def);
  }
  return Result;
}

// The registers needed to compute Op with its operands of the block, by
// Sethi-Ullman: with the operands in descending order of their needs, the
// i-th is computed while i earlier results wait. Operands from other blocks
// are there already and count one. On a graph this is an estimate.
unsigned BlockScheduler::registerNeed(
    const Operation &Op, ArrayRef<Operation *> Definitions,
    const DenseMap<const Operation *, unsigned> &Need) const {
  SmallVector<unsigned, 8> Costs;
  SmallVector<const Value *, 8> Seen;
  for (Operand *O : Op.Operands) {
    const Value *V = O->get();
    if (!V || !holdsRegister(*V) || is_contained(Seen, V))
      continue;
    Seen.push_back(V);
    Operation *Def = V->getDefiningOperation();
    Costs.push_back(Def && is_contained(Definitions, Def) ? Need.lookup(Def)
                                                          : 1);
  }
  sort(Costs, std::greater<unsigned>());
  unsigned Result = 0;
  for (unsigned I = 0, E = Costs.size(); I != E; ++I)
    Result = std::max(Result, Costs[I] + I);
  if (any_of(Op.Results, [&](const Value *R) { return holdsRegister(*R); }))
    Result = std::max(Result, 1u);
  return Result;
}

// Whether Op has to come behind Definition already.
bool BlockScheduler::dependsOn(const Operation &Op,
                               const Operation &Definition) const {
  DenseSet<const Operation *> Seen;
  SmallVector<const Operation *, 16> Stack = {&Op};
  while (!Stack.empty()) {
    const Operation *Current = Stack.pop_back_val();
    if (Current == &Definition)
      return true;
    if (Seen.insert(Current).second)
      append_range(Stack, Before.find(Current)->second);
  }
  return false;
}

DenseSet<const Operation *> BlockScheduler::reached(const Operation &Op) const {
  DenseSet<const Operation *> Seen;
  SmallVector<const Operation *, 16> Stack(Before.find(&Op)->second.begin(),
                                           Before.find(&Op)->second.end());
  while (!Stack.empty()) {
    const Operation *Current = Stack.pop_back_val();
    if (Seen.insert(Current).second)
      append_range(Stack, Before.find(Current)->second);
  }
  return Seen;
}

// The operations of the block that read V, by their place in it: a use list
// holds the order its uses were made in, which says nothing.
SmallVector<Operation *, 4> BlockScheduler::readers(const Value &V) const {
  SmallVector<Operation *, 4> Result;
  for (Operand &Use : V.uses())
    if (Operation *Op = Use.getOperation())
      if (Index.count(Op) && !is_contained(Result, Op))
        Result.push_back(Op);
  sort(Result, [&](const Operation *A, const Operation *C) {
    return Index.lookup(A) < Index.lookup(C);
  });
  return Result;
}

// Whether Reader of an old value may go in front of Definition of the new.
bool BlockScheduler::readsFirst(const Operation &Reader,
                                const Operation &Definition) const {
  return &Reader != &Definition && !Reader.hasTrait(Trait::Terminator) &&
         !is_contained(Before.find(&Definition)->second, &Reader) &&
         !dependsOn(Reader, Definition);
}

// Whether to leave Reader of the old value where the walk puts it: one of a
// register value that the next value depends on already and that, put first,
// would compute more values for later readers than a bank holds.
bool BlockScheduler::skipReached(const Value &Old, const Operation &Reader,
                                 const Operation &Definition) {
  if (Banks.empty() || Old.Type.isState())
    return false;
  auto It = ReachedCache.find(&Definition);
  if (It == ReachedCache.end())
    It = ReachedCache.try_emplace(&Definition, reached(Definition)).first;
  if (!It->second.count(&Reader))
    return false;
  // The register values that computing Reader and what it needs leaves for
  // operations of the block, or its edges, that come later.
  DenseSet<const Operation *> Inside = reached(Reader);
  Inside.insert(&Reader);
  const RegisterTable &Regs = Set.getRegisters();
  SmallVector<unsigned, 4> Waiting(Banks.size(), 0);
  for (const Operation *Op : Inside) {
    if (Op == &Reader)
      continue;
    for (const Value *R : Op->Results) {
      if (!holdsRegister(*R) || none_of(R->uses(), [&](const Operand &Use) {
            const Operation *User = Use.getOperation();
            return !User || (User->Parent == &B && !Inside.count(User));
          }))
        continue;
      for (unsigned I = 0, E = Banks.size(); I != E; ++I)
        Waiting[I] += Banks[I].domain(Regs, R->Type) != 0;
    }
  }
  for (unsigned I = 0, E = Banks.size(); I != E; ++I)
    if (Waiting[I] > Banks[I].Registers.size())
      return true;
  return false;
}

// Put the readers of Old in front of Definition, which computes its next
// value, where that makes no cycle.
void BlockScheduler::putFirst(const Value &Old, const Operation &Definition) {
  for (Operation *Reader : readers(Old))
    if (readsFirst(*Reader, Definition) &&
        !skipReached(Old, *Reader, Definition)) {
      SmallVector<Operation *, 4> &List = Before[&Definition];
      List.insert(List.begin(), Reader);
    }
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
void BlockScheduler::addTiedChainOrder(Operation &Definition,
                                       const Value &Argument) {
  Operation *Link = &Definition;
  for (unsigned I = 0; I != 64; ++I) {
    Value *V = tiedInput(*Link);
    if (!V || V == &Argument)
      return;
    for (Operation *Reader : readers(*V))
      if (tiedInput(*Reader) == V && Reader != Link &&
          readsFirst(*Reader, *Link) && !skipReached(*V, *Reader, *Link)) {
        SmallVector<Operation *, 4> &List = Before[Link];
        List.insert(List.begin(), Reader);
      }
    Operation *Def = V->getDefiningOperation();
    if (!Def || Def->Parent != &B)
      return;
    Link = Def;
  }
}

// Read the old value of a block argument before computing its next one. A
// block that passes the next value of argument `a` back along an edge while
// operations still read `a` holds both at once, in two registers, and the
// edge needs a copy. Critical edge splitting leaves the operands of a split
// edge on the edge out of its new block, so the edges of a successor that
// only this block reaches count as well.
void BlockScheduler::addLoopCarriedOrder() {
  SmallVector<BlockEdge *, 4> Edges(B.Outs.begin(), B.Outs.end());
  for (BlockEdge *Edge : B.Outs)
    if (Edge->Dest->Ins.size() == 1 && Edge->Dest != &B)
      append_range(Edges, Edge->Dest->Outs);
  for (BlockEdge *Edge : Edges)
    for (Operand *O : Edge->Operands) {
      Operation *Definition = O->get()->getDefiningOperation();
      if (!Definition || Definition->Parent != &B)
        continue;
      const Value &Argument = *Edge->Dest->Arguments[O->Number];
      putFirst(Argument, *Definition);
      addTiedChainOrder(*Definition, Argument);
    }

  // An update may reach the argument it reads through several joins: follow
  // the results along edges into arguments, at most 64 values.
  for (Operation *Definition : B.Operations) {
    SmallPtrSet<const Value *, 4> Arguments;
    for (Operand *O : Definition->Operands)
      if (O->get() && O->get()->Owner == &B)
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
          putFirst(*Argument, *Definition);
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
    if (Def && Def->Parent == &B && Set.holds(O->get()->Type))
      return Def;
  }
  return nullptr;
}

// Give every chain of flags links of its own. Two chains that start alike
// share their first links once CSE has run. The links behind a shared one
// each read its flags and overwrite them, so no order keeps both chains
// together: all but the first get a copy of the links in front of them.
void BlockScheduler::splitFlagChains() {
  SmallVector<Operation *, 32> Operations(B.Operations.begin(),
                                          B.Operations.end());
  for (Operation *Producer : Operations) {
    SmallVector<Value *, 2> Results(Producer->Results.begin(),
                                    Producer->Results.end());
    for (Value *Result : Results) {
      if (!Set.holds(Result->Type))
        continue;
      SmallVector<Operand *, 4> Links;
      for (Operand &Use : Result->uses()) {
        Operation *User = Use.getOperation();
        if (User && User->Parent == &B &&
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
      Positions Pos = positions(B);
      stable_sort(Links, [&](const Operand *A, const Operand *C) {
        return Pos.lookup(A->getOperation()) < Pos.lookup(C->getOperation());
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
  for (Operation *Op : B.Operations) {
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
          if (!Reader || Reader->Parent != &B ||
              is_contained(Members, Reader) ||
              Reader->hasTrait(Trait::Terminator))
            continue;
          for (Operation *End : Ends) {
            SmallVector<Operation *, 4> &List = Before[Reader];
            if (!is_contained(List, End) && !dependsOn(*End, *Reader))
              List.insert(List.begin(), End);
          }
        }
      }
  }
}

// The operations reachable from Roots along Successors, each behind what it
// leads to.
template <typename SuccessorsT>
static std::vector<Operation *> postOrder(ArrayRef<Operation *> Roots,
                                          SuccessorsT Successors) {
  std::vector<Operation *> Order;
  DenseSet<const Operation *> Seen;
  SmallVector<std::pair<Operation *, unsigned>, 16> Stack;
  for (Operation *Root : Roots) {
    if (!Seen.insert(Root).second)
      continue;
    Stack.push_back({Root, 0});
    while (!Stack.empty()) {
      Operation *Op = Stack.back().first;
      ArrayRef<Operation *> Next = Successors(Op);
      Operation *Found = nullptr;
      while (Stack.back().second != Next.size() && !Found) {
        Operation *Candidate = Next[Stack.back().second++];
        if (Seen.insert(Candidate).second)
          Found = Candidate;
      }
      if (Found) {
        Stack.push_back({Found, 0});
        continue;
      }
      Order.push_back(Op);
      Stack.pop_back();
    }
  }
  return Order;
}

void BlockScheduler::run() {
  if (B.Operations.empty())
    return;
  if (any_of(B.Outs, [](const BlockEdge *E) { return !E->Operands.empty(); }))
    terminator(B);
  std::vector<Operation *> Operations(B.Operations.begin(), B.Operations.end());
  Index = positions(B);
  OperationLists Definitions;
  for (Operation *Op : Operations)
    Definitions[Op] = localDefinitions(*Op);

  DenseMap<const Operation *, unsigned> Need;
  for (Operation *Op : postOrder(Operations, [&](Operation *Op) {
         return ArrayRef<Operation *>(Definitions[Op]);
       }))
    Need[Op] = registerNeed(*Op, Definitions[Op], Need);

  for (Operation *Op : Operations) {
    ArrayRef<Operation *> Local = Definitions[Op];
    // Ties go by the place in the block. For a call, definitions that feed
    // fixed-register operands follow the operand order first, which puts
    // independently computed arguments directly into their registers.
    DenseMap<const Operation *, unsigned> TieOrder;
    bool IsCall = Op->hasTrait(Trait::Call);
    for (Operation *Def : Local)
      TieOrder[Def] = (IsCall ? Op->Operands.size() : 0) + Index.lookup(Def);
    if (IsCall)
      for (Operand *O : Op->Operands) {
        Operation *Def = O->get()->getDefiningOperation();
        if (O->C.Kind == Constraint::FixedReg && Def &&
            is_contained(Local, Def))
          TieOrder[Def] = std::min(TieOrder[Def], O->Number);
      }
    // The definition of an unspillable register goes last, right in front of
    // its reader, so that nothing writes the register in between.
    SmallPtrSet<const Operation *, 2> Unspillable;
    for (Operand *O : Op->Operands)
      if (O->get() && Set.holds(O->get()->Type))
        if (Operation *Def = O->get()->getDefiningOperation())
          Unspillable.insert(Def);
    SmallVector<Operation *, 4> Order(Local.begin(), Local.end());
    stable_sort(Order, [&](const Operation *A, const Operation *C) {
      bool LastA = Unspillable.count(A), LastC = Unspillable.count(C);
      if (LastA != LastC)
        return LastC;
      unsigned NeedA = Need.lookup(A), NeedC = Need.lookup(C);
      if (NeedA != NeedC)
        return NeedA > NeedC;
      return TieOrder.lookup(A) < TieOrder.lookup(C);
    });
    Before[Op] = std::move(Order);
  }
  addLoopCarriedOrder();
  if (!Set.empty())
    addFlagChainOrder();

  // The roots are the operations nothing waits for: the terminator last, and
  // those whose results leave the block behind those without any.
  DenseSet<const Operation *> Used;
  for (auto &Entry : Before)
    Used.insert(Entry.second.begin(), Entry.second.end());
  std::vector<Operation *> Roots;
  for (Operation *Op : Operations)
    if (!Used.count(Op))
      Roots.push_back(Op);
  auto RootRank = [&](const Operation *Op) {
    return (Op->hasTrait(Trait::Terminator) ? 2 : 0) +
           any_of(Op->Results,
                  [&](const Value *R) { return holdsRegister(*R); });
  };
  stable_sort(Roots, [&](const Operation *A, const Operation *C) {
    return RootRank(A) < RootRank(C);
  });
  append_range(Roots, Operations);
  std::vector<Operation *> Schedule = postOrder(
      Roots, [&](Operation *Op) { return ArrayRef<Operation *>(Before[Op]); });
  stable_partition(Schedule.begin(), Schedule.end(), [](const Operation *Op) {
    return Op->hasTrait(Trait::Unscheduled);
  });
  // Values that live through the block need not lead to the terminator.
  auto Terminator = find_if(Schedule, [](const Operation *Op) {
    return Op->hasTrait(Trait::Terminator);
  });
  if (Terminator != Schedule.end())
    std::rotate(Terminator, Terminator + 1, Schedule.end());
  assert(Schedule.size() == B.Operations.size());
  std::copy(Schedule.begin(), Schedule.end(), B.Operations.begin());
}

std::string lindwurm::scheduleFunction(MIFunction &F,
                                       const ScheduleOptions &Options) {
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
  RegisterSet Unspillable(Regs, Options.Unspillable);
  RegisterSet Single(Regs, Options.SingleRegisters);
  // Ties go by the place in the definition order of the function: where a
  // pass left an operation in its block says nothing.
  sortIntoDefinitionOrder(F);
  for (Block *B : F.Blocks) {
    BlockScheduler Scheduler(*B, Unspillable, Options.CarriedReaderBanks);
    if (!Unspillable.empty())
      Scheduler.splitFlagChains();
    Scheduler.run();
    fixRanges(*B, Unspillable);
    fixRanges(*B, Single);
    checkRanges(*B, Single);
  }
  if (!Unspillable.empty() && !F.Blocks.empty()) {
    if (std::string Problem = FlagRepair(F, Unspillable, Options).run();
        !Problem.empty())
      return Problem;
    checkUnspillableLifetimes(F, Options.Unspillable, Options.AcrossEdges);
  }
  F.Properties |= FunctionProperty::Scheduled;
  return std::string();
}

static bool hasState(const Operation &Op) {
  return any_of(Op.Results, [](const Value *R) { return R->Type.isState(); }) ||
         any_of(Op.Operands,
                [](const Operand *O) { return O->get()->Type.isState(); });
}

void lindwurm::hoistFlagProducers(MIFunction &F, ArrayRef<MCPhysReg> Registers,
                                  ShouldScheduleAdjacent Policy) {
  const RegisterTable &Regs = F.Module->Tgt.getRegisters();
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
