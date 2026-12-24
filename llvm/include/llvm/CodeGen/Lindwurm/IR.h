//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The graph of a machine function that stays in SSA form through register
// allocation: blocks with arguments instead of phis, edges that pass values to
// them, and operations whose operands and results are SSA values. Side effects
// are ordered by `state` values and EFLAGS is an ordinary value.
//
// Everything is allocated from the arena of its MIFunction and is trivially
// destructible. A use list keeps the order its uses were made in.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_IR_H
#define LLVM_CODEGEN_LINDWURM_IR_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/CodeGen/Lindwurm/Registers.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <cstdint>
#include <cstring>

namespace llvm {
class MachineMemOperand;
} // namespace llvm

namespace llvm::lindwurm {

class Block;
class BlockEdge;
struct LandingPadActions;
class MIFunction;
class Operand;
class Operation;
struct OperationName;
struct Property;
struct StackObject;
class Value;

// A growable array of trivially destructible elements in an arena.
template <typename T> class ArenaVector {
  T *Data = nullptr;
  unsigned Size = 0;
  unsigned Capacity = 0;

  void grow(BumpPtrAllocator &A) {
    unsigned NewCapacity = Capacity ? Capacity * 2 : 2;
    T *NewData = A.Allocate<T>(NewCapacity);
    if (Size)
      std::memcpy(static_cast<void *>(NewData), Data, Size * sizeof(T));
    Data = NewData;
    Capacity = NewCapacity;
  }

public:
  using iterator = T *;
  T *begin() const { return Data; }
  T *end() const { return Data + Size; }
  unsigned size() const { return Size; }
  bool empty() const { return Size == 0; }
  T &operator[](unsigned I) const {
    assert(I < Size);
    return Data[I];
  }
  T &front() const { return (*this)[0]; }
  T &back() const { return (*this)[Size - 1]; }
  operator ArrayRef<T>() const { return ArrayRef<T>(Data, Size); }

  void push_back(BumpPtrAllocator &A, T V) { insert(A, Size, V); }
  void insert(BumpPtrAllocator &A, unsigned I, T V) {
    assert(I <= Size);
    if (Size == Capacity)
      grow(A);
    std::memmove(static_cast<void *>(Data + I + 1), Data + I,
                 (Size - I) * sizeof(T));
    Data[I] = V;
    ++Size;
  }
  void erase(unsigned I) {
    assert(I < Size);
    std::memmove(static_cast<void *>(Data + I), Data + I + 1,
                 (Size - I - 1) * sizeof(T));
    --Size;
  }
  void truncate(unsigned NewSize) {
    assert(NewSize <= Size);
    Size = NewSize;
  }
  void clear() { Size = 0; }
};

// What a value is, or what an operand requires of the value it reads.
//
// A register-class result names its class and, once allocated, its register; a
// fixed result names its register. A value of a subregister index is only
// those bits of its register. Operands name the class or register they read,
// and for a class optionally the larger class whose register the instruction
// reads around the value's.
struct Constraint {
  enum KindTy : uint8_t {
    None,
    State,
    RegClass,
    FixedReg,
    StackContents,
  };
  KindTy Kind = None;
  bool EarlyClobber = false;
  // An LLVM subregister index, 0 for none.
  uint8_t SubReg = 0;
  // For a result the operand it is tied to, for an operand the result.
  int16_t TiedTo = -1;
  uint16_t Class = 0;
  // The class whose register an operand reads around the value's, or NoClass.
  uint16_t OuterClass = NoClass;
  // The assigned, fixed or expected register, 0 for none.
  uint16_t Reg = 0;
  // Of stack contents.
  StackObject *Slot = nullptr;

  Constraint() = default;
  static Constraint state() {
    Constraint C;
    C.Kind = State;
    return C;
  }
  static Constraint regClass(unsigned Class, unsigned SubReg = 0) {
    Constraint C;
    C.Kind = RegClass;
    C.Class = Class;
    C.SubReg = SubReg;
    return C;
  }
  static Constraint fixedReg(unsigned Reg, unsigned SubReg = 0) {
    Constraint C;
    C.Kind = FixedReg;
    C.Reg = Reg;
    C.SubReg = SubReg;
    return C;
  }
  static Constraint contents(StackObject *Slot) {
    Constraint C;
    C.Kind = StackContents;
    C.Slot = Slot;
    return C;
  }

  bool isState() const { return Kind == State; }
  bool isRegister() const { return Kind == RegClass || Kind == FixedReg; }
  // The base allocation of a value, without a use's subregister selector.
  unsigned assignedReg() const { return isRegister() ? Reg : 0; }
};

// What defines values: a block its arguments, an operation its results.
class ValueProducer {
public:
  enum KindTy : uint8_t { BlockKind, OperationKind };

private:
  KindTy Kind;

protected:
  MIFunction &Fn;
  ValueProducer(KindTy Kind, MIFunction &Fn) : Kind(Kind), Fn(Fn) {}

public:
  KindTy getKind() const { return Kind; }
  MIFunction &getFunction() const { return Fn; }
};

class Value {
  friend class Operand;
  Operand *UseHead = nullptr;
  Operand *UseTail = nullptr;
  unsigned NumUses = 0;

public:
  // Unique among the values the function ever had, and dense.
  const unsigned Id;
  ValueProducer *Owner;
  // The position in the owner's arguments or results.
  unsigned Number;
  Constraint Type;

  Value(unsigned Id, ValueProducer *Owner, unsigned Number, Constraint Type)
      : Id(Id), Owner(Owner), Number(Number), Type(Type) {}

  class use_iterator
      : public iterator_facade_base<use_iterator, std::forward_iterator_tag,
                                    Operand> {
    Operand *O;

  public:
    explicit use_iterator(Operand *O = nullptr) : O(O) {}
    Operand &operator*() const { return *O; }
    inline use_iterator &operator++();
    use_iterator operator++(int) {
      use_iterator Copy = *this;
      ++*this;
      return Copy;
    }
    bool operator==(const use_iterator &RHS) const { return O == RHS.O; }
  };
  iterator_range<use_iterator> uses() const {
    return {use_iterator(UseHead), use_iterator(nullptr)};
  }
  bool hasUses() const { return NumUses != 0; }
  unsigned getNumUses() const { return NumUses; }
  Operand *getSingleUse() const { return NumUses == 1 ? UseHead : nullptr; }
  // Have every use read New instead; they follow the uses New has.
  void replaceAllUsesWith(Value &New);

  // The defining operation, or null for a block argument.
  inline Operation *getDefiningOperation() const;
  // The defining block, or null for a result of a detached operation.
  inline Block *getBlock() const;
};

// An input of an operation or a value an edge passes; null if unresolved.
class Operand {
  friend class Value;
  Value *V = nullptr;
  Operand *PrevUse = nullptr;
  Operand *NextUse = nullptr;
  Operation *Op = nullptr;
  BlockEdge *Edge = nullptr;

public:
  unsigned Number;
  // Operands of operations only.
  Constraint C;
  // Whether nothing in the block reads the value behind this operand; valid
  // while allocation walks the block.
  bool LastUse = false;

  Operand(Operation *Op, unsigned Number, Constraint C)
      : Op(Op), Number(Number), C(C) {}
  Operand(BlockEdge *Edge, unsigned Number) : Edge(Edge), Number(Number) {}

  Value *get() const { return V; }
  void set(Value *New);
  // Null for an edge operand.
  Operation *getOperation() const { return Op; }
  // Null for an operand of an operation.
  BlockEdge *getEdge() const { return Edge; }
  // The block that reads the value: of the operation, or the edge's source.
  inline Block *getReaderBlock() const;
};

inline Value::use_iterator &Value::use_iterator::operator++() {
  O = O->NextUse;
  return *this;
}

// A CFG edge, linked in the outs of its source and the ins of its destination.
// Its operands are the values of the destination's arguments.
class BlockEdge {
public:
  Block *Source;
  Block *Dest;
  ArenaVector<Operand *> Operands;

  BlockEdge(Block *Source, Block *Dest) : Source(Source), Dest(Dest) {}
  Operand &addOperand(Value *V = nullptr);
};

// What MIR records about a block as a whole.
struct BlockProperties {
  // Bytes the first instruction is aligned to.
  unsigned Alignment = 1;
  // The number of blocks, this one first, of a loop that emission keeps within
  // as few cache lines as its bytes need; 0 for none.
  unsigned LineRun = 0;
  bool LandingPad = false;
  bool NoEdgeHoist = false;
  // Entered with every register clobbered.
  bool AbnormalEntry = false;
  bool HasBlockAddress = false;
  bool HasIrrLoopWeight = false;
  bool HasProbabilities = false;
  // The probabilities are the branch's own profile weights.
  bool ProfiledProbabilities = false;
  bool HasJumpTable = false;
  // What the landing pad catches, or null where nothing says.
  const LandingPadActions *Actions = nullptr;
  // The label of the blockaddress an indirect branch lands here for.
  StringRef BlockAddress;
  uint64_t IrrLoopWeight = 0;
  // One numerator over 2^31 per outgoing edge.
  ArrayRef<uint32_t> Probabilities;
  // Outgoing edge indices, by table position.
  ArrayRef<unsigned> JumpTable;
};

class Block : public ValueProducer {
  static Block *getSource(BlockEdge *E) { return E->Source; }
  static Block *getDest(BlockEdge *E) { return E->Dest; }

public:
  // Unique among the blocks the function ever had.
  const unsigned Number;
  ArenaVector<BlockEdge *> Ins;
  ArenaVector<BlockEdge *> Outs;
  ArenaVector<Value *> Arguments;
  // Without meaning before scheduling, except that a terminator is last.
  ArenaVector<Operation *> Operations;
  StringRef Name;
  BlockProperties Props;

  Block(MIFunction &Fn, unsigned Number)
      : ValueProducer(BlockKind, Fn), Number(Number) {}
  static bool classof(const ValueProducer *P) {
    return P->getKind() == BlockKind;
  }

  // For the generic graph algorithms.
  void printAsOperand(raw_ostream &OS, bool = true) const { OS << Name; }

  using pred_iterator = mapped_iterator<BlockEdge **, Block *(*)(BlockEdge *)>;
  using succ_iterator = pred_iterator;
  // One per edge: a block is repeated for parallel edges.
  iterator_range<pred_iterator> predecessors() const {
    return map_range(make_range(Ins.begin(), Ins.end()), getSource);
  }
  iterator_range<succ_iterator> successors() const {
    return map_range(make_range(Outs.begin(), Outs.end()), getDest);
  }

  Operation *getTerminator() const;
  Value &addArgument(Constraint Type);
  BlockEdge &addSuccessor(Block &Dest);
};

class Operation : public ValueProducer {
public:
  // Unique among the operations the function ever had, and dense.
  const unsigned Id;
  const OperationName *Name;
  // Null while detached.
  Block *Parent = nullptr;
  ArenaVector<Operand *> Operands;
  ArenaVector<Value *> Results;
  // One per field of the opcode's properties, see OperationName::Fields.
  Property *Props = nullptr;
  // What LLVM knows of the memory that the operation accesses, for the passes
  // behind the export. Empty if nothing is known, which is always correct.
  ArrayRef<MachineMemOperand *> MemRefs;

  Operation(MIFunction &Fn, unsigned Id, const OperationName *Name)
      : ValueProducer(OperationKind, Fn), Id(Id), Name(Name) {}
  static bool classof(const ValueProducer *P) {
    return P->getKind() == OperationKind;
  }

  inline bool hasTrait(unsigned Trait) const;
  Operand &addOperand(Constraint C, Value *V = nullptr);
  Value &addResult(Constraint Type);
};

inline Operation *Value::getDefiningOperation() const {
  return dyn_cast<Operation>(Owner);
}

inline Block *Value::getBlock() const {
  if (auto *B = dyn_cast<Block>(Owner))
    return B;
  return cast<Operation>(Owner)->Parent;
}

inline Block *Operand::getReaderBlock() const {
  return Op ? Op->Parent : Edge->Source;
}

// Insert the detached New in front of Before.
void insertBefore(Operation &Before, Operation &New);
// Put the detached New into B, in front of its terminator.
void insertAtEnd(Block &B, Operation &New);
// Move Op into B, in front of its terminator.
void moveToEnd(Operation &Op, Block &B);
// Take Op, whose results nothing reads, out of its block and the use lists of
// what it reads. It is detached for good: Parent stays null.
void removeOperation(Operation &Op);
// Op also stands for Other, which made the same access: what is known of its
// memory has to hold for both.
void mergeMemRefs(Operation &Op, const Operation &Other);
// Drop Arg from its block with the operand that feeds it on every incoming
// edge. Its uses stay: the caller owes them another value.
void removeBlockArgument(Value &Arg);
// Take the arguments of B that Remove holds for off, with what the edges pass
// them. Nothing may read them.
void removeBlockArguments(Block &B, function_ref<bool(const Value &)> Remove);

} // namespace llvm::lindwurm

#endif
