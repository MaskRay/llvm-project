//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Machine IR on the graph of IR.h: opcodes with their operand and result
// specifications, the properties of an operation (immediates, condition codes
// and address modes are properties, not operands), functions and modules, and
// the interface of a target.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_MIR_H
#define LLVM_CODEGEN_LINDWURM_MIR_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/CodeGen/Lindwurm/IR.h"
#include "llvm/CodeGen/Lindwurm/Registers.h"
#include "llvm/Support/StringSaver.h"
#include <memory>
#include <string>
#include <vector>

namespace llvm::lindwurm {

namespace Trait {
enum : unsigned {
  Terminator = 1 << 0,
  // Not removed when its results are unused.
  Keep = 1 << 1,
  // Overwrites the registers of its `clobbers` property.
  Clobbers = 1 << 2,
  Call = 1 << 3,
  // Without a scheduled position; kept at the start of its block.
  Unscheduled = 1 << 4,
  // Ordered like any operation, but emits no instruction.
  NoCode = 1 << 5,
  // Two executions may give different results: never merged or copied.
  Distinct = 1 << 6,
  Rematerializable = 1 << 7,
  AsCheapAsMove = 1 << 8,
  SideEffects = 1 << 9,
  MayLoad = 1 << 10,
  MayStore = 1 << 11,
  LockPrefix = 1 << 12,
};
} // namespace Trait

// How an opcode uses the ordered outgoing edges of its block.
enum class ControlFlow : uint8_t {
  None,
  // One edge, the jump destination.
  Jump,
  // One or more possible successors and no fallthrough.
  Indirect,
  // Two edges, taken and not taken; emission may invert the condition.
  Conditional,
  // As Conditional, but the instruction and its taken target stay.
  ConditionalFixed,
  // One edge, carrying values to the function's exit block.
  Exit,
  // No edges: control does not continue.
  NoReturn,
  // Two edges, the second never taken: the way out of an infinite loop.
  Always,
  // Edges no instruction takes, to where a second return arrives.
  Dispatch,
  // A call that may throw: the return, then the landing pad.
  Invoke,
  // Inline assembly that may jump to the edges behind the first.
  AsmGoto,
};

// One operand or result an opcode declares.
struct OperandSpec {
  enum KindTy : uint8_t {
    ReadState,
    WriteState,
    // The state result of an operation that only reads memory.
    AntiDependencyState,
    ReadRegister,
    WriteRegister,
    Immediate,
    ConditionCode,
    // Base and index become operands the address property refers to.
    Address,
    BranchTarget,
    CallTarget,
    // The operands of inline assembly, which its properties describe.
    AsmOperands,
  };
  KindTy Kind = ReadState;
  bool IsFixedReg = false;
  bool EarlyClobber = false;
  // The operation may leave this result out.
  bool Omissible = false;
  // The operand or result index, -1 for a property-only operand.
  int16_t Index = -1;
  // A register class or, with IsFixedReg, a register.
  uint16_t RegOrClass = 0;
  // For a result, the operand it is tied to.
  int16_t TiedTo = -1;
  // The properties field of an immediate, condition code, address or call
  // target.
  int8_t Field = -1;
  // The operand of the MCInstrDesc this comes from, -1 for an implicit one.
  int16_t MCOperand = -1;
};

enum class PropertyKind : uint8_t {
  Int,
  // A symbol or frame slot with a relocation and an offset.
  ConstantAddress,
  // An immediate that may also be a ConstantAddress.
  IntOrConstantAddress,
  Address,
  ConditionCode,
  // The register units an instance clobbers.
  Clobbers,
  // A register class, or `state`.
  RegClass,
  String,
  // What a conditional move keeps of the select it comes from; behind the
  // other fields, written by name, and no part of the operation's identity.
  SelectHints,
  // The operands a trap keeps alive in frame slots instead, and the slots:
  // `[1: stack, 3: stack.1]`, or nothing while there are none.
  KeptSlots,
  // What each `$N` of an inline assembly template stands for, a kind and the
  // index of a result (`r`), an operand (`o`, memory `m`, an address `a`) or
  // an edge (`l`), or a number, with a width and a detail where the kind has
  // one, and the operands tied to results: `("r1", "m1:32"), ties=(2: 1)`.
  AsmOperands,
  // The word `intel` for a template in that dialect, else nothing.
  IntelDialect,
};

struct PropertyField {
  PropertyKind Kind;
  // The register classes of the base and index of an Address.
  uint16_t BaseClass = 0;
  uint16_t IndexClass = 0;
};

struct OperationName {
  enum NamespaceTy : uint8_t { Generic, X86 };
  StringRef Name;
  NamespaceTy Namespace = X86;
  unsigned Traits = 0;
  ControlFlow Shape = ControlFlow::None;
  // The MCInstrInfo opcode, 0 for an opcode LLVM does not have.
  unsigned MCOpcode = 0;
  ArrayRef<OperandSpec> Specs;
  ArrayRef<PropertyField> Fields;

  bool hasTrait(unsigned Trait) const { return Traits & Trait; }
  // The first spec of a kind, or null.
  const OperandSpec *findSpec(OperandSpec::KindTy Kind) const {
    for (const OperandSpec &S : Specs)
      if (S.Kind == Kind)
        return &S;
    return nullptr;
  }
  // The spec of the result that MCInstrDesc operand MCOperand defines, or of
  // the operand it reads; null if there is none.
  const OperandSpec *findMCOperand(unsigned MCOperand) const {
    for (const OperandSpec &S : Specs)
      if (S.MCOperand == int(MCOperand))
        return &S;
    return nullptr;
  }
};

inline bool Operation::hasTrait(unsigned Trait) const {
  return Name->hasTrait(Trait);
}

inline Operation *Block::getTerminator() const {
  return Operations.empty() ? nullptr : Operations.back();
}

// The operations of the generic dialect that selected MIR still has.
namespace GenericOp {
// A state that orders nothing; the function has at most one.
extern const OperationName ArbitraryState;
// Bits nobody chose, the same for every reader: freeze(undef).
extern const OperationName Arbitrary;
// The state after all of its state operands.
extern const OperationName StateJoin;
// The entry state made the state that stack accesses read.
extern const OperationName FrameSetup;
extern const OperationName LoopInfinite;
extern const OperationName AbnormalDispatch;
} // namespace GenericOp

enum class Relocation : uint8_t {
  Absolute,
  RipRel,
  GotPcRel,
  StackAddress,
  Plt,
  TpOff,
  DtpOff,
  GotTpOff,
  TlsGd,
  TlsLd,
  Tlvp,
  TlsDesc,
};
StringRef relocationName(Relocation R);
bool parseRelocation(StringRef Name, Relocation &R);

enum class Segment : uint8_t { None, FS, GS, SS };

enum class StackModel : uint8_t { Opaque, DirectAccesses, ContentsSSA };

// A distinct storage object in the frame.
struct StackObject {
  uint64_t Size = 0;
  uint64_t Alignment = 1;
  StringRef Name;
  StackModel Model = StackModel::Opaque;
  bool HasIncomingOffset = false;
  bool HasOutgoingOffset = false;
  bool HasOffset = false;
  // The prologue pushes the first store into this slot.
  bool PushedStore = false;
  // The stack protector's copy of the guard.
  bool Protector = false;
  bool DoesNotEscape = false;
  // Made by register allocation for a value.
  bool IsSpillSlot = false;
  bool LifetimeScoped = false;
  // The callee-saved register the prologue pushes into this slot, 0 for none.
  uint16_t Pushed = 0;
  // Fixed ABI locations, relative to the entry or the body's stack pointer.
  int64_t IncomingOffset = 0;
  int64_t OutgoingOffset = 0;
  // From the body's stack pointer, assigned by frame layout.
  int64_t Offset = 0;
};

struct ConstantAddress {
  enum SymbolKindTy : uint8_t { NoSymbol, Global, Slot, JumpTable };
  int64_t Offset = 0;
  Relocation Reloc = Relocation::Absolute;
  SymbolKindTy SymbolKind = NoSymbol;
  // The name of a global, or of a slot until it is resolved.
  StringRef Symbol;
  StackObject *Object = nullptr;
  // The block that owns the jump table.
  Block *TableBlock = nullptr;
};

struct AddressMode {
  bool HasAddress = false;
  ConstantAddress Address;
  // Operand indices, -1 for none.
  int Base = -1;
  int Index = -1;
  // The index is shifted left by this.
  unsigned Scale = 0;
  Segment Seg = Segment::None;
};

// The probabilities of a conditional move taking its second source and keeping
// its first, whether they are profile weights, and whether the condition
// follows no pattern a predictor learns.
struct SelectHints {
  bool HasProbabilities = false;
  bool Profiled = false;
  bool Unpredictable = false;
  uint32_t Probabilities[2] = {0, 0};
};

// The value of one properties field.
struct Property {
  int64_t Int = 0;
  // Int is a number above INT64_MAX, and written so.
  bool IntIsUnsigned = false;
  // An IntOrConstantAddress field holds an address.
  bool IsAddress = false;
  // Also holds the ConstantAddress of that kind of field.
  AddressMode Address;
  unsigned ConditionCode = 0;
  RegUnits Units;
  // NoClass for `state`.
  unsigned RegClass = NoClass;
  StringRef String;
  SelectHints Hints;
  ArrayRef<std::pair<unsigned, StackObject *>> Slots;
  ArrayRef<StringRef> AsmOperands;
  // An operand and the result it shares a register with.
  ArrayRef<std::pair<unsigned, unsigned>> AsmTies;
  bool Flag = false;
};

struct LandingPadClause {
  bool IsFilter;
  // Type info symbols; an empty data pointer stands for null.
  ArrayRef<StringRef> TypeInfos;
};

struct LandingPadActions {
  bool Cleanup = false;
  ArrayRef<LandingPadClause> Clauses;
};

namespace FunctionProperty {
enum : unsigned {
  Scheduled = 1 << 0,
  RegistersAssigned = 1 << 1,
  FrameLayouted = 1 << 2,
  FrameLowered = 1 << 3,
  BlocksLayouted = 1 << 4,
  DynamicStack = 1 << 5,
  FrameAddressTaken = 1 << 6,
  Profiled = 1 << 7,
  HotEntry = 1 << 8,
  Cold = 1 << 9,
};
} // namespace FunctionProperty

class MIModule;

class MIFunction {
  struct ValueName {
    StringRef Name;
    unsigned Number = 0;
    bool Numbered = false;
  };
  DenseMap<const Value *, ValueName> ValueNames;
  StringMap<unsigned> BlockNameSuffixes;
  unsigned NumBlockNumbers = 0;
  unsigned NumOperationIds = 0;
  unsigned NumValueIds = 0;

public:
  BumpPtrAllocator Alloc;
  StringSaver Strings{Alloc};
  MIModule *Module = nullptr;
  std::string Name;
  unsigned Properties = 0;
  // Entry first, exit last.
  std::vector<Block *> Blocks;
  // The names of values and slots, and of blocks.
  StringSet<> Names;
  StringSet<> BlockNames;
  // The slots that have a name, in naming order.
  std::vector<StackObject *> StackObjects;
  // Bytes the prologue subtracts from the stack pointer.
  uint64_t FrameSize = 0;

  // Entries in LLVM syntax, as written.
  std::string Attributes;
  std::string Personality;
  std::string ConstantPool;
  bool HasConstantPool = false;
  bool HasSectionPrefix = false;
  std::string SectionPrefix;
  bool HasProfile = false;
  uint64_t ProfileEntry = 0;
  uint64_t ProfileCold = 0;
  bool HasTypeInfos = false;
  // An empty data pointer stands for null.
  std::vector<StringRef> TypeInfos;
  std::vector<StringRef> BlockAddresses;
  // `debug` and what follows it on its line.
  std::string Debug;

  MIFunction() = default;
  MIFunction(const MIFunction &) = delete;

  bool hasProperty(unsigned P) const { return Properties & P; }
  Block &getEntry() const { return *Blocks.front(); }
  Block &getExit() const { return *Blocks.back(); }
  // Above every Block::Number.
  unsigned getNumBlockNumbers() const { return NumBlockNumbers; }
  // Above every Operation::Id.
  unsigned getNumOperationIds() const { return NumOperationIds; }
  // Above every Value::Id.
  unsigned getNumValueIds() const { return NumValueIds; }
  unsigned takeValueId() { return NumValueIds++; }

  // A block that is not in Blocks yet.
  Block &createBlock(StringRef Name);
  // A detached operation with default properties.
  Operation &createOperation(const OperationName &Name);
  // A detached copy of Op that reads the same values.
  Operation &cloneOperation(const Operation &Op);
  StackObject &createStackObject(uint64_t Size, uint64_t Alignment);
  template <typename T> ArrayRef<T> copyArray(ArrayRef<T> Values) {
    T *Data = Alloc.Allocate<T>(Values.size());
    std::uninitialized_copy(Values.begin(), Values.end(), Data);
    return ArrayRef<T>(Data, Values.size());
  }

  // Name V, with a numeric suffix if the name is taken. A number is no name:
  // definitions are numbered anew whenever the function is printed.
  StringRef setValueName(Value &V, StringRef Name);
  void setValueNumber(Value &V, unsigned Number);
  // Number the values without a name in the order of Order, the operations of
  // each block, from 0.
  void numberValues(ArrayRef<std::vector<Operation *>> Order);
  // `%name` or `%number`.
  void printValueName(raw_ostream &OS, const Value &V) const;
  // The name of Slot, assigned on first use.
  StringRef getStackObjectName(StackObject &Slot);
  void registerStackObject(StackObject &Slot, StringRef Name);
};

class Target;

class MIModule {
public:
  const Target &Tgt;
  std::string Triple;
  std::string DataLayout;
  bool HasAddrsig = false;
  std::vector<std::string> Addrsig;
  // The text of the data blocks, in LLVM syntax.
  std::string Data;
  std::vector<std::unique_ptr<MIFunction>> Functions;

  explicit MIModule(const Target &Tgt) : Tgt(Tgt) {}
};

// Whether reading V needs nothing of it: the ArbitraryState, or an Arbitrary
// with at most one reader, in its own block, and no register, which is never
// live and whose read takes any bits.
bool isArbitrary(const Value *V);

// Whether V is the state that FrameSetup defines. Reading it only says that
// the frame exists: it confines an operation to no block.
bool isFrameReady(const Value *V);

// Whether B is the block that the abnormal edges of calls that return twice
// lead to. Nothing is emitted for it.
bool isDispatchBlock(const Block &B);

// The register units Op overwrites: its fixed results and what it clobbers.
RegUnits getClobberedUnits(const Operation &Op, const RegisterTable &Regs);
// The clobber mask alone: what a value living across Op loses.
RegUnits getClobberMask(const Operation &Op);

// The operations of each block in the order a dump shows them: that of the
// lists once the function is scheduled, and before that one with every
// operation behind what it reads, the terminator last.
std::vector<std::vector<Operation *>> printedOperations(const MIFunction &F);
// Put the lists of F into the order of an unscheduled function, with every
// operation behind what it reads, and the incoming edges
// of each block into the order of their sources: what a pass whose result
// follows the order in which it visits operations starts from, so that it
// does the same after a dump was read back.
void sortIntoDefinitionOrder(MIFunction &F);
// Order the incoming edges of each block by their sources, as the blocks are
// listed, and by their place there: the order that parsing a dump gives.
void sortIncomingEdges(MIFunction &F);

// Put a new block without arguments, listed behind the source, on Edge. Edge
// then leaves the new block, with its operands and its place among the
// incoming edges of its destination, and a new edge has its place among the
// outgoing edges of the source. An uncommitted arbitrary value that only Edge
// reads moves into the new block, and so does the label of a blockaddress that
// the source jumps to. The caller adds the terminator.
Block &splitEdge(MIFunction &F, BlockEdge &Edge);

// What MIR needs to know of a target.
class Target {
public:
  virtual ~Target();
  virtual const RegisterTable &getRegisters() const = 0;
  // The opcode of the target dialect that is spelled Name, or null.
  virtual const OperationName *lookupOperation(StringRef Name) const = 0;
  virtual StringRef getConditionCodeName(unsigned CC) const = 0;
  virtual bool lookupConditionCode(StringRef Name, unsigned &CC) const = 0;
  // Complete an operation read from text with what the text does not spell
  // out. Returns what is wrong with it, or an empty string.
  virtual std::string finishOperation(Operation &Op) const = 0;
};

} // namespace llvm::lindwurm

#endif
