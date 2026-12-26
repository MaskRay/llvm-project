# The IR Core

The classes in `clang/include/clang/CIR/IR` hold CIR in memory: operations, values, blocks, regions, types, attributes and locations.
This document describes what code that uses them has to know.

## Handles

`Operation`, `Block` and `Region` are handles, which are the size of a pointer and are passed by value.
So are the classes of ops such as `cir::LoadOp`, and of types and attributes.
A default-constructed handle is null.

```cpp
void visit(cir::Operation op) {
  if (auto load = llvm::dyn_cast<cir::LoadOp>(op))
    use(load.getAddr());
}
```

What a handle names is in the arena of its `cir::Context`.
`erase` returns the memory for reuse, so a handle to an erased object must not be used.
Builds with `EXPENSIVE_CHECKS` or AddressSanitizer do not reuse the memory of operations, values and uses.

`Owning<T>` owns an operation, block or region that is not in the IR, and destroys it at the end of the scope unless it is released.
`parseModule` returns an `Owning<Module>`.

## Values and tables

A `Value` is 4 bytes: the position of the value in a table of the context.
It cannot find that table, so functions that look at the value take a `const Tables &`.
Operations, blocks, regions, builders and contexts convert to it.

```cpp
cir::Value addr = load.getAddr();
cir::Type type = addr.getType(load);
cir::Operation def = addr.getDefiningOp(load);
```

Pass the operation or region at hand and not the context, so that each function can get its own tables without a change to the caller.

## Uses

A value has the number of its uses, but no list of them.
`use_empty`, `hasOneUse` and `hasNUses` take constant time.

A `Users` object finds the uses.
Its first lookup in a function collects those of the whole function, and later ones search the result.
It notices when a change to the IR made it miss a use, and collects them again.
A transformation that looks up many values and changes the IR should therefore change it through `Users::replaceAllUsesWith` and call `Users::add` for new operations, or use a `Rewriter`, which does both.

```cpp
cir::Users users(func.getBody());
for (cir::OpOperand *use : users.getUses(value))
  visit(use->getOwner());
```

`Value::replaceAllUsesWith` needs no `Users`, but searches all operands in the context until it has seen as many uses as the value has.
`Value::moveUsesTo` needs no search if the new value has no uses and both definitions have one result.

Each operation in a module is self-contained: it has no operands, and the values in it are not used in another one.
The verifier checks this.

## Types and attributes

Types and attributes are immutable and uniqued in the context, so comparing two of them compares pointers.
Record types can be completed after they are created.

The parameters of an op that TableGen knows are packed fields of the operation, with typed accessors.
Other attributes are in a dictionary.
An `AttrKey<T>` is the name of an attribute along with its type:

```cpp
inline constexpr cir::AttrKey<cir::StringAttr> SectionName{"cir.section"};
cir::StringAttr section = op.getAttr(SectionName);
```

## Locations

A `Location` is a range of the source that Clang compiles, or a `LocationAttr`.
An operation stores the raw encodings of the two `clang::SourceLocation`s, and they become file names, lines and columns only for text output and diagnostics.
`Location::resolve` does that.

## Memory

A context reserves a range of the address space that is aligned to its size: 4 GiB, or 512 MiB on a 32-bit host.
Objects refer to each other with 32-bit offsets in the range, which `Ref<T>` wraps, and the address of any object gives the context.
Operations, values and uses are in an array each, so each has an index: `Operation::getId` and `Value::getId`.
An analysis can use them as keys of a vector.

Lowering to LLVM IR releases the memory of each function that it has finished, see `BodyMemory`.
The IR may not change any more from then on.

A context and its modules are used by one thread.

## Checks

- `cir::verify` checks the structure, the constraints of each op and dominance.
  It returns at once if the IR has not changed since the last time.
- `cir::checkConsistency` checks what the verifier takes for granted: the counts of uses, the owners of operands and results, and the predecessors of blocks.
- `clang/unittests/CIR/MutationTest.cpp` applies random changes to a function and compares it with a simple model.
