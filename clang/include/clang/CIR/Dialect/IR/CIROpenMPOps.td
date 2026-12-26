//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// OpenMP constructs. An operation says what the OpenMP runtime has to do. Data
// sharing needs no operation: a variable that is defined outside of a region
// is shared, and a private copy is a cir.alloca in the region. No operation
// implies a barrier at its end, except for cir.omp.parallel.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIROPENMPOPS_TD
#define CLANG_CIR_DIALECT_IR_CIROPENMPOPS_TD

// An operation whose body runs in some threads and ends with cir.yield. An
// exception must not leave the body.
class CIR_OmpRegionOp<string mnemonic, list<Trait> traits = []>
    : CIR_EnterAnyRegionBranchOpBase<"omp." # mnemonic, !listconcat(traits, [AutomaticAllocationScope])> {
  let regions = (region AnyRegion:$body);
}

// The values are those of llvm::omp::ProcBindKind.
def CIR_OmpProcBind : CIR_I32Enum<"OmpProcBind", "OpenMP thread affinity policy", [
  I32EnumCase<"Master", 2, "master">,
  I32EnumCase<"Close", 3, "close">,
  I32EnumCase<"Spread", 4, "spread">,
  I32EnumCase<"Primary", 5, "primary">,
  I32EnumCase<"Default", 6, "default">
]>;
def CIR_OmpProcBindAttr : CIR_EnumAttr<CIR_OmpProcBind, "omp.proc_bind">;

def CIR_OmpParallelOp : CIR_OmpRegionOp<"parallel", [AttrSizedOperandSegments, NoRegionArguments]> {
  let summary = "Runs the body in each thread of a new team";
  let arguments = (ins
    Optional<CIR_BoolType>:$if_cond,
    Optional<CIR_SInt32>:$num_threads,
    DefaultValuedAttr<CIR_OmpProcBindAttr, "OmpProcBind::Default">:$proc_bind
  );
  let assemblyFormat = [{
    (`if` `(` $if_cond^ `)`)?
    (`num_threads` `(` $num_threads^ `)`)?
    (`proc_bind` `(` enum($proc_bind)^ `)`)?
    $body attr-dict
  }];
}

def CIR_OmpTeamsOp : CIR_OmpRegionOp<"teams", [AttrSizedOperandSegments, NoRegionArguments]> {
  let summary = "Runs the body in the initial thread of each team of a league";
  let arguments = (ins
    Optional<CIR_BoolType>:$if_cond,
    Optional<CIR_SInt32>:$num_teams_lower,
    Optional<CIR_SInt32>:$num_teams,
    Optional<CIR_SInt32>:$thread_limit
  );
  let assemblyFormat = [{
    (`if` `(` $if_cond^ `)`)?
    (`num_teams_lower` `(` $num_teams_lower^ `)`)?
    (`num_teams` `(` $num_teams^ `)`)?
    (`thread_limit` `(` $thread_limit^ `)`)?
    $body attr-dict
  }];
}

def CIR_OmpLoopKind : CIR_I32Enum<"OmpLoopKind", "who shares the iterations of an OpenMP loop", [
  I32EnumCase<"For", 0, "for">,
  I32EnumCase<"Distribute", 1, "distribute">,
  I32EnumCase<"Simd", 2, "simd">
]>;
def CIR_OmpLoopKindAttr : CIR_EnumAttr<CIR_OmpLoopKind, "omp.loop_kind">;

// The values are those of llvm::omp::ScheduleKind.
def CIR_OmpSchedule : CIR_I32Enum<"OmpSchedule", "OpenMP loop schedule", [
  I32EnumCase<"Static", 2, "static">,
  I32EnumCase<"Dynamic", 3, "dynamic">,
  I32EnumCase<"Guided", 4, "guided">,
  I32EnumCase<"Auto", 5, "auto">,
  I32EnumCase<"Runtime", 6, "runtime">,
  I32EnumCase<"Default", 8, "default">
]>;
def CIR_OmpScheduleAttr : CIR_EnumAttr<CIR_OmpSchedule, "omp.schedule">;

def CIR_OmpLoopOp : CIR_OmpRegionOp<"loop", [AttrSizedOperandSegments]> {
  let summary = "Shares the iterations of a loop";
  let description = [{
    Runs the body for each value of its argument from 0 up to `num_iterations`,
    not included. `kind` says who shares the iterations: the threads of the team
    (`for`), the teams (`distribute`) or the SIMD lanes of the thread (`simd`).
    Whether this thread ran the last iteration is stored to `last`.

    ```
    cir.omp.loop for(%n : !u32i) schedule(static) chunk(%c : !u32i) {
    ^bb0(%iv: !u32i):
      ...
    }
    ```
  }];
  let arguments = (ins
    CIR_OmpLoopKindAttr:$kind,
    CIR_AnyFundamentalIntType:$num_iterations,
    DefaultValuedAttr<CIR_OmpScheduleAttr, "OmpSchedule::Default">:$schedule,
    Optional<CIR_AnyFundamentalIntType>:$chunk,
    UnitAttr:$monotonic,
    UnitAttr:$nonmonotonic,
    UnitAttr:$ordered,
    UnitAttr:$simd,
    OptionalAttr<I64Attr>:$simdlen,
    OptionalAttr<I64Attr>:$safelen,
    Optional<CIR_PtrTo<CIR_BoolType, "bool type">>:$last
  );
  let assemblyFormat = [{
    enum($kind) `(` $num_iterations `:` type($num_iterations) `)`
    (`schedule` `(` enum($schedule)^ `)`)?
    (`chunk` `(` $chunk^ `:` type($chunk) `)`)?
    (`monotonic` $monotonic^)?
    (`nonmonotonic` $nonmonotonic^)?
    (`ordered` $ordered^)?
    (`simd` $simd^)?
    (`simdlen` `(` $simdlen^ `)`)?
    (`safelen` `(` $safelen^ `)`)?
    (`last` `(` $last^ `:` type($last) `)`)?
    $body attr-dict
  }];
  let hasVerifier = 1;
}

def CIR_OmpSingleOp : CIR_OmpRegionOp<"single", [NoRegionArguments]> {
  let summary = "Runs the body in one thread of the team";
  let description = [{
    With `copyprivate`, `copy_fn` then runs in each of the other threads. Its
    arguments are the `copy_list` of that thread and of the one that ran the
    body. The threads wait until all of them are done.
  }];
  let arguments = (ins
    Optional<CIR_AnyPtrType>:$copy_list,
    OptionalAttr<SymbolRefAttr>:$copy_fn
  );
  let assemblyFormat = [{
    (`copyprivate` `(` $copy_list^ `:` type($copy_list) `,` $copy_fn `)`)?
    $body attr-dict
  }];
}

def CIR_OmpMasterOp : CIR_OmpRegionOp<"master", [NoRegionArguments]> {
  let summary = "Runs the body in the primary thread";
  let assemblyFormat = "$body attr-dict";
}

def CIR_OmpMaskedOp : CIR_OmpRegionOp<"masked", [NoRegionArguments]> {
  let summary = "Runs the body in the thread with the number `filter`";
  let arguments = (ins CIR_SInt32:$filter);
  let assemblyFormat = "`filter` `(` $filter `)` $body attr-dict";
}

def CIR_OmpCriticalOp : CIR_OmpRegionOp<"critical", [NoRegionArguments]> {
  let summary = "Runs the body in one thread at a time";
  let description = [{
    Regions with the same name exclude each other, and so do the ones without a
    name.
  }];
  let arguments = (ins
    OptionalAttr<StrAttr>:$name,
    DefaultValuedAttr<I32Attr, "0">:$hint
  );
  let assemblyFormat = "($name^)? (`hint` `(` $hint^ `)`)? $body attr-dict";
}

def CIR_OmpOrderedOp : CIR_OmpRegionOp<"ordered", [NoRegionArguments]> {
  let summary = "Runs the body in the order of the iterations";
  let arguments = (ins UnitAttr:$simd);
  let assemblyFormat = "(`simd` $simd^)? $body attr-dict";
}

def CIR_OmpTaskgroupOp : CIR_OmpRegionOp<"taskgroup", [NoRegionArguments]> {
  let summary = "Waits for the tasks that the body and its tasks generate";
  let assemblyFormat = "$body attr-dict";
}

def CIR_OmpTaskOp : CIR_OmpRegionOp<"task", [AttrSizedOperandSegments, NoRegionArguments]> {
  let summary = "Generates a task that runs the body";
  let description = [{
    The values that the body uses are copied when the task is generated, but not
    the memory that they point to. `dependences` points to an array of
    `kmp_depend_info`. The handle of the event that also has to be fulfilled for
    the task to complete is stored to `detach`.
  }];
  let arguments = (ins
    Optional<CIR_BoolType>:$if_cond,
    Optional<CIR_BoolType>:$final,
    Optional<CIR_SInt32>:$priority,
    UnitAttr:$untied,
    UnitAttr:$mergeable,
    Optional<CIR_AnyPtrType>:$detach,
    Optional<CIR_VoidPtrType>:$dependences,
    Optional<CIR_SInt32>:$num_dependences
  );
  let assemblyFormat = [{
    (`if` `(` $if_cond^ `)`)?
    (`final` `(` $final^ `)`)?
    (`priority` `(` $priority^ `)`)?
    (`untied` $untied^)?
    (`mergeable` $mergeable^)?
    (`detach` `(` $detach^ `:` type($detach) `)`)?
    (`depend` `(` $dependences^ `,` $num_dependences `)`)?
    $body attr-dict
  }];
}

def CIR_OmpTaskEventOp : CIR_Op<"omp.task_event"> {
  let summary = "The event of the enclosing task, which has `detach`";
  let results = (outs CIR_VoidPtrType:$event);
  let assemblyFormat = "`:` type($event) attr-dict";
}

def CIR_OmpTaskwaitOp : CIR_Op<"omp.taskwait", [AttrSizedOperandSegments]> {
  let summary = "Waits for the child tasks of the current task";
  let description = "With `depend`, waits only for the ones it depends on.";
  let arguments = (ins
    UnitAttr:$nowait,
    Optional<CIR_VoidPtrType>:$dependences,
    Optional<CIR_SInt32>:$num_dependences
  );
  let assemblyFormat = [{
    (`nowait` $nowait^)?
    (`depend` `(` $dependences^ `,` $num_dependences `)`)?
    attr-dict
  }];
}

def CIR_OmpTaskyieldOp : CIR_Op<"omp.taskyield"> {
  let summary = "Lets the thread switch to another task";
  let assemblyFormat = "attr-dict";
}

def CIR_OmpBarrierKind : CIR_I32Enum<"OmpBarrierKind", "what an OpenMP barrier belongs to", [
  I32EnumCase<"Explicit", 0, "explicit">,
  I32EnumCase<"Implicit", 1, "implicit">,
  I32EnumCase<"For", 2, "for">,
  I32EnumCase<"Sections", 3, "sections">,
  I32EnumCase<"Single", 4, "single">
]>;
def CIR_OmpBarrierKindAttr : CIR_EnumAttr<CIR_OmpBarrierKind, "omp.barrier_kind">;

def CIR_OmpBarrierOp : CIR_Op<"omp.barrier"> {
  let summary = "Waits for the other threads of the team";
  let description = "The kind only informs tools.";
  let arguments = (ins CIR_OmpBarrierKindAttr:$kind);
  let assemblyFormat = "enum($kind) attr-dict";
}

def CIR_OmpCancelRegion : CIR_I32Enum<"OmpCancelRegion", "OpenMP region to cancel", [
  I32EnumCase<"Parallel", 1, "parallel">,
  I32EnumCase<"For", 2, "for">,
  I32EnumCase<"Sections", 3, "sections">,
  I32EnumCase<"Taskgroup", 4, "taskgroup">
]>;
def CIR_OmpCancelRegionAttr : CIR_EnumAttr<CIR_OmpCancelRegion, "omp.cancel_region">;

def CIR_OmpCancelOp : CIR_Op<"omp.cancel"> {
  let summary = "Cancels a region, or with `point` checks whether it is cancelled";
  let description = "The result says whether the thread has to leave the region.";
  let arguments = (ins UnitAttr:$point, CIR_OmpCancelRegionAttr:$region);
  let results = (outs CIR_BoolType:$cancelled);
  let assemblyFormat = "(`point` $point^)? enum($region) `:` type($cancelled) attr-dict";
}

def CIR_OmpCancelBarrierOp : CIR_Op<"omp.cancel_barrier"> {
  let summary = "A barrier that also checks whether `parallel` is cancelled";
  let arguments = (ins CIR_OmpBarrierKindAttr:$kind);
  let results = (outs CIR_BoolType:$cancelled);
  let assemblyFormat = "enum($kind) `:` type($cancelled) attr-dict";
}

def CIR_OmpFlushOp : CIR_Op<"omp.flush"> {
  let summary = "Makes the view of memory consistent with that of other threads";
  let assemblyFormat = "attr-dict";
}

def CIR_OmpReduceOp : CIR_Op<"omp.reduce"> {
  let summary = "Combines the private copies of the threads of a team";
  let description = [{
    `shared` and `priv` point to arrays with `count` addresses: those of the
    original variables and those of the copies of this thread. `combine_fn`,
    whose arguments are two such arrays, combines the variables of the second
    into the ones of the first.
  }];
  let arguments = (ins
    CIR_AnyPtrType:$shared,
    CIR_AnyPtrType:$priv,
    I32Attr:$count,
    SymbolRefAttr:$combine_fn
  );
  let assemblyFormat = [{
    $combine_fn `(` $shared `,` $priv `:` type($shared) `,` type($priv) `)` `count` `(` $count `)`
    attr-dict
  }];
}

def CIR_OmpTargetRegionAttr : CIR_Attr<"OmpTargetRegion", "omp.target_region"> {
  let summary = "The place in the source of a target region";
  let description = [{
    A function with this attribute, a kernel, has an entry in the offload table.
    The compilations for the host and for the devices find the same place.
    `parent` is the function that contains the region, and `count` tells the
    regions of a line apart. `teams` and `threads` limit what the kernel is
    launched with: -1 if unknown, and 0 `teams` for a number that the runtime
    chooses. If `spmd`, all threads of a GPU run the kernel from its start.
    Otherwise one does, and the others wait for a `parallel`.
  }];
  let parameters = (ins "cir::StringAttr":$parent, "unsigned":$device, "unsigned":$file, "unsigned":$line, "unsigned":$count, "int":$teams, "int":$threads, "bool":$spmd);
  let assemblyFormat = "`<` struct(params) `>`";
}

def CIR_OmpDeclareTargetAttr : CIR_Attr<"OmpDeclareTarget", "omp.declare_target"> {
  let summary = "A variable with an entry in the offload table";
  let description = [{
    If `link`, the variable is a pointer that the runtime sets to the device's
    copy of the variable in the clause `link`.
  }];
  let parameters = (ins "bool":$link);
  let assemblyFormat = "`<` struct(params) `>`";
}

def CIR_OmpUnifiedSharedMemoryAttr : CIR_UnitAttr<"OmpUnifiedSharedMemory", "omp.unified_shared_memory"> {
  let summary = "Marks a module that requires the devices to share the memory of the host";
}

// The entries of an offload map. The types are combinations of
// llvm::omp::OpenMPOffloadMappingFlags. If any entry has a mapper, `mappers` has
// for each entry the symbol of its mapper or `unit`.
class CIR_OmpMapOp<string mnemonic, dag extra, list<Trait> traits = [AttrSizedOperandSegments]> : CIR_Op<"omp." # mnemonic, traits> {
  let arguments = !con(extra, (ins
    Variadic<CIR_VoidPtrType>:$bases,
    Variadic<CIR_VoidPtrType>:$pointers,
    Variadic<CIR_SInt64>:$sizes,
    DenseI64ArrayAttr:$map_types,
    OptionalAttr<ArrayAttr>:$mappers
  ));
}

def CIR_OmpMapperOp : CIR_OmpMapOp<"mapper", (ins DenseI64ArrayAttr:$attached, UnitAttr:$present_pointees), [AttrSizedOperandSegments, ParentOneOf<["FuncOp"]>, Terminator]> {
  let summary = "The maps of a declare mapper";
  let description = [{
    A function that ends with this op is a mapper. Its parameter
    is a pointer to an element of what is mapped, and the maps replace that of
    the element. The lowering creates the function that the runtime calls, which
    does this for each element.

    `attached` has the indices of the entries for what a pointer points to.
    The modifier `present` applies to them with `present_pointees`.
  }];
  let assemblyFormat = [{
    (`present_pointees` $present_pointees^)?
    `map` `(` $bases `;` $pointers `;` $sizes `;` $map_types `)`
    (`mappers` $mappers^)?
    `attached` $attached
    attr-dict
  }];
}

def CIR_OmpTargetOp : CIR_OmpMapOp<"target", (ins
    SymbolRefAttr:$kernel,
    Optional<CIR_BoolType>:$if_cond,
    Optional<CIR_SInt32>:$num_teams,
    Optional<CIR_SInt32>:$num_threads,
    Optional<CIR_SInt64>:$num_iterations,
    UnitAttr:$nowait,
    Optional<CIR_SInt64>:$device
  )> {
  let summary = "Runs a kernel on a device";
  let description = [{
    The arguments of the kernel are the bases of the entries that have
    `OMP_MAP_TARGET_PARAM`. The host calls the kernel if the device cannot run
    it or `if_cond` is false. Without `num_teams`, the number of teams is not
    known. `num_threads` limits the threads of a team.
  }];
  let assemblyFormat = [{
    $kernel
    (`if` `(` $if_cond^ `)`)?
    (`device` `(` $device^ `)`)?
    (`num_teams` `(` $num_teams^ `)`)?
    (`num_threads` `(` $num_threads^ `)`)?
    (`num_iterations` `(` $num_iterations^ `)`)?
    (`nowait` $nowait^)?
    `map` `(` $bases `;` $pointers `;` $sizes `;` $map_types `)`
    (`mappers` $mappers^)?
    attr-dict
  }];
}

def CIR_OmpDataKind : CIR_I32Enum<"OmpDataKind", "how an OpenMP map changes the data of a device", [
  I32EnumCase<"Begin", 0, "begin">,
  I32EnumCase<"End", 1, "end">,
  I32EnumCase<"Update", 2, "update">
]>;
def CIR_OmpDataKindAttr : CIR_EnumAttr<CIR_OmpDataKind, "omp.data_kind">;

def CIR_OmpTargetDataOp : CIR_OmpMapOp<"target_data", (ins CIR_OmpDataKindAttr:$kind, Optional<CIR_SInt64>:$device)> {
  let summary = "Begins or ends the mapping of data, or copies mapped data";
  let description = [{
    The results are the device addresses of the entries that have
    `OMP_MAP_RETURN_PARAM`.
  }];
  let results = (outs Variadic<CIR_VoidPtrType>:$device_pointers);
  let assemblyFormat = [{
    enum($kind)
    (`device` `(` $device^ `)`)?
    `map` `(` $bases `;` $pointers `;` $sizes `;` $map_types `)`
    (`mappers` $mappers^)?
    (`:` type($device_pointers)^)?
    attr-dict
  }];
}

#endif // CLANG_CIR_DIALECT_IR_CIROPENMPOPS_TD
