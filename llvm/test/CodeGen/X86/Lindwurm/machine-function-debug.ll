; RUN: llc -O2 -relocation-model=pic -emit-call-site-info -x86-lindwurm -x86-lindwurm-report -x86-lindwurm-check -verify-machineinstrs %s -o /dev/null 2>&1 | count 0
; RUN: llc -O2 -relocation-model=pic -emit-call-site-info -x86-lindwurm -stop-after=x86-lindwurm-allocation %s -o - | FileCheck %s

; The debug instructions of a function allocated on the SSA graph, and what
; its calls carry for debug information and checks. An instruction keeps its
; number where its value is the same operand, a PHI becomes a DBG_PHI of the
; register of its value, and a location that is not one of these, a constant,
; a slot or an argument at the entry is made undef. A debug instruction keeps
; its place among the calls and memory accesses.

target triple = "x86_64-unknown-linux-gnu"

declare i64 @get(i64)
declare void @use(i32)
declare void @use64(i64)
declare void @escape(ptr)
declare ptr @_Znwm(i64)
declare i32 @__gxx_personality_v0(...)

; An argument at the entry, a constant, a number carried over, a call result
; at another operand (a new number and a substitution), a PHI, the argument
; through the DBG_PHI of the entry, and the low half of a value through the
; substitution with a subregister.
define i64 @values(i64 %a, i64 %b) !dbg !10 {
entry:
    #dbg_value(i64 %a, !11, !DIExpression(), !19)
    #dbg_value(i64 7, !12, !DIExpression(), !19)
  %m = mul i64 %a, %b, !dbg !19
    #dbg_value(i64 %m, !14, !DIExpression(), !19)
  %r = call i64 @get(i64 %m), !dbg !19
    #dbg_value(i64 %r, !15, !DIExpression(), !19)
  %c = icmp sgt i64 %a, 0
  br i1 %c, label %loop, label %exit

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi i64 [ %r, %entry ], [ %s.next, %loop ]
    #dbg_value(i64 %s, !16, !DIExpression(), !19)
    #dbg_value(i64 %a, !17, !DIExpression(), !19)
  %s.next = add i64 %s, %i
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %a
  br i1 %done, label %exit, label %loop

exit:
  %t = phi i64 [ %r, %entry ], [ %s.next, %loop ]
  %x = trunc i64 %m to i32
    #dbg_value(i32 %x, !18, !DIExpression(), !19)
  call void @use(i32 %x), !dbg !19
  ret i64 %t
}

; A heap allocation site, the call site information and a label.
define ptr @alloc(i64 %n) !dbg !30 {
entry:
  %q = call ptr @_Znwm(i64 %n), !dbg !33, !heapallocsite !6
    #dbg_value(ptr %q, !31, !DIExpression(), !33)
  %z = icmp eq i64 %n, 0
  br i1 %z, label %out, label %more

more:
  call void @use64(i64 %n), !dbg !33
  br label %out

out:
    #dbg_label(!32, !33)
  ret ptr %q
}

; The register that the unwinder sets is a DBG_PHI of a landing pad, which is
; dropped, and with it the location that refers to it.
define i32 @pad(i32 %x) personality ptr @__gxx_personality_v0 !dbg !40 {
entry:
  invoke void @use(i32 %x)
          to label %done unwind label %lpad, !dbg !43

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  %e = extractvalue { ptr, i32 } %lp, 0
    #dbg_value(ptr %e, !41, !DIExpression(), !43)
  call void @escape(ptr %e), !dbg !43
  ret i32 0

done:
  ret i32 %x
}

; A slot, an address in it, and a list with a value of a virtual register,
; which is made undef.
define void @frame(i64 %v) !dbg !50 {
entry:
  %slot = alloca [4 x i64]
    #dbg_value(!DIArgList(ptr %slot, i64 %v), !52, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_plus, DW_OP_stack_value), !53)
    #dbg_value(ptr %slot, !51, !DIExpression(DW_OP_deref), !53)
  %field = getelementptr i8, ptr %slot, i64 16
    #dbg_value(ptr %field, !54, !DIExpression(), !53)
  call void @escape(ptr %field), !dbg !53
  call void @escape(ptr %field), !dbg !53
    #dbg_value(!DIArgList(ptr %slot, i64 %v), !52, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_plus, DW_OP_stack_value), !53)
  call void @use64(i64 %v), !dbg !53
  ret void
}

; The copy and addition that become one LEA keep the number.
define i64 @lea(i64 %a, i64 %b) !dbg !60 {
entry:
  %s = add i64 %a, %b, !dbg !62
    #dbg_value(i64 %s, !61, !DIExpression(), !62)
  call void @use64(i64 %s), !dbg !62
  call void @use64(i64 %a), !dbg !62
  ret i64 %b
}

; The product is computed in front of the first call, but the variable gets it
; behind that call, as in the source.
define i64 @crossing(i64 %a, i64 %b) !dbg !80 {
entry:
  call void @use64(i64 1), !dbg !82
  %v = mul i64 %a, %b, !dbg !82
    #dbg_value(i64 %v, !81, !DIExpression(), !82)
  call void @use64(i64 2), !dbg !82
  %w = add i64 %v, 3, !dbg !82
  ret i64 %w
}

; %x is computed behind both values of the variable, so the first would take
; effect behind the second: it is made undef.
define i64 @overtaken(i64 %a) !dbg !90 {
entry:
  %x = xor i64 %a, 1, !dbg !92
    #dbg_value(i64 %x, !91, !DIExpression(), !92)
  call void @use64(i64 0), !dbg !92
    #dbg_value(i64 %a, !91, !DIExpression(), !92)
  call void @use64(i64 %x), !dbg !92
  ret i64 %a
}

; Two values of the variable at one place, which isel orders with the constant
; last: only the last stays.
define i64 @superseded(i64 %a) !dbg !93 {
entry:
  %m = mul i64 %a, %a, !dbg !95
    #dbg_value(i64 7, !94, !DIExpression(), !95)
    #dbg_value(i64 %m, !94, !DIExpression(), !95)
  call void @use64(i64 %m), !dbg !95
  ret i64 %m
}

; Only the low half of %x is computed, so no register holds the variable.
define i64 @narrowed(i64 %a, i64 %b) !dbg !96 {
entry:
  %s = lshr i64 %a, 31
  %x = xor i64 %s, %a, !dbg !98
    #dbg_value(i64 %x, !97, !DIExpression(), !98)
  %h = shl i64 %x, 32
  %r = or disjoint i64 %h, 5
  %q = mul i64 %r, %b
  ret i64 %q
}

; The type of an indirect call that is checked.
define void @kcfi(ptr %f) !dbg !70 {
entry:
  call void %f() [ "kcfi"(i32 12345678) ], !dbg !71
  ret void
}

; CHECK-LABEL: name: values
; CHECK:       callSites:
; CHECK-NEXT:    - { bb: '%bb.0', offset: {{[0-9]+}}, fwdArgRegs:
; CHECK-NEXT:        - { arg: 0, reg: '$rdi' } }
; CHECK-NEXT:    - { bb: '%bb.6', offset: {{[0-9]+}}, fwdArgRegs:
; CHECK-NEXT:        - { arg: 0, reg: '$edi' } }
; CHECK:       debugValueSubstitutions:
; CHECK-NEXT:    - { srcinst: 5, srcop: 0, dstinst: 1, dstop: 0, subreg: 6 }
; CHECK-NEXT:    - { srcinst: 3, srcop: 7, dstinst: 6, dstop: 5, subreg: 0 }
; CHECK:       bb.0.entry:
; CHECK:         DBG_PHI $rdi, 4
; CHECK-NEXT:    DBG_VALUE $rdi, $noreg,
; CHECK-NEXT:    DBG_VALUE 7, $noreg,
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(1, 0),
; CHECK:         $[[M:[a-z0-9]+]] = IMUL64rr {{.*}}, debug-instr-number 1,
; CHECK:         CALL64pcrel32 {{.*}} @get, {{.*}}, implicit-def $rax, debug-instr-number 6,
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(3, 7),
; CHECK:       bb.3.loop:
; CHECK:         DBG_PHI $[[S:[a-z0-9]+]], 2
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(2, 0),
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(4, 0),
; CHECK-NEXT:    $[[S]] = ADD64rr $[[S]],
; CHECK:       bb.6.exit:
; CHECK:         DBG_INSTR_REF {{.*}}, dbg-instr-ref(5, 0),
; CHECK-NEXT:    $rdi = MOV64rr $[[M]]

; CHECK-LABEL: name: alloc
; CHECK:       callSites:
; CHECK-NEXT:    - { bb: '%bb.0', offset: {{[0-9]+}}, fwdArgRegs:
; CHECK-NEXT:        - { arg: 0, reg: '$rdi' } }
; CHECK:       debugValueSubstitutions:
; CHECK-NEXT:    - { srcinst: 1, srcop: 7, dstinst: 2, dstop: 5, subreg: 0 }
; CHECK:         CALL64pcrel32 {{.*}} @_Znwm, {{.*}}, implicit-def $rax, heap-alloc-marker !{{[0-9]+}}, debug-instr-number 2,
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(1, 7),
; CHECK:       bb.3.out:
; CHECK:         DBG_LABEL

; CHECK-LABEL: name: pad
; CHECK:       debugValueSubstitutions: []
; CHECK:       bb.1.lpad (landing-pad):
; CHECK:         EH_LABEL
; CHECK-NEXT:    DBG_VALUE_LIST {{.*}}, !DIExpression(DW_OP_LLVM_arg, 0), $noreg,

; CHECK-LABEL: name: frame
; CHECK:         DBG_VALUE_LIST {{.*}}, %stack.0.slot, $noreg,
; CHECK-NEXT:    DBG_VALUE %stack.0.slot, $noreg, {{.*}}, !DIExpression(DW_OP_deref),
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(1, 0),
; CHECK:         LEA64r %stack.0.slot, 1, $noreg, 16, $noreg, debug-instr-number 1
; CHECK:         LEA64r %stack.0.slot, 1, $noreg, 16, $noreg{{$}}
; CHECK:         DBG_VALUE_LIST {{.*}}, %stack.0.slot, $noreg,

; CHECK-LABEL: name: lea
; CHECK:         DBG_INSTR_REF {{.*}}, dbg-instr-ref(1, 0),
; CHECK-NEXT:    LEA64r $rdi, 1, $rsi, 0, $noreg, debug-instr-number 1,

; CHECK-LABEL: name: crossing
; CHECK:         IMUL64rr {{.*}}, debug-instr-number 1,
; CHECK:         CALL64pcrel32 {{.*}} @use64,
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(1, 0),
; CHECK:         CALL64pcrel32 {{.*}} @use64,

; CHECK-LABEL: name: overtaken
; CHECK:         DBG_PHI $rdi, 2
; CHECK-NEXT:    DBG_VALUE_LIST {{.*}}, !DIExpression(DW_OP_LLVM_arg, 0), $noreg,
; CHECK:         CALL64pcrel32 {{.*}} @use64,
; CHECK-NEXT:    DBG_INSTR_REF {{.*}}, dbg-instr-ref(2, 0),
; CHECK:         XOR64ri32 {{.*}}, debug-instr-number 1,

; CHECK-LABEL: name: superseded
; CHECK:       bb.0.entry:
; CHECK-NOT:     DBG_
; CHECK:         DBG_VALUE 7, $noreg,
; CHECK-NOT:     DBG_

; CHECK-LABEL: name: narrowed
; CHECK:         DBG_VALUE_LIST {{.*}}, !DIExpression(DW_OP_LLVM_arg, 0), $noreg,
; CHECK:         XOR32rr
; CHECK-NOT:     debug-instr-number

; CHECK-LABEL: name: kcfi
; CHECK:       callSites:
; CHECK-NEXT:    - { bb: '%bb.0', offset: {{[0-9]+}}, fwdArgRegs: [] }
; CHECK:         CALL64r $rdi, {{.*}}, cfi-type 12345678,

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "d.cpp", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 4, !"kcfi", i32 1}
!5 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !DISubroutineType(types: !{null})
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)

!10 = distinct !DISubprogram(name: "values", scope: !1, file: !1, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocalVariable(name: "a", arg: 1, scope: !10, file: !1, line: 1, type: !5)
!12 = !DILocalVariable(name: "k", scope: !10, file: !1, line: 2, type: !5)
!14 = !DILocalVariable(name: "m", scope: !10, file: !1, line: 4, type: !5)
!15 = !DILocalVariable(name: "r", scope: !10, file: !1, line: 5, type: !5)
!16 = !DILocalVariable(name: "s", scope: !10, file: !1, line: 6, type: !5)
!17 = !DILocalVariable(name: "a2", scope: !10, file: !1, line: 7, type: !5)
!18 = !DILocalVariable(name: "x", scope: !10, file: !1, line: 8, type: !6)
!19 = !DILocation(line: 1, scope: !10)

!30 = distinct !DISubprogram(name: "alloc", scope: !1, file: !1, line: 10, type: !7, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!31 = !DILocalVariable(name: "q", scope: !30, file: !1, line: 11, type: !8)
!32 = !DILabel(scope: !30, name: "out", file: !1, line: 12)
!33 = !DILocation(line: 10, scope: !30)

!40 = distinct !DISubprogram(name: "pad", scope: !1, file: !1, line: 20, type: !7, scopeLine: 20, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!41 = !DILocalVariable(name: "e", scope: !40, file: !1, line: 21, type: !8)
!43 = !DILocation(line: 20, scope: !40)

!50 = distinct !DISubprogram(name: "frame", scope: !1, file: !1, line: 30, type: !7, scopeLine: 30, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!51 = !DILocalVariable(name: "in_slot", scope: !50, file: !1, line: 31, type: !5)
!52 = !DILocalVariable(name: "sum", scope: !50, file: !1, line: 32, type: !5)
!53 = !DILocation(line: 30, scope: !50)
!54 = !DILocalVariable(name: "field", scope: !50, file: !1, line: 33, type: !8)

!60 = distinct !DISubprogram(name: "lea", scope: !1, file: !1, line: 40, type: !7, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!61 = !DILocalVariable(name: "s", scope: !60, file: !1, line: 41, type: !5)
!62 = !DILocation(line: 40, scope: !60)

!70 = distinct !DISubprogram(name: "kcfi", scope: !1, file: !1, line: 50, type: !7, scopeLine: 50, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!71 = !DILocation(line: 50, scope: !70)

!80 = distinct !DISubprogram(name: "crossing", scope: !1, file: !1, line: 60, type: !7, scopeLine: 60, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!81 = !DILocalVariable(name: "v", scope: !80, file: !1, line: 61, type: !5)
!82 = !DILocation(line: 60, scope: !80)
!90 = distinct !DISubprogram(name: "overtaken", scope: !1, file: !1, line: 70, type: !7, scopeLine: 70, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!91 = !DILocalVariable(name: "v", scope: !90, file: !1, line: 71, type: !5)
!92 = !DILocation(line: 70, scope: !90)
!93 = distinct !DISubprogram(name: "superseded", scope: !1, file: !1, line: 80, type: !7, scopeLine: 80, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!94 = !DILocalVariable(name: "v", scope: !93, file: !1, line: 81, type: !5)
!95 = !DILocation(line: 80, scope: !93)
!96 = distinct !DISubprogram(name: "narrowed", scope: !1, file: !1, line: 90, type: !7, scopeLine: 90, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!97 = !DILocalVariable(name: "x", scope: !96, file: !1, line: 91, type: !5)
!98 = !DILocation(line: 90, scope: !96)
