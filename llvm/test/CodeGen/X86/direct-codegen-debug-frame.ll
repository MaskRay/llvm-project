; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info --debug-frame %t.o | FileCheck %s
; RUN: llvm-objdump -d --no-show-raw-insn %t.o | FileCheck %s --check-prefix=CODE
; RUN: opt -strip-debug %s | llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort -filetype=obj -o %t.s.o
; RUN: llvm-objdump -d --no-show-raw-insn %t.s.o | FileCheck %s --check-prefix=CODE

;; Without unwind tables, CFI goes to .debug_frame. DWARF64 and Key Instructions
;; (on @g) are accepted. A variable behind a pointer argument without a slot is
;; located in the argument's register up to the instruction that writes it, here
;; the load.

; CHECK:      DW_TAG_subprogram
; CHECK:        DW_AT_frame_base (DW_OP_reg6 RBP)
; CHECK:        DW_AT_name ("f")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -4)
; CHECK-NEXT:     DW_AT_name ("x")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (indexed (0x0) loclist = 0x{{[0-9a-f]+}}:
; CHECK-NEXT:        [0x0000000000000000, 0x0000000000000006): DW_OP_breg5 RDI+0)
; CHECK-NEXT:     DW_AT_name ("y")

; CHECK:      DW_TAG_subprogram
; CHECK:        DW_AT_name ("g")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -4)
; CHECK-NEXT:     DW_AT_name ("field")
; CHECK-NOT:    DW_AT_name ("v")

; CHECK:        DW_AT_name ("k")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (indexed (0x1) loclist = 0x{{[0-9a-f]+}}:
; CHECK-NEXT:        [0x0000000000000030, 0x0000000000000042): DW_OP_breg5 RDI+0
; CHECK-NEXT:        [0x0000000000000042, 0x000000000000005a): DW_OP_breg6 RBP-16, DW_OP_deref)
; CHECK-NEXT:     DW_AT_name ("z")

; CHECK:        DW_AT_name ("c")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (indexed (0x2) loclist = 0x{{[0-9a-f]+}}:
; CHECK-NEXT:        [0x0000000000000060, 0x000000000000006a): DW_OP_breg5 RDI+0)
; CHECK-NEXT:     DW_AT_name ("w")

; CHECK:      .debug_frame contents:
; CHECK:      FDE
; CHECK:        DW_CFA_def_cfa_offset: +16

; CODE-LABEL: <f>:
; CODE-NEXT:    pushq %rbp
; CODE-NEXT:    movq %rsp, %rbp
; CODE-NEXT:    movl (%rdi), %edi
; CODE-NEXT:    movl %edi, -0x4(%rbp)
; CODE-NEXT:    movl -0x4(%rbp), %eax
; CODE-NEXT:    popq %rbp
; CODE-NEXT:    retq

; CODE-LABEL: <g>:
; CODE-NEXT:    pushq %rbp
; CODE-NEXT:    movq %rsp, %rbp
; CODE-NEXT:    movl %edi, -0x4(%rbp)
; CODE-NEXT:    movl -0x4(%rbp), %eax

; CODE-LABEL: <k>:
; CODE:         movl (%rdi), %eax
; CODE-NEXT:    movq %rax, -0x8(%rbp)
; CODE-NEXT:    movq %rdi, -0x10(%rbp)
; CODE-NEXT:    callq

; CODE-LABEL: <c>:
; CODE:       6a: callq

define i32 @f(ptr %p) "frame-pointer"="all" !dbg !6 {
entry:
  %x = alloca i32
    #dbg_declare(ptr %x, !12, !DIExpression(), !14)
    #dbg_declare(ptr %p, !11, !DIExpression(), !13)
  %0 = load i32, ptr %p, !dbg !15
  store i32 %0, ptr %x, !dbg !14
  %1 = load i32, ptr %x, !dbg !16
  ret i32 %1, !dbg !16
}

;; Records that cannot be described from the code as generated are dropped
;; rather than making the function fall back with debug info only. A declare of
;; a field of a frame object is described in place.
define i32 @g(i32 %a) "frame-pointer"="all" !dbg !20 {
entry:
  %s = alloca { i32, i32 }
  %f = getelementptr { i32, i32 }, ptr %s, i32 0, i32 1
    #dbg_declare(ptr %f, !21, !DIExpression(), !22)
  store i32 %a, ptr %f, !dbg !22
    #dbg_value(i32 %a, !23, !DIExpression(), !22)
  %v = load i32, ptr %f, !dbg !22
  ret i32 %v, !dbg !22
}

;; A field whose offset does not fit a displacement is dropped, not a reason to
;; fall back.
define i32 @h(i32 %a) !dbg !30 {
entry:
  %s = alloca [4 x i8]
  %f = getelementptr i8, ptr %s, i64 4294967296
  %dead = load i8, ptr %f
    #dbg_declare(ptr %f, !31, !DIExpression(), !32)
  ret i32 %a, !dbg !32
}

;; The argument is stored before the call, and the variable moves to the slot.
declare void @ext()
define i32 @k(ptr %p) "frame-pointer"="all" !dbg !40 {
entry:
    #dbg_declare(ptr %p, !41, !DIExpression(), !42)
  %a = load i32, ptr %p, !dbg !42
  call void @ext(), !dbg !42
  %b = load i32, ptr %p, !dbg !42
  %s = add i32 %a, %b, !dbg !42
  ret i32 %s, !dbg !42
}

;; Without a slot, the location ends before a call, which may write the register
;; before a debugger looks at this frame.
define void @c(ptr %p) "frame-pointer"="all" !dbg !50 {
entry:
    #dbg_declare(ptr %p, !51, !DIExpression(), !52)
  store i32 1, ptr %p, !dbg !52
  call void @ext(), !dbg !52
  ret void, !dbg !52
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"DWARF64", i32 1}
!6 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!7 = !DISubroutineType(types: !8)
!8 = !{!9, !9}
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{}
!11 = !DILocalVariable(name: "y", scope: !6, file: !1, line: 1, type: !9)
!12 = !DILocalVariable(name: "x", scope: !6, file: !1, line: 2, type: !9)
!13 = !DILocation(line: 1, column: 11, scope: !6)
!14 = !DILocation(line: 2, column: 7, scope: !6)
!15 = !DILocation(line: 2, column: 11, scope: !6)
!16 = !DILocation(line: 3, column: 3, scope: !6)
!20 = distinct !DISubprogram(name: "g", scope: !1, file: !1, line: 5, type: !7, scopeLine: 5, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10, keyInstructions: true)
!21 = !DILocalVariable(name: "field", scope: !20, file: !1, line: 6, type: !9)
!22 = !DILocation(line: 6, column: 3, scope: !20)
!23 = !DILocalVariable(name: "v", scope: !20, file: !1, line: 6, type: !9)
!30 = distinct !DISubprogram(name: "h", scope: !1, file: !1, line: 8, type: !7, scopeLine: 8, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!31 = !DILocalVariable(name: "far", scope: !30, file: !1, line: 9, type: !9)
!32 = !DILocation(line: 9, column: 3, scope: !30)
!40 = distinct !DISubprogram(name: "k", scope: !1, file: !1, line: 11, type: !7, scopeLine: 11, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!41 = !DILocalVariable(name: "z", scope: !40, file: !1, line: 11, type: !9)
!42 = !DILocation(line: 12, column: 3, scope: !40)
!50 = distinct !DISubprogram(name: "c", scope: !1, file: !1, line: 14, type: !7, scopeLine: 14, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!51 = !DILocalVariable(name: "w", scope: !50, file: !1, line: 14, type: !9)
!52 = !DILocation(line: 15, column: 3, scope: !50)
