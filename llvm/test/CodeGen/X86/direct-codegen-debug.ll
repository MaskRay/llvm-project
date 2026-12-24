; RUN: llc -mtriple=x86_64-linux-gnu -O0 -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info --debug-line %t.o | FileCheck %s
; RUN: opt -strip-debug %s | llc -mtriple=x86_64-linux-gnu -O0 -direct-codegen -filetype=obj -o %t2.o
; RUN: llvm-objdump -d %t.o | tail -n +3 > %t.txt
; RUN: llvm-objdump -d %t2.o | tail -n +3 | diff %t.txt -

; CHECK:      DW_TAG_subprogram
; CHECK:        DW_AT_frame_base (DW_OP_reg6 RBP)
; CHECK:        DW_AT_name ("f")
; CHECK:        DW_TAG_formal_parameter
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -4)
; CHECK-NEXT:     DW_AT_name ("a")
; CHECK:        DW_TAG_label
; CHECK-NEXT:     DW_AT_name ("out")
; CHECK:          DW_AT_low_pc (0x[[#%.16x,LABEL:]])
; CHECK:        DW_AT_low_pc (0x[[#%.16x,G:]])
; CHECK:        DW_AT_name ("g")
; CHECK:        DW_AT_name ("vla")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -8, DW_OP_deref)
; CHECK-NEXT:     DW_AT_name ("v")

;; The first row of g is at its start, after a function without debug info.
; CHECK:      Address            Line   Column File   ISA Discriminator OpIndex Flags
; CHECK:      0x0000000000000000      1      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      2      5      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x[[#LABEL]]      3      3      0   0             0       0  is_stmt epilogue_begin
; CHECK-NEXT: 0x{{[0-9a-f]+}}      3      3      0   0             0       0  is_stmt end_sequence
; CHECK-NEXT: 0x[[#G]]      6      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      7      3      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x{{[0-9a-f]+}}      7      3      0   0             0       0  epilogue_begin

define i32 @f(i32 %a) !dbg !5 {
  %a.addr = alloca i32
  store i32 %a, ptr %a.addr
    #dbg_declare(ptr %a.addr, !8, !DIExpression(), !9)
  %v = load i32, ptr %a.addr, !dbg !10
  %r = add i32 %v, 1, !dbg !10
    #dbg_label(!11, !12)
  ret i32 %r, !dbg !12
}

define void @nodebug() {
  ret void
}

;; The variable must not make %p use a slot from the start.
define i32 @g(ptr %p) !dbg !13 {
    #dbg_declare(ptr %p, !14, !DIExpression(), !15)
  %a = load i32, ptr %p, !dbg !15
  call void @nodebug(), !dbg !15
  %b = load i32, ptr %p, !dbg !15
  %s = add i32 %a, %b, !dbg !15
  ret i32 %s, !dbg !15
}

define void @vla(i64 %n) !dbg !16 {
  %v = alloca i32, i64 %n, !dbg !18
    #dbg_declare(ptr %v, !17, !DIExpression(), !18)
  call void @use(ptr %v), !dbg !18
  ret void, !dbg !18
}

;; The variable must not allocate the slot of %v before %x gets one.
define void @late_alloca(i64 %n, ptr %p, i1 %c) !dbg !21 {
  br label %head
body:
    #dbg_declare(ptr %v, !22, !DIExpression(), !23)
  %x = load i64, ptr %p, !dbg !23
  call void @nodebug(), !dbg !23
  store i64 %x, ptr %v, !dbg !23
  br label %head, !dbg !23
head:
  %v = alloca i32, i64 %n, !dbg !23
  br i1 %c, label %exit, label %body, !dbg !23
exit:
  ret void, !dbg !23
}

declare void @use(ptr)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = distinct !DISubprogram(name: "f", file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{!4, !4}
!8 = !DILocalVariable(name: "a", arg: 1, scope: !5, file: !1, line: 1, type: !4)
!9 = !DILocation(line: 1, column: 11, scope: !5)
!10 = !DILocation(line: 2, column: 5, scope: !5)
!11 = !DILabel(scope: !5, name: "out", file: !1, line: 3)
!12 = !DILocation(line: 3, column: 3, scope: !5)
!13 = distinct !DISubprogram(name: "g", file: !1, line: 6, type: !6, scopeLine: 6, spFlags: DISPFlagDefinition, unit: !0)
!14 = !DILocalVariable(name: "s", scope: !13, file: !1, line: 6, type: !4)
!15 = !DILocation(line: 7, column: 3, scope: !13)
!16 = distinct !DISubprogram(name: "vla", file: !1, line: 9, type: !6, scopeLine: 9, spFlags: DISPFlagDefinition, unit: !0)
!17 = !DILocalVariable(name: "v", scope: !16, file: !1, line: 10, type: !19)
!18 = !DILocation(line: 10, column: 3, scope: !16)
!19 = !DICompositeType(tag: DW_TAG_array_type, baseType: !4, elements: !20)
!20 = !{!DISubrange(count: -1)}
!21 = distinct !DISubprogram(name: "late_alloca", file: !1, line: 12, type: !6, scopeLine: 12, spFlags: DISPFlagDefinition, unit: !0)
!22 = !DILocalVariable(name: "late", scope: !21, file: !1, line: 13, type: !19)
!23 = !DILocation(line: 13, column: 3, scope: !21)
