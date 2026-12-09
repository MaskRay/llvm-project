; RUN: llc -O0 -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info --debug-line %t.o | FileCheck %s

;; Debug info for a directly compiled function: the subprogram covers the
;; function, a variable in a frame slot is described relative to the frame
;; pointer, and the line table marks the end of the prologue. A function without
;; a subprogram is still emitted. Each function's first row is at its start, so
;; its prologue is not attributed to the previous function.

define i32 @f(i32 %a) uwtable "frame-pointer"="all" !dbg !6 {
entry:
  %a.addr = alloca i32
  %x = alloca i32
  store i32 %a, ptr %a.addr
    #dbg_declare(ptr %a.addr, !11, !DIExpression(), !13)
    #dbg_declare(ptr %x, !12, !DIExpression(), !14)
  %0 = load i32, ptr %a.addr, !dbg !15
  %add = add i32 %0, 1, !dbg !15
  store i32 %add, ptr %x, !dbg !14
  %1 = load i32, ptr %x, !dbg !16
  ret i32 %1, !dbg !16
}

define i32 @g() uwtable "frame-pointer"="all" !dbg !17 {
  ret i32 7, !dbg !18
}

define i32 @nodebug(i32 %a) uwtable "frame-pointer"="all" {
  ret i32 %a
}

;; A variable behind a pointer argument without a slot is located in the
;; argument's register until an instruction writes it, here never. A label gets
;; the address of the code after it.
define void @h(ptr %p) uwtable "frame-pointer"="all" !dbg !21 {
entry:
    #dbg_declare(ptr %p, !22, !DIExpression(), !23)
  store i32 0, ptr %p, !dbg !23
  store i32 1, ptr %p, !dbg !23
    #dbg_label(!24, !25)
  ret void, !dbg !25
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"uwtable", i32 2}
!5 = !{i32 7, !"frame-pointer", i32 2}
!6 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!7 = !DISubroutineType(types: !8)
!8 = !{!9, !9}
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{}
!11 = !DILocalVariable(name: "a", arg: 1, scope: !6, file: !1, line: 1, type: !9)
!12 = !DILocalVariable(name: "x", scope: !6, file: !1, line: 2, type: !9)
!13 = !DILocation(line: 1, column: 11, scope: !6)
!14 = !DILocation(line: 2, column: 7, scope: !6)
!15 = !DILocation(line: 2, column: 11, scope: !6)
!16 = !DILocation(line: 3, column: 3, scope: !6)
!17 = distinct !DISubprogram(name: "g", scope: !1, file: !1, line: 6, type: !19, scopeLine: 6, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!18 = !DILocation(line: 7, column: 3, scope: !17)
!19 = !DISubroutineType(types: !20)
!20 = !{!9}
!21 = distinct !DISubprogram(name: "h", scope: !1, file: !1, line: 9, type: !26, scopeLine: 9, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!22 = !DILocalVariable(name: "s", arg: 1, scope: !21, file: !1, line: 9, type: !9)
!23 = !DILocation(line: 10, column: 3, scope: !21)
!24 = !DILabel(scope: !21, name: "out", file: !1, line: 11)
!25 = !DILocation(line: 11, column: 1, scope: !21)
!26 = !DISubroutineType(types: !27)
!27 = !{null, !9}

; CHECK:      DW_TAG_subprogram
; CHECK:        DW_AT_low_pc
; CHECK:        DW_AT_high_pc
; CHECK:        DW_AT_frame_base (DW_OP_reg6 RBP)
; CHECK:        DW_AT_name ("f")
; CHECK:        DW_TAG_formal_parameter
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -4)
; CHECK-NEXT:     DW_AT_name ("a")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg -8)
; CHECK-NEXT:     DW_AT_name ("x")
; CHECK:        DW_AT_name ("h")
; CHECK:        DW_TAG_formal_parameter
; CHECK-NEXT:     DW_AT_location (DW_OP_breg5 RDI+0)
; CHECK-NEXT:     DW_AT_name ("s")
; CHECK:        DW_TAG_label
; CHECK-NEXT:     DW_AT_name ("out")
; CHECK:          DW_AT_low_pc (0x[[#%.16x,LABEL:]])

; CHECK:      Address            Line   Column File   ISA Discriminator OpIndex Flags
; CHECK:      0x0000000000000000      1      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      2     11      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x{{[0-9a-f]+}}      2      7
; CHECK-NEXT: 0x{{[0-9a-f]+}}      3      3      0   0             0       0  is_stmt
; CHECK:      epilogue_begin
; CHECK-NEXT: 0x[[#%.16x,G:]]      6      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x[[#%.16x,G+4]]      7      3      0   0             0       0  is_stmt prologue_end
; CHECK:      0x[[#%.16x,LABEL]]     11      1      0   0             0       0  is_stmt epilogue_begin
