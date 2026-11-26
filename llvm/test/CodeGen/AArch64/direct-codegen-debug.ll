; RUN: llc -O0 -mtriple=aarch64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info --debug-line %t.o | FileCheck %s

;; Debug info for a directly compiled function: the subprogram covers the
;; function, a variable in a frame slot is described relative to x29, and the
;; line table marks the end of the prologue. A function without a subprogram is
;; still emitted. Each function's first row is at its start, so its prologue is
;; not attributed to the previous function.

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

;; The epilogue that a return branches to gets the location of that return.
define void @noreturn(i1 %c) uwtable "frame-pointer"="all" !dbg !21 {
  br i1 %c, label %a, label %b, !dbg !22
a:
  ret void, !dbg !22
b:
  call void @abort(), !dbg !23
  unreachable
}
declare void @abort()

;; A pointer argument without a slot is located in its register, then in the
;; slot it is stored to before the call.
define i32 @k(ptr %p) uwtable "frame-pointer"="all" !dbg !30 {
    #dbg_declare(ptr %p, !31, !DIExpression(), !32)
  %a = load i32, ptr %p, !dbg !32
  call void @abort(), !dbg !32
  %b = load i32, ptr %p, !dbg !32
  %s = add i32 %a, %b, !dbg !32
  ret i32 %s, !dbg !32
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
!21 = distinct !DISubprogram(name: "noreturn", scope: !1, file: !1, line: 10, type: !24, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!22 = !DILocation(line: 11, column: 3, scope: !21)
!23 = !DILocation(line: 12, column: 3, scope: !21)
!24 = !DISubroutineType(types: !25)
!25 = !{null}
!30 = distinct !DISubprogram(name: "k", scope: !1, file: !1, line: 14, type: !7, scopeLine: 14, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!31 = !DILocalVariable(name: "z", scope: !30, file: !1, line: 14, type: !9)
!32 = !DILocation(line: 15, column: 3, scope: !30)

; CHECK:      DW_TAG_subprogram
; CHECK:        DW_AT_low_pc
; CHECK:        DW_AT_high_pc
; CHECK:        DW_AT_frame_base (DW_OP_reg29 W29)
; CHECK:        DW_AT_name ("f")
; CHECK:        DW_TAG_formal_parameter
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg +16)
; CHECK-NEXT:     DW_AT_name ("a")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (DW_OP_fbreg +24)
; CHECK-NEXT:     DW_AT_name ("x")

;; The prologue is written last and shorter than the space reserved for it; the
;; rows follow the code.
; CHECK:        DW_AT_name ("k")
; CHECK:        DW_TAG_variable
; CHECK-NEXT:     DW_AT_location (indexed (0x0) loclist = 0x{{[0-9a-f]+}}:
; CHECK-NEXT:        [0x0000000000000068, 0x0000000000000078): DW_OP_breg0 W0+0
; CHECK-NEXT:        [0x0000000000000078, 0x000000000000009c): DW_OP_breg29 W29+16, DW_OP_deref)
; CHECK-NEXT:     DW_AT_name ("z")

; CHECK:      Address            Line   Column File   ISA Discriminator OpIndex Flags
; CHECK:      0x0000000000000000      1      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x000000000000000c      2     11      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x{{[0-9a-f]+}}      2      7
; CHECK-NEXT: 0x{{[0-9a-f]+}}      3      3      0   0             0       0  is_stmt
; CHECK:      epilogue_begin
; CHECK-NEXT: 0x[[#%.16x,G:]]      6      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x[[#%.16x,G+8]]      7      3      0   0             0       0  is_stmt prologue_end
; CHECK:      0x{{[0-9a-f]+}}     12      3      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}     11      3      0   0             0       0  is_stmt epilogue_begin
