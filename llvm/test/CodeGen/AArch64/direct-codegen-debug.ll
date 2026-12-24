; RUN: llc -mtriple=aarch64-linux-gnu -O0 -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info --debug-line %t.o | FileCheck %s

; CHECK:      DW_AT_frame_base (DW_OP_reg29 W29)
; CHECK:      DW_TAG_formal_parameter
; CHECK-NEXT:   DW_AT_location (DW_OP_fbreg +16)
; CHECK-NEXT:   DW_AT_name ("a")

;; The epilogue that the return branches to has the line of the return.
; CHECK:      Address            Line   Column File   ISA Discriminator OpIndex Flags
; CHECK:      0x0000000000000000      1      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x000000000000000c      2      3      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x{{[0-9a-f]+}}      3      3      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      4      3      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      3      3      0   0             0       0  is_stmt epilogue_begin
; CHECK-NEXT: 0x{{[0-9a-f]+}}      6      0      0   0             0       0  is_stmt
; CHECK-NEXT: 0x{{[0-9a-f]+}}      7      3      0   0             0       0  is_stmt prologue_end
; CHECK-NEXT: 0x{{[0-9a-f]+}}      8      1      0   0             0       0  is_stmt epilogue_begin
; CHECK-NEXT: 0x{{[0-9a-f]+}}      8      1      0   0             0       0  is_stmt end_sequence

define void @f(i32 %a) !dbg !5 {
  %a.addr = alloca i32
  store i32 %a, ptr %a.addr
    #dbg_declare(ptr %a.addr, !8, !DIExpression(), !9)
  %v = load i32, ptr %a.addr, !dbg !9
  %c = icmp eq i32 %v, 0, !dbg !9
  br i1 %c, label %then, label %else, !dbg !9
then:
  ret void, !dbg !10
else:
  call void @abort(), !dbg !11
  unreachable, !dbg !11
}

;; Here the return emits no code of its own.
define void @g() !dbg !12 {
  call void @abort(), !dbg !13
  ret void, !dbg !14
}

declare void @abort()

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = distinct !DISubprogram(name: "f", file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null, !4}
!8 = !DILocalVariable(name: "a", arg: 1, scope: !5, file: !1, line: 1, type: !4)
!9 = !DILocation(line: 2, column: 3, scope: !5)
!10 = !DILocation(line: 3, column: 3, scope: !5)
!11 = !DILocation(line: 4, column: 3, scope: !5)
!12 = distinct !DISubprogram(name: "g", file: !1, line: 6, type: !6, scopeLine: 6, spFlags: DISPFlagDefinition, unit: !0)
!13 = !DILocation(line: 7, column: 3, scope: !12)
!14 = !DILocation(line: 8, column: 1, scope: !12)
