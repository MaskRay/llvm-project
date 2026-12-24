; RUN: llc < %s -mtriple=aarch64-linux-gnu -aarch64-lindwurm -aarch64-lindwurm-check -verify-machineinstrs -stop-after=aarch64-lindwurm-allocation | FileCheck %s
; RUN: llc < %s -mtriple=aarch64-linux-gnu -aarch64-lindwurm -filetype=obj -o - | llvm-dwarfdump --name=sum --name=i --name=zero - | FileCheck %s --check-prefix=DWARF

; A debug value refers to the instruction that defines the value, or to the
; block argument that a DBG_PHI has.

; CHECK:      debugInstrRef: true
; CHECK:      bb.0
; CHECK:        DBG_PHI $x0, [[#A:]]
; CHECK-NEXT:   DBG_PHI $w1, [[#N:]]
; CHECK-NEXT:   DBG_INSTR_REF ![[#]], !DIExpression(DW_OP_LLVM_arg, 0), dbg-instr-ref([[#N]], 0)
; CHECK-NEXT:   DBG_INSTR_REF ![[#]], !DIExpression(DW_OP_LLVM_arg, 0), dbg-instr-ref([[#A]], 0)
; CHECK-NEXT:   DBG_INSTR_REF ![[#SUM:]], !DIExpression(DW_OP_LLVM_arg, 0), dbg-instr-ref([[#A]], 0)
; CHECK-NEXT:   DBG_VALUE 0, $noreg
; CHECK:        BL @use
; CHECK:        DBG_INSTR_REF ![[#SUM]], !DIExpression(DW_OP_LLVM_arg, 0), dbg-instr-ref([[#NEXT:]], 0)
; CHECK:        renamable $x20 = ADDXrr {{.*}}, debug-instr-number [[#NEXT]]

; DWARF:      DW_AT_location
; DWARF-NEXT:   DW_OP_reg0 W0
; DWARF-NEXT:   DW_OP_reg20 W20
; DWARF-NEXT:   DW_OP_reg20 W20
; DWARF-NEXT:   DW_OP_reg0 W0
; DWARF-NEXT: DW_AT_name ("sum")
; DWARF:      DW_AT_const_value (0)
; DWARF-NEXT: DW_AT_name ("zero")


; Function Attrs: nounwind uwtable
define dso_local i64 @f(i64 noundef %0, i32 noundef %1) local_unnamed_addr #0 !dbg !21 {
    #dbg_value(i64 %0, !28, !DIExpression(), !34)
    #dbg_value(i32 %1, !29, !DIExpression(), !34)
    #dbg_value(i64 %0, !30, !DIExpression(), !34)
    #dbg_value(i32 0, !31, !DIExpression(), !34)
    #dbg_value(i32 0, !32, !DIExpression(), !35)
  %3 = icmp sgt i32 %1, 0, !dbg !36
  br i1 %3, label %4, label %6, !dbg !38

4:                                                ; preds = %2
  %5 = zext nneg i32 %1 to i64, !dbg !39
  br label %8, !dbg !40

6:                                                ; preds = %8, %2
  %7 = phi i64 [ %0, %2 ], [ %12, %8 ], !dbg !34
  ret i64 %7, !dbg !41

8:                                                ; preds = %4, %8
  %9 = phi i64 [ 0, %4 ], [ %13, %8 ]
  %10 = phi i64 [ %0, %4 ], [ %12, %8 ]
    #dbg_value(i64 %9, !32, !DIExpression(), !35)
    #dbg_value(i64 %10, !30, !DIExpression(), !34)
  tail call void @use(i64 noundef %10) #2, !dbg !42
  %11 = mul nsw i64 %0, %9, !dbg !44
  %12 = add nsw i64 %11, %10, !dbg !45
    #dbg_value(i64 %12, !30, !DIExpression(), !34)
  %13 = add nuw nsw i64 %9, 1, !dbg !46
    #dbg_value(i64 %13, !32, !DIExpression(), !35)
  %14 = icmp eq i64 %13, %5, !dbg !39
  br i1 %14, label %6, label %8, !dbg !47, !llvm.loop !48
}

declare !dbg !52 void @use(i64 noundef) local_unnamed_addr #1

attributes #0 = { nounwind uwtable "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #1 = { "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #2 = { nounwind }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5, !6, !7, !8, !9, !10, !11, !12, !13, !14, !15}
!llvm.errno.tbaa = !{!16}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "/dv.c", directory: "/", checksumkind: CSK_MD5, checksum: "998eff8a88ab5fec52e344a449b2f0db")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 2, !"debugger-tuning", !"gdb"}
!5 = !{i32 1, !"ptrauth-elf-got", i32 0}
!6 = !{i32 1, !"ptrauth-init-fini", i32 0}
!7 = !{i32 1, !"ptrauth-init-fini-address-discrimination", i32 0}
!8 = !{i32 1, !"ptrauth-sign-personality", i32 0}
!9 = !{i32 1, !"aarch64-elf-pauthabi-platform", i32 268435458}
!10 = !{i32 1, !"aarch64-elf-pauthabi-version", i32 0}
!11 = !{i32 8, !"PIC Level", i32 2}
!12 = !{i32 7, !"PIE Level", i32 2}
!13 = !{i32 7, !"uwtable", i32 2}
!14 = !{i32 7, !"frame-pointer", i32 4}
!15 = !{i32 7, !"debug-info-assignment-tracking", i1 true}
!16 = !{!17, !18, i64 0}
!17 = !{!"__libc_errno", !18, i64 0}
!18 = !{!"int", !19, i64 0}
!19 = !{!"omnipotent char", !20, i64 0}
!20 = !{!"Simple C/C++ TBAA"}
!21 = distinct !DISubprogram(name: "f", scope: !22, file: !22, line: 2, type: !23, scopeLine: 2, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !27, keyInstructions: true)
!22 = !DIFile(filename: "/dv.c", directory: "", checksumkind: CSK_MD5, checksum: "998eff8a88ab5fec52e344a449b2f0db")
!23 = !DISubroutineType(types: !24)
!24 = !{!25, !25, !26}
!25 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!26 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!27 = !{!28, !29, !30, !31, !32}
!28 = !DILocalVariable(name: "a", arg: 1, scope: !21, file: !22, line: 2, type: !25)
!29 = !DILocalVariable(name: "n", arg: 2, scope: !21, file: !22, line: 2, type: !26)
!30 = !DILocalVariable(name: "sum", scope: !21, file: !22, line: 3, type: !25)
!31 = !DILocalVariable(name: "zero", scope: !21, file: !22, line: 4, type: !26)
!32 = !DILocalVariable(name: "i", scope: !33, file: !22, line: 5, type: !26)
!33 = distinct !DILexicalBlock(scope: !21, file: !22, line: 5, column: 3)
!34 = !DILocation(line: 0, scope: !21)
!35 = !DILocation(line: 0, scope: !33)
!36 = !DILocation(line: 5, column: 21, scope: !37, atomGroup: 11, atomRank: 1)
!37 = distinct !DILexicalBlock(scope: !33, file: !22, line: 5, column: 3)
!38 = !DILocation(line: 5, column: 3, scope: !33, atomGroup: 12, atomRank: 1)
!39 = !DILocation(line: 5, column: 21, scope: !37, atomGroup: 4, atomRank: 1)
!40 = !DILocation(line: 5, column: 3, scope: !33)
!41 = !DILocation(line: 9, column: 3, scope: !21, atomGroup: 10, atomRank: 1)
!42 = !DILocation(line: 6, column: 5, scope: !43)
!43 = distinct !DILexicalBlock(scope: !37, file: !22, line: 5, column: 31)
!44 = !DILocation(line: 7, column: 14, scope: !43)
!45 = !DILocation(line: 7, column: 9, scope: !43, atomGroup: 6, atomRank: 2)
!46 = !DILocation(line: 5, column: 26, scope: !37, atomGroup: 7, atomRank: 2)
!47 = !DILocation(line: 5, column: 3, scope: !33, atomGroup: 5, atomRank: 1)
!48 = distinct !{!48, !40, !49, !50, !51}
!49 = !DILocation(line: 8, column: 3, scope: !33)
!50 = !{!"llvm.loop.mustprogress"}
!51 = !{!"llvm.loop.unroll.disable"}
!52 = !DISubprogram(name: "use", scope: !22, file: !22, line: 1, type: !53, flags: DIFlagPrototyped, spFlags: DISPFlagOptimized)
!53 = !DISubroutineType(types: !54)
!54 = !{null, !25}
