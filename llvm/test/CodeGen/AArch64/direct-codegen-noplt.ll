; RUN: llc -O0 -mtriple=aarch64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; With RtLibUseGOT (-fno-plt), a library call goes through the GOT.

; CHECK-LABEL: <copy>:
; CHECK:         adrp x16, 0x0
; CHECK-NEXT:      R_AARCH64_ADR_GOT_PAGE memcpy
; CHECK-NEXT:    ldr x16, [x16]
; CHECK-NEXT:      R_AARCH64_LD64_GOT_LO12_NC memcpy
; CHECK-NEXT:    blr x16
define void @copy(ptr %a, ptr %b, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %b, i64 %n, i1 false)
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"RtLibUseGOT", i32 1}
