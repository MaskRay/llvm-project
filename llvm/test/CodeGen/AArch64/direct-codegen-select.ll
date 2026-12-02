; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; An icmp whose only use is the condition of the select that follows it sets
;; the flags for the csel directly.

define i64 @fused(i64 %a, i64 %b, i64 %x, i64 %y) {
  %c = icmp slt i64 %a, %b
  %s = select i1 %c, i64 %x, i64 %y
  ret i64 %s
}

define i64 @max(i64 %a, i64 %b) {
  %c = icmp ugt i64 %a, %b
  %s = select i1 %c, i64 %a, i64 %b
  ret i64 %s
}

define i32 @zero_arm(i32 %a, i32 %x) {
  %c = icmp eq i32 %a, 7
  %s = select i1 %c, i32 0, i32 %x
  ret i32 %s
}

define double @fp(i8 %a, double %x, double %y) {
  %c = icmp sgt i8 %a, -1
  %s = select i1 %c, double %x, double %y
  ret double %s
}

;; A second use of the icmp, or an instruction in between, keeps the i1.
define i64 @two_uses(i64 %a, i64 %x, i64 %y, ptr %p) {
  %c = icmp eq i64 %a, 0
  %s = select i1 %c, i64 %x, i64 %y
  store i1 %c, ptr %p
  ret i64 %s
}

define i64 @dead(i64 %a, i64 %b) {
  %c = icmp eq i64 %a, %b
  %s = select i1 %c, i64 %a, i64 %b
  ret i64 %a
}

; CHECK-LABEL: fused:
; CHECK:         cmp x0, x1
; CHECK-NEXT:    csel x2, x2, x3, lt

; CHECK-LABEL: max:
; CHECK:         mov x9, x0
; CHECK-NEXT:    mov x10, x1
; CHECK-NEXT:    cmp x0, x1
; CHECK-NEXT:    csel x9, x9, x10, hi

; CHECK-LABEL: zero_arm:
; CHECK:         mov w9, #0
; CHECK-NEXT:    cmp w0, #7
; CHECK-NEXT:    csel x9, x9, x1, eq

; CHECK-LABEL: fp:
; CHECK:         sxtb w0, w0
; CHECK-NEXT:    cmn w0, #1
; CHECK-NEXT:    fcsel d0, d0, d1, gt

; CHECK-LABEL: two_uses:
; CHECK:         cmp x0, #0
; CHECK-NEXT:    cset w9, eq
; CHECK-NEXT:    mov x10, x9
; CHECK-NEXT:    tst w10, #0x1
; CHECK-NEXT:    csel x1, x1, x2, ne

; CHECK-LABEL: dead:
; CHECK-NOT:     cmp
; CHECK:         ret
