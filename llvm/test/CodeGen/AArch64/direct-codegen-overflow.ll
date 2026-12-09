; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; The result of an arithmetic-with-overflow intrinsic is kept in a two-part
;; slot like a two-scalar struct.

; CHECK-LABEL: smul:
; CHECK:         smulh x9, x0, x1
; CHECK-NEXT:    mul x0, x0, x1
; CHECK-NEXT:    cmp x9, x0, asr #63
; CHECK-NEXT:    cset w9, ne
; CHECK-LABEL: umul32:
; CHECK:         umull x0, w0, w1
; CHECK-NEXT:    cmp xzr, x0, lsr #32
; CHECK-NEXT:    cset w9, ne
; CHECK-LABEL: usub:
; CHECK:         subs x0, x0, x1
; CHECK-NEXT:    cset w9, lo
; CHECK-LABEL: smul32:
; CHECK:         smull x0, w0, w1
; CHECK-NEXT:    cmp x0, w0, sxtw
; CHECK-NEXT:    cset w9, ne
; CHECK-LABEL: umul64:
; CHECK:         umulh x9, x0, x1
; CHECK-NEXT:    mul x0, x0, x1
; CHECK-NEXT:    cmp x9, xzr
; CHECK-NEXT:    cset w9, ne

define i64 @smul(i64 %a, i64 %b) {
  %r = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %a, i64 %b)
  %f = extractvalue { i64, i1 } %r, 1
  br i1 %f, label %bad, label %ok
ok:
  %v = extractvalue { i64, i1 } %r, 0
  ret i64 %v
bad:
  ret i64 0
}

define i1 @umul32(i32 %a, i32 %b) {
  %r = call { i32, i1 } @llvm.umul.with.overflow.i32(i32 %a, i32 %b)
  %f = extractvalue { i32, i1 } %r, 1
  ret i1 %f
}

define i1 @usub(i64 %a, i64 %b) {
  %r = call { i64, i1 } @llvm.usub.with.overflow.i64(i64 %a, i64 %b)
  %f = extractvalue { i64, i1 } %r, 1
  ret i1 %f
}

define i1 @smul32(i32 %a, i32 %b) {
  %r = call { i32, i1 } @llvm.smul.with.overflow.i32(i32 %a, i32 %b)
  %f = extractvalue { i32, i1 } %r, 1
  ret i1 %f
}

define i1 @umul64(i64 %a, i64 %b) {
  %r = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %a, i64 %b)
  %f = extractvalue { i64, i1 } %r, 1
  ret i1 %f
}
