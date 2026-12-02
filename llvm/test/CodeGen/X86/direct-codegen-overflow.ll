; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; The result of an arithmetic-with-overflow intrinsic is kept in a two-part
;; slot like a two-scalar struct.

; CHECK-LABEL: smul:
; CHECK:         imulq %rsi, %rdi
; CHECK-NEXT:    seto %al
; CHECK-NEXT:    movq %rdi, -16(%rbp)
; CHECK-NEXT:    movq %rax, -8(%rbp)
; CHECK-LABEL: umul32:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    mull %esi
; CHECK-NEXT:    seto %r10b
; CHECK-LABEL: usub:
; CHECK:         subq %rsi, %rdi
; CHECK-NEXT:    setb %al
; CHECK-LABEL: sadd:
; CHECK:         addl %esi, %edi
; CHECK-NEXT:    seto %al
; CHECK-LABEL: uadd:
; CHECK:         addq %rsi, %rdi
; CHECK-NEXT:    setb %al
; CHECK-LABEL: ssub:
; CHECK:         subq %rsi, %rdi
; CHECK-NEXT:    seto %al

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

define i1 @sadd(i32 %a, i32 %b) {
  %r = call { i32, i1 } @llvm.sadd.with.overflow.i32(i32 %a, i32 %b)
  %f = extractvalue { i32, i1 } %r, 1
  ret i1 %f
}

define i1 @uadd(i64 %a, i64 %b) {
  %r = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  %f = extractvalue { i64, i1 } %r, 1
  ret i1 %f
}

define i1 @ssub(i64 %a, i64 %b) {
  %r = call { i64, i1 } @llvm.ssub.with.overflow.i64(i64 %a, i64 %b)
  %f = extractvalue { i64, i1 } %r, 1
  ret i1 %f
}
