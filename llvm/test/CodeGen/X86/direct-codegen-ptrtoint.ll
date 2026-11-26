; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; A ptrtoint constant expression is the address of its operand.

; CHECK-LABEL: any:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq t@GOTPCREL(%rip), %rdx
; CHECK-NEXT:    popq %rbp
; CHECK-LABEL: low:
; CHECK:         movq arr@GOTPCREL(%rip), %rax
; CHECK-NEXT:    addq $8, %rax
; CHECK-LABEL: roundtrip:
; CHECK:         movq t@GOTPCREL(%rip), %rax
; CHECK-NEXT:    popq %rbp
; CHECK-LABEL: same:
; CHECK:         movq t@GOTPCREL(%rip), %rax
; CHECK-NEXT:    cmpq %rax, %rdi
; CHECK-LABEL: addr:
; CHECK:         movq t@GOTPCREL(%rip), %rax
; CHECK-NEXT:    popq %rbp
;; As MemorySanitizer computes the shadow and origin addresses of a global.
; CHECK-LABEL: shadow:
; CHECK:         movq t@GOTPCREL(%rip), %rax
; CHECK-NEXT:    movabsq $87960930222080, %r10
; CHECK-NEXT:    xorq %r10, %rax
; CHECK-NEXT:    movl $4096, %r10d
; CHECK-NEXT:    addq %r10, %rax
; CHECK-NEXT:    movq arr@GOTPCREL(%rip), %r10
; CHECK-NEXT:    subq %r10, %rax
; CHECK-NEXT:    movq (%rax), %rax

@t = constant i8 0
@arr = global [4 x i64] zeroinitializer
define { ptr, i64 } @any(ptr %p) {
  %a = insertvalue { ptr, i64 } undef, ptr %p, 0
  %b = insertvalue { ptr, i64 } %a, i64 ptrtoint (ptr @t to i64), 1
  ret { ptr, i64 } %b
}
define i32 @low() {
  ret i32 ptrtoint (ptr getelementptr (i8, ptr @arr, i64 8) to i32)
}
define ptr @roundtrip() {
  ret ptr inttoptr (i64 ptrtoint (ptr @t to i64) to ptr)
}
define i1 @same(i64 %x) {
  %c = icmp eq i64 %x, ptrtoint (ptr @t to i64)
  ret i1 %c
}
define i64 @addr() {
  ret i64 ptrtoaddr (ptr @t to i64)
}
define i64 @shadow() {
  %v = load i64, ptr inttoptr (i64 sub (i64 add (i64 xor (i64 ptrtoint (ptr @t to i64), i64 87960930222080), i64 4096), i64 ptrtoint (ptr @arr to i64)) to ptr)
  ret i64 %v
}
