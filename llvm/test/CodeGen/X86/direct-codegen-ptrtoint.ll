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
