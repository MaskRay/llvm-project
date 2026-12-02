; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; An icmp whose only use is the condition of the select right after it is
;; compared at the select, after both arms are in place, and feeds the cmov.

declare void @ext()

;; The compare is emitted right before the cmov, which takes the false value
;; when the predicate fails.
; CHECK-LABEL: <sel_slt>:
; CHECK:         cmpq %rsi, %rdi
; CHECK-NEXT:    cmovgeq %rcx, %rdx
define i64 @sel_slt(i64 %a, i64 %b, i64 %x, i64 %y) {
  %c = icmp slt i64 %a, %b
  %r = select i1 %c, i64 %x, i64 %y
  ret i64 %r
}

; CHECK-LABEL: <sel_ult>:
; CHECK:         cmpl %esi, %edi
; CHECK-NEXT:    cmovael %ecx, %edx
define i32 @sel_ult(i32 %a, i32 %b, i32 %x, i32 %y) {
  %c = icmp ult i32 %a, %b
  %r = select i1 %c, i32 %x, i32 %y
  ret i32 %r
}

; CHECK-LABEL: <sel_eq>:
; CHECK:         cmpq $0x5, %rdi
; CHECK-NEXT:    cmovneq %rdx, %rsi
define i64 @sel_eq(i64 %a, i64 %x, i64 %y) {
  %c = icmp eq i64 %a, 5
  %r = select i1 %c, i64 %x, i64 %y
  ret i64 %r
}

;; The arms are copies, so the compare still reads %a and %b.
; CHECK-LABEL: <sel_max>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq %rsi, %r10
; CHECK-NEXT:    cmpq %rsi, %rdi
; CHECK-NEXT:    cmovleq %r10, %rax
define i64 @sel_max(i64 %a, i64 %b) {
  %c = icmp sgt i64 %a, %b
  %r = select i1 %c, i64 %a, i64 %b
  ret i64 %r
}

; CHECK-LABEL: <sel_max_slots>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq -0x8(%rbp), %r10
; CHECK-NEXT:    cmpq %r10, -0x10(%rbp)
; CHECK-NEXT:    cmovleq -0x8(%rbp), %rax
define i64 @sel_max_slots(i64 %a, i64 %b) {
  call void @ext()
  %c = icmp sgt i64 %a, %b
  %r = select i1 %c, i64 %a, i64 %b
  ret i64 %r
}

; CHECK-LABEL: <sel_same>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq %rdi, %r10
; CHECK-NEXT:    cmpq %rdi, %rdi
; CHECK-NEXT:    cmoveq %r10, %rax
define i64 @sel_same(i64 %a) {
  %c = icmp ne i64 %a, %a
  %r = select i1 %c, i64 %a, i64 %a
  ret i64 %r
}

;; The xor that materializes the zero arm comes before the compare.
; CHECK-LABEL: <sel_zero>:
; CHECK:         xorl %eax, %eax
; CHECK-NEXT:    cmpq $0x9, %rdi
; CHECK-NEXT:    cmovbeq %rsi, %rax
define i64 @sel_zero(i64 %a, i64 %x) {
  %c = icmp ugt i64 %a, 9
  %r = select i1 %c, i64 0, i64 %x
  ret i64 %r
}

; CHECK-LABEL: <sel_fp>:
; CHECK:         cmpl %esi, %edi
; CHECK-NEXT:    jge
; CHECK-NEXT:    movaps %xmm1, %xmm0
define double @sel_fp(i32 %a, i32 %b, double %x, double %y) {
  %c = icmp sge i32 %a, %b
  %r = select i1 %c, double %x, double %y
  ret double %r
}

; CHECK-LABEL: <sel_narrow>:
; CHECK:         movzbl %dil, %edi
; CHECK-NEXT:    movzbl %sil, %esi
; CHECK-NEXT:    cmpl %esi, %edi
; CHECK-NEXT:    cmovael %ecx, %edx
define i32 @sel_narrow(i8 %a, i8 %b, i32 %x, i32 %y) {
  %c = icmp ult i8 %a, %b
  %r = select i1 %c, i32 %x, i32 %y
  ret i32 %r
}

; CHECK-LABEL: <sel_false_slot>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    cmpq $0x0, -0x18(%rbp)
; CHECK-NEXT:    cmovgeq -0x8(%rbp), %rax
define i64 @sel_false_slot(i64 %a, i64 %x, i64 %y) {
  call void @ext()
  %c = icmp slt i64 %a, 0
  %r = select i1 %c, i64 %x, i64 %y
  ret i64 %r
}

;; A compare with another use, or not right before the select, is set.
; CHECK-LABEL: <sel_cmp_two_uses>:
; CHECK:         cmpq $0x0, %rdi
; CHECK-NEXT:    sete %al
; CHECK:         testb $0x1, %r10b
; CHECK-NEXT:    cmoveq %rdx, %rsi
define i64 @sel_cmp_two_uses(i64 %a, i64 %x, i64 %y, ptr %p) {
  %c = icmp eq i64 %a, 0
  %r = select i1 %c, i64 %x, i64 %y
  store i1 %c, ptr %p
  ret i64 %r
}

; CHECK-LABEL: <sel_not_adjacent>:
; CHECK:         cmpq $0x0, %rdi
; CHECK-NEXT:    sete %al
; CHECK-NEXT:    movq %rdi, (%rcx)
; CHECK-NEXT:    testb $0x1, %al
; CHECK-NEXT:    cmoveq %rdx, %rsi
define i64 @sel_not_adjacent(i64 %a, i64 %x, i64 %y, ptr %p) {
  %c = icmp eq i64 %a, 0
  store i64 %a, ptr %p
  %r = select i1 %c, i64 %x, i64 %y
  ret i64 %r
}

;; A dead select drops its deferred compare and the compare's operands.
; CHECK-LABEL: <sel_dead>:
; CHECK:         movq %rsp, %rbp
; CHECK-NEXT:    popq %rbp
define void @sel_dead(i64 %a, i64 %x, i64 %y) {
  %c = icmp eq i64 %a, %x
  %r = select i1 %c, i64 %x, i64 %y
  ret void
}
