; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; An i128 is kept in a 16-byte slot, low half first, and computed in register
;; pairs.

; CHECK-LABEL: args:
; CHECK:         movq 16(%rbp), %rax
; CHECK-NEXT:    addq %r9, %rax
; CHECK-LABEL: odd:
; CHECK:         movq %rsi, -16(%rbp)
; CHECK-NEXT:    movq %rdx, -8(%rbp)
; CHECK-NEXT:    movq -16(%rbp), %rax
; CHECK-NEXT:    movq -8(%rbp), %rdx
; CHECK-LABEL: add:
; CHECK:         addq %r11, %rax
; CHECK-NEXT:    adcq %r9, %r10
; CHECK-LABEL: shl:
; CHECK:         shldq $3, %rax, %r10
; CHECK-NEXT:    shlq $3, %rax
; CHECK:         movq %r10, %rax
; CHECK-NEXT:    shrq %rax
; CHECK-NEXT:    xorl %r10d, %r10d
; CHECK-LABEL: ult:
; CHECK:         cmpq %r11, %rax
; CHECK-NEXT:    sbbq %r9, %r10
; CHECK-NEXT:    setb %al
; CHECK-LABEL: sext:
; CHECK:         movslq %edi, %rdi
; CHECK-NEXT:    movq %rdi, -16(%rbp)
; CHECK-NEXT:    sarq $63, %rdi
; CHECK-NEXT:    movq %rdi, -8(%rbp)
; CHECK-LABEL: mul:
; CHECK:         callq __multi3{{$}}
; CHECK-NEXT:    movq %rax, -48(%rbp)
; CHECK-NEXT:    movq %rdx, -40(%rbp)
; CHECK-LABEL: dyn:
; CHECK:         movabsq $2946061003302, %rsi
; CHECK-NEXT:    xorl %edx, %edx
; CHECK-NEXT:    callq search{{$}}
; CHECK-LABEL: logic:
; CHECK:         subq %r11, %rax
; CHECK-NEXT:    sbbq %r9, %r10
; CHECK:         andq %r11, %rax
; CHECK-NEXT:    andq %r9, %r10
; CHECK:         movl $255, %r11d
; CHECK-NEXT:    xorl %r9d, %r9d
; CHECK-NEXT:    orq %r11, %rax
; CHECK-NEXT:    orq %r9, %r10
; CHECK:         xorq %r11, %rax
; CHECK-NEXT:    xorq %r9, %r10
; CHECK-LABEL: shifts:
; CHECK:         movq %r10, %rax
; CHECK-NEXT:    sarq $6, %rax
; CHECK-NEXT:    sarq $63, %r10
; CHECK:         shrdq $3, %r10, %rax
; CHECK-NEXT:    shrq $3, %r10
; CHECK-NEXT:    movq %rax, -48(%rbp)
; CHECK-NEXT:    movq %r10, -40(%rbp)
; CHECK-NEXT:    movq -48(%rbp), %rax
; CHECK-NEXT:    movq -40(%rbp), %r10
; CHECK-NEXT:    movq %rax, -64(%rbp)
; CHECK-LABEL: eq:
; CHECK:         xorq %r11, %rax
; CHECK-NEXT:    xorq %r9, %r10
; CHECK-NEXT:    orq %r10, %rax
; CHECK-NEXT:    sete %al
; CHECK-LABEL: sgt:
; CHECK:         cmpq %rax, %r11
; CHECK-NEXT:    sbbq %r10, %r9
; CHECK-NEXT:    setl %al
; CHECK-LABEL: zext:
; CHECK:         movzbl %dil, %edi
; CHECK-NEXT:    movq %rdi, -16(%rbp)
; CHECK-NEXT:    xorl %edi, %edi
; CHECK-NEXT:    movq %rdi, -8(%rbp)
; CHECK-NEXT:    movq -16(%rbp), %rax
; CHECK-NEXT:    movq %rax, -32(%rbp)
; CHECK-LABEL: poison128:
; CHECK:         xorl %eax, %eax
; CHECK-NEXT:    xorl %edx, %edx
; CHECK-LABEL: hint128:
; CHECK:         movq (%rdx), %rdx
; CHECK-NEXT:    movq -16(%rbp), %rdi
; CHECK-NEXT:    movq -8(%rbp), %rsi
; CHECK-NEXT:    callq take{{$}}

; An i128 when one integer register is left goes on the stack, and the next
; i64 still takes that register.
define i64 @args(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i128 %x, i64 %f) {
  %t = trunc i128 %x to i64
  %s = add i64 %t, %f
  ret i64 %s
}

; On AArch64 an i128 after one i64 starts at x2.
define i128 @odd(i64 %a, i128 %x) {
  ret i128 %x
}

define i128 @add(i128 %a, i128 %b) {
  %s = add i128 %a, %b
  ret i128 %s
}

define i128 @shl(i128 %a) {
  %s = shl i128 %a, 3
  %t = lshr i128 %s, 65
  ret i128 %t
}

define i1 @ult(i128 %a, i128 %b) {
  %c = icmp ult i128 %a, %b
  ret i1 %c
}

define i128 @sext(i32 %a) {
  %s = sext i32 %a to i128
  ret i128 %s
}

define i128 @mul(i128 %a, i128 %b) {
  %m = mul i128 %a, %b
  ret i128 %m
}

declare ptr @search(ptr, i128)

; The constant argument of C3's dynamic dispatch.
define ptr @dyn(ptr %p) {
  %r = call ptr @search(ptr %p, i128 2946061003302)
  ret ptr %r
}

define i128 @logic(i128 %a, i128 %b) {
  %s = sub i128 %a, %b
  %n = and i128 %s, %b
  %o = or i128 %n, 255
  %x = xor i128 %o, %a
  ret i128 %x
}

;; A shift by zero only copies.
define i128 @shifts(i128 %a) {
  %s = ashr i128 %a, 70
  %t = lshr i128 %s, 3
  %u = shl i128 %t, 0
  ret i128 %u
}

define i1 @eq(i128 %a, i128 %b) {
  %c = icmp eq i128 %a, %b
  ret i1 %c
}

define i1 @sgt(i128 %a, i128 %b) {
  %c = icmp sgt i128 %a, %b
  ret i1 %c
}

define i128 @zext(i8 %a) {
  %z = zext i8 %a to i128
  %f = freeze i128 %z
  ret i128 %f
}

define i128 @poison128() {
  ret i128 poison
}

declare void @take(i128, i64)

define void @hint128(i128 %x, ptr %p) {
  %v = load i64, ptr %p
  call void @take(i128 %x, i64 %v)
  ret void
}
