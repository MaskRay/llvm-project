; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; A value without a slot whose uses are all in its block lends its register
;; to each use that only reads it, without a copy.

define void @store_twice(ptr %p, ptr %q, i64 %a) {
  %x = add i64 %a, 1
  store i64 %x, ptr %p
  store i64 %x, ptr %q
  ret void
}

define i64 @cmp_then_use(i64 %a, i64 %b) {
  %x = add i64 %a, 1
  %c = icmp eq i64 %x, %b
  %z = zext i1 %c to i64
  %r = add i64 %x, %z
  ret i64 %r
}

define i64 @load_twice(ptr %p) {
  %v = load i64, ptr %p
  %w = load i64, ptr %p
  %r = add i64 %v, %w
  ret i64 %r
}

;; With every register taken, a load that needs the lent register of its
;; address stores the address first.
define i64 @load_takeover(ptr %p, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f) {
  %x = mul i64 %b, %c
  %y = mul i64 %d, %e
  %z = mul i64 %f, %x
  %v = load i64, ptr %p
  %w = load i64, ptr %p
  %s1 = add i64 %v, %w
  %s2 = add i64 %s1, %b
  %s3 = add i64 %s2, %c
  %s4 = add i64 %s3, %d
  %s5 = add i64 %s4, %e
  %s6 = add i64 %s5, %f
  %s7 = add i64 %s6, %x
  %s8 = add i64 %s7, %y
  %s9 = add i64 %s8, %z
  ret i64 %s9
}

;; A use that writes its operand copies a lent register, also when it is the
;; last use: the stored value is not the scaled index.
define void @store_idx(ptr %p, ptr %q) {
  %i = load i64, ptr %q
  %a = getelementptr [3 x i64], ptr %p, i64 %i
  store i64 %i, ptr %a
  ret void
}

define void @store_idx32(ptr %p, ptr %q) {
  %i = load i32, ptr %q
  %a = getelementptr [3 x i32], ptr %p, i32 %i
  store i32 %i, ptr %a
  ret void
}

define i64 @umul_same(i64 %a) {
  %x = add i64 %a, 1
  %r = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %x, i64 %x)
  %v = extractvalue { i64, i1 } %r, 0
  ret i64 %v
}

;; A value with a PHI use gets a slot, so it is never lent, also when it feeds
;; two PHIs of a block whose PHIs read each other.
define i64 @two_phis(i64 %a, i64 %n) {
entry:
  %x = add i64 %a, 1
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %p = phi i64 [ %x, %entry ], [ %y, %loop ]
  %q = phi i64 [ %x, %entry ], [ %y, %loop ]
  %s = phi i64 [ 0, %entry ], [ %i, %loop ]
  %y = add i64 %p, %q
  %i1 = add i64 %i, 1
  %c = icmp ult i64 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  %r = add i64 %y, %s
  ret i64 %r
}

;; An operand that is only in its frame slot is read in place as a memory
;; operand. The arguments below are used outside the entry block, so they are
;; stored to their slots there, and their block has two incoming edges, so it
;; does not keep their registers.

define i32 @cmp_narrow(i8 %a, i16 %b) {
entry:
  br i1 true, label %next, label %next
next:
  %c1 = icmp slt i8 %a, -3
  %c2 = icmp ugt i16 %b, 300
  %c = and i1 %c1, %c2
  %r = zext i1 %c to i32
  ret i32 %r
}

define i64 @cmp_sides(i64 %a, i64 %v) {
entry:
  br i1 true, label %next, label %next
next:
  %x = add i64 %v, 1
  %c1 = icmp slt i64 %a, %x
  %c2 = icmp slt i64 %x, %a
  %c = xor i1 %c1, %c2
  %r = zext i1 %c to i64
  ret i64 %r
}

define i32 @div_slot(i32 %a, i32 %b) {
entry:
  br i1 true, label %next, label %next
next:
  %q = sdiv i32 %a, %b
  %r = urem i32 %a, %b
  %s = add i32 %q, %r
  ret i32 %s
}

define i64 @select_slot(i1 %c, i64 %a, i64 %b) {
entry:
  br i1 true, label %next, label %next
next:
  %s = select i1 %c, i64 %a, i64 %b
  ret i64 %s
}

define i32 @br_slot(i1 %c) {
entry:
  br i1 true, label %next, label %next
next:
  br i1 %c, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}

define i64 @sext_slot(i32 %a) {
entry:
  br i1 true, label %next, label %next
next:
  %s = sext i32 %a to i64
  ret i64 %s
}

define double @fp_slot(double %x, double %y, i32 %a) {
entry:
  br i1 true, label %next, label %next
next:
  %z = fadd double %x, %y
  %f = sitofp i32 %a to double
  %r = fmul double %z, %f
  ret double %r
}

;; A commutative operation reads an operand that is only in its slot in place.
define i64 @swap_slot(i64 %a, i64 %v) {
entry:
  br i1 true, label %next, label %next
next:
  %x = add i64 %v, 1
  %r = mul i64 %a, %x
  ret i64 %r
}

; CHECK-LABEL: <store_twice>:
; CHECK:         addq $0x1, %rdx
; CHECK-NEXT:    movq %rdx, (%rdi)
; CHECK-NEXT:    movq %rdx, (%rsi)

; CHECK-LABEL: <cmp_then_use>:
; CHECK:         addq $0x1, %rdi
; CHECK-NEXT:    cmpq %rsi, %rdi
; CHECK-NEXT:    sete %al
; CHECK-NEXT:    andl $0x1, %eax
; CHECK-NEXT:    addq %rax, %rdi

; CHECK-LABEL: <load_twice>:
; CHECK:         movq (%rdi), %rax
; CHECK-NEXT:    movq (%rdi), %rdi
; CHECK-NEXT:    addq %rdi, %rax

; CHECK-LABEL: <load_takeover>:
; CHECK:         imulq %rax, %r11
; CHECK-NEXT:    movq %rdi, -0x8(%rbp)
; CHECK-NEXT:    movq (%rdi), %rdi
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq (%rax), %rax

; CHECK-LABEL: <store_idx>:
; CHECK:         movq (%rsi), %rsi
; CHECK-NEXT:    movq %rsi, %rax
; CHECK-NEXT:    imulq $0x18, %rax, %rax
; CHECK-NEXT:    movq %rsi, (%rdi,%rax)

; CHECK-LABEL: <store_idx32>:
; CHECK:         movl (%rsi), %esi
; CHECK-NEXT:    movq %rsi, %rax
; CHECK-NEXT:    movslq %eax, %rax
; CHECK-NEXT:    imulq $0xc, %rax, %rax
; CHECK-NEXT:    movl %esi, (%rdi,%rax)

; CHECK-LABEL: <umul_same>:
; CHECK:         addq $0x1, %rdi
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    mulq %rdi
; CHECK-NEXT:    seto %r10b

; CHECK-LABEL: <two_phis>:
; CHECK:         addq $0x1, %rdi
; CHECK-NEXT:    movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    movq $0x0, -0x18(%rbp)
; CHECK-NEXT:    movq %rdi, -0x20(%rbp)
; CHECK-NEXT:    movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0x28(%rbp)
; CHECK:         jae
; CHECK-NEXT:    movq -0x38(%rbp), %r11
; CHECK-NEXT:    movq -0x18(%rbp), %r9
; CHECK-NEXT:    movq %r10, -0x18(%rbp)
; CHECK-NEXT:    movq %rax, -0x20(%rbp)
; CHECK-NEXT:    movq %r11, -0x28(%rbp)
; CHECK-NEXT:    movq %r9, -0x30(%rbp)

; CHECK-LABEL: <cmp_narrow>:
; CHECK:         cmpb $-0x3, -0x8(%rbp)
; CHECK-NEXT:    setl %al
; CHECK-NEXT:    cmpw $0x12c, -0x10(%rbp)
; CHECK-NEXT:    seta %r10b

; CHECK-LABEL: <cmp_sides>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    addq $0x1, %rax
; CHECK-NEXT:    cmpq %rax, -0x8(%rbp)
; CHECK-NEXT:    setl %r10b
; CHECK-NEXT:    cmpq -0x8(%rbp), %rax
; CHECK-NEXT:    setl %al

; CHECK-LABEL: <div_slot>:
; CHECK:         movl -0x8(%rbp), %eax
; CHECK-NEXT:    cltd
; CHECK-NEXT:    idivl -0x10(%rbp)
; CHECK-NEXT:    movq %rax, -0x18(%rbp)
; CHECK-NEXT:    movl -0x8(%rbp), %eax
; CHECK-NEXT:    xorl %edx, %edx
; CHECK-NEXT:    divl -0x10(%rbp)
; CHECK-NEXT:    addl -0x18(%rbp), %edx

; CHECK-LABEL: <select_slot>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    testb $0x1, -0x8(%rbp)
; CHECK-NEXT:    cmoveq -0x18(%rbp), %rax

; CHECK-LABEL: <br_slot>:
; CHECK:         testb $0x1, -0x8(%rbp)
; CHECK-NEXT:    je

; CHECK-LABEL: <sext_slot>:
; CHECK:         movslq -0x8(%rbp), %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <fp_slot>:
; CHECK:         movsd -0x8(%rbp), %xmm7
; CHECK-NEXT:    addsd -0x10(%rbp), %xmm7
; CHECK-NEXT:    cvtsi2sdl -0x18(%rbp), %xmm6
; CHECK-NEXT:    mulsd %xmm6, %xmm7

; CHECK-LABEL: <swap_slot>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    addq $0x1, %rax
; CHECK-NEXT:    imulq -0x8(%rbp), %rax
