; RUN: llc -mtriple=x86_64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s

%big = type { i64, i64, i64 }

;; %w does not fit in the one register that is left, which the next argument
;; gets.
; CHECK-LABEL: <call_stack>:
; CHECK:         subq $0x20, %rsp
; CHECK-NEXT:    movq %rsi, (%rsp)
; CHECK-NEXT:    movq %rdx, 0x8(%rsp)
; CHECK-NEXT:    movsbq %dil, %rdi
; CHECK-NEXT:    movl %edi, 0x10(%rsp)
; CHECK:         movl %ecx, 0x18(%rsp)
; CHECK:         movl $0x6, %r9d
; CHECK-NEXT:    callq
define void @call_stack(i8 %a, i128 %w, i32 %b) {
  call void @stack(i64 1, i64 2, i64 3, i64 4, i64 5, i128 %w, i64 6, i8 signext %a, i32 zeroext %b)
  ret void
}

; CHECK-LABEL: <stack_param>:
; CHECK:         movq 0x10(%rbp), %rax
; CHECK:         movq 0x20(%rbp), [[X:%r[0-9]+]]
; CHECK:         addq [[X]], %rax
define i64 @stack_param(i64, i64, i64, i64, i64, i128 %w, i64, i32 %x) {
  %h = trunc i128 %w to i64
  %e = zext i32 %x to i64
  %s = add i64 %h, %e
  ret i64 %s
}

; CHECK-LABEL: <call_byval>:
; CHECK:         movq 0x10(%rdi), [[T:%r[a-z0-9]+]]
; CHECK-NEXT:    movq [[T]], 0x10(%rsp)
; CHECK-NEXT:    callq
define void @call_byval(ptr %p) {
  call void @byval(ptr byval(%big) %p)
  ret void
}

; CHECK-LABEL: <byval_param>:
; CHECK:         movq 0x20(%rbp), %rax
define i64 @byval_param(ptr byval(%big) %p) {
  %f = getelementptr %big, ptr %p, i64 0, i32 2
  %v = load i64, ptr %f
  ret i64 %v
}

; CHECK-LABEL: <sret_param>:
; CHECK:         movq %rsi, (%rdi)
; CHECK-NEXT:    movq %rdi, %rax
define void @sret_param(ptr sret(%big) %out, i64 %x) {
  store i64 %x, ptr %out
  ret void
}

; CHECK-LABEL: <ret_pair>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movaps %xmm1, %xmm0
; CHECK-NEXT:    popq %rbp
define { i64, double } @ret_pair(i64 %a, double, double %b) {
  %p = insertvalue { i64, double } poison, i64 %a, 0
  %q = insertvalue { i64, double } %p, double %b, 1
  ret { i64, double } %q
}

;; %al is the number of vector registers used.
; CHECK-LABEL: <call_varargs>:
; CHECK:         movl $0x1, %eax
; CHECK-NEXT:    callq
define void @call_varargs(double %d) {
  call void (i32, ...) @varargs(i32 1, double %d)
  ret void
}

;; Integers of 3, 5, 6 and 7 bytes hold small structs.
; CHECK-LABEL: <odd>:
; CHECK:         movl (%rdi), %eax
; CHECK-NEXT:    movzwl 0x4(%rdi), %r10d
; CHECK-NEXT:    shlq $0x20, %r10
; CHECK-NEXT:    leaq (%rax,%r10), %rax
; CHECK-NEXT:    movzbl 0x6(%rdi), %r10d
; CHECK-NEXT:    shlq $0x30, %r10
; CHECK-NEXT:    leaq (%rax,%r10), %rax
; CHECK-NEXT:    movw %ax, (%rdi)
; CHECK-NEXT:    movq %rax, %r10
; CHECK-NEXT:    shrq $0x10, %r10
; CHECK-NEXT:    movb %r10b, 0x2(%rdi)
; CHECK-NEXT:    shlq $0x28, %rsi
; CHECK-NEXT:    shrq $0x28, %rsi
; CHECK-NEXT:    movabsq $0xffffffffff, %rdi
; CHECK-NEXT:    shlq $0x18, %rdi
; CHECK-NEXT:    sarq $0x18, %rdi
; CHECK-NEXT:    callq
define void @odd(ptr %p, i24 %x) {
  %v = load i56, ptr %p
  %t = trunc i56 %v to i24
  store i24 %t, ptr %p
  %z = zext i24 %x to i64
  call void @use40(i40 signext -1, i64 %z)
  ret void
}

;; The elements are 4 bytes apart.
; CHECK-LABEL: <odd_array>:
; CHECK:         movzwl 0x4(%rdi),
; CHECK-NEXT:    movzbl 0x6(%rdi),
; CHECK:         movw %{{.*}}, 0x4(%rsi)
; CHECK:         movb %{{.*}}, 0x6(%rsi)
define void @odd_array(ptr %p, ptr %q) {
  %v = load [2 x i24], ptr %p
  store [2 x i24] %v, ptr %q
  ret void
}

declare void @stack(i64, i64, i64, i64, i64, i128, i64, i8 signext, i32 zeroext)
declare void @byval(ptr byval(%big))
declare void @varargs(i32, ...)
declare void @use40(i40 signext, i64)
