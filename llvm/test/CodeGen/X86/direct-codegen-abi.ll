; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; Calling convention cases, all compiled directly.

%pair = type { i64, i64 }
%big = type { i64, i64, i64 }

declare void @varargs(i32, ...)
declare void @take_byval(ptr byval(%big) align 8)
declare void @seven(i64, i64, i64, i64, i64, i64, i64)
declare void @take_byval16(i64, i64, i64, i64, i64, i64, i64, ptr byval(i128))
declare void @take_empty(i64, i64, i64, i64, i64, i64, ptr byval({}), i64)
declare void @seven_zext(i64, i64, i64, i64, i64, i64, i32 zeroext)

;; A variadic call passes the number of vector registers used in AL.
; CHECK-LABEL: <call_varargs>:
; CHECK:         movb $0x1, %al
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 varargs-0x4
define void @call_varargs(double %d) {
  call void (i32, ...) @varargs(i32 1, double %d)
  ret void
}

;; byval copies the object to the outgoing argument area.
; CHECK-LABEL: <call_byval>:
; CHECK:         movq 0x10(%rax), %r10
; CHECK-NEXT:    movq %r10, 0x10(%rsp)
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 take_byval-0x4
define void @call_byval(ptr %p) {
  call void @take_byval(ptr byval(%big) align 8 %p)
  ret void
}

;; A byval i128 takes 16-byte aligned stack space.
; CHECK-LABEL: <call_byval16>:
; CHECK:         movq $0x7, (%rsp)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq (%rax), %r10
; CHECK-NEXT:    movq %r10, 0x10(%rsp)
; CHECK-NEXT:    movq 0x8(%rax), %r10
; CHECK-NEXT:    movq %r10, 0x18(%rsp)
define void @call_byval16(ptr %p) {
  call void @take_byval16(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, ptr byval(i128) %p)
  ret void
}

; CHECK-LABEL: <byval16_param>:
; CHECK:         movq 0x20(%rbp), %rax
define i64 @byval16_param(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, ptr byval(i128) %p) {
  %v = load i64, ptr %p
  ret i64 %v
}

;; An empty byval argument takes 8 bytes and its pointer is not read.
; CHECK-LABEL: <call_empty_byval>:
; CHECK:         subq $0x10, %rsp
; CHECK-NEXT:    movq $0x7, 0x8(%rsp)
; CHECK-NEXT:    movl $0x1, %edi
define void @call_empty_byval() {
  call void @take_empty(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, ptr byval({}) null, i64 7)
  ret void
}

; CHECK-LABEL: <empty_param>:
; CHECK:         movq 0x18(%rbp), %rax
define i64 @empty_param(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, ptr byval({}) %p, i64 %x) {
  ret i64 %x
}

;; A zeroext i32 is zero-extended to the 8-byte stack slot.
; CHECK-LABEL: <call_zext_stack>:
; CHECK:         movl $0xffffffff, %eax
; CHECK-NEXT:    movq %rax, (%rsp)
define void @call_zext_stack() {
  call void @seven_zext(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i32 zeroext -1)
  ret void
}

;; The seventh integer argument goes on the stack.
; CHECK-LABEL: <call_seven>:
; CHECK:         movq $0x7, (%rsp)
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 seven-0x4
define void @call_seven() {
  call void @seven(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7)
  ret void
}

;; A struct of two integers is returned in RAX:RDX, here from the registers
;; that hold its parts.
; CHECK-LABEL: <ret_pair>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq %rsi, %rdx
; CHECK-NEXT:    popq %rbp
define %pair @ret_pair(i64 %a, i64 %b) {
  %p = insertvalue %pair poison, i64 %a, 0
  %q = insertvalue %pair %p, i64 %b, 1
  ret %pair %q
}

;; PHIs that swap their values read both incoming values before writing either.
; CHECK-LABEL: <swap>:
; CHECK:         jae
; CHECK-NEXT:    movq -0x[[B:[0-9a-f]+]](%rbp), %[[R1:[a-z0-9]+]]
; CHECK-NEXT:    movq -0x[[A:[0-9a-f]+]](%rbp), %[[R2:[a-z0-9]+]]
; CHECK-NEXT:    movq %[[R1]], -0x[[A]](%rbp)
; CHECK-NEXT:    movq %[[R2]], -0x[[B]](%rbp)
define i64 @swap(i64 %x, i64 %y, i64 %n) {
entry:
  br label %loop
loop:
  %a = phi i64 [ %x, %entry ], [ %b, %loop ]
  %b = phi i64 [ %y, %entry ], [ %a, %loop ]
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %i1 = add i64 %i, 1
  %c = icmp ult i64 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 %a
}

declare void @ext8(i8 signext, i8 zeroext)
declare void @many(i64, i64, i64, i64, i64, i64, i8 signext, i64, double, double, double, double, double, double, double, double, double)
declare void @lazy() nonlazybind
declare void @wide(i64, i64, i64, i64, i64, i128)
declare void @mixed(i64, double, i64)
declare void @take_ptr(ptr)
declare ptr @get_fn()

;; A byval argument is read in place.
; CHECK-LABEL: <byval_param>:
; CHECK:         movq 0x20(%rbp), %rax
; CHECK-NEXT:    popq %rbp
define i64 @byval_param(ptr byval(%big) align 8 %p) {
  %f = getelementptr %big, ptr %p, i64 0, i32 2
  %v = load i64, ptr %f
  ret i64 %v
}

;; The sret pointer is returned in RAX.
; CHECK-LABEL: <sret_param>:
; CHECK:         movq %rdi, -0x8(%rbp)
; CHECK-NEXT:    movq %rsi, (%rdi)
; CHECK-NEXT:    movq %rdi, %rax
define void @sret_param(ptr sret(%big) %out, i64 %x) {
  store i64 %x, ptr %out
  ret void
}

; CHECK-LABEL: <stack_params>:
; CHECK:         cvtsi2sdq 0x10(%rbp), %xmm7
; CHECK-NEXT:    addsd 0x18(%rbp), %xmm7
define double @stack_params(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, double %x0, double %x1, double %x2, double %x3, double %x4, double %x5, double %x6, double %x7, double %x8) {
  %s = sitofp i64 %g to double
  %r = fadd double %s, %x8
  ret double %r
}

; CHECK-LABEL: <call_ext>:
; CHECK:         movsbl %dil, %edi
; CHECK-NEXT:    movzbl %sil, %esi
; CHECK-NEXT:    callq
define void @call_ext(i8 %a, i8 %b) {
  call void @ext8(i8 signext %a, i8 zeroext %b)
  ret void
}

; CHECK-LABEL: <call_stack>:
; CHECK:         movzbl -0x10(%rbp), %eax
; CHECK-NEXT:    movsbl %al, %eax
; CHECK-NEXT:    movq %rax, (%rsp)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq %rax, 0x8(%rsp)
; CHECK-NEXT:    movaps %xmm0, %xmm7
; CHECK-NEXT:    movsd %xmm7, 0x10(%rsp)
define void @call_stack(i8 %a, i64 %b, double %d) {
  call void @many(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i8 signext %a, i64 %b, double %d, double %d, double %d, double %d, double %d, double %d, double %d, double %d, double %d)
  ret void
}

; CHECK-LABEL: <call_varargs_int>:
; CHECK:         xorl %eax, %eax
; CHECK-NEXT:    callq
define void @call_varargs_int(i64 %x) {
  call void (i32, ...) @varargs(i32 1, i64 %x)
  ret void
}

; CHECK-LABEL: <call_got>:
; CHECK:         callq *(%rip)
; CHECK-NEXT:      R_X86_64_GOTPCRELX lazy-0x4
define void @call_got() {
  call void @lazy()
  ret void
}

;; An i128 that does not fit in the remaining registers goes on the stack.
; CHECK-LABEL: <call_i128_stack>:
; CHECK:         movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq %rax, (%rsp)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq %rax, 0x8(%rsp)
; CHECK:         movl $0x5, %r8d
; CHECK-NEXT:    callq
define void @call_i128_stack(i128 %x) {
  call void @wide(i64 1, i64 2, i64 3, i64 4, i64 5, i128 %x)
  ret void
}

;; A loaded value is loaded into its argument register, also through a cast
;; or a GEP, but not through more than three in-place operations.
; CHECK-LABEL: <arg_hint>:
; CHECK:         movq (%rdi), %rax
; CHECK:         xorq $0x4, %rax
; CHECK:         movq %rax, %rsi
; CHECK-NEXT:    callq
; CHECK:         movl (%rax), %esi
; CHECK:         callq
; CHECK:         movq (%rax), %rdi
; CHECK-NEXT:    movq -0x8(%rbp), %r10
; CHECK-NEXT:    leaq (%rdi,%r10), %rdi
define void @arg_hint(ptr %p, i64 %a, double %d) {
  %v = load i64, ptr %p
  %w = add i64 %v, 1
  %x = sub i64 %w, 2
  %y = mul i64 %x, 3
  %z = xor i64 %y, 4
  call void @mixed(i64 %a, double %d, i64 %z)
  %u = load i32, ptr %p
  %ue = zext i32 %u to i64
  call void @mixed(i64 %a, double %d, i64 %ue)
  %q = load ptr, ptr %p
  %qe = getelementptr i8, ptr %q, i64 %a
  call void @take_ptr(ptr %qe)
  ret void
}

; CHECK-LABEL: <hint_misc>:
; CHECK:         movq (%rdi), %rdi
; CHECK:         movq -0x10(%rbp), %rdx
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 memset-0x4
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq (%rax), %r10
define i64 @hint_misc(ptr %p, ptr %d) {
  %n = load i64, ptr %p
  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 %n, i1 false)
  %v = load i64, ptr %d
  %s = add i64 %v, %v
  ret i64 %s
}

;; The variadic register count goes in AL, so a callee in RAX moves.
; CHECK-LABEL: <call_ret_fn>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 get_fn-0x4
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    movq -0x8(%rbp), %r11
; CHECK-NEXT:    callq *%r11
define void @call_ret_fn() {
  %f = call ptr @get_fn()
  call void %f()
  ret void
}

;; A callee outside the argument registers stays in its register.
; CHECK-LABEL: <call_kept_fn>:
; CHECK:         movq -0x8(%rbp), %r10
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movq %rax, %rdi
; CHECK-NEXT:    callq *%r10
define i64 @call_kept_fn(ptr %fn, i64 %x) {
  %s = alloca ptr
  store ptr %fn, ptr %s
  %y = add i64 %x, %x
  %f = load ptr, ptr %s
  call void %f(i64 %y)
  ret i64 %y
}

;; The prologue of a variadic function saves the argument registers.
; CHECK-LABEL: <va>:
; CHECK:         movq %r9, -0x88(%rbp)
; CHECK-NEXT:    testb %al, %al
; CHECK-NEXT:    je
; CHECK-NEXT:    movaps %xmm0, -0x80(%rbp)
; CHECK:         movaps %xmm7, -0x10(%rbp)
; CHECK-NEXT:    movl $0x8, -0xc8(%rbp)
; CHECK-NEXT:    movl $0x30, -0xc4(%rbp)
; CHECK-NEXT:    leaq 0x10(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0xc0(%rbp)
; CHECK-NEXT:    leaq -0xb0(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0xb8(%rbp)
; CHECK-NEXT:    movq -0xc8(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0xe0(%rbp)
define void @va(i32 %n, ...) {
  %ap = alloca [24 x i8]
  %ap2 = alloca [24 x i8]
  call void @llvm.va_start.p0(ptr %ap)
  call void @llvm.va_copy.p0(ptr %ap2, ptr %ap)
  call void @llvm.va_end.p0(ptr %ap2)
  call void @llvm.va_end.p0(ptr %ap)
  ret void
}
