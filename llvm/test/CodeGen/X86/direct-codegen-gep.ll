; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; A GEP with one variable index whose single use is a scalar load or store in
;; the same block becomes the base, index and scale of the memory operand.

@arr = dso_local global [16 x i32] zeroinitializer
declare void @ext()

define i32 @index_load(ptr %p, i64 %i) {
  %a = getelementptr i32, ptr %p, i64 %i
  %v = load i32, ptr %a
  ret i32 %v
}

define void @index_store(ptr %p, i32 %i, double %x) {
  %e = sext i32 %i to i64
  %a = getelementptr double, ptr %p, i64 %e
  store double %x, ptr %a
  ret void
}

define void @index_store_imm(ptr %p, i32 %i) {
  %a = getelementptr i16, ptr %p, i32 %i
  store i16 7, ptr %a
  ret void
}

define i64 @index_stride(ptr %p, i64 %i) {
  %a = getelementptr [3 x i64], ptr %p, i64 %i, i64 1
  %v = load i64, ptr %a
  ret i64 %v
}

define i8 @index_chain(ptr %p, i64 %i) {
  %a = getelementptr { i32, [4 x i8] }, ptr %p, i64 0, i32 1, i64 %i
  %b = getelementptr i8, ptr %a, i64 -2
  %v = load i8, ptr %b
  ret i8 %v
}

define i32 @index_global(i64 %i) {
  %a = getelementptr [16 x i32], ptr @arr, i64 0, i64 %i
  %v = load i32, ptr %a
  ret i32 %v
}

define i32 @index_alloca(i64 %i) {
  %s = alloca [8 x i32]
  %a = getelementptr [8 x i32], ptr %s, i64 0, i64 %i
  %v = load i32, ptr %a
  ret i32 %v
}

define i64 @index_fold_sext(ptr %p, i64 %i) {
  %a = getelementptr i32, ptr %p, i64 %i
  %v = load i32, ptr %a
  %e = sext i32 %v to i64
  ret i64 %e
}

define i32 @index_call(ptr %p, i64 %i) {
  %a = getelementptr i32, ptr %p, i64 %i
  call void @ext()
  %v = load i32, ptr %a
  ret i32 %v
}

define void @index_escape(ptr %p, i64 %i, ptr %q) {
  %a = getelementptr i32, ptr %p, i64 %i
  store ptr %a, ptr %q
  ret void
}

define i32 @index_two_uses(ptr %p, i64 %i) {
  %a = getelementptr i32, ptr %p, i64 %i
  %v = load i32, ptr %a
  store i32 0, ptr %a
  ret i32 %v
}

; CHECK-LABEL: <index_load>:
; CHECK:         movl (%rdi,%rsi,4), %edi

; CHECK-LABEL: <index_store>:
; CHECK:         movslq %esi, %rsi
; CHECK-NEXT:    movsd %xmm0, (%rdi,%rsi,8)

; CHECK-LABEL: <index_store_imm>:
; CHECK:         movslq %esi, %rsi
; CHECK-NEXT:    movw $0x7, (%rdi,%rsi,2)

;; A stride that is not a scale is multiplied first.
; CHECK-LABEL: <index_stride>:
; CHECK:         imulq $0x18, %rsi, %rsi
; CHECK-NEXT:    movq 0x8(%rdi,%rsi), %rdi

;; Constant indices, also of a following GEP, go to the displacement.
; CHECK-LABEL: <index_chain>:
; CHECK:         movzbl 0x2(%rdi,%rsi), %edi

;; A RIP-relative address takes no index.
; CHECK-LABEL: <index_global>:
; CHECK:         leaq (%rip), %rax
; CHECK-NEXT:      R_X86_64_PC32 .bss-0x4
; CHECK-NEXT:    movl (%rax,%rdi,4), %eax

; CHECK-LABEL: <index_alloca>:
; CHECK:         movl -0x20(%rbp,%rdi,4), %eax

; CHECK-LABEL: <index_fold_sext>:
; CHECK:         movslq (%rdi,%rsi,4), %rdi

;; The base and the index are spilled like other values.
; CHECK-LABEL: <index_call>:
; CHECK:         movq %rsi, -0x8(%rbp)
; CHECK-NEXT:    movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:    movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq -0x8(%rbp), %r10
; CHECK-NEXT:    movl (%rax,%r10,4), %eax

;; Not folded: the address is stored, or has two uses.
; CHECK-LABEL: <index_escape>:
; CHECK:         leaq (%rdi,%rsi,4), %rdi
; CHECK-NEXT:    movq %rdi, (%rdx)

; CHECK-LABEL: <index_two_uses>:
; CHECK:         leaq (%rdi,%rsi,4), %rdi
; CHECK-NEXT:    movl (%rdi), %eax
; CHECK-NEXT:    movl $0x0, (%rdi)
