;; Inline asm. The assembler resolves the branches, as the size of the asm is not
;; known, so text and object output have to agree.
; RUN: llc -mtriple=x86_64-linux-gnu -O0 -direct-codegen -direct-codegen-abort -verify-machineinstrs -filetype=obj %s -o %t.o
; RUN: llc -mtriple=x86_64-linux-gnu -O0 -direct-codegen -direct-codegen-abort %s -o %t.s
; RUN: llvm-mc -triple=x86_64-linux-gnu -filetype=obj %t.s -o %t2.o
; RUN: cmp %t.o %t2.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s
; RUN: llvm-dwarfdump --eh-frame %t.o | FileCheck %s --check-prefix=CFI

@g = internal global i64 0

;; rbx is saved, described in the CFI and restored after the results are read.
; CHECK-LABEL: <cpuid>:
; CHECK:       subq $0x30, %rsp
; CHECK-NEXT:  movq %rbx, -0x8(%rbp)
; CHECK-NEXT:  movq %rdi, %rax
; CHECK-NEXT:  cpuid
; CHECK-NEXT:  movq %rax, -0x28(%rbp)
; CHECK-NEXT:  movq %rbx, -0x20(%rbp)
; CHECK-NEXT:  movq %rcx, -0x18(%rbp)
; CHECK-NEXT:  movq %rdx, -0x10(%rbp)
; CHECK-NEXT:  movq -0x8(%rbp), %rbx
; CHECK-NEXT:  movl -0x20(%rbp), %eax
; CFI:         DW_CFA_offset: RBX -24
; CFI-NEXT:    DW_CFA_advance_loc
; CFI-NEXT:    DW_CFA_restore: RBX
define i32 @cpuid(i32 %leaf) {
  %r = call { i32, i32, i32, i32 } asm sideeffect "cpuid", "={ax},={bx},={cx},={dx},0,~{dirflag},~{fpsr},~{flags}"(i32 %leaf)
  %b = extractvalue { i32, i32, i32, i32 } %r, 1
  ret i32 %b
}

;; %x leaves the clobbered register.
; CHECK-LABEL: <operands>:
; CHECK:       movq %rdi, [[X:%r[0-9a-z]+]]
; CHECK:       leaq 0x5(%rsi,[[X]]), [[R:%r[0-9a-z]+]]
; CHECK-NEXT:  addq [[R]], (%rip)
; CHECK-NEXT:  xorl %edi, %edi
define i64 @operands(i64 %x, i64 %y) {
  %r = call i64 asm "leaq ${3:c}($1,$2), $0\0Aaddq $0, $4\0Axorl %edi, %edi", "=&r,r,r,i,*m,~{rdi}"(i64 %y, i64 %x, i32 5, ptr elementtype(i64) @g)
  %s = add i64 %r, %x
  ret i64 %s
}

;; The first jump is long. Its label follows an asm, and the label of the second
;; one is between two.
; CHECK-LABEL: <branches>:
; CHECK:       je {{.*}} <branches+0xe0>
; CHECK-NEXT:  ud2
; CHECK:       nop
; CHECK-NEXT:  nop
; CHECK:       jne {{.*}} <branches+0xe1>
; CHECK-NEXT:  ud2
define void @branches(i1 %c) {
  br i1 %c, label %a, label %b
a:
  call void asm sideeffect "ud2\0A.fill 200, 1, 0xcc", ""()
  br label %b
b:
  call void asm sideeffect "nop", ""()
  br label %d
d:
  call void asm sideeffect "nop", ""()
  br i1 %c, label %d, label %e
e:
  call void asm sideeffect "ud2", ""()
  unreachable
}

;; The block that reads the result is laid out before the asm.
; CHECK-LABEL: <early>:
; CHECK:       movq [[SLOT:-0x[0-9a-f]+\(%rbp\)]], %rdi
; CHECK:       cpuid
; CHECK:       movq %rcx, [[SLOT]]
define i64 @early(i1 %c) {
  br label %head
body:
  %e = extractvalue { i64, i64, i64 } %r, 1
  call void @use(i64 %e)
  br label %head
head:
  %r = call { i64, i64, i64 } asm sideeffect "cpuid", "={ax},={cx},={dx}"()
  br i1 %c, label %exit, label %body
exit:
  ret i64 0
}

;; A statement that only computes an unused result is dropped.
; CHECK-LABEL: <unused>:
; CHECK-NOT:   nop
; CHECK:       retq
define void @unused() {
  %r = call i32 asm "nop", "=r"()
  ret void
}

declare void @use(i64)
