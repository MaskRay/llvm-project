;; Inline asm. The assembler resolves the branches, as the size of the asm is not
;; known, so text and object output have to agree.
; RUN: llc -mtriple=aarch64-linux-gnu -O0 -direct-codegen -direct-codegen-abort -verify-machineinstrs -filetype=obj %s -o %t.o
; RUN: llc -mtriple=aarch64-linux-gnu -O0 -direct-codegen -direct-codegen-abort %s -o %t.s
; RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj %t.s -o %t2.o
; RUN: cmp %t.o %t2.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s
; RUN: llvm-dwarfdump --eh-frame %t.o | FileCheck %s --check-prefix=CFI

; CHECK-LABEL: <syscall>:
; CHECK:       mov x8, #0xac
; CHECK:       svc #0
define i64 @syscall(i64 %x) {
  %r = call i64 asm sideeffect "svc #0", "={x0},{x8},0,~{memory},~{cc}"(i64 172, i64 %x)
  ret i64 %r
}

;; Callee-saved registers are saved around the asm, and the link register is
;; already in the frame record.
; CHECK-LABEL: <saved>:
; CHECK:       str x20, [x29, #0x10]
; CHECK-NEXT:  str d8, [x29, #0x18]
; CHECK-NEXT:  fmov d8, x0
; CHECK-NEXT:  mov x20, x30
; CHECK-NEXT:  ldr x20, [x29, #0x10]
; CHECK-NEXT:  ldr d8, [x29, #0x18]
; CFI:         DW_CFA_offset: W20 -16
; CFI:         DW_CFA_offset_extended: B8 -8
; CFI:         DW_CFA_restore: W20
; CFI:         DW_CFA_restore_extended: B8
define void @saved(i64 %x) {
  call void asm sideeffect "fmov d8, $0\0Amov x20, x30", "r,~{x20},~{v8},~{x30}"(i64 %x)
  ret void
}

;; The narrow operands are tied and printed with a modifier, and the address is
;; in a register.
; CHECK-LABEL: <operands>:
; CHECK:       add [[X:w[0-9]+]], [[X]], #0x5
; CHECK:       str x{{[0-9]+}}, [x{{[0-9]+}}]
; CHECK:       fneg s{{[0-9]+}}, s0
define float @operands(i32 %x, ptr %p, float %f) {
  %r = call i32 asm "add ${0:w}, ${0:w}, $2", "=r,0,i"(i32 %x, i32 5)
  %q = getelementptr i8, ptr %p, i64 8
  call void asm "str ${1:x}, $0", "=*m,r"(ptr elementtype(i64) %q, i32 %r)
  %n = call float asm "fneg ${0:s}, ${1:s}", "=w,w"(float %f)
  ret float %n
}

;; The constant does not fit in the instruction.
; CHECK-LABEL: <constant>:
; CHECK:       add x{{[0-9]+}}, x0, x{{[0-9]+}}
define i64 @constant(i64 %x) {
  %r = call i64 asm "add $0, $1, $2", "=r,r,ri"(i64 %x, i64 1000000)
  ret i64 %r
}

;; The branch goes to the instruction after the asm.
; CHECK-LABEL: <branch>:
; CHECK:       b.eq {{.*}} <branch+0x1a0>
define void @branch(i1 %c) {
  br i1 %c, label %a, label %b
a:
  call void asm sideeffect ".fill 100, 4, 0", ""()
  br label %b
b:
  ret void
}
