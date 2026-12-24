; RUN: llc -mtriple=aarch64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s

%big = type { i64, i64, i64 }

; CHECK-LABEL: <call_stack>:
; CHECK:         mov x9, #0x8
; CHECK-NEXT:    str x9, [sp]
; CHECK-NEXT:    mov x9, #0x0
; CHECK-NEXT:    str x9, [sp, #0x8]
; CHECK-NEXT:    sxtb x0, w0
; CHECK-NEXT:    str w0, [sp, #0x10]
; CHECK-NEXT:    mov w1, w1
; CHECK-NEXT:    str w1, [sp, #0x18]
define void @call_stack(i8 %a, i32 %b) {
  call void @stack(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, i128 8, i8 signext %a, i32 zeroext %b)
  ret void
}

; CHECK-LABEL: <hfa>:
; CHECK:         fmov d16, d1
; CHECK-NEXT:    fmov d0, d16
; CHECK-NEXT:    ldp
define [2 x double] @hfa([2 x double] %x) {
  %e = extractvalue [2 x double] %x, 1
  %r = insertvalue [2 x double] %x, double %e, 0
  ret [2 x double] %r
}

;; The address of the result is in x8 and is not returned.
; CHECK-LABEL: <sret_param>:
; CHECK:         str x0, [x8]
; CHECK-NEXT:    ldp
define void @sret_param(ptr sret(%big) %out, i64 %x) {
  store i64 %x, ptr %out
  ret void
}

; CHECK-LABEL: <call_sret>:
; CHECK:         mov x8, x0
; CHECK-NEXT:    mov x0, #0x1
; CHECK-NEXT:    bl
define void @call_sret(ptr %p) {
  call void @sret_param(ptr sret(%big) %p, i64 1)
  ret void
}

;; The offsets go up to 0 from the ends of the save areas: 7 general registers
;; and 8 vector registers.
; CHECK-LABEL: <variadic>:
; CHECK:         str x1, [x29, #0x38]
; CHECK:         str x7, [x29, #0x68]
; CHECK-NEXT:    add x16, x29, #0x70
; CHECK-NEXT:    str q0, [x16]
; CHECK:         str q7, [x16, #0x70]
; CHECK-NEXT:    add x9, x29, #0xf0
; CHECK-NEXT:    str x9, [x29, #0x10]
; CHECK-NEXT:    add x9, x29, #0x70
; CHECK-NEXT:    str x9, [x29, #0x18]
; CHECK-NEXT:    add x9, x29, #0xf0
; CHECK-NEXT:    str x9, [x29, #0x20]
; CHECK-NEXT:    mov w9, #-0x38
; CHECK-NEXT:    str w9, [x29, #0x28]
; CHECK-NEXT:    mov w9, #-0x80
; CHECK-NEXT:    str w9, [x29, #0x2c]
define void @variadic(i32 %n, ...) {
  %ap = alloca [32 x i8], align 8
  call void @llvm.va_start(ptr %ap)
  call void @use(ptr %ap)
  ret void
}

;; Integers of 3, 5, 6 and 7 bytes hold small structs.
; CHECK-LABEL: <odd>:
; CHECK:         ldr w9, [x0]
; CHECK-NEXT:    ldrh w10, [x0, #0x4]
; CHECK-NEXT:    add x9, x9, x10, lsl #32
; CHECK-NEXT:    ldrb w10, [x0, #0x6]
; CHECK-NEXT:    add x9, x9, x10, lsl #48
; CHECK-NEXT:    strh w9, [x0]
; CHECK-NEXT:    lsr x10, x9, #16
; CHECK-NEXT:    strb w10, [x0, #0x2]
; CHECK-NEXT:    and w1, w1, #0xffffff
; CHECK-NEXT:    mov x0, #0xffffffffff
; CHECK-NEXT:    sbfx x0, x0, #0, #40
; CHECK-NEXT:    bl
define void @odd(ptr %p, i24 %x) {
  %v = load i56, ptr %p
  %t = trunc i56 %v to i24
  store i24 %t, ptr %p
  %z = zext i24 %x to i64
  call void @use40(i40 signext -1, i64 %z)
  ret void
}

declare void @use(ptr)
declare void @use40(i40 signext, i64)
declare void @stack(i64, i64, i64, i64, i64, i64, i64, i128, i8 signext, i32 zeroext)
