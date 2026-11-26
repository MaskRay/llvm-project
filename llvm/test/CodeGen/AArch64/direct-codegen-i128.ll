; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; An i128 is kept in a 16-byte slot, low half first, and computed in register
;; pairs. As an argument it takes an even-odd register pair.

; CHECK-LABEL: args:
; CHECK:         add x17, x29, #48
; CHECK-NEXT:    str x6, [x29, #16]
; CHECK-NEXT:    str x7, [x29, #24]
; CHECK-NEXT:    ldr x16, [x17]
; CHECK-LABEL: odd:
; CHECK:         str x2, [x29, #16]
; CHECK-NEXT:    str x3, [x29, #24]
; CHECK-LABEL: add:
; CHECK:         adds x9, x9, x11
; CHECK-NEXT:    adc x10, x10, x12
; CHECK-LABEL: shl:
; CHECK:         extr x10, x10, x9, #61
; CHECK-NEXT:    lsl x9, x9, #3
; CHECK:         lsr x9, x10, #1
; CHECK-NEXT:    mov x10, #0
; CHECK-LABEL: ult:
; CHECK:         cmp x9, x11
; CHECK-NEXT:    sbcs xzr, x10, x12
; CHECK-NEXT:    cset w9, lo
; CHECK-LABEL: sext:
; CHECK:         sxtw x0, w0
; CHECK-NEXT:    str x0, [x29, #16]
; CHECK-NEXT:    asr x0, x0, #63
; CHECK-LABEL: mul:
; CHECK:         bl __multi3
; CHECK-NEXT:    str x0, [x29, #48]
; CHECK-NEXT:    str x1, [x29, #56]
; CHECK-LABEL: dyn:
; CHECK:         mov x2, #27174
; CHECK-NEXT:    movk x2, #61163, lsl #16
; CHECK-NEXT:    movk x2, #685, lsl #32
; CHECK-NEXT:    mov x3, #0
; CHECK-NEXT:    bl search
; CHECK-LABEL: logic128:
; CHECK:         and x9, x9, x11
; CHECK-NEXT:    and x10, x10, x12
; CHECK:         orr x9, x9, x11
; CHECK-NEXT:    orr x10, x10, x12
; CHECK:         eor x9, x9, x11
; CHECK-NEXT:    eor x10, x10, x12
; CHECK:         asr x9, x10, #6
; CHECK-NEXT:    asr x10, x10, #63
; CHECK:         extr x9, x10, x9, #5
; CHECK-NEXT:    lsr x10, x10, #5
; CHECK:         extr x9, x10, x9, #3
; CHECK-NEXT:    asr x10, x10, #3
; CHECK-NEXT:    str x9, [x29, #128]
; CHECK-NEXT:    str x10, [x29, #136]
; CHECK-NEXT:    ldr x9, [x29, #128]
; CHECK-NEXT:    ldr x10, [x29, #136]
; CHECK-NEXT:    str x9, [x29, #144]
; CHECK-LABEL: cmp128:
; CHECK:         eor x9, x9, x11
; CHECK-NEXT:    eor x10, x10, x12
; CHECK-NEXT:    orr x9, x9, x10
; CHECK-NEXT:    cmp x9, #0
; CHECK-NEXT:    cset w9, eq
; CHECK:         cmp x12, x10
; CHECK-NEXT:    sbcs xzr, x13, x11
; CHECK-NEXT:    cset w10, lo
; CHECK:         cset w11, hs
; CHECK:         cset w12, lt
; CHECK:         cset w13, ge
; CHECK-LABEL: ext128:
; CHECK:         str x0, [x29, #16]
; CHECK-NEXT:    mov x0, #0
; CHECK-NEXT:    str x0, [x29, #24]
; CHECK-NEXT:    ldr x1, [x1]
; CHECK-NEXT:    str x1, [x29, #32]
; CHECK-NEXT:    asr x1, x1, #63
; CHECK-LABEL: stack128:
; CHECK:         add x17, x29, #32
; CHECK-NEXT:    ldr x16, [x17]
; CHECK-NEXT:    str x16, [x29, #16]
; CHECK-NEXT:    ldr x16, [x17, #8]
; CHECK-NEXT:    str x16, [x29, #24]
; CHECK-NEXT:    ldr x9, [x29, #16]
; CHECK-NEXT:    str x9, [sp]
; CHECK-NEXT:    ldr x9, [x29, #24]
; CHECK-NEXT:    str x9, [sp, #8]
; CHECK-NEXT:    bl take128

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

; A shift by 0 leaves the halves alone.
define i128 @logic128(i128 %a, i128 %b) {
  %x = and i128 %a, %b
  %y = or i128 %x, %b
  %z = xor i128 %y, %a
  %s = ashr i128 %z, 70
  %t = lshr i128 %s, 5
  %u = ashr i128 %t, 3
  %v = shl i128 %u, 0
  ret i128 %v
}

define i32 @cmp128(i128 %a, i128 %b) {
  %c1 = icmp eq i128 %a, %b
  %c2 = icmp ugt i128 %a, %b
  %c3 = icmp uge i128 %a, %b
  %c4 = icmp slt i128 %a, %b
  %c5 = icmp sge i128 %a, %b
  %x1 = zext i1 %c1 to i32
  %x2 = zext i1 %c2 to i32
  %x3 = zext i1 %c3 to i32
  %x4 = zext i1 %c4 to i32
  %x5 = zext i1 %c5 to i32
  %s1 = add i32 %x1, %x2
  %s2 = add i32 %s1, %x3
  %s3 = add i32 %s2, %x4
  %s4 = add i32 %s3, %x5
  ret i32 %s4
}

define i128 @ext128(i64 %a, ptr %p) {
  %z = zext i64 %a to i128
  %l = load i64, ptr %p
  %s = sext i64 %l to i128
  %r = add i128 %z, %s
  ret i128 %r
}

; With seven integer arguments before it, an i128 goes on the stack.
declare i64 @take128(i64, i64, i64, i64, i64, i64, i64, i128)
define i64 @stack128(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i128 %x) {
  %r = call i64 @take128(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i128 %x)
  ret i64 %r
}
