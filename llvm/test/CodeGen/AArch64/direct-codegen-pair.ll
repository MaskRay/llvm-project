; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; Two-scalar aggregates built for a return, or returned by a call or an
;; overflow intrinsic and only taken apart in the same block, are kept in
;; registers instead of a 16-byte slot.

declare { i64, i64 } @pair()
declare void @ext()

;; The parts arrive swapped: the value in x0 goes through its slot.
; CHECK-LABEL: ret_pair:
; CHECK:         str x0, [x29, #16]
; CHECK-NEXT:    mov x0, x1
; CHECK-NEXT:    ldr x1, [x29, #16]
; CHECK-NEXT:    ldp
define { ptr, i64 } @ret_pair(i64 %n, ptr %p) {
  %a = insertvalue { ptr, i64 } poison, ptr %p, 0
  %b = insertvalue { ptr, i64 } %a, i64 %n, 1
  ret { ptr, i64 } %b
}

; CHECK-LABEL: ret_after_call:
; CHECK:         str x0, [x29, #16]
; CHECK-NEXT:    str x1, [x29, #24]
; CHECK-NEXT:    bl ext
; CHECK-NEXT:    ldr x0, [x29, #16]
; CHECK-NEXT:    ldr x1, [x29, #24]
; CHECK-NEXT:    ldp
define { i64, i64 } @ret_after_call(i64 %x, i64 %y) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %y, 1
  call void @ext()
  ret { i64, i64 } %b
}

;; %a has a second use, so neither link of the chain is deferred.
; CHECK-LABEL: ret_broken_chain:
; CHECK:         str x0, [x29, #16]
; CHECK-NEXT:    str x0, [x29, #32]
; CHECK-NEXT:    str x1, [x29, #40]
; CHECK-NEXT:    ldr x9, [x29, #16]
; CHECK-NEXT:    str x9, [x2]
; CHECK-NEXT:    ldr x9, [x29, #24]
; CHECK-NEXT:    str x9, [x2, #8]
; CHECK-NEXT:    ldp
define { i64, i64 } @ret_broken_chain(i64 %x, i64 %y, ptr %p) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %y, 1
  store { i64, i64 } %a, ptr %p
  ret { i64, i64 } %b
}

; CHECK-LABEL: call_both:
; CHECK:         bl pair
; CHECK-NEXT:    sub x0, x0, x1
; CHECK-NEXT:    ldp
define i64 @call_both() {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  %y = extractvalue { i64, i64 } %c, 1
  %s = sub i64 %x, %y
  ret i64 %s
}

;; A use other than an extractvalue keeps the slot.
; CHECK-LABEL: call_stored:
; CHECK:         bl pair
; CHECK-NEXT:    str x0, [x29, #24]
; CHECK-NEXT:    str x1, [x29, #32]
define i64 @call_stored(ptr %p) {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  store { i64, i64 } %c, ptr %p
  ret i64 %x
}

; CHECK-LABEL: overflow:
; CHECK:         adds x0, x0, x1
; CHECK-NEXT:    cset w9, vs
; CHECK-NEXT:    and w9, w9, #0x1
; CHECK-NEXT:    strb w9, [x2]
; CHECK-NEXT:    ldp
define i64 @overflow(i64 %a, i64 %b, ptr %p) {
  %r = call { i64, i1 } @llvm.sadd.with.overflow.i64(i64 %a, i64 %b)
  %v = extractvalue { i64, i1 } %r, 0
  %o = extractvalue { i64, i1 } %r, 1
  store i1 %o, ptr %p
  ret i64 %v
}

declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)

declare void @take(i64, [2 x i64], i64, i64, i64, i64, [2 x ptr], i64)

;; A 16-byte composite with 8-byte alignment is passed as [2 x i64] or
;; [2 x ptr] in the next two registers, odd or even, and returned in x0 and x1.
; CHECK-LABEL: array_pair:
; CHECK:         str x1, [x29, #16]
; CHECK-NEXT:    str x2, [x29, #24]
; CHECK-NEXT:    ldr x9, [x3]
; CHECK-NEXT:    str x9, [x29, #32]
; CHECK-NEXT:    ldr x10, [x3, #8]
; CHECK-NEXT:    str x10, [x29, #40]
; CHECK-NEXT:    ldr x11, [x29, #16]
; CHECK-NEXT:    str x11, [x3]
; CHECK-NEXT:    ldr x11, [x29, #24]
; CHECK-NEXT:    str x11, [x3, #8]
; CHECK-NEXT:    mov x0, x9
; CHECK-NEXT:    mov x1, x10
; CHECK-NEXT:    ldp
define [2 x i64] @array_pair(i64 %n, [2 x i64] %s, ptr %p) {
  %v = load [2 x i64], ptr %p
  store [2 x i64] %s, ptr %p
  ret [2 x i64] %v
}

;; Without two registers left it goes on the stack, and so does every later
;; argument.
; CHECK-LABEL: array_pair_stack:
; CHECK:         add x17, x29, #48
; CHECK-NEXT:    ldr x16, [x17]
; CHECK-NEXT:    str x16, [x29, #16]
; CHECK-NEXT:    ldr x16, [x17, #8]
; CHECK-NEXT:    str x16, [x29, #24]
; CHECK-NEXT:    ldr x16, [x17, #16]
; CHECK-NEXT:    str x16, [x29, #32]
define i64 @array_pair_stack(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, [2 x ptr] %s, i64 %h) {
  %p = extractvalue [2 x ptr] %s, 1
  %x = load i64, ptr %p
  %r = add i64 %x, %h
  ret i64 %r
}

; CHECK-LABEL: array_pair_call:
; CHECK:         ldr x9, [x29, #32]
; CHECK-NEXT:    str x9, [sp]
; CHECK-NEXT:    ldr x9, [x29, #40]
; CHECK-NEXT:    str x9, [sp, #8]
; CHECK-NEXT:    mov x9, #5
; CHECK-NEXT:    str x9, [sp, #16]
; CHECK-NEXT:    mov x0, #0
; CHECK-NEXT:    ldr x1, [x29, #16]
; CHECK-NEXT:    ldr x2, [x29, #24]
; CHECK-NEXT:    mov x3, #1
; CHECK-NEXT:    mov x4, #2
; CHECK-NEXT:    mov x5, #3
; CHECK-NEXT:    mov x6, #4
; CHECK-NEXT:    bl take
define void @array_pair_call([2 x i64] %s, [2 x ptr] %t) {
  call void @take(i64 0, [2 x i64] %s, i64 1, i64 2, i64 3, i64 4, [2 x ptr] %t, i64 5)
  ret void
}
