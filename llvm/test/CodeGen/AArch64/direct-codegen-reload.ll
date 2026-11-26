; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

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

define void @copy_twice(ptr %d, ptr %e, ptr %s) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %e, ptr %s, i64 8, i1 false)
  ret void
}

; CHECK-LABEL: store_twice:
; CHECK:         add x2, x2, #1
; CHECK-NEXT:    str x2, [x0]
; CHECK-NEXT:    str x2, [x1]

; CHECK-LABEL: cmp_then_use:
; CHECK:         add x0, x0, #1
; CHECK-NEXT:    cmp x0, x1
; CHECK-NEXT:    cset w9, eq
; CHECK-NEXT:    and w9, w9, #0x1
; CHECK-NEXT:    add x0, x0, x9

; CHECK-LABEL: load_twice:
; CHECK:         ldr x9, [x0]
; CHECK-NEXT:    ldr x0, [x0]
; CHECK-NEXT:    add x9, x9, x0

; CHECK-LABEL: copy_twice:
; CHECK:         ldr x9, [x2]
; CHECK-NEXT:    str x9, [x0]
; CHECK-NEXT:    ldr x9, [x2]
; CHECK-NEXT:    str x9, [x1]
