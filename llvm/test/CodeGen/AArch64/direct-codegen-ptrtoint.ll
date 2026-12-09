; RUN: llc -O0 -mtriple=aarch64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; A ptrtoint constant expression is the address of its operand.

; CHECK-LABEL: any:
; CHECK:         adrp x1, :got:t
; CHECK-NEXT:    ldr x1, [x1, :got_lo12:t]
; CHECK-NEXT:    ldp
; CHECK-LABEL: low:
; CHECK:         adrp x0, :got:arr
; CHECK-NEXT:    ldr x0, [x0, :got_lo12:arr]
; CHECK-NEXT:    add x0, x0, #8
; CHECK-LABEL: roundtrip:
; CHECK:         adrp x0, :got:t
; CHECK-NEXT:    ldr x0, [x0, :got_lo12:t]
; CHECK-NEXT:    ldp
; CHECK-LABEL: same:
; CHECK:         adrp x9, :got:t
; CHECK-NEXT:    ldr x9, [x9, :got_lo12:t]
; CHECK-NEXT:    cmp x0, x9
;; As MemorySanitizer computes the shadow and origin addresses of a global.
; CHECK-LABEL: shadow:
; CHECK:         ldr x9, [x9, :got_lo12:t]
; CHECK-NEXT:    mov x10, #87960930222080
; CHECK-NEXT:    eor x9, x9, x10
; CHECK-NEXT:    mov x10, #4096
; CHECK-NEXT:    add x9, x9, x10
; CHECK-NEXT:    adrp x10, :got:arr
; CHECK-NEXT:    ldr x10, [x10, :got_lo12:arr]
; CHECK-NEXT:    sub x9, x9, x10
; CHECK-NEXT:    ldr x0, [x9]

@t = constant i8 0
@arr = global [4 x i64] zeroinitializer
define { ptr, i64 } @any(ptr %p) {
  %a = insertvalue { ptr, i64 } undef, ptr %p, 0
  %b = insertvalue { ptr, i64 } %a, i64 ptrtoint (ptr @t to i64), 1
  ret { ptr, i64 } %b
}
define i32 @low() {
  ret i32 ptrtoint (ptr getelementptr (i8, ptr @arr, i64 8) to i32)
}
define ptr @roundtrip() {
  ret ptr inttoptr (i64 ptrtoint (ptr @t to i64) to ptr)
}
define i1 @same(i64 %x) {
  %c = icmp eq i64 %x, ptrtoint (ptr @t to i64)
  ret i1 %c
}
define i64 @shadow() {
  %v = load i64, ptr inttoptr (i64 sub (i64 add (i64 xor (i64 ptrtoint (ptr @t to i64), i64 87960930222080), i64 4096), i64 ptrtoint (ptr @arr to i64)) to ptr)
  ret i64 %v
}
