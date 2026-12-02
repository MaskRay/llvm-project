; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; A switch with more than four cases is searched in halves of the cases sorted
;; by signed value.

; CHECK-LABEL: sw:
; CHECK:         cmn w0, #1
; CHECK-NEXT:    b.gt [[UPPER:.Ltmp[0-9]+]]
; CHECK-NEXT:    mov w17, #-5000
; CHECK-NEXT:    cmp w0, w17
; CHECK-NEXT:    b.eq [[A:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmn w0, #1
; CHECK-NEXT:    b.eq [[B:.Ltmp[0-9]+]]
; CHECK-NEXT:    b [[DEF:.Ltmp[0-9]+]]
; CHECK-NEXT:  [[UPPER]]:
; CHECK-NEXT:    cmp w0, #3
; CHECK-NEXT:    b.eq [[B]]
; CHECK-NEXT:    cmp w0, #9
; CHECK-NEXT:    b.eq [[A]]
; CHECK-NEXT:    cmp w0, #4095
; CHECK-NEXT:    b.eq [[A]]
; CHECK-NEXT:    b [[DEF]]

define i32 @sw(i32 %x) {
entry:
  switch i32 %x, label %def [
    i32 -5000, label %a
    i32 3, label %b
    i32 4095, label %a
    i32 -1, label %b
    i32 9, label %a
  ]
a:
  ret i32 1
b:
  ret i32 2
def:
  ret i32 0
}
