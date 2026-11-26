; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -direct-codegen -direct-codegen-abort %s -o - | FileCheck %s

;; A switch with more than four cases is searched in halves of the cases sorted
;; by signed value. Edge code for PHIs is emitted at each case that needs it.

; CHECK-LABEL: sw:
; CHECK:         cmpl $2, %edi
; CHECK-NEXT:    jg [[UPPER:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmpl $-5, %edi
; CHECK-NEXT:    je [[A:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmpl $1, %edi
; CHECK-NEXT:    je [[C:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmpl $2, %edi
; CHECK-NEXT:    je [[D:.Ltmp[0-9]+]]
; CHECK-NEXT:    jmp [[DEFEDGE:.Ltmp[0-9]+]]
; CHECK-NEXT:  [[UPPER]]:
; CHECK-NEXT:    cmpl $7, %edi
; CHECK-NEXT:    je [[B:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmpl $30, %edi
; CHECK-NEXT:    jne [[NOT30:.Ltmp[0-9]+]]
; CHECK-NEXT:    movq $0, -8(%rbp)
; CHECK-NEXT:    jmp [[DEF:.Ltmp[0-9]+]]
; CHECK-NEXT:  [[NOT30]]:
; CHECK-NEXT:    cmpl $100, %edi
; CHECK-NEXT:    je [[B]]
; CHECK-NEXT:  [[DEFEDGE]]:
; CHECK-NEXT:    movq $0, -8(%rbp)
; CHECK-NEXT:    jmp [[DEF]]
; CHECK-NEXT:  [[A]]:

define i32 @sw(i32 %x) {
entry:
  switch i32 %x, label %def [
    i32 -5, label %a
    i32 7, label %b
    i32 1, label %c
    i32 30, label %def
    i32 2, label %d
    i32 100, label %b
  ]
a:
  ret i32 1
b:
  ret i32 2
c:
  br label %def
d:
  ret i32 4
def:
  %r = phi i32 [ 0, %entry ], [ 0, %entry ], [ 3, %c ]
  ret i32 %r
}

;; Without PHIs the lower half jumps to the default block itself.
; CHECK-LABEL: sw64:
; CHECK:         cmpq $-1, %rdi
; CHECK-NEXT:    jg [[UPPER:.Ltmp[0-9]+]]
; CHECK-NEXT:    movabsq $-4294967296, %rax
; CHECK-NEXT:    cmpq %rax, %rdi
; CHECK-NEXT:    je [[A:.Ltmp[0-9]+]]
; CHECK-NEXT:    cmpq $-1, %rdi
; CHECK-NEXT:    je [[B:.Ltmp[0-9]+]]
; CHECK-NEXT:    jmp [[DEF:.Ltmp[0-9]+]]
; CHECK-NEXT:  [[UPPER]]:
; CHECK-NEXT:    cmpq $3, %rdi
; CHECK-NEXT:    je [[B]]
; CHECK-NEXT:    cmpq $9, %rdi
; CHECK-NEXT:    je [[A]]
; CHECK-NEXT:    movabsq $4294967296, %rax
; CHECK-NEXT:    cmpq %rax, %rdi
; CHECK-NEXT:    je [[A]]
; CHECK-NEXT:    jmp [[DEF]]

define i64 @sw64(i64 %x) {
entry:
  switch i64 %x, label %def [
    i64 -4294967296, label %a
    i64 3, label %b
    i64 4294967296, label %a
    i64 -1, label %b
    i64 9, label %a
  ]
a:
  ret i64 1
b:
  ret i64 2
def:
  ret i64 0
}

;; A narrow condition is zero-extended, and so are its case values.
; CHECK-LABEL: sw8:
; CHECK:         movzbl %dil, %edi
; CHECK-NEXT:    cmpl $1, %edi
; CHECK-NEXT:    je
; CHECK-NEXT:    cmpl $255, %edi
; CHECK-NEXT:    je

define i32 @sw8(i8 %x) {
entry:
  switch i8 %x, label %d [
    i8 1, label %a
    i8 -1, label %b
  ]
a:
  ret i32 1
b:
  ret i32 2
d:
  ret i32 0
}
