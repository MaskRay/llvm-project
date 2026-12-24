; RUN: llc < %s -mtriple=aarch64-linux-gnu -aarch64-lindwurm -aarch64-lindwurm-report -verify-machineinstrs -o %t.s 2>&1 | FileCheck %s --check-prefix=REPORT --implicit-check-not=lindwurm:
; RUN: FileCheck %s < %t.s

; What the port does not handle goes to the allocators of LLVM.

; REPORT: lindwurm: @scalable: function attribute
define <vscale x 4 x i32> @scalable(<vscale x 4 x i32> %a, <vscale x 4 x i32> %b) "target-features"="+sve" {
  %r = add <vscale x 4 x i32> %a, %b
  ret <vscale x 4 x i32> %r
}

; REPORT: lindwurm: @twice: call that returns twice
declare i32 @setjmp(ptr) returns_twice
define i32 @twice(ptr %p) {
  %r = call i32 @setjmp(ptr %p) returns_twice
  ret i32 %r
}

; CHECK-LABEL: scalable:
; CHECK:       add z0.s, z0.s, z1.s
; CHECK-LABEL: twice:
; CHECK:       bl setjmp
; CHECK-LABEL: fine:
; CHECK:       ret
define i32 @fine(i32 %a) {
  ret i32 %a
}
