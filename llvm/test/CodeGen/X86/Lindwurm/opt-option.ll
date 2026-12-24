;; opt has an option for the name of each pass. None may be that of an option of
;; the target.
; RUN: opt -mtriple=x86_64 -x86-lindwurm -passes=verify -S %s | FileCheck %s

; CHECK: define void @f()
define void @f() {
  ret void
}
