; RUN: llc < %s -mtriple=x86_64 -relocation-model=static -x86-lindwurm -x86-lindwurm-report -x86-lindwurm-check -verify-machineinstrs -o /dev/null 2>&1 | count 0

;; The loop reads %1 with a clear upper half, which a move in the entry leaves in
;; EAX. The exit reads the low half only, and takes it from there as well.
define i32 @f8(i32 %0, i32 %1) {
  %3 = icmp eq i32 %0, 0
  br i1 %3, label %9, label %4

4:
  %5 = phi i32 [ 0, %7 ], [ 1, %2 ]
  %6 = phi i32 [ %8, %7 ], [ 1, %2 ]
  %cond = icmp eq i32 %6, 0
  br i1 %cond, label %7, label %9

7:
  %8 = tail call i32 @llvm.umulh.i32(i32 %5, i32 %1)
  br label %4

9:
  %10 = phi i32 [ %1, %2 ], [ %0, %4 ]
  %11 = xor i32 %10, %1
  ret i32 %11
}

declare i32 @llvm.umulh.i32(i32, i32)

