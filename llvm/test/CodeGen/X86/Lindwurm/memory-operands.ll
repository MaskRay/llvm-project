; RUN: llc -mtriple=x86_64-linux -x86-lindwurm -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -x86-lindwurm -disable-machine-cse -stop-after=x86-lindwurm-allocation < %s | FileCheck %s --check-prefix=MIR

;; What LLVM knows of the memory that an instruction accesses is still known
;; after allocation.

declare void @copy(ptr, ptr)

;; Shrink-wrapping needs it: any other load or store could be one of the stack,
;; and then the path without the call would set up the frame as well.
; CHECK-LABEL: assign:
; CHECK-NOT:     %rsp
; CHECK:         retq
; CHECK:         subq $24, %rsp
; CHECK:         callq copy
define ptr @assign(ptr %to, ptr %from) nounwind {
entry:
  %to.size = getelementptr i8, ptr %to, i64 8
  %a = load i32, ptr %to.size
  %a.small = icmp ult i32 %a, 65
  br i1 %a.small, label %other, label %slow, !prof !0

other:
  %from.size = getelementptr i8, ptr %from, i64 8
  %b = load i32, ptr %from.size
  %b.small = icmp ult i32 %b, 65
  br i1 %b.small, label %fast, label %slow, !prof !0

fast:
  %word = load i64, ptr %from
  store i64 %word, ptr %to
  store i32 %b, ptr %to.size
  br label %done

slow:
  call void @copy(ptr %to, ptr %from)
  br label %done

done:
  %from.sign = getelementptr i8, ptr %from, i64 12
  %sign = load i8, ptr %from.sign
  %to.sign = getelementptr i8, ptr %to, i64 12
  store i8 %sign, ptr %to.sign
  ret ptr %to
}

;; A comparison takes over that of the load it is made with, and an addition
;; that of the constant it reads.
; MIR-LABEL: name: folded
; MIR:         CMP32rm {{.*}} :: (load (s32) from %ir.p)
; MIR:         ADDSDrm {{.*}} :: (load (s64) from constant-pool)
define double @folded(ptr %p, i32 %x, double %d) nounwind {
  %v = load i32, ptr %p
  %c = icmp ult i32 %x, %v
  br i1 %c, label %add, label %exit

add:
  %sum = fadd double %d, 3.0
  ret double %sum

exit:
  ret double %d
}

;; One load for two has those of both. LLVM's own CSE would keep one.
; MIR-LABEL: name: merged
; MIR:         MOV32rm {{.*}} :: (dereferenceable invariant load (s32) from %ir.p, !tbaa ![[#]]), (dereferenceable invariant load (s32) from %ir.p, !tbaa ![[#]])
; MIR-NOT:     MOV32rm
define i32 @merged(ptr align 4 dereferenceable(4) %p, i1 %c) nounwind {
  %v = load i32, ptr %p, !tbaa !1, !invariant.load !7
  br i1 %c, label %again, label %exit

again:
  %w = load i32, ptr %p, !tbaa !3, !invariant.load !7
  %square = mul i32 %w, %w
  %s = xor i32 %square, %v
  ret i32 %s

exit:
  ret i32 %v
}

!0 = !{!"branch_weights", i32 2000, i32 1}
!1 = !{!2, !2, i64 0}
!2 = !{!"int", !5}
!3 = !{!4, !4, i64 0}
!4 = !{!"float", !5}
!5 = !{!"char", !6}
!6 = !{!"root"}
!7 = !{}
