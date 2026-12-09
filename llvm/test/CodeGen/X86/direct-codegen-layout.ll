; RUN: llc -O0 -mtriple=x86_64-linux-gnu -relocation-model=pic -frame-pointer=all -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

declare i32 @g()
declare void @abort()
declare i32 @__gxx_personality_v0(...)

;; The target of a br follows it if it has no other predecessor.
; CHECK-LABEL: <br_follow>:
; CHECK:         movl $0x0, (%rsi)
; CHECK-NEXT:    addl $0x1, %edi
; CHECK-NEXT:    movq %rdi, -0x18(%rbp)
; CHECK-NEXT:    movl $0x1, (%rsi)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp
define i32 @br_follow(i32 %x, ptr %p) {
entry:
  store volatile i32 0, ptr %p
  br label %body
exit:
  ret i32 %y
body:
  %y = add i32 %x, 1
  store volatile i32 1, ptr %p
  br label %exit
}

;; A block with several predecessors stays in IR order.
; CHECK-LABEL: <join_stays>:
; CHECK:         je 0x[[#%x,ELSE:]]
; CHECK-NEXT:    movl $0x1, (%rsi)
; CHECK-NEXT:    jmp 0x[[#%x,JOIN:]]
; CHECK-NEXT:    [[#%x,ELSE]]: movq -0x8(%rbp), %rax
; CHECK-NEXT:    movl $0x2, (%rax)
; CHECK-NEXT:    [[#%x,JOIN]]: movq -0x8(%rbp), %rax
; CHECK-NEXT:    movl $0x3, (%rax)
define void @join_stays(i1 %c, ptr %p) {
entry:
  br i1 %c, label %then, label %else
then:
  store volatile i32 1, ptr %p
  br label %join
else:
  store volatile i32 2, ptr %p
  br label %join
join:
  store volatile i32 3, ptr %p
  ret void
}

;; If neither successor of a conditional branch is next in IR order, one
;; follows it, but not one that ends in unreachable.
; CHECK-LABEL: <cond_follow>:
; CHECK:         jne 0x[[#%x,PANIC:]]
; CHECK-NEXT:    movl $0x1, (%rsi)
; CHECK-NEXT:    movl $0x2, (%rsi)
; CHECK-NEXT:    movq %rbp, %rsp
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq
; CHECK-NEXT:    [[#%x,PANIC]]: callq
; CHECK-NEXT:      R_X86_64_PLT32 abort-0x4
define void @cond_follow(i1 %c, ptr %p) {
entry:
  br i1 %c, label %panic, label %ok
done:
  store volatile i32 2, ptr %p
  ret void
panic:
  call void @abort()
  unreachable
ok:
  store volatile i32 1, ptr %p
  br label %done
}

;; The normal destination of an invoke follows it.
; CHECK-LABEL: <invoke_follow>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 g-0x4
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    movq %rbp, %rsp
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq
; CHECK-NEXT:    movq %rax, -0x18(%rbp)
define i32 @invoke_follow() personality ptr @__gxx_personality_v0 {
entry:
  %r = invoke i32 @g() to label %cont unwind label %lpad
lpad:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
cont:
  ret i32 %r
}

;; A successor that the code of its only predecessor falls into starts with
;; the clean copies; one reached by a jump reads the slot.
; CHECK-LABEL: <fall_into>:
; CHECK:         addq $0x1, %rsi
; CHECK-NEXT:    movq %rsi, -0x8(%rbp)
; CHECK-NEXT:    testb $0x1, %dil
; CHECK-NEXT:    je
; CHECK-NEXT:    movq %rsi, %rax
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq
; CHECK-NEXT:    movq -0x8(%rbp), %rax
define i64 @fall_into(i1 %c, i64 %x) {
entry:
  %y = add i64 %x, 1
  br i1 %c, label %t, label %f
t:
  ret i64 %y
f:
  ret i64 %y
}

;; The PHI moves of the edge to %f follow the jcc to %t, so %t does not
;; start with the clean copies.
; CHECK-LABEL: <jcc_into>:
; CHECK:         jne 0x[[#%x,T:]]
; CHECK-NEXT:    movq %rsi, -0x10(%rbp)
; CHECK-NEXT:    jmp
; CHECK-NEXT:    [[#%x,T]]: movq -0x8(%rbp), %rax
define i64 @jcc_into(i1 %c, i64 %x) {
entry:
  %y = add i64 %x, 1
  br i1 %c, label %t, label %f
t:
  ret i64 %y
f:
  %p = phi i64 [ %y, %entry ]
  ret i64 %p
}
