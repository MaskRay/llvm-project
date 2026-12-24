; RUN: llc -mtriple=x86_64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s

;; The guard is next to the frame record, the array is right below it, and the
;; other objects are below the array.
; CHECK-LABEL: <ssp>:
; CHECK-NEXT:    endbr64
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    subq $0x20, %rsp
; CHECK-NEXT:    movq %fs:0x28, %r11
; CHECK-NEXT:    movq %r11, -0x8(%rbp)
; CHECK-NEXT:    movl $0x7, -0x1c(%rbp)
; CHECK-NEXT:    leaq -0x18(%rbp), %rdi
; CHECK-NEXT:    callq
; CHECK-NEXT:    movl -0x1c(%rbp), %eax
; CHECK-NEXT:    movq %fs:0x28, %r11
; CHECK-NEXT:    cmpq -0x8(%rbp), %r11
; CHECK-NEXT:    je
; CHECK-NEXT:    callq
; CHECK-NEXT:    movq %rbp, %rsp
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq
define i32 @ssp() sspstrong {
  %x = alloca i32
  %buf = alloca [16 x i8]
  store i32 7, ptr %x
  call void @use(ptr %buf)
  %v = load i32, ptr %x
  ret i32 %v
}

;; This function cannot be called indirectly.
; CHECK-LABEL: <local>:
; CHECK-NEXT:    pushq %rbp
define internal void @local() {
  ret void
}

; CHECK-LABEL: <addrtaken>:
; CHECK-NEXT:    endbr64
define internal void @addrtaken() {
  call void @local()
  ret void
}

;; A returns_twice call returns, and the unwinder enters a landing pad, through
;; an indirect jump.
; CHECK-LABEL: <ibt>:
; CHECK:         callq *%r11
; CHECK-NEXT:    endbr64
; CHECK:         retq
; CHECK-NEXT:    endbr64
define void @ibt(ptr %env, ptr %fn) personality ptr @__gxx_personality_v0 {
  %r = call i32 %fn(ptr %env) returns_twice
  invoke void @use(ptr @addrtaken) to label %cont unwind label %lpad
cont:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret void
}

;; Only a frame of a page or more needs probes.
; CHECK-LABEL: <smallframe>:
; CHECK:         subq $0x800, %rsp
define void @smallframe() "probe-stack"="inline-asm" {
  %buf = alloca [2040 x i8]
  call void @use(ptr %buf)
  ret void
}

declare void @use(ptr)
declare i32 @__gxx_personality_v0(...)

!llvm.module.flags = !{!0}
!0 = !{i32 8, !"cf-protection-branch", i32 1}
