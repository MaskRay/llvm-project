; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s

;; Two-scalar aggregates built for a return, or returned by a call or an
;; overflow intrinsic and only taken apart in the same block, are kept in
;; registers instead of a 16-byte slot.

declare { i64, i64 } @pair()
declare void @ext()
declare void @use(i64)
declare i32 @__gxx_personality_v0(...)

;; A pair built by insertvalues and returned needs no slot: the parts go
;; straight to their return registers.
; CHECK-LABEL: <ret_pair>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq %rsi, %rdx
; CHECK-NEXT:    popq %rbp
define { ptr, i64 } @ret_pair(ptr %p, i64 %n) {
  %a = insertvalue { ptr, i64 } poison, ptr %p, 0
  %b = insertvalue { ptr, i64 } %a, i64 %n, 1
  ret { ptr, i64 } %b
}

;; The first part sits in rdx and the second in rax: the value in rax goes
;; through its slot.
; CHECK-LABEL: <ret_swapped>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    movq %rdx, %rax
; CHECK-NEXT:    movq -0x8(%rbp), %rdx
; CHECK-NEXT:    movq %rbp, %rsp
define { i64, i64 } @ret_swapped() {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  %y = extractvalue { i64, i64 } %c, 1
  %a = insertvalue { i64, i64 } poison, i64 %y, 0
  %b = insertvalue { i64, i64 } %a, i64 %x, 1
  ret { i64, i64 } %b
}

; CHECK-LABEL: <ret_same>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    movq %rdi, %rdx
; CHECK-NEXT:    popq %rbp
define { i64, i64 } @ret_same(i64 %x) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %x, 1
  ret { i64, i64 } %b
}

; CHECK-LABEL: <ret_const>:
; CHECK:         movl $0x7, %eax
; CHECK-NEXT:    movq %rdi, %rdx
; CHECK-NEXT:    popq %rbp
define { i64, i64 } @ret_const(i64 %x) {
  %a = insertvalue { i64, i64 } poison, i64 7, 0
  %b = insertvalue { i64, i64 } %a, i64 %x, 1
  ret { i64, i64 } %b
}

;; The later insertvalue of part 0 wins.
; CHECK-LABEL: <ret_twice>:
; CHECK:         movq %rdx, %rax
; CHECK-NEXT:    movq %rsi, %rdx
; CHECK-NEXT:    popq %rbp
define { i64, i64 } @ret_twice(i64 %x, i64 %y, i64 %z) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %y, 1
  %c = insertvalue { i64, i64 } %b, i64 %z, 0
  ret { i64, i64 } %c
}

; CHECK-LABEL: <ret_after_call>:
; CHECK:         movq %rsi, -0x8(%rbp)
; CHECK-NEXT:    movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:    movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq -0x8(%rbp), %rdx
; CHECK-NEXT:    movq %rbp, %rsp
define { i64, i64 } @ret_after_call(i64 %x, i64 %y) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %y, 1
  call void @ext()
  ret { i64, i64 } %b
}

;; %a has a second use, so neither link of the chain is deferred: %x is
;; consumed once, by %a.
; CHECK-LABEL: <ret_broken_chain>:
; CHECK:         movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    movq %rdi, -0x20(%rbp)
; CHECK-NEXT:    movq %rsi, -0x18(%rbp)
; CHECK-NEXT:    movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq %rax, (%rdx)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq %rax, 0x8(%rdx)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    movq %rsi, %rdx
; CHECK-NEXT:    popq %rbp
define { i64, i64 } @ret_broken_chain(i64 %x, i64 %y, ptr %p) {
  %a = insertvalue { i64, i64 } poison, i64 %x, 0
  %b = insertvalue { i64, i64 } %a, i64 %y, 1
  store { i64, i64 } %a, ptr %p
  ret { i64, i64 } %b
}

;; The double part stays in xmm0.
; CHECK-LABEL: <ret_fp>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    popq %rbp
define { double, i64 } @ret_fp(double %d, i64 %x) {
  %a = insertvalue { double, i64 } poison, double %d, 0
  %b = insertvalue { double, i64 } %a, i64 %x, 1
  ret { double, i64 } %b
}

;; A call result read only by extractvalues in its block needs no slot.
; CHECK-LABEL: <call_both>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    addq %rdx, %rax
; CHECK-NEXT:    popq %rbp
define i64 @call_both() {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  %y = extractvalue { i64, i64 } %c, 1
  %s = add i64 %x, %y
  ret i64 %s
}

; CHECK-LABEL: <call_one>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    movq %rdx, %rax
; CHECK-NEXT:    popq %rbp
define i64 @call_one() {
  %c = call { i64, i64 } @pair()
  %y = extractvalue { i64, i64 } %c, 1
  ret i64 %y
}

;; An extractvalue in another block reads the slot, unless the code of the
;; call's block falls into that block and is the only way into it.
; CHECK-LABEL: <call_other_block>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    movq %rax, -0x18(%rbp)
; CHECK-NEXT:    movq %rdx, -0x10(%rbp)
; CHECK-NEXT:    movq %rax, -0x20(%rbp)
; CHECK:         je
; CHECK-NEXT:    movq %rdx, %rax
; CHECK:         movq -0x20(%rbp), %rax
define i64 @call_other_block(i1 %f) {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  br i1 %f, label %t, label %e
t:
  %y = extractvalue { i64, i64 } %c, 1
  ret i64 %y
e:
  ret i64 %x
}

; CHECK-LABEL: <call_stored>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    movq %rax, -0x18(%rbp)
; CHECK-NEXT:    movq %rdx, -0x10(%rbp)
define i64 @call_stored(ptr %p) {
  %c = call { i64, i64 } @pair()
  %x = extractvalue { i64, i64 } %c, 0
  store { i64, i64 } %c, ptr %p
  ret i64 %x
}

;; Both parts of an overflow intrinsic read only by extractvalues stay in
;; registers.
; CHECK-LABEL: <overflow>:
; CHECK:         addq %rsi, %rdi
; CHECK-NEXT:    seto %al
; CHECK-NEXT:    andl $0x1, %eax
; CHECK-NEXT:    movb %al, (%rdx)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp
define i64 @overflow(i64 %a, i64 %b, ptr %p) {
  %r = call { i64, i1 } @llvm.sadd.with.overflow.i64(i64 %a, i64 %b)
  %v = extractvalue { i64, i1 } %r, 0
  %o = extractvalue { i64, i1 } %r, 1
  store i1 %o, ptr %p
  ret i64 %v
}

;; The parts of an invoke result are extracted in the normal destination, so
;; they are stored; the normal destination, which the call falls into, keeps
;; their registers.
; CHECK-LABEL: <invoke_pair>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 pair-0x4
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movq %rdx, -0x8(%rbp)
; CHECK-NEXT:    subq %rdx, %rax
define i64 @invoke_pair() personality ptr @__gxx_personality_v0 {
  %c = invoke { i64, i64 } @pair() to label %ok unwind label %lp
ok:
  %x = extractvalue { i64, i64 } %c, 0
  %y = extractvalue { i64, i64 } %c, 1
  %s = sub i64 %x, %y
  ret i64 %s
lp:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
}

declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)

;; An array of two scalars is kept like a struct of them.
; CHECK-LABEL: <array_pair>:
; CHECK:         movq (%rdi), %rax
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movq 0x8(%rdi), %r10
; CHECK-NEXT:    movq %r10, -0x8(%rbp)
; CHECK-NEXT:    movq %rax, %r11
; CHECK-NEXT:    movq %r11, (%rsi)
; CHECK-NEXT:    movq %r10, %r11
; CHECK-NEXT:    movq %r11, 0x8(%rsi)
; CHECK-NEXT:    movq %r10, %rdx
; CHECK-NEXT:    popq %rbp
define [2 x i64] @array_pair(ptr %p, ptr %q) {
  %v = load [2 x i64], ptr %p
  store [2 x i64] %v, ptr %q
  ret [2 x i64] %v
}

;; The other part of a constant aggregate is stored to the slot, as for the
;; shadow MemorySanitizer builds for a resume value.
; CHECK-LABEL: <insert_const>:
; CHECK:         movl $0xffffffff, %eax
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    movl -0x8(%rbp), %edx
define { i64, i32 } @insert_const(i64 %x) {
  %r = insertvalue { i64, i32 } { i64 1, i32 -1 }, i64 %x, 0
  ret { i64, i32 } %r
}
