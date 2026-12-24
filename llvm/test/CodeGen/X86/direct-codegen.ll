; RUN: llc -mtriple=x86_64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s
; RUN: llc -mtriple=x86_64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort %s -o - | llvm-mc -triple=x86_64-linux-gnu -mcpu=x86-64 -filetype=obj -o %t2.o
; RUN: llvm-objdump -dr %t.o | tail -n +3 > %t.txt
; RUN: llvm-objdump -dr %t2.o | tail -n +3 | diff %t.txt -

;; The uses of %cur come before the back edge that stores it.
; CHECK-LABEL: <loop>:
; CHECK:       movq %rdi, [[SLOT:-0x[0-9a-f]+\(%rbp\)]]
; CHECK-NEXT:  movq [[SLOT]], %rdi
; CHECK-NEXT:  callq
; CHECK-NEXT:  movq [[SLOT]], %rax
; CHECK-NEXT:  leaq 0xc(%rax), %rax
; CHECK-NEXT:  cmpq -0x8(%rbp), %rax
; CHECK-NEXT:  je
; CHECK-NEXT:  movq %rax, [[SLOT]]
; CHECK-NEXT:  jmp
define void @loop(ptr %p, ptr %end) {
entry:
  %first = getelementptr i8, ptr %p, i64 4
  br label %body
body:
  %cur = phi ptr [ %first, %entry ], [ %next, %body ]
  call void @use(ptr %cur)
  %next = getelementptr i8, ptr %cur, i64 12
  %done = icmp eq ptr %next, %end
  br i1 %done, label %exit, label %body
exit:
  ret void
}

;; %x is used twice, so the first use must not overwrite its register.
; CHECK-LABEL: <reuse>:
; CHECK:       movq %rdi, %rax
; CHECK-NEXT:  addl $0x1, %eax
; CHECK-NEXT:  imull %edi, %eax
; CHECK-NEXT:  popq %rbp
; CHECK-NEXT:  retq
define i32 @reuse(i32 %x) {
  %a = add i32 %x, 1
  %m = mul i32 %a, %x
  ret i32 %m
}

;; Swapping the PHIs needs a copy.
; CHECK-LABEL: <swap>:
; CHECK:       jne
; CHECK-NEXT:  movq [[A:-0x[0-9a-f]+\(%rbp\)]], %r10
; CHECK-NEXT:  movq %r10, [[COPY:-0x[0-9a-f]+\(%rbp\)]]
; CHECK-NEXT:  movq [[B:-0x[0-9a-f]+\(%rbp\)]], %r10
; CHECK-NEXT:  movq %r10, [[A]]
; CHECK-NEXT:  movq [[COPY]], %r10
; CHECK-NEXT:  movq %r10, [[B]]
define i64 @swap(i64 %x, i64 %y, i1 %c) {
entry:
  br label %body
body:
  %a = phi i64 [ %x, %entry ], [ %b, %body ]
  %b = phi i64 [ %y, %entry ], [ %a, %body ]
  br i1 %c, label %exit, label %body
exit:
  %d = sub i64 %a, %b
  ret i64 %d
}

;; The vector registers go 48 to 160 bytes into the register save area.
; CHECK-LABEL: <variadic>:
; CHECK:       movq %rdi, -0x[[#%x,AREA:]](%rbp)
; CHECK:       movaps %xmm0, -0x[[#%x,AREA-48]](%rbp)
; CHECK:       movaps %xmm7, -0x[[#%x,AREA-160]](%rbp)
define void @variadic(i32 %n, ...) {
  %ap = alloca [24 x i8], align 16
  call void @llvm.va_start(ptr %ap)
  call void @use(ptr %ap)
  ret void
}

declare void @use(ptr)

;; Values loaded for the PHI in %lpad are not available in %cont.
; CHECK-LABEL: <invoke_phi>:
; CHECK:       callq
; CHECK-NEXT:  jmp 0x[[#%x,]] <invoke_phi+0x[[#%x,CONT:]]>
; CHECK-NEXT:  movq -0x8(%rbp), %r10
; CHECK-NEXT:  movq %r10, -0x10(%rbp)
; CHECK-NEXT:  jmp
; CHECK-NEXT:  movq -0x8(%rbp), %rax
define i64 @invoke_phi(i64 %x) personality ptr @__gxx_personality_v0 {
  invoke void @use(ptr null) to label %cont unwind label %lpad
cont:
  ret i64 %x
lpad:
  %p = phi i64 [ %x, %0 ]
  %l = landingpad { ptr, i32 } cleanup
  call void @use64(i64 %p)
  resume { ptr, i32 } %l
}

;; The high half of %x is in %rdx, which mulq writes.
; CHECK-LABEL: <wide_mul>:
; CHECK:       movq %rsi, %rax
; CHECK-NEXT:  movq %rdx, [[XHI:%r[0-9]+]]
; CHECK-NEXT:  imulq %rcx, [[XHI]]
; CHECK-NEXT:  imulq %rax, %r8
; CHECK-NEXT:  addq %r8, [[XHI]]
; CHECK-NEXT:  mulq %rcx
; CHECK-NEXT:  addq [[XHI]], %rdx
define i128 @wide_mul(i64, i128 %x, i128 %y) {
  %r = mul i128 %x, %y
  ret i128 %r
}

; CHECK-LABEL: <gep_shift>:
; CHECK:       shlq $0x4, %rsi
; CHECK-NEXT:  leaq (%rdi,%rsi),
define ptr @gep_shift(ptr %p, i64 %i) {
  %r = getelementptr [16 x i8], ptr %p, i64 %i
  ret ptr %r
}

;; Each call allocates its stack arguments below the array.
; CHECK-LABEL: <dynamic>:
; CHECK:       movq %rsp, %rax
; CHECK:       imulq $0x6, %rdi, %rdi
; CHECK:       subq %rdi, %rsp
; CHECK-NEXT:  andq $-0x40, %rsp
; CHECK-NEXT:  movq %rsp, %rdi
; CHECK-NEXT:  movq %rdi, -0x8(%rbp)
; CHECK-NEXT:  subq $0x10, %rsp
; CHECK-NEXT:  movq $0x7, (%rsp)
; CHECK:       callq
; CHECK-NEXT:  addq $0x10, %rsp
; CHECK-NEXT:  movq -0x10(%rbp), %rax
; CHECK-NEXT:  movq %rax, %rsp
; CHECK-NEXT:  movq %rbp, %rsp
; CHECK-NEXT:  popq %rbp
define void @dynamic(i32 %n) {
  %s = call ptr @llvm.stacksave()
  %a = alloca [3 x i16], i32 %n, align 64
  call void @seven(ptr %a, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7)
  call void @llvm.stackrestore(ptr %s)
  ret void
}

; CHECK-LABEL: <copysign>:
; CHECK:       movq %xmm0, %rax
; CHECK:       shrq %rax
; CHECK-NEXT:  movq %xmm1, [[SIGN:%r[0-9]+]]
; CHECK-NEXT:  shrq $0x3f, [[SIGN]]
; CHECK-NEXT:  shlq $0x3f, [[SIGN]]
; CHECK-NEXT:  leaq (%rax,[[SIGN]]), %rax
define double @copysign(double %x, double %y) {
  %r = call double @llvm.copysign.f64(double %x, double %y)
  ret double %r
}

;; The magnitude is compared with infinity.
; CHECK-LABEL: <isfinite>:
; CHECK:       movabsq $0x7fefffffffffffff, [[MAX:%r[0-9]+]]
; CHECK-NEXT:  cmpq [[MAX]], %rax
; CHECK-NEXT:  setle %al
define i1 @isfinite(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 504)
  ret i1 %r
}

;; minsd returns the second operand if either is NaN.
; CHECK-LABEL: <minnum>:
; CHECK:       movaps %xmm1, [[R:%xmm[0-9]+]]
; CHECK-NEXT:  minsd %xmm0, [[R]]
; CHECK-NEXT:  ucomisd %xmm0, %xmm0
; CHECK-NEXT:  jnp 0x[[#%x,]] <minnum+0x[[#%x,]]>
; CHECK-NEXT:  movaps %xmm1, [[R]]
; CHECK-NEXT:  movaps [[R]], %xmm0
define double @minnum(double %x, double %y) {
  %r = call double @llvm.minnum.f64(double %x, double %y)
  ret double %r
}

;; Without SSE4.1, rounding is left to the library.
; CHECK-LABEL: <floor>:
; CHECK:       callq
; CHECK-LABEL: <floor_sse41>:
; CHECK:       roundsd $0x9, %xmm0, %xmm0
define double @floor(double %x) {
  %r = call double @llvm.floor.f64(double %x)
  ret double %r
}

define double @floor_sse41(double %x) "target-features"="+sse4.1" {
  %r = call double @llvm.floor.f64(double %x)
  ret double %r
}

;; The addend is the largest value below 0.5 with the sign of %x.
; CHECK-LABEL: <round_sse41>:
; CHECK:       movq %xmm0, %rax
; CHECK-NEXT:  shrq $0x3f, %rax
; CHECK-NEXT:  movabsq $0x3fdfffffffffffff, %r10
; CHECK-NEXT:  shlq $0x3f, %rax
; CHECK-NEXT:  leaq (%r10,%rax), %r10
; CHECK-NEXT:  movq %r10, %xmm7
; CHECK-NEXT:  addsd %xmm7, %xmm0
; CHECK-NEXT:  roundsd $0xb, %xmm0, %xmm0
define double @round_sse41(double %x) "target-features"="+sse4.1" {
  %r = call double @llvm.round.f64(double %x)
  ret double %r
}

; CHECK-LABEL: <rotate>:
; CHECK:       movq %rsi, %rcx
; CHECK:       rolw %cl, %ax
; CHECK:       rorw $0x3, %r10w
define i16 @rotate(i16 %x, i16 %n) {
  %l = call i16 @llvm.fshl.i16(i16 %x, i16 %x, i16 %n)
  %r = call i16 @llvm.fshr.i16(i16 %l, i16 %l, i16 19)
  ret i16 %r
}

; CHECK-LABEL: <ctpop>:
; CHECK:       movzbl %dil, %edi
; CHECK:       imulq
; CHECK-NEXT:  shrq $0x38, %rdi
; CHECK-LABEL: <ctpop_popcnt>:
; CHECK:       popcntq %rdi, %rdi
define i8 @ctpop(i8 %x) {
  %r = call i8 @llvm.ctpop.i8(i8 %x)
  ret i8 %r
}

define i64 @ctpop_popcnt(i64 %x) "target-features"="+popcnt" {
  %r = call i64 @llvm.ctpop.i64(i64 %x)
  ret i64 %r
}

; CHECK-LABEL: <prefetch>:
; CHECK:       prefetcht0 0x8(%rdi)
define void @prefetch(ptr %p) {
  %q = getelementptr i8, ptr %p, i64 8
  call void @llvm.prefetch.p0(ptr %q, i32 0, i32 3, i32 1)
  ret void
}

; CHECK-LABEL: <atomic_max>:
; CHECK:       movsbq %sil, %rsi
; CHECK-NEXT:  movzbl (%rdi), %eax
; CHECK-NEXT:  movsbq %al, [[NEW:%r[0-9]+]]
; CHECK-NEXT:  cmpq %rsi, [[NEW]]
; CHECK-NEXT:  cmovleq %rsi, [[NEW]]
; CHECK-NEXT:  lock
; CHECK-NEXT:  cmpxchgb [[NEW]]b, (%rdi)
; CHECK-NEXT:  jne 0x[[#%x,]] <atomic_max+0xb>
define i8 @atomic_max(ptr %p, i8 %x) {
  %r = atomicrmw max ptr %p, i8 %x seq_cst
  ret i8 %r
}

;; The array is allocated like a dynamic one, and the empty asm is a barrier.
; CHECK-LABEL: <aligned>:
; CHECK:       andq $-0x40, %rsp
; CHECK-NEXT:  movq %rsp, %rdi
; CHECK-NEXT:  movq %rdi, -0x8(%rbp)
; CHECK-NEXT:  callq
define void @aligned() {
  %a = alloca [8 x i64], align 64
  call void asm sideeffect "", "r,~{memory}"(ptr %a)
  call void @use(ptr %a)
  ret void
}

; CHECK-LABEL: <signext_i1>:
; CHECK:       negq %rdi
; CHECK:       callq
; CHECK:       movl %r{{.*}}, (%r{{.*}})
define void @signext_i1(ptr %p, i1 %x) {
  call void @use1(i1 signext %x)
  store volatile i32 undef, ptr %p
  ret void
}

;; The guard is also checked before unwinding.
; CHECK-LABEL: <guard_throw>:
; CHECK:       movq %fs:0x28, %r11
; CHECK-NEXT:  movq %r11, -0x8(%rbp)
; CHECK:       movq %fs:0x28, %r11
; CHECK-NEXT:  cmpq -0x8(%rbp), %r11
; CHECK-NEXT:  je
; CHECK-NEXT:  callq
; CHECK-NEXT:  callq
define void @guard_throw() sspreq {
  call void @throw() noreturn
  unreachable
}

; CHECK-LABEL: <bits>:
; CHECK:       movzwl %di, %edi
; CHECK-NEXT:  movl $0x7f, [[T:%r[0-9]+d]]
; CHECK-NEXT:  bsrq %rdi, %rax
; CHECK-NEXT:  cmoveq
; CHECK-NEXT:  xorl $0x3f, %eax
; CHECK-NEXT:  subl $0x30, %eax
; CHECK-NEXT:  btsq $0x10, %rax
; CHECK-NEXT:  movl $0x40,
; CHECK-NEXT:  bsfq %rax, [[R:%r[0-9]+]]
; CHECK-NEXT:  cmoveq
; CHECK-NEXT:  bswapq [[R]]
; CHECK-NEXT:  shrq $0x30, [[R]]
define i16 @bits(i16 %x) {
  %l = call i16 @llvm.ctlz.i16(i16 %x, i1 false)
  %t = call i16 @llvm.cttz.i16(i16 %l, i1 false)
  %b = call i16 @llvm.bswap.i16(i16 %t)
  ret i16 %b
}

; CHECK-LABEL: <fptoui64>:
; CHECK:       cvttsd2si %xmm0, %rax
; CHECK-NEXT:  subsd
; CHECK-NEXT:  cvttsd2si %xmm0, [[HIGH:%r[0-9]+]]
; CHECK-NEXT:  movq %rax, [[MASK:%r[0-9]+]]
; CHECK-NEXT:  sarq $0x3f, [[MASK]]
; CHECK-NEXT:  andq [[MASK]], [[HIGH]]
; CHECK-NEXT:  orq [[HIGH]], %rax
define i64 @fptoui64(double %x) {
  %r = fptoui double %x to i64
  ret i64 %r
}

;; A value with the top bit set is halved, keeping the lost bit for rounding.
; CHECK-LABEL: <uitofp64>:
; CHECK:       cvtsi2ss %rdi, %xmm0
; CHECK-NEXT:  testq %rdi, %rdi
; CHECK-NEXT:  jns
; CHECK-NEXT:  movq %rdi, %rax
; CHECK-NEXT:  shrq %rdi
; CHECK-NEXT:  andl $0x1, %eax
; CHECK-NEXT:  orq %rax, %rdi
; CHECK-NEXT:  cvtsi2ss %rdi, %xmm0
; CHECK-NEXT:  addss %xmm0, %xmm0
define float @uitofp64(i64 %x) {
  %r = uitofp i64 %x to float
  ret float %r
}

; CHECK-LABEL: <guard_resume>:
; CHECK:       cmpq -0x8(%rbp), %r11
; CHECK-NEXT:  je
; CHECK-NEXT:  callq
; CHECK-NEXT:  movq %r{{.*}}, %rdi
; CHECK-NEXT:  callq
define void @guard_resume() sspreq personality ptr @__gxx_personality_v0 {
  invoke void @throw() to label %cont unwind label %pad
cont:
  unreachable
pad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

declare i32 @__gxx_personality_v0(...)
declare void @use64(i64)
declare void @seven(ptr, i64, i64, i64, i64, i64, i64)
declare void @use1(i1 signext)
declare void @throw()
