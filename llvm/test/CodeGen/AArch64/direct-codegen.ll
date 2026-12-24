; RUN: llc -mtriple=aarch64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort %s -o - | llvm-mc -triple=aarch64-linux-gnu -filetype=obj -o %t2.o
; RUN: llvm-objdump -dr %t.o | tail -n +3 > %t.txt
; RUN: llvm-objdump -dr %t2.o | tail -n +3 | diff %t.txt -

@tv = external thread_local global i32

;; The offset of a stack argument is known only when the frame is complete.
; CHECK-LABEL: <stack_arg>:
; CHECK-NEXT:  sub sp, sp, #0x330
; CHECK-NEXT:  stp x29, x30, [sp]
; CHECK-NEXT:  mov x29, sp
; CHECK-NEXT:  sub sp, sp, #0x10
; CHECK:       add x16, x29, #0x338
; CHECK-NEXT:  ldr x[[#]], [x16]
; CHECK:       bl
; CHECK-NEXT:  mov sp, x29
; CHECK-NEXT:  ldp x29, x30, [sp]
; CHECK-NEXT:  add sp, sp, #0x330
; CHECK-NEXT:  ret
define void @stack_arg(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64 %s1) {
  %a = alloca [100 x i64]
  call void @use(ptr %a, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, i64 %s1)
  ret void
}

; CHECK-LABEL: <branch_zero>:
; CHECK:       and w0, w0, #0xff
; CHECK-NEXT:  cbnz w0, 0x[[#%x,]] <branch_zero+0x[[#%x,ELSE:]]>
define i64 @branch_zero(i8 %x, ptr %p) {
  %c = icmp eq i8 %x, 0
  br i1 %c, label %then, label %else
then:
; CHECK:       ldrsw x0, [{{x[0-9]+}}]
  %v = load i32, ptr %p
  %s = sext i32 %v to i64
  ret i64 %s
else:
  ret i64 1
}

;; one needs two conditions.
; CHECK-LABEL: <fcmp_one>:
; CHECK:       fcmp d0, d1
; CHECK-NEXT:  cset [[R:w[0-9]+]], mi
; CHECK-NEXT:  csinc [[R]], [[R]], wzr, le
define i1 @fcmp_one(double %x, double %y) {
  %c = fcmp one double %x, %y
  ret i1 %c
}

;; An i128 is passed in an even-odd pair.
; CHECK-LABEL: <wide_eq>:
; CHECK:       cmp x2, x4
; CHECK-NEXT:  ccmp x3, x5, #0x0, eq
define i1 @wide_eq(i64 %a, i128 %x, i128 %y) {
  %c = icmp eq i128 %x, %y
  ret i1 %c
}

; CHECK-LABEL: <wide_mul>:
; CHECK:       umulh [[HIGH:x[0-9]+]], x0, x2
; CHECK-NEXT:  madd x1, x1, x2, [[HIGH]]
; CHECK-NEXT:  madd x1, x0, x3, x1
; CHECK-NEXT:  mul x0, x0, x2
define i128 @wide_mul(i128 %x, i128 %y) {
  %r = mul i128 %x, %y
  ret i128 %r
}

;; Each call allocates its stack arguments below the array.
; CHECK-LABEL: <dynamic>:
; CHECK:       mov x9, sp
; CHECK:       madd x0, x0,
; CHECK-NEXT:  sub x16, sp, x0
; CHECK-NEXT:  and sp, x16, #0xffffffffffffffc0
; CHECK-NEXT:  mov x0, sp
; CHECK-NEXT:  str x0, [x29, #0x10]
; CHECK-NEXT:  sub sp, sp, #0x10
; CHECK-NEXT:  mov [[T:x[0-9]+]], #0x8
; CHECK-NEXT:  str [[T]], [sp]
; CHECK:       bl
; CHECK-NEXT:  add sp, sp, #0x10
; CHECK-NEXT:  ldr x9, [x29, #0x18]
; CHECK-NEXT:  mov sp, x9
; CHECK-NEXT:  mov sp, x29
; CHECK-NEXT:  ldp x29, x30,
define void @dynamic(i32 %n) {
  %s = call ptr @llvm.stacksave()
  %a = alloca [3 x i16], i32 %n, align 64
  call void @use(ptr %a, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, i64 8)
  call void @llvm.stackrestore(ptr %s)
  ret void
}

; CHECK-LABEL: <copysign>:
; CHECK:       fmov x9, d0
; CHECK:       lsr x9, x9, #1
; CHECK-NEXT:  fmov x10, d1
; CHECK-NEXT:  lsr x10, x10, #63
; CHECK-NEXT:  add x9, x9, x10, lsl #63
define double @copysign(double %x, double %y) {
  %r = call double @llvm.copysign.f64(double %x, double %y)
  ret double %r
}

;; The magnitude is compared with infinity.
; CHECK-LABEL: <isfinite>:
; CHECK:       mov x17, #0x7fefffffffffffff
; CHECK-NEXT:  cmp x9, x17
; CHECK-NEXT:  cset w9, le
define i1 @isfinite(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 504)
  ret i1 %r
}

; CHECK-LABEL: <min_floor>:
; CHECK:       fminnm s0, s0, s1
; CHECK-NEXT:  frintm s0, s0
define float @min_floor(float %x, float %y) {
  %m = call float @llvm.minnum.f32(float %x, float %y)
  %r = call float @llvm.floor.f32(float %m)
  ret float %r
}

; CHECK-LABEL: <rotate>:
; CHECK:       neg x1, x1
; CHECK-NEXT:  ror w9, w9, w1
; CHECK:       ror w0, w0, #0x1d
define i32 @rotate(i32 %x, i32 %n) {
  %l = call i32 @llvm.fshl.i32(i32 %x, i32 %x, i32 %n)
  %r = call i32 @llvm.fshl.i32(i32 %l, i32 %l, i32 35)
  ret i32 %r
}

; CHECK-LABEL: <ctpop>:
; CHECK:       and w0, w0, #0xff
; CHECK-NEXT:  fmov d16, x0
; CHECK-NEXT:  cnt v16.8b, v16.8b
; CHECK-NEXT:  addv b16, v16.8b
; CHECK-NEXT:  fmov x0, d16
define i8 @ctpop(i8 %x) {
  %r = call i8 @llvm.ctpop.i8(i8 %x)
  ret i8 %r
}

; CHECK-LABEL: <prefetch>:
; CHECK:       prfm pldl1keep, [x0]
; CHECK-NEXT:  prfm pstl1strm, [x0]
define void @prefetch(ptr %p) {
  call void @llvm.prefetch.p0(ptr %p, i32 0, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %p, i32 1, i32 0, i32 1)
  ret void
}

; CHECK-LABEL: <smax_abs>:
; CHECK:       sxth x0, w0
; CHECK-NEXT:  sxth x1, w1
; CHECK-NEXT:  cmp x0, x1
; CHECK-NEXT:  csel x0, x0, x1, gt
; CHECK-NEXT:  sxth x0, w0
; CHECK-NEXT:  mov [[N:x[0-9]+]], #0x0
; CHECK-NEXT:  sub [[N]], [[N]], x0
; CHECK-NEXT:  cmp x0, [[N]]
; CHECK-NEXT:  csel x0, x0, [[N]], gt
define i16 @smax_abs(i16 %x, i16 %y) {
  %m = call i16 @llvm.smax.i16(i16 %x, i16 %y)
  %a = call i16 @llvm.abs.i16(i16 %m, i1 false)
  ret i16 %a
}

; CHECK-LABEL: <bits>:
; CHECK:       and w0, w0, #0xffff
; CHECK-NEXT:  clz x0, x0
; CHECK-NEXT:  sub x0, x0, #0x30
; CHECK-NEXT:  orr x0, x0, #0x10000
; CHECK-NEXT:  rbit x0, x0
; CHECK-NEXT:  clz x0, x0
; CHECK-NEXT:  rev x0, x0
; CHECK-NEXT:  lsr x0, x0, #48
define i16 @bits(i16 %x) {
  %l = call i16 @llvm.ctlz.i16(i16 %x, i1 false)
  %t = call i16 @llvm.cttz.i16(i16 %l, i1 false)
  %b = call i16 @llvm.bswap.i16(i16 %t)
  ret i16 %b
}

; CHECK-LABEL: <atomic_umax>:
; CHECK:       and w1, w1, #0xff
; CHECK-NEXT:  add x16, x0, #0x0
; CHECK-NEXT:  ldaxrb [[OLD:w9]], [x16]
; CHECK-NEXT:  and [[NEW:w10]], [[OLD]], #0xff
; CHECK-NEXT:  cmp x10, x1
; CHECK-NEXT:  csel x10, x10, x1, hi
; CHECK-NEXT:  stlxrb w17, [[NEW]], [x16]
; CHECK-NEXT:  cbnz w17, {{.*}} <atomic_umax+0x10>
define i8 @atomic_umax(ptr %p, i8 %x) {
  %r = atomicrmw umax ptr %p, i8 %x seq_cst
  ret i8 %r
}

; CHECK-LABEL: <cas>:
; CHECK:       ldaxr x9, [x16]
; CHECK-NEXT:  cmp x9, x1
; CHECK-NEXT:  b.ne
; CHECK-NEXT:  stlxr w17, x2, [x16]
; CHECK-NEXT:  cbnz w17,
; CHECK-NEXT:  cset w10, eq
define i1 @cas(ptr %p, i64 %x, i64 %y) {
  %r = cmpxchg ptr %p, i64 %x, i64 %y seq_cst seq_cst
  %ok = extractvalue { i64, i1 } %r, 1
  ret i1 %ok
}

; CHECK-LABEL: <acquire_release>:
; CHECK:       ldar w9, [x16]
; CHECK:       stlr w9, [x16]
define void @acquire_release(ptr %p, ptr %q) {
  %v = load atomic i32, ptr %p acquire, align 4
  store atomic i32 %v, ptr %q release, align 4
  ret void
}

; CHECK-LABEL: <tls>:
; CHECK:       adrp x0,
; CHECK-NEXT:  ldr x1, [x0]
; CHECK-NEXT:  add x0, x0, #0x0
; CHECK-NEXT:  blr x1
; CHECK-NEXT:  mrs x16, TPIDR_EL0
; CHECK-NEXT:  add x0, x16, x0
define ptr @tls() {
  %p = call ptr @llvm.threadlocal.address.p0(ptr @tv)
  ret ptr %p
}

; CHECK-LABEL: <bool_ret>:
; CHECK:       and w0, w0, #0x1
define i1 @bool_ret(i64 %x) {
  %r = trunc i64 %x to i1
  ret i1 %r
}

;; The members of the array are packed on the stack.
; CHECK-LABEL: <packed_args>:
; CHECK:       str s0, [sp]
; CHECK-NEXT:  str s1, [sp, #0x4]
define void @packed_args([2 x float] %x) {
  call void @use_floats(double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, [2 x float] %x)
  ret void
}

;; The end of the last invoke is the end of the code.
; CHECK-LABEL: <noreturn_end>:
; CHECK-NEXT:  stp x29, x30, [sp, #-0x10]!
; CHECK-NEXT:  mov x29, sp
; CHECK-NEXT:  bl
; CHECK-NEXT:  bl
; CHECK-EMPTY:
define void @noreturn_end() personality ptr @__gxx_personality_v0 {
  invoke void @throw() to label %cont unwind label %pad
cont:
  unreachable
pad:
  %lp = landingpad { ptr, i32 } catch ptr null
  invoke void @throw() to label %cont2 unwind label %pad2
cont2:
  unreachable
pad2:
  %lp2 = landingpad { ptr, i32 } catch ptr null
  unreachable
}

declare i32 @__gxx_personality_v0(...)
declare void @throw() noreturn
declare void @use_floats(double, double, double, double, double, double, double, double, [2 x float])
declare void @use(ptr, i64, i64, i64, i64, i64, i64, i64, i64)
