; RUN: llc -mtriple=x86_64-linux-gnu -O0 -direct-codegen -direct-codegen-report %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=direct-codegen:

; CHECK: direct-codegen: segment: address space
define i32 @segment() {
  %v = load i32, ptr addrspace(257) null
  ret i32 %v
}

; CHECK: direct-codegen: byval_align: call argument alignment
define void @byval_align(ptr %p) {
  call void @use(ptr byval([64 x i8]) align 32 %p)
  ret void
}

; CHECK: direct-codegen: wide_constant: constant expression
define void @wide_constant(ptr %p) {
  store i128 ptrtoint (ptr @use to i128), ptr %p
  ret void
}

;; Operands after the first failure are not lowered.
; CHECK: direct-codegen: fp80: type x86_fp80
define i1 @fp80() {
  %c = fcmp oeq x86_fp80 0xK3FFF8000000000000000, 0xK3FFF8000000000000001
  ret i1 %c
}

;; The declaration decides how the argument is passed.
; CHECK: direct-codegen: callee_attr: callee attribute
define void @callee_attr(i8 %x) {
  call void @use8(i8 %x)
  ret void
}

;; The landing pad would have to free the stack argument.
; CHECK: direct-codegen: dynamic_invoke: stack arguments of an invoke after a dynamic alloca
define void @dynamic_invoke(i64 %n) personality ptr @__gxx_personality_v0 {
  %p = alloca i8, i64 %n
  invoke void @seven(ptr %p, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7) to label %cont unwind label %pad
cont:
  ret void
pad:
  %l = landingpad { ptr, i32 } cleanup
  ret void
}

; CHECK: direct-codegen: asm_flag: inline asm constraint
define i32 @asm_flag() {
  %r = call i32 asm "testl %eax, %eax", "={@ccz}"()
  ret i32 %r
}

;; The frame pointer cannot be saved in the frame.
; CHECK: direct-codegen: asm_rbp: inline asm register
define void @asm_rbp() {
  call void asm sideeffect "nop", "~{rbp}"()
  ret void
}

;; The guard would not protect the other objects from an overflow of %a.
; CHECK: direct-codegen: guarded_align: over-aligned alloca
define void @guarded_align() sspreq {
  %a = alloca [64 x i8], align 64
  ret void
}

;; The regular pipeline needs no library here.
; CHECK: direct-codegen: floor_constant: rounding of a constant
define double @floor_constant() {
  %r = call double @llvm.floor.f64(double 2.5)
  ret double %r
}

; CHECK: direct-codegen: odd_arith: type i24
define i24 @odd_arith(i24 %x) {
  %r = add i24 %x, 1
  ret i24 %r
}

; CHECK: direct-codegen: bigframe: stack probe
define void @bigframe() "probe-stack"="inline-asm" {
  %buf = alloca [4096 x i8]
  ret void
}

declare void @use(ptr byval([64 x i8]) align 32)
declare void @use8(i8 signext)
declare void @seven(ptr, i64, i64, i64, i64, i64, i64)
declare i32 @__gxx_personality_v0(...)
