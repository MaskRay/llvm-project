; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj a.ll -o a.o 2>&1 | FileCheck %s
; RUN: llvm-objdump -d -r --no-show-raw-insn a.o | FileCheck %s --check-prefix=CODE

;; Each function needs something the skipped passes would do, so it takes the
;; regular pipeline.

; CHECK: direct-codegen: as256: address space
; CHECK: direct-codegen: large: global reference
; CHECK: direct-codegen: absolute: global reference
; CHECK: direct-codegen: trapfunc: call attribute "trap-func-name"="mytrap"
; CHECK: direct-codegen: retpoline: target feature
; CHECK: direct-codegen: sls: target feature
; CHECK: direct-codegen: reserved: target feature
; CHECK: direct-codegen: deadlabel: address-taken block
; CHECK: direct-codegen: extract_first: extractvalue
; CHECK: direct-codegen: call_vec: call return type <2 x i64>
; CHECK: direct-codegen: ret_vec: return type
; CHECK: direct-codegen: ret_const_agg: aggregate return value
; CHECK: direct-codegen: store_const_agg: aggregate store value
; CHECK: direct-codegen: fastcall: call kind
; CHECK: direct-codegen: inreg_callee: call attribute inreg
; CHECK: direct-codegen: vec_arg: call argument type <2 x i32>
; CHECK: direct-codegen: ovf128: overflow intrinsic type
; CHECK: direct-codegen: ctpop: intrinsic llvm.ctpop
; CHECK: direct-codegen: returnaddress: intrinsic llvm.returnaddress
; CHECK: direct-codegen: fence: fence
; CHECK: direct-codegen: atomic_load: load{{$}}
; CHECK: direct-codegen: atomic_store: store
; CHECK: direct-codegen: trunc24: cast type
; CHECK: direct-codegen: sitofp128: cast type
; CHECK: direct-codegen: uitofp64: uitofp i64
; CHECK: direct-codegen: fptoui64: fptoui i64
; CHECK: direct-codegen: frem: fp operator
; CHECK: direct-codegen: fcmp_true: fcmp predicate
; CHECK: direct-codegen: select128: select
; CHECK: direct-codegen: gep_stride: gep stride
; CHECK: direct-codegen: null_gep: constant expression
; CHECK: direct-codegen: const_add32: constant
; CHECK: direct-codegen: byval_align: byval argument
; CHECK: direct-codegen: call_bigbyval: byval call argument
; CHECK: direct-codegen: fastcc_fn: function kind
; CHECK: direct-codegen: nest: function attribute nest
; CHECK: direct-codegen: fn_md: function metadata
; CHECK: direct-codegen: inst_md: instruction metadata
; CHECK: direct-codegen: kcfi_md: function metadata
; CHECK: direct-codegen: load_far: memory offset
; CHECK: direct-codegen: pers: personality
; CHECK: direct-codegen: shl128: i128 operator
; CHECK: direct-codegen: musttail: call kind
; CHECK: direct-codegen: block_alloca_align: dynamic or over-aligned alloca

; CODE-LABEL: <as256>:
; CODE:         movl %gs:0x0, %eax
; CODE-LABEL: <retpoline>:
; CODE:         R_X86_64_PLT32 __llvm_retpoline_r11-0x4

;--- a.ll
target triple = "x86_64-linux-gnu"

@far = global i32 0, code_model "large"
@abs = external hidden global i8, !absolute_symbol !0
@label = global ptr blockaddress(@deadlabel, %dead)

define i32 @as256() {
  %v = load i32, ptr addrspace(256) null
  ret i32 %v
}

define i32 @large() {
  %v = load i32, ptr @far
  ret i32 %v
}

define ptr @absolute() {
  ret ptr @abs
}

define void @trapfunc() {
  call void @llvm.trap() #0
  unreachable
}

define void @retpoline(ptr %f) "target-features"="+retpoline-indirect-calls" {
  call void %f()
  ret void
}

define void @sls() "target-features"="+harden-sls-ret" {
  ret void
}

define i32 @reserved(i32 %a) "target-features"="+reserve-r10" {
  ret i32 %a
}

define void @deadlabel() {
  ret void
dead:
  ret void
}

declare void @llvm.trap()
declare void @may_throw()
declare i32 @__gxx_personality_v0(...)

;; %use is laid out before the landing pad it extracts from.
define void @extract_first(ptr %p) uwtable personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw()
          to label %done unwind label %lpad

use:
  %exn = extractvalue { ptr, i32 } %lp, 0
  store ptr %exn, ptr %p
  br label %done

done:
  ret void

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  br label %use
}

declare <2 x i64> @vec()
declare fastcc void @fast()
declare void @inreg(i32 inreg)
declare void @take_vec(<2 x i32>)
declare void @bigbyval(ptr byval([1024 x i8]))

define void @call_vec() {
  %x = call <2 x i64> @vec()
  ret void
}

define <2 x i64> @ret_vec() {
  ret <2 x i64> zeroinitializer
}

define { i64, i64 } @ret_const_agg() {
  ret { i64, i64 } { i64 1, i64 2 }
}

define void @store_const_agg(ptr %p) {
  store { i64, i64 } { i64 1, i64 2 }, ptr %p
  ret void
}

define void @fastcall() {
  call fastcc void @fast()
  ret void
}

define void @inreg_callee() {
  call void @inreg(i32 1)
  ret void
}

define void @vec_arg() {
  call void @take_vec(<2 x i32> zeroinitializer)
  ret void
}

define i1 @ovf128(i128 %a, i128 %b) {
  %r = call { i128, i1 } @llvm.uadd.with.overflow.i128(i128 %a, i128 %b)
  %f = extractvalue { i128, i1 } %r, 1
  ret i1 %f
}

define i32 @ctpop(i32 %x) {
  %r = call i32 @llvm.ctpop.i32(i32 %x)
  ret i32 %r
}

;; Without a frame pointer.
define ptr @returnaddress() {
  %ra = call ptr @llvm.returnaddress(i32 0)
  ret ptr %ra
}

define void @fence() {
  fence seq_cst
  ret void
}

define i32 @atomic_load(ptr %p) {
  %v = load atomic i32, ptr %p seq_cst, align 4
  ret i32 %v
}

define void @atomic_store(ptr %p) {
  store atomic i32 0, ptr %p seq_cst, align 4
  ret void
}

define i24 @trunc24(i32 %x) {
  %t = trunc i32 %x to i24
  ret i24 %t
}

define double @sitofp128(i128 %a) {
  %r = sitofp i128 %a to double
  ret double %r
}

define double @uitofp64(i64 %a) {
  %r = uitofp i64 %a to double
  ret double %r
}

define i64 @fptoui64(double %a) {
  %r = fptoui double %a to i64
  ret i64 %r
}

define double @frem(double %a, double %b) {
  %r = frem double %a, %b
  ret double %r
}

define i1 @fcmp_true(double %a, double %b) {
  %c = fcmp true double %a, %b
  ret i1 %c
}

define i64 @select128(i1 %c, i128 %a, i128 %b) {
  %s = select i1 %c, i128 %a, i128 %b
  %t = trunc i128 %s to i64
  ret i64 %t
}

;; 2^63 is a power of two, but not a scale factor.
define i64 @gep_stride(ptr %p, i64 %i) {
  %g = getelementptr [1152921504606846976 x i64], ptr %p, i64 %i
  %v = load i64, ptr %g
  ret i64 %v
}

define ptr @null_gep() {
  ret ptr getelementptr (i8, ptr null, i64 8)
}

define i32 @const_add32() {
  ret i32 add (i32 ptrtoint (ptr @label to i32), i32 1)
}

define void @byval_align(ptr byval(i64) align 32 %p) {
  ret void
}

define void @call_bigbyval(ptr %p) {
  call void @bigbyval(ptr byval([1024 x i8]) %p)
  ret void
}

define fastcc void @fastcc_fn() {
  ret void
}

define void @nest(ptr nest %p) {
  ret void
}

define void @fn_md() !pcsections !1 {
  ret void
}

define i32 @inst_md(ptr %p) {
  %v = load i32, ptr %p, !pcsections !1
  ret i32 %v
}

define void @kcfi_md() !kcfi_type !2 {
  ret void
}

;; The second element is beyond a 32-bit displacement.
define i64 @load_far(ptr %p) {
  %q = getelementptr i8, ptr %p, i64 2147483640
  %v = load { i64, i64 }, ptr %q
  %e = extractvalue { i64, i64 } %v, 1
  ret i64 %e
}

define void @pers() personality ptr @label {
  ret void
}

define i128 @shl128(i128 %a, i128 %b) {
  %s = shl i128 %a, %b
  ret i128 %s
}

declare i32 @callee(i32)

define i32 @musttail(i32 %x) {
  %r = musttail call i32 @callee(i32 %x)
  ret i32 %r
}

;; -4294967296 does not fit the immediate of the and that aligns rsp.
define ptr @block_alloca_align(i1 %c) "frame-pointer"="all" {
  br i1 %c, label %a, label %b
a:
  %p = alloca i8, align 4294967296
  ret ptr %p
b:
  ret ptr null
}

attributes #0 = { "trap-func-name"="mytrap" }
!0 = !{i64 0, i64 4294967296}
!1 = !{!"foo"}
!2 = !{i32 12345678}

;--- b.ll
;; The regular pipeline diagnoses calls to "dontcall-error" functions.
; RUN: not llc -O0 -direct-codegen -filetype=obj b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=DONTCALL

; DONTCALL: error: call to bad marked "dontcall-error": nope

target triple = "x86_64-linux-gnu"

declare void @bad() "dontcall-error"="nope"

define void @f() {
  call void @bad()
  ret void
}

;--- c.ll
;; A target feature from -mattr counts like the attribute.
; RUN: llc -O0 -direct-codegen -direct-codegen-report -mattr=+harden-sls-ret -filetype=obj c.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=MATTR
; MATTR: direct-codegen: f: target feature

;; Options that change skipped passes for every function.
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -x86-indirect-branch-tracking 2>&1 | FileCheck %s --check-prefix=OPT
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -x86-speculative-load-hardening 2>&1 | FileCheck %s --check-prefix=OPT
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -x86-seses-enable-without-lvi-cfi 2>&1 | FileCheck %s --check-prefix=OPT
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -enable-fs-discriminator 2>&1 | FileCheck %s --check-prefix=OPT
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -x86-align-branch-boundary=32 -x86-align-branch=jcc 2>&1 | FileCheck %s --check-prefix=ALIGN
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -function-splitting=all 2>&1 | FileCheck %s --check-prefix=TARGET
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null -pass-remarks=. 2>&1 | FileCheck %s --check-prefix=REMARKS
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj -mtriple=x86_64_lfi-linux-gnu c.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=LFI

; OPT: direct-codegen: module not supported: codegen option
; TARGET: direct-codegen: module not supported: target option
; REMARKS: direct-codegen: module not supported: remarks
; ALIGN: direct-codegen: module not supported: branch alignment padding
; LFI: direct-codegen: f: target{{$}}

;; -direct-codegen-abort turns a fallback into an error.
; RUN: not llc -O0 -direct-codegen -direct-codegen-abort -mattr=+harden-sls-ret -filetype=obj c.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=ABORT
; ABORT: direct-codegen: f: target feature
; ABORT: LLVM ERROR: direct code generation failed

target triple = "x86_64-linux-gnu"

define i32 @f(i32 %a) {
  ret i32 %a
}

;--- d.ll
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj d.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FLAG
; FLAG: direct-codegen: module not supported: module flag

target triple = "x86_64-linux-gnu"

define void @f() {
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"unknown-flag", i32 1}

;--- e.ll
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj e.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=PROBE
; PROBE: direct-codegen: module not supported: pseudo probes

target triple = "x86_64-linux-gnu"

define void @f() {
  ret void
}

!llvm.pseudo_probe_desc = !{!0}
!0 = !{i64 1, i64 2, !"f"}

;--- f.ll
;; The stack protector guard is only known for glibc and musl.
; RUN: llc -O0 -direct-codegen -direct-codegen-report -filetype=obj f.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUARD
; GUARD: direct-codegen: f: stack protector guard

target triple = "x86_64-unknown-freebsd"

declare void @use(ptr)

define void @f() sspstrong {
  %buf = alloca [16 x i8]
  call void @use(ptr %buf)
  ret void
}
