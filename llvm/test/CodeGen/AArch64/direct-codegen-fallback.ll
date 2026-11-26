; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+sve,+sme a.ll -o /dev/null 2>&1 | FileCheck %s
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+strict-align b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEATURE
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+harden-sls-retbr b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEATURE
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+fix-cortex-a53-835769 b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEATURE
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+call-saved-x9 b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEATURE
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj -mattr=+reserve-x9 b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FEATURE
; RUN: llc -O0 -mtriple=aarch64_be-linux-gnu -direct-codegen -direct-codegen-report -filetype=obj b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET
; RUN: llc -O0 -mtriple=aarch64-linux-gnu_ilp32 -direct-codegen -direct-codegen-report -filetype=obj b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET
; RUN: llc -O0 -mtriple=aarch64-linux-gnu -code-model=large -direct-codegen -direct-codegen-report -filetype=obj b.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET
; RUN: llc -O0 -mtriple=aarch64-linux-android -direct-codegen -direct-codegen-report -filetype=obj c.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUARD

;; Functions that need something the direct code generator does not implement
;; are left to the regular pipeline, and so is everything under a subtarget
;; whose passes would rewrite the code.

; CHECK-NOT:  direct-codegen:
; CHECK:      direct-codegen: byval: argument attribute
; CHECK-NEXT: direct-codegen: tls: global reference
; CHECK-NEXT: direct-codegen: quad: argument type fp128
; CHECK-NEXT: direct-codegen: mte: function attribute sanitize_memtag
; CHECK-NEXT: direct-codegen: pauthlr: function attribute "branch-protection-pauth-lr"
; CHECK-NEXT: direct-codegen: smecall: callee attribute
; CHECK-NEXT: direct-codegen: scalable: vector gep
; CHECK-NEXT: direct-codegen: faroff: global reference
; CHECK-NEXT: direct-codegen: addrspace: address space
; CHECK-NEXT: direct-codegen: gepoff: gep offset
; CHECK-NEXT: direct-codegen: slotoff: offset
; CHECK-NEXT: direct-codegen: framesize: frame size
; CHECK-NEXT: direct-codegen: fcmptrue: fcmp predicate
; CHECK-NEXT: direct-codegen: atomicload: load{{$}}
; CHECK-NEXT: direct-codegen: aggconst: aggregate store value
; CHECK-NEXT: direct-codegen: atomicstore: store
; CHECK-NEXT: direct-codegen: frem: fp operator
; CHECK-NEXT: direct-codegen: addrcast: cast type
; CHECK-NEXT: direct-codegen: fp128arg: call argument type fp128
; CHECK-NEXT: direct-codegen: byvalarg: byval call argument
; CHECK-NEXT: direct-codegen: ctpop: intrinsic llvm.ctpop
; CHECK-NEXT: direct-codegen: calleraddress: intrinsic llvm.returnaddress
; CHECK-NOT:  direct-codegen:

; FEATURE: direct-codegen: ok: target feature
; TARGET:  direct-codegen: ok: target
; GUARD:   direct-codegen: ssp: stack protector guard

;--- a.ll
%struct.S = type { i64, i64, i64 }
@t = thread_local global i32 0

define i64 @byval(ptr byval(%struct.S) %p) {
  %v = load i64, ptr %p
  ret i64 %v
}

define i32 @tls() {
  %v = load i32, ptr @t
  ret i32 %v
}

define fp128 @quad(fp128 %a, fp128 %b) {
  %r = fadd fp128 %a, %b
  ret fp128 %r
}

define void @mte() sanitize_memtag {
  ret void
}

define void @pauthlr() "sign-return-address"="all" "branch-protection-pauth-lr" {
  ret void
}

;; The attribute may be on the declaration only.
declare void @streaming() "aarch64_pstate_sm_enabled"
define void @smecall() {
  call void @streaming()
  ret void
}

define i32 @scalable(ptr %p) {
  %g = getelementptr <vscale x 4 x i32>, ptr %p, i64 1
  %v = load i32, ptr %g
  ret i32 %v
}

@ext4 = external global [4 x i8]
@as1 = addrspace(1) global i32 0
declare void @use(ptr)
declare void @takeq(fp128)
declare void @takes(ptr byval(%struct.S))

define i8 @faroff() {
  %v = load i8, ptr getelementptr (i8, ptr @ext4, i64 16777216)
  ret i8 %v
}

define i32 @addrspace() {
  %v = load i32, ptr addrspace(1) @as1
  ret i32 %v
}

define i8 @gepoff() {
  %a = alloca [10000000 x i8]
  %g = getelementptr i8, ptr %a, i64 9000000
  %v = load i8, ptr %g
  ret i8 %v
}

define void @slotoff() {
  %a = alloca [20000000 x i8]
  %b = alloca i8
  store i8 0, ptr %b
  ret void
}

define void @framesize() {
  %a = alloca [20000000 x i8]
  call void @use(ptr %a)
  ret void
}

define i1 @fcmptrue(double %a) {
  %c = fcmp true double %a, %a
  ret i1 %c
}

define i32 @atomicload(ptr %p) {
  %v = load atomic i32, ptr %p seq_cst, align 4
  ret i32 %v
}

define void @aggconst(ptr %p) {
  store { i64, i64 } { i64 1, i64 2 }, ptr %p
  ret void
}

define void @atomicstore(ptr %p) {
  store atomic i32 1, ptr %p seq_cst, align 4
  ret void
}

define double @frem(double %a, double %b) {
  %r = frem double %a, %b
  ret double %r
}

define void @addrcast(ptr %p, ptr %q) {
  %c = addrspacecast ptr %p to ptr addrspace(1)
  store ptr addrspace(1) %c, ptr %q
  ret void
}

define void @fp128arg() {
  call void @takeq(fp128 0xL0)
  ret void
}

define void @byvalarg(ptr %p) {
  call void @takes(ptr byval(%struct.S) %p)
  ret void
}

define i32 @ctpop(i32 %a) {
  %r = call i32 @llvm.ctpop.i32(i32 %a)
  ret i32 %r
}

define ptr @calleraddress() {
  %ra = call ptr @llvm.returnaddress(i32 1)
  ret ptr %ra
}

;--- b.ll
define void @ok() {
  ret void
}

;--- c.ll
;; Android keeps the guard in a TLS slot.
define void @ssp() sspstrong {
  %a = alloca [16 x i8]
  call void @use(ptr %a)
  ret void
}
declare void @use(ptr)
