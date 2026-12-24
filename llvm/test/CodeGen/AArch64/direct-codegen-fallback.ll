; RUN: llc -mtriple=aarch64-linux-gnu -O0 -direct-codegen -direct-codegen-report %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=direct-codegen:

@tv = external thread_local global i32

;; The thread pointer is always read from TPIDR_EL0.
; CHECK: direct-codegen: tpidr: thread-local address
define ptr @tpidr() "target-features"="+tpidr-el1" {
  %p = call ptr @llvm.threadlocal.address.p0(ptr @tv)
  ret ptr %p
}

; CHECK: direct-codegen: no_bti: target feature
define void @no_bti() "target-features"="+no-bti-at-return-twice" {
  ret void
}

; CHECK: direct-codegen: bkey: function attribute "sign-return-address-key"="b_key"
define void @bkey() "sign-return-address"="all" "sign-return-address-key"="b_key" {
  ret void
}

; CHECK: direct-codegen: fp128_constant: type fp128
define void @fp128_constant(ptr %p) {
  %r = call fp128 @llvm.floor.f128(fp128 0xL00000000000000003FFF800000000000)
  store fp128 %r, ptr %p
  ret void
}

; CHECK: direct-codegen: rotate128: type i128
define i128 @rotate128(i128 %x) {
  %r = call i128 @llvm.fshl.i128(i128 %x, i128 %x, i128 -1)
  ret i128 %r
}

;; The caller may leave 1024 bytes above sp unprobed.
; CHECK: direct-codegen: probe: stack probe
define void @probe() "probe-stack"="inline-asm" {
  %buf = alloca [3072 x i8]
  ret void
}
