; RUN: llc -mtriple=aarch64-linux-gnu -O0 -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -dr --no-show-raw-insn --no-leading-addr %t.o | FileCheck %s
; RUN: llvm-dwarfdump --eh-frame %t.o | FileCheck %s --check-prefix=FRAME

;; The guard and the array are below the frame record, the other objects above.
; CHECK-LABEL: <ssp>:
; CHECK-NEXT:    paciasp
; CHECK-NEXT:    stp x29, x30, [sp, #-0x20]!
; CHECK-NEXT:    mov x29, sp
; CHECK-NEXT:    sub sp, sp, #0x20
; CHECK-NEXT:    adrp x17,
; CHECK-NEXT:      R_AARCH64_ADR_GOT_PAGE __stack_chk_guard
; CHECK-NEXT:    ldr x17, [x17]
; CHECK-NEXT:      R_AARCH64_LD64_GOT_LO12_NC __stack_chk_guard
; CHECK-NEXT:    ldr x17, [x17]
; CHECK-NEXT:    stur x17, [x29, #-0x8]
; CHECK-NEXT:    mov x9, #0x7
; CHECK-NEXT:    str w9, [x29, #0x10]
; CHECK-NEXT:    sub x0, x29, #0x18
; CHECK-NEXT:    bl
; CHECK:         ldur x17, [x29, #-0x8]
; CHECK-NEXT:    cmp x16, x17
; CHECK-NEXT:    b.eq
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 __stack_chk_fail
; CHECK-NEXT:    mov sp, x29
; CHECK-NEXT:    ldp x29, x30, [sp], #0x20
; CHECK-NEXT:    autiasp
; CHECK-NEXT:    ret

; FRAME:      DW_CFA_advance_loc: 4 to 0x4
; FRAME-NEXT: DW_CFA_AARCH64_negate_ra_state:
; FRAME-NEXT: DW_CFA_advance_loc: 4 to 0x8
; FRAME-NEXT: DW_CFA_def_cfa_offset: +32
; FRAME-NEXT: DW_CFA_offset: W29 -32
; FRAME-NEXT: DW_CFA_offset: W30 -24
; FRAME-NEXT: DW_CFA_advance_loc: 4 to 0xc
; FRAME-NEXT: DW_CFA_def_cfa: W29 +32
; FRAME-NEXT: DW_CFA_advance_loc1: 76 to 0x58
; FRAME-NEXT: DW_CFA_def_cfa: WSP +0
; FRAME-NEXT: DW_CFA_restore: W30
; FRAME-NEXT: DW_CFA_restore: W29
; FRAME-NEXT: DW_CFA_advance_loc: 4 to 0x5c
; FRAME-NEXT: DW_CFA_AARCH64_negate_ra_state:
define i32 @ssp() sspstrong "sign-return-address"="non-leaf" {
  %x = alloca i32
  %buf = alloca [16 x i8]
  store i32 7, ptr %x
  call void @use(ptr %buf)
  %v = load i32, ptr %x
  ret i32 %v
}

;; This function cannot be called indirectly.
; CHECK-LABEL: <local>:
; CHECK-NEXT:    stp x29, x30
define internal void @local() "branch-target-enforcement" {
  ret void
}

; CHECK-LABEL: <addrtaken>:
; CHECK-NEXT:    bti c
define internal void @addrtaken() "branch-target-enforcement" {
  call void @local()
  ret void
}

;; A returns_twice call returns, and the unwinder enters a landing pad, through
;; an indirect jump.
; CHECK-LABEL: <bti>:
; CHECK:         blr
; CHECK-NEXT:    bti j
; CHECK:           R_AARCH64_CALL26 use
; CHECK-NEXT:    b
; CHECK-NEXT:    bti j
define void @bti(ptr %env, ptr %fn) "branch-target-enforcement" personality ptr @__gxx_personality_v0 {
  %r = call i32 %fn(ptr %env) returns_twice
  invoke void @use(ptr @addrtaken) to label %cont unwind label %lpad
cont:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret void
}

;; Strip the signature.
; CHECK-LABEL: <returnaddress>:
; CHECK:         ldr x30, [x29, #0x8]
; CHECK-NEXT:    xpaclri
; CHECK-NEXT:    mov x0, x30
define ptr @returnaddress() "sign-return-address"="all" {
  %ra = call ptr @llvm.returnaddress(i32 0)
  ret ptr %ra
}

declare void @use(ptr)
declare i32 @__gxx_personality_v0(...)
