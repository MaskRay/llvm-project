; RUN: llc -mtriple=x86_64-linux-gnu -O0 -relocation-model=pic -asm-verbose=0 -direct-codegen -direct-codegen-abort < %s | FileCheck %s

@_ZTIi = external constant ptr

;; Neighboring calls with the same landing pad share a call site, also across a
;; call that cannot throw. So do calls outside an invoke, which have no landing
;; pad.
; CHECK-LABEL: {{^}}merged:
; CHECK:       [[BEGIN:.Lfunc_begin[0-9]+]]:
; CHECK:       [[A:.Ltmp[0-9]+]]:
; CHECK-NEXT:    callq may_throw
; CHECK:         callq nothrow
; CHECK:         callq may_throw
; CHECK-NEXT:  [[B:.Ltmp[0-9]+]]:
; CHECK:         callq may_throw
; CHECK:         callq may_throw
; CHECK:       [[C:.Ltmp[0-9]+]]:
; CHECK-NEXT:    callq may_throw
; CHECK-NEXT:  [[D:.Ltmp[0-9]+]]:
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    .cfi_def_cfa %rsp, 8
; CHECK-NEXT:    retq
; CHECK-NEXT:    .cfi_def_cfa %rbp, 16
; CHECK-NEXT:  [[PAD:.Ltmp[0-9]+]]:
; CHECK:       .Lcst_begin0:
; CHECK-NEXT:    .uleb128 [[A]]-[[BEGIN]]
; CHECK-NEXT:    .uleb128 [[B]]-[[A]]
; CHECK-NEXT:    .uleb128 [[PAD]]-[[BEGIN]]
; CHECK-NEXT:    .byte 0
; CHECK-NEXT:    .uleb128 [[B]]-[[BEGIN]]
; CHECK-NEXT:    .uleb128 [[C]]-[[B]]
; CHECK-NEXT:    .byte 0
; CHECK-NEXT:    .byte 0
; CHECK-NEXT:    .uleb128 [[C]]-[[BEGIN]]
; CHECK-NEXT:    .uleb128 [[D]]-[[C]]
; CHECK-NEXT:    .uleb128 [[PAD]]-[[BEGIN]]
; CHECK-NEXT:    .byte 0
; CHECK-NEXT:  .Lcst_end0:
define void @merged() personality ptr @__gxx_personality_v0 {
  invoke void @may_throw(i32 0) to label %a unwind label %lpad
a:
  call void @nothrow()
  invoke void @may_throw(i32 1) to label %b unwind label %lpad
b:
  call void @may_throw(i32 2)
  call void @may_throw(i32 3)
  invoke void @may_throw(i32 4) to label %c unwind label %lpad
c:
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret void
}

;; The selector arrives in %edx and is compared with the type id.
; CHECK-LABEL: {{^}}catch:
; CHECK:         movl $1, [[ID:%[a-z0-9]+]]
; CHECK-NEXT:    cmpl [[ID]], %edx
; CHECK:       .Lcst_end1:
; CHECK-NEXT:    .byte 127
; CHECK-NEXT:    .byte 0
; CHECK-NEXT:    .byte 1
; CHECK-NEXT:    .byte 125
; CHECK-NEXT:    .p2align 2
; CHECK-NEXT:  .Ltmp{{[0-9]+}}:
; CHECK-NEXT:    .long .L_ZTIi.DW.stub-
; CHECK-NEXT:  .Lttbase0:
; CHECK-NEXT:    .byte 1
; CHECK-NEXT:    .byte 0
define i32 @catch(i32 %x) personality ptr @__gxx_personality_v0 {
  invoke void @may_throw(i32 %x) to label %cont unwind label %lpad
cont:
  ret i32 0
lpad:
  %lp = landingpad { ptr, i32 } catch ptr @_ZTIi filter [1 x ptr] [ptr @_ZTIi]
  %sel = extractvalue { ptr, i32 } %lp, 1
  %id = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
  %match = icmp eq i32 %sel, %id
  %r = zext i1 %match to i32
  ret i32 %r
}

declare i32 @__gxx_personality_v0(...)
declare void @may_throw(i32)
declare void @nothrow() nounwind
