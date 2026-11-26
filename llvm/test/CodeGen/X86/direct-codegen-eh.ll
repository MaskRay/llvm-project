; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s
; RUN: llvm-dwarfdump --eh-frame %t.o | FileCheck %s --check-prefix=FRAME
; RUN: llvm-readelf -S -s %t.o | FileCheck %s --check-prefix=ELF
; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -filetype=asm %s -o %t.s
; RUN: FileCheck %s --input-file=%t.s --check-prefix=LSDA
; RUN: llvm-mc -triple=x86_64-linux-gnu -mcpu=x86-64 -filetype=obj %t.s -o %t.s.o
; RUN: cmp %t.o %t.s.o

;; An invoke gets a call-site entry pointing at its landing pad, the exception
;; pointer and selector arrive in RAX and RDX, and resume calls _Unwind_Resume.

@_ZTIi = external constant ptr
declare void @may_throw(i32)
declare i32 @__gxx_personality_v0(...)
declare i32 @llvm.eh.typeid.for.p0(ptr)
declare ptr @__cxa_begin_catch(ptr)
declare void @__cxa_end_catch()

define i32 @catcher(i32 %x) uwtable personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw(i32 %x)
          to label %cont unwind label %lpad

cont:
  ret i32 0

lpad:
  %lp = landingpad { ptr, i32 }
          catch ptr @_ZTIi
  %exn = extractvalue { ptr, i32 } %lp, 0
  %sel = extractvalue { ptr, i32 } %lp, 1
  %id = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
  %match = icmp eq i32 %sel, %id
  br i1 %match, label %catch, label %resume

catch:
  %p = call ptr @__cxa_begin_catch(ptr %exn)
  call void @__cxa_end_catch()
  ret i32 1

resume:
  resume { ptr, i32 } %lp
}

;; A landing pad that is only extracted from needs no copy of its own: the
;; extracted values come straight from the exception registers.
define void @cleanup(i32 %x) uwtable personality ptr @__gxx_personality_v0 {
entry:
  %e = alloca ptr
  %s = alloca i32
  invoke void @may_throw(i32 %x)
          to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  %exn = extractvalue { ptr, i32 } %lp, 0
  store ptr %exn, ptr %e
  %sel = extractvalue { ptr, i32 } %lp, 1
  store i32 %sel, ptr %s
  ret void
}

;; Values used in another block are stored at the pad, the pointer first.
define void @cleanup_stored(i32 %x, ptr %e, ptr %s) uwtable personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw(i32 %x)
          to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  %exn = extractvalue { ptr, i32 } %lp, 0
  %sel = extractvalue { ptr, i32 } %lp, 1
  br label %use

use:
  store ptr %exn, ptr %e
  store i32 %sel, ptr %s
  ret void
}

;; Edge code for the PHIs of a landing pad goes in a stub per invoke, which
;; is the landing pad of its call site. Both invokes share an action.
define i32 @lpad_phi(i32 %x) uwtable personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw(i32 %x)
          to label %next unwind label %lpad

next:
  invoke void @may_throw(i32 1)
          to label %cont unwind label %lpad

cont:
  ret i32 0

lpad:
  %v = phi i32 [ 1, %entry ], [ 2, %next ]
  %lp = landingpad { ptr, i32 }
          catch ptr @_ZTIi
  ret i32 %v
}

;; Adjacent call sites that share a landing pad and action are merged, as in
;; the regular pipeline: the two invokes around the nounwind call, then the two
;; calls. The last entry is _Unwind_Resume.
; LSDA-LABEL: {{^}}merged:
; LSDA:       [[B0:.Ltmp[0-9]+]]:
; LSDA-NEXT:    callq may_throw
; LSDA-NEXT:    callq nothrow
; LSDA-NEXT:    movl $1, %edi
; LSDA-NEXT:    callq may_throw
; LSDA-NEXT:  [[E0:.Ltmp[0-9]+]]:
; LSDA-NEXT:    movl $2, %edi
; LSDA-NEXT:  [[B1:.Ltmp[0-9]+]]:
; LSDA-NEXT:    callq may_throw
; LSDA-NEXT:    movl $3, %edi
; LSDA-NEXT:    callq may_throw
; LSDA-NEXT:  [[E1:.Ltmp[0-9]+]]:
; LSDA:       .Lcst_begin{{[0-9]+}}:
; LSDA-NEXT:    .uleb128 [[B0]]-[[FB:.Lfunc_begin[0-9]+]]
; LSDA-NEXT:    .uleb128 [[E0]]-[[B0]]
; LSDA-NEXT:    .uleb128 .Ltmp{{[0-9]+}}-[[FB]]
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .uleb128 [[B1]]-[[FB]]
; LSDA-NEXT:    .uleb128 [[E1]]-[[B1]]
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .uleb128 [[B2:.Ltmp[0-9]+]]-[[FB]]
; LSDA-NEXT:    .uleb128 .Ltmp{{[0-9]+}}-[[B2]]
; LSDA-NEXT:    .uleb128 .Ltmp{{[0-9]+}}-[[FB]]
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .uleb128 [[B3:.Ltmp[0-9]+]]-[[FB]]
; LSDA-NEXT:    .uleb128 .Ltmp{{[0-9]+}}-[[B3]]
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:  .Lcst_end

declare void @nothrow() nounwind

define void @merged() uwtable personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw(i32 0)
          to label %a unwind label %lpad

a:
  call void @nothrow()
  invoke void @may_throw(i32 1)
          to label %b unwind label %lpad

b:
  call void @may_throw(i32 2)
  call void @may_throw(i32 3)
  invoke void @may_throw(i32 4)
          to label %c unwind label %lpad

c:
  ret void

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  resume { ptr, i32 } %lp
}

;; Filter clauses, the Rust personality and !guid, as in rustc output. The
;; filter table follows the type infos. Action -1 is the empty filter at its
;; start.
; LSDA-LABEL: {{^}}filter_empty:
; LSDA:         .asciz "\177"
; LSDA:       .Lttbase{{[0-9]+}}:
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .p2align 2

@ti = external constant ptr
@ti2 = external constant ptr
declare i32 @rust_eh_personality(...)

define void @filter_empty() uwtable personality ptr @rust_eh_personality !guid !0 {
  invoke void @may_throw(i32 0) to label %ok unwind label %lp
ok:
  ret void
lp:
  %x = landingpad { ptr, i32 } filter [0 x ptr] zeroinitializer
  call void @may_throw(i32 1)
  unreachable
}

;; The filter table is {ti, ti2}, {ti}, shared as in the regular pipeline:
;; {ti2} (-2) and {} (-3) reuse the tail of the first list.
; LSDA-LABEL: {{^}}filter_mixed:
; LSDA:         .asciz "\177\001\000\000\001\001~\001}\000\003\001|"
; LSDA:         .long 0
; LSDA:         .long .Lti2.DW.stub-
; LSDA:         .long .Lti.DW.stub-
; LSDA:       .Lttbase{{[0-9]+}}:
; LSDA-NEXT:    .byte 1
; LSDA-NEXT:    .byte 2
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .byte 1
; LSDA-NEXT:    .byte 0
; LSDA-NEXT:    .p2align 2

define void @filter_mixed() uwtable personality ptr @rust_eh_personality {
  invoke void @may_throw(i32 0) to label %b unwind label %lp1
b:
  invoke void @may_throw(i32 1) to label %c unwind label %lp2
c:
  invoke void @may_throw(i32 2) to label %ok unwind label %lp3
ok:
  ret void
lp1:
  %x = landingpad { ptr, i32 } cleanup filter [2 x ptr] [ptr @ti, ptr @ti2]
  resume { ptr, i32 } %x
lp2:
  %y = landingpad { ptr, i32 } catch ptr @ti filter [1 x ptr] [ptr @ti2] filter [0 x ptr] zeroinitializer
  resume { ptr, i32 } %y
lp3:
  %z = landingpad { ptr, i32 } catch ptr null filter [1 x ptr] [ptr @ti]
  resume { ptr, i32 } %z
}

!0 = !{i64 1234}

; CHECK-LABEL: <catcher>:
; CHECK:         callq
; CHECK-NEXT:      R_X86_64_PLT32 may_throw-0x4
; CHECK:         movq %rax, -0x{{[0-9a-f]+}}(%rbp)
; CHECK-NEXT:    movq %rdx, -0x{{[0-9a-f]+}}(%rbp)
;; The type id of the only catch clause is 1.
; CHECK:         movl $0x1, %[[ID:.*]]
; CHECK-NEXT:    cmpl %[[ID]], %{{.*}}
; CHECK:           R_X86_64_PLT32 __cxa_begin_catch-0x4
;; As in the regular pipeline, no trap follows the noreturn _Unwind_Resume.
; CHECK:           R_X86_64_PLT32 _Unwind_Resume-0x4
; CHECK-NOT:     ud2

; CHECK-LABEL: <cleanup>:
; CHECK:         R_X86_64_PLT32 may_throw-0x4
; CHECK:         retq
; CHECK-NEXT:    movq %rax, -0x{{[0-9a-f]+}}(%rbp)
; CHECK-NEXT:    movl %edx, -0x{{[0-9a-f]+}}(%rbp)

; CHECK-LABEL: <cleanup_stored>:
; CHECK:         retq
; CHECK-NEXT:    movq %rax, -0x{{[0-9a-f]+}}(%rbp)
; CHECK-NEXT:    mov{{[lq]}} %{{[er]}}dx, -0x{{[0-9a-f]+}}(%rbp)

; CHECK-LABEL: <lpad_phi>:
; CHECK:           R_X86_64_PLT32 may_throw-0x4
; CHECK-NEXT:    jmp 0x[[#%x,NEXT:]]
; CHECK-NEXT:    movq $0x1, -0x8(%rbp)
; CHECK-NEXT:    jmp 0x[[#%x,LPAD:]]
; CHECK-NEXT:    [[#NEXT]]: movl $0x1, %edi
; CHECK:           R_X86_64_PLT32 may_throw-0x4
; CHECK-NEXT:    jmp
; CHECK-NEXT:    movq $0x2, -0x8(%rbp)
; CHECK-NEXT:    jmp 0x[[#LPAD]]
; CHECK:         [[#LPAD]]: movl -0x8(%rbp), %eax

; FRAME: Augmentation:          "zPLR"
; FRAME: Personality Address:
; FRAME: LSDA Address:

; ELF: .gcc_except_table
; ELF: DW.ref.__gxx_personality_v0
