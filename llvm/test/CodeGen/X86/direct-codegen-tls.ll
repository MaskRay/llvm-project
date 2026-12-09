; RUN: split-file %s %t
; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort %t/pie.ll -o - | FileCheck %s --check-prefix=PIE
; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort %t/pic.ll -o - | FileCheck %s --check-prefix=PIC
; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort %t/noplt.ll -o - | FileCheck %s --check-prefix=NOPLT
; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-report -enable-tlsdesc %t/pic.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESC

;; llvm.threadlocal.address takes the sequences of the regular pipeline, which
;; the linker relaxes.

; PIE-LABEL: f:
; PIE:         movq %fs:0, %rax
; PIE-NEXT:    leaq loc@TPOFF(%rax), %rax
; PIE-NEXT:    movq %fs:0, %r10
; PIE-NEXT:    addq ext@GOTTPOFF(%rip), %r10

; PIC-LABEL: f:
; PIC:         data16
; PIC-NEXT:    leaq loc@TLSGD(%rip), %rdi
; PIC-NEXT:    data16
; PIC-NEXT:    data16
; PIC-NEXT:    rex64
; PIC-NEXT:    callq __tls_get_addr{{$}}
; PIC-NEXT:    movq %rax, -8(%rbp)
; PIC-NEXT:    data16
; PIC-NEXT:    leaq ext@TLSGD(%rip), %rdi
; PIC:           callq __tls_get_addr{{$}}
; PIC-NEXT:    movq %fs:0, %r10
; PIC-NEXT:    addq ie@GOTTPOFF(%rip), %r10

;; A direct reference under an exec model, as MemorySanitizer makes, takes the
;; same sequence.
; PIC-LABEL: direct:
; PIC:         movq %fs:0, %rax
; PIC-NEXT:    addq ie@GOTTPOFF(%rip), %rax
; PIC-NEXT:    leaq 8(%rax), %rax
; PIC-NEXT:    movq $0, (%rax)

; NOPLT-LABEL: f:
; NOPLT:         data16
; NOPLT-NEXT:    leaq ext@TLSGD(%rip), %rdi
; NOPLT-NEXT:    data16
; NOPLT-NEXT:    rex64
; NOPLT-NEXT:    callq *__tls_get_addr@GOTPCREL(%rip)

; DESC: direct-codegen: f: thread-local address
; DESC: direct-codegen: direct: global reference

;--- pie.ll
@loc = dso_local thread_local global i64 0
@ext = external thread_local global i64

define i64 @f() {
  %a = call ptr @llvm.threadlocal.address.p0(ptr @loc)
  %b = call ptr @llvm.threadlocal.address.p0(ptr @ext)
  %x = load i64, ptr %a
  %y = load i64, ptr %b
  %s = add i64 %x, %y
  ret i64 %s
}

!llvm.module.flags = !{!0}
!0 = !{i32 8, !"PIE Level", i32 2}

;--- pic.ll
@loc = dso_local thread_local global i64 0
@ext = external thread_local global i64
@ie = external thread_local(initialexec) global i64

define i64 @f() {
  %a = call ptr @llvm.threadlocal.address.p0(ptr @loc)
  %b = call ptr @llvm.threadlocal.address.p0(ptr @ext)
  %c = call ptr @llvm.threadlocal.address.p0(ptr @ie)
  %x = load i64, ptr %a
  %y = load i64, ptr %b
  %z = load i64, ptr %c
  %s = add i64 %x, %y
  %t = add i64 %s, %z
  ret i64 %t
}

define void @direct() {
  store i64 0, ptr getelementptr (i8, ptr @ie, i64 8)
  ret void
}

;--- noplt.ll
@ext = external thread_local global i64

define i64 @f() {
  %b = call ptr @llvm.threadlocal.address.p0(ptr @ext)
  %y = load i64, ptr %b
  ret i64 %y
}

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"RtLibUseGOT", i32 1}
