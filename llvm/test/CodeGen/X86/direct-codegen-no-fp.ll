; RUN: llc -O0 -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s
; RUN: llvm-dwarfdump --eh-frame %t.o | FileCheck %s --check-prefix=CFI
; RUN: llvm-dwarfdump --verify %t.o
; RUN: llvm-dwarfdump --debug-info %t.o | FileCheck %s --check-prefix=DBG
; RUN: opt -strip-debug %s | llc -O0 -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj -o %t.s.o
; RUN: llvm-objcopy -O binary --only-section=.text %t.o %t.text
; RUN: llvm-objcopy -O binary --only-section=.text %t.s.o %t.s.text
; RUN: cmp %t.text %t.s.text
; RUN: opt -strip-debug %s | llc -O0 -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=asm -o %t.s
; RUN: FileCheck %s --input-file=%t.s --check-prefix=ASM
; RUN: llvm-mc -triple=x86_64-linux-gnu -mcpu=x86-64 -filetype=obj %t.s -o %t.mc.o
; RUN: cmp %t.s.o %t.mc.o

;; Unless "frame-pointer" is "all" or "non-leaf", rsp is the frame register:
;; frame objects are allocated upwards from rsp, and the prologue and each
;; return adjust rsp so that it is 16-byte aligned at calls.

;; A function without frame objects or calls has no frame code.
; CHECK-LABEL: <leaf>:
; CHECK-NEXT:    addl $0x1, %edi
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    retq
; ASM-LABEL: leaf:
; ASM-NEXT:      .cfi_startproc
; ASM-NEXT:      addl $1, %edi
; ASM-NEXT:      movq %rdi, %rax
; ASM-NEXT:      retq
define i32 @leaf(i32 %x) {
  %r = add i32 %x, 1
  ret i32 %r
}

declare void @ext()
declare void @use(ptr)
declare i32 @seven(i32, i32, i32, i32, i32, i32, i32)

;; A call without frame objects only aligns the stack.
; CHECK-LABEL: <callonly>:
; CHECK-NEXT:    subq $0x8, %rsp
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:    addq $0x8, %rsp
; CHECK-NEXT:    retq
; ASM-LABEL: callonly:
; ASM-NEXT:      .cfi_startproc
; ASM-NEXT:      subq $8, %rsp
; ASM-NEXT:      .cfi_def_cfa_offset 16
; ASM-NEXT:      callq ext
; ASM-NEXT:      addq $8, %rsp
; ASM-NEXT:      .cfi_def_cfa_offset 8
; ASM-NEXT:      retq
define void @callonly() "frame-pointer"="none" {
  call void @ext()
  ret void
}

;; The first object is at rsp + 0. A leaf with frame objects adjusts rsp too.
; CHECK-LABEL: <slot0>:
; CHECK-NEXT:    subq $0x8, %rsp
; CHECK-NEXT:    movl %edi, (%rsp)
; CHECK-NEXT:    movl (%rsp), %eax
; CHECK-NEXT:    addq $0x8, %rsp
; CHECK-NEXT:    retq
define i32 @slot0(i32 %x) "frame-pointer"="reserved" {
  %a = alloca i32
  store volatile i32 %x, ptr %a
  %v = load volatile i32, ptr %a
  ret i32 %v
}

;; A frame above 127 bytes takes the imm32 form, and 16-byte aligned objects
;; stay aligned. The argument's slot, allocated first, is at rsp + 0; a value
;; used in another block is read from its slot as a memory operand.
; CHECK-LABEL: <imm32>:
; CHECK-NEXT:    subq $0xf8, %rsp
; CHECK-NEXT:    movq %rdi, (%rsp)
; CHECK-NEXT:    leaq 0x10(%rsp), %rdi
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 use-0x4
; CHECK-NEXT:    leaq 0xe0(%rsp), %rdi
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 use-0x4
; CHECK-NEXT:    movq (%rsp), %rax
; CHECK-NEXT:    addq (%rsp), %rax
; CHECK-NEXT:    movq %rax, 0xf0(%rsp)
; CHECK-NEXT:    cmpq $0x5, (%rsp)
; CHECK-NEXT:    jne
; CHECK-NEXT:    addq $0xf8, %rsp
; CHECK-NEXT:    retq
; CHECK-NEXT:    xorl %eax, %eax
; CHECK-NEXT:    addq $0xf8, %rsp
; CHECK-NEXT:    retq
; ASM-LABEL: imm32:
; ASM:           subq $248, %rsp
; ASM-NEXT:      .cfi_def_cfa_offset 256
; ASM:           addq $248, %rsp
; ASM-NEXT:      .cfi_def_cfa_offset 8
; ASM-NEXT:      retq
; ASM-NEXT:      .cfi_def_cfa_offset 256
define i64 @imm32(i64 %x) {
entry:
  %big = alloca [200 x i8], align 16
  %vec = alloca <2 x i64>, align 16
  call void @use(ptr %big)
  call void @use(ptr %vec)
  br label %next
next:
  %s = add i64 %x, %x
  %c = icmp eq i64 %x, 5
  br i1 %c, label %yes, label %no
yes:
  ret i64 %s
no:
  ret i64 0
}

;; Each of these keeps the frame pointer. The stack protector guard must sit
;; above the arrays; stack arguments are addressed from the frame pointer, and
;; outgoing ones take the bottom of the frame.
; CHECK-LABEL: <fp_all>:
; CHECK-NEXT:    pushq %rbp
; CHECK-LABEL: <fp_nonleaf>:
; CHECK-NEXT:    pushq %rbp
; CHECK-LABEL: <fp_vararg>:
; CHECK-NEXT:    pushq %rbp
; CHECK-LABEL: <fp_ssp>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    subq $0x20, %rsp
; CHECK-NEXT:    movq %fs:0x28, %r11
; CHECK-NEXT:    movq %r11, -0x8(%rbp)
; CHECK-NEXT:    leaq -0x18(%rbp), %rdi
; CHECK-LABEL: <fp_stack_arg>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    movl 0x10(%rbp), %eax
; CHECK-LABEL: <fp_stack_call>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    subq $0x10, %rsp
; CHECK-NEXT:    movq $0x7, (%rsp)
define void @fp_all() "frame-pointer"="all" {
  call void @ext()
  ret void
}

define void @fp_nonleaf() "frame-pointer"="non-leaf" {
  call void @ext()
  ret void
}

define void @fp_vararg(i32 %n, ...) {
  call void @ext()
  ret void
}

define void @fp_ssp() sspreq {
  %buf = alloca [16 x i8]
  call void @use(ptr %buf)
  ret void
}

define i32 @fp_stack_arg(i32 %a, i32 %b, i32 %c, i32 %d, i32 %e, i32 %f, i32 %g) {
  ret i32 %g
}

define i32 @fp_stack_call() {
  %r = call i32 @seven(i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7)
  ret i32 %r
}

;; The unwinder restores rsp to its value at the call.
; CHECK-LABEL: <lpad>:
; CHECK-NEXT:    subq $0x18, %rsp
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:    addq $0x18, %rsp
; CHECK-NEXT:    retq
; CHECK-NEXT:    movq %rax, (%rsp)
; CHECK-NEXT:    movq %rdx, 0x8(%rsp)
; CHECK-NEXT:    movq (%rsp), %rdi
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 _Unwind_Resume-0x4
define void @lpad() personality ptr @__gxx_personality_v0 {
entry:
  invoke void @ext() to label %ok unwind label %pad
pad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
ok:
  ret void
}

declare i32 @__gxx_personality_v0(...)

;; The CFA offset covers the adjustment from the prologue on, drops to 8 when
;; rsp is restored, and is set back after the return for the code that follows.
;; A function without frame code has no CFI instructions.
; CFI:         FDE cie={{.*}} pc=00000000...00000007
; CFI-NEXT:      Format: DWARF32
; CFI-NEXT:      DW_CFA_nop:
; CFI:         FDE cie={{.*}} pc=00000010...0000001e
; CFI-NEXT:      Format: DWARF32
; CFI-NEXT:      DW_CFA_advance_loc: 4 to 0x14
; CFI-NEXT:      DW_CFA_def_cfa_offset: +16
; CFI-NEXT:      DW_CFA_advance_loc: 9 to 0x1d
; CFI-NEXT:      DW_CFA_def_cfa_offset: +8
; CFI-NEXT:      DW_CFA_advance_loc: 1 to 0x1e
; CFI-NEXT:      DW_CFA_def_cfa_offset: +16
; CFI:         FDE cie={{.*}} pc=00000030...0000007b
; CFI-NEXT:      Format: DWARF32
; CFI-NEXT:      DW_CFA_advance_loc: 7 to 0x37
; CFI-NEXT:      DW_CFA_def_cfa_offset: +256
; CFI-NEXT:      DW_CFA_advance_loc: 57 to 0x70
; CFI-NEXT:      DW_CFA_def_cfa_offset: +8
; CFI-NEXT:      DW_CFA_advance_loc: 1 to 0x71
; CFI-NEXT:      DW_CFA_def_cfa_offset: +256
; CFI-NEXT:      DW_CFA_advance_loc: 9 to 0x7a
; CFI-NEXT:      DW_CFA_def_cfa_offset: +8
; CFI-NEXT:      DW_CFA_advance_loc: 1 to 0x7b
; CFI-NEXT:      DW_CFA_def_cfa_offset: +256

;; Variables are described from rsp, the frame base, including one behind a
;; pointer argument once the argument is stored to its slot before the call.
; DBG:       DW_AT_frame_base (DW_OP_reg7 RSP)
; DBG-NEXT:  DW_AT_name ("dbg")
; DBG:       DW_TAG_formal_parameter
; DBG-NEXT:    DW_AT_location (indexed (0x0) loclist = 0x{{[0-9a-f]+}}:
; DBG-NEXT:      [0x00000000000001c0, 0x00000000000001ce): DW_OP_breg5 RDI+0
; DBG-NEXT:      [0x00000000000001ce, 0x00000000000001ea): DW_OP_breg7 RSP+8, DW_OP_deref)
; DBG-NEXT:    DW_AT_name ("p")
; DBG:       DW_TAG_variable
; DBG-NEXT:    DW_AT_location (DW_OP_fbreg +0)
; DBG-NEXT:    DW_AT_name ("x")

; CHECK-LABEL: <dbg>:
; CHECK-NEXT:    subq $0x18, %rsp
; CHECK-NEXT:    movl (%rdi), %eax
; CHECK-NEXT:    movl %eax, (%rsp)
; CHECK-NEXT:    movq %rdi, 0x8(%rsp)
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:  1d3: movq 0x8(%rsp), %rax
define i32 @dbg(ptr %p) !dbg !6 {
entry:
  %x = alloca i32
    #dbg_declare(ptr %x, !11, !DIExpression(), !12)
    #dbg_declare(ptr %p, !13, !DIExpression(), !12)
  %a = load i32, ptr %p, !dbg !12
  store i32 %a, ptr %x, !dbg !12
  call void @ext(), !dbg !12
  %b = load i32, ptr %p, !dbg !12
  %r = load i32, ptr %x, !dbg !12
  %s = add i32 %b, %r, !dbg !12
  ret i32 %s, !dbg !12
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/tmp")
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = distinct !DISubprogram(name: "dbg", scope: !1, file: !1, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!7 = !DISubroutineType(types: !8)
!8 = !{!5, !9}
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !5, size: 64)
!10 = !{}
!11 = !DILocalVariable(name: "x", scope: !6, file: !1, line: 2, type: !5)
!12 = !DILocation(line: 2, column: 1, scope: !6)
!13 = !DILocalVariable(name: "p", arg: 1, scope: !6, file: !1, line: 1, type: !5)
