; RUN: llc -O2 -relocation-model=static -x86-lindwurm -x86-lindwurm-print -x86-lindwurm-report -x86-lindwurm-check -verify-machineinstrs %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IMPORT
; RUN: llc -O2 -relocation-model=static -x86-lindwurm -stop-after=x86-lindwurm-allocation %s -o - | FileCheck %s --check-prefix=EXPORT

; The forms of code without position independence, and the pushes of the
; arguments of a call in memory, which machine-function.ll turns off.

target triple = "x86_64-unknown-linux-gnu"

@g = dso_local global [4 x i64] zeroinitializer
declare i64 @nine(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare void @effect(i64)
declare void @eleven(ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)

; Arguments in memory that pushes store: a register, a value in memory, the
; address of a symbol, an immediate and a value that lives across the call.
define i64 @pushes(i64 %a, ptr %p) {
entry:
  %m = mul i64 %a, %a
  %l = load i64, ptr %p
  %r = call i64 @nine(i64 %a, i64 1, i64 2, i64 3, i64 4, i64 5, i64 %m, i64 7, i64 ptrtoint (ptr @g to i64), i64 %l, i64 %a)
  %s = add i64 %r, %m
  ret i64 %s
}

; Flags live from the test of %x across the first push to the SETCC: the
; setup of the call frame, which moves the stack pointer, goes in front of the
; test.
define void @flags_across_setup(i32 %x, i1 %c, ptr %p) {
entry:
  %s = select i1 %c, ptr %p, ptr null
  %e = icmp eq i32 %x, 0
  %z = zext i1 %e to i32
  call void @eleven(ptr %s, i32 %z, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0)
  ret void
}

; The address of a symbol as the immediate of a store.
define void @store_address(ptr %p) {
entry:
  store ptr getelementptr (i8, ptr @g, i64 16), ptr %p
  ret void
}

; Comparisons of a register and of a value in memory with the address of a
; symbol.
define i64 @compare_address(ptr %p, ptr %q) {
entry:
  %a = icmp eq ptr %p, @g
  %l = load ptr, ptr %q
  %b = icmp ult ptr %l, getelementptr (i8, ptr @g, i64 8)
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %s = shl i64 %za, %zb
  ret i64 %s
}

; A jump through a table in memory.
define i64 @jump_table(i64 %x) {
entry:
  switch i64 %x, label %d [
    i64 0, label %a
    i64 1, label %b
    i64 2, label %c
    i64 3, label %e
  ]
a:
  call void @effect(i64 3)
  ret i64 1
b:
  call void @effect(i64 5)
  ret i64 2
c:
  call void @effect(i64 7)
  ret i64 3
e:
  call void @effect(i64 9)
  ret i64 4
d:
  ret i64 0
}

; IMPORT-LABEL: func @pushes {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:state = g.frame_setup %0:state
; IMPORT-NEXT: %5:state = x.MOV64mr [stack +32] %0:state, %1:x.gr64, %4:state
; IMPORT-NEXT: %6:state, %7:x.gr64 = x.MOV64rm [(#1)] %5:state, %2:x.gr64
; IMPORT-NEXT: %8:state = x.MOV64mr [stack +24] %6:state, %7:x.gr64, %4:state
; IMPORT-NEXT: %9:state = x.MOV64mi32 [stack +16, @g] %8:state, %4:state
; IMPORT-NEXT: %10:state = x.MOV64mi32 [stack +8, 7] %9:state, %4:state
; IMPORT-NEXT: %11:x.gr64, %12:x.eflags = x.IMUL64rr %1:x.gr64, %1:x.gr64
; IMPORT-NEXT: %13:state = x.MOV64mr [stack] %10:state, %11:x.gr64, %4:state
; IMPORT-NEXT: %14:x.gr64<sub_32bit> = x.MOV32ri [1]
; IMPORT-NEXT: %15:x.gr64<sub_32bit> = x.MOV32ri [2]
; IMPORT-NEXT: %16:x.gr64<sub_32bit> = x.MOV32ri [3]
; IMPORT-NEXT: %17:x.gr64<sub_32bit> = x.MOV32ri [4]
; IMPORT-NEXT: %18:x.gr64<sub_32bit> = x.MOV32ri [5]
; IMPORT-NEXT: %19:state, %20:x.rax = x.CALL64pcrel32 [@nine@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %13:state, %1:x.rdi, %14:x.rsi, %15:x.rdx, %16:x.rcx, %17:x.r8, %18:x.r9, %4:state
; IMPORT-NEXT: %21:x.gr64, %22:x.eflags = x.ADD64rr %20:x.gr64, %11:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %19, %21, %3
; IMPORT-NEXT: ^exit(%23:state, %24:x.rax, %25:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=40, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @flags_across_setup {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rdx, %4:x.rsp):
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: %6:state = x.MOV64mi32 [stack +32, 0] %0:state, %5:state
; IMPORT-NEXT: %7:state = x.MOV64mi32 [stack +24, 0] %6:state, %5:state
; IMPORT-NEXT: %8:state = x.MOV64mi32 [stack +16, 0] %7:state, %5:state
; IMPORT-NEXT: %9:state = x.MOV64mi32 [stack +8, 0] %8:state, %5:state
; IMPORT-NEXT: %10:state = x.MOV64mi32 [stack, 0] %9:state, %5:state
; IMPORT-NEXT: %11:x.eflags = x.TEST8ri [1] %2:x.gr64<sub_8bit>
; IMPORT-NEXT: %12:x.gr64<sub_32bit>, %13:x.eflags = x.MOV32r0
; IMPORT-NEXT: %14:x.gr64 = x.CMOV64rr [$x.not_equal] %11:x.eflags, %12:x.gr64, %3:x.gr64
; IMPORT-NEXT: %15:x.gr64<sub_32bit>, %16:x.eflags = x.MOV32r0
; IMPORT-NEXT: %17:x.eflags = x.TEST32rr %1:x.gr64<sub_32bit>, %1:x.gr64<sub_32bit>
; IMPORT-NEXT: %18:x.gr64<sub_32bit> = x.SETCC32r [$x.equal] %15:x.gr64<sub_32bit>, %17:x.eflags
; IMPORT-NEXT: %19:x.gr64<sub_32bit>, %20:x.eflags = x.MOV32r0
; IMPORT-NEXT: %21:x.gr64<sub_32bit>, %22:x.eflags = x.MOV32r0
; IMPORT-NEXT: %23:x.gr64<sub_32bit>, %24:x.eflags = x.MOV32r0
; IMPORT-NEXT: %25:x.gr64<sub_32bit>, %26:x.eflags = x.MOV32r0
; IMPORT-NEXT: %27:state = x.CALL64pcrel32 [@eleven@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %10:state, %14:x.rdi, %18:x.rsi<sub_32bit>, %19:x.rdx<sub_32bit>, %21:x.rcx<sub_32bit>, %23:x.r8<sub_32bit>, %25:x.r9<sub_32bit>, %5:state
; IMPORT-NEXT: %28:x.gr64<sub_8bit> = x.SETCCr [$x.equal] %17:x.eflags
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %27, %4
; IMPORT-NEXT: ^exit(%29:state, %30:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=40, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @store_address {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state = x.MOV64mi32 [(#1), @g +16] %0:state, %1:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %3, %2
; IMPORT-NEXT: ^exit(%4:state, %5:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @compare_address {
; IMPORT: x.CMP64mi32 [(#1), @g +8] %0:state, %2:x.gr64
; IMPORT: x.CMP64ri32 [@g] %1:x.gr64

; IMPORT-LABEL: func @jump_table {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:x.eflags = x.CMP64ri32 [3] %1:x.gr64
; IMPORT-NEXT: %4:state = g.arbitrary_state
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: x.JCC_1 [$x.above, probabilities=(0x19999998, 0x66666668)] %3:x.eflags
; IMPORT-NEXT: > ^d %0
; IMPORT-NEXT: > ^entry.0 %0
; IMPORT-NEXT: ^entry.0(%6:state):
; IMPORT-NEXT: %7:state = x.JMP64m [jt(0)(,#1,8), probabilities=(0x20000000, 0x20000000, 0x20000000, 0x20000000)] %4:state, %1:x.gr64
; IMPORT-NEXT: > ^a %6
; IMPORT-NEXT: > ^b %6
; IMPORT-NEXT: > ^c %6
; IMPORT-NEXT: > ^e %6
; IMPORT-NEXT: ^a(%8:state):
; IMPORT-NEXT: %9:x.gr64<sub_32bit> = x.MOV32ri [3]
; IMPORT-NEXT: %10:state = x.CALL64pcrel32 [@effect@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %8:state, %9:x.rdi, %5:state
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.MOV32ri [1]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %10, %11, %2
; IMPORT-NEXT: ^b(%12:state):
; IMPORT-NEXT: %13:x.gr64<sub_32bit> = x.MOV32ri [5]
; IMPORT-NEXT: %14:state = x.CALL64pcrel32 [@effect@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %12:state, %13:x.rdi, %5:state
; IMPORT-NEXT: %15:x.gr64<sub_32bit> = x.MOV32ri [2]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %15, %2
; IMPORT-NEXT: ^c(%16:state):
; IMPORT-NEXT: %17:x.gr64<sub_32bit> = x.MOV32ri [7]
; IMPORT-NEXT: %18:state = x.CALL64pcrel32 [@effect@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %16:state, %17:x.rdi, %5:state
; IMPORT-NEXT: %19:x.gr64<sub_32bit> = x.MOV32ri [3]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %18, %19, %2
; IMPORT-NEXT: ^e(%20:state):
; IMPORT-NEXT: %21:x.gr64<sub_32bit> = x.MOV32ri [9]
; IMPORT-NEXT: %22:state = x.CALL64pcrel32 [@effect@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %20:state, %21:x.rdi, %5:state
; IMPORT-NEXT: %23:x.gr64<sub_32bit> = x.MOV32ri [4]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %22, %23, %2
; IMPORT-NEXT: ^d(%24:state):
; IMPORT-NEXT: %25:x.gr64<sub_32bit>, %26:x.eflags = x.MOV32r0
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %24, %25, %2
; IMPORT-NEXT: ^exit(%27:state, %28:x.rax, %29:x.rsp):
; IMPORT-NEXT: jump_tables {
; IMPORT-NEXT: 0: ^entry.0, 0, 1, 2, 3
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; EXPORT-LABEL: name:            pushes
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: ADJCALLSTACKDOWN64 40, 0, 40, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: PUSH64r $rdi, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: $rsi = MOV64rm $rsi, 1, $noreg, 0, $noreg
; EXPORT-NEXT: PUSH64r $rsi, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 @g, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 7, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: $rbx = MOV64rr $rdi
; EXPORT-NEXT: $rbx = IMUL64rr $rbx, $rdi, implicit-def dead $eflags
; EXPORT-NEXT: PUSH64r $rbx, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: $esi = MOV32ri 1
; EXPORT-NEXT: $edx = MOV32ri 2
; EXPORT-NEXT: $ecx = MOV32ri 3
; EXPORT-NEXT: $r8d = MOV32ri 4
; EXPORT-NEXT: $r9d = MOV32ri 5
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @nine, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $rsi, implicit $rdx, implicit $rcx, implicit $r8, implicit $r9, implicit-def $rax
; EXPORT-NEXT: ADJCALLSTACKUP64 40, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $rax = ADD64rr $rax, $rbx, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $rax

; EXPORT-LABEL: name:            flags_across_setup
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $edi, $rdx, $sil
; EXPORT: $r8d = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: TEST8ri $sil, 1, implicit-def $eflags
; EXPORT-NEXT: $eax = MOV32ri 0
; EXPORT-NEXT: $rax = CMOV64rr $rax, $rdx, 5, implicit $eflags
; EXPORT-NEXT: ADJCALLSTACKDOWN64 40, 0, 40, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: TEST32rr $edi, $edi, implicit-def $eflags
; EXPORT-NEXT: PUSH64i32 0, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 0, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 0, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 0, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: PUSH64i32 0, implicit-def $rsp, implicit $rsp
; EXPORT-NEXT: CFI_INSTRUCTION adjust_cfa_offset 8
; EXPORT-NEXT: $esi = MOV32ri 0
; EXPORT-NEXT: $sil = SETCCr 4, implicit $eflags
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: $edx = MOV32ri 0
; EXPORT-NEXT: $ecx = MOV32ri 0
; EXPORT-NEXT: $r9d = MOV32ri 0
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @eleven, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $esi, implicit $edx, implicit $ecx, implicit $r8d, implicit $r9d
; EXPORT-NEXT: ADJCALLSTACKUP64 40, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            store_address
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi
; EXPORT: MOV64mi32 $rdi, 1, $noreg, 0, $noreg, @g + 16
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            compare_address
; EXPORT: CMP64mi32 $rsi, 1, $noreg, 0, $noreg, @g + 8, implicit-def $eflags
; EXPORT: CMP64ri32 $rdi, @g, implicit-def $eflags

; EXPORT-LABEL: name:            jump_table
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.6(0x19999998), %bb.1(0x66666668)
; EXPORT-NEXT: liveins: $rdi
; EXPORT: CMP64ri32 $rdi, 3, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.6, 7, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.entry:
; EXPORT-NEXT: successors: %bb.2(0x20000000), %bb.3(0x20000000), %bb.4(0x20000000), %bb.5(0x20000000)
; EXPORT-NEXT: liveins: $rdi
; EXPORT: JMP64m $noreg, 8, $rdi, %jump-table.1, $noreg
; EXPORT: bb.2.a:
; EXPORT-NEXT: $edi = MOV32ri 3
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @effect, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $eax = MOV32ri 1
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.3.b:
; EXPORT-NEXT: $edi = MOV32ri 5
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @effect, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $eax = MOV32ri 2
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.4.c:
; EXPORT-NEXT: $edi = MOV32ri 7
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @effect, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $eax = MOV32ri 3
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.5.e:
; EXPORT-NEXT: $edi = MOV32ri 9
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @effect, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $eax = MOV32ri 4
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.6.d:
; EXPORT-NEXT: $eax = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $rax
