; RUN: llc -O2 -relocation-model=pic -no-x86-call-frame-opt -x86-lindwurm -x86-lindwurm-print -x86-lindwurm-report -x86-lindwurm-check -verify-machineinstrs %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=IMPORT,REPORT
; RUN: llc -O2 -relocation-model=pic -no-x86-call-frame-opt -x86-lindwurm -stop-after=x86-lindwurm %s -o - | FileCheck %s --check-prefix=EXPORT

; A function becomes machine IR on the SSA graph, is allocated there, and
; comes back with physical registers. One with something that this IR lacks
; stays as it is, for the register allocator behind.

target triple = "x86_64-unknown-linux-gnu"

@g = external global i32
declare i64 @callee(i64, i32)
declare void @many(i64, i64, i64, i64, i64, i64, i64, i64)

; Copies, a load and a store in memory order, an address in the frame.
define i64 @memory(ptr %p, i64 %i) {
entry:
  %slot = alloca i64
  %a = load i64, ptr %p
  %q = getelementptr i64, ptr %p, i64 %i
  %b = load i64, ptr %q
  %s = add i64 %a, %b
  store i64 %s, ptr %slot
  call void @many(i64 %s, i64 0, i64 0, i64 0, i64 0, i64 0, i64 %i, i64 7)
  %c = load volatile i64, ptr %slot
  ret i64 %c
}

; A PHI, a division in fixed registers, a call and a tail call.
define i64 @control(i64 %n, i32 %d) {
entry:
  %z = icmp eq i32 %d, 0
  br i1 %z, label %done, label %divide

divide:
  %w = trunc i64 %n to i32
  %q = udiv i32 %w, %d
  %e = zext i32 %q to i64
  %r = call i64 @callee(i64 %e, i32 %d)
  br label %done

done:
  %v = phi i64 [ %n, %entry ], [ %r, %divide ]
  %t = tail call i64 @callee(i64 %v, i32 undef)
  ret i64 %t
}

; A condition as 32 bits, a global through the GOT, and equality of
; floating-point numbers, which is two jumps.
define i32 @conditions(double %x, double %y, i32 %a) {
entry:
  %lt = icmp slt i32 %a, 5
  %b = zext i1 %lt to i32
  %eq = fcmp oeq double %x, %y
  br i1 %eq, label %same, label %other

same:
  %l = load i32, ptr @g
  %m = add i32 %l, %b
  ret i32 %m

other:
  ret i32 %b
}

; A jump through a table.
define i32 @table(i32 %x) {
entry:
  switch i32 %x, label %d [
    i32 0, label %a
    i32 1, label %b
    i32 2, label %c
    i32 3, label %a
    i32 4, label %b
  ]

a:
  ret i32 10

b:
  ret i32 20

c:
  ret i32 30

d:
  ret i32 40
}

; Two volatile loads stay two, in their order.
define i32 @ordered(ptr %p) {
entry:
  %a = load volatile i32, ptr %p
  %b = load volatile i32, ptr %p
  %s = add i32 %a, %b
  ret i32 %s
}

; Inline assembly: left to the allocator behind, with its virtual registers.
define i32 @refused(i32 %x) {
entry:
  %y = call i32 asm "incl $0", "=r,0"(i32 %x)
  ret i32 %y
}

; So is a function that reads or sets the floating-point environment.
define double @strict(double %x, double %y) strictfp {
entry:
  %d = call double @llvm.experimental.constrained.fdiv.f64(double %x, double %y, metadata !"round.dynamic", metadata !"fpexcept.strict") strictfp
  ret double %d
}

declare double @llvm.experimental.constrained.fdiv.f64(double, double, metadata, metadata)

; IMPORT-LABEL: func @memory {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:state, %5:x.gr64 = x.MOV64rm [(#1)] %0:state, %1:x.gr64
; IMPORT-NEXT: %6:state, %7:x.gr64, %8:x.eflags = x.ADD64rm [(#2,#3,8)] %0:state, %5:x.gr64, %1:x.gr64, %2:x.gr64
; IMPORT-NEXT: %9:state = g.state_join %4:state, %6:state
; IMPORT-NEXT: %10:state = g.frame_setup %0:state
; IMPORT-NEXT: %11:state = x.MOV64mr [stack] %9:state, %7:x.gr64, %10:state
; IMPORT-NEXT: %12:state = x.MOV64mr [stack.0] %11:state, %2:x.gr64, %10:state
; IMPORT-NEXT: %13:state = x.MOV64mi32 [stack.0 +8, 7] %12:state, %10:state
; IMPORT-NEXT: %14:x.gr64<sub_32bit>, %15:x.eflags = x.MOV32r0
; IMPORT-NEXT: %16:state = x.CALL64pcrel32 [@many@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %13:state, %7:x.rdi, %14:x.rsi, %14:x.rdx, %14:x.rcx, %14:x.r8, %14:x.r9, %10:state
; IMPORT-NEXT: %17:state, %18:x.gr64 = x.MOV64rm [stack] %16:state, %10:state
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %17, %18, %3
; IMPORT-NEXT: ^exit(%19:state, %20:x.rax, %21:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=8, align=8
; IMPORT-NEXT: stack.0: size=16, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @control {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:x.eflags = x.TEST32rr %2:x.gr64<sub_32bit>, %2:x.gr64<sub_32bit>
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x30000000, 0x50000000)] %4:x.eflags
; IMPORT-NEXT: > ^done %0, %1
; IMPORT-NEXT: > ^divide %0
; IMPORT-NEXT: ^divide(%6:state):
; IMPORT-NEXT: %7:x.gr64<sub_32bit>, %8:x.eflags = x.MOV32r0
; IMPORT-NEXT: %9:state, %10:x.rax<sub_32bit>, %11:x.rdx<sub_32bit>, %12:x.eflags = x.DIV32r %6:state, %1:x.rax<sub_32bit>, %7:x.rdx<sub_32bit>, %2:x.gr64<sub_32bit>
; IMPORT-NEXT: %13:state, %14:x.rax = x.CALL64pcrel32 [@callee@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %9:state, %10:x.rdi, %2:x.rsi<sub_32bit>, %5:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^done %13, %14
; IMPORT-NEXT: ^done(%15:state, %16:x.gr64):
; IMPORT-NEXT: %17:state = x.TAILJMPd64 [@callee@PLT] %15:state, %16:x.rdi
; IMPORT-NEXT: > ^exit %17, %3
; IMPORT-NEXT: ^exit(%18:state, %19:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @conditions {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.xmm0, %2:x.xmm1, %3:x.rdi, %4:x.rsp):
; IMPORT-NEXT: %5:x.eflags = x.UCOMISDrr %1:x.vr128, %2:x.vr128
; IMPORT-NEXT: %6:x.gr64<sub_32bit>, %7:x.eflags = x.MOV32r0
; IMPORT-NEXT: %8:x.eflags = x.CMP32ri [5] %3:x.gr64<sub_32bit>
; IMPORT-NEXT: %9:x.gr64<sub_32bit> = x.SETCC32r [$x.less] %6:x.gr64<sub_32bit>, %8:x.eflags
; IMPORT-NEXT: %10:state = g.arbitrary_state
; IMPORT-NEXT: %11:x.gr64<sub_8bit> = x.SETCCr [$x.less] %8:x.eflags
; IMPORT-NEXT: x.JCC_1 [$x.float_not_equal, probabilities=(0x30000000, 0x50000000)] %5:x.eflags
; IMPORT-NEXT: > ^other %0
; IMPORT-NEXT: > ^same %0
; IMPORT-NEXT: ^same(%12:state):
; IMPORT-NEXT: %13:state, %14:x.gr64 = x.MOV64rm [@g@GOTPCREL] %10:state
; IMPORT-NEXT: %15:state, %16:x.gr64<sub_32bit>, %17:x.eflags = x.ADD32rm [(#2)] %12:state, %9:x.gr64<sub_32bit>, %14:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %15, %16, %4
; IMPORT-NEXT: ^other(%18:state):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %18, %9, %4
; IMPORT-NEXT: ^exit(%19:state, %20:x.rax, %21:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @table {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:x.eflags = x.CMP32ri [4] %1:x.gr64<sub_32bit>
; IMPORT-NEXT: %4:state = g.arbitrary_state
; IMPORT-NEXT: x.JCC_1 [$x.above, probabilities=(0x15555555, 0x6aaaaaab)] %3:x.eflags
; IMPORT-NEXT: > ^d %0
; IMPORT-NEXT: > ^entry.0 %0
; IMPORT-NEXT: ^entry.0(%5:state):
; IMPORT-NEXT: %6:x.gr64 = x.LEA64r [jt(0)@RIPREL]
; IMPORT-NEXT: %7:x.gr64<sub_32bit> = x.MOV32rr %1:x.gr64<sub_32bit>
; IMPORT-NEXT: %8:state, %9:x.gr64 = x.MOVSX64rm32 [(#1,#2,4)] %4:state, %6:x.gr64, %7:x.gr64
; IMPORT-NEXT: %10:x.gr64, %11:x.eflags = x.ADD64rr %6:x.gr64, %9:x.gr64
; IMPORT-NEXT: x.JMP64r [probabilities=(0x33333333, 0x33333333, 0x1999999a)] %10:x.gr64
; IMPORT-NEXT: > ^a %5
; IMPORT-NEXT: > ^b %5
; IMPORT-NEXT: > ^c %5
; IMPORT-NEXT: ^a(%12:state):
; IMPORT-NEXT: %13:x.gr64<sub_32bit> = x.MOV32ri [10]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %12, %13, %2
; IMPORT-NEXT: ^b(%14:state):
; IMPORT-NEXT: %15:x.gr64<sub_32bit> = x.MOV32ri [20]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %15, %2
; IMPORT-NEXT: ^c(%16:state):
; IMPORT-NEXT: %17:x.gr64<sub_32bit> = x.MOV32ri [30]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %16, %17, %2
; IMPORT-NEXT: ^d(%18:state):
; IMPORT-NEXT: %19:x.gr64<sub_32bit> = x.MOV32ri [40]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %18, %19, %2
; IMPORT-NEXT: ^exit(%20:state, %21:x.rax, %22:x.rsp):
; IMPORT-NEXT: jump_tables {
; IMPORT-NEXT: 0: ^entry.0, 0, 1, 2, 0, 1
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @ordered {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state, %4:x.gr64<sub_32bit> = x.MOV32rm [(#1)] %0:state, %1:x.gr64
; IMPORT-NEXT: %5:state, %6:x.gr64<sub_32bit>, %7:x.eflags = x.ADD32rm [(#2)] %3:state, %4:x.gr64<sub_32bit>, %1:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %5, %6, %2
; IMPORT-NEXT: ^exit(%8:state, %9:x.rax, %10:x.rsp):
; IMPORT-NEXT: }

; REPORT: lindwurm: @refused: inline assembly

; REPORT: lindwurm: @strict: strict floating-point semantics

; EXPORT-LABEL: name:            memory
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: $rax = MOV64rm $rdi, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rax = ADD64rm $rax, $rdi, 8, $rsi, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: MOV64mr %stack.0.slot, 1, $noreg, 0, $noreg, $rax
; EXPORT-NEXT: MOV64mr $rsp, 1, $noreg, 0, $noreg, $rsi
; EXPORT-NEXT: MOV64mi32 $rsp, 1, $noreg, 8, $noreg, 7
; EXPORT-NEXT: $r8d = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: $esi = MOV32ri 0
; EXPORT-NEXT: $edx = MOV32ri 0
; EXPORT-NEXT: $ecx = MOV32ri 0
; EXPORT-NEXT: $r9d = MOV32ri 0
; EXPORT-NEXT: ADJCALLSTACKDOWN64 16, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @many, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $rsi, implicit $rdx, implicit $rcx, implicit $r8, implicit $r9
; EXPORT-NEXT: ADJCALLSTACKUP64 16, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $rax = MOV64rm %stack.0.slot, 1, $noreg, 0, $noreg
; EXPORT-NEXT: RET 0, implicit $rax

; EXPORT-LABEL: name:            control
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x30000000), %bb.2(0x50000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: TEST32rr $esi, $esi, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.1, 4, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.2
; EXPORT: bb.1:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rdi
; EXPORT: $rax = MOV64rr $rdi
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.2.divide:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: $edx = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: $rax = MOV64rr $rdi
; EXPORT-NEXT: DIV32r $esi, implicit-def $eax, implicit-def dead $edx, implicit-def dead $eflags, implicit $eax, implicit $edx
; EXPORT-NEXT: $edi = MOV32rr $eax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @callee, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $esi, implicit-def $rax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.done:
; EXPORT-NEXT: liveins: $rax
; EXPORT: $rdi = MOV64rr $rax
; EXPORT-NEXT: TCRETURNdi64 target-flags(x86-plt) @callee, 0, csr_64, implicit $rsp, implicit $ssp, implicit $rdi

; EXPORT-LABEL: name:            conditions
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.2(0x30000000), %bb.1(0x50000000)
; EXPORT-NEXT: liveins: $edi, $xmm0, $xmm1
; EXPORT: $eax = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: CMP32ri $edi, 5, implicit-def $eflags
; EXPORT-NEXT: $al = SETCCr 12, implicit $eflags
; EXPORT-NEXT: UCOMISDrr $xmm0, $xmm1, implicit-def $eflags, implicit $mxcsr
; EXPORT-NEXT: JCC_1 %bb.2, 5, implicit $eflags
; EXPORT-NEXT: JCC_1 %bb.2, 10, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.same:
; EXPORT-NEXT: liveins: $eax
; EXPORT: $rcx = MOV64rm $rip, 1, $noreg, target-flags(x86-gotpcrel) @g, $noreg
; EXPORT-NEXT: $eax = ADD32rm $eax, $rcx, 1, $noreg, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.2.other:
; EXPORT-NEXT: liveins: $eax
; EXPORT: RET 0, implicit $eax

; EXPORT-LABEL: name:            table
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.5(0x15555555), %bb.1(0x6aaaaaab)
; EXPORT-NEXT: liveins: $edi
; EXPORT: CMP32ri $edi, 4, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.5, 7, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.entry:
; EXPORT-NEXT: successors: %bb.2(0x33333333), %bb.3(0x33333333), %bb.4(0x1999999a)
; EXPORT-NEXT: liveins: $edi
; EXPORT: $edi = MOV32rr $edi
; EXPORT-NEXT: $rax = LEA64r $rip, 1, $noreg, %jump-table.1, $noreg
; EXPORT-NEXT: $rdi = MOVSX64rm32 $rax, 4, $rdi, 0, $noreg
; EXPORT-NEXT: $rax = ADD64rr $rax, $rdi, implicit-def dead $eflags
; EXPORT-NEXT: JMP64r $rax
; EXPORT: bb.2.a:
; EXPORT-NEXT: $eax = MOV32ri 10
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.3.b:
; EXPORT-NEXT: $eax = MOV32ri 20
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.4.c:
; EXPORT-NEXT: $eax = MOV32ri 30
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.5.d:
; EXPORT-NEXT: $eax = MOV32ri 40
; EXPORT-NEXT: RET 0, implicit $eax

; EXPORT-LABEL: name:            ordered
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi
; EXPORT: $eax = MOV32rm $rdi, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $eax = ADD32rm $eax, $rdi, 1, $noreg, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $eax

; EXPORT-LABEL: name:            refused
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $edi
; EXPORT: %0:gr32 = COPY $edi
; EXPORT-NEXT: %2:gr32_norex2 = COPY %0
; EXPORT-NEXT: INLINEASM &"incl $0", attdialect, regdef:GR32_NOREX2, def %1, reguse tiedto:$0, %2(tied-def 3)
; EXPORT-NEXT: $eax = COPY %1
; EXPORT-NEXT: RET 0, $eax

; EXPORT-LABEL: name:            strict
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $xmm0, $xmm1
; EXPORT: %1:fr64 = COPY $xmm1
; EXPORT-NEXT: %0:fr64 = COPY $xmm0
; EXPORT-NEXT: %2:fr64 = DIVSDrr %0, %1, implicit $mxcsr
; EXPORT-NEXT: $xmm0 = COPY %2
; EXPORT-NEXT: RET 0, $xmm0
