; RUN: llc -O2 -relocation-model=pic -no-x86-call-frame-opt -x86-lindwurm -x86-lindwurm-print -x86-lindwurm-report -x86-lindwurm-check -verify-machineinstrs %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=IMPORT,REPORT
; RUN: llc -O2 -relocation-model=pic -no-x86-call-frame-opt -x86-lindwurm -stop-after=x86-lindwurm-allocation %s -o - | FileCheck %s --check-prefix=EXPORT

; A function becomes machine IR on the SSA graph, is allocated there, and
; comes back with physical registers. One with something that this IR lacks
; stays as it is, for the register allocator behind.

target triple = "x86_64-unknown-linux-gnu"

@g = external global i32
declare i64 @callee(i64, i32)
declare void @use_table(i64)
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

; Two blocks jump through one table. Each gets its own, and they turn out equal.
define i64 @shared_table(i64 %x, i64 %y) {
entry:
  switch i64 %x, label %sw [
    i64 1, label %one
    i64 5, label %five
  ]

one:
  %y1 = mul i64 %y, 3
  br label %sw

five:
  %y5 = add i64 %y, 5
  br label %sw

sw:
  %v = phi i64 [ %y1, %one ], [ %y5, %five ], [ %y, %entry ]
  switch i64 %v, label %d [
    i64 0, label %a
    i64 1, label %b
    i64 2, label %c
    i64 3, label %e
  ]

a:
  ret i64 1

b:
  ret i64 7

c:
  ret i64 3

e:
  ret i64 4

d:
  unreachable
}

; Two blocks jump through one target, computed from the table in the first.
define i64 @hoisted_table(i64 %x, ptr %p) {
entry:
  br label %loop

loop:
  switch i64 %x, label %none [
    i64 0, label %latch
    i64 1, label %one
    i64 2, label %two
    i64 7, label %latch
  ]

one:
  ret i64 1

two:
  ret i64 2

none:
  unreachable

latch:
  store volatile i8 0, ptr %p
  br label %loop
}

; Two volatile loads stay two, in their order.
define i32 @ordered(ptr %p) {
entry:
  %a = load volatile i32, ptr %p
  %b = load volatile i32, ptr %p
  %s = add i32 %a, %b
  ret i32 %s
}

; An invoke ends its block. Unwinding enters a landing pad of its own, which
; jumps to the block of LLVM's landing pad: here one that cleans up and catches.
define i32 @invoke(i32 %x) personality ptr @__gxx_personality_v0 {
entry:
  %r = invoke i32 @may_throw(i32 %x) to label %done unwind label %pad

done:
  ret i32 %r

pad:
  %lp = landingpad { ptr, i32 } cleanup catch ptr @_ZTIi
  %e = extractvalue { ptr, i32 } %lp, 0
  %sel = extractvalue { ptr, i32 } %lp, 1
  %id = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
  %match = icmp eq i32 %sel, %id
  br i1 %match, label %catch, label %resume

catch:
  %c = call ptr @__cxa_begin_catch(ptr %e)
  call void @__cxa_end_catch()
  ret i32 -1

resume:
  resume { ptr, i32 } %lp
}

; Two invokes unwind to one landing pad, whose PHI each of their landing pads
; passes the value of.
define i32 @pad_phi(i32 %x) personality ptr @__gxx_personality_v0 {
entry:
  %a = invoke i32 @may_throw(i32 %x) to label %next unwind label %pad

next:
  %b = invoke i32 @may_throw(i32 %a) to label %done unwind label %pad

done:
  ret i32 %b

pad:
  %v = phi i32 [ %x, %entry ], [ %a, %next ]
  %lp = landingpad { ptr, i32 } cleanup
  store i32 %v, ptr @g
  resume { ptr, i32 } %lp
}

;; The unwinder sets rax and rdx on the way into a landing pad, also where the
;; callee preserves them: the two products do not stay in them.
define i64 @preserved(i64 %a, i64 %b, i64 %c) personality ptr @__gxx_personality_v0 {
entry:
  %v1 = mul i64 %b, 3
  %v2 = mul i64 %c, 5
  %r = invoke preserve_mostcc i64 @preserving(i64 %a) to label %ok unwind label %pad

ok:
  %t1 = add i64 %r, %v1
  %t2 = add i64 %t1, %v2
  ret i64 %t2

pad:
  %lp = landingpad { ptr, i32 } cleanup
  %x = xor i64 %v1, %v2
  store i64 %x, ptr @sink
  resume { ptr, i32 } %lp
}

; Landing pads that only jump are left out, and their invokes unwind to the
; block that they jump to (@invoke, @pad_phi); not where one of them moves a
; value, as here.
define i32 @pad_move(i32 %x) personality ptr @__gxx_personality_v0 {
entry:
  %a = invoke i32 @may_throw(i32 %x) to label %next unwind label %pad

next:
  %b = invoke i32 @may_throw(i32 %a) to label %done unwind label %pad

done:
  %s = add i32 %a, %b
  %t = add i32 %s, %x
  ret i32 %t

pad:
  %v = phi i32 [ %x, %entry ], [ %a, %next ]
  %lp = landingpad { ptr, i32 } cleanup
  store i32 %v, ptr @g
  resume { ptr, i32 } %lp
}

@sink = external global i64
declare preserve_mostcc i64 @preserving(i64)
@_ZTIi = external constant ptr
declare i32 @__gxx_personality_v0(...)
declare i32 @may_throw(i32)
declare i32 @llvm.eh.typeid.for.p0(ptr)
declare ptr @__cxa_begin_catch(ptr)
declare void @__cxa_end_catch()

; va_start stores the vector registers of the arguments, which it reads where
; they come in, into the frame; va_arg loads in memory order behind it.
define double @varargs(i32 %n, ...) {
entry:
  %ap = alloca [1 x { i32, i32, ptr, ptr }], align 16
  call void @llvm.va_start.p0(ptr %ap)
  %i = va_arg ptr %ap, i32
  %d = va_arg ptr %ap, double
  call void @llvm.va_end.p0(ptr %ap)
  %f = sitofp i32 %i to double
  %s = fadd double %f, %d
  ret double %s
}

declare void @llvm.va_start.p0(ptr)
declare void @llvm.va_end.p0(ptr)

; The register of an argument that nobody chose holds nothing.
define void @undef_argument() {
entry:
  call void @by_value(ptr byval(%five) @five, ptr poison)
  call void @stop(i32 1)
  ret void
}

%five = type { i32, i32, i32, i32, i32 }
@five = external global %five
declare void @by_value(ptr byval(%five), ptr)
declare void @stop(i32)

; Under AVX, the low half of a YMM value is read in place, an XMM value as the
; YMM register around it, and the result of a VEX instruction, which zeroes
; the bits above it, is a YMM value.
define <8 x float> @widths(<8 x float> %w, <4 x float> %x, <4 x float> %y) "target-features"="+avx2" {
entry:
  %lo = shufflevector <8 x float> %w, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %s = fadd <4 x float> %lo, %x
  %z = shufflevector <4 x float> %s, <4 x float> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %c = shufflevector <4 x float> %y, <4 x float> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %a = fadd <8 x float> %z, %c
  ret <8 x float> %a
}

; An edge passes the low half of a YMM value to an XMM argument by a move.
define <4 x float> @width_phi(<8 x float> %w, <4 x float> %x, i1 %c) "target-features"="+avx2" {
entry:
  br i1 %c, label %then, label %join
then:
  %lo = shufflevector <8 x float> %w, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  br label %join
join:
  %p = phi <4 x float> [ %lo, %then ], [ %x, %entry ]
  %z = shufflevector <4 x float> %p, <4 x float> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %r = call <4 x float> @wide(<8 x float> %z)
  ret <4 x float> %r
}

declare <4 x float> @wide(<8 x float>)

; A move that zeroes the upper half of a YMM value is no copy of it: the loop
; stores what it moved over the value it loaded.
define <8 x float> @width_loop(<8 x float> %w, i1 %c) "target-features"="+avx2" {
entry:
  br label %loop
loop:
  %p = phi <8 x float> [ %w, %entry ], [ %z, %loop ]
  %lo = shufflevector <8 x float> %p, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %z = shufflevector <4 x float> %lo, <4 x float> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  call void @stop(i32 0)
  br i1 %c, label %loop, label %done
done:
  ret <8 x float> %p
}

; An operand that nothing defines reads a register that holds no value: a
; pass behind may zero it, and ymm0 holds the result here.
define <4 x float> @width_undef(<4 x float> %x, <8 x float> %y, ptr %p) "target-features"="+avx2" {
  %q = shufflevector <8 x float> %y, <8 x float> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 0, i32 1, i32 2, i32 3>
  store <8 x float> %q, ptr %p
  ret <4 x float> %x
}

; A half-precision operand has no class around it.
define half @width_refused(<16 x half> %v, half %y) "target-features"="+avx512fp16,+avx512vl" {
entry:
  %e = extractelement <16 x half> %v, i32 0
  %s = fadd half %e, %y
  ret half %s
}

; The select reads the flags of the test behind a shift that clobbers them, and
; a test of memory is not computed again.
define <4 x float> @flags_refused(i256 %x, <2 x i64> %a, ptr %p) "target-features"="+avx2,+fma" {
entry:
  %v = load <2 x i64>, ptr %p
  %r = call i32 @llvm.x86.sse41.ptestz(<2 x i64> %a, <2 x i64> %v)
  %c = icmp ne i32 %r, 0
  br i1 %c, label %then, label %else
then:
  %s = lshr i256 %x, 1
  %t = trunc i256 %s to i128
  %f = bitcast i128 %t to <4 x float>
  %m = tail call <4 x float> @llvm.fma.v4f32(<4 x float> zeroinitializer, <4 x float> %f, <4 x float> zeroinitializer)
  %q = select i1 %c, <4 x float> %m, <4 x float> %f
  ret <4 x float> %q
else:
  ret <4 x float> zeroinitializer
}
declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)
declare i32 @llvm.x86.sse41.ptestz(<2 x i64>, <2 x i64>)

; Bits 8 to 15 of a value stored from a high byte register at an address in a
; register without REX, both copied out of the arguments' registers, and 16
; bits inserted into a zero, which are their zero-extension.
define i32 @high_byte(ptr %q, i32 %x, i64 %u, i64 %v, ptr %p) "target-features"="+movbe" {
entry:
  %b0 = trunc i32 %x to i8
  %h = lshr i32 %x, 8
  %b1 = trunc i32 %h to i8
  store i8 %b0, ptr %p
  %p1 = getelementptr i8, ptr %p, i64 5
  store i8 %b1, ptr %p1
  %l = load i16, ptr %q, align 1
  %s = call i16 @llvm.bswap.i16(i16 %l)
  %z = zext i16 %s to i32
  ret i32 %z
}
declare i16 @llvm.bswap.i16(i16)

; The parity of 16 bits is that of its two bytes, read from one register.
define i32 @high_and_low(i32 %x) {
  %p = call i32 @llvm.ctpop.i32(i32 %x)
  %r = and i32 %p, 1
  ret i32 %r
}
declare i32 @llvm.ctpop.i32(i32)

; A load from the constant pool at an offset into its entry.
define i1 @pool_offset(<32 x i8> %v) "target-features"="+avx2" {
entry:
  %c = icmp eq <32 x i8> %v, splat (i8 1)
  %e = extractelement <32 x i1> %c, i64 16
  ret i1 %e
}

; Structs passed by value are copied into the arguments in memory by string
; moves, which take their addresses in registers.
%struct.big = type { [18 x i64] }
declare void @take_big(i64, ptr byval(%struct.big) align 8, ptr byval(%struct.big) align 8)
define void @byval(ptr %p, i64 %x) {
entry:
  call void @take_big(i64 %x, ptr byval(%struct.big) align 8 %p, ptr byval(%struct.big) align 8 %p)
  ret void
}

; A copy that an addition overwrites in place is a LEA of the copy's source,
; but where the addition's flags are read.
declare void @use4(i64, i64, i32, i32)
define i64 @lea(i64 %a, i64 %b, i32 %c) {
entry:
  %y = add i64 %a, %b
  %x = add i64 %a, 5
  %z = add i32 %c, 1
  %w = add i32 %c, -1
  call void @use4(i64 %x, i64 %y, i32 %z, i32 %w)
  %s = add i64 %b, 7
  %cmp = icmp eq i64 %s, 0
  %r = select i1 %cmp, i64 %b, i64 %s
  ret i64 %r
}

; Allocas that move the stack pointer: an array in a branch, and one in each
; iteration between a save and a restore, copied into the arguments in memory
; below it. Where the stack pointer differs on the edges in, it is an
; argument of the block; a return and a tail call pass the last one.
define i64 @dynamic(i64 %n, i1 %c) {
entry:
  br i1 %c, label %array, label %loop

array:
  %b = alloca i64, i64 %n
  br label %fill

fill:
  %j = phi i64 [ 0, %array ], [ %j1, %fill ]
  %p = getelementptr i64, ptr %b, i64 %j
  store i64 %j, ptr %p
  %j1 = add i64 %j, 1
  %filled = icmp eq i64 %j1, %n
  br i1 %filled, label %loop, label %fill

loop:
  %i = phi i64 [ 0, %entry ], [ 0, %fill ], [ %i1, %loop ]
  %sp = call ptr @llvm.stacksave.p0()
  %a = alloca %struct.big, i64 %i
  call void @take_big(i64 %i, ptr byval(%struct.big) align 8 %a, ptr byval(%struct.big) align 8 %a)
  call void @llvm.stackrestore.p0(ptr %sp)
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  br i1 %c, label %tail, label %return

tail:
  %r = tail call i64 @callee(i64 %n, i32 0)
  ret i64 %r

return:
  ret i64 0
}

; A byte inserted into a 32-bit value: its zero-extension ored into the value
; with the low byte cleared.
define void @insert_byte(ptr %p, ptr %q) {
entry:
  %x = load i32, ptr %p
  %h = and i32 %x, -256
  %b = load i32, ptr %q
  %l = and i32 %b, 255
  %r = or disjoint i32 %l, %h
  store i32 %r, ptr %q
  ret void
}

; Calls of a function and library calls of an intrinsic of the same name, the
; symbol of the function in front and behind.
declare double @log(double)
define double @two_logs(double %x, double %y) {
entry:
  %a = call double @llvm.log.f64(double %x)
  %b = call double @log(double %y)
  %s = fadd double %a, %b
  %c = call double @llvm.log.f64(double %s)
  %t = fadd double %c, %x
  ret double %t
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

; The entry of a jump table is read behind the range check of its index, also
; where the index does not change in the loop.
define void @table_in_loop(i64 %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %latch ]
  switch i64 %x, label %latch [
    i64 1, label %a
    i64 2, label %b
    i64 3, label %c
    i64 4, label %d
  ]

a:
  call void @use_table(i64 3)
  br label %latch

b:
  call void @use_table(i64 7)
  br label %latch

c:
  call void @use_table(i64 11)
  br label %latch

d:
  call void @use_table(i64 13)
  br label %latch

latch:
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; A private function has a symbol of its own, which a library call of its name
; does not reach.
define private double @exp(double %x) {
entry:
  ret double %x
}

define double @private_exp(double %x) {
entry:
  %a = call double @llvm.exp.f64(double %x)
  %b = call double @exp(double %x)
  %s = fadd double %a, %b
  ret double %s
}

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
; IMPORT-NEXT: x.JCC_1 [$x.above, probabilities=(0x15555555, 0x6aaaaaab)] %3:x.eflags
; IMPORT-NEXT: > ^d %0
; IMPORT-NEXT: > ^entry.0 %0
; IMPORT-NEXT: ^entry.0(%4:state):
; IMPORT-NEXT: %5:x.gr64 = x.LEA64r [jt(0)@RIPREL]
; IMPORT-NEXT: %6:x.gr64<sub_32bit> = x.MOV32rr %1:x.gr64<sub_32bit>
; IMPORT-NEXT: %7:state, %8:x.gr64 = x.MOVSX64rm32 [(#1,#2,4)] %4:state, %5:x.gr64, %6:x.gr64
; IMPORT-NEXT: %9:x.gr64, %10:x.eflags = x.ADD64rr %5:x.gr64, %8:x.gr64
; IMPORT-NEXT: x.JMP64r [probabilities=(0x33333333, 0x33333333, 0x1999999a)] %9:x.gr64
; IMPORT-NEXT: > ^a %7
; IMPORT-NEXT: > ^b %7
; IMPORT-NEXT: > ^c %7
; IMPORT-NEXT: ^a(%11:state):
; IMPORT-NEXT: %12:x.gr64<sub_32bit> = x.MOV32ri [10]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %11, %12, %2
; IMPORT-NEXT: ^b(%13:state):
; IMPORT-NEXT: %14:x.gr64<sub_32bit> = x.MOV32ri [20]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %13, %14, %2
; IMPORT-NEXT: ^c(%15:state):
; IMPORT-NEXT: %16:x.gr64<sub_32bit> = x.MOV32ri [30]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %15, %16, %2
; IMPORT-NEXT: ^d(%17:state):
; IMPORT-NEXT: %18:x.gr64<sub_32bit> = x.MOV32ri [40]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %17, %18, %2
; IMPORT-NEXT: ^exit(%19:state, %20:x.rax, %21:x.rsp):
; IMPORT-NEXT: jump_tables {
; IMPORT-NEXT: 0: ^entry.0, 0, 1, 2, 0, 1
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @shared_table {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:x.eflags = x.CMP64ri32 [5] %1:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x2aaaaaab, 0x55555555)] %4:x.eflags
; IMPORT-NEXT: > ^five %0
; IMPORT-NEXT: > ^entry.0 %0
; IMPORT-NEXT: ^entry.0(%5:state):
; IMPORT-NEXT: %6:x.eflags = x.CMP64ri32 [1] %1:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x3fffffff, 0x40000001)] %6:x.eflags
; IMPORT-NEXT: > ^sw %5, %2
; IMPORT-NEXT: > ^one %5
; IMPORT-NEXT: ^one(%7:state):
; IMPORT-NEXT: %8:x.gr64, %9:state = x.LEA64r [jt(0)@RIPREL] %7:state
; IMPORT-NEXT: %10:x.gr64 = x.LEA64r [(#0,#1,2)] %2:x.gr64, %2:x.gr64
; IMPORT-NEXT: %11:state, %12:x.gr64 = x.MOVSX64rm32 [(#1,#2,4)] %7:state, %8:x.gr64, %10:x.gr64
; IMPORT-NEXT: %13:state = g.state_join %9:state, %11:state
; IMPORT-NEXT: %14:x.gr64, %15:x.eflags = x.ADD64rr %8:x.gr64, %12:x.gr64
; IMPORT-NEXT: x.JMP64r [probabilities=(0x20000000, 0x20000000, 0x20000000, 0x20000000)] %14:x.gr64
; IMPORT-NEXT: > ^a %13
; IMPORT-NEXT: > ^b %13
; IMPORT-NEXT: > ^c %13
; IMPORT-NEXT: > ^e %13
; IMPORT-NEXT: ^five(%16:state):
; IMPORT-NEXT: %17:x.gr64, %18:x.eflags = x.ADD64ri32 [5] %2:x.gr64
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^sw %16, %17
; IMPORT-NEXT: ^sw(%19:state, %20:x.gr64):
; IMPORT-NEXT: %21:x.gr64, %22:state = x.LEA64r [jt(1)@RIPREL] %19:state
; IMPORT-NEXT: %23:state, %24:x.gr64 = x.MOVSX64rm32 [(#1,#2,4)] %19:state, %21:x.gr64, %20:x.gr64
; IMPORT-NEXT: %25:state = g.state_join %22:state, %23:state
; IMPORT-NEXT: %26:x.gr64, %27:x.eflags = x.ADD64rr %21:x.gr64, %24:x.gr64
; IMPORT-NEXT: x.JMP64r [probabilities=(0x20000000, 0x20000000, 0x20000000, 0x20000000)] %26:x.gr64
; IMPORT-NEXT: > ^a %25
; IMPORT-NEXT: > ^b %25
; IMPORT-NEXT: > ^c %25
; IMPORT-NEXT: > ^e %25
; IMPORT-NEXT: ^a(%28:state):
; IMPORT-NEXT: %29:x.gr64<sub_32bit> = x.MOV32ri [1]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %28, %29, %3
; IMPORT-NEXT: ^b(%30:state):
; IMPORT-NEXT: %31:x.gr64<sub_32bit> = x.MOV32ri [7]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %30, %31, %3
; IMPORT-NEXT: ^c(%32:state):
; IMPORT-NEXT: %33:x.gr64<sub_32bit> = x.MOV32ri [3]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %32, %33, %3
; IMPORT-NEXT: ^e(%34:state):
; IMPORT-NEXT: %35:x.gr64<sub_32bit> = x.MOV32ri [4]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %34, %35, %3
; IMPORT-NEXT: ^exit(%36:state, %37:x.rax, %38:x.rsp):
; IMPORT-NEXT: jump_tables {
; IMPORT-NEXT: 0: ^one, 0, 1, 2, 3
; IMPORT-NEXT: 1: ^sw, 0, 1, 2, 3
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; REPORT: lindwurm: @hoisted_table: LEA64r: jump table of several blocks outside them

; IMPORT-LABEL: func @ordered {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state, %4:x.gr64<sub_32bit> = x.MOV32rm [(#1)] %0:state, %1:x.gr64
; IMPORT-NEXT: %5:state, %6:x.gr64<sub_32bit>, %7:x.eflags = x.ADD32rm [(#2)] %3:state, %4:x.gr64<sub_32bit>, %1:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %5, %6, %2
; IMPORT-NEXT: ^exit(%8:state, %9:x.rax, %10:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @invoke {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state = g.frame_setup %0:state
; IMPORT-NEXT: %4:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %5:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %6:state, %7:x.rax<sub_32bit> = x.CALL64pcrel32_INVOKE [@may_throw@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3, probabilities=(0x7ffff800, 0x00000800)] %0:state, %1:x.rdi<sub_32bit>, %3:state
; IMPORT-NEXT: > ^entry.0
; IMPORT-NEXT: > ^pad.pad %6, %4, %5
; IMPORT-NEXT: ^done(%8:state):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %8, %7, %2
; IMPORT-NEXT: ^pad(%9:state, %10:x.gr64, %11:x.gr64):
; IMPORT-NEXT: %12:x.eflags = x.CMP32ri [1] %11:x.gr64<sub_32bit>
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x00000800, 0x7ffff800)] %12:x.eflags
; IMPORT-NEXT: > ^resume %9
; IMPORT-NEXT: > ^catch %9
; IMPORT-NEXT: ^catch(%13:state):
; IMPORT-NEXT: %14:state, %15:x.rax = x.CALL64pcrel32 [@__cxa_begin_catch@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %13:state, %10:x.rdi, %3:state
; IMPORT-NEXT: %16:state = x.CALL64pcrel32 [@__cxa_end_catch@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %14:state, %3:state
; IMPORT-NEXT: %17:x.gr64<sub_32bit> = x.MOV32ri [-1]
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %16, %17, %2
; IMPORT-NEXT: ^resume(%18:state):
; IMPORT-NEXT: %19:state = x.CALL64pcrel32 [@_Unwind_Resume@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %18:state, %10:x.rdi, %3:state
; IMPORT-NEXT: %20:state = x.UNREACHABLE %19:state
; IMPORT-NEXT: ^entry.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^done %6
; IMPORT-NEXT: ^pad.pad(%21:state, %22:x.rax, %23:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %21, %22, %23
; IMPORT-NEXT: ^exit(%24:state, %25:x.rax, %26:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @pad_phi {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state = g.frame_setup %0:state
; IMPORT-NEXT: %4:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %5:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %6:state = g.arbitrary_state
; IMPORT-NEXT: %7:state, %8:x.rax<sub_32bit> = x.CALL64pcrel32_INVOKE [@may_throw@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3, probabilities=(0x7ffff800, 0x00000800)] %0:state, %1:x.rdi<sub_32bit>, %3:state
; IMPORT-NEXT: > ^entry.0
; IMPORT-NEXT: > ^pad.pad %7, %4, %5
; IMPORT-NEXT: ^next(%9:state):
; IMPORT-NEXT: %10:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %11:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %12:state, %13:x.rax<sub_32bit> = x.CALL64pcrel32_INVOKE [@may_throw@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3, probabilities=(0x7ffff800, 0x00000800)] %9:state, %8:x.rdi<sub_32bit>, %3:state
; IMPORT-NEXT: > ^next.0
; IMPORT-NEXT: > ^pad.pad.0 %12, %10, %11
; IMPORT-NEXT: ^done(%14:state):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %13, %2
; IMPORT-NEXT: ^pad(%15:state, %16:x.gr64<sub_32bit>, %17:x.gr64, %18:x.gr64):
; IMPORT-NEXT: %19:state, %20:x.gr64 = x.MOV64rm [@g@GOTPCREL] %6:state
; IMPORT-NEXT: %21:state = x.MOV32mr [(#2)] %15:state, %16:x.gr64<sub_32bit>, %20:x.gr64
; IMPORT-NEXT: %22:state = x.CALL64pcrel32 [@_Unwind_Resume@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %21:state, %17:x.rdi, %3:state
; IMPORT-NEXT: %23:state = x.UNREACHABLE %22:state
; IMPORT-NEXT: ^entry.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^next %7
; IMPORT-NEXT: ^pad.pad(%24:state, %25:x.rax, %26:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %24, %1, %25, %26
; IMPORT-NEXT: ^next.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^done %12
; IMPORT-NEXT: ^pad.pad.0(%27:state, %28:x.rax, %29:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %27, %8, %28, %29
; IMPORT-NEXT: ^exit(%30:state, %31:x.rax, %32:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @preserved {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rdx, %4:x.rsp):
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: %6:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %7:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %8:x.gr64 = x.LEA64r [(#0,#1,2)] %2:x.gr64, %2:x.gr64
; IMPORT-NEXT: %9:x.gr64 = x.LEA64r [(#0,#1,4)] %3:x.gr64, %3:x.gr64
; IMPORT-NEXT: %10:state = g.arbitrary_state
; IMPORT-NEXT: %11:state, %12:x.rax = x.CALL64pcrel32_INVOKE [@preserving@PLT, 0x484ffff0bffffffffffffffffffffffffffffe181fffffffffffe001c7fffe61ffffffffe7ffff03, probabilities=(0x7ffff800, 0x00000800)] %0:state, %1:x.rdi, %5:state
; IMPORT-NEXT: > ^entry.0
; IMPORT-NEXT: > ^pad.pad %11, %6, %7
; IMPORT-NEXT: ^ok(%13:state):
; IMPORT-NEXT: %14:x.gr64, %15:x.eflags = x.ADD64rr %12:x.gr64, %8:x.gr64
; IMPORT-NEXT: %16:x.gr64, %17:x.eflags = x.ADD64rr %14:x.gr64, %9:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %13, %16, %4
; IMPORT-NEXT: ^pad(%18:state, %19:x.gr64, %20:x.gr64):
; IMPORT-NEXT: %21:x.gr64, %22:x.eflags = x.XOR64rr %8:x.gr64, %9:x.gr64
; IMPORT-NEXT: %23:state, %24:x.gr64 = x.MOV64rm [@sink@GOTPCREL] %10:state
; IMPORT-NEXT: %25:state = x.MOV64mr [(#2)] %18:state, %21:x.gr64, %24:x.gr64
; IMPORT-NEXT: %26:state = x.CALL64pcrel32 [@_Unwind_Resume@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %25:state, %19:x.rdi, %5:state
; IMPORT-NEXT: %27:state = x.UNREACHABLE %26:state
; IMPORT-NEXT: ^entry.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^ok %11
; IMPORT-NEXT: ^pad.pad(%28:state, %29:x.rax, %30:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %28, %29, %30
; IMPORT-NEXT: ^exit(%31:state, %32:x.rax, %33:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @pad_move {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:state = g.frame_setup %0:state
; IMPORT-NEXT: %4:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %5:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %6:state = g.arbitrary_state
; IMPORT-NEXT: %7:state, %8:x.rax<sub_32bit> = x.CALL64pcrel32_INVOKE [@may_throw@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3, probabilities=(0x7ffff800, 0x00000800)] %0:state, %1:x.rdi<sub_32bit>, %3:state
; IMPORT-NEXT: > ^entry.0
; IMPORT-NEXT: > ^pad.pad %7, %4, %5
; IMPORT-NEXT: ^next(%9:state):
; IMPORT-NEXT: %10:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %11:x.gr64 = g.arbitrary [x.gr64]
; IMPORT-NEXT: %12:state, %13:x.rax<sub_32bit> = x.CALL64pcrel32_INVOKE [@may_throw@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3, probabilities=(0x7ffff800, 0x00000800)] %9:state, %8:x.rdi<sub_32bit>, %3:state
; IMPORT-NEXT: > ^next.0
; IMPORT-NEXT: > ^pad.pad.0 %12, %10, %11
; IMPORT-NEXT: ^done(%14:state):
; IMPORT-NEXT: %15:x.gr64<sub_32bit>, %16:x.eflags = x.ADD32rr %8:x.gr64<sub_32bit>, %13:x.gr64<sub_32bit>
; IMPORT-NEXT: %17:x.gr64<sub_32bit>, %18:x.eflags = x.ADD32rr %15:x.gr64<sub_32bit>, %1:x.gr64<sub_32bit>
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %17, %2
; IMPORT-NEXT: ^pad(%19:state, %20:x.gr64<sub_32bit>, %21:x.gr64, %22:x.gr64):
; IMPORT-NEXT: %23:state, %24:x.gr64 = x.MOV64rm [@g@GOTPCREL] %6:state
; IMPORT-NEXT: %25:state = x.MOV32mr [(#2)] %19:state, %20:x.gr64<sub_32bit>, %24:x.gr64
; IMPORT-NEXT: %26:state = x.CALL64pcrel32 [@_Unwind_Resume@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %25:state, %21:x.rdi, %3:state
; IMPORT-NEXT: %27:state = x.UNREACHABLE %26:state
; IMPORT-NEXT: ^entry.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^next %7
; IMPORT-NEXT: ^pad.pad(%28:state, %29:x.rax, %30:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %28, %1, %29, %30
; IMPORT-NEXT: ^next.0:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^done %12
; IMPORT-NEXT: ^pad.pad.0(%31:state, %32:x.rax, %33:x.rdx) landing_pad:
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^pad %31, %8, %32, %33
; IMPORT-NEXT: ^exit(%34:state, %35:x.rax, %36:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @varargs {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rsi, %2:x.rdx, %3:x.rcx, %4:x.r8, %5:x.r9, %6:x.rax, %7:x.xmm0, %8:x.xmm1, %9:x.xmm2, %10:x.xmm3, %11:x.xmm4, %12:x.xmm5, %13:x.xmm6, %14:x.xmm7, %15:x.rsp):
; IMPORT-NEXT: %16:state = g.frame_setup %0:state
; IMPORT-NEXT: %17:state, %18:x.eflags = x.VASTART_SAVE_XMM_REGS [stack] %0:state, %6:x.gr64<sub_8bit>, %7:x.xmm0, %8:x.xmm1, %9:x.xmm2, %10:x.xmm3, %11:x.xmm4, %12:x.xmm5, %13:x.xmm6, %14:x.xmm7, %16:state
; IMPORT-NEXT: %19:state = x.MOV64mr [stack +8] %17:state, %1:x.gr64, %16:state
; IMPORT-NEXT: %20:state = x.MOV64mr [stack +16] %19:state, %2:x.gr64, %16:state
; IMPORT-NEXT: %21:state = x.MOV64mr [stack +24] %20:state, %3:x.gr64, %16:state
; IMPORT-NEXT: %22:state = x.MOV64mr [stack +32] %21:state, %4:x.gr64, %16:state
; IMPORT-NEXT: %23:state = x.MOV64mr [stack +40] %22:state, %5:x.gr64, %16:state
; IMPORT-NEXT: %24:x.gr64 = x.MOV64ri [206158430216]
; IMPORT-NEXT: %25:state = x.MOV64mr [stack.0] %23:state, %24:x.gr64, %16:state
; IMPORT-NEXT: %26:x.gr64 = x.LEA64r [stack.1] %16:state
; IMPORT-NEXT: %27:state = x.MOV64mr [stack.0 +8] %25:state, %26:x.gr64, %16:state
; IMPORT-NEXT: %28:x.gr64 = x.LEA64r [stack] %16:state
; IMPORT-NEXT: %29:state = x.MOV64mr [stack.0 +16] %27:state, %28:x.gr64, %16:state
; IMPORT-NEXT: %30:state, %31:x.gr64<sub_32bit> = x.MOV32rm [stack.0] %29:state, %16:state
; IMPORT-NEXT: %32:x.eflags = x.CMP32ri [48] %31:x.gr64<sub_32bit>
; IMPORT-NEXT: x.JCC_1 [$x.above_equal, probabilities=(0x40000000, 0x40000000)] %32:x.eflags
; IMPORT-NEXT: > ^entry.1 %30
; IMPORT-NEXT: > ^entry.0 %30
; IMPORT-NEXT: ^entry.0(%33:state):
; IMPORT-NEXT: %34:state, %35:x.gr64, %36:x.eflags = x.ADD64rm [stack.0 +16] %33:state, %31:x.gr64, %16:state
; IMPORT-NEXT: %37:x.gr64<sub_32bit>, %38:x.eflags = x.ADD32ri [8] %31:x.gr64<sub_32bit>
; IMPORT-NEXT: %39:state = x.MOV32mr [stack.0] %34:state, %37:x.gr64<sub_32bit>, %16:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^entry.2 %39, %35
; IMPORT-NEXT: ^entry.1(%40:state):
; IMPORT-NEXT: %41:state, %42:x.gr64 = x.MOV64rm [stack.0 +8] %40:state, %16:state
; IMPORT-NEXT: %43:x.gr64, %44:x.eflags = x.ADD64ri32 [8] %42:x.gr64
; IMPORT-NEXT: %45:state = x.MOV64mr [stack.0 +8] %41:state, %43:x.gr64, %16:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^entry.2 %45, %42
; IMPORT-NEXT: ^entry.2(%46:state, %47:x.gr64):
; IMPORT-NEXT: %48:state, %49:x.vr128 = x.CVTSI2SDrm [(#1)] %46:state, %47:x.gr64
; IMPORT-NEXT: %50:state, %51:x.gr64<sub_32bit> = x.MOV32rm [stack.0 +4] %46:state, %16:state
; IMPORT-NEXT: %52:state = g.state_join %48:state, %50:state
; IMPORT-NEXT: %53:x.eflags = x.CMP32ri [176] %51:x.gr64<sub_32bit>
; IMPORT-NEXT: x.JCC_1 [$x.above_equal, probabilities=(0x40000000, 0x40000000)] %53:x.eflags
; IMPORT-NEXT: > ^entry.4 %52
; IMPORT-NEXT: > ^entry.3 %52
; IMPORT-NEXT: ^entry.3(%54:state):
; IMPORT-NEXT: %55:state, %56:x.gr64, %57:x.eflags = x.ADD64rm [stack.0 +16] %54:state, %51:x.gr64, %16:state
; IMPORT-NEXT: %58:x.gr64<sub_32bit>, %59:x.eflags = x.ADD32ri [16] %51:x.gr64<sub_32bit>
; IMPORT-NEXT: %60:state = x.MOV32mr [stack.0 +4] %55:state, %58:x.gr64<sub_32bit>, %16:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^entry.5 %60, %56
; IMPORT-NEXT: ^entry.4(%61:state):
; IMPORT-NEXT: %62:state, %63:x.gr64 = x.MOV64rm [stack.0 +8] %61:state, %16:state
; IMPORT-NEXT: %64:x.gr64, %65:x.eflags = x.ADD64ri32 [8] %63:x.gr64
; IMPORT-NEXT: %66:state = x.MOV64mr [stack.0 +8] %62:state, %64:x.gr64, %16:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^entry.5 %66, %63
; IMPORT-NEXT: ^entry.5(%67:state, %68:x.gr64):
; IMPORT-NEXT: %69:state, %70:x.vr128 = x.ADDSDrm [(#2)] %67:state, %49:x.vr128, %68:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %69, %70, %15
; IMPORT-NEXT: ^exit(%71:state, %72:x.xmm0, %73:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=176, align=16
; IMPORT-NEXT: stack.0: size=24, align=16
; IMPORT-NEXT: stack.1: size=1, align=16, incoming=8
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @undef_argument {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rsp):
; IMPORT-NEXT: %2:state = g.arbitrary_state
; IMPORT-NEXT: %3:state, %4:x.gr64 = x.MOV64rm [@five@GOTPCREL] %2:state
; IMPORT-NEXT: %5:state, %6:x.gr64<sub_32bit> = x.MOV32rm [16(#1)] %0:state, %4:x.gr64
; IMPORT-NEXT: %7:state = g.frame_setup %0:state
; IMPORT-NEXT: %8:state = x.MOV32mr [stack +16] %5:state, %6:x.gr64<sub_32bit>, %7:state
; IMPORT-NEXT: %9:state, %10:x.gr64 = x.MOV64rm [(#1)] %8:state, %4:x.gr64
; IMPORT-NEXT: %11:state, %12:x.gr64 = x.MOV64rm [8(#1)] %8:state, %4:x.gr64
; IMPORT-NEXT: %13:state = g.state_join %9:state, %11:state
; IMPORT-NEXT: %14:state = x.MOV64mr [stack +8] %13:state, %12:x.gr64, %7:state
; IMPORT-NEXT: %15:state = x.MOV64mr [stack] %14:state, %10:x.gr64, %7:state
; IMPORT-NEXT: %16:state = x.CALL64pcrel32 [@by_value@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %15:state, %7:state
; IMPORT-NEXT: %17:x.gr64<sub_32bit> = x.MOV32ri [1]
; IMPORT-NEXT: %18:state = x.CALL64pcrel32 [@stop@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %16:state, %17:x.rdi<sub_32bit>, %7:state
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %18, %1
; IMPORT-NEXT: ^exit(%19:state, %20:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=24, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @widths {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.ymm0, %2:x.xmm1, %3:x.xmm2, %4:x.rsp):
; IMPORT-NEXT: %5:x.vr256<sub_xmm> = x.VADDPSrr %1:x.vr256<sub_xmm>, %2:x.vr128
; IMPORT-NEXT: %6:x.vr256 = x.VADDPSYrr %5:x.vr256, %3:x.vr128<in x.vr256>
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %0, %6, %4
; IMPORT-NEXT: ^exit(%7:state, %8:x.ymm0, %9:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @width_phi {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.ymm0, %2:x.xmm1, %3:x.rdi, %4:x.rsp):
; IMPORT-NEXT: %5:x.eflags = x.TEST8ri [1] %3:x.gr64<sub_8bit>
; IMPORT-NEXT: %6:state = g.frame_setup %0:state
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x40000000, 0x40000000)] %5:x.eflags
; IMPORT-NEXT: > ^join %0, %2
; IMPORT-NEXT: > ^then %0
; IMPORT-NEXT: ^then(%7:state):
; IMPORT-NEXT: %8:x.vr128 = x.VMOVAPSrr %1:x.vr256<sub_xmm>
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^join %7, %8
; IMPORT-NEXT: ^join(%9:state, %10:x.vr128):
; IMPORT-NEXT: %11:x.vr256<sub_xmm> = x.VMOVAPSrr %10:x.vr128
; IMPORT-NEXT: %12:state, %13:x.xmm0 = x.CALL64pcrel32 [@wide@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %9:state, %11:x.ymm0, %6:state
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %12, %13, %4
; IMPORT-NEXT: ^exit(%14:state, %15:x.xmm0, %16:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @width_loop {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.ymm0, %2:x.rdi, %3:x.rsp):
; IMPORT-NEXT: %4:state = g.frame_setup %0:state
; IMPORT-NEXT: %5:x.gr64<sub_32bit>, %6:x.eflags = x.MOV32r0
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^loop %0, %1
; IMPORT-NEXT: ^loop(%7:state, %8:x.vr256):
; IMPORT-NEXT: %9:state = x.CALL64pcrel32 [@stop@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %7:state, %5:x.rdi<sub_32bit>, %4:state
; IMPORT-NEXT: %10:x.eflags = x.TEST8ri [1] %2:x.gr64<sub_8bit>
; IMPORT-NEXT: %11:x.vr256<sub_xmm> = x.VMOVAPSrr %8:x.vr256<sub_xmm>
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x7c000000, 0x04000000)] %10:x.eflags
; IMPORT-NEXT: > ^loop %9, %11
; IMPORT-NEXT: > ^done %9
; IMPORT-NEXT: ^done(%12:state):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %12, %8, %3
; IMPORT-NEXT: ^exit(%13:state, %14:x.ymm0, %15:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @width_undef {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2" "frame-pointer"="none"
; IMPORT-NEXT: ^bb.0(%0:state, %1:x.xmm0, %2:x.ymm1, %3:x.rdi, %4:x.rsp):
; IMPORT-NEXT: %5:x.vr256 = g.arbitrary [x.vr256]
; IMPORT-NEXT: %6:x.vr256 = x.VPERM2F128rri [10] %2:x.vr256, %5:x.vr256
; IMPORT-NEXT: %7:state = x.VMOVAPSYmr [(#2)] %0:state, %6:x.vr256, %3:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %7, %1, %4
; IMPORT-NEXT: ^exit(%8:state, %9:x.xmm0, %10:x.rsp):
; IMPORT-NEXT: }

; REPORT: lindwurm: @width_refused: VADDSHZrr: operand of class fr16x at another width

; IMPORT-LABEL: func @flags_refused {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2,+fma" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rdx, %4:x.rcx, %5:x.xmm0, %6:x.r8, %7:x.rsp):
; IMPORT-NEXT: %8:state, %9:x.eflags = x.VPTESTrm [(#2)] %0:state, %5:x.vr128, %6:x.gr64
; IMPORT-NEXT: %10:x.gr64<sub_32bit>, %11:x.eflags = x.MOV32r0
; IMPORT-NEXT: %12:x.gr64<sub_8bit> = x.SETCCr [$x.equal] %9:x.eflags
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x30000000, 0x50000000)] %9:x.eflags
; IMPORT-NEXT: > ^else %8
; IMPORT-NEXT: > ^then %8
; IMPORT-NEXT: ^then(%13:state):
; IMPORT-NEXT: %14:x.gr64<sub_32bit> = x.SETCC32r [$x.equal] %10:x.gr64<sub_32bit>, %9:x.eflags
; IMPORT-NEXT: %15:x.eflags = x.TEST32rr %14:x.gr64<sub_32bit>, %14:x.gr64<sub_32bit>
; IMPORT-NEXT: %16:x.gr64, %17:x.eflags = x.SHRD64rri8 [1] %1:x.gr64, %2:x.gr64
; IMPORT-NEXT: %18:x.vr128 = x.VMOV64toPQIrr %16:x.gr64
; IMPORT-NEXT: %19:x.gr64, %20:x.eflags = x.SHLD64rri8 [63] %3:x.gr64, %2:x.gr64
; IMPORT-NEXT: %21:x.vr128 = x.VMOV64toPQIrr %19:x.gr64
; IMPORT-NEXT: %22:x.vr128 = x.VPUNPCKLQDQrr %18:x.vr128, %21:x.vr128
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x40000000, 0x40000000)] %15:x.eflags
; IMPORT-NEXT: > ^then.0 %13
; IMPORT-NEXT: > ^bb.2 %13
; IMPORT-NEXT: ^bb.2(%23:state):
; IMPORT-NEXT: %24:x.vr128 = x.V_SET0
; IMPORT-NEXT: %25:x.vr128 = x.VFMADD213PSr %24:x.vr128, %22:x.vr128, %24:x.vr128
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^then.1 %23, %25
; IMPORT-NEXT: ^then.0(%26:state):
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^then.1 %26, %22
; IMPORT-NEXT: ^then.1(%27:state, %28:x.vr128):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %27, %28, %7
; IMPORT-NEXT: ^else(%29:state):
; IMPORT-NEXT: %30:x.vr128 = x.V_SET0
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %29, %30, %7
; IMPORT-NEXT: ^exit(%31:state, %32:x.xmm0, %33:x.rsp):
; IMPORT-NEXT: }

; REPORT: lindwurm: @flags_refused: cannot schedule block ^then: cannot restore %8 %9 = VPTESTrm for %14 = SETCC32r after %10 %11 = MOV32r0: clobber requires an unsupported rematerialization

; IMPORT-LABEL: func @high_byte {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+movbe" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.r8, %4:x.rsp):
; IMPORT-NEXT: %5:state = x.MOV8mr [(#2)] %0:state, %2:x.gr64<sub_8bit>, %3:x.gr64
; IMPORT-NEXT: %6:x.gr64 = x.MOV64rr %2:x.gr64
; IMPORT-NEXT: %7:x.gr64 = x.MOV64rr %3:x.gr64
; IMPORT-NEXT: %8:state = x.MOV8mr_NOREX [5(#2)] %5:state, %6:x.gr64_abcd<sub_8bit_hi>, %7:x.gr64_norex
; IMPORT-NEXT: %9:state, %10:x.gr64<sub_16bit> = x.MOVBE16rm [(#1)] %8:state, %1:x.gr64
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.MOVZX32rr16 %10:x.gr64<sub_16bit>
; IMPORT-NEXT: %12:x.gr64<sub_32bit>, %13:x.eflags = x.MOV32r0
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %9, %11, %4
; IMPORT-NEXT: ^exit(%14:state, %15:x.rax, %16:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @high_and_low {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^bb.0(%0:state, %1:x.rdi, %2:x.rsp):
; IMPORT-NEXT: %3:x.gr64<sub_32bit>, %4:x.eflags = x.MOV32r0
; IMPORT-NEXT: %5:x.gr64<sub_32bit>, %6:x.eflags = x.SHR32ri [16] %1:x.gr64<sub_32bit>
; IMPORT-NEXT: %7:x.gr64<sub_32bit>, %8:x.eflags = x.XOR32rr %1:x.gr64<sub_32bit>, %5:x.gr64<sub_32bit>
; IMPORT-NEXT: %9:x.gr64_norex<sub_8bit>, %10:x.eflags = x.XOR8rr_NOREX %7:x.gr64_norex<sub_8bit>, %7:x.gr64_abcd<sub_8bit_hi>
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.SETCC32r [$x.not_parity] %3:x.gr64<sub_32bit>, %10:x.eflags
; IMPORT-NEXT: %12:x.gr64<sub_8bit> = x.SETCCr [$x.not_parity] %10:x.eflags
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %0, %11, %2
; IMPORT-NEXT: ^exit(%13:state, %14:x.rax, %15:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @pool_offset {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2,+avx2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.ymm0, %2:x.rsp):
; IMPORT-NEXT: %3:state = g.arbitrary_state
; IMPORT-NEXT: %4:x.vr128 = x.VEXTRACTI128rri [1] %1:x.vr256
; IMPORT-NEXT: %5:state, %6:x.vr128 = x.VPCMPEQBrm [@.LCPI21_0@RIPREL +16] %3:state, %4:x.vr128
; IMPORT-NEXT: %7:x.gr64<sub_32bit> = x.VMOVPDI2DIrr %6:x.vr128
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %0, %7, %2
; IMPORT-NEXT: ^exit(%8:state, %9:x.rax, %10:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @byval {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:x.gr64<sub_32bit> = x.MOV32ri [18]
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: %6:x.gr64 = x.LEA64r [stack] %5:state
; IMPORT-NEXT: %7:state, %8:x.rcx, %9:x.rdi, %10:x.rsi = x.REP_MOVSQ_64 %0:state, %4:x.rcx, %6:x.rdi, %1:x.rsi
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.MOV32ri [18]
; IMPORT-NEXT: %12:x.gr64 = x.LEA64r [stack] %5:state
; IMPORT-NEXT: %13:x.gr64, %14:x.eflags = x.ADD64ri32 [144] %12:x.gr64
; IMPORT-NEXT: %15:state, %16:x.rcx, %17:x.rdi, %18:x.rsi = x.REP_MOVSQ_64 %7:state, %11:x.rcx, %13:x.rdi, %1:x.rsi
; IMPORT-NEXT: %19:state = x.CALL64pcrel32 [@take_big@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %15:state, %2:x.rdi, %5:state
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %19, %3
; IMPORT-NEXT: ^exit(%20:state, %21:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=288, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @lea {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rdx, %4:x.rsp):
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: %6:x.gr64, %7:x.eflags = x.ADD64ri32 [5] %1:x.gr64
; IMPORT-NEXT: %8:x.gr64, %9:x.eflags = x.ADD64rr %1:x.gr64, %2:x.gr64
; IMPORT-NEXT: %10:x.gr64<sub_32bit>, %11:x.eflags = x.INC32r %3:x.gr64<sub_32bit>
; IMPORT-NEXT: %12:x.gr64<sub_32bit>, %13:x.eflags = x.DEC32r %3:x.gr64<sub_32bit>
; IMPORT-NEXT: %14:state = x.CALL64pcrel32 [@use4@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %0:state, %6:x.rdi, %8:x.rsi, %10:x.rdx<sub_32bit>, %12:x.rcx<sub_32bit>, %5:state
; IMPORT-NEXT: %15:x.gr64, %16:x.eflags = x.ADD64ri32 [7] %2:x.gr64
; IMPORT-NEXT: %17:x.gr64 = x.CMOV64rr [$x.equal] %16:x.eflags, %15:x.gr64, %2:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %17, %4
; IMPORT-NEXT: ^exit(%18:state, %19:x.rax, %20:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @dynamic dynamic_stack {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="all"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:x.eflags = x.TEST8ri [1] %2:x.gr64<sub_8bit>
; IMPORT-NEXT: %5:state = g.frame_setup %0:state
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x40000000, 0x40000000)] %4:x.eflags
; IMPORT-NEXT: > ^loop.preheader %0, %3
; IMPORT-NEXT: > ^array %0
; IMPORT-NEXT: ^array(%6:state):
; IMPORT-NEXT: %7:x.gr64, %8:state = x.MOV64rr %3:x.gr64, %6:state
; IMPORT-NEXT: %9:x.gr64 = x.LEA64r [15(,#0,8)] %1:x.gr64
; IMPORT-NEXT: %10:x.gr64, %11:x.eflags = x.AND64ri32 [-16] %9:x.gr64
; IMPORT-NEXT: %12:x.gr64, %13:x.eflags = x.SUB64rr %7:x.gr64, %10:x.gr64
; IMPORT-NEXT: %14:x.rsp, %15:state = x.MOV64rr %12:x.gr64, %8:state
; IMPORT-NEXT: %16:x.gr64<sub_32bit>, %17:x.eflags = x.MOV32r0
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^fill %15, %16
; IMPORT-NEXT: ^fill(%18:state, %19:x.gr64):
; IMPORT-NEXT: %20:state = x.MOV64mr [(#2,#3,8)] %18:state, %19:x.gr64, %12:x.gr64, %19:x.gr64
; IMPORT-NEXT: %21:x.gr64, %22:x.eflags = x.INC64r %19:x.gr64
; IMPORT-NEXT: %23:x.eflags = x.CMP64rr %1:x.gr64, %21:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x7c000000, 0x04000000)] %23:x.eflags
; IMPORT-NEXT: > ^fill %20, %21
; IMPORT-NEXT: > ^loop.preheader %20, %14
; IMPORT-NEXT: ^loop.preheader(%24:state, %25:x.rsp):
; IMPORT-NEXT: %26:x.gr64<sub_32bit>, %27:x.eflags = x.MOV32r0
; IMPORT-NEXT: %28:x.gr64<sub_32bit> = x.MOV32ri [18]
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^loop %24, %25, %26
; IMPORT-NEXT: ^loop(%29:state, %30:x.rsp, %31:x.gr64):
; IMPORT-NEXT: %32:x.gr64, %33:state = x.MOV64rr %30:x.gr64, %29:state
; IMPORT-NEXT: %34:x.gr64, %35:state = x.MOV64rr %30:x.gr64, %33:state
; IMPORT-NEXT: %36:x.gr64, %37:x.eflags = x.SHL64ri [4] %31:x.gr64
; IMPORT-NEXT: %38:x.gr64 = x.LEA64r [(#0,#1,8)] %36:x.gr64, %36:x.gr64
; IMPORT-NEXT: %39:x.gr64, %40:x.eflags = x.SUB64rr %34:x.gr64, %38:x.gr64
; IMPORT-NEXT: %41:x.rsp, %42:state = x.MOV64rr %39:x.gr64, %35:state
; IMPORT-NEXT: %43:x.gr64, %44:state = x.LEA64r [stack] %5:state, %42:state
; IMPORT-NEXT: %45:state, %46:x.rcx, %47:x.rdi, %48:x.rsi = x.REP_MOVSQ_64 %44:state, %28:x.rcx, %43:x.rdi, %39:x.rsi
; IMPORT-NEXT: %49:x.gr64, %50:state = x.LEA64r [stack] %5:state, %45:state
; IMPORT-NEXT: %51:x.gr64, %52:x.eflags = x.ADD64ri32 [144] %49:x.gr64
; IMPORT-NEXT: %53:state, %54:x.rcx, %55:x.rdi, %56:x.rsi = x.REP_MOVSQ_64 %50:state, %28:x.rcx, %51:x.rdi, %39:x.rsi
; IMPORT-NEXT: %57:state = x.CALL64pcrel32 [@take_big@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %53:state, %31:x.rdi, %5:state
; IMPORT-NEXT: %58:x.rsp, %59:state = x.MOV64rr %32:x.gr64, %57:state
; IMPORT-NEXT: %60:x.gr64, %61:x.eflags = x.INC64r %31:x.gr64
; IMPORT-NEXT: %62:x.eflags = x.CMP64rr %1:x.gr64, %60:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x7c000000, 0x04000000)] %62:x.eflags
; IMPORT-NEXT: > ^loop %59, %58, %60
; IMPORT-NEXT: > ^exit %59
; IMPORT-NEXT: ^exit(%63:state):
; IMPORT-NEXT: %64:x.eflags = x.TEST8ri [1] %2:x.gr64<sub_8bit>
; IMPORT-NEXT: x.JCC_1 [$x.equal, probabilities=(0x40000000, 0x40000000)] %64:x.eflags
; IMPORT-NEXT: > ^return %63
; IMPORT-NEXT: > ^tail %63
; IMPORT-NEXT: ^tail(%65:state):
; IMPORT-NEXT: %66:x.gr64<sub_32bit>, %67:x.eflags = x.MOV32r0
; IMPORT-NEXT: %68:state, %69:x.rax = x.TAILJMPd64 [@callee@PLT] %65:state, %1:x.rdi, %66:x.rsi<sub_32bit>
; IMPORT-NEXT: > ^exit.0 %68, %69, %58
; IMPORT-NEXT: ^return(%70:state):
; IMPORT-NEXT: %71:x.gr64<sub_32bit>, %72:x.eflags = x.MOV32r0
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit.0 %70, %71, %58
; IMPORT-NEXT: ^exit.0(%73:state, %74:x.rax, %75:x.rsp):
; IMPORT-NEXT: frame {
; IMPORT-NEXT: stack: size=288, align=16, outgoing=0
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @insert_byte {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:state, %5:x.gr64<sub_32bit> = x.MOV32rm [(#1)] %0:state, %1:x.gr64
; IMPORT-NEXT: %6:state, %7:x.gr64<sub_8bit> = x.MOV8rm [(#1)] %0:state, %2:x.gr64
; IMPORT-NEXT: %8:state = g.state_join %4:state, %6:state
; IMPORT-NEXT: %9:x.gr64<sub_32bit>, %10:x.eflags = x.AND32ri [-256] %5:x.gr64<sub_32bit>
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.MOVZX32rr8 %7:x.gr64<sub_8bit>
; IMPORT-NEXT: %12:x.gr64<sub_32bit>, %13:x.eflags = x.OR32rr %9:x.gr64<sub_32bit>, %11:x.gr64<sub_32bit>
; IMPORT-NEXT: %14:state = x.MOV32mr [(#2)] %8:state, %12:x.gr64<sub_32bit>, %2:x.gr64
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %14, %3
; IMPORT-NEXT: ^exit(%15:state, %16:x.rsp):
; IMPORT-NEXT: }

; IMPORT-LABEL: func @two_logs {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.xmm0, %2:x.xmm1, %3:x.rsp):
; IMPORT-NEXT: %4:state = g.frame_setup %0:state
; IMPORT-NEXT: %5:state, %6:x.xmm0 = x.CALL64pcrel32 [@log@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %0:state, %1:x.xmm0, %4:state
; IMPORT-NEXT: %7:state, %8:x.xmm0 = x.CALL64pcrel32 [@log@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %5:state, %2:x.xmm0, %4:state
; IMPORT-NEXT: %9:x.vr128 = x.ADDSDrr %6:x.vr128, %8:x.vr128
; IMPORT-NEXT: %10:state, %11:x.xmm0 = x.CALL64pcrel32 [@log@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %7:state, %9:x.xmm0, %4:state
; IMPORT-NEXT: %12:x.vr128 = x.ADDSDrr %11:x.vr128, %1:x.vr128
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %10, %12, %3
; IMPORT-NEXT: ^exit(%13:state, %14:x.xmm0, %15:x.rsp):
; IMPORT-NEXT: }

; REPORT: lindwurm: @refused: inline assembly

; REPORT: lindwurm: @strict: strict floating-point semantics

; IMPORT-LABEL: func @table_in_loop {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.rdi, %2:x.rsi, %3:x.rsp):
; IMPORT-NEXT: %4:x.gr64, %5:x.eflags = x.DEC64r %1:x.gr64
; IMPORT-NEXT: %6:x.gr64 = x.LEA64r [jt(0)@RIPREL]
; IMPORT-NEXT: %7:state = g.frame_setup %0:state
; IMPORT-NEXT: %8:x.gr64<sub_32bit> = x.MOV32ri [3]
; IMPORT-NEXT: %9:x.gr64<sub_32bit> = x.MOV32ri [7]
; IMPORT-NEXT: %10:x.gr64<sub_32bit> = x.MOV32ri [11]
; IMPORT-NEXT: %11:x.gr64<sub_32bit> = x.MOV32ri [13]
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^loop %0, %2
; IMPORT-NEXT: ^loop(%12:state, %13:x.gr64):
; IMPORT-NEXT: %14:x.eflags = x.CMP64ri32 [3] %4:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.above, probabilities=(0x19999998, 0x66666668)] %14:x.eflags
; IMPORT-NEXT: > ^latch %12
; IMPORT-NEXT: > ^loop.0 %12
; IMPORT-NEXT: ^loop.0(%15:state):
; IMPORT-NEXT: %16:state, %17:x.gr64 = x.MOVSX64rm32 [(#1,#2,4)] %15:state, %6:x.gr64, %4:x.gr64
; IMPORT-NEXT: %18:x.gr64, %19:x.eflags = x.ADD64rr %6:x.gr64, %17:x.gr64
; IMPORT-NEXT: x.JMP64r [probabilities=(0x20000000, 0x20000000, 0x20000000, 0x20000000)] %18:x.gr64
; IMPORT-NEXT: > ^a %16
; IMPORT-NEXT: > ^b %16
; IMPORT-NEXT: > ^c %16
; IMPORT-NEXT: > ^d %16
; IMPORT-NEXT: ^a(%20:state):
; IMPORT-NEXT: %21:state = x.CALL64pcrel32 [@use_table@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %20:state, %8:x.rdi, %7:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^latch %21
; IMPORT-NEXT: ^b(%22:state):
; IMPORT-NEXT: %23:state = x.CALL64pcrel32 [@use_table@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %22:state, %9:x.rdi, %7:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^latch %23
; IMPORT-NEXT: ^c(%24:state):
; IMPORT-NEXT: %25:state = x.CALL64pcrel32 [@use_table@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %24:state, %10:x.rdi, %7:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^latch %25
; IMPORT-NEXT: ^d(%26:state):
; IMPORT-NEXT: %27:state = x.CALL64pcrel32 [@use_table@PLT, 0x5e7ffff0fffffffffffffffffffffffffffffe7fffffffffffffe001fffffef9ffffffffffffffc3] %26:state, %11:x.rdi, %7:state
; IMPORT-NEXT: x.JMP_1
; IMPORT-NEXT: > ^latch %27
; IMPORT-NEXT: ^latch(%28:state):
; IMPORT-NEXT: %29:x.gr64, %30:x.eflags = x.DEC64r %13:x.gr64
; IMPORT-NEXT: x.JCC_1 [$x.not_equal, probabilities=(0x7c000000, 0x04000000)] %30:x.eflags
; IMPORT-NEXT: > ^loop %28, %29
; IMPORT-NEXT: > ^exit %28
; IMPORT-NEXT: ^exit(%31:state):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit.0 %31, %3
; IMPORT-NEXT: ^exit.0(%32:state, %33:x.rsp):
; IMPORT-NEXT: jump_tables {
; IMPORT-NEXT: 0: ^loop.0, 0, 1, 2, 3
; IMPORT-NEXT: }
; IMPORT-NEXT: }

; IMPORT-LABEL: func @exp {
; IMPORT-NEXT: attributes "target-cpu"="" "tune-cpu"="" "target-features"="+64bit-mode,-32bit-mode,-16bit-mode,+sse2" "frame-pointer"="none"
; IMPORT-NEXT: ^entry(%0:state, %1:x.xmm0, %2:x.rsp):
; IMPORT-NEXT: x.RET [0]
; IMPORT-NEXT: > ^exit %0, %1, %2
; IMPORT-NEXT: ^exit(%3:state, %4:x.xmm0, %5:x.rsp):
; IMPORT-NEXT: }

; REPORT: lindwurm: @private_exp: CALL64pcrel32: two symbols of one name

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
; EXPORT: JMP_1 %bb.3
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
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.done:
; EXPORT-NEXT: liveins: $rdi
; EXPORT: TCRETURNdi64 target-flags(x86-plt) @callee, 0, csr_64, implicit $rsp, implicit $ssp, implicit $rdi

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

; EXPORT-LABEL: name:            shared_table
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.4(0x2aaaaaab), %bb.1(0x55555555)
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: CMP64ri32 $rdi, 5, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.4, 4, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.entry:
; EXPORT-NEXT: successors: %bb.2(0x3fffffff), %bb.3(0x40000001)
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: CMP64ri32 $rdi, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.2, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.2:
; EXPORT-NEXT: successors: %bb.5(0x80000000)
; EXPORT-NEXT: liveins: $rsi
; EXPORT: JMP_1 %bb.5
; EXPORT: bb.3.one:
; EXPORT-NEXT: successors: %bb.6(0x20000000), %bb.7(0x20000000), %bb.8(0x20000000), %bb.9(0x20000000)
; EXPORT-NEXT: liveins: $rsi
; EXPORT: $rsi = LEA64r $rsi, 2, $rsi, 0, $noreg
; EXPORT-NEXT: $rax = LEA64r $rip, 1, $noreg, %jump-table.1, $noreg
; EXPORT-NEXT: $rsi = MOVSX64rm32 $rax, 4, $rsi, 0, $noreg
; EXPORT-NEXT: $rax = ADD64rr $rax, $rsi, implicit-def dead $eflags
; EXPORT-NEXT: JMP64r $rax
; EXPORT: bb.4.five:
; EXPORT-NEXT: successors: %bb.5(0x80000000)
; EXPORT-NEXT: liveins: $rsi
; EXPORT: $rsi = ADD64ri32 $rsi, 5, implicit-def dead $eflags
; EXPORT-NEXT: JMP_1 %bb.5
; EXPORT: bb.5.sw:
; EXPORT-NEXT: successors: %bb.6(0x20000000), %bb.7(0x20000000), %bb.8(0x20000000), %bb.9(0x20000000)
; EXPORT-NEXT: liveins: $rsi
; EXPORT: $rax = LEA64r $rip, 1, $noreg, %jump-table.1, $noreg
; EXPORT-NEXT: $rsi = MOVSX64rm32 $rax, 4, $rsi, 0, $noreg
; EXPORT-NEXT: $rax = ADD64rr $rax, $rsi, implicit-def dead $eflags
; EXPORT-NEXT: JMP64r $rax
; EXPORT: bb.6.a:
; EXPORT-NEXT: $eax = MOV32ri 1
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.7.b:
; EXPORT-NEXT: $eax = MOV32ri 7
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.8.c:
; EXPORT-NEXT: $eax = MOV32ri 3
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.9.e:
; EXPORT-NEXT: $eax = MOV32ri 4
; EXPORT-NEXT: RET 0, implicit $rax

; EXPORT-LABEL: name:            hoisted_table
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.4(0x7c000000), %bb.1(0x02000000), %bb.2(0x02000000), %bb.3(0x00000000)
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: %1:gr64 = COPY $rsi
; EXPORT-NEXT: %0:gr64_nosp = COPY $rdi
; EXPORT-NEXT: %16:gr64 = LEA64r $rip, 1, $noreg, %jump-table.0, $noreg
; EXPORT-NEXT: %17:gr64 = MOVSX64rm32 %16, 4, %0, 0, $noreg :: (load (s32) from jump-table)
; EXPORT-NEXT: %18:gr64 = ADD64rr %16, %17, implicit-def dead $eflags
; EXPORT-NEXT: JMP64r %18
; EXPORT: bb.1.one:
; EXPORT-NEXT: $rax = MOV32ri64 1
; EXPORT-NEXT: RET 0, $rax
; EXPORT: bb.2.two:
; EXPORT-NEXT: $rax = MOV32ri64 2
; EXPORT-NEXT: RET 0, $rax
; EXPORT: bb.3.none:
; EXPORT-NEXT: successors:
; EXPORT: bb.4.latch:
; EXPORT-NEXT: successors: %bb.4(0x7c000000), %bb.1(0x02000000), %bb.2(0x02000000), %bb.3(0x00000000)
; EXPORT: MOV8mi %1, 1, $noreg, 0, $noreg, 0 :: (volatile store (s8) into %ir.p)
; EXPORT-NEXT: JMP64r %18

; EXPORT-LABEL: name:            ordered
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi
; EXPORT: $eax = MOV32rm $rdi, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $eax = ADD32rm $eax, $rdi, 1, $noreg, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $eax

; EXPORT-LABEL: name:            invoke
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.5(0x7ffff800), %bb.2(0x00000800)
; EXPORT-NEXT: liveins: $edi
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @may_throw, csr_64, implicit $rsp, implicit $ssp, implicit $edi, implicit-def $eax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.5
; EXPORT: bb.1.done:
; EXPORT-NEXT: liveins: $eax
; EXPORT: RET 0, implicit $eax
; EXPORT: bb.2.pad (landing-pad):
; EXPORT-NEXT: successors: %bb.4(0x00000800), %bb.3(0x7ffff800)
; EXPORT-NEXT: liveins: $edx, $rax
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: CMP32ri $edx, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.4, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.catch:
; EXPORT-NEXT: liveins: $rax
; EXPORT: $rdi = MOV64rr $rax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @__cxa_begin_catch, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit-def dead $rax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @__cxa_end_catch, csr_64, implicit $rsp, implicit $ssp
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $eax = MOV32ri -1
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.4.resume:
; EXPORT-NEXT: successors:
; EXPORT-NEXT: liveins: $rax
; EXPORT: $rdi = MOV64rr $rax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @_Unwind_Resume, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT: bb.5.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $eax
; EXPORT: JMP_1 %bb.1

; EXPORT-LABEL: name:            pad_phi
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.4(0x7ffff800), %bb.5(0x00000800)
; EXPORT-NEXT: liveins: $edi
; EXPORT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $edi
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @may_throw, csr_64, implicit $rsp, implicit $ssp, implicit $edi, implicit-def $eax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.4
; EXPORT: bb.1.next:
; EXPORT-NEXT: successors: %bb.6(0x7ffff800), %bb.7(0x00000800)
; EXPORT-NEXT: liveins: $eax
; EXPORT: $edi = MOV32rr $eax
; EXPORT-NEXT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $eax
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @may_throw, csr_64, implicit $rsp, implicit $ssp, implicit $edi, implicit-def $eax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.6
; EXPORT: bb.2.done:
; EXPORT-NEXT: liveins: $eax
; EXPORT: RET 0, implicit $eax
; EXPORT: bb.3.pad:
; EXPORT-NEXT: successors:
; EXPORT-NEXT: liveins: $rax
; EXPORT: $rcx = MOV64rm $rip, 1, $noreg, target-flags(x86-gotpcrel) @g, $noreg
; EXPORT-NEXT: $edx = MOV32rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr $rcx, 1, $noreg, 0, $noreg, $edx
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @_Unwind_Resume, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT: bb.4.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $eax
; EXPORT: JMP_1 %bb.1
; EXPORT: bb.5.pad (landing-pad):
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: $ecx = MOV32rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.6.next:
; EXPORT-NEXT: successors: %bb.2(0x80000000)
; EXPORT-NEXT: liveins: $eax
; EXPORT: JMP_1 %bb.2
; EXPORT: bb.7.pad (landing-pad):
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: $ecx = MOV32rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.3

; EXPORT-LABEL: name:            preserved
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.3(0x7ffff800), %bb.2(0x00000800)
; EXPORT-NEXT: liveins: $rdi, $rdx, $rsi
; EXPORT: $rsi = LEA64r $rsi, 2, $rsi, 0, $noreg
; EXPORT-NEXT: $rcx = LEA64r $rdx, 4, $rdx, 0, $noreg
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @preserving, CustomRegMask($bh,$bl,$bp,$bph,$bpl,$bx,$ch,$cl,$cx,$dh,$di,$dih,$dil,$dl,$dx,$ebp,$ebx,$ecx,$edi,$edx,$esi,$hbp,$hbx,$hcx,$hdi,$hdx,$hsi,$rbp,$rbx,$rcx,$rdi,$rdx,$rsi,$si,$sih,$sil,$r8,$r9,$r10,$r12,$r13,$r14,$r15,$r8b,$r9b,$r10b,$r12b,$r13b,$r14b,$r15b,$r8bh,$r9bh,$r10bh,$r12bh,$r13bh,$r14bh,$r15bh,$r8d,$r9d,$r10d,$r12d,$r13d,$r14d,$r15d,$r8w,$r9w,$r10w,$r12w,$r13w,$r14w,$r15w,$r8wh,$r9wh,$r10wh,$r12wh,$r13wh,$r14wh,$r15wh), implicit $rsp, implicit $ssp, implicit $rdi, implicit-def $rax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.1.ok:
; EXPORT-NEXT: liveins: $rax, $rcx, $rsi
; EXPORT: $rax = ADD64rr $rax, $rsi, implicit-def dead $eflags
; EXPORT-NEXT: $rax = ADD64rr $rax, $rcx, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $rax
; EXPORT: bb.2.pad (landing-pad):
; EXPORT-NEXT: successors:
; EXPORT-NEXT: liveins: $rax, $rcx, $rsi
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: $rsi = XOR64rr $rsi, $rcx, implicit-def dead $eflags
; EXPORT-NEXT: $rcx = MOV64rm $rip, 1, $noreg, target-flags(x86-gotpcrel) @sink, $noreg
; EXPORT-NEXT: MOV64mr $rcx, 1, $noreg, 0, $noreg, $rsi
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @_Unwind_Resume, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT: bb.3.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $rax, $rcx, $rsi
; EXPORT: JMP_1 %bb.1

; EXPORT-LABEL: name:            pad_move
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.4(0x7ffff800), %bb.5(0x00000800)
; EXPORT-NEXT: liveins: $edi
; EXPORT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $edi
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @may_throw, csr_64, implicit $rsp, implicit $ssp, implicit $edi, implicit-def $eax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.4
; EXPORT: bb.1.next:
; EXPORT-NEXT: successors: %bb.6(0x7ffff800), %bb.7(0x00000800)
; EXPORT-NEXT: liveins: $eax
; EXPORT: $edi = MOV32rr $eax
; EXPORT-NEXT: MOV32mr %stack.1, 1, $noreg, 0, $noreg, $eax
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @may_throw, csr_64, implicit $rsp, implicit $ssp, implicit $edi, implicit-def $eax
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: JMP_1 %bb.6
; EXPORT: bb.2.done:
; EXPORT-NEXT: liveins: $eax
; EXPORT: $eax = ADD32rm $eax, %stack.1, 1, $noreg, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: $eax = ADD32rm $eax, %stack.0, 1, $noreg, 0, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: RET 0, implicit $eax
; EXPORT: bb.3.pad:
; EXPORT-NEXT: successors:
; EXPORT-NEXT: liveins: $rax
; EXPORT: $rcx = MOV64rm $rip, 1, $noreg, target-flags(x86-gotpcrel) @g, $noreg
; EXPORT-NEXT: $edx = MOV32rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr $rcx, 1, $noreg, 0, $noreg, $edx
; EXPORT-NEXT: $rdi = MOV64rr $rax
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @_Unwind_Resume, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT: bb.4.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $eax
; EXPORT: JMP_1 %bb.1
; EXPORT: bb.5.pad (landing-pad):
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: $ecx = MOV32rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.6.next:
; EXPORT-NEXT: successors: %bb.2(0x80000000)
; EXPORT-NEXT: liveins: $eax
; EXPORT: JMP_1 %bb.2
; EXPORT: bb.7.pad (landing-pad):
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: EH_LABEL <mcsymbol >
; EXPORT-NEXT: $ecx = MOV32rm %stack.1, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV32mr %stack.0, 1, $noreg, 0, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.3

; EXPORT-LABEL: name:            varargs
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.2(0x40000000), %bb.1(0x40000000)
; EXPORT-NEXT: liveins: $al, $rcx, $rdx, $rsi, $r8, $r9, $xmm0, $xmm1, $xmm2, $xmm3, $xmm4, $xmm5, $xmm6, $xmm7
; EXPORT: VASTART_SAVE_XMM_REGS $al, %stack.1, 1, $noreg, 0, $noreg, 48, $xmm0, $xmm1, $xmm2, $xmm3, $xmm4, $xmm5, $xmm6, $xmm7, implicit-def dead $eflags
; EXPORT-NEXT: MOV64mr %stack.1, 1, $noreg, 8, $noreg, $rsi
; EXPORT-NEXT: MOV64mr %stack.1, 1, $noreg, 16, $noreg, $rdx
; EXPORT-NEXT: MOV64mr %stack.1, 1, $noreg, 24, $noreg, $rcx
; EXPORT-NEXT: MOV64mr %stack.1, 1, $noreg, 32, $noreg, $r8
; EXPORT-NEXT: MOV64mr %stack.1, 1, $noreg, 40, $noreg, $r9
; EXPORT-NEXT: $rax = MOV64ri 206158430216
; EXPORT-NEXT: MOV64mr %stack.0.ap, 1, $noreg, 0, $noreg, $rax
; EXPORT-NEXT: $rax = LEA64r %fixed-stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV64mr %stack.0.ap, 1, $noreg, 8, $noreg, $rax
; EXPORT-NEXT: $rax = LEA64r %stack.1, 1, $noreg, 0, $noreg
; EXPORT-NEXT: MOV64mr %stack.0.ap, 1, $noreg, 16, $noreg, $rax
; EXPORT-NEXT: $eax = MOV32rm %stack.0.ap, 1, $noreg, 0, $noreg
; EXPORT-NEXT: CMP32ri $eax, 48, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.2, 3, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.entry:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: $ecx = LEA64_32r $rax, 1, $noreg, 8, $noreg
; EXPORT-NEXT: $rax = ADD64rm $rax, %stack.0.ap, 1, $noreg, 16, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: MOV32mr %stack.0.ap, 1, $noreg, 0, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.2.entry:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT: $rax = MOV64rm %stack.0.ap, 1, $noreg, 8, $noreg
; EXPORT-NEXT: $rcx = LEA64r $rax, 1, $noreg, 8, $noreg
; EXPORT-NEXT: MOV64mr %stack.0.ap, 1, $noreg, 8, $noreg, $rcx
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.entry:
; EXPORT-NEXT: successors: %bb.5(0x40000000), %bb.4(0x40000000)
; EXPORT-NEXT: liveins: $rax
; EXPORT: $xmm0 = CVTSI2SDrm $rax, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $eax = MOV32rm %stack.0.ap, 1, $noreg, 4, $noreg
; EXPORT-NEXT: CMP32ri $eax, 176, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.5, 3, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.4
; EXPORT: bb.4.entry:
; EXPORT-NEXT: successors: %bb.6(0x80000000)
; EXPORT-NEXT: liveins: $rax, $xmm0
; EXPORT: $ecx = LEA64_32r $rax, 1, $noreg, 16, $noreg
; EXPORT-NEXT: $rax = ADD64rm $rax, %stack.0.ap, 1, $noreg, 16, $noreg, implicit-def dead $eflags
; EXPORT-NEXT: MOV32mr %stack.0.ap, 1, $noreg, 4, $noreg, $ecx
; EXPORT-NEXT: JMP_1 %bb.6
; EXPORT: bb.5.entry:
; EXPORT-NEXT: successors: %bb.6(0x80000000)
; EXPORT-NEXT: liveins: $xmm0
; EXPORT: $rax = MOV64rm %stack.0.ap, 1, $noreg, 8, $noreg
; EXPORT-NEXT: $rcx = LEA64r $rax, 1, $noreg, 8, $noreg
; EXPORT-NEXT: MOV64mr %stack.0.ap, 1, $noreg, 8, $noreg, $rcx
; EXPORT-NEXT: JMP_1 %bb.6
; EXPORT: bb.6.entry:
; EXPORT-NEXT: liveins: $rax, $xmm0
; EXPORT: $xmm0 = ADDSDrm $xmm0, $rax, 1, $noreg, 0, $noreg, implicit $mxcsr
; EXPORT-NEXT: RET 0, implicit $xmm0

; EXPORT-LABEL: name:            undef_argument
; EXPORT: bb.0.entry:
; EXPORT-NEXT: $rax = MOV64rm $rip, 1, $noreg, target-flags(x86-gotpcrel) @five, $noreg
; EXPORT-NEXT: $ecx = MOV32rm $rax, 1, $noreg, 16, $noreg
; EXPORT-NEXT: MOV32mr $rsp, 1, $noreg, 16, $noreg, $ecx
; EXPORT-NEXT: $rcx = MOV64rm $rax, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rax = MOV64rm $rax, 1, $noreg, 8, $noreg
; EXPORT-NEXT: MOV64mr $rsp, 1, $noreg, 8, $noreg, $rax
; EXPORT-NEXT: MOV64mr $rsp, 1, $noreg, 0, $noreg, $rcx
; EXPORT-NEXT: ADJCALLSTACKDOWN64 24, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @by_value, csr_64, implicit $rsp, implicit $ssp
; EXPORT-NEXT: ADJCALLSTACKUP64 24, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $edi = MOV32ri 1
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @stop, csr_64, implicit $rsp, implicit $ssp, implicit $edi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            widths
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $xmm0, $xmm1, $ymm2
; EXPORT: $xmm0 = VADDPSrr $xmm0, $xmm1, implicit $mxcsr
; EXPORT-NEXT: $ymm0 = VADDPSYrr $ymm0, $ymm2, implicit $mxcsr
; EXPORT-NEXT: RET 0, implicit $ymm0

; EXPORT-LABEL: name:            width_phi
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x40000000), %bb.2(0x40000000)
; EXPORT-NEXT: liveins: $dil, $xmm0, $xmm1
; EXPORT: TEST8ri $dil, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.1, 4, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.2
; EXPORT: bb.1:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $xmm1
; EXPORT: JMP_1 %bb.3
; EXPORT: bb.2.then:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $xmm0
; EXPORT: $xmm1 = VMOVAPSrr $xmm0
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.join:
; EXPORT-NEXT: liveins: $xmm1
; EXPORT: $xmm0 = VMOVAPSrr $xmm1
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @wide, csr_64, implicit $rsp, implicit $ssp, implicit $ymm0, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: RET 0, implicit $xmm0

; EXPORT-LABEL: name:            width_loop
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $edi, $ymm0
; EXPORT: VMOVUPSYmr %stack.0, 1, $noreg, 0, $noreg, $ymm0
; EXPORT-NEXT: $ebp = MOV32rr $edi
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.loop:
; EXPORT-NEXT: successors: %bb.2(0x7c000000), %bb.3(0x04000000)
; EXPORT-NEXT: liveins: $bpl
; EXPORT: $edi = MOV32ri 0
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @stop, csr_64, implicit $rsp, implicit $ssp, implicit $edi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $ymm0 = VMOVUPSYrm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $xmm1 = VMOVAPSrr $xmm0
; EXPORT-NEXT: TEST8ri $bpl, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.2, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.2:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $bpl, $ymm1
; EXPORT: VMOVUPSYmr %stack.0, 1, $noreg, 0, $noreg, $ymm1
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.3.done:
; EXPORT-NEXT: liveins: $ymm0
; EXPORT: RET 0, implicit $ymm0

; EXPORT-LABEL: name:            width_undef
; EXPORT: bb.0 (%ir-block.0):
; EXPORT-NEXT: liveins: $rdi, $xmm0, $ymm1
; EXPORT: $ymm1 = VPERM2F128rri $ymm1, undef $ymm1, 10
; EXPORT-NEXT: VMOVAPSYmr $rdi, 1, $noreg, 0, $noreg, $ymm1
; EXPORT-NEXT: RET 0, implicit $xmm0

; EXPORT-LABEL: name:            width_refused
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $ymm0, $xmm1
; EXPORT: %1:fr16x = COPY $xmm1
; EXPORT-NEXT: %0:vr256x = COPY $ymm0
; EXPORT-NEXT: %2:vr128x = COPY %0.sub_xmm
; EXPORT-NEXT: %4:fr16x = nofpexcept VADDSHZrr %2, %1, implicit $mxcsr
; EXPORT-NEXT: $xmm0 = COPY %4
; EXPORT-NEXT: RET 0, $xmm0

; EXPORT-LABEL: name:            flags_refused
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x50000000), %bb.5(0x30000000)
; EXPORT-NEXT: liveins: $rdi, $rsi, $rdx, $rcx, $xmm0, $r8
; EXPORT: %6:gr64 = COPY $r8
; EXPORT-NEXT: %5:vr128 = COPY $xmm0
; EXPORT-NEXT: %3:gr64 = COPY $rdx
; EXPORT-NEXT: %2:gr64 = COPY $rsi
; EXPORT-NEXT: %1:gr64 = COPY $rdi
; EXPORT-NEXT: %21:gr32 = MOV32r0 implicit-def dead $eflags
; EXPORT-NEXT: VPTESTrm %5, %6, 1, $noreg, 0, $noreg, implicit-def $eflags :: (load (s128) from %ir.p)
; EXPORT-NEXT: %11:gr8 = SETCCr 4, implicit $eflags
; EXPORT-NEXT: JCC_1 %bb.5, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.then:
; EXPORT-NEXT: successors: %bb.3(0x40000000), %bb.2(0x40000000)
; EXPORT: %0:gr32 = INSERT_SUBREG %21, %11, %subreg.sub_8bit
; EXPORT-NEXT: %13:gr64 = SHLD64rri8 %3, %2, 63, implicit-def dead $eflags
; EXPORT-NEXT: %14:gr64 = SHRD64rri8 %1, %2, 1, implicit-def dead $eflags
; EXPORT-NEXT: %15:vr128 = VMOV64toPQIrr %14
; EXPORT-NEXT: %16:vr128 = VMOV64toPQIrr %13
; EXPORT-NEXT: %17:vr128 = VPUNPCKLQDQrr %15, %16
; EXPORT-NEXT: TEST32rr %0, %0, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.3, 4, implicit $eflags
; EXPORT: bb.2:
; EXPORT-NEXT: successors: %bb.4(0x80000000)
; EXPORT: %18:vr128 = V_SET0
; EXPORT-NEXT: %19:vr128 = nofpexcept VFMADD213PSr %18, %17, %18, implicit $mxcsr
; EXPORT-NEXT: JMP_1 %bb.4
; EXPORT: bb.3.then:
; EXPORT-NEXT: successors: %bb.4(0x80000000)
; EXPORT: bb.4.then:
; EXPORT-NEXT: %20:vr128 = PHI %17, %bb.3, %19, %bb.2
; EXPORT-NEXT: $xmm0 = COPY %20
; EXPORT-NEXT: RET 0, $xmm0
; EXPORT: bb.5.else:
; EXPORT-NEXT: %12:vr128 = V_SET0
; EXPORT-NEXT: $xmm0 = COPY %12
; EXPORT-NEXT: RET 0, $xmm0

; EXPORT-LABEL: name:            high_byte
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rsi, $r8
; EXPORT: MOV8mr $r8, 1, $noreg, 0, $noreg, $sil
; EXPORT-NEXT: $rax = MOV64rr $rsi
; EXPORT-NEXT: $rcx = MOV64rr $r8
; EXPORT-NEXT: MOV8mr_NOREX $rcx, 1, $noreg, 5, $noreg, $ah
; EXPORT-NEXT: $di = MOVBE16rm $rdi, 1, $noreg, 0, $noreg, implicit-def $rdi
; EXPORT-NEXT: $eax = MOVZX32rr16 $di
; EXPORT-NEXT: RET 0, implicit $eax

; EXPORT-LABEL: name:            high_and_low
; EXPORT: bb.0 (%ir-block.0):
; EXPORT-NEXT: liveins: $edi
; EXPORT: $eax = MOV32rr $edi
; EXPORT-NEXT: $eax = SHR32ri $eax, 16, implicit-def dead $eflags
; EXPORT-NEXT: $eax = XOR32rr $eax, $edi, implicit-def dead $eflags
; EXPORT-NEXT: dead $al = XOR8rr_NOREX $al, $ah, implicit-def $eflags, implicit-def dead $rax
; EXPORT-NEXT: $eax = MOV32ri 0
; EXPORT-NEXT: $al = SETCCr 11, implicit $eflags
; EXPORT-NEXT: RET 0, implicit $eax

; EXPORT-LABEL: name:            pool_offset
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $ymm0
; EXPORT: $xmm0 = VEXTRACTI128rri $ymm0, 1
; EXPORT-NEXT: $xmm0 = VPCMPEQBrm $xmm0, $rip, 1, $noreg, %const.0 + 16, $noreg
; EXPORT-NEXT: $eax = VMOVPDI2DIrr $xmm0
; EXPORT-NEXT: RET 0, implicit $al

; EXPORT-LABEL: name:            byval
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: $ecx = MOV32ri 18
; EXPORT-NEXT: $rax = MOV64rr $rdi
; EXPORT-NEXT: $rdi = LEA64r $rsp, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rdx = MOV64rr $rsi
; EXPORT-NEXT: $rsi = MOV64rr $rax
; EXPORT-NEXT: REP_MOVSQ_64 implicit-def dead $rcx, implicit-def dead $rdi, implicit-def dead $rsi, implicit $rcx, implicit $rdi, implicit $rsi
; EXPORT-NEXT: $rdi = LEA64r $rsp, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rdi = ADD64ri32 $rdi, 144, implicit-def dead $eflags
; EXPORT-NEXT: $ecx = MOV32ri 18
; EXPORT-NEXT: $rsi = MOV64rr $rax
; EXPORT-NEXT: REP_MOVSQ_64 implicit-def dead $rcx, implicit-def dead $rdi, implicit-def dead $rsi, implicit $rcx, implicit $rdi, implicit $rsi
; EXPORT-NEXT: $rdi = MOV64rr $rdx
; EXPORT-NEXT: ADJCALLSTACKDOWN64 288, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @take_big, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 288, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            lea
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rdx, $rsi
; EXPORT: $rax = LEA64r $rdi, 1, $rsi, 0, $noreg
; EXPORT-NEXT: $rdi = ADD64ri32 $rdi, 5, implicit-def dead $eflags
; EXPORT-NEXT: $r8d = LEA64_32r $rdx, 1, $noreg, 1, $noreg
; EXPORT-NEXT: $ecx = LEA64_32r $rdx, 1, $noreg, -1, $noreg
; EXPORT-NEXT: MOV64mr %stack.0, 1, $noreg, 0, $noreg, $rsi
; EXPORT-NEXT: $rsi = MOV64rr $rax
; EXPORT-NEXT: $edx = MOV32rr $r8d
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @use4, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $rsi, implicit $edx, implicit $ecx
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $rax = MOV64rm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rax = ADD64ri32 $rax, 7, implicit-def $eflags
; EXPORT-NEXT: $rax = CMOV64rm $rax, %stack.0, 1, $noreg, 0, $noreg, 4, implicit $eflags
; EXPORT-NEXT: RET 0, implicit $rax

; EXPORT-LABEL: name:            dynamic
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x40000000), %bb.2(0x40000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: TEST8ri $sil, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.1, 4, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.2
; EXPORT: bb.1:
; EXPORT-NEXT: successors: %bb.6(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: JMP_1 %bb.6
; EXPORT: bb.2.array:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: $rcx = LEA64r $noreg, 8, $rdi, 15, $noreg
; EXPORT-NEXT: $rcx = AND64ri32 $rcx, -16, implicit-def dead $eflags
; EXPORT-NEXT: $rdx = MOV64rr $rsp
; EXPORT-NEXT: $rdx = SUB64rr $rdx, $rcx, implicit-def dead $eflags
; EXPORT-NEXT: $rsp = MOV64rr $rdx
; EXPORT-NEXT: $ecx = MOV32ri 0
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.3.fill:
; EXPORT-NEXT: successors: %bb.5(0x7c000000), %bb.4(0x04000000)
; EXPORT-NEXT: liveins: $esi, $rcx, $rdi, $rdx
; EXPORT: MOV64mr $rdx, 8, $rcx, 0, $noreg, $rcx
; EXPORT-NEXT: $rcx = INC64r $rcx, implicit-def dead $eflags
; EXPORT-NEXT: CMP64rr $rdi, $rcx, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.5, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.4
; EXPORT: bb.4:
; EXPORT-NEXT: successors: %bb.6(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: JMP_1 %bb.6
; EXPORT: bb.5:
; EXPORT-NEXT: successors: %bb.3(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rcx, $rdi, $rdx
; EXPORT: JMP_1 %bb.3
; EXPORT: bb.6.loop.preheader:
; EXPORT-NEXT: successors: %bb.7(0x80000000)
; EXPORT-NEXT: liveins: $esi, $rdi
; EXPORT: MOV32mr %stack.2, 1, $noreg, 0, $noreg, $esi
; EXPORT-NEXT: $r15d = MOV32ri 0
; EXPORT-NEXT: $r14 = MOV64rr $rdi
; EXPORT-NEXT: JMP_1 %bb.7
; EXPORT: bb.7.loop:
; EXPORT-NEXT: successors: %bb.8(0x7c000000), %bb.9(0x04000000)
; EXPORT-NEXT: liveins: $r14, $r15
; EXPORT: $rax = MOV64rr $r15
; EXPORT-NEXT: $rax = SHL64ri $rax, 4, implicit-def dead $eflags
; EXPORT-NEXT: $rax = LEA64r $rax, 8, $rax, 0, $noreg
; EXPORT-NEXT: $rbx = MOV64rr $rsp
; EXPORT-NEXT: $rdx = MOV64rr $rsp
; EXPORT-NEXT: $rdx = SUB64rr $rdx, $rax, implicit-def dead $eflags
; EXPORT-NEXT: $rsp = MOV64rr $rdx
; EXPORT-NEXT: ADJCALLSTACKDOWN64 288, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $rdi = LEA64r $rsp, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $ecx = MOV32ri 18
; EXPORT-NEXT: $rsi = MOV64rr $rdx
; EXPORT-NEXT: REP_MOVSQ_64 implicit-def dead $rcx, implicit-def dead $rdi, implicit-def dead $rsi, implicit $rcx, implicit $rdi, implicit $rsi
; EXPORT-NEXT: $rdi = LEA64r $rsp, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $rdi = ADD64ri32 $rdi, 144, implicit-def dead $eflags
; EXPORT-NEXT: $ecx = MOV32ri 18
; EXPORT-NEXT: $rsi = MOV64rr $rdx
; EXPORT-NEXT: REP_MOVSQ_64 implicit-def dead $rcx, implicit-def dead $rdi, implicit-def dead $rsi, implicit $rcx, implicit $rdi, implicit $rsi
; EXPORT-NEXT: $rdi = MOV64rr $r15
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @take_big, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 288, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $rsp = MOV64rr $rbx
; EXPORT-NEXT: $r15 = INC64r $r15, implicit-def dead $eflags
; EXPORT-NEXT: CMP64rr $r14, $r15, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.8, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.9
; EXPORT: bb.8:
; EXPORT-NEXT: successors: %bb.7(0x80000000)
; EXPORT-NEXT: liveins: $r14, $r15
; EXPORT: JMP_1 %bb.7
; EXPORT: bb.9.exit:
; EXPORT-NEXT: successors: %bb.11(0x40000000), %bb.10(0x40000000)
; EXPORT-NEXT: liveins: $r14
; EXPORT: TEST8mi %stack.2, 1, $noreg, 0, $noreg, 1, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.11, 4, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.10
; EXPORT: bb.10.tail:
; EXPORT-NEXT: liveins: $r14
; EXPORT: $rdi = MOV64rr $r14
; EXPORT-NEXT: $esi = MOV32ri 0
; EXPORT-NEXT: TCRETURNdi64 target-flags(x86-plt) @callee, 0, csr_64, implicit $rsp, implicit $ssp, implicit $rdi, implicit $esi
; EXPORT: bb.11.return:
; EXPORT-NEXT: $eax = MOV32ri 0
; EXPORT-NEXT: RET 0, implicit $rax

; EXPORT-LABEL: name:            insert_byte
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: $edi = MOV32rm $rdi, 1, $noreg, 0, $noreg
; EXPORT-NEXT: $edi = AND32ri $edi, -256, implicit-def dead $eflags
; EXPORT-NEXT: $al = MOV8rm $rsi, 1, $noreg, 0, $noreg, implicit-def $rax
; EXPORT-NEXT: $eax = MOVZX32rr8 $al
; EXPORT-NEXT: $edi = OR32rr $edi, $eax, implicit-def dead $eflags
; EXPORT-NEXT: MOV32mr $rsi, 1, $noreg, 0, $noreg, $edi
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            two_logs
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $xmm0, $xmm1
; EXPORT: MOVUPSmr %stack.0, 1, $noreg, 0, $noreg, $xmm1
; EXPORT-NEXT: MOVUPSmr %stack.1, 1, $noreg, 0, $noreg, $xmm0
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @log, csr_64, implicit $rsp, implicit $ssp, implicit $xmm0, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: MOVSDmr %stack.2, 1, $noreg, 0, $noreg, $xmm0
; EXPORT-NEXT: $xmm0 = MOVUPSrm %stack.0, 1, $noreg, 0, $noreg
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @log, csr_64, implicit $rsp, implicit $ssp, implicit $xmm0, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $xmm0 = ADDSDrm $xmm0, %stack.2, 1, $noreg, 0, $noreg, implicit $mxcsr
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @log, csr_64, implicit $rsp, implicit $ssp, implicit $xmm0, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $xmm0 = ADDSDrm $xmm0, %stack.1, 1, $noreg, 0, $noreg, implicit $mxcsr
; EXPORT-NEXT: RET 0, implicit $xmm0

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

; EXPORT-LABEL: name:            table_in_loop
; EXPORT: bb.0.entry:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $rdi, $rsi
; EXPORT: $rbx = LEA64r $rdi, 1, $noreg, -1, $noreg
; EXPORT-NEXT: $r14 = LEA64r $rip, 1, $noreg, %jump-table.1, $noreg
; EXPORT-NEXT: $rbp = MOV64rr $rsi
; EXPORT-NEXT: JMP_1 %bb.1
; EXPORT: bb.1.loop:
; EXPORT-NEXT: successors: %bb.2(0x19999998), %bb.3(0x66666668)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: CMP64ri32 $rbx, 3, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.2, 7, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.3
; EXPORT: bb.2:
; EXPORT-NEXT: successors: %bb.8(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: JMP_1 %bb.8
; EXPORT: bb.3.loop:
; EXPORT-NEXT: successors: %bb.4(0x20000000), %bb.5(0x20000000), %bb.6(0x20000000), %bb.7(0x20000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $rax = MOVSX64rm32 $r14, 4, $rbx, 0, $noreg
; EXPORT-NEXT: $rax = ADD64rr $rax, $r14, implicit-def dead $eflags
; EXPORT-NEXT: JMP64r $rax
; EXPORT: bb.4.a:
; EXPORT-NEXT: successors: %bb.8(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $edi = MOV32ri 3
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @use_table, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: JMP_1 %bb.8
; EXPORT: bb.5.b:
; EXPORT-NEXT: successors: %bb.8(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $edi = MOV32ri 7
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @use_table, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: JMP_1 %bb.8
; EXPORT: bb.6.c:
; EXPORT-NEXT: successors: %bb.8(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $edi = MOV32ri 11
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @use_table, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: JMP_1 %bb.8
; EXPORT: bb.7.d:
; EXPORT-NEXT: successors: %bb.8(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $edi = MOV32ri 13
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) @use_table, csr_64, implicit $rsp, implicit $ssp, implicit $rdi
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def $rsp, implicit-def $eflags, implicit-def $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: JMP_1 %bb.8
; EXPORT: bb.8.latch:
; EXPORT-NEXT: successors: %bb.9(0x7c000000), %bb.10(0x04000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: $rbp = DEC64r $rbp, implicit-def $eflags
; EXPORT-NEXT: JCC_1 %bb.9, 5, implicit $eflags
; EXPORT-NEXT: JMP_1 %bb.10
; EXPORT: bb.9:
; EXPORT-NEXT: successors: %bb.1(0x80000000)
; EXPORT-NEXT: liveins: $rbp, $rbx, $r14
; EXPORT: JMP_1 %bb.1
; EXPORT: bb.10.exit:
; EXPORT-NEXT: RET 0

; EXPORT-LABEL: name:            exp
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $xmm0
; EXPORT: RET 0, implicit $xmm0

; EXPORT-LABEL: name:            private_exp
; EXPORT: bb.0.entry:
; EXPORT-NEXT: liveins: $xmm0
; EXPORT: %0:fr64 = COPY $xmm0
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def dead $rsp, implicit-def dead $eflags, implicit-def dead $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $xmm0 = COPY %0
; EXPORT-NEXT: CALL64pcrel32 target-flags(x86-plt) &exp, csr_64, implicit $rsp, implicit $ssp, implicit $xmm0, implicit-def $rsp, implicit-def $ssp, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def dead $rsp, implicit-def dead $eflags, implicit-def dead $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: %1:fr64 = COPY $xmm0
; EXPORT-NEXT: ADJCALLSTACKDOWN64 0, 0, 0, implicit-def dead $rsp, implicit-def dead $eflags, implicit-def dead $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: $xmm0 = COPY %0
; EXPORT-NEXT: CALL64pcrel32 @exp, csr_64, implicit $rsp, implicit $ssp, implicit $xmm0, implicit-def $rsp, implicit-def $ssp, implicit-def $xmm0
; EXPORT-NEXT: ADJCALLSTACKUP64 0, 0, implicit-def dead $rsp, implicit-def dead $eflags, implicit-def dead $ssp, implicit $rsp, implicit $ssp
; EXPORT-NEXT: %2:fr64 = COPY $xmm0
; EXPORT-NEXT: %3:fr64 = nofpexcept ADDSDrr %1, %2, implicit $mxcsr
; EXPORT-NEXT: $xmm0 = COPY %3
; EXPORT-NEXT: RET 0, $xmm0
