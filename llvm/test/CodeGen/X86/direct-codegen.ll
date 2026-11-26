; RUN: llc -O0 -frame-pointer=all -mtriple=x86_64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-report -filetype=obj %s -o %t.o 2>&1 | FileCheck %s --check-prefix=REPORT
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s
; RUN: llvm-readelf -s %t.o | FileCheck %s --check-prefix=SYM

;; Functions the direct code generator supports are emitted directly. Others
;; take the regular pipeline. Both kinds end up in the object in module order.

; REPORT-NOT: direct-codegen:
; REPORT:     direct-codegen: fallback: argument type
; REPORT-NOT: direct-codegen:

declare i32 @ext(i32, ptr)
declare void @take_i64(i64)
declare void @take_ptr(ptr)
declare { i64, i64 } @pair()
@g = global i32 0
@lg = internal global [4 x i32] zeroinitializer

define i32 @direct(i32 %a, i32 %b) uwtable {
entry:
  %a.addr = alloca i32
  %b.addr = alloca i32
  store i32 %a, ptr %a.addr
  store i32 %b, ptr %b.addr
  %0 = load i32, ptr %a.addr
  %1 = load i32, ptr %b.addr
  %cmp = icmp slt i32 %0, %1
  br i1 %cmp, label %then, label %else

then:
  %2 = load i32, ptr %a.addr
  %add = add i32 %2, 7
  br label %end

else:
  %3 = load i32, ptr %b.addr
  %call = call i32 @ext(i32 %3, ptr @g)
  br label %end

end:
  %r = phi i32 [ %add, %then ], [ %call, %else ]
  ret i32 %r
}

define x86_fp80 @fallback(x86_fp80 %x) "frame-pointer"="none" {
  %r = fadd x86_fp80 %x, %x
  ret x86_fp80 %r
}

define i64 @after(i64 %x) {
  %r = shl i64 %x, 3
  ret i64 %r
}

;; Signed i1 compares see true as -1.
define i32 @slt_i1(i32 %x) {
  %b = trunc i32 %x to i1
  %c = icmp slt i1 %b, true
  %r = zext i1 %c to i32
  ret i32 %r
}

;; An i1 stored to memory is 0 or 1, also inside an aggregate.
define void @store_agg_i1(i32 %x, ptr %p) {
  %b = trunc i32 %x to i1
  %a = insertvalue { i1, i64 } poison, i1 %b, 0
  %a2 = insertvalue { i1, i64 } %a, i64 7, 1
  store { i1, i64 } %a2, ptr %p
  ret void
}

;; A defined i1 shift is by 0, whatever the upper bits of the amount.
define i1 @shl_i1(i1 %a, i32 %x) {
  %t = trunc i32 %x to i1
  %s = shl i1 %a, %t
  ret i1 %s
}

;; A load used only by the next instruction is folded into a compare or a
;; sign extension.
define i32 @fold_load(ptr %p, ptr %q) {
  %v = load i32, ptr %p
  %c = icmp eq i32 %v, 0
  br i1 %c, label %t, label %f
t:
  %w = load i16, ptr %q
  %s = sext i16 %w to i32
  ret i32 %s
f:
  ret i32 1
}

;; A block laid out before the definition of a frame address reads it from
;; its slot, so the definition stores it there. Two edges into %def keep it
;; after %use.
define i64 @gep_use_first(i64 %x) {
entry:
  %a = alloca [4 x i64]
  br i1 true, label %def, label %def
use:
  %v = load i64, ptr %g
  ret i64 %v
def:
  %g = getelementptr i64, ptr %a, i64 1
  store i64 %x, ptr %g
  br label %use
}

;; memset takes its byte as an int.
define void @memset_byte(ptr %p, i32 %x, i64 %n) {
  %v = trunc i32 %x to i8
  call void @llvm.memset.p0.i64(ptr %p, i8 %v, i64 %n, i1 false)
  ret void
}

;; As in FastISel, a memcpy of at most 32 bytes becomes loads and stores.
define void @memcpy_small(ptr %d, ptr %s) {
  %a = alloca [32 x i8]
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %s, i64 15, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %a, i64 32, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 33, i1 false)
  ret void
}

;; A value whose uses are all in its block needs no slot: each use but the
;; last that writes its operand takes a copy of its register, and a use that
;; only reads it reads the register in place. A constant offset from a frame
;; object is folded into each address.
define i32 @reuse(i32 %a) {
  %s = alloca { i32, i32 }
  %x = add i32 %a, 1
  %f = getelementptr { i32, i32 }, ptr %s, i32 0, i32 1
  store i32 %x, ptr %f
  %v = load i32, ptr %f
  %y = mul i32 %x, %v
  %z = add i32 %y, %x
  ret i32 %z
}

;; As FastISel, a branch alone in its block is kept even to the next block, so
;; that its line has a location. A fall-through after other code needs none.
define i32 @lone_br(i32 %x) {
entry:
  br label %next
next:
  %y = add i32 %x, 1
  br label %done
done:
  ret i32 %y
}

;; Constant-offset addresses that feed one another in a block are folded into
;; the memory operand of the load.
define i32 @chain(ptr %p) {
  %a = getelementptr { i64, { i64, { i32, i32 } } }, ptr %p, i32 0, i32 1
  %b = getelementptr { i64, { i32, i32 } }, ptr %a, i32 0, i32 1
  %c = getelementptr { i32, i32 }, ptr %b, i32 0, i32 1
  %v = load i32, ptr %c
  %r = add i32 %v, 1
  ret i32 %r
}

;; With every register taken, a value with more uses is stored before its
;; register is taken over, and a new register evicts a value.
define i64 @pressure(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f) {
  %x = mul i64 %a, %b
  %y = mul i64 %c, %d
  %z = mul i64 %e, %f
  %s1 = add i64 %x, %y
  %s2 = add i64 %s1, 1234567890123
  %s3 = add i64 %s2, %z
  %t1 = add i64 %s3, %a
  %t2 = add i64 %t1, %b
  %t3 = add i64 %t2, %c
  %t4 = add i64 %t3, %d
  %t5 = add i64 %t4, %e
  %t6 = add i64 %t5, %f
  %t7 = add i64 %t6, %x
  %t8 = add i64 %t7, %y
  %t9 = add i64 %t8, %z
  ret i64 %t9
}

define i64 @shift_twice(i64 %n, i64 %x) {
  %s = shl i64 %x, %n
  %r = add i64 %s, %n
  ret i64 %r
}

;; Dead instructions emit nothing but count as uses.
define i64 @dead_use(i64 %a) {
  %d1 = add i64 %a, 1
  %r = add i64 %a, 2
  %d2 = add i64 %a, 3
  ret i64 %r
}

;; An argument already in its register is stored if it has more uses.
define void @call_twice(i64 %a) {
  call void @take_i64(i64 %a)
  call void @take_i64(i64 %a)
  ret void
}

define i32 @bin32(i32 %a, i32 %b) {
  %s = sub i32 %a, %b
  %n = and i32 %s, 255
  %o = or i32 %n, %b
  %x = xor i32 %o, 3
  %y = sub i32 %x, 9
  ret i32 %y
}

define i64 @bin64(i64 %a, i64 %b) {
  %n = and i64 %a, %b
  %o = or i64 %n, 16
  %x = xor i64 %o, %b
  ret i64 %x
}

define i32 @div32(i32 %a, i32 %b) {
  %q = sdiv i32 %a, %b
  %r = urem i32 %q, %b
  ret i32 %r
}

define i64 @div64(i64 %a, i64 %b) {
  %q = udiv i64 %a, %b
  %r = srem i64 %q, 7
  ret i64 %r
}

define i8 @div8(i8 %a, i8 %b) {
  %q = sdiv i8 %a, %b
  ret i8 %q
}

define i16 @rem16(i16 %a, i16 %b) {
  %q = urem i16 %a, %b
  ret i16 %q
}

define i8 @shr8(i8 %a, i8 %n) {
  %l = lshr i8 %a, %n
  %r = ashr i8 %l, 1
  ret i8 %r
}

define i64 @sel(i1 %c, i64 %a, i64 %b) {
  %r = select i1 %c, i64 %a, i64 %b
  ret i64 %r
}

define i32 @sel32(i32 %x, i32 %a) {
  %c = icmp sgt i32 %x, 0
  %r = select i1 %c, i32 %a, i32 7
  ret i32 %r
}

define double @fsel(i1 %c, double %a, double %b) {
  %r = select i1 %c, double %a, double %b
  ret double %r
}

define double @farith(double %a, double %b) {
  %s = fadd double %a, 1.5
  %d = fsub double %s, %b
  %m = fmul double %d, 0.0
  %q = fdiv double %m, %a
  ret double %q
}

define float @farith32(float %a, float %b) {
  %s = fadd float %a, 2.0
  %d = fsub float %s, %b
  %m = fmul float %d, %a
  %q = fdiv float %m, %b
  ret float %q
}

define i1 @fcmp_oeq(double %a, double %b) {
  %c = fcmp oeq double %a, %b
  ret i1 %c
}

define i1 @fcmp_une(float %a, float %b) {
  %c = fcmp une float %a, %b
  ret i1 %c
}

define i1 @fcmp_olt(double %a, double %b) {
  %c = fcmp olt double %a, %b
  ret i1 %c
}

define double @fneg64(double %a) {
  %r = fneg double %a
  ret double %r
}

define float @fneg32(float %a) {
  %r = fneg float %a
  ret float %r
}

define double @fcasts(i8 %a, i32 %b, float %f) {
  %x = sitofp i8 %a to double
  %y = uitofp i32 %b to double
  %z = fpext float %f to double
  %s = fadd double %x, %y
  %t = fadd double %s, %z
  ret double %t
}

define i64 @fptoint(double %d, float %f) {
  %a = fptosi double %d to i64
  %b = fptoui float %f to i32
  %c = fptosi float %f to i32
  %bz = zext i32 %b to i64
  %cs = sext i32 %c to i64
  %s = add i64 %a, %bz
  %t = add i64 %s, %cs
  ret i64 %t
}

define i64 @fbits(double %d, i32 %i) {
  %a = bitcast double %d to i64
  %f = bitcast i32 %i to float
  %b = bitcast float %f to i32
  %c = bitcast i64 %a to double
  %e = fadd double %c, %c
  %g = bitcast double %e to i64
  %bz = zext i32 %b to i64
  %r = add i64 %g, %bz
  ret i64 %r
}

define void @fmem(ptr %p, ptr %q) {
  %d = load double, ptr %p
  %f = load float, ptr %q
  %e = fpext float %f to double
  %s = fadd double %d, %e
  store double %s, ptr %p
  %t = fptrunc double %s to float
  store float %t, ptr %q
  ret void
}

define double @fma(double %a, double %b, double %c) {
  %r = call double @llvm.fmuladd.f64(double %a, double %b, double %c)
  ret double %r
}

define ptr @gep_scaled(ptr %p, i64 %i, i32 %j) {
  %a = getelementptr i32, ptr %p, i64 %i
  %b = getelementptr [3 x i32], ptr %a, i32 %j
  ret ptr %b
}

define ptr @gep_struct(ptr %p, i64 %i, i8 %j) {
  %a = getelementptr { i32, [4 x i16] }, ptr %p, i64 %i, i32 1, i8 %j
  ret ptr %a
}

define i32 @br_const(i32 %x) {
entry:
  br i1 true, label %a, label %b
a:
  ret i32 %x
b:
  ret i32 0
}

define i32 @br_same(i1 %c, i32 %x) {
entry:
  br i1 %c, label %a, label %a
a:
  ret i32 %x
}

;; Both successors have PHIs, so each edge gets its own code.
define i32 @br_phis(i1 %c, i32 %x) {
entry:
  br i1 %c, label %a, label %b
a:
  %p = phi i32 [ %x, %entry ], [ 0, %b ]
  ret i32 %p
b:
  %q = phi i32 [ 1, %entry ]
  br label %a
}

define void @intrin() {
  %a = alloca i32
  call void @llvm.lifetime.start.p0(ptr %a)
  store i32 1, ptr %a
  call void @llvm.lifetime.end.p0(ptr %a)
  call void @llvm.debugtrap()
  call void @llvm.trap()
  unreachable
}

define i32 @frz(i32 %x) {
  %f = freeze i32 %x
  %r = add i32 %f, 1
  ret i32 %r
}

define signext i8 @ret_sext(i8 %x) {
  ret i8 %x
}

define zeroext i16 @ret_zext(i16 %x) {
  ret i16 %x
}

define { i64, double } @agg_load(ptr %p) {
  %v = load { i64, double }, ptr %p
  ret { i64, double } %v
}

define i64 @neg_imm() {
  ret i64 -5
}

define i1 @cmp_null(ptr %p) {
  %c = icmp eq ptr %p, null
  ret i1 %c
}

define i1 @cmp_i8(i8 %a, i8 %b) {
  %c = icmp slt i8 %a, %b
  ret i1 %c
}

define ptr @i2p(i32 %x) {
  %p = inttoptr i32 %x to ptr
  ret ptr %p
}

define i64 @sext_narrow(i1 %a, i8 %b, i16 %c) {
  %x = sext i1 %a to i64
  %y = sext i8 %b to i64
  %z = sext i16 %c to i64
  %s = add i64 %x, %y
  %t = add i64 %s, %z
  ret i64 %t
}

;; A local global is addressed RIP-relative, with the offset of a GEP folded
;; in. A GEP from a global accessed through the GOT starts from its address.
define i32 @local_global(i32 %x) {
  store i32 %x, ptr @lg
  %p = getelementptr [4 x i32], ptr @lg, i64 0, i64 2
  %v = load i32, ptr %p
  %q = getelementptr i32, ptr @g, i64 1
  %w = load i32, ptr %q
  %r = add i32 %v, %w
  ret i32 %r
}

define i64 @phi_consts(i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %b
b:
  %p = phi i64 [ 1234567890123, %entry ], [ 1, %a ]
  %q = phi i64 [ poison, %entry ], [ 2, %a ]
  %r = add i64 %p, %q
  ret i64 %r
}

;; A deferred address or load that is needed as a value is computed there.
define void @deferred_uses(ptr %p) {
  %s = alloca { i64, i64 }
  %f = getelementptr { i64, i64 }, ptr %s, i64 0, i32 1
  call void @take_ptr(ptr %f)
  %v = load i64, ptr %p
  %c = icmp eq i64 %v, 4294967296
  %z = zext i1 %c to i64
  call void @take_i64(i64 %z)
  ret void
}

define ptr @consts(ptr %p) {
  call void @take_ptr(ptr null)
  call void @take_ptr(ptr inttoptr (i64 4096 to ptr))
  %a = alloca i64
  store ptr %a, ptr %p
  ret ptr null
}

define void @store_i1(i32 %x, ptr %p) {
  %c = icmp ugt i32 %x, 9
  store i1 %c, ptr %p
  ret void
}

define i64 @sext_load(ptr %p) {
  %v = load i32, ptr %p
  %s = sext i32 %v to i64
  ret i64 %s
}

;; The call clobbers the registers of the parts, so the part that is kept is
;; copied from its slot.
define { i64, i64 } @insert_reload(i64 %x) {
  %v = call { i64, i64 } @pair()
  call void @take_i64(i64 %x)
  %w = insertvalue { i64, i64 } %v, i64 %x, 0
  ret { i64, i64 } %w
}

define i64 @expect(i64 %x) {
  %e = call i64 @llvm.expect.i64(i64 %x, i64 1)
  ret i64 %e
}

;; The expected value is computed but not used.
define i64 @expect_var(i64 %x, i64 %y) {
  %y1 = add i64 %y, 1
  %e = call i64 @llvm.expect.i64(i64 %x, i64 %y1)
  ret i64 %e
}

;; Metadata other than !pcsections is ignored.
define i32 @md_load(ptr %p) !custom !1 {
  %v = load i32, ptr %p, !range !0, !custom !1
  ret i32 %v
}

define i32 @block_alloca(i1 %c) {
entry:
  %x = alloca i32
  br i1 %c, label %a, label %b
a:
  %p = alloca i8, i64 60, align 32
  %q = alloca i8
  store ptr %q, ptr %p
  store i32 1, ptr %x
  br label %b
b:
  %v = load i32, ptr %x
  ret i32 %v
}

define ptr @returnaddress() {
  %ra = call ptr @llvm.returnaddress(i32 0)
  ret ptr %ra
}

!0 = !{i32 0, i32 10}
!1 = !{}

; CHECK-LABEL: <direct>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    subq $0x10, %rsp
; CHECK-NEXT:    movl %edi, -0x4(%rbp)
; CHECK-NEXT:    movl %esi, -0x8(%rbp)
; CHECK-NEXT:    movl -0x4(%rbp), %eax
; CHECK-NEXT:    movl -0x8(%rbp), %r10d
; CHECK-NEXT:    cmpl %r10d, %eax
; CHECK-NEXT:    jge {{.*}} <direct+0x26>
; CHECK-NEXT:    movl -0x4(%rbp), %eax
; CHECK-NEXT:    addl $0x7, %eax
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    jmp {{.*}} <direct+0x39>
; CHECK-NEXT:    movl -0x8(%rbp), %edi
; CHECK-NEXT:    movq (%rip), %rsi
; CHECK-NEXT:      R_X86_64_REX_GOTPCRELX g-0x4
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 ext-0x4
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movl -0x10(%rbp), %eax
; CHECK-NEXT:    movq %rbp, %rsp
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq

; CHECK-LABEL: <fallback>:
; CHECK-NEXT:    fldt 0x8(%rsp)

;; A leaf function with no frame uses the red zone and does not adjust rsp.
; CHECK-LABEL: <after>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    shlq $0x3, %rdi
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp
; CHECK-NEXT:    retq

; CHECK-LABEL: <slt_i1>:
; CHECK:         andl $0x1, %edi
; CHECK-NEXT:    negl %edi
; CHECK-NEXT:    cmpl $-0x1, %edi
; CHECK-NEXT:    setl %al

; CHECK-LABEL: <store_agg_i1>:
; CHECK:         movq %rdi, %r10
; CHECK-NEXT:    andl $0x1, %r10d
; CHECK-NEXT:    movb %r10b, (%rsi)

; CHECK-LABEL: <shl_i1>:
; CHECK:         movq %rsp, %rbp
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <fold_load>:
; CHECK:         cmpl $0x0, (%rdi)
; CHECK-NEXT:    jne
; CHECK-NEXT:    movswl (%rsi), %esi

; CHECK-LABEL: <gep_use_first>:
; CHECK:         jmp
; CHECK-NEXT:    movq -0x30(%rbp), %rax
; CHECK:         leaq -0x20(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0x30(%rbp)

; CHECK-LABEL: <memset_byte>:
; CHECK:         movzbl %sil, %esi
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 memset-0x4

; CHECK-LABEL: <memcpy_small>:
; CHECK:         movq (%rsi), %rax
; CHECK-NEXT:    movq %rax, -0x20(%rbp)
; CHECK-NEXT:    movl 0x8(%rsi), %eax
; CHECK-NEXT:    movl %eax, -0x18(%rbp)
; CHECK-NEXT:    movzwl 0xc(%rsi), %eax
; CHECK-NEXT:    movw %ax, -0x14(%rbp)
; CHECK-NEXT:    movzbl 0xe(%rsi), %eax
; CHECK-NEXT:    movb %al, -0x12(%rbp)
; CHECK-COUNT-4: movq %rax, {{.*}}(%rdi)
; CHECK:         movl $0x21, %edx
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 memcpy-0x4

; CHECK-LABEL: <reuse>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    addl $0x1, %edi
; CHECK-NEXT:    movl %edi, -0x4(%rbp)
; CHECK-NEXT:    movl -0x4(%rbp), %eax
; CHECK-NEXT:    movq %rdi, %r10
; CHECK-NEXT:    imull %eax, %r10d
; CHECK-NEXT:    addl %edi, %r10d

; CHECK-LABEL: <lone_br>:
; CHECK:         jmp 0x[[#%x,NEXT:]] <lone_br+0xa>
; CHECK-NEXT:    [[#%x,NEXT]]: addl $0x1, %edi
; CHECK-NEXT:    movq %rdi, -0x10(%rbp)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <chain>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    movl 0x14(%rdi), %edi
; CHECK-NEXT:    addl $0x1, %edi

; CHECK-LABEL: <pressure>:
; CHECK:         imulq %r9, %r11
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    addq %r10, %rax
; CHECK-NEXT:    movq %r10, -0x10(%rbp)
; CHECK-NEXT:    movabsq $0x11f71fb04cb, %r10

; CHECK-LABEL: <shift_twice>:
; CHECK:         movq %rdi, %rcx
; CHECK-NEXT:    shlq %cl, %rsi
; CHECK-NEXT:    addq %rdi, %rsi

; CHECK-LABEL: <dead_use>:
; CHECK-NEXT:    pushq %rbp
; CHECK-NEXT:    movq %rsp, %rbp
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    addq $0x2, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <call_twice>:
; CHECK:         movq %rdi, -0x8(%rbp)
; CHECK-NEXT:    callq
; CHECK-NEXT:      R_X86_64_PLT32 take_i64-0x4
; CHECK-NEXT:    movq -0x8(%rbp), %rdi

; CHECK-LABEL: <bin32>:
; CHECK:         subl %esi, %edi
; CHECK-NEXT:    andl $0xff, %edi
; CHECK-NEXT:    orl %esi, %edi
; CHECK-NEXT:    xorl $0x3, %edi
; CHECK-NEXT:    subl $0x9, %edi

; CHECK-LABEL: <bin64>:
; CHECK:         andq %rsi, %rdi
; CHECK-NEXT:    orq $0x10, %rdi
; CHECK-NEXT:    xorq %rsi, %rdi

; CHECK-LABEL: <div32>:
; CHECK:         cltd
; CHECK-NEXT:    idivl %r10d
; CHECK:         xorl %edx, %edx
; CHECK-NEXT:    divl %esi
; CHECK-NEXT:    movq %rdx, %rax

; CHECK-LABEL: <div64>:
; CHECK:         xorl %edx, %edx
; CHECK-NEXT:    divq %rsi
; CHECK:         cqto
; CHECK-NEXT:    idivq %r10
; CHECK-NEXT:    movq %rdx, %rax

; CHECK-LABEL: <div8>:
; CHECK:         movsbl %sil, %esi
; CHECK-NEXT:    movsbl %al, %eax
; CHECK-NEXT:    cltd
; CHECK-NEXT:    idivl %esi

; CHECK-LABEL: <rem16>:
; CHECK:         movzwl %si, %esi
; CHECK-NEXT:    movzwl %ax, %eax
; CHECK-NEXT:    xorl %edx, %edx
; CHECK-NEXT:    divl %esi

; CHECK-LABEL: <shr8>:
; CHECK:         movzbl %dil, %edi
; CHECK-NEXT:    movq %rsi, %rcx
; CHECK-NEXT:    shrl %cl, %edi
; CHECK-NEXT:    movsbl %dil, %edi
; CHECK-NEXT:    sarl %edi

; CHECK-LABEL: <sel>:
; CHECK:         testb $0x1, %dil
; CHECK-NEXT:    cmoveq %rdx, %rsi

; CHECK-LABEL: <sel32>:
; CHECK:         movl $0x7, %eax
; CHECK-NEXT:    cmpl $0x0, %edi
; CHECK-NEXT:    cmovlel %eax, %esi

; CHECK-LABEL: <fsel>:
; CHECK:         testb $0x1, %dil
; CHECK-NEXT:    jne
; CHECK-NEXT:    movaps %xmm1, %xmm0
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <farith>:
; CHECK:         movabsq $0x3ff8000000000000, %rax
; CHECK-NEXT:    movq %rax, %xmm6
; CHECK-NEXT:    addsd %xmm6, %xmm7
; CHECK-NEXT:    subsd %xmm1, %xmm7
; CHECK-NEXT:    xorps %xmm6, %xmm6
; CHECK-NEXT:    mulsd %xmm6, %xmm7
; CHECK-NEXT:    divsd %xmm0, %xmm7

; CHECK-LABEL: <farith32>:
; CHECK:         movl $0x40000000, %eax
; CHECK-NEXT:    movd %eax, %xmm6
; CHECK-NEXT:    addss %xmm6, %xmm7
; CHECK-NEXT:    subss %xmm1, %xmm7
; CHECK-NEXT:    mulss %xmm0, %xmm7
; CHECK-NEXT:    divss %xmm1, %xmm7

; CHECK-LABEL: <fcmp_oeq>:
; CHECK:         ucomisd %xmm1, %xmm0
; CHECK-NEXT:    sete %al
; CHECK-NEXT:    setnp %r10b
; CHECK-NEXT:    andl %r10d, %eax

; CHECK-LABEL: <fcmp_une>:
; CHECK:         ucomiss %xmm1, %xmm0
; CHECK-NEXT:    setne %al
; CHECK-NEXT:    setp %r10b
; CHECK-NEXT:    orl %r10d, %eax

; CHECK-LABEL: <fcmp_olt>:
; CHECK:         ucomisd %xmm0, %xmm1
; CHECK-NEXT:    seta %al

; CHECK-LABEL: <fneg64>:
; CHECK:         movq %xmm0, %rax
; CHECK-NEXT:    btcq $0x3f, %rax
; CHECK-NEXT:    movq %rax, %xmm0

; CHECK-LABEL: <fneg32>:
; CHECK:         movd %xmm0, %eax
; CHECK-NEXT:    xorl $0x80000000, %eax
; CHECK-NEXT:    movd %eax, %xmm0

; CHECK-LABEL: <fcasts>:
; CHECK:         movsbl %dil, %edi
; CHECK-NEXT:    cvtsi2sd %edi, %xmm7
; CHECK-NEXT:    movl %esi, %esi
; CHECK-NEXT:    cvtsi2sd %rsi, %xmm6
; CHECK-NEXT:    cvtss2sd %xmm0, %xmm0

; CHECK-LABEL: <fptoint>:
; CHECK:         cvttsd2si %xmm0, %rax
; CHECK-NEXT:    movaps %xmm1, %xmm7
; CHECK-NEXT:    cvttss2si %xmm7, %r10
; CHECK-NEXT:    cvttss2si %xmm1, %r11d

; CHECK-LABEL: <fbits>:
; CHECK:         movq %xmm0, %rax
; CHECK-NEXT:    movd %edi, %xmm7
; CHECK-NEXT:    movd %xmm7, %r10d
; CHECK-NEXT:    movq %rax, %xmm7

; CHECK-LABEL: <fmem>:
; CHECK:         movsd (%rdi), %xmm7
; CHECK-NEXT:    movss (%rsi), %xmm6
; CHECK:         movsd %xmm7, (%rdi)
; CHECK-NEXT:    cvtsd2ss %xmm7, %xmm7
; CHECK-NEXT:    movss %xmm7, (%rsi)

; CHECK-LABEL: <fma>:
; CHECK:         mulsd %xmm1, %xmm0
; CHECK-NEXT:    addsd %xmm2, %xmm0

; CHECK-LABEL: <gep_scaled>:
; CHECK:         leaq (%rdi,%rsi,4), %rdi
; CHECK-NEXT:    movslq %edx, %rdx
; CHECK-NEXT:    imulq $0xc, %rdx, %rdx
; CHECK-NEXT:    addq %rdx, %rdi

; CHECK-LABEL: <gep_struct>:
; CHECK:         imulq $0xc, %rsi, %rsi
; CHECK-NEXT:    addq %rsi, %rdi
; CHECK-NEXT:    movsbq %dl, %rdx
; CHECK-NEXT:    leaq 0x4(%rdi), %rdi
; CHECK-NEXT:    leaq (%rdi,%rdx,2), %rdi

; CHECK-LABEL: <br_const>:
; CHECK:         movq %rdi, -0x8(%rbp)
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <br_same>:
; CHECK:         testb $0x1, %dil
; CHECK-NEXT:    movl -0x8(%rbp), %eax

; CHECK-LABEL: <br_phis>:
; CHECK:         testb $0x1, %dil
; CHECK-NEXT:    je
; CHECK-NEXT:    movq %rsi, -0x10(%rbp)
; CHECK-NEXT:    jmp
; CHECK-NEXT:    movq $0x1, -0x18(%rbp)

; CHECK-LABEL: <intrin>:
; CHECK:         movl $0x1, -0x4(%rbp)
; CHECK-NEXT:    int3
; CHECK-NEXT:    ud2

; CHECK-LABEL: <frz>:
; CHECK:         addl $0x1, %edi

; CHECK-LABEL: <ret_sext>:
; CHECK:         movsbl %al, %eax

; CHECK-LABEL: <ret_zext>:
; CHECK:         movzwl %ax, %eax

; CHECK-LABEL: <agg_load>:
; CHECK:         movq (%rdi), %rax
; CHECK-NEXT:    movq %rax, -0x10(%rbp)
; CHECK-NEXT:    movsd 0x8(%rdi), %xmm7
; CHECK-NEXT:    movsd %xmm7, -0x8(%rbp)
; CHECK-NEXT:    movaps %xmm7, %xmm0

; CHECK-LABEL: <neg_imm>:
; CHECK:         movq $-0x5, %rax

; CHECK-LABEL: <cmp_null>:
; CHECK:         cmpq $0x0, %rdi
; CHECK-NEXT:    sete %al

; CHECK-LABEL: <cmp_i8>:
; CHECK:         movsbl %dil, %edi
; CHECK-NEXT:    movsbl %sil, %esi
; CHECK-NEXT:    cmpl %esi, %edi
; CHECK-NEXT:    setl %al

; CHECK-LABEL: <i2p>:
; CHECK:         movl %edi, %edi

; CHECK-LABEL: <sext_narrow>:
; CHECK:         andl $0x1, %edi
; CHECK-NEXT:    negq %rdi
; CHECK-NEXT:    movsbq %sil, %rsi
; CHECK-NEXT:    movswq %dx, %rdx

; CHECK-LABEL: <local_global>:
; CHECK:         movl %edi, (%rip)
; CHECK-NEXT:      R_X86_64_PC32 .bss{{$}}
; CHECK-NEXT:    movl (%rip), %eax
; CHECK-NEXT:      R_X86_64_PC32 .bss+0x8
; CHECK-NEXT:    movq (%rip), %r10
; CHECK-NEXT:      R_X86_64_REX_GOTPCRELX g-0x4
; CHECK-NEXT:    movl 0x4(%r10), %r10d

; CHECK-LABEL: <phi_consts>:
; CHECK:         movabsq $0x11f71fb04cb, %rax
; CHECK-NEXT:    movq %rax, -0x8(%rbp)
; CHECK-NEXT:    jmp
; CHECK-NEXT:    movq $0x1, -0x8(%rbp)
; CHECK-NEXT:    movq $0x2, -0x10(%rbp)

; CHECK-LABEL: <deferred_uses>:
; CHECK:         leaq -0x8(%rbp), %rdi
; CHECK-NEXT:    callq
; CHECK:         movq -0x18(%rbp), %rax
; CHECK-NEXT:    movq (%rax), %rax
; CHECK-NEXT:    movabsq $0x100000000, %r10
; CHECK-NEXT:    cmpq %r10, %rax

; CHECK-LABEL: <consts>:
; CHECK:         xorl %edi, %edi
; CHECK-NEXT:    callq
; CHECK:         movl $0x1000, %edi
; CHECK-NEXT:    callq
; CHECK:         leaq -0x10(%rbp), %rax
; CHECK-NEXT:    movq -0x8(%rbp), %r10
; CHECK-NEXT:    movq %rax, (%r10)
; CHECK-NEXT:    xorl %eax, %eax

; CHECK-LABEL: <store_i1>:
; CHECK:         seta %al
; CHECK-NEXT:    andl $0x1, %eax
; CHECK-NEXT:    movb %al, (%rsi)

; CHECK-LABEL: <sext_load>:
; CHECK:         movslq (%rdi), %rdi

; CHECK-LABEL: <insert_reload>:
; CHECK:           R_X86_64_PLT32 take_i64-0x4
; CHECK-NEXT:    movq -0x10(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0x20(%rbp)
; CHECK-NEXT:    movq -0x8(%rbp), %rax
; CHECK-NEXT:    movq %rax, -0x28(%rbp)
; CHECK-NEXT:    movq -0x20(%rbp), %rdx

; CHECK-LABEL: <expect>:
; CHECK:         movq %rdi, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <expect_var>:
; CHECK:         addq $0x1, %rsi
; CHECK-NEXT:    movq %rdi, %rax
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <md_load>:
; CHECK:         movl (%rdi), %edi

;; An alloca outside the entry block moves rsp, as AddressSanitizer's frame
;; does, so that the frame cannot use the red zone and the epilogue restores
;; rsp.
; CHECK-LABEL: <block_alloca>:
; CHECK:         subq $0x10, %rsp
; CHECK:         subq $0x40, %rsp
; CHECK-NEXT:    andq $-0x20, %rsp
; CHECK-NEXT:    movq %rsp, %rax
; CHECK-NEXT:    subq $0x10, %rsp
; CHECK-NEXT:    movq %rsp, %r10
; CHECK-NEXT:    movq %r10, (%rax)
; CHECK-NEXT:    movl $0x1, -0x4(%rbp)
; CHECK-NEXT:    movl -0x4(%rbp), %eax
; CHECK-NEXT:    movq %rbp, %rsp
; CHECK-NEXT:    popq %rbp

; CHECK-LABEL: <returnaddress>:
; CHECK:         movq %rsp, %rbp
; CHECK-NEXT:    movq 0x8(%rbp), %rax
; CHECK-NEXT:    popq %rbp

; SYM:      FUNC    GLOBAL DEFAULT {{.*}} direct
; SYM:      NOTYPE  GLOBAL DEFAULT   UND ext
; SYM:      FUNC    GLOBAL DEFAULT {{.*}} fallback
; SYM:      FUNC    GLOBAL DEFAULT {{.*}} after
