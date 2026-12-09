; RUN: llc -O0 -mtriple=aarch64-linux-gnu -relocation-model=pic -direct-codegen -direct-codegen-abort -filetype=obj %s -o %t.o
; RUN: llvm-objdump -d -r --no-show-raw-insn %t.o | FileCheck %s
; RUN: llvm-readelf -s %t.o | FileCheck %s --check-prefix=SYM

;; The first instruction of the section gets a mapping symbol.
; SYM: 0000000000000000 0 NOTYPE LOCAL DEFAULT [[#]] $x

@g = global i32 0
@l = internal global i64 0
declare void @ext(ptr)
declare i32 @printf(ptr, ...)

;; A small frame is allocated by the store of the frame record. A value used
;; once in its block stays in a register.
; CHECK-LABEL: <arith>:
; CHECK-NEXT:    stp x29, x30, [sp, #-0x10]!
; CHECK-NEXT:    mov x29, sp
; CHECK-NEXT:    add w0, w0, w1
; CHECK-NEXT:    lsl w0, w0, #3
; CHECK-NEXT:    ldp x29, x30, [sp], #0x10
; CHECK-NEXT:    ret
define i32 @arith(i32 %a, i32 %b) {
  %s = add i32 %a, %b
  %r = shl i32 %s, 3
  ret i32 %r
}

;; A static alloca is addressed from x29. A global is reached through the GOT
;; unless it is local.
; CHECK-LABEL: <mem>:
; CHECK:         str w0, [x29, #0x10]
; CHECK-NEXT:    adrp x9, 0x0
; CHECK-NEXT:      R_AARCH64_ADR_GOT_PAGE g
; CHECK-NEXT:    ldr x9, [x9]
; CHECK-NEXT:      R_AARCH64_LD64_GOT_LO12_NC g
; CHECK-NEXT:    ldr w0, [x9]
; CHECK-NEXT:    adrp x9, 0x0
; CHECK-NEXT:      R_AARCH64_ADR_PREL_PG_HI21 .bss+0x8
; CHECK-NEXT:    add x9, x9, #0x0
; CHECK-NEXT:      R_AARCH64_ADD_ABS_LO12_NC .bss+0x8
; CHECK-NEXT:    ldr x9, [x9]
; CHECK:         add x0, x29, #0x10
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 ext
define i64 @mem(i32 %a) {
  %x = alloca i32
  store i32 %a, ptr %x
  %v = load i32, ptr @g
  %w = load i64, ptr @l
  %e = zext i32 %v to i64
  %s = add i64 %e, %w
  call void @ext(ptr %x)
  ret i64 %s
}

;; A compare is folded into its branch, and a PHI lives in a frame slot.
; CHECK-LABEL: <phi>:
; CHECK:         cmp w0, #0x5
; CHECK-NEXT:    b.ge
; CHECK:         cmn w9, #0x1
; CHECK:         ret
define i32 @phi(i32 %a) {
entry:
  %c = icmp slt i32 %a, 5
  br i1 %c, label %t, label %f
t:
  %x = mul i32 %a, 3
  br label %join
f:
  %d = icmp eq i32 %a, -1
  %y = zext i1 %d to i32
  br label %join
join:
  %p = phi i32 [ %x, %t ], [ %y, %f ]
  ret i32 %p
}

;; The ninth integer argument is on the stack of the caller, which x17 points
;; to after the prologue. Outgoing stack arguments are at sp.
; CHECK-LABEL: <stackargs>:
; CHECK-NEXT:    sub sp, sp, #0x30
; CHECK-NEXT:    stp x29, x30, [sp, #0x10]
; CHECK-NEXT:    add x29, sp, #0x10
; CHECK-NEXT:    add x17, x29, #0x20
; CHECK-NEXT:    ldr x16, [x17]
; CHECK-NEXT:    str x16, [x29, #0x10]
; CHECK:         str x9, [sp]
; CHECK:         bl
; CHECK-NEXT:      R_AARCH64_CALL26 stackargs
; CHECK:         ldp x29, x30, [sp, #0x10]
; CHECK-NEXT:    add sp, sp, #0x30
; CHECK-NEXT:    ret
define i64 @stackargs(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h, i64 %i) {
  %x = add i64 %i, 1
  %r = call i64 @stackargs(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h, i64 %x)
  %s = add i64 %r, %i
  ret i64 %s
}

;; va_start fills in the AAPCS64 va_list from the register save areas.
; CHECK-LABEL: <va>:
; CHECK:         str x7, [x29,
; CHECK:         str q7, [x29,
; CHECK:         mov w{{[0-9]+}}, #-0x38
; CHECK:         mov w{{[0-9]+}}, #-0x80
define void @va(i32 %n, ...) {
  %ap = alloca [32 x i8]
  call void @llvm.va_start(ptr %ap)
  call void @ext(ptr %ap)
  call void @llvm.va_end(ptr %ap)
  ret void
}

;; As in FastISel, a memcpy of at most 32 bytes becomes loads and stores.
; CHECK-LABEL: <memcpy_small>:
; CHECK:         ldr x9, [x1]
; CHECK-NEXT:    str x9, [x29, #0x10]
; CHECK-NEXT:    ldr w9, [x1, #0x8]
; CHECK-NEXT:    str w9, [x29, #0x18]
; CHECK-NEXT:    ldrh w9, [x1, #0xc]
; CHECK-NEXT:    strh w9, [x29, #0x1c]
; CHECK-NEXT:    ldrb w9, [x1, #0xe]
; CHECK-NEXT:    strb w9, [x29, #0x1e]
; CHECK-COUNT-4: str x9, [x0{{.*}}]
; CHECK:         mov x2, #0x21
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 memcpy
define void @memcpy_small(ptr %d, ptr %s) {
  %a = alloca [32 x i8]
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %s, i64 15, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %a, i64 32, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 33, i1 false)
  ret void
}

;; llvm.fmuladd is fused, as in the regular pipeline.
; CHECK-LABEL: <fp>:
; CHECK:         fmadd d0, d0, d16, d2
; CHECK-NEXT:    fcmp d0, d1
; CHECK-NEXT:    cset w9, mi
; CHECK-NEXT:    csinc w9, w9, wzr, le
define i1 @fp(double %a, double %b, double %c) {
  %m = call double @llvm.fmuladd.f64(double %a, double %b, double %c)
  %r = fcmp one double %m, %b
  ret i1 %r
}

;; A second return branches to the epilogue at the end.
; CHECK-LABEL: <tworets>:
; CHECK:         b.eq
; CHECK-NEXT:    mov w0, #0x1
; CHECK-NEXT:    b
; CHECK-NEXT:    mov w0, #0x2
; CHECK-NEXT:    ldp x29, x30, [sp], #0x10
; CHECK-NEXT:    ret
define i32 @tworets(i1 %c) {
  br i1 %c, label %a, label %b
a:
  ret i32 1
b:
  ret i32 2
}

;; A frame of 4096 bytes or more takes two instructions to allocate, and an
;; offset beyond the range of the load/store forms goes through x16.
; CHECK-LABEL: <bigframe>:
; CHECK-NEXT:    sub sp, sp, #0x9, lsl #12
; CHECK-NEXT:    sub sp, sp, #0xc60
; CHECK-NEXT:    stp x29, x30, [sp]
; CHECK-NEXT:    mov x29, sp
; CHECK-NEXT:    mov w9, #0x1
; CHECK-NEXT:    add x16, x29, #0x9, lsl #12
; CHECK-NEXT:    add x16, x16, #0xc50
; CHECK-NEXT:    strb w9, [x16]
; CHECK:         ldp x29, x30, [sp]
; CHECK-NEXT:    add sp, sp, #0x9, lsl #12
; CHECK-NEXT:    add sp, sp, #0xc60
; CHECK-NEXT:    ret
define void @bigframe() {
  %a = alloca [40000 x i8]
  %b = alloca i8
  store i8 1, ptr %b
  call void @ext(ptr %a)
  ret void
}

;; With a stack protector, the guarded array is below the frame record. A
;; frame record too far above sp for stp/ldp is addressed through x16.
; CHECK-LABEL: <farrecord>:
; CHECK-NEXT:    sub sp, sp, #0x7f0
; CHECK-NEXT:    add x16, sp, #0x7e0
; CHECK-NEXT:    stp x29, x30, [x16]
; CHECK-NEXT:    mov x29, x16
; CHECK:         stur x16, [x29, #-0x8]
; CHECK-NEXT:    sub x0, x29, #0x7d8
; CHECK:         add x16, sp, #0x7e0
; CHECK-NEXT:    ldp x29, x30, [x16]
; CHECK-NEXT:    add sp, sp, #0x7f0
; CHECK-NEXT:    ret
define void @farrecord() sspstrong {
  %a = alloca [2000 x i8]
  call void @ext(ptr %a)
  ret void
}

;; The callee may rely on an i1 argument being zero-extended to 8 bits.
; CHECK-LABEL: <i1arg>:
; CHECK:         and w0, w0, #0x1
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 takesbool
define void @i1arg(i32 %x, ptr %p) {
  %t = trunc i32 %x to i1
  call void @takesbool(i1 %t, ptr %p)
  ret void
}
declare void @takesbool(i1, ptr)

;; "ssp" singles out no object here, but the guard must still be between the
;; array and the frame record.
; CHECK-LABEL: <sspbasic>:
; CHECK:         stur x16, [x29, #-0x8]
; CHECK-NEXT:    sub x0, x29, #0x1a0
define void @sspbasic() ssp {
  %a = alloca [100 x i32]
  %c = alloca [8 x i8]
  call void @ext(ptr %a)
  ret void
}

;; Constant-offset addresses that feed one another in a block are folded into
;; the load, and a compare with zero that feeds a branch is a cbz or cbnz.
; CHECK-LABEL: <chain>:
; CHECK:         ldr w0, [x0, #0x14]
; CHECK-NEXT:    cbnz w0,
; CHECK-LABEL: <zero>:
; CHECK:         cbz x0,
; CHECK-NEXT:    and w1, w1, #0xff
; CHECK-NEXT:    cbz w1,
define i32 @chain(ptr %p) {
  %a = getelementptr { i64, { i64, { i32, i32 } } }, ptr %p, i32 0, i32 1
  %b = getelementptr { i64, { i32, i32 } }, ptr %a, i32 0, i32 1
  %c = getelementptr { i32, i32 }, ptr %b, i32 0, i32 1
  %v = load i32, ptr %c
  %z = icmp eq i32 %v, 0
  br i1 %z, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}
define i32 @zero(ptr %p, i8 %x) {
  %z = icmp ne ptr %p, null
  br i1 %z, label %t, label %f
t:
  %y = icmp eq i8 %x, 0
  br i1 %y, label %f, label %u
u:
  ret i32 1
f:
  ret i32 2
}

@lf = internal global float 0.0
@la = internal global [4 x i64] zeroinitializer

;; Immediates built from logical immediates and shifted copies.
; CHECK-LABEL: <imms>:
; CHECK:         mov w9, #0xf0f0f0f
; CHECK:         movk w9, #0x1234, lsl #16
; CHECK:         eor x9, x9, x9, lsl #32
; CHECK:         eon x9, x9, x9, lsl #32
; CHECK:         and x9, x9, #0xffffffffff00
; CHECK:         eor x9, x9, #0xffffffff000000
; CHECK:         orr x9, x9, x9, lsl #32
define void @imms(ptr %p) {
  store i32 u0x0f0f0f0f, ptr %p
  %p1 = getelementptr i8, ptr %p, i64 4
  store i32 u0x12345678, ptr %p1
  %p2 = getelementptr i8, ptr %p, i64 8
  store i64 u0x12345678edcba987, ptr %p2
  %p3 = getelementptr i8, ptr %p, i64 16
  store i64 u0xffff55550000aaaa, ptr %p3
  %p4 = getelementptr i8, ptr %p, i64 24
  store i64 u0x0000010101010100, ptr %p4
  %p5 = getelementptr i8, ptr %p, i64 32
  store i64 u0x00ff00ffff00ff00, ptr %p5
  %p6 = getelementptr i8, ptr %p, i64 40
  store i64 u0x1234567812345678, ptr %p6
  ret void
}

; CHECK-LABEL: <narrowcmp>:
; CHECK:         sxtb w0, w0
; CHECK-NEXT:    sxtb w1, w1
; CHECK-NEXT:    cmp w0, w1
; CHECK:         and w2, w2, #0xffff
; CHECK-NEXT:    and w3, w3, #0xffff
; CHECK-NEXT:    cmp w2, w3
define i32 @narrowcmp(i8 %a, i8 %b, i16 %c, i16 %d) {
  %x = icmp slt i8 %a, %b
  %y = icmp ult i16 %c, %d
  %r = and i1 %x, %y
  %e = zext i1 %r to i32
  ret i32 %e
}

; CHECK-LABEL: <ptrnull>:
; CHECK:         cmp x0, #0x0
; CHECK-NEXT:    cset w9, eq
define i1 @ptrnull(ptr %p) {
  %z = icmp eq ptr %p, null
  ret i1 %z
}

; CHECK-LABEL: <narrowdiv>:
; CHECK:         sxtb w9, w9
; CHECK-NEXT:    sdiv w0, w0, w9
; CHECK:         udiv w17, w2, w3
; CHECK-NEXT:    msub w2, w17, w3, w2
; CHECK:         asr w0, w0, w1
; CHECK:         lsr w2, w2, #3
define i16 @narrowdiv(i8 %a, i8 %b, i16 %c, i16 %d) {
  %x = sdiv i8 %a, %b
  %y = urem i16 %c, %d
  %z = ashr i8 %x, %b
  %w = lshr i16 %y, 3
  %s = sext i8 %z to i16
  %r = add i16 %s, %w
  ret i16 %r
}

; CHECK-LABEL: <intops>:
; CHECK:         orr x9, x9, #0xff
; CHECK:         lsl x9, x9, x10
; CHECK:         lsr x9, x9, x10
; CHECK-NEXT:    asr x9, x9, #7
; CHECK-NEXT:    udiv x9, x9, x1
; CHECK-NEXT:    sdiv x17, x9, x0
; CHECK-NEXT:    msub x9, x17, x0, x9
; CHECK:         sdiv w2, w2, w10
; CHECK:         mov w2, w2
define i64 @intops(i64 %a, i64 %b, i32 %c, i32 %d) {
  %x = and i64 %a, %b
  %y = or i64 %x, 255
  %z = xor i64 %y, 12345
  %w = and i32 %c, 7
  %v = or i32 %w, %d
  %m = mul i64 %z, %a
  %s = shl i64 %m, %b
  %t = lshr i64 %s, %b
  %q = ashr i64 %t, 7
  %d1 = udiv i64 %q, %b
  %d2 = srem i64 %d1, %a
  %d3 = sdiv i32 %v, %d
  %d4 = urem i32 %d3, %d
  %d5 = zext i32 %d4 to i64
  %r = add i64 %d5, %d2
  ret i64 %r
}

;; A floating-point constant is moved from x16 or wzr.
; CHECK-LABEL: <float>:
; CHECK:         str s0, [x0]
; CHECK:         ldr s16, [x9]
; CHECK-NEXT:    mov w16, #0x3fc00000
; CHECK-NEXT:    fmov s17, w16
; CHECK-NEXT:    fadd s16, s16, s17
; CHECK-NEXT:    fmov s17, wzr
; CHECK-NEXT:    fsub s16, s16, s17
; CHECK:         fmul s16, s16, s17
; CHECK-NEXT:    fdiv s16, s16, s0
; CHECK-NEXT:    fneg s16, s16
define float @float(ptr %p, float %x) {
  store float %x, ptr %p
  %v = load float, ptr @lf
  %a = fadd float %v, 1.5
  %b = fsub float %a, 0.0
  %c = fmul float %b, %x
  %d = fdiv float %c, %x
  %n = fneg float %d
  ret float %n
}

; CHECK-LABEL: <double>:
; CHECK:         mov x16, #0x4004000000000000
; CHECK-NEXT:    fmov d17, x16
; CHECK-NEXT:    fadd d16, d16, d17
; CHECK:         fsub d16, d16, d17
; CHECK:         fmul d16, d16, d17
; CHECK-NEXT:    fdiv d16, d16, d0
; CHECK-NEXT:    fneg d16, d16
define double @double(double %x) {
  %a = fadd double %x, 2.5
  %b = fsub double %a, %x
  %c = fmul double %b, %x
  %d = fdiv double %c, %x
  %n = fneg double %d
  ret double %n
}

; CHECK-LABEL: <fcmp32>:
; CHECK:         fcmp s0, s1
; CHECK-NEXT:    cset w9, eq
; CHECK-NEXT:    csinc w9, w9, wzr, vc
define i1 @fcmp32(float %a, float %b) {
  %c = fcmp ueq float %a, %b
  ret i1 %c
}

; CHECK-LABEL: <bitcasts>:
; CHECK:         fmov x9, d0
; CHECK-NEXT:    fmov w10, s1
; CHECK-NEXT:    fmov d16, x0
; CHECK-NEXT:    fmov s17, w1
define i64 @bitcasts(double %d, float %f, i64 %i, i32 %w, ptr %p) {
  %bd = bitcast double %d to i64
  %bf = bitcast float %f to i32
  %ib = bitcast i64 %i to double
  %wb = bitcast i32 %w to float
  store double %ib, ptr %p
  store float %wb, ptr %p
  %e = zext i32 %bf to i64
  %r = add i64 %bd, %e
  ret i64 %r
}

; CHECK-LABEL: <inttoptr32>:
; CHECK:         mov w0, w0
define ptr @inttoptr32(i32 %x) {
  %p = inttoptr i32 %x to ptr
  ret ptr %p
}

; CHECK-LABEL: <intfp>:
; CHECK:         scvtf s16, w0
; CHECK:         and w9, w9, #0xff
; CHECK-NEXT:    ucvtf s17, w9
; CHECK-NEXT:    sxtb w1, w1
; CHECK-NEXT:    scvtf d18, w1
; CHECK-NEXT:    ucvtf d19, x2
define void @intfp(i32 %w, i8 %b, i64 %l, ptr %p) {
  %a = sitofp i32 %w to float
  %c = uitofp i8 %b to float
  %d = sitofp i8 %b to double
  %e = uitofp i64 %l to double
  store float %a, ptr %p
  store float %c, ptr %p
  store double %d, ptr %p
  store double %e, ptr %p
  ret void
}

; CHECK-LABEL: <fpint>:
; CHECK:         fcvtzu w9, s16
; CHECK-NEXT:    fcvtzs x10, s0
; CHECK:         fcvtzs w11, d16
; CHECK-NEXT:    fcvt s1, d1
; CHECK-NEXT:    fcvt d1, s1
define i64 @fpint(float %f, double %d, ptr %p) {
  %u = fptoui float %f to i32
  %s = fptosi float %f to i64
  %t = fptosi double %d to i32
  %tr = fptrunc double %d to float
  %ex = fpext float %tr to double
  store double %ex, ptr %p
  %e1 = zext i32 %u to i64
  %e2 = sext i32 %t to i64
  %r = add i64 %e1, %e2
  %r2 = add i64 %r, %s
  ret i64 %r2
}

; CHECK-LABEL: <selects>:
; CHECK:         csel x1, x1, x2, ne
; CHECK:         fcsel s1, s1, s16, ne
; CHECK:         fmov d16, xzr
; CHECK-NEXT:    tst w0, #0x1
; CHECK-NEXT:    fcsel d0, d0, d16, ne
define double @selects(i1 %c, i64 %a, i64 %b, double %x, float %y, ptr %p) {
  %s = select i1 %c, i64 %a, i64 %b
  store i64 %s, ptr %p
  %t = select i1 %c, float %y, float 1.0
  store float %t, ptr %p
  %u = select i1 %c, double %x, double 0.0
  ret double %u
}

;; A two-element struct is copied a part at a time, and an i1 part is masked.
; CHECK-LABEL: <agg>:
; CHECK:         ldr x9, [x0]
; CHECK-NEXT:    str x9, [x29, #0x10]
; CHECK-NEXT:    ldr d16, [x0, #0x8]
; CHECK-NEXT:    str d16, [x29, #0x18]
; CHECK:         str d17, [x1, #0x8]
; CHECK:         and w12, w12, #0x1
; CHECK-NEXT:    strb w12, [x0]
define void @agg(ptr %p, ptr %q) {
  %v = load { i64, double }, ptr %p
  store { i64, double } %v, ptr %q
  %w = load { i1, i32 }, ptr %q
  store { i1, i32 } %w, ptr %p
  ret void
}

; CHECK-LABEL: <stores>:
; CHECK:         str wzr, [x0]
; CHECK:         str xzr, [x0]
; CHECK-NEXT:    and w1, w1, #0x1
; CHECK-NEXT:    strb w1, [x0]
define void @stores(ptr %p, i32 %x) {
  store i32 0, ptr %p
  store ptr null, ptr %p
  %t = trunc i32 %x to i1
  store i1 %t, ptr %p
  ret void
}

; CHECK-LABEL: <scaled>:
; CHECK:         add x9, x9, x10, lsl #2
; CHECK-NEXT:    mov x17, #0xc
; CHECK-NEXT:    madd x0, x1, x17, x0
define i32 @scaled(ptr %p, i64 %i) {
  %a = getelementptr i32, ptr %p, i64 %i
  %b = getelementptr [3 x i32], ptr %p, i64 %i
  %x = load i32, ptr %a
  %y = load i32, ptr %b
  %s = add i32 %x, %y
  ret i32 %s
}

; CHECK-LABEL: <goff>:
; CHECK:         adrp x9, 0x0
; CHECK-NEXT:      R_AARCH64_ADR_PREL_PG_HI21 .bss+0x30
define i64 @goff() {
  %v = load i64, ptr getelementptr (i8, ptr @la, i64 16)
  ret i64 %v
}

;; A deferred address used as a value, and loads folded into their sext.
; CHECK-LABEL: <deferred>:
; CHECK:         add x9, x29, #0x20
; CHECK-NEXT:    str x9, [x0]
; CHECK:         ldrsb x9, [x1]
; CHECK-NEXT:    ldrsh w10, [x1]
; CHECK-NEXT:    ldrsw x1, [x1]
define i64 @deferred(ptr %p, ptr %q) {
  %a = alloca [4 x i64]
  %g = getelementptr [4 x i64], ptr %a, i64 0, i64 2
  store ptr %g, ptr %p
  %v = load i8, ptr %q
  %s = sext i8 %v to i64
  %h = load i16, ptr %q
  %t = sext i16 %h to i32
  %w = load i32, ptr %q
  %u = sext i32 %w to i64
  %e = sext i32 %t to i64
  %r = add i64 %s, %u
  %r2 = add i64 %r, %e
  ret i64 %r2
}

;; A nonlazybind callee is called through the GOT.
; CHECK-LABEL: <calls>:
; CHECK:         adrp x16, 0x0
; CHECK-NEXT:      R_AARCH64_ADR_GOT_PAGE nlb
; CHECK-NEXT:    ldr x16, [x16]
; CHECK-NEXT:      R_AARCH64_LD64_GOT_LO12_NC nlb
; CHECK-NEXT:    blr x16
; CHECK-NEXT:    ldrb w0, [x29, #0x10]
; CHECK-NEXT:    sxtb w0, w0
; CHECK-NEXT:    ldrh w1, [x29, #0x18]
; CHECK-NEXT:    and w1, w1, #0xffff
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 exts
; CHECK-NEXT:    ldr x9, [x29, #0x20]
; CHECK-NEXT:    ldr x10, [x9]
; CHECK-NEXT:    mov x0, x9
; CHECK-NEXT:    blr x10
; CHECK-NEXT:    str xzr, [sp]
; CHECK:           R_AARCH64_CALL26 nine
; CHECK-NEXT:    ldr x9, [x29, #0x28]
; CHECK-NEXT:    blr x9
declare void @nlb(i32) nonlazybind
declare void @exts(i8 signext, i16 zeroext)
declare i64 @nine(i64, i64, i64, i64, i64, i64, i64, i64, i64)
define void @calls(i8 %a, i16 %b, ptr %pp, ptr %fp) {
  call void @nlb(i32 1)
  call void @exts(i8 signext %a, i16 zeroext %b)
  %f = load ptr, ptr %pp
  call void %f(ptr %pp)
  %r = call i64 @nine(i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, i64 0)
  call void %fp(i64 %r)
  ret void
}

; CHECK-LABEL: <sret>:
; CHECK:         str x9, [x8]
; CHECK-NEXT:    mov w0, #0x1
; CHECK-NEXT:    bl
; CHECK-NEXT:      R_AARCH64_CALL26 mksret
declare void @mksret(ptr sret([3 x i64]), i32)
define void @sret(ptr sret([3 x i64]) %r) {
  store i64 1, ptr %r
  call void @mksret(ptr sret([3 x i64]) %r, i32 1)
  ret void
}

;; Named stack arguments move the start of the variadic stack area.
; CHECK-LABEL: <vacopy>:
; CHECK:         add x17, x29, #0x120
; CHECK:         add x17, x17, #0x8
; CHECK-NEXT:    str x17, [x29, #0xd0]
; CHECK:         ldr x9, [x29, #0xd8]
; CHECK-NEXT:    str x9, [x29, #0xf8]
; CHECK:         ldr x9, [x29, #0xf0]
; CHECK-NEXT:    str x9, [x29, #0x110]
define void @vacopy(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h, i64 %i, ...) {
  %ap = alloca [32 x i8]
  %ap2 = alloca [32 x i8]
  call void @llvm.va_start(ptr %ap)
  call void @llvm.va_copy(ptr %ap2, ptr %ap)
  call void @ext(ptr %ap2)
  ret void
}

; CHECK-LABEL: <phizero>:
; CHECK:         str xzr, [x29, #0x10]
define i32 @phizero(i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %j
b:
  br label %j
j:
  %p = phi i32 [ 0, %a ], [ 5, %b ]
  ret i32 %p
}

; CHECK-LABEL: <traps>:
; CHECK:         brk #0xf000
; CHECK:         brk #0x1
define void @traps(i1 %c) {
  br i1 %c, label %a, label %b
a:
  call void @llvm.debugtrap()
  ret void
b:
  call void @llvm.trap()
  unreachable
}

;; A defined i1 shift is by 0, whatever the upper bits of the amount.
; CHECK-LABEL: <shl_i1>:
; CHECK:         mov x29, sp
; CHECK-NEXT:    ldp x29, x30, [sp], #0x10
define i1 @shl_i1(i1 %a, i32 %x) {
  %t = trunc i32 %x to i1
  %s = shl i1 %a, %t
  ret i1 %s
}

; CHECK-LABEL: <returnaddress>:
; CHECK:         mov x29, sp
; CHECK-NEXT:    ldr x9, [x29, #0x8]
define ptr @returnaddress() {
  %ra = call ptr @llvm.returnaddress(i32 0)
  ret ptr %ra
}
