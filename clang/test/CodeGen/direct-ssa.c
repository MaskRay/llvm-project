// RUN: %clang_cc1 -triple x86_64-linux-gnu -Wno-gcc-compat -ffp-contract=on -fdirect-ssa -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -Wno-gcc-compat -fno-direct-ssa -emit-llvm %s -o - | FileCheck %s --check-prefix=OFF

void use(int *);
int g(int);

// OFF-LABEL: @branch(
// OFF:         %r = alloca i32

// CHECK-LABEL: @branch(
// CHECK-NOT:     alloca
// CHECK:       if.end:
// CHECK-NEXT:    [[R:%.*]] = phi i32 [ %b, %if.else ], [ %a, %if.then ]
// CHECK-NEXT:    ret i32 [[R]]
int branch(int a, int b) {
  int r;
  if (a > b)
    r = a;
  else
    r = b;
  return r;
}

// The PHI for the unmodified n is removed.
// CHECK-LABEL: @loop(
// CHECK-NOT:     alloca
// CHECK:       for.cond:
// CHECK-NEXT:    [[S:%.*]] = phi i32 [ [[ADD:%.*]], %for.inc ], [ 0, %entry ]
// CHECK-NEXT:    [[I:%.*]] = phi i32 [ [[INC:%.*]], %for.inc ], [ 0, %entry ]
// CHECK-NEXT:    icmp slt i32 [[I]], %n
// CHECK:         [[ADD]] = add nsw i32 [[S]], [[I]]
// CHECK:         [[INC]] = add nsw i32 [[I]], 1
// CHECK:         ret i32 [[S]]
int loop(int n) {
  int s = 0;
  for (int i = 0; i < n; ++i)
    s += i;
  return s;
}

// CHECK-LABEL: @backward_goto(
// CHECK-NOT:     alloca
// CHECK:       again:
// CHECK-NEXT:    phi i32 [ [[INC:%.*]], %if.then ], [ 0, %entry ]
// CHECK-NEXT:    [[INC]] = add
int backward_goto(int n) {
  int i = 0;
again:
  ++i;
  if (i < n)
    goto again;
  return i;
}

// Only the variable whose address is taken has an alloca.
// CHECK-LABEL: @escape(
// CHECK:         %x = alloca i32
// CHECK-NOT:     alloca
// CHECK:         call void @use(ptr noundef %x)
int escape(int a) {
  int x = a, y = a + 1;
  use(&x);
  return x + y;
}

// CHECK-LABEL: @volatile_var(
// CHECK:         %v = alloca i32
// CHECK:         store volatile i32 %a, ptr %v
int volatile_var(int a) {
  volatile int v = a;
  return v;
}

// CHECK-LABEL: @uninitialized(
// CHECK:         ret i32 undef
int uninitialized(void) {
  int x;
  return x;
}

// The value of x must survive its conversion to bool.
// CHECK-LABEL: @zext_bool(
// CHECK:         [[EXT:%.*]] = zext i1 %{{.*}} to i32
// CHECK:         add nsw i32 [[EXT]], [[EXT]]
int zext_bool(int a, int b) {
  int x = a && b;
  if (x)
    return x + x;
  return 0;
}

// FP contraction is limited to a statement.
// CHECK-LABEL: @fma_statements(
// CHECK-NOT:     fmuladd
// CHECK:         fmul float
// CHECK-NEXT:    fadd float
// CHECK-LABEL: @fma_expression(
// CHECK:         call float @llvm.fmuladd.f32
float fma_statements(float a, float b, float c) {
  float t = a * b;
  return t + c;
}
float fma_expression(float a, float b, float c) { return a * b + c; }

// The unreachable block that reads j is erased.
// CHECK-LABEL: @erased_block(
// CHECK:         ret void
void erased_block(int *p) {
  int i, j;
  for (i = 2; i != 10; ++i)
    for (j = 3; j < 22; (void)({ ++j; break; j; }))
      *p = 7;
}

// CHECK-LABEL: @indirect_call(
// CHECK-NOT:     alloca
// CHECK:         call i32 %f(i32 noundef 1)
int indirect_call(int (*f)(int)) { return f(1); }
