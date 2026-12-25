// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++2c -fexceptions -fcxx-exceptions -fdirect-ssa -emit-llvm %s -o - | FileCheck %s

int g(int);
struct S {
  int v;
  S(int);
  ~S();
  int get();
};

// CHECK-LABEL: @_Z9referenceRii(
// CHECK-NOT:     alloca
// CHECK:         [[V:%.*]] = load i32, ptr %r
// CHECK-NEXT:    [[ADD:%.*]] = add nsw i32 [[V]], %n
// CHECK-NEXT:    store i32 [[ADD]], ptr %r
int reference(int &r, int n) {
  int &q = r;
  q += n;
  return q;
}

// The return value flows through the cleanup.
// CHECK-LABEL: @_Z7cleanupi(
// CHECK-NOT:     %retval = alloca
// CHECK:       cleanup:
// CHECK-NEXT:    [[RET:%.*]] = phi i32 [ {{.*}}, %if.end ], [ 1, %if.then ]
// CHECK-NEXT:    call void @_ZN1SD1Ev(
// CHECK:         ret i32 [[RET]]
int cleanup(int n) {
  S s(n);
  if (n)
    return 1;
  return n + 2;
}

// The handler sees the value at each call that may throw.
// CHECK-LABEL: @_Z7handleri(
// CHECK-NOT:     %r = alloca
// CHECK:         invoke {{.*}} @_Z1gi(i32 noundef %n)
// CHECK-NEXT:      to label %[[CONT:.*]] unwind label %[[LPAD:.*]]
// CHECK:       [[CONT]]:
// CHECK:       [[LPAD]]:
// CHECK-NEXT:    phi i32 [ 2, %[[CONT]] ], [ 1, %entry ]
int handler(int n) {
  int r = 1;
  try {
    g(n);
    r = 2;
    g(r);
    r = 3;
  } catch (...) {
    r = -r;
  }
  return r;
}

// Captured by reference, a has an address; captured by copy, b does not.
// CHECK-LABEL: @_Z6lambdai(
// CHECK:         %a = alloca i32
// CHECK-NOT:     %b = alloca
int lambda(int n) {
  int a = n, b = n + 1;
  return [&a, b] { return a += b; }() + b;
}

// CHECK-LABEL: @_Z9expansionv(
// CHECK:         %x = alloca i32
// CHECK-NOT:     %sum = alloca
int expansion() {
  int x = 1, sum = 0;
  template for (auto &v : {x})
    sum += v;
  return sum;
}

// 'this' is an ordinary value.
// CHECK-LABEL: define {{.*}} @_ZN1S3getEv(
// CHECK-NOT:     alloca
// CHECK:         getelementptr inbounds nuw i8, ptr %this, i64 0
int S::get() { return v; }
