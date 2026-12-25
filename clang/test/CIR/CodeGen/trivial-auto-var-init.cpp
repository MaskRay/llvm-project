// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fdeclspec -fclangir -ftrivial-auto-var-init=pattern -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,PATTERN
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fdeclspec -fclangir -ftrivial-auto-var-init=zero -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,ZERO
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fdeclspec -fclangir -ftrivial-auto-var-init=pattern -ftrivial-auto-var-init-max-size=8 -emit-llvm %s -o - | FileCheck %s --check-prefix=MAX

struct S { char c; int i; };
template <typename... T> void use(T *...);

// CHECK-LABEL: @_Z6valuesi(
// PATTERN-DAG: store i32 -1431655766, ptr {{.*}}, !annotation [[AUTO:![0-9]+]]
// PATTERN-DAG: store ptr inttoptr (i64 -6148914691236517206 to ptr), {{.*}}, !annotation [[AUTO]]
// PATTERN-DAG: store double {{.*}}nan{{.*}}, !annotation [[AUTO]]
// PATTERN-DAG: call void @llvm.memset{{.*}}(ptr align 4 {{.*}}, i8 -86, i64 8, i1 false), !annotation [[AUTO]]
// PATTERN-DAG: call void @llvm.memset{{.*}}(ptr align 16 {{.*}}, i8 -1, i64 32, i1 false), !annotation [[AUTO]]
// PATTERN-DAG: [[SIZE:%.*]] = mul nuw i64 {{.*}}, 4
// PATTERN-DAG: call void @llvm.memset{{.*}}(ptr align 16 {{.*}}, i8 -86, i64 [[SIZE]], i1 false), !annotation [[AUTO]]
// ZERO-DAG:    store i32 0, ptr {{.*}}, !annotation [[AUTO:![0-9]+]]
// ZERO-DAG:    store ptr null, {{.*}}, !annotation [[AUTO]]
// ZERO-DAG:    store double 0.0{{.*}}, !annotation [[AUTO]]
// ZERO-DAG:    call void @llvm.memset{{.*}}(ptr align 4 {{.*}}, i8 0, i64 8, i1 false), !annotation [[AUTO]]
// CHECK:       ret void
// MAX-LABEL: @_Z6valuesi(
// MAX-NOT:     i64 32
// MAX:         call void @llvm.memset{{.*}}, i8 -86, i64 8, i1 false)
// MAX-NOT:     i64 32
// MAX:       ret void
void values(int n) {
  int i;
  void *p;
  double d;
  S s;
  double a[4];
  int vla[n];
  use(&i, &p, &d, &s, a, vla);
}

// CHECK-LABEL: @_Z7builtini(
// CHECK:         call void @llvm.memset{{.*}}, !annotation [[AUTO]]
// CHECK-NOT:     !annotation
// CHECK:       ret void
void builtin(int n) {
  use(__builtin_alloca(n), __builtin_alloca_uninitialized(n));
}

struct __declspec(no_init_all) Excluded { int i; };

// CHECK-LABEL: @_Z8excludedv(
// CHECK-NOT:     !annotation
// CHECK:       ret void
void excluded() {
  [[clang::uninitialized]] int i;
  Excluded e;
  static int s;
  constexpr int c = 1;
  use(&i, &e, &s, &c);
}

__declspec(no_init_all) void excludedFunction() {
// CHECK-LABEL: @_Z16excludedFunctionv(
// CHECK-NOT:     !annotation
// CHECK:       ret void
  int i;
  use(&i);
}

// CHECK: [[AUTO]] = !{!"auto-init"}
