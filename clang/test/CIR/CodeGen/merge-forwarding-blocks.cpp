// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s

// Scopes do not leave blocks behind that only forward control.

// CHECK-LABEL: define {{.*}} @_Z11fwd_if_elseiii(
// CHECK:         store i32 %2, ptr {{%.*}}, align 4
// CHECK-NEXT:    [[C:%.*]] = load i32, ptr {{%.*}}, align 4
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[C]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[THEN:[0-9]+]], label %[[ELSE:[0-9]+]]
// CHECK:       [[THEN]]:
// CHECK-NEXT:    [[A:%.*]] = load i32,
// CHECK-NEXT:    store i32 [[A]],
// CHECK-NEXT:    br label %[[RETURN:[0-9]+]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:    [[B:%.*]] = load i32,
// CHECK-NEXT:    store i32 [[B]],
// CHECK-NEXT:    br label %[[RETURN]]
// CHECK:       [[RETURN]]:
// CHECK-NEXT:    load i32,
// CHECK-NEXT:    ret i32
int fwd_if_else(int c, int a, int b) {
  if (c)
    return a;
  else
    return b;
}

// CHECK-LABEL: define {{.*}} @_Z8fwd_loopi(
// CHECK:         br label %[[COND:[0-9]+]]
// CHECK:       [[COND]]:
// CHECK:         br i1
// CHECK:         {{%.*}} = add nsw i32 {{%.*}}, {{%.*}}
// CHECK-NOT:     br label
// CHECK:         {{%.*}} = add nsw i32 {{%.*}}, 1
// CHECK:         br label %[[COND]]
// CHECK-NOT:     br label
// CHECK:       }
int fwd_loop(int n) {
  int total = 0;
  for (int i = 0; i < n; ++i)
    total += i;
  return total;
}
