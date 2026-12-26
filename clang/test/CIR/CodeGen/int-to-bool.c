// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s

void f(void);

// CHECK-LABEL: define {{.*}} @logical(
// CHECK:         br i1 %{{.*}}, label %[[RHS:.*]], label %[[END:.*]]
// CHECK-NOT:     zext
// CHECK:         call void @f()
void logical(int a, int b) {
  if (!(a < b) && b)
    f();
}

// The value of the condition is needed after it has been converted to bool.
// CHECK-LABEL: define {{.*}} @elvis(
// CHECK:         %[[CMP:.*]] = icmp slt i32
// CHECK-NEXT:    %[[EXT:.*]] = zext i1 %[[CMP]] to i32
// CHECK-NEXT:    br i1 %[[CMP]],
// CHECK:         phi i32 [ %[[EXT]], %{{.*}} ], [ %{{.*}}, %{{.*}} ]
int elvis(int a, int b, int c) {
  return (a < b) ?: c;
}
