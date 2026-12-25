// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s

bool a();
bool b();
void f();
void g();

// CHECK-LABEL: define {{.*}} @_Z7andThenv()
// CHECK-NEXT:    %[[A:.*]] = call {{.*}} @_Z1av()
// CHECK-NEXT:    br i1 %[[A]], label %[[RHS:.*]], label %[[END:.*]]
// CHECK:       [[RHS]]:
// CHECK-NEXT:    %[[B:.*]] = call {{.*}} @_Z1bv()
// CHECK-NEXT:    br i1 %[[B]], label %[[END]], label %[[THEN:.*]]
// CHECK:       [[THEN]]:
// CHECK-NEXT:    call void @_Z1fv()
// CHECK-NEXT:    br label %[[END]]
// CHECK:       [[END]]:
// CHECK-NEXT:    ret void
void andThen() {
  if (a() && !b())
    f();
}

// CHECK-LABEL: define {{.*}} @_Z5mixedv()
// CHECK-NEXT:    %[[A:.*]] = call {{.*}} @_Z1av()
// CHECK-NEXT:    br i1 %[[A]], label %[[ARM1:.*]], label %[[ARM2:.*]]
// CHECK:       [[ARM1]]:
// CHECK-NEXT:    %[[B:.*]] = call {{.*}} @_Z1bv()
// CHECK-NEXT:    br i1 %[[B]], label %[[THEN:.*]], label %[[ELSE:.*]]
// CHECK:       [[ARM2]]:
// CHECK-NEXT:    %[[A2:.*]] = call {{.*}} @_Z1av()
// CHECK-NEXT:    br i1 %[[A2]], label %[[ELSE]], label %[[RHS:.*]]
// CHECK:       [[RHS]]:
// CHECK-NEXT:    %[[B2:.*]] = call {{.*}} @_Z1bv()
// CHECK-NEXT:    br i1 %[[B2]], label %[[ELSE]], label %[[THEN]]
// CHECK:       [[THEN]]:
// CHECK-NEXT:    call void @_Z1fv()
// CHECK:       [[ELSE]]:
// CHECK-NEXT:    call void @_Z1gv()
void mixed() {
  if (a() ? b() : !(a() || b()))
    f();
  else
    g();
}

// CHECK-LABEL: define {{.*}} @_Z9constantsv()
// CHECK-NEXT:    %[[A:.*]] = call {{.*}} @_Z1av()
// CHECK-NEXT:    br i1 %[[A]], label %[[THEN:.*]], label %[[END:.*]]
// CHECK:       [[THEN]]:
// CHECK-NEXT:    call void @_Z1fv()
// CHECK-NEXT:    br label %[[END]]
// CHECK:       [[END]]:
// CHECK-NEXT:    %[[B:.*]] = call {{.*}} @_Z1bv()
// CHECK-NEXT:    br i1 %[[B]],
void constants() {
  if (a() && true)
    f();
  if (0 || b())
    g();
}

// CHECK-LABEL: define {{.*}} @_Z5valuev()
// CHECK:         %[[B:.*]] = call {{.*}} @_Z1bv()
// CHECK:         %[[X:.*]] = phi i1 [ %[[B]], %{{.*}} ], [ false, %{{.*}} ]
// CHECK-NEXT:    zext i1 %[[X]] to i8
void value() {
  if (bool x = a() && b())
    f();
}

// The label keeps the dead branch.
// CHECK-LABEL: define {{.*}} @_Z8intoDeadv()
// CHECK-NEXT:    br label %[[END:.*]]
// CHECK:       [[LABEL:.*]]: {{.*}}; preds
// CHECK-NEXT:    call void @_Z1gv()
// CHECK-NEXT:    br label %[[END]]
// CHECK:       [[END]]:
// CHECK-NEXT:    %[[A:.*]] = call {{.*}} @_Z1av()
// CHECK-NEXT:    br i1 %[[A]], label %[[LABEL]],
void intoDead() {
  if (0) {
    f();
  l:
    g();
  }
  if (a())
    goto l;
}

struct S {
  S(int);
  ~S();
  bool ok();
};

// The temporary of an arm lives until the end of the condition.
// CHECK-LABEL: define {{.*}} @_Z9temporaryb(
// CHECK:         store i8 0, ptr %[[ACTIVE:.*]], align 1
// CHECK:         invoke void @_ZN1SC1Ei(
// CHECK:         store i8 1, ptr %[[ACTIVE]], align 1
// CHECK-NEXT:    invoke {{.*}} @_ZN1S2okEv(
// CHECK:         invoke {{.*}} @_Z1bv()
// CHECK:         load i8, ptr %[[ACTIVE]], align 1
// CHECK:         call void @_ZN1SD1Ev(
void temporary(bool c) {
  if ((c ? S(1).ok() : a()) ? b() : a())
    f();
}
