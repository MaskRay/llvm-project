// The stack does not limit how many variables of a block have cleanups.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fcxx-exceptions -fexceptions -O1 -disable-llvm-passes -emit-llvm %s -o - | FileCheck %s

struct S { S(); ~S(); };

#define R0(M, n) M(n##0) M(n##1) M(n##2) M(n##3) M(n##4) M(n##5) M(n##6) M(n##7)
#define R1(M, n) R0(M, n##0) R0(M, n##1) R0(M, n##2) R0(M, n##3) R0(M, n##4) R0(M, n##5) R0(M, n##6) R0(M, n##7)
#define R2(M, n) R1(M, n##0) R1(M, n##1) R1(M, n##2) R1(M, n##3) R1(M, n##4) R1(M, n##5) R1(M, n##6) R1(M, n##7)
#define R3(M, n) R2(M, n##0) R2(M, n##1) R2(M, n##2) R2(M, n##3) R2(M, n##4) R2(M, n##5) R2(M, n##6) R2(M, n##7)

#define VAR(n) S n;
void variables() { R3(VAR, v) R3(VAR, w) }

// CHECK-LABEL: define {{.*}} @_Z9variablesv(
// CHECK:         call void @_ZN1SD1Ev(ptr {{.*}} %[[V:.*]])
// CHECK:         ret void
