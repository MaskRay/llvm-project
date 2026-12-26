// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

struct A { A(); ~A(); };
struct B { B(); ~B(); };
bool cond();
void use(int);

// The variables of a block share a cir.cleanup.scope.

void shared() {
  A a;
  B b;
  use(0);
}

// CIR-LABEL: cir.func {{.*}} @_Z6sharedv(
// CIR:         cir.call @_ZN1AC1Ev(%[[A:[0-9]+]])
// CIR-NEXT:    cir.cleanup.scope {
// CIR-NEXT:      cir.cleanup normal {
// CIR-NEXT:        cir.call @_ZN1AD1Ev(%[[A]])
// CIR-NEXT:        cir.yield
// CIR-NEXT:      }
// CIR-NEXT:      cir.call @_ZN1BC1Ev(%[[B:[0-9]+]])
// CIR-NEXT:      cir.cleanup normal {
// CIR-NEXT:        cir.call @_ZN1BD1Ev(%[[B]])
// CIR-NEXT:        cir.yield
// CIR-NEXT:      }
// CIR-NEXT:      %{{.*}} = cir.const #cir.int<0>
// CIR-NEXT:      cir.call @_Z3usei(
// CIR-NEXT:      cir.yield
// CIR-NEXT:    }

// LLVM-LABEL: define {{.*}} @_Z6sharedv(
// LLVM:         call void @_Z3usei(
// LLVM-NEXT:    call void @_ZN1BD1Ev(
// LLVM-NEXT:    call void @_ZN1AD1Ev(

// A jump runs the cleanups that cover the goto and not the label.

void backward() {
  A a;
again:
  B b;
  if (cond())
    goto again;
  use(1);
}

// CIR-LABEL: cir.func {{.*}} @_Z8backwardv(
// CIR:         cir.cleanup normal {
// CIR-NEXT:      cir.call @_ZN1AD1Ev(
// CIR:         cir.label "again"
// CIR-NEXT:    cir.call @_ZN1BC1Ev(
// CIR-NEXT:    cir.cleanup normal {
// CIR-NEXT:      cir.call @_ZN1BD1Ev(
// CIR:         cir.goto "again"

// LLVM-LABEL: define {{.*}} @_Z8backwardv(
// LLVM:         br label %[[AGAIN:.*]]
// LLVM:       [[AGAIN]]:
// LLVM:         call void @_ZN1BC1Ev(
// LLVM:         call void @_Z3usei(
// LLVM:         call void @_ZN1BD1Ev(
// LLVM-NEXT:    %[[DEST:.*]] = load i32,
// LLVMCIR-NEXT: switch i32 %[[DEST]], label %[[AGAIN]] [
// OGCG-NEXT:    switch i32 %[[DEST]], label %{{.*}} [
// OGCG-NEXT:      i32 {{[0-9]+}}, label %[[AGAIN]]
// LLVM:         call void @_ZN1AD1Ev(

void inside() {
  A a;
  B b;
  if (cond())
    goto end;
  use(2);
end:
  use(3);
}

// LLVM-LABEL: define {{.*}} @_Z6insidev(
// LLVM-NOT:     D1Ev
// LLVM:         call void @_Z3usei(i32 {{.*}}2)
// LLVM-NOT:     D1Ev
// LLVM:         call void @_Z3usei(i32 {{.*}}3)
// LLVM-NEXT:    call void @_ZN1BD1Ev(
// LLVM-NEXT:    call void @_ZN1AD1Ev(

void enter() {
  A a;
  if (cond())
    goto skip;
  use(4);
  int n;
skip:
  B b;
  if (cond())
    goto skip;
  use(5);
}

// LLVM-LABEL: define {{.*}} @_Z5enterv(
// LLVM:         br label %[[SKIP:.*]]
// LLVM:       [[SKIP]]:
// LLVM-NEXT:    call void @_ZN1BC1Ev(
// LLVM:         call void @_ZN1BD1Ev(
// LLVM-NEXT:    %[[DEST:.*]] = load i32,
// LLVMCIR-NEXT: switch i32 %[[DEST]], label %[[SKIP]] [
// OGCG-NEXT:    switch i32 %[[DEST]], label %{{.*}} [
// OGCG-NEXT:      i32 {{[0-9]+}}, label %[[SKIP]]
// LLVM:         call void @_ZN1AD1Ev(
