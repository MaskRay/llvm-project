// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm -disable-llvm-passes %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm -disable-llvm-passes %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

#include "Inputs/coroutine.h"

struct S {
  ~S();
};

TaskWithEH throw_in_body(bool b) {
  if (b)
    throw 42;
  co_return;
}

// CIR-LABEL: cir.func {{.*}} @_Z13throw_in_bodyb(
// CIR:         cir.coroutine
// CIR:         }, body : {
// CIR:           cir.try {
// CIR:             cir.if %{{.*}} {
// CIR:               cir.throw %{{.*}} : !cir.ptr<!s32i>, @_ZTIi
// CIR-NEXT:          cir.unreachable
// CIR:             cir.co_return
// CIR:           } catch all (%{{.*}}: !cir.eh_token {{.*}}) {
// CIR:             cir.call @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv

// LLVM-LABEL: define dso_local void @_Z13throw_in_bodyb(
// LLVM:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:            to label %[[UNREACH:[0-9]+]] unwind label %[[LPAD:[0-9]+]]
// LLVM:       [[UNREACH]]:
// LLVM-NEXT:    unreachable
// LLVM:       [[LPAD]]:
// LLVM-NEXT:    landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         invoke void @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv(

// OGCG-LABEL: define dso_local void @_Z13throw_in_bodyb(
// OGCG:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// OGCG-NEXT:            to label %[[UNREACH:[a-z0-9.]+]] unwind label %[[LPAD:[a-z0-9.]+]]
// OGCG:       [[LPAD]]:
// OGCG-NEXT:    landingpad { ptr, i32 }
// OGCG-NEXT:            catch ptr null
// OGCG:         call ptr @__cxa_begin_catch(
// OGCG:         invoke void @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv(
// OGCG:       [[UNREACH]]:
// OGCG-NEXT:    unreachable

TaskWithEH throw_in_cleanup_in_body(bool b) {
  {
    S s;
    if (b)
      throw 42;
  }
  co_return;
}

// CIR-LABEL: cir.func {{.*}} @_Z24throw_in_cleanup_in_bodyb(
// CIR:         cir.coroutine
// CIR:         }, body : {
// CIR:           cir.try {
// CIR:             %[[S:.*]] = cir.alloca "s"
// CIR:             cir.cleanup.scope {
// CIR:               cir.if %{{.*}} {
// CIR:                 cir.throw %{{.*}} : !cir.ptr<!s32i>, @_ZTIi
// CIR-NEXT:            cir.unreachable
// CIR:             } cleanup all {
// CIR-NEXT:          cir.call @_ZN1SD1Ev(%[[S]])
// CIR:             cir.co_return
// CIR:           } catch all (%{{.*}}: !cir.eh_token {{.*}}) {
// CIR:             cir.call @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv

// LLVM-LABEL: define dso_local void @_Z24throw_in_cleanup_in_bodyb(
// LLVM:         %[[S:.*]] = alloca %struct.S
// LLVM:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:            to label %[[UNREACH:[0-9]+]] unwind label %[[LPAD:[0-9]+]]
// LLVM:       [[UNREACH]]:
// LLVM-NEXT:    unreachable
// LLVM:       [[LPAD]]:
// LLVM-NEXT:    landingpad { ptr, i32 }
// LLVM-NEXT:            catch ptr null
// LLVM:         call void @_ZN1SD1Ev(ptr {{.*}} %[[S]])
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         invoke void @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv(

// OGCG-LABEL: define dso_local void @_Z24throw_in_cleanup_in_bodyb(
// OGCG:         %[[S:.*]] = alloca %struct.S
// OGCG:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// OGCG-NEXT:            to label %[[UNREACH:[a-z0-9.]+]] unwind label %[[LPAD:[a-z0-9.]+]]
// OGCG:       [[LPAD]]:
// OGCG-NEXT:    landingpad { ptr, i32 }
// OGCG-NEXT:            catch ptr null
// OGCG:         call void @_ZN1SD1Ev(ptr {{.*}} %[[S]])
// OGCG:         call ptr @__cxa_begin_catch(
// OGCG:         invoke void @_ZN10TaskWithEH12promise_type19unhandled_exceptionEv(
// OGCG:       [[UNREACH]]:
// OGCG-NEXT:    unreachable
