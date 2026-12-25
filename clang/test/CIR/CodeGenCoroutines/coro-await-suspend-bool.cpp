// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -Wno-coroutine-missing-unhandled-exception -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -disable-llvm-passes -Wno-coroutine-missing-unhandled-exception %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes -Wno-coroutine-missing-unhandled-exception %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

#include "Inputs/coroutine.h"

struct Task {
  struct promise_type {
    Task get_return_object() { return {}; }
    std::suspend_never initial_suspend() noexcept { return {}; }
    std::suspend_never final_suspend() noexcept { return {}; }
    void return_void() {}
    void unhandled_exception() {}
  };
};

struct BoolAwaiter {
  bool await_ready() { return false; }
  bool await_suspend(std::coroutine_handle<>) { return false; }
  void await_resume() {}
};

// CIR-LABEL: cir.func coroutine {{.*}} @_Z15await_bool_vetov
// LLVM-LABEL: define dso_local void @_Z15await_bool_vetov
// OGCG-LABEL: define dso_local void @_Z15await_bool_vetov
Task await_bool_veto() {
  // CIR: cir.await(user, ready : {
  // CIR:   %[[READY:.*]] = cir.call @_ZN11BoolAwaiter11await_readyEv(%{{.*}}) : (!cir.ptr<!rec_BoolAwaiter>{{.*}}) -> (!cir.bool{{.*}})
  // CIR:   cir.condition(%[[READY]])
  // CIR: }, suspend : {
  // CIR:   %[[SUSPEND_RET:.*]] = cir.call @_ZN11BoolAwaiter13await_suspendESt16coroutine_handleIvE(%{{.*}}) : (!cir.ptr<!rec_BoolAwaiter>{{.*}}) -> (!cir.bool{{.*}})
  // CIR:   cir.coro.suspend_point(%[[SUSPEND_RET]])
  // CIR: }, resume : {
  // CIR:   cir.call @_ZN11BoolAwaiter12await_resumeEv(%{{.*}}) : (!cir.ptr<!rec_BoolAwaiter>{{.*}}) -> ()
  // CIR:   cir.yield
  // CIR: },)

  // LLVM:   %[[READY:.*]] = call noundef zeroext i1 @_ZN11BoolAwaiter11await_readyEv(ptr {{.*}} %[[AWAITER:[0-9]+]])
  // LLVM-NEXT:   br i1 %[[READY]], label %[[RESUME:[0-9]+]], label %[[SUSPEND:[0-9]+]]
  // LLVM: [[SUSPEND]]:
  // LLVM-NEXT:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
  // LLVM:   %[[SUSPEND_RET:.*]] = call noundef zeroext i1 @_ZN11BoolAwaiter13await_suspendESt16coroutine_handleIvE(ptr {{.*}} %[[AWAITER]])
  // LLVM-NEXT:   br i1 %[[SUSPEND_RET]], label %[[DO_SUSPEND:[0-9]+]], label %[[RESUME]]
  // LLVM: [[DO_SUSPEND]]:
  // LLVM-NEXT:   %[[RES:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
  // LLVM-NEXT:   switch i8 %[[RES]], label %{{.*}} [
  // LLVM-NEXT:     i8 0, label %[[RESUME]]
  // LLVM-NEXT:     i8 1, label %{{.*}}
  // LLVM-NEXT:   ]
  // LLVM: [[RESUME]]:
  // LLVM-NEXT:   call void @_ZN11BoolAwaiter12await_resumeEv(ptr {{.*}} %[[AWAITER]])

  // OGCG:   %[[READY_RES:.*]] = call noundef zeroext i1 @_ZN11BoolAwaiter11await_readyEv(ptr {{.*}})
  // OGCG:   br i1 %[[READY_RES]], label %[[AWAIT_READY_DEST:.*]], label %[[AWAIT_SUSPEND:.*]]
  // OGCG: [[AWAIT_SUSPEND]]:
  // OGCG:   %[[SUSP_RET:.*]] = call i1 @llvm.coro.await.suspend.bool(ptr {{.*}}, ptr {{.*}}, ptr {{.*}})
  // OGCG:   br i1 %[[SUSP_RET]], label %{{.*}}, label %[[AWAIT_READY_DEST]]
  co_await BoolAwaiter{};
}
