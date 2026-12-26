// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm  -disable-llvm-passes %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm  -disable-llvm-passes %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=OGCG

#include "Inputs/coroutine.h"

// CIR-DAG: ![[VoidTask:.*]] = !cir.struct<"folly::coro::Task<void>" {pad !u8i}>
// CIR-DAG: ![[IntTask:.*]] = !cir.struct<"folly::coro::Task<int>" {pad !u8i}>
// CIR-DAG: ![[VoidPromisse:.*]] = !cir.struct<"folly::coro::Task::promise_type" {pad !u8i}>
// CIR-DAG: ![[IntPromisse:.*]] = !cir.struct<"folly::coro::Task::promise_type.0" {pad !u8i}>
// CIR-DAG: ![[StdString:.*]] = !cir.struct<"std::string" {pad !u8i}>
// CIR-DAG: ![[CoroHandleVoid:.*]] = !cir.struct<"std::coroutine_handle<void>" {pad !u8i}>
// CIR-DAG: ![[CoroHandlePromiseVoid:rec_.*]]  = !cir.struct<"std::coroutine_handle<folly::coro::Task::promise_type>" {pad !u8i}>
// CIR-DAG: ![[CoroHandlePromiseInt:rec_.*]] = !cir.struct<"std::coroutine_handle<folly::coro::Task::promise_type>.0" {pad !u8i}>
// CIR-DAG: ![[SuspendAlways:.*]] = !cir.struct<"std::suspend_always" {pad !u8i}>

// OGCG-DAG: %[[VoidPromisse:"struct.folly::coro::Task::promise_type"]] = type { i8 }
// OGCG-DAG: %[[VoidTask:"struct.folly::coro::Task"]] = type { i8 }
// OGCG-DAG: %[[SuspendAlways:"struct.std::suspend_always"]] = type { i8 }

// CIR: module {{.*}} {
// CIR-NEXT: cir.global external @_ZN5folly4coro9co_invokeE = #cir.zero : !rec_folly3A3Acoro3A3Aco_invoke_fn

// LLVM-DAG: %[[VoidTask:"struct.folly::coro::Task<void>"]] = type { i8 }
// LLVM-DAG: %[[VoidPromisse:"struct.folly::coro::Task::promise_type"]] = type { i8 }
// LLVM-DAG: %[[SuspendAlways:"struct.std::suspend_always"]] = type { i8 }

using VoidTask = folly::coro::Task<void>;

VoidTask silly_task() {
  co_await std::suspend_always();
}

// CIR: cir.func coroutine {{.*}} @_Z10silly_taskv() attributes
// CIR-NEXT: %[[VoidTaskAddr:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<![[VoidTask]]>
// CIR-NEXT: %[[SavedFrameAddr:.*]] = cir.alloca "__coro_frame_addr" {{.*}} : !cir.ptr<!cir.ptr<!void>>
// CIR-NEXT: %[[VoidPromisseAddr:.*]] = cir.alloca "__promise" {{.*}} : !cir.ptr<![[VoidPromisse]]>
// CIR-NEXT: %[[SuspendAlwaysAddr:.*]] = cir.alloca "ref.tmp0" {{.*}} : !cir.ptr<![[SuspendAlways]]>
// CIR-NEXT: %[[CoroHandleVoidAddr:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<![[CoroHandleVoid]]>
// CIR-NEXT: %[[CoroHandlePromiseAddr:.*]] = cir.alloca "agg.tmp1" {{.*}} : !cir.ptr<![[CoroHandlePromiseVoid]]>

// LLVM: define dso_local void @_Z10silly_taskv() #[[CoroAttrs:[0-9]+]] {
// LLVM:   %[[VoidTaskAddr:.*]] = alloca %[[VoidTask]], align 1
// LLVM:   %[[SavedFrameAddr:.*]] = alloca ptr, align 8
// LLVM:   %[[VoidPromisseAddr:.*]] = alloca %[[VoidPromisse]], align 1
// LLVM:   %[[SuspendAlwaysAddr:.*]] = alloca %[[SuspendAlways]], align 1

// OGCG: define dso_local void @_Z10silly_taskv() #[[CoroAttrs:[0-9]+]] {
// OGCG: %[[VoidPromisseAddr:.*]] = alloca %[[VoidPromisse]], align 1
// OGCG: %[[VoidTaskAddr:.*]] = alloca %[[VoidTask]], align 1
// OGCG: %[[SuspendAlwaysAddr:.*]] = alloca %[[SuspendAlways]], align 1

// Get coroutine id with __builtin_coro_id.

// CIR: %[[NullPtr:.*]] = cir.const #cir.ptr<null> : !cir.ptr<!void>
// CIR-NEXT: %[[Align:.*]] = cir.const #cir.int<16> : !u32i
// CIR-NEXT: %[[PromiseVoidPtr:.*]] = cir.cast bitcast %[[VoidPromisseAddr]] : !cir.ptr<![[VoidPromisse]]> -> !cir.ptr<!void>
// CIR-NEXT: %[[CoroId:.*]] = cir.coro.intrinsic.id(%[[Align]], %[[PromiseVoidPtr]], %[[NullPtr]], %[[NullPtr]]) : (!u32i, !cir.ptr<!void>, !cir.ptr<!void>, !cir.ptr<!void>) -> token
// LLVM: %[[CoroId:.*]] = call token @llvm.coro.id(i32 16, ptr %[[VoidPromisseAddr]], ptr null, ptr null)
// OGCG: %[[CoroId:.*]] = call token @llvm.coro.id(i32 16, ptr %[[VoidPromisseAddr]], ptr null, ptr null)

// Perform allocation calling operator 'new' depending on __builtin_coro_alloc and
// call __builtin_coro_begin for the final coroutine frame address.

// CIR-NEXT: %[[ShouldAlloc:.*]] = cir.coro.intrinsic.alloc(%[[CoroId]]) : (token) -> !cir.bool
// CIR-NEXT: cir.store{{.*}} %[[NullPtr]], %[[SavedFrameAddr]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR-NEXT: cir.if %[[ShouldAlloc]] {
// CIR-NEXT:   %[[CoroSize:.*]] = cir.coro.intrinsic.size() : () -> !u64i
// CIR-NEXT:   %[[AllocAddr:.*]] = cir.call @_Znwm(%[[CoroSize]]) {allocsize = array<i32: 0>} : (!u64i {llvm.noundef}) -> (!cir.ptr<!void> {llvm.noalias, llvm.nonnull, llvm.noundef})
// CIR-NEXT:   cir.store{{.*}} %[[AllocAddr]], %[[SavedFrameAddr]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR-NEXT: }
// CIR-NEXT: %[[Load0:.*]] = cir.load{{.*}} %[[SavedFrameAddr]] : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR-NEXT: %[[CoroFrameAddr:.*]] = cir.coro.intrinsic.begin(%[[CoroId]], %[[Load0]]) : (token, !cir.ptr<!void>) -> !cir.ptr<!void>

// LLVM:   %[[ShouldAlloc:.*]] = call i1 @llvm.coro.alloc(token %[[CoroId]])
// LLVM:   store ptr null, ptr %[[SavedFrameAddr]]
// LLVM:   br i1 %[[ShouldAlloc]], label %[[CoroAlloc:[0-9]+]], label %[[CoroInit:[0-9]+]]

// LLVM: [[CoroAlloc]]:
// LLVM:   %[[CoroSize:.*]] = call i64 @llvm.coro.size.i64()
// LLVM:   %[[AllocFrame:.*]] = call noalias noundef nonnull ptr @_Znwm(i64 noundef %[[CoroSize]])
// LLVM:   store ptr %[[AllocFrame]], ptr %[[SavedFrameAddr]]
// LLVM:   br label %[[CoroInit]]

// LLVM: [[CoroInit]]:
// LLVM:   %[[FrameMem:.*]] = load ptr, ptr %[[SavedFrameAddr]]
// LLVM:   %[[CoroFrameAddr:.*]] = call ptr @llvm.coro.begin(token %[[CoroId]], ptr %[[FrameMem]])

// OGCG: %[[ShouldAlloc:.*]]  = call i1 @llvm.coro.alloc(token %[[CoroId]])
// OGCG: br i1 %[[ShouldAlloc]], label %coro.alloc, label %coro.init

// OGCG: coro.alloc:
// OGCG:   %[[CoroSize:.*]] = call i64 @llvm.coro.size.i64()
// OGCG:   %[[Alloc_Frame:.*]] = call noalias noundef nonnull ptr @_Znwm(i64 noundef %[[CoroSize]])
// OGCG:   br label %coro.init

// OGCG: coro.init:
// OGCG:   %[[PtrToFramr:.*]] = phi ptr [ null, %entry ], [ %[[Alloc_Frame]], %coro.alloc ]
// OGCG:   %[[CoroFrameAddr:.*]] = call ptr @llvm.coro.begin(token %[[CoroId]], ptr %[[PtrToFramr]])

// Call promise.get_return_object() to retrieve the task object.

// Empty records are ignored, so calls returning one return nothing and the
// slot takes a poison placeholder.

// CIR: cir.coroutine initialSuspend : {

// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type17get_return_objectEv(%[[VoidPromisseAddr]]) nothrow : {{.*}} -> ()
// CIR:   %[[RetObj:.*]] = cir.const #cir.poison : ![[VoidTask]]
// CIR:   cir.store{{.*}} %[[RetObj]], %[[VoidTaskAddr]] : ![[VoidTask]]

// LLVM: call void @_ZN5folly4coro4TaskIvE12promise_type17get_return_objectEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])
// LLVM: store %[[VoidTask]] poison, ptr %[[VoidTaskAddr]]

// OGCG: call void @llvm.lifetime.start.p0(ptr %[[VoidPromisseAddr]])
// OGCG: call void @_ZN5folly4coro4TaskIvE12promise_type17get_return_objectEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])
// OGCG: call void @llvm.lifetime.start.p0(ptr %[[SuspendAlwaysAddr]])

// Start a new scope for the actual codegen for co_await, create temporary allocas for
// holding coroutine handle and the suspend_always struct.

// Effectively execute `coawait promise_type::initial_suspend()` by calling initial_suspend() and getting
// the suspend_always struct to use for cir.await.

// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type15initial_suspendEv(%[[VoidPromisseAddr]])
// CIR:   %[[Tmp0:.*]] = cir.const #cir.poison : ![[SuspendAlways]]
// CIR:   cir.store{{.*}} %[[Tmp0]], %[[SuspendAlwaysAddr]]

// LLVM: call void @_ZN5folly4coro4TaskIvE12promise_type15initial_suspendEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])
// LLVM: store %[[SuspendAlways]] poison, ptr %[[SuspendAlwaysAddr]]

// OGCG: call void @_ZN5folly4coro4TaskIvE12promise_type15initial_suspendEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])

//
// Here we start mapping co_await to cir.await.
//

// First regions `ready` has a special cir.yield code to veto suspension.

// CIR-NEXT:   cir.await(init, ready : {
// CIR-NEXT:     %[[ReadyVeto:.*]] = cir.call @_ZNSt14suspend_always11await_readyEv(%[[SuspendAlwaysAddr]])
// CIR-NEXT:     cir.condition(%[[ReadyVeto]])

// LLVM: %[[Ready:.*]] = call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(ptr noundef nonnull align 1 dereferenceable(1) %[[SuspendAlwaysAddr]])
// LLVM: br i1 %[[Ready]], label %[[InitReady:[0-9]+]], label %[[InitSuspend:[0-9]+]]

// OGCG: %[[Tmp0:.*]] = call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(ptr noundef nonnull align 1 dereferenceable(1) %[[SuspendAlwaysAddr]])
// OGCG: br i1 %[[Tmp0]], label %init.ready, label %init.suspend

// Second region `suspend` contains the actual suspend logic.
//
// - Start by getting the coroutine handle using from_address().
// - Implicit convert coroutine handle from task specific promisse
//   specialization to a void one.
// - Call suspend_always::await_suspend() passing the handle.
//
// FIXME: add veto support for non-void await_suspends.

// The handle arguments are ignored too, so only the object argument is passed.

// CIR-NEXT:   }, suspend : {
// CIR-NEXT:     cir.call @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(%[[CoroFrameAddr]])
// CIR-NEXT:     %[[FromAddrRes:.*]] = cir.const #cir.poison : ![[CoroHandlePromiseVoid]]
// CIR-NEXT:     cir.store{{.*}} %[[FromAddrRes]], %[[CoroHandlePromiseAddr]] : ![[CoroHandlePromiseVoid]]
// CIR-NEXT:     %[[CoroHandlePromiseReload:.*]] = cir.load{{.*}} %[[CoroHandlePromiseAddr]]
// CIR-NEXT:     cir.call @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(%[[CoroHandleVoidAddr]])
// CIR-NEXT:     %[[CoroHandleVoidReload:.*]] = cir.load{{.*}} %[[CoroHandleVoidAddr]] : !cir.ptr<![[CoroHandleVoid]]>, ![[CoroHandleVoid]]
// CIR-NEXT:     cir.call @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(%[[SuspendAlwaysAddr]])
// CIR-NEXT:     cir.coro.suspend_point

// LLVM: [[InitSuspend]]:
// LLVM:   %[[Save:.*]] = call token @llvm.coro.save(ptr null)
// LLVM:   call void @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(ptr noundef %[[CoroFrameAddr]])
// LLVM:   call void @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(
// LLVM:   call void @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(ptr noundef nonnull align 1 dereferenceable(1) %[[SuspendAlwaysAddr]])
// LLVM:   %[[SuspendRes:.*]] = call i8 @llvm.coro.suspend(token %[[Save]], i1 false)
// LLVM:   switch i8 %[[SuspendRes]], label %[[CoroRet:[0-9]+]] [
// LLVM:     i8 0, label %[[InitReady]]
// LLVM:     i8 1, label %[[CoroCleanup:[0-9]+]]
// LLVM:   ]


// OGCG: init.suspend:
// OGCG:   %[[Save:.*]] = call token @llvm.coro.save(ptr null)
// OGCG:   call void @llvm.coro.await.suspend.void(ptr %[[SuspendAlwaysAddr]], ptr %[[CoroFrameAddr]], ptr @_Z10silly_taskv.__await_suspend_wrapper__init)
// OGCG:   %[[TMP1:.*]] = call i8 @llvm.coro.suspend(token %[[Save]], i1 false)
// OGCG:   switch i8 %[[TMP1]], label %coro.ret [
// OGCG:     i8 0, label %init.ready
// OGCG:     i8 1, label %init.cleanup
// OGCG:   ]

// Third region `resume` handles coroutine resuming logic.

// CIR-NEXT:   }, resume : {
// CIR-NEXT:     cir.call @_ZNSt14suspend_always12await_resumeEv(%[[SuspendAlwaysAddr]])
// CIR-NEXT:     cir.yield
// CIR-NEXT:   },)
// CIR-NEXTY   cir.yield loc(#loc34)

// LLVM: [[InitReady]]:
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(ptr noundef nonnull align 1 dereferenceable(1) %[[SuspendAlwaysAddr]])

// OGCG: init.ready:
// OGCG:   call void @_ZNSt14suspend_always12await_resumeEv(ptr noundef nonnull align 1 dereferenceable(1) %[[SuspendAlwaysAddr]]
// OGCG:   br label %cleanup

// Since we already tested cir.await guts above, the remaining checks for:
// - The actual user written co_await
// - The promise call
// - The final suspend co_await
// - Return

// CIR:   }, body : {

// The actual user written co_await
// CIR:     cir.await(user, ready : {
// CIR:     }, suspend : {
// CIR:     }, resume : {
// CIR:     },)

// LLVM: call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(
// LLVM: call token @llvm.coro.save(ptr null)
// LLVM: call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM: call void @_ZNSt14suspend_always12await_resumeEv(

// OGCG: cleanup.cont
// OGCG: await.suspend:
// OGCG: await.ready:

// The promise call
// CIR:     cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(%[[VoidPromisseAddr]])
// CIR:     cir.co_return
// CIR:   }, finalSuspend : {

// LLVM: call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])

// OGCG: call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(ptr noundef nonnull align 1 dereferenceable(1) %[[VoidPromisseAddr]])

// The final suspend co_await
// CIR:   cir.await(final, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR-NEXT:   cir.yield

// LLVM: call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(
// LLVM: call token @llvm.coro.save(ptr null)
// LLVM: call i8 @llvm.coro.suspend(token %{{.*}}, i1 true)
// LLVM: call void @_ZNSt14suspend_always12await_resumeEv(

// OGCG: coro.final:
// OGCG: final.suspend:
// OGCG: final.ready:

// Cleanup of coroutine frame.
//
// `__builtin_coro_free` returns the frame pointer or null.
// If null, no dynamic allocation happened, so nothing to free.
// The `if` ensures we only call delete on non-null.

// CIR-NEXT: }, destroy : {

// CIR-NEXT:   %[[FreeMem:.*]] = cir.coro.intrinsic.free(%[[CoroId]], %[[CoroFrameAddr]]) : (token, !cir.ptr<!void>) -> !cir.ptr<!void>
// CIR-NEXT:   %[[NullPtr2:.*]] = cir.const #cir.ptr<null>
// CIR-NEXT:   %[[Cond:.*]] = cir.cmp ne %[[FreeMem]], %[[NullPtr2]]
// CIR-NEXT:   cir.if %[[Cond]] {
// CIR-NEXT:     %[[Size:.*]] = cir.coro.intrinsic.size()
// CIR-NEXT:     cir.call @_ZdlPvm(%[[FreeMem]], %[[Size]]) nothrow : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}) -> ()
// CIR-NEXT:   }
// CIR-NEXT:   cir.yield
// CIR-NEXT: }, exit : {

// LLVM: [[CoroCleanup]]:
// LLVM:   %[[FreeMem:.*]] = call ptr @llvm.coro.free(token %[[CoroId]], ptr %[[CoroFrameAddr]])
// LLVM:   %[[Cond:.*]] = icmp ne ptr %[[FreeMem]], null
// LLVM:   br i1 %[[Cond]], label %[[CoroFree:[0-9]+]], label %[[CoroRet]]

// LLVM: [[CoroFree]]:
// LLVM:   %[[Size:.*]] = call i64 @llvm.coro.size.i64()
// LLVM:   call void @_ZdlPvm(ptr allocptr noundef %[[FreeMem]], i64 noundef %[[Size]])
// LLVM:   br label %[[CoroRet]]


// OGCG: %[[FreeMem:.*]] = call ptr @llvm.coro.free(token %[[CoroId]], ptr %[[CoroFrameAddr]])
// OGCG: %[[Cond:.*]] = icmp ne ptr %[[FreeMem]], null
// OGCG: br i1 %[[Cond]], label %coro.free, label %after.coro.free

// OGCG: coro.free:
// OGCG:   %[[Size:.*]] = call i64 @llvm.coro.size.i64()
// OGCG:   call void @_ZdlPvm(ptr allocptr noundef %[[FreeMem]], i64 noundef %[[Size]])
// OGCG:   br label %after.coro.free
// OGCG: after.coro.free:

// Call builtin coro end and return

// CIR-NEXT: %[[CoroEndArg0:.*]] = cir.const #cir.ptr<null> : !cir.ptr<!void>
// CIR-NEXT: %[[CoroEndArg1:.*]] = cir.const #false
// CIR-NEXT: %[[TK_NONE:.*]] = cir.token.none
// CIR-NEXT: cir.coro.intrinsic.end(%[[CoroEndArg0]], %[[CoroEndArg1]], %[[TK_NONE]]) : (!cir.ptr<!void>, !cir.bool, token){{.*}}

// CIR: %[[Tmp1:.*]] = cir.load{{.*}} %[[VoidTaskAddr]]
// CIR: cir.return
// CIR: }

// LLVM: [[CoroRet]]:
// LLVM-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   %{{.*}} = load %[[VoidTask]], ptr %[[VoidTaskAddr]]
// LLVM-NEXT:   ret void

// OGCG: coro.ret:
// OGCG:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG:   ret void

// OGCG: define {{.*}} @_Z10silly_taskv.__await_suspend_wrapper__init(ptr noundef nonnull %[[Awaiter:.*]], ptr noundef %[[Handle:.*]])
// OGCG: entry:
// OGCG:   %[[AwaiterAddr:.*]] = alloca ptr
// OGCG:   %[[HandleAddr:.*]] = alloca ptr
// OGCG:   %[[CoroHandleVoidAddr:.*]] = alloca %"struct.std::coroutine_handle"
// OGCG:   store ptr %[[Awaiter:.*]], ptr %[[AwaiterAddr]]
// OGCG:   store ptr %[[Handle:.*]], ptr %[[HandleAddr]]
// OGCG:   %[[AwaiterReload:.*]] = load ptr, ptr %[[AwaiterAddr]]
// OGCG:   %[[CoroFrameAddr:.*]] = load ptr, ptr %[[HandleAddr]]
// OGCG:   call void @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(ptr noundef %[[CoroFrameAddr]])
// OGCG:   call void @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(ptr noundef nonnull align 1 dereferenceable(1) %[[CoroHandleVoidAddr]])
// OGCG:   call void @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(ptr noundef nonnull align 1 dereferenceable(1) %[[AwaiterReload]])
// OGCG:   ret void
// OGCG: }


folly::coro::Task<int> byRef(const std::string& s) {
  co_return s.size();
}

// CIR:  cir.func coroutine {{.*}} @_Z5byRefRKSt6string(%[[ARG:.*]]: !cir.ptr<![[StdString]]> {{.*}}) attributes
// CIR:    %[[IntTaskAddr:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<![[IntTask]]>
// CIR:    %[[AllocaParam:.*]] = cir.alloca "s" {{.*}} init const : !cir.ptr<!cir.ptr<![[StdString]]>>
// CIR:    %[[SavedFrameAddr:.*]]  = cir.alloca "__coro_frame_addr" {{.*}} : !cir.ptr<!cir.ptr<!void>>
// CIR:    %[[AllocaFnUse:.*]] = cir.alloca "s" {{.*}} init const : !cir.ptr<!cir.ptr<![[StdString]]>>
// CIR:    %[[IntPromisseAddr:.*]] = cir.alloca "__promise" {{.*}} : !cir.ptr<![[IntPromisse]]>
// CIR:    %[[SuspendAlwaysAddr:.*]] = cir.alloca "ref.tmp0" {{.*}} : !cir.ptr<![[SuspendAlways]]>
// CIR:    %[[CoroHandleVoidAddr:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<![[CoroHandleVoid]]>
// CIR:    %[[CoroHandlePromiseAddr:.*]] = cir.alloca "agg.tmp1" {{.*}} : !cir.ptr<![[CoroHandlePromiseInt]]>
// CIR:    cir.store %[[ARG]], %[[AllocaParam]] : !cir.ptr<![[StdString]]>, {{.*}}

// Call promise.get_return_object() to retrieve the task object.

// CIR:     %[[LOAD:.*]] = cir.load %[[AllocaParam]] : !cir.ptr<!cir.ptr<![[StdString]]>>, !cir.ptr<![[StdString]]>
// CIR:     cir.store {{.*}} %[[LOAD]], %[[AllocaFnUse]] : !cir.ptr<![[StdString]]>, !cir.ptr<!cir.ptr<![[StdString]]>>

// CIR:    cir.coroutine initialSuspend : {
// CIR:     cir.call @_ZN5folly4coro4TaskIiE12promise_type17get_return_objectEv(%[[IntPromisseAddr]]) nothrow : {{.*}} -> ()
// CIR:     %[[RetObj:.*]] = cir.const #cir.poison : ![[IntTask]]
// CIR:     cir.store {{.*}} %[[RetObj]], %[[IntTaskAddr]] : ![[IntTask]]
// CIR:     cir.call @_ZN5folly4coro4TaskIiE12promise_type15initial_suspendEv(%[[IntPromisseAddr]])
// CIR:     %[[Tmp0:.*]] = cir.const #cir.poison : ![[SuspendAlways]]
// CIR:     cir.store{{.*}} %[[Tmp0]], %[[SuspendAlwaysAddr]]
// CIR:     cir.await(init, ready : {
// CIR:       %[[TmpCallRes:.*]] = cir.call @_ZNSt14suspend_always11await_readyEv(%[[SuspendAlwaysAddr]])
// CIR:       cir.condition(%[[TmpCallRes]])
// CIR:     }, suspend : {
// CIR:       cir.call @_ZNSt16coroutine_handleIN5folly4coro4TaskIiE12promise_typeEE12from_addressEPv(%[[CoroFrameAddr:.*]])
// CIR:       %[[FromAddrRes:.*]] = cir.const #cir.poison : ![[CoroHandlePromiseInt]]
// CIR:       cir.store{{.*}} %[[FromAddrRes]], %[[CoroHandlePromiseAddr]] : ![[CoroHandlePromiseInt]]
// CIR:       %[[CoroHandlePromiseReload:.*]] = cir.load{{.*}} %[[CoroHandlePromiseAddr]]
// CIR:       cir.call @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIiE12promise_typeEEES_IT_E(%[[CoroHandleVoidAddr]])
// CIR:       %[[CoroHandleVoidReload:.*]] = cir.load{{.*}} %[[CoroHandleVoidAddr]] : !cir.ptr<![[CoroHandleVoid]]>, ![[CoroHandleVoid]]
// CIR:       cir.call @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(%[[SuspendAlwaysAddr]])
// CIR:       cir.coro.suspend_point
// CIR:     }, resume : {
// CIR:       cir.call @_ZNSt14suspend_always12await_resumeEv(%[[SuspendAlwaysAddr]])
// CIR:       cir.yield
// CIR:     },)
// CIR:     cir.yield
// CIR:     }, body : {
              // can't fallthrough
// CIR-NOT:   cir.await(user
// CIR:       cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[IntPromisseAddr]], %[[STRING_SIZE:.*]])
// CIR:        cir.co_return
// CIR:     }, finalSuspend : {

// The final suspend co_await
// CIR:     cir.await(final, ready : {
// CIR:     }, suspend : {
// CIR:     }, resume : {
// CIR:     },)
// CIR:     cir.yield
// CIR:    }, destroy : {
// CIR:    }, exit : {

// LLVM: define {{.*}} void @_Z5byRefRKSt6string(
// LLVM:   %[[SIZE:.*]] = call noundef i32 @_ZNKSt6string4sizeEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef %[[SIZE]])
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z5byRefRKSt6string(
// OGCG: cleanup.cont:
// OGCG:   %[[SIZE:.*]] = call noundef i32 @_ZNKSt6string4sizeEv(
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef %[[SIZE]])
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<void> silly_coro() {
  std::optional<folly::coro::Task<int>> task;
  {
    std::string s = "yolo";
    task = byRef(s);
  }
  folly::coro::blockingWait(std::move(task.value()));
  co_return;
}

// Make sure we properly handle OnFallthrough coro body sub stmt and
// check there are not multiple co_returns emitted.

// CIR: cir.func coroutine {{.*}} @_Z10silly_corov() attributes
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR: }, body : {
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {
// CIR:   cir.await(final, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, destroy : {
// CIR: }, exit : {

// LLVM: define {{.*}} void @_Z10silly_corov()
// LLVM:   call void @_ZNSt6stringC1EPKc(
// LLVM:   call void @_Z5byRefRKSt6string(
// LLVM:   call noundef i32 @_ZN5folly4coro12blockingWaitIiEET_ONS0_4TaskIS2_EE(
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z10silly_corov()
// OGCG: cleanup.cont:
// OGCG:   call void @_ZNSt6stringC1EPKc(
// OGCG:   call void @_Z5byRefRKSt6string(
// OGCG:   call noundef i32 @_ZN5folly4coro12blockingWaitIiEET_ONS0_4TaskIS2_EE(
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<void> yield();
folly::coro::Task<void> yield1() {
  auto t = yield();
  co_yield t;
}

// CIR: cir.func coroutine {{.*}} @_Z6yield1v() attributes

// Prologue allocas (still present in output)
// CIR-DAG: %[[RETVAL:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<![[VoidTask]]>
// CIR-DAG: %[[FRAME:.*]] = cir.alloca "__coro_frame_addr" {{.*}} : !cir.ptr<!cir.ptr<!void>>
// CIR-DAG: %[[PROMISE:.*]] = cir.alloca "__promise" {{.*}} : !cir.ptr<![[VoidPromisse]]>
// CIR-DAG: %[[SUSP0:.*]] = cir.alloca "ref.tmp0" {{.*}} : !cir.ptr<![[SuspendAlways]]>
// CIR-DAG: %[[CH_VOID0:.*]] = cir.alloca "agg.tmp0" {{.*}} : !cir.ptr<![[CoroHandleVoid]]>
// CIR-DAG: %[[CH_PROM0:.*]] = cir.alloca "agg.tmp1" {{.*}} : !cir.ptr<![[CoroHandlePromiseVoid]]>
// CIR-DAG: %[[T_ADDR:.*]] = cir.alloca "t" {{.*}} init : !cir.ptr<![[VoidTask]]>
// CIR-DAG: %[[SUSP1:.*]] = cir.alloca "ref.tmp1" {{.*}} : !cir.ptr<![[SuspendAlways]]>
// CIR-DAG: %[[AWAITER_COPY_ADDR:.*]] = cir.alloca "agg.tmp2" {{.*}} : !cir.ptr<![[VoidTask]]>
// CIR-DAG: %[[CH_VOID1:.*]] = cir.alloca "agg.tmp3" {{.*}} : !cir.ptr<![[CoroHandleVoid]]>
// CIR-DAG: %[[CH_PROM1:.*]] = cir.alloca "agg.tmp4" {{.*}} : !cir.ptr<![[CoroHandlePromiseVoid]]>
// CIR-DAG: %[[SUSP2:.*]] = cir.alloca "ref.tmp2" {{.*}} : !cir.ptr<![[SuspendAlways]]>
// CIR-DAG: %[[CH_VOID2:.*]] = cir.alloca "agg.tmp5" {{.*}} : !cir.ptr<![[CoroHandleVoid]]>
// CIR-DAG: %[[CH_PROM2:.*]] = cir.alloca "agg.tmp6" {{.*}} : !cir.ptr<![[CoroHandlePromiseVoid]]>

// CIR: cir.coroutine initialSuspend : {
// initial_suspend + await(init)
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type15initial_suspendEv(%[[PROMISE]]){{.*}}
// CIR:   %[[INIT_SUSP:.*]] = cir.const #cir.poison : ![[SuspendAlways]]
// CIR:   cir.store{{.*}} %[[INIT_SUSP]], %[[SUSP0]]
// CIR:   cir.await(init, ready : {
// CIR:     %[[READY0:.*]] = cir.call @_ZNSt14suspend_always11await_readyEv(%[[SUSP0]]){{.*}}
// CIR:     cir.condition(%[[READY0]])
// CIR:   }, suspend : {
// CIR:     cir.call @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(%{{.*}}){{.*}}
// CIR:     %[[FROMADDR0:.*]] = cir.const #cir.poison : ![[CoroHandlePromiseVoid]]
// CIR:     cir.store{{.*}} %[[FROMADDR0]], %[[CH_PROM0]]
// CIR:     %[[PROM_RELOAD0:.*]] = cir.load{{.*}} %[[CH_PROM0]]
// CIR:     cir.call @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(%[[CH_VOID0]]){{.*}}
// CIR:     %[[VOID_RELOAD0:.*]] = cir.load{{.*}} %[[CH_VOID0]]
// CIR:     cir.call @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(%[[SUSP0]]){{.*}}
// CIR:     cir.coro.suspend_point
// CIR:   }, resume : {
// CIR:     cir.call @_ZNSt14suspend_always12await_resumeEv(%[[SUSP0]]){{.*}}
// CIR:     cir.yield
// CIR:   },)
// CIR:   cir.yield

// yield_value + await(yield)
// CIR: }, body : {
// CIR:    cir.call @_Z5yieldv(){{.*}}
// CIR:    %[[YIELD_TASK:.*]] = cir.const #cir.poison : ![[VoidTask]]
// CIR:    cir.store{{.*}} %[[YIELD_TASK]], %[[T_ADDR]]
// CIR:    %[[AWAITER:.*]] = cir.load{{.*}} %[[AWAITER_COPY_ADDR]]
// CIR:    cir.call @_ZN5folly4coro4TaskIvE12promise_type11yield_valueES2_(%[[PROMISE]]){{.*}}
// CIR:    %[[YIELD_SUSP:.*]] = cir.const #cir.poison : ![[SuspendAlways]]
// CIR:    cir.store{{.*}} %[[YIELD_SUSP]], %[[SUSP1]]
// CIR:    cir.await(yield, ready : {
// CIR:      %[[READY1:.*]] = cir.call @_ZNSt14suspend_always11await_readyEv(%[[SUSP1]]){{.*}}
// CIR:      cir.condition(%[[READY1]])
// CIR:    }, suspend : {
// CIR:      cir.call @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(%{{.*}}){{.*}}
// CIR:      %[[FROMADDR1:.*]] = cir.const #cir.poison : ![[CoroHandlePromiseVoid]]
// CIR:      cir.store{{.*}} %[[FROMADDR1]], %[[CH_PROM1]]
// CIR:      %[[PROM_RELOAD1:.*]] = cir.load{{.*}} %[[CH_PROM1]]
// CIR:      cir.call @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(%[[CH_VOID1]]){{.*}}
// CIR:      %[[VOID_RELOAD1:.*]] = cir.load{{.*}} %[[CH_VOID1]]
// CIR:      cir.call @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(%[[SUSP1]]){{.*}}
// CIR:      cir.coro.suspend_point
// CIR:    }, resume : {
// CIR:      cir.call @_ZNSt14suspend_always12await_resumeEv(%[[SUSP1]]){{.*}}
// CIR:      cir.yield
// CIR:    },)
// CIR:    cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(%[[PROMISE]])
// CIR:    cir.co_return
// CIR: }, finalSuspend : {

// return_void + await(final)
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(%[[PROMISE]]){{.*}}
// CIR:   %[[FINAL_SUSP:.*]] = cir.const #cir.poison : ![[SuspendAlways]]
// CIR:   cir.store{{.*}} %[[FINAL_SUSP]], %[[SUSP2]]
// CIR:   cir.await(final, ready : {
// CIR:     %[[READY2:.*]] = cir.call @_ZNSt14suspend_always11await_readyEv(%[[SUSP2]]){{.*}}
// CIR:     cir.condition(%[[READY2]])
// CIR:   }, suspend : {
// CIR:     cir.call @_ZNSt16coroutine_handleIN5folly4coro4TaskIvE12promise_typeEE12from_addressEPv(%{{.*}}){{.*}}
// CIR:     %[[FROMADDR2:.*]] = cir.const #cir.poison : ![[CoroHandlePromiseVoid]]
// CIR:     cir.store{{.*}} %[[FROMADDR2]], %[[CH_PROM2]]
// CIR:     %[[PROM_RELOAD2:.*]] = cir.load{{.*}} %[[CH_PROM2]]
// CIR:     cir.call @_ZNSt16coroutine_handleIvEC1IN5folly4coro4TaskIvE12promise_typeEEES_IT_E(%[[CH_VOID2]]){{.*}}
// CIR:     %[[VOID_RELOAD2:.*]] = cir.load{{.*}} %[[CH_VOID2]]
// CIR:     cir.call @_ZNSt14suspend_always13await_suspendESt16coroutine_handleIvE(%[[SUSP2]]){{.*}}
// CIR:     cir.coro.suspend_point
// CIR:   }, resume : {
// CIR:     cir.call @_ZNSt14suspend_always12await_resumeEv(%[[SUSP2]]){{.*}}
// CIR:     cir.yield
// CIR:   },)
// CIR:   cir.yield
// CIR: }, destroy : {
// CIR: }, exit : {
// CIR: cir.coro.intrinsic.end(%{{.*}}, %{{.*}}, %{{.*}}){{.*}}
// CIR: %[[RETLOAD:.*]] = cir.load{{.*}} %[[RETVAL]]
// CIR: cir.return
// CIR: }

// LLVM: define {{.*}} void @_Z6yield1v()
// LLVM:   call void @_Z5yieldv()
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11yield_valueES2_(
// LLVM:   %[[READY:.*]] = call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(
// LLVM-NEXT:   br i1 %[[READY]], label %[[YIELD_READY:[0-9]+]], label %[[YIELD_SUSPEND:[0-9]+]]
// LLVM: [[YIELD_SUSPEND]]:
// LLVM-NEXT:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[YIELD_READY]]
// LLVM-NEXT:     i8 1, label %{{.*}}
// LLVM-NEXT:   ]
// LLVM: [[YIELD_READY]]:
// LLVM-NEXT:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z6yield1v()
// OGCG: cleanup.cont:
// OGCG:   call void @_Z5yieldv()
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type11yield_valueES2_(
// OGCG:   %[[READY:.*]] = call noundef zeroext i1 @_ZNSt14suspend_always11await_readyEv(
// OGCG:   br i1 %[[READY]], label %yield.ready, label %yield.suspend
// OGCG: yield.suspend:
// OGCG:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// OGCG:   call void @llvm.coro.await.suspend.void({{.*}}, ptr @_Z6yield1v.__await_suspend_wrapper__yield)
// OGCG:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// OGCG:   switch i8 %[[SUSP]], label %coro.ret [
// OGCG-NEXT:     i8 0, label %yield.ready
// OGCG-NEXT:     i8 1, label %yield.cleanup
// OGCG-NEXT:   ]
// OGCG: yield.ready:
// OGCG:   call void @_ZNSt14suspend_always12await_resumeEv(
// OGCG:   %[[SLOT:.*]] = phi i32 [ 0, %yield.ready ], [ 2, %yield.cleanup ]
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<int> go(int const& val);
folly::coro::Task<int> go1() {
  auto task = go(1);
  co_return co_await task;
}

// CIR: cir.func coroutine {{.*}} @_Z3go1v() attributes
// CIR: %[[IntTaskAddr:.*]] = cir.alloca "task" {{.*}} init : !cir.ptr<![[IntTask]]>
// CIR: %[[OneAddr:.*]] = cir.alloca "ref.tmp1" align(4) init : !cir.ptr<!s32i>

// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield

// CIR: }, body : {
// CIR:   %[[One:.*]] = cir.const #cir.int<1> : !s32i
// CIR:   cir.store{{.*}} %[[One]], %[[OneAddr]] : !s32i, !cir.ptr<!s32i>
// CIR:   cir.call @_Z2goRKi(%[[OneAddr]]) : (!cir.ptr<!s32i>{{.*}}) -> ()
// CIR:   %[[IntTaskTmp:.*]] = cir.const #cir.poison : ![[IntTask]]
// CIR:   cir.store{{.*}} %[[IntTaskTmp]], %[[IntTaskAddr]] : ![[IntTask]], !cir.ptr<![[IntTask]]>

// CIR:   cir.await(user, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   %[[ResumeVal:.*]] = cir.call @_ZN5folly4coro4TaskIiE12await_resumeEv(%[[IntTaskAddr]])
// CIR:   cir.store{{.*}} %[[ResumeVal]], %[[CoReturnValAddr:.*]] : !s32i, !cir.ptr<!s32i>
// CIR:   },)
// CIR:   %[[V:.*]] = cir.load{{.*}} %[[CoReturnValAddr]] : !cir.ptr<!s32i>, !s32i
// CIR:   cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, %[[V]])
// CIR:   cir.co_return

// CIR: }, finalSuspend : {
// CIR:  cir.await(final, ready : {
// CIR:  }, suspend : {
// CIR:  }, resume : {
// CIR:  },)
// CIR:  cir.yield
// CIR: }, destroy : {
// CIR: }, exit : {

// Classic codegen passes the await_resume result straight to return_value
// (no __coawait_resume_rval spill). After the co_return it jumps to
// coro.final through the cleanup dispatch (slot 3).

// LLVM: define {{.*}} void @_Z3go1v()
// LLVM:   store i32 1, ptr %[[REF:.*]], align 4
// LLVM:   call void @_Z2goRKi(ptr {{.*}} %[[REF]])
// LLVM:   br i1 %{{.*}}, label %[[READY:[0-9]+]], label %[[SUSPEND:[0-9]+]]
// LLVM: [[SUSPEND]]:
// LLVM-NEXT:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[READY]]
// LLVM-NEXT:     i8 1, label %{{.*}}
// LLVM-NEXT:   ]
// LLVM: [[READY]]:
// LLVM-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// LLVM-NEXT:   store i32 %[[RVAL]], ptr %[[RVAL_ADDR:.*]], align 4
// LLVM:   %[[RVAL_RELOAD:.*]] = load i32, ptr %[[RVAL_ADDR]], align 4
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef %[[RVAL_RELOAD]])
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z3go1v()
// OGCG: cleanup.cont:
// OGCG:   store i32 1, ptr %[[REF:.*]], align 4
// OGCG:   call void @_Z2goRKi(ptr {{.*}} %[[REF]])
// OGCG:   br i1 %{{.*}}, label %await.ready, label %await.suspend
// OGCG: await.suspend:
// OGCG:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// OGCG:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// OGCG:   switch i8 %[[SUSP]], label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.ready:
// OGCG-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef %[[RVAL]])
// OGCG:   %[[SLOT:.*]] = phi i32 [ 3, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT]], label %unreachable [
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:     i32 3, label %coro.final
// OGCG-NEXT:   ]
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<int> go1_lambda() {
  auto task = []() -> folly::coro::Task<int> {
    co_return 1;
  }();
  co_return co_await task;
}

// CIR: cir.func coroutine {{.*}} @_Z10go1_lambdav() attributes
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, body : {
// CIR:    cir.call @_ZZ10go1_lambdavENK3$_0clEv
// CIR:    cir.await(user, ready : {
// CIR:    }, suspend : {
// CIR:    }, resume : {
// CIR:      %[[RESUME_RES:.*]] = cir.call @_ZN5folly4coro4TaskIiE12await_resumeEv(%[[TASK:.*]])
// CIR:      cir.store %[[RESUME_RES]], %[[resume_rval:.*]] : !s32i, !cir.ptr<!s32i>
// CIR:    },)
// CIR:    %[[TMP1:.*]] = cir.load %[[resume_rval:.*]] : !cir.ptr<!s32i>
// CIR:    cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[PROMISE:.*]], %[[TMP1]])
// CIR:    cir.co_return
// CIR: }, finalSuspend : {
// CIR:   cir.await(final, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR: }, destroy : {

// CIR: cir.func coroutine {{.*}} @_ZZ10go1_lambdavENK3$_0clEv{{.*}}) attributes
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, body : {
// CIR:    %[[ONE:.*]] = cir.const #cir.int<1>
// CIR:    cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[PROMISE:.*]], %[[ONE]])
// CIR:    cir.co_return
// CIR: }, finalSuspend : {
// CIR:   cir.await(final, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, destroy : {

// LLVM: define {{.*}} void @_Z10go1_lambdav()
// LLVM:   call void @"_ZZ10go1_lambdavENK3$_0clEv"(
// LLVM:   br i1 %{{.*}}, label %[[READY:[0-9]+]], label %[[SUSPEND:[0-9]+]]
// LLVM: [[SUSPEND]]:
// LLVM-NEXT:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[READY]]
// LLVM-NEXT:     i8 1, label %{{.*}}
// LLVM-NEXT:   ]
// LLVM: [[READY]]:
// LLVM-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// LLVM-NEXT:   store i32 %[[RVAL]], ptr %[[RVAL_ADDR:.*]], align 4
// LLVM:   %[[RVAL_RELOAD:.*]] = load i32, ptr %[[RVAL_ADDR]], align 4
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef %[[RVAL_RELOAD]])
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z10go1_lambdav()
// OGCG: cleanup.cont:
// OGCG:   call void @"_ZZ10go1_lambdavENK3$_0clEv"(
// OGCG:   br i1 %{{.*}}, label %await.ready, label %await.suspend
// OGCG: await.suspend:
// OGCG:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// OGCG:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// OGCG:   switch i8 %[[SUSP]], label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.ready:
// OGCG-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef %[[RVAL]])
// OGCG:   %[[SLOT:.*]] = phi i32 [ 3, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT]], label %unreachable [
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:     i32 3, label %coro.final
// OGCG-NEXT:   ]
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

// LLVM: define internal void @"_ZZ10go1_lambdavENK3$_0clEv"({{.*}}) #[[CoroAttrs]]
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef 1)
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define internal void @"_ZZ10go1_lambdavENK3$_0clEv"(
// OGCG: cleanup.cont:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef 1)
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<int> go4() {
  auto* fn = +[](int const& i) -> folly::coro::Task<int> { co_return i; };
  auto task = fn(3);
  co_return co_await std::move(task);
}

// CIR: cir.func coroutine {{.*}} @_Z3go4v() attributes
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, body : {

// Get the lambda invoker ptr via `lambda operator folly::coro::Task<int> (*)(int const&)()`
// CIR:  %[[INVOKER:.*]] = cir.call @_ZZ3go4vENK3$_0cvPFN5folly4coro4TaskIiEERKiEEv(%{{.*}}) nothrow : {{.*}} -> (!cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>> {llvm.noundef})
// CIR:  cir.store{{.*}} %[[INVOKER]], %[[FN_ADDR:.*]] : !cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>>, !cir.ptr<!cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>>>
// CIR:  %[[FN:.*]] = cir.load{{.*}} %[[FN_ADDR]] : !cir.ptr<!cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>>>, !cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>>
// CIR:  %[[THREE:.*]] = cir.const #cir.int<3> : !s32i
// CIR:  cir.store{{.*}} %[[THREE]], %[[ARG:.*]] : !s32i, !cir.ptr<!s32i>

// Call invoker, which calls operator() indirectly. The callee is bitcast to
// the lowered signature.

// CIR: %[[FN_LOWERED:.*]] = cir.cast bitcast %[[FN]] : !cir.ptr<!cir.func<(!cir.ptr<!s32i>) -> ![[IntTask]]>> -> !cir.ptr<!cir.func<(!cir.ptr<!s32i>)>>
// CIR: cir.call %[[FN_LOWERED]](%[[ARG]]) : (!cir.ptr<!cir.func<(!cir.ptr<!s32i>)>>, !cir.ptr<!s32i> {{.*}}) -> ()
// CIR: %[[CALLRES:.*]] = cir.const #cir.poison : ![[IntTask]]
// CIR: cir.store{{.*}} %[[CALLRES]], %[[TASK_ADDR:.*]] : ![[IntTask]], !cir.ptr<![[IntTask]]>

// CIR:  cir.await(user, ready : {
// CIR:    = cir.call @_ZN5folly4coro4TaskIiE11await_readyEv(%[[TASK_ADDR]])
// CIR:    cir.condition(
// CIR:  }, suspend : {
// CIR:    cir.coro.suspend_point
// CIR:  }, resume : {
// CIR:    cir.yield
// CIR:  },)
// CIR:  cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi
// CIR:  cir.co_return
// CIR: }, finalSuspend : {

// CIR:  cir.await(final, ready : {
// CIR:  }, suspend : {
// CIR:  }, resume : {
// CIR:  },)
// CIR: }, destroy : {

// LLVM: define {{.*}} void @_Z3go4v()
// LLVM:   %[[CONV:.*]] = call noundef ptr @"_ZZ3go4vENK3$_0cvPFN5folly4coro4TaskIiEERKiEEv"(
// LLVM-NEXT:   store ptr %[[CONV]], ptr %[[FN_ADDR:.*]], align 8
// LLVM-NEXT:   %[[FN:.*]] = load ptr, ptr %[[FN_ADDR]], align 8
// LLVM-NEXT:   store i32 3, ptr %[[REF:.*]], align 4
// LLVM-NEXT:   call void %[[FN]](ptr {{.*}} %[[REF]])
// LLVM:   br i1 %{{.*}}, label %[[READY:[0-9]+]], label %[[SUSPEND:[0-9]+]]
// LLVM: [[SUSPEND]]:
// LLVM-NEXT:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[READY]]
// LLVM-NEXT:     i8 1, label %{{.*}}
// LLVM-NEXT:   ]
// LLVM: [[READY]]:
// LLVM-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// LLVM-NEXT:   store i32 %[[RVAL]], ptr %[[RVAL_ADDR:.*]], align 4
// LLVM:   %[[RVAL_RELOAD:.*]] = load i32, ptr %[[RVAL_ADDR]], align 4
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef %[[RVAL_RELOAD]])
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z3go4v()
// OGCG: cleanup.cont:
// OGCG:   %[[CONV:.*]] = call noundef ptr @"_ZZ3go4vENK3$_0cvPFN5folly4coro4TaskIiEERKiEEv"(
// OGCG:   store ptr %[[CONV]], ptr %[[FN_ADDR:.*]], align 8
// OGCG:   %[[FN:.*]] = load ptr, ptr %[[FN_ADDR]], align 8
// OGCG:   store i32 3, ptr %[[REF:.*]], align 4
// OGCG:   call void %[[FN]](ptr {{.*}} %[[REF]])
// OGCG:   br i1 %{{.*}}, label %await.ready, label %await.suspend
// OGCG: await.suspend:
// OGCG:   %[[SAVE:.*]] = call token @llvm.coro.save(ptr null)
// OGCG:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %[[SAVE]], i1 false)
// OGCG:   switch i8 %[[SUSP]], label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.ready:
// OGCG-NEXT:   %[[RVAL:.*]] = call noundef i32 @_ZN5folly4coro4TaskIiE12await_resumeEv(
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef %[[RVAL]])
// OGCG:   %[[SLOT:.*]] = phi i32 [ 3, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT]], label %unreachable [
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:     i32 3, label %coro.final
// OGCG-NEXT:   ]
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

folly::coro::Task<int> co_returns(int x) {
  if (x < 0)
    co_return -1;
  else if (x == 1)
   co_return -2;

  co_await std::suspend_always();

  co_return x * 2;
}

// CIR: cir.func coroutine {{.*}} @_Z10co_returnsi
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, body : {
// CIR:    cir.scope {
// CIR:      cir.if {{.*}} {
// CIR:        %[[MINUS_ONE:.*]] = cir.const #cir.int<-1>
// CIR:        cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[PROMISE:.*]], %[[MINUS_ONE]])
// CIR:        cir.co_return
// CIR:      } else {
// CIR:       cir.if {{.*}} {
// CIR:         %[[MINUS_TWO:.*]] = cir.const #cir.int<-2>
// CIR          cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[PROMISE]], %[[MINUS_TWO]])
// CIR          cir.co_return
// CIR:         }
// CIR:      }
// CIR:    }
// CIR:   cir.await(user, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   %[[X_LOAD:.*]] = cir.load {{.*}} %[[X:.*]]
// CIR:   %[[TWO:.*]] = cir.const #cir.int<2>
// CIR:   %[[RES:.*]] = cir.mul nsw %[[X_LOAD]], %[[TWO]]
// CIR:   cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[PROMISE]], %[[RES]])
// CIR:   cir.co_return
// CIR: }, finalSuspend : {
// CIR:  cir.await(final, ready : {
// CIR:  }, suspend : {
// CIR:  }, resume : {
// CIR:  },)
// CIR:  cir.yield
// CIR: }, destroy : {


// All three co_returns branch to the same final suspend block.
// LLVM: define {{.*}} @_Z10co_returnsi
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef -1)
// LLVM-NEXT:   br label %[[FINAL:[0-9]+]]
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef -2)
// LLVM-NEXT:   br label %[[FINAL]]
// LLVM:   call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM:   %[[MUL:.*]] = mul nsw i32 %{{.*}}, 2
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef %[[MUL]])
// LLVM-NEXT:   br label %[[FINAL]]
// LLVM: [[FINAL]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(

// OGCG: define {{.*}} @_Z10co_returnsi
// OGCG: coro.init:
// OGCG: init.suspend:
// OGCG: init.ready:
// OGCG: if.then:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}} %[[promise:.*]], {{.*}} -1)
// OGCG:   br label %coro.final
// OGCG: if.else:
// OGCG: if.then5:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}} %[[promise:.*]], {{.*}} -2)
// OGCG:   br label %coro.final
// OGCG: await.suspend:
// OGCG: await.ready:
// OGCG: coro.final:
// OGCG: final.suspend:
// OGCG: final.ready:

// Every cir.co_return, including the ones nested in cir.if, branches to the
// same final suspend block.

// The user co_await between the early returns and the last co_return.

folly::coro::Task<int> implicit_yield_terminator(int x) {
  if (x < 0)
    co_return -1;
  else
    co_return 2;
}
// CIR: cir.func coroutine {{.*}} @_Z25implicit_yield_terminatori
// CIR:   }, body : {
// CIR:     cir.if %{{.*}} {
// CIR:       cir.co_return
// CIR:     } else {
// CIR:       cir.co_return
// CIR:     }
// CIR:     cir.yield
// CIR:   }, finalSuspend : {

// Both branches end in a cir.co_return; the implicit cir.yield after the
// cir.if is unreachable but still branches to the final suspend.

// LLVM: define {{.*}} void @_Z25implicit_yield_terminatori(
// LLVM:   %[[CMP:.*]] = icmp slt i32 %{{.*}}, 0
// LLVM-NEXT:   br i1 %[[CMP]], label %[[THEN:[0-9]+]], label %[[ELSE:[0-9]+]]
// LLVM: [[THEN]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef -1)
// LLVM-NEXT:   br label %[[FINAL:[0-9]+]]
// LLVM: [[ELSE]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}}, i32 noundef 2)
// LLVM-NEXT:   br label %[[FINAL]]
// LLVM: [[FINAL]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM:   call ptr @llvm.coro.free(
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   load %{{.*}}, ptr %{{.*}}
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z25implicit_yield_terminatori(
// OGCG: cleanup.cont:
// OGCG:   %[[CMP:.*]] = icmp slt i32 %{{.*}}, 0
// OGCG:   br i1 %[[CMP]], label %if.then, label %if.else
// OGCG: if.then:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef -1)
// OGCG-NEXT:   br label %coro.final
// OGCG: if.else:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(ptr {{.*}} %__promise, i32 noundef 2)
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

struct HasDtor {
  ~ HasDtor();
};

folly::coro::Task<int> co_return_with_dtor(int flag) {
  HasDtor local;
  if (flag)
    co_return 1;        // local dtor must run here
  co_return 2;
}

// CIR: cir.func coroutine {{.*}} @_Z19co_return_with_dtori

// CIR: %[[LOCAL:.*]] = cir.alloca "local" {{.*}} : !cir.ptr<!rec_HasDtor>
// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield

// CIR: }, body : {
// CIR:   cir.cleanup.scope {
// CIR:     cir.cleanup normal {
// CIR:       cir.call @_ZN7HasDtorD1Ev(%[[LOCAL]])
// CIR:       cir.yield
// CIR:     }
// CIR:     cir.scope {
// CIR:       %[[CAST_FLAG:.*]] = cir.cast int_to_bool %[[FLAG:.*]]
// CIR:       cir.if %[[CAST_FLAG]] {
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1>
// CIR:         cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[promise:.*]], %[[ONE]])
// CIR:         cir.co_return
// CIR:       }
// CIR:     }
// CIR:     %[[TWO:.*]] = cir.const #cir.int<2>
// CIR:     cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(%[[promise]], %[[TWO]])
// CIR:     cir.co_return
// CIR:   }
// CIR:   cir.yield

// CIR: }, finalSuspend : {
// CIR:   cir.await(final, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)
// CIR:   cir.yield
// CIR: }, destroy : {
// CIR:   cir.yield
// CIR: }

// LLVM: define {{.*}} void @_Z19co_return_with_dtori
// LLVM:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef 1)
// LLVM-NEXT:   br label %[[DTOR:[0-9]+]]
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef 2)
// LLVM-NEXT:   br label %[[DTOR]]
// LLVM: [[DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// LLVM-NOT:    switch i32
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(

// OGCG: define {{.*}} void @_Z19co_return_with_dtori
// OGCG:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// OGCG: coro.init:
// OGCG: init.suspend:
// OGCG: init.ready:
// OGCG: if.then:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}} %[[promise:.*]], {{.*}} 1)
// OGCG:   br label %cleanup4
// OGCG: if.end:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}} %[[promise]], {{.*}} 2)
// OGCG:   br label %cleanup4
// OGCG: cleanup4:
// OGCG:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// OGCG:   br label %coro.final

// A cir.co_return nested in a cleanup scope exits through the cleanup: it
// records its destination in the cleanup dest slot, runs ~HasDtor, and only
// then continues to the final suspend.

VoidTask silly_task_with_dtor() {
  HasDtor local;
  co_await std::suspend_always();
}

// CIR: cir.func coroutine {{.*}} @_Z20silly_task_with_dtorv
// CIR:   %[[LOCAL:.*]] = cir.alloca "local"
// CIR: }, body : {
// CIR:   cir.cleanup.scope {
// CIR:     cir.cleanup normal {
// CIR:       cir.call @_ZN7HasDtorD1Ev(%[[LOCAL]])
// CIR:       cir.yield
// CIR:     }
// CIR:     cir.await(user, ready : {
// CIR:     }, suspend : {
// CIR:     }, resume : {
// CIR:     },)
// CIR:     cir.yield
// CIR:   }
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {

// The user await is nested in the lifetime of `local`, so both of its exits
// run ~HasDtor first and then dispatch on the cleanup dest slot: resume
// (slot 0) continues into the rest of the body (return_void + final suspend),
// and destroy (slot 1) goes on to the coroutine cleanup (coro.free) without
// running the rest of the body. This matches classic codegen below, where
// the destroy case (slot 2) jumps from the ~HasDtor cleanup to %coro.cleanup.

// LLVM: define {{.*}} void @_Z20silly_task_with_dtorv
// LLVM:   %[[SLOT:.*]] = alloca i32, align 4
// LLVM:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[AWAIT_READY:[0-9]+]]
// LLVM-NEXT:     i8 1, label %[[AWAIT_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]

// Slot 0 = normal, slot 1 = destroy. Both reach the ~HasDtor cleanup.
// LLVM: [[AWAIT_CLEANUP]]:
// LLVM-NEXT:   store i32 1, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR:[0-9]+]]
// LLVM: [[AWAIT_READY]]:
// LLVM-NEXT:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR]]
// LLVM: [[DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// LLVM:   %[[DEST:.*]] = load i32, ptr %[[SLOT]], align 4
// LLVM-NEXT:   switch i32 %[[DEST]], label %[[CORO_CLEANUP:[0-9]+]] [
// LLVM-NEXT:     i32 0, label %[[NORMAL:[0-9]+]]
// LLVM-NEXT:   ]

// Normal: return_void + final suspend. Destroy: coro.free.
// LLVM: [[NORMAL]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z20silly_task_with_dtorv
// OGCG:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// OGCG: await.suspend:
// OGCG:   switch i8 %{{.*}}, label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: await.ready:
// OGCG-NEXT:   call void @_ZNSt14suspend_always12await_resumeEv(
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP]]

// Slot 0 = normal, slot 2 = destroy. Both reach the ~HasDtor cleanup.
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT1:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT1]], label %[[DTOR:cleanup[0-9]+]] [
// OGCG-NEXT:     i32 0, label %[[AWAIT_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:   ]
// OGCG: [[AWAIT_CONT]]:
// OGCG-NEXT:   br label %[[DTOR]]
// OGCG: [[DTOR]]:
// OGCG-NEXT:   %[[SLOT2:.*]] = phi i32 [ %[[SLOT1]], %[[AWAIT_CLEANUP]] ], [ 0, %[[AWAIT_CONT]] ]
// OGCG-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// OGCG:   switch i32 %[[SLOT2]], label %unreachable [
// OGCG-NEXT:     i32 0, label %[[DTOR_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]

// Normal: return_void + final suspend. Destroy: %coro.cleanup (coro.free).
// OGCG: [[DTOR_CONT]]:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.final:
// OGCG:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end(ptr null, i1 false, token none)
// OGCG-NEXT:   ret void

VoidTask await_in_loop(int n) {
  for (int i = 0; i < n; ++i)
    co_await std::suspend_always();
}

// CIR: cir.func coroutine {{.*}} @_Z13await_in_loopi
// CIR: }, body : {
// CIR:   cir.scope {
// CIR:     cir.for : cond {
// CIR:     } body {
// CIR:       cir.await(user, ready : {
// CIR:       }, suspend : {
// CIR:         cir.coro.suspend_point
// CIR:       }, resume : {
// CIR:       },)
// CIR:       cir.yield
// CIR:     } step {
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {

// The destroy case of the user await leaves the loop and goes to the
// coroutine cleanup, like classic codegen below. Resuming continues to the
// step (++i).

// In classic codegen the destroy case (slot 2) leaves the loop through the
// loop cleanup and reaches %coro.cleanup; only the normal case (slot 0)
// continues to for.inc.

// LLVM: define {{.*}} void @_Z13await_in_loopi(
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %[[AWAIT_READY:[0-9]+]]
// LLVM-NEXT:     i8 1, label %[[CORO_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[AWAIT_READY]]:
// LLVM-NEXT:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[I:.*]] = load i32, ptr %{{.*}}, align 4
// LLVM-NEXT:   %[[INC:.*]] = add nsw i32 %[[I]], 1
// LLVM-NEXT:   store i32 %[[INC]], ptr %{{.*}}, align 4
// LLVM-NEXT:   br label %{{.*}}
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z13await_in_loopi(
// OGCG: await.suspend:
// OGCG:   switch i8 %{{.*}}, label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT1:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT1]], label %[[LOOP_CLEANUP:cleanup[0-9]+]] [
// OGCG-NEXT:     i32 0, label %[[AWAIT_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:   ]
// OGCG: [[AWAIT_CONT]]:
// OGCG-NEXT:   br label %for.inc
// OGCG: [[LOOP_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT2:.*]] = phi i32 [ %[[SLOT1]], %[[AWAIT_CLEANUP]] ], [ 4, %for.cond.cleanup ]
// OGCG:   switch i32 %[[SLOT2]], label %unreachable [
// OGCG-NEXT:     i32 4, label %for.end
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]
// OGCG: for.end:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(

VoidTask await_in_if(bool b) {
  if (b)
    co_await std::suspend_always();
}

// CIR: cir.func coroutine {{.*}} @_Z11await_in_ifb
// CIR: }, body : {
// CIR:   cir.scope {
// CIR:     cir.if %{{.*}} {
// CIR:       cir.await(user, ready : {
// CIR:       }, suspend : {
// CIR:         cir.coro.suspend_point
// CIR:       }, resume : {
// CIR:       },)
// CIR:     }
// CIR:   }
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {

// The destroy case of the user await inside the cir.if goes straight to the
// coroutine cleanup.

// LLVM: define {{.*}} void @_Z11await_in_ifb(
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[B:.*]] = trunc i8 %{{.*}} to i1
// LLVM-NEXT:   br i1 %[[B]], label %{{.*}}, label %[[IF_END:[0-9]+]]
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %{{.*}}
// LLVM-NEXT:     i8 1, label %[[CORO_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[IF_END]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z11await_in_ifb(
// OGCG: cleanup.cont:
// OGCG:   br i1 %{{.*}}, label %if.then, label %if.end
// OGCG: await.suspend:
// OGCG:   switch i8 %{{.*}}, label %coro.ret [
// OGCG-NEXT:     i8 0, label %await.ready
// OGCG-NEXT:     i8 1, label %await.cleanup
// OGCG-NEXT:   ]
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT]], label %unreachable [
// OGCG-NEXT:     i32 0, label %[[AWAIT_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]
// OGCG: [[AWAIT_CONT]]:
// OGCG-NEXT:   br label %if.end
// OGCG: if.end:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(

VoidTask await_in_loop_with_dtor(int n) {
  for (int i = 0; i < n; ++i) {
    HasDtor local;
    co_await std::suspend_always();
  }
}

// CIR: cir.func coroutine {{.*}} @_Z23await_in_loop_with_dtori
// CIR: }, body : {
// CIR:   cir.for : cond {
// CIR:   } body {
// CIR:     cir.cleanup.scope {
// CIR:       cir.cleanup normal {
// CIR:         cir.call @_ZN7HasDtorD1Ev
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.await(user, ready : {
// CIR:       },)
// CIR:       cir.yield
// CIR:     }
// CIR:   } step {
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {

// Same as silly_task_with_dtor inside a loop: after ~HasDtor, resume (slot 0)
// continues to the step (++i), and destroy (slot 1) leaves the loop and goes
// to the coroutine cleanup, like classic codegen below.

// Classic codegen: after ~HasDtor, only slot 0 continues to for.inc; the
// destroy case (slot 2) goes through the loop cleanup to %coro.cleanup.

// LLVM: define {{.*}} void @_Z23await_in_loop_with_dtori(
// LLVM:   %[[SLOT:.*]] = alloca i32, align 4
// LLVM:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %{{.*}}
// LLVM-NEXT:     i8 1, label %[[AWAIT_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[AWAIT_CLEANUP]]:
// LLVM-NEXT:   store i32 1, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR:[0-9]+]]
// LLVM:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR]]
// LLVM: [[DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// LLVM:   %[[DEST:.*]] = load i32, ptr %[[SLOT]], align 4
// LLVM-NEXT:   switch i32 %[[DEST]], label %[[CORO_CLEANUP:[0-9]+]] [
// LLVM-NEXT:     i32 0, label %{{.*}}
// LLVM-NEXT:   ]

// Resume continues to the step (++i).
// LLVM:   %[[I:.*]] = load i32, ptr %{{.*}}, align 4
// LLVM-NEXT:   %[[INC:.*]] = add nsw i32 %[[I]], 1
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z23await_in_loop_with_dtori(
// OGCG:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT1:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT1]], label %[[DTOR:cleanup[0-9]+]] [
// OGCG: [[DTOR]]:
// OGCG-NEXT:   %[[SLOT2:.*]] = phi i32 [ %[[SLOT1]], %[[AWAIT_CLEANUP]] ], [ 0, %{{.*}} ]
// OGCG-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// OGCG:   switch i32 %[[SLOT2]], label %[[LOOP_CLEANUP:cleanup[0-9]+]] [
// OGCG-NEXT:     i32 0, label %[[DTOR_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:   ]
// OGCG: [[DTOR_CONT]]:
// OGCG-NEXT:   br label %for.inc
// OGCG: [[LOOP_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT3:.*]] = phi i32 [ %[[SLOT2]], %[[DTOR]] ], [ 4, %for.cond.cleanup ]
// OGCG:   switch i32 %[[SLOT3]], label %unreachable [
// OGCG-NEXT:     i32 4, label %for.end
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]
// OGCG: for.end:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(

VoidTask await_in_if_with_dtor(bool b) {
  if (b) {
    HasDtor local;
    co_await std::suspend_always();
  }
}

// CIR: cir.func coroutine {{.*}} @_Z21await_in_if_with_dtorb
// CIR: }, body : {
// CIR:   cir.if %{{.*}} {
// CIR:     cir.cleanup.scope {
// CIR:       cir.cleanup normal {
// CIR:         cir.call @_ZN7HasDtorD1Ev
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.await(user, ready : {
// CIR:       },)
// CIR:       cir.yield
// CIR:     }
// CIR:   }
// CIR:   cir.call @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv
// CIR:   cir.co_return
// CIR: }, finalSuspend : {

// Same as silly_task_with_dtor inside a cir.if: after ~HasDtor, resume
// (slot 0) continues after the if (return_void + final suspend), and destroy
// (slot 1) goes to the coroutine cleanup, like classic codegen below.

// LLVM: define {{.*}} void @_Z21await_in_if_with_dtorb(
// LLVM:   %[[SLOT:.*]] = alloca i32, align 4
// LLVM:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// LLVM:   call void @_ZNSt14suspend_always12await_resumeEv(
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %{{.*}}
// LLVM-NEXT:     i8 1, label %[[AWAIT_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[AWAIT_CLEANUP]]:
// LLVM-NEXT:   store i32 1, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR:[0-9]+]]
// LLVM:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[DTOR]]
// LLVM: [[DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// LLVM:   %[[DEST:.*]] = load i32, ptr %[[SLOT]], align 4
// LLVM-NEXT:   switch i32 %[[DEST]], label %[[CORO_CLEANUP:[0-9]+]] [
// LLVM-NEXT:     i32 0, label %{{.*}}
// LLVM-NEXT:   ]
// LLVM:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z21await_in_if_with_dtorb(
// OGCG:   %[[LOCAL:.*]] = alloca %struct.HasDtor
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT1:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG:   switch i32 %[[SLOT1]], label %[[DTOR:cleanup[0-9]+]] [
// OGCG: [[DTOR]]:
// OGCG-NEXT:   %[[SLOT2:.*]] = phi i32 [ %[[SLOT1]], %[[AWAIT_CLEANUP]] ], [ 0, %{{.*}} ]
// OGCG-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[LOCAL]])
// OGCG:   switch i32 %[[SLOT2]], label %unreachable [
// OGCG-NEXT:     i32 0, label %[[DTOR_CONT:cleanup.cont[0-9]+]]
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]
// OGCG: [[DTOR_CONT]]:
// OGCG-NEXT:   br label %if.end
// OGCG: if.end:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIvE12promise_type11return_voidEv(
// OGCG-NEXT:   br label %coro.final
// OGCG: coro.cleanup:
// OGCG:   call ptr @llvm.coro.free(

folly::coro::Task<int> co_return_in_loop(int n) {
  HasDtor outer;
  for (int i = 0; i < n; ++i) {
    HasDtor inner;
    if (i == 3)
      co_return i;
    co_await std::suspend_always();
  }
  co_return -1;
}

// CIR: cir.func coroutine {{.*}} @_Z17co_return_in_loopi
// CIR: }, body : {
// CIR:   cir.cleanup.scope {
// CIR:     cir.cleanup normal {
// CIR-NEXT:    cir.call @_ZN7HasDtorD1Ev
// CIR:     }
// CIR:     cir.for : cond {
// CIR:     } body {
// CIR:       cir.cleanup normal {
// CIR-NEXT:    cir.call @_ZN7HasDtorD1Ev
// CIR:       }
// CIR:       cir.if %{{.*}} {
// CIR:         cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi
// CIR-NEXT:    cir.co_return
// CIR:       cir.await(user, ready : {
// CIR:     cir.call @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi
// CIR-NEXT:  cir.co_return
// CIR:   }

// Classic codegen: the co_return (slot 3) and the destroy (slot 2) both run
// ~inner and ~outer, then go to %coro.final and %coro.cleanup.

// LLVM: define {{.*}} void @_Z17co_return_in_loopi(
// LLVM:   %[[SLOT:.*]] = alloca i32, align 4
// LLVM:   %[[OUTER:.*]] = alloca %struct.HasDtor
// LLVM:   %[[INNER:.*]] = alloca %struct.HasDtor

// co_return i: slot 1.
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(
// LLVM-NEXT:   store i32 1, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[INNER_DTOR:[0-9]+]]

// The user await: destroy uses slot 2, resume slot 0.
// LLVM:   %[[SUSP:.*]] = call i8 @llvm.coro.suspend(token %{{.*}}, i1 false)
// LLVM-NEXT:   switch i8 %[[SUSP]], label %{{.*}} [
// LLVM-NEXT:     i8 0, label %{{.*}}
// LLVM-NEXT:     i8 1, label %[[AWAIT_CLEANUP:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[AWAIT_CLEANUP]]:
// LLVM-NEXT:   store i32 2, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[INNER_DTOR]]
// LLVM:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[INNER_DTOR]]

// ~inner, then 0 continues the loop. 1 and 2 leave it through ~outer, which
// numbers its own destinations.
// LLVM: [[INNER_DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[INNER]])
// LLVM:   switch i32 %{{.*}}, label %[[INNER_DESTROY:[0-9]+]] [
// LLVM-NEXT:     i32 0, label %{{.*}}
// LLVM-NEXT:     i32 1, label %[[INNER_RET:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[INNER_RET]]:
// LLVM-NEXT:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[OUTER_DTOR:[0-9]+]]
// LLVM: [[INNER_DESTROY]]:
// LLVM-NEXT:   store i32 1, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[OUTER_DTOR]]

// co_return -1 after the loop shares ~outer's co_return destination.
// LLVM:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef -1)
// LLVM-NEXT:   store i32 0, ptr %[[SLOT]], align 4
// LLVM-NEXT:   br label %[[OUTER_DTOR]]

// ~outer, then both co_returns share the path to the final suspend, and the
// destroy goes to the coroutine cleanup.
// LLVM: [[OUTER_DTOR]]:
// LLVM-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[OUTER]])
// LLVM:   switch i32 %{{.*}}, label %[[CORO_CLEANUP:[0-9]+]] [
// LLVM-NEXT:     i32 0, label %[[OUTER_RET:[0-9]+]]
// LLVM-NEXT:   ]
// LLVM: [[OUTER_RET]]:
// LLVM-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type13final_suspendEv(
// LLVM: [[CORO_CLEANUP]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define {{.*}} void @_Z17co_return_in_loopi(
// OGCG:   %[[OUTER:.*]] = alloca %struct.HasDtor
// OGCG:   %[[INNER:.*]] = alloca %struct.HasDtor
// OGCG: if.then:
// OGCG:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi(
// OGCG-NEXT:   br label %[[INNER_DTOR:cleanup[0-9]+]]
// OGCG: await.cleanup:
// OGCG-NEXT:   br label %[[AWAIT_CLEANUP:cleanup[0-9]+]]
// OGCG: [[AWAIT_CLEANUP]]:
// OGCG-NEXT:   %[[SLOT1:.*]] = phi i32 [ 0, %await.ready ], [ 2, %await.cleanup ]
// OGCG: [[INNER_DTOR]]:
// OGCG-NEXT:   %[[SLOT2:.*]] = phi i32 [ 3, %if.then ], [ %[[SLOT1]], %[[AWAIT_CLEANUP]] ], [ 0, %{{.*}} ]
// OGCG-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[INNER]])
// OGCG:   switch i32 %[[SLOT2]], label %{{.*}} [
// OGCG-NEXT:     i32 0, label %{{.*}}
// OGCG-NEXT:   ]
// OGCG: for.end:
// OGCG-NEXT:   call void @_ZN5folly4coro4TaskIiE12promise_type12return_valueEi({{.*}}, i32 noundef -1)
// OGCG:   %[[SLOT4:.*]] = phi i32 [ %{{.*}}, %{{.*}} ], [ 3, %for.end ]
// OGCG-NEXT:   call void @_ZN7HasDtorD1Ev({{.*}} %[[OUTER]])
// OGCG:   switch i32 %[[SLOT4]], label %unreachable [
// OGCG-NEXT:     i32 3, label %coro.final
// OGCG-NEXT:     i32 2, label %coro.cleanup
// OGCG-NEXT:   ]

folly::coro::Task<int __complex__> fetchData() noexcept {
  int __complex__ a;
  co_return a;
}

folly::coro::Task<int __complex__> complex_co_await() noexcept { 
  co_await fetchData();
}

// CIR: cir.func coroutine {{.*}} @_Z16complex_co_awaitv

// CIR: %[[COERCE_ADDR:.*]] = cir.alloca "coerce" {{.*}} : !cir.ptr<!u64i>
// CIR: %[[COMPLEX_ADDR:.*]] = cir.alloca "ref.tmp1" {{.*}} : !cir.ptr<!rec_folly3A3Acoro3A3ATask3C_Complex_int3E>
// CIR: %[[RESUME_VAL_ADDR:.*]] = cir.alloca "__coawait_resume_rval" {{.*}} : !cir.ptr<!cir.complex<!s32i>>

// CIR: cir.coroutine initialSuspend : {
// CIR:   cir.await(init, ready : {
// CIR:   }, suspend : {
// CIR:   }, resume : {
// CIR:   },)

// CIR: }, body : {
// CIR:     cir.call @_Z9fetchDatav() nothrow : () -> ()
// CIR:     %[[CALL:.*]] = cir.const #cir.poison : !rec_folly3A3Acoro3A3ATask3C_Complex_int3E
// CIR:     cir.store {{.*}} %[[CALL]], %[[COMPLEX_ADDR]] : !rec_folly3A3Acoro3A3ATask3C_Complex_int3E, !cir.ptr<!rec_folly3A3Acoro3A3ATask3C_Complex_int3E>

// CIR:     cir.await(user, ready : {
// CIR:     }, suspend : {
// CIR:     }, resume : {
// _Complex int is one eightbyte in class INTEGER, so it returns as !u64i and
// is reloaded through the coerce slot.

// CIR:         %[[RESUME_VAL:.*]] = cir.call @_ZN5folly4coro4TaskICiE12await_resumeEv(%[[COMPLEX_ADDR]]) : (!cir.ptr<!rec_folly3A3Acoro3A3ATask3C_Complex_int3E> {llvm.align = 1 : i64, llvm.dereferenceable = 1 : i64, llvm.nonnull, llvm.noundef}) -> (!u64i {llvm.noundef})
// CIR:         cir.store %[[RESUME_VAL]], %[[COERCE_ADDR]] : !u64i, !cir.ptr<!u64i>
// CIR:         %[[COERCE_CAST:.*]] = cir.cast bitcast %[[COERCE_ADDR]] : !cir.ptr<!u64i> -> !cir.ptr<!cir.complex<!s32i>>
// CIR:         %[[RESUME_COMPLEX:.*]] = cir.load %[[COERCE_CAST]] : !cir.ptr<!cir.complex<!s32i>>, !cir.complex<!s32i>
// CIR:         cir.store %[[RESUME_COMPLEX]], %[[RESUME_VAL_ADDR]] : !cir.complex<!s32i>, !cir.ptr<!cir.complex<!s32i>>
// CIR:       },)
// CIR:       %[[V:.*]] = cir.load %[[RESUME_VAL_ADDR]] : !cir.ptr<!cir.complex<!s32i>>, !cir.complex<!s32i>
// CIR:       cir.yield
// CIR: }, finalSuspend : {
// CIR: }, destroy : {
// CIR: }, exit : {

// LLVM: define dso_local void @_Z16complex_co_awaitv()
// LLVM:   %[[COERCE:.*]] = alloca i64, align 8
// LLVM:   %[[RESUME_VAL_ADDR:.*]] = alloca { i32, i32 }
// LLVM:   %[[RESUME_VAL:.*]] = call noundef i64 @_ZN5folly4coro4TaskICiE12await_resumeEv(ptr noundef nonnull align 1 dereferenceable(1) %{{.*}})
// LLVM-NEXT:   store i64 %[[RESUME_VAL]], ptr %[[COERCE]], align 8
// LLVM-NEXT:   %[[COMPLEX:.*]] = load { i32, i32 }, ptr %[[COERCE]], align 4
// LLVM-NEXT:   store { i32, i32 } %[[COMPLEX]], ptr %[[RESUME_VAL_ADDR]], align 4
// LLVM:   load { i32, i32 }, ptr %[[RESUME_VAL_ADDR]], align 4

// LLVM-NEXT:   br label %[[BB1:[0-9]+]]
// LLVM: [[BB1]]:
// LLVM-NEXT:   call ptr @llvm.coro.free(

// OGCG: define dso_local void @_Z16complex_co_awaitv()

// OGCG: %[[RESUME_VAL_ADDR:.*]] = alloca { i32, i32 }, align 4
// OGCG: %[[RESUME_REAL_ADDR:.*]] = alloca i32, align 4
// OGCG: %[[RESUME_IMAG_ADDR:.*]] = alloca i32, align 4

// OGCG: coro.init:
// OGCG: await.ready:
// OGCG:   %[[RESUME_VAL:.*]] = call noundef i64 @_ZN5folly4coro4TaskICiE12await_resumeEv(ptr noundef nonnull align 1 dereferenceable(1) %{{.*}})
// OGCG:   store i64 %[[RESUME_VAL]], ptr %[[RESUME_VAL_ADDR]], align 4
// OGCG:   %[[RESUME_REAL_PTR:.*]] = getelementptr inbounds nuw i8, ptr %[[RESUME_VAL_ADDR]], i64 0
// OGCG:   %[[RESUME_REAL:.*]] = load i32, ptr %[[RESUME_REAL_PTR]], align 4
// OGCG:   store i32 %[[RESUME_REAL]], ptr %[[RESUME_REAL_ADDR]], align 4
// OGCG:   %[[RESUME_IMAG_PTR:.*]] = getelementptr inbounds nuw i8, ptr %[[RESUME_VAL_ADDR]], i64 4
// OGCG:   %[[RESUME_IMAG:.*]] = load i32, ptr %[[RESUME_IMAG_PTR]], align 4
// OGCG:   store i32 %[[RESUME_IMAG]], ptr %[[RESUME_IMAG_ADDR]], align 4
// OGCG:   br label %[[CLEANUP_FROM_AWAIT_READY:.*]]

// OGCG: [[CLEANUP_CONT:.*]]:
// OGCG:   %[[RESUME_REAL:.*]] = load i32, ptr %[[RESUME_REAL_ADDR]], align 4
// OGCG:   %[[RESUME_IMAG:.*]] = load i32, ptr %[[RESUME_IMAG_ADDR]], align 4

void void_coroutine() {
  co_await std::suspend_never();
}

// CIR: cir.func coroutine {{.*}} @_Z14void_coroutinev
// CIR: cir.coroutine initialSuspend : {
// CIR: }, exit : {
// CIR:   cir.coro.intrinsic.end
// CIR:   cir.return
// CIR: }

// LLVM: define {{.*}} void @_Z14void_coroutinev() #[[CoroAttrs]]
// LLVM:   call void @llvm.coro.end(ptr null, i1 false, token none)
// LLVM-NEXT:   ret void

// OGCG: define {{.*}} void @_Z14void_coroutinev()
// OGCG: coro.ret:
// OGCG-NEXT:   call void @llvm.coro.end
// OGCG-NEXT:   ret void

// LLVM: attributes #[[CoroAttrs]] = { {{.*}}presplitcoroutine{{.*}} }
// OGCG: attributes #[[CoroAttrs]] = { {{.*}}presplitcoroutine{{.*}} }
