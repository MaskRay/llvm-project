// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

void mayThrow();

struct S {
  S();
  ~S();
};

void test_catch_all_with_cleanup() {
  try {
    S s;
    mayThrow();
  } catch (...) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z27test_catch_all_with_cleanupv()
// CIR:   cir.scope {
// CIR:     %[[S:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!rec_S>
// CIR:     cir.try {
// CIR:       cir.call @_ZN1SC1Ev(%[[S]])
// CIR:       cir.cleanup.scope {
// CIR:         cir.cleanup all {
// CIR:           cir.call @_ZN1SD1Ev(%[[S]]) nothrow
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.call @_Z8mayThrowv()
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.yield
// CIR:     } catch all (%{{.*}}: !cir.eh_token {{.*}}) {
// CIR:       %{{.*}}, %{{.*}} = cir.begin_catch
// CIR:       cir.cleanup.scope {
// CIR:         cir.cleanup all {
// CIR:           cir.end_catch
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.yield
// CIR:     }
// CIR:   }

//

// Both landing pads must use "catch ptr null" (not "cleanup") so that the
// personality function recognises a catch-all handler during the search phase.

// LLVM-LABEL: define {{.*}} void @_Z27test_catch_all_with_cleanupv()
// LLVM-SAME:    personality ptr @__gxx_personality_v0
// LLVM:         %[[S:.*]] = alloca %struct.S
// LLVM:         invoke void @_ZN1SC1Ev({{.*}}%[[S]])
// LLVM:                 to label %[[AFTER_CTOR:.*]] unwind label %[[CTOR_LP:.*]]
// LLVM:       [[AFTER_CTOR]]:
// LLVM:         invoke void @_Z8mayThrowv()
// LLVM:                 to label %[[NORMAL:.*]] unwind label %[[INNER_LP:.*]]
// LLVM:       [[NORMAL]]:
// LLVM:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// LLVM:       [[INNER_LP]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// LLVM:       [[CTOR_LP]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call ptr @__cxa_begin_catch
// LLVM:         call void @__cxa_end_catch()
// LLVM:         ret void

// OGCG-LABEL: define {{.*}} void @_Z27test_catch_all_with_cleanupv()
// OGCG-SAME:    personality ptr @__gxx_personality_v0
// OGCG:         %[[S:.*]] = alloca %struct.S
// OGCG:         invoke void @_ZN1SC1Ev({{.*}}%[[S]])
// OGCG:                 to label %[[AFTER_CTOR:.*]] unwind label %[[CTOR_LP:.*]]
// OGCG:       [[AFTER_CTOR]]:
// OGCG:         invoke void @_Z8mayThrowv()
// OGCG:                 to label %[[NORMAL:.*]] unwind label %[[INNER_LP:.*]]
// OGCG:       [[NORMAL]]:
// OGCG:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// OGCG:       [[CTOR_LP]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr null
// OGCG:       [[INNER_LP]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr null
// OGCG:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// OGCG:         call ptr @__cxa_begin_catch
// OGCG:         call void @__cxa_end_catch()
// OGCG:         ret void

void test_catch_all_and_specific_with_cleanup() {
  try {
    S s;
    mayThrow();
  } catch (int e) {
  } catch (...) {
  }
}

// CIR-LABEL: cir.func {{.*}} @_Z40test_catch_all_and_specific_with_cleanupv()
// CIR:   cir.scope {
// CIR:     %[[S:.*]] = cir.alloca "s" {{.*}} init : !cir.ptr<!rec_S>
// CIR:     %[[E:.*]] = cir.alloca "e" {{.*}} : !cir.ptr<!s32i>
// CIR:     cir.try {
// CIR:       cir.call @_ZN1SC1Ev(%[[S]])
// CIR:       cir.cleanup.scope {
// CIR:         cir.cleanup all {
// CIR:           cir.call @_ZN1SD1Ev(%[[S]]) nothrow
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.call @_Z8mayThrowv()
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.yield
// CIR:     } catch [type #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>] (%{{.*}}: !cir.eh_token {{.*}}) {
// CIR:       %{{.*}}, %[[EXN:.*]] = cir.begin_catch %{{.*}} : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
// CIR:       cir.cleanup.scope {
// CIR:         cir.cleanup all {
// CIR:           cir.end_catch %{{.*}} : !cir.catch_token
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.init_catch_param scalar %[[EXN]] to %[[E]] : !cir.ptr<!void>, !cir.ptr<!s32i>
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.yield
// CIR:     } catch all (%{{.*}}: !cir.eh_token {{.*}}) {
// CIR:       %{{.*}}, %{{.*}} = cir.begin_catch %{{.*}} : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
// CIR:       cir.cleanup.scope {
// CIR:         cir.cleanup all {
// CIR:           cir.end_catch %{{.*}} : !cir.catch_token
// CIR:           cir.yield
// CIR:         }
// CIR:         cir.yield
// CIR:       }
// CIR:       cir.yield
// CIR:     }
// CIR:   }

//

// Lowering from CIR lists only the typed catch in each landingpad; the
// catch-all is reached from the shared dispatch block (typeid / icmp), not from
// a separate "catch ptr null" clause on those pads.

// LLVM-LABEL: define {{.*}} void @_Z40test_catch_all_and_specific_with_cleanupv()
// LLVM-SAME:    personality ptr @__gxx_personality_v0
// LLVM:         %[[S:.*]] = alloca %struct.S
// LLVM:         invoke void @_ZN1SC1Ev({{.*}}%[[S]])
// LLVM:                 to label %[[AFTER_CTOR:.*]] unwind label %[[CTOR_LP:.*]]
// LLVM:       [[AFTER_CTOR]]:
// LLVM:         invoke void @_Z8mayThrowv()
// LLVM:                 to label %[[NORMAL:.*]] unwind label %[[INNER_LP:.*]]
// LLVM:       [[NORMAL]]:
// LLVM:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// LLVM:       [[INNER_LP]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr @_ZTIi
// LLVM:                 catch ptr null
// LLVM:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// LLVM:       [[CTOR_LP]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr @_ZTIi
// LLVM:                 catch ptr null
// LLVM:         call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)
// LLVM:         icmp eq i32 {{.*}}, {{.*}}
// LLVM:       {{.*}}:
// LLVM:         call ptr @__cxa_begin_catch
// LLVM:         call void @__cxa_end_catch()
// LLVM:       {{.*}}:
// LLVM:         call ptr @__cxa_begin_catch
// LLVM:         call void @__cxa_end_catch()
// LLVM:         ret void

// OGCG-LABEL: define {{.*}} void @_Z40test_catch_all_and_specific_with_cleanupv()
// OGCG-SAME:    personality ptr @__gxx_personality_v0
// OGCG:         %[[S:.*]] = alloca %struct.S
// OGCG:         invoke void @_ZN1SC1Ev({{.*}}%[[S]])
// OGCG:                 to label %[[AFTER_CTOR:.*]] unwind label %[[CTOR_LP:.*]]
// OGCG:       [[AFTER_CTOR]]:
// OGCG:         invoke void @_Z8mayThrowv()
// OGCG:                 to label %[[NORMAL:.*]] unwind label %[[INNER_LP:.*]]
// OGCG:       [[NORMAL]]:
// OGCG:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// OGCG:       [[CTOR_LP]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr @_ZTIi
// OGCG:                 catch ptr null
// OGCG:       [[INNER_LP]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr @_ZTIi
// OGCG:                 catch ptr null
// OGCG:         call void @_ZN1SD1Ev({{.*}}%[[S]])
// OGCG:         call ptr @__cxa_begin_catch
// OGCG:         load i32, ptr {{.*}}
// OGCG:         store i32 {{.*}}, ptr %e
// OGCG:         call void @__cxa_end_catch()
// OGCG:         br label %try.cont
// OGCG:       try.cont:
// OGCG:         ret void
// OGCG:       catch:
// OGCG:         load ptr, ptr {{.*}}
// OGCG:         call ptr @__cxa_begin_catch
// OGCG:         call void @__cxa_end_catch()
// OGCG:         br label %try.cont
