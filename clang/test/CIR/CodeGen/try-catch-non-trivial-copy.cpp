// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

void mayThrow();

//===----------------------------------------------------------------------===//
// Case 1: Plain non-trivial copy constructor `T(const T &)`.
//===----------------------------------------------------------------------===//

struct MyException {
  MyException();
  MyException(const MyException &);
  ~MyException();
  int get();
};

int test_non_trivial_exception_copy() {
  int rv = 0;
  try {
    mayThrow();
  } catch (MyException e) {
    rv = e.get();
  }
  return rv;
}

// --- CIR (out of CodeGen, before any pre-lowering passes) ---
//
// The catch-binding step is `cir.construct_catch_param non_trivial_copy`,
// which references a CIRGen-synthesized helper thunk via `copy_fn`. The
// helper is keyed off the catch type's mangled typeinfo name, has
// `linkonce_odr` linkage, hidden visibility, and the
// `cir.eh.catch_copy_thunk` attribute so the lowering to LLVM IR can
// find it.

// CIR-LABEL: cir.func {{.*}} @_Z31test_non_trivial_exception_copyv()
// CIR:         %[[RETVAL:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<!s32i>
// CIR:         %[[RV:.*]] = cir.alloca "rv" {{.*}} init : !cir.ptr<!s32i>
// CIR:         cir.scope {
// CIR:           %[[E:.*]] = cir.alloca "e" {{.*}} : !cir.ptr<!rec_MyException>
// CIR:           cir.try {
// CIR:             cir.call @_Z8mayThrowv() : () -> ()
// CIR:           } catch [type #cir.global_view<@_ZTI11MyException> : !cir.ptr<!u8i>] (%[[EH_TOKEN:.*]]: !cir.eh_token {{.*}}) {
// CIR:             cir.construct_catch_param non_trivial_copy %[[EH_TOKEN]] to %[[E]] using @__clang_cir_catch_copy__ZTS11MyException : !cir.ptr<!rec_MyException>
// CIR:             %[[CATCH_TOKEN:.*]], %[[EXN_PTR:.*]] = cir.begin_catch %[[EH_TOKEN]] : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
// CIR:             cir.cleanup.scope {
// CIR:               cir.init_catch_param non_trivial_copy %[[EXN_PTR]] to %[[E]] : !cir.ptr<!void>, !cir.ptr<!rec_MyException>
// CIR:               cir.cleanup.scope {
// CIR:                 %[[GET:.*]] = cir.call @_ZN11MyException3getEv(%[[E]]) : (!cir.ptr<!rec_MyException> {{.*}}) -> (!s32i {{.*}})
// CIR:                 cir.store{{.*}} %[[GET]], %[[RV]]
// CIR:                 cir.yield
// CIR:               } cleanup all {
// CIR:                 cir.call @_ZN11MyExceptionD1Ev(%[[E]]) nothrow
// CIR:                 cir.yield
// CIR:               }
// CIR:               cir.yield
// CIR:             } cleanup all {
// CIR:               cir.end_catch %[[CATCH_TOKEN]] : !cir.catch_token
// CIR:               cir.yield
// CIR:             }
// CIR:           } unwind (%[[EH_TOKEN:.*]]: !cir.eh_token {{.*}}) {
// CIR:             cir.resume %[[EH_TOKEN]] : !cir.eh_token
// CIR:           }
// CIR:         }
// CIR:         cir.return

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS11MyException
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         cir.call @_ZN11MyExceptionC1ERKS_(%{{.*}}, %{{.*}})
// CIR:         cir.return


// --- LLVM (CIR -> LLVM IR via the full pipeline) ---

// LLVM-LABEL: define dso_local noundef i32 @_Z31test_non_trivial_exception_copyv() #{{[0-9]+}} personality ptr @__gxx_personality_v0
// LLVM:         invoke void @_Z8mayThrowv()
// LLVM:                 to label %[[T1L_CONT:.*]] unwind label %[[T1L_LPAD:.*]]

// LLVM:       [[T1L_LPAD]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr @_ZTI11MyException

// Type-id dispatch.
// LLVM:         %[[T1L_TYPEID:.*]] = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTI11MyException)
// LLVM:         %[[T1L_MATCH:.*]] = icmp eq i32 %{{.*}}, %[[T1L_TYPEID]]
// LLVM:         br i1 %[[T1L_MATCH]], label %[[T1L_CATCH:.*]], label %[[T1L_RESUME:.*]]

// Catch handler: __cxa_get_exception_ptr followed by the inlined copy ctor
// invoke (the catch-copy thunk has been inlined away, so the ctor is called
// directly with a terminate landing pad). The normal-edge target is a
// pure-fallthrough block that we don't pin.
// LLVM:       [[T1L_CATCH]]:
// LLVM:         %[[T1L_ADJ:.*]] = call ptr @__cxa_get_exception_ptr(
// LLVM:         invoke void @_ZN11MyExceptionC1ERKS_(ptr {{.*}}, ptr{{.*}} %[[T1L_ADJ]])
// LLVM:                 to label %{{.*}} unwind label %[[T1L_TERM:.*]]

// On the inlined copy's normal-edge fallthrough chain: __cxa_begin_catch.
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         invoke noundef i32 @_ZN11MyException3getEv(
// LLVM:                 to label %[[T1L_GET_OK:.*]] unwind label %[[T1L_GET_LPAD:.*]]

// LLVM:       [[T1L_GET_OK]]:
// LLVM:         store i32 %{{.*}}
// LLVM:         call void @_ZN11MyExceptionD1Ev(
// LLVM:         call void @__cxa_end_catch()

// LLVM:       [[T1L_GET_LPAD]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 cleanup
// LLVM:         call void @_ZN11MyExceptionD1Ev(
// LLVM:         call void @__cxa_end_catch()
// LLVM:         resume { ptr, i32 }

// LLVM:       [[T1L_RESUME]]:
// LLVM:         resume { ptr, i32 }
// LLVM:         ret i32

// LLVM:       [[T1L_TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable

// The catch-copy thunk is inlined by the lowering to LLVM IR, so it should
// not appear in the LLVM IR.
// LLVM-NOT: @__clang_cir_catch_copy__ZTS11MyException

// --- OGCG (classic CodeGen reference) ---
//
// Classic CodeGen does not synthesize a catch-init thunk; it inlines the
// `__cxa_get_exception_ptr` + copy ctor invocation at the catch site, with a
// terminate landing pad on the copy's unwind edge.

// OGCG-LABEL: define {{.*}} i32 @_Z31test_non_trivial_exception_copyv()
// OGCG:       entry:
// OGCG:         %[[O1_RV:.*]] = alloca i32
// OGCG:         %[[O1_E:.*]] = alloca %struct.MyException
// OGCG:         store i32 0, ptr %[[O1_RV]]
// OGCG:         invoke void @_Z8mayThrowv()
// OGCG:                 to label %[[O1_CONT:.*]] unwind label %[[O1_LPAD:.*]]

// OGCG:       [[O1_LPAD]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr @_ZTI11MyException

// OGCG:       catch.dispatch:
// OGCG:         %[[O1_TYPEID:.*]] = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTI11MyException)
// OGCG:         %[[O1_MATCH:.*]] = icmp eq i32 %{{.*}}, %[[O1_TYPEID]]
// OGCG:         br i1 %[[O1_MATCH]], label %[[O1_CATCH:.*]], label %[[EH_RESUME:.*]]

// OGCG:       [[O1_CATCH]]:
// OGCG:         %[[O1_ADJ:.*]] = call ptr @__cxa_get_exception_ptr(ptr %{{.*}})
// OGCG:         invoke void @_ZN11MyExceptionC1ERKS_(ptr noundef nonnull align 1 dereferenceable(1) %[[O1_E]], ptr noundef nonnull align 1 dereferenceable(1) %[[O1_ADJ]])
// OGCG:                 to label %[[O1_INVOKE_CONT1:.*]] unwind label %[[O1_TERM:.*]]

// OGCG:       [[O1_INVOKE_CONT1]]:
// OGCG:         call ptr @__cxa_begin_catch(
// OGCG:         invoke noundef i32 @_ZN11MyException3getEv(ptr noundef nonnull align 1 dereferenceable(1) %[[O1_E]])
// OGCG:                 to label %[[O1_INVOKE_CONT3:.*]] unwind label %[[O1_LPAD2:.*]]

// OGCG:       [[O1_INVOKE_CONT3]]:
// OGCG:         store i32 %{{.*}}, ptr %[[O1_RV]]
// OGCG:         call void @_ZN11MyExceptionD1Ev(ptr noundef nonnull align 1 dereferenceable(1) %[[O1_E]])
// OGCG:         call void @__cxa_end_catch()
// OGCG:         br label %[[O1_TRY_CONT:.*]]

// OGCG:       [[O1_TRY_CONT]]:
// OGCG:         load i32, ptr %[[O1_RV]]
// OGCG:         ret i32

// OGCG:       [[O1_LPAD2]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 cleanup
// OGCG:         call void @_ZN11MyExceptionD1Ev(ptr noundef nonnull align 1 dereferenceable(1) %[[O1_E]])
// OGCG:         invoke void @__cxa_end_catch()
// OGCG:                 to label %{{.*}} unwind label %[[O1_TERM]]

// OGCG:       [[EH_RESUME]]:
// OGCG:         resume { ptr, i32 }

// OGCG:       [[O1_TERM]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr null
// OGCG:         call void @__clang_call_terminate(
// OGCG:         unreachable

//===----------------------------------------------------------------------===//
// Case 2: Copy constructor with extra (default) arguments.
//
// `WithDefault(const WithDefault &, int = 42)` is a valid copy constructor
// per [class.copy.ctor]/1 since the only non-`const T &` parameter has a
// default argument. emitAggExpr lets the CXXDefaultArgExpr fill-in flow
// through naturally; the thunk body materializes the `42` constant before
// calling the underlying ctor.
//===----------------------------------------------------------------------===//

struct WithDefault {
  WithDefault();
  WithDefault(const WithDefault &, int = 42);
  ~WithDefault();
};

int test_copy_ctor_extra_args() {
  try {
    mayThrow();
  } catch (WithDefault w) {
    return 0;
  }
  return -1;
}

// --- CIR ---

// CIR-LABEL: cir.func {{.*}} @_Z25test_copy_ctor_extra_argsv()
// CIR:         cir.construct_catch_param non_trivial_copy %{{.*}} to %{{.*}} using @__clang_cir_catch_copy__ZTS11WithDefault : !cir.ptr<!rec_WithDefault>

// CIR-LABEL: cir.func linkonce_odr hidden @__clang_cir_catch_copy__ZTS11WithDefault(
// CIR-SAME:    attributes {cir.eh.catch_copy_thunk}
// CIR:         %[[FORTYTWO:.*]] = cir.const #cir.int<42> : !s32i
// CIR:         cir.call @_ZN11WithDefaultC1ERKS_i({{.*}}, {{.*}}, %[[FORTYTWO]])
// CIR:         cir.return

// --- CIR-FLAT ---
//
// The catch handler does `return 0`, which is the only way out of its
// cleanups, so it runs `w`'s destructor and end_catch and returns without a
// cleanup destination dispatch.

// --- LLVM ---

// LLVM-LABEL: define dso_local noundef i32 @_Z25test_copy_ctor_extra_argsv()
// LLVM:         invoke void @_Z8mayThrowv()
// LLVM:                 to label %[[T2L_CONT:.*]] unwind label %[[T2L_LPAD:.*]]

// LLVM:       [[T2L_LPAD]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr @_ZTI11WithDefault

// LLVM:         %[[T2L_TYPEID:.*]] = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTI11WithDefault)
// LLVM:         icmp eq i32 %{{.*}}, %[[T2L_TYPEID]]
// LLVM:         br i1 %{{.*}}, label %[[T2L_CATCH:.*]], label %[[T2L_RESUME:.*]]

// LLVM:       [[T2L_CATCH]]:
// LLVM:         %[[T2L_ADJ:.*]] = call ptr @__cxa_get_exception_ptr(
// LLVM:         invoke void @_ZN11WithDefaultC1ERKS_i(ptr {{.*}}, ptr {{.*}} %[[T2L_ADJ]], i32 {{.*}} 42)
// LLVM:                 to label %{{.*}} unwind label %[[T2L_TERM:.*]]

// On the inlined copy's normal-edge fallthrough chain: __cxa_begin_catch.
// LLVM:         call ptr @__cxa_begin_catch(

// LLVM:         call void @_ZN11WithDefaultD1Ev(
// LLVM-NOT:     switch
// LLVM:         call void @__cxa_end_catch()
// LLVM-NOT:     switch

// LLVM:       [[T2L_RESUME]]:
// LLVM:         resume { ptr, i32 }
// LLVM:         ret i32

// LLVM:       [[T2L_TERM]]:
// LLVM:         landingpad { ptr, i32 }
// LLVM:                 catch ptr null
// LLVM:         call void @__clang_call_terminate(
// LLVM:         unreachable

// The catch-copy thunk is inlined away; no separate function definition.
// LLVM-NOT: @__clang_cir_catch_copy__ZTS11WithDefault

// --- OGCG ---

// OGCG-LABEL: define {{.*}} i32 @_Z25test_copy_ctor_extra_argsv()
// OGCG:       entry:
// OGCG:         invoke void @_Z8mayThrowv()
// OGCG:                 to label %[[O2_CONT:.*]] unwind label %[[O2_LPAD:.*]]

// OGCG:       [[O2_LPAD]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr @_ZTI11WithDefault

// OGCG:       catch.dispatch:
// OGCG:         %[[O2_TYPEID:.*]] = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTI11WithDefault)
// OGCG:         icmp eq i32 %{{.*}}, %[[O2_TYPEID]]
// OGCG:         br i1 %{{.*}}, label %[[O2_CATCH:.*]], label %[[EH_RESUME:.*]]

// OGCG:       [[O2_CATCH]]:
// OGCG:         %[[O2_ADJ:.*]] = call ptr @__cxa_get_exception_ptr(ptr %{{.*}})
// OGCG:         invoke void @_ZN11WithDefaultC1ERKS_i(ptr {{.*}} %{{.*}}, ptr {{.*}} %[[O2_ADJ]], i32 {{.*}} 42)
// OGCG:                 to label %[[O2_INVOKE_CONT1:.*]] unwind label %[[O2_TERM:.*]]

// OGCG:       [[O2_INVOKE_CONT1]]:
// OGCG:         call ptr @__cxa_begin_catch(
// OGCG:         store i32 0, ptr %{{.*}}
// OGCG:         call void @_ZN11WithDefaultD1Ev(
// OGCG:         call void @__cxa_end_catch()
// OGCG:         br label %[[RETURN:.*]]

// OGCG:       [[TRY_CONT:.*]]:
// OGCG:         store i32 -1, ptr %{{.*}}
// OGCG:         br label %[[RETURN:.*]]

// OGCG:       [[RETURN]]:
// OGCG:         load i32, ptr %{{.*}}
// OGCG:         ret i32

// OGCG:       eh.resume:
// OGCG:         resume { ptr, i32 }

// OGCG:       [[O2_TERM]]:
// OGCG:         landingpad { ptr, i32 }
// OGCG:                 catch ptr null
// OGCG:         call void @__clang_call_terminate(

//===----------------------------------------------------------------------===//
// Module-level checks (runtime helpers declared by the lowering to LLVM IR).
//
// These come last so they aren't partitioned by any per-function LABEL.
//===----------------------------------------------------------------------===//
