// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=OGCG,LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -O2 -disable-llvm-passes -emit-llvm %s -o %t-cir-O2.ll
// RUN: FileCheck --input-file=%t-cir-O2.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -O2 -disable-llvm-passes -emit-llvm %s -o %t-O2.ll
// RUN: FileCheck --input-file=%t-O2.ll %s --check-prefixes=OGCG,LLVM

// C++-specific cases (lambdas, references, templates) are in critical.cpp.

void work(void);
void work2(void);

void unnamed(void) {
#pragma omp critical
  work();
}

void named(void) {
#pragma omp critical(mylock)
  work();
}

void named_hint(void) {
#pragma omp critical(fast) hint(2)
  work();
}

// The same name in another function reuses the one declaration.
void named_again(void) {
#pragma omp critical(mylock)
  work2();
}

void no_braces(int *p) {
#pragma omp critical(mylock)
  *p += 1;
}

void local_var(int *p) {
#pragma omp critical
  {
    int tmp = *p;
    *p = tmp + 1;
  }
}

void in_parallel(int *p) {
#pragma omp parallel
  {
#pragma omp critical(mylock)
    { *p += 1; }
  }
}

void nested(void) {
#pragma omp critical(outer)
  {
    work();
#pragma omp critical(inner)
    work2();
  }
}

// Combinations with other directives.

void parallel_no_braces(void) {
#pragma omp parallel
#pragma omp critical
  work();
}

void parallel_clauses(int n, int cond) {
#pragma omp parallel num_threads(n) if(cond)
  {
#pragma omp critical(mylock)
    work();
  }
}

void barrier_between(void) {
#pragma omp parallel
  {
#pragma omp critical
    work();
#pragma omp barrier
#pragma omp critical(mylock)
    work2();
  }
}

void parallel_in_critical(void) {
#pragma omp critical(outer)
  {
#pragma omp parallel
    work();
  }
}

// Each name is declared once, at the start of the module.

// The lock variables are shared by every critical section of the same name.
// LLVM-DAG: @[[UNNAMED:.gomp_critical_user_.var]] = {{.*}}global [8 x i32] zeroinitializer
// LLVM-DAG: @[[MYLOCK:.gomp_critical_user_mylock.var]] = {{.*}}global [8 x i32] zeroinitializer
// LLVM-DAG: @[[FAST:.gomp_critical_user_fast.var]] = {{.*}}global [8 x i32] zeroinitializer
// LLVM-DAG: @[[OUTER:.gomp_critical_user_outer.var]] = {{.*}}global [8 x i32] zeroinitializer
// LLVM-DAG: @[[INNER:.gomp_critical_user_inner.var]] = {{.*}}global [8 x i32] zeroinitializer

// Prefixes: LLVM is checked on both outputs, LLVM-CIR only on the output from
// ClangIR and OGCG only on the output from classic codegen. They differ in two
// ways. A named critical section without a hint calls __kmpc_critical_with_hint
// with a hint of 0 in ClangIR, but __kmpc_critical in classic codegen. And the
// outlined parallel functions are named ..omp_par in ClangIR and .omp_outlined
// in classic codegen.

// LLVM-LABEL: define {{.*}}void @unnamed()
// LLVM:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])

// LLVM-LABEL: define {{.*}}void @named()
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// LLVM-LABEL: define {{.*}}void @named_hint()
// LLVM:         call void @__kmpc_critical_with_hint({{.*}}, i32 {{.*}}, ptr @[[FAST]], i32 2)
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[FAST]])

// LLVM-LABEL: define {{.*}}void @named_again()
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @work2()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// LLVM-LABEL: define {{.*}}void @no_braces(
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// LLVM-LABEL: define {{.*}}void @local_var(
// LLVM:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])

// LLVM-LABEL: define {{.*}}void @in_parallel(
// LLVM:         call {{.*}}@__kmpc_fork_call(
// OGCG-LABEL:     define {{.*}}void @in_parallel.omp_outlined(
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// LLVM-LABEL: define {{.*}}void @nested()
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[OUTER]])
// LLVM:         call void @work()
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[INNER]])
// LLVM:         call void @work2()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[INNER]])
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[OUTER]])

// LLVM-LABEL: define {{.*}}void @parallel_no_braces()
// LLVM:         call {{.*}}@__kmpc_fork_call(
// OGCG-LABEL:     define {{.*}}void @parallel_no_braces.omp_outlined(
// LLVM:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])

// LLVM-LABEL: define {{.*}}void @parallel_clauses(
// OGCG:         call {{.*}}@__kmpc_fork_call(
// OGCG-LABEL:     define {{.*}}void @parallel_clauses.omp_outlined(
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// LLVM-LABEL: define {{.*}}void @barrier_between()
// LLVM:         call {{.*}}@__kmpc_fork_call(
// OGCG-LABEL:     define {{.*}}void @barrier_between.omp_outlined(
// LLVM:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])
// LLVM:         call void @work()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[UNNAMED]])
// LLVM:         call void @__kmpc_barrier(
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])
// LLVM:         call void @work2()
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[MYLOCK]])

// The parallel region runs while the calling thread holds the lock.
// LLVM-LABEL: define {{.*}}void @parallel_in_critical()
// OGCG:         call void @__kmpc_critical({{.*}}, i32 {{.*}}, ptr @[[OUTER]])
// LLVM:         call {{.*}}@__kmpc_fork_call(
// LLVM:         call void @__kmpc_end_critical({{.*}}, i32 {{.*}}, ptr @[[OUTER]])
// OGCG-LABEL:     define {{.*}}void @parallel_in_critical.omp_outlined(
// LLVM:         call void @work()
