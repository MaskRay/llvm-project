// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM,LLVM-OGCG

// Prefixes:
//   CIR       - CIR dialect output.
//   LLVM      - LLVM IR checks shared by ClangIR and classic codegen.
//   LLVM-CIR  - LLVM IR checks for ClangIR only.
//   LLVM-OGCG - LLVM IR checks for classic codegen only.
//
// NOTE: LLVM-CIR and LLVM-OGCG are separate because the block order and the
// block labels differ. The control flow is the same: a body block and an end
// block, with the barrier in the end block.
//   - Order:  ClangIR prints the end block first, Classic the body first.
//   - Labels: ClangIR uses omp_region.body/end, Classic uses omp_if.then/end.
//             The checks capture them as [[BODY]] and [[END]].

void before(void);
void during(void);
void after(void);

void emit_simple_single() {
  before();
#pragma omp single
  { during(); }
  after();
}

void nowait_single() {
#pragma omp single nowait
  {}
}

void single_with_local_variable(int *ptr) {
#pragma omp single
  {
    int local = *ptr;
    *ptr = local + 1;
  }
}

void single_inside_parallel(void) {
#pragma omp parallel
  {
#pragma omp single
    { during(); }
  }
}

void work(void);
void other_work(void);

void single_only(void) {
#pragma omp single
  work();
}

// LLVM-LABEL:     define {{.*}}void @single_only()
// LLVM:           call i32 @__kmpc_single(
// LLVM:           call void @work()
// LLVM:           call void @__kmpc_end_single(
// LLVM:           call void @__kmpc_barrier(

void nowait_single_only(void) {
#pragma omp single nowait
  work();
}

// LLVM-LABEL:     define {{.*}}void @nowait_single_only()
// LLVM:           call i32 @__kmpc_single(
// LLVM:           call void @work()
// LLVM:           call void @__kmpc_end_single(
// LLVM-NOT:       @__kmpc_barrier

void single_in_parallel_region(void) {
#pragma omp parallel
  {
#pragma omp single
    work();
  }
}

// Flow of execution in the outlined function:
//   - The thread that wins __kmpc_single runs the body block (work, then
//     __kmpc_end_single) and then goes to the end block.
//   - The other threads go straight to the end block.
//   - The end block holds the barrier, so every thread waits there until the
//     body has finished.
// The remaining tests below follow the same flow, with their own extra calls.

// LLVM-LABEL:      define {{.*}}void @single_in_parallel_region()
// LLVM:            call {{.*}}@__kmpc_fork_call{{.*}}(

// LLVM-OGCG-LABEL: define {{.*}}void @single_in_parallel_region.omp_outlined(
// LLVM-OGCG:       call i32 @__kmpc_single(
// LLVM-OGCG:       br i1 %{{.*}}, label %[[BODY:[^,]+]], label %[[END:.+]]
// LLVM-OGCG:       {{^}}[[BODY]]:
// LLVM-OGCG-NEXT:    call void @work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(
// LLVM-OGCG-NEXT:    br label %[[END]]
// LLVM-OGCG:       {{^}}[[END]]:
// LLVM-OGCG-NEXT:    call void @__kmpc_barrier(

void nowait_single_then_other_work_in_parallel(void) {
#pragma omp parallel
  {
#pragma omp single nowait
    work();
    other_work();
  }
}

// LLVM-LABEL:      define {{.*}}void @nowait_single_then_other_work_in_parallel()
// LLVM:            call {{.*}}@__kmpc_fork_call{{.*}}(

// LLVM-OGCG-LABEL: define {{.*}}void @nowait_single_then_other_work_in_parallel.omp_outlined(
// LLVM-OGCG:       call i32 @__kmpc_single(
// LLVM-OGCG:       br i1 %{{.*}}, label %[[BODY:[^,]+]], label %[[END:.+]]
// LLVM-OGCG:       {{^}}[[BODY]]:
// LLVM-OGCG-NEXT:    call void @work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(
// LLVM-OGCG-NEXT:    br label %[[END]]
// LLVM-OGCG:       {{^}}[[END]]:
// LLVM-OGCG-NEXT:    call void @other_work()
// LLVM-OGCG-NOT:   @__kmpc_barrier

void single_in_parallel_with_clauses(int num_threads_value, int condition) {
#pragma omp parallel num_threads(num_threads_value) if (condition)
  {
#pragma omp single
    work();
  }
}

// LLVM-LABEL:      define {{.*}}void @single_in_parallel_with_clauses(
// LLVM:            call void @__kmpc_push_num_threads(
// LLVM:            call {{.*}}@__kmpc_fork_call{{.*}}(

// LLVM-OGCG-LABEL: define {{.*}}void @single_in_parallel_with_clauses.omp_outlined(
// LLVM-OGCG:       call i32 @__kmpc_single(
// LLVM-OGCG:       br i1 %{{.*}}, label %[[BODY:[^,]+]], label %[[END:.+]]
// LLVM-OGCG:       {{^}}[[BODY]]:
// LLVM-OGCG-NEXT:    call void @work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(
// LLVM-OGCG-NEXT:    br label %[[END]]
// LLVM-OGCG:       {{^}}[[END]]:
// LLVM-OGCG-NEXT:    call void @__kmpc_barrier(

void two_singles_around_barrier(void) {
#pragma omp parallel
  {
#pragma omp single
    work();
#pragma omp barrier
#pragma omp single nowait
    other_work();
  }
}

// LLVM-LABEL:      define {{.*}}void @two_singles_around_barrier()
// LLVM:            call {{.*}}@__kmpc_fork_call{{.*}}(

// LLVM-OGCG-LABEL: define {{.*}}void @two_singles_around_barrier.omp_outlined(
// LLVM-OGCG:       call i32 @__kmpc_single(
// LLVM-OGCG:       br i1 %{{.*}}, label %[[BODY:[^,]+]], label %[[END:.+]]
// LLVM-OGCG:       {{^}}[[BODY]]:
// LLVM-OGCG-NEXT:    call void @work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(
// LLVM-OGCG-NEXT:    br label %[[END]]
// LLVM-OGCG:       {{^}}[[END]]:
// LLVM-OGCG-NEXT:    call void @__kmpc_barrier(
// LLVM-OGCG-NEXT:    call void @__kmpc_barrier(
// LLVM-OGCG-NEXT:    call i32 @__kmpc_single(
// LLVM-OGCG-NEXT:    icmp
// LLVM-OGCG-NEXT:    br i1 %{{.*}}, label %[[BODY2:[^,]+]], label %[[END2:.+]]
// LLVM-OGCG:       {{^}}[[BODY2]]:
// LLVM-OGCG-NEXT:    call void @other_work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(

void single_inside_target_parallel(void) {
#pragma omp target parallel
  {
#pragma omp single
    work();
  }
}

// LLVM-LABEL:      define {{.*}}void @single_inside_target_parallel()

// LLVM-OGCG-LABEL: define {{.*}}void @__omp_offloading_{{.*}}_single_inside_target_parallel_l{{[0-9]+}}.omp_outlined(
// LLVM-OGCG:       call i32 @__kmpc_single(
// LLVM-OGCG:       br i1 %{{.*}}, label %[[BODY:[^,]+]], label %[[END:.+]]
// LLVM-OGCG:       {{^}}[[BODY]]:
// LLVM-OGCG-NEXT:    call void @work()
// LLVM-OGCG-NEXT:    call void @__kmpc_end_single(
// LLVM-OGCG-NEXT:    br label %[[END]]
// LLVM-OGCG:       {{^}}[[END]]:
// LLVM-OGCG-NEXT:    call void @__kmpc_barrier(

