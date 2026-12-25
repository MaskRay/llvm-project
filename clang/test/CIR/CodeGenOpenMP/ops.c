// RUN: %clang_cc1 -triple x86_64-linux-gnu -fopenmp -fclangir -emit-cir %s -o - | FileCheck %s

// The operations that the constructs become.
void use(int);

// CHECK-LABEL: cir.func {{.*}}@parallel(
// CHECK:         cir.omp.parallel if(%{{.*}}) num_threads(%{{.*}}) proc_bind(close) {
// CHECK:           cir.call @use
// CHECK-NEXT:      cir.yield
void parallel(int n, int c) {
#pragma omp parallel num_threads(n) if(c) proc_bind(close)
  use(0);
}

// CHECK-LABEL: cir.func {{.*}}@sync(
// CHECK:         cir.omp.critical "name" hint(2) {
// CHECK:         cir.omp.master {
// CHECK:         cir.omp.masked filter(%{{.*}}) {
// CHECK:         cir.omp.single {
// CHECK:         cir.omp.barrier explicit
// CHECK:         cir.omp.taskwait
// CHECK:         cir.omp.taskyield
// CHECK:         cir.omp.flush
// CHECK:         cir.omp.taskgroup {
void sync(int *p) {
#pragma omp critical(name) hint(2)
  use(1);
#pragma omp master
  use(2);
#pragma omp masked filter(3)
  use(3);
#pragma omp single nowait
  use(4);
#pragma omp barrier
#pragma omp taskwait
#pragma omp taskyield
#pragma omp flush
#pragma omp taskgroup
  use(5);
}

// CHECK-LABEL: cir.func {{.*}}@loops(
// CHECK:         cir.omp.loop for(%{{.*}} : !u32i) schedule(dynamic) chunk(%{{.*}} : !u32i) nonmonotonic {
// CHECK-NOT:     cir.omp.barrier
// CHECK:         cir.omp.loop simd(%{{.*}} : !u32i) safelen(8) {
// CHECK:         cir.omp.loop for(%{{.*}} : !u32i) ordered {
// CHECK:           cir.omp.ordered {
// CHECK:         cir.omp.barrier for
void loops(int n) {
#pragma omp for schedule(nonmonotonic : dynamic, 4) nowait
  for (int i = 0; i < n; ++i)
    use(i);
#pragma omp simd safelen(8)
  for (int i = 0; i < 10; ++i)
    use(i);
#pragma omp for ordered
  for (int i = 0; i < 10; ++i)
#pragma omp ordered
    use(i);
}

// CHECK-LABEL: cir.func {{.*}}@teams(
// CHECK:         cir.omp.teams num_teams(%{{.*}}) thread_limit(%{{.*}}) {
// CHECK:           cir.omp.loop distribute(%{{.*}} : !u32i) {
void teams(int n) {
#pragma omp teams distribute num_teams(n) thread_limit(4)
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: cir.func {{.*}}@tasks(
// CHECK:         cir.omp.task untied depend(%{{.*}}, %{{.*}}) {
// CHECK:         cir.call @cond(
// CHECK-NOT:     cir.call @cond(
// CHECK:         cir.omp.taskgroup {
// CHECK:           cir.omp.task if(%{{.*}}) {
int cond(void);
void tasks(int n) {
  int x = 0;
#pragma omp task firstprivate(n) depend(out : x) untied
  use(n);
#pragma omp taskloop grainsize(2) if (cond())
  for (int i = 0; i < n; ++i)
    use(i);
}

// CHECK-LABEL: cir.func {{.*}}@reduction(
// CHECK:         cir.omp.parallel {
// CHECK:           %[[PRIV:.*]] = cir.alloca "sum"
// CHECK:           cir.omp.reduce @reduction.omp.combine({{.*}}) count(1)
// CHECK-LABEL: cir.func {{.*}}internal @reduction.omp.combine(
int reduction(int n) {
  int sum = 0;
#pragma omp parallel reduction(+ : sum)
  sum += n;
  return sum;
}

// CHECK-LABEL: cir.func {{.*}}@cancel(
// CHECK:           cir.omp.cancel parallel : !cir.bool
// CHECK:           cir.omp.cancel point parallel : !cir.bool
void cancel(int n) {
#pragma omp parallel
  {
#pragma omp cancel parallel if(n)
#pragma omp cancellation point parallel
  }
}

// The default order is only for constructs without one.
// CHECK-LABEL: cir.func {{.*}}@atomics(
// CHECK:         cir.atomic.fetch add seq_cst
// CHECK:         cir.atomic.fetch add acq_rel
#pragma omp requires atomic_default_mem_order(acq_rel)
int atomics(int *x, int v) {
#pragma omp atomic seq_cst
  *x += v;
#pragma omp atomic capture
  v = (*x)++;
  return v;
}
