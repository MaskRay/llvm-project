// RUN: %clang_cc1 -triple x86_64-linux-gnu -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-linux-gnu -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-llvm-bc %s -o %t.bc
// RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-linux-gnu -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -aux-triple x86_64-linux-gnu -fopenmp -fopenmp-is-target-device -fopenmp-host-ir-file-path %t.bc -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -aux-triple x86_64-linux-gnu -fopenmp -fopenmp-is-target-device -fopenmp-host-ir-file-path %t.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE

struct S {
  int a, b;
  int *p;
};
#pragma omp declare mapper(S s) map(s.a, s.p[0 : s.a])

#pragma omp declare target
int global;
#pragma omp end declare target
int linked;
#pragma omp declare target link(linked)

// The host initializes a pointer for a variable in the clause link.
// LLVM-DAG: @linked_decl_tgt_ref_ptr = weak global ptr @linked
// LLVM-DAG: @.offloading.entry.linked_decl_tgt_ref_ptr = weak constant {{.*}} i32 1, ptr @linked_decl_tgt_ref_ptr
// LLVM-DAG: @.offloading.entry.global = weak constant {{.*}} i32 0, ptr @global

// The members of `s` have an entry that spans them.
// LLVM-DAG: constant [6 x i64] [i64 35, i64 35, i64 16384, i64 800, i64 531, i64 288]
// LLVM-DAG: constant [4 x i64] [i64 32, i64 281474976710657, i64 281474976710657, i64 288]
// CIR-LABEL: cir.func {{.*}}@_Z6regioniPiR1S(
// CIR:         cir.omp.target @[[K1:__omp_offloading_.*_Z6regioniPiR1S_l[0-9]+]] if(%{{.*}}) num_teams(%{{.*}}) num_threads(%{{.*}}) map(
// CIR:         cir.omp.task {
// CIR-NEXT:      cir.omp.target @[[K2:__omp_offloading_.*_Z6regioniPiR1S_l[0-9]+]] nowait map(
// CIR:       cir.func {{.*}}internal private @[[K1]](
// CIR:         cir.omp.teams num_teams(%{{.*}}) thread_limit(%{{.*}}) {
// CIR:       cir.func {{.*}}internal private @[[K2]](

// DEVICE-DAG: @__omp_rtl_debug_kind = weak_odr hidden addrspace(1) constant i32 0
// DEVICE-DAG: @linked_decl_tgt_ref_ptr = weak {{.*}}global ptr null
// DEVICE-DAG: _Z6regioniPiR1S_l{{[0-9]+}}_kernel_environment = {{.*}} { i8 1, i8 1, i8 1, i32 1, i32 0, i32 4, i32 4,
// DEVICE:     define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_Z6regioniPiR1S_l
// DEVICE:       call i32 @__kmpc_target_init(
// DEVICE:       call void @__kmpc_target_deinit()
int region(int n, int *p, S &s) {
  int r = 0;
#pragma omp target teams num_teams(4) thread_limit(n) map(tofrom : r, p[0 : n]) if (n > 1)
  r = p[0] + global + linked;
#pragma omp target map(to : s.a, s.b) nowait
  s.a = s.b;
  return r;
}

// `present` applies to the start of the region. The stride makes the update
// non-contiguous, with an entry for its three dimensions.
// LLVM-DAG: constant [2 x i64] [i64 1, i64 16384]
// LLVM-DAG: constant [1 x i64] [i64 4160]
// LLVM-DAG: constant [1 x i64] [i64 64]
// LLVM-DAG: constant [1 x i64] [i64 3]
// LLVM-DAG: constant [1 x i64] [i64 17592186044418]
// LLVM-LABEL: define {{.*}}void @_Z4dataP1SRA10_A10_ii(
// LLVM:         call void @__tgt_target_data_begin_mapper({{.*}}, ptr %.offload_mappers{{[0-9]*}})
// CIR-LABEL: cir.func {{.*}}@_Z4dataP1SRA10_A10_ii(
// CIR:         cir.omp.target_data begin map({{.*}}) mappers [@".omp_mapper._ZTS1S.default", unit]
// CIR:         cir.omp.target_data begin map({{.*}}) : !cir.ptr<!void>
// CIR:         cir.omp.target_data end map({{.*}}) : !cir.ptr<!void>
// CIR:         cir.omp.target_data update map(
// CIR:       cir.func internal @".omp_mapper._ZTS1S.default"(
// CIR:         cir.omp.mapper map({{.*}} array<i64: 3, 3, 16384>) attached array<i64: 1>
void data(S *s, int (&a)[10][10], int n) {
#pragma omp target enter data map(to : s[0 : n])
#pragma omp target data map(present, alloc : a) use_device_addr(a)
  a[0][0] = 1;
#pragma omp target update from(a[0 : n : 2][1 : 3])
}

// The runtime of a GPU does not have the last iteration.
// DEVICE:     define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_Z4lastPiii_l
int last(int *p, int n, int m) {
  int x;
#pragma omp target parallel for lastprivate(x) map(from : x)
  for (int i = 0; i < n; ++i)
    x = i;
// LLVM:       call void @__tgt_target_data_update_mapper(
#pragma omp target update to((([n][m])p)[0 : n][1])
  return x;
}

// The entry of `s` has gaps for the members with their own ones.
// CIR-LABEL: cir.func {{.*}}@_Z7overlap1S(
// CIR:         cir.omp.target @{{.*}} map({{.*}} array<i64: 32, 281474976710659, 281474976710657, 288>)
void overlap(S s) {
#pragma omp target map(tofrom: s) map(to: s.a)
  ++s.a;
}

// The host emits the two variants of the constructor, and the device a kernel for
// each.
// DEVICE:     define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_ZN1CC1Ev_l[[#C:]](
// DEVICE:     define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_ZN1CC1Ev_l[[#C]]_1(
// DEVICE-NOT: _ZN1CC1Ev_l[[#C]]_2(
struct V {};
struct C : virtual V {
  int a;
  C() {
#pragma omp target map(tofrom : a)
    ++a;
  }
};
C c1, c2;
struct D : C {} d;

// LLVM:      define internal void @.omp_mapper._ZTS1S.default(
// LLVM:        call void @__tgt_push_mapper_component(

// OpenMPOpt runs on modules with these flags.
// DEVICE: attributes #{{.*}} noinline {{.*}}optnone {{.*}}"kernel"
// LLVM: !{i32 7, !"openmp", i32 51}
// DEVICE-DAG: !{i32 7, !"openmp", i32 51}
// DEVICE-DAG: !{i32 7, !"openmp-device", i32 51}
