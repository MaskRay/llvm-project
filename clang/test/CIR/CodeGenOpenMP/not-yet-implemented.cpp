// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fclangir %s -verify -emit-cir -o -

typedef enum omp_allocator_handle_t {
  omp_null_allocator, omp_default_mem_alloc, omp_large_cap_mem_alloc, omp_const_mem_alloc, omp_high_bw_mem_alloc, omp_low_lat_mem_alloc, omp_cgroup_mem_alloc, omp_pteam_mem_alloc, omp_thread_mem_alloc, KMP_ALLOCATOR_MAX_HANDLE = __UINTPTR_MAX__
} omp_allocator_handle_t;
void use(int);

void f() {
  int x, y;
  // expected-error@+1 {{emitDecl: OMPAllocate}}
#pragma omp allocate(x)
  // expected-error@+1 {{OpenMP clause allocate}}
#pragma omp parallel private(y) allocate(y)
  use(0);
  // expected-error@+1 {{OpenMP clause uses_allocators}}
#pragma omp target uses_allocators(omp_default_mem_alloc)
  use(0);
}
