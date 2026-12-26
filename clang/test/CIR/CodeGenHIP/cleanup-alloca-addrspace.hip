// RUN: %clang_cc1 -triple amdgpu7.00-amd-amdhsa -x hip -fclangir -fcuda-is-device -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

// RUN: %clang_cc1 -triple amdgpu7.00-amd-amdhsa -x hip -fclangir -fcuda-is-device -O1 -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVMOPT

// Check that allocas in a function with cleanups have the correct address
// space. This is important for address-space aware targets
// like amdgpu.

// LLVM-LABEL: define {{.*}} void @_Z1fv(ptr {{.*}}sret(%struct.S)
// LLVM:         alloca i8, align 1, addrspace(5)

// LLVM-LABEL: define {{.*}} @_ZN1SD1Ev
// LLVM:         alloca ptr, align 8, addrspace(5)

// LLVM-LABEL: define {{.*}} @_ZN1SD2Ev
// LLVM:         alloca ptr, align 8, addrspace(5)

// Everything is optimized away but make sure verifiers agree with the lowering.
// LLVMOPT-LABEL: define {{.*}} i32 @_Z2f1i(i32 noundef returned %0)
// LLVMOPT-NEXT:     ret i32 %0

struct S {
  __attribute__((device)) ~S() {}
};

__attribute__((device)) S f() {
  S s;
  return s;
}

struct S1 { int x; };
__attribute__((device)) S1 f1(int a) {
  const int c = a;
  return {c};
}
