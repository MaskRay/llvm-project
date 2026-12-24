// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s

// CHECK: @failed = {{(dso_local )?}}global ptr inttoptr (i32 -1 to ptr)
void *failed = (void *)-1;
// CHECK: @reg = {{(dso_local )?}}global ptr inttoptr (i32 -536870912 to ptr)
volatile unsigned *reg = (unsigned *)0xe0000000;
