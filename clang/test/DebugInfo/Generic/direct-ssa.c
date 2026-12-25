// RUN: %clang_cc1 -triple x86_64-linux-gnu -fdirect-ssa -debug-info-kind=standalone -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: @f(
// CHECK:         #dbg_value(i32 %n, [[N:![0-9]+]], !DIExpression(), [[LOC:![0-9]+]])
// CHECK:         #dbg_value(i32 0, [[S:![0-9]+]], !DIExpression(),
// CHECK:       while.cond:
// CHECK-NEXT:    [[SPHI:%.*]] = phi i32
// CHECK-NEXT:    [[NPHI:%.*]] = phi i32
// CHECK-DAG:     #dbg_value(i32 [[SPHI]], [[S]], !DIExpression(),
// CHECK-DAG:     #dbg_value(i32 [[NPHI]], [[N]], !DIExpression(),

// A bool is narrower than its variable.
// CHECK:         #dbg_value(i1 {{.*}}, [[B:![0-9]+]], !DIExpression(DW_OP_LLVM_convert, 1, DW_ATE_unsigned, DW_OP_LLVM_convert, 8, DW_ATE_unsigned, DW_OP_stack_value),

// CHECK-DAG:   [[N]] = !DILocalVariable(name: "n", arg: 1,
// CHECK-DAG:   [[S]] = !DILocalVariable(name: "s",
// CHECK-DAG:   [[B]] = !DILocalVariable(name: "b",
// CHECK-DAG:   [[LOC]] = !DILocation(line: 0,
int f(int n) {
  int s = 0;
  while (n--)
    s += n;
  _Bool b = s > 4;
  return b;
}
