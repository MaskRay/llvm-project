// Test that -save-temps with -fclangir emits a .cir intermediate file.

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm \
// RUN:   -save-temps=obj -o %t.ll %s

// Check that the .cir file was created and contains CIR dialect ops
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR

// CIR: cir.func
// CIR: cir.return

int foo(int x) {
  return x + 1;
}
