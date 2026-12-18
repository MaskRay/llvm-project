// REQUIRES: aarch64
/// The patcher uses the section symbol of each input section in an executable
/// output section, including a non-executable one placed there by a linker
/// script, and adds no synthetic local symbol.

// RUN: llvm-mc -filetype=obj -triple=aarch64 %s -o %t.o
// RUN: echo 'SECTIONS { .text : { *(.text) *(.rodata) } }' > %t.lds
// RUN: ld.lld --fix-cortex-a53-843419 -T %t.lds %t.o -o %t
// RUN: llvm-readelf -s %t | FileCheck %s

// CHECK:     Symbol table '.symtab'
// CHECK-NOT: DEFAULT {{ *[0-9]+ *$}}

.globl _start
_start:
  adrp x0, .Ld
  add x0, x0, :lo12:.Ld
  ret

.Lt:

.section .rodata,"a"
.Ld:
  .quad .Lt
