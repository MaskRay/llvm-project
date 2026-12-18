# REQUIRES: x86
## .eh_frame refers to LSDAs via section symbols. When ICF folds an LSDA's
## section, the FDE's LSDA pointer refers to the kept section.

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o
# RUN: ld.lld --icf=all %t.o -o %t --print-icf-sections | FileCheck %s --check-prefix=ICF
# RUN: llvm-dwarfdump --eh-frame %t | FileCheck %s

# ICF:      selected section {{.*}}.o:(.gcc_except_table.e)
# ICF-NEXT:   removing identical section {{.*}}.o:(.gcc_except_table.f)

# CHECK:      FDE cie=
# CHECK:        LSDA Address: [[LSDA:[0-9a-f]+]]
# CHECK:      FDE cie=
# CHECK:        LSDA Address: [[LSDA]]{{$}}

.globl _start, f
.section .text.e,"ax",@progbits
_start:
  .cfi_startproc
  .cfi_lsda 27, .Le
  nop
  ret
  .cfi_endproc

.section .text.f,"ax",@progbits
f:
  .cfi_startproc
  .cfi_lsda 27, .Lf
  ret
  .cfi_endproc

.section .gcc_except_table.e,"a",@progbits
.Le:
  .byte 0xff
.section .gcc_except_table.f,"a",@progbits
.Lf:
  .byte 0xff

.addrsig
