# REQUIRES: x86
## Test that a lazy archive named again is not loaded again, but can still
## extract a member.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 foo.s -o foo.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 deplibs.s -o deplibs.o
# RUN: llvm-ar rc foo.a foo.o a.s
# RUN: ld.lld -shared foo.o -o foo.so

## The hidden reference in a.o demotes the SharedSymbol foo to Undefined, so the
## second foo.a extracts foo.o. The unrecognized member is reported once.
# RUN: ld.lld foo.a foo.so a.o foo.a -o out1 2>&1 | FileCheck %s --check-prefix=WARN --implicit-check-not=warning:
# RUN: llvm-readelf -s out1 | FileCheck %s
## The archive is named again by a dependent library.
# RUN: ld.lld foo.a foo.so a.o deplibs.o -o out2
# RUN: llvm-readelf -s out2 | FileCheck %s

## foo.a is not named after a.o, so foo remains undefined.
# RUN: not ld.lld foo.a foo.so foo.a a.o 2>&1 | FileCheck %s --check-prefix=ERR

## Each occurrence is loaded for --whole-archive, --format=binary, and
## --warn-backrefs.
# RUN: not ld.lld a.o foo.a --whole-archive foo.a 2>&1 | FileCheck %s --check-prefix=WHOLE
# RUN: ld.lld a.o foo.a --format=binary foo.a --defsym=x=_binary_foo_a_start
# RUN: ld.lld --warn-backrefs foo.a a.o foo.a 2>&1 | FileCheck %s --check-prefixes=WARN,WARN2 --implicit-check-not=warning:

# WARN:  warning: foo.a: archive member 'a.s' is neither ET_REL nor LLVM bitcode
# WARN2: warning: foo.a: archive member 'a.s' is neither ET_REL nor LLVM bitcode
# CHECK: FUNC LOCAL HIDDEN [[#]] foo
# ERR:   error: undefined hidden symbol: foo
# WHOLE: error: foo.a(a.s): not an ELF file

#--- a.s
.globl _start
.hidden foo
_start:
  call foo

#--- foo.s
.globl foo
.type foo,@function
foo:
  ret

#--- deplibs.s
.section ".deplibs","MS",@llvm_dependent_libraries,1
.asciz "foo.a"
