// REQUIRES: bpf-registered-target
// RUN: %clang_cc1 -triple bpf -fclangir -clear-ast-before-backend -emit-obj -verify %s -o /dev/null

// The location of a function is known after the AST is freed.
void use(char *);
void f(void) { // expected-error {{BPF stack limit is exceeded}}
  char buf[600000];
  use(buf);
}
