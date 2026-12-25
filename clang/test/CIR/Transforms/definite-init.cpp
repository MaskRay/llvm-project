// RUN: %clang_cc1 -triple x86_64-linux-gnu -fcxx-exceptions -fexceptions -fclangir -ftrivial-auto-var-init=pattern -emit-cir %s -o - | FileCheck %s --implicit-check-not=cir.auto_init

// The functions whose name starts with `keep` have a read that may see the
// uninitialized value.
struct S { char c; int i; };
int get();
void use(int);
void out(int *);
struct D { int *p; ~D(); };

int branches(int c) { int x; if (c) x = 1; else x = 2; return x; }
// CHECK: cir.func {{.*}}keepBranch
// CHECK: cir.auto_init pattern
int keepBranch(int c) { int x; if (c) x = 1; return x; }

int loops(int n) {
  int s, r;
  for (s = 0; s < n; ++s) { int t; t = s; use(t); }
  while (1) { r = get(); if (r) break; }
  do { int u; u = get(); if (u) continue; use(u); } while (s++ < n);
  return s + r;
}
// CHECK: cir.func {{.*}}keepLoop
// CHECK: cir.auto_init pattern
int keepLoop(int n) { int x; for (int i = 0; i < n; ++i) x = i; return x; }

int logical(int a) { int x; if (a && (x = get())) return x; return !(a || (x = get())) ? x : 0; }
// CHECK: cir.func {{.*}}keepLogical
// CHECK: cir.auto_init pattern
int keepLogical(int a) { int x; if (a && (x = get())) return 0; return x; }

int switches(int c) {
  int x;
  switch (c) { case 0: x = 1; break; case 1: x = 2; [[fallthrough]]; case 2: x = 3; break; default: return 0; }
  return x;
}
// CHECK: cir.func {{.*}}keepSwitch
// CHECK: cir.auto_init pattern
int keepSwitch(int c) { int x; switch (c) { case 0: x = 1; } return x; }

int fields() { S s; s.i = 1; return s.i; }
// The padding of `s` is copied.
// CHECK: cir.func {{.*}}keepPadding
// CHECK: cir.auto_init pattern {{.*}} : !cir.ptr<!rec_S>
int keepPadding() { S s; s.c = 1; s.i = 2; S t = s; return t.i; }

// A read may go past the member that its address is that of.
struct P { int a, b; };
struct L { long double d; };
// CHECK: cir.func {{.*}}keepNextMember
// CHECK: cir.auto_init pattern
int keepNextMember() { P p; p.a = 1; return (&p.a)[1]; }
// CHECK: cir.func {{.*}}keepWideLoad
// CHECK: cir.auto_init pattern
long keepWideLoad() { P p; p.a = 1; return *(long *)&p.a; }
// CHECK: cir.func {{.*}}keepWideCopy
// CHECK: cir.auto_init pattern
void keepWideCopy(P *q) { P p; p.a = 1; __builtin_memcpy(q, &p.a, sizeof p); }
// CHECK: cir.func {{.*}}keepLongDouble
// CHECK: cir.auto_init pattern {{.*}} : !cir.ptr<!rec_L>
long double keepLongDouble() { L l; l.d = 1; L m = l; return m.d; }

// An indirect goto keeps all of them. That of `p` is also where it is allocated.
// CHECK: cir.func {{.*}}keepAlloca
// CHECK:      %[[P:.*]] = cir.alloca "p"
// CHECK-NEXT: cir.auto_init pattern %[[P]]
// CHECK:      cir.auto_init pattern %[[P]]
// CHECK:      %[[A:.*]] = cir.alloca "bi_alloca"
// CHECK-NEXT: cir.auto_init pattern %[[A]]
int keepAlloca(int n) {
  static void *labels[] = {&&a, &&b};
  goto *labels[n];
a:
  use(0);
b: {
  int *p = (int *)__builtin_alloca(n);
  return *p;
}
}

// CHECK: cir.func {{.*}}keepEscape
// CHECK: cir.auto_init pattern
int keepEscape() { int x; out(&x); return x; }

int handled() { int x; try { x = get(); } catch (...) { return 0; } return x; }
// CHECK: cir.func {{.*}}keepHandler
// CHECK: cir.auto_init pattern
int keepHandler() { int x; try { x = get(); } catch (...) { return x; } return 0; }
// CHECK: cir.func {{.*}}keepCleanup
// CHECK: cir.auto_init pattern
int keepCleanup() { int x; D d{&x}; x = get(); return 0; }

// A jump past a declaration initializes the variable if a read needs it, and
// one in its scope does not.
// CHECK: cir.func {{.*}}keepBypass
// CHECK:       cir.if
// CHECK-NEXT:    cir.auto_init pattern
// CHECK-NEXT:    cir.goto "in"
// CHECK:       cir.goto "end"
int keepBypass(int c) {
  if (c)
    goto in;
  int x;
  x = 3;
  if (get())
    goto end;
in:
  use(0);
end:
  return x;
}

// CHECK: cir.func {{.*}}keepBack
// CHECK:       cir.label "in"
// CHECK:       cir.auto_init pattern
// CHECK-NEXT:  cir.goto "in"
int keepBack(int c) {
  {
    int x;
    x = 1;
  in:
    use(x);
  }
  if (get())
    goto in;
  return 0;
}

int back(int n) {
  int x;
again:
  x = get();
  if (x < n)
    goto again;
  return x;
}
