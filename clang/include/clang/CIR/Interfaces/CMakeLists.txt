clang_tablegen(CIROpInterfaces.inc -gen-cir-op-interfaces
  SOURCE ../Dialect/IR/CIROps.td
  TARGET ClangCIROpInterfaces)
clang_tablegen(CIRTypeInterfaces.inc -gen-cir-type-interfaces
  SOURCE ../Dialect/IR/CIROps.td
  TARGET ClangCIRTypeInterfaces)
