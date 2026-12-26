//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_CIR_CODEGEN_CIRGENOPENMPTARGET_H
#define LLVM_CLANG_LIB_CIR_CODEGEN_CIRGENOPENMPTARGET_H

#include "CIRGenFunction.h"

#include "llvm/Frontend/OpenMP/OMPConstants.h"

namespace clang::CIRGen {

using MapFlags = llvm::omp::OpenMPOffloadMappingFlags;

// The operands of an op that maps data.
struct OMPMaps {
  SmallVector<cir::Value> bases, pointers, sizes;
  // Combinations of MapFlags.
  SmallVector<int64_t> types;
  // The symbol of the mapper of each entry, or a UnitAttr.
  SmallVector<cir::Attribute> mappers;
  cir::ArrayAttr getMappers(cir::OpBuilder &builder) const {
    return llvm::any_of(
               mappers,
               [](cir::Attribute a) { return cir::isa<cir::SymbolRefAttr>(a); })
               ? builder.getArrayAttr(mappers)
               : cir::ArrayAttr();
  }
  // The entries for what a pointer points to.
  SmallVector<int64_t> attached;
  // The variables of use_device_ptr and use_device_addr, each with the entry
  // that finds its device address.
  struct DeviceVar {
    const VarDecl *vd;
    unsigned entry;
    bool isPointer;
  };
  SmallVector<DeviceVar> deviceVars;
};

// The maps of a target region, whose variables `cgf` has.
OMPMaps emitOMPKernelMaps(CIRGenFunction &cgf,
                          const OMPExecutableDirective &dir);
// The maps of a directive that only manages data.
OMPMaps emitOMPDataMaps(CIRGenFunction &cgf, const OMPExecutableDirective &dir);

// The type that a section of `base` is taken of, an array or a pointer.
QualType getOMPSectionBaseType(const Expr *base);
// As above, and emits the sizes in the type, which can be those of a shaping
// expression.
QualType emitOMPSectionBaseType(CIRGenFunction &cgf, const Expr *base);

// Return what the sections and subscripts of `e` apply to.
const Expr *getOMPSectionBase(const Expr *e);

// The construct that is all of the region of a `target`, or null.
const OMPExecutableDirective *
getOMPNestedDirective(const OMPExecutableDirective &target);

// Emits the body of a target region in its kernel. `args` has the addresses of
// the arguments, which correspond to the captures.
void emitOMPKernelBody(CIRGenFunction &cgf, const OMPExecutableDirective &dir,
                       ArrayRef<Address> args);

} // namespace clang::CIRGen

#endif // LLVM_CLANG_LIB_CIR_CODEGEN_CIRGENOPENMPTARGET_H
