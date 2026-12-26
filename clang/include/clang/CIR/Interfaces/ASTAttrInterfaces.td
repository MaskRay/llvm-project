//===- ASTAttrInterfaces.td - CIR AST Interface Definitions -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_INTERFACES_ASTATTRINTERFACES_TD
#define CLANG_CIR_INTERFACES_ASTATTRINTERFACES_TD

include "clang/CIR/IR/Base.td"

let cppNamespace = "::cir" in {
  def ASTVarDeclInterface : AttrInterface<"ASTVarDeclInterface"> {
    let methods = [
      InterfaceMethod<"", "const clang::VarDecl *", "getAst">,
      InterfaceMethod<"", "bool", "isLocalVarDecl", (ins), [{}],
                      /*defaultImplementation=*/[{
        return $_attr.getAst()->isLocalVarDecl();
      }]>,
      InterfaceMethod<"", "clang::VarDecl::TLSKind", "getTLSKind",
                      (ins), [{}],
                      /*defaultImplementation=*/[{
        return $_attr.getAst()->getTLSKind();
      }]>,
      InterfaceMethod<"", "bool", "isInline", (ins), [{}],
                      /*defaultImplementation=*/[{
        return $_attr.getAst()->isInline();
      }]>,
      InterfaceMethod<"", "clang::TemplateSpecializationKind",
                      "getTemplateSpecializationKind", (ins), [{}],
                      /*defaultImplementation=*/[{
        return $_attr.getAst()->getTemplateSpecializationKind();
      }]>
    ];
  }
} // namespace cir

#endif // CLANG_CIR_INTERFACES_ASTATTRINTERFACES_TD
