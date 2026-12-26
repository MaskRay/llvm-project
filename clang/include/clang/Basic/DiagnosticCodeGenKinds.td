//==--- DiagnosticCodeGenKinds.td - codegen diagnostics -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Diagnostics emitted while lowering the AST to code. This component is shared
// between the LLVM IR code generator (clang/lib/CodeGen) and the ClangIR (CIR)
// pipeline (clang/lib/CIR). Existing LLVM IR codegen diagnostics still live in
// DiagnosticFrontendKinds.td and can migrate here incrementally.
//
//===----------------------------------------------------------------------===//

let Component = "CodeGen" in {

// ClangIR (CIR) diagnostics.

def err_cir_to_cir_transform_failed : Error<
    "CIR-to-CIR transformation failed">, DefaultFatal;

def err_cir_bc_write_failed : Error<
    "could not write ClangIR bytecode to output stream">, DefaultFatal;

def err_cir_verification_failed_pre_passes : Error<
    "CIR module verification error before running CIR-to-CIR passes">,
    DefaultFatal;

def err_cir_to_llvm_lowering_failed : Error<
    "lowering ClangIR to LLVM IR failed">, DefaultFatal;

// Diagnostics of the CIR passes and verifier, relayed through the
// clang::DiagnosticsEngine.
def err_cir_diagnostic    : Error<"%0">;
def warn_cir_diagnostic   : Warning<"%0">, InGroup<ClangIR>;
def remark_cir_diagnostic : Remark<"%0">, InGroup<RemarkClangIR>;
def note_cir_diagnostic   : Note<"%0">;

}
