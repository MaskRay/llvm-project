//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The custom directive parsers and printers in CIRDialect.cpp that the
// generated operations use.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_LIB_CIR_DIALECT_IR_CIROPDEFINITIONS_H
#define CLANG_LIB_CIR_DIALECT_IR_CIROPDEFINITIONS_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/IR/Asm.h"

namespace cir {

cir::ParseResult parseOmittedTerminatorRegion(cir::OpAsmParser &parser,
                                              cir::Region &region);
void printOmittedTerminatorRegion(cir::OpAsmPrinter &printer, cir::ScopeOp &op,
                                  cir::Region &region);

cir::OptionalParseResult
parseGlobalMemorySpace(cir::AsmParser &p,
                       cir::ptr::MemorySpaceAttrInterface &attr);
void printGlobalMemorySpace(cir::AsmPrinter &printer, cir::GlobalOp op,
                            cir::ptr::MemorySpaceAttrInterface attr);

cir::ParseResult parseAssumeBundle(
    cir::OpAsmParser &p, cir::AssumeBundleKind &bundleKind,
    llvm::SmallVector<cir::OpAsmParser::UnresolvedOperand, 4> &bundleArgs,
    llvm::SmallVector<cir::Type, 1> &bundleArgTypes);
void printAssumeBundle(cir::OpAsmPrinter &p, cir::AssumeOp op,
                       cir::AssumeBundleKind kind, cir::OperandRange bundleArgs,
                       cir::TypeRange bundleArgTypes);

cir::ParseResult parseIndirectBrOpSucessors(
    cir::OpAsmParser &parser, cir::Type &flagType,
    llvm::SmallVectorImpl<cir::Block *> &succOperandBlocks,
    llvm::SmallVectorImpl<
        llvm::SmallVector<cir::OpAsmParser::UnresolvedOperand>> &succOperands,
    llvm::SmallVectorImpl<llvm::SmallVector<cir::Type>> &succOperandsTypes);
void printIndirectBrOpSucessors(cir::OpAsmPrinter &p, cir::IndirectBrOp op,
                                cir::Type flagType, cir::SuccessorRange succs,
                                cir::OperandRangeRange succOperands,
                                const cir::TypeRangeRange &succOperandsTypes);

cir::ParseResult parseSwitchFlatOpCases(
    cir::OpAsmParser &parser, cir::Type flagType, cir::ArrayAttr &caseValues,
    llvm::SmallVectorImpl<cir::Block *> &caseDestinations,
    llvm::SmallVectorImpl<
        llvm::SmallVector<cir::OpAsmParser::UnresolvedOperand>> &caseOperands,
    llvm::SmallVectorImpl<llvm::SmallVector<cir::Type>> &caseOperandTypes);
void printSwitchFlatOpCases(cir::OpAsmPrinter &p, cir::SwitchFlatOp op,
                            cir::Type flagType, cir::ArrayAttr caseValues,
                            cir::SuccessorRange caseDestinations,
                            cir::OperandRangeRange caseOperands,
                            const cir::TypeRangeRange &caseOperandTypes);

cir::ParseResult parseComdatName(cir::OpAsmParser &parser,
                                 cir::StringAttr &comdatAttr);
void printComdatName(cir::OpAsmPrinter &p, cir::GlobalOp op,
                     cir::StringAttr comdat);

cir::ParseResult parseGlobalOpTypeAndInitialValue(
    cir::OpAsmParser &parser, cir::TypeAttr &typeAttr,
    cir::Attribute &initialValueAttr, cir::Region &ctorRegion,
    cir::Region &dtorRegion);
void printGlobalOpTypeAndInitialValue(cir::OpAsmPrinter &p, cir::GlobalOp op,
                                      cir::TypeAttr type,
                                      cir::Attribute initAttr,
                                      cir::Region &ctorRegion,
                                      cir::Region &dtorRegion);

cir::ParseResult parseCopyTypes(cir::OpAsmParser &parser, cir::Type &srcType,
                                cir::Type &dstType);
void printCopyTypes(cir::OpAsmPrinter &printer, cir::Operation *,
                    cir::Type srcType, cir::Type dstType);

cir::ParseResult parseTryHandlerRegions(
    cir::OpAsmParser &parser,
    llvm::SmallVectorImpl<std::unique_ptr<cir::Region>> &handlerRegions,
    cir::ArrayAttr &handlerTypes);
void printTryHandlerRegions(cir::OpAsmPrinter &printer, cir::TryOp op,
                            cir::MutableArrayRef<cir::Region> handlerRegions,
                            cir::ArrayAttr handlerTypes);

cir::ParseResult parseEhDispatchDestinations(
    cir::OpAsmParser &parser, cir::ArrayAttr &catchTypes,
    llvm::SmallVectorImpl<cir::Block *> &catchDestinations,
    cir::Block *&defaultDestination, bool &defaultIsCatchAll);
void printEhDispatchDestinations(cir::OpAsmPrinter &p, cir::EhDispatchOp op,
                                 cir::ArrayAttr catchTypes,
                                 cir::SuccessorRange catchDestinations,
                                 cir::Block *defaultDestination,
                                 bool defaultIsCatchAll);

} // namespace cir

#endif // CLANG_LIB_CIR_DIALECT_IR_CIROPDEFINITIONS_H
