// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicDialect.h"

#include "Epic/EpicAttrs.h"
#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"
#include "Epic/Profile.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::epic;

#include "Epic/EpicDialect.cpp.inc"
#include "Epic/EpicEnums.cpp.inc"
#include "Epic/EpicInterfaces.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Epic/EpicTypes.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "Epic/EpicAttrs.cpp.inc"

void mlir::epic::copyEpicAttributes(Operation *from, Operation *to) {
  for (NamedAttribute attr : from->getDiscardableAttrs())
    if (attr.getName().strref().starts_with("epic."))
      to->setAttr(attr.getName(), attr.getValue());
}

Attribute MemorySpaceAttr::parse(AsmParser &parser, Type) {
  StringRef keyword;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess() || parser.parseKeyword(&keyword) || parser.parseGreater())
    return {};
  MLIRContext *ctx = parser.getContext();
  for (MemorySpace fixed : {MemorySpace::slm, MemorySpace::flash})
    if (keyword == fixed.spelling())
      return get(ctx, fixed);
  StringRef unit = keyword;
  if (unit.consume_back(MemorySpace::kLocalSuffix) && !unit.empty())
    return get(ctx, MemorySpace::local(ctx, unit));
  parser.emitError(loc, "expected 'slm', 'flash' or '<unit>_local', got '") << keyword << "'";
  return {};
}

void MemorySpaceAttr::print(AsmPrinter &printer) const { printer << "<" << getValue().spelling() << ">"; }

int64_t WorkerAttr::getMappingId() const { return 0; }
bool WorkerAttr::isLinearMapping() const { return false; }
int64_t WorkerAttr::getRelativeIndex() const { return 0; }

void EpicDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Epic/EpicOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "Epic/EpicTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Epic/EpicAttrs.cpp.inc"
      >();
}

const CsdModel &mlir::epic::csdModel(MLIRContext *ctx) {
  return *ctx->getLoadedDialect<EpicDialect>()->csdModel;
}

const Profile &mlir::epic::lookupProfile(MLIRContext *ctx) {
  static const Profile empty;
  auto *dialect = ctx->getLoadedDialect<EpicDialect>();
  if (dialect && dialect->profile)
    return *dialect->profile;
  return empty;
}
