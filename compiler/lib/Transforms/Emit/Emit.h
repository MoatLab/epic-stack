// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_EMIT_EMIT_H
#define EPIC_LIB_TRANSFORMS_EMIT_EMIT_H

#include "Transforms/ProgramLayout.h"

#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

#include <string>
#include <vector>

namespace mlir::epic {

FailureOr<std::vector<std::string>> emitOnnxGraphs(ModuleOp module, ArrayRef<KernelOp> kernels,
                                                    StringRef directory);

namespace runtime {

inline StringRef paramSpace(SlotOp slot, const CsdModel &model) {
  MemorySpace space = slot.getMemorySpace();
  if (space == MemorySpace::flash)
    return "EPIC_MEMORY_FLASH";
  if (space.isLocal())
    return model.unitSpec(unitOfSpace(model, space)).constantName();
  return "EPIC_MEMORY_SLM";
}

FailureOr<llvm::json::Object> emitHostHandler(const ProgramLayout &layout, raw_ostream &os);

}

}

#endif
