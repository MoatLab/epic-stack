// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_OUTPUTFILE_H
#define EPIC_LIB_TRANSFORMS_OUTPUTFILE_H

#include "mlir/IR/Operation.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/ToolOutputFile.h"

namespace mlir::epic {

inline FailureOr<std::unique_ptr<llvm::ToolOutputFile>> openOutput(Operation *op, StringRef path) {
  if (path.empty())
    return std::unique_ptr<llvm::ToolOutputFile>();
  std::string error;
  auto file = openOutputFile(path, &error);
  if (!file)
    return op->emitError("cannot write '") << path << "': " << error;
  return std::move(file);
}

}

#endif
