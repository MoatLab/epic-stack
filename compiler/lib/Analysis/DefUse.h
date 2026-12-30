// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_DEFUSE_H
#define EPIC_LIB_ANALYSIS_DEFUSE_H

#include "Epic/EpicOps.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace epic {

void eraseDeadOps(Operation *root);

bool definedWithin(Value value, Operation *scope);

void visitOperandsDefinedAbove(Operation *op, function_ref<void(OpOperand *)> visit);

Operation *definingOpInBlock(Value value, Block *block);

Operation *laterOf(Operation *a, Operation *b);

Operation *lastDefInBlock(ValueRange values, Block *block);

class Rematerialization {
public:
  bool canClone(Value value);
  bool canClone(Operation *op);

private:
  bool check(Operation *op);
  DenseMap<Operation *, bool> decisions;
};

bool overwritesInit(OpOperand &use);

bool isEffectFreeLeafOp(Operation *op);

bool hasPrecedingAssert(Operation *op);
bool alwaysExecutesIn(Operation *op, Block *scope);

SmallVector<LoopLikeOpInterface> loopsWithin(Operation *op, Operation *scope);

Operation *outermostInvariantLoop(Operation *op, ValueRange invariantValues);

}
}

#endif
