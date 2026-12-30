// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "DefUse.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::epic;

void mlir::epic::eraseDeadOps(Operation *root) {
  IRRewriter rewriter(root->getContext());
  for (Region &region : root->getRegions())
    eliminateTriviallyDeadOps(rewriter, region);
}

bool mlir::epic::definedWithin(Value value, Operation *scope) {
  return scope->isAncestor(value.getParentRegion()->getParentOp());
}

void mlir::epic::visitOperandsDefinedAbove(Operation *op, function_ref<void(OpOperand *)> visit) {
  visitUsedValuesDefinedAbove(op->getRegions(), visit);
  for (OpOperand &operand : op->getOpOperands())
    visit(&operand);
}

Operation *mlir::epic::definingOpInBlock(Value value, Block *block) {
  Operation *def = value.getDefiningOp();
  return def && def->getBlock() == block ? def : nullptr;
}

Operation *mlir::epic::laterOf(Operation *a, Operation *b) {
  return !a || (b && a->isBeforeInBlock(b)) ? b : a;
}

Operation *mlir::epic::lastDefInBlock(ValueRange values, Block *block) {
  Operation *last = nullptr;
  for (Value value : values)
    last = laterOf(last, definingOpInBlock(value, block));
  return last;
}

static bool isArgOutsideSlm(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && entryFuncOf(arg) && !inSlm(v);
}

bool Rematerialization::canClone(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return entryFuncOf(arg) && !isa<ShapedType>(arg.getType());
  return canClone(value.getDefiningOp());
}

bool Rematerialization::canClone(Operation *op) {
  if (auto it = decisions.find(op); it != decisions.end())
    return it->second;
  bool result = check(op);
  decisions.try_emplace(op, result);
  return result;
}

bool Rematerialization::check(Operation *op) {
  if (!op->getNumResults() || !isEffectFreeLeafOp(op))
    return false;
  if (!op->getNumOperands())
    return true;
  if (auto dim = dyn_cast<tensor::DimOp>(op))
    if (auto arg = dyn_cast<BlockArgument>(dim.getSource()))
      return entryFuncOf(arg) && canClone(dim.getIndex());

  bool outsideSlm = llvm::all_of(op->getResults(), [](Value result) {
    return !inSlm(result);
  });
  if (!outsideSlm && llvm::any_of(op->getResultTypes(), llvm::IsaPred<ShapedType>))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    return (outsideSlm && isArgOutsideSlm(operand)) || canClone(operand);
  });
}

bool mlir::epic::overwritesInit(OpOperand &use) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
  if (!dps || !dps.isDpsInit(&use))
    return false;
  bufferization::BufferizationOptions options;
  return !bufferization::AnalysisState(options).bufferizesToMemoryRead(use);
}

bool mlir::epic::isEffectFreeLeafOp(Operation *op) {
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

bool mlir::epic::hasPrecedingAssert(Operation *op) {
  return std::any_of(op->getBlock()->begin(), op->getIterator(), llvm::IsaPred<cf::AssertOp>);
}

bool mlir::epic::alwaysExecutesIn(Operation *op, Block *scope) {
  for (; op->getBlock() != scope; op = op->getParentOp()) {
    if (hasPrecedingAssert(op))
      return false;
    Operation *parent = op->getParentOp();
    if (auto task = dyn_cast<TaskOp>(parent))
      return !task.getCondSlotAttr();
    auto loop = dyn_cast<LoopLikeOpInterface>(parent);
    if (!loop)
      return false;
    auto trips = loop.getStaticTripCount();
    if (!trips || trips->isZero())
      return false;
  }
  return true;
}

SmallVector<LoopLikeOpInterface> mlir::epic::loopsWithin(Operation *op, Operation *scope) {
  SmallVector<LoopLikeOpInterface> loops;
  for (Operation *at = op->getParentOp(); at != scope; at = at->getParentOp())
    if (auto loop = dyn_cast<LoopLikeOpInterface>(at))
      loops.push_back(loop);
  return loops;
}

Operation *mlir::epic::outermostInvariantLoop(Operation *op, ValueRange invariantValues) {
  Operation *outermost = nullptr;
  for (Operation *loop = op->getParentOp(); isa_and_nonnull<LoopLikeOpInterface>(loop);
       loop = loop->getParentOp()) {
    bool invariantHere =
        llvm::all_of(invariantValues, [&](Value value) { return !definedWithin(value, loop); });
    if (!invariantHere)
      break;
    outermost = loop;
  }
  return outermost;
}
