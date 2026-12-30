// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "WorkflowGraph.h"
#include "Epic/Profile.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

using namespace mlir;
using namespace mlir::epic;

LogicalResult mlir::epic::forEachWorkflow(ModuleOp module, function_ref<LogicalResult(func::FuncOp)> visit) {
  for (auto func : llvm::make_early_inc_range(module.getOps<func::FuncOp>())) {
    if (func.isExternal())
      return func.emitOpError("expected a workflow body, use epic.extern for external functions");
    if (!llvm::hasSingleElement(func.getBody()) || !isa<func::ReturnOp>(func.front().getTerminator()))
      return func.emitOpError("expected one workflow block ending in func.return");
    if (failed(visit(func)))
      return failure();
  }
  return success();
}

LogicalResult mlir::epic::checkScheduleInput(const Profile &profile, ModuleOp module) {
  llvm::SmallSetVector<StringRef, 4> keys;
  auto check = [&](Operation *op) {
    if (auto marker = dyn_cast<CondKeyOp>(op))
      keys.insert(marker.getKey());
    if (auto stream = dyn_cast<StreamOp>(op); stream && stream.getRead()) {
      stream.emitOpError("already scheduled, continue with epic-phase-tasks");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  };
  auto inspect = [&](func::FuncOp func) -> LogicalResult {
    for (BlockArgument arg : func.getArguments())
      if (isDeclaredMutable(arg) &&
          (!isa<RankedTensorType>(arg.getType()) || getValueLocation(arg) != DataLocation::slm))
        return func.emitOpError() << "mutable argument #" << arg.getArgNumber() << " must be an SLM tensor";
    return failure(func.walk(check).wasInterrupted());
  };
  if (failed(forEachWorkflow(module, inspect)))
    return failure();
  for (StringRef key : llvm::make_first_range(profile.condProbs)) {
    if (keys.contains(key))
      continue;
    InFlightDiagnostic diag = module->emitError()
                              << "cost model profile '" << profile.path
                              << "' gives a probability to conditional '" << key
                              << "', which names no conditional of this "
                                 "program; its conditional keys are ";
    if (keys.empty())
      diag << "none";
    llvm::interleaveComma(keys, diag, [&](StringRef k) { diag << "'" << k << "'"; });
    return diag;
  }
  return success();
}

ArrayRef<int64_t> mlir::epic::nodeNumbers(Operation *op) {
  if (auto numbers = op->getAttrOfType<DenseI64ArrayAttr>(annot::kNode))
    return numbers.asArrayRef();
  return {};
}

DenseI64ArrayAttr mlir::epic::collectNodeNumbers(MLIRContext *ctx, ArrayRef<Operation *> members) {
  SmallVector<int64_t> numbers;
  for (Operation *member : members)
    llvm::append_range(numbers, nodeNumbers(member));
  llvm::sort(numbers);
  numbers.erase(llvm::unique(numbers), numbers.end());
  return DenseI64ArrayAttr::get(ctx, numbers);
}

void mlir::epic::mergeNodeNumbers(Operation *merged, ArrayRef<Operation *> members) {
  auto numbers = collectNodeNumbers(merged->getContext(), members);
  if (!numbers.empty())
    merged->setAttr(annot::kNode, numbers);
}

std::optional<int64_t> mlir::epic::lastNodeNumber(Operation *op) {
  ArrayRef<int64_t> numbers = nodeNumbers(op);
  if (numbers.empty())
    return std::nullopt;
  return numbers.back();
}

bool mlir::epic::hasIndependentlyScheduledRegions(Operation *op) {
  return isa<RegionBranchOpInterface, StreamOp>(op);
}

bool mlir::epic::hasSeparateBranches(Operation *op) {
  return isa_and_nonnull<scf::IfOp>(op) && isa_and_nonnull<func::FuncOp>(op->getParentOp());
}

bool mlir::epic::isTaskLevel(Operation *op) {
  Operation *parent = op->getParentOp();
  return isa_and_nonnull<func::FuncOp>(parent) || hasSeparateBranches(parent);
}

bool mlir::epic::isGraphNode(Operation *op) {
  if (isa<func::FuncOp, ModuleOp>(op) || op->hasTrait<Forwarding>() || op->hasTrait<OpTrait::IsTerminator>())
    return false;
  Operation *parent = op->getParentOp();
  while (parent && !isa<func::FuncOp>(parent)) {
    if (!hasIndependentlyScheduledRegions(parent))
      return false;
    parent = parent->getParentOp();
  }
  return parent != nullptr;
}

bool mlir::epic::isScalarOrShapeOp(Operation *op) {
  if (op->getNumRegions() != 0 || op->hasTrait<OpTrait::IsTerminator>())
    return false;
  StringRef dialect = op->getName().getDialectNamespace();
  if (dialect == "linalg" || dialect == "epic")
    return false;
  if (isa<tensor::EmptyOp, tensor::DimOp>(op))
    return true;
  return llvm::all_of(op->getResultTypes(), [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor ? tensor.getRank() == 0 : !isa<ShapedType>(type);
  });
}

bool mlir::epic::runsOnControl(Operation *op) {
  return isScalarOrShapeOp(op) && isTaskLevel(op);
}
