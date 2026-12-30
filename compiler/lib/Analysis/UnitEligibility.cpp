// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "UnitEligibility.h"

#include "ComputeOps.h"
#include "OnnxMapping.h"
#include "WorkflowGraph.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/StringExtras.h"

using namespace mlir;
using namespace mlir::epic;

LogicalResult mlir::epic::checkTargets(ExternOp decl, const CsdModel &model) {
  if (!decl.getDevicesAttr())
    return success();
  for (StringRef name : decl.getDevicesAttr().getAsValueRange<StringAttr>()) {
    if (model.findUnit(name))
      continue;
    InFlightDiagnostic error = decl.emitOpError("device must be one of");
    llvm::interleave(
        model.units(), [&](ComputeUnit unit) { error << " \"" << model.unitName(unit) << "\""; },
        [&] { error << ","; });
    return error << " of CSD model '" << model.getName() << "', got \"" << name << "\"";
  }
  return success();
}

static Value residentRead(Operation *op) {
  auto resident = [](Value value) { return getValueLocation(value) == DataLocation::npu; };
  if (isa<tensor::DimOp>(op) || op->hasTrait<OpTrait::IsTerminator>() ||
      llvm::any_of(op->getResults(), resident))
    return {};
  auto it = llvm::find_if(op->getOperands(), resident);
  return it == op->operand_end() ? Value() : *it;
}

static std::string residentReadReason(Value source, StringRef unit) {
  std::string held = "which is held in the memory of '" + unit.str() + "'";
  if (BlockArgument arg = entryArgOf(viewRoot(source)))
    return "cannot read argument #" + std::to_string(arg.getArgNumber()) +
           ", " + held;
  return "cannot read a value " + held;
}

static void visitSupportedUnits(Operation *op, const CsdModel &model, ArrayRef<ComputeUnit> units,
                                function_ref<void(ComputeUnit)> accept,
                                function_ref<void(ComputeUnit, StringRef)> reject = {}) {
  ComputeUnitList targets;
  if (auto call = dyn_cast<CallExternalOp>(op)) {
    if (ArrayAttr devices = call.getExternOp().getDevicesAttr()) {
      for (StringRef name : devices.getAsValueRange<StringAttr>()) {
        ComputeUnit unit = model.unitNamed(name);
        if (llvm::is_contained(units, unit))
          targets.push_back(unit);
        else if (reject && model.unitSpec(unit).isDisabled())
          reject(unit, "is disabled (num_cores: 0)");
      }
    } else {
      targets.push_back(model.controlUnit());
    }
    if (reject && !targets.empty()) {
      auto names = llvm::map_range(targets, [&](ComputeUnit u) { return model.unitName(u); });
      for (ComputeUnit unit : units)
        if (!llvm::is_contained(targets, unit))
          reject(unit, "is not among the callee's targets, which are " + llvm::join(names, ", "));
    }
    units = targets;
  } else if (runsOnControl(op)) {
    targets.push_back(model.controlUnit());
    units = targets;
  }

  Value read = residentRead(op);
  std::optional<ComputeUnit> holder;
  if (read)
    holder = unitHolding(getValueLocation(read), model);
  auto types = llvm::map_to_vector(arithmeticTypes(op), [](Type type) { return debugString(type); });
  for (ComputeUnit unit : units) {
    if (read && unit != holder) {
      if (reject)
        reject(unit, holder ? residentReadReason(read, model.unitName(*holder))
                            : "cannot read a value with no enabled resident unit");
      continue;
    }
    const ComputeUnitSpec &spec = model.unitSpec(unit);
    auto missing = llvm::find_if(types, [&](const std::string &type) { return !spec.supports(type); });
    if (missing != types.end()) {
      if (reject)
        reject(unit, "declares no '" + *missing + "'");
      continue;
    }
    accept(unit);
  }
}

static ComputeUnitList executableUnits(Operation *op, const CsdModel &model,
                                       function_ref<void(ComputeUnit, StringRef)> reject = {}) {
  ComputeUnitList units;
  std::optional<std::string> onnxReason;
  auto checkBackend = [&](ComputeUnit unit) {
    if (model.unitSpec(unit).backend == kOnnxBackend && isComputeOp(op)) {
      if (!onnxReason)
        onnxReason = onnxRejectionReason(op);
      if (!onnxReason->empty()) {
        if (reject)
          reject(unit, "runs ONNX graphs, and the operation " + *onnxReason);
        return;
      }
    }
    units.push_back(unit);
  };
  visitSupportedUnits(op, model, model.enabledUnits(), checkBackend, reject);
  return units;
}

// Control-only operations are checked on the control unit, but do not
// restrict placement of the surrounding computation.
static bool unconstrained(Operation *op) {
  return op->hasTrait<OpTrait::IsTerminator>() || runsOnControl(op);
}

bool mlir::epic::isKernelComputation(Operation *op, ComputeUnit unit) {
  if (!isComputeOp(op))
    return isa<PpnReadOp, PpnWaitOp>(op);
  const CsdModel &model = csdModel(op->getContext());
  if (unit == model.controlUnit() || model.unitSpec(unit).isDisabled() || isa<MergeSparseOp>(op))
    return false;
  // A task can also contain control-side computation. A backend mapping
  // failure must still be diagnosed on the assigned kernel.
  bool onUnit = false, onControl = false;
  visitSupportedUnits(op, model, {unit, model.controlUnit()}, [&](ComputeUnit target) {
    onUnit |= target == unit;
    onControl |= target == model.controlUnit();
  });
  return onUnit || !onControl;
}

void mlir::epic::explainUnitRejections(Operation *op, const CsdModel &model, InFlightDiagnostic &diag) {
  if (unconstrained(op))
    return;
  executableUnits(op, model, [&](ComputeUnit unit, StringRef reason) {
    diag.attachNote() << "'" << model.unitName(unit) << "' " << reason;
  });
}

static LogicalResult checkUnitForOp(Operation *op, const CsdModel &model) {
  if (runsOnControl(op)) {
    auto eligible = executableUnits(op, model, [&](ComputeUnit unit, StringRef reason) {
      op->emitError("'") << op->getName().getStringRef() << "' runs on the control unit, '"
                         << model.unitName(unit) << "', which " << reason;
    });
    return success(!eligible.empty());
  }
  if (!executableUnits(op, model).empty())
    return success();
  InFlightDiagnostic diag = op->emitError("no unit of CSD model '")
                            << model.getName() << "' can run '" << op->getName().getStringRef() << "'";
  explainUnitRejections(op, model, diag);
  return diag;
}

LogicalResult mlir::epic::checkUnitEligibility(func::FuncOp funcOp, const CsdModel &model) {
  WalkResult walk = funcOp.walk([&](Operation *op) {
    if (isGraphNode(op) && failed(checkUnitForOp(op, model)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

UnitEligibility::UnitEligibility(func::FuncOp func, const CsdModel &model) : func(func), model(model) {
  func.walk([&](Operation *op) {
    if (isGraphNode(op))
      byOp.try_emplace(op, unconstrained(op) ? model.enabledUnits() : executableUnits(op, model));
  });
}
