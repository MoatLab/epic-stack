// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/OnnxMapping.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/UnitEligibility.h"
#include "Epic/CsdModel.h"
#include "Epic/EpicDialect.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"
#include "Transforms/TensorRewrites.h"

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_FORMGRAPHKERNELS
#define GEN_PASS_DEF_OUTLINEKERNELS
#define GEN_PASS_DEF_SINKKERNELAWAITS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

KernelOp createKernel(OpBuilder &builder, Location loc, TaskOp task, TypeRange results, bool perWorker) {
  return KernelOp::create(
      builder, loc, (task.getSymName() + "_kernel").str(), builder.getFunctionType({}, results),
      task.getComputeUnit(), ArrayAttr(), ArrayAttr(), perWorker);
}

void bindGraphDimensions(KernelOp kernel, SmallVectorImpl<Value> &operands) {
  Location loc = kernel.getLoc();
  OpBuilder caller(kernel);
  Block *entry = kernel.getBody();
  auto dimension = [&](Value tensor, int64_t dim) {
    for (auto [i, value] : llvm::enumerate(operands))
      if (value.getType().isIndex() && isDimSizeOf(value, tensor, dim))
        return entry->getArgument(i);
    Value size = findDimSize(tensor, dim);
    if (!size)
      size = dimValue(caller, loc, tensor, dim);
    operands.push_back(size);
    return entry->addArgument(size.getType(), loc);
  };
  OpBuilder builder = OpBuilder::atBlockBegin(entry);
  for (size_t i = 0, end = operands.size(); i < end; ++i) {
    Value value = operands[i];
    auto type = dyn_cast<ShapedType>(value.getType());
    if (!type || type.hasStaticShape())
      continue;
    SmallVector<Value> dimSizes;
    for (int64_t dim = 0; dim < type.getRank(); ++dim)
      if (type.isDynamicDim(dim))
        dimSizes.push_back(dimension(value, dim));
    BlockArgument arg = kernel.getOperandArguments()[i];
    auto tie = TieDimsOp::create(builder, loc, arg, dimSizes);
    arg.replaceAllUsesExcept(tie, tie);
  }
}

SmallVector<Value> isolateKernel(KernelOp kernel, SymbolTable &symbols) {
  IRRewriter builder(kernel.getContext());
  SmallVector<Value> operands = makeRegionIsolatedFromAbove(builder, kernel.getRegion(), [&](Operation *def) {
    return def->hasTrait<OpTrait::ConstantLike>() || (!kernel.getPerWorker() && isa<tensor::EmptyOp>(def));
  });
  if (!kernel.getPerWorker())
    bindGraphDimensions(kernel, operands);
  Block *entry = kernel.getBody();
  kernel.setFunctionTypeAttr(TypeAttr::get(builder.getFunctionType(
      entry->getArgumentTypes(), kernel.getResultTypes())));
  kernel->remove();
  symbols.insert(kernel);
  return operands;
}

void dispatchKernel(OpBuilder &builder, Location loc, FlatSymbolRefAttr kernel,
                    ValueRange operands, IntegerAttr numWorkers = {}) {
  auto dispatch = DispatchKernelOp::create(
      builder, loc, HandleType::get(builder.getContext()), kernel, operands, numWorkers);
  AwaitKernelOp::create(builder, loc, dispatch.getHandle());
}

void outlineWorkers(TaskOp task, scf::ForallOp workers, SymbolTable &symbols) {
  OpBuilder builder(workers);
  Location loc = workers.getLoc();
  KernelOp kernel = createKernel(builder, loc, task, TypeRange(), true);
  kernel.getRegion().takeBody(workers.getRegion());
  Block *entry = kernel.getBody();
  entry->getTerminator()->erase();
  OpBuilder atEnd = OpBuilder::atBlockEnd(entry);
  KernelReturnOp::create(atEnd, loc, ValueRange());
  eraseDeadOps(kernel);
  SmallVector<Value> operands = isolateKernel(kernel, symbols);
  dispatchKernel(builder, loc, FlatSymbolRefAttr::get(kernel), operands,
                 builder.getI64IntegerAttr(workers.getStaticUpperBound().front()));
  workers.erase();
}

bool viewsFlash(Value value) {
  auto tensor = viewRoot(value).getDefiningOp<bufferization::ToTensorOp>();
  if (!tensor)
    return false;
  return memSpaceOf(tensor.getBuffer().getType()) == MemorySpace::flash;
}

bool keepsRunOpen(Operation *op, const SetVector<Operation *> &run) {
  if (op->hasTrait<OpTrait::IsTerminator>() || !isEffectFreeLeafOp(op))
    return false;
  bool definesData = !isa<tensor::EmptyOp>(op) &&
                     llvm::any_of(op->getResultTypes(), [](Type type) {
                       return isa<ShapedType>(type);
                     });
  return !definesData && llvm::none_of(op->getOperands(), [&](Value value) {
    return run.contains(value.getDefiningOp());
  });
}

InFlightDiagnostic refuseUnitWork(Operation *op, TaskOp task, const CsdModel &model) {
  return emitOutcome(op, Outcome::infeasible)
         << "is the " << model.unitName(task.getComputeUnit()) << "'s work in task @" << task.getSymName();
}

LogicalResult formGraphKernel(TaskOp task, const SetVector<Operation *> &run,
                              SymbolTable &symbols, const CsdModel &model) {
  Block *block = run.back()->getBlock();
  auto outside = [&](Operation *user) { return !run.contains(block->findAncestorOpInBlock(*user)); };
  Location loc = run.back()->getLoc();
  OpBuilder builder(run.back()->getContext());
  builder.setInsertionPointAfter(run.back());
  SmallVector<Value> results, inits;
  for (Operation *op : run)
    for (OpResult result : op->getResults()) {
      if (llvm::none_of(result.getUsers(), outside))
        continue;
      results.push_back(result);
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type)
        return refuseUnitWork(op, task, model)
               << " and defines a " << result.getType()
               << " the task reads after it; a graph kernel returns tensors";

      Value origin = result;
      while (auto dps = origin.getDefiningOp<DestinationStyleOpInterface>()) {
        if (!run.contains(dps))
          break;
        origin = dps.getTiedOpOperand(cast<OpResult>(origin))->get();
      }
      if (auto empty = origin.getDefiningOp<tensor::EmptyOp>())
        inits.push_back(builder.clone(*empty)->getResult(0));
      else if (!run.contains(origin.getDefiningOp()))
        inits.push_back(llvm::is_contained(inits, origin) ? emptyTensorLike(builder, loc, origin) : origin);
      else if (type.hasStaticShape())
        inits.push_back(emptyTensorLike(builder, loc, result));
      else
        return refuseUnitWork(op, task, model)
               << " and defines a value of dynamic shape the task reads "
                  "after it, which no tensor outside the kernel gives the "
                  "shape of";
    }

  for (Operation *op : run) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps)
      continue;
    for (OpOperand &init : dps.getDpsInitsMutable()) {
      Value value = init.get();
      bool shapeOnly =
          !run.contains(value.getDefiningOp()) && !value.getDefiningOp<tensor::EmptyOp>() && overwritesInit(init);
      if (shapeOnly)
        init.set(emptyTensorLike(builder, loc, value));
    }
  }

  KernelOp kernel = createKernel(builder, loc, task, ValueRange(results).getTypes(), false);
  Block *entry = &kernel.getRegion().emplaceBlock();
  for (Operation *op : run)
    op->moveBefore(entry, entry->end());
  OpBuilder atEnd = OpBuilder::atBlockEnd(entry);
  KernelReturnOp::create(atEnd, loc, results);
  SmallVector<Value> operands = isolateKernel(kernel, symbols);
  auto call = CallKernelOp::create(builder, loc, kernel.getResultTypes(),
                                   kernel.getSymName(), operands, inits);
  for (auto [value, replacement] : llvm::zip(results, call.getResults()))
    value.replaceUsesWithIf(replacement, [&](OpOperand &use) { return !kernel->isAncestor(use.getOwner()); });
  return success();
}

LogicalResult formGraphKernels(Block &block, TaskOp task, SymbolTable &symbols, const CsdModel &model) {
  ComputeUnit unit = task.getComputeUnit();
  SetVector<Operation *> run;
  bool hasWork = false;
  bool formed = true;
  for (Operation &op : block) {
    bool view = isa<tensor::PadOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op);
    bool taskCopy = isa<linalg::CopyOp>(op) && isa<TaskOp>(op.getParentOp());
    bool work = !taskCopy && isKernelComputation(&op, unit);
    if (work || (view && !viewsFlash(op.getOperand(0)) && onnxRejectionReason(&op).empty())) {
      run.insert(&op);
      hasWork |= work;
      continue;
    }
    if (!run.empty() && keepsRunOpen(&op, run))
      continue;
    if (hasWork)
      formed &= succeeded(formGraphKernel(task, run, symbols, model));
    run.clear();
    hasWork = false;
    for (Region &region : op.getRegions())
      for (Block &inner : region)
        formed &= succeeded(formGraphKernels(inner, task, symbols, model));
  }
  return success(formed);
}

void dispatchGraphKernel(CallKernelOp call) {
  OpBuilder builder(call);
  dispatchKernel(builder, call.getLoc(), call.getKernelAttr(), call->getOperands());
  call.erase();
}

LogicalResult checkNoAcceleratorWork(TaskOp task, const CsdModel &model) {
  ComputeUnit unit = task.getComputeUnit();
  LogicalResult status = success();
  task.getBody()->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!isa<StreamOp>(op) && !isKernelComputation(op, unit))
      return WalkResult::advance();
    refuseUnitWork(op, task, model) << " outside every stream; no kernel contains it";
    status = failure();
    return WalkResult::skip();
  });
  return status;
}

struct FormGraphKernelsPass : public epic::impl::FormGraphKernelsBase<FormGraphKernelsPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    bool formed = true;
    for (ProgramOp program : getOperation().getOps<ProgramOp>()) {
      SymbolTable symbols(program);
      for (TaskOp task : program.getOps<TaskOp>())
        if (task.getComputeUnit() != model.controlUnit() && !model.kernelCopiesBuffers(task.getComputeUnit()))
          formed &= succeeded(formGraphKernels(*task.getBody(), task, symbols, model));
    }
    if (!formed)
      signalPassFailure();
  }
};

struct OutlineKernelsPass : public epic::impl::OutlineKernelsBase<OutlineKernelsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    const CsdModel &model = csdModel(&getContext());
    bool allOutlined = true;
    for (ProgramOp program : module.getOps<ProgramOp>()) {
      SymbolTable symbols(program);
      for (TaskOp task : program.getOps<TaskOp>()) {
        ComputeUnit unit = task.getComputeUnit();
        for (scf::ForallOp workers : collectOps<scf::ForallOp>(task))
          if (isWorkerScope(workers))
            outlineWorkers(task, workers, symbols);
        for (CallKernelOp call : collectOps<CallKernelOp>(task))
          dispatchGraphKernel(call);
        if (unit != model.controlUnit() && model.kernelCopiesBuffers(unit))
          allOutlined &= succeeded(checkNoAcceleratorWork(task, model));
      }
    }
    if (!allOutlined)
      signalPassFailure();
  }
};

bool canCrossAwait(Operation *op, DispatchKernelOp first, AliasAnalysis &aliases) {
  if (op->hasTrait<OpTrait::IsTerminator>())
    return false;
  if (isa<AwaitKernelOp>(op))
    return true;
  auto next = dyn_cast<DispatchKernelOp>(op);
  if (!next)
    return isMemoryEffectFree(op);
  if (first.getKernelOp().getUnit() != next.getKernelOp().getUnit())
    return false;

  SmallVector<MemoryEffects::EffectInstance> lhs, rhs;
  first.getEffects(lhs);
  next.getEffects(rhs);
  for (const auto &a : lhs)
    for (const auto &b : rhs)
      if (a.getValue() && b.getValue() &&
          (isa<MemoryEffects::Write>(a.getEffect()) || isa<MemoryEffects::Write>(b.getEffect())) &&
          aliases.alias(a.getValue(), b.getValue()))
        return false;
  return true;
}

struct SinkKernelAwaitsPass : public epic::impl::SinkKernelAwaitsBase<SinkKernelAwaitsPass> {
  void runOnOperation() override {
    auto &aliases = getAnalysis<AliasAnalysis>();
    for (AwaitKernelOp await : collectOps<AwaitKernelOp>(getOperation())) {
      DispatchKernelOp first = await.getDispatchOp();
      Operation *barrier = await->getNextNode();
      while (canCrossAwait(barrier, first, aliases))
        barrier = barrier->getNextNode();
      if (barrier != await->getNextNode())
        await->moveBefore(barrier);
    }
  }
};

}
