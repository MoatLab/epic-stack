// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SubsetOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_BUFFERIZE
#define GEN_PASS_DEF_RESOLVEDIMS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

struct ResolveDimsPass : public epic::impl::ResolveDimsBase<ResolveDimsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
    walkAndApplyPatterns(getOperation(), FrozenRewritePatternSet(std::move(patterns)));
  }
};

bool readsWholeWindow(tensor::ExtractSliceOp slice, StreamTie tie) {
  if (!tie.stream().bodyContains(slice) || slice.getType() != tie.arg().getType() || !slice.hasUnitStride())
    return false;
  int64_t windowDim = *tie.slicedDim();
  for (auto [dim, offset, size] : llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes())) {
    if (int64_t(dim) == windowDim) {
      if (!tie.matchesWindowRange(offset, size))
        return false;
    } else if (!isConstantIntValue(offset, 0) || !isDimSizeOf(size, slice.getSource(), dim))
      return false;
  }
  return true;
}

bool insertedIntoSource(StreamTie tie) {
  OpResult result = tie.result();
  if (!result.hasOneUse())
    return false;
  OpOperand &use = *result.getUses().begin();
  auto insertion = dyn_cast<SubsetInsertionOpInterface>(use.getOwner());
  return insertion && &insertion.getSourceOperand() == &use &&
         insertion.isEquivalentSubset(tie.stream().getSource(), [](Value a, Value b) { return a == b; });
}

void readThroughWindow(StreamTie tie) {
  if (tie.isPassThrough())
    return;
  StreamOp stream = tie.stream();
  if (tie.initOperand->get().getDefiningOp<tensor::EmptyOp>()) {
    if (!insertedIntoSource(tie))
      return;
    tie.initOperand->set(stream.getSource());
  }
  BlockArgument window = tie.arg();
  Value whole = tie.initOperand->get();
  SmallVector<tensor::ExtractSliceOp> reads;
  bool srcIsWhole = false;
  for (OpOperand &use : whole.getUses()) {
    Operation *user = use.getOwner();
    if (!stream->isAncestor(user) || &use == tie.initOperand || isa<tensor::DimOp>(user))
      continue;
    if (&use == &stream.getSourceMutable() && !inFlash(stream.getSource()) &&
        tie.slicedDim() == int64_t(stream.getDim()) && stream.getTile().getType() == window.getType()) {
      srcIsWhole = true;
      continue;
    }
    auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
    if (!slice || !readsWholeWindow(slice, tie))
      return;
    reads.push_back(slice);
  }

  for (tensor::ExtractSliceOp slice : reads) {
    slice.replaceAllUsesWith(window);
    slice.erase();
  }
  if (srcIsWhole)
    stream.getTile().replaceAllUsesWith(window);
}

struct LoopYield {
  BlockArgument dest;
  OpOperand *operand;

  Value source() const { return operand->get(); }
  Operation *loop() const { return dest.getOwner()->getParentOp(); }
};

void materializeCopies(Operation *yield, SmallVectorImpl<LoopYield> &copies,
                       const bufferization::AnalysisState &state, DominanceInfo &dominance) {
  // A result may overwrite the buffer of an earlier value returned by the same yield.
  llvm::stable_sort(copies, [&](const LoopYield &a, const LoopYield &b) {
    Operation *lhs = a.source().getDefiningOp(), *rhs = b.source().getDefiningOp();
    return rhs && (!lhs || dominance.properlyDominates(lhs, rhs));
  });
  OpBuilder builder(yield);
  while (!copies.empty()) {
    // A yield assigns all results simultaneously. Only a cycle needs a temporary.
    auto ready = llvm::find_if(copies, [&](const LoopYield &copy) {
      return llvm::none_of(copies, [&](const LoopYield &other) {
        if (copy.operand == other.operand)
          return false;
        OpOperand *tied = equivalentOperand(other.source(), state);
        return other.source() == copy.dest || (tied && tied->get() == copy.dest);
      });
    });
    Value src, saved;
    if (ready == copies.end()) {
      src = copies.front().source();
      saved = bufferization::AllocTensorOp::create(
          builder, yield->getLoc(), cast<RankedTensorType>(src.getType()), ValueRange{}, src);
    } else {
      src = ready->source();
      saved = linalg::CopyOp::create(builder, ready->dest.getLoc(), src, ready->dest).getResult(0);
    }
    for (LoopYield &copy : copies)
      if (copy.source() == src)
        copy.operand->set(saved);
    if (ready != copies.end())
      copies.erase(ready);
  }
}

bool materializeYields(Operation *root, SmallVectorImpl<LoopYield> &yields,
                       const bufferization::OneShotAnalysisState &analysis, DominanceInfo &dominance) {
  llvm::SmallMapVector<Operation *, SmallVector<LoopYield, 2>, 2> copies;
  SmallPtrSet<Operation *, 8> pending;
  std::function<void(LoopYield)> collect = [&](LoopYield item) {
    Value value = item.source();
    if (analysis.areEquivalentBufferizedValues(item.dest, value))
      return;
    if (auto branch = value.getDefiningOp<scf::IfOp>(); branch && value.hasOneUse()) {
      unsigned i = cast<OpResult>(value).getResultNumber();
      collect({item.dest, &branch.thenYield()->getOpOperand(i)});
      collect({item.dest, &branch.elseYield()->getOpOperand(i)});
      return;
    }
    copies[item.operand->getOwner()].push_back(item);
    // Fix inner yields before deciding whether their enclosing loops need copies.
    for (Operation *outer = item.loop()->getParentOp(); outer && outer != root; outer = outer->getParentOp())
      if (!pending.insert(outer).second)
        break;
  };
  for (const LoopYield &item : yields)
    if (!pending.contains(item.loop()))
      collect(item);
  if (copies.empty())
    return false;

  for (auto &[yield, values] : copies)
    materializeCopies(yield, values, analysis, dominance);
  llvm::erase_if(yields, [&](const LoopYield &item) { return !pending.contains(item.loop()); });
  return true;
}

void makeContiguous(OpOperand &use) {
  Value value = use.get();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || isContiguousTensor(value))
    return;
  // A carried tensor keeps its initial layout for the entire loop.
  if (auto arg = dyn_cast<BlockArgument>(value))
    if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
      return makeContiguous(*loop.getTiedLoopInit(arg));
  OpBuilder builder(use.getOwner());
  use.set(bufferization::AllocTensorOp::create(builder, use.getOwner()->getLoc(), type, ValueRange{}, value));
}

void prepareDestinations(Operation *op, const bufferization::AnalysisState &state) {
  for (OpOperand &use : llvm::reverse(op->getOpOperands())) {
    auto empty = use.get().getDefiningOp<tensor::EmptyOp>();
    if (!empty || (empty->hasOneUse() && empty->getBlock() == op->getBlock()))
      continue;
    if (state.bufferizesToMemoryWrite(use))
      use.set(OpBuilder(op).clone(*empty)->getResult(0));
  }
  if (isa<CallExternalOp>(op))
    llvm::for_each(op->getOpOperands(), makeContiguous);
  if (auto stream = dyn_cast<StreamOp>(op))
    for (OpOperand &init : stream.getWindowsMutable())
      readThroughWindow(stream.tieOf(init));
}

void writeThroughCollapsedDest(linalg::CopyOp write, SmallVectorImpl<Operation *> &reshapes) {
  auto expand = write.getInputs()[0].getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand)
    return;
  Value dest = write.getOutputs()[0];
  OpBuilder builder(write);
  builder.setInsertionPointAfterValue(dest);
  Value collapsed = tensor::CollapseShapeOp::create(
      builder, write.getLoc(), expand.getSrcType(), dest, expand.getReassociationIndices());
  builder.setInsertionPoint(write);
  auto written = linalg::CopyOp::create(builder, write.getLoc(), expand.getSrc(), collapsed);
  Operation *whole = builder.clone(*expand);
  whole->setOperand(0, written.getResult(0));
  reshapes.push_back(collapsed.getDefiningOp());
  reshapes.push_back(whole);
  write->replaceAllUsesWith(whole);
  write.erase();
}

LogicalResult foldReshapedDests(Operation *root) {
  SmallVector<Operation *> reshapes;
  root->walk([&](Operation *op) {
    if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op))
      reshapes.push_back(op);
    else if (auto copy = dyn_cast<linalg::CopyOp>(op); copy && isa<TaskOp>(op->getParentOp()))
      writeThroughCollapsedDest(copy, reshapes);
  });
  if (reshapes.empty())
    return success();
  RewritePatternSet patterns(root->getContext());
  tensor::populateFoldTensorEmptyPatterns(patterns);
  return applyOpPatternsGreedily(reshapes, std::move(patterns));
}

Value extractSubset(RewriterBase &rewriter, SubsetInsertionOpInterface insertion, tensor::EmptyOp empty,
                    Operation *user) {
  for (Value input : insertion.getValuesNeededToBuildSubsetExtraction())
    if (Operation *def = input.getDefiningOp(); def && def->isProperAncestor(empty))
      return {};
  return bufferization::buildSubsetExtraction(rewriter, insertion, empty, user);
}

}

LogicalResult mlir::epic::prepareLoopCarriedTensors(Operation *root) {
  bufferization::OneShotBufferizationOptions options;
  options.allowReturnAllocsFromLoops = true;
  IRRewriter rewriter(root->getContext());
  DominanceInfo dominance(root);
  if (failed(foldReshapedDests(root)))
    return failure();
  bufferization::AnalysisState state(options);

  SmallVector<LoopYield> yields;
  bool hasEmpty = false;
  auto add = [&](BlockArgument arg, OpOperand &yielded) {
    if (isa<RankedTensorType>(arg.getType()) && yielded.get() != arg)
      yields.push_back({arg, &yielded});
  };
  root->walk([&](Operation *op) {
    prepareDestinations(op, state);
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto operands = loop.getBody()->getTerminator()->getOpOperands();
      for (auto [arg, yielded] : llvm::zip_equal(loop.getRegionIterArgs(), operands))
        add(arg, yielded);
    } else if (auto stream = dyn_cast<StreamOp>(op)) {
      for (OpResult result : stream.getResults()) {
        StreamTie tie = stream.tieOf(result);
        if (BlockArgument arg = tie.arg())
          add(arg, *tie.yielded());
      }
    }
    hasEmpty |= isa<tensor::EmptyOp>(op);
  });

  while (!yields.empty() || hasEmpty) {
    bufferization::OneShotAnalysisState analysis(root, options);
    if (failed(analysis.analyzeOp(root, dominance)))
      return failure();
    if (materializeYields(root, yields, analysis, dominance))
      continue;
    if (!hasEmpty)
      break;
    return bufferization::eliminateEmptyTensors(rewriter, root, analysis, extractSubset);
  }
  return success();
}

namespace {

LogicalResult bufferizeTask(TaskOp task, const bufferization::OneShotBufferizationOptions &options) {
  bufferization::BufferizationState state;
  if (failed(bufferization::insertTensorCopies(task, options, state)))
    return failure();
  task.walk([](bufferization::AllocTensorOp alloc) {
    alloc.setMemorySpaceAttr(taskBufferSpace(alloc.getType()));
  });
  if (failed(bufferization::bufferizeOp(task, options, state)))
    return failure();
  task.walk([](linalg::CopyOp copy) {
    Value src = copy.getInputs()[0], dest = copy.getOutputs()[0];
    if (getElementTypeOrSelf(src) != getElementTypeOrSelf(dest))
      return;
    OpBuilder builder(copy);
    createCopy(builder, copy.getLoc(), src, dest);
    copy.erase();
  });
  return success();
}

struct BufferizePass : public epic::impl::BufferizeBase<BufferizePass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    bufferization::OneShotBufferizationOptions options;
    options.bufferizeFunctionBoundaries = false;
    options.defaultMemorySpaceFn = taskBufferSpace;
    for (ProgramOp program : module.getOps<ProgramOp>()) {
      for (TaskOp task : program.getOps<TaskOp>()) {
        if (llvm::all_of(*task.getBody(), [](Operation &op) {
              return !op.getNumRegions() && !bufferization::hasTensorSemantics(&op);
            }))
          continue;
        if (failed(prepareLoopCarriedTensors(task)))
          return signalPassFailure();
        if (failed(bufferizeTask(task, options)))
          return signalPassFailure();
      }
    }
  }
};

}
