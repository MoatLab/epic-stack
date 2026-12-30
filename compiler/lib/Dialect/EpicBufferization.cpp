// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::epic;

static LogicalResult getBuffers(RewriterBase &rewriter, MutableArrayRef<Value> operands,
                                const BufferizationOptions &options, const BufferizationState &state) {
  for (Value &value : operands) {
    if (!isa<TensorType>(value.getType()))
      continue;
    FailureOr<Value> buffer = getBuffer(rewriter, value, options, state);
    if (failed(buffer))
      return failure();
    value = *buffer;
  }
  return success();
}

LogicalResult mlir::epic::bufferizeTiedOp(Operation *op, RewriterBase &rewriter,
                                         const BufferizationOptions &options, BufferizationState &state,
                                         function_ref<OpOperand *(OpResult)> tied) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  SmallVector<Value> operands(op->getOperands());
  if (failed(getBuffers(rewriter, operands, options, state)))
    return failure();

  auto results =
      llvm::filter_to_vector(op->getResultTypes(), [](Type type) { return !isa<TensorType>(type); });
  OperationState newOp(op->getLoc(), op->getName(), operands, results, op->getAttrs());
  for (unsigned i = 0; i < op->getNumRegions(); ++i)
    newOp.addRegion();
  Operation *bufferized = rewriter.create(newOp);
  for (auto [oldRegion, newRegion] : llvm::zip_equal(op->getRegions(), bufferized->getRegions()))
    rewriter.inlineRegionBefore(oldRegion, newRegion, newRegion.end());

  SmallVector<Value> replacements;
  unsigned nextResult = 0;
  for (OpResult result : op->getOpResults()) {
    if (isa<TensorType>(result.getType()))
      replacements.push_back(operands[tied(result)->getOperandNumber()]);
    else
      replacements.push_back(bufferized->getResult(nextResult++));
  }
  replaceOpWithBufferizedValues(rewriter, op, replacements);
  return success();
}

bool TieDimsOp::bufferizesToMemoryRead(OpOperand &, const AnalysisState &) { return false; }
bool TieDimsOp::bufferizesToMemoryWrite(OpOperand &, const AnalysisState &) { return false; }

AliasingValueList TieDimsOp::getAliasingValues(OpOperand &use, const AnalysisState &) {
  if (use.getOperandNumber() != 0)
    return {};
  return {{getResult(), BufferRelation::Equivalent, true}};
}

FailureOr<BufferLikeType> TieDimsOp::getBufferType(Value, const BufferizationOptions &options,
                                                   const BufferizationState &state, SmallVector<Value> &stack) {
  return bufferization::getBufferType(getSource(), options, state, stack);
}

bool CallKernelOp::isNotConflicting(OpOperand *read, OpOperand *write, const AnalysisState &) {
  return read->getOwner() == *this && write->getOwner() == *this &&
         isDpsInput(read) && isDpsInit(write) && read->get() == write->get();
}

bool CallExternalOp::bufferizesToMemoryRead(OpOperand &opOperand, const AnalysisState &) {
  return !getExternOp().isWriteOnly(opOperand.getOperandNumber());
}

bool CallExternalOp::bufferizesToMemoryWrite(OpOperand &opOperand, const AnalysisState &) {
  return getExternOp().isMutable(opOperand.getOperandNumber());
}

AliasingValueList CallExternalOp::getAliasingValues(OpOperand &opOperand, const AnalysisState &) {
  std::optional<unsigned> result = resultOfOperand(opOperand.getOperandNumber());
  if (!result)
    return {};
  return {{getOperation()->getResult(*result), BufferRelation::Equivalent, true}};
}

LogicalResult CallExternalOp::bufferize(RewriterBase &rewriter, const BufferizationOptions &options,
                                        BufferizationState &state) {
  return bufferizeTiedOp(*this, rewriter, options, state, [&](OpResult result) {
    return &getWrittenOperand(result);
  });
}

bool StreamOp::bufferizesToMemoryRead(OpOperand &opOperand, const AnalysisState &state) {
  StreamTie tie = tieOf(opOperand);
  if (tie.isWriteOnly())
    return false;
  if (tie.kind == StreamOperandKind::source)
    return isChannelPartitioned() || state.isValueRead(getTile());
  if (tie.kind == StreamOperandKind::rows || (tie.kind == StreamOperandKind::reduction && !isOrdered()))
    return true;
  return state.isValueRead(tie.arg());
}

bool StreamOp::bufferizesToMemoryWrite(OpOperand &opOperand, const AnalysisState &) {
  return tieOf(opOperand).isDestination();
}

AliasingValueList StreamOp::getAliasingValues(OpOperand &opOperand, const AnalysisState &) {
  OpResult result = tieOf(opOperand).result();
  if (!result)
    return {};
  return {{result, BufferRelation::Equivalent, true}};
}

FailureOr<BufferLikeType>
StreamOp::getBufferType(Value value, const BufferizationOptions &options, const BufferizationState &state,
                        SmallVector<Value> &invocationStack) {
  if (auto result = dyn_cast<OpResult>(value))
    return bufferization::getBufferType(tieOf(result).initOperand->get(), options, state, invocationStack);
  auto arg = cast<BlockArgument>(value);
  if (arg == getTile() && (isChannelPartitioned() || getRead() == StreamRead::dma)) {
    const CsdModel &model = csdModel(getContext());
    return cast<BufferLikeType>(getTileBufferType(MemorySpaceAttr::get(getContext(), iterSpace(model))));
  }
  if (isMaskArg(arg)) {
    Value rowMask = getMask().front().getTerminator()->getOperand(0);
    if (auto buffer = dyn_cast<BufferLikeType>(rowMask.getType()))
      return buffer;
    return bufferization::getBufferType(rowMask, options, state, invocationStack);
  }
  StreamTie tie = tieOf(arg);
  auto operand = bufferization::getBufferType(tie.initOperand->get(), options, state, invocationStack);
  bool partial = tie.kind == StreamOperandKind::reduction && !isOrdered();
  std::optional<int64_t> slicedDim = tie.slicedDim();
  if (failed(operand) || !(slicedDim || partial))
    return operand;
  MemRefType view = stridedViewType(cast<MemRefType>(*operand), slicedDim);
  if (partial && getNumWorkers() > 1)
    view = MemRefType::Builder(view).setMemorySpace(
        *options.defaultMemorySpaceFn(cast<TensorLikeType>(value.getType())));
  return cast<BufferLikeType>(view);
}

bool StreamOp::isWritable(Value value, const AnalysisState &) {
  return value != getTile() && !isMaskArg(value);
}

bool StreamOp::isRepetitiveRegion(unsigned) { return true; }

bool StreamOp::isParallelRegion(unsigned) { return *getNumWorkers() > 1; }

LogicalResult StreamOp::verifyAnalysis(const AnalysisState &state) {
  for (OpOperand &init : getOperation()->getOpOperands())
    if (StreamTie tie = tieOf(init); tie.yielded() && isa<TensorType>(tie.arg().getType()) &&
                                     !state.areEquivalentBufferizedValues(tie.arg(), tie.yielded()->get()))
      return emitOpError("yields a buffer other than its argument's");
  return success();
}

LogicalResult StreamOp::bufferize(RewriterBase &rewriter, const BufferizationOptions &options,
                                  BufferizationState &bufferState) {
  // A shape-only source can share the window chosen by empty tensor elimination.
  if (!isChannelPartitioned() && !hasDataUsers(getTile()))
    for (auto [window, dim] : llvm::zip_equal(getWindows(), getWindowDims()))
      if (window.getType() == getSource().getType() && dim == int64_t(getDim())) {
        rewriter.modifyOpInPlace(*this, [&] { getSourceMutable().set(window); });
        break;
      }
  if (failed(bufferization::bufferizeBlockSignature(getBody(), rewriter, options, bufferState)))
    return failure();
  return bufferizeTiedOp(
      *this, rewriter, options, bufferState,
      [&](OpResult result) { return tieOf(result).initOperand; });
}

bool YieldOp::bufferizesToMemoryRead(OpOperand &, const AnalysisState &) { return true; }

bool YieldOp::bufferizesToMemoryWrite(OpOperand &, const AnalysisState &) { return false; }

AliasingValueList YieldOp::getAliasingValues(OpOperand &, const AnalysisState &) { return {}; }

bool YieldOp::mustBufferizeInPlace(OpOperand &, const AnalysisState &) { return true; }

LogicalResult
YieldOp::bufferize(RewriterBase &rewriter, const BufferizationOptions &options, BufferizationState &state) {
  auto stream = dyn_cast<StreamOp>(getOperation()->getParentOp());
  bool rowMask = stream && getOperation()->getParentRegion() == &stream.getMask();
  SmallVector<Value> operands = llvm::filter_to_vector(getValues(), [&](Value value) {
    return rowMask || !isa<TensorType>(value.getType());
  });
  if (failed(getBuffers(rewriter, operands, options, state)))
    return failure();
  replaceOpWithNewBufferizedOp<YieldOp>(rewriter, getOperation(), operands);
  return success();
}
