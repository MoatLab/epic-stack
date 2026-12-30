// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "BufferAccess.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::epic;

SmallVector<OpOperand *> mlir::epic::aliasUses(Value buffer) {
  SmallVector<OpOperand *> uses;
  for (Value alias : aliasClosure(buffer))
    for (OpOperand &use : alias.getUses())
      uses.push_back(&use);
  return uses;
}

SmallVector<AsyncTransferOpInterface> mlir::epic::transfersFor(AsyncWaitOpInterface wait) {
  SmallVector<AsyncTransferOpInterface> transfers;
  auto collect = [&](Value token) {
    if (auto transfer = token.getDefiningOp<AsyncTransferOpInterface>())
      transfers.push_back(transfer);
  };
  // A pipelined wait can consume any producer stored in the token ring.
  if (auto load = wait.getToken().getDefiningOp<memref::LoadOp>()) {
    for (Operation *user : load.getMemRef().getUsers())
      if (auto store = dyn_cast<memref::StoreOp>(user))
        collect(store.getValueToStore());
  } else {
    collect(wait.getToken());
  }
  return transfers;
}

bool mlir::epic::isContiguousTensor(Value tensor) {
  using namespace mlir::bufferization;
  BufferizationOptions options;
  options.defaultMemorySpaceFn = taskBufferSpace;
  options.unknownTypeConverterFn = [](TensorLikeType type, Attribute space, const BufferizationOptions &) {
    return cast<BufferLikeType>(getMemRefTypeWithStaticIdentityLayout(cast<TensorType>(type), space));
  };
  BufferizationState state;
  auto buffer = getBufferType(tensor, options, state);
  if (failed(buffer))
    return false;
  auto type = dyn_cast<MemRefType>(*buffer);
  return type && type.areTrailingDimsContiguous(type.getRank());
}

Value mlir::epic::stripCastsAndTies(Value buffer) {
  return viewRoot(buffer, llvm::IsaPred<TieDimsOp, memref::CastOp>);
}

int64_t mlir::epic::contiguousTrailingDims(Value buffer) {
  buffer = stripCastsAndTies(buffer);
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type)
    return 0;
  if (auto ifOp = buffer.getDefiningOp<scf::IfOp>()) {
    unsigned number = cast<OpResult>(buffer).getResultNumber();
    return std::min(contiguousTrailingDims(ifOp.thenYield().getOperand(number)),
                    contiguousTrailingDims(ifOp.elseYield().getOperand(number)));
  }
  return type.getNumContiguousTrailingDims();
}

int64_t mlir::epic::dmaOuterRank(DmaStartOp dma) {
  return dma.getSource().getType().getRank() -
         std::min(contiguousTrailingDims(dma.getSource()), contiguousTrailingDims(dma.getDest()));
}

std::optional<HyperrectangularSlice> mlir::epic::accessedSlice(Operation *op) {
  if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp, memref::SubViewOp>(op))
    return HyperrectangularSlice(cast<OffsetSizeAndStrideOpInterface>(op));
  std::optional<ValueRange> indices =
      TypeSwitch<Operation *, std::optional<ValueRange>>(op)
          .Case<tensor::ExtractOp, tensor::InsertOp, memref::LoadOp,
                memref::StoreOp>(
              [](auto access) { return access.getIndices(); })
          .Default([](Operation *) { return std::nullopt; });
  if (!indices)
    return std::nullopt;
  OpFoldResult one = Builder(op->getContext()).getIndexAttr(1);
  return HyperrectangularSlice(getAsOpFoldResult(*indices), SmallVector<OpFoldResult>(indices->size(), one));
}

OpOperand *mlir::epic::equivalentOperand(Value value, const bufferization::AnalysisState &state) {
  if (!isa<OpResult>(value))
    return nullptr;
  bufferization::AliasingOpOperandList tied = state.getAliasingOpOperands(value);
  if (tied.getNumAliases() != 1)
    return nullptr;
  const bufferization::AliasingOpOperand &alias = tied.getAliases().front();
  return alias.relation == bufferization::BufferRelation::Equivalent ? alias.opOperand : nullptr;
}
