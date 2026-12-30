// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TilingAnalysis.h"

#include "LoopDependence.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"

using namespace mlir;
using namespace mlir::epic;

static bool hasNumericElem(Type type) { return getElementTypeOrSelf(type).isIntOrFloat(); }

bool mlir::epic::hasThreadedCarry(StreamOp stream) {
  return !stream.isReduction() && !stream.getIterInits().empty();
}

bool mlir::epic::isSplittableStream(StreamOp stream) {
  return !stream.sharedWindow() && !hasThreadedCarry(stream) &&
         (!stream.isReduction() || llvm::all_of(stream.getIterInits().getTypes(), hasNumericElem));
}

static std::optional<TilingOption> tilingAlong(linalg::LinalgOp op, ArrayRef<AffineMap> maps, unsigned dim,
                                               bool parallel) {
  TilingOption option{dim, op->getNumOperands()};
  llvm::SmallDenseMap<Value, unsigned, 4> splitDims;
  if (!parallel)
    option.kind = TilingOption::Ordered;
  unsigned unsplit = 0;
  for (auto [operand, map] : llvm::zip_equal(op->getOpOperands(), maps)) {
    auto &operandDim = option.operandDims.emplace_back();
    for (auto [pos, expr] : llvm::enumerate(map.getResults())) {
      if (!expr.isFunctionOfDim(dim))
        continue;
      if (operandDim || !isa<AffineDimExpr>(expr))
        return std::nullopt;
      operandDim = unsigned(pos);
    }
    if (operandDim) {
      auto [it, inserted] = splitDims.try_emplace(operand.get(), *operandDim);
      if (!inserted && it->second != *operandDim)
        return std::nullopt;
      option.srcOperand = std::min(option.srcOperand, operand.getOperandNumber());
    } else if (op.isDpsInit(&operand)) {
      if (parallel || !op.payloadUsesValueFromOperand(&operand))
        return std::nullopt;
      auto kind = reductionKind(op, &operand);
      ++unsplit;
      option.kind = unsplit == 1 && kind ? TilingOption::Reduction : TilingOption::Ordered;
      if (kind && map.isProjectedPermutation())
        option.reductions.push_back(*kind);
    }
  }
  if (option.srcOperand == op->getNumOperands())
    return std::nullopt;
  return option;
}

SmallVector<TilingOption> mlir::epic::getTilingOptions(Operation *op) {
  SmallVector<TilingOption> options;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    if (!linalgOp.hasPureTensorSemantics() || !linalgOp.getNumDpsInits())
      return {};
    auto maps = linalgOp.getIndexingMapsArray();
    for (auto [dim, iter] : llvm::enumerate(linalgOp.getIteratorTypesArray()))
      if (auto option = tilingAlong(linalgOp, maps, dim, iter == utils::IteratorType::parallel))
        options.push_back(std::move(*option));
  } else if (auto gather = dyn_cast<GatherOp>(op)) {
    auto init = dyn_cast<RankedTensorType>(gather.getInit().getType());
    if (!init || !init.getRank() || !isa<RankedTensorType>(gather.getSource().getType()))
      return {};
    TilingOption &option = options.emplace_back(TilingOption{0, gather.getIndicesMutable().getOperandNumber()});
    option.operandDims.resize(op->getNumOperands());
    option.operandDims[option.srcOperand] = 0;
    option.operandDims[gather.getInitMutable().getOperandNumber()] = 0;
  } else if (auto compact = dyn_cast<CompactOp>(op)) {
    auto *input = packScanOperand(compact);
    if (!input)
      return {};
    TilingOption &option = options.emplace_back(TilingOption{0, input->getOperandNumber()});
    option.operandDims.resize(op->getNumOperands());
    std::fill_n(option.operandDims.begin(), compact.getIns().size(), 0);
  }
  return options;
}

OpOperand *mlir::epic::packScanOperand(CompactOp compact, int64_t rank) {
  OpOperand *flags = compact.getFlagsOperand();
  OpOperand *input = compact.hasValues() ? compact.getSourceOperand() : flags;
  if (compact.getBase() || !flags || !input)
    return nullptr;
  auto type = dyn_cast<RankedTensorType>(input->get().getType());
  return type && type.getRank() == rank ? input : nullptr;
}

bool mlir::epic::canTileAcrossWorkers(ArrayRef<TilingOption> options) {
  return llvm::any_of(options, [](const TilingOption &option) { return option.kind != TilingOption::Ordered; });
}

bool mlir::epic::canTileAcrossWorkers(Operation *op) {
  if (auto loop = dyn_cast<scf::ForOp>(op))
    return scatterSplitOf(loop).has_value();
  return canTileAcrossWorkers(getTilingOptions(op));
}
