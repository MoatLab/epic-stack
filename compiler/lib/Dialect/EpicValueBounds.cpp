// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicDialect.h"
#include "Epic/EpicOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::epic;
using presburger::BoundType;

ValueBoundsConstraintSet::Variable mlir::epic::dimSizeOf(Value value, int64_t dim) {
  auto type = cast<ShapedType>(value.getType());
  if (type.isDynamicDim(dim))
    return {value, dim};
  return {Builder(value.getContext()).getIndexAttr(type.getDimSize(dim))};
}

bool mlir::epic::isDimSizeOf(const ValueBoundsConstraintSet::Variable &size, Value value, int64_t dim) {
  return ValueBoundsConstraintSet::compare(size, ValueBoundsConstraintSet::EQ, dimSizeOf(value, dim));
}

std::optional<int64_t>
mlir::epic::constantBound(BoundType boundType, const ValueBoundsConstraintSet::Variable &var,
                          ValueBoundsConstraintSet::StopConditionFn stop) {
  ValueBoundsOptions opts;
  opts.closedUB = true;
  FailureOr<int64_t> bound = ValueBoundsConstraintSet::computeConstantBound(boundType, var, stop, opts);
  if (failed(bound))
    return std::nullopt;
  return *bound;
}

std::optional<int64_t> mlir::epic::constantDelta(
    const ValueBoundsConstraintSet::Variable &from, const ValueBoundsConstraintSet::Variable &to,
    ValueBoundsConstraintSet::StopConditionFn stop) {
  MLIRContext *ctx = from.getContext();
  AffineMap difference = AffineMap::get(2, 0, getAffineDimExpr(1, ctx) - getAffineDimExpr(0, ctx));
  FailureOr<int64_t> delta = ValueBoundsConstraintSet::computeConstantBound(
      BoundType::EQ, ValueBoundsConstraintSet::Variable(difference, ArrayRef{from, to}), stop);
  if (failed(delta))
    return std::nullopt;
  return *delta;
}

namespace {

template <typename Impl, typename OpTy>
using EpicValueBoundsModel = ValueBoundsOpInterface::ExternalModel<Impl, OpTy>;

ValueBoundsConstraintSet::StopConditionFn iterArgStop(Operation *op) {
  return [op](Value value, std::optional<int64_t>, ValueBoundsConstraintSet &) {
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg)
      return false;
    Operation *owner = arg.getOwner()->getParentOp();
    if (!owner->isAncestor(op))
      return false;
    if (sequentialLoopBounds(owner))
      return arg.getArgNumber() > 0;
    auto stream = dyn_cast<StreamOp>(owner);
    return stream && !stream.isReduction() && llvm::is_contained(stream.getIterArgs(), arg);
  };
}

void addBound(ValueBoundsConstraintSet &cstr, BoundType boundType, Value value,
              std::optional<int64_t> dim, AffineExpr bound) {
  auto builder = cstr.bound(value);
  if (dim)
    builder[*dim]; // selects the dimension for the bound below
  if (boundType == BoundType::UB)
    builder <= bound;
  else
    builder >= bound;
}

void joinConstBound(ValueBoundsConstraintSet &cstr, BoundType boundType, Value value,
                    std::optional<int64_t> dim, ArrayRef<ValueBoundsConstraintSet::Variable> sides,
                    Operation *op) {
  ValueBoundsConstraintSet::StopConditionFn stop = iterArgStop(op);
  std::optional<int64_t> joined;
  for (const ValueBoundsConstraintSet::Variable &side : sides) {
    std::optional<int64_t> bound = constantBound(boundType, side, stop);
    if (!bound)
      return;
    if (!joined)
      joined = *bound;
    else if (boundType == BoundType::UB)
      joined = std::max(*joined, *bound);
    else
      joined = std::min(*joined, *bound);
  }
  addBound(cstr, boundType, value, dim, cstr.getExpr(*joined));
}

template <typename OpTy, BoundType towardSides>
struct ExtremumBounds : public EpicValueBoundsModel<ExtremumBounds<OpTy, towardSides>, OpTy> {
  void populateBoundsForIndexValue(Operation *op, Value value, ValueBoundsConstraintSet &cstr) const {
    AffineMap map = cast<OpTy>(op).getMap();
    SmallVector<AffineExpr> operands = llvm::map_to_vector(
        op->getOperands(), [&](Value v) { return cstr.getExpr(v); });
    ArrayRef<AffineExpr> all(operands);
    SmallVector<ValueBoundsConstraintSet::Variable> sides;
    for (unsigned i = 0; i < map.getNumResults(); ++i) {
      addBound(cstr, towardSides, value, std::nullopt,
               map.getResult(i).replaceDimsAndSymbols(
                   all.take_front(map.getNumDims()), all.drop_front(map.getNumDims())));
      sides.emplace_back(map.getSubMap({i}), op->getOperands());
    }
    BoundType away = towardSides == BoundType::UB ? BoundType::LB : BoundType::UB;
    joinConstBound(cstr, away, value, std::nullopt, sides, op);
  }
};

template <typename LoopOp> struct ForBounds : public EpicValueBoundsModel<ForBounds<LoopOp>, LoopOp> {
  static void populateCarried(LoopLikeOpInterface loop, Value value, std::optional<int64_t> dim,
                              ValueBoundsConstraintSet &cstr) {
    unsigned iterIdx;
    if (auto arg = dyn_cast<BlockArgument>(value))
      iterIdx = arg.getArgNumber() - 1;
    else
      iterIdx = cast<OpResult>(value).getResultNumber();
    Value init = loop.getInits()[iterIdx];
    if (isa<TensorType>(init.getType())) {
      cstr.bound(value)[*dim] == cstr.getExpr(init, dim);
      return;
    }
    Value carried = loop.getRegionIterArgs()[iterIdx];
    Value next = loop.getYieldedValues()[iterIdx];
    std::optional<int64_t> step = 0;
    if (next != carried)
      step = constantDelta({carried, dim}, {next, dim}, iterArgStop(loop));
    if (!step) {
      for (BoundType boundType : {BoundType::UB, BoundType::LB})
        joinConstBound(cstr, boundType, value, dim, {{init, dim}, {next, dim}}, loop);
      return;
    }
    if (*step <= 0)
      addBound(cstr, BoundType::UB, value, dim, cstr.getExpr(init, dim));
    if (*step >= 0)
      addBound(cstr, BoundType::LB, value, dim, cstr.getExpr(init, dim));
  }

  void populateBoundsForIndexValue(Operation *op, Value value, ValueBoundsConstraintSet &cstr) const {
    auto loop = cast<LoopLikeOpInterface>(op);
    auto arg = dyn_cast<BlockArgument>(value);
    bool isInductionVar = arg && arg.getArgNumber() == 0;
    if (isInductionVar) {
      cstr.bound(value) >= *loop.getSingleLowerBound();
      cstr.bound(value) < *loop.getSingleUpperBound();
      return;
    }
    populateCarried(loop, value, std::nullopt, cstr);
  }
  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    populateCarried(cast<LoopLikeOpInterface>(op), value, dim, cstr);
  }
};

struct StreamBounds : public EpicValueBoundsModel<StreamBounds, StreamOp> {
  static AffineExpr tileDimSize(StreamOp stream, ValueBoundsConstraintSet &cstr) {
    return cstr.getExpr(stream.getTile(), stream.getDim());
  }

  static void populateTileLength(StreamOp stream, ValueBoundsConstraintSet &cstr) {
    Value tile = stream.getTile();
    int64_t dim = stream.getDim();
    cstr.bound(tile)[dim] >= 1;
    cstr.bound(tile)[dim] <= cstr.getExpr(stream.getSource(), dim);
    std::optional<uint64_t> logicalLen = stream.getLogicalLen();
    if (!logicalLen)
      logicalLen = stream.getChunk();
    if (logicalLen)
      cstr.bound(tile)[dim] <= static_cast<int64_t>(*logicalLen);
  }

  void populateBoundsForIndexValue(Operation *op, Value value, ValueBoundsConstraintSet &cstr) const {
    auto stream = cast<StreamOp>(op);
    if (stream.isMaskLengthArg(value)) {
      cstr.bound(value) == tileDimSize(stream, cstr);
      return;
    }
    bool isOffset = value == stream.getOffset() || (stream.isMasked() && value == stream.getMaskOffsetArg());
    if (!isOffset)
      return;
    cstr.bound(value) >= 0;
    if (Value rows = stream.getRows()) {
      cstr.bound(value) < cstr.getExpr(rows, 0);
      return;
    }
    cstr.bound(value) <= cstr.getExpr(stream.getSource(), stream.getDim()) - tileDimSize(stream, cstr);
  }

  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    auto stream = cast<StreamOp>(op);
    if (auto result = dyn_cast<OpResult>(value)) {
      if (stream.isBufferForm())
        return;
      cstr.bound(value)[dim] == cstr.getExpr(stream.tieOf(result).initOperand->get(), dim);
      return;
    }
    if (stream.isMaskArg(value)) {
      cstr.bound(value)[dim] == tileDimSize(stream, cstr);
      return;
    }
    auto tie = stream.getBodyArgTie(value);
    if (!tie)
      return;
    if (tie->slicedDim() != dim)
      cstr.bound(value)[dim] == cstr.getExpr(tie->initOperand->get(), dim);
    else if (tie->kind == StreamOperandKind::source)
      populateTileLength(stream, cstr);
    else
      cstr.bound(value)[dim] == tileDimSize(stream, cstr);
  }
};

struct ToTensorBounds : public EpicValueBoundsModel<ToTensorBounds, bufferization::ToTensorOp> {
  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    cstr.bound(value)[dim] == cstr.getExpr(cast<bufferization::ToTensorOp>(op).getBuffer(), dim);
  }
};

struct CallExternalBounds : public EpicValueBoundsModel<CallExternalBounds, CallExternalOp> {
  // The interface's default is llvm_unreachable; an index result gets no bound.
  void populateBoundsForIndexValue(Operation *, Value, ValueBoundsConstraintSet &) const {}
  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    auto call = cast<CallExternalOp>(op);
    OpOperand &tied = call.getWrittenOperand(cast<OpResult>(value));
    cstr.bound(value)[dim] == cstr.getExpr(tied.get(), dim);
  }
};

template <typename OpTy>
struct DynamicSizeBounds : public EpicValueBoundsModel<DynamicSizeBounds<OpTy>, OpTy> {
  void populateBoundsForIndexValue(Operation *, Value, ValueBoundsConstraintSet &) const {}
  void populateBoundsForShapedValueDim(Operation *, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    if (Value size = explicitDimSize(value, dim))
      cstr.bound(value)[dim] == cstr.getExpr(size);
  }
};
}

void mlir::epic::registerValueBoundsModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, bufferization::BufferizationDialect *) {
    bufferization::ToTensorOp::attachInterface<ToTensorBounds>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, func::FuncDialect *) {
    func::FuncOp::attachInterface<DynamicSizeBounds<func::FuncOp>>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, affine::AffineDialect *) {
    affine::AffineMinOp::attachInterface<ExtremumBounds<affine::AffineMinOp, BoundType::UB>>(*ctx);
    affine::AffineMaxOp::attachInterface<ExtremumBounds<affine::AffineMaxOp, BoundType::LB>>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, scf::SCFDialect *) {
    scf::ForOp::attachInterface<ForBounds<scf::ForOp>>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, memref::MemRefDialect *) {
    memref::ViewOp::attachInterface<DynamicSizeBounds<memref::ViewOp>>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, EpicDialect *) {
    StreamOp::attachInterface<StreamBounds>(*ctx);
    PipelinedForOp::attachInterface<ForBounds<PipelinedForOp>>(*ctx);
    CallExternalOp::attachInterface<CallExternalBounds>(*ctx);
    TieDimsOp::attachInterface<DynamicSizeBounds<TieDimsOp>>(*ctx);
    SlotRefOp::attachInterface<DynamicSizeBounds<SlotRefOp>>(*ctx);
  });
}
