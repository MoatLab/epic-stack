// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamBuilder.h"

#include "Analysis/DefUse.h"
#include "Analysis/TilingAnalysis.h"

#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_PREPARESTREAMS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

SmallVector<Value> emptyPackResults(OpBuilder &builder, CompactOp op, ArrayRef<OpFoldResult> shape) {
  return llvm::map_to_vector(op.getDpsInits(), [&](Value init) -> Value {
    auto sizes = init == op.getCountInit() ? shape.drop_back() : shape;
    return tensor::EmptyOp::create(builder, op.getLoc(), sizes, getElementTypeOrSelf(init));
  });
}

void packRow(PatternRewriter &builder, CompactOp op, scf::ForOp loop, ValueRange inputs,
             ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides) {
  Location loc = op.getLoc();
  auto inits = emptyPackResults(builder, op, sizes.drop_front());
  Value values = op.hasValues() ? inits.front() : Value();
  auto packed = CompactOp::create(builder, loc, TypeRange(inits), inputs, values, inits[inits.size() - 2],
                                  inits.back(), op.getBase());
  builder.inlineRegionBefore(op.getPayload(), packed.getPayload(), packed.getPayload().end());
  copyEpicAttributes(op, packed);

  SmallVector<Value> updated;
  for (auto [accumulator, part] : llvm::zip_equal(loop.getRegionIterArgs(), packed->getResults())) {
    unsigned leadingDims = cast<RankedTensorType>(accumulator.getType()).getRank();
    if (leadingDims == 1) {
      Value scalar = tensor::ExtractOp::create(builder, loc, part, ValueRange());
      updated.push_back(tensor::InsertOp::create(builder, loc, scalar, accumulator, loop.getInductionVar()));
      continue;
    }
    updated.push_back(tensor::InsertSliceOp::create(
        builder, loc, part, accumulator, offsets.take_front(leadingDims),
        sizes.take_front(leadingDims), strides.take_front(leadingDims)));
  }
  scf::YieldOp::create(builder, loc, updated);
}

LogicalResult compactRowsInLoop(CompactOp compact, PatternRewriter &rewriter) {
  auto *input = packScanOperand(compact, 2);
  if (!input)
    return failure();
  auto loop = input->get().getDefiningOp<scf::ForOp>();
  if (!loop || loop->getBlock() != compact->getBlock())
    return failure();
  auto result = cast<OpResult>(input->get());
  auto init = loop.getInitArgs()[result.getResultNumber()].getDefiningOp<tensor::EmptyOp>();
  if (!init)
    return failure();

  if (!isConstantIntValue(loop.getLowerBound(), 0) || !isConstantIntValue(loop.getStep(), 1) ||
      !isDimSizeOf(loop.getUpperBound(), init, 0))
    return failure();
  auto isRow = [&](auto slice) {
    auto offsets = slice.getMixedOffsets();
    auto dropped = slice.getDroppedDims();
    return offsets.size() == 2 && offsets.front() == OpFoldResult(loop.getInductionVar()) &&
           isConstantIntValue(offsets[1], 0) && slice.hasUnitStride() && dropped.count() == 1 &&
           dropped.test(0) && isDimSizeOf(slice.getMixedSizes().back(), init, 1);
  };

  SmallVector<tensor::InsertSliceOp, 2> inserts;
  for (auto [output, arg, value] :
       llvm::zip_equal(loop.getResults(), loop.getRegionIterArgs(), loop.getYieldedValues())) {
    if (!llvm::is_contained(compact.getIns(), output) || hasDataUsers(output, compact))
      return failure();
    auto insert = value.getDefiningOp<tensor::InsertSliceOp>();
    if (!insert || !insert->hasOneUse() || insert.getDest() != arg || !arg.hasOneUse() || !isRow(insert))
      return failure();
    inserts.push_back(insert);
  }
  SmallVector<Value> rows;
  for (Value in : compact.getIns()) {
    if (in.getDefiningOp() == loop) {
      rows.push_back(inserts[cast<OpResult>(in).getResultNumber()].getSource());
      continue;
    }
    auto slices = loop.getBody()->getOps<tensor::ExtractSliceOp>();
    auto row = llvm::find_if(slices, [&](tensor::ExtractSliceOp slice) {
      return slice.getSource() == in && isRow(slice);
    });
    if (row == slices.end())
      return failure();
    rows.push_back(*row);
  }

  Location loc = compact.getLoc();
  rewriter.setInsertionPoint(loop);
  auto inits = emptyPackResults(rewriter, compact, init.getMixedSizes());
  auto newLoop = scf::ForOp::create(rewriter, loc, loop.getLowerBound(), loop.getUpperBound(),
                                    loop.getStep(), inits);
  Block *body = newLoop.getBody();
  rewriter.replaceAllUsesWith(loop.getInductionVar(), newLoop.getInductionVar());
  for (Operation &op : llvm::make_early_inc_range(loop.getBody()->without_terminator()))
    if (!llvm::is_contained(inserts, &op))
      op.moveBefore(body, body->end());
  rewriter.setInsertionPointToEnd(body);
  auto row = inserts[result.getResultNumber()];
  packRow(rewriter, compact, newLoop, rows, row.getMixedOffsets(), row.getMixedSizes(), row.getMixedStrides());

  for (auto [output, initial] : llvm::zip_equal(loop.getResults(), loop.getInitArgs()))
    redirectDimUsers(rewriter, output, initial);
  rewriter.replaceOp(compact, newLoop.getResults());
  rewriter.eraseOp(loop);
  return success();
}

LogicalResult decomposeCompact(CompactOp op, PatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(op.getIndicesInit().getType());
  if (!type || type.getRank() < 2)
    return failure();
  int64_t rank = type.getRank();
  Location loc = op.getLoc();

  auto sizes = windowSizes(rewriter, loc, op.getIndicesInit(), 0, rewriter.getIndexAttr(1));
  SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
  auto rowTypeOf = [](Value whole) {
    auto type = cast<RankedTensorType>(whole.getType());
    return RankedTensorType::get(type.getShape().drop_front(), type.getElementType());
  };

  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value numRows = getValueOrCreateConstantIndexOp(
      rewriter, loc, tensor::getMixedSize(rewriter, loc, op.getIndicesInit(), 0));
  auto loop = scf::ForOp::create(rewriter, loc, zero, numRows, one, op.getDpsInits());
  rewriter.setInsertionPointToStart(loop.getBody());
  SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
  offsets.front() = loop.getInductionVar();
  auto rowOf = [&](Value whole) -> Value {
    return tensor::ExtractSliceOp::create(rewriter, loc, rowTypeOf(whole), whole, offsets, sizes, strides);
  };
  auto inputs = llvm::map_to_vector(op.getIns(), rowOf);
  packRow(rewriter, op, loop, inputs, offsets, sizes, strides);
  rewriter.replaceOp(op, loop->getResults());
  return success();
}

// Fuse independent scalar reductions before placement splits a scan into tasks.
static void groupFlashReductions(func::FuncOp func) {
  llvm::MapVector<Value, SmallVector<std::pair<linalg::ReduceOp, CombineKind>>> scans;
  OpBuilder builder(func.getContext());
  for (auto reduce : func.getOps<linalg::ReduceOp>()) {
    auto kind = reductionKind(reduce);
    if (!kind || !reduce->hasOneUse() || !isa<tensor::ExtractOp>(*reduce->user_begin()))
      continue;
    Value source = reduce.getInputs().front();
    auto type = dyn_cast<RankedTensorType>(source.getType());
    if (!type || type.getRank() != 1 || !type.isDynamicDim(0) || !type.getElementType().isInteger() ||
        !inFlash(source) || !cast<tensor::ExtractOp>(*reduce->user_begin()).getIndices().empty())
      continue;
    if (auto flags = dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(reduce.getCombiner().front().front());
        flags && (flags.hasNoUnsignedWrap() || flags.hasNoSignedWrap()))
      continue;
    auto fill = reduce.getInits().front().getDefiningOp<linalg::FillOp>();
    Attribute init;
    if (fill && matchPattern(fill.getInputs().front(), m_Constant(&init)) &&
        init == arith::getIdentityValueAttr(*kind, type.getElementType(), builder, reduce.getLoc()))
      scans[source].emplace_back(reduce, *kind);
  }

  for (auto &[source, group] : scans) {
    if (group.size() < 2)
      continue;
    StreamOperands operands{source};
    builder.setInsertionPoint(group.front().first);
    for (auto [reduce, kind] : group) {
      Value init = arith::getIdentityValue(kind, getElementTypeOrSelf(source), builder, reduce.getLoc());
      operands.inits.push_back(init);
      operands.combiners.push_back(arith::AtomicRMWKindAttr::get(func.getContext(), kind));
    }
    Location loc = group.front().first.getLoc();
    auto stream = createStream(builder, loc, operands, 0);
    builder.setInsertionPointToStart(stream.getBody());
    SmallVector<Value> yields;
    for (auto [scan, acc, init, result] :
         llvm::zip_equal(group, stream.getIterArgs(), operands.inits, stream.getResults())) {
      auto [reduce, kind] = scan;
      auto extract = cast<tensor::ExtractOp>(*reduce->user_begin());
      auto type = cast<RankedTensorType>(reduce->getResult(0).getType());
      Value empty = tensor::EmptyOp::create(builder, loc, type.getShape(), type.getElementType());
      auto fill = linalg::FillOp::create(builder, loc, init, empty);
      IRMapping mapping;
      mapping.map(source, stream.getTile());
      mapping.map(reduce.getInits().front(), fill->getResult(0));
      builder.clone(*reduce, mapping);
      Value part = builder.clone(*extract, mapping)->getResult(0);
      yields.push_back(arith::getReductionOp(kind, builder, loc, acc, part));
      extract.getResult().replaceAllUsesWith(result);
    }
    YieldOp::create(builder, loc, yields);
  }
}

// The row dimension may size temporary vectors, but must not affect their values.
bool isRowLocal(Operation &op, scf::ForOp loop) {
  auto local = [&](Value value) { return definedWithin(value, loop); };
  if (auto read = dyn_cast<tensor::ExtractOp>(op))
    return !local(read.getTensor()) && !inFlash(read.getTensor());
  if (auto cast = dyn_cast<arith::IndexCastOp>(op))
    return !isa<ShapedType>(cast.getType());
  if (auto dim = dyn_cast<tensor::DimOp>(op))
    return local(dim.getSource()) && llvm::all_of(dim->getUsers(), llvm::IsaPred<tensor::EmptyOp>);
  if (isa<tensor::EmptyOp>(op))
    return llvm::all_of(op.getUses(), overwritesInit);
  auto map = dyn_cast<linalg::LinalgOp>(op);
  if (!map || !linalg::isElementwise(map))
    return false;
  return llvm::all_of(op.getOpOperands(), [&](OpOperand &use) {
    Value value = use.get();
    if (!overwritesInit(use))
      return local(value);
    auto type = dyn_cast<RankedTensorType>(value.getType());
    return type && type.getRank() == 1 && type.isDynamicDim(0) &&
           isDimSizeOf(dimSizeOf(value, 0), loop.getInitArgs().front(), 0);
  });
}

Value columnScanSource(scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() != 1 || !definedWithin(loop.getYieldedValues().front(), loop))
    return {};
  Value init = loop.getInitArgs().front();
  auto type = dyn_cast<RankedTensorType>(init.getType());
  if (!type || type.getRank() != 1 || !type.isDynamicDim(0) || inFlash(init))
    return {};
  Value table;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
      if (table && slice.getSource() != table)
        return {};
      table = slice.getSource();
      if (!inFlash(table) || definedWithin(table, loop) || slice.getSourceType().getRank() != 2 ||
          slice.getSourceType().isDynamicDim(1) || slice.getType().getShape() != type.getShape() ||
          !slice.isDynamicSize(0) || !slice.hasUnitStride() || !isConstantIntValue(slice.getMixedOffsets()[0], 0) ||
          !isDimSizeOf(slice.getMixedSizes()[0], table, 0) || !isConstantIntValue(slice.getMixedSizes()[1], 1))
        return {};
    } else if (!isRowLocal(op, loop)) {
      return {};
    }
  }
  return table && isDimSizeOf(dimSizeOf(table, 0), init, 0) ? table : Value{};
}

void interchangeColumnScans(func::FuncOp func) {
  for (auto loop : llvm::make_early_inc_range(func.getOps<scf::ForOp>())) {
    Value table = columnScanSource(loop);
    if (!table)
      continue;
    OpBuilder builder(loop);
    StreamOperands operands{table};
    operands.addWindow(loop.getInitArgs().front(), 0);
    auto stream = createStream(builder, loop.getLoc(), operands, 0);
    loop.getResult(0).replaceAllUsesWith(stream->getResult(0));
    loop.getInitArgsMutable().assign(stream.getWindowArgs());
    loop->moveBefore(stream.getBody(), stream.getBody()->end());
    builder.setInsertionPoint(loop);
    Value length = stream.createTileLength(builder, loop.getLoc());
    for (auto slice : loop.getOps<tensor::ExtractSliceOp>()) {
      slice.getSourceMutable().assign(stream.getTile());
      slice.getSizesMutable()[0].set(length);
    }
    for (auto map : loop.getOps<linalg::LinalgOp>())
      for (OpOperand &init : map.getDpsInitsMutable())
        if (overwritesInit(init))
          init.set(emptyWindow(builder, map.getLoc(), init.get(), 0, length));
    builder.setInsertionPointAfter(loop);
    YieldOp::create(builder, loop.getLoc(), loop.getResults());
  }
}

void inferCombiners(StreamOp stream) {
  if (stream.getRead() || stream.isReduction() || stream.getIterInits().empty())
    return;
  SmallVector<Attribute> kinds;
  for (OpOperand &init : stream.getIterInitsMutable()) {
    auto kind = reductionKind(stream.tieOf(init));
    if (!kind)
      return;
    kinds.push_back(arith::AtomicRMWKindAttr::get(stream.getContext(), *kind));
  }
  stream.setCombineAttr(ArrayAttr::get(stream.getContext(), kinds));
}

struct PrepareStreamsPass : public epic::impl::PrepareStreamsBase<PrepareStreamsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add(compactRowsInLoop, 2).add(decomposeCompact);
    FrozenRewritePatternSet frozen(std::move(patterns));
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    for (func::FuncOp funcOp : getOperation().getOps<func::FuncOp>()) {
      funcOp.walk(inferCombiners);
      groupFlashReductions(funcOp);
      auto targetOps = collectOps<CompactOp, Operation *>(funcOp);
      if (failed(applyOpPatternsGreedily(targetOps, frozen, config)))
        return signalPassFailure();
      eraseDeadOps(funcOp);
      interchangeColumnScans(funcOp);
    }
  }
};

}
