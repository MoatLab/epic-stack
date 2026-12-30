// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamBuilder.h"

#include "Analysis/DefUse.h"
#include "Analysis/LoopDependence.h"
#include "Analysis/WorkflowGraph.h"
#include "Transforms/TensorRewrites.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::epic;

Value mlir::epic::emptyWindow(OpBuilder &builder, Location loc, Value whole, int64_t dim, Value length) {
  auto sizes = windowSizes(builder, loc, whole, dim, length);
  return tensor::EmptyOp::create(builder, loc, sizes, getElementTypeOrSelf(whole));
}

void mlir::epic::redirectDimUsers(RewriterBase &rewriter, Value result, Value init) {
  for (Operation *user : llvm::make_early_inc_range(result.getUsers()))
    if (auto dim = dyn_cast<tensor::DimOp>(user)) {
      std::optional<int64_t> idx = dim.getConstantIndex();
      if (Value size = idx ? explicitDimSize(init, *idx) : Value())
        rewriter.replaceOp(dim, size);
      else
        rewriter.modifyOpInPlace(dim, [&] { dim.getSourceMutable().assign(init); });
    }
}

StreamOp mlir::epic::createStream(OpBuilder &builder, Location loc, const StreamOperands &operands,
                                  int64_t dim, IntegerAttr logicalLen) {
  SmallVector<Type> resultTypes;
  for (const auto *group : {&operands.windows, &operands.inits, &operands.packs})
    llvm::append_range(resultTypes, ValueRange(*group).getTypes());
  if (operands.packCount)
    resultTypes.push_back(operands.packCount.getType());
  auto stream = StreamOp::create(
      builder, loc, resultTypes, operands.src, operands.windows, operands.inits,
      operands.packs, operands.packCount, Value(), dim, logicalLen, operands.windowDims,
      builder.getArrayAttr(operands.combiners), IntegerAttr(), IntegerAttr(), StreamReadAttr(),
      IntegerAttr(), IntegerAttr(), IntegerAttr(), false);
  stream.addBody();
  return stream;
}

TransferOp mlir::epic::createTransferToEmpty(OpBuilder &builder, Location loc, Value src, Value mask) {
  Value dest = emptyTensorLike(builder, loc, src);
  return TransferOp::create(builder, loc, dest.getType(), src, dest, mask, IntegerAttr());
}

static StreamOp wrapInReadLoop(StreamOp worker) {
  OpBuilder builder(worker);
  StreamOp batch = builder.cloneWithoutRegions(worker);
  batch.removeLogicalLenAttr();
  Block &body = batch.addBody();
  worker.replaceAllUsesWith(batch.getResults());
  worker->moveBefore(&body, body.end());
  for (auto [outer, inner] : llvm::zip_equal(batch.getResults(), worker.getResults())) {
    Value init = batch.tieOf(outer).arg();
    worker.tieOf(inner).initOperand->set(init);
    inner.setType(init.getType());
  }
  builder.setInsertionPointAfter(worker);
  YieldOp::create(builder, worker.getLoc(), worker.getResults());
  return batch;
}

void mlir::epic::insertTileRead(StreamOp compute, int64_t batchRows, bool separate) {
  StreamOp batch = separate ? wrapInReadLoop(compute) : compute;
  batch.setChunk(batchRows);
  batch.setNumWorkers(1);
  Location loc = batch.getLoc();
  IRRewriter builder(batch.getContext());
  builder.setInsertionPointToStart(batch.getBody());
  BlockArgument maskArg = compute.isMasked() ? compute.getMaskArg() : BlockArgument();
  Value mask;
  if (maskArg) {
    Block &predicate = compute.getMask().front();
    Operation *yield = predicate.getTerminator();
    Value length = batch.createTileLength(builder, loc);
    builder.inlineBlockBefore(&predicate, batch.getBody(), builder.getInsertionPoint(),
                              {batch.getOffset(), length});
    mask = yield->getOperand(0);
    yield->erase();
  }
  TransferOp read = createTransferToEmpty(builder, loc, batch.getTile(), mask);
  if (batch == compute) {
    batch.getTile().replaceUsesWithIf(read.getResult(), [&](OpOperand &use) {
      return use.getOwner() != read && !isa<tensor::DimOp>(use.getOwner());
    });
  } else {
    compute.getSourceMutable().set(read.getResult());
    compute.getTile().setType(compute.getTileType());
    builder.setInsertionPointToStart(compute.getBody());
    if (!compute.getOffset().use_empty()) {
      auto absolute = arith::AddIOp::create(builder, loc, batch.getOffset(), compute.getOffset());
      compute.getOffset().replaceAllUsesExcept(absolute, absolute);
    }
    if (mask)
      mask = sliceAlongDim(builder, loc, mask, 0, compute.getOffset(), compute.createTileLength(builder, loc));
  }
  if (maskArg) {
    maskArg.replaceAllUsesWith(mask);
    compute.getBody()->eraseArgument(maskArg.getArgNumber());
  }
}

static OpOperand &indexOperandOf(Operation *access, unsigned dim) {
  if (auto slice = dyn_cast<OffsetSizeAndStrideOpInterface>(access))
    return access->getOpOperand(slice.getIndexOfDynamicOffset(dim));
  if (auto elem = dyn_cast<tensor::ExtractOp>(access))
    return elem.getIndicesMutable()[dim];
  return cast<tensor::InsertOp>(access).getIndicesMutable()[dim];
}

void mlir::epic::createScatterStream(scf::ForOp loop, const ScatterSplit &split) {
  const CarryAccess &first = split.writes.front();
  StreamOperands operands{loop.getInitArgs()[first.pos]};
  for (const CarryAccess &carry : split.writes)
    operands.addWindow(loop.getInitArgs()[carry.pos], carry.dim);
  int64_t unit = split.chunkUnit;

  Location loc = loop.getLoc();
  OpBuilder builder(loop);
  IntegerAttr unitAttr;
  if (unit != 1)
    unitAttr = builder.getI64IntegerAttr(unit);
  StreamOp stream = createStream(builder, loc, operands, first.dim, unitAttr);
  copyEpicAttributes(loop, stream);

  builder.setInsertionPointToStart(stream.getBody());
  ValueRange windowArgs = stream.getWindowArgs();
  Value offset = stream.getOffset();
  Value windowEnd = arith::AddIOp::create(
      builder, loc, offset, tensor::DimOp::create(builder, loc, windowArgs.front(), first.dim));
  auto iterOf = [&](Value elem) -> Value {
    if (split.inductionCoefficient == 1)
      return elem;
    return arith::CeilDivSIOp::create(
        builder, loc, elem, arith::ConstantIndexOp::create(builder, loc, split.inductionCoefficient));
  };
  Value low = arith::MaxSIOp::create(builder, loc, loop.getLowerBound(), iterOf(offset));
  Value high = arith::MinSIOp::create(builder, loc, loop.getUpperBound(), iterOf(windowEnd));
  SmallVector<Value> results(loop.getInitArgs());
  for (auto [carry, result] : llvm::zip_equal(split.writes, stream.getResults()))
    results[carry.pos] = result;
  loop->replaceAllUsesWith(results);

  loop->moveBefore(stream.getBody(), stream.getBody()->end());
  loop->setDiscardableAttrs(ArrayRef<NamedAttribute>());
  loop.setLowerBound(low);
  loop.setUpperBound(high);
  SmallVector<Value> next;
  for (auto [carry, window, init] : llvm::zip_equal(split.writes, windowArgs, operands.windows)) {
    unsigned pos = carry.pos;
    loop.getInitArgsMutable()[pos].set(window);
    loop.getRegionIterArgs()[pos].setType(window.getType());
    loop.getResult(pos).setType(window.getType());
    next.push_back(loop.getResult(pos));
    for (Operation *access : carry.accesses) {
      if (auto dimOp = dyn_cast<tensor::DimOp>(access)) {
        OpBuilder outside(stream);
        dimOp.replaceAllUsesWith(
            tensor::DimOp::create(outside, loc, init, *dimOp.getConstantIndex()).getResult());
        dimOp.erase();
        continue;
      }
      OpOperand &idx = indexOperandOf(access, carry.dim);
      OpBuilder at(access);
      idx.set(arith::SubIOp::create(at, loc, idx.get(), offset));
      if (auto write = dyn_cast<DestinationStyleOpInterface>(access))
        write->getResult(0).setType(write.getDpsInits()[0].getType());
    }
  }

  builder.setInsertionPointAfter(loop);
  YieldOp::create(builder, loc, next);
}

namespace {

bool canCollapse(Operation *member) {
  if (!isa<linalg::GenericOp, linalg::MapOp>(member))
    return false;
  auto op = cast<linalg::LinalgOp>(member);
  return op.getNumLoops() > 1 && !op.hasIndexSemantics() && llvm::all_equal(op.getIteratorTypesArray()) &&
         llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.getNumResults() == 0 || map.isIdentity(); }) &&
         llvm::all_of(op->getResultTypes(), [](Type type) {
           return cast<RankedTensorType>(type).getNumDynamicDims() <= 1;
         });
}

void placeReshape(RankedTensorValue reshaped, Value src) {
  reshaped.setType(withLocation(reshaped.getType(), getValueLocation(src)));
}

linalg::GenericOp collapseLoops(linalg::LinalgOp linalgOp) {
  IRRewriter rewriter(linalgOp.getContext());
  linalg::GenericOp genericOp = generalize(rewriter, linalgOp);
  Operation *op = genericOp.getOperation();
  ReassociationIndices allLoops = llvm::to_vector(llvm::seq<int64_t>(0, genericOp.getNumLoops()));

  rewriter.setInsertionPoint(op);
  linalg::CollapseResult collapsedLoops = *linalg::collapseOpIterationDims(genericOp, {allLoops}, rewriter);
  SmallVector<Value> replacements = std::move(collapsedLoops.results);
  auto collapsed = cast<linalg::GenericOp>(collapsedLoops.collapsedOp);
  llvm::SmallSetVector<tensor::CollapseShapeOp, 4> collapses;
  for (Value operand : collapsed->getOperands())
    if (auto reshape = operand.getDefiningOp<tensor::CollapseShapeOp>()) {
      placeReshape(reshape.getResult(), reshape.getSrc());
      collapses.insert(reshape);
    }

  copyEpicAttributes(op, collapsed);

  for (auto [idx, replacement] : llvm::enumerate(replacements)) {
    auto expand = replacement.getDefiningOp<tensor::ExpandShapeOp>();
    if (!expand)
      continue;
    placeReshape(expand.getResult(), op->getResult(idx));
  }

  rewriter.replaceOp(op, replacements);
  for (Value replacement : replacements)
    for (Operation *user : replacement.getUsers())
      if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(user))
        collapses.insert(collapse);
  for (tensor::CollapseShapeOp collapse : collapses) {
    auto expand = collapse.getSrc().getDefiningOp<tensor::ExpandShapeOp>();
    SmallVector<Value> folded;
    rewriter.setInsertionPoint(collapse);
    if (succeeded(rewriter.tryFold(collapse, folded)) && !folded.empty())
      rewriter.replaceOp(collapse, folded);
    if (expand && expand->use_empty())
      rewriter.eraseOp(expand);
  }
  return collapsed;
}

void collapseGroups(MutableArrayRef<StreamGroup> groups) {
  for (StreamGroup &group : groups) {
    if (!llvm::all_of(group.keys(), canCollapse))
      continue;
    for (auto &[op, option] : group.takeVector()) {
      op = collapseLoops(cast<linalg::LinalgOp>(op));
      option.iterDim = 0;
      for (auto &dim : option.operandDims)
        if (dim)
          dim = 0;
      group.try_emplace(op, std::move(option));
    }
  }
}

class GroupStreamBuilder {
public:
  explicit GroupStreamBuilder(const StreamGroup &group);

  StreamOp build();

private:
  void addResult(OpResult result, std::optional<unsigned> windowDim = {});
  StreamOp createScan(OpBuilder &builder, Location loc);

  const StreamGroup &group;
  StreamOperands operands;
  DenseMap<OpOperand *, unsigned> initSlots;
  SmallVector<OpResult> results;
};

void GroupStreamBuilder::addResult(OpResult result, std::optional<unsigned> windowDim) {
  auto initOf = [](OpResult r) {
    return cast<DestinationStyleOpInterface>(r.getOwner()).getTiedOpOperand(r);
  };
  OpOperand *init = initOf(result);
  while (group.contains(init->get().getDefiningOp()))
    init = initOf(cast<OpResult>(init->get()));

  // Results may share an initializer, but each needs its own output.
  initSlots.try_emplace(init, results.size());
  results.push_back(result);
  if (windowDim)
    operands.addWindow(init->get(), *windowDim);
}

GroupStreamBuilder::GroupStreamBuilder(const StreamGroup &group) : group(group) {
  SmallVector<OpResult> trailing;
  for (const auto &[op, option] : group) {
    if (auto compact = dyn_cast<CompactOp>(op)) {
      llvm::append_range(operands.packs, compact.getDpsInits().drop_back());
      operands.packCount = compact.getCountInit();
      llvm::append_range(trailing, compact.getResults());
      continue;
    }
    for (CombineKind kind : option.reductions)
      operands.combiners.push_back(arith::AtomicRMWKindAttr::get(op->getContext(), kind));
    auto member = cast<DestinationStyleOpInterface>(op);
    for (OpOperand &init : member.getDpsInitsMutable()) {
      auto dim = option.operandDims[init.getOperandNumber()];
      OpResult result = member.getTiedOpResult(&init);
      if (!dim) {
        operands.inits.push_back(init.get());
        trailing.push_back(result);
      } else if (llvm::any_of(result.getUsers(), [&](Operation *user) { return !group.contains(user); })) {
        addResult(result, dim);
      }
    }
  }
  for (OpResult result : trailing)
    addResult(result);
  if (operands.combiners.size() != operands.inits.size())
    operands.combiners.clear();
}

StreamOp GroupStreamBuilder::createScan(OpBuilder &builder, Location loc) {
  // Key tuning decisions by the scans that enter the group, independent of downstream consumers.
  SmallVector<Operation *> roots;
  Operation *head = group.back().first;
  Operation *flash = nullptr;
  for (const auto &[op, option] : llvm::reverse(group)) {
    Value input = op->getOperand(option.srcOperand);
    Operation *producer = input.getDefiningOp();
    if (!group.contains(producer)) {
      roots.push_back(op);
      if (!flash && inFlash(input))
        flash = op;
    } else if (op == head) {
      head = producer;
    }
  }

  Operation *leader = flash ? flash : head;
  const TilingOption &option = group.at(leader);
  operands.src = leader->getOperand(option.srcOperand);
  StreamOp stream = createStream(builder, loc, operands, *option.operandDims[option.srcOperand]);
  mergeNodeNumbers(stream, roots);
  return stream;
}

StreamOp GroupStreamBuilder::build() {
  Operation *last = group.back().first;
  Location loc = last->getLoc();
  OpBuilder builder(last);
  StreamOp stream = createScan(builder, loc);
  Block &body = *stream.getBody();
  if (Attribute placement = last->getAttr(annot::kPlacement))
    stream->setAttr(annot::kPlacement, placement);

  builder.setInsertionPointToStart(&body);
  Value length;
  auto tileLength = [&]() -> Value {
    if (!length)
      length = stream.createTileLength(builder, loc);
    return length;
  };
  IRMapping clonedValues;
  DenseMap<std::pair<Value, unsigned>, Value> slices;
  for (const auto &[op, option] : group) {
    auto member = cast<DestinationStyleOpInterface>(op);
    auto bodyOperands = llvm::map_to_vector(op->getOpOperands(), [&](OpOperand &operand) -> Value {
      Value value = operand.get();
      if (Value local = clonedValues.lookupOrNull(value))
        return local;
      auto dim = option.operandDims[operand.getOperandNumber()];
      if (member.isDpsInit(&operand)) {
        auto slot = initSlots.find(&operand);
        if (slot != initSlots.end()) {
          if (auto arg = stream.tieOf(stream->getResult(slot->second)).arg())
            return arg;
          return emptyTensorLike(builder, loc, value);
        }
        if (value.getDefiningOp<tensor::EmptyOp>() || overwritesInit(operand))
          return emptyWindow(builder, loc, value, *dim, tileLength());
      }
      if (!dim)
        return value;
      if (value == stream.getSource() && *dim == stream.getDim())
        return stream.getTile();
      Value &slice = slices[{value, *dim}];
      if (!slice)
        slice = sliceAlongDim(builder, loc, value, *dim, stream.getOffset(), tileLength());
      return slice;
    });
    auto types = llvm::map_to_vector(member.getDpsInitsMutable(), [&](OpOperand &init) {
      return bodyOperands[init.getOperandNumber()].getType();
    });
    Operation *clonedOp = mlir::clone(builder, op, types, bodyOperands);
    if (auto pack = dyn_cast<CompactOp>(clonedOp))
      pack.getBaseMutable().assign(stream.getOffset());
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(clonedOp)) {
      SmallVector<OpFoldResult> offsets(linalgOp.getNumLoops());
      offsets[option.iterDim] = stream.getOffset();
      linalg::offsetIndices(builder, linalgOp, offsets);
    }
    clonedValues.map(op->getResults(), clonedOp->getResults());
  }

  SmallVector<Value> yielded;
  for (auto [result, output] : llvm::zip_equal(results, stream->getResults())) {
    yielded.push_back(clonedValues.lookup(result));
    result.replaceAllUsesWith(output);
  }
  if (stream.getPackCount())
    yielded.back() = loadIdx(builder, loc, yielded.back(), {});
  YieldOp::create(builder, loc, yielded);
  for (Operation *op : llvm::reverse(group.keys()))
    op->erase();
  return stream;
}

}

void mlir::epic::createGroupStreams(MutableArrayRef<StreamGroup> groups) {
  collapseGroups(groups);
  llvm::SmallSetVector<Block *, 4> blocks;
  for (const StreamGroup &group : groups)
    blocks.insert(GroupStreamBuilder(group).build()->getBlock());
  for (Block *block : blocks)
    sortTopologically(block);
}
