// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/ShapedOpInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

using namespace mlir;
using namespace mlir::epic;

static SmallVector<int64_t> shapeWithDynamicDim(ShapedType type, int64_t dim) {
  SmallVector<int64_t> shape(type.getShape());
  shape[dim] = ShapedType::kDynamic;
  return shape;
}

ShapedType StreamOp::getTileType() {
  auto src = cast<RankedTensorType>(getSource().getType());
  SmallVector<int64_t> shape = shapeWithDynamicDim(src, getDim());
  if (isChannelPartitioned())
    return RankedTensorType::get(shape, src.getElementType());
  return src.clone(shape);
}

Block &StreamOp::addBody() {
  Builder builder(getContext());
  SmallVector<Type> types{builder.getIndexType(), getTileType()};
  for (auto [window, dim] : llvm::zip_equal(getWindows(), getWindowDims())) {
    auto type = cast<RankedTensorType>(window.getType());
    types.push_back(
        RankedTensorType::get(shapeWithDynamicDim(type, dim), type.getElementType(), type.getEncoding()));
  }
  llvm::append_range(types, getIterInits().getTypes());
  for (Value pack : getPacks())
    types.push_back(RankedTensorType::get({ShapedType::kDynamic}, getElementTypeOrSelf(pack)));
  if (isMasked())
    types.push_back(getMask().front().getTerminator()->getOperand(0).getType());
  Block *body = new Block();
  getRegion().push_back(body);
  body->addArguments(types, SmallVector<Location>(types.size(), getLoc()));
  return *body;
}

MemRefType StreamOp::getTileBufferType(Attribute destSpace) {
  ShapedType src = getSource().getType();
  SmallVector<int64_t> shape = shapeWithDynamicDim(src, getDim());
  auto identity = MemRefType::get(shape, src.getElementType(), AffineMap(), destSpace);
  if (isWholeLogicalTile())
    return identity;
  return stridedViewType(identity, std::nullopt);
}

Value StreamOp::createTileLength(OpBuilder &builder, Location loc) {
  return tensor::DimOp::create(builder, loc, getTile(), getDim());
}

StreamTie StreamOp::tieOf(OpOperand &init) {
  unsigned number = init.getOperandNumber();
  if (number == 0)
    return {&init, StreamOperandKind::source};
  unsigned pos = number - 1;
  for (auto [kind, count] :
       {std::pair{StreamOperandKind::window, getWindows().size()},
        std::pair{isReduction() ? StreamOperandKind::reduction : StreamOperandKind::carry, getIterInits().size()},
        std::pair{StreamOperandKind::pack, getPacks().size()}}) {
    if (pos < count)
      return {&init, kind, pos};
    pos -= count;
  }
  if (getRows() && number == getNumOperands() - 1)
    return {&init, StreamOperandKind::rows};
  return {&init, StreamOperandKind::count};
}

OpResult StreamTie::result() const {
  if (!isDestination())
    return {};
  StreamOp owner = stream();
  if (!owner.isBufferForm())
    return owner->getResult(initOperand->getOperandNumber() - 1);
  if (isa<ShapedType>(initOperand->get().getType()))
    return {};
  unsigned index = llvm::count_if(owner.getIterInits().take_front(pos), [](Value init) {
    return !isa<ShapedType>(init.getType());
  });
  return owner->getResult(index);
}

BlockArgument StreamTie::arg() const {
  if (kind == StreamOperandKind::count || kind == StreamOperandKind::rows)
    return nullptr;
  return stream().getBody()->getArgument(initOperand->getOperandNumber() + 1);
}

std::optional<int64_t> StreamTie::slicedDim() const {
  StreamOp owner = stream();
  switch (kind) {
  case StreamOperandKind::source:
    return owner.getDim();
  case StreamOperandKind::window:
    return owner.getWindowDims()[pos];
  case StreamOperandKind::pack:
    return 0;
  case StreamOperandKind::reduction:
  case StreamOperandKind::carry:
  case StreamOperandKind::count:
  case StreamOperandKind::rows:
    return std::nullopt;
  }
  llvm_unreachable("every stream operand kind is listed");
}

OpOperand *StreamTie::yielded() const {
  OpResult value = result();
  if (!value || kind == StreamOperandKind::count)
    return nullptr;
  return &stream().getBody()->getTerminator()->getOpOperand(value.getResultNumber());
}

bool StreamTie::isPassThrough() const {
  OpOperand *yield = yielded();
  return yield && yield->get() == arg();
}

StreamTie StreamOp::tieOf(BlockArgument arg) {
  return tieOf(getOperation()->getOpOperand(arg.getArgNumber() - 1));
}

std::optional<StreamTie> StreamOp::getBodyArgTie(Value value) {
  if (!isBodyArg(value) || value == getOffset() || isMaskArg(value))
    return std::nullopt;
  return tieOf(cast<BlockArgument>(value));
}

StreamTie StreamOp::tieOf(OpResult result) {
  unsigned index = result.getResultNumber();
  if (!isBufferForm())
    return tieOf(getOperation()->getOpOperand(index + 1));
  for (OpOperand &init : getIterInitsMutable())
    if (!isa<ShapedType>(init.get().getType()) && index-- == 0)
      return tieOf(init);
  llvm_unreachable("every result is tied to an operand");
}

LogicalResult StreamOp::verifyRegions() {
  if (getDim() >= static_cast<uint64_t>(getSource().getType().getRank()))
    return emitOpError("stream dimension must be within the source rank");
  if (getWindowDims().size() != getWindows().size())
    return emitOpError("expected one dimension per window");
  unsigned bodyArgs = 2 + getWindows().size() + getIterInits().size() + getPacks().size() + isMasked();
  if (getBody()->getNumArguments() != bodyArgs)
    return emitOpError("expected the offset, tile, windows, iteration arguments, packs and optional mask");
  if (isMasked()) {
    auto yield = dyn_cast<YieldOp>(getMask().front().getTerminator());
    if (!yield || yield.getValues().size() != 1 || yield.getValues().front().getType() != getMaskArg().getType())
      return emitOpError("the last body argument must match the yielded mask");
  }
  if (isReduction() && getCombine().size() != getIterInits().size())
    return emitOpError("expected one combine kind per iteration argument");
  bool packsRows = !getPacks().empty();
  if (packsRows != bool(getPackCount()))
    return emitOpError("pack destinations and count must be specified together");
  if (getRows() && !isWholeLogicalTile(1))
    return emitOpError("indexed reads require one row per logical tile");
  if (getRows() && isMasked())
    return emitOpError("cannot combine indexed rows and a row mask");
  auto read = getRead();
  if (!read && !getChunk() && !getNumWorkers() && !getPrefetchDepth() &&
      !getNumBuffers() && !getNumEntries() && !getKernel() && !isBufferForm() &&
      !(*this)->getParentOfType<TaskOp>())
    return success();
  if (!read || !getChunk() || !getNumWorkers())
    return emitOpError("a physical schedule requires chunk, num_workers and read together");
  if (*read == StreamRead::transfer && (getKernel() || *getNumWorkers() != 1))
    return emitOpError("FTL reads require a single task loop");
  if (getRows() && *read != StreamRead::in_place)
    return emitOpError("indexed reads require read(in_place)");
  if (!isChannelPartitioned())
    return success();
  if (!getPrefetchDepth() || !getNumBuffers() || !getNumEntries())
    return emitOpError("channel reads require prefetch_depth, num_buffers and num_entries");
  return success();
}

bool mlir::epic::isWorkerScope(Operation *op) {
  // A stream's worker scope survives lowering as a mapped forall or an outlined kernel.
  if (auto stream = dyn_cast<StreamOp>(op))
    return !stream.getRead() || stream.isChannelPartitioned() || stream.getNumWorkers().value_or(1) > 1 ||
           stream.getKernel();
  if (auto forall = dyn_cast<scf::ForallOp>(op)) {
    auto mapping = forall.getMapping();
    return mapping && llvm::any_of(*mapping, llvm::IsaPred<WorkerAttr>);
  }
  return isa<KernelOp>(op);
}

std::optional<ComputeUnit> mlir::epic::workerPlacement(Operation *op) {
  for (Operation *scope = op; scope && !isa<TaskOp>(scope); scope = scope->getParentOp())
    if (isWorkerScope(scope))
      return placementOf(scope);
  return std::nullopt;
}

StreamOp StreamOp::enclosingWorkerStream() {
  for (StreamOp stream = (*this)->getParentOfType<StreamOp>(); stream;
       stream = stream->getParentOfType<StreamOp>())
    if (isWorkerScope(stream))
      return stream;
  return StreamOp();
}

bool StreamTie::matchesWindowRange(OpFoldResult offset, OpFoldResult size) const {
  StreamOp owner = stream();
  auto length = dyn_cast<Value>(size);
  if (!length || offset != OpFoldResult(owner.getOffset()))
    return false;
  auto dim = length.getDefiningOp<ShapedDimOpInterface>();
  if (!dim)
    return false;
  auto axis = getConstantIntValue(dim.getDimension());
  return (dim.getShapedValue() == owner.getTile() && axis == int64_t(owner.getDim())) ||
         (dim.getShapedValue() == arg() && axis == slicedDim());
}

Value StreamOp::sharedWindow() {
  for (OpOperand &init : getWindowsMutable()) {
    StreamTie tie = tieOf(init);
    Value window = init.get();
    if (tie.isPassThrough() || window.getDefiningOp<tensor::EmptyOp>())
      continue;
    int64_t dim = *tie.slicedDim();
    if (window == getSource() && hasDataUsers(getTile()) && dim != int64_t(getDim()))
      return window;
    for (Operation *user : window.getUsers()) {
      if (!getRegion().isAncestor(user->getParentRegion()) || isa<ShapedDimOpInterface>(user))
        continue;
      if (!isa<tensor::ExtractSliceOp, memref::SubViewOp>(user))
        return window;
      auto slice = cast<OffsetSizeAndStrideOpInterface>(user);
      if (!slice.hasUnitStride() ||
          !tie.matchesWindowRange(slice.getMixedOffsets()[dim], slice.getMixedSizes()[dim]))
        return window;
    }
  }
  return {};
}

FailureOr<OpFoldResult> StreamOp::reifyDimOfResult(OpBuilder &builder, int resultIdx, int dim) {
  StreamTie tie = tieOf(getOperation()->getResult(resultIdx));
  if (tie.kind == StreamOperandKind::carry)
    return failure();
  return tensor::getMixedSize(builder, getLoc(), tie.initOperand->get(), dim);
}

SmallVector<Region *> StreamOp::getLoopRegions() { return {&getRegion()}; }

MemorySpace StreamOp::iterSpace(const CsdModel &model) {
  auto unit = getRead() == StreamRead::dma ? placementOf(*this) : workerPlacement(*this);
  return unitSpace(model, getContext(), unit);
}

void StreamOp::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  if (getRead())
    effects.emplace_back(MemoryEffects::Write::get(), FlashIssueResource::get());
  if (!isBufferForm())
    return;
  for (OpOperand &operand : getOperation()->getOpOperands()) {
    if (!isa<MemRefType>(operand.get().getType()))
      continue;
    StreamTie tie = tieOf(operand);
    if (!tie.isWriteOnly())
      effects.emplace_back(MemoryEffects::Read::get(), &operand);
    if (tie.isDestination())
      effects.emplace_back(MemoryEffects::Write::get(), &operand);
  }
}
