// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TaskBuffers.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Analysis/SizeAnalysis.h"

#include "Epic/EpicDialect.h"
#include "Epic/EpicKernelAbi.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/MapVector.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_PLANSTORAGE
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

Value mlir::epic::allocationBoundBytes(OpBuilder &builder, Location loc, ShapedValue buffer,
                                       ArrayRef<Value> extents) {
  if (extents.empty() || alwaysExecutesIn(buffer.getDefiningOp(), builder.getInsertionBlock()))
    return createByteSize(builder, loc, buffer.getType(), extents);
  // Outside a branch or a zero-trip loop an otherwise valid bound can be negative.
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  auto sizes = llvm::map_to_vector(extents, [&](Value size) {
    return builder.createOrFold<arith::MaxSIOp>(loc, size, zero);
  });
  return createByteSize(builder, loc, buffer.getType(), sizes);
}

memref::AllocOp mlir::epic::allocByteStorage(OpBuilder &builder, memref::AllocOp original, OpFoldResult bytes,
                                             IntegerAttr alignment) {
  auto storage = memref::AllocOp::create(builder, original.getLoc(), ArrayRef<OpFoldResult>{bytes},
                                         builder.getI8Type(), original.getType().getMemorySpace());
  if (alignment)
    storage.setAlignmentAttr(alignment);
  copyEpicAttributes(original, storage);
  return storage;
}

namespace {

using TransferWaits = DenseMap<Operation *, SmallVector<Operation *, 1>>;

// Widen the allocation's scope to include escaping values and outstanding transfers.
Operation *lifetimeScope(memref::AllocOp alloc, const TransferWaits &waits) {
  Operation *scope = alloc->getParentOp();
  for (OpOperand *operand : aliasUses(alloc.getResult())) {
    Operation *user = operand->getOwner();
    Operation *use = user->hasTrait<OpTrait::IsTerminator>() ? user->getParentOp() : user;
    while (scope && !scope->isProperAncestor(use))
      scope = scope->getParentOp();
    auto issue = dyn_cast<AsyncTransferOpInterface>(user);
    if (!issue)
      continue;
    bool pending = issue.getDest() == operand->get() ||
                   (isa<DmaStartOp>(user) && issue.getSource() == operand->get());
    if (!pending)
      continue;
    auto pendingWaits = waits.find(user);
    if (pendingWaits == waits.end())
      return nullptr;
    auto inside = [&](Operation *wait) { return scope->isProperAncestor(wait); };
    while (scope && llvm::none_of(pendingWaits->second, inside))
      scope = scope->getParentOp();
    if (!scope)
      return nullptr;
  }
  return scope;
}

std::optional<Bytes> boundBytes(memref::AllocOp alloc) {
  MemRefType type = alloc.getType();
  if (!type.getLayout().isIdentity())
    return std::nullopt;
  Bytes bytes = unitBytes(type);
  for (Value dimSize : alloc.getDynamicSizes()) {
    std::optional<int64_t> bound = constantBound(presburger::BoundType::UB, dimSize);
    if (!bound)
      return std::nullopt;
    bytes *= *bound;
  }
  return bytes;
}

Value addOffset(OpBuilder &builder, Location loc, Value base, Bytes offset) {
  if (base && !offset)
    return base;
  Value constant = arith::ConstantIndexOp::create(builder, loc, offset);
  if (!base)
    return constant;
  return arith::AddIOp::create(builder, loc, base, constant);
}

// Bound individual dimensions before their product becomes non-affine.
FailureOr<ReifiedDimSize> allocationBound(Value size, Operation *scope) {
  DimSizeBounds named(size, isNamedParam);
  if (failed(named.exact()))
    if (auto limit = named.upperBoundOutside(scope); succeeded(limit))
      return limit;
  return boundOutside(size, scope);
}

void hoistAlloc(memref::AllocOp alloc, Operation *scope, std::optional<Bytes> frameBytes) {
  auto sizes = alloc.getDynamicSizes();
  auto local = [&](Value size) { return definedWithin(size, scope); };
  if (sizes.empty() ||
      (llvm::none_of(sizes, local) && alwaysExecutesIn(alloc, scope->getBlock()))) {
    alloc->moveBefore(scope);
    return;
  }

  Location loc = alloc.getLoc();
  IRRewriter builder(scope->getContext());
  builder.setInsertionPoint(scope);
  OpFoldResult bytes;
  if (frameBytes) {
    bytes = builder.getIndexAttr(*frameBytes);
  } else {
    SmallVector<Value> toMove;
    auto bounds = llvm::map_to_vector(sizes, [&](Value size) {
      auto bound = allocationBound(size, scope);
      if (failed(bound))
        toMove.push_back(size);
      return bound;
    });
    if (!toMove.empty() && failed(moveValueDefinitions(builder, toMove, scope)))
      return;

    SmallVector<Value> maxSizes;
    for (auto [size, bound] : llvm::zip_equal(sizes, bounds)) {
      Value maxSize = size;
      if (succeeded(bound))
        maxSize = getValueOrCreateConstantIndexOp(builder, loc, bound->materialize(builder, loc));
      maxSizes.push_back(maxSize);
    }
    bytes = getAsOpFoldResult(allocationBoundBytes(builder, loc, alloc.getResult(), maxSizes));
  }
  auto alignment = builder.getI64IntegerAttr(alloc.getAlignment().value_or(kAllocAlignment));
  auto byteAlloc = allocByteStorage(builder, alloc, bytes, alignment);
  builder.setInsertionPoint(alloc);
  Value view = memref::ViewOp::create(
      builder, loc, alloc.getType(), byteAlloc,
      arith::ConstantIndexOp::create(builder, loc, 0), alloc.getDynamicSizes());
  builder.replaceOp(alloc, view);
}

bool canHoist(memref::AllocOp alloc, Operation *lifetime, Operation *root) {
  if (!lifetime)
    return false;
  // A buffer carried past an iteration needs separate storage on each trip.
  for (Operation *op = alloc->getParentOp(); op != root; op = op->getParentOp()) {
    if (isa<scf::IfOp>(op))
      continue;
    if (!isa<scf::ForOp, PipelinedForOp>(op) || !op->isAncestor(lifetime))
      return false;
  }
  return true;
}

void layoutBuffers(Operation *owner, MemorySpace space, ArrayRef<memref::AllocOp> buffers,
                   const TransferWaits &waits) {
  Block &body = owner->getRegion(0).front();
  auto workers = dyn_cast<scf::ForallOp>(owner);
  bool shared = workers && space == kTaskSpace;
  struct FrameBuffer {
    memref::AllocOp alloc;
    Bytes offset, size;
  };
  SmallVector<FrameBuffer> frameBuffers;
  DenseMap<Block *, Bytes> ends{{&body, 0}};
  Bytes frameBytes = 0;
  bool reused = false;
  for (auto alloc : buffers) {
    Operation *parent = alloc->getParentOp();
    if (parent == owner && !shared)
      continue;
    Operation *lifetime = lifetimeScope(alloc, waits);
    if (!canHoist(alloc, lifetime, owner))
      continue;
    auto bytes = boundBytes(alloc);
    if (parent != lifetime || !bytes || alloc.getAlignment().value_or(1) > kAllocAlignment) {
      if (parent != owner)
        hoistAlloc(alloc, body.findAncestorOpInBlock(*alloc), bytes);
      continue;
    }

    // Allocations arrive in lexical order. Sibling blocks can reuse the same tail.
    Block *scope = alloc->getBlock();
    while (!ends.contains(scope))
      scope = scope->getParentOp()->getBlock();
    Bytes offset = ends.at(scope);
    Bytes size = llvm::alignTo(*bytes, kAllocAlignment);
    frameBuffers.push_back({alloc, offset, size});
    ends[alloc->getBlock()] = offset + size;
    reused |= offset < frameBytes;
    frameBytes = std::max(frameBytes, offset + size);
  }
  if (frameBuffers.empty())
    return;
  // Independent local buffers give LLVM distinct allocation bases.
  if (space.isLocal() && !reused) {
    for (auto &buffer : frameBuffers)
      hoistAlloc(buffer.alloc, body.findAncestorOpInBlock(*buffer.alloc), buffer.size);
    return;
  }

  OpBuilder atEntry = OpBuilder::atBlockBegin(&body);
  Location loc = owner->getLoc();
  Value base;
  OpBuilder builder = atEntry;
  if (shared) {
    builder.setInsertionPointToStart(workers->getParentOfType<TaskOp>().getBody());
    Value stride = arith::ConstantIndexOp::create(atEntry, loc, frameBytes);
    base = arith::MulIOp::create(atEntry, loc, workers.getInductionVar(0), stride);
    frameBytes *= workers.getStaticUpperBound().front();
  }
  auto type = memRefIn({frameBytes}, builder.getI8Type(), space);
  auto frame = memref::AllocOp::create(builder, loc, type, builder.getI64IntegerAttr(kAllocAlignment));
  for (auto [alloc, offset, size] : frameBuffers) {
    OpBuilder builder(alloc);
    Location loc = alloc.getLoc();
    Value view = memref::ViewOp::create(builder, loc, alloc.getType(), frame,
                                        addOffset(builder, loc, base, offset), alloc.getDynamicSizes());
    alloc.getResult().replaceAllUsesWith(view);
    alloc.erase();
  }
}

void planStorage(TaskOp task) {
  llvm::MapVector<std::pair<Operation *, MemorySpace>, SmallVector<memref::AllocOp>> groups;
  TransferWaits waits;
  task.walk([&](Operation *op) {
    if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      if (auto space = memSpaceOf(op->getResult(0).getType())) {
        Operation *owner = op->getParentOp();
        while (owner != task && !isWorkerScope(owner))
          owner = owner->getParentOp();
        groups[{owner, *space}].push_back(alloc);
      }
    } else if (auto wait = dyn_cast<AsyncWaitOpInterface>(op)) {
      for (Operation *issue : transfersFor(wait))
        waits[issue].push_back(op);
    }
  });
  for (auto &[where, allocs] : groups)
    layoutBuffers(where.first, where.second, allocs, waits);
}

struct PlanStoragePass : public epic::impl::PlanStorageBase<PlanStoragePass> {
  void runOnOperation() override { getOperation().walk(planStorage); }
};

}
