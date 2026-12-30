// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "MemRefBuilders.h"
#include "Lowering.h"

#include "Analysis/ComputeOps.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "llvm/ADT/TypeSwitch.h"

#include <limits>

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_EXPANDCOMPUTEOPS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

void lowerGatherToLoads(GatherOp op) {
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  Value zero = arith::ConstantIndexOp::create(builder, 0);
  Value one = arith::ConstantIndexOp::create(builder, 1);
  auto sizes = op.getIterationShape([&](Value v, int64_t dim) {
    return dimValue(builder, builder.getLoc(), v, dim);
  });
  auto rowLoop = scf::ForOp::create(builder, zero, sizes.front(), one);
  builder.setInsertionPointToStart(rowLoop.getBody());
  Value rowIdx = rowLoop.getInductionVar();
  Value srcRow = loadIdx(builder, builder.getLoc(), op.getIndices(), rowIdx);
  auto copy = [&](OpBuilder &nested, Location loc, ValueRange inner) {
    SmallVector<Value> dest{rowIdx}, src{srcRow};
    llvm::append_range(dest, inner);
    llvm::append_range(src, inner);
    Value elem = memref::LoadOp::create(nested, loc, op.getSource(), src);
    memref::StoreOp::create(nested, loc, elem, op.getInit(), dest);
  };
  auto inner = ArrayRef<Value>(sizes).drop_front();
  scf::buildLoopNest(builder, builder.getLoc(), SmallVector<Value>(inner.size(), zero), inner,
                     SmallVector<Value>(inner.size(), one), copy);
  op.erase();
}

Value buildPayloadValue(OpBuilder &builder, CompactOp op, Value value, IRMapping &mapping,
                        function_ref<Value(Value)> leaf, function_ref<Type(Type)> typeOf) {
  if (Value built = mapping.lookupOrNull(value))
    return built;
  Block &payload = op.getPayload().front();
  Operation *def = value.getDefiningOp();
  if (!def || def->getBlock() != &payload) {
    auto arg = dyn_cast<BlockArgument>(value);
    Value outer = arg && arg.getOwner() == &payload ? op.getIns()[arg.getArgNumber()] : value;
    mapping.map(value, leaf(outer));
    return mapping.lookup(value);
  }
  SmallVector<Value> operands = llvm::map_to_vector(def->getOperands(), [&](Value operand) {
    return buildPayloadValue(builder, op, operand, mapping, leaf, typeOf);
  });
  Operation *built = builder.create(def->getLoc(), def->getName().getIdentifier(), operands,
                                    llvm::map_to_vector(def->getResultTypes(), typeOf), def->getAttrs());
  mapping.map(def->getResults(), built->getResults());
  return mapping.lookup(value);
}

int64_t numLanesOf(CompactOp op, int64_t vectorBits) {
  if (!vectorBits)
    return 0;
  for (Value buffer : op->getOperands()) {
    auto type = dyn_cast<MemRefType>(buffer.getType());
    if (!type || type.getRank() == 0)
      continue;
    Type elem = type.getElementType();
    if (!type.isLastDimUnitStride() || !elem.isIntOrFloat() ||
        (elem.isInteger(1) && buffer == op.getValuesInit()))
      return 0;
  }
  constexpr int64_t maxLMUL = 8;
  return (vectorBits / 8) * maxLMUL / widestElementBytes(op);
}

Value loadPrefix(ImplicitLocOpBuilder &builder, VectorType type, RankedMemRefValue buffer,
                 ValueRange indices, Value numElems) {
  Type elem = type.getElementType();
  if (elem.isInteger(1))
    type = type.clone(builder.getI8Type());
  Value address = byteAddr(builder, builder.getLoc(), buffer, indices);
  Value byteAddrI64 = arith::IndexCastOp::create(builder, builder.getI64Type(), address);
  Value ptr =
      LLVM::IntToPtrOp::create(builder, LLVM::LLVMPointerType::get(builder.getContext()), byteAddrI64);
  Value mask =
      arith::ConstantOp::create(builder, DenseElementsAttr::get(type.clone(builder.getI1Type()), true));
  Value numElemsI32 = arith::IndexCastOp::create(builder, builder.getI32Type(), numElems);
  auto load = LLVM::CallIntrinsicOp::create(
      builder, type, builder.getStringAttr("llvm.vp.load"), ValueRange{ptr, mask, numElemsI32});
  NamedAttribute align = builder.getNamedAttr(
      LLVM::LLVMDialect::getAlignAttrName(), builder.getI64IntegerAttr(elemByteWidth(type.getElementType())));
  DictionaryAttr noAttrs = builder.getDictionaryAttr({});
  load.setArgAttrsAttr(builder.getArrayAttr({builder.getDictionaryAttr(align), noAttrs, noAttrs}));
  Value loaded = load.getResult(0);
  if (!elem.isInteger(1))
    return loaded;
  return arith::CmpIOp::create(builder, arith::CmpIPredicate::ne, loaded,
                               arith::ConstantOp::create(builder, builder.getZeroAttr(type)));
}

Value absolutePos(ImplicitLocOpBuilder &builder, CompactOp op, Value pos) {
  if (Value base = op.getBase())
    return arith::AddIOp::create(builder, base, pos);
  return pos;
}

class RowCompactor {
public:
  RowCompactor(ImplicitLocOpBuilder &builder, CompactOp op, ValueRange row, int64_t numLanes, Value one)
      : builder(builder), op(op), row(row), numLanes(numLanes), width(one) {
    if (numLanes) {
      i32s = vectorType(builder.getI32Type());
      width = arith::ConstantIndexOp::create(builder, numLanes);
      laneIndices = vector::StepOp::create(builder, i32s);
    }
  }

  Value compactRow(Value size, Value zero);

private:
  VectorType vectorType(Type elem) const { return VectorType::get(numLanes, elem); }
  Value splat(Value idx) {
    return vector::BroadcastOp::create(
        builder, i32s, arith::IndexCastOp::create(builder, builder.getI32Type(), idx));
  }
  Value compactStep(Value pos, Value kept, Value numValidLanes);

  ImplicitLocOpBuilder &builder;
  CompactOp op;
  ValueRange row;
  int64_t numLanes;
  VectorType i32s;
  Value width;
  Value laneIndices;
};

Value RowCompactor::compactStep(Value pos, Value kept, Value numValidLanes) {
  SmallVector<Value> src(row);
  src.push_back(pos);
  SmallVector<Value> dest(row);
  dest.push_back(kept);
  Value active;
  if (numValidLanes != width)
    active = arith::CmpIOp::create(builder, arith::CmpIPredicate::ult, laneIndices, splat(numValidLanes));
  IRMapping mapping;
  auto load = [&](Value outer) -> Value {
    auto buffer = dyn_cast<RankedMemRefValue>(outer);
    if (!numLanes)
      return buffer ? memref::LoadOp::create(builder, buffer, src).getResult() : outer;
    if (!buffer)
      return vector::BroadcastOp::create(builder, vectorType(outer.getType()), outer);
    auto type = vectorType(buffer.getType().getElementType());
    Value data = loadPrefix(builder, type, buffer, src, numValidLanes);
    if (!active)
      return data;
    // The tail is nonempty. Repeat its first input tuple before evaluating the payload.
    Value first = vector::ExtractOp::create(builder, data, 0);
    Value padding = vector::BroadcastOp::create(builder, type, first);
    return arith::SelectOp::create(builder, active, data, padding);
  };
  auto typeOf = [&](Type type) -> Type { return numLanes ? vectorType(type) : type; };
  auto yielded = [&](unsigned k) {
    return buildPayloadValue(
        builder, op, op.getPayload().front().getTerminator()->getOperand(k), mapping, load, typeOf);
  };
  Value flags = yielded(0);
  if (!numLanes) {
    auto keep = [&](OpBuilder &, Location) {
      if (op.hasValues())
        memref::StoreOp::create(builder, yielded(1), op.getValuesInit(), dest);
      Value index = arith::IndexCastOp::create(builder, builder.getI32Type(), absolutePos(builder, op, pos));
      memref::StoreOp::create(builder, index, op.getIndicesInit(), dest);
      scf::YieldOp::create(builder, arith::AddIOp::create(builder, kept, width).getResult());
    };
    auto skip = [&](OpBuilder &, Location) { scf::YieldOp::create(builder, kept); };
    return scf::IfOp::create(builder, flags, keep, skip).getResult(0);
  }
  Value mask = flags;
  if (active)
    mask = arith::AndIOp::create(builder, active, flags);
  auto compressStore = [&](Value elems, Value buffer) {
    Bytes elemBytes = elemByteWidth(getElementTypeOrSelf(buffer));
    vector::CompressStoreOp::create(builder, buffer, dest, elems, mask, llvm::MaybeAlign(elemBytes));
  };
  if (op.hasValues())
    compressStore(yielded(1), op.getValuesInit());
  compressStore(
      arith::AddIOp::create(builder, laneIndices, splat(absolutePos(builder, op, pos))), op.getIndicesInit());
  Value numKept = vector::ReductionOp::create(
      builder, vector::CombiningKind::ADD, arith::ExtUIOp::create(builder, i32s, mask));
  return arith::AddIOp::create(
      builder, kept, arith::IndexCastOp::create(builder, builder.getIndexType(), numKept));
}

Value RowCompactor::compactRow(Value size, Value zero) {
  auto scan = [&](Value from, Value to, Value kept, Value valid) {
    auto step = [&](OpBuilder &, Location, Value pos, ValueRange carried) {
      scf::YieldOp::create(builder, compactStep(pos, carried[0], valid));
    };
    return scf::ForOp::create(builder, from, to, width, kept, step).getResult(0);
  };
  if (!numLanes)
    return scan(zero, size, zero, width);
  Value rest = arith::RemUIOp::create(builder, size, width);
  Value wholeEnd = arith::SubIOp::create(builder, size, rest);
  Value wholeKept = scan(zero, wholeEnd, zero, width);
  return scan(wholeEnd, size, wholeKept, rest);
}

void expandCompact(CompactOp op, int64_t vectorBits) {
  for (Operation &expr : llvm::make_early_inc_range(op.getPayload().front().without_terminator())) {
    if (expr.hasTrait<OpTrait::ConstantLike>())
      expr.moveBefore(op);
    else if (!expr.hasTrait<OpTrait::Vectorizable>())
      vectorBits = 0;
  }
  for (OpOperand &operand : op->getOpOperands())
    if (auto castOp = operand.get().getDefiningOp<memref::CastOp>();
        castOp && memref::CastOp::canFoldIntoConsumerOp(castOp))
      operand.set(castOp.getSource());
  int64_t numLanes = numLanesOf(op, vectorBits);
  Value scanned = op.getIns().front();
  int64_t last = cast<MemRefType>(scanned.getType()).getRank() - 1;
  ImplicitLocOpBuilder outer(op.getLoc(), op);
  Value zero = arith::ConstantIndexOp::create(outer, 0);
  Value one = arith::ConstantIndexOp::create(outer, 1);
  SmallVector<Value> sizes = dimValues(outer, outer.getLoc(), scanned, last + 1);
  if (std::optional<int64_t> upperBound = constantBound(presburger::BoundType::UB, sizes[last]))
    numLanes = std::min<int64_t>(numLanes, llvm::PowerOf2Ceil(*upperBound));
  auto scanRow = [&](OpBuilder &nested, Location loc, ValueRange row) {
    ImplicitLocOpBuilder builder(loc, nested);
    RowCompactor compactor(builder, op, row, numLanes, one);
    Value kept = compactor.compactRow(sizes[last], zero);
    Value countI32 = arith::IndexCastOp::create(builder, builder.getI32Type(), kept);
    memref::StoreOp::create(builder, countI32, op.getCountInit(), row);
  };
  scf::buildLoopNest(outer, outer.getLoc(), SmallVector<Value>(last, zero),
                     ArrayRef<Value>(sizes).take_front(last), SmallVector<Value>(last, one), scanRow);
  op.erase();
}

void copyEntry(ImplicitLocOpBuilder &builder, MergeSparseOp op, Value src, Value pos) {
  for (auto [input, output] : llvm::zip_equal(op.getInputs(), op.getOutputs())) {
    Value elem = memref::LoadOp::create(builder, input, src);
    memref::StoreOp::create(builder, elem, output, pos);
  }
}

void expandConcat(MergeSparseOp op) {
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  Value zero = arith::ConstantIndexOp::create(builder, 0);
  Value one = arith::ConstantIndexOp::create(builder, 1);
  Value numShares = arith::ConstantIndexOp::create(builder, op.getShareCount());
  auto copyShare = [&](OpBuilder &, Location, Value k, ValueRange carried) {
    Value outputOffset = carried[0];
    Value start = memref::LoadOp::create(builder, op.getStarts(), k);
    Value count = loadIdx(builder, builder.getLoc(), op.getCounts(), k);
    scf::ForOp::create(
        builder, zero, count, one, ValueRange{}, [&](OpBuilder &, Location, Value j, ValueRange) {
          Value src = arith::AddIOp::create(builder, start, j);
          Value pos = arith::AddIOp::create(builder, outputOffset, j);
          copyEntry(builder, op, src, pos);
          scf::YieldOp::create(builder);
        });
    Value nextOffset = arith::AddIOp::create(builder, outputOffset, count);
    scf::YieldOp::create(builder, nextOffset);
  };
  auto copy = scf::ForOp::create(builder, zero, numShares, one, ValueRange{zero}, copyShare);
  op.getCount().replaceAllUsesWith(copy.getResult(0));
  op.erase();
}

void expandTournament(MergeSparseOp op) {
  ImplicitLocOpBuilder builder(op.getLoc(), op);
  int64_t numShares = op.getShareCount();
  int64_t levels = op.getMergeLevels();
  int64_t numLeaves = int64_t(1) << levels;
  Type i64 = builder.getI64Type();
  Value zero = arith::ConstantIndexOp::create(builder, 0);
  Value one = arith::ConstantIndexOp::create(builder, 1);
  Value sentinel = arith::ConstantIntOp::create(builder, std::numeric_limits<int64_t>::max(), 64);
  Type index = builder.getIndexType();
  Value head = entryAlloca(op, numLeaves, i64);
  Value cursor = entryAlloca(op, numShares, index);
  Value runEnd = entryAlloca(op, numShares, index);
  Value tree = entryAlloca(op, 2 * numLeaves, index);

  auto headValue = [&](Value pos, Value stop) -> Value {
    Value inRun = arith::CmpIOp::create(builder, arith::CmpIPredicate::slt, pos, stop);
    auto inRunHead = [&](OpBuilder &, Location) {
      Value elemIdx = memref::LoadOp::create(builder, op.getIndices(), pos);
      Value widened = arith::ExtSIOp::create(builder, i64, elemIdx);
      scf::YieldOp::create(builder, widened);
    };
    auto pastRun = [&](OpBuilder &, Location) { scf::YieldOp::create(builder, sentinel); };
    return scf::IfOp::create(builder, inRun, inRunHead, pastRun).getResult(0);
  };
  auto compareAt = [&](Value node) {
    Value left = arith::ShLIOp::create(builder, node, one);
    Value right = arith::AddIOp::create(builder, left, one);
    Value leftShare = memref::LoadOp::create(builder, tree, left);
    Value rightShare = memref::LoadOp::create(builder, tree, right);
    Value leftHead = memref::LoadOp::create(builder, head, leftShare);
    Value rightHead = memref::LoadOp::create(builder, head, rightShare);
    Value rightWins = arith::CmpIOp::create(builder, arith::CmpIPredicate::slt, rightHead, leftHead);
    Value winner = arith::SelectOp::create(builder, rightWins, rightShare, leftShare);
    memref::StoreOp::create(builder, winner, tree, node);
  };

  auto initRun = [&](OpBuilder &, Location, Value k, ValueRange carried) {
    Value start = memref::LoadOp::create(builder, op.getStarts(), k);
    Value count = loadIdx(builder, builder.getLoc(), op.getCounts(), k);
    Value stop = arith::AddIOp::create(builder, start, count);
    memref::StoreOp::create(builder, start, cursor, k);
    memref::StoreOp::create(builder, stop, runEnd, k);
    memref::StoreOp::create(builder, headValue(start, stop), head, k);
    Value total = arith::AddIOp::create(builder, carried[0], count);
    scf::YieldOp::create(builder, total);
  };
  Value shares = arith::ConstantIndexOp::create(builder, numShares);
  Value total = scf::ForOp::create(builder, zero, shares, one, ValueRange{zero}, initRun).getResult(0);
  Value firstLeaf = arith::ConstantIndexOp::create(builder, numLeaves);
  auto padLeaf = [&](OpBuilder &, Location, Value k, ValueRange) {
    memref::StoreOp::create(builder, sentinel, head, k);
    scf::YieldOp::create(builder);
  };
  if (numLeaves > numShares)
    scf::ForOp::create(builder, shares, firstLeaf, one, ValueRange{}, padLeaf);
  auto placeLeaf = [&](OpBuilder &, Location, Value k, ValueRange) {
    Value leaf = arith::AddIOp::create(builder, firstLeaf, k);
    memref::StoreOp::create(builder, k, tree, leaf);
    scf::YieldOp::create(builder);
  };
  scf::ForOp::create(builder, zero, firstLeaf, one, ValueRange{}, placeLeaf);
  Value numMatches = arith::ConstantIndexOp::create(builder, numLeaves - 1);
  auto initMatch = [&](OpBuilder &, Location, Value k, ValueRange) {
    compareAt(arith::SubIOp::create(builder, numMatches, k));
    scf::YieldOp::create(builder);
  };
  scf::ForOp::create(builder, zero, numMatches, one, ValueRange{}, initMatch);

  auto compareAndAscend = [&](OpBuilder &, Location, Value, ValueRange carried) {
    Value node = carried[0];
    compareAt(node);
    Value parentNode = arith::ShRUIOp::create(builder, node, one);
    scf::YieldOp::create(builder, parentNode);
  };
  auto mergeNext = [&](OpBuilder &, Location, Value pos, ValueRange) {
    Value winner = memref::LoadOp::create(builder, tree, one);
    Value src = memref::LoadOp::create(builder, cursor, winner);
    copyEntry(builder, op, src, pos);
    Value advanced = arith::AddIOp::create(builder, src, one);
    memref::StoreOp::create(builder, advanced, cursor, winner);
    Value stop = memref::LoadOp::create(builder, runEnd, winner);
    memref::StoreOp::create(builder, headValue(advanced, stop), head, winner);
    Value leaf = arith::AddIOp::create(builder, firstLeaf, winner);
    Value parent = arith::ShRUIOp::create(builder, leaf, one);
    Value numLevels = arith::ConstantIndexOp::create(builder, levels);
    scf::ForOp::create(builder, zero, numLevels, one, ValueRange{parent}, compareAndAscend);
    scf::YieldOp::create(builder);
  };
  scf::ForOp::create(builder, zero, total, one, ValueRange{}, mergeNext);
  op.getCount().replaceAllUsesWith(total);
  op.erase();
}

struct ExpandComputeOpsPass : public epic::impl::ExpandComputeOpsBase<ExpandComputeOpsPass> {
  void runOnOperation() override { expandComputeOps(getOperation(), csdModel(&getContext())); }
};

}

void mlir::epic::expandComputeOps(Operation *root, const CsdModel &model, bool host) {
  auto vectorBitsOf = [&](Operation *op) -> int64_t {
    Operation *owner = op->getParentOfType<KernelOp, TaskOp>();
    if (host || !owner)
      return 0;
    const std::optional<LlvmTarget> &unitTarget = model.unitSpec(codegenUnit(model, owner)).llvmTarget;
    return unitTarget ? unitTarget->minVectorBits : 0;
  };
  root->walk([&](Operation *op) {
    TypeSwitch<Operation *>(op)
        .Case([](GatherOp o) { lowerGatherToLoads(o); })
        .Case([&](CompactOp o) { expandCompact(o, vectorBitsOf(o)); })
        .Case([](MergeSparseOp o) {
          if (o.getMergeLevels() == 0)
            expandConcat(o);
          else
            expandTournament(o);
        });
  });
}
