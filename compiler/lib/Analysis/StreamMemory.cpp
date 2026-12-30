// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "StreamMemory.h"

#include "FlashAccess.h"
#include "SizeAnalysis.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::epic;

static std::optional<Bytes> residentBytes(Operation *op, ComputeUnit unit, const CsdModel &model,
                                          SizeResolver &resolver) {
  int64_t total = 0;
  if (auto program = op->getParentOfType<ProgramOp>()) {
    MemorySpace space = unitSpace(model, op->getContext(), unit);
    SymbolTableCollection symbols;
    std::optional<SymbolUserMap> users;
    for (SlotOp slot : program.getOps<SlotOp>()) {
      if (slot.getMemorySpace() != space)
        continue;
      if (auto bytes = slot.getBytesIfStatic()) {
        total += *bytes;
        continue;
      }
      if (!users)
        users.emplace(symbols, program);
      auto bytes = resolver.bytes(slot, *users);
      if (!bytes)
        return std::nullopt;
      total += bytes->value;
    }
    return total;
  }
  for (BlockArgument arg : op->getParentOfType<func::FuncOp>().getArguments()) {
    if (unitHolding(getValueLocation(arg), model) != unit)
      continue;
    auto bytes = resolver.bytes(arg);
    if (!bytes)
      return std::nullopt;
    total += bytes->value;
  }
  return total;
}

static Bytes workerShareBytes(Bytes available, int64_t numWorkers) {
  constexpr double usableFraction = 0.8;
  return available > 0 ? Bytes(available * usableFraction) / numWorkers : 0;
}

static std::optional<Bytes> localBudget(
    Operation *op, ComputeUnit unit, const CsdModel &model, SizeResolver &resolver) {
  const auto &local = model.unitSpec(unit).local;
  if (!local)
    return std::nullopt;
  auto held = residentBytes(op, unit, model, resolver);
  return held ? workerShareBytes(local->capacity - *held, 1) : 0;
}

Bytes mlir::epic::workerBudget(Operation *op, ComputeUnit unit, int64_t numWorkers,
                               const CsdModel &model, SizeResolver &resolver) {
  auto local = localBudget(op, unit, model, resolver);
  if (!model.workersUseSlm(unit))
    return *local;
  Bytes slm = workerShareBytes(model.slmCapacity(), numWorkers);
  return local ? std::min(slm, *local) : slm;
}

static_assert(sizeof(epic_ppa_t) == 8 && sizeof(epic_lpn_t) == 4 && sizeof(epic_ordinal_t) == 4,
              "EpicOps.td's PPN table widths differ from epic_types.h");

ChannelReaderBuffers::ChannelReaderBuffers(StreamOp stream, const PageGeometry &geometry, int64_t entries,
                                           MemorySpace space) {
  MLIRContext *ctx = stream.getContext();
  Type ordinal = tableElemType<epic_ordinal_t>(ctx);
  masks = memRefIn({entries, geometry.rowsPerPage}, IntegerType::get(ctx, 1), space);
  ordinalWindow = memRefIn({entries}, ordinal, space);
  addrWindow = memRefIn({entries}, tableElemType<epic_ppa_t>(ctx), space);
  segmentBounds = memRefIn({2}, ordinal, space);
  if (stream.getPackCount() && *stream.getNumWorkers() > 1)
    packStart = memRefIn({1}, IndexType::get(ctx), space);
}

Bytes ChannelReaderBuffers::maskedWindowBytes() const {
  return unitBytes(masks) + unitBytes(ordinalWindow) + unitBytes(addrWindow);
}

static Bytes partialCellBytes(StreamOp stream) {
  if (*stream.getNumWorkers() <= 1)
    return 0;
  Bytes bytes = 0;
  for (Value init : stream.getIterInits())
    if (!isa<ShapedType>(init.getType()))
      bytes += elemByteWidth(init.getType());
  return bytes;
}

static std::optional<Bytes>
maskedWindowBudget(const ChannelReaderBuffers &buffers, StreamOp stream, const CsdModel &model,
                   SizeResolver &resolver) {
  auto local = localBudget(stream, *placementOf(stream), model, resolver);
  if (!local)
    return std::nullopt;
  Bytes fixed = unitBytes(buffers.segmentBounds) + (buffers.packStart ? unitBytes(buffers.packStart) : 0);
  Bytes pages = *stream.getNumBuffers() * model.flash().pageBytes;
  return *local - pages - partialCellBytes(stream) - fixed;
}

int64_t mlir::epic::maskedWindowLimit(StreamOp stream, const PageGeometry &geometry,
                                      const CsdModel &model, SizeResolver &resolver) {
  ChannelReaderBuffers entry(stream, geometry, 1, stream.iterSpace(model));
  auto budget = maskedWindowBudget(entry, stream, model, resolver);
  int64_t maxEntries = *stream.getNumEntries();
  return budget ? std::clamp<int64_t>(*budget / entry.maskedWindowBytes(), 0, maxEntries) : maxEntries;
}

MemRefType ChannelReaderBuffers::spanMaskType(StreamOp stream, const CsdModel &model) const {
  int64_t rows = *stream.getNumWorkers() * masks.getNumElements();
  if (!stream.isWholeLogicalTile(rows))
    return {};
  SizeResolver resolver(lookupProfile(stream.getContext()));
  auto budget = maskedWindowBudget(*this, stream, model, resolver);
  if (!budget)
    return {};
  Region &mask = stream.getMask();
  Value length = mask.getArgument(1);
  Bytes perRow = elemByteWidth(masks.getElementType());
  mask.walk([&](Operation *op) {
    if (!isa<memref::AllocOp, memref::SubViewOp>(op) || !llvm::is_contained(op->getOperands(), length))
      return;
    // A directly yielded view is copied straight into the span buffer.
    if (isa<memref::SubViewOp>(op) && llvm::all_of(op->getUsers(), llvm::IsaPred<YieldOp>))
      return;
    perRow += unitBytes(cast<MemRefType>(op->getResult(0).getType()));
  });
  if (rows * perRow > *budget - maskedWindowBytes())
    return {};
  return memRefIn({rows}, masks.getElementType(), memSpaceOf(masks));
}
