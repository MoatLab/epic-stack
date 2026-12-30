// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_EPICOPS_H
#define EPIC_EPICOPS_H

#include "Epic/EpicAttrs.h"
#include "Epic/EpicDialect.h"
#include "Epic/CsdModel.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/Support/MathExtras.h"

#include "Epic/EpicInterfaces.h.inc"

namespace mlir {
namespace epic {

struct FlashIssueResource : public SideEffects::Resource::Base<FlashIssueResource> {
  StringRef getName() const final { return "<FlashIssue>"; }
};

using RankedMemRefValue = TypedValue<MemRefType>;
using RankedTensorValue = TypedValue<RankedTensorType>;
using ShapedValue = TypedValue<ShapedType>;

class StreamOp;

enum class StreamOperandKind { source, window, reduction, carry, pack, count, rows };

struct StreamTie;

template <typename ConcreteType> class SlotUser : public OpTrait::TraitBase<ConcreteType, SlotUser> {};

template <typename ConcreteType> class Forwarding : public OpTrait::TraitBase<ConcreteType, Forwarding> {};

}
}

#define GET_OP_CLASSES
#include "Epic/EpicOps.h.inc"

namespace mlir {
namespace epic {

struct StreamTie {
  OpOperand *initOperand;
  StreamOperandKind kind;
  unsigned pos = 0;

  StreamOp stream() const { return cast<StreamOp>(initOperand->getOwner()); }
  OpResult result() const;
  bool isDestination() const { return kind != StreamOperandKind::source && kind != StreamOperandKind::rows; }
  bool isWriteOnly() const { return kind == StreamOperandKind::pack || kind == StreamOperandKind::count; }
  BlockArgument arg() const;
  OpOperand *yielded() const;
  bool isPassThrough() const;
  std::optional<int64_t> slicedDim() const;
  bool matchesWindowRange(OpFoldResult offset, OpFoldResult size) const;
};

bool isWorkerScope(Operation *op);

std::optional<ComputeUnit> workerPlacement(Operation *op);

constexpr Bytes kTargetIdxBytes = 8;

Bytes elemByteWidth(Type elemType);

Bytes unitBytes(ShapedType type);

Value createByteSize(OpBuilder &builder, Location loc, ShapedType type, ValueRange dynamicSizes);

ValueBoundsConstraintSet::Variable dimSizeOf(Value value, int64_t dim);
bool isDimSizeOf(const ValueBoundsConstraintSet::Variable &size, Value value, int64_t dim);

std::optional<int64_t>
constantBound(presburger::BoundType boundType, const ValueBoundsConstraintSet::Variable &var,
              ValueBoundsConstraintSet::StopConditionFn stop = nullptr);

std::optional<int64_t>
constantDelta(const ValueBoundsConstraintSet::Variable &from, const ValueBoundsConstraintSet::Variable &to,
              ValueBoundsConstraintSet::StopConditionFn stop = nullptr);

namespace annot {
inline constexpr StringLiteral kPlacement = "epic.placement";

inline constexpr StringLiteral kBodyPlacement = "epic.body_placement";
}

std::optional<ComputeUnit> placementOf(Operation *op);

void setPlacement(Operation *op, ComputeUnit unit);
void clearPlacement(Operation *op);

inline bool isInteriorTask(TaskOp task) { return !task.getEntry() && !task.getExit(); }

struct LoopBounds {
  Value lower, upper, step;
};
std::optional<LoopBounds> sequentialLoopBounds(Operation *op);

DataLocation getValueLocation(Value v);
bool inFlash(Value v);
bool inSlm(Value v);
bool hasDataUsers(Value value, Operation *except = nullptr);
std::optional<ComputeUnit> unitHolding(DataLocation location, const CsdModel &model);
RankedTensorType withLocation(RankedTensorType type, DataLocation location);
void retypeInSlm(Operation *root, function_ref<bool(Value)> applies);

MemorySpace memSpaceOf(MemRefType type);

std::optional<MemorySpace> memSpaceOf(Type type);

bool isDmaTransfer(Type src, Type dest);

Operation *createCopy(OpBuilder &builder, Location loc, Value src, Value dest);

MemRefType memRefIn(ArrayRef<int64_t> shape, Type elem, MemorySpace space);

MemRefType stridedViewType(MemRefType whole, std::optional<int64_t> dim);

MemorySpace unitSpace(const CsdModel &model, MLIRContext *ctx, std::optional<ComputeUnit> unit);

ComputeUnit unitOfSpace(const CsdModel &model, MemorySpace space);

inline constexpr MemorySpace kTaskSpace = MemorySpace::slm;

BlockArgument argNamed(func::FuncOp fn, Attribute name);
func::FuncOp entryFuncOf(BlockArgument arg);
BlockArgument entryArgOf(Value v);
BlockArgument argWrittenByResult(func::FuncOp fn, unsigned resultIdx);
bool isDeclaredMutable(BlockArgument arg);

Value skipMarkers(Value v);
StringAttr conditionalKeyOf(Value condition);

SmallVector<SlotOp> dimSizeSlotOps(SlotOp slot);
FailureOr<SmallVector<SlotOp>> bindingDimSources(SlotOp slot);

Value viewSrc(Operation *op);

Value viewResultOf(Operation *user, Value buffer);

Value viewRoot(Value value, function_ref<bool(Operation *)> through = {});

SmallVector<Value> aliasClosure(Value buffer);

struct Access {
  bool reads = false, writes = false;

  Access &operator|=(Access other) {
    reads |= other.reads;
    writes |= other.writes;
    return *this;
  }
};

Access accessOf(OpOperand &use);

LogicalResult bufferizeTiedOp(Operation *op, RewriterBase &rewriter,
                              const bufferization::BufferizationOptions &options,
                              bufferization::BufferizationState &state,
                              function_ref<OpOperand *(OpResult)> tied);

// Look up an existing SSA size for a dynamic dimension without building IR.
Value explicitDimSize(Value value, unsigned dim);

Value dimValue(OpBuilder &builder, Location loc, Value buffer, int64_t dim);

SmallVector<OpFoldResult> windowSizes(OpBuilder &builder, Location loc, Value source, int64_t dim,
                                      OpFoldResult length);
Value sliceAlongDim(OpBuilder &builder, Location loc, Value source, int64_t dim,
                    OpFoldResult offset, OpFoldResult length);

Value loadIdx(OpBuilder &builder, Location loc, Value buffer, ValueRange pos);

SmallVector<Value> dimValues(OpBuilder &builder, Location loc, Value buffer, int64_t count);

SmallVector<Value> dynamicDimValues(OpBuilder &builder, Location loc, Value buffer, int64_t fromDim = 0);

template <typename OpT, typename ElemT = OpT> SmallVector<ElemT> collectOps(Operation *root) {
  SmallVector<ElemT> ops;
  root->walk([&](OpT op) { ops.push_back(op); });
  return ops;
}

template <typename MapT, typename KeyT>
std::optional<typename MapT::mapped_type> lookupOptional(const MapT &map, const KeyT &key) {
  auto found = map.find(key);
  if (found == map.end())
    return std::nullopt;
  return found->second;
}

}
}

#endif
