// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "SizeAnalysis.h"

#include "DefUse.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ShapedOpInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/StringExtras.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <set>

using namespace mlir;
using namespace mlir::epic;
using presburger::BoundType;

DimSizeBounds::DimSizeBounds(const Variable &var, const StopConditionFn &stop)
    : ValueBoundsConstraintSet(
          var.getContext(),
          [this, stop](Value value, std::optional<int64_t> dim, ValueBoundsConstraintSet &set) {
            if (!stop(value, dim, set))
              return false;
            kept.insert({value, dim.value_or(kIndexValue)});
            return true;
          }) {
  pos = insert(var, false);
  processWorklist();
  projectOut([&](ValueDim column) { return !kept.contains(column); });
  projectOutAnonymous(pos);
}

DimSizeBounds::DimSizeBounds(const Variable &var, DimSizeStop stop)
    : DimSizeBounds(var, [stop](Value value, std::optional<int64_t> dim, ValueBoundsConstraintSet &) {
        return stop(value, dim);
      }) {}

DimSizeBounds::DimSizeBounds(const Variable &var, Operation *scope)
    : DimSizeBounds(var, [scope](Value value, std::optional<int64_t>) { return !definedWithin(value, scope); }) {}

DimSizeBounds::DimSizeBounds(Value shaped, unsigned dim, function_ref<bool(Value, unsigned)> known)
    : DimSizeBounds(dimSizeOf(shaped, dim), [known](Value v, std::optional<int64_t> axis) {
        return axis ? known(v, *axis) : !v.getDefiningOp<ShapedDimOpInterface>();
      }) {}

FailureOr<ReifiedDimSize> DimSizeBounds::upperBoundOutside(Operation *scope) {
  // A named size can itself be local.
  projectOut([&](ValueDim column) { return definedWithin(column.first, scope); });
  return upperBound();
}

std::optional<int64_t> DimSizeBounds::constantUpperBound() const {
  return cstr.getConstantBound64(BoundType::UB, pos);
}

ConstantIntRanges DimSizeBounds::constantRange() const {
  auto side = [&](BoundType boundType, int64_t none) {
    return APInt(64, cstr.getConstantBound64(boundType, pos).value_or(none), true);
  };
  APInt lower = side(BoundType::LB, std::numeric_limits<int64_t>::min());
  APInt upper = side(BoundType::UB, std::numeric_limits<int64_t>::max());
  return ConstantIntRanges::fromSigned(lower, llvm::APIntOps::smax(lower, upper));
}

FailureOr<ReifiedDimSize> DimSizeBounds::reify(BoundType side) {
  SmallVector<AffineMap> lower(1), upper(1);
  // Project anonymous quotients before computing the full set of bounds.
  if (side != BoundType::EQ && cstr.getNumLocalVars())
    cstr.projectOut(cstr.getNumDimAndSymbolVars(), cstr.getNumLocalVars());
  if (side == BoundType::EQ || cstr.getNumEqualities()) {
    cstr.getSliceBounds(pos, 1, builder.getContext(), &lower, &upper, true);
  } else {
    // getSliceBounds may keep just the constant in min(parameter, constant).
    std::tie(lower.front(), upper.front()) =
        cstr.getLowerAndUpperBound(0, pos, 1, cstr.getNumDimVars(), {}, builder.getContext(), true);
  }
  AffineMap bound = side == BoundType::LB ? lower.front() : upper.front();
  if (!bound || !bound.getNumResults())
    return failure();
  if (side == BoundType::EQ && (bound != lower.front() || bound.getNumResults() != 1))
    return failure();
  if (bound.getNumResults() > 1)
    bound = removeDuplicateExprs(bound);

  llvm::SmallBitVector unused = getUnusedSymbolsBitVector(bound);
  ReifiedDimSize result{compressSymbols(bound, unused), {}, side};
  for (unsigned i : unused.flip().set_bits()) {
    auto [value, dim] = *positionToValueDim[i + 1];
    result.operands.emplace_back(value, dim == kIndexValue ? std::nullopt : std::optional(dim));
  }
  return result;
}

std::optional<ValueDimList::value_type> DimSizeBounds::soleLeaf() {
  if (auto dimSize = exact(); succeeded(dimSize))
    if (auto *operand = dimSize->soleOperand())
      return *operand;
  return std::nullopt;
}

const ValueDimList::value_type *ReifiedDimSize::soleOperand() const {
  if (operands.size() != 1 || map.getNumResults() != 1 ||
      !isa<AffineDimExpr, AffineSymbolExpr>(map.getResult(0)))
    return nullptr;
  return &operands.front();
}

BlockArgument ReifiedDimSize::soleArgument() const {
  auto *operand = soleOperand();
  return operand && !operand->second ? dyn_cast<BlockArgument>(operand->first) : nullptr;
}

OpFoldResult ReifiedDimSize::materialize(OpBuilder &builder, Location loc,
                                         ArrayRef<OpFoldResult> values) const {
  if (soleOperand())
    return values.front();
  AffineMap dims = AffineMap::getMultiDimIdentityMap(values.size(), map.getContext());
  AffineMap overDims = map.replaceDimsAndSymbols({}, dims.getResults(), values.size(), 0);
  if (overDims.getNumResults() == 1)
    return affine::makeComposedFoldedAffineApply(builder, loc, overDims, values);
  if (side == BoundType::LB)
    return affine::makeComposedFoldedAffineMax(builder, loc, overDims, values);
  return affine::makeComposedFoldedAffineMin(builder, loc, overDims, values);
}

OpFoldResult ReifiedDimSize::materialize(OpBuilder &builder, Location loc) const {
  SmallVector<OpFoldResult> values;
  for (auto [value, dim] : operands) {
    if (dim)
      values.push_back(dimValue(builder, loc, value, *dim));
    else
      values.push_back(value);
  }
  return materialize(builder, loc, values);
}

Value mlir::epic::findDimSize(Value value, unsigned dim, function_ref<Value(Value, unsigned)> lookup) {
  if (Value size = lookup(value, dim))
    return size;
  auto known = [&](Value v, unsigned axis) { return bool(lookup(v, axis)); };
  auto leaf = DimSizeBounds(value, dim, known).soleLeaf();
  if (!leaf)
    return {};
  return leaf->second ? lookup(leaf->first, *leaf->second) : leaf->first;
}

Attribute mlir::epic::dimSizeExpr(Value value, unsigned dim) {
  auto type = cast<ShapedType>(value.getType());
  Builder builder(value.getContext());
  if (!type.isDynamicDim(dim))
    return builder.getI64IntegerAttr(type.getDimSize(dim));
  auto exact = DimSizeBounds(dimSizeOf(value, dim), isNamedParam).exact();
  if (failed(exact))
    return nullptr;
  if (auto fixed = dyn_cast<AffineConstantExpr>(exact->map.getResult(0)))
    return builder.getI64IntegerAttr(fixed.getValue());
  if (auto arg = exact->soleArgument())
    return paramName(arg);
  return AffineMapAttr::get(exact->map);
}

SlotOp mlir::epic::scalarSlotOf(Value value) {
  auto load = value.getDefiningOp<memref::LoadOp>();
  SlotRefOp ref = load ? load.getMemRef().getDefiningOp<SlotRefOp>() : nullptr;
  if (!ref || ref.getType().getRank() != 0)
    return nullptr;
  return ref.getSlotOp();
}

Value mlir::epic::skipIndexCasts(Value value) {
  while (isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(value.getDefiningOp()))
    value = value.getDefiningOp()->getOperand(0);
  return value;
}

StringAttr mlir::epic::paramName(Value value) {
  Value src = skipIndexCasts(value);
  if (auto arg = dyn_cast<BlockArgument>(src)) {
    func::FuncOp fn = entryFuncOf(arg);
    if (!fn)
      return nullptr;
    return fn.getArgAttrOfType<StringAttr>(arg.getArgNumber(), annot::kParam);
  }
  if (auto slotDim = src.getDefiningOp<SlotDimOp>())
    return slotDim.getDimParamAttr();
  if (SlotOp slot = scalarSlotOf(src); slot && !slot.isMutable())
    return slot.getParamAttr();
  return nullptr;
}

std::string mlir::epic::paramNamesOf(Value value) {
  std::set<std::string> names;
  llvm::SmallSetVector<Value, 8> pending;
  pending.insert(value);
  for (size_t i = 0; i < pending.size(); ++i) {
    Value next = pending[i];
    if (StringAttr name = paramName(next)) {
      names.insert(("'" + name.getValue() + "'").str());
      continue;
    }
    if (Operation *def = next.getDefiningOp())
      pending.insert(def->operand_begin(), def->operand_end());
  }
  return llvm::join(names, ", ");
}

bool mlir::epic::isNamedParam(Value value, std::optional<int64_t> dim) { return !dim && paramName(value); }

static StreamOp streamSplitting(Value value, std::optional<int64_t> dim) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return nullptr;
  auto stream = dyn_cast<StreamOp>(arg.getOwner()->getParentOp());
  if (!stream || !dim || arg != stream.getTile() || *dim != int64_t(stream.getDim()))
    return nullptr;
  return stream;
}

FailureOr<ReifiedDimSize> mlir::epic::boundOutside(Value size, Operation *scope) {
  if (!definedWithin(size, scope))
    return ReifiedDimSize{
        AffineMap::get(0, 1, getAffineSymbolExpr(0, size.getContext())), {{size, std::nullopt}}};
  auto stop = [&](Value value, std::optional<int64_t> dim) {
    return isNamedParam(value, dim) || !definedWithin(value, scope);
  };
  DimSizeBounds bounds(size, stop);
  if (auto limit = bounds.constantUpperBound())
    return ReifiedDimSize{AffineMap::getConstantMap(*limit, size.getContext()), {}, BoundType::UB};
  return bounds.upperBoundOutside(scope);
}

using SizeRange = SizeResolver::SizeRange;

static ConstantIntRanges point(Type type, int64_t value) {
  return ConstantIntRanges::constant(
      APInt(64, value, true).sextOrTrunc(ConstantIntRanges::getStorageBitwidth(type)));
}

static bool isUnbounded(const ConstantIntRanges &range) {
  return range.smin().isMinSignedValue() || range.smax().isMaxSignedValue();
}

static std::optional<SizeValue> toSizeValue(const SizeRange &range) {
  if (std::optional<APInt> value = range.range.getConstantValue())
    return SizeValue{value->getSExtValue(), true, range.profiled, range.selectionRate};
  if (range.range.smax().isMaxSignedValue())
    return std::nullopt;
  return SizeValue{range.range.smax().getSExtValue(), false, range.profiled};
}

std::optional<SizeValue> SizeResolver::of(const Source &source) {
  return toSizeValue(rangeOf(source));
}

void SizeResolver::bind(Value value, int64_t lower, int64_t upper, bool profiled) {
  rangeCache.clear();
  bindings.emplace_back(sourceOf(value, std::nullopt),
                        SizeRange{ConstantIntRanges::fromSigned(APInt(64, lower), APInt(64, upper)), profiled});
}

static AffineMap differenceMap(MLIRContext *ctx) {
  return AffineMap::get(2, 0, getAffineDimExpr(0, ctx) - getAffineDimExpr(1, ctx));
}

std::optional<SizeValue> SizeResolver::itersOf(LoopBounds bounds) {
  std::optional<SizeValue> step = of(bounds.step);
  if (!step || !step->exact)
    return std::nullopt;
  auto span = toSizeValue(rangeOfAffine(differenceMap(bounds.step.getContext()), {bounds.upper, bounds.lower}));
  if (!span)
    return std::nullopt;
  int64_t numIterations = llvm::divideCeil(std::max<int64_t>(span->value, 0), step->value);
  return SizeValue{numIterations, span->exact, span->profiled || step->profiled};
}

std::optional<SizeValue> SizeResolver::itersOf(linalg::LinalgOp op, unsigned loop) {
  Value operand;
  unsigned dim;
  if (failed(op.mapIterationSpaceDimToOperandDim(loop, operand, dim)))
    return std::nullopt;
  return of(operand, dim);
}

SizeResolver::Source SizeResolver::sourceOf(Value value, std::optional<int64_t> dim) {
  if (Value actual = arguments.lookup(value))
    return sourceOf(actual, dim);
  if (dim) {
    if (Value size = explicitDimSize(value, *dim))
      return sourceOf(size, {});
  } else if (auto query = value.getDefiningOp<ShapedDimOpInterface>()) {
    if (auto axis = getConstantIntValue(query.getDimension()))
      return sourceOf(query.getShapedValue(), axis);
  }
  return {value, dim};
}

FailureOr<ReifiedDimSize> SizeResolver::entryUpperBound(const Source &source, DimSizeStop available) {
  auto [root, axis] = source;
  auto stop = [&](Value value, std::optional<int64_t> dim, ValueBoundsConstraintSet &set) {
    if (value != root && available(value, dim))
      return true;
    if (Value actual = arguments.lookup(value)) {
      auto bound = set.bound(value);
      if (dim)
        bound[*dim];
      bound == set.getExpr(actual, dim);
    } else if (auto segment = value.getDefiningOp<WorkerSegmentOp>()) {
      set.bound(value) >= 0;
      if (auto partition = partitionOf(segment))
        set.bound(value) <= set.getExpr(partition.getPhys(), 0);
    }
    return false;
  };
  return DimSizeBounds({root, axis}, stop).upperBound();
}

SizeRange SizeResolver::rangeOf(const Source &key) {
  auto [value, dim] = key;
  Type type = dim ? IndexType::get(value.getContext()) : value.getType();
  if (dim) {
    auto shaped = cast<ShapedType>(value.getType());
    if (!shaped.isDynamicDim(*dim))
      return {point(type, shaped.getDimSize(*dim))};
  }
  if (auto known = rangeCache.find(key); known != rangeCache.end())
    return known->second;

  for (const auto &[source, range] : llvm::reverse(bindings))
    if (source == key)
      return range;

  std::optional<SizeRange> range;
  if (StringAttr name = dim ? StringAttr() : paramName(value)) {
    if (auto size = lookupOptional(profile.sizes, name.getValue().str()))
      range = SizeRange{point(type, *size), true, lookupOptional(profile.selectionRates, name.getValue().str())};
  } else {
    if (!dim && isa<OpResult>(value))
      range = computedBy(cast<OpResult>(value));
    if (!range && type.isIndex())
      range = solve({value, dim}, value);
  }
  if (!range)
    range = SizeRange{ConstantIntRanges::maxRange(ConstantIntRanges::getStorageBitwidth(type))};
  rangeCache.try_emplace(key, *range);
  return *range;
}

SizeResolver::OperandRanges SizeResolver::rangesOf(ValueRange operands) {
  OperandRanges inputs;
  for (Value operand : operands) {
    SizeRange one = rangeOf(sourceOf(operand, {}));
    inputs.profiled |= one.profiled;
    inputs.ranges.push_back(std::move(one.range));
  }
  return inputs;
}

std::optional<SizeRange> SizeResolver::computedBy(OpResult value) {
  Operation *def = value.getOwner();
  if (auto affineOp = dyn_cast<affine::AffineApplyOp>(def))
    return rangeOfAffine(affineOp.getMap(), affineOp.getOperands());
  if (auto min = dyn_cast<affine::AffineMinOp>(def))
    return rangeOfAffine(min.getMap(), def->getOperands());
  if (auto max = dyn_cast<affine::AffineMaxOp>(def))
    return rangeOfAffine(max.getMap(), def->getOperands(), true);
  if (value.getType().isIndex() && isa<arith::SubIOp>(def))
    return rangeOfAffine(differenceMap(value.getContext()), def->getOperands());
  auto infer = dyn_cast<InferIntRangeInterface>(def);
  bool canInferRange =
      infer && llvm::all_of(def->getOperandTypes(), [](Type type) { return type.isIntOrIndex(); });
  if (!canInferRange)
    return std::nullopt;

  auto [ranges, profiled] = rangesOf(def->getOperands());
  // A cast or division can make an unknown endpoint look like a finite size.
  bool narrows = isa<CastOpInterface, arith::CeilDivSIOp, arith::FloorDivSIOp, arith::DivSIOp,
                     arith::DivUIOp, arith::ShRSIOp, arith::ShRUIOp>(def);
  if (narrows && !ranges.front().getConstantValue() && isUnbounded(ranges.front()))
    return std::nullopt;
  std::optional<SizeRange> range;
  infer.inferResultRanges(ranges, [&](Value result, const ConstantIntRanges &each) {
    if (result == value)
      range = SizeRange{each, profiled};
  });
  return range;
}

SizeRange SizeResolver::rangeOfAffine(AffineMap map, ValueRange operands, bool takeMax) {
  OperandRanges inputs = rangesOf(operands);
  ArrayRef<ConstantIntRanges> ranges(inputs.ranges);
  // Keep related bounds such as min(start + chunk, end) - start in one constraint set.
  bool symbolic = llvm::any_of(ranges, [](const auto &range) { return !range.getConstantValue(); });
  auto evaluate = [&](unsigned i) -> SizeRange {
    if (symbolic) {
      AffineMap side = map.getNumResults() == 1 ? map : map.getSubMap(i);
      return solve({side, operands}, side.isIdentity() ? operands.front() : Value());
    }
    return {intrange::inferAffineExpr(
                map.getResult(i), ranges.take_front(map.getNumDims()), ranges.drop_front(map.getNumDims())),
            inputs.profiled};
  };
  if (map.getNumResults() == 1)
    return evaluate(0);
  auto join = takeMax ? intrange::inferMaxS : intrange::inferMinS;
  ConstantIntRanges range = evaluate(0).range;
  for (unsigned i = 1; i < map.getNumResults(); ++i)
    range = join({range, evaluate(i).range});
  return {range, inputs.profiled};
}

SizeRange SizeResolver::solve(const ValueBoundsConstraintSet::Variable &variable, Value root) {
  bool profiled = false;
  unsigned numLeaves = 0;
  std::optional<SizeRange> singleLeaf;
  DimSizeBounds bounds(variable, [&](Value value, std::optional<int64_t> dim, ValueBoundsConstraintSet &set) {
    if (dim) {
      Value same = arguments.lookup(value);
      if (StreamOp stream = streamSplitting(value, dim); stream && tileBound == TileBound::whole)
        same = stream.getSource();
      if (same)
        set.bound(value)[*dim] == set.getExpr(same, dim);
      return bool(same);
    }
    if (value == root)
      return false;
    SizeRange reached = rangeOf(sourceOf(value, {}));
    profiled |= reached.profiled;
    if (root && ++numLeaves == 1 && reached.selectionRate)
      singleLeaf = reached;
    if (!reached.range.smin().isMinSignedValue())
      set.bound(value) >= reached.range.smin().getSExtValue();
    if (!reached.range.smax().isMaxSignedValue())
      set.bound(value) <= reached.range.smax().getSExtValue();
    return root || reached.range.getConstantValue();
  });
  ConstantIntRanges range = bounds.constantRange();
  std::optional<double> selectionRate;
  if (singleLeaf && numLeaves == 1 && singleLeaf->range == range)
    selectionRate = singleLeaf->selectionRate;
  return {range, profiled, selectionRate};
}

void SizeResolver::bindKernel(KernelOp kernel, DispatchKernelOp dispatch) {
  rangeCache.clear();
  arguments.clear();
  for (auto [arg, actual] : llvm::zip(kernel.getOperandArguments(), dispatch.getOperands()))
    arguments[arg] = actual;
}

PpnPartitionOp SizeResolver::partitionOf(WorkerSegmentOp segment) {
  Value starts = arguments.lookup(segment.getStarts());
  if (!starts)
    starts = segment.getStarts();
  for (Operation *user : starts.getUsers())
    if (auto partition = dyn_cast<PpnPartitionOp>(user); partition && partition.getStarts() == starts)
      return partition;
  return nullptr;
}

std::optional<SizeValue> SizeResolver::slotDimSize(SlotOp slot, unsigned dim, const SymbolUserMap &users) {
  MemRefType type = slot.getType();
  if (!type.isDynamicDim(dim))
    return SizeValue{type.getDimSize(dim), true};
  for (Operation *user : users.getUsers(slot))
    if (auto ref = dyn_cast<SlotRefOp>(user))
      if (auto dimSize = of(ref.getResult(), dim))
        return dimSize;
  return std::nullopt;
}

static std::optional<SizeValue>
sizeProduct(unsigned count, function_ref<std::optional<SizeValue>(unsigned)> at) {
  SizeValue product{1};
  for (unsigned i = 0; i < count; ++i) {
    auto factor = at(i);
    if (!factor)
      return std::nullopt;
    product = product * *factor;
  }
  return product;
}

std::optional<SizeValue> mlir::epic::productOfSizes(ArrayRef<std::optional<SizeValue>> sizes) {
  return sizeProduct(sizes.size(), [&](unsigned i) { return sizes[i]; });
}

std::optional<SizeValue> SizeResolver::elements(Value value) {
  if (auto type = dyn_cast<ShapedType>(value.getType()))
    return sizeProduct(type.getRank(), [&](unsigned dim) { return of(value, dim); });
  return SizeValue{1};
}

SizeValue mlir::epic::bytesOf(const SizeValue &elems, Type elemType) {
  return elems * SizeValue{elemByteWidth(elemType)};
}

std::optional<SizeValue> SizeResolver::bytes(SlotOp slot, const SymbolUserMap &users) {
  auto type = slot.getType();
  auto count = sizeProduct(type.getRank(), [&](unsigned dim) { return slotDimSize(slot, dim, users); });
  if (!count)
    return std::nullopt;
  return bytesOf(*count, type.getElementType());
}

std::optional<SizeValue> SizeResolver::bytes(Value value) {
  if (auto type = dyn_cast<ShapedType>(value.getType()); type && type.hasStaticShape())
    return SizeValue{unitBytes(type)};
  if (auto count = elements(value))
    return bytesOf(*count, getElementTypeOrSelf(value));
  return std::nullopt;
}
