// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_SIZEANALYSIS_H
#define EPIC_LIB_ANALYSIS_SIZEANALYSIS_H

#include "Epic/EpicOps.h"
#include "Epic/Profile.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
class SymbolUserMap;
namespace epic {

enum class TileBound {
  chunk,
  whole,
};

struct SizeValue {
  int64_t value = 0;
  bool exact = true;
  bool profiled = false;
  std::optional<double> selectionRate;

  SizeValue operator*(const SizeValue &other) const {
    return {value * other.value, exact && other.exact, profiled || other.profiled};
  }
  SizeValue operator+(const SizeValue &other) const {
    return {value + other.value, exact && other.exact, profiled || other.profiled};
  }
};

struct ReifiedDimSize {
  AffineMap map;
  ValueDimList operands;
  presburger::BoundType side = presburger::BoundType::EQ;

  const ValueDimList::value_type *soleOperand() const;
  BlockArgument soleArgument() const;

  OpFoldResult materialize(OpBuilder &builder, Location loc, ArrayRef<OpFoldResult> values) const;
  OpFoldResult materialize(OpBuilder &builder, Location loc) const;
};

using DimSizeStop = function_ref<bool(Value, std::optional<int64_t>)>;

Value findDimSize(Value value, unsigned dim,
                  function_ref<Value(Value, unsigned)> lookup = explicitDimSize);

class DimSizeBounds : public ValueBoundsConstraintSet {
public:
  DimSizeBounds(const Variable &var, const StopConditionFn &stop);
  DimSizeBounds(const Variable &var, DimSizeStop stop);
  DimSizeBounds(const Variable &var, Operation *scope);
  DimSizeBounds(Value shaped, unsigned dim, function_ref<bool(Value, unsigned)> known);

  FailureOr<ReifiedDimSize> upperBoundOutside(Operation *scope);
  ConstantIntRanges constantRange() const;
  std::optional<int64_t> constantUpperBound() const;

  FailureOr<ReifiedDimSize> exact() { return reify(presburger::BoundType::EQ); }
  FailureOr<ReifiedDimSize> upperBound() { return reify(presburger::BoundType::UB); }
  FailureOr<ReifiedDimSize> lowerBound() { return reify(presburger::BoundType::LB); }
  std::optional<ValueDimList::value_type> soleLeaf();

private:
  FailureOr<ReifiedDimSize> reify(presburger::BoundType side);

  DenseSet<ValueDim> kept;
  int64_t pos;
};

Attribute dimSizeExpr(Value value, unsigned dim);

class SizeResolver {
public:
  struct SizeRange {
    ConstantIntRanges range;
    bool profiled = false;
    std::optional<double> selectionRate;
  };

  using Source = ValueDimList::value_type;
  Source sourceOf(Value value, std::optional<int64_t> dim);

  explicit SizeResolver(const Profile &profile, TileBound tileBound = TileBound::chunk)
      : profile(profile), tileBound(tileBound) {}

  [[nodiscard]] auto scope() {
    return llvm::scope_exit([this, base = bindings.size()] {
      if (bindings.size() != base) {
        bindings.truncate(base);
        rangeCache.clear();
      }
    });
  }

  void bind(Value value, int64_t lower, int64_t upper, bool profiled);
  void bindKernel(KernelOp kernel, DispatchKernelOp dispatch);
  PpnPartitionOp partitionOf(WorkerSegmentOp segment);

  FailureOr<ReifiedDimSize> entryUpperBound(const Source &source, DimSizeStop available);
  std::optional<SizeValue> of(const Source &source);
  std::optional<SizeValue> of(Value value, std::optional<int64_t> dim = {}) {
    return of(sourceOf(value, dim));
  }

  std::optional<SizeValue> elements(Value value);
  std::optional<SizeValue> bytes(Value value);
  std::optional<SizeValue> bytes(SlotOp slot, const SymbolUserMap &users);

  std::optional<SizeValue> slotDimSize(SlotOp slot, unsigned dim, const SymbolUserMap &users);

  std::optional<SizeValue> itersOf(LoopBounds bounds);
  std::optional<SizeValue> itersOf(linalg::LinalgOp op, unsigned loop);

private:
  struct OperandRanges {
    SmallVector<ConstantIntRanges> ranges;
    bool profiled = false;
  };
  OperandRanges rangesOf(ValueRange operands);
  SizeRange rangeOf(const Source &source);
  std::optional<SizeRange> computedBy(OpResult value);
  SizeRange rangeOfAffine(AffineMap map, ValueRange operands, bool takeMax = false);
  SizeRange solve(const ValueBoundsConstraintSet::Variable &variable, Value root);

  const Profile &profile;
  TileBound tileBound;
  DenseMap<Value, Value> arguments;
  SmallVector<std::pair<Source, SizeRange>, 2> bindings;
  DenseMap<Source, SizeRange> rangeCache;
};

Value skipIndexCasts(Value value);

SlotOp scalarSlotOf(Value value);

StringAttr paramName(Value value);

std::string paramNamesOf(Value value);

bool isNamedParam(Value value, std::optional<int64_t> dim);

FailureOr<ReifiedDimSize> boundOutside(Value size, Operation *scope);

std::optional<SizeValue> productOfSizes(ArrayRef<std::optional<SizeValue>> sizes);

SizeValue bytesOf(const SizeValue &elems, Type elemType);

}
}

#endif
