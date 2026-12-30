// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "LoopDependence.h"

#include "BufferAccess.h"
#include "DefUse.h"

#include "mlir/Analysis/Presburger/Simplex.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"

using namespace mlir;
using namespace mlir::epic;

namespace {

class IterationOverlap : public ValueBoundsConstraintSet {
public:
  explicit IterationOverlap(scf::ForOp loop)
      : ValueBoundsConstraintSet(loop.getContext(),
                                 [loop](Value value, std::optional<int64_t>,
                                        ValueBoundsConstraintSet &) mutable {
                                   return value == loop.getInductionVar();
                                 }),
        loop(loop) {}

  bool mayOverlap(const HyperrectangularSlice &slice, const HyperrectangularSlice &later) {
    auto step = getConstantIntValue(loop.getStep());
    if (!step)
      return true;
    Value inductionVar = loop.getInductionVar();
    getExpr(inductionVar);
    for (const HyperrectangularSlice *each : {&slice, &later})
      for (OpFoldResult term : llvm::concat<const OpFoldResult>(
               each->getMixedOffsets(), each->getMixedSizes()))
        getExpr(term);
    processWorklist();

    int64_t columns = cstr.getNumVars();
    presburger::IntegerPolyhedron twoIters(cstr);
    twoIters.setSpace(presburger::PresburgerSpace::getSetSpace(columns));
    presburger::IntegerPolyhedron laterIter = twoIters;
    twoIters.appendVar(presburger::VarKind::SetDim, columns);
    laterIter.insertVar(presburger::VarKind::SetDim, 0, columns);
    twoIters.append(laterIter);

    for (auto [column, valueDim] : llvm::enumerate(positionToValueDim)) {
      if (!valueDim || definedWithin(valueDim->first, loop))
        continue;
      SmallVector<int64_t> same(2 * columns + 1, 0);
      same[column] = 1;
      same[columns + column] = -1;
      twoIters.addEquality(same);
    }
    auto requireEndAfter =
        [&](ArrayRef<OpFoldResult> end, int64_t endColumn, OpFoldResult start, int64_t startColumn) {
          SmallVector<int64_t> row(2 * columns + 1, 0);
          auto add = [&](OpFoldResult term, int64_t firstColumn, int64_t sign) {
            if (std::optional<int64_t> literal = getConstantIntValue(term))
              row.back() += sign * *literal;
            else
              row[firstColumn + getPos(cast<Value>(term))] += sign;
          };
          for (OpFoldResult term : end)
            add(term, endColumn, 1);
          add(start, startColumn, -1);
          row.back() -= 1;
          twoIters.addInequality(row);
        };
    OpFoldResult prevEndOffset = builder.getIndexAttr(1 - *step);
    requireEndAfter({inductionVar, prevEndOffset}, columns, inductionVar, 0);
    for (size_t dim = 0; dim < slice.getMixedOffsets().size(); ++dim) {
      bool isNonUnitStride = !isOneInteger(slice.getMixedStrides()[dim]) ||
                             !isOneInteger(later.getMixedStrides()[dim]);
      if (isNonUnitStride)
        continue;
      OpFoldResult offset = slice.getMixedOffsets()[dim];
      OpFoldResult laterOffset = later.getMixedOffsets()[dim];
      requireEndAfter({offset, slice.getMixedSizes()[dim]}, 0, laterOffset, columns);
      requireEndAfter({laterOffset, later.getMixedSizes()[dim]}, columns, offset, 0);
    }
    return !presburger::Simplex(twoIters).isEmpty();
  }

private:
  scf::ForOp loop;
};
}

static std::optional<int64_t> inductionCoefficient(Value offset, Value inductionVar) {
  if (offset == inductionVar)
    return 1;
  if (!offset.getType().isIndex() || !inductionVar.getType().isIndex())
    return std::nullopt;

  AffineMap solved;
  ValueDimList operands;
  if (failed(ValueBoundsConstraintSet::computeDependentBound(
          solved, operands, presburger::BoundType::EQ, offset, {{inductionVar, std::nullopt}})))
    return std::nullopt;
  bool dependsOnlyOnIv = solved.getNumResults() == 1 && operands.size() == 1 &&
                         operands.front().first == inductionVar;
  if (!dependsOnlyOnIv)
    return std::nullopt;
  SmallVector<int64_t> terms;
  if (failed(getFlattenedAffineExpr(solved.getResult(0), solved.getNumDims(),
                                    solved.getNumSymbols(), &terms)))
    return std::nullopt;
  bool isIvMultiple = terms.size() == 2 && terms.back() == 0;
  if (!isIvMultiple)
    return std::nullopt;
  return terms.front();
}

bool mlir::epic::mayOverlapLaterIter(const HyperrectangularSlice &slice, const HyperrectangularSlice &later,
                                     scf::ForOp loop) {
  return IterationOverlap(loop).mayOverlap(slice, later);
}

static bool sameSlice(MLIRContext *ctx, const HyperrectangularSlice &a, const HyperrectangularSlice &b) {
  FailureOr<bool> equal = ValueBoundsConstraintSet::areEquivalentSlices(ctx, a, b);
  return succeeded(equal) && *equal;
}

static std::optional<HyperrectangularSlice>
iterPrivateSlice(BlockArgument arg, Value yielded, scf::ForOp loop, SmallVectorImpl<Operation *> &accesses) {
  Operation *lastWrite = yielded.getDefiningOp();
  if (!isa_and_nonnull<tensor::InsertSliceOp, tensor::InsertOp>(lastWrite))
    return std::nullopt;
  HyperrectangularSlice written = *accessedSlice(lastWrite);

  SmallVector<Value> versions{arg};
  for (unsigned next = 0; next < versions.size(); ++next)
    for (OpOperand &use : versions[next].getUses()) {
      Operation *user = use.getOwner();
      if (user == loop.getBody()->getTerminator())
        continue;
      accesses.push_back(user);
      if (auto dim = dyn_cast<tensor::DimOp>(user); dim && dim.getConstantIndex())
        continue;
      bool writes = isa<tensor::InsertSliceOp, tensor::InsertOp>(user) &&
                    cast<DestinationStyleOpInterface>(user).isDpsInit(&use);
      if (!writes && !isa<tensor::ExtractSliceOp, tensor::ExtractOp>(user))
        return std::nullopt;
      if (!sameSlice(loop.getContext(), *accessedSlice(user), written))
        return std::nullopt;
      if (writes)
        versions.push_back(user->getResult(0));
    }
  if (!llvm::is_contained(versions, yielded) || mayOverlapLaterIter(written, written, loop))
    return std::nullopt;
  return written;
}

static bool appendScatterWrite(scf::ForOp loop, unsigned pos, ScatterSplit &split) {
  BlockArgument arg = loop.getRegionIterArgs()[pos];
  Value yielded = loop.getYieldedValues()[pos];
  CarryAccess carry{pos};
  std::optional<HyperrectangularSlice> written = iterPrivateSlice(arg, yielded, loop, carry.accesses);
  if (!written)
    return false;

  std::optional<unsigned> axisDim;
  for (auto [dim, offset] : llvm::enumerate(written->getMixedOffsets())) {
    auto value = dyn_cast<Value>(offset);
    if (!value || !definedWithin(value, loop))
      continue;
    std::optional<int64_t> stride = inductionCoefficient(value, loop.getInductionVar());
    if (!stride || *stride <= 0 || axisDim)
      return false;
    if (split.inductionCoefficient && split.inductionCoefficient != *stride)
      return false;
    axisDim = unsigned(dim);
    split.inductionCoefficient = *stride;
  }
  if (!axisDim)
    return false;

  carry.dim = *axisDim;
  if (!split.writes.empty()) {
    const CarryAccess &first = split.writes.front();
    if (!isDimSizeOf(dimSizeOf(loop.getInitArgs()[pos], carry.dim), loop.getInitArgs()[first.pos], first.dim))
      return false;
  }
  split.writes.push_back(std::move(carry));
  return true;
}

static bool isIterPrivateCarry(BlockArgument arg, scf::ForOp loop) {
  Value yielded = loop.getTiedLoopYieldedValue(arg)->get();
  SmallVector<Operation *> accesses;
  return arg == yielded || iterPrivateSlice(arg, yielded, loop, accesses);
}

static bool isCarriedArg(Value value, Operation *loop) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg || arg.getOwner()->getParentOp() != loop)
    return false;
  if (auto forOp = dyn_cast<scf::ForOp>(loop))
    return llvm::is_contained(forOp.getRegionIterArgs(), arg);
  return llvm::is_contained(cast<StreamOp>(loop).getIterArgs(), arg);
}

bool mlir::epic::readsCarriedRange(TransferOp transfer, Operation *loop) {
  SmallVector<Value> needed{transfer.getSource()};
  if (Value mask = transfer.getMask())
    needed.push_back(mask);
  for (Operation *at = transfer->getParentOp(); at != loop; at = at->getParentOp())
    if (auto guard = dyn_cast<scf::IfOp>(at))
      needed.push_back(guard.getCondition());
  auto forOp = dyn_cast<scf::ForOp>(loop);
  DenseSet<Value> seen;
  while (!needed.empty()) {
    Value value = needed.pop_back_val();
    if (!definedWithin(value, loop) || !seen.insert(value).second)
      continue;
    if (isCarriedArg(value, loop))
      return true;
    Operation *def = value.getDefiningOp();
    if (!def)
      def = cast<BlockArgument>(value).getOwner()->getParentOp();
    if (def == loop)
      continue;
    Value source;
    if (auto extract = dyn_cast<tensor::ExtractOp>(def))
      source = extract.getTensor();
    else if (auto slice = dyn_cast<tensor::ExtractSliceOp>(def))
      source = slice.getSource();
    bool readsPrivateCarry = forOp && source && isCarriedArg(source, loop) &&
                             isIterPrivateCarry(cast<BlockArgument>(source), forOp);
    if (readsPrivateCarry) {
      llvm::append_range(needed, def->getOperands().drop_front());
      continue;
    }
    visitOperandsDefinedAbove(def, [&](OpOperand *use) { needed.push_back(use->get()); });
  }
  return false;
}

static bool usedInBody(Value value, scf::ForOp loop) {
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    return loop.getBodyRegion().isAncestor(user->getParentRegion());
  });
}

std::optional<ScatterSplit> mlir::epic::scatterSplitOf(scf::ForOp loop) {
  auto step = getConstantIntValue(loop.getStep());
  if (!step || (*step != 1 && !isConstantIntValue(loop.getLowerBound(), 0)))
    return std::nullopt;

  ScatterSplit split;
  for (auto [pos, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (arg == loop.getYieldedValues()[pos])
      continue;
    if (usedInBody(loop.getInitArgs()[pos], loop) || !appendScatterWrite(loop, pos, split))
      return std::nullopt;
  }
  if (split.writes.empty())
    return std::nullopt;
  split.chunkUnit = split.inductionCoefficient * *step;
  return split;
}
