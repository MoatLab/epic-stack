// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicOps.h"

#include "Epic/EpicDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"

using namespace mlir;
using namespace mlir::epic;

ExternOp CallExternalOp::getExternOp() {
  return (*this)->getParentOfType<ModuleOp>().lookupSymbol<ExternOp>(getCalleeAttr());
}

static auto tensorDestinations(CallExternalOp call, ExternOp decl) {
  return llvm::make_filter_range(decl.getMut(), [call](int64_t index) {
    return isa<TensorType>(call->getOperand(index).getType());
  });
}

LogicalResult CallExternalOp::verifySymbolUses(SymbolTableCollection &symbols) {
  ModuleOp module = (*this)->getParentOfType<ModuleOp>();
  auto decl = module ? symbols.lookupSymbolIn<ExternOp>(module, getCalleeAttr()) : ExternOp();
  if (!decl)
    return emitOpError() << "expected an epic.extern declaration for @" << getCallee();
  unsigned expected = decl.getFunctionType().getNumInputs();
  if (getNumOperands() != expected)
    return emitOpError() << "@" << getCallee() << " expects " << expected
                         << " operands, got " << getNumOperands();
  if (!decl.getMut().empty() && decl.getMut().back() >= expected)
    return emitOpError() << "@" << getCallee() << " mutates nonexistent operand #" << decl.getMut().back();

  auto direct = decl.getFunctionType().getResults();
  if (llvm::any_of(direct, llvm::IsaPred<ShapedType>))
    return emitOpError() << "@" << getCallee() << " must pass tensor results as writable operands";
  if (getNumResults() < direct.size() ||
      !llvm::equal(getResults().take_front(direct.size()).getTypes(), direct))
    return emitOpError() << "scalar results disagree with the declaration of @" << getCallee();
  unsigned result = direct.size();
  for (int64_t index : tensorDestinations(*this, decl)) {
    auto dest = cast<TensorType>(getOperand(index).getType());
    if (result == getNumResults() || !dest.hasRank() ||
        getResult(result).getType() != RankedTensorType::get(dest.getShape(), dest.getElementType()))
      return emitOpError() << "expected a tensor result matching writable operand #" << index;
    ++result;
  }
  if (result != getNumResults())
    return emitOpError() << "unexpected result #" << result << " with no corresponding writable operand";
  return success();
}

void CallExternalOp::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  ExternOp externOp = getExternOp();
  for (OpOperand &operand : getOperation()->getOpOperands()) {
    if (!isa<ShapedType>(operand.get().getType()) || externOp.isWriteOnly(operand.getOperandNumber()))
      continue;
    effects.emplace_back(MemoryEffects::Read::get(), &operand);
  }
  for (int64_t idx : externOp.getMut())
    effects.emplace_back(MemoryEffects::Write::get(), &getOperation()->getOpOperand(idx));
}

std::optional<unsigned> CallExternalOp::resultOfOperand(unsigned operandNumber) {
  ExternOp decl = getExternOp();
  unsigned result = decl.getFunctionType().getNumResults();
  for (int64_t index : tensorDestinations(*this, decl)) {
    if (index == operandNumber)
      return result;
    ++result;
  }
  return std::nullopt;
}

OpOperand &CallExternalOp::getWrittenOperand(OpResult result) {
  ExternOp decl = getExternOp();
  unsigned offset = result.getResultNumber() - decl.getFunctionType().getNumResults();
  return getOperation()->getOpOperand(*std::next(tensorDestinations(*this, decl).begin(), offset));
}

FailureOr<OpFoldResult> CallExternalOp::reifyDimOfResult(OpBuilder &builder, int resultNumber, int dim) {
  OpOperand &tied = getWrittenOperand(getOperation()->getResult(resultNumber));
  return tensor::getMixedSize(builder, getLoc(), tied.get(), dim);
}

LogicalResult CompactOp::verifyRegions() {
  auto shape = getIndicesInit().getType().getShape();
  if (shape.empty() || failed(verifyCompatibleShape(shape.drop_back(), getCountInit().getType().getShape())))
    return emitOpError("expected one count per row");
  Block &body = getPayload().front();
  if (getIns().empty() || getIns().size() != body.getNumArguments())
    return emitOpError("expected inputs and one payload argument per input");
  for (auto [input, arg] : llvm::zip_equal(getIns(), body.getArguments())) {
    if (failed(verifyCompatibleShape(input.getType(), getIndicesInit().getType())))
      return emitOpError("expected inputs with the same shape as the row indices");
    if (arg.getType() != getElementTypeOrSelf(input))
      return emitOpError("expected payload arguments of the input element types");
  }
  auto yield = dyn_cast<YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1u + hasValues() || !yield.getOperand(0).getType().isInteger(1))
    return emitOpError("expected a predicate and one value if packing values");
  if (hasValues() && (failed(verifyCompatibleShape(getValuesInit().getType(), getIndicesInit().getType())) ||
                      yield.getOperand(1).getType() != getElementTypeOrSelf(getValuesInit())))
    return emitOpError("expected a destination matching the index shape and the yielded element type");
  return success();
}

OpOperand *CompactOp::forwardedInput(unsigned k) {
  Operation *yield = getPayload().front().getTerminator();
  if (k >= yield->getNumOperands())
    return nullptr;
  auto arg = dyn_cast<BlockArgument>(yield->getOperand(k));
  return arg && arg.getOwner() == &getPayload().front() ? &getInsMutable()[arg.getArgNumber()] : nullptr;
}

bool CondKeyOp::detachNonConditionalUses(RewriterBase &rewriter) {
  bool changed = false;
  for (OpOperand &use : llvm::make_early_inc_range(getResult().getUses())) {
    if (isa<scf::IfOp>(use.getOwner()))
      continue;
    rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(getCondition()); });
    changed = true;
  }
  return changed;
}

LogicalResult CondKeyOp::canonicalize(CondKeyOp op, PatternRewriter &rewriter) {
  return success(op.detachNonConditionalUses(rewriter));
}

LogicalResult MergeSparseOp::verify() {
  if (getInputs().empty() || !getElementTypeOrSelf(getIndices()).isInteger(32))
    return emitOpError("expected i32 row indices as the last input");
  if (getInputs().size() != getOutputs().size())
    return emitOpError("expected one destination per input");
  auto shares = getStarts().getType();
  if (!shares.hasStaticShape() || !shares.getNumElements() ||
      shares.getShape() != getCounts().getType().getShape())
    return emitOpError("expected one start and count per worker with a positive static worker count");
  for (auto [input, output] : llvm::zip_equal(getInputs(), getOutputs()))
    if (getElementTypeOrSelf(input) != getElementTypeOrSelf(output))
      return emitOpError("expected matching input and destination element types");
  return success();
}
