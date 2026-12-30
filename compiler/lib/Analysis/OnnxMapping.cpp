// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "OnnxMapping.h"
#include "onnx.pb.h"

#include "CandidateDiagnostics.h"
#include "ComputeOps.h"
#include "DefUse.h"
#include "SizeAnalysis.h"

#include "Epic/EpicOps.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::epic;

int mlir::epic::onnxElemType(Type elem) {
  if (elem.isF16())
    return onnx::TensorProto::FLOAT16;
  if (elem.isF32())
    return onnx::TensorProto::FLOAT;
  if (elem.isF64())
    return onnx::TensorProto::DOUBLE;
  if (elem.isInteger(1))
    return onnx::TensorProto::BOOL;
  if (elem.isInteger(8))
    return onnx::TensorProto::INT8;
  if (elem.isInteger(16))
    return onnx::TensorProto::INT16;
  if (elem.isInteger(32))
    return onnx::TensorProto::INT32;
  if (elem.isInteger(64))
    return onnx::TensorProto::INT64;
  return onnx::TensorProto::UNDEFINED;
}

static bool nodeAccepts(StringRef node, Type elem) {
  if (isa<FloatType>(elem))
    return true;
  if (node == "MatMul" || node == "Gemm" || node == "ReduceSum")
    return elem.getIntOrFloatBitWidth() >= 32;
  if (node == "Conv")
    return false;
  if (node == "MaxPool")
    return elem.isInteger(8);
  return !elem.isInteger(1);
}

static std::optional<OnnxAccumulation> onnxAccumulation(Operation *op) {
  if (auto reduce = dyn_cast<linalg::ReduceOp>(op)) {
    auto kind = reductionKind(reduce);
    if (kind == CombineKind::addi || kind == CombineKind::addf)
      return OnnxAccumulation{"ReduceSum", *kind};
    return std::nullopt;
  }
  StringRef node = TypeSwitch<Operation *, StringRef>(op)
      .Case<linalg::MatmulTransposeBOp>([](auto) { return "Gemm"; })
      .Case<linalg::MatmulOp>([](auto op) { return op.hasUserDefinedMaps() ? "" : "MatMul"; })
      .Case<linalg::VecmatOp, linalg::MatvecOp>([](auto) { return "MatMul"; })
      .Case<linalg::Conv2DNhwcHwcfOp>([](auto) { return "Conv"; })
      .Case<linalg::PoolingNhwcMaxOp>([](auto) { return "MaxPool"; })
      .Default([](Operation *) { return ""; });
  if (node.empty())
    return std::nullopt;
  bool floating = isa<FloatType>(getElementTypeOrSelf(cast<linalg::LinalgOp>(op).getDpsInits()[0]));
  if (node == "MaxPool")
    return OnnxAccumulation{node, floating ? CombineKind::maximumf : CombineKind::maxs};
  return OnnxAccumulation{node, floating ? CombineKind::addf : CombineKind::addi};
}

static StringRef payloadNode(Operation &op) {
  return TypeSwitch<Operation *, StringRef>(&op)
      .Case<arith::AddFOp, arith::AddIOp>([](auto) { return "Add"; })
      .Case<arith::SubFOp, arith::SubIOp>([](auto) { return "Sub"; })
      .Case<arith::MulFOp, arith::MulIOp>([](auto) { return "Mul"; })
      .Case<arith::DivFOp>([](auto) { return "Div"; })
      .Case<arith::NegFOp>([](auto) { return "Neg"; })
      .Case<arith::TruncFOp, arith::ExtFOp>([](auto) { return "Cast"; })
      .Default([](Operation *) { return ""; });
}

static std::string unsupportedElementReason(Type elem, StringRef node) {
  return "computes on '" + debugString(elem) + "', which the ONNX `" + node.str() + "` does not take";
}

static std::string elementwiseReason(linalg::LinalgOp op, OnnxPayload &nodes) {
  Block *body = op.getBlock();
  Value yielded = body->getTerminator()->getOperand(0);
  if (!definingOpInBlock(yielded, body))
    return "yields a value no payload operation computes";
  auto isGraphValue = [&](Value value) {
    if (matchPattern(value, m_Constant()))
      return true;
    auto arg = dyn_cast<BlockArgument>(value);
    return value.getParentBlock() == body && (!arg || arg.getArgNumber() < op.getNumDpsInputs());
  };
  for (Operation &payload : body->without_terminator()) {
    StringRef node = payloadNode(payload);
    if (node.empty())
      return "carries a payload this backend does not read: '" + payload.getName().getStringRef().str() + "'";
    nodes.push_back(node);
    for (Type type : llvm::concat<const Type>(payload.getOperandTypes(), payload.getResultTypes()))
      if (!onnxElemType(type) || !nodeAccepts(node, type))
        return unsupportedElementReason(type, node);
    for (Value operand : payload.getOperands())
      if (!isGraphValue(operand))
        return "computes with a value that is neither an input's element nor "
               "a constant";
  }
  return "";
}

static Type unsupportedOperandType(Operation *op) {
  for (Type type : op->getOperandTypes())
    if (auto shaped = dyn_cast<ShapedType>(type); shaped && !onnxElemType(shaped.getElementType()))
      return type;
  return {};
}

static bool foldsIntoUser(Operation *op) {
  if (!op || op->getNumResults() != 1 || !op->getResult(0).hasOneUse())
    return false;
  Value result = op->getResult(0);
  OpOperand &use = *result.getUses().begin();
  Operation *user = use.getOwner();
  if (auto pad = dyn_cast<tensor::PadOp>(op)) {
    if (!isa<linalg::Conv2DNhwcHwcfOp>(user) || use.getOperandNumber() != 0)
      return false;
    Value border = pad.getConstantPaddingValue();
    if (!border || !(matchPattern(border, m_AnyZeroFloat()) || matchPattern(border, m_Zero())))
      return false;
    ArrayRef<int64_t> low = pad.getStaticLow(), high = pad.getStaticHigh();
    if (llvm::any_of(low, ShapedType::isDynamic) || llvm::any_of(high, ShapedType::isDynamic))
      return false;
    return !low[0] && !low[3] && !high[0] && !high[3];
  }

  Value scalar = fillValueOf(op);
  Attribute constant;
  if (!scalar || !matchPattern(scalar, m_Constant(&constant)) || unsupportedOperandType(op))
    return false;
  auto accumulation = onnxAccumulation(user);
  if (!accumulation || !cast<DestinationStyleOpInterface>(user).isDpsInit(&use))
    return false;
  OpBuilder builder(op->getContext());
  TypedAttr identity = arith::getIdentityValueAttr(
      accumulation->combineKind, getElementTypeOrSelf(result), builder, op->getLoc());
  return constant == identity;
}

static std::string mapAccumulation(OnnxStep &step) {
  auto accumulation = onnxAccumulation(step.op);
  if (!accumulation)
    return "has no ONNX mapping in this backend";
  auto op = cast<linalg::LinalgOp>(step.op);
  Value init = op.getDpsInits()[0];
  Type elem = getElementTypeOrSelf(init);
  auto inputs = op.getDpsInputOperands();
  for (OpOperand *use : inputs) {
    if (!op.payloadUsesValueFromOperand(use))
      continue;
    if (getElementTypeOrSelf(use->get()) != elem)
      return "reads " + debugString(use->get().getType()) + " and writes " + debugString(init.getType()) +
             ", and an operand cast between them is emitted only for an "
             "element-wise payload";
    step.inputs.push_back(use->get());
  }
  StringRef node = accumulation->node;
  if (!nodeAccepts(node, elem))
    return unsupportedElementReason(elem, node);
  if (node == "Conv" || node == "MaxPool") {
    auto window = cast<ShapedType>(inputs[1]->get().getType());
    if (llvm::any_of(window.getShape().take_front(2), ShapedType::isDynamic))
      return "takes a window whose dimension size is dynamic; the ONNX `" + node.str() +
             "` needs a static `kernel_shape`";
  }
  auto pad = step.inputs.empty() ? nullptr : step.inputs.front().getDefiningOp<tensor::PadOp>();
  if (foldsIntoUser(pad)) {
    ArrayRef<int64_t> low = pad.getStaticLow(), high = pad.getStaticHigh();
    step.inputs.front() = pad.getSource();
    accumulation->convPads = {low[1], low[2], high[1], high[2]};
  }
  if (!foldsIntoUser(init.getDefiningOp()))
    accumulation->incoming = init;
  step.form = std::move(*accumulation);
  return {};
}

static std::string mapStep(OnnxStep &step) {
  Operation *op = step.op;
  if (auto pad = dyn_cast<tensor::PadOp>(op)) {
    Value border = pad.getConstantPaddingValue();
    if (!border || !matchPattern(border, m_Constant()) ||
        llvm::any_of(pad.getStaticLow(), ShapedType::isDynamic) ||
        llvm::any_of(pad.getStaticHigh(), ShapedType::isDynamic))
      return "pads by a width that is not static or with a value that is not a constant";
    step.form = pad;
    step.inputs.push_back(pad.getSource());
    return {};
  }
  if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op)) {
    auto type = cast<ShapedType>(op->getResult(0).getType());
    if (!type.hasStaticShape())
      return "reshapes to '" + debugString(type) + "', whose dimension sizes are not static";
    step.form = type.getShape();
    step.inputs.push_back(op->getOperand(0));
    return {};
  }

  if (Type type = unsupportedOperandType(op))
    return "operates on " + debugString(type) + ", whose element type ONNX does not name";
  if (auto gather = dyn_cast<GatherOp>(op)) {
    Type idx = getElementTypeOrSelf(gather.getIndices());
    if (!idx.isInteger(32) && !idx.isInteger(64))
      return unsupportedElementReason(idx, "Gather") + " as an index";
    if (!isDimSizeOf(dimSizeOf(gather.getIndices(), 0), gather.getInit(), 0))
      return "requires the index count to match the destination row count for ONNX Gather";
    step.form = gather;
    step.inputs = {gather.getSource(), gather.getIndices()};
    return {};
  }
  if (Value scalar = fillValueOf(op)) {
    Attribute constant;
    if (!matchPattern(scalar, m_Constant(&constant)))
      return "fills a buffer with a value that is not a constant";
    step.form = cast<TypedAttr>(constant);
    return {};
  }
  auto structured = dyn_cast<linalg::LinalgOp>(op);
  if (isa<linalg::MapOp, linalg::GenericOp>(op) && structured.getNumDpsInits() == 1 &&
      mapsElementsInOrder(structured) && llvm::all_of(op->getOperandTypes(), llvm::IsaPred<ShapedType>)) {
    llvm::append_range(step.inputs, structured.getDpsInputs());
    return elementwiseReason(structured, step.form.emplace<OnnxPayload>());
  }

  return mapAccumulation(step);
}

std::string mlir::epic::onnxRejectionReason(Operation *op) {
  OnnxStep step{op};
  return mapStep(step);
}

static auto onnxNodes(Block &body) {
  return llvm::make_filter_range(body.without_terminator(), [](Operation &op) {
    if (isa<TieDimsOp, tensor::EmptyOp>(op))
      return false;
    if (op.hasTrait<OpTrait::ConstantLike>() && op.getNumResults() == 1 &&
        !isa<ShapedType>(op.getResult(0).getType()))
      return false;
    return !foldsIntoUser(&op);
  });
}

SmallVector<Value> mlir::epic::onnxIntermediates(KernelOp kernel) {
  Block &body = *kernel.getBody();
  ValueRange results = body.getTerminator()->getOperands();
  SmallVector<Value> held;
  for (Operation &op : onnxNodes(body))
    for (Value value : op.getResults())
      if (isa<RankedTensorType>(value.getType()) && !llvm::is_contained(results, value))
        held.push_back(value);
  return held;
}

static LogicalResult bindShape(OnnxKernelMapping &graph, Value value, Operation *reportOn) {
  auto type = cast<ShapedType>(value.getType());
  if (!onnxElemType(type.getElementType()))
    return emitOutcome(reportOn, Outcome::infeasible)
           << "operates on " << type << ", whose element type ONNX does not name";
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (!type.isDynamicDim(dim) || graph.dimArgs.contains({value, dim}))
      continue;
    Value size = findDimSize(value, dim);
    auto arg = dyn_cast_or_null<BlockArgument>(size);
    if (!arg || arg.getOwner() != graph.kernel.getBody())
      return emitOutcome(reportOn, Outcome::infeasible)
             << "operates on " << type
             << ", whose dimension size is dynamic and which no 'index' argument of the kernel states";
    graph.dimArgs[{value, dim}] = arg.getArgNumber();
  }
  return success();
}

FailureOr<OnnxKernelMapping> mlir::epic::mapOnnxKernel(KernelOp kernel) {
  OnnxKernelMapping graph;
  graph.kernel = kernel;
  Block &body = *kernel.getBody();
  llvm::append_range(graph.inputs, body.getArguments());
  for (TieDimsOp tie : body.getOps<TieDimsOp>()) {
    auto arg = dyn_cast<BlockArgument>(tie.getSource());
    if (!arg || arg.getOwner() != &body || !arg.hasOneUse())
      return emitOutcome(tie, Outcome::infeasible) << "must exclusively bind one graph input";
    graph.inputs[arg.getArgNumber()] = tie.getResult();
  }
  DenseSet<Value> defined;
  for (auto [idx, input] : llvm::enumerate(graph.inputs)) {
    defined.insert(input);
    if (input.getType().isIndex())
      continue;
    if (!isa<RankedTensorType>(input.getType()))
      return emitOutcome(kernel, Outcome::infeasible)
             << "carries the argument #" << idx << " of type " << input.getType()
             << ", which binds to no graph value";
    if (failed(bindShape(graph, input, kernel)))
      return failure();
  }
  for (Operation &op : onnxNodes(body)) {
    OnnxStep &step = graph.steps.emplace_back(OnnxStep{&op});
    if (auto reason = mapStep(step); !reason.empty())
      return emitOutcome(&op, Outcome::infeasible) << reason;
    const auto *acc = std::get_if<OnnxAccumulation>(&step.form);
    if (llvm::any_of(step.inputs, [&](Value value) { return !defined.contains(value); }) ||
        (acc && acc->incoming && !defined.contains(acc->incoming)))
      return emitOutcome(&op, Outcome::infeasible) << "reads a value no node of the graph defines";
    if (std::holds_alternative<TypedAttr>(step.form) &&
        failed(bindShape(graph, op.getResult(0), &op)))
      return failure();
    defined.insert(op.getResult(0));
  }
  Operation *ret = body.getTerminator();
  for (Value result : ret->getOperands()) {
    if (!defined.contains(result))
      return emitOutcome(ret, Outcome::infeasible) << "reads a value no node of the graph defines";
    if (failed(bindShape(graph, result, ret)))
      return failure();
  }
  return graph;
}
