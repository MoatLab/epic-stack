// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Emit.h"
#include "Transforms/Target.h"

#include "Analysis/OnnxMapping.h"
#include "Transforms/OutputFile.h"

#include "Epic/EpicKernelAbi.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include "onnx.pb.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_CHECKONNXKERNELS
#define GEN_PASS_DEF_LOWERTOONNX
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;
using onnx::AttributeProto;
using onnx::NodeProto;
using onnx::TensorProto;

namespace {

std::string graphArgName(unsigned index) { return ("arg_" + Twine(index)).str(); }

void setScalar(TensorProto *tensor, TypedAttr attr) {
  int type = onnxElemType(attr.getType());
  tensor->set_data_type(type);
  if (auto f = dyn_cast<FloatAttr>(attr)) {
    if (type == TensorProto::FLOAT16)
      tensor->add_int32_data(f.getValue().bitcastToAPInt().getZExtValue());
    else if (type == TensorProto::FLOAT)
      tensor->add_float_data(f.getValue().convertToFloat());
    else
      tensor->add_double_data(f.getValue().convertToDouble());
    return;
  }
  APInt bits = cast<IntegerAttr>(attr).getValue();
  if (type == TensorProto::INT64)
    tensor->add_int64_data(bits.getSExtValue());
  else
    tensor->add_int32_data(type == TensorProto::BOOL ? bits.getZExtValue() : bits.getSExtValue());
}

AttributeProto *attribute(NodeProto *node, StringRef name, AttributeProto::AttributeType type) {
  auto *attr = node->add_attribute();
  attr->set_name(name.str());
  attr->set_type(type);
  return attr;
}

void integer(NodeProto *node, StringRef name, int64_t value) {
  attribute(node, name, AttributeProto::INT)->set_i(value);
}

void integers(NodeProto *node, StringRef name, ArrayRef<int64_t> values) {
  attribute(node, name, AttributeProto::INTS)->mutable_ints()->Add(values.begin(), values.end());
}

class OnnxGraph {
public:
  explicit OnnxGraph(const OnnxKernelMapping &mapping) : mapping(mapping), graph(*model.mutable_graph()) {}
  onnx::ModelProto build();

private:
  void describe(onnx::ValueInfoProto *info, const std::string &name, Value value);
  NodeProto *emit(StringRef opType, ArrayRef<std::string> inputs, const std::string &output);
  void emitOp(const OnnxStep &step);
  void emitFill(Operation *op, TypedAttr fill);
  void emitAccumulate(const OnnxStep &step, const OnnxAccumulation &accumulation);
  void emitElementwise(const OnnxStep &step, ArrayRef<StringRef> nodes);
  std::string transpose(const std::string &input, ArrayRef<int64_t> perm);
  std::string bindName(Value value);
  std::string vector(StringRef prefix, ArrayRef<int64_t> values);
  std::string scalarName(Value scalar);
  std::string freshName(StringRef prefix) { return (prefix + "_" + Twine(nextNumber[prefix]++)).str(); }

  const OnnxKernelMapping &mapping;
  onnx::ModelProto model;
  onnx::GraphProto &graph;
  DenseMap<Value, std::string> names;
  llvm::StringMap<int64_t> nextNumber;
};

void OnnxGraph::describe(onnx::ValueInfoProto *info, const std::string &name, Value value) {
  info->set_name(name);
  auto *type = info->mutable_type();
  auto *tensor = type->mutable_tensor_type();
  auto *shape = tensor->mutable_shape();
  if (value.getType().isIndex()) {
    type->set_denotation("ai.epic.dim");
    tensor->set_elem_type(TensorProto::INT64);
    shape->add_dim()->set_dim_value(1);
    return;
  }
  auto shaped = cast<ShapedType>(value.getType());
  tensor->set_elem_type(onnxElemType(shaped.getElementType()));
  for (auto [axis, size] : llvm::enumerate(shaped.getShape())) {
    auto *dim = shape->add_dim();
    if (ShapedType::isDynamic(size))
      dim->set_dim_param(graphArgName(mapping.dimArgs.at({value, axis})));
    else
      dim->set_dim_value(size);
  }
}

std::string OnnxGraph::bindName(Value value) {
  auto [it, inserted] = names.try_emplace(value);
  if (inserted)
    it->second = freshName("value");
  return it->second;
}

std::string OnnxGraph::vector(StringRef prefix, ArrayRef<int64_t> values) {
  auto *init = graph.add_initializer();
  init->set_name(freshName(prefix));
  init->set_data_type(TensorProto::INT64);
  init->add_dims(values.size());
  init->mutable_int64_data()->Add(values.begin(), values.end());
  return init->name();
}

std::string OnnxGraph::scalarName(Value scalar) {
  auto [it, inserted] = names.try_emplace(scalar);
  if (inserted) {
    it->second = freshName("scalar");
    auto *init = graph.add_initializer();
    init->set_name(it->second);
    Attribute attr;
    matchPattern(scalar, m_Constant(&attr));
    setScalar(init, cast<TypedAttr>(attr));
  }
  return it->second;
}

NodeProto *OnnxGraph::emit(StringRef opType, ArrayRef<std::string> inputs, const std::string &output) {
  NodeProto *node = graph.add_node();
  node->set_op_type(opType.str());
  for (const auto &input : inputs)
    node->add_input(input);
  node->add_output(output);
  return node;
}

void OnnxGraph::emitFill(Operation *op, TypedAttr fill) {
  Value value = op->getResult(0);
  auto type = cast<ShapedType>(value.getType());
  std::string shape;
  if (type.hasStaticShape()) {
    shape = vector("shape", type.getShape());
  } else {
    SmallVector<std::string> inputs;
    for (auto [axis, size] : llvm::enumerate(type.getShape()))
      inputs.push_back(ShapedType::isDynamic(size) ? graphArgName(mapping.dimArgs.at({value, axis}))
                                                 : vector("dim", size));
    shape = freshName("shape");
    integer(emit("Concat", inputs, shape), "axis", 0);
  }
  NodeProto *node = emit("ConstantOfShape", shape, bindName(value));
  auto *tensor = attribute(node, "value", AttributeProto::TENSOR)->mutable_t();
  tensor->add_dims(1);
  setScalar(tensor, fill);
}

void OnnxGraph::emitAccumulate(const OnnxStep &step, const OnnxAccumulation &accumulation) {
  Operation *op = step.op;
  SmallVector<std::string> inputs;
  for (Value input : step.inputs)
    inputs.push_back(names.at(input));
  bool channelsFirst = accumulation.node == "Conv" || accumulation.node == "MaxPool";
  if (channelsFirst) {
    inputs[0] = transpose(inputs[0], {0, 3, 1, 2});
    if (accumulation.node == "Conv")
      inputs[1] = transpose(inputs[1], {3, 2, 0, 1});
  } else if (auto reduce = dyn_cast<linalg::ReduceOp>(op)) {
    inputs.push_back(vector("axes", reduce.getDimensions()));
  }

  Value result = op->getResult(0);
  std::string output = channelsFirst || accumulation.incoming ? freshName("value") : bindName(result);
  NodeProto *node = emit(accumulation.node, inputs, output);
  if (channelsFirst) {
    auto window = cast<ShapedType>(cast<linalg::LinalgOp>(op).getDpsInputs()[1].getType());
    integers(node, "kernel_shape", window.getShape().take_front(2));
    auto setWindow = [&](auto windowOp) {
      integers(node, "strides", llvm::to_vector(windowOp.getStrides().template getValues<int64_t>()));
      integers(node, "dilations", llvm::to_vector(windowOp.getDilations().template getValues<int64_t>()));
    };
    if (auto conv = dyn_cast<linalg::Conv2DNhwcHwcfOp>(op))
      setWindow(conv);
    else
      setWindow(cast<linalg::PoolingNhwcMaxOp>(op));
    if (!accumulation.convPads.empty())
      integers(node, "pads", accumulation.convPads);
    std::string nhwc = accumulation.incoming ? freshName("value") : bindName(result);
    integers(emit("Transpose", output, nhwc), "perm", {0, 2, 3, 1});
    output = nhwc;
  } else if (isa<linalg::ReduceOp>(op)) {
    integer(node, "keepdims", 0);
  } else if (accumulation.node == "Gemm") {
    integer(node, "transB", 1);
  }
  if (accumulation.incoming) {
    bool sum = accumulation.combineKind == arith::AtomicRMWKind::addf ||
               accumulation.combineKind == arith::AtomicRMWKind::addi;
    emit(sum ? "Add" : "Max", {output, names.at(accumulation.incoming)}, bindName(result));
  }
}

std::string OnnxGraph::transpose(const std::string &input, ArrayRef<int64_t> perm) {
  std::string output = freshName("value");
  integers(emit("Transpose", input, output), "perm", perm);
  return output;
}

void OnnxGraph::emitElementwise(const OnnxStep &step, ArrayRef<StringRef> nodes) {
  auto op = cast<linalg::LinalgOp>(step.op);
  Block &body = *op.getBlock();
  Value yielded = body.getTerminator()->getOperand(0);
  for (auto [arg, input] : llvm::zip(body.getArguments(), step.inputs))
    names[arg] = names.lookup(input);
  for (auto [payload, opType] : llvm::zip_equal(body.without_terminator(), nodes)) {
    SmallVector<std::string> inputs;
    for (Value operand : payload.getOperands())
      inputs.push_back(scalarName(operand));
    Value result = payload.getResult(0);
    std::string output = result == yielded ? bindName(op->getResult(0)) : freshName("value");
    names[result] = output;
    auto *node = emit(opType, inputs, output);
    if (opType == "Cast")
      integer(node, "to", onnxElemType(result.getType()));
  }
}

void OnnxGraph::emitOp(const OnnxStep &step) {
  Value result = step.op->getResult(0);
  auto emitForm = llvm::makeVisitor(
      [&](GatherOp) {
        emit("Gather", {names.at(step.inputs[0]), names.at(step.inputs[1])}, bindName(result));
      },
      [&](tensor::PadOp pad) {
        SmallVector<int64_t> widths(pad.getStaticLow());
        llvm::append_range(widths, pad.getStaticHigh());
        emit("Pad", {names.at(step.inputs[0]), vector("pads", widths), scalarName(pad.getConstantPaddingValue())},
             bindName(result));
      },
      [&](OnnxReshape shape) {
        emit("Reshape", {names.at(step.inputs[0]), vector("shape", shape)}, bindName(result));
      },
      [&](const OnnxPayload &nodes) { emitElementwise(step, nodes); },
      [&](TypedAttr fill) { emitFill(step.op, fill); },
      [&](const OnnxAccumulation &acc) { emitAccumulate(step, acc); });
  std::visit(emitForm, step.form);
}

onnx::ModelProto OnnxGraph::build() {
  KernelOp kernel = mapping.kernel;
  model.set_ir_version(8);
  model.add_opset_import()->set_version(kOnnxOpset);
  model.set_producer_name("epic-lower-to-onnx");
  auto metadata = [&](StringRef key, StringRef value) {
    auto *entry = model.add_metadata_props();
    entry->set_key(key.str());
    entry->set_value(value.str());
  };
  metadata("ai.epic.unit", kernel.getUnitAttr().getValue());
  metadata("ai.epic.program", kernel.getParentOp().getSymName());
  metadata("ai.epic.kernel", kernel.getSymName());
  graph.set_name(kernel_abi::loweredSymbol(kernel));
  Block &body = *kernel.getBody();
  for (auto [idx, arg] : llvm::enumerate(mapping.inputs)) {
    std::string name = graphArgName(idx);
    names[arg] = name;
    describe(graph.add_input(), name, arg);
  }
  ValueRange results = body.getTerminator()->getOperands();
  for (auto [idx, result] : llvm::enumerate(results)) {
    std::string output = graphArgName(body.getNumArguments() + idx);
    names.try_emplace(result, output);
    describe(graph.add_output(), output, result);
  }
  for (const OnnxStep &step : mapping.steps)
    emitOp(step);
  for (auto [idx, result] : llvm::enumerate(results)) {
    const auto &output = graph.output(idx).name();
    const auto &name = names.at(result);
    if (name != output)
      emit("Identity", name, output);
  }
  return std::move(model);
}

struct CheckOnnxKernelsPass : public epic::impl::CheckOnnxKernelsBase<CheckOnnxKernelsPass> {
  void runOnOperation() override {
    const auto &model = csdModel(&getContext());
    getOperation().walk([&](KernelOp kernel) {
      if (model.unitSpec(kernel.getUnit()).backend == kOnnxBackend && failed(mapOnnxKernel(kernel)))
        signalPassFailure();
    });
  }
};

struct LowerToOnnxPass : public epic::impl::LowerToOnnxBase<LowerToOnnxPass> {
  using LowerToOnnxBase::LowerToOnnxBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    const CsdModel &model = csdModel(&getContext());
    std::optional<ComputeUnit> selected;
    if (!target.empty()) {
      auto unit = targetUnit(module, model, target, kOnnxBackend, getArgument());
      if (failed(unit))
        return signalPassFailure();
      selected = *unit;
    }
    auto program = singleProgram(module);
    if (failed(program))
      return signalPassFailure();
    SmallVector<KernelOp> kernels;
    for (KernelOp kernel : program->getOps<KernelOp>()) {
      ComputeUnit unit = kernel.getUnit();
      if (selected ? unit == *selected : model.unitSpec(unit).backend == kOnnxBackend)
        kernels.push_back(kernel);
    }
    if (kernels.empty())
      return;
    if (failed(emitOnnxGraphs(module, kernels, graphDir.getValue())))
      signalPassFailure();
  }
};

}

FailureOr<std::vector<std::string>>
mlir::epic::emitOnnxGraphs(ModuleOp module, ArrayRef<KernelOp> kernels, StringRef directory) {
  SmallVector<onnx::ModelProto> graphs;
  for (KernelOp kernel : kernels)
    if (auto mapping = mapOnnxKernel(kernel); succeeded(mapping))
      graphs.push_back(OnnxGraph(*mapping).build());
  if (graphs.size() != kernels.size())
    return failure();
  if (directory.empty())
    return module.emitError("ONNX emission requires an output directory");
  if (std::error_code error = llvm::sys::fs::create_directories(directory))
    return module.emitError("cannot create ONNX directory '") << directory << "': " << error.message();
  std::vector<std::string> files;
  for (const auto &graph : graphs) {
    std::string file = graph.graph().name() + ".onnx";
    SmallString<128> path(directory);
    llvm::sys::path::append(path, file);
    auto stream = openOutput(module, path);
    if (failed(stream))
      return failure();
    (*stream)->os() << graph.SerializeAsString();
    (*stream)->keep();
    files.push_back(std::move(file));
  }
  return files;
}
