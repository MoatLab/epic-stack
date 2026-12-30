// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TaskGrouping.h"

#include "Analysis/DefUse.h"
#include "Analysis/SizeAnalysis.h"
#include "Analysis/WorkflowGraph.h"

#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_BUILDTASKS
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

MemRefType slotMemRefType(Type type, DataLocation location, const CsdModel &model) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return memRefIn({}, type, MemorySpace::slm);
  MemorySpace space = location == DataLocation::flash
                          ? MemorySpace::flash
                          : unitSpace(model, type.getContext(), unitHolding(location, model));
  return memRefIn(tensor.getShape(), tensor.getElementType(), space);
}

void privatizeCondKeys(func::FuncOp fn) {
  IRRewriter rewriter(fn.getContext());
  for (CondKeyOp marker : collectOps<CondKeyOp>(fn)) {
    marker.detachNonConditionalUses(rewriter);
    for (OpOperand &use : llvm::make_early_inc_range(marker->getUses())) {
      rewriter.setInsertionPoint(use.getOwner());
      use.set(rewriter.clone(*marker)->getResult(0));
    }
    rewriter.eraseOp(marker);
  }
}

struct BoundaryValue {
  SetVector<TaskOp> consumers;
  SmallVector<TaskOp, 0> guardedTasks;
  SmallVector<std::pair<TaskOp, Value>, 2> writers;
  BlockArgument mutableArg;
  SlotOp slot;

  bool needsOwnSlot() { return !mutableArg || slot.isResult(); }
};

class ProgramBuilder {
public:
  ProgramBuilder(func::FuncOp fn, const CsdModel &model)
      : fn(fn), ctx(fn.getContext()), model(model), controlUnit(model.controlUnit()) {}

  LogicalResult run();

private:
  TaskOp makeTask(StringRef name, ComputeUnit unit);
  TaskOp makeComputeTask(ComputeUnit unit);
  SmallVector<InPlaceWrite> createTasks(Block &block, ArrayRef<InPlaceWrite> parentWrites = {});
  void createSplit(scf::IfOp ifOp, ArrayRef<InPlaceWrite> parentWrites);
  void bindTaskInputs();
  void declareOutputs(ArrayRef<InPlaceWrite> overwrites);
  void dropUnusedTasks();
  BoundaryValue &boundaryFor(Value v);
  void resolveShapeQueries();
  ArrayRef<Value> sizesOf(Value value) const {
    auto it = dynamicSizes.find(value);
    return it == dynamicSizes.end() ? ArrayRef<Value>() : ArrayRef<Value>(it->second);
  }
  Value inferDimSize(Value value, unsigned dim);
  void recordDimSizes();
  SlotOp dimSlot(Value size) const;
  void declareSlots();
  SlotOp createSlot(OpBuilder &builder, Value value, unsigned index, std::optional<unsigned> resultNo = {});
  LogicalResult insertArgChecks();
  void connectSlots();
  void writeSlot(TaskOp task, Value produced, Value target);
  enum class SlotAccess { read, update, produce };
  Value slotValueFor(SlotOp slot, Value value, TaskOp task, SlotAccess access);
  Value bindSlot(Value value, TaskOp task, SlotAccess access);
  Value obtainValueInTask(TaskOp task, Value value);

  func::FuncOp fn;
  MLIRContext *ctx;
  const CsdModel &model;
  ComputeUnit controlUnit;

  ProgramOp program;
  TaskOp entryTask;
  SmallVector<TaskOp> computeTasks;

  llvm::MapVector<Value, BoundaryValue> boundaries;
  Rematerialization inputRemat;
  DenseMap<TaskOp, IRMapping> taskValues;
  DenseMap<Value, SmallVector<Value, 2>> dynamicSizes;
  DenseMap<Value, BlockArgument> dimBindings;
};

TaskOp ProgramBuilder::makeTask(StringRef name, ComputeUnit unit) {
  OpBuilder builder = OpBuilder::atBlockEnd(&program.getBody().front());
  auto task = TaskOp::create(builder, fn.getLoc(), name, unit);
  Block &body = task.getRegion().emplaceBlock();
  builder.setInsertionPointToEnd(&body);
  TaskReturnOp::create(builder, fn.getLoc());
  return task;
}

TaskOp ProgramBuilder::makeComputeTask(ComputeUnit unit) {
  TaskOp task = makeTask("task_" + Twine(computeTasks.size()).str(), unit);
  computeTasks.push_back(task);
  return task;
}

SmallVector<InPlaceWrite> ProgramBuilder::createTasks(Block &block, ArrayRef<InPlaceWrite> parentWrites) {
  auto [groups, overwrites] = groupTasks(block, controlUnit, parentWrites);
  for (const auto &group : groups) {
    if (!group.ops.empty()) {
      Operation *end = makeComputeTask(group.unit).getBody()->getTerminator();
      for (Operation *op : group.ops) {
        if (auto ifOp = dyn_cast<scf::IfOp>(op))
          if (auto marker = ifOp.getCondition().getDefiningOp<CondKeyOp>())
            marker->moveBefore(end);
        op->moveBefore(end);
      }
    }
    if (group.splitAfter)
      createSplit(group.splitAfter, overwrites);
  }
  return overwrites;
}

void ProgramBuilder::createSplit(scf::IfOp ifOp, ArrayRef<InPlaceWrite> parentWrites) {
  Value predicate = skipMarkers(ifOp.getCondition());
  StringAttr key = conditionalKeyOf(ifOp.getCondition());
  for (int branch : {0, 1}) {
    Region &region = branch == 0 ? ifOp.getThenRegion() : ifOp.getElseRegion();
    if (region.empty())
      continue;
    size_t first = computeTasks.size();
    createTasks(region.front(), parentWrites);
    auto tasks = [&] { return ArrayRef<TaskOp>(computeTasks).drop_front(first); };
    auto yield = branch == 0 ? ifOp.thenYield() : ifOp.elseYield();
    TaskOp forwarding;
    for (auto [result, operand] : llvm::zip_equal(ifOp.getResults(), yield.getOperands())) {
      if (result.use_empty())
        continue;
      Value value = skipMarkers(operand);
      TaskOp writer = dyn_cast<TaskOp>(value.getParentBlock()->getParentOp());
      if (!writer || !llvm::is_contained(tasks(), writer)) {
        if (!forwarding)
          forwarding = makeComputeTask(controlUnit);
        writer = forwarding;
        obtainValueInTask(writer, value);
      }
      boundaryFor(result).writers.push_back({writer, value});
    }
    auto &guarded = boundaryFor(predicate).guardedTasks;
    for (TaskOp task : tasks()) {
      task.setCondExpectedAttr(BoolAttr::get(ctx, branch == 0));
      if (key)
        task.setConditionalKeyAttr(key);
      guarded.push_back(task);
    }
  }
}

BoundaryValue &ProgramBuilder::boundaryFor(Value v) {
  auto [it, inserted] = boundaries.try_emplace(v);
  if (inserted && v.getDefiningOp())
    if (TaskOp producer = v.getDefiningOp()->getParentOfType<TaskOp>())
      it->second.writers.push_back({producer, v});
  return it->second;
}

Value ProgramBuilder::obtainValueInTask(TaskOp task, Value value) {
  IRMapping &mapping = taskValues[task];
  if (Value clone = mapping.lookupOrNull(value))
    return clone;
  Operation *op = value.getDefiningOp();
  if (!op || (!isa<tensor::EmptyOp>(op) && !inputRemat.canClone(op))) {
    boundaryFor(value).consumers.insert(task);
    return nullptr;
  }
  Operation *last = nullptr;
  for (Value input : op->getOperands())
    if (Value local = obtainValueInTask(task, input))
      last = laterOf(last, local.getDefiningOp());
  OpBuilder builder = OpBuilder::atBlockBegin(task.getBody());
  if (last)
    builder.setInsertionPointAfter(last);
  clearPlacement(builder.clone(*op, mapping));
  return mapping.lookup(value);
}

void ProgramBuilder::bindTaskInputs() {
  for (TaskOp task : program.getOps<TaskOp>())
    task.walk([&](Operation *op) {
      clearPlacement(op);
      // Lock operands enforce grouping order, but are not task inputs.
      if (auto begin = dyn_cast<LockBeginOp>(op)) {
        OpBuilder builder(begin);
        LockBeginOp::create(builder, begin.getLoc(), TypeRange(), ValueRange(), begin->getAttrs());
        begin->replaceAllUsesWith(begin->getOperands());
        begin.erase();
        return;
      }
      if (isa<LockEndOp>(op)) {
        op->setOperands({});
        return;
      }
      for (OpOperand &operand : op->getOpOperands()) {
        if (definedWithin(operand.get(), task))
          continue;
        if (Value clone = obtainValueInTask(task, operand.get()))
          operand.set(clone);
      }
    });
}

void ProgramBuilder::declareOutputs(ArrayRef<InPlaceWrite> overwrites) {
  auto writeBack = [&](Value value, BlockArgument arg) {
    boundaryFor(value).mutableArg = arg;
    auto &target = boundaryFor(arg);
    target.consumers.insert_range(llvm::make_first_range(boundaries.at(value).writers));
  };
  OpBuilder builder(entryTask);
  unsigned index = 0;
  for (auto [idx, result] : llvm::enumerate(fn.front().getTerminator()->getOperands())) {
    if (BlockArgument mutated = argWrittenByResult(fn, idx)) {
      if (result != mutated)
        writeBack(result, mutated);
      continue;
    }

    auto &boundary = boundaryFor(result);
    SlotOp slot = createSlot(builder, result, index++, idx);
    // A scalar can already have an input slot or another result slot.
    if (isa<BlockArgument>(result)) {
      boundary.consumers.insert(entryTask);
      writeSlot(entryTask, result, slotValueFor(slot, result, entryTask, SlotAccess::produce));
    } else if (boundary.slot) {
      for (auto [task, value] : boundary.writers)
        writeSlot(task, value, slotValueFor(slot, result, task, SlotAccess::produce));
    } else {
      boundary.slot = slot;
    }
  }
  for (const InPlaceWrite &write : overwrites)
    if (write.overwritesDistinctVersion() && boundaries.contains(write.overwrittenVersion))
      writeBack(write.overwrittenVersion, cast<BlockArgument>(write.object));
}

void ProgramBuilder::resolveShapeQueries() {
  IRRewriter rewriter(ctx);
  fn.walk([&](tensor::DimOp dim) {
    auto index = dim.getConstantIndex();
    if (!index)
      return;
    Value source = dim.getSource();
    auto type = cast<RankedTensorType>(source.getType());
    if (!type.isDynamicDim(*index)) {
      rewriter.setInsertionPoint(dim);
      rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(dim, type.getDimSize(*index));
      return;
    }
    Value size = explicitDimSize(source, *index);
    if (!size)
      return;
    // A size used only for the argument's shape can come from its object binding.
    if (entryArgOf(source) && isa<BlockArgument>(size) &&
        llvm::all_of(size.getUsers(), llvm::IsaPred<TieDimsOp>))
      return;
    rewriter.replaceOp(dim, size);
  });
}

Value ProgramBuilder::inferDimSize(Value value, unsigned dim) {
  auto knownDimSize = [&](Value v, unsigned d) -> Value {
    auto type = cast<ShapedType>(v.getType());
    if (!type.isDynamicDim(d))
      return {};
    if (auto sizes = sizesOf(v); !sizes.empty())
      return sizes[type.getDynamicDimIndex(d)];
    return explicitDimSize(v, d);
  };
  Value size = findDimSize(value, dim, knownDimSize);
  if (isa_and_nonnull<BlockArgument>(size))
    return size;
  if (auto exact = DimSizeBounds(dimSizeOf(value, dim), isNamedParam).exact(); succeeded(exact))
    if (auto named = exact->soleArgument())
      return named;
  if (size)
    return size;
  OpBuilder builder(ctx);
  builder.setInsertionPointAfterValue(value);
  Value query = tensor::DimOp::create(builder, value.getLoc(), value, dim);
  // A split result has no common defining task. Its size follows the same guarded writers.
  if (boundaries.at(value).writers.size() > 1) {
    auto &sizes = boundaryFor(query).writers;
    for (auto [task, written] : boundaries.at(value).writers) {
      IRMapping &mapping = taskValues[task];
      builder.setInsertionPoint(task.getBody()->getTerminator());
      Value local = mapping.lookupOrDefault(written);
      Value extent = tensor::DimOp::create(builder, written.getLoc(), local, dim);
      mapping.map(query, extent);
      sizes.emplace_back(task, extent);
    }
  }
  return query;
}

void ProgramBuilder::recordDimSizes() {
  auto priority = [](BlockArgument arg) {
    return std::pair{getValueLocation(arg) == DataLocation::slm, arg.getArgNumber()};
  };
  // Resolving a size can expose more values crossing task boundaries.
  for (size_t idx = 0; idx < boundaries.size(); ++idx) {
    Value value = boundaries.getArrayRef()[idx].first;
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.hasStaticShape())
      continue;
    SmallVector<Value, 2> sizes;
    BlockArgument arg = entryArgOf(value);
    llvm::SmallSetVector<TaskOp, 4> tasks;
    for (unsigned dim = 0; dim < type.getRank(); ++dim) {
      if (!type.isDynamicDim(dim))
        continue;
      Value declared = arg ? explicitDimSize(arg, dim) : Value();
      Value size = declared ? declared : inferDimSize(value, dim);
      sizes.push_back(size);
      if (entryArgOf(size)) {
        // An object's byte count can supply only one declared extent.
        auto &binding = dimBindings[size];
        if (arg && type.getNumDynamicDims() > 1)
          boundaryFor(size);
        else if (declared && (!binding || priority(arg) < priority(binding)))
          binding = arg;
        continue;
      }
      if (tasks.empty()) {
        const auto &boundary = boundaries.at(value);
        tasks.insert_range(llvm::make_first_range(boundary.writers));
        tasks.insert_range(boundary.consumers);
      }
      for (TaskOp task : tasks)
        if (!definedWithin(size, task))
          obtainValueInTask(task, size);
    }
    dynamicSizes[value] = std::move(sizes);
  }
}

SlotOp ProgramBuilder::dimSlot(Value size) const {
  if (auto it = boundaries.find(size); it != boundaries.end())
    return it->second.slot;
  if (BlockArgument binding = dimBindings.lookup(size))
    return boundaries.at(binding).slot;
  return {};
}

Value ProgramBuilder::slotValueFor(SlotOp slot, Value value, TaskOp task, SlotAccess access) {
  Block &body = *task.getBody();
  OpBuilder builder = OpBuilder::atBlockBegin(&body);
  Location loc = value.getLoc();
  IRMapping &mapping = taskValues[task];
  auto dimSizes = llvm::map_to_vector(sizesOf(value), [&](Value size) {
    if (entryArgOf(size) && !mapping.contains(size))
      mapping.map(size, dimSlot(size).createDimSize(builder, loc, paramName(size)));
    return mapping.lookupOrDefault(size);
  });
  if (Operation *last = lastDefInBlock(dimSizes, &body))
    builder.setInsertionPointAfter(last);
  auto name = FlatSymbolRefAttr::get(slot);
  if (access == SlotAccess::produce)
    SlotAllocOp::create(builder, loc, name, dimSizes);
  auto ref = SlotRefOp::create(builder, loc, slot.getType(), name, dimSizes);
  if (isa<ShapedType>(value.getType()))
    return bufferization::ToTensorOp::create(builder, loc, memref::getTensorTypeFromMemRefType(ref.getType()),
                                             ref, true, access != SlotAccess::read);
  if (access == SlotAccess::produce)
    return ref;
  return memref::LoadOp::create(builder, loc, ref, ValueRange{});
}

void ProgramBuilder::declareSlots() {
  auto builder = OpBuilder::atBlockBegin(&program.getBody().front());
  for (BlockArgument arg : fn.getArguments()) {
    if (auto it = dimBindings.find(arg); it != dimBindings.end() && !it->second)
      boundaryFor(arg);
    if (auto it = boundaries.find(arg); it != boundaries.end())
      it->second.slot = createSlot(builder, arg, arg.getArgNumber());
  }

  unsigned nextValue = 0;
  for (auto &[value, boundary] : boundaries) {
    if (boundary.slot)
      continue;
    if (boundary.mutableArg)
      boundary.slot = boundaries.at(boundary.mutableArg).slot;
    else
      boundary.slot = createSlot(builder, value, nextValue++);
  }

  for (auto &[value, boundary] : boundaries) {
    auto sizes = sizesOf(value);
    if (sizes.empty() || !boundary.needsOwnSlot() || !boundary.slot.getRole())
      continue;
    SmallVector<Attribute> names;
    for (Value size : sizes) {
      SlotOp source = dimSlot(size);
      if (!source)
        break;
      names.push_back(FlatSymbolRefAttr::get(source));
    }
    if (names.size() == sizes.size())
      boundary.slot.setDimSizeSlotsAttr(builder.getArrayAttr(names));
  }
}

SlotOp ProgramBuilder::createSlot(OpBuilder &builder, Value value, unsigned index,
                                  std::optional<unsigned> resultNo) {
  DataLocation location = DataLocation::slm;
  bool isMutable = false, isUnsigned = false;
  StringAttr param;
  SlotRoleAttr role;
  StringRef prefix = "value";
  if (resultNo) {
    prefix = "result";
    bool retained = fn.getResultAttr(*resultNo, annot::kResultIsHandle) != nullptr;
    role = SlotRoleAttr::get(ctx, retained ? SlotRole::object_result : SlotRole::host_result);
    isUnsigned = fn.getResultAttr(*resultNo, annot::kUnsigned) != nullptr;
  } else if (auto arg = dyn_cast<BlockArgument>(value)) {
    prefix = "arg";
    location = getValueLocation(arg);
    SlotRole input = SlotRole::scalar;
    if (isa<RankedTensorType>(arg.getType()))
      input = location == DataLocation::host ? SlotRole::host_input : SlotRole::object_input;
    role = SlotRoleAttr::get(ctx, input);
    isMutable = isDeclaredMutable(arg);
    isUnsigned = fn.getArgAttr(index, annot::kUnsigned) != nullptr;
    param = paramName(arg);
  }
  auto slotType = TypeAttr::get(slotMemRefType(value.getType(), location, model));
  return SlotOp::create(
      builder, value.getLoc(), builder.getStringAttr(prefix + Twine(index)), slotType,
      role, role ? builder.getI64IntegerAttr(index) : IntegerAttr(),
      isMutable ? builder.getBoolAttr(true) : BoolAttr(), param,
      isUnsigned ? builder.getUnitAttr() : UnitAttr(), ArrayAttr());
}

Value ProgramBuilder::bindSlot(Value value, TaskOp task, SlotAccess access) {
  IRMapping &mapping = taskValues[task];
  auto &boundary = boundaries.at(value);
  Value key = boundary.needsOwnSlot() ? value : boundary.mutableArg;
  Value local = mapping.lookupOrNull(key);
  if (!local)
    local = slotValueFor(boundary.slot, value, task, access);
  mapping.map(value, local);
  return local;
}

void ProgramBuilder::connectSlots() {
  for (auto &[value, boundary] : boundaries)
    for (auto [task, written] : boundary.writers) {
      if (boundary.needsOwnSlot())
        writeSlot(task, written, slotValueFor(boundary.slot, value, task, SlotAccess::produce));
      if (BlockArgument arg = boundary.mutableArg)
        writeSlot(task, written, bindSlot(arg, task, SlotAccess::update));
    }
  for (auto &[value, boundary] : boundaries) {
    for (TaskOp task : boundary.guardedTasks)
      task.setCondSlotAttr(FlatSymbolRefAttr::get(boundary.slot));
    if (boundary.consumers.empty())
      continue;
    for (TaskOp task : boundary.consumers)
      bindSlot(value, task, SlotAccess::read);
    for (OpOperand &use : llvm::make_early_inc_range(value.getUses())) {
      auto task = use.getOwner()->getParentOfType<TaskOp>();
      if (task && boundary.consumers.contains(task))
        use.set(taskValues[task].lookup(value));
    }
  }
}

void ProgramBuilder::writeSlot(TaskOp task, Value produced, Value target) {
  OpBuilder builder(task.getBody()->getTerminator());
  Location loc = produced.getLoc();
  Value value = taskValues[task].lookupOrDefault(produced);
  if (!isa<ShapedType>(value.getType())) {
    memref::StoreOp::create(builder, loc, value, target, ValueRange{});
    return;
  }
  auto write = linalg::CopyOp::create(builder, loc, value, target);
  auto tensor = target.getDefiningOp<bufferization::ToTensorOp>();
  bufferization::MaterializeInDestinationOp::create(
      builder, loc, TypeRange{}, write.getResult(0), tensor.getBuffer(), false, true);
}

void ProgramBuilder::dropUnusedTasks() {
  // All cross-task results have explicit slot writes at this point.
  auto unused = [](Operation &op) {
    return isa<SlotRefOp, SlotDimOp, memref::LoadOp>(op) || (op.getNumResults() && isEffectFreeLeafOp(&op));
  };
  for (TaskOp task : computeTasks)
    if (!task.getCondSlotAttr() && llvm::all_of(task.getBody()->without_terminator(), unused))
      task.erase();
}

std::string describeSlot(SlotOp slot) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << (slot.isResult() ? "result " : "argument ") << *slot.getIndex();
  if (StringAttr param = slot.getParamAttr())
    os << " ('" << param.getValue() << "')";
  return text;
}

void buildBindingCheck(OpBuilder &at, SlotOp slot, MutableArrayRef<SlotOp> srcs) {
  Location loc = slot.getLoc();
  ImplicitLocOpBuilder builder(loc, at);
  SlotOp rows = srcs.size() == 1 && !srcs.front().isDataWord() ? srcs.front() : SlotOp();
  if (rows && slot.getUnitBytes() > 1) {
    Value bytes = SlotBytesOp::create(builder, builder.getIndexType(), FlatSymbolRefAttr::get(slot));
    Value width = arith::ConstantIndexOp::create(builder, slot.getUnitBytes());
    Value remainder = arith::RemUIOp::create(builder, bytes, width);
    Value aligned = arith::CmpIOp::create(builder, arith::CmpIPredicate::eq, remainder,
                                         arith::ConstantIndexOp::create(builder, 0));
    cf::AssertOp::create(builder, aligned, describeSlot(slot) + " must contain whole rows");
  }
  if (rows == slot)
    return;
  Value units =
      SlotDimOp::create(builder, builder.getIndexType(), FlatSymbolRefAttr::get(slot), StringAttr());
  Value anyEmpty, required;
  std::string msg;
  llvm::raw_string_ostream os(msg);
  os << describeSlot(slot) << " is bound to " << (rows ? "" : "at least ")
     << slot.getUnitBytes() << " bytes";
  for (auto [pos, src] : llvm::enumerate(srcs)) {
    Value dimSize = src.createDimSize(builder, loc);
    os << " times ";
    StringAttr param = src.getParamAttr();
    if (param && src.isDataWord())
      os << "'" << param.getValue() << "'";
    else
      os << "the units bound to " << describeSlot(src);
    if (pos + 1 == srcs.size()) {
      required = dimSize;
      break;
    }
    Value empty = arith::CmpIOp::create(
        builder, arith::CmpIPredicate::eq, dimSize, arith::ConstantIndexOp::create(builder, 0));
    anyEmpty = anyEmpty ? arith::OrIOp::create(builder, anyEmpty, empty).getResult() : empty;
    Value nonZeroDim = arith::MaxSIOp::create(builder, dimSize, arith::ConstantIndexOp::create(builder, 1));
    units = arith::DivSIOp::create(builder, units, nonZeroDim);
  }
  if (!required)
    required = arith::ConstantIndexOp::create(builder, 1);
  auto predicate = rows ? arith::CmpIPredicate::eq : arith::CmpIPredicate::sge;
  Value condition = arith::CmpIOp::create(builder, predicate, units, required);
  if (anyEmpty)
    condition = arith::OrIOp::create(builder, anyEmpty, condition);
  cf::AssertOp::create(builder, condition, msg);
}

LogicalResult ProgramBuilder::insertArgChecks() {
  OpBuilder builder = OpBuilder::atBlockBegin(entryTask.getBody());
  auto args = llvm::make_filter_range(program.getOps<SlotOp>(), [](SlotOp slot) { return slot.isArgument(); });
  for (SlotOp slot : args) {
    if (!fn.getArgAttr(*slot.getIndex(), annot::kReadAsIndex))
      continue;
    Location loc = slot.getLoc();
    Value satisfied = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::sge, slot.createDimSize(builder, loc),
        arith::ConstantIndexOp::create(builder, loc, 0));
    cf::AssertOp::create(
        builder, loc, satisfied, describeSlot(slot) + " is read as an index, so it is not negative");
  }

  SymbolTableCollection symbols;
  SymbolUserMap users(symbols, program);
  for (SlotOp slot : args) {
    if (slot.isDataWord())
      continue;
    auto srcs = bindingDimSources(slot);
    if (failed(srcs))
      return failure();
    if (!slot.getUnitBytes())
      continue;

    DenseMap<TaskOp, Operation *> first;
    bool atEntry = !slot.isResidentSlmInput();
    if (!atEntry) {
      for (Operation *user : users.getUsers(slot)) {
        auto other = dyn_cast<SlotOp>(user);
        auto task = user->getParentOfType<TaskOp>();
        if ((other && other != slot && other.getRole()) || task == entryTask) {
          atEntry = true;
          break;
        }
        if (task) {
          Operation *top = task.getBody()->findAncestorOpInBlock(*user);
          Operation *&earliest = first[task];
          if (!earliest || top->isBeforeInBlock(earliest))
            earliest = top;
        }
      }
    }
    if (atEntry) {
      buildBindingCheck(builder, slot, *srcs);
      continue;
    }
    for (auto [task, op] : first) {
      OpBuilder before(op);
      buildBindingCheck(before, slot, *srcs);
    }
  }
  return success();
}

LogicalResult ProgramBuilder::run() {
  privatizeCondKeys(fn);
  resolveShapeQueries();
  // Keep size operands in the SSA graph until their consumers have been ordered.
  auto ties = collectOps<TieDimsOp>(fn);
  OpBuilder builder(fn);
  program = ProgramOp::create(builder, fn.getLoc(), fn.getName());
  program.getBody().emplaceBlock();
  entryTask = makeTask("entry", controlUnit);
  entryTask.setEntry(true);
  // Entry checks must bring their control flow along. Work tasks run after entry.
  DenseSet<Operation *> checks;
  for (Operation &op : llvm::reverse(fn.front())) {
    if (!isa<cf::AssertOp>(op) && !checks.contains(&op))
      continue;
    if (!isa<cf::AssertOp>(op) && !isMemoryEffectFree(&op))
      return op.emitError("entry check depends on an operation with side effects");
    checks.insert(&op);
    visitOperandsDefinedAbove(&op, [&](OpOperand *use) {
      if (Operation *def = definingOpInBlock(use->get(), &fn.front()); def && !inputRemat.canClone(def))
        checks.insert(def);
    });
  }
  for (Operation &op : llvm::make_early_inc_range(fn.front()))
    if (checks.contains(&op))
      op.moveBefore(entryTask.getBody()->getTerminator());

  auto overwrites = createTasks(fn.front());
  for (TieDimsOp tie : ties) {
    dynamicSizes[tie.getSource()] = SmallVector<Value, 2>(tie.getDynamicSizes());
    tie.getResult().replaceAllUsesWith(tie.getSource());
    tie.erase();
  }
  bindTaskInputs();
  makeTask("exit", controlUnit).setExit(true);
  declareOutputs(overwrites);
  recordDimSizes();
  declareSlots();
  connectSlots();
  fn.getBody().dropAllReferences();
  dropUnusedTasks();
  retypeInSlm(program, [](Value) { return true; });
  if (failed(insertArgChecks()))
    return failure();

  fn.erase();
  return success();
}

struct BuildTasksPass : public epic::impl::BuildTasksBase<BuildTasksPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    auto build = [&](func::FuncOp fn) { return ProgramBuilder(fn, model).run(); };
    if (failed(forEachWorkflow(getOperation(), build)))
      signalPassFailure();
  }
};

}
