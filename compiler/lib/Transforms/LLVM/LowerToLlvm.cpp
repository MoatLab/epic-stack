// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Lowering.h"
#include "MemRefBuilders.h"
#include "Transforms/ProgramLayout.h"
#include "Transforms/Target.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Analysis/TaskGraph.h"
#include "Epic/EpicKernelAbi.h"
#include "Epic/Passes.h"
#include "epic_rt.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/TargetParser/Triple.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <variant>

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_LOWERTOLLVM
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

constexpr int64_t kNoLpnTable = 0;

int32_t memSpaceCode(const CsdModel &model, Value buffer) {
  std::optional<MemorySpace> space = memSpaceOf(buffer.getType());
  if (space && space->isLocal())
    return int32_t(model.unitSpec(unitOfSpace(model, *space)).kind);
  return EPIC_MEMORY_SLM;
}

// Replay still reads address tables and live code can observe any escaping buffer.
bool onlyTransfers(Value buffer, const CsdModel &model) {
  if (buffer.use_empty())
    return false;
  for (OpOperand *use : aliasUses(buffer)) {
    Operation *user = use->getOwner();
    if (viewSrc(user) == use->get() || isa<memref::DimOp>(user))
      continue;
    if (auto read = dyn_cast<FlashReadOp>(user); read && read.getDest() == use->get())
      continue;
    if (auto dma = dyn_cast<DmaStartOp>(user);
        dma && model.unitSpec(dma.getLocalUnit()).kind != ComputeUnitSpec::Kind::arm)
      continue;
    if (auto dispatch = dyn_cast<DispatchKernelOp>(user);
        dispatch && dispatch.getKernelOp().getUnit() != model.controlUnit() && !accessOf(*use).reads)
      continue;
    return false;
  }
  return true;
}

bool onlyTransfers(SlotOp slot, const SymbolUserMap &users, const CsdModel &model) {
  if (slot.getRole())
    return false;
  bool referenced = false;
  for (Operation *user : users.getUsers(slot)) {
    if (isa<SlotAllocOp, SlotDimOp, SlotBytesOp>(user))
      continue;
    auto ref = dyn_cast<SlotRefOp>(user);
    if (!ref || !onlyTransfers(ref.getResult(), model))
      return false;
    referenced = true;
  }
  return referenced;
}

std::pair<Value, Value> byteRange(OpBuilder &builder, Location loc, Value start, Value len, Type elemType) {
  Value scale = arith::ConstantIndexOp::create(builder, loc, elemByteWidth(elemType));
  return {arith::MulIOp::create(builder, loc, start, scale), arith::MulIOp::create(builder, loc, len, scale)};
}

func::FuncOp declare(ModuleOp module, StringRef name, function_ref<FunctionType()> getType) {
  if (auto existing = module.lookupSymbol<func::FuncOp>(name))
    return existing;
  FunctionType signature = getType();
  auto builder = OpBuilder::atBlockBegin(module.getBody());
  auto function = func::FuncOp::create(builder, module.getLoc(), name, signature);
  function.setPrivate();
  if (kernel_abi::usesCInterface(signature))
    function->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(), UnitAttr::get(module.getContext()));
  return function;
}

struct RuntimeEntry {
  StringRef name;
  FunctionType (*signature)(Builder &);
};

namespace rt {
#define EPIC_RT_INDEX(name) b.getIndexType()
#define EPIC_RT_I32(name) b.getI32Type()
#define EPIC_RT_ADDRESS(name) b.getIndexType()
#define EPIC_RT_NODE(name) b.getFunctionType(b.getIndexType(), {})
#define EPIC_RT_PPA_IN(name) b.getIndexType()
#define EPIC_RT_PPA_OUT(name) b.getIndexType()
#define EPIC_RT_LPN_IN(name) b.getIndexType()
#define EPIC_RT_ORDINAL_OUT(name) b.getIndexType()
#define EPIC_RT_POSITIONS_IN(name) b.getIndexType()
#define EPIC_RT_RESULT_VOID
#define EPIC_RT_RESULT_INDEX b.getIndexType()
#define EPIC_RT_RESULT_BUFFER MemRefType::get({ShapedType::kDynamic}, b.getI8Type())
#define EPIC_RT_ENTRY(RESULT, symbol, ...)                                      \
  constexpr RuntimeEntry symbol{#symbol, [](Builder &b) {                       \
    return b.getFunctionType(ArrayRef<Type>{__VA_ARGS__},                     \
                             ArrayRef<Type>{EPIC_RT_RESULT_##RESULT});         \
  }};
#include "epic_rt_abi.def"
#undef EPIC_RT_INDEX
#undef EPIC_RT_I32
#undef EPIC_RT_ADDRESS
#undef EPIC_RT_NODE
#undef EPIC_RT_PPA_IN
#undef EPIC_RT_PPA_OUT
#undef EPIC_RT_LPN_IN
#undef EPIC_RT_ORDINAL_OUT
#undef EPIC_RT_POSITIONS_IN
#undef EPIC_RT_RESULT_VOID
#undef EPIC_RT_RESULT_INDEX
#undef EPIC_RT_RESULT_BUFFER
}

using Argument = std::variant<Value, int64_t>;

func::CallOp callRuntime(OpBuilder &builder, Location loc, RuntimeEntry entry, ArrayRef<Argument> args) {
  auto function = builder.getInsertionBlock()->getParent()->getParentOfType<func::FuncOp>();
  auto module = function->getParentOfType<ModuleOp>();
  auto callee = declare(module, entry.name, [&] { return entry.signature(builder); });
  SmallVector<Value> values{function.getArgument(0)};
  for (auto [arg, type] : llvm::zip_equal(args, callee.getArgumentTypes().drop_front())) {
    if (auto *literal = std::get_if<int64_t>(&arg)) {
      values.push_back(arith::ConstantOp::create(builder, loc, builder.getIntegerAttr(type, *literal)));
      continue;
    }
    Value value = std::get<Value>(arg);
    if (auto buffer = dyn_cast<RankedMemRefValue>(value))
      value = byteAddr(builder, loc, buffer);
    values.push_back(value);
  }
  return func::CallOp::create(builder, loc, callee, values);
}

Value viewBytesAs(OpBuilder &builder, Location loc, Value buffer, MemRefType type, ValueRange dynamicSizes,
                  int64_t byteShift = 0) {
  Value shift = arith::ConstantIndexOp::create(builder, loc, byteShift);
  return memref::ViewOp::create(builder, loc, type, buffer, shift, dynamicSizes).getResult();
}

Value bufferByteSize(OpBuilder &builder, Location loc, RankedMemRefValue buffer, int64_t fromDim = 0) {
  MemRefType type = buffer.getType();
  auto trailing = MemRefType::get(type.getShape().drop_front(fromDim), type.getElementType());
  return createByteSize(builder, loc, trailing, dynamicDimValues(builder, loc, buffer, fromDim));
}

func::FuncOp outlineAsFunc(Operation *op, FunctionType signature, OpBuilder &builder) {
  auto function = func::FuncOp::create(builder, op->getLoc(), kernel_abi::loweredSymbol(op), signature);
  Block *entry = function.addEntryBlock();
  entry->getOperations().splice(entry->end(), op->getRegion(0).front().getOperations());

  Operation *terminator = &entry->back();
  OpBuilder before(terminator);
  func::ReturnOp::create(before, terminator->getLoc());
  terminator->erase();
  return function;
}

Value recordField(OpBuilder &builder, Location loc, Value record, int64_t word, Type type) {
  return viewBytesAs(builder, loc, record, MemRefType::get({}, type), {}, word * sizeof(epic_record_word_t));
}

func::FuncOp outlineKernel(KernelOp kernel, OpBuilder &builder) {
  Location loc = kernel.getLoc();
  Type idx = builder.getIndexType();
  Type ptr = LLVM::LLVMPointerType::get(builder.getContext());
  func::FuncOp function = outlineAsFunc(kernel, builder.getFunctionType({idx, idx, ptr}, {}), builder);
  Value workerIdx = function.getArgument(1);
  Value recordPtr = function.getArgument(2);
  if (auto worker = kernel.getWorkerArgument())
    worker.replaceAllUsesWith(workerIdx);

  auto atStart = OpBuilder::atBlockBegin(&function.front());
  auto args = kernel.getOperandArguments();
  kernel_abi::RecordLayout layout(ValueRange(args).getTypes());
  auto recordType = MemRefType::get({layout.bytes}, builder.getI8Type());
  LLVMTypeConverter converter(builder.getContext());
  Value descriptor = MemRefDescriptor::fromStaticShape(atStart, loc, converter, recordType, recordPtr);
  Value record = UnrealizedConversionCastOp::create(atStart, loc, recordType, descriptor).getResult(0);
  for (auto [operand, word] : llvm::zip_equal(args, layout.wordOffsets)) {
    Value view = recordField(atStart, loc, record, word, operand.getType());
    operand.replaceAllUsesWith(memref::LoadOp::create(atStart, loc, view));
  }
  return function;
}

void spliceTaskBody(TaskOp task, Operation *before) {
  Block &from = *task.getBody();
  before->getBlock()->getOperations().splice(
      before->getIterator(), from.getOperations(), from.begin(), from.getTerminator()->getIterator());
}

void beginNode(func::FuncOp function, TaskOp task, ArrayRef<int64_t> dependencies,
               ArrayRef<std::optional<int32_t>> nodeOf) {
  Block *entry = &function.front();
  Location loc = task.getLoc();
  auto builder = OpBuilder::atBlockBegin(entry);
  for (int64_t from : dependencies)
    if (nodeOf[from])
      callRuntime(builder, loc, rt::epic_join, {*nodeOf[from]});
  SlotOp slot = task.getCondSlotOp();
  if (!slot)
    return;
  Value ref = SlotRefOp::create(builder, loc, slot.getType(), task.getCondSlotAttr(), ValueRange{});
  Value guardValue = memref::LoadOp::create(builder, loc, ref, ValueRange{});
  Value polarityBit = arith::ConstantIntOp::create(builder, loc, task.getCondExpectedAttr().getValue(), 1);
  Value test = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq, guardValue, polarityBit);
  Block *body = entry->splitBlock(builder.getInsertionPoint());
  Block *skip = function.addBlock();
  builder.setInsertionPointToEnd(skip);
  func::ReturnOp::create(builder, loc);
  builder.setInsertionPointToEnd(entry);
  cf::CondBranchOp::create(builder, loc, test, body, ValueRange{}, skip, ValueRange{});
}

class LlvmLowerer {
public:
  LlvmLowerer(ProgramOp program, const CsdModel &model, ComputeUnit targetUnit, bool host)
      : module(program->getParentOfType<ModuleOp>()), model(model), targetUnit(targetUnit), host(host),
        symbols(tables.getSymbolTable(program)), abi(program, model) {}

  void run();

private:
  void lowerProgram();
  void lowerTasks(TaskGraph &graph, OpBuilder &builder);
  void lowerFunction(func::FuncOp function);
  void lowerOp(Operation *op);

  void lowerSlotRef(SlotRefOp op);
  Value slotBytes(Operation *op, SlotOp slot);
  Value slotBuffer(Operation *op, SlotOp slot);
  Value frameField(OpBuilder &builder, Location loc, SlotOp slot);
  void lowerSlotAlloc(SlotAllocOp op);
  void lowerDmaStart(DmaStartOp op);
  void lowerAlloc(memref::AllocOp op);
  Value lowerDispatchKernel(DispatchKernelOp op);
  void lowerAssert(cf::AssertOp op);
  void lowerLocks(Operation *op, ArrayAttr slots, RuntimeEntry entry);
  void lowerExtern(ExternOp op, ArrayRef<Operation *> calls, bool rv64);

  SlotOp slotOf(Operation *op) const {
    return symbols.lookup<SlotOp>(op->getAttrOfType<FlatSymbolRefAttr>("slot").getValue());
  }
  void stripEpicAttrs();

  ModuleOp module;
  const CsdModel &model;
  ComputeUnit targetUnit;
  bool host;

  SymbolTableCollection tables;
  SymbolTable &symbols;
  DenseSet<Operation *> staging;
  int64_t numMessages = 0;
  runtime::ProgramLayout abi;
  DenseMap<Operation *, Value> bindings;
};

void LlvmLowerer::lowerTasks(TaskGraph &graph, OpBuilder &builder) {
  ProgramOp program = abi.program;
  auto finish = [&](TaskOp task, Operation *end) {
    OpBuilder atEnd(end);
    for (SlotOp slot : graph.releases[task])
      callRuntime(atEnd, slot.getLoc(), rt::epic_release, {slotBuffer(end, slot)});
  };

  Location loc = program.getLoc();
  auto nodeType = builder.getFunctionType(builder.getIndexType(), {});
  auto exec = func::FuncOp::create(builder, loc, runtime::execSymbol(program.getSymName()), nodeType);
  auto execBuilder = OpBuilder::atBlockEnd(exec.addEntryBlock());
  auto returnOp = func::ReturnOp::create(execBuilder, loc);
  execBuilder.setInsertionPoint(returnOp);
  if (graph.entry) {
    spliceTaskBody(graph.entry, returnOp);
    finish(graph.entry, returnOp);
  }

  OpBuilder nodeBuilder(exec);
  SmallVector<std::optional<int32_t>> nodeOf(graph.predecessors.size());
  int32_t count = 0;
  for (int64_t index : graph.topologicalOrder) {
    const auto &[task, dependencies] = graph.predecessors.getArrayRef()[index];
    if (!isInteriorTask(task))
      continue;
    int32_t node = count++;
    nodeOf[index] = node;
    func::FuncOp function = outlineAsFunc(task, nodeType, nodeBuilder);
    finish(task, function.front().getTerminator());
    beginNode(function, task, dependencies, nodeOf);
    lowerFunction(function);
    Value nodeFunc = func::ConstantOp::create(execBuilder, loc, nodeType, function.getSymName());
    callRuntime(execBuilder, loc, rt::epic_spawn, {node, nodeFunc});
  }
  for (int32_t node = 0; node < count; ++node)
    callRuntime(execBuilder, loc, rt::epic_join, {node});
  if (graph.exit)
    spliceTaskBody(graph.exit, returnOp);
  finish(graph.exit, returnOp);
  lowerFunction(exec);
}

void LlvmLowerer::lowerLocks(Operation *op, ArrayAttr slots, RuntimeEntry entry) {
  Location loc = op->getLoc();
  for (SlotOp slot : abi.params())
    if (slot.isResidentSlmInput())
      slotBuffer(op, slot);
  OpBuilder builder(op);
  Value positions = entryAlloca(op, slots.size(), builder.getI32Type());
  for (auto [slotIdx, name] : llvm::enumerate(slots.getAsRange<FlatSymbolRefAttr>())) {
    auto slot = symbols.lookup<SlotOp>(name.getValue());
    Value paramPos = arith::ConstantIntOp::create(builder, loc, abi.position.at(slot), 32);
    memref::StoreOp::create(
        builder, loc, paramPos, positions, ValueRange{arith::ConstantIndexOp::create(builder, loc, slotIdx)});
  }
  Value addr = memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, positions);
  callRuntime(builder, loc, entry, {addr, int64_t(slots.size())});
  op->erase();
}

Value LlvmLowerer::frameField(OpBuilder &builder, Location loc, SlotOp slot) {
  Value frame = callRuntime(builder, loc, rt::epic_frame, {}).getResult(0);
  int64_t frameIdx = abi.frame.at(slot);
  return viewBytesAs(builder, loc, frame, MemRefType::get({}, frame.getType()),
                     {}, frameIdx * sizeof(EpicByteBuffer));
}

Value LlvmLowerer::slotBuffer(Operation *op, SlotOp slot) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  if (!slot.getRole())
    return memref::LoadOp::create(builder, loc, frameField(builder, loc, slot));
  bool data = slot.isDataWord();
  Value &value = bindings[data ? nullptr : slot.getOperation()];
  if (value)
    return value;
  Region &body = op->getParentOfType<func::FuncOp>().getBody();
  builder.setInsertionPoint(body.findAncestorOpInRegion(*op));
  if (data) {
    value = callRuntime(builder, loc, rt::epic_call_data, {}).getResult(0);
  } else {
    value = callRuntime(builder, loc, rt::epic_global_open, {abi.position.at(slot)}).getResult(0);
  }
  return value;
}

void LlvmLowerer::lowerSlotRef(SlotRefOp op) {
  SlotOp slot = slotOf(op);
  OpBuilder builder(op);
  int64_t dataOffset = slot.isDataWord() ? abi.position.at(slot) * kDataWordBytes : 0;
  op.getResult().replaceAllUsesWith(viewBytesAs(
      builder, op.getLoc(), slotBuffer(op, slot), op.getType(), op.getDynamicSizes(), dataOffset));
  op.erase();
}

Value LlvmLowerer::slotBytes(Operation *op, SlotOp slot) {
  OpBuilder builder(op);
  return dimValue(builder, op->getLoc(), slotBuffer(op, slot), 0);
}

void LlvmLowerer::lowerSlotAlloc(SlotAllocOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  SlotOp slot = slotOf(op);
  Value size = createByteSize(builder, loc, slot.getType(), op.getDynamicSizes());
  if (slot.isResult()) {
    bindings[slot] =
        callRuntime(builder, loc, rt::epic_global_create, {abi.position.at(slot), size}).getResult(0);
  } else {
    int space = staging.contains(slot) ? EPIC_MEMORY_STAGING : EPIC_MEMORY_SLM;
    Value buffer = callRuntime(builder, loc, rt::epic_alloc, {size, kAllocAlignment, space}).getResult(0);
    memref::StoreOp::create(builder, loc, buffer, frameField(builder, loc, slot));
  }
  op.erase();
}

void LlvmLowerer::lowerDmaStart(DmaStartOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  int direction = op.getSlmEnd() == op.getSource() ? EPIC_DMA_SLM_TO_LOCAL : EPIC_DMA_LOCAL_TO_SLM;
  int32_t unit = int32_t(model.unitSpec(op.getLocalUnit()).kind);
  int64_t outerDims = dmaOuterRank(op);
  Value bytes = bufferByteSize(builder, loc, op.getSource(), outerDims);
  auto issue = [&](OpBuilder &nested, Location at, ValueRange indices, ValueRange) -> scf::ValueVector {
    return {callRuntime(nested, at, rt::epic_dma_start,
                        {unit, direction,
                         byteAddr(nested, at, op.getSource(), indices),
                         byteAddr(nested, at, op.getDest(), indices), bytes})
                .getResult(0)};
  };
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  auto nest = scf::buildLoopNest(builder, loc, SmallVector<Value>(outerDims, zero),
                                 dimValues(builder, loc, op.getSource(), outerDims),
                                 SmallVector<Value>(outerDims, one), {zero}, issue);
  op.getToken().replaceAllUsesWith(nest.results.front());
  op.erase();
}

void LlvmLowerer::lowerAlloc(memref::AllocOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  Value size = createByteSize(builder, loc, op.getType(), op.getDynamicSizes());
  int64_t alignment = op.getAlignment().value_or(kAllocAlignment);
  int space = memSpaceCode(model, op);
  if (staging.contains(op))
    space = EPIC_MEMORY_STAGING;
  else if (op->hasAttr("epic.ftl_pages"))
    space = EPIC_MEMORY_FLASH_PAGES;
  Value buffer = callRuntime(builder, loc, rt::epic_alloc, {size, alignment, space}).getResult(0);
  OpBuilder atReturn(op->getBlock()->getTerminator());
  callRuntime(atReturn, loc, rt::epic_release, {buffer});
  op.getResult().replaceAllUsesWith(viewBytesAs(builder, loc, buffer, op.getType(), op.getDynamicSizes()));
  op.erase();
}

Value LlvmLowerer::lowerDispatchKernel(DispatchKernelOp op) {
  auto kernel = symbols.lookup<KernelOp>(op.getKernel());
  Location loc = op.getLoc();
  kernel_abi::RecordLayout layout(op.getOperandTypes());

  OpBuilder builder(op);
  auto record = entryAlloca(op, layout.bytes, builder.getI8Type());
  record.setAlignment(alignof(epic_record_word_t));
  for (auto [operand, word] : llvm::zip_equal(op.getOperands(), layout.wordOffsets)) {
    Value value = isa<MemRefType>(operand.getType()) ? operand : kernel_abi::encodeScalar(builder, loc, operand);
    Value view = recordField(builder, loc, record, word, value.getType());
    memref::StoreOp::create(builder, loc, value, view);
  }
  Value addr = memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, record);
  ComputeUnit unit = kernel.getUnit();
  return callRuntime(builder, loc, rt::epic_dispatch_kernel,
                     {int64_t(model.unitSpec(unit).kind), abi.kernelIndex(kernel),
                      addr, layout.bytes, op.getSubmitCount()})
      .getResult(0);
}

void LlvmLowerer::lowerAssert(cf::AssertOp op) {
  OpBuilder builder(op);
  auto conditional = scf::IfOp::create(builder, op.getLoc(), op.getArg(), true);
  OpBuilder failBuilder = conditional.getElseBodyBuilder();
  Argument capacity = 0;
  if (op->hasAttr(annot::kCapacity))
    capacity = cast<arith::CmpIOp>(op.getArg().getDefiningOp()).getLhs();
  std::string text = op.getMsg().str() + '\0';
  auto type = MemRefType::get({int64_t(text.size())}, builder.getI8Type());
  auto atModule = OpBuilder::atBlockBegin(module.getBody());
  std::string name = "epic_condition_" + std::to_string(numMessages++);
  auto textType = RankedTensorType::get(type.getShape(), type.getElementType());
  auto msgGlobal = memref::GlobalOp::create(
      atModule, op.getLoc(), name, builder.getStringAttr("private"), type,
      DenseElementsAttr::getFromRawBuffer(textType, text), true, IntegerAttr());
  Value addr = memref::GetGlobalOp::create(failBuilder, op.getLoc(), type, msgGlobal.getSymName());
  callRuntime(failBuilder, op.getLoc(), rt::epic_assert_fail, {addr, capacity});
  op.erase();
}

void LlvmLowerer::lowerOp(Operation *op) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  if (op->hasTrait<Forwarding>()) {
    op->replaceAllUsesWith(op->getOperands().take_front(op->getNumResults()));
    op->erase();
    return;
  }
  auto callAndErase = [&](RuntimeEntry entry, ArrayRef<Argument> args) {
    op->replaceAllUsesWith(callRuntime(builder, loc, entry, args));
    op->erase();
  };
  auto lowerWait = [&](RuntimeEntry entry) {
    Value tokenIndex = op->getOperand(0);
    callAndErase(entry, {tokenIndex});
  };
  TypeSwitch<Operation *>(op)
      .Case([&](SlotRefOp o) { lowerSlotRef(o); })
      .Case([&](SlotBytesOp o) {
        o.getResult().replaceAllUsesWith(slotBytes(o, slotOf(o)));
        o.erase();
      })
      .Case([&](SlotDimOp o) {
        SlotOp slot = slotOf(o);
        Value bytes = slotBytes(o, slot);
        Value unit = arith::ConstantIndexOp::create(builder, loc, slot.getUnitBytes());
        o.getResult().replaceAllUsesWith(arith::DivSIOp::create(builder, loc, bytes, unit));
        o.erase();
      })
      .Case([&](SlotAllocOp o) { lowerSlotAlloc(o); })
      .Case([&](LockOp o) { lowerLocks(o, o.getSlots(), rt::epic_lock); })
      .Case([&](UnlockOp o) { lowerLocks(o, o.getSlots(), rt::epic_unlock); })
      .Case([&](FlashReadOp o) {
        auto [offset, bytes] =
            byteRange(builder, loc, o.getStart(), o.getLen(), o.getSource().getType().getElementType());
        Value capacity = bufferByteSize(builder, loc, o.getDest());
        callAndErase(rt::epic_flash_read_pages, {o.getSource(), offset, bytes, o.getDest(), capacity});
      })
      .Case([&](FlashWaitOp o) {
        lowerWait(o.getPage() ? rt::epic_flash_wait_page : rt::epic_flash_wait);
      })
      .Case([&](DmaStartOp o) { lowerDmaStart(o); })
      .Case([&](DmaWaitOp) { lowerWait(rt::epic_dma_wait); })
      .Case([&](PpnTranslateOp o) {
        Argument lpn = o.getLpn() ? Argument(o.getLpn()) : Argument(kNoLpnTable);
        callAndErase(rt::epic_ppn_translate,
                     {o.getSource(), o.getFirstPage(), lpn,
                      dimValue(builder, loc, o.getPhys(), 0), o.getPhys()});
      })
      .Case([&](PpnPartitionOp o) {
        callAndErase(rt::epic_ppn_partition,
                     {o.getPhys(), dimValue(builder, loc, o.getPhys(), 0), o.getNumWorkers(),
                      o.getPermutation(), o.getGroupedPhys(), o.getStarts()});
      })
      .Case([&](PpnReadOp o) {
        auto [start, bytes] = byteRange(builder, loc, o.getStart(), o.getLen(),
                                        o.getDest().getType().getElementType());
        callAndErase(rt::epic_ppn_read,
                     {o.getSource(), dimValue(builder, loc, o.getSource(), 0), start, bytes, o.getDest()});
      })
      .Case([&](PpnWaitOp) { lowerWait(rt::epic_ppn_wait); })
      .Case([&](PpnSenseOp o) {
        auto [start, bytes] = byteRange(builder, loc, o.getStart(), o.getLen(), o.getElemType());
        callAndErase(rt::epic_ppn_sense,
                     {o.getPhys(), dimValue(builder, loc, o.getPhys(), 0), start, bytes});
      })
      .Case([&](memref::AllocOp o) { lowerAlloc(o); })
      .Case([&](DispatchKernelOp o) {
        o->getResult(0).replaceAllUsesWith(lowerDispatchKernel(o));
        o.erase();
      })
      .Case([&](AwaitKernelOp) { lowerWait(rt::epic_await_kernel); })
      .Case([&](cf::AssertOp o) { lowerAssert(o); });
}

void LlvmLowerer::lowerFunction(func::FuncOp function) {
  bindings.clear();
  function.walk([&](Operation *op) { lowerOp(op); });
}

void LlvmLowerer::lowerProgram() {
  ProgramOp program = abi.program;
  auto builder = OpBuilder::atBlockEnd(program->getBlock());
  auto expand = [&](Operation *root) {
    expandPipelinedLoops(root);
    expandComputeOps(root, model, host);
  };
  if (targetUnit == model.controlUnit()) {
    SymbolUserMap users(tables, program);
    for (SlotOp slot : program.getOps<SlotOp>())
      if (onlyTransfers(slot, users, model))
        staging.insert(slot);
    for (TaskOp task : program.getOps<TaskOp>())
      task.walk([&](memref::AllocOp alloc) {
        if (memSpaceCode(model, alloc) == EPIC_MEMORY_SLM && onlyTransfers(alloc, model))
          staging.insert(alloc);
      });
    TaskGraph graph = deriveTaskGraph(program, users);
    for (TaskOp task : graph.predecessors.keys())
      expand(task);
    lowerTasks(graph, builder);
  }
  for (KernelOp kernel : abi.kernels(targetUnit)) {
    expand(kernel);
    if (stackSpace(model, kernel)) {
      IRRewriter rewriter(kernel.getContext());
      auto allocs = llvm::to_vector(kernel.getBody()->getOps<memref::AllocOp>());
      for (auto op : llvm::reverse(allocs)) {
        if (op.getDynamicSizes().empty())
          rewriter.setInsertionPointToStart(kernel.getBody());
        else
          rewriter.setInsertionPoint(op);
        rewriter.replaceOpWithNewOp<memref::AllocaOp>(
            op, op.getType(), op.getDynamicSizes(), op.getAlignmentAttr());
      }
    }
    lowerFunction(outlineKernel(kernel, builder));
  }

  program.erase();
}

void LlvmLowerer::lowerExtern(ExternOp op, ArrayRef<Operation *> calls, bool rv64) {
  Type indexType = IndexType::get(op.getContext());
  FunctionType declaredType = op.getFunctionType();
  SmallVector<Type> inputs = llvm::map_to_vector(declaredType.getInputs(), [&](Type type) {
    return isa<ShapedType>(type) ? indexType : type;
  });
  ArrayRef<int64_t> lengths = op.getLengths();
  inputs.append(lengths.size() / 2, indexType);
  auto extension = [&](Type type, ArrayAttr attrs, unsigned i) -> StringRef {
    if (rv64 && type.isInteger(32))
      return LLVM::LLVMDialect::getSExtAttrName();
    if (!type.isInteger(1) && !type.isInteger(8) && !type.isInteger(16))
      return {};
    bool zero = type.isInteger(1) || (attrs && cast<DictionaryAttr>(attrs[i]).contains(annot::kUnsigned));
    return zero ? LLVM::LLVMDialect::getZExtAttrName() : LLVM::LLVMDialect::getSExtAttrName();
  };
  auto args = op.getArgAttrsAttr(), results = op.getResAttrsAttr();
  std::string name = op.getSymName().str();
  op.erase();
  auto fn = declare(module, name, [&] {
    return FunctionType::get(module.getContext(), inputs, declaredType.getResults());
  });
  auto unit = UnitAttr::get(module.getContext());
  for (auto [i, type] : llvm::enumerate(declaredType.getInputs()))
    if (auto attr = extension(type, args, i); !attr.empty())
      fn.setArgAttr(i, attr, unit);
  for (auto [i, type] : llvm::enumerate(declaredType.getResults()))
    if (auto attr = extension(type, results, i); !attr.empty())
      fn.setResultAttr(i, attr, unit);
  for (Operation *user : calls) {
    OpBuilder builder(user);
    Location loc = user->getLoc();
    SmallVector<Value> operands = llvm::map_to_vector(user->getOperands(), [&](Value operand) {
      if (auto buffer = dyn_cast<RankedMemRefValue>(operand))
        return byteAddr(builder, loc, buffer);
      return operand;
    });
    for (size_t i = 0; i < lengths.size(); i += 2)
      operands.push_back(dimValue(builder, loc, user->getOperand(lengths[i]), lengths[i + 1]));
    auto call = func::CallOp::create(builder, loc, fn, operands);
    call.setArgAttrsAttr(fn.getArgAttrsAttr());
    call.setResAttrsAttr(fn.getResAttrsAttr());
    user->replaceAllUsesWith(call);
    user->erase();
  }
}

void LlvmLowerer::stripEpicAttrs() {
  auto strip = [](Operation *op) {
    for (NamedAttribute attr : llvm::to_vector(op->getDiscardableAttrs()))
      if (attr.getName().getValue().starts_with("epic."))
        op->removeDiscardableAttr(attr.getName());
  };
  module.walk(strip);
}

void expandStridedCopies(ModuleOp module) {
  module.walk([&](memref::CopyOp copy) {
    auto srcType = cast<MemRefType>(copy.getSource().getType());
    auto targetType = cast<MemRefType>(copy.getTarget().getType());
    if (memref::isStaticShapeAndContiguousRowMajor(srcType) &&
        memref::isStaticShapeAndContiguousRowMajor(targetType))
      return;
    OpBuilder builder(copy);
    linalg::CopyOp::create(builder, copy.getLoc(), ValueRange{copy.getSource()},
                           ValueRange{copy.getTarget()});
    copy.erase();
  });
}

void eraseMemSpaces(ModuleOp module) {
  AttrTypeReplacer replacer;
  replacer.addReplacement([](MemRefType type) -> std::optional<Type> {
    if (!isa_and_nonnull<MemorySpaceAttr>(type.getMemorySpace()))
      return std::nullopt;
    return MemRefType::Builder(type).setMemorySpace(Attribute());
  });
  replacer.addReplacement([](epic::TokenType type) { return IndexType::get(type.getContext()); });
  replacer.recursivelyReplaceElementsIn(module, true, false, true);
}

void LlvmLowerer::run() {
  lowerProgram();
  const auto &unitTarget = model.unitSpec(targetUnit).llvmTarget;
  if (!module.getOps<ExternOp>().empty()) {
    bool rv64 = !host && unitTarget && llvm::Triple(unitTarget->triple).isRISCV64();
    SymbolUserMap users(tables, module);
    for (auto decl : llvm::make_early_inc_range(module.getOps<ExternOp>()))
      lowerExtern(decl, users.getUsers(decl), rv64);
  }
  expandStridedCopies(module);
  stripEpicAttrs();
  eraseMemSpaces(module);
  if (!host && unitTarget) {
    Builder builder(module.getContext());
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), builder.getStringAttr(unitTarget->triple));
    module->setAttr(
        LLVM::LLVMDialect::getDataLayoutAttrName(),
        builder.getStringAttr(llvm::Triple(unitTarget->triple).computeDataLayout(unitTarget->abi)));
  }
}

struct LowerToLlvmPass : public epic::impl::LowerToLlvmBase<LowerToLlvmPass> {
  using LowerToLlvmBase::LowerToLlvmBase;

  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    auto unit = targetUnit(getOperation(), model, target, kLlvmBackend, getArgument());
    if (failed(unit))
      return signalPassFailure();
    auto program = singleProgram(getOperation());
    if (failed(program) || failed(checkLlvmBodies(*program, model, *unit)))
      return signalPassFailure();
    LlvmLowerer(*program, model, *unit, host).run();
  }
};

}
