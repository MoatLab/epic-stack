// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TaskBuffers.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/CandidateDiagnostics.h"
#include "Analysis/DefUse.h"
#include "Analysis/OnnxMapping.h"
#include "Analysis/SizeAnalysis.h"
#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"
#include "Epic/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_CHECKMEMORYCAPACITY
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

class DimSizeReifier {
public:
  explicit DimSizeReifier(ProgramOp program)
      : builder(program.getContext()), loc(program.getLoc()), constResolver(emptyProfile) {
    for (TaskOp task : program.getOps<TaskOp>())
      if (task.getEntry()) {
        entry = task;
        builder.setInsertionPoint(entry.getBody()->getTerminator());
        return;
      }
    builder.setInsertionPointToEnd(&scratch);
  }

  Value bytes(ShapedValue shaped);
  Value bytes(SlotOp slot, ArrayRef<SlotRefOp> refs);
  Value repeat(Value bytes, Operation *op, Operation *scope);

  void bindKernel(KernelOp kernel, DispatchKernelOp dispatch) {
    cache.clear();
    constResolver.bindKernel(kernel, dispatch);
  }

  Value constant(int64_t value) { return arith::ConstantIndexOp::create(builder, loc, value); }
  Value add(Value a, Value b) { return builder.createOrFold<arith::AddIOp>(loc, a, b); }
  Value mul(Value a, Value b) { return builder.createOrFold<arith::MulIOp>(loc, a, b); }

  void simplify() {
    if (!entry)
      return;
    IRRewriter rewriter(builder);
    // Scalar arguments are immutable even across the assertions in the entry task.
    DenseMap<std::pair<SlotOp, Type>, Value> arguments;
    for (auto load : llvm::make_early_inc_range(entry.getBody()->getOps<memref::LoadOp>())) {
      SlotOp slot = scalarSlotOf(load);
      if (!slot || !slot.isDataWord())
        continue;
      auto [it, inserted] = arguments.try_emplace(std::make_pair(slot, load.getType()), load);
      if (!inserted)
        rewriter.replaceOp(load, it->second);
    }
    DominanceInfo dominance(entry);
    eliminateCommonSubExpressions(rewriter, dominance, entry);
    eraseDeadOps(entry);
  }

  OpBuilder builder;
  Operation *unexpressedOp = nullptr;

private:
  Value exact(Value value, std::optional<int64_t> dim = {}) {
    return exact(constResolver.sourceOf(value, dim));
  }
  Value exact(const SizeResolver::Source &source);
  Value rebuild(OpResult result, std::optional<int64_t> dim);
  Value upperBound(Value value, std::optional<int64_t> dim);
  Value materialize(const ReifiedDimSize &size);
  Value failAt(Operation *op) {
    unexpressedOp = op;
    return {};
  }

  TaskOp entry;
  Block scratch;
  Location loc;
  Profile emptyProfile;
  SizeResolver constResolver;
  DenseMap<SizeResolver::Source, Value> cache;
};

Value DimSizeReifier::exact(const SizeResolver::Source &source) {
  if (Value found = cache.lookup(source))
    return found;
  auto [value, dim] = source;
  Value rebuilt;
  if (auto size = constResolver.of(source); size && size->exact) {
    Type type = dim ? builder.getIndexType() : value.getType();
    rebuilt = arith::ConstantOp::create(builder, loc, IntegerAttr::get(type, size->value));
  } else if (auto result = dyn_cast<OpResult>(value)) {
    rebuilt = rebuild(result, dim);
  } else {
    return failAt(value.getParentBlock()->getParentOp());
  }
  if (rebuilt)
    cache[source] = rebuilt;
  return rebuilt;
}

Value DimSizeReifier::rebuild(OpResult result, std::optional<int64_t> dim) {
  Operation *op = result.getOwner();
  if (dim) {
    auto argument = [](Value v, unsigned) { return isa<BlockArgument>(v); };
    auto size = DimSizeBounds(result, *dim, argument).exact();
    return succeeded(size) ? materialize(*size) : failAt(op);
  }
  IRMapping operands;
  if (auto load = dyn_cast<memref::LoadOp>(op)) {
    if (!paramName(result))
      return failAt(op);
    if (!entry)
      return failAt(nullptr);
    builder.clone(*load.getMemRef().getDefiningOp(), operands);
  } else {
    if (op->getNumRegions() || !isPure(op))
      return failAt(op);
    for (Value operand : op->getOperands()) {
      if (!operand.getType().isIntOrIndex())
        return failAt(op);
      Value rebuilt = exact(operand);
      if (!rebuilt)
        return {};
      operands.map(operand, rebuilt);
    }
    if (!entry)
      return failAt(nullptr);
  }
  Operation *copy = builder.clone(*op, operands);
  copy->setDiscardableAttrs(ArrayRef<NamedAttribute>{});
  return copy->getResult(result.getResultNumber());
}

Value DimSizeReifier::materialize(const ReifiedDimSize &size) {
  SmallVector<OpFoldResult> operands;
  for (auto [value, dim] : size.operands) {
    Value rebuilt = exact(value, dim);
    if (!rebuilt)
      return {};
    operands.push_back(getAsOpFoldResult(rebuilt));
  }
  if (!entry && size.side == presburger::BoundType::EQ)
    return failAt(nullptr);
  return getValueOrCreateConstantIndexOp(builder, loc, size.materialize(builder, loc, operands));
}

Value DimSizeReifier::upperBound(Value input, std::optional<int64_t> axis) {
  auto source = constResolver.sourceOf(input, axis);
  if (Value size = exact(source))
    return size;
  auto bound = constResolver.entryUpperBound(
      source, [&](Value value, std::optional<int64_t> dim) { return bool(exact(value, dim)); });
  return succeeded(bound) ? materialize(*bound) : Value();
}

Value DimSizeReifier::bytes(ShapedValue shaped) {
  ShapedType type = shaped.getType();
  SmallVector<Value> dynamicSizes;
  for (unsigned dim = 0; dim < unsigned(type.getRank()); ++dim) {
    if (!type.isDynamicDim(dim))
      continue;
    Value size = upperBound(shaped, dim);
    if (!size)
      return {};
    dynamicSizes.push_back(size);
  }
  return allocationBoundBytes(builder, loc, shaped, dynamicSizes);
}

Value DimSizeReifier::bytes(SlotOp slot, ArrayRef<SlotRefOp> refs) {
  if (std::optional<Bytes> staticBytes = slot.getBytesIfStatic())
    return constant(*staticBytes);
  unexpressedOp = slot;
  for (SlotRefOp ref : refs)
    if (Value size = bytes(ref.getResult()))
      return size;
  if (!refs.empty() || !slot.getDimSizeSlotsAttr() || !entry)
    return {};
  SmallVector<Value> dimSizes;
  for (SlotOp src : dimSizeSlotOps(slot))
    dimSizes.push_back(src.createDimSize(builder, loc));
  return createByteSize(builder, loc, slot.getType(), dimSizes);
}

Value DimSizeReifier::repeat(Value bytes, Operation *op, Operation *scope) {
  for (Operation *parent : loopsWithin(op, scope)) {
    auto bounds = sequentialLoopBounds(parent);
    if (!bounds)
      return failAt(parent);
    if (auto count = constResolver.itersOf(*bounds); count && count->exact) {
      bytes = mul(bytes, constant(count->value));
      continue;
    }
    Value lower = exact(bounds->lower);
    Value upper = upperBound(bounds->upper, std::nullopt);
    Value step = exact(bounds->step);
    if (!lower || !upper || !step)
      return {};
    Value span = builder.createOrFold<arith::MaxSIOp>(
        loc, builder.createOrFold<arith::SubIOp>(loc, upper, lower), constant(0));
    bytes = mul(bytes, builder.createOrFold<arith::CeilDivSIOp>(loc, span, step));
  }
  return bytes;
}

std::string twoDecimals(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%.2f", value);
  return text;
}

bool isFlashDest(Value buffer) {
  return llvm::any_of(aliasUses(buffer), [](OpOperand *use) {
    auto transfer = dyn_cast<FlashTransferOpInterface>(use->getOwner());
    return transfer && transfer.getDest() == use->get();
  });
}

StringRef describeOrigin(memref::AllocOp alloc) {
  SmallVector<Value> views;
  for (Operation *user : alloc->getUsers())
    if (auto view = dyn_cast<memref::ViewOp>(user))
      views.push_back(view.getResult());
  if (!views.empty() && llvm::all_of(views, isFlashDest))
    return "the ring of destination buffers epic-lower-flash-access builds "
           "for a flash read in a loop body";
  if (!views.empty())
    return "the frame epic-plan-storage lays out a task's loop and "
           "conditional storage";
  if (isFlashDest(alloc.getResult()))
    return "the destination buffer of a flash read";
  return "an allocation of this program, which no staging built";
}

using BytesBySpace = llvm::MapVector<MemorySpace, Value>;

std::string memName(MemorySpace space) {
  if (space == MemorySpace::slm)
    return "SLM";
  return (space.unit() + " memory").str();
}

class MemoryCapacityCheck {
public:
  MemoryCapacityCheck(ProgramOp program, const CsdModel &model)
      : program(program), programName(("program @" + program.getSymName()).str()), model(model),
        reifier(program), sizeValues(lookupProfile(program.getContext())) {}

  LogicalResult run();

private:
  FailureOr<BytesBySpace> measure(Operation *site, StringRef name);
  LogicalResult checkBuffers();
  Value bufferBytes(ShapedValue buffer, Operation *scope) {
    Value bytes = reifier.bytes(buffer);
    return bytes ? reifier.repeat(bytes, buffer.getDefiningOp(), scope) : Value();
  }
  void accumulate(BytesBySpace &totals, MemorySpace space, Value bytes) {
    auto [it, inserted] = totals.try_emplace(space, bytes);
    if (!inserted)
      it->second = reifier.add(it->second, bytes);
  }

  LogicalResult
  checkCapacity(Operation *op, StringRef name, MemorySpace space, Value footprint, Value taskBytes = {});
  LogicalResult rejectUnexpressed(Operation *op, StringRef name, StringRef mem, Operation *buffer);
  std::string describeBytes(Value bytes);
  void attachLargestBuffer(InFlightDiagnostic &diag, int64_t total);

  ProgramOp program;
  std::string programName;
  const CsdModel &model;
  DimSizeReifier reifier;
  SizeResolver sizeValues;
  BytesBySpace slotBytes;
  int64_t numSlmSlots = 0;
  Value slmBytes;
  memref::AllocOp largestSlmBuffer;
  Bytes largestSlmBytes = 0;
};

std::string MemoryCapacityCheck::describeBytes(Value bytes) {
  auto resolved = sizeValues.of(bytes);
  if (!resolved)
    return "an unknown number of";
  return (resolved->exact ? "" : "at most ") + std::to_string(resolved->value);
}

LogicalResult
MemoryCapacityCheck::rejectUnexpressed(Operation *op, StringRef name, StringRef mem, Operation *buffer) {
  Operation *unexpressed = reifier.unexpressedOp;
  if (!unexpressed)
    return emitOutcome(op, Outcome::malformed)
           << name << " holds a buffer in " << mem
           << " sized by a dimension size, and the program has no entry task "
              "to check that bound in";
  InFlightDiagnostic error =
      emitOutcome(op, Outcome::infeasible)
      << name << " holds a buffer in " << mem
      << " whose bytes no dimension size known before the first task "
         "bounds";
  error.attachNote(buffer->getLoc()) << "the buffer";
  if (unexpressed != buffer)
    error.attachNote(unexpressed->getLoc()) << "its size depends on this";
  return error;
}

LogicalResult MemoryCapacityCheck::checkCapacity(Operation *op, StringRef name, MemorySpace space,
                                                  Value footprint, Value taskBytes) {
  bool slm = space == MemorySpace::slm;
  Bytes capacity = model.slmCapacity();
  if (!slm) {
    const auto &local = model.unitSpec(unitOfSpace(model, space)).local;
    if (!local)
      return success();
    capacity = local->capacity;
  }

  Value slots = slotBytes.lookup(space);
  Value bytes = taskBytes ? reifier.add(taskBytes, footprint) : footprint;
  if (slots)
    bytes = reifier.add(slots, bytes);
  auto total = sizeValues.of(bytes);
  bool exceeds = total && total->exact && total->value > capacity;
  bool dynamic = !getConstantIntValue(bytes);
  std::string mem = memName(space);
  std::string key = slm ? "memory.slm_capacity" : ("compute_units[" + space.unit() + "].local.capacity").str();
  InFlightDiagnostic diag = exceeds
      ? emitMemExcess(op, double(total->value - capacity) / double(capacity))
      : emitRemark(op->getLoc());
  diag << name << " holds " << describeBytes(bytes) << " bytes in " << mem;
  if (slm) {
    diag << ", " << (slots ? describeBytes(slots) : "0") << " bytes of " << numSlmSlots << " slots and "
         << describeBytes(footprint) << " bytes of task-local and dispatched kernel buffers";
  } else {
    if (taskBytes)
      diag << ", " << describeBytes(taskBytes) << " bytes of the dispatching task" << (slots ? ", " : " and ")
           << describeBytes(footprint) << " bytes of the kernel";
    else if (slots)
      diag << ", " << describeBytes(footprint) << " bytes of its buffers";
    if (slots)
      diag << " and " << describeBytes(slots) << " bytes of the program's arguments it holds";
  }
  if (exceeds)
    diag << ", " << twoDecimals(double(total->value) / double(capacity)) << " times the ";
  else
    diag << ", against the ";
  diag << capacity << " bytes the machine model '" << model.getName() << "' declares as " << key;
  if (dynamic)
    diag << ". The figure depends on the dimension sizes "
         << paramNamesOf(bytes) << ", here at the profile's sizes";
  if (exceeds) {
    if (slm)
      attachLargestBuffer(diag, total->value);
    return failure();
  }
  if (!dynamic)
    return success();

  OpBuilder &builder = reifier.builder;
  Location loc = op->getLoc();
  Value fits = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ule,
                                     bytes, reifier.constant(capacity));
  std::string msg;
  llvm::raw_string_ostream(msg) << name << " holds at most " << capacity << " bytes in " << mem << ", the "
                                << key << " of machine model '" << model.getName() << "'";
  auto check = cf::AssertOp::create(builder, loc, fits, msg);
  check->setAttr(annot::kCapacity, builder.getUnitAttr());
  return success();
}

void MemoryCapacityCheck::attachLargestBuffer(InFlightDiagnostic &diag, int64_t total) {
  if (!largestSlmBuffer)
    return;
  double share = 100.0 * double(largestSlmBytes) / double(total);
  diag.attachNote(largestSlmBuffer.getLoc())
      << "the largest of those buffers holds " << largestSlmBytes << " bytes, " << twoDecimals(share)
      << "% of the " << total << ": " << describeOrigin(largestSlmBuffer);
}

FailureOr<BytesBySpace> MemoryCapacityCheck::measure(Operation *site, StringRef name) {
  Operation *scope = site;
  auto call = dyn_cast<DispatchKernelOp>(site);
  SmallVector<std::pair<MemorySpace, ShapedValue>> buffers;
  if (call) {
    KernelOp kernel = call.getKernelOp();
    scope = kernel;
    reifier.bindKernel(kernel, call);
    MemorySpace space = kernel.getMemorySpace();
    if (space.isLocal() && model.unitSpec(kernel.getUnit()).backend == kOnnxBackend)
      for (Value value : onnxIntermediates(kernel))
        buffers.emplace_back(space, cast<ShapedValue>(value));
  }
  scope->walk([&](memref::AllocOp alloc) {
    ShapedValue buffer = alloc.getResult();
    buffers.emplace_back(memSpaceOf(buffer.getType()).value_or(kTaskSpace), buffer);
  });

  BytesBySpace local;
  for (auto [space, buffer] : buffers) {
    if (space != kTaskSpace && !space.isLocal())
      continue;
    Value bytes = bufferBytes(buffer, scope);
    if (space.isLocal()) {
      if (!bytes)
        return rejectUnexpressed(site, name, memName(space), buffer.getDefiningOp());
      accumulate(local, space, bytes);
      continue;
    }
    auto alloc = buffer.getDefiningOp<memref::AllocOp>();
    if (!bytes)
      return rejectUnexpressed(program, programName, "SLM", alloc);
    if (call && call.getSubmitCount() > 1)
      bytes = reifier.mul(bytes, reifier.constant(call.getSubmitCount()));
    slmBytes = reifier.add(slmBytes, bytes);
    if (auto size = sizeValues.of(bytes); size && size->exact && size->value > largestSlmBytes) {
      largestSlmBytes = size->value;
      largestSlmBuffer = alloc;
    }
  }
  return local;
}

LogicalResult MemoryCapacityCheck::checkBuffers() {
  bool fits = true;
  DenseSet<MemorySpace> checked;
  for (TaskOp task : program.getOps<TaskOp>()) {
    std::string taskName = ("task @" + task.getSymName()).str();
    auto taskBytes = measure(task, taskName);
    if (failed(taskBytes))
      return failure();
    llvm::SmallDenseSet<MemorySpace, 2> covered;
    for (DispatchKernelOp call : collectOps<DispatchKernelOp>(task)) {
      std::string name = ("kernel @" + call.getKernel() + " dispatched by @" + task.getSymName()).str();
      auto footprints = measure(call, name);
      if (failed(footprints))
        return failure();
      for (auto [space, bytes] : *footprints) {
        covered.insert(space);
        fits &= succeeded(checkCapacity(call, name, space, bytes, taskBytes->lookup(space)));
      }
    }
    for (auto [space, bytes] : *taskBytes)
      if (covered.insert(space).second)
        fits &= succeeded(checkCapacity(task, taskName, space, bytes));
    checked.insert(covered.begin(), covered.end());
  }
  // Resident arguments consume capacity even without a local allocation or launch.
  for (MemorySpace space : llvm::make_first_range(slotBytes))
    if (space.isLocal() && !checked.contains(space))
      fits &= succeeded(checkCapacity(program, programName, space, reifier.constant(0)));
  fits &= succeeded(checkCapacity(program, programName, MemorySpace::slm, slmBytes));
  return success(fits);
}

LogicalResult MemoryCapacityCheck::run() {
  DenseMap<StringAttr, SmallVector<SlotRefOp, 2>> refs;
  program.walk([&](SlotRefOp ref) { refs[ref.getSlotAttr().getAttr()].push_back(ref); });
  for (SlotOp slot : program.getOps<SlotOp>()) {
    MemorySpace space = slot.getMemorySpace();
    if (space != MemorySpace::slm && !space.isLocal())
      continue;
    Value bytes = reifier.bytes(slot, refs[slot.getSymNameAttr()]);
    if (!bytes)
      return rejectUnexpressed(program, programName, memName(space), slot);
    accumulate(slotBytes, space, bytes);
    numSlmSlots += space == MemorySpace::slm;
  }

  slmBytes = reifier.constant(0);
  bool fits = succeeded(checkBuffers());
  reifier.simplify();
  return success(fits);
}

struct CheckMemoryCapacityPass : public epic::impl::CheckMemoryCapacityBase<CheckMemoryCapacityPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    bool fits = true;
    for (auto program : getOperation().getOps<ProgramOp>())
      fits &= succeeded(MemoryCapacityCheck(program, model).run());
    if (!fits)
      signalPassFailure();
  }
};

}
