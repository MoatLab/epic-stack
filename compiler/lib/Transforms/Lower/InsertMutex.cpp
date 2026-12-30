// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Analysis/TaskGraph.h"
#include "Epic/CsdModel.h"
#include "Epic/EpicOps.h"

#include "Epic/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace epic {
#define GEN_PASS_DEF_INSERTMUTEX
#include "Epic/Passes.h.inc"
}
}

using namespace mlir;
using namespace mlir::epic;

namespace {

struct LockRange {
  llvm::SmallSetVector<SlotOp, 2> slots;
  Operation *first = nullptr;
  Operation *last = nullptr;
};

using Worklist = llvm::SetVector<std::pair<llvm::PointerUnion<Value, Operation *>, Operation *>>;

class LockInserter {
public:
  explicit LockInserter(ComputeUnit controlUnit) : controlUnit(controlUnit) {}
  void run(ProgramOp program);

private:
  void recordAccesses(Operation *op);
  Operation *taskBodyOp(Operation *op);
  Operation *firstObservingRead(Operation *write, SlotOp slot);
  void addWriters(Worklist &work, Operation *storage, Operation *reader,
                  Operation *reachedLoop, bool carries = true);
  void addControl(Worklist &work, Operation *op, Operation *reachedLoop);
  void addSrcs(Worklist &work, Value value, Operation *reachedLoop);
  bool isPreorderBefore(Operation *a, Operation *b) { return preorderIdx.lookup(a) < preorderIdx.lookup(b); }
  bool isBefore(Operation *a, Operation *b) { return isPreorderBefore(a, b) && !a->isAncestor(b); }
  void extend(LockRange &lockRange, Operation *first, Operation *last);
  void coverWaits(LockRange &lockRange);
  void moveEnds(LockRange &lockRange);
  void settle(LockRange &lockRange) {
    coverWaits(lockRange);
    moveEnds(lockRange);
  }
  bool endsBefore(const LockRange &a, const LockRange &b);
  bool independent(const LockRange &a, const LockRange &b);
  void addMerged(LockRange lockRange);
  LockRange declaredLockRange(ArrayRef<LockBeginOp> begins, LockEndOp end);

  SmallVector<SlotOp> mutableSlots;
  ComputeUnit controlUnit;
  std::optional<TaskGraph> graph;
  DenseMap<Operation *, unsigned> preorderIdx;
  SmallVector<AsyncTransferOpInterface> transfers;
  DenseMap<Operation *, llvm::SmallMapVector<Operation *, Access, 4>> accesses;
  DenseMap<Operation *, llvm::SmallSetVector<Operation *, 4>> readStorages;
  SmallVector<LockRange> lockRanges;
};

TaskOp taskOf(Operation *op) { return op->getParentOfType<TaskOp>(); }

bool isControlFlow(Operation *op) { return isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op); }

Operation *outerOf(Operation *loop, Operation *reachedLoop) {
  return !reachedLoop || loop->isAncestor(reachedLoop) ? loop : reachedLoop;
}

void LockInserter::recordAccesses(Operation *op) {
  Operation *storage;
  if (auto ref = dyn_cast<SlotRefOp>(op))
    storage = ref.getSlotOp();
  else if (isa<memref::AllocOp>(op))
    storage = op;
  else
    return;
  for (OpOperand *use : aliasUses(op->getResult(0))) {
    Operation *user = use->getOwner();
    if (user->hasTrait<OpTrait::IsTerminator>() || isControlFlow(user))
      continue;
    Access access = accessOf(*use);
    if (!access.reads && !access.writes)
      continue;
    Operation *bodyOp = taskBodyOp(user);
    accesses[storage][bodyOp] |= access;
    if (access.reads)
      readStorages[bodyOp].insert(storage);
  }
}

Operation *LockInserter::taskBodyOp(Operation *op) {
  TaskOp task = taskOf(op);
  if (task.getComputeUnit() != controlUnit)
    return task.getBody()->findAncestorOpInBlock(*op);
  for (Operation *parent = op->getParentOp(); parent != task; parent = parent->getParentOp())
    if (!isControlFlow(parent))
      op = parent;
  return op;
}

Operation *LockInserter::firstObservingRead(Operation *write, SlotOp slot) {
  Worklist work;
  Operation *first = write;
  auto traceInputs = [&](Operation *op, Operation *reachedLoop) {
    ArrayRef<Operation *> reads;
    if (auto it = readStorages.find(op); it != readStorages.end())
      reads = it->second.getArrayRef();
    for (Operation *storage : reads) {
      addWriters(work, storage, op, reachedLoop, storage != slot);
      if (storage != slot)
        continue;
      Operation *read = op;
      if (reachedLoop && reachedLoop->isAncestor(op))
        read = reachedLoop;
      if (isPreorderBefore(read, first))
        first = read;
    }
    visitOperandsDefinedAbove(op, [&](OpOperand *use) { work.insert({use->get(), reachedLoop}); });
    addControl(work, op, reachedLoop);
  };
  traceInputs(write, nullptr);
  for (size_t i = 0; i < work.size(); ++i) {
    auto [item, reachedLoop] = work[i];
    if (Value value = dyn_cast<Value>(item)) {
      addSrcs(work, value, reachedLoop);
      continue;
    }
    Operation *producer = cast<Operation *>(item);
    // A previous call that updated this object has its own critical section.
    if (isa<CallExternalOp>(producer) && accesses[slot].lookup(producer).writes)
      continue;
    traceInputs(producer, reachedLoop);
  }
  return first;
}

void LockInserter::addWriters(Worklist &work, Operation *storage, Operation *reader, Operation *reachedLoop,
                              bool carries) {
  auto it = accesses.find(storage);
  if (it == accesses.end())
    return;
  for (auto [writer, access] : it->second) {
    if (!access.writes)
      continue;
    if (isBefore(writer, reader))
      work.insert({writer, reachedLoop});
    if (!carries)
      continue;
    for (auto loop = reader->getParentOfType<LoopLikeOpInterface>(); loop;
         loop = loop->getParentOfType<LoopLikeOpInterface>()) {
      if (loop->isAncestor(writer) && !loop->isAncestor(storage))
        work.insert({writer, outerOf(loop, reachedLoop)});
    }
  }
}

void LockInserter::addControl(Worklist &work, Operation *op, Operation *reachedLoop) {
  for (; !isa<TaskOp>(op); op = op->getParentOp()) {
    if (auto loop = dyn_cast<scf::WhileOp>(op))
      work.insert({loop.getConditionOp().getCondition(), outerOf(loop, reachedLoop)});
    else if (isControlFlow(op))
      for (Value operand : op->getOperands())
        work.insert({operand, reachedLoop});
  }
  if (SlotOp guard = cast<TaskOp>(op).getCondSlotOp())
    addWriters(work, guard, op, reachedLoop);
}

void LockInserter::addSrcs(Worklist &work, Value value, Operation *reachedLoop) {
  bool arg = isa<BlockArgument>(value);
  Operation *owner = arg ? value.getParentBlock()->getParentOp() : value.getDefiningOp();
  if (!isControlFlow(owner)) {
    work.insert({taskBodyOp(owner), reachedLoop});
    return;
  }
  RegionBranchInverseSuccessorMapping predecessors;
  cast<RegionBranchOpInterface>(owner).getSuccessorInputOperandMapping(predecessors);
  for (OpOperand *operand : predecessors[value]) {
    Value src = operand->get();
    Operation *enclosing = reachedLoop;
    if (arg && definedWithin(src, owner))
      enclosing = outerOf(owner, reachedLoop);
    work.insert({src, enclosing});
  }
  addControl(work, owner, reachedLoop);
}

void LockInserter::extend(LockRange &lockRange, Operation *first, Operation *last) {
  if (!lockRange.first || isPreorderBefore(first, lockRange.first))
    lockRange.first = first;
  if (!lockRange.last || isPreorderBefore(lockRange.last, last))
    lockRange.last = last;
}

void LockInserter::coverWaits(LockRange &lockRange) {
  for (auto issue : transfers) {
    if (isPreorderBefore(issue, lockRange.first))
      continue;
    if (isBefore(lockRange.last, issue))
      break;
    for (Operation *wait : issue.getToken().getUsers())
      if (isPreorderBefore(lockRange.last, wait))
        lockRange.last = wait;
  }
}

void LockInserter::moveEnds(LockRange &lockRange) {
  TaskOp from = taskOf(lockRange.first), to = taskOf(lockRange.last);
  bool isSingleTaskRange = from == to;
  Region *shared = lockRange.first->getParentRegion();
  while (isSingleTaskRange && !shared->findAncestorOpInRegion(*lockRange.last))
    shared = shared->getParentRegion();
  Region *firstRegion = isSingleTaskRange ? shared : &from.getRegion();
  Region *lastRegion = isSingleTaskRange ? shared : &to.getRegion();
  lockRange.first = firstRegion->findAncestorOpInRegion(*lockRange.first);
  lockRange.last = lastRegion->findAncestorOpInRegion(*lockRange.last);
  if (from.hasSameGuard(to))
    return;
  while (from.getCondSlotAttr()) {
    from = cast<TaskOp>(from->getPrevNode());
    lockRange.first = from.getBody()->getTerminator();
  }
  while (to.getCondSlotAttr()) {
    to = cast<TaskOp>(to->getNextNode());
    lockRange.last = &to.getBody()->front();
  }
}

bool LockInserter::endsBefore(const LockRange &a, const LockRange &b) {
  if (!isBefore(a.last, b.first))
    return false;
  TaskOp from = taskOf(a.last), to = taskOf(b.first);
  if (from == to)
    return true;
  if (!graph)
    graph = deriveTaskGraph(from->getParentOfType<ProgramOp>());
  return graph->reaches(from, to);
}

bool LockInserter::independent(const LockRange &a, const LockRange &b) {
  TaskOp taskA = taskOf(a.first), taskB = taskOf(b.first);
  bool inSeparateTasks = taskA != taskB && taskA == taskOf(a.last) && taskB == taskOf(b.last);
  return inSeparateTasks || endsBefore(a, b) || endsBefore(b, a);
}

void LockInserter::addMerged(LockRange lockRange) {
  settle(lockRange);
  for (auto other = lockRanges.begin(); other != lockRanges.end();) {
    if (independent(lockRange, *other)) {
      ++other;
      continue;
    }
    lockRange.slots.insert_range(other->slots);
    extend(lockRange, other->first, other->last);
    settle(lockRange);
    lockRanges.erase(other);
    other = lockRanges.begin();
  }
  lockRanges.push_back(lockRange);
}

Operation *outermostLoopOf(Operation *access, LockEndOp end) {
  for (auto loop = access->getParentOfType<LoopLikeOpInterface>(); loop && !loop->isAncestor(end);
       loop = loop->getParentOfType<LoopLikeOpInterface>())
    access = loop;
  return access;
}

LockRange LockInserter::declaredLockRange(ArrayRef<LockBeginOp> begins, LockEndOp end) {
  LockRange lockRange;
  for (LockBeginOp begin : begins)
    for (SlotOp slot : mutableSlots)
      if (slot.isArgument() && slot.getIndex() == begin.getObject())
        lockRange.slots.insert(slot);
  for (SlotOp slot : lockRange.slots)
    for (Operation *user : llvm::make_first_range(accesses[slot])) {
      if (isBefore(user, begins.front()) || isBefore(end, user))
        continue;
      Operation *access = outermostLoopOf(user, end);
      extend(lockRange, access, access);
    }
  return lockRange;
}

void LockInserter::run(ProgramOp program) {
  for (SlotOp slot : program.getOps<SlotOp>())
    if (slot.isMutable())
      mutableSlots.push_back(slot);
  SmallVector<Operation *> markers;
  program.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<LockBeginOp, LockEndOp>(op))
      markers.push_back(op);
    if (mutableSlots.empty())
      return;
    preorderIdx.try_emplace(op, preorderIdx.size());
    if (auto issue = dyn_cast<AsyncTransferOpInterface>(op))
      transfers.push_back(issue);
    recordAccesses(op);
  });

  SmallVector<LockRange> declaredRanges;
  DenseMap<int64_t, SmallVector<LockBeginOp>> openBegins;
  for (Operation *marker : markers) {
    if (auto begin = dyn_cast<LockBeginOp>(marker)) {
      openBegins[begin.getBlock()].push_back(begin);
      continue;
    }
    auto end = cast<LockEndOp>(marker);
    auto &begins = openBegins[end.getBlock()];
    declaredRanges.push_back(declaredLockRange(begins, end));
    begins.clear();
  }
  for (Operation *marker : markers)
    marker->erase();

  for (SlotOp slot : mutableSlots)
    for (auto [writer, access] : accesses[slot])
      if (access.writes || isa<CallExternalOp>(writer)) {
        LockRange lockRange{{}, firstObservingRead(writer, slot), writer};
        lockRange.slots.insert(slot);
        addMerged(lockRange);
      }
  for (const LockRange &lockRange : declaredRanges)
    if (lockRange.first)
      addMerged(lockRange);
  for (const LockRange &lockRange : lockRanges) {
    OpBuilder builder(lockRange.first);
    ArrayAttr slotNames = builder.getArrayAttr(llvm::map_to_vector(
        lockRange.slots, [](SlotOp slot) -> Attribute { return FlatSymbolRefAttr::get(slot); }));
    LockOp::create(builder, lockRange.first->getLoc(), slotNames);
    if (lockRange.last->hasTrait<OpTrait::IsTerminator>())
      builder.setInsertionPoint(lockRange.last);
    else
      builder.setInsertionPointAfter(lockRange.last);
    UnlockOp::create(builder, lockRange.last->getLoc(), slotNames);
  }
}

struct InsertMutexPass : public epic::impl::InsertMutexBase<InsertMutexPass> {
  void runOnOperation() override {
    const CsdModel &model = csdModel(&getContext());
    for (auto program : getOperation().getOps<ProgramOp>())
      LockInserter(model.controlUnit()).run(program);
  }
};

}
