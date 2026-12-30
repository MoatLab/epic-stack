// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TaskBuffers.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::epic;

static bool isMetadataUse(Operation *user) { return isa<memref::DimOp, WorkerSegmentOp>(user); }

static bool touchesElemData(Operation *user, Value buffer) {
  return !isMetadataUse(user) && !viewResultOf(user, buffer);
}

static bool overwritesBuffer(OpOperand &use, Value buffer) {
  if (stripCastsAndTies(use.get()) != buffer)
    return false;
  Operation *op = use.getOwner();
  if (auto store = dyn_cast<memref::StoreOp>(op)) {
    auto type = store.getMemRefType();
    if (!type.hasStaticShape() || type.getNumElements() != 1)
      return false;
  }
  return alwaysExecutesIn(op, buffer.getParentBlock());
}

// Compare uses at their common block, including accesses in nested loops.
static bool before(Operation *a, Operation *b) {
  for (Operation *op = a; op->getBlock(); op = op->getParentOp())
    if (Operation *peer = op->getBlock()->findAncestorOpInBlock(*b))
      return op == peer ? a->isProperAncestor(b) : op->isBeforeInBlock(peer);
  return false;
}

// A partial write needs the old contents unless a complete write runs before every read.
static Access promotionCopies(ArrayRef<Value> aliases) {
  Value buffer = aliases.front();
  Operation *first = nullptr;
  bool readFirst = false, written = false, escapes = false;
  for (Value alias : aliases) {
    escapes |= !buffer.getParentRegion()->isAncestor(alias.getParentRegion());
    for (OpOperand &use : alias.getUses()) {
      Operation *op = use.getOwner();
      if (!touchesElemData(op, alias))
        continue;
      auto [read, write] = accessOf(use);
      written |= write;
      if (!read && (!write || !overwritesBuffer(use, buffer)))
        continue;
      if (!first || before(op, first)) {
        first = op;
        readFirst = read;
      } else if (op == first) {
        readFirst |= read;
      }
    }
  }
  return {escapes || (first ? readFirst : written), written};
}

static void setMemorySpace(ArrayRef<Value> aliases, MemorySpaceAttr space) {
  for (Value alias : aliases)
    alias.setType(MemRefType::Builder(cast<MemRefType>(alias.getType())).setMemorySpace(space));
}

void mlir::epic::propagateMemSpace(Value buffer, MemorySpaceAttr space) {
  if (!space)
    space = cast<MemorySpaceAttr>(cast<MemRefType>(buffer.getType()).getMemorySpace());
  setMemorySpace(aliasClosure(buffer), space);
}

static bool needsPromotion(Value buffer, MemorySpace local) {
  auto space = memSpaceOf(buffer.getType());
  return space && *space != local && *space != MemorySpace::flash;
}

Value mlir::epic::allocPromotedView(OpBuilder &builder, Location loc, Value model, MemorySpace space) {
  auto modelType = cast<MemRefType>(model.getType());
  MemRefType promotedType = memRefIn(modelType.getShape(), modelType.getElementType(), space);

  return memref::AllocOp::create(builder, loc, promotedType, dynamicDimValues(builder, loc, model));
}

Type mlir::epic::withSpaceOf(Type type, Value like) {
  return MemRefType::Builder(cast<MemRefType>(type))
      .setMemorySpace(cast<MemRefType>(like.getType()).getMemorySpace());
}

static void promoteUses(OpBuilder &builder, Location loc, Value buffer, ArrayRef<OpOperand *> uses,
                        MemorySpace space, OpBuilder::InsertPoint copyOutAt) {
  Value promoted = allocPromotedView(builder, loc, buffer, space);
  Value adapted;
  for (OpOperand *use : uses) {
    if (!isa<RegionBranchOpInterface, RegionBranchTerminatorOpInterface, SelectLikeOpInterface>(use->getOwner())) {
      use->set(promoted);
      continue;
    }
    if (!adapted)
      adapted = memref::CastOp::create(builder, loc, withSpaceOf(buffer.getType(), promoted), promoted);
    use->set(adapted);
  }
  auto aliases = aliasClosure(promoted);
  setMemorySpace(aliases, MemorySpaceAttr::get(builder.getContext(), space));
  auto [copyIn, writeBack] = promotionCopies(aliases);
  if (copyIn)
    memref::CopyOp::create(builder, loc, buffer, promoted);
  if (writeBack) {
    OpBuilder::InsertionGuard guard(builder);
    builder.restoreInsertionPoint(copyOutAt);
    memref::CopyOp::create(builder, loc, promoted, buffer);
  }
}

static void promoteWorkerViews(scf::ForallOp root, MemorySpace local) {
  SetVector<Value> computed;
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == root || isa<DmaStartOp>(op))
      return;
    if (auto copy = dyn_cast<memref::CopyOp>(op);
        copy && isDmaTransfer(copy.getSource().getType(), copy.getTarget().getType()))
      return;
    for (Value operand : op->getOperands())
      if (needsPromotion(operand, local) && touchesElemData(op, operand))
        computed.insert(operand);
  });

  // A promoted parent also supplies its subviews and loop-carried aliases.
  auto needsCopy = [&](Value view) {
    while (Operation *def = view.getDefiningOp()) {
      if (!root->isProperAncestor(def))
        break;
      view = viewSrc(def);
      if (!view)
        break;
      if (computed.contains(view))
        return false;
    }
    return true;
  };
  OpBuilder builder(root.getContext());
  for (Value view : computed) {
    if (!needsPromotion(view, local) || !needsCopy(view))
      continue;
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : view.getUses())
      if (root->isProperAncestor(use.getOwner()) && !isMetadataUse(use.getOwner()))
        uses.push_back(&use);
    Block *block = view.getParentBlock();
    if (!root->isAncestor(block->getParentOp()))
      block = root.getBody();
    if (Operation *def = definingOpInBlock(view, block))
      builder.setInsertionPointAfter(def);
    else
      builder.setInsertionPointToStart(block);
    promoteUses(builder, root.getLoc(), view, uses, local,
                OpBuilder::InsertPoint(block, block->getTerminator()->getIterator()));
  }
}

static std::pair<Operation *, Operation *> copyBounds(Operation *dispatch, Value buffer) {
  Operation *outer = outermostInvariantLoop(dispatch, buffer);
  if (!outer)
    return {dispatch, dispatch};

  // A competing write limits both copies. A reader only limits writeback.
  Operation *copyIn = outer, *copyOut = outer;
  auto constrain = [&](Operation *user, Access access) {
    if ((!access.reads && !access.writes) || !outer->isAncestor(user))
      return;
    Operation *limit = dispatch;
    while (!limit->getParentOp()->isAncestor(user))
      limit = limit->getParentOp();
    if (access.writes && copyIn->isAncestor(user))
      copyIn = limit;
    if (copyOut->isAncestor(user))
      copyOut = limit;
  };
  auto visit = [&](Value source) {
    for (OpOperand *use : aliasUses(source))
      if (!dispatch->isAncestor(use->getOwner()))
        constrain(use->getOwner(), accessOf(*use));
  };

  Value root = viewRoot(buffer);
  if (root.getDefiningOp<memref::AllocOp>()) {
    visit(root);
  } else {
    auto ref = root.getDefiningOp<SlotRefOp>();
    auto task = ref ? ref->getParentOfType<TaskOp>() : TaskOp();
    if (!task)
      return {dispatch, dispatch};
    SymbolTable::UseRange users = *SymbolTable::getSymbolUses(ref.getSlotAttr().getAttr(), task);
    for (const auto &use : users)
      if (auto other = dyn_cast<SlotRefOp>(use.getUser()))
        visit(other.getResult());
      else
        constrain(use.getUser(), {true, true});
  }
  return {copyIn, copyOut};
}

static void promoteForDispatch(Operation *root, MemorySpace space) {
  auto call = dyn_cast<CallKernelOp>(root);
  llvm::MapVector<Value, SmallVector<OpOperand *>> buffers;
  visitOperandsDefinedAbove(root, [&](OpOperand *use) {
    if (isa<MemRefType>(use->get().getType()))
      buffers[use->get()].push_back(use);
  });
  for (auto &[buffer, uses] : buffers) {
    bool promote = needsPromotion(buffer, space) ||
                   (call && contiguousTrailingDims(buffer) < cast<MemRefType>(buffer.getType()).getRank());
    bool shared = call && call.isDpsInput(uses.front()) && call.isDpsInit(uses.back());
    if (!promote && !shared)
      continue;
    if (!shared && buffer.getDefiningOp<memref::AllocOp>() &&
        llvm::all_of(buffer.getUsers(), [&](Operation *user) {
          return root->isAncestor(user) || isa<CallKernelOp>(user) || isMetadataUse(user);
        })) {
      propagateMemSpace(buffer, MemorySpaceAttr::get(root->getContext(), space));
      continue;
    }

    // A loop-carried input must see the previous invocation's output.
    auto [before, after] = shared ? std::pair{root, root} : copyBounds(root, buffer);
    OpBuilder builder(before);
    OpBuilder::InsertPoint writeBack(after->getBlock(), std::next(after->getIterator()));
    ArrayRef<OpOperand *> group(uses);
    if (shared) {
      auto inputs = group.take_while([&](OpOperand *use) { return call.isDpsInput(use); });
      if (promote)
        promoteUses(builder, root->getLoc(), buffer, inputs, space, writeBack);
      group = group.drop_front(inputs.size());
    }
    promoteUses(builder, root->getLoc(), buffer, group, space, writeBack);
  }
}

void mlir::epic::promoteKernelBuffers(TaskOp task) {
  const CsdModel &model = csdModel(task.getContext());
  ComputeUnit unit = task.getComputeUnit();
  MemorySpace space = unitSpace(model, task.getContext(), unit);
  for (scf::ForallOp workers : collectOps<scf::ForallOp>(task)) {
    if (!isWorkerScope(workers))
      continue;
    promoteWorkerViews(workers, space);
    if (!model.kernelCopiesBuffers(unit))
      promoteForDispatch(workers, space);
  }
  for (CallKernelOp call : collectOps<CallKernelOp>(task))
    promoteForDispatch(call, space);

  // Promotion can turn local copies into DMA transfers or vice versa.
  task.walk([](Operation *op) {
    if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      Value from = copy.getSource(), to = copy.getTarget();
      if (memSpaceOf(from.getType()) == memSpaceOf(to.getType()))
        return;
      OpBuilder builder(copy);
      createCopy(builder, copy.getLoc(), from, to);
      copy.erase();
    } else if (auto wait = dyn_cast<DmaWaitOp>(op)) {
      auto dma = wait.getToken().getDefiningOp<DmaStartOp>();
      if (!dma || !dma->hasOneUse() || dma->getNextNode() != wait ||
          memSpaceOf(dma.getSource().getType()) != memSpaceOf(dma.getDest().getType()))
        return;
      OpBuilder builder(dma);
      memref::CopyOp::create(builder, dma.getLoc(), dma.getSource(), dma.getDest());
      wait.erase();
      dma.erase();
    }
  });
}
