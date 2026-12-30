// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "TaskGrouping.h"

#include "Analysis/BufferAccess.h"
#include "Analysis/DefUse.h"
#include "Analysis/WorkflowGraph.h"
#include "Transforms/TensorRewrites.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <deque>
#include <utility>

using namespace mlir;
using namespace mlir::epic;

using llvm::SmallBitVector;

namespace {

class TaskGroupBuilder {
public:
  explicit TaskGroupBuilder(Block &block);
  bool orderReads(ArrayRef<InPlaceWrite> parentWrites);
  TaskGrouping build(ComputeUnit controlUnit);

private:
  enum Role { marker, join, placed, split };

  struct Node {
    Operation *ir;
    llvm::SmallSetVector<Node *, 4> preds;
    Role role = join;
    ComputeUnit unit;
    SmallBitVector ancestors, descendants;
    unsigned taskRank = 0;
    int group = -1, firstReader = -1;

    bool opensTask() const { return role == placed || role == split; }
  };

  void classifyOps();
  void computeTaskDependencies();
  void mergeTasks(unsigned a, unsigned b);
  SmallVector<unsigned> mergeAndOrderTasks();
  void createGroups(TaskGrouping &result, ComputeUnit controlUnit);
  void assignGroups(ArrayRef<TaskGrouping::Group> groups);

  Block &block;
  std::deque<Node> nodes;
  DenseMap<Operation *, Node *> byOp;
  SmallVector<Node *> tasks, opOrder;
  SmallVector<InPlaceWrite> overwrites;
  Rematerialization remat;
};

Value copyTensor(OpBuilder &builder, Value value) {
  Location loc = value.getLoc();
  Value empty = emptyTensorLike(builder, loc, value);
  return linalg::CopyOp::create(builder, loc, value, empty).getResult(0);
}

void copyAliasedTensors(func::FuncOp fn, Operation &returnOp) {
  OpBuilder builder(&returnOp);
  DenseSet<Value> inResults, inObjects;
  for (OpOperand &operand : returnOp.getOpOperands()) {
    BlockArgument mutated = argWrittenByResult(fn, operand.getOperandNumber());
    Value value = skipMarkers(operand.get());
    if (!isa<RankedTensorType>(value.getType()) || (mutated && value == mutated))
      continue;
    DenseSet<Value> &seen = mutated ? inObjects : inResults;
    if (isa<BlockArgument>(value) || !seen.insert(value).second)
      operand.set(copyTensor(builder, operand.get()));
  }
}

SmallVector<InPlaceWrite> collectOverwrites(Block &block, ArrayRef<InPlaceWrite> parentWrites,
                                           const bufferization::AnalysisState &state) {
  SmallVector<InPlaceWrite> writes;
  auto follow = [&](Value object, Value result) {
    OpResult written;
    Value version = skipMarkers(result);
    while (version != object) {
      Operation *def = definingOpInBlock(version, &block);
      if (!def || isa<tensor::EmptyOp>(def) ||
          (written && llvm::is_contained(version.getUsers(), block.getTerminator())))
        break;
      OpOperand *tied = equivalentOperand(version, state);
      if (!tied || state.bufferizesToMemoryWrite(*tied)) {
        if (written)
          writes.push_back({object, version, written});
        written = cast<OpResult>(version);
      }
      if (!tied)
        break;
      version = skipMarkers(tied->get());
    }
    if (written)
      writes.push_back({object, object, written});
  };

  OperandRange results = block.getTerminator()->getOperands();
  if (auto fn = dyn_cast<func::FuncOp>(block.getParentOp())) {
    for (auto [idx, value] : llvm::enumerate(results))
      if (BlockArgument arg = argWrittenByResult(fn, idx))
        follow(arg, value);
  } else {
    for (const InPlaceWrite &write : parentWrites)
      if (write.writtenVersion.getOwner() == block.getParentOp())
        follow(write.overwrittenVersion, results[write.writtenVersion.getResultNumber()]);
  }
  return writes;
}

// Follow views of the old value until a write creates a new tensor version.
void visitBeforeOverwrite(const InPlaceWrite &write, const bufferization::AnalysisState &state,
                          function_ref<void(OpOperand &)> visit) {
  Operation *writer = write.writtenVersion.getOwner();
  llvm::SmallSetVector<Value, 4> aliases;
  aliases.insert(write.overwrittenVersion);
  for (size_t i = 0; i < aliases.size(); ++i)
    for (OpOperand &use : aliases[i].getUses()) {
      Operation *user = use.getOwner();
      if (writer->isAncestor(user))
        continue;
      visit(use);
      if (!isa<TensorType>(use.get().getType()) ||
          (isa<bufferization::BufferizableOpInterface>(user) && state.bufferizesToMemoryWrite(use)))
        continue;
      for (auto alias : state.getAliasingValues(use))
        aliases.insert(alias.value);
      if (auto loop = dyn_cast<scf::ForOp>(user))
        if (BlockArgument arg = loop.getTiedLoopRegionIterArg(&use))
          aliases.insert(arg);
    }
}

bool needsBranchTasks(Operation *op, ComputeUnit control) {
  if (!hasSeparateBranches(op))
    return false;
  for (Region &region : op->getRegions()) {
    if (region.empty())
      continue;
    for (Operation &member : region.front().without_terminator()) {
      std::optional<ComputeUnit> placement = placementOf(&member);
      if (placement && *placement != control && !isScalarOrShapeOp(&member))
        return true;
    }
  }
  return false;
}

}

bool TaskGroupBuilder::orderReads(ArrayRef<InPlaceWrite> parentWrites) {
  struct LateRead {
    OpOperand *use;
    Node *reader, *writer;
  };
  std::optional<LateRead> conflict;
  bufferization::BufferizationOptions options;
  bufferization::AnalysisState state(options);
  overwrites = collectOverwrites(block, parentWrites, state);
  // All read-before-write edges must be known before a reader and its producers can move.
  for (const InPlaceWrite &write : overwrites) {
    Node *writer = byOp.at(write.writtenVersion.getOwner());
    visitBeforeOverwrite(write, state, [&](OpOperand &use) {
      Operation *readerOp = block.findAncestorOpInBlock(*use.getOwner());
      if (!readerOp || (readerOp == block.getTerminator() && use.get().getParentBlock() == &block))
        return;
      Node *reader = byOp.lookup(readerOp);
      if (reader && readerOp->isBeforeInBlock(writer->ir))
        writer->preds.insert(reader);
      else if (!conflict)
        conflict = LateRead{&use, reader, writer};
    });
  }
  if (!conflict)
    return true;

  auto [use, reader, writer] = *conflict;
  SmallVector<Operation *> toMove;
  llvm::SmallPtrSet<Node *, 8> needed;
  if (reader) {
    needed.insert(reader);
    for (Node &node : llvm::reverse(nodes)) {
      if (&node == writer)
        break;
      if (needed.contains(&node)) {
        toMove.push_back(node.ir);
        needed.insert(node.preds.begin(), node.preds.end());
      }
    }
  }
  if (!reader || needed.contains(writer)) {
    OpBuilder builder(writer->ir);
    use->set(copyTensor(builder, use->get()));
  } else {
    for (Operation *op : llvm::reverse(toMove))
      op->moveBefore(writer->ir);
  }
  return false;
}

TaskGroupBuilder::TaskGroupBuilder(Block &block) : block(block) {
  struct AccessHistory {
    Node *writer = nullptr;
    SmallVector<Node *, 2> readers;
  };
  DenseMap<Value, AccessHistory> history;
  Node *lastEffect = nullptr;
  for (Operation &ir : block.without_terminator()) {
    Node &node = nodes.emplace_back(Node{&ir});
    byOp[&ir] = &node;
    llvm::SmallSetVector<Value, 8> reads;
    visitOperandsDefinedAbove(&ir, [&](OpOperand *use) {
      Value operand = use->get();
      if (!reads.insert(operand))
        return;
      if (Node *writer = history[operand].writer)
        node.preds.insert(writer);
      if (Operation *def = definingOpInBlock(operand, &block))
        node.preds.insert(byOp.at(def));
    });
    auto write = [&](Value value) {
      auto &access = history[value];
      node.preds.insert(access.readers.begin(), access.readers.end());
      access.readers.clear();
      access.writer = &node;
    };
    if (auto call = dyn_cast<CallExternalOp>(&ir)) {
      for (int64_t mutated : call.getExternOp().getMut())
        if (!call.resultOfOperand(mutated))
          write(call->getOperand(mutated));
    } else if (ir.getNumResults() == 0) {
      if (lastEffect)
        node.preds.insert(lastEffect);
      lastEffect = &node;
      llvm::for_each(reads, write);
      continue;
    }
    for (Value value : reads) {
      auto &access = history[value];
      if (access.writer != &node)
        access.readers.push_back(&node);
    }
  }
}

void TaskGroupBuilder::classifyOps() {
  // Visit inputs in operand order so that destination initializers stay next to their users.
  llvm::SmallPtrSet<Node *, 16> seen;
  auto visit = [&](auto &&self, Node *node) -> void {
    if (!seen.insert(node).second)
      return;
    for (Node *pred : node->preds)
      self(self, pred);
    opOrder.push_back(node);
    Operation *op = node->ir;
    if (isa<CondKeyOp, TieDimsOp>(op)) {
      node->role = marker;
    } else if (op->hasAttr(annot::kPlacement) && !isScalarOrShapeOp(op) && !remat.canClone(op)) {
      node->unit = *placementOf(op);
      node->role = needsBranchTasks(op, node->unit) ? split : placed;
      node->taskRank = tasks.size();
      tasks.push_back(node);
    }
  };
  for (Value value : block.getTerminator()->getOperands())
    if (Node *node = byOp.lookup(value.getDefiningOp()))
      visit(visit, node);
  for (Node &node : nodes)
    visit(visit, &node);
}

void TaskGroupBuilder::computeTaskDependencies() {
  // Bit positions follow the stable task order. Unplaced operations propagate
  // dependencies but never block a merge between two tasks.
  for (Node &op : nodes) {
    op.ancestors.resize(tasks.size());
    op.descendants.resize(tasks.size());
    for (Node *pred : op.preds) {
      op.ancestors |= pred->ancestors;
      if (pred->opensTask())
        op.ancestors.set(pred->taskRank);
    }
  }
  for (Node &op : llvm::reverse(nodes))
    for (Node *pred : op.preds) {
      pred->descendants |= op.descendants;
      if (op.opensTask())
        pred->descendants.set(op.taskRank);
    }
}

void TaskGroupBuilder::mergeTasks(unsigned a, unsigned b) {
  Node &into = *tasks[a], &from = *tasks[b];
  from.taskRank = a;
  into.ancestors |= from.ancestors;
  into.descendants |= from.descendants;
  into.ancestors.reset(a).reset(b);
  into.descendants.reset(a).reset(b);
  auto redirect = [&](SmallBitVector &row, const SmallBitVector &deps) {
    if (row.test(a) || row.test(b)) {
      row |= deps;
      row.reset(b).set(a);
    }
  };
  for (Node &node : nodes) {
    redirect(node.ancestors, into.ancestors);
    redirect(node.descendants, into.descendants);
  }
}

SmallVector<unsigned> TaskGroupBuilder::mergeAndOrderTasks() {
  SmallBitVector active(tasks.size(), true);
  // A path through any third task would become a cycle after contraction.
  for (bool changed = true; changed;) {
    changed = false;
    for (unsigned a : active.set_bits()) {
      const Node &producer = *tasks[a];
      if (producer.role != placed)
        continue;
      for (unsigned b : producer.descendants.set_bits()) {
        const Node &reader = *tasks[b];
        if (reader.role != placed || producer.unit != reader.unit ||
            producer.descendants.anyCommon(reader.ancestors))
          continue;
        auto [leader, other] = std::minmax(a, b);
        active.reset(other);
        mergeTasks(leader, other);
        changed = true;
        break;
      }
    }
  }
  SmallVector<unsigned> order;
  while (active.any()) {
    auto ready = llvm::find_if(active.set_bits(), [&](unsigned rank) {
      return !tasks[rank]->ancestors.anyCommon(active);
    });
    assert(ready != active.set_bits().end() && "merging tasks must preserve acyclicity");
    order.push_back(*ready);
    active.reset(*ready);
  }
  return order;
}

void TaskGroupBuilder::createGroups(TaskGrouping &result, ComputeUnit controlUnit) {
  auto order = mergeAndOrderTasks();
  SmallVector<SmallVector<Node *, 0>> copiesBefore(tasks.size());
  for (Node *copy : opOrder) {
    if (!isa<TransferOp>(copy->ir) || copy->ir->hasAttr(annot::kPlacement))
      continue;
    auto &readers = copy->descendants;
    auto first = llvm::find_if(order, [&](unsigned rank) { return readers.test(rank); });
    if (first == order.end() || copy->ancestors.test(*first))
      continue;
    const Node &task = *tasks[*first];
    readers.reset(*first);
    // A separate copy can overlap an unrelated input or feed an independent reader.
    if (task.role == placed &&
        (!task.ancestors.subsetOf(copy->ancestors) || !readers.subsetOf(task.descendants)))
      copiesBefore[*first].push_back(copy);
  }

  auto &groups = result.groups;
  for (unsigned rank : order) {
    for (Node *copy : copiesBefore[rank]) {
      copy->role = placed;
      copy->group = groups.size();
      groups.push_back({controlUnit});
    }
    Node &node = *tasks[rank];
    if (node.role == split)
      groups.push_back({controlUnit, {}, cast<scf::IfOp>(node.ir)});
    node.group = groups.size();
    groups.push_back({node.role == split ? controlUnit : node.unit});
  }
  // A merged task always points to an earlier rank, already assigned its final group.
  for (Node *node : tasks)
    node->group = tasks[node->taskRank]->group;
}

void TaskGroupBuilder::assignGroups(ArrayRef<TaskGrouping::Group> groups) {
  // Keep branch inputs and trailing results with their latest producer when possible.
  for (Node &node : nodes) {
    if (node.opensTask())
      continue;
    for (Node *pred : node.preds)
      if (pred->opensTask() || !remat.canClone(pred->ir))
        node.group = std::max(node.group, pred->group);
  }

  int last = groups.size() - 1;
  for (Node &node : llvm::reverse(nodes)) {
    int reader = node.firstReader;
    if (node.role == split)
      --node.group; // The branch reads before the split and produces results after it.
    else if (node.role == marker)
      node.group = reader;
    else if (node.role == join) {
      if (reader >= 0 && !groups[reader].splitAfter)
        node.group = reader;
      else if (node.group < 0)
        node.group = reader >= 0 ? reader : last;
    }
    if (node.group < 0)
      continue;
    for (Node *pred : node.preds)
      if (pred->firstReader < 0 || node.group < pred->firstReader)
        pred->firstReader = node.group;
  }
}

TaskGrouping TaskGroupBuilder::build(ComputeUnit controlUnit) {
  classifyOps();
  TaskGrouping result{{}, std::move(overwrites)};
  computeTaskDependencies();
  createGroups(result, controlUnit);
  if (result.groups.empty())
    result.groups.push_back({controlUnit});
  assignGroups(result.groups);
  for (const Node *node : opOrder)
    if (node->role == placed || node->role == join)
      result.groups[node->group].ops.push_back(node->ir);
  return result;
}

TaskGrouping mlir::epic::groupTasks(Block &block, ComputeUnit controlUnit, ArrayRef<InPlaceWrite> parentWrites) {
  if (auto fn = dyn_cast<func::FuncOp>(block.getParentOp()))
    copyAliasedTensors(fn, *block.getTerminator());
  for (;;) {
    TaskGroupBuilder builder(block);
    if (builder.orderReads(parentWrites))
      return builder.build(controlUnit);
  }
}
