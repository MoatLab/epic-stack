// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Analysis/TaskGraph.h"

using namespace mlir;
using namespace mlir::epic;
using llvm::SmallBitVector;

void TaskGraph::visit(int64_t i) {
  SmallBitVector &all = ancestors[i];
  if (all.test(i))
    return;
  // Preserve the direct edges for joins before closing the row over its predecessors.
  auto &direct = predecessors.begin()[i].second;
  llvm::append_range(direct, all.set_bits());
  all.set(i);
  for (int64_t pred : direct) {
    visit(pred);
    all |= ancestors[pred];
  }
  topologicalOrder.push_back(i);
}

TaskOp TaskGraph::releaseTask(const SmallBitVector &users) const {
  for (int64_t user : users.set_bits())
    if (!task(user).getCondSlotAttr() && users.subsetOf(ancestors[user]))
      return task(user);
  return exit;
}

TaskGraph mlir::epic::deriveTaskGraph(ProgramOp program) {
  SymbolTableCollection symbols;
  return deriveTaskGraph(program, SymbolUserMap(symbols, program));
}

TaskGraph mlir::epic::deriveTaskGraph(ProgramOp program, const SymbolUserMap &slotUsers) {
  TaskGraph graph;
  SmallVector<std::pair<SlotOp, SmallBitVector>> allocated;
  for (TaskOp task : program.getOps<TaskOp>()) {
    if (task.getEntry())
      graph.entry = task;
    if (task.getExit())
      graph.exit = task;
    graph.predecessors.try_emplace(task);
  }
  unsigned count = graph.predecessors.size();
  SmallBitVector afterEntry(count);
  if (graph.entry)
    afterEntry.set(graph.index(graph.entry));
  SmallVector<SmallBitVector> dependencies(count, afterEntry);
  for (SlotOp slot : program.getOps<SlotOp>()) {
    if (slot.isArgument() && !slot.isMutable())
      continue;
    SmallBitVector users(count), producers(count);
    SmallBitVector accessors(slot.isMutable() ? count : 0);
    for (Operation *user : slotUsers.getUsers(slot)) {
      if (isa<FlashTransferOpInterface, CondPageSelectedOp, SlotOp>(user))
        continue;
      auto task = dyn_cast<TaskOp>(user);
      if (!task)
        task = user->getParentOfType<TaskOp>();
      int64_t owner = graph.index(task);
      users.set(owner);
      if (isa<SlotAllocOp>(user))
        producers.set(owner);
      else if (!accessors.empty() && isa<SlotRefOp, LockOp, UnlockOp>(user))
        accessors.set(owner);
    }
    for (unsigned user : users.set_bits())
      if (!producers.test(user))
        dependencies[user] |= producers;
    int previous = -1;
    for (unsigned task : accessors.set_bits()) {
      if (previous >= 0)
        dependencies[task].set(previous);
      previous = task;
    }
    if (!slot.getRole() && producers.any())
      allocated.emplace_back(slot, std::move(users));
  }

  if (graph.exit)
    dependencies[graph.index(graph.exit)].set();
  for (auto [i, row] : llvm::enumerate(dependencies))
    row.reset(i);
  graph.ancestors = std::move(dependencies);
  for (unsigned i = 0; i < count; ++i)
    graph.visit(i);
  for (auto &[slot, users] : allocated)
    graph.releases[graph.releaseTask(users)].push_back(slot);
  return graph;
}
