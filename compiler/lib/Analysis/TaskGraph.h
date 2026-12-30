// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_ANALYSIS_TASKGRAPH_H
#define EPIC_LIB_ANALYSIS_TASKGRAPH_H

#include "Epic/EpicOps.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace epic {

struct TaskGraph {
  llvm::MapVector<TaskOp, SmallVector<int64_t, 4>> predecessors;
  SmallVector<int64_t> topologicalOrder;
  TaskOp entry, exit;
  DenseMap<TaskOp, SmallVector<SlotOp, 2>> releases;

  TaskOp task(int64_t i) const { return predecessors.getArrayRef()[i].first; }
  int64_t index(TaskOp op) const {
    auto it = predecessors.find(op);
    assert(it != predecessors.end());
    return it - predecessors.begin();
  }

  // A task reaches itself, including when it has no predecessors.
  bool reaches(TaskOp from, TaskOp to) const { return ancestors[index(to)].test(index(from)); }

private:
  friend TaskGraph deriveTaskGraph(ProgramOp program, const SymbolUserMap &users);
  void visit(int64_t i);
  TaskOp releaseTask(const llvm::SmallBitVector &users) const;
  SmallVector<llvm::SmallBitVector> ancestors;
};

TaskGraph deriveTaskGraph(ProgramOp program, const SymbolUserMap &users);
TaskGraph deriveTaskGraph(ProgramOp program);

}
}

#endif
