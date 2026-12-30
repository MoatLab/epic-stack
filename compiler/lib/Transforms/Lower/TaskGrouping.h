// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_LOWER_TASKGROUPING_H
#define EPIC_LIB_TRANSFORMS_LOWER_TASKGROUPING_H

#include "Epic/EpicOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir {
namespace epic {

struct InPlaceWrite {
  Value object, overwrittenVersion;
  OpResult writtenVersion;

  bool overwritesDistinctVersion() const {
    return overwrittenVersion != object && overwrittenVersion.getType() == object.getType();
  }
};

struct TaskGrouping {
  struct Group {
    ComputeUnit unit;
    SmallVector<Operation *, 4> ops;
    scf::IfOp splitAfter;
  };
  SmallVector<Group, 0> groups;
  SmallVector<InPlaceWrite> overwrites;
};

TaskGrouping groupTasks(Block &block, ComputeUnit controlUnit, ArrayRef<InPlaceWrite> parentWrites);

}
}

#endif
