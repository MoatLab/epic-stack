// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_SEARCH_PLACEMENTSPACE_H
#define EPIC_LIB_TRANSFORMS_SEARCH_PLACEMENTSPACE_H

#include "Analysis/UnitEligibility.h"

#include "Epic/CsdModel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace epic {

struct PlacementNode {
  Operation *op;
  ComputeUnitList units;
  bool canFollow = false;

  bool allows(ComputeUnit unit) const { return llvm::is_contained(units, unit); }

  ComputeUnitList branchControlUnits;
  bool placesIndependently(const PlacementNode &member) const {
    return !branchControlUnits.empty() && !member.canFollow;
  }

  SmallVector<unsigned, 0> branchChoices;
  SmallVector<Operation *, 0> followers;
};

struct PlacementSpace {
  const CsdModel &model;
  SmallVector<PlacementNode, 0> nodes;
  unsigned numRoots = 0;
  DenseSet<Operation *> flashOps;
  SmallVector<ComputeUnit> seed;
  DenseMap<int64_t, unsigned> indices{};

  ArrayRef<PlacementNode> roots() const { return ArrayRef(nodes).take_front(numRoots); }

  void write(ArrayRef<ComputeUnit> placements, const IRMapping &opMap = IRMapping()) const;
};

FailureOr<PlacementSpace> buildPlacementSpace(const UnitEligibility &analysis);

}
}

#endif
