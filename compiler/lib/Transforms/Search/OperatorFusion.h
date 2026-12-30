// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_SEARCH_OPERATORFUSION_H
#define EPIC_LIB_TRANSFORMS_SEARCH_OPERATORFUSION_H

#include "Analysis/UnitEligibility.h"
#include "Analysis/WorkflowGraph.h"
#include "llvm/ADT/MapVector.h"

#include <map>
#include <utility>

namespace mlir::epic {

using FusionEdge = std::pair<NodePair, bool>;
using FusionSites = llvm::MapVector<FusionEdge, OpOperand *, std::map<FusionEdge, unsigned>>;

void collectFusionSites(const UnitEligibility &analysis, FusionSites &sites);
SmallVector<FusionEdge> seedFusionEdges(const FusionSites &sites, const CsdModel &model,
                                        const DenseSet<Operation *> &flashOps);
OwningOpRef<ModuleOp> fusedClone(ModuleOp module, OpOperand *site, bool recompute);

}

#endif
