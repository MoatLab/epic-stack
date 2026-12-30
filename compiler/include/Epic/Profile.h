// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_PROFILE_H
#define EPIC_PROFILE_H

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <map>
#include <string>

namespace mlir::epic {

struct Profile {
  std::string path = "<none>";
  std::map<std::string, int64_t> sizes;
  std::map<std::string, double> condProbs, selectionRates;

  static FailureOr<Profile> loadFile(StringRef path, function_ref<InFlightDiagnostic()> emitError);
};

}

#endif
