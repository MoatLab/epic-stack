// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/Profile.h"
#include "ConfigJson.h"

#include "llvm/Support/Format.h"

using namespace mlir;
using namespace mlir::epic;

FailureOr<Profile> Profile::loadFile(StringRef path, function_ref<InFlightDiagnostic()> emitError) {
  auto error = [&](StringRef what) { return emitError() << "cost model profile '" << path << "' " << what; };
  auto checkFraction = [&](double value, const Twine &entry, StringRef what) -> LogicalResult {
    if (value >= 0.0 && value <= 1.0)
      return success();
    std::string shown;
    llvm::raw_string_ostream(shown) << llvm::format("%g", value);
    return error("gives ") << entry << " the " << what << " " << shown << ", which is outside [0, 1]";
  };

  Profile profile;
  auto read = [&](JsonObject &object) {
    return object.map("bindings", profile.sizes) && object.mapOptional("cond_probs", profile.condProbs) &&
           object.mapOptional("selection_rates", profile.selectionRates);
  };
  if (auto err = readJsonFile(path, read))
    return error(llvm::toString(std::move(err)));
  profile.path = path.str();
  for (auto &[name, size] : profile.sizes) {
    if (size < 0)
      return error("binds '") << name << "' to size " << size << ", which is below 0";
  }
  for (auto &[key, probability] : profile.condProbs) {
    if (failed(checkFraction(probability, "conditional '" + key + "'", "probability")))
      return failure();
  }
  for (auto &[name, rate] : profile.selectionRates) {
    if (failed(checkFraction(rate, "'" + name + "'", "selection rate")))
      return failure();
  }
  return profile;
}
