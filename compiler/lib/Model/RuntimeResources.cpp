// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/CsdModel.h"
#include "epic_timing.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::epic;
namespace json = llvm::json;

static StringRef resourceKindName(int32_t kind) {
  switch (kind) {
#define EPIC_RESOURCE(CONSTANT, name)                                          \
  case EPIC_RESOURCE_##CONSTANT:                                               \
    return #name;
#include "epic_resources.def"
  }
  llvm_unreachable("a kind outside epic_resources.def");
}

static EpicResource makeRow(EpicResourceKind kind, int32_t rows = 1) {
  EpicResource row{};
  row.kind = kind;
  row.rows = rows;
  row.servers = 1;
  return row;
}

static void writeRow(json::OStream &out, const EpicResource &row,
                     std::optional<StringRef> unitKind = std::nullopt) {
  out.object([&] {
    out.attribute("kind", resourceKindName(row.kind));
    out.attribute("unit", json::toJSON(unitKind));
#define EPIC_RESOURCE_FIELD(type, name) out.attribute(#name, row.name);
#include "epic_resources.def"
  });
}

static void writeMachineResources(json::OStream &out, const CsdModel &model) {
  const Flash &storage = model.flash();
  auto dies = makeRow(EPIC_RESOURCE_DIES, storage.channels);
  dies.servers = storage.diesPerChannel;
  dies.queue = EPIC_FLASH_DIE_PAGES;
  dies.fixed = storage.readLatency;
  writeRow(out, dies);
  auto bus = makeRow(EPIC_RESOURCE_BUS, storage.channels);
  bus.rate = storage.bandwidthPerChannel;
  bus.fixed = storage.commandOverhead;
  writeRow(out, bus);
  auto link = makeRow(EPIC_RESOURCE_HOST_LINK);
  link.rate = model.linkBandwidth();
  writeRow(out, link);
  auto slm = makeRow(EPIC_RESOURCE_SLM_PORT);
  slm.rate = model.slmBandwidth();
  slm.capacity = model.slmCapacity();
  writeRow(out, slm);
  auto queue = makeRow(EPIC_RESOURCE_FTL_QUEUE);
  queue.servers = storage.ftlQueueDepth;
  queue.fixed = storage.ftlReadOverhead;
  writeRow(out, queue);
}

static void writeUnitResources(json::OStream &out, const ComputeUnitSpec &spec) {
  auto core = makeRow(EPIC_RESOURCE_CORE, spec.numCores);
  core.fixed = spec.launchOverhead;
  writeRow(out, core, spec.kindName());
  if (!spec.local)
    return;
  auto local = makeRow(EPIC_RESOURCE_LOCAL_MEMORY, spec.numCores);
  local.rate = spec.local->bandwidth;
  local.capacity = spec.local->capacity;
  writeRow(out, local, spec.kindName());
  auto engine = makeRow(EPIC_RESOURCE_TRANSFER_ENGINE, spec.numCores);
  engine.queue = EPIC_DMA_DESCRIPTORS - engine.servers;
  engine.fixed = spec.local->dmaOverhead;
  writeRow(out, engine, spec.kindName());
}

void CsdModel::writeResources(raw_ostream &os) const {
  json::OStream out(os);
  out.object([&] {
    out.attribute("model", name);
    out.attribute("timing_version", EPIC_TIMING_VERSION);
    out.attribute("page_bytes", storage.pageBytes);
    out.attributeArray("units", [&] {
      for (const ComputeUnitSpec &spec : specs) {
        json::Object record{{"name", spec.name},
                            {"kind", spec.kindName()},
                            {"control", spec.control},
                            {"direct_flash", spec.flashPath.isDirect()},
                            {"backend", json::toJSON(spec.backend)}};
        if (spec.llvmTarget) {
          const auto &target = *spec.llvmTarget;
          record["target"] = json::Object{{"triple", target.triple},
                                          {"features", target.features},
                                          {"abi", target.abi},
                                          {"isa", target.isa},
                                          {"min_vector_bits", target.minVectorBits}};
        }
        out.value(std::move(record));
      }
    });
    out.attributeArray("resources", [&] {
      writeMachineResources(out, *this);
      for (const auto &spec : specs)
        writeUnitResources(out, spec);
    });
  });
  os << "\n";
}
