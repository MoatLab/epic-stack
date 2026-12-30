// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_TRANSFORMS_PROGRAMLAYOUT_H
#define EPIC_LIB_TRANSFORMS_PROGRAMLAYOUT_H

#include "Epic/EpicKernelAbi.h"
#include "Epic/EpicOps.h"
#include "Epic/CsdModel.h"
#include "epic_cmdset.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::epic::runtime {

inline std::string execSymbol(StringRef program) { return kernel_abi::loweredSymbol(program, "exec"); }

struct ProgramLayout {
  ProgramLayout(ProgramOp program, const CsdModel &model)
      : program(program), model(model), unitKernels(model.numUnits()) {
    for (KernelOp kernel : program.getOps<KernelOp>())
      unitKernels[kernel.getUnit().index()].push_back(kernel);
    for (SlotOp slot : program.getOps<SlotOp>()) {
      if (slot.getRole())
        slots.push_back(slot);
      else
        frame.try_emplace(slot, frame.size());
    }
    llvm::sort(slots, [](SlotOp a, SlotOp b) {
      return std::pair(a.isResult(), *a.getIndex()) < std::pair(b.isResult(), *b.getIndex());
    });
    for (SlotOp slot : slots)
      position.try_emplace(slot, slot.isDataWord() ? numDataWords++ : numParams++);
  }

  ProgramOp program;
  const CsdModel &model;
  SmallVector<SlotOp> slots;
  DenseMap<SlotOp, int64_t> position, frame;
  int64_t numParams = 0, numDataWords = 0;

  auto params() const { return llvm::make_filter_range(slots, [](SlotOp slot) { return !slot.isDataWord(); }); }
  auto data() const { return llvm::make_filter_range(slots, [](SlotOp slot) { return slot.isDataWord(); }); }
  Bytes dataBytes() const { return numDataWords * kDataWordBytes; }
  Bytes bufferBytes() const { return exec_buffer_bytes(numParams, dataBytes()); }

  ArrayRef<KernelOp> kernels(ComputeUnit unit) const { return unitKernels[unit.index()]; }
  int64_t kernelIndex(KernelOp kernel) const {
    auto entries = kernels(kernel.getUnit());
    return llvm::find(entries, kernel) - entries.begin();
  }

private:
  SmallVector<SmallVector<KernelOp>> unitKernels;
};

}

#endif
