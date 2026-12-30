// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicKernelAbi.h"
#include "Epic/EpicOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/IR/TypeUtilities.h"

#include <cstddef>

using namespace mlir;
using namespace mlir::epic;

using Rank2Descriptor = StridedMemRefType<char, 2>;
static_assert(offsetof(Rank2Descriptor, basePtr) == EPIC_MEMREF_ALLOCATED_WORD * sizeof(int64_t) &&
                  offsetof(Rank2Descriptor, data) == EPIC_MEMREF_ALIGNED_WORD * sizeof(int64_t) &&
                  offsetof(Rank2Descriptor, offset) == EPIC_MEMREF_OFFSET_WORD * sizeof(int64_t) &&
                  offsetof(Rank2Descriptor, sizes) == EPIC_MEMREF_SIZES_WORD * sizeof(int64_t) &&
                  offsetof(Rank2Descriptor, strides) == EPIC_MEMREF_STRIDES_WORD(2) * sizeof(int64_t) &&
                  sizeof(Rank2Descriptor) == EPIC_MEMREF_WORDS(2) * sizeof(int64_t),
              "epic_kernel_abi.h's descriptor layout differs from MLIR's");

std::string kernel_abi::loweredSymbol(StringRef program, StringRef kernel) {
  return (program + "_" + kernel).str();
}

std::string kernel_abi::loweredSymbol(Operation *symbolOp) {
  return loweredSymbol(symbolOp->getParentOfType<ProgramOp>().getSymName(),
                       SymbolTable::getSymbolName(symbolOp).getValue());
}

bool kernel_abi::usesCInterface(FunctionType signature) {
  auto isMemRef = [](Type type) { return isa<MemRefType>(type); };
  return llvm::any_of(signature.getInputs(), isMemRef) || llvm::any_of(signature.getResults(), isMemRef);
}

SmallVector<Type> KernelOp::getDispatchOperandTypes() {
  auto asBuffer = [](Type type) -> Type {
    if (auto tensor = dyn_cast<RankedTensorType>(type))
      return MemRefType::get(tensor.getShape(), tensor.getElementType());
    return type;
  };
  ArrayRef<Type> inputs = getArgumentTypes();
  if (getPerWorker() && !inputs.empty())
    inputs = inputs.drop_front();
  return llvm::map_to_vector(llvm::concat<const Type>(inputs, getResultTypes()), asBuffer);
}

LogicalResult KernelOp::verify() {
  if (getPerWorker() && (getArgumentTypes().empty() || !getArgumentTypes().front().isIndex()))
    return emitOpError("requires an initial index argument for the worker");
  for (Type type : getDispatchOperandTypes()) {
    if (isa<MemRefType, IndexType>(type))
      continue;
    if (!type.isSignlessIntOrFloat() || elemByteWidth(type) > int64_t(sizeof(epic_record_word_t)))
      return emitOpError() << "cannot encode " << type << " in one kernel record word";
  }
  return success();
}

static bool compatibleDispatchOperand(Type expected, Type actual) {
  if (expected == actual)
    return true;
  auto formal = dyn_cast<MemRefType>(expected);
  auto buffer = dyn_cast<MemRefType>(actual);
  if (!formal || !buffer || formal.getElementType() != buffer.getElementType() ||
      failed(verifyCompatibleShape(formal, buffer)))
    return false;
  // Graph tensors accept buffers in the dispatcher's space. Strides and
  // offsets travel in the descriptor, but flash addresses have a distinct ABI.
  return formal.getMemorySpace() ? formal.getMemorySpace() == buffer.getMemorySpace()
                                 : memSpaceOf(actual) != MemorySpace::flash;
}

LogicalResult DispatchKernelOp::verifySymbolUses(SymbolTableCollection &symbols) {
  if (!(*this)->getParentOfType<TaskOp>())
    return emitOpError("requires an enclosing epic.task");
  auto kernel = symbols.lookupNearestSymbolFrom<KernelOp>(*this, getKernelAttr());
  if (!kernel)
    return emitOpError() << "expected a kernel named @" << getKernel();
  SmallVector<Type> expected = kernel.getDispatchOperandTypes();
  if (getNumOperands() != expected.size())
    return emitOpError() << "kernel @" << getKernel() << " expects " << expected.size()
                         << " dispatch operands, got " << getNumOperands();
  for (auto [i, type] : llvm::enumerate(expected)) {
    Type actual = getOperand(i).getType();
    if (!compatibleDispatchOperand(type, actual))
      return emitOpError() << "operand #" << i << " of kernel @" << getKernel() << " expects "
                           << type << ", got " << actual;
  }
  Operation *wait = getHandle().hasOneUse() ? *getHandle().getUsers().begin() : nullptr;
  if (!isa_and_nonnull<AwaitKernelOp>(wait) || wait->getBlock() != (*this)->getBlock())
    return emitOpError("requires one matching epic.await_kernel in the same block");
  return success();
}

kernel_abi::RecordLayout::RecordLayout(TypeRange types) {
  int64_t words = 0;
  for (Type type : types) {
    wordOffsets.push_back(words);
    auto memref = dyn_cast<MemRefType>(type);
    words += memref ? EPIC_MEMREF_WORDS(memref.getRank()) : 1;
  }
  bytes = words * sizeof(epic_record_word_t);
}

Value kernel_abi::encodeScalar(OpBuilder &builder, Location loc, Value scalar) {
  IntegerType word = builder.getI64Type();
  Type type = scalar.getType();
  if (isa<IndexType>(type))
    return arith::IndexCastOp::create(builder, loc, word, scalar);
  Value bits = scalar;
  if (auto real = dyn_cast<FloatType>(type))
    bits = arith::BitcastOp::create(builder, loc, builder.getIntegerType(real.getWidth()), scalar);
  if (bits.getType() != word)
    bits = arith::ExtUIOp::create(builder, loc, word, bits);
  return bits;
}
