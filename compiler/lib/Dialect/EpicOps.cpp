// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#include "Epic/EpicOps.h"

#include "Epic/EpicDialect.h"
#include "Epic/EpicKernelAbi.h"
#include "Epic/CsdModel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/ShapedOpInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::epic;

namespace {
ParseResult parseStreamCombine(OpAsmParser &parser, ArrayAttr &combine) {
  auto kinds = FieldParser<SmallVector<arith::AtomicRMWKind>>::parse(parser);
  if (failed(kinds))
    return failure();
  combine = parser.getBuilder().getArrayAttr(llvm::map_to_vector(*kinds, [&](auto kind) -> Attribute {
    return arith::AtomicRMWKindAttr::get(parser.getContext(), kind);
  }));
  return success();
}

void printStreamCombine(OpAsmPrinter &p, StreamOp, ArrayAttr combine) {
  llvm::interleaveComma(combine.getAsRange<arith::AtomicRMWKindAttr>(), p,
                        [&](auto kind) { p << arith::stringifyAtomicRMWKind(kind.getValue()); });
}
}

#define GET_OP_CLASSES
#include "Epic/EpicOps.cpp.inc"

Bytes mlir::epic::elemByteWidth(Type elemType) {
  if (isa<IndexType, TokenType>(elemType))
    return kTargetIdxBytes;
  return (elemType.getIntOrFloatBitWidth() + 7) / 8;
}

Bytes mlir::epic::unitBytes(ShapedType type) {
  Bytes bytes = elemByteWidth(type.getElementType());
  for (int64_t dimSize : type.getShape())
    if (!ShapedType::isDynamic(dimSize))
      bytes *= dimSize;
  return bytes;
}

Value mlir::epic::createByteSize(OpBuilder &builder, Location loc, ShapedType type, ValueRange dynamicSizes) {
  Value bytes = arith::ConstantIndexOp::create(builder, loc, unitBytes(type));
  for (Value dimSize : dynamicSizes)
    bytes = builder.createOrFold<arith::MulIOp>(loc, bytes, dimSize);
  return bytes;
}

std::optional<ComputeUnit> mlir::epic::placementOf(Operation *op) {
  for (; op && !isa<func::FuncOp>(op); op = op->getParentOp()) {
    if (auto kernel = dyn_cast<KernelOp>(op))
      return kernel.getUnit();
    if (auto task = dyn_cast<TaskOp>(op))
      return task.getComputeUnit();
    StringAttr placement = op->getAttrOfType<StringAttr>(annot::kPlacement);
    if (auto ifOp = dyn_cast_or_null<scf::IfOp>(op->getParentOp()); !placement && ifOp)
      placement = ifOp->getAttrOfType<StringAttr>(annot::kBodyPlacement);
    if (placement)
      return csdModel(op->getContext()).unitNamed(placement.getValue());
  }
  return std::nullopt;
}

void mlir::epic::setPlacement(Operation *op, ComputeUnit unit) {
  op->setAttr(annot::kPlacement,
              StringAttr::get(op->getContext(), csdModel(op->getContext()).unitName(unit)));
}

void mlir::epic::clearPlacement(Operation *op) {
  op->removeAttr(annot::kPlacement);
  op->removeAttr(annot::kBodyPlacement);
}

DataLocation mlir::epic::getValueLocation(Value v) {
  if (auto tensor = dyn_cast<RankedTensorType>(v.getType())) {
    if (auto attr = dyn_cast_or_null<DataLocationAttr>(tensor.getEncoding()))
      return attr.getValue();
    // Unlike a flash read, a view of resident data stays in private memory.
    Value root = viewRoot(v);
    if (root != v && getValueLocation(root) == DataLocation::npu)
      return DataLocation::npu;
  }
  return DataLocation::slm;
}

bool mlir::epic::inFlash(Value v) { return getValueLocation(v) == DataLocation::flash; }

bool mlir::epic::inSlm(Value v) {
  DataLocation loc = getValueLocation(v);
  return loc == DataLocation::host || loc == DataLocation::slm;
}

bool mlir::epic::hasDataUsers(Value value, Operation *except) {
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    return user != except && !isa<ShapedDimOpInterface>(user);
  });
}

std::optional<ComputeUnit> mlir::epic::unitHolding(DataLocation location, const CsdModel &model) {
  if (location != DataLocation::npu)
    return std::nullopt;
  return model.enabledUnitOfKind(ComputeUnitSpec::Kind::npu);
}

RankedTensorType mlir::epic::withLocation(RankedTensorType type, DataLocation location) {
  Attribute encoding;
  if (location != DataLocation::slm)
    encoding = DataLocationAttr::get(type.getContext(), location);
  return RankedTensorType::get(type.getShape(), type.getElementType(), encoding);
}

void mlir::epic::retypeInSlm(Operation *root, function_ref<bool(Value)> applies) {
  auto retype = [&](Value value) {
    if (getValueLocation(value) != DataLocation::slm && applies(value))
      value.setType(withLocation(cast<RankedTensorType>(value.getType()), DataLocation::slm));
  };
  root->walk([&](Operation *op) {
    llvm::for_each(op->getResults(), retype);
    for (Region &region : op->getRegions())
      llvm::for_each(region.getArguments(), retype);
  });
}

MemorySpace mlir::epic::memSpaceOf(MemRefType type) {
  return cast<MemorySpaceAttr>(type.getMemorySpace()).getValue();
}

std::optional<MemorySpace> mlir::epic::memSpaceOf(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  if (!memref)
    return std::nullopt;
  auto space = dyn_cast_or_null<MemorySpaceAttr>(memref.getMemorySpace());
  if (!space)
    return std::nullopt;
  return space.getValue();
}

bool mlir::epic::isDmaTransfer(Type src, Type dest) {
  auto from = memSpaceOf(src), to = memSpaceOf(dest);
  return from && to && ((from->isLocal() && to == MemorySpace::slm) ||
                        (to->isLocal() && from == MemorySpace::slm));
}

Operation *mlir::epic::createCopy(OpBuilder &builder, Location loc, Value src, Value dest) {
  if (memSpaceOf(src.getType()) == memSpaceOf(dest.getType()))
    return memref::CopyOp::create(builder, loc, src, dest);
  auto start = DmaStartOp::create(builder, loc, src, dest);
  DmaWaitOp::create(builder, loc, start.getToken());
  return start;
}

MemRefType mlir::epic::memRefIn(ArrayRef<int64_t> shape, Type elem, MemorySpace space) {
  return MemRefType::get(shape, elem, AffineMap(), MemorySpaceAttr::get(elem.getContext(), space));
}

MemRefType mlir::epic::stridedViewType(MemRefType whole, std::optional<int64_t> dim) {
  SmallVector<int64_t> shape(whole.getShape());
  if (dim)
    shape[*dim] = ShapedType::kDynamic;
  auto layout =
      StridedLayoutAttr::get(whole.getContext(), ShapedType::kDynamic, whole.getStridesAndOffset().first);
  return MemRefType::get(shape, whole.getElementType(), layout, whole.getMemorySpace());
}

MemorySpace mlir::epic::unitSpace(const CsdModel &model, MLIRContext *ctx, std::optional<ComputeUnit> unit) {
  if (!unit || !model.hasLocalMem(*unit))
    return kTaskSpace;
  return MemorySpace::local(ctx, model.unitName(*unit));
}

ComputeUnit mlir::epic::unitOfSpace(const CsdModel &model, MemorySpace space) {
  return model.unitNamed(space.unit());
}

static bool isCIdentifier(StringRef name) {
  if (name.empty() || (!llvm::isAlpha(name[0]) && name[0] != '_'))
    return false;
  return llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; });
}

LogicalResult ProgramOp::verify() {
  if (!isCIdentifier(getSymName()))
    return emitOpError("has a name that is not a C identifier");
  return success();
}

ParseResult KernelOp::parse(OpAsmParser &parser, OperationState &result) {
  auto buildType = [](Builder &builder, ArrayRef<Type> args, ArrayRef<Type> results,
                      function_interface_impl::VariadicFlag, std::string &) {
    return builder.getFunctionType(args, results);
  };
  return function_interface_impl::parseFunctionOp(
      parser, result, false, getFunctionTypeAttrName(result.name), buildType,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

void KernelOp::print(OpAsmPrinter &p) {
  function_interface_impl::printFunctionOp(p, *this, false, getFunctionTypeAttrName().strref(),
                                            getArgAttrsAttrName(), getResAttrsAttrName());
}

BlockArgument mlir::epic::argNamed(func::FuncOp fn, Attribute name) {
  if (!name)
    return nullptr;
  for (BlockArgument arg : fn.getArguments())
    if (fn.getArgAttr(arg.getArgNumber(), annot::kParam) == name)
      return arg;
  return nullptr;
}

func::FuncOp mlir::epic::entryFuncOf(BlockArgument arg) {
  if (!arg.getOwner()->isEntryBlock())
    return nullptr;
  return dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
}

BlockArgument mlir::epic::argWrittenByResult(func::FuncOp fn, unsigned resultIdx) {
  auto argIdx = fn.getResultAttrOfType<IntegerAttr>(resultIdx, annot::kMutArg);
  return argIdx ? fn.getArgument(argIdx.getInt()) : nullptr;
}

bool mlir::epic::isDeclaredMutable(BlockArgument arg) {
  auto declared = entryFuncOf(arg).getArgAttrOfType<BoolAttr>(arg.getArgNumber(), annot::kMutable);
  return declared && declared.getValue();
}

BlockArgument mlir::epic::entryArgOf(Value v) {
  if (auto tie = v.getDefiningOp<TieDimsOp>())
    v = tie.getSource();
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && entryFuncOf(arg) ? arg : nullptr;
}

Value mlir::epic::skipMarkers(Value v) {
  while (auto result = dyn_cast<OpResult>(v)) {
    Operation *owner = result.getOwner();
    if (!owner->hasTrait<Forwarding>())
      break;
    v = owner->getOperand(result.getResultNumber());
  }
  return v;
}

StringAttr mlir::epic::conditionalKeyOf(Value condition) {
  if (auto marker = condition.getDefiningOp<CondKeyOp>())
    return marker.getKeyAttr();
  return {};
}

Value mlir::epic::viewSrc(Operation *op) {
  if (auto view = dyn_cast<ViewLikeOpInterface>(op))
    return view.getViewSource();
  if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::ExtractSliceOp, tensor::CastOp>(op))
    return op->getOperand(0);
  return nullptr;
}

Value mlir::epic::viewResultOf(Operation *user, Value buffer) {
  if (!buffer || viewSrc(user) != buffer)
    return nullptr;
  return user->getResult(0);
}

Value mlir::epic::viewRoot(Value value, function_ref<bool(Operation *)> through) {
  while (Operation *def = value.getDefiningOp()) {
    Value src = viewSrc(def);
    if (!src || (through && !through(def)))
      break;
    value = src;
  }
  return value;
}

Value mlir::epic::explicitDimSize(Value value, unsigned dim) {
  auto type = cast<ShapedType>(value.getType());
  if (!type.isDynamicDim(dim))
    return {};
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto fn = entryFuncOf(arg);
    if (!fn)
      return {};
    auto dims = fn.getArgAttrOfType<ArrayAttr>(arg.getArgNumber(), annot::kDimExpr);
    return dims ? argNamed(fn, dims[dim]) : nullptr;
  }
  return llvm::TypeSwitch<Operation *, Value>(value.getDefiningOp())
      .Case<TieDimsOp, SlotRefOp, memref::ViewOp, memref::AllocOp, tensor::EmptyOp>([&](auto op) {
        return op.getDynamicSizes()[type.getDynamicDimIndex(dim)];
      })
      .Default(Value());
}

static OpFoldResult mixedDimSize(OpBuilder &builder, Location loc, Value buffer, int64_t dim) {
  if (isa<MemRefType>(buffer.getType()))
    return memref::getMixedSize(builder, loc, buffer, dim);
  return tensor::getMixedSize(builder, loc, buffer, dim);
}

Value mlir::epic::dimValue(OpBuilder &builder, Location loc, Value buffer, int64_t dim) {
  if (auto castOp = buffer.getDefiningOp<memref::CastOp>();
      castOp && isa<MemRefType>(castOp.getSource().getType()) &&
      cast<MemRefType>(buffer.getType()).isDynamicDim(dim))
    buffer = castOp.getSource();
  if (Value size = explicitDimSize(buffer, dim))
    return size;
  return getValueOrCreateConstantIndexOp(builder, loc, mixedDimSize(builder, loc, buffer, dim));
}

SmallVector<OpFoldResult> mlir::epic::windowSizes(OpBuilder &builder, Location loc, Value source,
                                                 int64_t dim, OpFoldResult length) {
  // Keep unsliced dimensions on the source so workers can read them from its descriptor.
  int64_t rank = cast<ShapedType>(source.getType()).getRank();
  return llvm::map_to_vector(llvm::seq(rank), [&](int64_t i) {
    return i == dim ? length : mixedDimSize(builder, loc, source, i);
  });
}

Value mlir::epic::sliceAlongDim(OpBuilder &builder, Location loc, Value source, int64_t dim,
                                OpFoldResult offset, OpFoldResult length) {
  auto sizes = windowSizes(builder, loc, source, dim, length);
  SmallVector<OpFoldResult> offsets(sizes.size(), builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(sizes.size(), builder.getIndexAttr(1));
  offsets[dim] = offset;
  if (isa<MemRefType>(source.getType()))
    return memref::SubViewOp::create(builder, loc, source, offsets, sizes, strides);
  return tensor::ExtractSliceOp::create(builder, loc, source, offsets, sizes, strides);
}

Value mlir::epic::loadIdx(OpBuilder &builder, Location loc, Value buffer, ValueRange pos) {
  Value element = isa<MemRefType>(buffer.getType())
                      ? memref::LoadOp::create(builder, loc, buffer, pos).getResult()
                      : tensor::ExtractOp::create(builder, loc, buffer, pos).getResult();
  return getValueOrCreateCastToIndexLike(builder, loc, builder.getIndexType(), element);
}

SmallVector<Value> mlir::epic::dimValues(OpBuilder &builder, Location loc, Value buffer, int64_t count) {
  return llvm::map_to_vector(llvm::seq(count), [&](int64_t dim) {
    return dimValue(builder, loc, buffer, dim);
  });
}

SmallVector<Value>
mlir::epic::dynamicDimValues(OpBuilder &builder, Location loc, Value buffer, int64_t fromDim) {
  auto type = cast<ShapedType>(buffer.getType());
  SmallVector<Value> sizes;
  for (int64_t dim = fromDim; dim < type.getRank(); ++dim)
    if (type.isDynamicDim(dim))
      sizes.push_back(dimValue(builder, loc, buffer, dim));
  return sizes;
}

static void addAliases(OpOperand &use, SetVector<Value> &aliases) {
  Operation *user = use.getOwner();
  if (Value view = viewResultOf(user, use.get())) {
    aliases.insert(view);
    return;
  }
  if (auto select = dyn_cast<SelectLikeOpInterface>(user)) {
    if (select.getTrueValue() == use.get() || select.getFalseValue() == use.get())
      aliases.insert_range(user->getResults());
    return;
  }
  auto term = dyn_cast<RegionBranchTerminatorOpInterface>(user);
  if (auto branch = dyn_cast<RegionBranchOpInterface>(term ? user->getParentOp() : user)) {
    RegionBranchSuccessorMapping mapping;
    branch.getSuccessorOperandInputMapping(mapping, term ? RegionBranchPoint(term) : RegionBranchPoint::parent());
    if (auto it = mapping.find(&use); it != mapping.end())
      aliases.insert_range(it->second);
  }
}

SmallVector<Value> mlir::epic::aliasClosure(Value buffer) {
  SetVector<Value> reached;
  reached.insert(buffer);
  for (size_t next = 0; next < reached.size(); ++next)
    for (OpOperand &use : reached[next].getUses())
      addAliases(use, reached);
  return reached.takeVector();
}

static Access kernelAccess(Block::BlockArgListType args, OpOperand &operand) {
  if (!isa<MemRefType>(operand.get().getType()))
    return {};
  unsigned pos = operand.getOperandNumber();
  if (pos >= args.size())
    return {false, true};
  if (!isa<MemRefType>(args[pos].getType()))
    return {true, false};
  Access access;
  for (Value alias : aliasClosure(args[pos]))
    for (OpOperand &use : alias.getUses()) {
      access |= accessOf(use);
      if (access.reads && access.writes)
        return access;
    }
  return access;
}

Access mlir::epic::accessOf(OpOperand &use) {
  Operation *user = use.getOwner();
  if (auto dispatch = dyn_cast<DispatchKernelOp>(user))
    return kernelAccess(dispatch.getKernelOp().getOperandArguments(), use);
  auto effects = dyn_cast<MemoryEffectOpInterface>(user);
  if (!effects)
    return {true, true};
  SmallVector<MemoryEffects::EffectInstance, 4> instances;
  effects.getEffects(instances);
  Access access;
  for (const auto &instance : instances) {
    if (instance.getEffectValue<OpOperand *>() != &use)
      continue;
    access.reads |= isa<MemoryEffects::Read>(instance.getEffect());
    access.writes |= isa<MemoryEffects::Write>(instance.getEffect());
  }
  return access;
}

Value TieDimsOp::getViewSource() { return getSource(); }
Value LockBeginOp::getViewSource() { return getSource(); }

template <typename OpT>
static LogicalResult reifyDeclaredSizes(OpT op, OpBuilder &builder, ReifiedRankedShapedTypeDims &shapes) {
  shapes.push_back(getMixedValues(op.getType().getShape(), op.getDynamicSizes(), builder));
  return success();
}

LogicalResult
TieDimsOp::reifyResultShapes(OpBuilder &builder, ReifiedRankedShapedTypeDims &reifiedReturnShapes) {
  return reifyDeclaredSizes(*this, builder, reifiedReturnShapes);
}

LogicalResult
SlotRefOp::reifyResultShapes(OpBuilder &builder, ReifiedRankedShapedTypeDims &reifiedReturnShapes) {
  return reifyDeclaredSizes(*this, builder, reifiedReturnShapes);
}

namespace mlir::epic {
struct UnitQueueResource : public SideEffects::Resource::Base<UnitQueueResource> {
  StringRef getName() const final { return "<UnitQueue>"; }
};
}

void DispatchKernelOp::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitQueueResource::get());
  auto args = getKernelOp().getOperandArguments();
  for (OpOperand &operand : getOperandsMutable()) {
    Access access = kernelAccess(args, operand);
    if (access.reads)
      effects.emplace_back(MemoryEffects::Read::get(), &operand);
    if (access.writes)
      effects.emplace_back(MemoryEffects::Write::get(), &operand);
  }
}

DispatchKernelOp AwaitKernelOp::getDispatchOp() { return getHandle().getDefiningOp<DispatchKernelOp>(); }

KernelOp DispatchKernelOp::getKernelOp() {
  return SymbolTable::lookupNearestSymbolFrom<KernelOp>(*this, getKernelAttr());
}

std::optional<LoopBounds> epic::sequentialLoopBounds(Operation *op) {
  if (auto loop = dyn_cast_or_null<scf::ForOp>(op))
    return LoopBounds{loop.getLowerBound(), loop.getUpperBound(), loop.getStep()};
  if (auto loop = dyn_cast_or_null<PipelinedForOp>(op))
    return LoopBounds{loop.getLowerBound(), loop.getUpperBound(), loop.getStep()};
  return std::nullopt;
}

SmallVector<Region *> PipelinedForOp::getLoopRegions() {
  return llvm::map_to_vector(getStages(), [](Region &stage) { return &stage; });
}

std::optional<SmallVector<OpFoldResult>> PipelinedForOp::getLoopLowerBounds() {
  return SmallVector<OpFoldResult>{getLowerBound()};
}

std::optional<SmallVector<OpFoldResult>> PipelinedForOp::getLoopUpperBounds() {
  return SmallVector<OpFoldResult>{getUpperBound()};
}

std::optional<SmallVector<OpFoldResult>> PipelinedForOp::getLoopSteps() {
  return SmallVector<OpFoldResult>{getStep()};
}

std::optional<APInt> PipelinedForOp::getStaticTripCount() {
  return constantTripCount(getLowerBound(), getUpperBound(), getStep(), true, scf::computeUbMinusLb);
}

MutableArrayRef<OpOperand> PipelinedForOp::getInitsMutable() { return getInitArgsMutable(); }

Block::BlockArgListType PipelinedForOp::getRegionIterArgs() { return getBody()->getArguments().drop_front(); }

std::optional<MutableArrayRef<OpOperand>> PipelinedForOp::getYieldedValuesMutable() {
  return getBody()->getTerminator()->getOpOperands();
}

std::optional<ResultRange> PipelinedForOp::getLoopResults() { return getResults(); }

MemorySpace KernelOp::getMemorySpace() {
  return unitSpace(csdModel(getContext()), getContext(), getUnit());
}

RankedMemRefValue DmaStartOp::getSlmEnd() {
  return memSpaceOf(getSource().getType()) == MemorySpace::slm ? getSource() : getDest();
}

ComputeUnit DmaStartOp::getLocalUnit() {
  auto local = getSlmEnd() == getSource() ? getDest() : getSource();
  return unitOfSpace(csdModel(getContext()), memSpaceOf(local.getType()));
}

LogicalResult SlotOp::verify() {
  if (getRole().has_value() != getIndex().has_value())
    return emitOpError("requires role and index together");
  if (getMemorySpace() != MemorySpace::slm && getRole() != SlotRole::object_input)
    return emitOpError("only object inputs may reside outside SLM");
  if (isMutable() && !isResidentSlmInput())
    return emitOpError("only SLM object inputs may be mutable");
  if (isDataWord() && !isScalar())
    return emitOpError("a scalar argument must have rank zero");
  if (isDataWord() && getUnitBytes() > kDataWordBytes)
    return emitOpError() << "is the scalar argument @" << getSymName() << " of " << getUnitBytes()
                         << " bytes; one word of the call record's data field holds " << kDataWordBytes;
  return success();
}

SmallVector<SlotOp> mlir::epic::dimSizeSlotOps(SlotOp slot) {
  SmallVector<SlotOp> srcs;
  if (ArrayAttr names = slot.getDimSizeSlotsAttr())
    for (auto name : names.getAsRange<FlatSymbolRefAttr>())
      srcs.push_back(SymbolTable::lookupNearestSymbolFrom<SlotOp>(slot, name));
  return srcs;
}

FailureOr<SmallVector<SlotOp>> mlir::epic::bindingDimSources(SlotOp slot) {
  auto sources = dimSizeSlotOps(slot);
  bool retained = slot.getRole() == SlotRole::object_result;
  unsigned count = slot.getType().getNumDynamicDims();
  if (retained && sources.empty())
    sources.resize(count);
  if (sources.size() != count)
    return slot.emitOpError("expected one size source per dynamic dimension");
  for (SlotOp &src : sources) {
    if (src && src.isArgument() &&
        (src.isDataWord() ? isa<IndexType>(src.getType().getElementType())
                          : !src.isScalar() && src.getUnitBytes() > 0))
      continue;
    if (!retained)
      return slot.emitOpError("requires a dimension size available from an argument before submission");
    src = {};
  }
  return sources;
}

SlotOp TaskOp::getCondSlotOp() {
  if (FlatSymbolRefAttr guard = getCondSlotAttr())
    return SymbolTable::lookupNearestSymbolFrom<SlotOp>(*this, guard);
  return nullptr;
}

MemorySpace SlotOp::getMemorySpace() { return memSpaceOf(getType()); }

Bytes SlotOp::getUnitBytes() { return unitBytes(getType()); }

std::optional<Bytes> SlotOp::getBytesIfStatic() {
  if (!getType().hasStaticShape())
    return std::nullopt;
  return getUnitBytes();
}

Value SlotOp::createDimSize(OpBuilder &builder, Location loc, StringAttr dimParam) {
  MemRefType type = getType();
  auto symbol = FlatSymbolRefAttr::get(getSymNameAttr());
  if (!isScalar())
    return SlotDimOp::create(builder, loc, builder.getIndexType(), symbol, dimParam);
  return loadIdx(builder, loc, SlotRefOp::create(builder, loc, type, symbol, ValueRange{}), ValueRange{});
}
