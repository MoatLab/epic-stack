// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_OPS_TD
#define EPIC_OPS_TD

include "Epic/EpicDialect.td"
include "Epic/EpicInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

class Epic_DestinationStyleOp<string mnemonic, list<Trait> traits, list<string> overrides = []>
    : Epic_Op<mnemonic, traits # [
        DestinationStyleOpInterface, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
        DeclareOpInterfaceMethods<BufferizableOpInterface, [
            "bufferizesToMemoryRead", "bufferizesToMemoryWrite", "getAliasingValues", "bufferize"] # overrides>]> {
  code extraEffects = [{}];
  let extraClassDefinition = [{
    void $cppClass::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
      for (OpOperand &operand : getOperation()->getOpOperands()) {
        if (!isa<BaseMemRefType>(operand.get().getType()))
          continue;
        if (isDpsInit(&operand))
          effects.emplace_back(MemoryEffects::Write::get(), &operand);
        else
          effects.emplace_back(MemoryEffects::Read::get(), &operand);
      }
    }] # extraEffects # [{
    }

    bool $cppClass::bufferizesToMemoryRead(OpOperand &operand, const bufferization::AnalysisState &) {
      return isDpsInput(&operand);
    }

    bool $cppClass::bufferizesToMemoryWrite(OpOperand &operand, const bufferization::AnalysisState &) {
      return isDpsInit(&operand);
    }

    bufferization::AliasingValueList
    $cppClass::getAliasingValues(OpOperand &operand, const bufferization::AnalysisState &) {
      if (isDpsInput(&operand))
        return {};
      return {{getTiedOpResult(&operand), bufferization::BufferRelation::Equivalent}};
    }

    LogicalResult $cppClass::bufferize(RewriterBase &rewriter,
                                       const bufferization::BufferizationOptions &options,
                                       bufferization::BufferizationState &state) {
      return bufferizeTiedOp(*this, rewriter, options, state,
                             [&](OpResult result) { return getTiedOpOperand(result); });
    }
  }];
}

def Epic_ProgramOp : Epic_Op<"program", [
    IsolatedFromAbove, Symbol, SymbolTable, SingleBlock, NoTerminator
]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name
  );
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $sym_name attr-dict-with-keyword $body
  }];
  let hasVerifier = 1;
}

def Epic_TaskOp : Epic_Op<"task", [
    AutomaticAllocationScope, IsolatedFromAbove, Symbol, SingleBlock,
    NoRegionArguments,
    PredOpTrait<"carries its guard as the pair (cond_slot, cond_expected), "
                "present together or not at all, and conditional_key only with "
                "the pair",
                CPred<"bool($_op.getAttr(\"cond_expected\")) == "
                      "bool($_op.getAttr(\"cond_slot\")) && "
                      "(!$_op.getAttr(\"conditional_key\") || "
                      "$_op.getAttr(\"cond_slot\"))">>
]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Epic_ComputeUnitAttr:$compute_unit,
    OptionalAttr<FlatSymbolRefAttr>:$cond_slot,
    OptionalAttr<BoolAttr>:$cond_expected,
    OptionalAttr<StrAttr>:$conditional_key,
    UnitAttr:$entry,
    UnitAttr:$exit
  );
  let regions = (region SizedRegion<1>:$region);

  let assemblyFormat = [{
    $sym_name `compute_unit` `(` $compute_unit `)` attr-dict-with-keyword $region
  }];

  let extraClassDeclaration = [{
    SlotOp getCondSlotOp();
    bool hasSameGuard(TaskOp other) {
      return getCondSlotAttr() == other.getCondSlotAttr() &&
             getCondExpectedAttr() == other.getCondExpectedAttr();
    }
  }];

  let builders = [
    OpBuilder<(ins "StringRef":$sym_name, "ComputeUnit":$compute_unit), [{
      build($_builder, $_state, sym_name, compute_unit, FlatSymbolRefAttr(),
            BoolAttr(), StringAttr(), false, false);
    }]>
  ];
}

def Epic_TaskReturnOp : Epic_Op<"task.return", [
    Terminator, HasParent<"TaskOp">
]> {
  let assemblyFormat = "attr-dict";
}

def Epic_KernelOp : Epic_Op<"kernel", [
    AutomaticAllocationScope, IsolatedFromAbove, FunctionOpInterface,
    SingleBlock, HasParent<"ProgramOp">
]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Epic_FunctionTypeAttr:$function_type,
    Epic_ComputeUnitAttr:$unit,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    UnitAttr:$per_worker
  );
  let regions = (region SizedRegion<1>:$region);

  let hasVerifier = 1;
  let extraClassDeclaration = [{
    BlockArgument getWorkerArgument() {
      return getPerWorker() ? getBody()->getArgument(0) : nullptr;
    }
    Block::BlockArgListType getOperandArguments() {
      return getBody()->getArguments().drop_front(getPerWorker() ? 1 : 0);
    }
    MemorySpace getMemorySpace();
    SmallVector<Type> getDispatchOperandTypes();
    Region *getCallableRegion() { return &getRegion(); }
    ArrayRef<Type> getArgumentTypes() {
      return getFunctionType().getInputs();
    }
    ArrayRef<Type> getResultTypes() {
      return getFunctionType().getResults();
    }
  }];

  let hasCustomAssemblyFormat = 1;
}

def Epic_KernelReturnOp : Epic_Op<"kernel.return", [
    Terminator, HasParent<"KernelOp">
]> {
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def Epic_CallKernelOp : Epic_DestinationStyleOp<
    "call_kernel", [AttrSizedOperandSegments], ["isNotConflicting"]> {
  let arguments = (ins
    FlatSymbolRefAttr:$kernel,
    Variadic<AnyType>:$ins,
    Variadic<Epic_RankedShaped>:$inits
  );
  let results = (outs Variadic<AnyRankedTensor>:$results);

  let assemblyFormat = [{
    $kernel `(` ($ins^ `:` type($ins))? `)` `into` `(` $inits `:` type($inits)
    `)` attr-dict (`->` type($results)^)?
  }];

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getInitsMutable(); }
  }];
}

def Epic_DynamicSizesMatch : PredOpTrait<"each dynamic result dimension has exactly one size",
    CPred<"$dynamic_sizes.size() == "
          "::llvm::cast<::mlir::ShapedType>($result.getType()).getNumDynamicDims()">>;

def Epic_TieDimsOp : Epic_Op<"tie_dims", [
    Pure, Epic_Forwarding, Epic_DynamicSizesMatch, AllTypesMatch<["source", "result"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite", "getAliasingValues", "getBufferType"]>,
    DeclareOpInterfaceMethods<ViewLikeOpInterface>,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
        ["reifyResultShapes"]>
]> {
  let arguments = (ins Epic_RankedShaped:$source, Variadic<Index>:$dynamic_sizes);
  let results = (outs Epic_RankedShaped:$result);
  let assemblyFormat =
      "$source (`(` $dynamic_sizes^ `)`)? attr-dict `:` type($result)";
}

def Epic_LockBeginOp : Epic_Op<"lock_begin", [
    Epic_Forwarding, DestinationStyleOpInterface, DeclareOpInterfaceMethods<ViewLikeOpInterface>
]> {
  let arguments = (ins I64Attr:$block, I64Attr:$object,
                       Optional<AnyRankedTensor>:$source);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let assemblyFormat = [{
    $block `object` $object
    (`(` $source^ `:` type($source) `)` `->` type($result))? attr-dict
  }];
  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() {
      return getSourceMutable();
    }
  }];
}

def Epic_LockEndOp : Epic_Op<"lock_end", [Epic_Forwarding]> {
  let arguments = (ins I64Attr:$block, Variadic<AnyType>:$values);
  let assemblyFormat = "$block (`(` $values^ `:` type($values) `)`)? attr-dict";
}

def Epic_DispatchKernelOp : Epic_Op<"dispatch_kernel", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let arguments = (ins
    FlatSymbolRefAttr:$kernel,
    Variadic<AnyType>:$operands,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_workers
  );
  let results = (outs Epic_HandleType:$handle);

  let assemblyFormat = [{
    $kernel `(` $operands `)` (`num_workers` `(` $num_workers^ `)`)? `async`
    attr-dict `:` functional-type($operands, $handle)
  }];

  let extraClassDeclaration = [{
    KernelOp getKernelOp();
    int64_t getSubmitCount() { return getNumWorkers().value_or(1); }
  }];
}

def Epic_AwaitKernelOp : Epic_Op<"await_kernel"> {
  let arguments = (ins Epic_HandleType:$handle);

  let assemblyFormat = "$handle attr-dict";

  let extraClassDeclaration = [{
    DispatchKernelOp getDispatchOp();
  }];
}

def Epic_PipelinedForOp : Epic_Op<"pipelined_for", [
    RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<LoopLikeOpInterface, [
        "getLoopLowerBounds", "getLoopUpperBounds", "getLoopSteps", "getStaticTripCount",
        "getInitsMutable", "getRegionIterArgs", "getYieldedValuesMutable",
        "getLoopResults"]>
]> {
  let arguments = (ins
    Index:$lowerBound,
    Index:$upperBound,
    Index:$step,
    Variadic<AnyType>:$initArgs,
    ConfinedAttr<DenseI64ArrayAttr,
                 [DenseArrayNonNegative<DenseI64ArrayAttr>]>:$leads
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region VariadicRegion<SizedRegion<1>>:$stages);

  let assemblyFormat = [{
    $lowerBound `to` $upperBound `step` $step `leads` $leads
    (`iter_args` `(` $initArgs^ `:` type($initArgs) `)`)?
    (`->` type($results)^)? $stages attr-dict
  }];

  let extraClassDeclaration = [{
    Block *getBody() { return &getStages().back().front(); }
    BlockArgument getInductionVar(unsigned stage) {
      return getStages()[stage].getArgument(0);
    }
  }];
}

def Epic_PpaTable : MemRefRankOf<[I64], [1]>;
def Epic_LpnTable : MemRefRankOf<[I32], [1]>;
def Epic_OrdinalTable : MemRefRankOf<[I32], [1]>;
def Epic_StaticOrdinalTable
    : ConfinedType<Epic_OrdinalTable, [HasStaticShapePred],
                   "statically shaped 1-D memref of 32-bit signless integer">;

def Epic_IdentityMemRef
    : ConfinedType<AnyMemRef,
                   [CPred<"::llvm::cast<::mlir::MemRefType>($_self)"
                          ".getLayout().isIdentity()">],
                   "row-major memref with no offset">;

class Epic_FlashRead<string mnemonic, Type sourceType> :
    Epic_Op<mnemonic, [Epic_FlashTransferOpInterface]> {
  let arguments = !con((ins
    FlatSymbolRefAttr:$slot,
    Arg<sourceType, "", [MemRead]>:$source,
    Index:$start,
    Index:$len,
    Arg<AnyMemRef, "", [MemWrite]>:$dest
  ), Epic_PrefetchArgs);
  let results = (outs Epic_TokenType:$token);

  let assemblyFormat = [{
    $slot $source `,` $start `,` $len `,` $dest attr-dict
    `:` type($source) `,` type($dest)
  }];
}

def Epic_FlashReadOp : Epic_FlashRead<"flash_read", Epic_IdentityMemRef>;

def Epic_FlashWaitOp : Epic_Op<"flash_wait", [Epic_AsyncWaitOpInterface]> {
  let arguments = (ins Epic_TokenType:$token);
  let results = (outs Optional<MemRefRankOf<[I8], [1]>>:$page);
  let assemblyFormat = "$token attr-dict (`:` type($page)^)?";
}

def Epic_PpnTranslateOp : Epic_Op<"ppn_translate"> {
  let arguments = (ins
    Epic_IdentityMemRef:$source,
    Index:$first_page,
    Optional<Epic_LpnTable>:$lpn,
    Epic_PpaTable:$phys
  );

  let assemblyFormat = [{
    $source `[` $first_page (`+` $lpn^)? `]` `into` $phys attr-dict
    `:` type($source) `,` type($phys) (`,` type($lpn)^)?
  }];
}

def Epic_PpnPartitionOp : Epic_Op<"ppn_partition"> {
  let arguments = (ins
    Epic_PpaTable:$phys,
    Epic_OrdinalTable:$permutation,
    Epic_PpaTable:$grouped_phys,
    Epic_StaticOrdinalTable:$starts
  );

  let assemblyFormat = [{
    $phys `into` $permutation `,` $grouped_phys `,` $starts attr-dict
    `:` type($phys) `,` type($permutation) `,` type($grouped_phys) `,`
    type($starts)
  }];

  let extraClassDeclaration = [{
    static int64_t numStarts(int64_t numWorkers) { return numWorkers + 1; }
    int64_t getNumWorkers() {
      return cast<MemRefType>(getStarts().getType()).getDimSize(0) - 1;
    }
  }];
}

def Epic_WorkerSegmentOp : Epic_Op<"worker_segment", [Pure, Epic_Forwarding]> {
  let arguments = (ins
    Index:$lower,
    Index:$upper,
    Epic_StaticOrdinalTable:$starts
  );
  let results = (outs Index:$begin, Index:$end);

  let assemblyFormat = [{
    $lower `,` $upper `of` $starts attr-dict `:` type($starts)
  }];
}

def Epic_CondPeriodOp : Epic_CondFactOp<"cond_period"> {
  let arguments = (ins I1:$condition,
                       ConfinedAttr<I64Attr, [IntMinValue<2>]>:$period);
  let assemblyFormat = "$condition `period` `(` $period `)` attr-dict";
}

def Epic_CondPageSelectedOp
    : Epic_CondFactOp<"cond_page_selected", [Epic_SlotUser]> {
  let arguments = (ins I1:$condition,
                       ConfinedAttr<I64Attr, [IntPositive]>:$rows,
                       FlatSymbolRefAttr:$slot);
  let assemblyFormat = "$condition `rows` `(` $rows `)` `of` $slot attr-dict";
}

def Epic_PpnSenseOp : Epic_Op<"ppn_sense"> {
  let arguments = (ins
    Epic_PpaTable:$phys,
    Index:$start,
    Index:$len,
    TypeAttrOf<AnyTypeOf<[AnySignlessInteger, AnyFloat, Index]>>:$elem_type
  );

  let assemblyFormat = [{
    $phys `,` $start `,` $len attr-dict `:` type($phys) `,` $elem_type
  }];
}

def Epic_PpnReadOp : Epic_FlashRead<"ppn_read", Epic_PpaTable>;

def Epic_PpnWaitOp : Epic_Op<"ppn_wait", [Epic_AsyncWaitOpInterface]> {
  let arguments = (ins Epic_TokenType:$token);
  let assemblyFormat = "$token attr-dict";
}

def Epic_TransferOp : Epic_DestinationStyleOp<"transfer", [
    AllElementTypesMatch<["source", "dest"]>, AllShapesMatch<["source", "dest"]>
]> {
  let extraEffects = [{
    effects.emplace_back(MemoryEffects::Write::get(), FlashIssueResource::get());
  }];
  let arguments = (ins
    Epic_RankedShaped:$source,
    Epic_RankedShaped:$dest,
    Optional<Epic_RankedShaped>:$mask,
    OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$prefetch_depth
  );

  let results = (outs Optional<AnyRankedTensor>:$result);

  let assemblyFormat = [{
    $source `into` $dest (`mask` `(` $mask^ `:` type($mask) `)`)? attr-dict
    `:` type($source) `into` type($dest) (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() {
      return getDestMutable();
    }
  }];
}

def Epic_CombineKindsAttr : TypedArrayAttrBase<AtomicRMWKindAttr, "combine kinds">;

def Epic_StreamOp : Epic_Op<"stream", [
    AttrSizedOperandSegments,
    SingleBlockImplicitTerminator<"YieldOp">,
    RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<LoopLikeOpInterface>,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
        ["reifyDimOfResult"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
        "getAliasingValues", "getBufferType", "isWritable",
        "isRepetitiveRegion", "isParallelRegion", "verifyAnalysis",
        "bufferize"]>
]> {
  let arguments = (ins
    Epic_RankedShaped:$source,
    Variadic<Epic_RankedShaped>:$windows,
    Variadic<AnyType>:$iter_inits,
    Variadic<Epic_RankedShaped>:$packs,
    Optional<AnyTypeOf<[TensorRankOf<[I32], [0]>, MemRefRankOf<[I32], [0]>]>>:$pack_count,
    Optional<Epic_RankedShaped>:$rows,
    I64Attr:$dim,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$logical_len,
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$window_dims,
    DefaultValuedAttr<Epic_CombineKindsAttr, "{}">:$combine,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$chunk,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_workers,
    OptionalAttr<Epic_StreamReadAttr>:$read,
    OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$prefetch_depth,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_buffers,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_entries,
    UnitAttr:$kernel
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$region, MaxSizedRegion<1>:$mask);

  let assemblyFormat = [{
    $source `:` type($source) `dim` `(` $dim `)`
    (`rows` `(` $rows^ `:` type($rows) `)`)?
    (`logical_len` `(` $logical_len^ `)`)?
    (`windows` `(` $windows^ `:` type($windows) `)` `at` $window_dims)?
    (`iter_args` `(` $iter_inits^ `:` type($iter_inits) `)`)?
    (`combine` `(` `[` custom<StreamCombine>($combine)^ `]` `)`)?
    (`packs` `(` $packs^ `:` type($packs) `)`)?
    (`count` `(` $pack_count^ `:` type($pack_count) `)`)?
    (`chunk` `(` $chunk^ `)`)? (`num_workers` `(` $num_workers^ `)`)?
    (`read` `(` $read^ `)`)?
    (`prefetch_depth` `(` $prefetch_depth^ `)`)?
    (`num_buffers` `(` $num_buffers^ `)`)? (`num_entries` `(` $num_entries^ `)`)?
    (`kernel` $kernel^)?
    (`mask` $mask^)?
    (`->` type($results)^)? attr-dict-with-keyword $region
  }];
  let hasRegionVerifier = 1;
  let extraClassDeclaration = [{
    ShapedType getTileType();
    Block &addBody();
    StreamOp enclosingWorkerStream();
    MemorySpace iterSpace(const CsdModel &model);
    MemRefType getTileBufferType(Attribute destSpace);
    bool isBufferForm() { return isa<MemRefType>(getSource().getType()); }
    bool isChannelPartitioned() {
      return getRead() == StreamRead::page || getRows();
    }
    BlockArgument getOffset() { return getBody()->getArgument(0); }
    BlockArgument getTile() { return getBody()->getArgument(1); }
    Value createTileLength(OpBuilder &builder, Location loc);
    bool isMasked() { return !getMask().empty(); }
    bool isWholeLogicalTile(std::optional<uint64_t> chunk) {
      return !getLogicalLen() || getLogicalLen() == chunk;
    }
    bool isWholeLogicalTile() { return isWholeLogicalTile(getChunk()); }
    bool isOrdered() { return getNumWorkers() == 1u && !isChannelPartitioned(); }
    Value sharedWindow();
    BlockArgument getMaskArg() {
      return getBody()->getArguments().back();
    }
    bool bodyContains(Operation *op) {
      return op->getBlock() == getBody();
    }
    bool isBodyArg(Value value) {
      auto arg = dyn_cast_if_present<BlockArgument>(value);
      return arg && arg.getOwner() == getBody();
    }
    bool isMaskArg(Value value) {
      return isMasked() && value == getMaskArg();
    }
    BlockArgument getMaskOffsetArg() {
      return getMask().front().getArgument(0);
    }
    BlockArgument getMaskLengthArg() {
      return getMask().front().getArgument(1);
    }
    bool isMaskLengthArg(Value value) {
      return isMasked() && value == getMaskLengthArg();
    }
    Block::BlockArgListType getWindowArgs() { return bodyArgs(getWindows()); }
    bool isReduction() { return !getCombine().empty(); }
    Block::BlockArgListType getIterArgs() { return bodyArgs(getIterInits()); }
    Block::BlockArgListType getPackArgs() { return bodyArgs(getPacks()); }
    StreamTie tieOf(OpOperand &init);
    StreamTie tieOf(BlockArgument arg);
    std::optional<StreamTie> getBodyArgTie(Value value);
    StreamTie tieOf(OpResult result);

  private:
    Block::BlockArgListType bodyArgs(OperandRange operands) {
      if (operands.empty())
        return {};
      return getBody()->getArguments().slice(1 + operands.getBeginOperandIndex(), operands.size());
    }
  }];
}

def Epic_YieldOp : Epic_Op<"yield", [
    Pure, ReturnLike, Terminator,
    ParentOneOf<["StreamOp", "PipelinedForOp", "CompactOp"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
        "getAliasingValues", "mustBufferizeInPlace", "bufferize"]>
]> {
  let arguments = (ins Variadic<AnyType>:$values);
  let builders = [OpBuilder<(ins), [{ /* the empty yield has no operands */ }]>];
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def Epic_SlotOp : Epic_Op<"slot", [Symbol, HasParent<"ProgramOp">]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Epic_MemRefTypeAttr:$type,
    OptionalAttr<Epic_SlotRoleAttr>:$role,
    OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$index,
    OptionalAttr<BoolAttr>:$mutable_,
    OptionalAttr<StrAttr>:$param,
    UnitAttr:$unsigned_,
    OptionalAttr<FlatSymbolRefArrayAttr>:$dim_size_slots
  );

  let extraClassDeclaration = [{
    MemorySpace getMemorySpace();
    bool isArgument() { return getRole() && !isResult(); }
    bool isResult() { return getRole() == SlotRole::host_result || getRole() == SlotRole::object_result; }
    bool isMutable() { return getMutable_().value_or(false); }
    bool isScalar() { return getType().getRank() == 0; }
    bool isDataWord() { return getRole() == SlotRole::scalar; }
    bool isHostBuffer() { return getRole() == SlotRole::host_input || getRole() == SlotRole::host_result; }
    bool isPersistent() { return getRole() == SlotRole::object_input || getRole() == SlotRole::object_result; }
    bool isResidentSlmInput() { return getRole() == SlotRole::object_input && getMemorySpace() == MemorySpace::slm; }
    Bytes getUnitBytes();
    std::optional<Bytes> getBytesIfStatic();
    Value createDimSize(OpBuilder &builder, Location loc,
                        StringAttr dimParam = {});
  }];

  let assemblyFormat = "$sym_name `:` $type attr-dict";

  let hasVerifier = 1;
}

def Epic_SlotRefOp : Epic_Op<"slot_ref", [
    Pure, Epic_SlotUser, Epic_DynamicSizesMatch,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
        ["reifyResultShapes"]>
]> {
  let arguments = (ins FlatSymbolRefAttr:$slot, Variadic<Index>:$dynamic_sizes);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat =
      "$slot (`(` $dynamic_sizes^ `)`)? attr-dict `:` type($result)";
}

def Epic_SlotDimOp : Epic_Op<"slot_dim", [Pure]> {
  let arguments = (ins FlatSymbolRefAttr:$slot,
                       OptionalAttr<StrAttr>:$dim_param);
  let results = (outs Index:$result);
  let assemblyFormat = "$slot attr-dict `:` type($result)";
}

def Epic_SlotBytesOp : Epic_Op<"slot_bytes", [Pure]> {
  let arguments = (ins FlatSymbolRefAttr:$slot);
  let results = (outs Index:$result);
  let assemblyFormat = "$slot attr-dict `:` type($result)";
}

def Epic_SlotAllocOp : Epic_Op<"slot_alloc"> {
  let arguments = (ins FlatSymbolRefAttr:$slot, Variadic<Index>:$dynamic_sizes);
  let assemblyFormat = "$slot (`(` $dynamic_sizes^ `)`)? attr-dict";
}

def Epic_DmaStartOp : Epic_Op<"dma_start", [
    AllElementTypesMatch<["source", "dest"]>, AllShapesMatch<["source", "dest"]>,
    Epic_AsyncTransferOpInterface,
    PredOpTrait<"moves between SLM and a unit's local memory",
                CPred<"::mlir::epic::isDmaTransfer($_op.getOperand(0).getType(), "
                      "$_op.getOperand(1).getType())">>
]> {
  let arguments = !con((ins
    Arg<AnyMemRef, "", [MemRead]>:$source,
    Arg<AnyMemRef, "", [MemWrite]>:$dest,
    Optional<Index>:$selected_from), Epic_PrefetchArgs);
  let results = (outs Epic_TokenType:$token);

  let builders = [
    OpBuilder<(ins "Value":$source, "Value":$dest), [{
      build($_builder, $_state, TokenType::get($_builder.getContext()), source,
            dest, Value(), IntegerAttr(), IntegerAttr());
    }]>
  ];

  let extraClassDeclaration = [{
    RankedMemRefValue getSlmEnd();
    ComputeUnit getLocalUnit();
  }];

  let assemblyFormat = [{
    $source `to` $dest (`selected_from` $selected_from^)? attr-dict `:`
    type($source) `to` type($dest)
  }];
}

def Epic_DmaWaitOp : Epic_Op<"dma_wait", [Epic_AsyncWaitOpInterface]> {
  let arguments = (ins Epic_TokenType:$token);
  let assemblyFormat = "$token attr-dict";
}

def Epic_LockOp : Epic_Op<"lock"> {
  let arguments = (ins FlatSymbolRefArrayAttr:$slots);
  let assemblyFormat = "$slots attr-dict";
}

def Epic_UnlockOp : Epic_Op<"unlock"> {
  let arguments = (ins FlatSymbolRefArrayAttr:$slots);
  let assemblyFormat = "$slots attr-dict";
}

def Epic_GatherOp : Epic_DestinationStyleOp<"gather", [
    AllElementTypesMatch<["source", "init"]>, AllRanksMatch<["source", "init"]>
]> {
  let arguments = (ins
    Epic_RankedShaped:$source,
    Epic_RankedShaped:$indices,
    Epic_RankedShaped:$init
  );

  let results = (outs Optional<AnyRankedTensor>:$result);

  let assemblyFormat = [{
    $source `[` $indices `]` `into` $init attr-dict
    `:` functional-type(operands, results)
  }];

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }

    // A prefix of the indices may fill only part of the destination.
    template <typename DimSize> auto getIterationShape(DimSize size) {
      return llvm::map_to_vector(llvm::seq(getSource().getType().getRank()), [&](int64_t dim) {
        return size(dim == 0 ? getIndices() : getSource(), dim);
      });
    }
  }];
}

def Epic_WrittenOperandsAttr : ConfinedAttr<DenseI64ArrayAttr,
    [DenseArrayNonNegative<DenseI64ArrayAttr>,
     DenseArrayStrictlySorted<DenseI64ArrayAttr>]>;

def Epic_ExternOp : Epic_Op<"extern", [Symbol, HasParent<"::mlir::ModuleOp">]> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Epic_FunctionTypeAttr:$function_type,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    OptionalAttr<ConfinedAttr<Epic_DeviceNamesAttr,
                              [ArrayMinCount<1>]>>:$devices,
    OptionalAttr<I64Attr>:$ops_per_call,
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$ops_per_call_dims,
    DefaultValuedAttr<Epic_WrittenOperandsAttr, "{}">:$mut,
    DefaultValuedAttr<Epic_WrittenOperandsAttr, "{}">:$write_only,
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$lengths
  );

  let extraClassDeclaration = [{
    bool isMutable(int64_t operand) {
      return is_contained(getMut(), operand);
    }
    bool isWriteOnly(int64_t operand) {
      return is_contained(getWriteOnly(), operand);
    }
  }];

  let assemblyFormat = "$sym_name $function_type attr-dict";
}

def Epic_CallExternalOp : Epic_Op<"call_external", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
        ["reifyDimOfResult"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface,
        ["bufferizesToMemoryRead", "bufferizesToMemoryWrite",
         "getAliasingValues", "bufferize"]>
]> {
  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$operands,
    OptionalAttr<I64Attr>:$ops_per_call_factor
  );
  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` functional-type($operands, $results)
  }];

  let extraClassDeclaration = [{
    ExternOp getExternOp();

    ::std::optional<unsigned> resultOfOperand(unsigned operandNumber);

    OpOperand &getWrittenOperand(OpResult result);
  }];
}

def Epic_CompactOp : Epic_DestinationStyleOp<"compact", [AttrSizedOperandSegments]> {
  let arguments = (ins
    Variadic<Epic_RankedShaped>:$ins,
    Optional<Epic_RankedShaped>:$values_init,
    Epic_RankedShapedOf<[I32]>:$indices_init,
    Epic_RankedShapedOf<[I32]>:$count_init,
    Optional<Index>:$base
  );
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$payload);
  let hasRegionVerifier = 1;

  let assemblyFormat = [{
    `ins` `(` $ins `:` type($ins) `)`
    (`base` `(` $base^ `)`)?
    `into` (`values` `(` $values_init^ `:` type($values_init) `)`)?
    `indices` `(` $indices_init `:` type($indices_init) `)`
    `count` `(` $count_init `:` type($count_init) `)`
    (`->` type($results)^)?
    $payload attr-dict
  }];

  let extraClassDeclaration = [{
    OpOperand *forwardedInput(unsigned k);
    OpOperand *getFlagsOperand() { return forwardedInput(0); }
    OpOperand *getSourceOperand() { return forwardedInput(1); }
    bool hasValues() { return bool(getValuesInit()); }
    MutableOperandRange getDpsInitsMutable() {
      auto [start, values] = getODSOperandIndexAndLength(1);
      return MutableOperandRange(getOperation(), start, values + 2);
    }
  }];
}

def Epic_MergeSparseOp : Epic_Op<"merge_sparse", [AttrSizedOperandSegments]> {
  let arguments = (ins
    Arg<Variadic<MemRefRankOf<[AnyType], [1]>>, "", [MemRead]>:$inputs,
    Arg<MemRefRankOf<[Index], [1]>, "", [MemRead]>:$starts,
    Arg<MemRefRankOf<[I32], [1]>, "", [MemRead]>:$counts,
    Arg<Variadic<MemRefRankOf<[AnyType], [1]>>, "", [MemWrite]>:$outputs,
    UnitAttr:$range_ordered
  );
  let results = (outs Index:$count);

  let assemblyFormat = [{
    $inputs `:` type($inputs)
    `starts` `(` $starts `:` type($starts) `)`
    `counts` `(` $counts `:` type($counts) `)`
    `into` $outputs `:` type($outputs) (`range_ordered` $range_ordered^)? attr-dict
    `->` type($count)
  }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    Value getIndices() { return getInputs().back(); }
    int64_t getShareCount() {
      return getStarts().getType().getNumElements();
    }
    int64_t getMergeLevels() {
      if (getRangeOrdered())
        return 0;
      return ::llvm::Log2_64_Ceil(static_cast<uint64_t>(getShareCount()));
    }
  }];
}

def Epic_CondKeyOp : Epic_CondFactOp<"cond_key"> {
  let arguments = (ins I1:$condition, StrAttr:$key);
  let assemblyFormat = "$condition `key` `(` $key `)` attr-dict";
  let hasCanonicalizeMethod = 1;

  let extraClassDeclaration = [{
    bool detachNonConditionalUses(RewriterBase &rewriter);
  }];
}

#endif
