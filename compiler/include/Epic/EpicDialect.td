// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_DIALECT_TD
#define EPIC_DIALECT_TD

include "mlir/Dialect/SCF/IR/DeviceMappingInterface.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Epic_Dialect : Dialect {
  let name = "epic";
  let cppNamespace = "::mlir::epic";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::bufferization::BufferizationDialect",
                           "::mlir::memref::MemRefDialect"];

  let extraClassDeclaration = [{
    std::shared_ptr<const CsdModel> csdModel;
    std::shared_ptr<const Profile> profile;
  }];
}

class Epic_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Epic_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Epic_HandleType : Epic_Type<"Handle", "handle"> {
  let summary = "Async kernel execution handle";
}

def Epic_TokenType : Epic_Type<"Token", "token", [MemRefElementTypeInterface]> {
  let summary = "One issued transfer";
}

def Epic_StridedMemRef
    : ConfinedType<AnyMemRef,
                   [CPred<"::llvm::cast<::mlir::MemRefType>($_self)"
                          ".isStrided()">],
                   "strided memref">;
def Epic_RankedShaped : AnyTypeOf<[AnyRankedTensor, Epic_StridedMemRef],
                                  "ranked tensor or strided memref",
                                  "::mlir::ShapedType">;
class Epic_RankedShapedOf<list<Type> elements>
    : AnyTypeOf<[RankedTensorOf<elements>, MemRefOf<elements>], "",
                "::mlir::ShapedType">;

class Epic_I32Enum<string name, string summary, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::mlir::epic";
  let genSpecializedAttr = 0;
}

def Epic_DataLocationHost     : I32EnumAttrCase<"host", 0>;
def Epic_DataLocationFlash    : I32EnumAttrCase<"flash", 1>;
def Epic_DataLocationSlm      : I32EnumAttrCase<"slm", 2>;
def Epic_DataLocationNpu      : I32EnumAttrCase<"npu", 3>;

def Epic_DataLocationEnum : Epic_I32Enum<"DataLocation",
    "Address space a value lives in",
    [Epic_DataLocationHost, Epic_DataLocationFlash, Epic_DataLocationSlm,
     Epic_DataLocationNpu]>;

def Epic_DataLocationAttr : EnumAttr<Epic_Dialect, Epic_DataLocationEnum, "loc"> {
  let assemblyFormat = "`<` $value `>`";
}

def Epic_MemorySpaceAttr : AttrDef<Epic_Dialect, "MemorySpace"> {
  let mnemonic = "space";
  let parameters = (ins "::mlir::epic::MemorySpace":$value);
  let hasCustomAssemblyFormat = 1;
}

def Epic_StreamReadInPlace  : I32EnumAttrCase<"in_place", 0>;
def Epic_StreamReadDma      : I32EnumAttrCase<"dma", 1>;
def Epic_StreamReadTransfer : I32EnumAttrCase<"transfer", 2>;
def Epic_StreamReadPage     : I32EnumAttrCase<"page", 3>;

def Epic_StreamReadEnum : Epic_I32Enum<"StreamRead",
    "How a decided stream's iteration reaches its body: a view of the resident "
    "source; a DMA of the resident range into the memory its iterations "
    "compute in; an epic.transfer of the flash range; the worker's dedicated "
    "read of one flash page",
    [Epic_StreamReadInPlace, Epic_StreamReadDma, Epic_StreamReadTransfer,
     Epic_StreamReadPage]>;

def Epic_StreamReadAttr : EnumAttr<Epic_Dialect, Epic_StreamReadEnum, "read">;

def Epic_SlotRoleEnum : Epic_I32Enum<"SlotRole", "How a slot crosses the call boundary",
    [I32EnumAttrCase<"scalar", 0>,
     I32EnumAttrCase<"host_input", 1>, I32EnumAttrCase<"host_result", 2>,
     I32EnumAttrCase<"object_input", 3>, I32EnumAttrCase<"object_result", 4>]>;
def Epic_SlotRoleAttr : EnumAttr<Epic_Dialect, Epic_SlotRoleEnum, "role">;

def Epic_WorkerAttr : AttrDef<Epic_Dialect, "Worker",
    [DeclareAttrInterfaceMethods<DeviceMappingAttrInterface>]> {
  let mnemonic = "worker";
}

def Epic_DeviceNamesAttr : TypedArrayAttrBase<StrAttr, "device names">;
def Epic_ComputeUnitAttr : Attr<CPred<"::llvm::isa<::mlir::StringAttr>($_self)">,
                            "compute unit name"> {
  let storageType = "::mlir::StringAttr";
  let returnType = "::mlir::epic::ComputeUnit";
  let convertFromStorage = [{
    ::mlir::epic::csdModel($_self.getContext()).unitNamed($_self.getValue())
  }];
  let constBuilderCall = [{
    $_builder.getStringAttr(
        ::mlir::epic::csdModel($_builder.getContext()).unitName($0))
  }];
}
def Epic_MemRefTypeAttr : TypeAttrOf<AnyMemRef>;
def Epic_FunctionTypeAttr : TypeAttrOf<FunctionType>;
defvar Epic_PrefetchArgs = (ins
    OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$prefetch_depth,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_buffers);

class Epic_Op<string mnemonic, list<Trait> traits = []>
    : Op<Epic_Dialect, mnemonic, traits>;

def Epic_SlotUser : NativeOpTrait<"SlotUser", [],
    [{ SlotOp getSlotOp(); }],
    [{
      SlotOp $cppClass::getSlotOp() {
        return SymbolTable::lookupNearestSymbolFrom<SlotOp>(*this,
                                                            getSlotAttr());
      }
    }]> {
  let cppNamespace = "::mlir::epic";
}

def Epic_Forwarding : NativeOpTrait<"Forwarding"> {
  let cppNamespace = "::mlir::epic";
}

class Epic_CondFactOp<string mnemonic, list<Trait> traits = []>
    : Epic_Op<mnemonic,
              [Pure, SameOperandsAndResultType, Epic_Forwarding] # traits> {
  let results = (outs I1:$result);
  let hasFolder = 1;
  let extraClassDefinition = [{
    OpFoldResult $cppClass::fold(FoldAdaptor adaptor) {
      if (adaptor.getCondition())
        return getCondition();
      return {};
    }
  }];
}

#endif
