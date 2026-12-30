// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_INTERFACES_TD
#define EPIC_INTERFACES_TD

include "mlir/IR/OpBase.td"

def Epic_AsyncTransferOpInterface : OpInterface<"AsyncTransferOpInterface"> {
  let cppNamespace = "::mlir::epic";
  let methods = [
    InterfaceMethod<"", "::mlir::TypedValue<::mlir::MemRefType>",
                    "getSource", (ins)>,
    InterfaceMethod<"", "::mlir::TypedValue<::mlir::MemRefType>",
                    "getDest", (ins)>,
    InterfaceMethod<"", "::mlir::TypedValue<::mlir::epic::TokenType>",
                    "getToken", (ins)>,
    InterfaceMethod<"", "std::optional<uint64_t>", "getPrefetchDepth", (ins)>,
    InterfaceMethod<"", "std::optional<uint64_t>", "getNumBuffers", (ins)>,
    InterfaceMethod<"", "void",
                    "dropPipelineAttrs", (ins), [{}],
                    [{ $_op.removePrefetchDepthAttr(); $_op.removeNumBuffersAttr(); }]>,
  ];
}

def Epic_AsyncWaitOpInterface : OpInterface<"AsyncWaitOpInterface"> {
  let cppNamespace = "::mlir::epic";
  let methods = [
    InterfaceMethod<"", "::mlir::TypedValue<::mlir::epic::TokenType>",
                    "getToken", (ins)>,
  ];
}

def Epic_FlashTransferOpInterface : OpInterface<"FlashTransferOpInterface", [
    Epic_AsyncTransferOpInterface]> {
  let cppNamespace = "::mlir::epic";
  let methods = [
    InterfaceMethod<"", "::mlir::Value", "getStart", (ins)>,
    InterfaceMethod<"", "::mlir::Value", "getLen", (ins)>,
  ];
}

#endif
