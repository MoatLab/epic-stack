// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_TRANSFORMS_PASSES_TD
#define EPIC_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

class EpicPass<string arg, string anchor = "::mlir::ModuleOp">
    : Pass<arg, anchor> {
  let dependentDialects = [
    "::mlir::epic::EpicDialect",
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect",
    "::mlir::vector::VectorDialect",
  ];
}

def NormalizeWorkflow : EpicPass<"epic-normalize-workflow"> {
  let summary = "Fold transposes, check arithmetic support and normalize index casts";
}

def VerifyWorkflow : EpicPass<"epic-verify-normalized"> {
  let summary = "Check normalized types and dimensions";
}

def PrepareStreams : EpicPass<"epic-rewrite-subgraphs"> {
  let summary = "Prepare reductions, column scans and row compaction for streaming";
}

def SearchPlans : EpicPass<"epic-search-candidates"> {
  let summary = "Choose a schedule by estimated execution time";
  let options = [
    Option<"report", "search-report", "std::string","\"\"",
           "Path to the JSON lines search report">,
    Option<"strategy", "strategy", "::mlir::epic::SearchStrategy",
"::mlir::epic::SearchStrategy::joint",
           "Where the search starts and which moves it takes",
           [{::llvm::cl::values(
               clEnumValN(::mlir::epic::SearchStrategy::joint, "joint",
                          "Placement, fusion and tile fields jointly"),
               clEnumValN(::mlir::epic::SearchStrategy::fuseThenPlace,
                          "fuse-then-place",
                          "Every op fusion proposes, then placement and tile "
                          "fields"))}]>,
    Option<"maxSweeps", "max-sweeps", "unsigned","32",
           "Maximum full sweeps per descent">,
  ];
}

def BuildTasks : EpicPass<"epic-task-construction"> {
  let summary = "Group operations into tasks by compute unit";
}

def FormGraphKernels : EpicPass<"epic-form-graph-kernels"> {
  let summary = "Form tensor kernels for graph backends";
}

def InsertMutex : EpicPass<"epic-insert-mutex"> {
  let summary = "Synchronize mutable object accesses";
}

def ResolveDims : EpicPass<"epic-resolve-dims"> {
  let summary = "Resolve result dimensions";
}

def Bufferize : EpicPass<"epic-bufferize"> {
  let summary = "Bufferize tasks in shared memory";
}

def LowerStreams : EpicPass<"epic-lower-streams"> {
  let summary = "Lower streams to loops";
}

def LowerFlashAccess : EpicPass<"epic-lower-flash-access"> {
  let summary = "Lower flash reads for the selected access path";
}

def OutlineKernels : EpicPass<"epic-outline-kernels"> {
  let summary = "Outline accelerator work and dispatch kernels";
}

def SinkKernelAwaits
    : EpicPass<"epic-sink-kernel-awaits", "::mlir::epic::TaskOp"> {
  let summary = "Delay kernel waits until results are needed";
}

def PlanStorage : EpicPass<"epic-plan-storage"> {
  let summary = "Plan storage for loops and branches";
}

def CheckMemoryCapacity : EpicPass<"epic-verify-resources"> {
  let summary = "Check shared and local memory limits";
}

def DumpExecutionGraph : EpicPass<"epic-dump-execution-graph"> {
  let summary = "Dump tasks, events and transfers as JSON lines";
}

def ExpandPipelinedLoops : EpicPass<"epic-expand-pipelined-loops"> {
  let summary = "Expand pipelined loops into guarded stages";
}

def ExpandComputeOps : EpicPass<"epic-expand-compute-ops"> {
  let summary = "Expand gather, compaction and sparse merge into loops";
}

def LowerToLlvm : EpicPass<"epic-lower-to-llvm"> {
  let summary = "Lower tasks and kernels to the runtime ABI";
  let options = [
    Option<"target", "target", "std::string","\"\"",
           "The unit whose module this is.">,
    Option<"host", "host", "bool", "false", "Compile for execution on the host.">,
  ];
}

def PrepareReductions : EpicPass<"epic-shape-reductions"> {
  let summary = "Prepare reductions for vectorization";
}

def WidenBooleanBuffers : EpicPass<"epic-widen-boolean-buffers"> {
  let summary = "Use i8 memory accesses for LLVM vectorization and keep boolean computations in i1";
}

def LowerToOnnx : EpicPass<"epic-lower-to-onnx"> {
  let summary = "Emit one ONNX graph per kernel of the selected ONNX units";
  let options = [
    Option<"target", "target", "std::string","\"\"",
           "Emit this unit only. By default emit all units using ONNX.">,
    Option<"graphDir", "dir", "std::string","\"\"",
           "Directory for <program>_<kernel>.onnx models.">,
  ];
}

def CheckOnnxKernels : EpicPass<"epic-check-onnx-kernels"> {
  let summary = "Check ONNX mappings after kernel formation";
}

def CheckLlvmBodies : EpicPass<"epic-check-llvm-bodies"> {
  let summary = "Check LLVM task and kernel bodies after storage layout";
}

def EmitProgram : EpicPass<"epic-emit-program"> {
  let summary = "Write the program's host bindings, runtime tables and accelerator graphs";
  let options = [
    Option<"directory", "dir", "std::string","\"\"", "Output directory">,
    Option<"controlOnly", "control-only", "bool", "false", "Emit only the control unit for replay">
  ];
}

#endif
