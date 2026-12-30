# Building Epic on Linux

These instructions use Ubuntu 22.04 (x86-64) and LLVM/MLIR 23.1.7 with Python bindings. You only need a CPU to run the local examples. Start in `epic-stack/` and install the build dependencies.

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build git pkg-config \
    python3-dev python3-venv libglib2.0-dev libjson-c-dev \
    protobuf-compiler libprotobuf-dev
```

Use the same Python environment for MLIR, Epic, and the examples.

```bash
python3 -m venv build/venv
source build/venv/bin/activate
python3 -m pip install numpy nanobind onnx libclang pytest
```

## LLVM and MLIR

Epic uses MLIR to represent and transform your Python function and LLVM to generate machine code. The Python frontend needs MLIR bindings from the same build that the compiler uses.

If you already have LLVM/MLIR 23.1.7 with Python bindings, set `MLIR_INSTALL` to the installation prefix containing `lib/cmake/mlir/MLIRConfig.cmake` and skip ahead to [building Epic](#build-and-check-epic).

<details>
<summary>Build LLVM and MLIR from source</summary>

```bash
export MLIR_INSTALL="$PWD/../toolchains/llvm-23.1.7"
src="$PWD/../toolchains/src/llvm-project-23.1.7"
LLVM_BUILD="$PWD/../toolchains/build/llvm-23.1.7"
git clone --depth 1 --branch llvmorg-23.1.7 https://github.com/llvm/llvm-project.git "$src"
python3 -m pip install -r "$src/mlir/python/requirements.txt"
cmake -G Ninja -S "$src/llvm" -B "$LLVM_BUILD" \
    -DCMAKE_INSTALL_PREFIX="$MLIR_INSTALL" -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=X86 \
    -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_RTTI=ON \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$LLVM_BUILD" --target install
```

</details>

## Build and check Epic

Build the compiler and runtime, then source `env.sh` to make the tools and Python package available in the current shell. To check the build, use the last two commands to list the compiler phases and run the examples from the documentation.

```bash
./compiler/build.sh
source build/compiler/env.sh
build/compiler/bin/epic-opt --list-phases
python3 -m pytest -q tests/test_examples.py
```

You can now [run the first example](tutorial.md) or [inspect an execution plan](compiler.md). Whenever you open a new shell, restore the environment by running these commands from `epic-stack/`.

```bash
source build/venv/bin/activate
source build/compiler/env.sh
```

To build Epic in a different directory, use `BUILD_DIR=/path/to/build ./compiler/build.sh` and source `env.sh` from that directory.

## Offline kernel simulation

The [first tutorial](tutorial.md) runs on the host CPU. To estimate execution time on an SSD, Epic can simulate the code assigned to each accelerator. Each such unit of work is called a *kernel*.

The two examples below are independent. The [near-flash processor (NFP) example](#nfp) uses gem5 to simulate RISC-V code. The [neural processing unit (NPU) example](#npu) uses ONNXim to time an ONNX graph.

For each simulator you use, build its `epic` branch and install the Python driver in Epic's virtual environment. Use `pip install -e` so the driver can find the binary and configuration files in its source tree. The examples assume neighboring checkouts. Adjust the paths if yours are elsewhere.

### NFP

The local build targets x86, so we also need a compiler that can generate RISC-V code for gem5. Install Clang, `llc`, and `opt` from LLVM 23.1.7 with RISC-V support, along with bare-metal RISC-V GCC and newlib. Adjust the two paths below to match your installation, then build gem5 with SCons.

```sh
sudo apt install scons m4 zlib1g-dev
export EPIC_CROSS_LLVM="$PWD/../toolchains/clang-23.1.7"
export EPIC_RISCV_ELF="$PWD/../sim/riscv-elf"
(cd ../epic-gem5 && scons -j8 build/RISCV/gem5.opt)
python3 -m pip install -e ../epic-gem5/util
```

### Record and replay a call

Simulating kernels can take much longer than running the rest of a program. To avoid repeating the simulation every time we run the program, we can **record** the kernel timings, memory operations, and outputs for one call in a trace. During **replay**, the runtime executes the control code and uses the recorded results and timings for the accelerator kernels. We can use the same recording locally and on an [emulated SSD in FEMU](femu.md).

We'll try this with [`scan_stats32`](../workloads/scan.py#L23-L29), which reads a file of unsigned 32-bit integers and returns their maximum, minimum, and sum. Start a Python session in `epic-stack/`, record one call on the 32-channel model, and save the input for replay.

```python
import numpy as np
from tools.sim.kernel_trace import record
from workloads.scan import scan_stats32

data = np.arange(65536, dtype=np.uint32)
record(scan_stats32, {"file_data": data}, "build/scan.trace", model="config/models/csd-32ch.json",
       profile="config/profiles/scan.json", build_dir="build/trace")
data.tofile("build/trace/file_data.bin")
```

The [recorder](../tools/sim/kernel_trace.py) computes the scan result on the host and samples worker timings with gem5. It saves the trace in `build/scan.trace` and the simulated drive's resource table in `build/trace/compile/resources.json`. During replay, the runtime uses this table to determine which processors, memories, and flash channels to model.

Save the following program as `build/replay.py`. It takes the input file path as an argument so we can use the same program later inside the FEMU guest.

```python
import sys
import epic
from workloads.scan import scan_stats32

result = epic.compile(scan_stats32, csd_model="config/models/csd-32ch.json",
                      profile="config/profiles/scan.json")
scan = epic.Device().load(result)
print(scan(sys.argv[1]))
scan.device.release_file(sys.argv[1])
```

Run the script in a fresh process with the resource table and trace we just saved. `EPIC_HOST_TIMED` enables the timing model, and `EPIC_HOST_TIMINGS` names the output file.

```bash
EPIC_HOST_TIMED=1 EPIC_HOST_TIMINGS=build/scan.jsonl \
EPIC_HOST_RESOURCES=build/trace/compile/resources.json EPIC_HOST_TRACE=build/scan.trace \
    python3 build/replay.py build/trace/file_data.bin
cat build/scan.jsonl
```

The scan returns `[65535 0 2147450880]`. To see how long the call took, look at `device_ns` in `scan.jsonl`. It measures the time the device runtime spent executing the call in nanoseconds, excluding Python setup and compilation.

Replay returns the recorded output without checking the contents of the input file. If you change the input, profile, or model, record a new trace.

<details>
<summary>Inspect a worker trace</summary>

The recording directory also contains the data needed to simulate individual workers. To examine how the workers spent their time, replay launch 0 twice and inspect `build/nfp/0/worker-events.csv`.

```sh
python3 -m epic_gem5 --compile build/trace/compile --dump build/trace/dump --out build/nfp --runs 2 0
```

The driver checks the final contents of shared local memory. The compute intervals in the trace exclude time spent waiting for transfers and DMA descriptors.

</details>

### NPU

For each NPU kernel, Epic generates an ONNX graph describing the operations in the kernel. The recorder uses the ONNX reference evaluator to compute the outputs and ONNXim to estimate how many cycles the operations take. If we're interested in just one kernel, we can time its graph without recording the whole call.

We'll use the first kernel in [`extreme_cls_topk`](../workloads/inference.py#L66-L84). This classifier considers many possible labels for each query. To narrow the search, it first projects the query into a smaller vector. It then uses that vector to estimate scores and select the highest-scoring labels.

We'll time the projection for a batch of two queries. First, follow the host CMake build instructions in `epic-onnxim/README.md`. Then return to `epic-stack/` to install the driver, compile the workload and pass the first ONNX graph to ONNXim. The workload also includes a near-flash kernel, so we'll use `BuildMode.HOST` to compile that kernel for the host. This lets us extract the graph without a RISC-V toolchain.

```sh
python3 -m pip install -e ../epic-onnxim/scripts
python3 - <<'PY'
import epic
from epic.driver.compilation import BuildMode
from workloads.inference import extreme_cls_topk

epic.compile(extreme_cls_topk, mode=BuildMode.HOST, stop_after="backend",
             csd_model="config/models/csd-32ch.json", profile="config/profiles/extreme_cls.json",
             build_dir="build/extreme_cls_topk")
PY
echo '[{"graph":"build/extreme_cls_topk/extreme_cls_topk_task_0_kernel.onnx","dims":{"arg_2":2}}]' |
    python3 -m epic_onnxim --out build/npu
```

Here, `arg_2` in `dims` binds the batch size to 2. For a static graph, pass `{}` as `dims`. The driver reports `total_cycles` for the graph and writes per-layer statistics under `build/npu/stats`.
