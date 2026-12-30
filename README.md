<img src="assets/epic-logo.svg" width="160" alt="Epic">

Epic is a software stack for efficient in-storage computing. It compiles
Python-like functions for heterogeneous SSDs with ARM cores, near-flash
processors (NFPs), and neural processing units (NPUs).

[Paper](https://arxiv.org/abs/2609.19206) · [Getting started](#getting-started) · [Documentation](#documentation) · [Citation](#citation)

Processing data on an SSD can reduce traffic to the host, but moving data
*within* the drive can still be expensive. An NFP can read pages directly from
its flash channel. An NPU can multiply matrices faster, but it must first fetch
the data through shared local memory (SLM). Whether that transfer pays off
depends on how often the NPU can reuse each block and how many NFPs could
process different blocks in parallel. **Epic optimizes the entire function**,
taking into account where each operation gets its inputs and where its results
are needed next.

## How Epic works

In a function marked with `@epic.offload`, the type of each tensor input
specifies where the data resides. For example, `.at(flash)` tells Epic that a
table is stored on flash but leaves the choice of processor open. A function
can return a reference to data on the SSD so later calls can reuse it without
copying it to the host.

In our [multi-query attention example](docs/machine.md), eight queries share
the same keys and values on flash. The eight-channel plan favors the NPU
because it can reuse each block across all eight queries. With 32 channels, the
NFPs can process enough blocks in parallel to outweigh that advantage.

![The same attention function compiled for two SSDs. On eight channels the NPU reads keys and values through SLM. On 32 channels each NFP reads its own flash pages.](assets/attention-placement.svg)

<p align="center"><sub>Changing only the SSD model moves both matrix products from the NPU to the NFPs. Softmax stays on ARM.</sub></p>

Epic's MLIR-based compiler chooses the processors and schedules the work.
The runtime completes the plan once it knows where the pages are stored.

1. **Choose kernel boundaries and processors.** Fusing two operations into one
   unit of execution, or *kernel*, can save a write to shared memory and a
   subsequent read. Only processors that support both operations can run the
   fused kernel.
   The compiler evaluates **placement and fusion together**, using the SSD model
   and a workload profile to estimate execution time, including data transfers
   and contention for shared resources.
2. **Overlap flash I/O with computation.** The compiler turns the selected plan
   into asynchronous tasks that issue reads, launch kernels, and wait for
   results. For example, a near-flash worker can prefetch the next page while
   processing the current one.
3. **Assign pages at launch.** For near-flash kernels, the compiler divides the
   work by channel. Since the SSD can move pages between channels, the runtime
   looks up their current locations at each launch and assigns each NFP the
   pages on its channel.

## Getting started

You can try Epic on Linux **without a computational SSD or a simulator**.
[Build Epic](docs/toolchain.md), then follow the [first tutorial](docs/tutorial.md)
to run a file scan on your CPU and check the result against NumPy. You'll compile
the same scan for a heterogeneous SSD model and see how the expected file size
affects the compiler's choice of processor.

## Documentation

### Programming in Epic

* [Language reference](docs/language.md)
* [Keeping data on the device across calls](docs/runtime.md)
* [Calling C from Epic](docs/external-functions.md)
* [Calling Epic from C](docs/runtime.md#calling-from-c)

### Compiler tutorials

* [Compiling a recommendation query](docs/compiler.md) follows four filter
  rules from Python to a single scan of the candidate table.
* [Scheduling the query](docs/scheduling.md) shows how the expected match
  rate affects whether Epic fuses scoring and packing.
* [Changing the SSD model](docs/machine.md) reproduces the two attention
  plans above and shows how to build your own model.

## Simulation

With [FEMU](docs/femu.md), you can **test an Epic application end to end** and
measure throughput and latency as concurrent offloads and ordinary I/O share
the same drive. The application runs in a Linux VM and sends commands through
the guest's NVMe driver to the Epic runtime on an emulated SSD.

Epic models accelerator kernel execution times offline using gem5 for NFPs
and ONNXim for NPUs. As the application runs, FEMU replays the recorded kernel
outputs and timings. To skip VM setup, you can use
[local replay](docs/toolchain.md#record-and-replay-a-call), which runs the
application and device runtime in the same process.

## Citation

```bibtex
@misc{wang2026epic,
  title         = {Programming In-Storage Computing with Located, Stateful Dataflow},
  author        = {Yuyue Wang and Zhenyu Zhang and Glenn Reinman and Huaicheng Li},
  year          = {2026},
  eprint        = {2609.19206},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2609.19206}
}
```

## Maintainer

Yuyue Wang <yuyue@cs.ucla.edu>
