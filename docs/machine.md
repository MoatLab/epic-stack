# Changing the SSD model

In the [recommendation example](scheduling.md), the processors that scored candidates could read embeddings directly from flash. When a computation uses each block of data several times, it may be worth moving the block to a faster processor. We'll explore that trade-off by compiling multi-query attention for two SSDs.

## Computing attention

In [multi-query attention](../workloads/inference.py#L106-L121), several query vectors (one per head) look up information in the same two tables. Each position in the sequence has a *key* that determines how well it matches a query and a *value* that contributes to the result.

The `mqa` function stores both tables on flash and uses each in one of two matrix products.

```py
attn_logits = (queries @ keys_cache.mT) * scale
# Softmax over each row produces attn_weights.
output = attn_weights @ values_cache
```

The first product compares each query with every key. The function scales the resulting scores and applies softmax to each row to get a set of weights that sum to one. The second product computes a weighted average of the values for each query.

Our [profile](../config/profiles/mqa.json) has eight heads and 65,536 positions. All eight queries use every block of keys and values. Once a block arrives in shared local memory (SLM), a neural processing unit (NPU) can reuse it across all eight heads.

The alternative is to keep the computation close to flash. Each near-flash processor (NFP) reads blocks from its own channel, so adding channels lets more NFPs work on the same query at once. Our two drives have the same NPU but different numbers of channels.

## Locating the two matrix products

Start a Python session in `epic-stack/` and compile `mqa` for the default eight-channel model. The helper below prints two lines for each matrix product. The [stream](compiler.md#streams) shows how the loop reads blocks of keys (`%arg1`) or values (`%arg2`). The `linalg.matmul` line tells us which processor performs the multiplication.

```python
import json
from pathlib import Path

import epic
from workloads.inference import mqa

def show_products(model):
    result = epic.compile(mqa, csd_model=model,
                          profile="config/profiles/mqa.json",
                          build_dir=f"build/{model.stem}-mqa", stop_after="schedule")
    for line in result.ir.splitlines():
        if "epic.stream %arg" in line or "linalg.matmul" in line:
            print(line.strip())

base = Path("config/models/csd-8ch.json")
show_products(base)
```

Both multiplications have `epic.placement = "npu"`, and their loops use `read(transfer)` to bring the blocks into shared memory. To see whether the compiler still favors the NPU when more NFPs can work in parallel, compile again for the 32-channel model.

```python
show_products(Path("config/models/csd-32ch.json"))
```

Both products move to `"nfp"`. The loop header now reads `num_workers(32) read(page)`. Each worker reads the keys or values on its own channel.

In both plans, the first product computes scores from the queries (Q) and keys (K). Softmax stays on ARM and produces the weights (W) that the second product multiplies by the values (V).

![Attention on eight and 32 channels. The two products move together while softmax stays on ARM.](../assets/attention-placement.svg)

## Building a 16-channel model

We know the compiler moves both products to the NFPs at 32 channels. To see whether 16 channels are enough, start with the eight-channel model and double the channel count. The model requires one NFP per channel, so we'll double the NFP count as well.

```python
model = json.loads(base.read_text())
model["name"] = "csd-16ch"
model["flash"]["channels"] = 16
nfp = next(unit for unit in model["compute_units"] if unit["kind"] == "nfp")
nfp["num_cores"] = 16

custom = Path("build/csd-16ch.json")
custom.write_text(json.dumps(model, indent=2))
show_products(custom)
```

For this profile, 16 channels are enough for both products to run on NFPs.

Compare the two loop headers. Only the second loop needs to combine the workers' results. In the first product, each key produces a separate score for each query, so workers can write their scores independently. In the second product, each worker sees only part of the sequence and can therefore compute only part of the weighted sum. The stream over `%arg2` uses `combine([addf])` to add those partial sums.

## Reference models

| Model | ARM cores | NFPs | NPUs | Flash channels |
|---|---:|---:|---:|---:|
| [csd-8ch](../config/models/csd-8ch.json) (default) | 8 | 8 | 1 | 8 |
| [csd-32ch](../config/models/csd-32ch.json) | 8 | 32 | 1 | 32 |
| [arm-only](../config/models/arm-only.json) | 8 | 0 | 0 | 8 |

The two heterogeneous models differ only in the number of flash channels and NFPs. Both use eight dies per channel, 4 KiB pages, a sense latency of 20 µs, and a bandwidth of 2.4 GB/s per channel.

Both models provide 2 GiB of SLM at 25.6 GB/s and a 5 GB/s host link. Each NFP has 256 KiB of local memory. The NPU has 8 MiB of local memory and four 32 × 32 arrays.

Use `arm-only` to [run locally](tutorial.md) without accelerator traces.

To disable a processor, set its `num_cores` to zero. Exactly one enabled processor must coordinate the others by launching their kernels. Set `control` to true for that processor alone.

Specify capacities in bytes, bandwidths in bytes per second, throughput in operations per second, and latencies in seconds. Recompile after changing the model.
