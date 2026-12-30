# Scheduling the recommendation workload

In the [recommendation query](compiler.md#the-recommendation-query), near-flash processors (NFPs) write a *dense* vector of scores to shared local memory (SLM). The score in slot `i` belongs to candidate `i`, so ARM can use the filter mask to pick out the matching scores.

Each NFP could instead send ARM a list of just the matches. A score's position in the list no longer identifies the candidate, so the NFP has to include a row number with each score. That extra space helps explain why Epic chooses the dense vector when half the candidates match and switches to lists when only 10% match.

## Profiles

To compare the two plans, Epic needs an estimate of how many candidates will pass the filter. In a Python session in `epic-stack/`, load the [profile](../config/profiles/hybrid_recsys.json) from the previous example.

```python
import json
from pathlib import Path

import epic
from workloads.inference import hybrid_recsys

profile = json.loads(Path("config/profiles/hybrid_recsys.json").read_text())
print(profile)
```

```text
{'bindings': {'num_candidates': 1048576, 'num_rules': 4}, 'selection_rates': {'num_candidates': 0.5}}
```

In the [file scan](tutorial.md#compile-the-scan), we used `bindings` to specify a typical file length. Here we use it to specify the number of candidates and the number of rules. The additional field `selection_rates` tells Epic that we expect half the candidates to pass all four rules.

## Changing the match rate

We'll compile the same function twice and look at where Epic puts `epic.compact`, the operation that collects the matches. If it runs after the scoring loop, the workers must first write all the scores to SLM. If it runs inside the loop, each worker can pick out the matches as it goes.

The helper below changes only the expected match rate and saves each profile alongside its plan. We'll compile through the `flash` phase so we can inspect the data transfers as well.

```python
def compile_plan(percent):
    out = Path(f"build/hybrid_recsys-{percent}")
    out.mkdir(exist_ok=True)
    profile["selection_rates"]["num_candidates"] = percent / 100
    path = out / "profile.json"
    path.write_text(json.dumps(profile))
    return epic.compile(hybrid_recsys, csd_model="config/models/csd-32ch.json",
                        profile=path, build_dir=out, stop_after="flash")

dense = compile_plan(50)
print(dense.ir_at("schedule"))
```

Find the last [`epic.stream`](compiler.md#streams), the loop over embeddings. At the expected match rate of 50%, this loop writes a dense vector of scores. The excerpts below omit types and shorten operand lists.

```text
%5 = epic.stream %arg1 … chunk(4) … {
  …
}
%8:3 = epic.compact ins(%3, %5 …) …
```

After the loop, `epic.compact` reads the mask (`%3`) and the score vector (`%5`). The `:3` in `%8:3` tells us that the operation returns three results. They are the matching scores, their original row numbers, and the match count.

Now lower the expected match rate to 10% and look for `epic.compact` again.

```python
sparse = compile_plan(10)
print(sparse.ir_at("schedule"))
```

At 10%, `epic.compact` appears inside the scoring loop. The compiler has *fused* scoring and packing. The new `packs` clause tells us that each NFP writes a list of matching scores and row numbers for its own channel.

```text
%7:3 = epic.stream %arg1 … packs(…) … chunk(4) … {
  …
  %12:3 = epic.compact ins(%arg10, %10 …) …
  …
}
```

The stream itself now returns all three results. Since each channel produces a separate list, ARM still has to merge the lists. To see where that happens, print `sparse.ir_at("flash")` and look for `epic.merge_sparse`.

For 100 candidates, a dense vector of two-byte scores takes 200 bytes regardless of how many candidates match. Packing adds a four-byte row number to each score we keep. With 50 matches, the lists take 300 bytes, but with ten matches, they take just 60 bytes.

![At 50% the NFPs send dense scores. At 10% they send packed scores and row numbers.](../assets/recommendation-fusion.svg)

The bars count only the scores and row numbers written to SLM. The compiler also accounts for the work of building and merging the lists.

## Fusing the mask and the dot product

Fusing scoring and packing changes what the NFPs send to ARM. A separate fusion decision affects how the NFPs *compute* the scores. In the same 10% plan, these two lines of Python describe what each NFP does with a page of embeddings.

```py
filtered_embeddings = epic.where(mask, candidates_embeddings, 0)
scores = filtered_embeddings @ query
```

Taken literally, the first line writes four filtered embeddings to a temporary buffer, and the second reads them back. But the dot product uses each filtered element only once. The compiler can **fuse** the two operations into one loop and apply the mask just before each multiplication. That saves a page-sized buffer (4 KiB) per worker.

In `sparse.ir_at("schedule")`, find `arith.select` inside the scoring stream. It chooses between an embedding element and zero. The next instruction multiplies the selected value (`%14`) by the corresponding query element, and the addition accumulates the product. All three instructions run in the same loop (`linalg.generic`).

```text
%14 = arith.select %in, %in_1, %cst : f16
%15 = arith.mulf %14, %in_2 : f16
%16 = arith.addf %out, %15 : f16
```

<details>
<summary>Compare the two estimates in the search report</summary>

The final plan shows the fused loop. To see which alternatives the scheduler considered, run it again with reporting enabled. From `epic-stack/`, use `epic-opt`, Epic's command-line tool for transforming IR, on the file saved just before scheduling.

```bash
out=build/hybrid_recsys-10
build/compiler/bin/epic-opt "$out/normalize.mlir" \
    --csd-model=config/models/csd-32ch.json --profile="$out/profile.json" \
    "--epic-phase-schedule=search-report=$out/search.jsonl" -o "$out/plan.mlir"
```

In each round of the search, called a *sweep*, the scheduler compares several possible changes to the plan. For this profile, the starting plan assigns scoring to the neural processing unit (NPU). In the first sweep, the scheduler considers moving scoring to another processor, either on its own or fused with the mask operation.

Back in the same Python session, group the first sweep's evaluations by the kind of change the scheduler tried. The `node` and `unit` moves change only where operations run. A `fusion` move combines operations and can also change where they run.

```py
report = Path("build/hybrid_recsys-10/search.jsonl")
records = [json.loads(line) for line in report.read_text().splitlines()]
first = [r for r in records if r["kind"] == "evaluation" and r["sweep"] == 1]
for moves in (("node", "unit"), ("fusion",)):
    ns = min(r["runtime_ns"] for r in first if r["move"] in moves and "runtime_ns" in r)
    print(f"{ns / 1e6:.3f} ms")
```

Among the first sweep's placement changes, the best estimated runtime for the whole call is 17.882 ms. The best estimate among the fusion moves is 15.523 ms, 13.2% lower at the same 10% match rate.

</details>

So far we've kept the SSD fixed and varied the expected match rate. In the [attention example](machine.md), we'll keep the workload fixed and vary the number of flash channels.
