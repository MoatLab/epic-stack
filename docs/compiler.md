# Reading a compiled plan

In the [first tutorial](tutorial.md), we counted the integers in a file that exceeded a threshold. In a recommendation query, each candidate has to pass several tests. We'll follow a comparison over a single column through the compiler to see how the SSD can check four columns in one scan.

## The recommendation query

A recommendation service ranks a set of candidates for each user. It first filters out candidates that fail the user's criteria, then scores the remaining candidates against a query vector.

The [`hybrid_recsys` function](../workloads/inference.py#L44-L58) takes two tables stored on flash. Row `i` in both tables describes the same candidate, so the two table types share a dynamic dimension, `num_candidates`. Each row of the metadata table holds 64 integer attributes. The corresponding row of the second table holds an *embedding*, a vector of 512 numbers used to compute the candidate's score.

```py
@epic.offload
def hybrid_recsys(candidates_metadata: i32[num_candidates, 64].at(flash),
                  candidates_embeddings: f16[num_candidates, 512].at(flash),
                  query: f16[512].at(host),
                  filter_rules: i32[10].at(slm), num_rules: i32) -> f16[num_candidates]:
    mask = epic.ones(num_candidates, dtype=bool)

    for i in epic.range(num_rules):
        rule_id = filter_rules[i]
        rule_mask = candidates_metadata[:, rule_id] > 0
        mask = mask & rule_mask

    filtered_embeddings = epic.where(mask, candidates_embeddings, 0)
    scores = filtered_embeddings @ query

    return epic.compact(scores, mask)
```

Each entry in `filter_rules` identifies a metadata column whose value must be positive. The rules stay in shared local memory (`slm`) on the drive. For each request, the host supplies the query vector and the number of rules to apply. You can [try two requests with the same rules](runtime.md#reusing-filter-rules) on a CPU.

Initially every candidate is eligible. Each iteration of the loop clears the mask entries for candidates that fail the current rule. By the end, `mask[i]` is true only if candidate `i` passed every test.

We use the mask twice. First, `epic.where` zeros the embeddings of rejected candidates before `@` computes the dot product of each row with the query. Then [`epic.compact`](language.md#packing-matches) uses the mask to collect the matching scores and row numbers, just as it collected the matching integers and their positions in the file scan.

We'll compile this function for a [32-channel SSD](machine.md#reference-models) with one near-flash processor (NFP) per channel. In the resulting plan, the NFPs filter and score the candidates, and an ARM core collects the results.

## The loop over rules

Start with `candidates_metadata[:, rule_id]`. This slice selects one column across all rows. The file stores complete rows together, so even a single column spans every page. With four rules, scanning the file once per rule would read every page four times.

To see how many reads the loop actually needs, we'll trace that slice through three phases of compilation. In the first tutorial, `plan.ir` showed the output of the last phase we ran. Here we'll use `ir_at` to inspect the same program before scheduling (`normalize`), after scheduling (`schedule`), and after the compiler has inserted the flash reads and waits (`latency`).

Start a Python session in `epic-stack/` and import the function above from `workloads.inference`. We'll compile it with a [profile](scheduling.md#profiles) of four rules and 1,048,576 candidates.

```python
import epic
from workloads.inference import hybrid_recsys

result = epic.compile(hybrid_recsys, csd_model="config/models/csd-32ch.json",
                      profile="config/profiles/hybrid_recsys.json",
                      build_dir="build/hybrid_recsys", stop_after="latency")
print(result.ir_at("normalize"))
```

Epic prints its intermediate representation (IR) in MLIR syntax. Names beginning with `%` denote values. In the function signature, `%arg0` is the metadata table, and Epic has added `%arg5` for its row count, `num_candidates`. In the excerpt below, `scf.for` corresponds to the Python loop and `tensor.extract_slice` to `candidates_metadata[:, rule_id]`.

```text
%3 = scf.for %arg6 = %c0 to %0 step %c1 … {
  …
  %extracted_slice = tensor.extract_slice %arg0[0, %12] [%arg5, 1] [1, 1] …
```

The three pairs of brackets give the starting indices, sizes, and strides. The slice starts at row zero and column `%12`, the column selected by the current rule. Its size is `[%arg5, 1]`, so each iteration of the loop still selects one column spanning the entire file.

## Streams

Each page already contains every column for the rows it holds. If we move the loop over rules inside a loop over pages, we can check all four rules before moving on to the next page.

```text
Before scheduling                 After scheduling
for each rule                     for each page of metadata
    test a column of the table        for each rule
                                          test a column of this page
```

Epic represents the new outer loop as a **stream**. A stream splits a tensor into chunks and runs the same computation on each chunk. Its header tells the workers how to divide the work and read the data. Working a chunk at a time lets an NFP scan a table much larger than its own memory.

Here the compiler chooses one page per chunk. Each metadata row contains 64 four-byte integers, so a 4 KiB page holds 16 rows. Look for `epic.stream %arg0` in the scheduled IR.

```python
print(result.ir_at("schedule"))
```

The stream header specifies 16 rows per chunk (`chunk(16)`) and 32 workers (`num_workers(32)`). Each worker runs on one NFP and reads pages directly from flash (`read(page)`).

```text
%3 = epic.stream %arg0 … chunk(16) num_workers(32) read(page) … {
^bb0(%arg6: index, %arg7: tensor<?x64xi32>, …):
  …
  %dim = tensor.dim %arg7, %c0_0 …
  …
  %10 = scf.for %arg9 = %c0 to %0 step %c1 … {
    …
    %extracted_slice = tensor.extract_slice %arg7[0, %11] [%dim, 1] [1, 1] …
```

Find `tensor.extract_slice` again inside the rule loop. Its input has changed from `%arg0`, the whole table, to `%arg7`, the current chunk. The slice now spans only `%dim` rows, the number of rows in that chunk.

You can see where the worker reads those rows in `build/hybrid_recsys/latency.mlir`. Before the rule loop, `epic.ppn_read @arg0` starts a page read into a local buffer that holds 16 rows. Once `epic.ppn_wait` returns, each iteration of the loop selects a column from the same buffer. All four rules share one flash read.

## Flash access

After filtering, the workers leave the mask in shared local memory (SLM). The scoring step uses it to decide which pages of the embedding table to read. Each embedding contains 512 two-byte values, so four rows fit on a page. That's why the stream over `%arg1` has `chunk(4)` in its header.

### Assigning pages to workers

Each NFP reads pages from its own channel. The compiler knows each page's position in the file, but the SSD can move a page to a different channel between calls. Epic therefore assigns pages to workers at launch.

Suppose the first three pages of the embedding file are on channels 2, 0, and 2. NFP 2 processes pages 0 and 2, while NFP 0 processes page 1. Each worker writes its scores at the original row positions, so the scores still line up with the mask.

### Skipping pages

Each embedding page corresponds to four entries in the mask. With `1011`, the NFP needs three rows and reads the whole page. With `0000`, it can skip the read entirely. In `latency.mlir`, the scoring kernel checks `epic.cond_page_selected` before issuing `epic.ppn_read`.

The [128 candidates in the Python example](runtime.md#reusing-filter-rules) occupy 32 embedding pages. Keeping every other row requires all 32 pages. Keeping the first 64 rows requires just 16. Both filters have a 50% match rate.

At compile time, Epic has only an estimate of the match rate. It doesn't know how the matches will be distributed across pages. If each row independently matches with probability `p`, the chance that all four rows on a page fail is `(1 − p)⁴`. At a 50% match rate, that works out to one skipped page in 16, so Epic estimates 30 reads for either arrangement.

## Tasks and kernels

Consider the first four candidates. Their embeddings fill one page, while their metadata shares a page with twelve other candidates. The two pages can be on different channels, so the worker about to read the embeddings may need mask entries from another worker. In this plan, Epic waits for all workers to finish filtering before it starts scoring.

A stream describes the computation over the whole table. Epic turns the body of each stream in this plan into a **kernel** that each worker runs on its share of the data. A **task** running on ARM launches the workers with `epic.dispatch_kernel` and waits for the group with `epic.await_kernel`.

```python
for line in result.ir_at("latency").splitlines():
    if "epic.dispatch_kernel" in line or "epic.await_kernel" in line:
        print(line.strip())
```

The output contains three pairs of launches and waits. Here are the last two, with the argument lists omitted.

```text
%16 = epic.dispatch_kernel @task_0_kernel_0(…) num_workers(32) async …
epic.await_kernel %16
%18 = epic.dispatch_kernel @task_0_kernel_1(…) num_workers(32) async …
epic.await_kernel %18
```

The first task, `task_0`, begins by launching eight workers to initialize the mask in SLM. This step reads no flash pages, so the compiler can divide the mask among workers independently of the flash channels. Filtering and scoring each use 32 workers, one per channel.

In the excerpt, `%16` identifies the group that filters the metadata. The wait on `%16` suspends the task until all 32 workers have finished. ARM can run other tasks in the meantime. When `task_0` resumes, it launches the scoring kernel and waits for the new group, `%18`, to finish.

Once the scores are ready, a second task, `task_1`, runs `epic.compact` on ARM to collect the matching scores and row numbers.

If few candidates match, the NFPs could save space by packing the results themselves. In the [next example](scheduling.md), we'll change the expected match rate and see when Epic makes that choice.

<details>
<summary>Compilation phases available through result.ir_at()</summary>

Each phase writes a corresponding `.mlir` file in the build directory. Set `stop_after` to the last phase you want to inspect. Even `stop_after="backend"` stops before Epic links the program. To load the program with `device.load`, omit `stop_after`. Running a plan with accelerator kernels locally also requires a [recorded trace](toolchain.md#offline-kernel-simulation).

| Phase | What to look for |
|---|---|
| `frontend` | Tensor shapes and input locations |
| `normalize` | Dimension expressions and arithmetic precision |
| `schedule` | Processor choices, fused operations and streams |
| `tasks` | Task dependencies and kernel bodies |
| `bufferize` | Buffers in shared and local memory |
| `flash` | Flash reads, data transfers and kernel launches |
| `latency` | Independent work between a launch and its wait |
| `layout` | Shared and per-worker storage requirements |
| `backend` | Target code and the generated [C handler](runtime.md#calling-from-c) |

</details>
