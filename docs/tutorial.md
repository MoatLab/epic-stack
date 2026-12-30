# Counting values in a file

Suppose we want to count how many integers in a file are greater than 90. A NumPy program would read the file into host memory to compare the values. With Epic, we can scan the file on the SSD and send just the count back to the host.

We can develop and test the program on a CPU using Epic's local runtime. After [building Epic](toolchain.md), create `build/first.py` in `epic-stack/` and append the following Python blocks as you go.

## Count the matches in NumPy

We'll use NumPy to compute the expected count on the same data we'll give to Epic. The array below repeats the integers 0 through 99 ten thousand times. Nine values in each repetition exceed 90, giving us 90,000 matches in all.

```python
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import epic
from epic.type_system import flash, i32

values = np.arange(1_000_000, dtype=np.int32) % 100
cutoff = 90
mask = values > cutoff
expected = np.count_nonzero(mask)
assert expected == 90_000
```

The comparison `values > cutoff` produces a boolean array, or *mask*, with one entry per integer. We can use the same expression in Epic. To count the matches, we'll convert the mask to integers and add them up. Each true entry contributes 1 to the sum.

## Define an Epic function

We want the scan to work on files of different lengths, so we declare the length `n` with `epic.dynamic_dim()`. The `@epic.offload` decorator marks the function for compilation.

```python
n = epic.dynamic_dim()

@epic.offload
def count_above(values: i32[n].at(flash), cutoff: i32) -> i32:
    mask = values > cutoff
    return epic.sum(mask.to(i32))
```

The annotation `i32[n].at(flash)` tells Epic that `values` is a vector of `n` signed 32-bit integers stored on flash. The cutoff and the result are both scalars, so we give only their type, `i32`.

Epic checks the function as soon as Python defines it. Even before we compile it, we can call `count_above` directly on our array. Epic's interpreter uses NumPy to evaluate the function.

```python
assert count_above(values, cutoff) == expected
```

## Compile the scan

The loop that scans the file is implicit in `values > cutoff`. To decide how to divide the work, the compiler needs to know which processors the SSD has and how much data we expect to scan.

We'll start with an [SSD model](../config/models/arm-only.json) that has eight ARM cores. For this local run, Epic compiles the work assigned to those cores for our host CPU.

Since `i32[n]` leaves the file length open, we give the compiler an estimate in a [workload profile](scheduling.md#profiles). We'll use our array of one million integers as a typical input.

```python
out = Path("build/count_above")
out.mkdir(exist_ok=True)
profile = out / "profile.json"
profile.write_text(json.dumps({"bindings": {"n": values.size}}))

result = epic.compile(count_above, csd_model="config/models/arm-only.json",
                      profile=profile, build_dir=out / "arm")
```

## Call the compiled function

`epic.compile` writes the program to `build/count_above/arm/`. We load it with `device.load` and name the resulting function `run`.

Earlier we passed a NumPy array directly to `count_above`. The compiled function expects a file for the argument we marked `.at(flash)`, so we'll write the same array to disk and pass its path to `run`.

```python
device = epic.Device()
run = device.load(result)

path = out / "values.bin"
values.tofile(path)
count = run(path, cutoff)
assert count == expected
print(count)
```

Run the program from `epic-stack/`.

```bash
python3 build/first.py
```

The program prints `90000`. Both the interpreted and compiled versions of the scan agree with NumPy.

## Scanning a shorter file

So far, the file length has matched the estimate in the profile. To see which one determines how many values `run` reads, we'll keep the compiled program and give it a file containing just the first 50,000 elements. Append these lines to `build/first.py`.

```python
short = out / "short.bin"
values[:50_000].tofile(short)
assert run(short, cutoff) == 4_500
device.release_file(short)
```

This time we get 4,500 matches without passing a new length or recompiling. Epic can infer `n` from the file size because NumPy's `tofile` writes raw bytes without a header. Each `i32` occupies four bytes, so Epic divides the file size by four to get the number of elements.

Passing a path [registers the file](runtime.md#file-inputs) with the device for reuse. We release the short file after the call and keep the original file registered for the next example.

## Return the matching values

Let's return to the original file and retrieve the 90,000 matching values along with their positions. We can reuse the comparison from `count_above` to build the mask. [`epic.compact`](language.md#packing-matches) collects the matches in file order.

```python
@epic.offload
def values_above(values: i32[n].at(flash), cutoff: i32) -> i32[n]:
    return epic.compact(values, values > cutoff)

result = epic.compile(values_above, csd_model="config/models/arm-only.json",
                      profile=profile, build_dir=out / "packed")
find = device.load(result)
packed, positions, matches = find(path, cutoff)
device.release_file(path)
```

We declared the result as `i32[n]` because all `n` values could match. In this file, only 90,000 do. When a function returns `epic.compact`, the caller also receives the positions of the matches and their count. That's why we unpack three results from `find`.

Python masks the unused entries in both arrays. We can use `.compressed()` to compare the valid entries with NumPy's results. To see where the values and positions begin to differ, we'll print the last match in the first group of 100 integers and the first two matches in the next group.

```python
np.testing.assert_array_equal(packed.compressed(), values[mask])
np.testing.assert_array_equal(positions.compressed(), np.flatnonzero(mask))
print(matches, packed[8:11], positions[8:11])
```

Run `python3 build/first.py` again. The new line of output is `90000 [99 91 92] [99 191 192]`. The first group ends with 99 at position 99. The next two matches come from the second group, so their positions are 100 greater than their values.

## Compiling for shorter files

The program we compiled for a million integers gave the right answer for the shorter file too. If most files contain only 50,000 integers, the compiler might choose a different way to scan them. We'll compile `count_above` with both estimates and compare the plans.

To give the compiler a choice of processors, we'll use the [32-channel model](machine.md#reference-models). It has 32 independent paths to flash. Each channel has a near-flash processor (NFP) that can count matches as it reads the data. Alternatively, the drive can transfer the data to shared memory and run the scan on its ARM cores.

The compiler chooses between these approaches during *scheduling*. We can stop there with `stop_after="schedule"` and inspect the intermediate representation (IR) in `plan.ir`. In the IR, `epic.stream` is the loop that processes the file in chunks, and `%arg0` is our first argument, `values`.

Append the following block to `build/first.py` and run it again. It prints the loop header for each profile.

```python
for size in (1_000_000, 50_000):
    path = out / f"{size}.json"
    path.write_text(json.dumps({"bindings": {"n": size}}))
    plan = epic.compile(count_above, csd_model="config/models/csd-32ch.json",
                        profile=path, build_dir=out / str(size), stop_after="schedule")
    for line in plan.ir.splitlines():
        if "epic.stream %arg0" in line:
            print(size, line.strip())
```

Two fields in each header tell us how the SSD reads the file and where it runs the loop.

```text
1000000  … read(page)     … epic.placement = "nfp"
50000    … read(transfer) … epic.placement = "arm"
```

For a million integers, Epic chooses `read(page)`. Each NFP scans the pages on its own channel. At 50,000 integers, the plan switches to `read(transfer)` and the ARM cores scan the data in shared memory. The file size still determines how many integers the program reads, but the estimate in the profile has changed both where the scan runs and how the data gets there.

The [next example](compiler.md) follows a similar loop through the compiler for a recommendation query. To use the original scan in a C application, see [calling Epic from C](runtime.md#calling-from-c).
