# Keeping data on the device

If two calls increment the same counter on the SSD, the second call should pick up where the first left off. We'll call the same program twice with a NumPy array, then repeat the experiment with a key to an object on the drive.

## Passing an array

Our counter is a one-element array. We use `.at(slm)` to place it in the SSD's shared local memory (SLM) and `.mut()` to allow updates. As in the [first tutorial](tutorial.md), we'll start by calling the function directly.

With the [build environment](toolchain.md#build-and-check-epic) active, save the counter examples in `build/counter.py` and run `python3 build/counter.py` from `epic-stack/`.

```python
from __future__ import annotations

import numpy as np
import epic
from epic.type_system import i32, slm

@epic.offload
def increment(x: i32[1].at(slm).mut()) -> i32:
    x[0] += 1
    return x[0]

counter = np.array([0], dtype=np.int32)
print(increment(counter), counter[0])
```

The interpreter updates `counter` directly, so both the return value and the array entry are 1.

Now compile `increment` and call it twice with the same array.

```python
device = epic.Device()
result = epic.compile(increment, csd_model="config/models/arm-only.json",
                      build_dir="build/increment")
run = device.load(result)

print(run(counter), counter[0])
print(run(counter), counter[0])
```

```text
2 1
2 1
```

Both calls return 2, yet `counter[0]` stays at 1. When we pass a host array for an SLM argument, Python uploads a fresh copy for each call. The first increment changes only the copy on the SSD, so the second call starts from 1 again.

## Passing a device key

To keep the update across calls, upload the array once with `device.upload`. Pass the key it returns to both calls so they update the same object.

```python
key = device.upload(counter)
print(run(key))
print(run(key))

saved = np.empty_like(counter)
device.read_into(key, saved)
print(saved)
device.release(key)
```

```text
2
3
[3]
```

The first call leaves the counter at 2 on the SSD. The second picks up from there and returns 3. We then copied the final value into `saved` with `read_into` and freed the object on the SSD with `release`.

Here `np.empty_like(counter)` gives `read_into` a writable, C-contiguous array of exactly the right size. If you don't know the size in advance, use `device.read(key)` to get the contents as a `bytearray`.

## Returning a device key

We used `device.upload` because our counter started out as a NumPy array. If another Epic function creates the counter, we can keep it on the drive and pass its key directly to `run`. Returning `x.ref` saves a copy of `x` on the SSD and gives the caller the key to that copy.

```python
@epic.offload
def make_counter(start: i32) -> i32[1]:
    x: i32[1] = start
    return x.ref

result = epic.compile(make_counter, csd_model="config/models/arm-only.json",
                      build_dir="build/make_counter")
create = device.load(result)
key = create(40)
print(run(key), run(key))
device.release(key)
```

The two calls print `41 42`. Only the key passes through Python between `create` and `run`. Calling `make_counter(40)` in the interpreter would give us an array.

### Asynchronous calls

So far, each call to `run(key)` has blocked Python until the device returned the count. To do other work while the device increments the counter, we can supply a destination for the count (`dst`) and call `submit`. It returns a function we can call when we need the result.

```python
key = create(40)
dst = np.empty((), dtype=np.int32)
wait = run.submit(key, dst)
wait()
assert dst.item() == 41
device.release(key)
```

The device can still access the counter and the result buffer until `wait()` returns. Keep both alive and call `wait()` once on the submitting thread before reading `dst`. If several calls update shared state, use [`epic.lock`](language.md#locking) to group updates that must happen together.

## File inputs

For a file on flash, passing the same path is enough to reuse the data. In the [file scan](tutorial.md#call-the-compiled-function), `run(path, cutoff)` counted the matches and `find(path, cutoff)` retrieved them from the same file.

The first call registers the file with the device. The local runtime saves a snapshot, while [FEMU](femu.md) records which blocks on the drive hold the file. You can also register the file explicitly with `device.register_file(path)` and pass the returned handle to both functions.

Before changing, replacing, or deleting the file, release the binding with `device.release_file(path)` or `device.release_file(handle)`.

### Reusing filter rules

A recommendation service can reuse both files and SLM objects across queries. In this example, we'll call [`hybrid_recsys`](compiler.md#the-recommendation-query) twice with the same candidates and filter rules. Only the query vector changes.

Start a new Python session in `epic-stack/` and create the two files that hold the candidate data. Each candidate has one row of attributes in `metadata.bin` and a vector of 512 ones in `embeddings.bin`.

```python
import numpy as np
import epic
from workloads.inference import hybrid_recsys

metadata = np.ones((128, 64), dtype=np.int32)
metadata[::2, 0] = 0
metadata.tofile("build/metadata.bin")
np.ones((128, 512), dtype=np.float16).tofile("build/embeddings.bin")
```

Each filter rule names a column in which the candidate must have a positive value. The function takes a vector of ten column numbers and a separate argument, `num_rules`, that tells it how many to use. As in the [compiler example](compiler.md#the-loop-over-rules), we'll apply the first four rules (columns 0 through 3). Since column 0 is zero on even rows, only odd rows pass.

```python
result = epic.compile(hybrid_recsys, csd_model="config/models/arm-only.json",
                      profile="config/profiles/hybrid_recsys.json", build_dir="build/local")
device = epic.Device()
recommend = device.load(result)

rules = device.upload(np.arange(10, dtype=np.int32))
for value in (1, 2):
    query = np.full(512, value, dtype=np.float16)
    scores, rows, count = recommend(
        "build/metadata.bin", "build/embeddings.bin", query, rules, num_rules=4
    )
    assert rows.compressed().tolist() == list(range(1, 128, 2))
    print(count, scores[0])
device.release(rules)
device.release_file("build/metadata.bin")
device.release_file("build/embeddings.bin")
```

The two calls print `64 512.0` and `64 1024.0`. The same 64 candidates pass the filter both times. Each score is the dot product of the query vector and a vector of 512 ones, so doubling the query doubles every score.

Both calls use the same key to read the rules, which remain on the SSD until `device.release(rules)`. Each call creates its own filter mask and discards it after collecting the scores.

## Calling from C

Run the [first tutorial](tutorial.md) to generate `count_above.so` and `count_above_handler.c` in `build/count_above/arm/`. The `.so` contains the compiled program, and `count_above_handler.c` provides its host-side C interface. In Python, we loaded the program with `device.load` and called it with `run(path, cutoff)`. In C, we load the program with `epic_csd_load`, prepare the two arguments, and pass a pointer to receive the result.

Save this example as `build/first.c`. Include the handler in only one translation unit.

```c
#include "count_above_handler.c"

int main(void) {
    int fd = epic_host_csd_fd();
    int program = epic_csd_load(fd, "build/count_above/arm/count_above.so");
    if (program < 0)
        return 1;

    const char *path = "build/count_above/values.bin";
    EpicCsdArgs_count_above args;
    int32_t count;
    int status = epic_csd_prepare_count_above(fd, &args, (EpicCsdFile){.path = path}, 90);
    if (!status)
        status = epic_csd_run_count_above(fd, program, &args, &count, sizeof count);
    if (!status)
        printf("%d\n", count);
    epic_csd_unbind_file(fd, path);
    epic_csd_unload(fd, program);
    return status != 0;
}
```

```sh
runtime="${EPIC_COMPILER_BUILD_DIR:-$PWD/build/compiler}/runtime"
cc -Iruntime/include -Ibuild/count_above/arm build/first.c -o build/first \
    -L"$runtime" -Wl,-rpath,"$runtime" -lepic_rt
./build/first
```

The executable runs without Python and prints `90000`, just as `first.py` did. See [`epic_csd.h`](../runtime/include/epic_csd.h) for the C functions that load programs and manage objects.
