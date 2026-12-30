# Calling C from Epic

In the [file scan](tutorial.md), we counted the elements above a threshold with a comparison and a sum. Suppose we already have a C function that counts positive integers. We can call it from Epic by declaring its signature in Python with `@epic.extern`.

## Calling an existing function

Save the following implementation in `epic-stack/count.c`. Epic generates `epic_externs.h` from the Python declaration we'll write next.

```c
#include "epic_externs.h"

int32_t count_positive(const int32_t *values, int64_t n) {
    int32_t count = 0;
    for (int64_t i = 0; i < n; ++i)
        count += values[i] > 0;
    return count;
}
```

In C, we pass a pointer and a length. In Epic, the type `i32[n]` already describes both, so our declaration takes just one argument. Epic supplies the length when it calls C.

Create `epic-stack/positives.py` with the following declaration. The two arguments to `@epic.extern` tell the compiler how to [schedule the call](#scheduling-an-external-call). We'll run `count_positive` on ARM and estimate its cost at one comparison per element.

```python
from __future__ import annotations

import numpy as np
import epic
from epic.type_system import i32, slm

n = epic.dynamic_dim()

@epic.extern(devices=["arm"], ops_per_call="n")
def count_positive(values: i32[n]) -> i32:
    ...
```

Now append the caller to `positives.py`. It passes an array of four integers in [shared local memory](runtime.md#passing-an-array), so Epic infers `n = 4`. The `sources` argument gives the path to the C implementation relative to the directory where we run Python.

```python
@epic.offload(sources=["count.c"])
def positives(values: i32[4].at(slm)) -> i32:
    return count_positive(values)

x = np.array([-1, 0, 2, 3], dtype=np.int32)
assert positives(x) == 2
result = epic.compile(positives, csd_model="config/models/arm-only.json")
run = epic.Device().load(result)
assert run(x) == 2
```

Run the script from `epic-stack/`.

```bash
python3 positives.py
```

Both assertions call C and check that the count is 2. If you already have a Python implementation of `count_positive`, you can put it in place of `...`. The interpreter will use it for the first assertion, and the compiled program will still call C for the second.

<details>
<summary>Choosing names for the caller and the C function</summary>

Epic uses the entry point's name as a prefix for generated C symbols. We named the caller `positives` because naming it `count` would reserve the prefix `count_` and cause a conflict with `count_positive`. Epic also reserves the prefixes `epic_` and `_mlir_ciface_`.

</details>

## Passing tensors

The C loop can read `values[i]` for each `i` from 0 to `n - 1` because Epic passes tensor elements in contiguous row-major order. If the caller passes a strided slice, such as a column of a matrix, Epic copies the slice into a contiguous buffer for C.

### Updating the input

The `const` in `const int32_t *values` tells us that `count_positive` only reads the array. Suppose we also want to replace its negative elements with zeros. To write those zeros back into the array, the C function needs a writable pointer. Add the following definition to `count.c`.

```c
void clear_negatives(int32_t *values, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (values[i] < 0)
            values[i] = 0;
}
```

For the caller to see the update, mark the argument [mutable](language.md#mutable-objects) in both `clear_negatives` and the Epic function that calls it, `rectify`. Append this code to `positives.py` and run the script again.

```python
@epic.extern(devices=["arm"], ops_per_call="n")
def clear_negatives(values: i32[n].at(slm).mut()) -> None:
    ...

@epic.offload(sources=["count.c"])
def rectify(values: i32[4].at(slm).mut()):
    clear_negatives(values)

rectify(x)
np.testing.assert_array_equal(x, [0, 0, 2, 3])
```

The direct call changes the first element of our NumPy array from −1 to 0. To keep the updated array on the SSD across [compiled calls](runtime.md#passing-a-device-key), pass a device key.

Notice that `rectify` passes the mutable parameter `values` itself to `clear_negatives`. A writable argument must name either a mutable parameter or an initialized local variable. No other argument can refer to the same data, even through a slice or reshape. Write the call as a separate statement, as `rectify` does here, or assign its result directly to a variable.

## Returning a tensor

So far, our C functions have either returned a scalar or updated an existing array. When a function returns a new tensor, Epic allocates space for the result and passes a pointer to C. To allocate that space, Epic needs to know the output shape before the call.

The [`extreme_cls_topk` workload](../workloads/inference.py#L61-L84) scores a large number of classes, then selects the `k` highest-scoring ones for a more precise calculation. Its C function, `topk`, returns the indices of those classes.

```py
@epic.extern(ops_per_call="num_classes * 11")
def topk(scores: f16[num_classes], k: const) -> i32["k"]:
    ...
```

Each row of `approx_scores` holds the scores for one query. The length of the row gives Epic the number of input scores, `num_classes`. The caller passes `k_candidates` as a compile-time constant, so Epic also knows how many indices to reserve in each row of `top_k_indices`.

```py
top_k_indices[i] = topk(approx_scores[i], k_candidates)
```

## C signature

Both lengths appear in the declaration Epic generates for [`topk.c`](../workloads/lib/topk.c#L31).

```c
void topk(int32_t *result0, const float16_t *scores, int64_t k, int64_t num_classes);
```

The first argument, `result0`, points to space for `k` indices. The last argument, `num_classes`, tells the C loop how many scores to examine. In this example, a compile-time constant determines the size of the result. For other tensor results, the size can also come from an input dimension, a literal, or a destination of known shape.

Compare the return types of `count_positive` and `topk`. The scalar count from `count_positive` is the C return value. Since `topk` writes the indices through `result0`, its C return type is `void`. An Epic tuple may include several tensors and at most one scalar. If the tuple includes a scalar, that scalar becomes the C return value.

Epic constructs the C parameter list in the following order.

1. One output pointer for each tensor result, in result order.
2. All declared arguments in declaration order.
3. One `int64_t` for each distinct dynamic dimension, in order of first occurrence across the output pointers and arguments.

Signed and unsigned integers use the fixed-width C integer types. An external C function can use `f16` only in tensors. Epic represents each element as a `float16_t` with a binary16 bit pattern. The types `f32`, `f64`, and `bool` map to `float`, `double`, and `bool`, respectively. A `const` argument uses `int64_t`.

## Scheduling an external call

When the compiler schedules `count_positive`, it can see the length of the input, but the loop that does the work is in C. The two arguments to `@epic.extern` tell the compiler where the function can run and how much work to expect.

In the declaration of `count_positive`, `devices=["arm"]` specifies which processor can run the function. The names come from the [SSD model](machine.md#reference-models). If we omit `devices`, Epic uses the control processor, which is ARM in the supplied models.

The loop makes one comparison per element, so we use `ops_per_call="n"` to estimate the cost of a call. For our four-element input, that gives four operations. The `topk` declaration uses `"num_classes * 11"` to account for the extra work per score. You can express the estimate as a product of integer factors, constant parameters, and input dimensions.
