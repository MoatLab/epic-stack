# Epic language reference

[Functions](#functions) · [Shapes](#shapes) · [Indexing](#indexing) · [Selection](#selection) · [Arithmetic](#arithmetic) · [Control flow](#control-flow) · [Variables](#variables) · [Tensor lists](#tensor-lists)

The [first tutorial](tutorial.md) covers imports, compilation, and execution. The examples here use types from `epic.type_system` and `n` for a dimension that can vary between calls.

## Functions

Use `@epic.offload` to define a function you can compile for the SSD. Here `x` is a two-column table. Summing across the columns (`axis=1`) gives one total per row.

```python
n = epic.dynamic_dim()

@epic.offload
def row_totals(x: f32[n, 2].at(flash)) -> f32[n]:
    return x.sum(axis=1)
```

Annotate every argument and result. In `row_totals`, the input and output share the dimension `n` because the result has one entry for each input row.

Save the function in a `.py` file. The `@epic.offload` decorator reads the source and checks the function as soon as Python defines it. By then, any helpers or [external functions](external-functions.md) it calls must already be defined.

### Input locations

A function can combine data from several locations. In this example, the table stays on flash while the host supplies a new query vector for each call.

```py
@epic.offload
def score(table: f32[n, 64].at(flash), query: f32[64].at(host)) -> f32[n]:
    return table @ query
```

The interpreter takes two NumPy arrays. For a [compiled call](tutorial.md#call-the-compiled-function), the `.at(...)` annotations tell us to pass a file path for `table` and a host array for `query`. The following list gives the usual argument for each location.

- `flash` takes a path or [file binding](runtime.md#file-inputs).
- `host` takes an array or bytes-like object.
- `slm` takes a key for an object in shared local memory.
- `npu` takes a key for read-only NPU memory. Models without an NPU use SLM.

A [device key](runtime.md#passing-a-device-key) identifies data already on the SSD. If you pass an array for an `slm` or `npu` argument, Epic [uploads a temporary copy](runtime.md#passing-an-array).

### Results

An Epic function returns all its results in a single `return` statement at the end. The result types describe the values without specifying a location. To return both extremes of each row, for example, list their types in the same order as the two expressions in `return`.

```python
@epic.offload
def extremes(x: f32[n, 2].at(flash)) -> (f32[n], f32[n]):
    return x.min(axis=1), x.max(axis=1)
```

If another function on the SSD needs the result, return [`x.ref`](runtime.md#returning-a-device-key) to keep the data on the device and give the caller a key. The result annotation still describes the array. In the interpreter, the caller gets an independent array.

```python
@epic.offload
def save(x: f32[n].at(host)) -> f32[n]:
    return x.ref
```

The [`video` workload](../workloads/inference.py#L18-L41) skips classification and returns `None` when two frames are sufficiently similar. Declare a single optional result as `Optional[T]` and unpack it as `value, valid`. Use `value` only when `valid` is true.

### Inline helpers

Use `@epic.inline` for a calculation that several functions share. Epic inserts the helper's body at each call site.

```python
@epic.inline
def squared(x):
    return x * x

@epic.offload
def energy(x: f32[n].at(flash)) -> f32:
    squares = squared(x)
    return squares.sum()
```

The assignment to `squares` matters. Epic expands `squared(x)` when the call appears directly in an assignment or a return statement. You can't nest the call in an expression such as `squared(x).sum()`.

Define the helper in the same module and give it unannotated positional arguments. Helpers can update mutable arguments but cannot rebind parameters or recurse.

## Shapes

The row count in [`row_totals`](#functions) can change from one call to the next. Within a call, every occurrence of `n` denotes the same length. For instance, a function that takes `x: f32[n]` and `y: f32[n]` requires vectors of equal length.

If the lengths can vary independently, call `epic.dynamic_dim()` twice and assign each result to a different module-level name. The two lengths can still have the same [profile estimate](scheduling.md#profiles).

Epic can often infer a dimension from the input. For example, each row of a table declared as `f32[n, 64].at(flash)` occupies 256 bytes, so dividing the file size by 256 gives `n`. Supply any dimensions Epic cannot infer as keyword arguments.

Inside the function, `epic.length(x)` gives the length of the first axis. Use `x.shape` to get the lengths of the other axes. Here we treat each 64-element row as an 8 × 8 matrix.

```py
rows = epic.length(x)
columns = x.shape[1]
blocks = x.reshape([rows, 8, 8])      # [n, 64] → [n, 8, 8]
```

The reshape splits the static axis of length 64 into two axes of length 8 and leaves the dynamic row count intact. You can split or combine adjacent static axes as long as the dynamic axes stay in order. `flatten()` requires a fully static shape. Sizes and indices must lie in `[0, 2^63)`.

### Broadcasting

To subtract each row's mean from both columns, keep the means in a one-column table. Epic repeats that column to match the width of `x`.

```python
@epic.offload
def center(x: f32[n, 2].at(flash)) -> f32[n, 2]:
    means = x.mean(axis=1, keepdims=True)
    return x - means
```

With `keepdims=True`, `means` has shape `[n, 1]` and the same rank as `x`. Without it, `means` has shape `[n]` and Epic rejects the subtraction. Unlike NumPy, Epic requires both tensors to have the same rank. Only axes with a static size of one can expand. Scalars broadcast freely.

## Indexing

As in NumPy, an integer index removes an axis and a slice preserves it. For a table `x` of shape `[n, 2]`, we can see the difference by selecting the first row both ways.

```py
row = x[0]                # vector
entry = x[0, 1]           # scalar
first = x[0:1, :]         # matrix
```

### Fixed-width slices

The starting index of a slice can vary at runtime. Its width must simplify to a constant or a named dimension, and its stride must be one. For example, `window` requests two consecutive rows starting at `i`.

```python
@epic.offload
def window(x: f32[n, 2].at(flash), i: i32, k: const = 2) -> f32["k", 2]:
    epic.require(n >= k)
    return x[i:i+k]
```

The fixed width matters near the end of the input. For a four-row array, NumPy's `data[3:5]` gives just one row. Epic preserves the requested width of two rows, so `window(data, 3)` moves the start back to 2 and returns rows 2 and 3.

The width comes from `k: const = 2`. In an offloaded function, a `const` parameter must have a default value, which Epic uses at compile time. We therefore omit `k` from the call and refer to it by name (`"k"`) in the result type. [External functions](external-functions.md#c-signature) take their constants at the call site.

Moving the start back works only if the input has at least two rows. That's why `window` begins with `epic.require(n >= k)`. Epic checks conditions on input dimensions and scalars when the function starts. If a constant condition fails, Epic reports the failure during compilation. A requirement cannot inspect tensor elements or make two independent dimensions interchangeable.

### Gathering rows

To select rows in any order, pass a vector of row numbers as the index.

```python
@epic.offload
def gather(x: f32[n, 2].at(flash), ids: i32[3].at(host)) -> f32[3, 2]:
    return x[ids]
```

With `ids = [1, 0, 1]`, the result contains row 1, then row 0, then another copy of row 1. An index vector must be the only subscript, and you can use it only to read rows.

## Selection

Take a table `x` with rows `[1, 2]`, `[6, 4]`, `[2, 3]`, and `[4, 3]`. The row totals are `[3, 10, 5, 7]`. Comparing each total with a cutoff of 5 gives the mask `[False, True, False, True]`. We can use that mask in three ways.

### Keeping the shape

```py
row_mask = x.sum(axis=1) > 5
filtered = epic.where(row_mask, x, 0)
```

`epic.where(mask, x, y)` selects elements from `x` or `y`. When the fallback is a literal zero, a vector mask can select whole rows. Here we keep the two matching rows and fill the others with zeros, giving `[[0, 0], [6, 4], [0, 0], [4, 3]]`.

### Gathering matches

If you need the row numbers of the matches, use `epic.nonzero`. You can then use those numbers to gather rows from the original table or from another table with the same row order.

```python
@epic.offload
def selected(x: f32[n, 2].at(flash), cutoff: f32) -> (f32[n, 2], i32):
    ids, count = epic.nonzero(x.sum(axis=1) > cutoff)
    return x[ids[:count]], count
```

Here `ids[:count]` is `[1, 3]`. The gather reserves space for `n` rows, but only the first two rows of the result are valid. They contain `[6, 4]` and `[4, 3]`. The [embedding cache](../workloads/embedding.py#L40-L44) uses a similar gather to fetch just the rows missing from the cache.

### Packing matches

To return the matching totals along with their positions, pack them together with `epic.compact`.

```python
@epic.offload
def above(x: f32[n, 2].at(flash), cutoff: f32) -> f32[n]:
    totals = x.sum(axis=1)
    return epic.compact(totals, totals > cutoff)
```

The Python caller receives two masked arrays and a count. Here the valid totals are `[10, 7]`, their positions are `[1, 3]`, and the count is 2. Positions and counts use `i32`. For a matrix, `epic.compact` packs each row separately.

When returning `compact` from a function, make it the sole result. To use the packed values inside the function, unpack a vector result with `values, ids, count = epic.compact(v, mask)`.

## Arithmetic

Epic supports `bool`, signed and unsigned integers (`i8` through `i64` and `u8` through `u64`), and floating-point types (`f16`, `f32`, and `f64`). A literal takes its type from the surrounding expression when its value fits. Otherwise, integers default to `i32` or `i64` and floats to `f32`.

Use `.to` for explicit conversions. For example, we can count nonzero entries by converting each value to a boolean and then each boolean to an integer.

```py
mask = x.to(bool)
count = mask.to(i32).sum()
```

Each nonzero element of `x` contributes 1 to `count`.

Two tensor operands must have the same element type. When you combine a floating-point tensor with a scalar, Epic converts the scalar to the tensor's element type. An integer tensor rejects a floating-point scalar. Operations on two floating-point scalars use the wider type.

The functions `mean`, `exp`, `sqrt`, `log`, `sin`, `cos`, and `tanh` require floating-point inputs. When raising a tensor to a power, use a nonnegative integer constant as the exponent.

### Division and bit operations

With integer operands, Epic's `/` produces an integer. A negative dividend makes the difference between `/` and `//` easy to see.

```python
@epic.offload
def divide(a: i32, b: i32) -> (i32, i32, i32):
    return a / b, a // b, a % b
```

`divide(-7, 3)` gives `(-2, -3, 2)`. Integer `/` truncates toward zero, so the first result is `-2`. The `//` operator rounds down to `-3`, and the remainder from `%` takes the divisor's sign. Floating-point `/` preserves the fractional part.

Shift counts must fit the bit width. Signed right shifts extend the sign. `~` inverts bits or negates a boolean.

### Reductions and products

```py
total = x.sum()
peak = x.max(axis=-1)
clipped = epic.max(x, y)
scores = queries @ keys.mT
```

Here `total` sums all the elements of `x`, while `peak` gives the largest element along the last axis. The reductions `sum`, `min`, and `max` preserve the input type. With two arguments, `epic.max` and `epic.min` compare corresponding elements, as in the assignment to `clipped`.

The last line computes the dot product of each row of `queries` with every row of `keys`. The transpose `mT` swaps the last two axes of `keys` so the vector lengths line up for the dot products. Both `@` and `epic.matmul` support matrix-vector, vector-matrix, and batched matrix products. Contracted dimensions and batch sizes must match.

### Convolution and pooling

```py
features = epic.conv2d(x, w, stride=2, padding=1)
pooled = epic.pooling(features, window=2)
```

`epic.conv2d` takes images in `[batch, height, width, channels]` order. The weights `w` have shape `[kernel_height, kernel_width, channels, filters]`. The batch size, spatial dimensions, and filter count must be static. The stride must be positive and the padding nonnegative.

`epic.pooling` computes the maximum over each complete, nonoverlapping square window. Here each window is 2 × 2. The window width must be positive and the input shape must be static. Pooling does not support unsigned elements.

## Control flow

The [file scan](tutorial.md) counted matches by summing a mask. We can also count matches with a loop that increments a scalar each time a value passes the test.

```python
@epic.offload
def count_positive(x: i32[n].at(flash)) -> i32:
    count: i32 = 0
    for i in epic.range(n):
        if x[i] > 0:
            count += 1
    return count
```

As in Python, `epic.range(n)` visits indices 0 through `n - 1`. Loop bounds must be known when the program starts, and the step must be a positive compile-time constant.

The `if` inside the `for` uses both available levels of nesting. Adding another `if` or `for` inside that branch would exceed the limit. Epic does not support `while`, `break`, or `continue`.

Scalar `and` and `or` short-circuit. Tensor expressions and runtime conditionals of the form `x if c else y` evaluate both sides. Chained comparisons evaluate the middle operand once.

### Iterating over tiles

A tile is the slice of a tensor that one iteration of your loop sees. Use `epic.tiles` to work on groups of rows without computing the start and end indices yourself.

```python
@epic.offload
def total(x: f32[n, 2].at(flash)) -> f32:
    acc: f32 = 0
    for tile in epic.tiles(x, rows=4):
        acc += tile.sum()
    return acc
```

`rows` must be a positive compile-time integer. The last tile may have fewer rows than requested. For a 30-row input, the loop runs seven times on four rows and once on the remaining two. Use `epic.length(tile)` to get the actual number of rows in each tile.

The compiler can read several tiles at once in a [chunk](compiler.md#streams). In the example below, worker 1 reads the last six rows together in chunk C3. It runs the loop body twice, first on rows 24–27 and then on rows 28–29.

![Four-row tiles grouped into eight-row chunks and divided among two workers.](../assets/tiles.svg)

## Variables

You can initialize a tensor with a list of values or fill it with a single scalar. In the last line below, `weights` takes its shape from `flags` and its element type from `dtype`.

```py
pair: i32[2] = [a, b]
zeros: i32[2] = 0
flags = epic.ones(n, dtype=bool)
weights = epic.ones_like(flags, dtype=f32)
```

Initialize each element before reading it. If you assign a variable inside an `if`, consider what happens when the condition is false. Epic rejects the following function because `result` has no value when `x <= 0`.

```py
@epic.offload
def positive_part(x: i32) -> i32:
    if x > 0:
        result = x
    return result
```

We can supply the missing value in an `else` branch or give `result` an initial value before the test.

```python
@epic.offload
def positive_part(x: i32) -> i32:
    result: i32 = 0
    if x > 0:
        result = x
    return result
```

The same principle applies to loops. In [`count_positive`](#control-flow), initializing `count` before the loop gives us a result even if the loop runs zero times. A name introduced inside a loop is local to that loop. A variable must keep the same type and shape across branches and loop iterations.

### Mutable objects

In NumPy, `row = x[0]` gives us a view of the first row of a matrix. Incrementing `row` also updates `x`. In Epic, tensor assignments have value semantics, so we write the updated row back explicitly.

```python
@epic.offload
def bump(x: f32[n, 2].at(slm).mut()):
    row = x[0]
    row += 1
    x[0] = row
```

If we left out `x[0] = row`, the increment would affect only `row`. Writing back to an input requires `.mut()`, which is available only for tensors in shared local memory (SLM).

To replace the contents of the whole tensor, use `x[...] = e`. Writing `x = e` would rebind the parameter, which Epic disallows.

### Locking

Suppose a call transfers one unit from `a` to `b`. If another call reads both balances after we decrement `a` but before we increment `b`, it will see a unit missing. Use `epic.lock` to keep the two updates together.

```python
@epic.offload
def transfer(a: i32[1].at(slm).mut(), b: i32[1].at(slm).mut()):
    with epic.lock(a, b):
        a[0] -= 1
        b[0] += 1
```

Epic automatically holds a single lock across a read and its update. To group multiple updates as in `transfer`, list each mutable argument accessed in the block exactly once in `epic.lock`. Lock blocks cannot nest or bind an `as` target. [External calls](external-functions.md) lock mutable arguments for the duration of the call.

## Tensor lists

An embedding lookup often repeats the same operation on several tables. With `List[T, k]`, we can pass `k` tensors of the same type and write the operation once. Here we pair each table with its own index vector and add the two selected rows element by element.

```python
@epic.offload
def lookup(tables: List[f32[n, 2].at(flash), 4],
           indices: List[i32[2].at(host), 4]) -> List[f32[2], 4]:
    outputs = []
    for table, ids in zip(tables, indices):
        outputs.append(table[ids].sum(axis=0))
    return tuple(outputs)
```

Pass a list or tuple of four tables and another of four index vectors. The compiler expands the loop into four copies of the body, so the number of items must appear as a literal in the type annotation.

You can iterate over a single list or use `zip` with lists of equal length. End each iteration with one append and return the results as a tuple. The [embedding lookup workload](../workloads/embedding.py#L16-L25) uses this pattern with multiple tables.
