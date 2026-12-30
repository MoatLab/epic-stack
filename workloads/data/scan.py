# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import numpy as np


def knn(pages):
    rows = np.random.default_rng(12345).integers(0, 256, (pages * 2, 256))
    rows[:, 0] = np.arange(pages * 2)
    return {"file_data": rows}


def grep(pages):
    text = np.random.default_rng(12345).integers(65, 91, (pages, 4096), np.int8)
    text[0] = 65
    text[0, -1] = 67
    if pages > 1:
        text[1] = 68
        text[1, -2:] = [67, 68]
    return {"file_data": text}


def integers(count, signs="positive", dtype=np.int64):
    data = np.random.default_rng(12345).integers(0, 1000000, count, dtype=dtype)
    if signs != "positive":
        changed = data[::1 if signs == "negative" else 2]
        np.invert(changed, changed)
    return {"file_data": data}


def value_runs(pages, end="changing"):
    rng, words = np.random.default_rng(12345), pages * 512
    stretches = 50 + words // 200
    data = np.repeat(rng.integers(1, 1000000, stretches), rng.integers(1, 701, stretches))[:words]
    tail = {"changing": 1, "boundary": 512, "constant-page": 612, "constant": words}[end]
    data[-tail:] = -5
    return {"file_data": data.reshape(pages, 512)}
