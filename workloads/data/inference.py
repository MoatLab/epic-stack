# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

import numpy as np

from workloads import inference as ml


def hybrid_recsys(candidates):
    rng = np.random.default_rng(12345)
    return {"candidates_metadata": rng.integers(0, 4, (candidates, 64), np.int32),
            "candidates_embeddings": rng.integers(0, 4, (candidates, 512)).astype(np.float16),
            "query": rng.integers(0, 2, 512).astype(np.float16),
            "filter_rules": np.array([2, 5, 7, 0, 0, 0, 0, 0, 0, 0], np.int32),
            "num_rules": 3}


def _classification(batch, classes):
    rng = np.random.default_rng(12345)
    projection = np.argsort(rng.random((1024, 128)), axis=0) < 2
    return {"queries": rng.integers(0, 2, (batch, 1024)).astype(np.float16),
            "projection_matrix": projection.astype(np.float16),
            "approx_weights": rng.integers(-3, 4, (classes, 128)).astype(np.float16),
            "full_weights": rng.integers(-2, 3, (classes, 1024)).astype(np.float16)}


def extreme_cls_topk(batch, classes):
    if classes < ml.TOP_K:
        raise ValueError(f"top-k classification requires at least {ml.TOP_K} classes, got {classes}")
    return _classification(batch, classes)


def extreme_cls(batch, classes, threshold=20.5):
    return _classification(batch, classes) | {"threshold": float(threshold)}


def mqa(heads, length):
    rng = np.random.default_rng(12345)
    width = ml.mqa.program.signature.inputs["queries"].shape[1]
    queries = rng.choice([-1, 1], (heads, width)).astype(np.float16)
    keys = rng.integers(-1, 2, (length, width)).astype(np.float16)
    # Two dominant keys per head keep the FP16 weighted sum reproducible across worker counts.
    positions = np.linspace(0, length - 1, 2 * heads, dtype=int)
    keys[positions] = np.repeat(queries, 2, axis=0) * 3
    keys[positions[1::2], :4] = 0
    values = rng.integers(-2, 3, (length, width)).astype(np.float16)
    return {"queries": queries, "keys_cache": keys, "values_cache": values}


def video(seed, mode):
    rng = np.random.default_rng(seed)
    frame = rng.choice([*range(-128, -119), *range(120, 128), *[0] * 6],
                       (1, 240, 240, 3)).astype(np.int8)

    def signs(size, places):
        weights = np.zeros(size, np.float16)
        weights[places] = rng.choice([-1, 1], len(places))
        return weights

    def filters(channels, taps):
        return signs(9 * channels * 32, 32 * taps + np.arange(32)).reshape(3, 3, channels, 32)

    features = 60 * 60 * 32
    return {"prev_frame": frame if mode == "still" else rng.integers(-128, 128, frame.shape,
                                                                     np.int8),
            "curr_frame": frame,
            "weight_conv1": filters(3, np.resize(rng.permutation(27), 32)),
            "weight_conv2": filters(32, rng.integers(0, 9 * 32, 32)),
            "weight_mlp": signs(features, np.r_[0, features - 1, rng.choice(
                np.arange(1, features - 1), 5, replace=False)]).reshape(features, 1),
            "threshold": 0.01}
