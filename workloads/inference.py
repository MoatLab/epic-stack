# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from epic.type_system import *
import epic

TOP_K = 4096

batch_size = epic.dynamic_dim()
num_classes = epic.dynamic_dim()
num_candidates = epic.dynamic_dim()
num_heads = epic.dynamic_dim()
seq_len = epic.dynamic_dim()


@epic.offload
def video(prev_frame: i8[1, 240, 240, 3].at(slm), curr_frame: i8[1, 240, 240, 3].at(flash),
          weight_conv1: f16[3, 3, 3, 32].at(npu), weight_conv2: f16[3, 3, 32, 32].at(npu),
          weight_mlp: f16[115200, 1].at(npu), threshold: f32) -> Optional[f16[1]]:
    prev_float = prev_frame.to(f32) / 255.0
    curr_float = curr_frame.to(f32) / 255.0
    square_diff = (prev_float - curr_float) ** 2
    mse = square_diff.mean()

    result = None

    if mse < threshold:
        pass
    else:
        curr_f16 = curr_float.to(f16)
        feature_map = epic.conv2d(curr_f16, weight_conv1, padding=1, stride=2)
        feature_map = epic.conv2d(feature_map, weight_conv2, padding=1, stride=2)

        features = feature_map.flatten()
        scores = features @ weight_mlp

        result = scores

    return result


@epic.offload
def hybrid_recsys(candidates_metadata: i32[num_candidates, 64].at(flash),
                  candidates_embeddings: f16[num_candidates, 512].at(flash), query: f16[512].at(host),
                  filter_rules: i32[10].at(slm), num_rules: i32) -> f16[num_candidates]:
    mask = epic.ones(num_candidates, dtype=bool)

    for i in epic.range(num_rules):
        rule_id = filter_rules[i]
        rule_mask = candidates_metadata[:, rule_id] > 0
        mask = mask & rule_mask

    filtered_embeddings = epic.where(mask, candidates_embeddings, 0)
    scores = filtered_embeddings @ query

    return epic.compact(scores, mask)


@epic.extern(ops_per_call="num_classes * 11")
def topk(scores: f16[num_classes], k: const) -> i32["k"]:
    ...


@epic.offload(sources=[epic.WORKLOAD_LIB_DIR / "topk.c"])
def extreme_cls_topk(
    queries: f16[batch_size, 1024].at(host), projection_matrix: f16[1024, 128].at(npu),
    approx_weights: f16[num_classes, 128].at(flash), full_weights: f16[num_classes, 1024].at(flash),
    k_candidates: const = TOP_K) -> f16[batch_size, "k_candidates"]:
    epic.require(num_classes >= k_candidates)
    projected_queries = queries @ projection_matrix
    approx_scores = projected_queries @ approx_weights.mT

    top_k_indices: i32[batch_size, k_candidates]
    for i in epic.range(batch_size):
        top_k_indices[i] = topk(approx_scores[i], k_candidates)

    precise_scores: f16[batch_size, k_candidates]
    for i in epic.range(batch_size):
        selected_weights = full_weights[top_k_indices[i]]
        precise_scores[i] = queries[i] @ selected_weights.mT

    return precise_scores


@epic.offload
def extreme_cls(
    queries: f16[batch_size, 1024].at(host), projection_matrix: f16[1024, 128].at(npu),
    approx_weights: f16[num_classes, 128].at(flash),
    full_weights: f16[num_classes, 1024].at(flash), threshold: f32) -> f16[batch_size, num_classes]:
    projected_queries = queries @ projection_matrix
    approx_scores = projected_queries @ approx_weights.mT

    precise_scores: f16[batch_size, num_classes]
    masks: bool[batch_size, num_classes]
    for i in epic.range(batch_size):
        filter_mask = approx_scores[i] > threshold
        masks[i] = filter_mask
        selected_weights = epic.where(filter_mask, full_weights, 0)
        precise_scores[i] = queries[i] @ selected_weights.mT

    return epic.compact(precise_scores, masks)


@epic.offload
def mqa(queries: f16[num_heads, 128].at(host), keys_cache: f16[seq_len, 128].at(flash),
        values_cache: f16[seq_len, 128].at(flash)) -> f16[num_heads, 128]:
    scale = 1.0 / (queries.shape[1] ** 0.5)

    attn_logits = (queries @ keys_cache.mT) * scale

    attn_weights: f16[num_heads, seq_len]
    for h in epic.range(num_heads):
        row = attn_logits[h].to(f32)
        shifted = (row - epic.max(row)).to(f64).exp()
        attn_weights[h] = (shifted / epic.sum(shifted)).to(f16)

    output = attn_weights @ values_cache

    return output
