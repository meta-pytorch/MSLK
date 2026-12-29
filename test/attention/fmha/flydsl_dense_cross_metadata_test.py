# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
from types import ModuleType

import pytest
import torch
from mslk.attention import fmha
from mslk.flydsl.common import is_flydsl_available


SHAPES = [(1, 16, 32), (3, 24, 48), (2, 48, 16)]


def _forbid_cached_metadata(*args, **kwargs):
    raise AssertionError("dense cross-attention must not use decode metadata cache")


def _inputs(batch, queries, keys, device, dtype):
    q = torch.randn(batch, queries, 2, 64, device=device, dtype=dtype)
    k, v = (
        torch.randn(batch, keys, 2, 64, device=device, dtype=dtype) for _ in range(2)
    )
    return q, k, v


def _reference(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v))
    ).transpose(1, 2)


def _metadata_reference_kernel(q, k, v):
    batch, queries = q.shape[:2]
    keys = k.shape[1]

    def reference_kernel(q_flat, k_flat, v_flat, **kw):
        torch.testing.assert_close(
            kw["cu_seqlens_q"],
            torch.arange(batch + 1, dtype=torch.int32) * queries,
        )
        torch.testing.assert_close(
            kw["cu_seqlens_kv"],
            torch.arange(batch + 1, dtype=torch.int32) * keys,
        )
        assert kw["cross_seqlen"]
        assert kw["max_seqlen_q"] == queries
        assert kw["max_seqlen_kv"] == keys
        return _reference(
            q_flat.reshape_as(q), k_flat.reshape_as(k), v_flat.reshape_as(v)
        ).reshape_as(q_flat)

    return reference_kernel


def test_dense_cross_dynamic_metadata_without_cache_or_host_sync(monkeypatch):
    from mslk.attention import flydsl as kernels

    interface = ModuleType("mslk.attention.flydsl.flash_attn_interface")
    interface._uniform_cu_seqlens = _forbid_cached_metadata
    interface.short_q_kv_splits = lambda *args: 1
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setattr(torch.cuda, "current_stream", _forbid_cached_metadata)

    for batch, queries, keys in SHAPES:
        q, k, v = _inputs(batch, queries, keys, "cpu", torch.float32)

        monkeypatch.setattr(
            kernels, "flydsl_flash_attn_func", _metadata_reference_kernel(q, k, v)
        )
        out, _ = fmha.flydsl.FwOp.apply(fmha.Inputs(q, k, v), needs_gradient=False)
        torch.testing.assert_close(out, _reference(q, k, v))


@pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available() and is_flydsl_available()),
    reason="requires ROCm and FlyDSL",
)
@pytest.mark.parametrize("batch,queries,keys", SHAPES)
def test_dense_cross_dynamic_shapes_cuda_graph(monkeypatch, batch, queries, keys):
    from mslk.attention.flydsl import flash_attn_interface as fai

    cache = dict(fai._UNIFORM_CU_SEQLENS)
    monkeypatch.setattr(fai, "_uniform_cu_seqlens", _forbid_cached_metadata)
    q, k, v = _inputs(batch, queries, keys, "cuda", torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fmha.memory_efficient_attention_forward(q, k, v, op=fmha.flydsl.FwOp)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fmha.memory_efficient_attention_forward(q, k, v, op=fmha.flydsl.FwOp)
    graph.replay()
    torch.testing.assert_close(out.float(), _reference(q, k, v), atol=2e-2, rtol=2e-2)
    assert fai._UNIFORM_CU_SEQLENS.keys() == cache.keys()
    assert all(fai._UNIFORM_CU_SEQLENS[key] is value for key, value in cache.items())
