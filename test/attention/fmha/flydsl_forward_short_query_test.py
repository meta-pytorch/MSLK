# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""FlyDSL fmha forward on the short-query and single-KV-tile paths: the
narrow KV tile, split-K and tail-split cross attention, and dense keys that
fill whole 64-key tiles."""

import pytest
import torch
from mslk.attention.fmha import flydsl
from mslk.flydsl.common import is_flydsl_available

from .utils import rocm_only

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_flydsl_available()),
    reason="requires a ROCm GPU and FlyDSL",
)


def _is_gfx950():
    return "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


@pytest.fixture
def builds(monkeypatch):
    """Records the keyword arguments of the varlen-light and dense builds."""
    from mslk.attention.flydsl import flash_attn_interface as fai

    calls = {"varlen_light": [], "dense": []}
    for name, key in (
        ("_build_varlen_light", "varlen_light"),
        ("_build_dense", "dense"),
    ):
        build = getattr(fai, name)

        def spy(*args, _build=build, _key=key, **kwargs):
            calls[_key].append(kwargs)
            return _build(*args, **kwargs)

        monkeypatch.setattr(fai, name, spy)
    return calls


@rocm_only
@pytest.mark.parametrize("seq_len", [64, 128])
@pytest.mark.parametrize("K", [96, 128])
def test_forward_flydsl_dense_kv_tile_lengths(seq_len, K):
    """Dense self-attention whose keys fill whole 64-key tiles, with enough
    queries that the dense kernel (not split-K) runs."""
    from mslk.attention import fmha

    torch.manual_seed(0)
    q, k, v = (
        torch.randn(256, seq_len, 1, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    out = fmha.memory_efficient_attention_forward(q, k, v, op=flydsl.FwOp)
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v))
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@rocm_only
@pytest.mark.parametrize(
    "K,batch,seq_len_q,seq_len_kv",
    [(256, 8, 16, 1000), (256, 600, 16, 24), (256, 600, 16, 333)]
    + [(256, 600, 32, 97), (256, 1100, 16, 512), (256, 64, 48, 700)]
    + [(128, 600, 16, 200), (128, 1100, 16, 200), (96, 1100, 32, 24)],
)
def test_forward_flydsl_short_query_cross(K, batch, seq_len_q, seq_len_kv):
    """Cross attention with short queries: the split-K, narrow-tile and
    tail-split paths, checked on the output and the LSE."""
    from mslk.attention import fmha

    torch.manual_seed(0)
    q = torch.randn(batch, seq_len_q, 1, K, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(batch, seq_len_kv, 1, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        q, k, v, op=flydsl.FwOp
    )
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    scores = qf @ kf.transpose(-1, -2) / K**0.5
    ref = (scores.softmax(-1) @ vf).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        lse[..., :seq_len_q].float(), scores.logsumexp(-1), atol=1e-3, rtol=1e-3
    )


@rocm_only
@pytest.mark.parametrize("causal", [False, True])
def test_forward_flydsl_short_query_varlen_many_sequences(builds, causal):
    """Packed short sequences with enough (sequence, head) pairs for the
    narrow KV tile at D=128."""
    from mslk.attention import fmha
    from mslk.attention.fmha.attn_bias import (
        BlockDiagonalCausalFromBottomRightMask,
        BlockDiagonalMask,
    )

    torch.manual_seed(0)
    H, K = 4, 128
    q_lens = [int(n) for n in torch.randint(1, 33, (200,))]
    kv_lens = [n + int(m) for n, m in zip(q_lens, torch.randint(0, 40, (200,)))]
    mask_type = BlockDiagonalCausalFromBottomRightMask if causal else BlockDiagonalMask
    bias = mask_type.from_seqlens(q_seqlen=q_lens, kv_seqlen=kv_lens)
    q = torch.randn(1, sum(q_lens), H, K, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(1, sum(kv_lens), H, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    out = fmha.memory_efficient_attention_forward(q, k, v, bias, op=flydsl.FwOp)
    if _is_gfx950():
        assert [c["narrow_kv_tile"] for c in builds["varlen_light"]] == [True]
    mask = bias.materialize(
        (H, sum(q_lens), sum(kv_lens)), device="cuda", dtype=torch.float32
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v)), attn_mask=mask
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@rocm_only
@pytest.mark.parametrize("K,num_seqs", [(128, 2000), (256, 64)])
def test_forward_flydsl_short_query_varlen_dropout(builds, K, num_seqs):
    """Varlen dropout with short queries runs off the narrow KV tile (which
    has no dropout) and matches dense dropout on the same sequences: both key
    the mask by (sequence, head, row, column)."""
    from mslk.attention import fmha
    from mslk.attention.fmha.attn_bias import BlockDiagonalMask

    if not _is_gfx950():
        pytest.skip("the narrow KV tile is gfx950-only")
    torch.manual_seed(0)
    H, S, p = 4, 16, 0.3
    q, k, v = (
        torch.randn(num_seqs, S, H, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    bias = BlockDiagonalMask.from_seqlens([S] * num_seqs)
    rng = torch.cuda.get_rng_state()
    out = fmha.memory_efficient_attention_forward(
        *(t.reshape(1, -1, H, K) for t in (q, k, v)), bias, p=p, op=flydsl.FwOp
    )
    assert [c["narrow_kv_tile"] for c in builds["varlen_light"]] == [False]
    torch.cuda.set_rng_state(rng)
    ref = fmha.memory_efficient_attention_forward(q, k, v, p=p, op=flydsl.FwOp)
    assert out.isfinite().all()
    torch.testing.assert_close(
        out.reshape(ref.shape).float(), ref.float(), atol=2e-2, rtol=2e-2
    )


@rocm_only
@pytest.mark.parametrize(
    "batch,seq_len_kv,narrow,splits",
    # One narrow round; a narrow grid ending in a short tail, split in two.
    [(600, 333, True, 1), (1100, 512, False, 2)],
)
def test_forward_flydsl_short_query_cross_path(
    builds, batch, seq_len_kv, narrow, splits
):
    """D=256 short-query cross attention takes the narrow KV tile unsplit, or
    the dense kernel split along KV where the narrow grid would end in a
    short extra round."""
    from mslk.attention import fmha
    from mslk.attention.flydsl.flash_attn_interface import short_q_kv_splits

    if not _is_gfx950():
        pytest.skip("the narrow KV tile is gfx950-only")
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the expected grid rounds assume 256 CUs")
    K, seq_len_q = 256, 16
    torch.manual_seed(0)
    q = torch.randn(batch, seq_len_q, 1, K, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(batch, seq_len_kv, 1, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    assert short_q_kv_splits(batch, 1, seq_len_q, seq_len_kv, K, q.device) == splits
    out = fmha.memory_efficient_attention_forward(q, k, v, op=flydsl.FwOp)
    if narrow:
        assert [c["narrow_kv_tile"] for c in builds["varlen_light"]] == [True]
        assert not builds["dense"]
    else:
        assert [c["num_kv_splits"] for c in builds["dense"]] == [splits]
        assert not builds["varlen_light"]
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v))
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
