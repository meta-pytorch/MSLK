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
def test_forward_flydsl_short_query_varlen_many_sequences(causal):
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
    mask = bias.materialize(
        (H, sum(q_lens), sum(kv_lens)), device="cuda", dtype=torch.float32
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v)), attn_mask=mask
    ).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
