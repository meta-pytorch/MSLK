# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from mslk.attention.flydsl.hstu import grouped_fwd, ragged_fwd
from mslk.attention.hstu._torch_ref import ragged_hstu_attention_ref
from mslk.flydsl import jit


@pytest.mark.parametrize("broadcast", [False, True])
def test_grouped_dma_uses_configured_tile_bound(monkeypatch, broadcast):
    q, k, v = (torch.randn(4, 1, 64, dtype=torch.bfloat16) for _ in range(3))
    if broadcast:
        k, v = (t[:1].expand_as(t) for t in (k, v))
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    cfg = ragged_fwd.FwdConfig(64, 32, 4, 0)
    row_bounds = []
    native_calls = []
    actual_rows_bounded = ragged_fwd._rows_bounded

    def bounded(t, rows):
        row_bounds.append(rows)
        return actual_rows_bounded(t, rows)

    def run(launcher, q, k, v, offsets, targets, scale, out, *args):
        native_calls.append((k, v))
        ref, _ = ragged_hstu_attention_ref(
            N=4,
            alpha=0.125,
            q=q,
            k=k,
            v=v,
            seq_offsets=offsets,
            invalid_attn_mask_type="lower_triangular",
            num_targets=None,
            attn_scale=None,
            max_attn_len=0,
            contextual_seq_len=0,
            full_attn_size=0,
            num_softmax_heads=0,
            shared_kv=False,
        )
        out.copy_(ref)

    monkeypatch.setattr(grouped_fwd, "_arch", lambda: "gfx950")
    monkeypatch.setattr(grouped_fwd, "_rows_bounded", bounded)
    monkeypatch.setattr(grouped_fwd, "build_ragged_fwd", lambda *args: None)
    monkeypatch.setattr(jit, "run_compiled", run)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: None)
    out = grouped_fwd.hstu_grouped_fwd(
        Z=1,
        q=q,
        k=k,
        v=v,
        seq_offsets=offsets,
        group_offsets=torch.tensor([0, 1], dtype=torch.int32),
        num_targets=None,
        max_seq_len_tensor=torch.tensor([4], dtype=torch.int32),
        max_attn_len_tensor=torch.tensor([0], dtype=torch.int32),
        full_attn_size_tensor=torch.tensor([0], dtype=torch.int32),
        contextual_seq_len_tensor=torch.tensor([0], dtype=torch.int32),
        alpha=0.125,
        invalid_attn_mask_type="lower_triangular",
        config=cfg,
    )
    assert row_bounds == [cfg.block_n, cfg.block_n]
    assert len(native_calls) == 1
    actual_k, actual_v = native_calls[0]
    assert actual_k.is_contiguous() and actual_v.is_contiguous()
    torch.testing.assert_close(actual_k, k)
    torch.testing.assert_close(actual_v, v)
    assert out.shape == v.shape
    assert torch.isfinite(out).all()
