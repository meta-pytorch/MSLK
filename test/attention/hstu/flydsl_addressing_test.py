# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from mslk.attention.dispatch import hstu_ragged
from mslk.attention.flydsl.hstu import ragged_fwd
from mslk.attention.hstu._torch_ref import ragged_hstu_attention_ref


@pytest.mark.parametrize("row_stride", [(1 << 26) - 32, 1 << 26])
def test_tiled_dma_descriptor_row_pitch_boundary(row_stride):
    t = torch.empty_strided(
        (2, 1, 32), (row_stride, 32, 1), dtype=torch.bfloat16, device="meta"
    )
    assert ragged_fwd._rows_bounded(t, 32) == (row_stride < 1 << 26)


@pytest.mark.parametrize("row_stride", [0, 16, 32])
def test_tiled_dma_requires_whole_rows(row_stride):
    t = torch.empty_strided((2, 1, 32), (row_stride, 32, 1), device="meta")
    assert ragged_fwd._rows_bounded(t, 32) == (row_stride == 32)


def _call():
    q, k, v = (torch.randn(4, 2, 32) for _ in range(3))
    return {
        "q": q,
        "k": k,
        "v": v,
        "N": 4,
        "alpha": 0.125,
        "seq_offsets": torch.tensor([0, 4], dtype=torch.int32),
        "invalid_attn_mask_type": "lower_triangular",
        "num_targets": None,
        "attn_scale": None,
        "max_attn_len": 0,
        "contextual_seq_len": 0,
        "full_attn_size": 0,
        "num_softmax_heads": 0,
        "shared_kv": False,
    }


def test_declined_forward_uses_reference(monkeypatch):
    def decline(**kwargs):
        raise ragged_fwd.UnsupportedConfigurationError("unsupported test tile")

    monkeypatch.setattr(hstu_ragged, "runs_flydsl", lambda q: True)
    monkeypatch.setattr(ragged_fwd, "hstu_ragged_fwd", decline)
    args = _call()
    out, lse = hstu_ragged._mslk_fwd(**args)
    ref, ref_lse = ragged_hstu_attention_ref(**args)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(lse, ref_lse)


def test_kernel_not_implemented_error_is_visible(monkeypatch):
    def broken_kernel(**kwargs):
        raise NotImplementedError("compiler error must stay visible")

    monkeypatch.setattr(hstu_ragged, "runs_flydsl", lambda q: True)
    monkeypatch.setattr(ragged_fwd, "hstu_ragged_fwd", broken_kernel)
    with pytest.raises(NotImplementedError, match="compiler error must stay visible"):
        hstu_ragged._mslk_fwd(**_call())


def test_mixed_heads_decline_to_reference(monkeypatch):
    monkeypatch.setattr(hstu_ragged, "runs_flydsl", lambda q: True)
    monkeypatch.setattr(ragged_fwd, "_arch", lambda: "gfx950")
    args = _call()
    args["num_softmax_heads"] = 1
    out, lse = hstu_ragged._mslk_fwd(**args)
    ref, ref_lse = ragged_hstu_attention_ref(**args)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(lse, ref_lse)
