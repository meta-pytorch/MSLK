# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from mslk.attention.fmha import flydsl


@pytest.mark.parametrize("shape", [(0, 4), (3, 4)])
def test_tensor_span_contiguous_and_empty(shape):
    t = torch.empty(shape)
    assert flydsl._tensor_span_bytes(t) == t.numel() * t.element_size()


def test_tensor_span_includes_stride_gaps():
    t = torch.empty_strided(
        (2, 2, 1, 32), (1 << 30, 1 << 29, 32, 1), dtype=torch.bfloat16, device="meta"
    )
    assert flydsl._uniform_row_pitch_reason("query", t) is None
    assert flydsl._gfx950_addressing_reasons(t, t, t, 2, 2, 32, 4) == []
    assert t.numel() * t.element_size() < flydsl._WIDE_ADDRESSING_BYTES
    assert flydsl._tensor_span_bytes(t) >= flydsl._WIDE_ADDRESSING_BYTES


@pytest.mark.parametrize("row_stride", [(1 << 29) - 32, 1 << 29])
def test_strided_grad_descriptor_boundary(row_stride):
    q = torch.empty((1, 4, 1, 32), dtype=torch.bfloat16, device="meta")
    grad = torch.empty_strided(
        q.shape,
        (4 * row_stride, row_stride, 32, 1),
        dtype=q.dtype,
        device=q.device,
    )
    assert not flydsl._may_exceed_addressing(q, q, q, 32, None)
    assert flydsl._may_exceed_addressing(q, q, q, 32, None, grad=grad)
    reasons = flydsl._gfx950_addressing_reasons(q, q, q, 4, 4, 32, 4, grad=grad)
    assert any("dO exceeds 4 GiB" in r for r in reasons) == (row_stride == 1 << 29)
