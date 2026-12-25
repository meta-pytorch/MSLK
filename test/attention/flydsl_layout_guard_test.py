# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from mslk.attention.fmha import flydsl


@pytest.mark.parametrize("extra_batch_rows", [0, 1])
def test_kernel_layout_preserves_values_with_padded_batch(extra_batch_rows):
    base = torch.arange(2 * 5 * 2 * 32).reshape(2, 5, 2, 32)
    t = base[:, : 5 - extra_batch_rows]
    reason = flydsl._uniform_row_pitch_reason("query", t)
    assert (reason is not None) == bool(extra_batch_rows)
    normalized = flydsl._with_kernel_layout(t)
    torch.testing.assert_close(normalized, t)
    assert normalized.is_contiguous()
    assert (normalized is t) == (extra_batch_rows == 0)
