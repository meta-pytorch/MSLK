# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which backend serves the dense FMHA forward and backward on ROCm: AITER for
the shapes where it is faster, MSLK's CK/FlyDSL ops otherwise.

Unlike the HSTU modules here, FMHA is not routed by an ``OpRouting``:
:mod:`mslk.attention.fmha.dispatch` asks :func:`should_use_aiter` whether to
put :mod:`mslk.attention.fmha.rocm_aiter`'s op first in its priority list.
``force_backend("fmha", ...)`` and ``MSLK_DISABLE_AITER_OPS=fmha`` apply.

The tuning table (``tables/fmha.csv``) is written by ``bench/aiter/tune_fmha.py``.
Forward and backward are routed separately (``direction``). A row is keyed by
head dim, dtype, causal masking, the number of (batch, head) pairs rounded up
to a power of two or the midpoint below it (``batch_heads_max``) and the query
length rounded up to a power of two (``seqlen_q_p2``), all matched exactly, and
serves key lengths up to its ``seqlen_kv_max`` bound. Causal rows are tuned
with as many queries as keys, so causal calls whose key length rounds to a
different power of two are not routed. Calls it does not cover stay on MSLK's
kernels (the CK/FlyDSL priority list).
"""

import functools
from typing import Tuple

import torch
from mslk.aiter.routing import MSLK, ShapeTable

OP: str = "fmha"
AITER: str = "aiter"
BACKENDS: Tuple[str, ...] = (MSLK, AITER)
KEY_COLUMNS: Tuple[str, ...] = (
    "direction",
    "head_dim",
    "dtype",
    "causal",
    "batch_heads_max",
    "seqlen_q_p2",
)
BUCKET_COLUMN: str = "seqlen_kv_max"


@functools.lru_cache(maxsize=1)
def _load_table() -> ShapeTable:
    return ShapeTable.from_package(
        "mslk.attention.dispatch",
        "tables/fmha.csv",
        key_columns=KEY_COLUMNS,
        bucket_column=BUCKET_COLUMN,
    )


def _next_pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


def batch_heads_max(batch_heads: int) -> int:
    """The ``batch_heads_max`` key: the smallest of 64, 96, 128, 192, ... (powers
    of two and their midpoints) at least ``batch_heads``. The table stops at 4096,
    so larger calls match no row."""
    p2 = _next_pow2(batch_heads)
    bucket = p2 * 3 // 4 if batch_heads <= p2 * 3 // 4 else p2
    return max(64, bucket)


def seqlen_q_p2(seqlen_q: int) -> int:
    """The ``seqlen_q_p2`` key of a query length: the next power of two, at least 16."""
    return max(16, _next_pow2(seqlen_q))


def should_use_aiter(
    direction: str,
    head_dim: int,
    dtype: "torch.dtype",
    causal: bool,
    batch_heads: int,
    seqlen: int,
    seqlen_kv: int,
    device: "torch.device",
) -> bool:
    """Return True when the tuning table prefers AITER for this call."""
    try:
        from mslk.aiter.common import is_aiter_available, is_aiter_enabled
    except ImportError:
        return False

    if not is_aiter_available() or not is_aiter_enabled(OP):
        return False
    # Causal rows are timed with as many queries as keys.
    if causal and seqlen_q_p2(seqlen_kv) != seqlen_q_p2(seqlen):
        return False

    try:
        from mslk.aiter.routing import choose_backend

        device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        name = choose_backend(
            OP,
            _load_table,
            device_index,
            (
                direction,
                head_dim,
                str(dtype),
                int(causal),
                batch_heads_max(batch_heads),
                seqlen_q_p2(seqlen),
            ),
            seqlen_kv,
        )
        return name == AITER
    except ImportError:
        return False
