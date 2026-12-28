# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which backend serves HSTU cross attention (``mslk::hstu_cross_fwd`` and
``mslk::hstu_cross_bwd``) on ROCm.

- ``mslk``: MSLK's FlyDSL kernels for the calls they compute: the forward on
  a dedicated cross-attention kernel (``mslk/attention/flydsl/hstu/cross_fwd.py``;
  ``MSLK_HSTU_CROSS_FWD=0`` falls back to the varlen one), the backward on
  FlyDSL varlen attention (``mslk/attention/flydsl/hstu/cross_varlen.py``)
  (softmax heads, no truncation or causal targets, f16/bf16, even head dims up
  to 256, gfx950; a backward also needs ``max_q_len``, ``seq_offsets_q``, ``M``
  and ``Out`` or ``Delta``). Every other call, including empty ones, runs the
  pure-PyTorch reference, except a backward whose fp32 scratch would not fit
  in memory,
  which goes to ``aiter`` when it can take it. It also serves calls ``aiter``
  declines.
- ``aiter``: aiter's varlen flash attention.

Every KV sequence must fit in ``max_seq_len`` and every query sequence in
``max_q_len``; that is not checked (it needs a host sync), and smaller values
give wrong outputs or gradients.

Routings are called as ``ROUTING(q, **op_arguments_except_q)``: ``q`` comes
first because :class:`~mslk.aiter.routing.OpRouting` takes the device from the
first argument, and every other argument is passed by its schema name.

Backward backends return ``[dq, dk]`` when ``shared_kv`` (``dk`` holds dK+dV)
and ``[dq, dk, dv]`` otherwise.

Forward and backward route separately: each has its own table,
``tables/hstu_cross_fwd.csv`` and ``tables/hstu_cross_bwd.csv`` (written by
``bench/aiter/tune_hstu_cross.py``), and its own default for the calls its
table does not cover: for the forward ``mslk`` where its FlyDSL forward takes
the call (else ``aiter``), for the backward ``aiter``.
That is safe because every backend's backward takes any backend's forward
outputs: ``M`` is the base-2 LSE ``[T_q, H]`` (``-inf`` for query rows with no
keys) and ``Out`` the forward output, whichever backend computed them.

Table key, for both: head count, head dims, causal, softmax (1) or SiLU (0),
shared K/V, and the query length rounded up to a power of two
(``max_q_len_p2``); bucket: ``max_kv_len`` (``max_seq_len``).
"""

from typing import Any, List, Optional, Sequence, Tuple

import torch
from mslk.aiter.routing import MSLK, OpRouting

OP: str = "hstu_cross"
AITER: str = "aiter"
KEY_COLUMNS: Tuple[str, ...] = (
    "H",
    "D",
    "DV",
    "causal",
    "softmax",
    "shared_kv",
    "max_q_len_p2",
)
BUCKET_COLUMN: str = "max_kv_len"
_FWD_TABLE = ("mslk.attention.dispatch", "tables/hstu_cross_fwd.csv")
_BWD_TABLE = ("mslk.attention.dispatch", "tables/hstu_cross_bwd.csv")


# Backends are imported on first use. MSLK's backend picks its own kernel: the
# routing sends every call another backend declines to it, so it cannot decline.
def _mslk_fwd(q: torch.Tensor, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    from mslk.attention.flydsl.hstu import cross_fwd, cross_varlen

    if cross_fwd.supports(q, **kwargs):
        return cross_fwd.cross_fwd(q, **kwargs)
    if cross_varlen.supports(q, **kwargs):
        return cross_varlen.cross_fwd(q, **kwargs)
    from mslk.attention.hstu import _reference_backend

    return _reference_backend.cross_fwd(q, **kwargs)


def _mslk_bwd(q: torch.Tensor, **kwargs: Any) -> List[torch.Tensor]:
    from mslk.attention.flydsl.hstu import cross_varlen

    if cross_varlen.supports(q, **kwargs):
        if cross_varlen.backward_fits(q, **kwargs):
            return cross_varlen.cross_bwd(q, **kwargs)
        # Too large for the FlyDSL backward's fp32 scratch (the reference would
        # not fit either): aiter's backward, if it can take the call.
        from mslk.aiter.common import is_aiter_enabled

        if is_aiter_enabled(OP) and aiter_accepts(q, **kwargs):
            return _aiter_bwd(q, **kwargs)
    from mslk.attention.hstu import _reference_backend

    return _reference_backend.cross_bwd(q, **kwargs)


def _aiter_fwd(q: torch.Tensor, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    from mslk.attention.aiter import hstu

    return hstu.cross_fwd(q, **kwargs)


def _aiter_bwd(q: torch.Tensor, **kwargs: Any) -> List[torch.Tensor]:
    from mslk.attention.aiter import hstu

    return hstu.cross_bwd(q, **kwargs)


def aiter_accepts(
    q: torch.Tensor,
    *,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    G: int,
    num_softmax_heads: int,
    truncate_method: str,
    num_targets: Optional[torch.Tensor],
    causal: bool,
    **kwargs: Any,
) -> bool:
    """aiter computes softmax heads only, without truncation, causal targets or
    GQA, with Q/K and V head dims that are multiples of 8, the larger <= 256
    (<= 128 when causal: its causal kernels at D=256 get a few outputs wrong).
    Backward calls also need ``M``, ``Out``, ``max_q_len`` and
    ``seq_offsets_q``."""
    value = k if v is None else v
    head_dim = max(q.shape[2], value.shape[2])
    accepted = (
        num_softmax_heads == q.shape[1]
        and truncate_method == "none"
        and not (causal and num_targets is not None)
        and G == 1
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[2] % 8 == 0
        and value.shape[2] % 8 == 0
        and head_dim <= (128 if causal else 256)
    )
    if "dout" in kwargs:
        accepted = accepted and all(
            kwargs.get(name) is not None
            for name in ("M", "Out", "max_q_len", "seq_offsets_q")
        )
    return accepted


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def key(
    q: torch.Tensor,
    *,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    max_seq_len: int,
    max_q_len: Optional[int],
    causal: bool,
    num_softmax_heads: int,
    shared_kv: bool,
    **_: Any,
) -> Tuple[Sequence[object], int]:
    """Table key and bucket, the same for forward and backward (each direction
    has its own table)."""
    value = k if v is None else v
    key_values: List[object] = [
        q.shape[1],
        q.shape[2],
        value.shape[2],
        int(causal),
        int(num_softmax_heads > 0),
        int(shared_kv),
        # The backward's max_q_len is optional; without it the call uses MSLK.
        _next_pow2(max_q_len) if max_q_len is not None else 0,
    ]
    return key_values, max_seq_len


def _fwd_default(q: torch.Tensor, **kwargs: Any) -> str:
    """Forward calls the table does not cover: MSLK where its FlyDSL forward
    takes the call, else aiter (MSLK's other forward is the slow reference;
    routing still sends calls aiter declines to MSLK)."""
    from mslk.attention.flydsl.hstu import cross_fwd, cross_varlen

    if cross_fwd.supports(q, **kwargs) or cross_varlen.supports(q, **kwargs):
        return MSLK
    return AITER


FWD_ROUTING: OpRouting = OpRouting(
    OP,
    *_FWD_TABLE,
    key_columns=KEY_COLUMNS,
    bucket_column=BUCKET_COLUMN,
    backends={MSLK: _mslk_fwd, AITER: _aiter_fwd},
    key=key,
    accepts={AITER: aiter_accepts},
    default=_fwd_default,
)

BWD_ROUTING: OpRouting = OpRouting(
    OP,
    *_BWD_TABLE,
    key_columns=KEY_COLUMNS,
    bucket_column=BUCKET_COLUMN,
    backends={MSLK: _mslk_bwd, AITER: _aiter_bwd},
    key=key,
    accepts={AITER: aiter_accepts},
    default=AITER,
)

BACKENDS: Tuple[str, ...] = tuple(FWD_ROUTING.backends)
