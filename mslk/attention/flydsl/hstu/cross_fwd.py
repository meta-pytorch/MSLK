# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HSTU cross-attention forward on a dedicated FlyDSL kernel (gfx950).

Takes the forward calls :func:`cross_varlen.supports` takes, with the same
contract as :func:`cross_varlen.cross_fwd`: ``fn(q, **op_args)`` returns
``out [T_q, H, Dv]`` and ``M``, the base-2 LSE ``[T_q, H]`` float32 (``-inf``
for query rows with no keys, whose output is zero). It reads no lengths on the
host, so it can be captured in a CUDA graph after a warm-up call per shape.

``MSLK_HSTU_CROSS_FWD=0`` turns it off (calls go to ``cross_varlen``).
Importing this module imports no FlyDSL.
"""

import os
from typing import Any, Optional, Tuple

import torch

from . import cross_varlen

_ENV: str = "MSLK_HSTU_CROSS_FWD"
_COMPUTE_DIMS: Tuple[int, ...] = (64, 128, 256)


def enabled() -> bool:
    return os.environ.get(_ENV, "1") != "0"


def supports(q: torch.Tensor, **kwargs: Any) -> bool:
    """The forward calls :func:`cross_varlen.supports` takes, unless turned off."""
    return enabled() and "dout" not in kwargs and cross_varlen.supports(q, **kwargs)


def _config(head_dim: int, max_q_len: int) -> Tuple[int, int, int]:
    """(block_m, waves, waves_per_eu) for a compute head dim;
    ``MSLK_HSTU_CROSS_FWD_CONFIG=block_m,waves,waves_per_eu`` forces one (for
    tuning and tests)."""
    forced = os.environ.get("MSLK_HSTU_CROSS_FWD_CONFIG")
    if forced:
        bm, w, wpe = (int(x) for x in forced.split(","))
        return bm, w, wpe
    if head_dim >= 256:
        # The O accumulator fills the registers (one wave per SIMD), so more
        # query rows per K/V tile load pays: 256 rows over 8 waves.
        return (256, 8, 1) if max_q_len > 128 else (128, 4, 1)
    return 128, 4, 2


def cross_fwd(
    q: torch.Tensor,
    *,
    max_seq_len: int,
    alpha: float,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    seq_offsets: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    max_q_len: int,
    shared_kv: bool = False,
    causal: bool = False,
    **_: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Before any FlyDSL compile (see cross_varlen._register_backward_op).
    cross_varlen._register_backward_op()
    from .cross_fwd_kernel import build_cross_fwd

    value = k if (shared_kv or v is None) else v
    total_q, num_heads, d_qk = q.shape
    d_v = value.shape[2]
    head_dim = next(d for d in _COMPUTE_DIMS if d >= max(d_qk, d_v))
    block_m, waves, wpe = _config(head_dim, int(max_q_len))
    dtype_str = "bf16" if q.dtype == torch.bfloat16 else "f16"
    shared = shared_kv or v is None
    # As TLX: bf16 only (gfx950's fp16 MFMA has a hazard with the packed fp32
    # subtract this softmax compiles to), distinct K/V, non-causal.
    lazy = (
        dtype_str == "bf16"
        and not shared
        and not causal
        and os.environ.get("MSLK_HSTU_CROSS_FWD_LAZY", "1") != "0"
    )
    run = build_cross_fwd(
        num_heads,
        k.shape[1],
        head_dim,
        d_qk,
        d_v,
        bool(causal),
        dtype_str,
        float(alpha),
        block_m,
        waves,
        wpe,
        lazy,
        shared,
    )
    q = q.contiguous()
    k = k.contiguous()
    value = value.contiguous()
    out = torch.empty((total_q, num_heads, d_v), dtype=q.dtype, device=q.device)
    M = torch.empty((total_q, num_heads), dtype=torch.float32, device=q.device)
    cu_q = cross_varlen._int32(seq_offsets_q)
    cu_kv = cross_varlen._int32(seq_offsets)
    run(
        q,
        k,
        value,
        out,
        M,
        cu_q,
        cu_kv,
        cu_q.shape[0] - 1,
        int(max_q_len),
        int(max_seq_len),
        torch.cuda.current_stream(q.device),
    )
    return out, M
