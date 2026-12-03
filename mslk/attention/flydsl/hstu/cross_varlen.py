# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HSTU cross attention on MSLK's FlyDSL varlen attention (gfx950).

Softmax cross attention with separate query and KV offsets is plain varlen
flash attention, so the HSTU cross op's ``mslk`` backend runs it on:

- forward: :func:`mslk.attention.flydsl.flydsl_flash_attn_func` in varlen
  cross mode, returning the natural-log LSE padded per sequence;
- backward: the ``mslk_flydsl::fmha_bwd`` op, called with the packed offsets
  and the host maximum lengths.

Both take device offsets and host maximum lengths only, so neither syncs with
the host and both can be captured in a CUDA graph (after a warm-up call per
shape, which compiles the kernels).

``M`` follows the op's convention: base-2 LSE ``[T_q, H]`` float32, ``-inf``
for query rows with no keys (whose output is zero), as the reference computes
it. Any backend's backward can consume it.

Functions take the op's arguments in the routing convention (``fn(q, **args)``)
and assume :func:`supports` took the call; the dispatch module
(``mslk/attention/dispatch/hstu_cross.py``) sends other calls to the reference.
Importing this module imports no FlyDSL.
"""

import math
from typing import Any, List, Optional, Tuple

import torch

_LN2: float = math.log(2.0)
_HEAD_DIM_MAX: int = 256
_CAUSAL_NONE: int = 0
_CAUSAL_BOTTOM_RIGHT: int = 2
_DESCRIPTOR_BYTES: int = 1 << 32  # one buffer descriptor


def _arch(device: torch.device) -> str:
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


def supports(
    q: torch.Tensor,
    *,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    max_seq_len: int,
    max_q_len: Optional[int],
    seq_offsets_q: Optional[torch.Tensor],
    num_softmax_heads: int,
    truncate_method: str,
    num_targets: Optional[torch.Tensor],
    causal: bool,
    shared_kv: bool = False,
    **kwargs: Any,
) -> bool:
    """Whether the FlyDSL varlen path computes this call (forward or backward)
    as the reference does: softmax heads only, no truncation, no causal
    targets, f16/bf16, even head dims up to 256, on gfx950 with FlyDSL. Empty
    calls are left to the reference. A backward also needs ``max_q_len``,
    ``seq_offsets_q``, ``M`` and the forward output ``Out``; without them it
    would have to read lengths on the host or rerun the forward."""
    value = k if (shared_kv or v is None) else v
    dims = (q.shape[2], value.shape[2])
    accepted = (
        torch.version.hip is not None
        and q.is_cuda
        and num_softmax_heads == q.shape[1]
        and truncate_method == "none"
        and not (causal and num_targets is not None)
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == value.dtype == q.dtype
        and all(d > 0 and d % 2 == 0 and d <= _HEAD_DIM_MAX for d in dims)
        and max_seq_len > 0
        and max_q_len is not None
        and max_q_len > 0
        and seq_offsets_q is not None
        and q.shape[0] > 0
        and k.shape[0] > 0
        # The kernels take the row max before scaling, and divide by alpha.
        and kwargs.get("alpha", 1.0) > 0
        and _sequences_fit(q, k, value, max_seq_len, max_q_len)
    )
    if accepted and "dout" in kwargs:
        accepted = kwargs.get("M") is not None and (
            kwargs.get("Out") is not None or _usable_delta(q, kwargs.get("Delta"))
        )
    if not accepted or _arch(q.device) != "gfx950":
        return False
    from mslk.flydsl.common import is_flydsl_available

    return is_flydsl_available()


def _sequences_fit(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    max_seq_len: int,
    max_q_len: Optional[int],
) -> bool:
    """The kernels reach each sequence through one buffer descriptor, so one
    sequence's K and V (``max_seq_len`` rows), and Q and the output
    (``max_q_len`` rows), must each stay under 4 GiB."""
    if max_q_len is None:
        return True
    per_sequence = (
        max_seq_len * k.stride(0) * k.element_size(),
        max_seq_len * value.stride(0) * value.element_size(),
        max_q_len * q.stride(0) * q.element_size(),
        max_q_len * q.shape[1] * value.shape[2] * q.element_size(),
    )
    return max(per_sequence) < _DESCRIPTOR_BYTES


def backward_fits(
    q: torch.Tensor,
    *,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    max_seq_len: int,
    max_q_len: int,
    shared_kv: bool = False,
    **_: Any,
) -> bool:
    """Whether the FlyDSL backward can run this call: within its addressing
    limits, and with its fp32 scratch fitting in the memory available now (free
    on the device plus what PyTorch has cached but not allocated).

    - Addressing: the kernel reaches each sequence through one buffer
      descriptor, so one sequence's inputs and fp32 gradients must each stay
      under 4 GiB (the check the FlyDSL fmha op applies to its own calls).
    - Scratch: the kernel accumulates dK and dV in fp32 for every query head
      (before reducing GQA heads) and dQ in fp32, possibly split, at its compute
      head dim: about ``4 * H * D * 2 * (T_kv + T_q)`` bytes, several times the
      inputs at long KV (e.g. 58 GiB for 30M KV tokens with 4 heads at D=128).
    """
    from mslk.attention.fmha import flydsl as fmha_flydsl

    value = k if (shared_kv or v is None) else v
    head_dim = max(q.shape[2], value.shape[2])
    d_pad = next(d for d in fmha_flydsl._BWD_GFX950_HEAD_DIMS if d >= head_dim)
    if fmha_flydsl._gfx950_addressing_reasons(
        q.unsqueeze(0),
        k.unsqueeze(0),
        value.unsqueeze(0),
        max_q_len,
        max_seq_len,
        d_pad,
        q.shape[0] * q.shape[1],
    ):
        return False
    compute_dim = next(d for d in (64, 128, _HEAD_DIM_MAX) if d >= head_dim)
    need = 4 * q.shape[1] * compute_dim * 2 * (k.shape[0] + q.shape[0])
    free, _ = torch.cuda.mem_get_info(q.device)
    cached = torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(
        q.device
    )
    return need <= free + cached


def _register_backward_op() -> None:
    """Register ``mslk_flydsl::fmha_bwd`` (from ``mslk.attention.fmha``).

    The forward calls this before compiling: importing ``mslk.attention.fmha``
    touches ``torch._dynamo``, which imports Triton, and under TheRock Triton
    crashes if it loads after the ROCm SDK's LLVM, which FlyDSL loads when it
    compiles a kernel."""
    import mslk.attention.fmha.flydsl  # noqa: F401


def _usable_delta(q: torch.Tensor, Delta: Optional[torch.Tensor]) -> bool:
    """Whether a caller's ``Delta`` (rowsum of ``Out * dout``) can stand in for
    ``Out``: fp32 ``[T_q, H]`` on q's device, one value per query row and head."""
    return (
        Delta is not None
        and Delta.dtype == torch.float32
        and tuple(Delta.shape) == (q.shape[0], q.shape[1])
        and Delta.device == q.device
    )


def _int32(offsets: torch.Tensor) -> torch.Tensor:
    return offsets if offsets.dtype == torch.int32 else offsets.to(torch.int32)


def _lse_rows(lse: torch.Tensor, cu_q: torch.Tensor, total_q: int) -> torch.Tensor:
    """Padded per-sequence LSE ``[B, H, max_q]`` -> packed rows ``[T_q, H]``,
    gathered on the device (no host sync)."""
    rows = torch.arange(total_q, device=cu_q.device, dtype=cu_q.dtype)
    seq = torch.searchsorted(cu_q, rows, right=True) - 1
    return lse[seq, :, rows - cu_q[seq]]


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
    from mslk.attention.flydsl import flydsl_flash_attn_func

    _register_backward_op()
    value = k if (shared_kv or v is None) else v
    cu_q = _int32(seq_offsets_q)
    out, lse = flydsl_flash_attn_func(
        q,
        k,
        value,
        causal=causal,
        num_kv_heads=k.shape[1],
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=_int32(seq_offsets),
        max_seqlen_q=max_q_len,
        max_seqlen_kv=max_seq_len,
        cross_seqlen=True,
        return_lse=True,
        sm_scale=alpha,
    )
    M = (_lse_rows(lse, cu_q, q.shape[0]) / _LN2).contiguous()
    return out, M


def cross_bwd(
    q: torch.Tensor,
    *,
    dout: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    seq_offsets: torch.Tensor,
    max_seq_len: int,
    alpha: float,
    max_q_len: int,
    seq_offsets_q: torch.Tensor,
    causal: bool,
    shared_kv: bool,
    M: torch.Tensor,
    Out: Optional[torch.Tensor] = None,
    Delta: Optional[torch.Tensor] = None,
    **_: Any,
) -> List[torch.Tensor]:
    """Gradients ``[dq, dk]`` (``dk`` holds dK+dV) with shared K/V, else
    ``[dq, dk, dv]``. Uses the caller's ``Delta`` (fp32 ``[T_q, H]``, the
    rowsum of ``Out * dout``) when given, else computes it from ``Out``."""
    _register_backward_op()
    shared = shared_kv or v is None
    value = k if shared else v
    assert value is not None
    # Packed natural-log LSE [1, H, T_q]; -inf rows (no keys) get zero gradients.
    lse = (M.transpose(0, 1) * _LN2).unsqueeze(0).contiguous()
    delta = Delta.contiguous() if _usable_delta(q, Delta) else None
    assert delta is not None or Out is not None
    grad = dout.contiguous().unsqueeze(0)
    dq, dk, dv, _ = torch.ops.mslk_flydsl.fmha_bwd(
        q.unsqueeze(0),
        k.unsqueeze(0),
        value.unsqueeze(0),
        grad if delta is not None else Out.unsqueeze(0),  # not read with delta
        lse,
        grad,
        alpha,
        _CAUSAL_BOTTOM_RIGHT if causal else _CAUSAL_NONE,
        _int32(seq_offsets_q),
        _int32(seq_offsets),
        None,  # attn_bias
        False,  # needs_dbias
        -1,  # window_left
        None,  # dropout_seed
        0.0,  # dropout_p
        max_q_len,
        max_seq_len,
        delta,
    )
    dq, dk, dv = dq[0], dk[0], dv[0]
    if shared:
        return [dq, dk + dv]
    return [dq, dk, dv]
