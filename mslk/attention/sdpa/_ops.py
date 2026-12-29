# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Aten SDPA contracts over MSLK FMHA, with inputs in [B, H, L, D]."""

from __future__ import annotations

import torch
from mslk.attention import fmha
from mslk.attention.fmha.attn_bias import LowerTriangularMask


def _bhld_to_bmhk(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2)


def _bmhk_to_bhld(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2)


def _fold_heads(*tensors: torch.Tensor) -> bool:
    """Whether to run [B, H, L, E] tensors as [B*H, L, 1, E] rather than [B, L, H, E].

    The kernels read a [B, L, H, E] view in place only if its heads are adjacent
    (stride(1) == E in [B, H, L, E] terms) and copy it otherwise, while folding
    heads into the batch is free for [B, H, L, E] storage. Pick the layout that
    copies fewer elements.
    """
    H = tensors[0].shape[1]
    if H == 1 or any(t.shape[1] != H for t in tensors):
        return False

    def foldable(t: torch.Tensor) -> bool:
        return (
            t.stride(0) == H * t.stride(1)
            and t.stride(2) == t.shape[-1]
            and t.stride(3) == 1
        )

    def heads_adjacent(t: torch.Tensor) -> bool:
        return t.stride(1) == t.shape[-1] and t.stride(3) == 1

    fold_copies = sum(t.numel() for t in tensors if not foldable(t))
    bmhk_copies = sum(t.numel() for t in tensors if not heads_adjacent(t))
    return fold_copies < bmhk_copies


def _bhld_to_folded(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0] * t.shape[1], t.shape[2], 1, t.shape[3])


def _folded_to_bhld(t: torch.Tensor, B: int, H: int) -> torch.Tensor:
    return t.reshape(B, H, t.shape[1], t.shape[3])


def _check_dropout(dropout_p: float) -> None:
    if dropout_p != 0.0:
        raise NotImplementedError("MSLK SDPA does not support dropout")


def _math_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_bias: torch.Tensor | None,
    is_causal: bool,
    bottom_right: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    scores = query.to(dtype) @ key.to(dtype).transpose(-2, -1)
    scores = scores * (query.shape[-1] ** -0.5 if scale is None else scale)
    if attn_bias is not None:
        scores = scores + attn_bias.to(dtype)
    if is_causal:
        diagonal = key.shape[-2] - query.shape[-2] if bottom_right else 0
        mask = torch.ones(
            query.shape[-2], key.shape[-2], device=query.device, dtype=torch.bool
        ).tril(diagonal=diagonal)
        scores = scores.masked_fill(~mask, -float("inf"))
    lse = scores.logsumexp(-1)
    # Bottom-right causal attention can contain rows with no visible keys.
    probabilities = torch.where(
        torch.isneginf(lse).unsqueeze(-1),
        0.0,
        (scores - lse.unsqueeze(-1)).exp(),
    )
    return probabilities, lse


def _math_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    is_causal: bool,
    bottom_right: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities, lse = _math_probabilities(
        query, key, attn_bias, is_causal, bottom_right, scale
    )
    return (probabilities @ value.to(probabilities.dtype)).to(value.dtype), lse


def _math_backward(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    is_causal: bool,
    bottom_right: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    probabilities, _ = _math_probabilities(
        query, key, attn_bias, is_causal, bottom_right, scale
    )
    grad = grad_out.to(probabilities.dtype)
    grad_probabilities = grad @ value.to(probabilities.dtype).transpose(-2, -1)
    grad_scores = probabilities * (
        grad_probabilities - (grad_probabilities * probabilities).sum(-1, keepdim=True)
    )
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    dq = (grad_scores @ key.to(probabilities.dtype)) * factor
    dk = (grad_scores.transpose(-2, -1) @ query.to(probabilities.dtype)) * factor
    dv = probabilities.transpose(-2, -1) @ grad
    db = (
        grad_scores.sum_to_size(attn_bias.shape).to(attn_bias.dtype)
        if attn_bias is not None
        else None
    )
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), db


def _fmha_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H = query.shape[:2]
    fold = _fold_heads(query, key, value)
    to_k = _bhld_to_folded if fold else _bhld_to_bmhk
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        to_k(query),
        to_k(key),
        to_k(value),
        attn_bias=LowerTriangularMask() if is_causal else None,
        scale=scale,
    )
    if not fold:
        return _bmhk_to_bhld(out), lse[..., : query.shape[-2]]
    lse = lse.reshape(B, H, lse.shape[-1])
    return _folded_to_bhld(out, B, H), lse[..., : query.shape[-2]]


def _fmha_backward(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H = query.shape[:2]
    fold = _fold_heads(query, key, value, out, grad_out)
    if fold:
        to_k = _bhld_to_folded
        lse = logsumexp.reshape(B * H, 1, logsumexp.shape[-1])
    else:
        to_k = _bhld_to_bmhk
        lse = logsumexp
    dq, dk, dv = fmha.memory_efficient_attention_backward(
        to_k(grad_out),
        to_k(out),
        lse,
        to_k(query),
        to_k(key),
        to_k(value),
        attn_bias=LowerTriangularMask() if is_causal else None,
        scale=scale,
    )
    if fold:
        return (
            _folded_to_bhld(dq, B, H),
            _folded_to_bhld(dk, B, H),
            _folded_to_bhld(dv, B, H),
        )
    return _bmhk_to_bhld(dq), _bmhk_to_bhld(dk), _bmhk_to_bhld(dv)


def sdpa_flash_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Match aten flash attention, including bottom-right causal alignment."""
    _check_dropout(dropout_p)
    if return_debug_mask:
        raise NotImplementedError("MSLK SDPA does not support debug masks")
    query_length, key_length = query.shape[-2], key.shape[-2]
    if is_causal and query_length != key_length:
        out, lse = _math_forward(query, key, value, None, True, True, scale)
    else:
        out, lse = _fmha_forward(query, key, value, is_causal, scale)
    empty = torch.empty(0, device=query.device, dtype=query.dtype)
    cum_seq = torch.empty(0, device=query.device, dtype=torch.int32)
    rng_state = torch.zeros(2, dtype=torch.int64, device="cpu")
    return out, lse, cum_seq, cum_seq, query_length, key_length, rng_state, empty, empty


def sdpa_flash_bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return independent query, key and value gradients for aten autograd."""
    _check_dropout(dropout_p)
    if is_causal and query.shape[-2] != key.shape[-2]:
        dq, dk, dv, _ = _math_backward(
            grad_out, query, key, value, None, True, True, scale
        )
        return dq, dk, dv
    return _fmha_backward(grad_out, query, key, value, out, logsumexp, is_causal, scale)


def sdpa_efficient_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match aten efficient attention with top-left causal alignment."""
    _check_dropout(dropout_p)
    if attn_bias is not None or (is_causal and query.shape[-2] != key.shape[-2]):
        out, lse = _math_forward(query, key, value, attn_bias, is_causal, False, scale)
    else:
        out, lse = _fmha_forward(query, key, value, is_causal, scale)
    if not compute_log_sumexp:
        lse = torch.empty(0, device=query.device, dtype=torch.float32)
    seed = torch.zeros((), device="cpu", dtype=torch.int64)
    offset = torch.zeros((), device="cpu", dtype=torch.int64)
    return out, lse, seed, offset


def sdpa_efficient_bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    dropout_p: float,
    grad_input_mask: list[bool],
    is_causal: bool = False,
    *,
    scale: float | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Return requested gradients, reducing broadcast bias gradients to its shape."""
    _check_dropout(dropout_p)
    if len(grad_input_mask) != 4:
        raise ValueError("grad_input_mask must have four entries")
    if attn_bias is not None or (is_causal and query.shape[-2] != key.shape[-2]):
        dq, dk, dv, db = _math_backward(
            grad_out, query, key, value, attn_bias, is_causal, False, scale
        )
    else:
        dq, dk, dv = _fmha_backward(
            grad_out, query, key, value, out, logsumexp, is_causal, scale
        )
        db = None
    return (
        dq if grad_input_mask[0] else None,
        dk if grad_input_mask[1] else None,
        dv if grad_input_mask[2] else None,
        db if grad_input_mask[3] else None,
    )


_aten_override_library: torch.library.Library | None = None


def enable_aten_override() -> None:
    """Replace aten flash/efficient CUDA kernels on ROCm until disabled."""
    global _aten_override_library
    if torch.version.hip is None:
        raise RuntimeError("MSLK aten override is ROCm-only")
    if _aten_override_library is not None:
        return
    library = torch.library.Library("aten", "IMPL", "CUDA")
    try:
        library.impl("_scaled_dot_product_flash_attention", sdpa_flash_fwd)
        library.impl("_scaled_dot_product_flash_attention_backward", sdpa_flash_bwd)
        library.impl("_scaled_dot_product_efficient_attention", sdpa_efficient_fwd)
        library.impl(
            "_scaled_dot_product_efficient_attention_backward", sdpa_efficient_bwd
        )
    except Exception:
        library._destroy()
        raise
    _aten_override_library = library


def disable_aten_override() -> None:
    """Remove this module's registrations and restore native aten kernels."""
    global _aten_override_library
    if _aten_override_library is not None:
        _aten_override_library._destroy()
        _aten_override_library = None
