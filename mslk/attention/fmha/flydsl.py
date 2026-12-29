# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""FlyDSL FMHA with backward available through ROCm dispatch.

This lets FlyDSL's MFMA backward kernel (`mslk.attention.flydsl.fmha_bwd_mfma`)
be exercised through the SAME `test/attention/fmha/test_backward.py` machinery
that judges CK's `ck.BwOp` (both are covered by `test_backward`'s `ALL_BW_OPS`
parametrization there).

Part of `ALL_BW_OPS` in `mslk/attention/fmha/__init__.py` (guarded by
`torch.version.hip`), which broadens which test files (`test_mem_eff_attention.py`,
`test_forward.py`) exercise this op. It is also the second entry of
`dispatch.py`'s ROCm `_dispatch_bw()` priority list, after `ck.BwOp`: CK wins
on the archs it is built for and declines the rest (`SUPPORTED_GFX_ARCHS`), which
is when this op is selected.

Stride-aware addressing: the kernel supports Q/K/V/dO with a possibly-non-
contiguous per-tensor row pitch — e.g. a packed-`qkv` tensor sliced/unbound
into Q/K/V views. The kernel still requires each tensor to be flat *within* a
row (last dim D stride-1, H-axis stride exactly D — i.e. only the outer
B/M-or-N row pitch may differ from the contiguous `H*D`). Inputs that violate
this (transposed H, non-unit D stride, a stride-0 broadcast grad such as the one
`out.sum().backward()` produces) and K/V with different row pitches are copied
to a contiguous layout in `apply` rather than declined. On gfx950 the kernel
masks head widths, with odd widths padded to even. Other supported architectures
use head widths padded to a multiple of 32.

Non-goals (intentionally excluded rather than left as silent gaps -- each
entry below is enforced generically, see the cited mechanism, and has its own
negative-path test in `test_backward.py`):
- Dropout off gfx950: only the gfx950 kernel regenerates the forward's mask
  (`_dropout_bwd_reasons()`). `FwOp` pins this op for training-mode dropout.
- True 5D BMGHK (`d.query.ndim == 5`, multi-query-group layout distinct from
  GQA-via-4D-broadcast, which IS supported): no MSLK caller found; rejected
  generically by the same `not_supported_reasons()`'s
  `not cls.SUPPORTS_BMGHK and d.query.ndim == 5` check (`SUPPORTS_BMGHK = False`
  below). Revisit if a caller needs the 5-D layout.
- Paged-KV / gappy-keys backward (`PagedBlockDiagonal*Mask`,
  `BlockDiagonal*GappyKeys*Mask`): these are inference-serving-only shapes in
  MSLK (`tree_attention.py`'s forward-only code path never reaches
  `flydsl.BwOp`); no backward caller found. Rejected generically via
  `SUPPORTED_ATTN_BIAS_TYPES` not listing them (falls through to the base
  class's `type(d.attn_bias) not in cls.SUPPORTED_ATTN_BIAS_TYPES` check).
  Revisit if a backward caller for paged/gappy attention appears.
"""

import importlib.util
import math
from typing import Any, Iterable, List, Mapping, Optional, Set, Tuple

import torch
from mslk.utils.device import is_gfx950

from .attn_bias import (
    BlockDiagonalCausalFromBottomRightMask,
    BlockDiagonalCausalLocalAttentionFromBottomRightMask,
    BlockDiagonalCausalLocalAttentionMask,
    BlockDiagonalCausalMask,
    BlockDiagonalCausalWithOffsetGappyKeysMask,
    BlockDiagonalCausalWithOffsetPaddedKeysMask,
    BlockDiagonalGappyKeysMask,
    BlockDiagonalMask,
    BlockDiagonalPaddedKeysMask,
    LowerTriangularFromBottomRightLocalAttentionMask,
    LowerTriangularFromBottomRightMask,
    LowerTriangularMask,
    LowerTriangularMaskWithTensorBias,
    PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
    PagedBlockDiagonalGappyKeysMask,
    PagedBlockDiagonalPaddedKeysMask,
)
from .common import AttentionBwOpBase, AttentionFwOpBase, Context, Gradients, Inputs
from .utils.op_common import get_operator, register_operator

# ============================ Forward op (flydslF) ============================
# Wraps ``mslk.attention.flydsl.flydsl_flash_attn_func`` as a drop-in for
# ``ck.FwOp``: bf16/f16, head dims in [1, 256] (value may differ from query;
# non-native dims masked in-kernel), causal/non-causal self-attention, additive
# tensor bias, sliding-window, varlen, padded/gappy keys, paged KV, all 18
# attn_bias types, BMHK and BMGHK. Gradients dispatch to the native BwOp below
# (or ck.BwOp).

# Causal mask types (LowerTriangularMaskWithTensorBias is causal + tensor bias).
_CAUSAL_BIAS_TYPES = (
    LowerTriangularMask,
    LowerTriangularFromBottomRightMask,
    LowerTriangularFromBottomRightLocalAttentionMask,
    LowerTriangularMaskWithTensorBias,
    BlockDiagonalCausalMask,
    BlockDiagonalCausalFromBottomRightMask,
    BlockDiagonalCausalWithOffsetPaddedKeysMask,
    BlockDiagonalCausalWithOffsetGappyKeysMask,
    BlockDiagonalCausalLocalAttentionMask,
    BlockDiagonalCausalLocalAttentionFromBottomRightMask,
    PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
)

# Sliding-window (local) mask types carrying a _window_size.
_WINDOW_BIAS_TYPES = (
    LowerTriangularFromBottomRightLocalAttentionMask,
    BlockDiagonalCausalLocalAttentionMask,
    BlockDiagonalCausalLocalAttentionFromBottomRightMask,
)

# Causal tri-state mirroring ck.py's _CustomMaskType and fmha_bwd_mfma.py's
# CAUSAL_* constants. Duplicated: importing it would pull FlyDSL in eagerly.
CAUSAL_NONE = 0
CAUSAL_TOP_LEFT = 1
CAUSAL_BOTTOM_RIGHT = 2

# Disjoint by construction: BlockDiagonalCausalFromBottomRightMask derives
# from BlockDiagonalMask, and LowerTriangularFromBottomRightMask from AttentionBias.
_TOP_LEFT_CAUSAL_TYPES = (
    LowerTriangularMask,
    LowerTriangularMaskWithTensorBias,
    BlockDiagonalCausalMask,
)
_BOTTOM_RIGHT_CAUSAL_TYPES = (
    LowerTriangularFromBottomRightMask,
    BlockDiagonalCausalFromBottomRightMask,
)

# Varlen-local (windowed) top-left type; drives causal_top_left.
_VARLEN_WINDOW_TOPLEFT_TYPES = (BlockDiagonalCausalLocalAttentionMask,)


def _pack_varlen_lse(lse: torch.Tensor, q_seqinfo: Any) -> torch.Tensor:
    """Padded per-batch LSE [B, H, max_seqlen_q] -> packed [1, H, total_q].

    Mirrors ck.FwOp's packed layout so ck.BwOp (VARLEN_LSE_PACKED=True) reads the
    right rows. Padded tail rows (q_row >= seqlen_q) are dropped per batch.
    """
    parts = [
        sl[:, : end - start]
        for sl, (start, end) in zip(lse.unbind(0), q_seqinfo.intervals())
    ]
    return torch.cat(parts, dim=1).unsqueeze(0)


# Varlen (packed cu_seqlens) mask types; q/k/v arrive as [1, total, H, D].
_VARLEN_BIAS_TYPES = (
    BlockDiagonalMask,
    BlockDiagonalCausalMask,
    BlockDiagonalCausalFromBottomRightMask,
    BlockDiagonalCausalLocalAttentionMask,
    BlockDiagonalCausalLocalAttentionFromBottomRightMask,
)

# Paged-KV mask types, driven through the kernel's vLLM paged path (native D 64/128;
# any page_size that is a multiple of 64, remapped to 64-row sub-pages).
_PAGED_BIAS_TYPES = (
    PagedBlockDiagonalPaddedKeysMask,
    PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
)
# 96 runs masked at 128: the kernel reads Q and the cache at their own head dim.
_PAGED_HEAD_DIMS = (64, 96, 128)
# The generic paged kernel tiles KV at PAGE_SIZE == BLOCK_N == 64; paged-gappy
# reshapes any physical page_size to 64-row sub-pages (see _apply_bmhk).
_KERNEL_PAGE_SIZE = 64

# Paged-gappy: handled by a host gather through block_tables into a tight packing on
# the varlen path (page-size-agnostic, no kernel paged path). Non-causal.
_PAGED_GAPPY_TYPES = (PagedBlockDiagonalGappyKeysMask,)

# Padded/gappy KV: blocks at k_seqinfo.seqstart with valid length k_seqinfo.seqlen,
# gathered into a tight packing on the varlen path. WithOffset causal = bottom-right.
_PADDED_GAPPY_BIAS_TYPES = (
    BlockDiagonalPaddedKeysMask,
    BlockDiagonalGappyKeysMask,
    BlockDiagonalCausalWithOffsetPaddedKeysMask,
    BlockDiagonalCausalWithOffsetGappyKeysMask,
)


def _is_flydsl_available() -> bool:
    try:
        from mslk.flydsl.common import is_flydsl_available

        return is_flydsl_available()
    except Exception:
        return False


def _is_flydsl_dropout_seed(rng_state: Any, device: torch.device) -> bool:
    """Whether `rng_state` is the device int64[1] seed flydsl.FwOp keeps."""
    return (
        isinstance(rng_state, torch.Tensor)
        and rng_state.dtype == torch.int64
        and rng_state.shape == (1,)
        and rng_state.device == device
    )


def _dropout_bwd_reasons(d: Inputs) -> List[str]:
    """Why flydsl.BwOp cannot regenerate and apply the forward's dropout mask."""
    if not is_gfx950():
        return ["dropout backward is implemented for gfx950 only"]
    return []


@register_operator
class FwOp(AttentionFwOpBase):
    """FlyDSL flash-attention forward (gfx942 generic / gfx950 dualwave)."""

    SUPPORTED_GFX_ARCHS: set[str] = {"gfx942", "gfx950"}

    OPERATOR = True if importlib.util.find_spec("flydsl") else None
    SUPPORTED_DEVICES: Set[str] = {"cuda"}
    SUPPORTED_DTYPES: Set[torch.dtype] = {torch.half, torch.bfloat16}
    # [1, 256] via generic/dualwave; (256, 512] via small-attention kernel on gfx950.
    SUPPORTED_MAX_K = 512
    SUPPORTED_MIN_K = 1

    SUPPORTED_ATTN_BIAS_TYPES: Iterable[Any] = (
        type(None),
        torch.Tensor,
        LowerTriangularMask,
        LowerTriangularFromBottomRightMask,
        LowerTriangularMaskWithTensorBias,
        LowerTriangularFromBottomRightLocalAttentionMask,
        BlockDiagonalMask,
        BlockDiagonalCausalMask,
        BlockDiagonalCausalFromBottomRightMask,
        BlockDiagonalPaddedKeysMask,
        BlockDiagonalGappyKeysMask,
        BlockDiagonalCausalWithOffsetPaddedKeysMask,
        BlockDiagonalCausalWithOffsetGappyKeysMask,
        BlockDiagonalCausalLocalAttentionMask,
        BlockDiagonalCausalLocalAttentionFromBottomRightMask,
        PagedBlockDiagonalPaddedKeysMask,
        PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
        PagedBlockDiagonalGappyKeysMask,
    )

    SUPPORTS_DROPOUT = True
    SUPPORTS_CUSTOM_SCALE = True
    SUPPORTS_DIFFERENT_VALUE_EMBED = True
    SUPPORTS_BMGHK = True
    SUPPORTS_PARTIAL = True
    # The kernel writes padded per-batch LSE [B, H, max_seqlen_q]; _apply_bmhk
    # repacks varlen LSE to [1, H, total_q] so this matches BwOp/ck.BwOp (True).
    VARLEN_LSE_PACKED = True
    NAME = "flydslF"

    # Match ck.FwOp's tolerances (same MFMA reduced-precision accumulation).
    ERROR_ATOL: Mapping[torch.dtype, float] = {
        torch.float: 3e-4,
        torch.half: 6e-3,
        torch.bfloat16: 2.8e-2,
    }
    ERROR_RTOL: Mapping[torch.dtype, float] = {
        torch.float: 2e-5,
        torch.half: 3e-3,
        torch.bfloat16: 2e-2,
    }

    # 96 is non-native, to exercise in-kernel head-dim masking.
    _TEST_K: List[int] = [64, 96, 128, 256, 512]

    @classmethod
    def not_supported_reasons(cls, d: Inputs) -> List[str]:
        reasons = super().not_supported_reasons(d)
        if not 0.0 <= d.p < 1.0:
            reasons.append("dropout probability must be in [0, 1)")

        if not _is_flydsl_available():
            reasons.append("FlyDSL unavailable on this device/arch")

        K = d.query.shape[-1]
        Kv = d.value.shape[-1]
        if not (1 <= K <= 512):
            reasons.append(f"query head_dim={K} out of range [1, 512]")
        if max(K, d.value.shape[-1]) > 256:
            reasons.extend(_small_attn_input_reasons(d))
        # Empty KV (BMHK/BMGHK: dim 1 is the key sequence) cannot be launched;
        # decline so dispatch falls through to an op that returns out=0/lse=-inf.
        if d.key.shape[1] == 0:
            reasons.append("key sequence length must be > 0")
        if Kv != K and isinstance(d.attn_bias, _PAGED_BIAS_TYPES + _PAGED_GAPPY_TYPES):
            reasons.append("paged KV needs value head_dim == query head_dim")

        # Paged KV kernel fixes PAGE_SIZE 64 and D in {64, 128}; a larger physical
        # page_size (multiple of 64) is remapped to 64-row sub-pages in _apply_bmhk.
        if isinstance(d.attn_bias, _PAGED_BIAS_TYPES):
            if d.attn_bias.page_size % _KERNEL_PAGE_SIZE != 0:
                reasons.append(
                    f"paged page_size={d.attn_bias.page_size} must be a "
                    f"multiple of {_KERNEL_PAGE_SIZE}"
                )
            if K not in _PAGED_HEAD_DIMS:
                reasons.append(
                    f"paged head_dim={K} unsupported (kernel paged: {_PAGED_HEAD_DIMS})"
                )
        # Paged-gappy uses the generic paged kernel (per-row page lookup), which
        # masks non-native head dims; page_size must be a multiple of the kernel's 64.
        if isinstance(d.attn_bias, _PAGED_GAPPY_TYPES):
            if d.attn_bias.page_size % _KERNEL_PAGE_SIZE != 0:
                reasons.append(
                    f"paged-gappy page_size={d.attn_bias.page_size} must be a "
                    f"multiple of {_KERNEL_PAGE_SIZE}"
                )
        # Dense bottom-right causal cross-attention requires Mq <= Mkv; for Mq > Mkv
        # the leading rows are fully masked (undefined softmax).
        elif isinstance(d.attn_bias, LowerTriangularFromBottomRightMask):
            if d.query.shape[1] > d.key.shape[1]:
                reasons.append("LowerTriangularFromBottomRightMask requires Mq <= Mkv")
        # Other dense masks are self-attention only (varlen/paged/gappy handle
        # cross-length via their own paths).
        elif not isinstance(
            d.attn_bias,
            _VARLEN_BIAS_TYPES
            + _PADDED_GAPPY_BIAS_TYPES
            + _PAGED_BIAS_TYPES
            + _PAGED_GAPPY_TYPES,
        ):
            if d.query.shape[1] != d.key.shape[1] and K <= 256:
                _has_bias = isinstance(
                    d.attn_bias, (torch.Tensor, LowerTriangularMaskWithTensorBias)
                )
                if _has_bias:
                    reasons.append(
                        "cross-attention Mq != Mkv with additive bias not supported"
                    )
                if d.p != 0.0:
                    reasons.append(
                        "cross-attention Mq != Mkv with dropout not supported"
                    )

        # Native paged KV has no backward: the dualwave route emits no LSE and there
        # is no paged backward op, so a gradient request (return_lse on that route)
        # would fail at run time. Decline so grad cases dispatch elsewhere.
        _needs_grad = (
            d.query.requires_grad or d.key.requires_grad or d.value.requires_grad
        )
        if _needs_grad and isinstance(d.attn_bias, _PAGED_BIAS_TYPES):
            reasons.append("native paged KV does not support gradients (no backward)")
        # Partial attention needs the LSE. Most native paged routes return it, but
        # the bf16 dualwave paged route (non-causal, Sq > 256 on gfx950) does not,
        # so decline all native paged KV for partial attention.
        if d.is_partial and isinstance(d.attn_bias, _PAGED_BIAS_TYPES):
            reasons.append(
                "partial attention is not supported on native paged KV "
                "(not every native paged route returns LSE)"
            )
        # Training-mode dropout pins flydsl.BwOp; decline what it cannot serve.
        if _needs_grad and d.p != 0.0:
            reasons.extend(
                f"dropout backward (flydsl.BwOp): {r}"
                for r in BwOp.not_supported_reasons(d)
            )

        # Non-gappy paged KV hardcodes 1/sqrt(head_dim); a custom scale is silently
        # ignored (only gappy paged folds sm_scale).
        if d.scale is not None and isinstance(d.attn_bias, _PAGED_BIAS_TYPES):
            reasons.append("custom scale is not supported for native paged KV")

        # Q/K/V must be last-dim contiguous.  Buffer-resource loads need only
        # element alignment (4 bytes on GFX9+); the old 16-byte check was
        # conservative and rejected valid packed-QKV slices at odd offsets.
        for _name, _t in (("query", d.query), ("key", d.key), ("value", d.value)):
            if _t.stride(-1) != 1:
                reasons.append(f"{_name} last dim must be contiguous (stride==1)")
            elif _t.data_ptr() % _t.element_size() != 0:
                reasons.append(
                    f"{_name} base pointer must be {_t.element_size()}-byte aligned"
                )

        # Tensor bias dtype is cast to the query dtype in _apply_bmhk, so any
        # floating-point bias is accepted (fp32 ALiBi slopes, hand-built masks).

        return reasons

    @classmethod
    def apply(
        cls, inp: Inputs, needs_gradient: bool
    ) -> Tuple[torch.Tensor, Optional[Context]]:
        if not 0.0 <= inp.p < 1.0:
            raise ValueError("dropout probability must be in [0, 1)")
        if type(inp.attn_bias) not in cls.SUPPORTED_ATTN_BIAS_TYPES:
            raise NotImplementedError("Unsupported attn_bias type")
        if inp.query.ndim == 4:
            D = inp.query.shape[-1]
            if max(D, inp.value.shape[-1]) > 256:
                reasons = _small_attn_input_reasons(inp)
                if reasons:
                    raise NotImplementedError("; ".join(reasons))
                out, lse = cls._apply_small_attn_fwd(inp, needs_gradient)
                ctx: Optional[Context] = None
                if needs_gradient:
                    if lse is None:
                        raise RuntimeError(
                            "FlyDSL forward did not return LSE for backward"
                        )
                    ctx = Context(lse=lse, out=out, op_bw=None)
                return out, ctx
        if inp.query.ndim == 5:
            return cls._apply_bmghk(inp, needs_gradient)
        if inp.query.ndim != 4:
            raise NotImplementedError("Unsupported number of dimensions")
        return cls._apply_bmhk(inp, needs_gradient)

    # ------------------------------------------------------------------ BMGHK
    @classmethod
    def _apply_bmghk(
        cls, inp: Inputs, needs_gradient: bool
    ) -> Tuple[torch.Tensor, Optional[Context]]:
        # Flatten the G group axis into H (as ck.FwOp does): expanded 5-D KV
        # (stride[3]==0) -> as_strided drop, otherwise flatten(2, 3).
        [_, _, G, Hq, _] = inp.query.shape
        if inp.key.stride()[3] == 0:
            ks, kst = inp.key.size(), inp.key.stride()
            key = inp.key.as_strided(
                (ks[0], ks[1], ks[2], ks[4]), (kst[0], kst[1], kst[2], kst[4])
            )
            vs, vst = inp.value.size(), inp.value.stride()
            value = inp.value.as_strided(
                (vs[0], vs[1], vs[2], vs[4]), (vst[0], vst[1], vst[2], vst[4])
            )
        else:
            key = inp.key.flatten(2, 3)
            value = inp.value.flatten(2, 3)
        # A 5-D tensor bias [B, G, H, q, kv] flattens (G, H) to match the folded
        # head axis; mask objects pass through unchanged.
        bias_flat = inp.attn_bias
        if isinstance(bias_flat, torch.Tensor) and bias_flat.ndim == 5:
            bias_flat = bias_flat.flatten(1, 2)
        elif isinstance(bias_flat, LowerTriangularMaskWithTensorBias):
            _bt = bias_flat._bias
            if _bt.ndim == 5:
                bias_flat = LowerTriangularMaskWithTensorBias(_bt.flatten(1, 2))
        flat = Inputs(
            query=inp.query.flatten(2, 3),
            key=key,
            value=value,
            attn_bias=bias_flat,
            p=inp.p,
            scale=inp.scale,
            output_dtype=inp.output_dtype,
        )
        out, ctx = cls._apply_bmhk(flat, needs_gradient)
        out = out.unflatten(2, (G, Hq))
        if ctx is not None:
            # Update the existing context in place so dropout rng_state (and any
            # other fields) survive; flydsl.BwOp needs that seed to regenerate the
            # forward's dropout mask for 5-D inputs.
            ctx.lse = ctx.lse.unflatten(1, (G, Hq))
            ctx.out = out
        return out, ctx

    # ------------------------------------------------------------------- BMHK
    @classmethod
    def _apply_bmhk(
        cls, inp: Inputs, needs_gradient: bool
    ) -> Tuple[torch.Tensor, Optional[Context]]:
        from mslk.attention.flydsl import flydsl_flash_attn_func
        from mslk.attention.flydsl.flash_attn_interface import short_q_kv_splits

        bias = inp.attn_bias
        causal = isinstance(bias, _CAUSAL_BIAS_TYPES)

        # Head dims: the kernel reads Q/K rows Dqk wide and V/O rows Dv wide and
        # masks the columns up to its compute width, so nothing is copied, paged
        # caches included. It moves whole dwords, so an odd dim gets one zero
        # column (a copy).
        Dqk = inp.query.shape[-1]
        Dv = inp.value.shape[-1]
        Dqk_pad, Dv_pad = Dqk + Dqk % 2, Dv + Dv % 2

        def _pad_to(t: torch.Tensor, d: int) -> torch.Tensor:
            return (
                torch.nn.functional.pad(t, (0, d - t.shape[-1]))
                if d != t.shape[-1]
                else t
            )

        kw: dict = {"causal": causal, "num_kv_heads": inp.key.shape[-2]}

        # xformers keeps kv > q - window_size (window_size keys); window_left
        # counts the keys before the query's own, as in flash-attention.
        if isinstance(bias, _WINDOW_BIAS_TYPES):
            kw["window_left"] = int(bias._window_size) - 1

        if isinstance(bias, torch.Tensor):
            kw["bias"] = bias.to(inp.query.dtype)
        elif isinstance(bias, LowerTriangularMaskWithTensorBias):
            kw["bias"] = bias._bias.to(inp.query.dtype)

        # Dense/varlen fold sm_scale at build time; when padding Q/K, pin the
        # native scale so the padded 1/sqrt(Dqk_pad) does not change the result.
        if inp.scale is not None:
            kw["sm_scale"] = float(inp.scale)
        elif Dqk_pad != Dqk:
            kw["sm_scale"] = 1.0 / math.sqrt(Dqk)

        kw["return_lse"] = needs_gradient

        # Dropout: per-call device seed, kept as rng_state for the backward. _run
        # applies the 1/(1-p) scale.
        rng_state = None
        if inp.p != 0.0:
            from mslk.attention.flydsl.dropout_philox import draw_dropout_seed

            rng_state = draw_dropout_seed(inp.query.device)
            kw["dropout_p"] = inp.p
            kw["dropout_seed"] = rng_state

        # Shared tail: pad the head dim, call, unpack LSE, slice padded columns off O,
        # restore input shape (slice/reshape are no-ops when a path didn't pad).
        def _run(q, k, v, pad=True):
            if pad:
                q, k, v = _pad_to(q, Dqk_pad), _pad_to(k, Dqk_pad), _pad_to(v, Dv_pad)
            result = flydsl_flash_attn_func(q, k, v, **kw)
            out, lse = result if needs_gradient else (result, None)
            out = out[..., :Dv].reshape(*inp.query.shape[:-1], Dv)
            if inp.p != 0.0:
                out = out * (1.0 / (1.0 - inp.p))
            return out, lse

        def _set_varlen_kw(cu_q, cu_kv, max_q, max_kv, cross):
            kw["cu_seqlens_q"] = cu_q
            kw["cu_seqlens_kv"] = cu_kv
            kw["max_seqlen_q"] = max_q
            kw["max_seqlen_kv"] = max_kv
            kw["cross_seqlen"] = cross

        # Pack q/k/v to flat [total, H, D] for the varlen path.
        def _flatten_qkv():
            q = inp.query.reshape(-1, inp.query.shape[-2], inp.query.shape[-1])
            k = inp.key.reshape(-1, inp.key.shape[-2], inp.key.shape[-1])
            v = inp.value.reshape(-1, inp.value.shape[-2], inp.value.shape[-1])
            return q, k, v

        if isinstance(bias, _PAGED_BIAS_TYPES):
            # Paged KV: Q packed [1, total_q, H, D], K/V the physical page cache.
            # Drives the kernel's varlen+paged path. Head dims are even
            # (_PAGED_HEAD_DIMS), so pad=False.
            H = inp.query.shape[-2]
            Hkv = inp.key.shape[-2]
            Dk = inp.key.shape[-1]
            q = inp.query.reshape(-1, H, inp.query.shape[-1])
            page_size = int(bias.page_size)
            # The paged kernel fixes PAGE_SIZE == 64. For a larger physical page_size
            # (a multiple of 64), reshape the cache into 64-row sub-pages and expand
            # block_table so each logical page p maps to sub-pages [p*sub, p*sub+sub);
            # this preserves the physical layout while giving the kernel 64-row pages.
            sub = page_size // _KERNEL_PAGE_SIZE
            k = inp.key.reshape(-1, _KERNEL_PAGE_SIZE, Hkv, Dk)
            v = inp.value.reshape(-1, _KERNEL_PAGE_SIZE, Hkv, Dk)
            seqlen_k = bias.k_seqinfo.seqlen.to(q.device)
            # cu_seqlens_kv = cumulative per-seq KV lengths; pages via block_table.
            kseq = torch.nn.functional.pad(
                seqlen_k.to(torch.int32).cumsum(0, dtype=torch.int32), (1, 0)
            )
            _set_varlen_kw(
                bias.q_seqinfo.seqstart.to(q.device),
                kseq,
                int(bias.q_seqinfo.max_seqlen),
                int(bias.k_seqinfo.max_seqlen),
                True,
            )
            bt = bias.block_tables.to(torch.int32).to(q.device)
            if sub > 1:
                bt = (
                    bt.unsqueeze(-1) * sub
                    + torch.arange(sub, dtype=torch.int32, device=q.device)
                ).reshape(bt.shape[0], bt.shape[1] * sub)
            kw["block_table"] = bt
            kw["seqlen_k"] = seqlen_k
            kw["kv_cache_layout"] = "linear"
            out, lse = _run(q, k, v, pad=False)
        elif isinstance(bias, _PADDED_GAPPY_BIAS_TYPES):
            # Padded/gappy KV: pass the ORIGINAL K/V store (no repack) plus a per-seq
            # absolute KV start; the kernel gathers each seq in-place. seqstart and
            # seqlen are already device tensors, so no host sync.
            q, k, v = _flatten_qkv()
            seqlen_kv = bias.k_seqinfo.seqlen.to(torch.int32).to(q.device)
            kcum = torch.nn.functional.pad(
                seqlen_kv.cumsum(0, dtype=torch.int32), (1, 0)
            )
            _set_varlen_kw(
                bias.q_seqinfo.seqstart.to(q.device),
                kcum,
                int(bias.q_seqinfo.max_seqlen),
                int(bias.k_seqinfo.max_seqlen),
                True,
            )
            kw["kv_seqstart"] = bias.k_seqinfo.seqstart.to(torch.int32).to(q.device)
            out, lse = _run(q, k, v)
        elif isinstance(bias, _PAGED_GAPPY_TYPES):
            # Paged-gappy KV: pass the physical page cache as-is; the kernel resolves
            # each row's page (per-row, since a non-aligned logical start straddles
            # pages) from block_table + a per-seq logical start. No host gather.
            # k_seqinfo: seqstart_py = per-seq logical start, seqlen_py = logical end.
            H = inp.query.shape[-2]
            Hkv = inp.key.shape[-2]
            Dk = inp.key.shape[-1]
            q = _pad_to(inp.query.reshape(-1, H, Dk), Dqk_pad)
            page_size = int(bias.page_size)
            # The generic paged kernel fixes PAGE_SIZE == BLOCK_N == 64. Reshape the
            # physical cache to 64-row sub-pages and expand block_table so each
            # logical page p maps to sub-pages [p*sub, p*sub+sub); this keeps the
            # in-kernel per-row page lookup valid at any physical page_size. An odd
            # head dim gets one zero column, as on the other paths.
            sub = page_size // _KERNEL_PAGE_SIZE
            k = _pad_to(inp.key.reshape(-1, _KERNEL_PAGE_SIZE, Hkv, Dk), Dqk_pad)
            v = _pad_to(inp.value.reshape(-1, _KERNEL_PAGE_SIZE, Hkv, Dk), Dv_pad)
            # sm_scale (pinned above for an odd head dim) is folded by the generic
            # paged kernel, so no Q pre-scale is needed.
            bt = bias.block_tables.to(torch.int32).to(q.device)
            bt64 = (
                bt.unsqueeze(-1) * sub
                + torch.arange(sub, dtype=torch.int32, device=q.device)
            ).reshape(bt.shape[0], bt.shape[1] * sub)
            # seqstart is [B+1] (per-seq logical start + trailing sentinel); seqlen
            # is [B] logical ends. Per-seq length = end - start.
            B_kv = bias.k_seqinfo.seqlen.shape[0]
            kstart = bias.k_seqinfo.seqstart[:B_kv].to(torch.int32)
            kend = bias.k_seqinfo.seqlen.to(torch.int32)
            kseqlen = (kend - kstart).to(q.device)
            kcum = torch.nn.functional.pad(kseqlen.cumsum(0, dtype=torch.int32), (1, 0))
            kw["cu_seqlens_q"] = bias.q_seqinfo.seqstart.to(q.device)
            kw["cu_seqlens_kv"] = kcum
            kw["max_seqlen_q"] = int(bias.q_seqinfo.max_seqlen)
            kw["max_seqlen_kv"] = int(bias.k_seqinfo.max_seqlen)
            kw["cross_seqlen"] = True
            kw["block_table"] = bt64
            kw["kv_seqstart"] = kstart.to(q.device)
            kw["kv_cache_layout"] = "linear"
            out, lse = _run(q, k, v, pad=False)
        elif isinstance(bias, _VARLEN_BIAS_TYPES):
            # Packed varlen via per-sequence seqstart offsets; per-block q/k lengths
            # may differ (cross_seqlen).
            q, k, v = _flatten_qkv()
            qseq = bias.q_seqinfo.seqstart.to(q.device)
            kseq = bias.k_seqinfo.seqstart.to(q.device)
            max_q = int(bias.q_seqinfo.max_seqlen)
            max_kv = int(bias.k_seqinfo.max_seqlen)
            # cross_seqlen enables the general (per-block q!=k length) path; it is a
            # correctness superset of the equal-length fast path, so err toward True.
            # Decide WITHOUT a device->host sync (torch.equal(.cpu()) breaks CUDA-graph
            # capture): unequal max => cross; identical seqstart object => not cross;
            # otherwise assume cross (rare distinct-but-equal layouts lose only the
            # equal-length optimization, never correctness).
            cross = (max_q != max_kv) or (qseq is not kseq)
            _set_varlen_kw(qseq, kseq, max_q, max_kv, cross)
            # Top-left-aligned masks need causal_top_left (kernel default is
            # bottom-right); the ...FromBottomRight variant keeps the default.
            if isinstance(
                bias, (BlockDiagonalCausalMask,) + _VARLEN_WINDOW_TOPLEFT_TYPES
            ):
                kw["causal_top_left"] = True
            out, lse = _run(q, k, v)
        elif Dqk > 256 and _is_small_attn(Dqk, inp.query.shape[1], inp.key.shape[1]):
            # Small-attention forward for D>256 with tiny sequences (gfx950 only).
            out, lse = cls._apply_small_attn_fwd(inp, needs_gradient)
        else:
            Mq = inp.query.shape[1]
            Mkv = inp.key.shape[1]
            if Mq != Mkv and not (
                bias is None
                and inp.p == 0.0
                and short_q_kv_splits(
                    inp.query.shape[0],
                    inp.query.shape[2],
                    Mq,
                    Mkv,
                    Dqk_pad,
                    inp.query.device,
                )
                > 1
            ):
                # Dense cross-attention runs on the varlen path with synthetic
                # per-batch cu_seqlens, except where the dense kernel splits KV.
                B = inp.query.shape[0]
                device = inp.query.device
                q, k, v = _flatten_qkv()
                cu_q = torch.arange(
                    0, (B + 1) * Mq, Mq, dtype=torch.int32, device=device
                )
                cu_kv = torch.arange(
                    0, (B + 1) * Mkv, Mkv, dtype=torch.int32, device=device
                )
                _set_varlen_kw(cu_q, cu_kv, Mq, Mkv, True)
                if isinstance(bias, _TOP_LEFT_CAUSAL_TYPES):
                    kw["causal_top_left"] = True
                out, lse = _run(q, k, v)
            else:
                out, lse = _run(inp.query, inp.key, inp.value)

        # The kernel returns varlen LSE padded per-batch as [B, H, max_seqlen_q].
        # Repack it to the [1, H, total_q] packed layout (VARLEN_LSE_PACKED=True) so
        # ck.BwOp and automatic dispatch see a consistent LSE for varlen gradients.
        if lse is not None and isinstance(
            bias,
            _VARLEN_BIAS_TYPES
            + _PADDED_GAPPY_BIAS_TYPES
            + _PAGED_BIAS_TYPES
            + _PAGED_GAPPY_TYPES,
        ):
            lse = _pack_varlen_lse(lse, bias.q_seqinfo)

        ctx: Optional[Context] = None
        if needs_gradient:
            if lse is None:
                raise RuntimeError("FlyDSL forward did not return LSE for backward")
            # op_bw=None lets _dispatch_bw pick a compatible backward
            # (VARLEN_LSE_PACKED=True). It currently resolves to ck.BwOp, which
            # matches this forward for bf16 and f16. The native BwOp below is NOT
            # yet wired as the default: the flydsl FwOp+BwOp pair diverges for
            # f16 (never tested together upstream) and needs numerical
            # verification before it can be preferred here. Dropout is the
            # exception: only flydsl.BwOp regenerates this forward's mask.
            ctx = Context(lse=lse, out=out, op_bw=BwOp if inp.p != 0.0 else None)
            ctx.rng_state = rng_state
        return out, ctx

    # --------------------------------------------------------- small-attn fwd
    @classmethod
    def _apply_small_attn_fwd(
        cls, inp: Inputs, needs_gradient: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward via the small-attention kernel for D>256 on gfx950.

        Calls the module-level compiled kernel directly, bypassing
        torch.library.custom_op dispatch overhead.
        """
        from mslk.attention.flydsl.fmha_small_attn import (
            _pad32,
            _small_attn_fwd_compiled,
            compile_fmha_small_attn_fwd,
        )

        B, Sq, H, D = inp.query.shape
        Skv = inp.key.shape[1]
        dtype = inp.query.dtype
        device = inp.query.device

        scale_val = float(inp.scale) if inp.scale is not None else 1.0 / math.sqrt(D)

        bias = inp.attn_bias
        if isinstance(bias, _TOP_LEFT_CAUSAL_TYPES):
            causal_mode = CAUSAL_TOP_LEFT
        elif isinstance(bias, _BOTTOM_RIGHT_CAUSAL_TYPES):
            causal_mode = CAUSAL_BOTTOM_RIGHT
        else:
            causal_mode = CAUSAL_NONE

        MAX_LQ = _pad32(Sq)
        MAX_LKV = _pad32(Skv)
        dtype_str = "bf16" if dtype == torch.bfloat16 else "f16"
        stream = torch.cuda.current_stream(device)

        fwd_key = (
            D,
            dtype_str,
            scale_val,
            causal_mode,
            MAX_LQ,
            MAX_LKV,
            dtype_str,
            device.index,
        )
        compiled = _small_attn_fwd_compiled.get(fwd_key)

        Q_i16 = inp.query.contiguous().view(torch.int16)
        K_i16 = inp.key.contiguous().view(torch.int16)
        V_i16 = inp.value.contiguous().view(torch.int16)

        lse_buf = torch.empty(B, H, Sq, dtype=torch.float32, device=device)
        lse = lse_buf if needs_gradient else None
        O_buf = torch.empty(B * Sq * H * D, dtype=dtype, device=device)

        if compiled is None:
            import flydsl.compiler as flyc

            launch = compile_fmha_small_attn_fwd(
                D=D,
                dtype_str=dtype_str,
                scale=scale_val,
                causal_mode=causal_mode,
                MAX_LQ=MAX_LQ,
                MAX_LKV=MAX_LKV,
                output_dtype_str=dtype_str,
            )
            tmp_o = torch.empty_like(O_buf)
            tmp_lse = torch.empty_like(lse_buf)
            compiled = flyc.compile(
                launch,
                Q_i16,
                K_i16,
                V_i16,
                tmp_o,
                tmp_lse,
                B,
                Sq,
                Skv,
                H,
                stream,
            )
            _small_attn_fwd_compiled[fwd_key] = compiled

        compiled(Q_i16, K_i16, V_i16, O_buf, lse_buf, B, Sq, Skv, H, stream)

        out = O_buf.view(B, Sq, H, D)
        return out, lse


def _uniform_row_pitch_reason(
    name: str, t: torch.Tensor, allow_broadcast_heads: bool = False
) -> Optional[str]:
    """Validate the "flat within a row, possibly-non-contiguous row pitch"
    assumption the kernel's stride-aware addressing relies on: last dim (D)
    must be stride-1, and the H-axis must be flat relative to D
    (stride(2) == D) — only the outer B/M(or N)-axis row pitch may exceed the
    contiguous H*D. Returns a reason string if unsupported, else None. A
    stride-0 (broadcast/expand) row pitch is explicitly rejected: it would
    alias every row onto row 0 under the `row_pos * stride` formula.

    allow_broadcast_heads (GQA): key/value may ALSO have stride(-2) == 0 (a
    `.expand()`-broadcast H axis, e.g. `key[:, :, :1].expand(-1, -1, Hq, -1)`)
    -- this means the tensor's REAL KV-head count is 1, not shape[2]. Query
    never gets this exception (no broadcast-Q case exists).
    """
    D = t.shape[-1]
    if t.stride(-1) != 1:
        return f"{name}'s last dim (head_dim) must be stride-1"
    if t.ndim == 4 and t.shape[0] > 1 and t.stride(0) != t.shape[1] * t.stride(1):
        return f"{name}'s batch stride must match its flattened row pitch"
    if allow_broadcast_heads and t.stride(-2) == 0:
        return None
    # Single head: stride(-2) is unused, any value is fine.
    if t.shape[-2] > 1 and t.stride(-2) != D:
        return f"{name}'s head axis must be flat relative to head_dim (stride(-2) == D)"
    if t.stride(-3) % D != 0:
        return f"{name}'s row pitch (stride(-3)) must be a multiple of head_dim"
    if t.stride(-3) == 0:
        return f"{name} has a broadcast (stride-0) row pitch, not supported"
    return None


def _with_kernel_layout(
    t: torch.Tensor, allow_broadcast_heads: bool = False
) -> torch.Tensor:
    """`t` itself if the kernel's stride-aware addressing can read it as is,
    else a contiguous copy."""
    reason = _uniform_row_pitch_reason("", t, allow_broadcast_heads)
    return t if reason is None else t.contiguous()


def _pad_last_dim(t: torch.Tensor, size: int) -> torch.Tensor:
    """Zero-pad the last dim of `t` up to `size`."""
    pad = size - t.shape[-1]
    return torch.nn.functional.pad(t, (0, pad)) if pad else t


def _num_kv_heads(key: torch.Tensor) -> int:
    """Real number of distinct KV heads (GQA).

    `key.stride(2) == 0` means every logical head slot aliases the same
    underlying head (a `.expand()` broadcast, e.g. MQA-via-broadcast) -- the
    real count is 1, not `key.shape[2]`. Otherwise key is a genuinely
    distinctly-shaped `(B, N, Hkv, D)` tensor (contiguous, stride(2) == D).
    """
    return 1 if key.stride(2) == 0 else key.shape[2]


def _tensor_bias_bwd_reasons(
    d: Inputs, bias: Optional[torch.Tensor] = None
) -> List[str]:
    """Constraints on an additive tensor bias in the FlyDSL backward.

    The broadcast rejection is ported from ck.BwOp: backprop through a
    broadcast bias is declined outright rather than silently mis-reduced, so
    the bias must already be materialised at the full attention shape. On top
    of that, the kernel addresses the plane as `m*stride(2) + n`, which assumes
    a unit last-dim stride, and loads bias elements as the query dtype.

    Query is always BMHK here -- `not_supported_reasons` indexes
    `d.query.shape[2]` unconditionally, and SUPPORTS_BMGHK is False.
    """
    if bias is None:
        assert isinstance(d.attn_bias, torch.Tensor)
        bias = d.attn_bias
    reasons: List[str] = []
    gpu_arch = torch.cuda.get_device_properties(d.query.device).gcnArchName
    if "gfx950" not in gpu_arch:
        reasons.append(
            f"a tensor `attn_bias` is implemented for gfx950 only (got {gpu_arch})"
        )
    expected_bias_shape = (
        d.query.shape[0],
        d.query.shape[2],
        d.query.shape[1],
        d.key.shape[1],
    )
    if tuple(bias.shape) != expected_bias_shape:
        reasons.append(
            "Broadcasting the `attn_bias` tensor is not supported "
            f"(shape: {tuple(bias.shape)}"
            f"/ expected: {expected_bias_shape})"
        )
    elif bias.stride(-1) != 1:
        reasons.append(
            "`attn_bias` must be contiguous in its last dimension "
            f"(stride(-1) = {bias.stride(-1)})"
        )
    if bias.dtype != d.query.dtype:
        reasons.append(
            f"attn_bias dtype {bias.dtype} must match query dtype {d.query.dtype}"
        )
    return reasons


# Cache of flyc.compile()'d kernels, keyed on the compile-time-constant params
# baked into the kernel body (D, dtype, tile sizes, scale, causal, GQA ratio,
# varlen). `flyc.compile()`'s underlying MLIR/LLVM artifact is itself cached
# (FlyDSL's own on-disk+memory cache, keyed by kernel source + compile-time
# closure values), but `flyc.compile()` ITSELF re-traces/re-binds the Python
# call on every invocation, dominated by `JitFunction.__call__`'s signature
# binding, not by GPU work -- see `CompiledFunction`'s docstring in FlyDSL:
# the whole point of caching the returned `CompiledFunction` object ourselves
# is to skip straight to its cheap `__call__` hot path instead of re-entering
# `flyc.compile()` every backward call. B/M/N/H/n_tiles/data-pointers are all
# runtime `fx.Int32`/tensor args in the kernel signature (not baked at compile
# time), so ONE cached `CompiledFunction` per key correctly serves any
# shape/batch at that (D, dtype, tile, scale, causal, heads_per_kv, varlen,
# arch) combination.
_dvdk_kernel_cache: dict = {}
_dq_kernel_cache: dict = {}
_dqdkdv_kernel_cache: dict = {}
_gfx950_kernel_cache: dict = {}
_preprocess_kernel_cache: dict = {}
_convert_dq_kernel_cache: dict = {}
# Compute head dims of the gfx950 backward; other head dims (e.g. 96, 224) run
# masked at the next of these.
_BWD_GFX950_HEAD_DIMS = (32, 64, 128, 160, 256, 512)
_small_attn_bwd_cache: dict = {}


# Elements per dQ convert launch: the count is int32, and a chunk's fp32 bytes
# must stay below one buffer descriptor's 0xFFFFFFFF-byte reach.
_CONVERT_DQ_CHUNK = 1 << 29
# Bytes one buffer descriptor addresses from its (per-sequence) base.
_DESCRIPTOR_BYTES = 1 << 32
# Tensors at least this large switch the gfx950 backward kernel to per-sequence
# (64-bit based) addressing; smaller inputs keep whole-tensor 32-bit offsets,
# which compile to faster code.
_WIDE_ADDRESSING_BYTES = 1 << 31


def _tensor_span_bytes(t: torch.Tensor) -> int:
    """Byte span addressed from the tensor's data pointer, including stride gaps."""
    if t.is_contiguous():
        return t.numel() * t.element_size()
    if t.numel() == 0:
        return 0
    return (
        1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    ) * t.element_size()


def _gfx950_addressing_reasons(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_q: int,
    max_k: int,
    d_pad: int,
    lse_rows: int,
    bias: Optional[torch.Tensor] = None,
    grad: Optional[torch.Tensor] = None,
) -> List[str]:
    """The gfx950 backward kernel addresses each sequence (and each bias plane)
    from a 64-bit base, so one sequence's inputs and fp32 gradients, and one
    [Mq, Mk] plane of the bias and of its fp32 gradient, must each fit a buffer
    descriptor (4 GiB), whatever the total size."""
    heads = q.shape[2]
    per_sequence = (
        max_q * q.stride(1) * q.element_size(),
        max_k * k.stride(1) * k.element_size(),
        max_k * v.stride(1) * v.element_size(),
        max_q * heads * d_pad * 4,  # dQ accumulator
        max_k * heads * d_pad * 4,  # dK/dV accumulators (per query head)
    )
    reasons = []
    if max(per_sequence) >= _DESCRIPTOR_BYTES:
        reasons.append(
            "one sequence's Q/K/V or fp32 gradients exceed 4 GiB (the backward "
            "kernel addresses each sequence with one buffer descriptor)"
        )
    if (
        grad is not None
        and max_q * grad.stride(1) * grad.element_size() >= _DESCRIPTOR_BYTES
    ):
        reasons.append(
            "one sequence's dO exceeds 4 GiB (one backward buffer descriptor)"
        )
    if lse_rows * 4 >= _DESCRIPTOR_BYTES:
        reasons.append("LSE of 2^30 or more rows is not supported")
    if (
        bias is not None
        and max(
            bias.shape[-2] * bias.stride(-2) * bias.element_size(),
            bias.shape[-2] * bias.shape[-1] * 4,  # fp32 dBias plane
        )
        >= _DESCRIPTOR_BYTES
    ):
        reasons.append("one [Mq, Mk] plane of the bias or its gradient exceeds 4 GiB")
    if bias is not None and max(bias.stride(0), bias.stride(1)) >= 1 << 31:
        reasons.append("bias batch/head strides of 2^31 or more elements")
    return reasons


def _may_exceed_addressing(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
    bias: Optional[torch.Tensor],
    grad: Optional[torch.Tensor] = None,
) -> bool:
    """Cheap bound: False when every input (by row pitch), fp32 accumulator and
    bias plane is under _WIDE_ADDRESSING_BYTES, so no addressing limit can be
    reached. Keeps the size checks off the per-call path for normal inputs."""
    qs, ks = q.shape, k.shape
    rows = max(qs[0] * qs[1], ks[0] * ks[1])
    elems = rows * max(q.stride(1), k.stride(1), v.stride(1), qs[2] * head_dim)
    if grad is not None:
        elems = max(elems, grad.shape[0] * grad.shape[1] * grad.stride(1))
    if bias is not None:
        bs = bias.shape
        elems = max(
            elems,
            bs[-2] * max(bias.stride(-2), bs[-1]),
            bias.stride(0),
            bias.stride(1),
        )
    # 4 bytes per element bounds the inputs and the fp32 gradients.
    return elems * 4 >= _WIDE_ADDRESSING_BYTES


def _large_input_reasons(d: Inputs) -> List[str]:
    """Addressing limits of the backward kernels: per sequence for the gfx950
    kernel (head dims <= 256), whole tensors (32-bit offsets) otherwise."""
    q, k, v = d.query, d.key, d.value
    dqk, dv = q.shape[-1], v.shape[-1]
    bias = d.attn_bias
    if isinstance(bias, LowerTriangularMaskWithTensorBias):
        bias = bias._bias
    bias = bias if isinstance(bias, torch.Tensor) else None
    # The padded head dim is at most max(2 * D, 32).
    if not _may_exceed_addressing(q, k, v, max(2 * dqk, 2 * dv, 32), bias):
        return []
    if not is_gfx950() or max(dqk, dv) > 256:
        numel = max(q.numel(), k.numel(), v.numel())
        if numel >= 1 << 31:
            return [
                "inputs of 2^31 or more elements are supported by the gfx950 "
                "backward kernel only (head dims <= 256)"
            ]
        # The small-attention backward (head dims > 256) addresses its fp32
        # dQ/dK/dV as whole tensors, one buffer descriptor each.
        if max(dqk, dv) > 256 and numel * 4 >= _DESCRIPTOR_BYTES:
            return [
                "fp32 gradients of 4 GiB or more are not supported by the "
                "small-attention backward (head dims > 256)"
            ]
        return []
    d_pad = next(x for x in _BWD_GFX950_HEAD_DIMS if x >= max(dqk, dv))
    if isinstance(d.attn_bias, _VARLEN_BIAS_TYPES):
        max_q = int(d.attn_bias.q_seqinfo.max_seqlen)
        max_k = int(d.attn_bias.k_seqinfo.max_seqlen)
        lse_rows = q.shape[2] * q.shape[1]
    else:
        max_q, max_k = q.shape[1], k.shape[1]
        lse_rows = q.shape[2] * q.shape[0] * q.shape[1]
    return _gfx950_addressing_reasons(q, k, v, max_q, max_k, d_pad, lse_rows, bias)


def _is_small_attn(D: int, Lq: int, Lkv: int) -> bool:
    """Whether padded Q/K/V/dO with bank padding fit in gfx950 LDS."""
    if not (256 < D <= 512 and D % 32 == 0 and Lq > 0 and Lkv > 0):
        return False
    padded_q = ((Lq + 31) // 32) * 32
    padded_kv = ((Lkv + 31) // 32) * 32
    return (2 * padded_q + 2 * padded_kv) * (D + 8) * 2 <= 160 * 1024


def _small_attn_input_reasons(d: Inputs) -> List[str]:
    reasons = []
    if d.query.device.type != "cuda" or "gfx950" not in getattr(
        torch.cuda.get_device_properties(d.query.device), "gcnArchName", ""
    ):
        reasons.append("small-attention requires gfx950 on the query device")
    if any(t.ndim != 4 for t in (d.query, d.key, d.value)):
        reasons.append("small-attention requires dense BMHK inputs")
        return reasons
    if d.query.dtype not in (torch.float16, torch.bfloat16) or any(
        t.dtype != d.query.dtype for t in (d.key, d.value)
    ):
        reasons.append("small-attention requires matching float16 or bfloat16 inputs")
    if any(t.device != d.query.device for t in (d.key, d.value)):
        reasons.append("small-attention requires inputs on the same device")
    if d.key.shape[0] != d.query.shape[0] or d.value.shape[:2] != d.key.shape[:2]:
        reasons.append("small-attention requires matching batch and key/value lengths")
    D, Lq, Lkv = d.query.shape[-1], d.query.shape[1], d.key.shape[1]
    if not _is_small_attn(D, Lq, Lkv):
        reasons.append(
            "small-attention head dimension or padded LDS budget unsupported"
        )
    if d.key.shape[-1] != D or d.value.shape[-1] != D:
        reasons.append(
            "small-attention requires matching query/key/value head dimensions"
        )
    if d.query.shape[2] != _num_kv_heads(d.key) or d.query.shape[2] != _num_kv_heads(
        d.value
    ):
        reasons.append("small-attention requires matching query/key/value head counts")
    if type(d.attn_bias) not in (
        type(None),
        LowerTriangularMask,
        LowerTriangularFromBottomRightMask,
    ):
        reasons.append("small-attention supports only no bias or dense causal masks")
    if d.p != 0.0:
        reasons.append("small-attention does not support dropout")
    return reasons


@torch.library.custom_op(
    "mslk_flydsl::fmha_bwd",
    mutates_args=(),
    device_types=["cuda"],
)
def _flydsl_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    scale: float,
    causal_mode: int,
    seqstart_q: Optional[torch.Tensor] = None,
    seqstart_k: Optional[torch.Tensor] = None,
    attn_bias: Optional[torch.Tensor] = None,
    needs_dbias: bool = False,
    window_left: int = -1,
    dropout_seed: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
    delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError("dropout probability must be in [0, 1)")
    # pyre-ignore[21]: FlyDSL is available only in AMD builds.
    import flydsl.compiler as flyc
    from mslk.attention.flydsl.fmha_bwd_mfma import (
        compile_fmha_bwd_dq_mfma,
        compile_fmha_bwd_dqdkdv_mfma,
        compile_fmha_bwd_dvdk_mfma,
    )

    # Varlen (non-causal or causal BlockDiagonalMask): query/key/value arrive
    # already reshaped to (1, sum_M_i, H, D) -- B_logical (the real batch
    # count) is `seqstart_q.shape[0] - 1`, NOT query.shape[0] (always 1 under
    # group-mode). Non-varlen: B == query.shape[0].
    varlen = seqstart_q is not None
    H = query.shape[2]
    # Stored head dims; the gfx950 kernel computes at the smallest D in
    # _BWD_GFX950_HEAD_DIMS that covers them and masks the rest.
    Dqk, Dv = query.shape[3], value.shape[3]
    D = Dqk
    if (
        max(Dqk, Dv) <= 256
        and "gfx950" in torch.cuda.get_device_properties(query.device).gcnArchName
    ):
        D = next(d for d in _BWD_GFX950_HEAD_DIMS if d >= max(Dqk, Dv))
    total_m = query.shape[1]  # real physical M extent (== sum_M_i under varlen)
    total_n = key.shape[1]  # real physical N extent (== sum_N_i under varlen)
    if varlen:
        assert seqstart_k is not None
        B = seqstart_q.shape[0] - 1
        # Grid/loop sizing only: upper bounds of the per-sequence lengths, from the
        # mask on the host. Reading them from the device would sync with the host
        # and prevent CUDA-graph capture.
        if max_seqlen_q < 0 or max_seqlen_k < 0:
            raise ValueError(
                "mslk_flydsl::fmha_bwd: varlen inputs (seqstart_q/seqstart_k) need "
                "max_seqlen_q and max_seqlen_k"
            )
        M, N = max_seqlen_q, max_seqlen_k
    else:
        B, M = query.shape[0], query.shape[1]
        N = total_n
    device = query.device
    if max(Dqk, Dv) > 256:
        small_inp = Inputs(query=query, key=key, value=value)
        reasons = _small_attn_input_reasons(small_inp)
        if (
            varlen
            or attn_bias is not None
            or dropout_seed is not None
            or dropout_p != 0.0
            or window_left != -1
        ):
            reasons.append(
                "small-attention backward requires dense inputs "
                "without bias, dropout or window"
            )
        if causal_mode not in (CAUSAL_NONE, CAUSAL_TOP_LEFT, CAUSAL_BOTTOM_RIGHT):
            reasons.append("small-attention backward requires a supported causal mode")
        if reasons:
            raise NotImplementedError("; ".join(reasons))
    dtype = query.dtype
    dtype_str = "bf16" if dtype == torch.bfloat16 else "f16"

    # GQA: H_kv < H is either a genuine distinctly-shaped (B,N,Hkv,D) tensor
    # or a stride-0 `.expand()` broadcast (H_kv=1 in that case, regardless of
    # key.shape[2]) -- see _num_kv_heads. heads_per_kv is passed to the
    # kernel as a COMPILE-TIME constant (like `causal`), not a runtime arg.
    H_kv = _num_kv_heads(key)
    heads_per_kv = H // H_kv

    def _as_i16(t: torch.Tensor) -> torch.Tensor:
        return t.view(torch.int16)

    # Stride-aware addressing: Q/K/V/dO may have a non-contiguous row pitch
    # (e.g. a packed-qkv unbind view, stride(1) > H*D) as long as they're
    # flat within a row (stride(-1)==1, stride(2)==D — this is enforced for
    # query/key/value by `not_supported_reasons` before we get here). `grad`
    # isn't visible to `not_supported_reasons` (it's not part of `Inputs`),
    # so validate it here too.
    grad_reason = _uniform_row_pitch_reason("grad", grad)
    if grad_reason is not None:
        raise NotImplementedError(grad_reason)

    # Keep Q/K/V/dO 4D (never collapse (B,M,H,D) -> (B*M*H,D) via `.view()`,
    # which would raise on the non-contiguous case) and pass the real row
    # pitch (in row units, i.e. elem_stride // D) as a runtime kernel arg
    # instead.
    Q_4d = _as_i16(query)
    K_4d = _as_i16(key)
    V_4d = _as_i16(value)
    dO_4d = _as_i16(grad)
    q_stride_m = query.stride(1) // Dqk
    kv_stride_n = key.stride(1) // Dqk
    do_stride_m = grad.stride(1) // Dv

    # `lse` is [B, H, M] float32 (non-varlen, B*H*M elements) or packed
    # [1, H, sum_M] under varlen (VARLEN_LSE_PACKED=True convention, H*
    # total_m elements -- see fmha_bwd_mfma.py's _lse_row). `out`/`grad` are
    # [B, M, H, D] (non-varlen) or [1, total_m, H, D] (varlen), so their
    # per-row-summed D_vec has the same B*H*M vs H*total_m element count
    # split. Non-varlen's `total_m` is already per-batch M (== query.shape[1]),
    # NOT B*M, so the varlen-only element count (H*total_m) would silently
    # undercount by a factor of B here -- must branch on `varlen` explicitly.
    # These are plain elementwise/reduction ops producing fresh contiguous
    # tensors, so `.view()` on their results is always safe regardless of the
    # strides of `out`/`grad`/`lse` themselves.
    _lse_dvec_rows = H * total_m if varlen else B * H * total_m
    LSE_2d = lse.contiguous().view(_lse_dvec_rows, 1)
    stream = torch.cuda.current_stream()
    # D_vec = rowsum(dO * O) per query row. A caller that already has it passes
    # `delta` (fp32, one value per (query row, head) in `out`'s row order, e.g.
    # [total_m, H] under varlen), and `out` is then not read. Otherwise use the
    # FlyDSL preprocess kernel when Dv is even; masked lanes make the shuffle
    # width a power of two.
    _use_preprocess_kernel = Dv % 2 == 0
    if delta is not None:
        if delta.numel() != _lse_dvec_rows:
            raise ValueError(
                f"mslk_flydsl::fmha_bwd: delta has {delta.numel()} elements, "
                f"expected {_lse_dvec_rows} (one per query row and head)"
            )
        D_vec = delta.to(torch.float32).contiguous().view(_lse_dvec_rows, 1)
    elif _use_preprocess_kernel:
        from mslk.attention.flydsl.fmha_bwd_preprocess import (
            compile_fmha_bwd_preprocess,
        )

        D_vec = torch.empty(_lse_dvec_rows, 1, device=device, dtype=torch.float32)
        dO_2d = _as_i16(grad.contiguous()).view(_lse_dvec_rows, Dv)
        O_2d = _as_i16(out.contiguous()).view(_lse_dvec_rows, Dv)
        preprocess_key = (Dv, dtype_str)
        compiled_preprocess = _preprocess_kernel_cache.get(preprocess_key)
        if compiled_preprocess is None:
            launch_preprocess = compile_fmha_bwd_preprocess(D=Dv, dtype_str=dtype_str)
            tmp_dvec = torch.empty_like(D_vec)
            compiled_preprocess = flyc.compile(
                launch_preprocess, dO_2d, O_2d, tmp_dvec, _lse_dvec_rows, stream
            )
            _preprocess_kernel_cache[preprocess_key] = compiled_preprocess
        compiled_preprocess(dO_2d, O_2d, D_vec, _lse_dvec_rows, stream)
    else:
        D_vec = (grad.float() * out.float()).sum(dim=-1).view(_lse_dvec_rows, 1)

    # dV/dK are shaped [B, N, H_kv, D] under GQA (one gradient per KV head, summed
    # over its heads_per_kv group by the kernel's grid-regroup-by-KV-head -- see
    # fmha_bwd_mfma.py's compile_fmha_bwd_dvdk_mfma docstring); H_kv == H otherwise.
    # Physical output-buffer element count: under varlen, `total_m`/`total_n` are
    # already the real packed extent (B collapsed to 1 in the tensor's own
    # shape); under non-varlen, `total_m`/`total_n` are `query.shape[1]`/
    # `key.shape[1]` -- i.e. PER-BATCH M/N, not the B*M/B*N physical element
    # count -- so B must be multiplied in explicitly here (same trap as
    # `_lse_dvec_rows` above).
    alloc_m = total_m if varlen else B * total_m
    alloc_n = total_n if varlen else B * total_n
    gpu_arch = torch.cuda.get_device_properties(device).gcnArchName
    _is_gfx950 = "gfx950" in gpu_arch
    # The gfx950 MFMA path allocates its own per-query-head dV/dK below.
    if not _is_gfx950 or _is_small_attn(D, M, N):
        dV_out = torch.zeros(alloc_n * H_kv * D, 1, device=device, dtype=torch.float32)
        dK_out = torch.zeros(alloc_n * H_kv * D, 1, device=device, dtype=torch.float32)
    dQ_out = torch.zeros(alloc_m * H * D, 1, device=device, dtype=torch.float32)
    if (Dqk, Dv) != (D, D) and not _is_gfx950:
        raise NotImplementedError(
            "mslk_flydsl::fmha_bwd: value head dim != query head dim needs gfx950, "
            f"not {gpu_arch}"
        )
    # Varlen: pass the real seqstart tensors; non-varlen passes dummies
    # (unused since varlen=False at compile time -- see
    # compile_fmha_bwd_dvdk_mfma/compile_fmha_bwd_dqdkdv_mfma's `varlen` kwarg).
    _dummy_seqstart = torch.zeros(1, device=device, dtype=torch.int32)
    _seqstart_q_arg = seqstart_q if varlen else _dummy_seqstart
    _seqstart_k_arg = seqstart_k if varlen else _dummy_seqstart

    # Dense [B, H, Mq, Mk] with unit last-dim stride; other layouts are rejected
    # in BwOp.not_supported_reasons. has_bias is part of the compile key.
    has_bias = attn_bias is not None
    if has_bias and not _is_gfx950:
        # Off gfx950 the kernels recompute P without the bias, corrupting dQ/dK/dV
        # rather than just omitting db. BwOp declines it; this backstops direct callers.
        raise NotImplementedError(
            "mslk_flydsl::fmha_bwd does not support attn_bias on "
            f"{gpu_arch}; the tensor-bias backward is implemented for gfx950 only."
        )
    _dummy_bias = torch.zeros(1, device=device, dtype=dtype)
    _bias_arg = attn_bias if has_bias else _dummy_bias
    # Dropout: regenerate the forward's keep bits from its seed (rng_state).
    if (dropout_p != 0.0) != (dropout_seed is not None):
        raise ValueError(
            "mslk_flydsl::fmha_bwd: dropout_p and dropout_seed must be set together"
        )
    has_dropout = dropout_seed is not None
    if has_dropout and not _is_gfx950:
        raise NotImplementedError(
            "mslk_flydsl::fmha_bwd implements dropout on gfx950 only"
        )
    if has_dropout:
        from mslk.attention.flydsl.dropout_philox import dropout_drop_threshold

        _dropout_arg = dropout_seed
        dropout_threshold = dropout_drop_threshold(dropout_p)
        dropout_rp = 1.0 / (1.0 - dropout_p)
    else:
        _dropout_arg = torch.zeros(1, device=device, dtype=torch.int64)
        dropout_threshold = 0
        dropout_rp = 1.0
    if attn_bias is not None:
        bias_stride_b = attn_bias.stride(0)
        bias_stride_h = attn_bias.stride(1)
        bias_stride_q = attn_bias.stride(2)
    else:
        bias_stride_b = bias_stride_h = bias_stride_q = 0

    # Contiguous [B, H, M, N] f32 (the kernel drops masked-off tail lanes); f32
    # because the kernel produces dS in f32, cast back once below.
    emit_dbias = has_bias and needs_dbias
    if emit_dbias:
        # [B*H*M, N]: FlyDSL passes tensor dims as int32.
        dBias_out = torch.zeros(B * H * M, N, device=device, dtype=torch.float32)
    else:
        dBias_out = torch.zeros(1, device=device, dtype=torch.float32)

    # gfx950 production path (mslk.attention.flydsl.fmha_bwd_mfma_gfx950),
    # replacing the older fmha_bwd_mfma.py dqdkdv kernel on this arch (gfx942
    # is untouched below -- this kernel hard-asserts gfx950). The kernel
    # writes dV/dK PER QUERY HEAD, uncompacted (`ck_scope_dvdk=True`), and the
    # GQA-combine reduction happens HERE, outside the kernel, via
    # `.unflatten().sum()` -- see the reduce below. dQ is atomic-add unless
    # torch.use_deterministic_algorithms is set (see `deterministic` below).
    if _is_gfx950:
        # Small-attention path: D>256, tiny sequences (entire Q+K+V+dO fits in LDS).
        if _is_small_attn(D, M, N):
            from mslk.attention.flydsl.fmha_small_attn import (
                _pad32,
                compile_fmha_small_attn_bwd,
            )

            MAX_LQ = _pad32(M)
            MAX_LKV = _pad32(N)
            small_bwd_key = (
                D,
                dtype_str,
                scale,
                causal_mode,
                MAX_LQ,
                MAX_LKV,
            )
            small_bwd_key += (device.index,)
            Q_4d, K_4d, V_4d, dO_4d = (
                t.contiguous() for t in (Q_4d, K_4d, V_4d, dO_4d)
            )
            compiled_small_bwd = _small_attn_bwd_cache.get(small_bwd_key)
            small_bwd_args = (
                Q_4d,
                K_4d,
                V_4d,
                dO_4d,
                dV_out,
                dK_out,
                dQ_out,
                LSE_2d,
                D_vec,
                B,
                M,
                N,
                H,
                stream,
            )
            if compiled_small_bwd is None:
                launch_small_bwd = compile_fmha_small_attn_bwd(
                    D=D,
                    dtype_str=dtype_str,
                    scale=scale,
                    causal_mode=causal_mode,
                    MAX_LQ=MAX_LQ,
                    MAX_LKV=MAX_LKV,
                )
                tmp_dV = torch.zeros_like(dV_out)
                tmp_dK = torch.zeros_like(dK_out)
                tmp_dQ = torch.zeros_like(dQ_out)
                args_compile = (
                    Q_4d,
                    K_4d,
                    V_4d,
                    dO_4d,
                    tmp_dV,
                    tmp_dK,
                    tmp_dQ,
                    LSE_2d,
                    D_vec,
                    B,
                    M,
                    N,
                    H,
                    stream,
                )
                compiled_small_bwd = flyc.compile(launch_small_bwd, *args_compile)
                _small_attn_bwd_cache[small_bwd_key] = compiled_small_bwd
            compiled_small_bwd(*small_bwd_args)

            out_b = 1 if varlen else B
            out_m = total_m if varlen else M
            out_n = total_n if varlen else N
            dq = dQ_out.view(out_b, out_m, H, D)[..., :Dqk].to(dtype)
            dk = dK_out.view(out_b, out_n, H_kv, D)[..., :Dqk].to(dtype)
            dv = dV_out.view(out_b, out_n, H_kv, D)[..., :Dv].to(dtype)
            db = dQ_out.new_empty((0,))
            return dq, dk, dv, db

        from mslk.attention.flydsl.fmha_bwd_mfma_gfx950 import (
            compile_fmha_bwd_dqdkdv_mfma_gfx950,
            gfx950_tile_defaults,
        )

        # Forced ops skip BwOp.not_supported_reasons: refuse here as well rather
        # than address past a descriptor and return wrong gradients.
        addressing = (
            _gfx950_addressing_reasons(
                query, key, value, M, N, D, _lse_dvec_rows, attn_bias, grad=grad
            )
            if _may_exceed_addressing(query, key, value, D, attn_bias, grad=grad)
            else []
        )
        if addressing:
            raise NotImplementedError("mslk_flydsl::fmha_bwd: " + "; ".join(addressing))
        BLOCK_M_CK, BLOCK_N_CK = gfx950_tile_defaults(D, N, gpu_arch)
        n_M_tiles = (M + BLOCK_M_CK - 1) // BLOCK_M_CK
        # Under torch.use_deterministic_algorithms the kernel stores each N-tile's
        # dQ partial into its own slot of a [num_N_tiles, B*M*H*D] workspace
        # instead of atomic-adding into one buffer; the slots are summed below in
        # a fixed order. dK/dV have a single writer per element either way.
        deterministic = torch.are_deterministic_algorithms_enabled()
        num_dq_splits = (N + BLOCK_N_CK - 1) // BLOCK_N_CK if deterministic else 1
        # Shaped [rows * H, D] rather than flat [rows * H * D, 1]: FlyDSL passes
        # tensor dims as int32, and the kernel addresses them per sequence.
        if deterministic:
            dQ_out = torch.zeros(
                num_dq_splits * alloc_m * H, D, device=device, dtype=torch.float32
            )
        else:
            dQ_out = dQ_out.view(alloc_m * H, D)
        # MHA writes dK/dV in the output dtype directly; GQA writes f32 per query
        # head (ck_scope_dvdk), reduced over each KV head's group below.
        direct_dkv = (
            heads_per_kv == 1 and not deterministic and Dqk % 4 == 0 and Dv % 4 == 0
        )
        if direct_dkv:
            # Varlen keys past the last sequence have no writer.
            dkv_alloc = torch.zeros if varlen else torch.empty
            dK = dkv_alloc(alloc_n * H, Dqk, device=device, dtype=dtype)
            dV = dkv_alloc(alloc_n * H, Dv, device=device, dtype=dtype)
            dK_out, dV_out = _as_i16(dK), _as_i16(dV)
        else:
            # Dense MHA: the kernel stores every dV/dK element, so skip the fill.
            dkv_alloc = torch.empty if not varlen and heads_per_kv == 1 else torch.zeros
            dV_out = dkv_alloc(alloc_n * H, D, device=device, dtype=torch.float32)
            dK_out = dkv_alloc(alloc_n * H, D, device=device, dtype=torch.float32)
        args_gfx950 = (
            Q_4d,
            K_4d,
            V_4d,
            dO_4d,
            dV_out,
            dK_out,
            dQ_out,
            LSE_2d,
            D_vec,
            B,
            M,
            N,
            H,
            n_M_tiles,
            q_stride_m,
            kv_stride_n,
            do_stride_m,
            _seqstart_q_arg,
            _seqstart_k_arg,
            total_m,
            total_n,
            _bias_arg,
            bias_stride_b,
            bias_stride_h,
            bias_stride_q,
            dBias_out,
            _dropout_arg,
            dropout_threshold,
            dropout_rp,
            # HSTU arguments (unused by FMHA).
            _seqstart_q_arg,
            0,
            0,
            0,
            stream,
        )
        wide_addressing = (
            max(
                _tensor_span_bytes(t)
                for t in (query, key, value, grad, dQ_out, dK_out, dV_out)
            )
            >= _WIDE_ADDRESSING_BYTES
        )
        gfx950_key = (
            wide_addressing,
            D,
            dtype_str,
            BLOCK_M_CK,
            BLOCK_N_CK,
            scale,
            gpu_arch,
            causal_mode,
            heads_per_kv,
            varlen,
            has_bias,
            emit_dbias,
            window_left,
            Dqk,
            Dv,
            deterministic,
            has_dropout,
        )
        compiled_gfx950 = _gfx950_kernel_cache.get(gfx950_key)
        if compiled_gfx950 is None:
            launch_gfx950 = compile_fmha_bwd_dqdkdv_mfma_gfx950(
                D=D,
                dtype_str=dtype_str,
                BLOCK_M=BLOCK_M_CK,
                BLOCK_N=BLOCK_N_CK,
                scale=scale,
                causal_mode=causal_mode,
                heads_per_kv=heads_per_kv,
                varlen=varlen,
                window_left=window_left,
                gpu_arch=gpu_arch,
                deterministic=deterministic,
                has_dropout=has_dropout,
                ck_scope_dvdk=True,
                has_bias=has_bias,
                emit_dbias=emit_dbias,
                D_QK=Dqk,
                D_V=Dv,
                wide_addressing=wide_addressing,
                direct_dkv=direct_dkv,
            )
            # flyc.compile executes the kernel once (JIT warm run) -- dQ (and,
            # outside the direct store, dV/dK) are atomic-added, so the warm run
            # writes into scratch copies rather than the real outputs.
            tmp_dV = torch.zeros_like(dV_out)
            tmp_dK = torch.zeros_like(dK_out)
            tmp_dQ = torch.zeros_like(dQ_out)
            args_compile = (
                Q_4d,
                K_4d,
                V_4d,
                dO_4d,
                tmp_dV,
                tmp_dK,
                tmp_dQ,
                LSE_2d,
                D_vec,
                B,
                M,
                N,
                H,
                n_M_tiles,
                q_stride_m,
                kv_stride_n,
                do_stride_m,
                _seqstart_q_arg,
                _seqstart_k_arg,
                total_m,
                total_n,
                _bias_arg,
                bias_stride_b,
                bias_stride_h,
                bias_stride_q,
                torch.zeros_like(dBias_out),
                _dropout_arg,
                dropout_threshold,
                dropout_rp,
                _seqstart_q_arg,
                0,
                0,
                0,
                stream,
            )
            compiled_gfx950 = flyc.compile(launch_gfx950, *args_compile)
            _gfx950_kernel_cache[gfx950_key] = compiled_gfx950
        compiled_gfx950(*args_gfx950)

        out_b = 1 if varlen else B
        out_m = total_m if varlen else M
        out_n = total_n if varlen else N
        dq_n_elems = alloc_m * H * D
        if deterministic:
            dQ_acc = dQ_out.view(num_dq_splits, dq_n_elems).sum(0)
        else:
            dQ_acc = dQ_out
        if Dqk != D:
            dq = dQ_acc.view(out_b, out_m, H, D)[..., :Dqk].to(dtype)
        else:
            from mslk.attention.flydsl.fmha_bwd_convert_dq import (
                compile_fmha_bwd_convert_dq,
            )

            dq_converted = torch.empty(dq_n_elems, 1, device=device, dtype=dtype)
            dq_src = dQ_acc.view(dq_n_elems, 1)
            convert_key = dtype_str
            compiled_convert = _convert_dq_kernel_cache.get(convert_key)
            if compiled_convert is None:
                launch_convert = compile_fmha_bwd_convert_dq(dtype_str=dtype_str)
                n_tmp = min(dq_n_elems, _CONVERT_DQ_CHUNK)
                compiled_convert = flyc.compile(
                    launch_convert,
                    dq_src[:n_tmp],
                    torch.empty_like(dq_converted[:n_tmp]),
                    n_tmp,
                    stream,
                )
                _convert_dq_kernel_cache[convert_key] = compiled_convert
            # The kernel takes an int32 element count: convert in chunks.
            for start in range(0, dq_n_elems, _CONVERT_DQ_CHUNK):
                end = min(start + _CONVERT_DQ_CHUNK, dq_n_elems)
                compiled_convert(
                    dq_src[start:end], dq_converted[start:end], end - start, stream
                )
            dq = dq_converted.view(out_b, out_m, H, D)
        if direct_dkv:
            dk = dK.view(out_b, out_n, H, Dqk)
            dv = dV.view(out_b, out_n, H, Dv)
        else:
            dk = dK_out.view(out_b, out_n, H, D)[..., :Dqk]
            dv = dV_out.view(out_b, out_n, H, D)[..., :Dv]
            if heads_per_kv > 1:
                dk = dk.unflatten(2, (H_kv, heads_per_kv)).sum(3)
                dv = dv.unflatten(2, (H_kv, heads_per_kv)).sum(3)
            dk = dk.to(dtype)
            dv = dv.to(dtype)
        # Drop the trailing sink element before reshaping; it absorbed the
        # stores from masked-off tail lanes and is not part of the gradient.
        if emit_dbias:
            db = dBias_out.view(B, H, M, N).to(dtype)
        else:
            db = dQ_out.new_empty((0,))
        return dq, dk, dv, db

    # Fused (dqdkdv) is the primary path -- measured (A3_ck_flyDSL_compare.md
    # SS7.18) to beat the split dvdk+dq path by ~2x-13x on BOTH gfx950 and
    # gfx942, at every shape tested, despite gfx942 getting none of gfx950's
    # additional wins (use_trload/BLOCK_N=128/M_SPLIT are gfx950-only -- see
    # SS7.14-SS7.17). The split path is now ONLY used as a fallback for the one
    # shape dqdkdv structurally cannot serve: D=256 on gfx942 (its extra LDS_K
    # buffer for the fused dQ contraction doesn't fit gfx942's 64KB at ANY
    # valid BLOCK_M -- see compile_fmha_bwd_dqdkdv_mfma's own docstring and
    # test_fmha_bwd_dqdkdv_mfma.py's D=256/gfx942 skip).
    #
    # gfx942-only from here on (gfx950 always returns above).
    _dqdkdv_unsupported = D >= 256

    if not _dqdkdv_unsupported:
        _GFX950_CU_COUNT = 256

        def _gqa_m_split_gfx950(B_, H_, Hkv_, D_, M_, N_, causal_, block_m_, block_n_):
            heads_per_kv_ = H_ // Hkv_
            if heads_per_kv_ == 1:
                return 1
            if D_ == 128 and not causal_:
                return 1
            if D_ not in (64, 128):
                return 8
            num_N_tiles_ = -(-N_ // block_n_)
            n_M_tiles_ratio_ = -(-M_ // block_m_)
            base_grid_ = B_ * Hkv_ * num_N_tiles_
            ratio_ = (n_M_tiles_ratio_ * heads_per_kv_ * base_grid_) / _GFX950_CU_COUNT
            if causal_:
                return 8
            return 8 if ratio_ <= 32 else 2

        if _is_gfx950:
            BLOCK_M_DQDKDV = 64
            BLOCK_N_DQDKDV = 64 if D == 256 else 128
            USE_TRLOAD_DQDKDV = True
            M_SPLIT_DQDKDV = _gqa_m_split_gfx950(
                B,
                H,
                H_kv,
                D,
                M,
                N,
                causal_mode != CAUSAL_NONE,
                BLOCK_M_DQDKDV,
                BLOCK_N_DQDKDV,
            )
        else:
            BLOCK_M_DQDKDV = 32 if D >= 128 else 64
            BLOCK_N_DQDKDV = 64
            USE_TRLOAD_DQDKDV = False
            M_SPLIT_DQDKDV = 1
        n_M_tiles = (M + BLOCK_M_DQDKDV - 1) // BLOCK_M_DQDKDV
        args_dqdkdv = (
            Q_4d,
            K_4d,
            V_4d,
            dO_4d,
            dV_out,
            dK_out,
            dQ_out,
            LSE_2d,
            D_vec,
            B,
            M,
            N,
            H,
            n_M_tiles,
            q_stride_m,
            kv_stride_n,
            do_stride_m,
            _seqstart_q_arg,
            _seqstart_k_arg,
            total_m,
            stream,
        )
        dqdkdv_key = (
            D,
            dtype_str,
            BLOCK_M_DQDKDV,
            BLOCK_N_DQDKDV,
            scale,
            gpu_arch,
            causal_mode,
            heads_per_kv,
            varlen,
            window_left,
            USE_TRLOAD_DQDKDV,
            M_SPLIT_DQDKDV,
        )
        compiled_dqdkdv = _dqdkdv_kernel_cache.get(dqdkdv_key)
        if compiled_dqdkdv is None:
            launch_dqdkdv = compile_fmha_bwd_dqdkdv_mfma(
                D=D,
                dtype_str=dtype_str,
                BLOCK_M=BLOCK_M_DQDKDV,
                BLOCK_N=BLOCK_N_DQDKDV,
                scale=scale,
                use_trload=USE_TRLOAD_DQDKDV,
                M_SPLIT=M_SPLIT_DQDKDV,
                gpu_arch=gpu_arch,
                causal_mode=causal_mode,
                heads_per_kv=heads_per_kv,
                varlen=varlen,
                window_left=window_left,
            )
            # flyc.compile executes the kernel once (JIT warm run) as part of
            # compilation -- unlike the old dvdk/dq split path (plain stores,
            # harmless to warm-compile against the real buffers), dqdkdv's dQ
            # (and dV/dK when M_SPLIT>1) is ALWAYS atomic-add, so compiling
            # against the real dV_out/dK_out/dQ_out would bake one spurious
            # extra atomic contribution into the real output before the actual
            # call below even runs. Compile against throwaway buffers instead
            # (mirrors every dqdkdv test file's identical, load-bearing
            # pattern -- see e.g. test_fmha_bwd_dqdkdv_mfma.py's own comment).
            tmp_dV = torch.zeros_like(dV_out)
            tmp_dK = torch.zeros_like(dK_out)
            tmp_dQ = torch.zeros_like(dQ_out)
            args_compile = (
                Q_4d,
                K_4d,
                V_4d,
                dO_4d,
                tmp_dV,
                tmp_dK,
                tmp_dQ,
                LSE_2d,
                D_vec,
                B,
                M,
                N,
                H,
                n_M_tiles,
                q_stride_m,
                kv_stride_n,
                do_stride_m,
                _seqstart_q_arg,
                _seqstart_k_arg,
                total_m,
                stream,
            )
            compiled_dqdkdv = flyc.compile(launch_dqdkdv, *args_compile)
            _dqdkdv_kernel_cache[dqdkdv_key] = compiled_dqdkdv
        compiled_dqdkdv(*args_dqdkdv)
    else:
        # Split kernels (dvdk + dq) -- fallback for D=256/gfx942 only (see
        # _dqdkdv_unsupported above). dvdk's Q/dO/P/dS LDS footprint at
        # BLOCK_M=32 is 42.5KB for D=256 on gfx942, fits within 64KB
        # (confirmed via a real LLVM "local memory exceeds limit" error on
        # gfx942 hardware at larger BLOCK_M -- see compile_fmha_bwd_dvdk_mfma's
        # own gfx942 mitigation, same style as dqdkdv's BLOCK_M shrink above).
        BLOCK_M_DVDK = 32
        BLOCK_N_DVDK = 64
        n_M_tiles = (M + BLOCK_M_DVDK - 1) // BLOCK_M_DVDK
        args_dvdk = (
            Q_4d,
            K_4d,
            V_4d,
            dO_4d,
            dV_out,
            dK_out,
            LSE_2d,
            D_vec,
            B,
            M,
            N,
            H,
            n_M_tiles,
            q_stride_m,
            kv_stride_n,
            do_stride_m,
            _seqstart_q_arg,
            _seqstart_k_arg,
            total_m,
            stream,
        )
        dvdk_key = (
            D,
            dtype_str,
            BLOCK_M_DVDK,
            BLOCK_N_DVDK,
            scale,
            gpu_arch,
            causal_mode,
            heads_per_kv,
            varlen,
            window_left,
        )
        compiled_dvdk = _dvdk_kernel_cache.get(dvdk_key)
        if compiled_dvdk is None:
            launch_dvdk = compile_fmha_bwd_dvdk_mfma(
                D=D,
                dtype_str=dtype_str,
                BLOCK_M=BLOCK_M_DVDK,
                BLOCK_N=BLOCK_N_DVDK,
                scale=scale,
                use_pipeline=True,
                gpu_arch=gpu_arch,
                causal_mode=causal_mode,
                heads_per_kv=heads_per_kv,
                varlen=varlen,
                window_left=window_left,
            )
            compiled_dvdk = flyc.compile(launch_dvdk, *args_dvdk)
            _dvdk_kernel_cache[dvdk_key] = compiled_dvdk
        compiled_dvdk(*args_dvdk)

        # dq's K/V/dS LDS footprint at BLOCK_N=32 is 36KB for D=256 on gfx942,
        # fits within 64KB (same mitigation style as dvdk's BLOCK_M above).
        BLOCK_M_DQ = 64
        BLOCK_N_DQ = 32
        n_N_tiles = (N + BLOCK_N_DQ - 1) // BLOCK_N_DQ
        args_dq = (
            Q_4d,
            K_4d,
            V_4d,
            dO_4d,
            dQ_out,
            LSE_2d,
            D_vec,
            B,
            M,
            N,
            H,
            n_N_tiles,
            q_stride_m,
            kv_stride_n,
            do_stride_m,
            _seqstart_q_arg,
            _seqstart_k_arg,
            total_m,
            stream,
        )
        dq_key = (
            D,
            dtype_str,
            BLOCK_M_DQ,
            BLOCK_N_DQ,
            scale,
            gpu_arch,
            causal_mode,
            heads_per_kv,
            varlen,
            window_left,
        )
        compiled_dq = _dq_kernel_cache.get(dq_key)
        if compiled_dq is None:
            launch_dq = compile_fmha_bwd_dq_mfma(
                D=D,
                dtype_str=dtype_str,
                BLOCK_M=BLOCK_M_DQ,
                BLOCK_N=BLOCK_N_DQ,
                scale=scale,
                gpu_arch=gpu_arch,
                causal_mode=causal_mode,
                heads_per_kv=heads_per_kv,
                varlen=varlen,
                window_left=window_left,
            )
            compiled_dq = flyc.compile(launch_dq, *args_dq)
            _dq_kernel_cache[dq_key] = compiled_dq
        compiled_dq(*args_dq)

    # Output shapes: under varlen, B collapses to 1 and total_m/total_n are
    # already the real packed sum_M_i/sum_N_i (matching Q/K/V's own physical
    # shape); under non-varlen, the real batch axis is B and the per-batch
    # extent is M/N (== total_m/total_n, which is per-batch here, not B*M/B*N
    # -- see alloc_m/alloc_n above for why that distinction matters).
    out_b = 1 if varlen else B
    out_m = total_m if varlen else M
    out_n = total_n if varlen else N
    dq = dQ_out.view(out_b, out_m, H, D).to(dtype)
    dk = dK_out.view(out_b, out_n, H_kv, D).to(dtype)
    dv = dV_out.view(out_b, out_n, H_kv, D).to(dtype)
    # Drop the trailing sink element before reshaping; it absorbed the stores
    # from masked-off tail lanes and is not part of the gradient.
    if emit_dbias:
        db = dBias_out.view(B, H, M, N).to(dtype)
    else:
        db = dQ_out.new_empty((0,))
    return dq, dk, dv, db


@torch.library.register_fake("mslk_flydsl::fmha_bwd")
def _flydsl_bwd_abstract(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    scale: float,
    causal_mode: int,
    seqstart_q: Optional[torch.Tensor] = None,
    seqstart_k: Optional[torch.Tensor] = None,
    attn_bias: Optional[torch.Tensor] = None,
    needs_dbias: bool = False,
    window_left: int = -1,
    dropout_seed: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
    delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # db is empty (not None) when no bias gradient was requested: the schema's
    # return arity is fixed, so `apply` keys off numel() rather than None.
    db = (
        torch.empty(
            attn_bias.shape,
            dtype=attn_bias.dtype,
            device=attn_bias.device,
        )
        if (needs_dbias and attn_bias is not None)
        else query.new_empty((0,))
    )
    return (
        torch.empty_like(query),
        torch.empty_like(key),
        torch.empty_like(value),
        db,
    )


@register_operator
class BwOp(AttentionBwOpBase):
    """FlyDSL MFMA backward op selected after CK in ROCm dispatch."""

    # Native MFMA kernels require the implemented CDNA architectures.
    SUPPORTED_GFX_ARCHS: Set[str] = {"gfx942", "gfx950"}

    OPERATOR = get_operator("mslk_flydsl", "fmha_bwd")
    SUPPORTED_DEVICES: Set[str] = {"cuda"}
    SUPPORTED_DTYPES: Set[torch.dtype] = {torch.bfloat16, torch.float16}
    # Kernels tile D in multiples of 32; on gfx950 other dims (and Kv != K) are
    # masked in-kernel, odd dims padded by one column. D>256 uses the small-
    # attention kernel (gfx950 only, small sequence lengths).
    SUPPORTED_MAX_K = 512
    SUPPORTED_MIN_K = 1
    # Dropout (gfx950 only, see _dropout_bwd_reasons): the keep bits are
    # regenerated from flydsl.FwOp's device seed; the forward pins this op.
    SUPPORTS_DROPOUT = True
    SUPPORTS_CUSTOM_SCALE = True
    SUPPORTS_DIFFERENT_VALUE_EMBED = True
    # GQA is supported via the plain 4D BMHK path (key/value with Hkv < Hq,
    # either a genuine (B,N,Hkv,D) tensor or a stride-0 `.expand()` broadcast
    # -- see _num_kv_heads/_uniform_row_pitch_reason), matching how
    # test_backward_gqa uses it. SUPPORTS_BMGHK covers a DIFFERENT,
    # unrelated case (true 5D BMGHK tensors) that this kernel does not
    # implement -- stays False.
    SUPPORTS_BMGHK = False
    # gfx950 honours torch.use_deterministic_algorithms: dQ goes through the
    # kernel's per-N-tile workspace and a fixed-order reduction instead of
    # atomics (see `_flydsl_bwd`). Other archs have no such path, so
    # `not_supported_reasons` declines them while the mode is on.
    IS_DETERMINISTIC = True
    # db is emitted by the gfx950 fused kernel as the unscaled dS; broadcast
    # bias is rejected in not_supported_reasons, so no reduction is involved.
    SUPPORTS_ATTN_BIAS_GRAD = True
    VARLEN_LSE_PACKED = (
        True  # matches ck.BwOp's convention (see fmha_bwd_mfma.py's _lse_row)
    )
    # Simple top-left causal (single fixed-length sequence per batch),
    # non-causal `BlockDiagonalMask` varlen, AND per-block top-left causal
    # `BlockDiagonalCausalMask` varlen -- see fmha_bwd_mfma.py's
    # `varlen`/`causal` kwarg docstrings. The `n_row_abs <= m_row_abs` causal
    # term is tile-relative to each block's own batch-local n_start/m_start
    # (never seqstart-global), which already implements per-block causal
    # masking correctly given per-batch tiling -- confirmed via
    # CASES_VARLEN_CAUSAL in test_fmha_bwd_{dvdk,dq}_mfma.py. NOT other
    # Bottom-right is the tri-state's second mode; its window term is measured
    # from the bottom-right diagonal (see _window_keep).
    SUPPORTED_ATTN_BIAS_TYPES = (
        type(None),
        torch.Tensor,
        LowerTriangularMask,
        BlockDiagonalMask,
        BlockDiagonalCausalMask,
        # Top-left causal + sliding window.
        BlockDiagonalCausalLocalAttentionMask,
        # Bottom-right alignment, dense and per-block.
        LowerTriangularFromBottomRightMask,
        BlockDiagonalCausalFromBottomRightMask,
        # Bottom-right alignment + sliding window.
        LowerTriangularFromBottomRightLocalAttentionMask,
    )
    _TEST_K: List[int] = [32, 48, 64, 96, 128, 256, 512]
    NAME = "flydslB"

    @classmethod
    def not_supported_reasons(cls, d: Inputs) -> List[str]:
        reasons = super(BwOp, cls).not_supported_reasons(d)
        K = d.query.shape[-1]
        if max(K, d.value.shape[-1]) > 256:
            reasons.extend(_small_attn_input_reasons(d))
        reasons.extend(_large_input_reasons(d))
        if not _is_flydsl_available():
            reasons.append("FlyDSL unavailable on this device/arch")
        if torch.are_deterministic_algorithms_enabled() and not is_gfx950():
            reasons.append(
                "deterministic backward is implemented for gfx950 only, but "
                "`torch.use_deterministic_algorithms` is set"
            )
        if d.p != 0.0:
            reasons.extend(_dropout_bwd_reasons(d))
        # GQA: Hq must be a whole multiple of Hkv -- the kernel's
        # heads_per_kv = Hq // Hkv grid-regroup requires this.
        h_kv = _num_kv_heads(d.key)
        if d.query.shape[2] % h_kv != 0:
            reasons.append(
                "query head count must be a multiple of the KV head count (GQA)"
            )
        bias_t = (
            d.attn_bias._bias
            if isinstance(d.attn_bias, LowerTriangularMaskWithTensorBias)
            else d.attn_bias
        )
        if isinstance(bias_t, torch.Tensor):
            reasons.extend(_tensor_bias_bwd_reasons(d, bias_t))
            if (
                isinstance(d.attn_bias, LowerTriangularMaskWithTensorBias)
                and bias_t.requires_grad
            ):
                reasons.append(
                    "LowerTriangularMaskWithTensorBias does not support a bias "
                    "gradient through the fMHA autograd wrapper"
                )
        return reasons

    @classmethod
    def apply(cls, ctx: Context, inp: Inputs, grad: torch.Tensor) -> Gradients:
        # LowerTriangularMask (simple causal) and BlockDiagonalCausalMask
        # (per-block top-left causal) both map to the same causal mask math
        # in this kernel -- mirrors ck.py's _custom_mask_type grouping both
        # under CausalFromTopLeft. BlockDiagonalCausalMask subclasses
        # BlockDiagonalMask, so the isinstance check below (seqstart
        # extraction) already covers it.
        # Tri-state mirroring ck.py's _CustomMaskType. The two tuples are
        # disjoint: neither bottom-right type subclasses a top-left one.
        if isinstance(inp.attn_bias, _BOTTOM_RIGHT_CAUSAL_TYPES):
            causal_mode = CAUSAL_BOTTOM_RIGHT
        elif isinstance(inp.attn_bias, _TOP_LEFT_CAUSAL_TYPES):
            causal_mode = CAUSAL_TOP_LEFT
        else:
            causal_mode = CAUSAL_NONE
        seqstart_q = seqstart_k = None
        max_seqlen_q = max_seqlen_k = -1
        if isinstance(inp.attn_bias, BlockDiagonalMask):
            # Mirrors ck.py's _get_seqlen_info.
            seqstart_q = inp.attn_bias.q_seqinfo.seqstart.to(inp.query.device)
            seqstart_k = inp.attn_bias.k_seqinfo.seqstart.to(inp.query.device)
            max_seqlen_q = inp.attn_bias.q_seqinfo.max_seqlen
            max_seqlen_k = inp.attn_bias.k_seqinfo.max_seqlen
        bias_t = (
            inp.attn_bias._bias
            if isinstance(inp.attn_bias, LowerTriangularMaskWithTensorBias)
            else inp.attn_bias
            if isinstance(inp.attn_bias, torch.Tensor)
            else None
        )
        needs_dbias = bias_t is not None and bias_t.requires_grad
        # BlockDiagonalCausalLocalAttentionMask subclasses BlockDiagonalCausalMask,
        # so `causal` and the seqstarts above are already set for it.
        window_left = (
            int(inp.attn_bias._window_size)
            if isinstance(inp.attn_bias, _WINDOW_BIAS_TYPES)
            else -1
        )
        if inp.p != 0.0 and not _is_flydsl_dropout_seed(
            ctx.rng_state, inp.query.device
        ):
            # CK (and other backends) keep a different rng_state; reinterpreting
            # it would silently draw another mask.
            raise NotImplementedError(
                "flydsl.BwOp dropout needs the rng_state of a flydsl.FwOp forward"
            )
        query, key, value, out = inp.query, inp.key, inp.value, ctx.out
        K, Kv = query.shape[-1], value.shape[-1]
        gpu_arch = torch.cuda.get_device_properties(query.device).gcnArchName
        if "gfx950" in gpu_arch:
            if K % 2 or Kv % 2:
                query, key, value, out, grad = (
                    torch.nn.functional.pad(t, (0, t.shape[-1] % 2))
                    for t in (query, key, value, out, grad)
                )
        else:
            kernel_dim = -(-max(K, Kv) // 32) * 32
            query, key = (
                _pad_last_dim(query, kernel_dim),
                _pad_last_dim(key, kernel_dim),
            )
            value, out, grad = (
                _pad_last_dim(t, kernel_dim) for t in (value, out, grad)
            )
        query = _with_kernel_layout(query)
        key = _with_kernel_layout(key, allow_broadcast_heads=True)
        value = _with_kernel_layout(value, allow_broadcast_heads=True)
        out = _with_kernel_layout(out)
        grad = _with_kernel_layout(grad)
        if key.stride(1) * value.shape[-1] != value.stride(1) * key.shape[-1]:
            key, value = key.contiguous(), value.contiguous()
        dq, dk, dv, db = cls.OPERATOR(
            query,
            key,
            value,
            out,
            ctx.lse,
            grad,
            inp.scale_float,
            causal_mode,
            seqstart_q,
            seqstart_k,
            bias_t,
            needs_dbias,
            window_left,
            ctx.rng_state if inp.p != 0.0 else None,
            inp.p,
            max_seqlen_q,
            max_seqlen_k,
        )
        # GQA-via-broadcast (`key`/`value` genuinely Hkv-headed, exposed to
        # the caller as an H-headed stride-0 `.expand()` view -- see
        # _num_kv_heads): the kernel reduces the per-KV-head gradient
        # internally (grid regrouped by KV-head, no atomics -- see the class
        # docstring's GQA note / fmha_bwd_mfma.py's
        # compile_fmha_bwd_dvdk_mfma docstring), so `dk`/`dv` come back
        # Hkv-shaped here, smaller than `inp.key.shape`.
        # `_memory_efficient_attention_backward`
        # (mslk/attention/fmha/__init__.py) unconditionally reshapes every
        # op's returned dk/dv to the ORIGINAL (broadcast, H-shaped)
        # `inp.key.shape`/`inp.value.shape` -- the same contract every other
        # op follows (e.g. flash.py's BwOp always returns dk/dv pre-reshaped
        # to `inp.key.shape`/`inp.value.shape`). Broadcast back up via
        # `.expand()` (stride-0, no extra memory) to satisfy that contract,
        # WITHOUT changing what the kernel itself computes.
        #
        # Dividing by `heads_per_kv` before expanding is required: under the
        # autograd API, PyTorch's own `ExpandBackward` sums the H broadcast
        # copies when reducing back down to the real small-Hkv leaf tensor --
        # returning the already-reduced value undivided would get summed
        # again, overcounting by exactly `heads_per_kv`. Called through the
        # non-autograd `memory_efficient_attention_backward` API directly (no
        # autograd graph, no `ExpandBackward` reduction), this op's contract
        # is "correct after an `ExpandBackward` reduction", matching every
        # other op's broadcast-GQA contract.
        dq, dk, dv = dq[..., :K], dk[..., :K], dv[..., :Kv]
        if dk.shape[2] != inp.key.shape[2]:
            heads_per_kv = inp.key.shape[2] // dk.shape[2]
            dk = (dk / heads_per_kv).expand(inp.key.shape)
            dv = (dv / heads_per_kv).expand(inp.value.shape)
        # The op's return arity is fixed, so an unwanted db comes back empty
        # rather than as None -- mirror ck.BwOp and hand back None in that case.
        return Gradients(dq=dq, dk=dk, dv=dv, db=db if needs_dbias else None)
