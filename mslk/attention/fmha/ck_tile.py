# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Composable Kernel Tile FMHA for gfx1250."""

import math

import torch

from . import attn_bias, ck
from .common import AttentionBwOpBase, AttentionFwOpBase, Context, Gradients, Inputs
from .utils.op_common import get_operator, register_operator


_BIASES = (
    type(None),
    attn_bias.LowerTriangularMask,
    attn_bias.LowerTriangularFromBottomRightMask,
    attn_bias.LowerTriangularFromBottomRightLocalAttentionMask,
    attn_bias.BlockDiagonalMask,
    attn_bias.BlockDiagonalCausalMask,
    attn_bias.BlockDiagonalCausalFromBottomRightMask,
    attn_bias.BlockDiagonalCausalLocalAttentionMask,
    attn_bias.BlockDiagonalCausalLocalAttentionFromBottomRightMask,
)


def _args(inp: Inputs):
    sk, sq, _, mq, mk = ck._get_seqlen_info(inp)
    return (
        sq,
        sk,
        mq,
        mk,
        ck._custom_mask_type(inp.attn_bias),
        getattr(inp.attn_bias, "_window_size", 0),
        inp.scale_float,
    )


def _unsupported(inp: Inputs) -> list[str]:
    reasons = []
    if inp.query.shape[-1] % 8:
        reasons.append("CK Tile requires head dimensions divisible by 8")
    if inp.query.shape[0] == 0 or inp.query.shape[1] == 0 or inp.key.shape[1] == 0:
        reasons.append("CK Tile requires nonempty sequences")
    if inp.query.shape[-1] > 0 and (
        not math.isfinite(inp.scale_float) or inp.scale_float <= 0
    ):
        reasons.append("CK Tile requires a positive finite scale")
    for name in ("query", "key", "value"):
        if getattr(inp, name).stride(-1) != 1:
            reasons.append(f"{name} must have contiguous head dimensions")
    return reasons


@register_operator
class FwOp(AttentionFwOpBase):
    OPERATOR = get_operator("mslk", "ck_tile_forward")
    NAME = "ck_tileF"
    SUPPORTED_DEVICES = {"cuda"}
    SUPPORTED_GFX_ARCHS = {"gfx1250"}
    SUPPORTED_DTYPES = {torch.float16, torch.bfloat16}
    SUPPORTED_MIN_K = 8
    SUPPORTED_MAX_K = 256
    SUPPORTED_ATTN_BIAS_TYPES = _BIASES
    SUPPORTS_DROPOUT = False
    SUPPORTS_CUSTOM_SCALE = True
    VARLEN_LSE_PACKED = True

    @classmethod
    def not_supported_reasons(cls, d: Inputs) -> list[str]:
        return super().not_supported_reasons(d) + _unsupported(d)

    @classmethod
    def apply(cls, inp: Inputs, needs_gradient: bool):
        out, lse = cls.OPERATOR(inp.query, inp.key, inp.value, *_args(inp))
        return out, Context(out=out, lse=lse, op_bw=BwOp) if needs_gradient else None


@register_operator
class BwOp(AttentionBwOpBase):
    OPERATOR = get_operator("mslk", "ck_tile_backward")
    NAME = "ck_tileB"
    SUPPORTED_DEVICES = FwOp.SUPPORTED_DEVICES
    SUPPORTED_GFX_ARCHS = FwOp.SUPPORTED_GFX_ARCHS
    SUPPORTED_DTYPES = FwOp.SUPPORTED_DTYPES
    SUPPORTED_MIN_K = FwOp.SUPPORTED_MIN_K
    SUPPORTED_MAX_K = FwOp.SUPPORTED_MAX_K
    SUPPORTED_ATTN_BIAS_TYPES = _BIASES
    SUPPORTS_DROPOUT = False
    SUPPORTS_CUSTOM_SCALE = True
    VARLEN_LSE_PACKED = True
    # The native launcher selects deterministic kernels when PyTorch requests it.
    IS_DETERMINISTIC = True

    @classmethod
    def not_supported_reasons(cls, d: Inputs) -> list[str]:
        return super().not_supported_reasons(d) + _unsupported(d)

    @classmethod
    def apply(cls, ctx: Context, inp: Inputs, grad: torch.Tensor) -> Gradients:
        dq, dk, dv = cls.OPERATOR(
            grad.contiguous(),
            inp.query,
            inp.key,
            inp.value,
            ctx.out,
            ctx.lse.contiguous(),
            *_args(inp),
        )
        return Gradients(dq=dq, dk=dk, dv=dv)
