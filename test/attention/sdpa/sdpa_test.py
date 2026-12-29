# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for mslk.attention.sdpa — SDPA ops matching aten contracts."""

import pytest
import torch
from mslk.attention.sdpa import sdpa_efficient_fwd, sdpa_flash_fwd

skip_no_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA/ROCm",
)


def _ref_sdpa(Q, K, V, scale=None, is_causal=False):
    """Reference the private aten flash contract in fp32, including its mask."""
    if is_causal and Q.shape[-2] != K.shape[-2]:
        scores = Q.float() @ K.float().transpose(-2, -1)
        scores *= Q.shape[-1] ** -0.5 if scale is None else scale
        mask = torch.ones(
            Q.shape[-2], K.shape[-2], device=Q.device, dtype=torch.bool
        ).tril(diagonal=K.shape[-2] - Q.shape[-2])
        return scores.masked_fill(~mask, -float("inf")).softmax(-1) @ V.float()
    return torch.nn.functional.scaled_dot_product_attention(
        Q.float(),
        K.float(),
        V.float(),
        scale=scale,
        is_causal=is_causal,
    )


@skip_no_cuda
class TestSdpaFlashForward:
    """Flash-attention forward: aten-contract output shape and correctness."""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        "B,H,Lq,Lkv,D",
        [
            (1, 1, 32, 32, 64),
            (2, 4, 16, 64, 128),
            (1, 2, 32, 32, 256),
        ],
    )
    @pytest.mark.parametrize("is_causal", [False, True])
    def test_flash_fwd_shape_and_correctness(self, dtype, B, H, Lq, Lkv, D, is_causal):
        if is_causal and Lq > Lkv:
            pytest.skip("causal requires Lq <= Lkv")

        Q = torch.randn(B, H, Lq, D, device="cuda", dtype=dtype)
        K = torch.randn(B, H, Lkv, D, device="cuda", dtype=dtype)
        V = torch.randn(B, H, Lkv, D, device="cuda", dtype=dtype)

        result = sdpa_flash_fwd(Q, K, V, is_causal=is_causal)
        out = result[0]

        assert out.shape == (B, H, Lq, D)
        assert out.dtype == dtype

        ref = _ref_sdpa(Q, K, V, is_causal=is_causal)
        torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.02)

    def test_flash_fwd_rejects_dropout(self):
        Q = torch.randn(1, 1, 16, 64, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="dropout"):
            sdpa_flash_fwd(Q, Q, Q, dropout_p=0.1)


@skip_no_cuda
class TestSdpaEfficientForward:
    """Efficient-attention forward: aten-contract output shape and correctness."""

    @pytest.mark.parametrize(
        "B,H,Lq,Lkv,D",
        [
            (1, 1, 32, 32, 64),
            (2, 4, 16, 64, 128),
        ],
    )
    def test_efficient_fwd(self, B, H, Lq, Lkv, D):
        Q = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16)
        K = torch.randn(B, H, Lkv, D, device="cuda", dtype=torch.bfloat16)
        V = torch.randn(B, H, Lkv, D, device="cuda", dtype=torch.bfloat16)

        out, lse, _, _ = sdpa_efficient_fwd(
            Q, K, V, attn_bias=None, compute_log_sumexp=True
        )

        assert out.shape == (B, H, Lq, D)
        ref = _ref_sdpa(Q, K, V)
        torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.02)


@skip_no_cuda
class TestSdpaCrossAttention:
    """Lq != Lkv cross-attention."""

    def test_cross_attn_noncausal(self):
        Q = torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
        K = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
        V = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)

        out, _, _, _, _, _, _, _, _ = sdpa_flash_fwd(Q, K, V, is_causal=False)
        ref = _ref_sdpa(Q, K, V, is_causal=False)
        torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.02)

    def test_cross_attn_causal_bottom_right(self):
        """Causal with Lq < Lkv uses bottom-right alignment."""
        Q = torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
        K = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
        V = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)

        out, _, _, _, _, _, _, _, _ = sdpa_flash_fwd(Q, K, V, is_causal=True)
        ref = _ref_sdpa(Q, K, V, is_causal=True)
        torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.02)


@skip_no_cuda
class TestSdpaKisV:
    """K=V shared tensor case."""

    def test_flash_k_is_v(self):
        Q = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.bfloat16)
        KV = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.bfloat16)

        out, _, _, _, _, _, _, _, _ = sdpa_flash_fwd(Q, KV, KV)
        ref = _ref_sdpa(Q, KV, KV)
        torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.02)


@skip_no_cuda
class TestSdpaAtenOverride:
    """Test enable/disable of aten override."""

    def test_override_api_exists(self):
        from mslk.attention.sdpa import disable_aten_override, enable_aten_override

        assert callable(enable_aten_override)
        assert callable(disable_aten_override)


def _in_layout(t: torch.Tensor, layout: str) -> torch.Tensor:
    """[B, H, L, E] values stored as [B, H, L, E] ("bhld") or [B, L, H, E] ("blhd")."""
    if layout == "bhld":
        return t.contiguous()
    return t.transpose(1, 2).contiguous().transpose(1, 2)


def test_fold_heads_counts_copies():
    from mslk.attention.sdpa._ops import _fold_heads

    B, H, L, E = 2, 3, 5, 8
    bhld = torch.empty(B, H, L, E)
    blhd = torch.empty(B, L, H, E).transpose(1, 2)
    # [B, H, L, E] strides, but every other element along E: both layouts copy.
    spread = torch.empty(2 * B * H * L * E).as_strided(
        (B, H, L, E), (H * L * E, L * E, E, 2)
    )
    assert _fold_heads(bhld, bhld, bhld)
    assert not _fold_heads(blhd, blhd, blhd)
    assert _fold_heads(bhld, bhld, blhd)
    assert not _fold_heads(spread, spread, blhd)


@skip_no_cuda
class TestSdpaLayouts:
    @pytest.mark.parametrize("qkv_layout", ["bhld", "blhd"])
    @pytest.mark.parametrize("grad_layout", ["bhld", "blhd"])
    @pytest.mark.parametrize(
        "Lq,Lkv,is_causal", [(16, 100, False), (48, 48, True), (32, 96, False)]
    )
    def test_aten_override(self, qkv_layout, grad_layout, Lq, Lkv, is_causal):
        from mslk.attention.sdpa import disable_aten_override, enable_aten_override
        from torch.nn.attention import sdpa_kernel, SDPBackend

        B, H, D = 3, 2, 96
        g = torch.Generator(device="cuda").manual_seed(0)

        def rand(L):
            t = torch.randn(B, H, L, D, device="cuda", generator=g)
            return _in_layout(t.to(torch.bfloat16), qkv_layout).requires_grad_(True)

        Q, K, V = rand(Lq), rand(Lkv), rand(Lkv)
        grad = _in_layout(
            torch.randn(B, H, Lq, D, device="cuda", generator=g).to(torch.bfloat16),
            grad_layout,
        )
        enable_aten_override()
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = torch.nn.functional.scaled_dot_product_attention(
                    Q, K, V, is_causal=is_causal
                )
                dQ, dK, dV = torch.autograd.grad(out, (Q, K, V), grad)
        finally:
            disable_aten_override()

        refs = [t.detach().float().requires_grad_(True) for t in (Q, K, V)]
        ref_out = _ref_sdpa(*refs, is_causal=is_causal)
        ref_out.backward(grad.float())
        torch.testing.assert_close(out.float(), ref_out, atol=0.03, rtol=0.02)
        for got, ref in zip((dQ, dK, dV), refs):
            torch.testing.assert_close(got.float(), ref.grad, atol=0.05, rtol=0.03)
