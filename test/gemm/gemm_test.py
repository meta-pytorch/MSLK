# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-ignore-all-errors[56]

import contextlib
import os
import unittest
from math import prod, sqrt
from typing import Optional, Union

import mslk.gemm  # noqa: F401
import mslk.quantize  # noqa: F401
import torch
import triton  # noqa: F401
from mslk.aiter.common import import_aiter_module, is_aiter_available, is_aiter_enabled
from mslk.aiter.routing import device_key, force_backend, OpRouting
from mslk.flydsl.common import (
    flydsl_version,
    is_flydsl_version_at_least,
    MIN_FLYDSL_VERSION,
)
from mslk.gemm.dispatch import (
    f8f8bf16_rowwise_preshuffle as f8f8bf16_rowwise_preshuffle_dispatch,
    f8f8f16_rowwise_preshuffle as f8f8f16_rowwise_preshuffle_dispatch,
)
from mslk.gemm.dispatch.bf16bf16bf16_grouped_grad import (
    OP as BF16_GROUPED_GRAD_OP,
    ROUTING as BF16_GROUPED_GRAD_ROUTING,
)
from mslk.gemm.dispatch.bf16bf16bf16_grouped_stacked import (
    OP as BF16_GROUPED_STACKED_OP,
    ROUTING as BF16_GROUPED_STACKED_ROUTING,
)
from mslk.gemm.dispatch.f4f4bf16 import OP as F4F4BF16_OP, ROUTING as F4F4BF16_ROUTING
from mslk.gemm.dispatch.fp8_rowwise import ROUTINGS as FP8_ROWWISE_ROUTINGS
from mslk.quantize.triton.fp4_quantize import (
    _to_blocked,
    calculate_group_max,
    nvfp4_quantize_stacked,
    nvfp4_quantize_stacked_with_token_scale,
    triton_quantize_mx4_unpack,
    triton_quantize_nvfp4,
)
from mslk.quantize.triton.fp4_utils import dequantize_mx4_unswizzled, global_scale_nvfp4
from mslk.testing.device import (
    skipUnlessCuda,
    skipUnlessCudaCapability,
    skipUnlessCudaVersion,
    skipUnlessGfxArch,
    skipUnlessRocm,
)
from mslk.utils.device import compute_capability_in, gfx_arch_in, supports_float8_fnuz

if torch.cuda.is_available():
    from mslk.gemm.flydsl.preshuffle_gemm import (
        flydsl_preshuffle,
        flydsl_preshuffle_batched_gemm,
        flydsl_preshuffle_gemm,
    )
    from mslk.gemm.triton.fp8_gemm import matmul_fp8_block, matmul_fp8_row, to_mxfp8
    from mslk.quantize.mx_mixed_dtype_utils import (
        pack_fp6_e2m3,
        quantize_bf16_to_mx6_e2m3,
    )
    from mslk.quantize.shuffle import quantize_int4_preshuffle
    from mslk.quantize.triton.fp8_quantize import quantize_fp8_block, quantize_fp8_row

from parameterized import parameterized

# Marlin is currently only supported internally at Meta.
MARLIN_ENABLED = False
try:
    if not torch.version.hip:
        from marlin.quantize import marlin_quantize

        torch.ops.load_library("//ai_codesign/gen_ai/marlin:marlin_ops")
        MARLIN_ENABLED = True
except ImportError:
    pass

running_on_github: bool = os.getenv("GITHUB_ENV") is not None

# Device gating for the GEMM kernels exercised in this file uses the shared skip
# decorators from mslk.testing.device: the strict platform gates
# skipUnlessCuda / skipUnlessRocm, refined by skipUnlessCudaCapability,
# skipUnlessGfxArch, and skipUnlessCudaVersion.
if torch.cuda.is_available() and supports_float8_fnuz(
    throw_on_hip_incompatibility=False
):
    # Supported FP8 format is different on NV and AMD.
    fp8_e4m3: torch.dtype = torch.float8_e4m3fnuz
    fp8_e5m2: torch.dtype = torch.float8_e5m2fnuz
else:
    fp8_e4m3: torch.dtype = torch.float8_e4m3fn
    fp8_e5m2: torch.dtype = torch.float8_e5m2


E4M3_MAX_POS: float = torch.finfo(fp8_e4m3).max
EPS: float = 1e-12
FP16_MAX_POS: float = torch.finfo(torch.float16).max


def int4_row_quantize(
    x: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_bit = 4  # Number of target bits.
    to_quant = x.reshape(-1, group_size).to(torch.float)

    max_val = to_quant.amax(dim=1, keepdim=True)
    min_val = to_quant.amin(dim=1, keepdim=True)
    max_int = 2**n_bit - 1
    min_int = 0
    scales = (max_val - min_val).clamp(min=1e-6) / max_int

    zeros = min_val + scales * (2 ** (n_bit - 1))

    out = to_quant.sub(min_val).div(scales).round().clamp_(min_int, max_int)

    # Recenter output and move to int8.
    out = (out - 2 ** (n_bit - 1)).to(dtype=torch.int8).reshape(x.shape)

    # Cutlass expects column major layout for scale and zero point,
    # so we transpose here and make them contiguous.
    scales = scales.view(x.shape[0], -1).t().contiguous()
    zeros = zeros.view(x.shape[0], -1).t().contiguous()

    return out, scales, zeros


def pack_int4(x: torch.Tensor) -> torch.Tensor:
    # Given int8 x, pack adjacent int4 values into a single int8.
    low_x = x[:, ::2]
    high_x = x[:, 1::2]

    # High bits need to left shift, this also masks off extra bits.
    high_x = torch.bitwise_left_shift(high_x, 4)
    # Low bits need to have sign bits removed.
    low_x = torch.bitwise_and(low_x, 0xF)

    # Recombine into a single value with bitwise or.
    return torch.bitwise_or(low_x, high_x).contiguous()


def _fp8_gemm_cases() -> list[tuple]:
    # Blockwise FP8 GEMM: CUDA uses CUTLASS; ROCm uses the FlyDSL kernel that
    # replaced the broken CK kernel, falling back to Triton's matmul_fp8_block
    # wherever FlyDSL cannot serve the arch.
    blockwise_supported = (
        torch.version.cuda is not None and compute_capability_in(9, 9)
    ) or torch.version.hip is not None
    modes = ["rowwise"] + (["blockwise"] if blockwise_supported else [])
    if torch.version.hip is not None and gfx_arch_in(("gfx942", "gfx950")):
        modes.append("rowwise_preshuffle")

    def case(
        M: int,
        K: int,
        N: int,
        *,
        bias: bool = False,
        cudagraph: bool = False,
        use_triton: bool = False,
        fast_accum: bool = True,
        multi_dim: bool = False,
    ) -> tuple:
        # (M, K, N, Bias, CudaGraph, UseTriton, UseFastAccum, InputMultiDim)
        return (
            M,
            K,
            N,
            bias,
            cudagraph,
            use_triton,
            fast_accum,
            multi_dim,
        )

    cases = [
        case(256, 128, 256),  # small
        case(2048, 2048, 4096),  # medium
        case(4096, 4096, 8192),  # large
        case(0, 256, 4096),  # empty input
        # Other features
        case(2048, 256, 4096, bias=True),
        case(2048, 256, 4096, cudagraph=True),
        case(2048, 256, 4096, multi_dim=True),
    ]
    cases += [case(2048, 256, 4096, use_triton=True)]
    if torch.version.cuda is not None:
        cases += [
            case(2048, 256, 4096, fast_accum=False),  # slow accumulation
        ]
    return [(*case, mode) for mode in modes for case in cases]


def _fp8_batched_gemm_cases() -> list[tuple]:
    modes = ["default", "torch_3d3d"]
    cases = []
    for mode in modes:
        for use_loopover in (True, False):
            # (B, M, N, K, use_loopover, Bias, mode)
            cases.append((1, 256, 128, 256, use_loopover, False, mode))  # small
            cases.append((4, 4096, 256, 512, use_loopover, False, mode))  # large
            # Fused bias is only supported on Nvidia for batched GEMM.
            if torch.version.cuda is not None:
                cases.append((4, 2048, 256, 512, use_loopover, True, mode))  # bias
    return cases


@skipUnlessCuda()
@skipUnlessCudaCapability(9, 9)
class ExportCompileTests(unittest.TestCase):
    """Test that GEMM ops can be compiled & exported."""

    @classmethod
    def setUpClass(cls):
        fp8_dtype = (
            torch.float8_e4m3fnuz
            if supports_float8_fnuz(
                throw_on_hip_incompatibility=(not running_on_github)
            )
            else torch.float8_e4m3fn
        )
        cls.device = torch.accelerator.current_accelerator()
        cls.M = 256
        cls.N = 256
        cls.K = 256
        cls.X = torch.randn(cls.M, cls.K, device=cls.device, dtype=torch.bfloat16)
        cls.XQ = torch.randn(cls.M, cls.K, device=cls.device).to(fp8_dtype)
        cls.WQ = torch.randn(cls.N, cls.K, device=cls.device).to(fp8_dtype)
        cls.output = torch.empty(cls.M, cls.N, device=cls.device, dtype=torch.bfloat16)
        cls.row_scale = torch.randn(cls.M, device=cls.device)
        cls.col_scale = torch.randn(cls.N, device=cls.device)
        cls.block_scale = torch.randn(cls.M // 128, cls.K // 128, device=cls.device)
        cls.tensor_scale = torch.tensor(1.0, device=cls.device)

    def test_f8f8bf16_export(self) -> None:
        class TestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, xq: torch.Tensor, wq: torch.Tensor) -> torch.Tensor:
                M, K = xq.shape
                N, _ = wq.shape
                # Citrine C3: construct scales directly on the GPU.
                row_scale = torch.randn(M, device="cuda")
                col_scale = torch.randn(N, device="cuda")
                block_scale = torch.randn(M // 128, K // 128, device="cuda")
                _ = torch.ops.mslk.f8f8bf16_blockwise(xq, wq, block_scale, block_scale)
                o = torch.ops.mslk.f8f8bf16_rowwise(xq, wq, row_scale, col_scale)
                return o

        model = TestModule().cuda()
        M, N, K = 256, 256, 256
        fp8_dtype = torch.float8_e4m3fn
        if supports_float8_fnuz(throw_on_hip_incompatibility=(not running_on_github)):
            fp8_dtype = torch.float8_e4m3fnuz
        xq = torch.randn(M, K).to(fp8_dtype).cuda()
        wq = torch.randn(N, K).to(fp8_dtype).cuda()
        _ = torch.export.export(model, (xq, wq), strict=True)

    def test_compile_f8f8bf16_blockwise(self) -> None:
        torch.compile(torch.ops.mslk.f8f8bf16_blockwise)(
            self.XQ, self.WQ, self.block_scale, self.block_scale
        )

    def test_compile_f8f8bf16_rowwise(self) -> None:
        torch.compile(torch.ops.mslk.f8f8bf16_rowwise)(
            self.XQ,
            self.WQ,
            self.row_scale,
            self.col_scale,
        )

    def test_compile_f8f8bf16_rowwise_out(self) -> None:
        torch.compile(torch.ops.mslk.f8f8bf16_rowwise_out)(
            self.XQ, self.WQ, self.row_scale, self.col_scale, self.output
        )

    def test_compile_i8i8bf16(self) -> None:
        torch.compile(torch.ops.mslk.i8i8bf16)(
            self.XQ.view(torch.int8), self.WQ.view(torch.int8), 1.0, 1
        )

    def test_compile_f8i4bf16_rowwise(self) -> None:
        torch.compile(torch.ops.mslk.f8i4bf16_rowwise)(
            self.XQ,
            self.WQ[:, ::2].view(torch.int8).contiguous(),
            self.row_scale,
            self.block_scale[0],
            self.block_scale[0],
        )

    def test_compile_bf16i4bf16_rowwise(self) -> None:
        torch.compile(torch.ops.mslk.bf16i4bf16_rowwise)(
            self.X,
            self.WQ[:, ::2].view(torch.int8).contiguous(),
            self.block_scale[0].repeat(self.M).view(-1, self.M),
            self.block_scale[0].repeat(self.N).view(-1, self.N),
        )

    def test_compile_bf16i4bf16_rowwise_batched(self) -> None:
        torch.compile(torch.ops.mslk.bf16i4bf16_rowwise_batched)(
            self.X.view(1, self.M, self.K),
            self.WQ[:, ::2].view(1, self.N, self.K // 2).view(torch.int8).contiguous(),
            self.block_scale[0].repeat(self.M).view(1, -1, self.M),
            self.block_scale[0].repeat(self.N).view(1, -1, self.N),
        )


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942")
class F8F8F16RowwiseCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.accelerator.current_accelerator()
        M = N = K = 256
        cls.XQ = torch.randn(M, K, device=cls.device).to(torch.float8_e4m3fnuz)
        cls.WQ = torch.randn(N, K, device=cls.device).to(torch.float8_e4m3fnuz)
        cls.row_scale = torch.randn(M, device=cls.device)
        cls.col_scale = torch.randn(N, device=cls.device)

    def test_compile_f8f8f16_rowwise(self) -> None:
        torch.compile(torch.ops.mslk.f8f8f16_rowwise)(
            self.XQ, self.WQ, self.row_scale, self.col_scale
        )


# (G, N, K, M) shapes that the BF16 grouped ops' tuning tables route to aiter on
# gfx950, so that the ops' tests cover aiter's kernel as well as MSLK's.
_BF16_GROUPED_STACKED_AITER_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (8, 28672, 4096, 3000),
    (16, 16384, 5120, 12000),
)
_BF16_GROUPED_GRAD_AITER_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (8, 14336, 4096, 6000),
    (32, 7168, 4096, 20000),
)


def _uneven_m_sizes(G: int, M: int, device: torch.device) -> torch.Tensor:
    """M rows over G groups, skewed as MoE routing makes them; some empty."""
    weights = torch.rand(G).pow(3) + 1e-3
    picks = torch.multinomial(weights, M, replacement=True)
    return torch.bincount(picks, minlength=G).to(device=device, dtype=torch.int64)


def _grouped_reference(
    x: torch.Tensor, w_kn: torch.Tensor, m_sizes: torch.Tensor
) -> torch.Tensor:
    """FP32 ``x[g] @ w_kn[g]`` for each group ``g`` of the rows of ``x``."""
    out = torch.empty(x.shape[0], w_kn.shape[2], dtype=torch.float32, device=x.device)
    start = 0
    for g, size in enumerate(m_sizes.tolist()):
        out[start : start + size] = x[start : start + size].float() @ w_kn[g].float()
        start += size
    return out


def _table_covers_device(routing: OpRouting) -> bool:
    gfx, cu_num = device_key(torch.cuda.current_device())
    return any(
        (r["gfx"], r["cu_num"]) == (gfx, str(cu_num)) for r in routing.table.rows
    )


@skipUnlessGfxArch("gfx942", "gfx950")
@skipUnlessCudaCapability(9, 10)
class FP8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(_fp8_gemm_cases())
    def test_gemm(
        self,
        M: int,
        K: int,
        N: int,
        Bias: bool,
        CudaGraph: bool,
        UseTriton: bool,
        UseFastAccum: bool,
        InputMultiDim: bool,
        Mode: str,
    ) -> None:
        # Slow accumulation is only supported on Nvidia.
        if torch.version.hip:
            UseFastAccum = True
        # Setup input shapes.
        if InputMultiDim:
            x = (
                torch.randn(
                    size=(3, M, K),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                * 0.1
            )
        else:
            x = (
                torch.randn(
                    size=(M, K),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                * 0.1
            )
        w = (
            torch.randn(
                size=(N, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.01
        )
        bias = (
            torch.randn(
                size=(N,),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if Bias
            else None
        )

        if Mode in ("rowwise", "rowwise_preshuffle"):

            def f(
                x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor]
            ) -> torch.Tensor:
                xq, x_scale = quantize_fp8_row(x)
                wq, w_scale = quantize_fp8_row(w)
                if Mode == "rowwise_preshuffle":
                    from mslk.quantize.shuffle import preshuffle_b_mfma

                    zq = torch.ops.mslk.f8f8bf16_rowwise_preshuffle(
                        xq, preshuffle_b_mfma(wq), x_scale, w_scale
                    )
                    if bias is not None:
                        zq += bias
                elif UseTriton and torch.version.cuda:
                    zq = matmul_fp8_row(xq, wq, x_scale, w_scale)
                    if bias is not None:
                        zq += bias
                else:
                    zq = torch.ops.mslk.f8f8bf16_rowwise(
                        xq,
                        wq,
                        x_scale,
                        w_scale,
                        bias=bias if torch.version.cuda else None,
                        use_fast_accum=UseFastAccum,
                    )
                    # Bias fusion not yet supported on AMD.
                    if bias is not None and torch.version.hip:
                        zq += bias

                return zq

            if CudaGraph:
                # Warm-up to avoid capture issues
                f(x, w, bias)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    zq = f(x, w, bias)
                g.replay()
            else:
                zq = f(x, w, bias)
        elif Mode == "blockwise":

            def f(
                x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor]
            ) -> torch.Tensor:
                block_m = block_n = block_k = 128
                wq, w_scale = quantize_fp8_block(
                    w, block_n, block_k, output_device=torch.device(self.device)
                )
                xq, x_scale = quantize_fp8_block(x, block_m, block_k)
                if UseTriton:
                    zq = matmul_fp8_block(
                        xq,
                        wq,
                        x_scale,
                        w_scale,
                        block_m,
                        block_n,
                        block_k,
                        fp8_fast_accum=UseFastAccum,
                    )
                else:
                    zq = torch.ops.mslk.f8f8bf16_blockwise(
                        xq, wq, x_scale, w_scale, block_m, block_n, block_k
                    )
                if bias is not None:
                    zq += bias

                return zq

            if CudaGraph:
                # Warm-up to avoid capture issues
                f(x, w, bias)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    zq = f(x, w, bias)
                g.replay()
            else:
                zq = f(x, w, bias)
        else:
            raise ValueError(f"Invalid mode {Mode}")

        zq_ref = (x @ w.T).to(torch.bfloat16)
        if bias is not None:
            zq_ref += bias

        # Blockwise seems to have slightly more noisy outputs.
        # Special case correctness to avoid flakiness.
        if Mode == "blockwise":
            atol = 1.3e-1
            rtol = 1.3e-1
        else:
            atol = 9.0e-2
            rtol = 9.0e-2
        torch.testing.assert_close(zq, zq_ref, atol=atol, rtol=rtol)

    @parameterized.expand(_fp8_batched_gemm_cases())
    def test_batched_gemm(
        self,
        B: int,
        M: int,
        N: int,
        K: int,
        use_loopover: bool,
        Bias: bool,
        mode: str,
    ) -> None:
        if mode == "torch_3d3d" and not use_loopover and torch.version.hip is None:
            self.skipTest("f8f8bf16_rowwise_grouped_mm is only registered on ROCm")

        # AMD CK FP8 batched gemm does not support N < 512 or K < 512. FlyDSL
        # has no such limit, and serves the op wherever it is available and
        # supports the GPU -- the same test mslk/gemm/__init__.py makes.
        flydsl_serves = False
        if torch.version.hip and is_flydsl_version_at_least():
            from mslk.gemm.flydsl.fp8_rowwise_gemm import is_supported

            flydsl_serves = is_supported()
        if (
            mode == "default"
            and torch.version.hip
            and not flydsl_serves
            and (N < 512 or K < 512)
        ):
            return

        x = (
            torch.rand(
                size=(B, M, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.1
        )
        w = (
            torch.rand(
                size=(B, N, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.01
        )
        bias = (
            torch.randn(
                size=(B, N),
                dtype=torch.float32,
                device=self.device,
            )
            if Bias
            else None
        )

        xq, x_scale = quantize_fp8_row(x)
        x_scale = x_scale.view(B, -1)
        assert x_scale.shape == (B, M)
        wq, w_scale = quantize_fp8_row(w)
        w_scale = w_scale.view(B, -1)
        assert w_scale.shape == (B, N)

        def fp8_loopover_bmm(
            xq: torch.Tensor,
            wq: torch.Tensor,
            x_scale: torch.Tensor,
            w_scale: torch.Tensor,
            bias: Optional[torch.Tensor],
        ) -> torch.Tensor:
            B = len(xq)
            M = xq[0].shape[0]
            N = wq[0].shape[0]
            y = torch.empty((B, M, N), dtype=torch.bfloat16, device=xq[0].device)
            for i in range(B):
                y[i] = torch.ops.mslk.f8f8bf16_rowwise(
                    xq[i],
                    wq[i],
                    x_scale[i],
                    w_scale[i],
                    bias[i] if bias is not None else None,
                )
            return y

        y_ref = torch.bmm(x, w.transpose(1, 2))
        if bias is not None:
            y_ref += bias.unsqueeze(1)

        if use_loopover:
            y_fp8 = fp8_loopover_bmm(xq, wq, x_scale, w_scale, bias)
        else:
            if mode == "default":
                y_fp8 = torch.ops.mslk.f8f8bf16_rowwise_batched(
                    xq, wq, x_scale, w_scale, bias
                )
            elif mode == "torch_3d3d":
                y_fp8_ = torch.empty(
                    (B, M, N), dtype=torch.bfloat16, device=xq[0].device
                )
                y_fp8 = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
                    xq,
                    wq,
                    x_scale,
                    w_scale,
                    None,
                    y_fp8_,
                )

        torch.testing.assert_close(y_ref, y_fp8, atol=8.0e-2, rtol=8.0e-2)

    @skipUnlessRocm()
    def test_grouped_gemm_large_group_setup_and_sparse_zeroing(self) -> None:
        torch.manual_seed(0)
        G, M, N, K = 257, 4, 512, 512
        sentinel_groups = (0, G // 2, G - 1)
        active_rows = torch.full((G,), M, dtype=torch.int64, device=self.device)
        active_rows[list(sentinel_groups)] = torch.tensor(
            [1, 2, 3], dtype=torch.int64, device=self.device
        )

        x = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01
        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)

        y_zeroed = torch.ops.mslk.f8f8bf16_rowwise_grouped_dynamic(
            xq, wq, x_scale, w_scale, active_rows, True
        )
        y_uninitialized = torch.ops.mslk.f8f8bf16_rowwise_grouped_dynamic(
            xq, wq, x_scale, w_scale, active_rows, False
        )
        y_bf16 = torch.ops.mslk.bf16bf16bf16_grouped_dynamic(x, w, active_rows)

        x_stacked = torch.cat(
            [x[group, : active_rows[group].item()] for group in range(G)]
        )
        xq_stacked, x_scale_stacked = quantize_fp8_row(x_stacked)
        y_fp8_stacked = torch.ops.mslk.f8f8bf16_rowwise_grouped_stacked(
            xq_stacked, wq, x_scale_stacked, w_scale, active_rows
        )
        y_bf16_stacked = torch.ops.mslk.bf16bf16bf16_grouped_stacked(
            x_stacked, w, active_rows
        )
        stacked_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.int64, device=self.device),
                torch.cumsum(active_rows, dim=0),
            ]
        )

        full_output = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)
        y_grouped_mm = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
            xq, wq, x_scale, w_scale, None, full_output
        )

        for group in sentinel_groups:
            rows = active_rows[group].item()
            expected = x[group, :rows] @ w[group].t()
            torch.testing.assert_close(
                y_zeroed[group, :rows], expected, atol=8.0e-2, rtol=8.0e-2
            )
            torch.testing.assert_close(
                y_uninitialized[group, :rows],
                expected,
                atol=8.0e-2,
                rtol=8.0e-2,
            )
            torch.testing.assert_close(
                y_bf16[group, :rows], expected, atol=8.0e-3, rtol=8.0e-3
            )
            torch.testing.assert_close(
                y_grouped_mm[group],
                x[group] @ w[group].t(),
                atol=8.0e-2,
                rtol=8.0e-2,
            )
            self.assertEqual(torch.count_nonzero(y_zeroed[group, rows:]).item(), 0)
            self.assertEqual(torch.count_nonzero(y_bf16[group, rows:]).item(), 0)

            start = stacked_offsets[group].item()
            end = stacked_offsets[group + 1].item()
            torch.testing.assert_close(
                y_fp8_stacked[start:end], expected, atol=8.0e-2, rtol=8.0e-2
            )
            torch.testing.assert_close(
                y_bf16_stacked[start:end], expected, atol=8.0e-3, rtol=8.0e-3
            )

    @skipUnlessRocm()
    def test_gemm_rowwise_weight_at_reused_address(self) -> None:
        # Each weight is freed just before the next is quantized, and no other
        # tensor here has its size, so the allocator hands the new weight the
        # old one's address; every result must still come from its own weight.
        M, K, N = 128, 256, 1024
        wq = None
        for _ in range(3):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
            w = torch.randn((N, K), dtype=torch.bfloat16, device=self.device)
            xq, x_scale = quantize_fp8_row(x)
            del wq
            wq, w_scale = quantize_fp8_row(w)
            out = torch.ops.mslk.f8f8bf16_rowwise(xq, wq, x_scale, w_scale)
            ref = (xq.float() @ wq.float().T) * x_scale[:, None] * w_scale[None, :]
            torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)

    @skipUnlessRocm()
    def test_grouped_gemm_more_groups_than_threads_per_block(self) -> None:
        # ROCm serves these ops from FlyDSL, which grid-strides over groups
        # rather than giving each its own thread in a single CTA, so group
        # counts past the CTA size must still compute every group.
        M, N, K_per_group = 2, 16, 16
        fp8_dtype = quantize_fp8_row(
            torch.zeros((1, K_per_group), dtype=torch.bfloat16, device=self.device)
        )[0].dtype
        max_threads = torch.cuda.get_device_properties(
            self.device
        ).max_threads_per_block

        def fp8(*shape: int) -> torch.Tensor:
            return torch.randn(shape, device=self.device).to(fp8_dtype)

        def scales(n: int) -> torch.Tensor:
            return torch.rand(n, dtype=torch.float32, device=self.device) + 0.5

        for G in (32, max_threads + 1):
            # 2D-2D: groups along K.
            xq, wq = fp8(M, G * K_per_group), fp8(N, G * K_per_group)
            x_scale, w_scale = scales(G * M), scales(G * N)
            offsets = torch.arange(
                K_per_group,
                G * K_per_group + 1,
                K_per_group,
                dtype=torch.int32,
                device=self.device,
            )
            out = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)
            torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
                xq, wq, x_scale, w_scale, offsets, out
            )
            ref = torch.einsum(
                "mgk,ngk->gmn",
                xq.float().view(M, G, K_per_group),
                wq.float().view(N, G, K_per_group),
            )
            ref = ref * x_scale.view(G, M, 1) * w_scale.view(G, 1, N)
            torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)

            # Stacked: one row per group, groups along M.
            xq, wq = fp8(G, K_per_group), fp8(G, N, K_per_group)
            x_scale, w_scale = scales(G), scales(G * N)
            m_sizes = torch.ones((G,), dtype=torch.int64, device=self.device)
            out = torch.ops.mslk.f8f8bf16_rowwise_grouped_stacked(
                xq, wq, x_scale, w_scale, m_sizes
            )
            ref = torch.einsum("gk,gnk->gn", xq.float(), wq.float())
            ref = ref * x_scale.view(G, 1) * w_scale.view(G, N)
            torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)

    @parameterized.expand(
        [
            (1, 512, 512, 512),  # small MNK (also small G)
            (16, 2048, 1024, 2048),  # medium MNK
            (64, 3584, 6144, 3584),  # large MNK
            (16, 512, 512, 512),  # medium G
            (64, 512, 512, 512),  # large G
            (1, 0, 512, 512),  # empty (M=0)
        ]
    )
    @skipUnlessRocm()
    def test_grouped_gemm_3d_2d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        N_sizes = (
            torch.randint(
                1,
                (N // 64) + 1,
                (G,),
                dtype=torch.int,
            )
            * 64
        )
        N = torch.sum(N_sizes).item()
        N_offsets = torch.cumsum(N_sizes, dim=0).to(
            device=self.device, dtype=torch.int32
        )

        X = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
        out = torch.empty((M, N), dtype=torch.bfloat16, device=self.device)

        xq, x_scale = quantize_fp8_row(X)
        wq, w_scale = quantize_fp8_row(W)

        y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
            xq, wq, x_scale, w_scale, N_offsets, out
        )

        # Compare using loopover BF16 gemm
        y_fp8 = torch.split(y, tuple(N_sizes), dim=1)
        W_split = torch.split(W, tuple(N_sizes), dim=0)
        self.bf16_loopover_validate(X, W_split, y_fp8)

    @parameterized.expand(
        [
            (1, 512, 512, 512, False),  # small MNK (also small G)
            (16, 2048, 1024, 2048, False),  # medium MNK
            (64, 3584, 6144, 3584, False),  # large MNK
            (16, 512, 512, 512, False),  # medium G
            (64, 512, 512, 512, False),  # large G
            (1, 0, 512, 512, False),  # empty (M=0)
            (16, 2048, 1024, 512, True),  # cudagraph
        ]
    )
    @skipUnlessRocm()
    def test_grouped_gemm_2d_2d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        use_cudagraph: bool,
    ) -> None:
        K_sizes = torch.ones((G,), dtype=torch.int, device=self.device) * K
        K_offsets = torch.cumsum(K_sizes, dim=0).to(
            device=self.device, dtype=torch.int32
        )

        # Each group should be quantized rowwise separately
        X_list = []
        W_list = []
        xq_list = []
        wq_list = []
        x_scale_list = []
        w_scale_list = []
        for k_size in K_sizes.tolist():
            X = torch.randn((M, k_size), dtype=torch.bfloat16, device=self.device) * 0.1
            W = (
                torch.randn((N, k_size), dtype=torch.bfloat16, device=self.device)
                * 0.01
            )
            xq, x_scale = quantize_fp8_row(X)
            wq, w_scale = quantize_fp8_row(W)

            X_list.append(X)
            W_list.append(W)
            xq_list.append(xq)
            wq_list.append(wq)
            x_scale_list.append(x_scale)
            w_scale_list.append(w_scale)

        xq = torch.cat(xq_list, dim=1)
        wq = torch.cat(wq_list, dim=1)
        x_scale = torch.cat(x_scale_list, dim=0)
        w_scale = torch.cat(w_scale_list, dim=0)

        out = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)

        if use_cudagraph:
            # warmup
            torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
                xq, wq, x_scale, w_scale, K_offsets, out
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
                    xq, wq, x_scale, w_scale, K_offsets, out
                )
            g.replay()
        else:
            y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
                xq, wq, x_scale, w_scale, K_offsets, out
            )

        # Compare using loopover BF16 gemm
        self.bf16_loopover_validate(X_list, W_list, y)

    @parameterized.expand(
        [
            # Group K that does not divide the K tile while the TOTAL does.
            # Whether the total is tile-aligned says nothing about a group's
            # slice, so a tail predicate keyed on the total is not emitted here
            # and each group reads into the next one's data.
            ([288] * 4,),  # total 1152
            ([192, 320],),  # total 512
            ([16, 512, 128, 368],),  # total 1024, mixed
            ([0, 256, 256, 512],),  # total 1024, with an empty group
        ]
    )
    @skipUnlessRocm()
    def test_grouped_gemm_2d_2d_group_k_not_tile_aligned(
        self, k_sizes: list[int]
    ) -> None:
        """Groups divide K at extents that do not land on a tile boundary.

        The parameterised cases above keep every group's K a multiple of 16, the
        vectorised load width, since neither implementation supports less.

        Every other group holds constant, single-signed data. A read that runs
        past a group's K end lands in the next group, and against constants the
        extra terms accumulate coherently rather than cancelling, which puts the
        error orders of magnitude above the comparison tolerance. Random
        neighbours would leave it near the quantisation noise, where the
        comparison cannot tell the two apart.
        """
        M, N = 128, 256
        G = len(k_sizes)
        K_offsets = torch.cumsum(torch.tensor(k_sizes, dtype=torch.int), dim=0).to(
            device=self.device, dtype=torch.int32
        )

        X_list, W_list = [], []
        xq_list, wq_list, x_scale_list, w_scale_list = [], [], [], []
        for g, k_size in enumerate(k_sizes):
            # A zero-width group still has to contribute a scale per row.
            width = max(k_size, 1)
            if g % 2:
                X = torch.full(
                    (M, width), 0.1, dtype=torch.bfloat16, device=self.device
                )
                W = torch.full(
                    (N, width), 0.01, dtype=torch.bfloat16, device=self.device
                )
            else:
                X = (
                    torch.randn((M, width), dtype=torch.bfloat16, device=self.device)
                    * 0.1
                )
                W = (
                    torch.randn((N, width), dtype=torch.bfloat16, device=self.device)
                    * 0.01
                )
            xq, x_scale = quantize_fp8_row(X)
            wq, w_scale = quantize_fp8_row(W)
            X_list.append(X[:, :k_size])
            W_list.append(W[:, :k_size])
            xq_list.append(xq[:, :k_size])
            wq_list.append(wq[:, :k_size])
            x_scale_list.append(x_scale)
            w_scale_list.append(w_scale)

        xq = torch.cat(xq_list, dim=1)
        wq = torch.cat(wq_list, dim=1)
        x_scale = torch.cat(x_scale_list, dim=0)
        w_scale = torch.cat(w_scale_list, dim=0)
        out = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)

        y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
            xq, wq, x_scale, w_scale, K_offsets, out
        )

        # A group that contracts over nothing contributes nothing; the op leaves
        # its slab alone, so only the rest is checked.
        live = [g for g, k in enumerate(k_sizes) if k]
        self.bf16_loopover_validate(
            [X_list[g] for g in live],
            [W_list[g] for g in live],
            [y[g] for g in live],
        )

    @parameterized.expand(
        [
            ([264, 264],),  # a multiple of 8, not of any tile_n
            ([8, 504, 128],),  # one group narrower than a single tile
            ([1024, 264, 8],),
        ]
    )
    @skipUnlessRocm()
    def test_grouped_gemm_3d_2d_group_n_not_tile_aligned(
        self, n_sizes: list[int]
    ) -> None:
        """Groups divide N at extents that do not land on a tile boundary.

        Every group's N stays a multiple of 8, the widest vectorised store,
        which CK asserts on the device and this kernel needs for the same reason.
        """
        M, K = 128, 256
        G = len(n_sizes)
        total_n = sum(n_sizes)
        N_offsets = torch.cumsum(torch.tensor(n_sizes, dtype=torch.int), dim=0).to(
            device=self.device, dtype=torch.int32
        )

        X = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((total_n, K), dtype=torch.bfloat16, device=self.device) * 0.01
        xq, x_scale = quantize_fp8_row(X)
        wq, w_scale = quantize_fp8_row(W)
        out = torch.empty((M, total_n), dtype=torch.bfloat16, device=self.device)

        y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
            xq, wq, x_scale.view(G, -1), w_scale, N_offsets, out
        )

        self.bf16_loopover_validate(
            list(X),
            list(torch.split(W, n_sizes, dim=0)),
            list(torch.split(y, n_sizes, dim=1)),
        )

    @parameterized.expand([(1,), (64,), (100,), (192,), (255,)])
    @skipUnlessRocm()
    def test_grouped_gemm_3d_3d_slab_not_tile_aligned(self, M: int) -> None:
        """Batched, with a slab height that does not divide the M tile.

        A full slab does not mean a tile fits inside it: the last tile overhangs
        into the next group's rows, so the epilogue still has to mask by row.
        """
        G, N, K = 4, 256, 256
        X = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01
        xq, x_scale = quantize_fp8_row(X)
        wq, w_scale = quantize_fp8_row(W)
        out = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)

        y = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm(
            xq, wq, x_scale.view(G, -1), w_scale.view(G, -1), None, out
        )

        self.bf16_loopover_validate(list(X), list(W), list(y))

    @parameterized.expand([("2d3d",), ("3d3d",)])
    @skipUnlessRocm()
    def test_grouped_gemm_mm_preshuffle(self, ranks: str) -> None:
        """The grouped mm ranks that leave each group a whole [N, K].

        Weights arrive already in the MFMA B layout, which the caller applies
        once at load time.
        """
        from mslk.flydsl.common import is_flydsl_available
        from mslk.quantize.shuffle import preshuffle_b_mfma

        if not is_flydsl_available():
            self.skipTest("FlyDSL not available")
        if not hasattr(torch.ops.mslk, "f8f8bf16_rowwise_grouped_mm_preshuffle"):
            self.skipTest("build predates the preshuffled grouped mm schema")

        G, M, N, K = 4, 128, 256, 256
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01
        wq, w_scale = quantize_fp8_row(W)
        op = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm_preshuffle

        if ranks == "2d3d":
            m_sizes = [64, 128, 32, 64]
            offsets = torch.cumsum(torch.tensor(m_sizes, dtype=torch.int), dim=0).to(
                device=self.device, dtype=torch.int32
            )
            total_m = sum(m_sizes)
            X = (
                torch.randn((total_m, K), dtype=torch.bfloat16, device=self.device)
                * 0.1
            )
            xq, x_scale = quantize_fp8_row(X)
            out = torch.empty((total_m, N), dtype=torch.bfloat16, device=self.device)
            y = op(xq, preshuffle_b_mfma(wq), x_scale, w_scale, offsets, out)
            X_list, W_list, y_list, row = [], [], [], 0
            for g, m_g in enumerate(m_sizes):
                X_list.append(X[row : row + m_g])
                W_list.append(W[g])
                y_list.append(y[row : row + m_g])
                row += m_g
        else:
            X = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            xq, x_scale = quantize_fp8_row(X)
            out = torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device)
            y = op(
                xq,
                preshuffle_b_mfma(wq),
                x_scale.view(G, -1),
                w_scale.view(G, -1),
                None,
                out,
            )
            X_list, W_list, y_list = list(X), list(W), list(y)

        self.bf16_loopover_validate(X_list, W_list, y_list)

    @skipUnlessRocm()
    def test_grouped_gemm_mm_preshuffle_rejects_grouped_n_and_k(self) -> None:
        """Grouping along N or K puts a group boundary inside the swizzle.

        There is no preshuffled form of those, so they have to be refused rather
        than quietly served from the plain path.
        """
        from mslk.flydsl.common import is_flydsl_available

        if not is_flydsl_available():
            self.skipTest("FlyDSL not available")
        from mslk.gemm.flydsl.fp8_rowwise_grouped_gemm import (
            matmul_f8f8bf16_rowwise_grouped_mm_preshuffle as op,
        )

        G, M, N, K = 4, 128, 256, 256
        X3 = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W2 = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
        xq3, xs3 = quantize_fp8_row(X3)
        wq2, ws2 = quantize_fp8_row(W2)
        n_offsets = torch.cumsum(torch.full((G,), N // G, dtype=torch.int), dim=0).to(
            device=self.device, dtype=torch.int32
        )
        with self.assertRaisesRegex(ValueError, "3D-2D groups along N"):
            op(
                xq3,
                wq2,
                xs3.view(G, -1),
                ws2,
                n_offsets,
                torch.empty((M, N), dtype=torch.bfloat16, device=self.device),
            )

        X2 = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        xq2, xs2 = quantize_fp8_row(X2)
        k_offsets = torch.cumsum(torch.full((G,), K // G, dtype=torch.int), dim=0).to(
            device=self.device, dtype=torch.int32
        )
        with self.assertRaisesRegex(ValueError, "2D-2D groups along K"):
            op(
                xq2,
                wq2,
                xs2,
                ws2,
                k_offsets,
                torch.empty((G, M, N), dtype=torch.bfloat16, device=self.device),
            )

    def bf16_loopover_validate(
        self,
        x: Union[torch.Tensor, list[torch.Tensor]],
        w: Union[torch.Tensor, list[torch.Tensor]],
        out_fp8: Union[torch.tensor, list[torch.Tensor]],
        out_bf16: Union[torch.tensor, list[torch.Tensor], None] = None,
        atol_fp8=8.0e-2,
        rtol_fp8=8.0e-2,
        atol_bf16=8.0e-3,
        rtol_bf16=8.0e-3,
    ):
        out_ref = [torch.matmul(x[i], w[i].t()) for i in range(len(x))]

        for i in range(len(out_fp8)):
            torch.testing.assert_close(
                out_fp8[i], out_ref[i], atol=atol_fp8, rtol=rtol_fp8
            )

        if out_bf16:
            for i in range(len(out_bf16)):
                torch.testing.assert_close(
                    out_bf16[i], out_ref[i], atol=atol_bf16, rtol=rtol_bf16
                )

    @parameterized.expand(
        [
            (*case, mode)
            for mode in ["stacked"] + (["torch_2d3d"] if torch.version.hip else [])
            for case in [
                (1, 512, 512, 512, False),  # small MNK (also small G)
                (16, 2048, 1024, 2048, False),  # medium MNK
                (64, 3584, 6144, 3584, False),  # large MNK
                (16, 512, 512, 512, False),  # medium G
                (64, 512, 512, 512, False),  # large G
                (1, 0, 512, 512, False),  # empty (M=0)
                (16, 2048, 1024, 512, True),  # cudagraph
            ]
        ]
    )
    def test_grouped_gemm_2d_3d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        use_cudagraph: bool,
        mode: str,
    ) -> None:
        # TODO remove this restriction.
        if (N < 512 or K < 512) and mode == "stacked":
            return

        if M > 0:
            M_sizes = (
                torch.randint(
                    1,
                    (M // 64) + 1,
                    (G,),
                    dtype=torch.int,
                )
                * 64
            )
        else:
            M_sizes = torch.zeros((G,), dtype=torch.int)

        M = torch.sum(M_sizes).item()
        X = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(X)
        wq, w_scale = quantize_fp8_row(W)

        # FP8 grouped gemm kernel
        if mode == "stacked":
            fp8_op = torch.ops.mslk.f8f8bf16_rowwise_grouped_stacked
            M_sizes_gpu = M_sizes.clone().to(device=self.device, dtype=torch.int64)
            fp8_args = [xq, wq, x_scale, w_scale, M_sizes_gpu]

            bf16_op = torch.ops.mslk.bf16bf16bf16_grouped_stacked
            bf16_args = [X, W, M_sizes_gpu]
        elif mode == "torch_2d3d":
            fp8_op = torch.ops.mslk.f8f8bf16_rowwise_grouped_mm
            M_offsets = torch.cumsum(M_sizes, dim=0).to(
                device=self.device, dtype=torch.int32
            )
            out = torch.empty(M, N).to(device=self.device, dtype=torch.bfloat16)
            fp8_args = [
                xq,
                wq,
                x_scale,
                w_scale,
                M_offsets,
                out,
            ]

            bf16_op = None
            bf16_args = None

        if use_cudagraph:
            # warmup
            fp8_op(*fp8_args)
            # With cudagraph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_fp8_group = fp8_op(*fp8_args)
            g.replay()
        else:
            y_fp8_group = fp8_op(*fp8_args)

        # Massage output into proper format.
        y_fp8_group = torch.split(y_fp8_group, tuple(M_sizes.tolist()), dim=0)

        # unstack input to make it compatible with loopover.
        x_group = torch.split(X, tuple(M_sizes.tolist()), dim=0)

        y_bf16_group = None
        if bf16_op is not None:
            if use_cudagraph:
                # warmup
                bf16_op(*bf16_args)
                # With cudagraph
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y_bf16_group = bf16_op(*bf16_args)
                g.replay()
            else:
                y_bf16_group = bf16_op(*bf16_args)

            y_bf16_group = torch.split(y_bf16_group, tuple(M_sizes.tolist()), dim=0)

        # BF16 loopover gemm reference
        self.bf16_loopover_validate(x_group, W, y_fp8_group, y_bf16_group)

    @skipUnlessRocm()
    def test_bf16_grouped_k_tail_alignment(self) -> None:
        from mslk.gemm.flydsl.bf16_grouped_gemm import is_supported

        if not is_supported():
            self.skipTest("requires a compatible FlyDSL backend")
        M_sizes = torch.tensor([16, 24], dtype=torch.int64, device=self.device)
        total_m = int(M_sizes.sum().item())
        n, k = 512, 520
        x = torch.randn((total_m, k), dtype=torch.bfloat16, device=self.device)
        w = torch.randn((2, n, k), dtype=torch.bfloat16, device=self.device)

        actual = torch.ops.mslk.bf16bf16bf16_grouped_stacked(x, w, M_sizes)
        expected = torch.cat(
            [
                x[:16].float().matmul(w[0].float().T),
                x[16:].float().matmul(w[1].float().T),
            ]
        ).to(torch.bfloat16)

        torch.testing.assert_close(actual, expected, atol=8.0e-3, rtol=8.0e-3)

    @skipUnlessRocm()
    @parameterized.expand(
        [
            (*shape, backend)
            for shape in (
                (4, 512, 256, 1),  # one row
                (16, 2880, 2880, 300),  # K == N
                (32, 4096, 7168, 100),  # in the tuning table, routed to MSLK
                (128, 3072, 4096, 64),  # more groups than rows
                *_BF16_GROUPED_STACKED_AITER_SHAPES,
            )
            for backend in ("default", "mslk", "aiter")
        ]
    )
    def test_bf16_grouped_stacked_backends(
        self, G: int, N: int, K: int, M: int, backend: str
    ) -> None:
        op, routing = BF16_GROUPED_STACKED_OP, BF16_GROUPED_STACKED_ROUTING
        if backend == "aiter" and not is_aiter_enabled(op):
            self.skipTest("requires the pinned aiter, enabled for the op")
        torch.manual_seed(hash((G, N, K, M)))
        M_sizes = _uneven_m_sizes(G, M, self.device)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
        w = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device)
        out = torch.full(
            (M * N,), float("nan"), dtype=torch.bfloat16, device=self.device
        )
        # A reduced num_sms on aiter becomes gmm's grid_dim.
        num_sms = 64 if backend == "aiter" else None
        args = (x, w, M_sizes, out, num_sms)

        with (
            force_backend(op, backend)
            if backend != "default"
            else contextlib.nullcontext()
        ):
            served_by = routing.backend_for(*args)
            # aiter warns when num_sms overrides its own grid.
            with (
                self.assertWarnsRegex(UserWarning, "grid dim with 64")
                if served_by == "aiter" and num_sms is not None
                else contextlib.nullcontext()
            ):
                actual = torch.ops.mslk.bf16bf16bf16_grouped_stacked(*args)

        self.assertEqual(actual.data_ptr(), out.data_ptr())
        expected = _grouped_reference(x, w.transpose(1, 2), M_sizes)
        torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)
        if backend != "default":
            self.assertEqual(served_by, backend)
        elif (
            (G, N, K, M) in _BF16_GROUPED_STACKED_AITER_SHAPES
            and is_aiter_enabled(op)
            and _table_covers_device(routing)
        ):
            self.assertEqual(
                served_by,
                "aiter",
                "the tuning table no longer routes this shape to aiter; replace "
                "it in _BF16_GROUPED_STACKED_AITER_SHAPES with one it does",
            )

    @skipUnlessRocm()
    @parameterized.expand(
        [
            ("stacked", BF16_GROUPED_STACKED_ROUTING),
            ("grad", BF16_GROUPED_GRAD_ROUTING),
        ]
    )
    def test_bf16_grouped_buckets_do_not_span_aiter_configs(
        self, _name: str, routing: OpRouting
    ) -> None:
        # A bucket is timed at its bound only, so aiter must run one config for
        # all of it; this fails if an aiter update moves its config switches.
        if not is_aiter_enabled(routing.op) or not _table_covers_device(routing):
            self.skipTest("requires the pinned aiter and a tuned device")
        get_config = import_aiter_module(
            "aiter.ops.triton._triton_kernels.gemm.grouped.gmm"
        ).get_config
        gfx, cu_num = device_key(torch.cuda.current_device())
        bounds: dict[tuple[int, int, int], list[int]] = {}
        for r in routing.table.rows:
            if (r["gfx"], r["cu_num"]) == (gfx, str(cu_num)):
                key = (int(r["G"]), int(r["N"]), int(r["K"]))
                bounds.setdefault(key, []).append(int(r["M_max"]))
        for (G, N, K), m_maxes in bounds.items():
            lower = 1
            for m_max in sorted(m_maxes):
                self.assertEqual(
                    get_config("gmm", lower, K, N, G),
                    get_config("gmm", m_max, K, N, G),
                    f"bucket {lower}..{m_max} of (G, N, K) = {(G, N, K)}",
                )
                lower = m_max + 1

    @skipUnlessRocm()
    def test_packed_large_operand_uses_tile_descriptors(self) -> None:
        from mslk.gemm.flydsl.grouped_dispatch import (
            _addressing_plan,
            _BUFFER_LIMIT_BYTES,
        )

        total_m = _BUFFER_LIMIT_BYTES // (512 * 2)
        self.assertEqual(
            _addressing_plan(total_m, 512, 512, 1, 2, "sizes", 128),
            (False, "tile"),
        )

    @skipUnlessRocm()
    def test_irreducibly_large_work_tile_is_rejected(self) -> None:
        from mslk.gemm.flydsl.grouped_dispatch import (
            _addressing_plan,
            _BUFFER_LIMIT_BYTES,
        )

        k = _BUFFER_LIMIT_BYTES // (32 * 2)
        with self.assertRaisesRegex(ValueError, "A \\(one work tile\\)"):
            _addressing_plan(32, 1, k, 1, 2, "sizes", 32)

    @skipUnlessRocm()
    def test_packed_tile_descriptor_variant_compiles(self) -> None:
        from mslk.flydsl.kernels.gemm.fp8_grouped_gemm import compile_fp8_grouped_gemm

        launcher = compile_fp8_grouped_gemm(
            n=512,
            k=512,
            num_groups=2,
            tile_m=128,
            tile_n=128,
            tile_k=64,
            b_preshuffled=False,
            in_dtype="bf16",
            scaling="none",
            layout="sizes",
            row_basing="tile",
        )
        self.assertTrue(callable(launcher))

    @skipUnlessRocm()
    def test_bf16_grouped_out_must_be_contiguous(self) -> None:
        m, n, k = 16, 512, 512
        x = torch.randn((m, k), dtype=torch.bfloat16, device=self.device)
        w = torch.randn((1, n, k), dtype=torch.bfloat16, device=self.device)
        m_sizes = torch.tensor([m], dtype=torch.int64, device=self.device)
        out = torch.empty((n, m), dtype=torch.bfloat16, device=self.device).T

        with self.assertRaisesRegex(AssertionError, "out must be contiguous"):
            torch.ops.mslk.bf16bf16bf16_grouped_stacked(x, w, m_sizes, out)

    @skipUnlessRocm()
    def test_bf16_grouped_non_current_device(self) -> None:
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two GPUs")
        current_device = torch.cuda.current_device()
        other_device = 1 if current_device == 0 else 0
        device = torch.device("cuda", other_device)
        m, n, k = 16, 512, 512
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        w = torch.randn((1, n, k), dtype=torch.bfloat16, device=device)
        m_sizes = torch.tensor([m], dtype=torch.int64, device=device)

        actual = torch.ops.mslk.bf16bf16bf16_grouped_stacked(x, w, m_sizes)
        expected = x.float().matmul(w[0].float().T).to(torch.bfloat16)

        self.assertEqual(torch.cuda.current_device(), current_device)
        self.assertEqual(actual.device, device)
        torch.testing.assert_close(actual, expected, atol=8.0e-3, rtol=8.0e-3)

    @skipUnlessRocm()
    def test_bf16_grouped_rejects_device_mismatch(self) -> None:
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two GPUs")
        x = torch.randn((16, 512), dtype=torch.bfloat16, device="cuda:0")
        w = torch.randn((1, 512, 512), dtype=torch.bfloat16, device="cuda:1")
        m_sizes = torch.tensor([16], dtype=torch.int64, device="cuda:0")

        with self.assertRaisesRegex(AssertionError, "W must be on"):
            torch.ops.mslk.bf16bf16bf16_grouped_stacked(x, w, m_sizes)

    @parameterized.expand(
        [
            (1, 512, 512, 512, True),  # small MNK (also small G)
            (16, 256, 1024, 2048, True),  # medium MNK
            (64, 128, 6144, 3584, True),  # large MNK
            (16, 512, 512, 512, True),  # medium G
            (64, 512, 512, 512, True),  # large G
            (4, 256, 1024, 512, False),  # padding left uninitialised
        ]
    )
    @skipUnlessRocm()
    def test_grouped_gemm_dynamic(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        zeroing_output_tensor: bool,
    ) -> None:
        """Padded per-group layout: [G, M, K] with a runtime valid row count.

        Unlike the stacked variant the groups do not share one packed buffer;
        each gets a fixed slab of M rows of which only the first
        zero_start_index_M[g] hold real tokens. The rest is padding, so the
        reference only covers the valid rows, and the padded output rows are
        checked separately.
        """
        # Cover empty, partially filled and completely filled groups.
        valid_m = torch.randint(0, M + 1, (G,), dtype=torch.int64)
        valid_m[0] = 0
        valid_m[-1] = M
        valid_m_gpu = valid_m.to(device=self.device)

        X = torch.randn((G, M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(X)
        wq, w_scale = quantize_fp8_row(W)

        y = torch.ops.mslk.f8f8bf16_rowwise_grouped_dynamic(
            xq, wq, x_scale, w_scale, valid_m_gpu, zeroing_output_tensor
        )
        self.assertEqual(tuple(y.shape), (G, M, N))

        # Only the valid rows of each group are defined by the op, so compare
        # those and leave the padding to the check below.
        x_group = [X[g, : valid_m[g]] for g in range(G)]
        w_group = [W[g] for g in range(G)]
        y_group = [y[g, : valid_m[g]] for g in range(G)]
        self.bf16_loopover_validate(x_group, w_group, y_group)

        if zeroing_output_tensor:
            for g in range(G):
                padding = y[g, valid_m[g] :]
                self.assertTrue(
                    (padding == 0).all().item(),
                    f"group {g} padding rows must be zeroed",
                )


@skipUnlessGfxArch("gfx942", "gfx950", "gfx1250")
@skipUnlessCudaCapability(9, 10)
class FP8GroupwiseTests(unittest.TestCase):
    """Correctness tests for the FP8 groupwise GEMM kernel (f8f8bf16_groupwise).

    On CUDA the CUTLASS implementation is exercised; on ROCm the Triton kernel.
    """

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (128, 128, 256),  # small
            (512, 1024, 2048),  # medium
            (1, 128, 256),  # M=1 decode
            (2048, 6144, 3584),  # large
        ]
    )
    def test_f8f8bf16_groupwise(self, M: int, N: int, K: int) -> None:
        from mslk.quantize.triton.fp8_quantize import (
            quantize_fp8_block,
            quantize_fp8_group,
        )

        x = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        # Quantize: x_scale [K//128, M], w_scale [K//128, N//128]
        xq, x_scale = quantize_fp8_group(x, k_major=False)
        wq, w_scale = quantize_fp8_block(w, block_m=128, block_k=128, k_major=False)

        out = torch.ops.mslk.f8f8bf16_groupwise(xq, wq, x_scale, w_scale)
        ref = (x @ w.t()).to(torch.bfloat16)

        self.assertFalse(out.isnan().any().item(), "Output contains NaN")
        self.assertFalse(out.isinf().any().item(), "Output contains Inf")
        torch.testing.assert_close(out, ref, atol=8.0e-2, rtol=8.0e-2)

    @parameterized.expand(
        [
            (*case, preshuffle)
            for preshuffle in [False, True]
            for case in [
                # (m_values, N, K)
                ([128, 64], 128, 256),  # small, 2 groups
                ([512, 256, 128], 256, 512),  # medium, 3 groups
                ([1, 128, 256], 128, 256),  # decode + prefill mix
                ([2048, 1024], 512, 512),  # large, 2 groups
            ]
        ]
    )
    def test_f8f8bf16_groupwise_grouped(
        self, m_values: list, N: int, K: int, preshuffle: bool
    ) -> None:
        # FlyDSL backs both variants on ROCm, and the preshuffle op exists only
        # there, so skip when it is unavailable.
        from mslk.flydsl.common import is_flydsl_available
        from mslk.quantize.triton.fp8_quantize import (
            quantize_fp8_block,
            quantize_fp8_group,
        )

        if (
            (preshuffle or torch.version.hip is not None)
            and not gfx_arch_in(("gfx1250",))
            and not is_flydsl_available()
        ):
            self.skipTest("FlyDSL not available")

        G = len(m_values)
        device = self.device
        m_sizes = torch.tensor(m_values, dtype=torch.int64, device=device)
        TotalM = sum(m_values)

        x = torch.randn((TotalM, K), dtype=torch.bfloat16, device=device) * 0.1
        ws = [
            torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.01
            for _ in range(G)
        ]

        # Quantize weights: each [N, K] -> wq [N, K], w_scale [K//128, N//128].
        wq_list, ws_list = zip(
            *[
                quantize_fp8_block(w, block_m=128, block_k=128, k_major=False)
                for w in ws
            ]
        )
        wq = torch.stack(wq_list, dim=0).contiguous()  # [G, N, K]
        w_scale = torch.stack(ws_list, dim=0).contiguous()  # [G, K//128, N//128]

        # Quantize activations: xq [TotalM, K], x_scale [K//128, TotalM].
        xq, x_scale = quantize_fp8_group(x, m_sizes=m_sizes)

        if preshuffle:
            from mslk.quantize.shuffle import preshuffle_b_mfma

            # The preshuffle op consumes weights already in the MFMA B layout;
            # callers shuffle once at prep time.
            out = torch.ops.mslk.f8f8bf16_groupwise_grouped_preshuffle(
                xq, preshuffle_b_mfma(wq), x_scale, w_scale, m_sizes
            )
        else:
            out = torch.ops.mslk.f8f8bf16_groupwise_grouped(
                xq, wq, x_scale, w_scale, m_sizes
            )

        # BF16 reference: compute per group and concatenate.
        ref_parts = []
        row = 0
        for g, m_g in enumerate(m_values):
            ref_parts.append((x[row : row + m_g] @ ws[g].t()).to(torch.bfloat16))
            row += m_g
        ref = torch.cat(ref_parts, dim=0)

        self.assertFalse(out.isnan().any().item(), "Output contains NaN")
        self.assertFalse(out.isinf().any().item(), "Output contains Inf")
        torch.testing.assert_close(out, ref, atol=1.0e-2, rtol=4.0e-2)

    @parameterized.expand([(240,), (144,)])
    @skipUnlessRocm()
    def test_f8f8bf16_groupwise_grouped_rejects_partial_scale_block(
        self, K: int
    ) -> None:
        """K covering a partial scale block has to be refused, not truncated.

        Block scaling counts whole scale blocks along K; a partial one is left
        out of that count and the scales are misindexed from there on, which
        costs the tail of the contraction. The error that produces is small
        enough to sit inside the tolerance this file compares with, so it has
        to be refused at the boundary instead of checked for numerically.
        """
        from mslk.flydsl.common import is_flydsl_available
        from mslk.quantize.triton.fp8_quantize import (
            quantize_fp8_block,
            quantize_fp8_group,
        )

        if not gfx_arch_in(("gfx1250",)) and not is_flydsl_available():
            self.skipTest("FlyDSL not available")

        N = 256
        m_values = [128, 64]
        G = len(m_values)
        m_sizes = torch.tensor(m_values, dtype=torch.int64, device=self.device)
        total_m = sum(m_values)
        x = torch.randn((total_m, K), dtype=torch.bfloat16, device=self.device) * 0.1
        ws = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        wq_list, ws_list = zip(
            *[
                quantize_fp8_block(w, block_m=128, block_k=128, k_major=False)
                for w in ws
            ]
        )
        wq = torch.stack(wq_list, dim=0).contiguous()
        w_scale = torch.stack(ws_list, dim=0).contiguous()
        xq, x_scale = quantize_fp8_group(x, m_sizes=m_sizes)

        with self.assertRaisesRegex(ValueError, "scale_block_k"):
            torch.ops.mslk.f8f8bf16_groupwise_grouped(xq, wq, x_scale, w_scale, m_sizes)


@skipUnlessCuda()
@skipUnlessCudaCapability(9, 9)
class BF16Int4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (*case, preshuffle)
            for preshuffle in [True, False]
            for case in [
                (256, 128, 256, False),  # small
                (2048, 2048, 4096, False),  # medium
                (4096, 4096, 8192, False),  # large
                (2048, 256, 512, True),  # cudagraph
            ]
        ]
    )
    def test_gemm(
        self,
        M: int,
        K: int,
        N: int,
        CudaGraph: bool,
        preshuffle: bool,
    ) -> None:
        x = (
            torch.randn(
                size=(M, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.1
        )
        w = (
            torch.randn(
                size=(N, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.01
        )

        if preshuffle:
            wq, (w_scale, w_zp) = quantize_int4_preshuffle(w, dtype="bf16")
        else:
            wq, w_scale, w_zp = int4_row_quantize(w, 128)
            wq = pack_int4(wq).contiguous().to(device=self.device)
            w_scale = w_scale.contiguous().to(device=self.device)
            w_zp = w_zp.contiguous().to(device=self.device)

        bf16i4_op = (
            torch.ops.mslk.bf16i4bf16_shuffled
            if preshuffle
            else torch.ops.mslk.bf16i4bf16_rowwise
        )

        if CudaGraph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                zq = bf16i4_op(x, wq, w_scale, w_zp)
            g.replay()
        else:
            zq = bf16i4_op(x, wq, w_scale, w_zp)

        zq_ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(zq, zq_ref, atol=1.0e-1, rtol=8.0e-2)

    @parameterized.expand(
        [
            (*case, use_loopover)
            for use_loopover in [True, False]
            for case in [
                (1, 256, 256, 256),  # small
                (4, 2048, 256, 256),  # medium
                (4, 4096, 512, 512),  # large
            ]
        ]
    )
    @unittest.skipIf(not MARLIN_ENABLED, "Skip if Marlin is not enabled.")
    def test_batched_gemm(
        self,
        B: int,
        M: int,
        N: int,
        K: int,
        use_loopover: bool,
    ) -> None:
        x = (
            torch.rand(
                size=(B, M, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.1
        )
        w = (
            torch.rand(
                size=(B, N, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.01
        )

        wq = []
        w_scale = []
        group_size = 128

        if use_loopover:
            for i in range(B):
                _, wq_, w_scale_ = marlin_quantize(
                    w[i].cuda().t().contiguous(), group_size
                )
                wq.append(wq_)
                w_scale.append(w_scale_)
            wq = torch.stack(wq)
            w_scale = torch.stack(w_scale)

            def int4_loopover_bmm(
                x: torch.Tensor,
                wq: torch.Tensor,
                w_scale: torch.Tensor,
            ) -> torch.Tensor:
                B = x.shape[0]
                M = x.shape[1]
                N = w_scale.shape[2]
                y = torch.empty((B, M, N), dtype=torch.bfloat16, device=x[0].device)
                for i in range(B):
                    y[i] = torch.ops.marlin.marlin_gemm(x[i], wq[i], w_scale[i])
                return y

            y_int4 = int4_loopover_bmm(x, wq, w_scale)
        else:
            w_zp = []
            for i in range(B):
                wq_, w_scale_, w_zp_ = int4_row_quantize(w[i], group_size)

                wq_ = pack_int4(wq_).contiguous().to(device=self.device)
                w_scale_ = w_scale_.contiguous().to(device=self.device)
                w_zp_ = w_zp_.contiguous().to(device=self.device)
                wq.append(wq_)
                w_scale.append(w_scale_)
                w_zp.append(w_zp_)
            wq = torch.stack(wq)
            w_scale = torch.stack(w_scale).view(-1, N)
            w_zp = torch.stack(w_zp).view(-1, N)
            y_int4 = torch.ops.mslk.bf16i4bf16_rowwise_batched(x, wq, w_scale, w_zp)

        y_ref = torch.bmm(x, w.transpose(1, 2))
        torch.testing.assert_close(y_ref, y_int4, atol=1e-1, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 256, 1024, 512, False),  # small
            (16, 2048, 1024, 512, False),  # medium
            (64, 3584, 6144, 3584, False),  # large
            (1, 0, 1024, 512, False),  # empty (M=0)
            (16, 2048, 1024, 512, True),  # cudagraph
        ]
    )
    def test_shuffled_grouped_gemm(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        use_cudagraph: bool,
    ) -> None:
        if M > 0:
            ms = (
                torch.randint(
                    1,
                    (M // 64) + 1,
                    (G,),
                    dtype=torch.int,
                )
                * 64
            )
        else:
            ms = torch.zeros((G,), dtype=torch.int)

        M_sizes = ms.to(device=self.device, dtype=torch.int64)
        ns = [N] * G
        ks = [K] * G

        x_group = []
        w_group = []
        xq_group = []
        x_scale_group = []
        w_bf16_group = []
        bf16_group_scales = []
        bf16_group_zeros = []

        for _, (m, n, k) in enumerate(zip(ms, ns, ks)):
            x = torch.rand(
                size=(m, k),
                dtype=torch.bfloat16,
                device=self.device,
            )
            w = torch.rand(
                size=(n, k),
                dtype=torch.bfloat16,
                device=self.device,
            )

            xq, x_scale = quantize_fp8_row(x)
            w_fp8, (fp8_group_scale, fp8_row_scale) = quantize_int4_preshuffle(w)
            w_bf16, (bf16_group_scale, bf16_group_zero) = quantize_int4_preshuffle(
                w, dtype="bf16", use_zp=False
            )
            x_group.append(x)
            w_group.append(w)
            xq_group.append(xq)
            x_scale_group.append(x_scale)
            w_bf16_group.append(w_bf16)
            bf16_group_scales.append(bf16_group_scale)
            bf16_group_zeros.append(bf16_group_zero)

        # Only stacked API currently available for preshuffled grouped gemm.
        x_group = torch.cat(x_group, dim=0).contiguous()
        w_group = torch.stack(w_group, dim=0).contiguous()
        xq_group = torch.cat(xq_group, dim=0).contiguous()
        x_scale_group = torch.cat(x_scale_group, dim=0).contiguous()
        w_bf16_group = torch.stack(w_bf16_group, dim=0).contiguous()
        bf16_group_scales = torch.stack(bf16_group_scales, dim=0).contiguous()
        bf16_group_zeros = torch.stack(bf16_group_zeros, dim=0).contiguous()

        bf16_op = torch.ops.mslk.bf16i4bf16_shuffled_grouped
        bf16_args = [
            x_group,
            w_bf16_group,
            bf16_group_scales,
            bf16_group_zeros,
            M_sizes,
        ]

        if use_cudagraph:
            # warmup
            bf16_op(*bf16_args)
            # With cudagraph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_bf16_group = bf16_op(*bf16_args)
            g.replay()
        else:
            y_bf16_group = bf16_op(*bf16_args)

        # View output as list if needed.
        y_bf16_group = torch.split(y_bf16_group, tuple(ms.tolist()), dim=0)

        # BF16 loopover gemm reference
        # unstack input to make it compatible with loopover.
        x_group = torch.split(x_group, tuple(ms.tolist()), dim=0)
        y_group_ref = []
        for i in range(len(x_group)):
            y = torch.matmul(x_group[i], w_group[i].t())
            y_group_ref.append(y)

        # Assert BF16 outputs
        for i in range(len(y_group_ref)):
            torch.testing.assert_close(
                y_bf16_group[i], y_group_ref[i], atol=8.0e-2, rtol=5.0e-2
            )


@skipUnlessRocm()
class BF16Int4TritonROCmTests(unittest.TestCase):
    """
    Tests for the Triton BF16xINT4 rowwise GEMM running on AMD GPUs.

    Imports the Triton kernel module, which also registers the torch op
    implementations via torch.library.impl for the mslk:: namespace.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = "cuda"
        from mslk.gemm.triton.int4_gemm import (  # noqa: F401
            matmul_bf16i4_rowwise,
            matmul_bf16i4_rowwise_batched,
        )

        cls.matmul_rowwise = staticmethod(matmul_bf16i4_rowwise)
        cls.matmul_rowwise_batched = staticmethod(matmul_bf16i4_rowwise_batched)

    @parameterized.expand(
        [
            (1, 256, 256, 128),  # small
            (512, 1024, 512, 128),  # medium
            (2048, 4096, 1024, 128),  # large
        ]
    )
    def test_rowwise_accuracy(
        self,
        M: int,
        N: int,
        K: int,
        group_size: int,
    ) -> None:
        """
        Checks that the Triton kernel output is close to a float32 reference.
        The tolerance (1e-1 / 8e-2) matches the existing CUDA CUTLASS test.
        """
        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        wq, w_scale, w_zp = int4_row_quantize(w, group_size)
        wq = pack_int4(wq).contiguous().to(device=self.device)
        w_scale = w_scale.contiguous().to(device=self.device)
        w_zp = w_zp.contiguous().to(device=self.device)

        y = self.matmul_rowwise(x, wq, w_scale, w_zp)
        y_ref = (x.float() @ w.float().T).to(torch.bfloat16)

        torch.testing.assert_close(y, y_ref, atol=1.0e-1, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 64, 256, 256, 128),  # small
            (4, 512, 512, 512, 128),  # medium
            (4, 2048, 1024, 512, 128),  # large
        ]
    )
    def test_rowwise_batched_accuracy(
        self,
        B: int,
        M: int,
        N: int,
        K: int,
        group_size: int,
    ) -> None:
        """
        Checks the batched variant (loop-over-batch prototype) against float32 bmm.
        """
        x = torch.randn(B, M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(B, N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        wq_list, scale_list, zp_list = [], [], []
        for b in range(B):
            wq_b, s_b, z_b = int4_row_quantize(w[b], group_size)
            wq_list.append(pack_int4(wq_b))
            scale_list.append(s_b)
            zp_list.append(z_b)

        wq = torch.stack(wq_list).contiguous().to(device=self.device)
        w_scale = torch.cat(scale_list, dim=0).contiguous().to(device=self.device)
        w_zp = torch.cat(zp_list, dim=0).contiguous().to(device=self.device)

        y = self.matmul_rowwise_batched(x, wq, w_scale, w_zp)
        y_ref = torch.bmm(x.float(), w.float().transpose(1, 2)).to(torch.bfloat16)

        torch.testing.assert_close(y, y_ref, atol=1.0e-1, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 256, 256, 128),  # small
            (128, 1024, 256, 128),  # medium
            (2048, 4096, 1024, 128),  # large
        ]
    )
    def test_torch_op_dispatch(
        self,
        M: int,
        N: int,
        K: int,
        group_size: int,
    ) -> None:
        """
        Verifies that torch.ops.mslk.bf16i4bf16_rowwise dispatches to the
        Triton kernel on ROCm (requires mslk C++ library and int4_gemm.py
        both to be loaded).
        """
        if not hasattr(torch.ops, "mslk") or not hasattr(
            torch.ops.mslk, "bf16i4bf16_rowwise"
        ):
            self.skipTest("mslk:: ops not loaded; skipping dispatch test")

        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        wq, w_scale, w_zp = int4_row_quantize(w, group_size)
        wq = pack_int4(wq).contiguous().to(device=self.device)
        w_scale = w_scale.contiguous().to(device=self.device)
        w_zp = w_zp.contiguous().to(device=self.device)

        y_op = torch.ops.mslk.bf16i4bf16_rowwise(x, wq, w_scale, w_zp)
        y_direct = self.matmul_rowwise(x, wq, w_scale, w_zp)
        torch.testing.assert_close(y_op, y_direct, atol=0.0, rtol=0.0)


@skipUnlessRocm()
class FP8Int4TritonROCmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from mslk.gemm.triton.f8i4bf16_rowwise_gemm import matmul_f8i4bf16_rowwise

        cls.matmul_rowwise = staticmethod(matmul_f8i4bf16_rowwise)

    def test_rowwise_accuracy_and_dispatch(self) -> None:
        M, N, K, group_size = 1, 256, 1024, 128
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.01
        xq, x_scale = quantize_fp8_row(x)
        wq_unpacked, w_scale, w_zp = int4_row_quantize(w, group_size)
        wq = pack_int4(wq_unpacked).contiguous().to(device="cuda")
        w_scale = w_scale.contiguous().to(device="cuda")
        w_zp = w_zp.contiguous().to(device="cuda")

        y_direct = self.matmul_rowwise(xq, wq, x_scale, w_scale, w_zp)
        y_op = torch.ops.mslk.f8i4bf16_rowwise(xq, wq, x_scale, w_scale, w_zp)
        x_dequant = xq.float() * x_scale[:, None]
        w_dequant = (
            wq_unpacked.reshape(N, -1, group_size).float() * w_scale.T[..., None]
            + w_zp.T[..., None]
        ).reshape(N, K)
        y_ref = (x_dequant @ w_dequant.T).to(torch.bfloat16)

        torch.testing.assert_close(y_direct, y_ref, atol=8.0e-2, rtol=8.0e-2)
        torch.testing.assert_close(y_op, y_direct, atol=0.0, rtol=0.0)


@skipUnlessRocm()
class BF16Int4TritonROCmGroupedTests(unittest.TestCase):
    """
    Tests for the Triton BF16xINT4 grouped GEMM on AMD GPUs.

    bf16i4bf16_shuffled_grouped is routed through the rowwise kernel on ROCm
    (the CUTLASS shuffle layout does not exist on AMD).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = "cuda"

    @parameterized.expand(
        [
            (2, 64, 512, 256, 128),
            (2, 128, 1024, 512, 128),
            (4, 64, 512, 256, 128),
        ]
    )
    def test_grouped_accuracy(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        group_size: int,
    ) -> None:
        device = self.device
        M_sizes = torch.full((G,), M, dtype=torch.int64, device=device)
        M_total = G * M

        X = torch.randn(M_total, K, dtype=torch.bfloat16, device=device) * 0.1

        wq_list, scale_list, zero_list, w_ref_list = [], [], [], []
        for _ in range(G):
            w = torch.randn(N, K, dtype=torch.bfloat16, device=device) * 0.01
            wq, w_scale, w_zp = int4_row_quantize(w, group_size)
            wq_list.append(pack_int4(wq).contiguous())
            scale_list.append(w_scale.contiguous())
            zero_list.append(w_zp.contiguous())
            w_ref_list.append(w)

        WQ = torch.stack(wq_list, dim=0)
        w_scale_group = torch.stack(scale_list, dim=0)
        w_zero_group = torch.stack(zero_list, dim=0)

        y = torch.ops.mslk.bf16i4bf16_shuffled_grouped(
            X, WQ, w_scale_group, w_zero_group, M_sizes
        )
        self.assertEqual(y.shape, (M_total, N))
        self.assertEqual(y.dtype, torch.bfloat16)

        x_splits = torch.split(X, M, dim=0)
        for g in range(G):
            start, end = g * M, (g + 1) * M
            y_g = y[start:end]
            y_ref = (x_splits[g].float() @ w_ref_list[g].float().T).to(torch.bfloat16)
            torch.testing.assert_close(y_g, y_ref, atol=1.0e-1, rtol=8.0e-2)


@skipUnlessCuda()
@skipUnlessCudaCapability(9, 9)
class FP8Int4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (256, 128, 256, False),  # small
            (2048, 2048, 4096, False),  # medium
            (4096, 4096, 8192, False),  # large
            (0, 128, 256, False),  # empty (M=0)
            (2048, 256, 512, True),  # cudagraph
        ]
    )
    def test_gemm(
        self,
        M: int,
        K: int,
        N: int,
        CudaGraph: bool,
    ) -> None:
        x = (
            torch.randn(
                size=(M, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.1
        )
        w = (
            torch.randn(
                size=(N, K),
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.01
        )

        # Standard i4 weight format.
        wq, w_scale, w_zp = int4_row_quantize(w, 128)
        wq = pack_int4(wq).contiguous().to(device=self.device)
        w_scale = w_scale.contiguous().to(device=self.device)
        w_zp = w_zp.contiguous().to(device=self.device)

        # Preshuffled i4 weight format.
        wq_shuffled, (w_scale_group, w_scale_row) = quantize_int4_preshuffle(w, 128)

        if CudaGraph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                xq, x_scale = quantize_fp8_row(x)
                zq = torch.ops.mslk.f8i4bf16_rowwise(xq, wq, x_scale, w_scale, w_zp)
                zq_shuffled = torch.ops.mslk.f8i4bf16_shuffled(
                    xq, wq_shuffled, x_scale, w_scale_row, w_scale_group
                )
            g.replay()
        else:
            xq, x_scale = quantize_fp8_row(x)
            zq = torch.ops.mslk.f8i4bf16_rowwise(xq, wq, x_scale, w_scale, w_zp)
            zq_shuffled = torch.ops.mslk.f8i4bf16_shuffled(
                xq, wq_shuffled, x_scale, w_scale_row, w_scale_group
            )

        zq_ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(zq, zq_ref, atol=8.0e-2, rtol=8.0e-2)
        torch.testing.assert_close(zq_shuffled, zq_ref, atol=8.0e-2, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 256, 1024, 512, False),  # small
            (4, 2048, 1024, 512, False),  # medium
            (16, 3584, 6144, 3584, False),  # large
            (64, 3584, 6144, 3584, False),  # large G
            (1, 0, 1024, 512, False),  # empty (M=0)
            (4, 2048, 1024, 512, True),  # cudagraph
        ]
    )
    def test_shuffled_grouped_gemm(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        use_cudagraph: bool,
    ) -> None:
        if M > 0:
            ms = (
                torch.randint(
                    1,
                    (M // 64) + 1,
                    (G,),
                    dtype=torch.int,
                )
                * 64
            )
        else:
            ms = torch.zeros((G,), dtype=torch.int)

        M_sizes = ms.to(device=self.device, dtype=torch.int64)
        ns = [N] * G
        ks = [K] * G

        x_group = []
        w_group = []
        xq_group = []
        x_scale_group = []
        w_fp8_group = []
        fp8_group_scales = []
        fp8_row_scales = []

        for _, (m, n, k) in enumerate(zip(ms, ns, ks)):
            x = torch.rand(
                size=(m, k),
                dtype=torch.bfloat16,
                device=self.device,
            )
            w = torch.rand(
                size=(n, k),
                dtype=torch.bfloat16,
                device=self.device,
            )

            xq, x_scale = quantize_fp8_row(x)
            w_fp8, (fp8_group_scale, fp8_row_scale) = quantize_int4_preshuffle(w)

            x_group.append(x)
            w_group.append(w)
            xq_group.append(xq)
            x_scale_group.append(x_scale)
            w_fp8_group.append(w_fp8)
            fp8_group_scales.append(fp8_group_scale)
            fp8_row_scales.append(fp8_row_scale)

        # Only stacked API currently available for preshuffled grouped gemm.
        x_group = torch.cat(x_group, dim=0).contiguous()
        w_group = torch.stack(w_group, dim=0).contiguous()
        xq_group = torch.cat(xq_group, dim=0).contiguous()
        x_scale_group = torch.cat(x_scale_group, dim=0).contiguous()
        w_fp8_group = torch.stack(w_fp8_group, dim=0).contiguous()
        fp8_group_scales = torch.stack(fp8_group_scales, dim=0).contiguous()
        fp8_row_scales = torch.stack(fp8_row_scales, dim=0).contiguous()

        fp8_op = torch.ops.mslk.f8i4bf16_shuffled_grouped
        fp8_args = [
            xq_group,
            w_fp8_group,
            x_scale_group,
            fp8_row_scales,
            fp8_group_scales,
            M_sizes,
        ]

        if use_cudagraph:
            # warmup
            fp8_op(*fp8_args)
            # With cudagraph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_fp8_group = fp8_op(*fp8_args)
            g.replay()
        else:
            y_fp8_group = fp8_op(*fp8_args)

        # Massage output into proper format.
        y_fp8_group = torch.split(y_fp8_group, tuple(ms.tolist()), dim=0)

        # BF16 loopover gemm reference
        # unstack input to make it compatible with loopover.
        x_group = torch.split(x_group, tuple(ms.tolist()), dim=0)
        y_group_ref = []
        for i in range(len(x_group)):
            y = torch.matmul(x_group[i], w_group[i].t())
            y_group_ref.append(y)

        # Assert FP8 outputs
        for i in range(len(y_group_ref)):
            torch.testing.assert_close(
                y_fp8_group[i], y_group_ref[i], atol=8.0e-2, rtol=2.0e-1
            )


@skipUnlessGfxArch("gfx942", "gfx950")
@skipUnlessCudaCapability(9)
class BF16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    def generate_random_splits(G: int, M: int, min_group_size: int = 1) -> torch.Tensor:
        device = torch.accelerator.current_accelerator()
        if M <= 0:
            return torch.zeros((G,), dtype=torch.int32, device=device)

        if min_group_size <= 1:
            m_cumsums = torch.sort(
                torch.randint(
                    0,
                    M,
                    (G + 1,),
                    dtype=torch.int32,
                    device=device,
                )
            ).values
            m_cumsums[0], m_cumsums[-1] = 0, M
            m_sizes = m_cumsums[1:] - m_cumsums[:-1]
            return m_sizes

        # Constrained splits: every non-empty group must have at least
        # `min_group_size` rows (the contract enforced by the ROCm grad/wgrad
        # Triton kernels). We quantize M into blocks of `min_group_size`,
        # randomly assign those blocks across groups (groups that receive no
        # block stay empty, which is allowed), then add the leftover remainder
        # to the first non-empty group so the sizes still sum to exactly M.
        num_blocks = M // min_group_size
        remainder = M - num_blocks * min_group_size
        block_counts = torch.zeros(G, dtype=torch.int64, device=device)
        if num_blocks > 0:
            idx = torch.randint(0, G, (num_blocks,), device=device)
            block_counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
        m_sizes = block_counts * min_group_size
        if remainder > 0:
            nz = torch.nonzero(m_sizes, as_tuple=False)
            first = int(nz[0].item()) if nz.numel() > 0 else 0
            m_sizes[first] += remainder
        return m_sizes.to(torch.int32)

    @parameterized.expand(
        [
            (*case, dtype)
            for dtype in [torch.bfloat16, torch.float16]
            for case in [
                (1, 257, 256, 128, False),  # small G
                (2, 257, 256, 128, False),  # small
                (16, 2049, 2048, 1024, False),  # large
                (64, 2049, 2048, 1024, False),  # large G
                (2, 0, 256, 128, False),  # empty (M=0)
                (16, 2049, 2048, 1024, True),  # output_accum
            ]
        ]
    )
    def test_grouped_gemm_wgrad(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        output_accum: bool,
        dtype: torch.dtype,
    ) -> None:
        torch.manual_seed(hash((G, M, N, K)))
        # Inputs
        dy_bf16 = torch.randn(
            (M, N), dtype=dtype, device=torch.accelerator.current_accelerator()
        )
        x_bf16 = torch.randn(
            (M, K), dtype=dtype, device=torch.accelerator.current_accelerator()
        )

        # ROCm wgrad kernel requires every non-empty group to have >= 8 rows.
        m_sizes = BF16Tests.generate_random_splits(G, M, min_group_size=8)

        # Test
        if output_accum:
            wgrad_accum = torch.randn(
                (G, N, K),
                dtype=torch.float32,
                device=torch.accelerator.current_accelerator(),
            )
        else:
            wgrad_accum = None

        sm_margin = 0
        num_sms = (
            torch.cuda.get_device_properties("cuda").multi_processor_count - sm_margin
        )

        test_wgrad = torch.ops.mslk.bf16bf16bf16_grouped_wgrad(
            dy_bf16,
            x_bf16,
            m_sizes.to(torch.int64),
            output=wgrad_accum.clone() if output_accum else None,
            output_accum=output_accum,
            num_sms=num_sms,
        )

        if output_accum:
            assert test_wgrad.dtype == torch.float32

        # Reference
        dy_fp32 = dy_bf16.to(torch.float32)
        x_fp32 = x_bf16.to(torch.float32)
        ref_wgrad = torch.zeros(
            (G, N, K),
            dtype=torch.float32,
            device=torch.accelerator.current_accelerator(),
        )

        # Track which groups have non-zero size for comparison
        non_zero_groups = []
        m_start = 0
        for g, m_size in enumerate(m_sizes.tolist()):
            if m_size > 0:
                # Actual slice - compute matrix multiplication
                ref_wgrad[g, :, :] = (
                    dy_fp32[m_start : m_start + m_size, :].T
                    @ x_fp32[m_start : m_start + m_size, :]
                )
                non_zero_groups.append(g)
            m_start += m_size

        if output_accum:
            assert wgrad_accum is not None
            ref_wgrad += wgrad_accum

        ref_wgrad = ref_wgrad.to(test_wgrad.dtype)

        # Float16 is slightly less accurate.
        atol = 1e-4 if dtype == torch.bfloat16 else 1e-3
        # Compare groups with non-zero m_size
        if non_zero_groups:
            if test_wgrad.dtype == torch.float32:
                torch.testing.assert_close(
                    test_wgrad[non_zero_groups],
                    ref_wgrad[non_zero_groups],
                    atol=atol,
                    rtol=1e-3,
                )
            else:
                torch.testing.assert_close(
                    test_wgrad[non_zero_groups],
                    ref_wgrad[non_zero_groups],
                    atol=atol,
                    rtol=1e-2,
                )

    @parameterized.expand(
        [
            (*case, dtype)
            for dtype in [torch.bfloat16, torch.float16]
            for case in [
                (1, 257, 256, 128),  # small G
                (2, 257, 256, 128),  # small
                (16, 2049, 2048, 1024),  # large
                (64, 2049, 2048, 1024),  # large G
                (2, 0, 256, 128),  # empty (M=0)
            ]
        ]
    )
    def test_grouped_gemm_dgrad(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        dtype: torch.dtype,
    ) -> None:
        torch.manual_seed(hash((G, M, N, K)))

        # Inputs
        dy_half = torch.randn(
            (M, N), dtype=dtype, device=torch.accelerator.current_accelerator()
        )
        w_half = torch.randn(
            (G, N, K),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        m_sizes = BF16Tests.generate_random_splits(G, M, min_group_size=8)

        sm_margin = 0
        num_sms = (
            torch.cuda.get_device_properties("cuda").multi_processor_count - sm_margin
        )

        y_half = torch.ops.mslk.bf16bf16bf16_grouped_grad(
            dy_half,
            w_half.permute(0, 2, 1),
            m_sizes.to(torch.int64),
            num_sms=num_sms,
        )

        Y_preallocated = torch.empty(
            (M * K),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        y_half_preallocated = torch.ops.mslk.bf16bf16bf16_grouped_grad(
            dy_half,
            w_half.permute(0, 2, 1),
            m_sizes.to(torch.int64),
            Y_preallocated,
            num_sms=num_sms,
        )

        # Reference
        dy_fp32 = dy_half.to(torch.float32)
        w_fp32 = w_half.to(torch.float32)

        ref_y_fp32 = torch.empty(
            (M, K), dtype=torch.float32, device=torch.accelerator.current_accelerator()
        )
        m_start = 0
        for g, m_size in enumerate(m_sizes.tolist()):
            ref_y_fp32[m_start : m_start + m_size, :] = dy_fp32[
                m_start : m_start + m_size, :
            ] @ w_fp32[g, :, :].view(N, K)
            m_start += m_size
        ref_y_half = ref_y_fp32.to(dtype)

        torch.testing.assert_close(y_half, ref_y_half, atol=1e-3, rtol=1.6e-2)
        torch.testing.assert_close(
            y_half_preallocated, ref_y_half, atol=1e-3, rtol=1.6e-2
        )

    @skipUnlessRocm()
    @parameterized.expand(
        [
            ([1, 0, 3, 2, 7, 5, 6, 4], 256, 128),  # groups smaller than a tile
            ([0, 1, 0, 9, 1, 33, 7], 512, 2048),
            ([5], 2880, 5760),
            ([300, 0, 129, 64], 1024, 2080),  # K not a multiple of the K tiles
        ]
    )
    def test_grouped_gemm_dgrad_any_group_size_in_cuda_graph(
        self, sizes: list[int], N: int, K: int
    ) -> None:
        torch.manual_seed(hash((tuple(sizes), N, K)))
        G, M = len(sizes), sum(sizes)
        m_sizes = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
        w = torch.randn((G, K, N), dtype=torch.bfloat16, device=self.device)
        out = torch.full(
            (M * N,), float("nan"), dtype=torch.bfloat16, device=self.device
        )

        def run() -> torch.Tensor:
            return torch.ops.mslk.bf16bf16bf16_grouped_grad(
                x, w.permute(0, 2, 1), m_sizes, out
            )

        run()  # autotune and compile before capturing
        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        graph.replay()

        expected = torch.empty((M, N), dtype=torch.float32, device=self.device)
        start = 0
        for g, size in enumerate(sizes):
            # The op's W[g] is w[g].T, so X[g] @ W[g].T is X[g] @ w[g].
            expected[start : start + size] = (
                x[start : start + size].float() @ w[g].float()
            )
            start += size
        torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)

    @skipUnlessRocm()
    @parameterized.expand(
        [
            (*shape, backend)
            for shape in (
                (4, 512, 256, 1),  # one row
                (8, 1024, 2048, 37),  # groups smaller than a tile
                (16, 2880, 2880, 300),  # K == N: aiter cannot take it
                (32, 7168, 4096, 100),  # in the tuning table, routed to MSLK
                *_BF16_GROUPED_GRAD_AITER_SHAPES,
            )
            for backend in ("default", "mslk", "aiter")
        ]
    )
    def test_grouped_gemm_dgrad_backends(
        self, G: int, N: int, K: int, M: int, backend: str
    ) -> None:
        op, routing = BF16_GROUPED_GRAD_OP, BF16_GROUPED_GRAD_ROUTING
        if backend == "aiter" and not is_aiter_enabled(op):
            self.skipTest("requires the pinned aiter, enabled for the op")
        torch.manual_seed(hash((G, N, K, M)))
        m_sizes = _uneven_m_sizes(G, M, self.device)
        x = torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
        # The forward weight [G, K, N]; the op takes its [G, N, K] view.
        w = torch.randn((G, K, N), dtype=torch.bfloat16, device=self.device)
        out = torch.full(
            (M * N,), float("nan"), dtype=torch.bfloat16, device=self.device
        )
        # A reduced num_sms on aiter becomes gmm's grid_dim.
        num_sms = 64 if backend == "aiter" else None
        args = (x, w.permute(0, 2, 1), m_sizes, out, num_sms)

        with (
            force_backend(op, backend)
            if backend != "default"
            else contextlib.nullcontext()
        ):
            served_by = routing.backend_for(*args)
            # aiter warns when num_sms overrides its own grid.
            with (
                self.assertWarnsRegex(UserWarning, "grid dim with 64")
                if served_by == "aiter" and num_sms is not None
                else contextlib.nullcontext()
            ):
                actual = torch.ops.mslk.bf16bf16bf16_grouped_grad(*args)

        self.assertEqual(actual.data_ptr(), out.data_ptr())
        expected = _grouped_reference(x, w, m_sizes)
        torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)
        if backend != "default":
            # aiter cannot take K == N; such calls go to MSLK's kernel.
            self.assertEqual(served_by, "mslk" if K == N else backend)
        elif (
            (G, N, K, M) in _BF16_GROUPED_GRAD_AITER_SHAPES
            and is_aiter_enabled(op)
            and _table_covers_device(routing)
        ):
            self.assertEqual(
                served_by,
                "aiter",
                "the tuning table no longer routes this shape to aiter; replace "
                "it in _BF16_GROUPED_GRAD_AITER_SHAPES with one it does",
            )

    @parameterized.expand(
        [
            (*case, dtype)
            for dtype in [torch.bfloat16, torch.float16]
            for case in [
                (1, 257, 256, 128),  # small G
                (2, 257, 256, 128),  # small
                (16, 2049, 2048, 1024),  # large
                (64, 2049, 2048, 1024),  # large G
                (2, 0, 256, 128),  # empty (M=0)
            ]
        ]
    )
    @skipUnlessCuda()
    def test_grouped_gemm_fprop(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
        dtype: torch.dtype,
    ) -> None:
        torch.manual_seed(hash((G, M, N, K)))

        # Inputs
        x_half = torch.randn(
            (M, K), dtype=dtype, device=torch.accelerator.current_accelerator()
        )
        w_half = torch.randn(
            (G, N, K),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        m_sizes = BF16Tests.generate_random_splits(G, M)

        sm_margin = 0
        num_sms = (
            torch.cuda.get_device_properties("cuda").multi_processor_count - sm_margin
        )

        y_half = torch.ops.mslk.bf16bf16bf16_grouped_stacked(
            x_half, w_half, m_sizes.to(torch.int64), num_sms=num_sms
        )

        Y_preallocated = torch.empty(
            (M * N),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        y_half_Y_preallocated = torch.ops.mslk.bf16bf16bf16_grouped_stacked(
            x_half, w_half, m_sizes.to(torch.int64), Y_preallocated, num_sms=num_sms
        )

        # Reference
        x_fp32 = x_half.to(torch.float32)
        w_fp32 = w_half.to(torch.float32)

        ref_y_fp32 = torch.empty(
            (M, N), dtype=torch.float32, device=torch.accelerator.current_accelerator()
        )
        m_start = 0
        for g, m_size in enumerate(m_sizes.tolist()):
            ref_y_fp32[m_start : m_start + m_size, :] = (
                x_fp32[m_start : m_start + m_size, :] @ w_fp32[g, :, :].view(N, K).T
            )
            m_start += m_size
        ref_y_half = ref_y_fp32.to(dtype)

        torch.testing.assert_close(y_half, ref_y_half, atol=1e-3, rtol=1.6e-2)
        torch.testing.assert_close(
            y_half_Y_preallocated, ref_y_half, atol=1e-3, rtol=1.6e-2
        )

    @parameterized.expand(
        [
            (*case, dtype)
            for dtype in [torch.bfloat16, torch.float16]
            for case in [
                (256, 128, False, True),  # small, all experts zero
                (2048, 1024, False, False),  # large, some experts zero
                (2048, 1024, True, False),  # output_accum
            ]
        ]
    )
    @skipUnlessCuda()
    def test_grouped_gemm_wgrad_zero_token_experts(
        self,
        N: int,
        K: int,
        output_accum: bool,
        all_zero: bool,
        dtype: torch.dtype,
    ) -> None:
        """Test wgrad produces zeros (not NaN) for experts with zero tokens.

        Covers two cases:
        - all_zero=True:  total_M == 0, all experts receive zero tokens.
        - all_zero=False: total_M > 0, some experts receive tokens, others don't.
        """
        G = 8
        if all_zero:
            M = 0
            m_sizes = torch.zeros(
                G, dtype=torch.int32, device=torch.accelerator.current_accelerator()
            )
            zero_experts = list(range(G))
        else:
            M = 100
            m_sizes = torch.zeros(
                G, dtype=torch.int32, device=torch.accelerator.current_accelerator()
            )
            # Experts 0, 3, 5 get tokens; others get zero
            m_sizes[0] = 40
            m_sizes[3] = 30
            m_sizes[5] = 30
            zero_experts = [1, 2, 4, 6, 7]

        torch.manual_seed(hash((G, M, N, K)))
        dy_bf16 = torch.randn(
            (M, N), dtype=dtype, device=torch.accelerator.current_accelerator()
        )
        x_bf16 = torch.randn(
            (M, K), dtype=dtype, device=torch.accelerator.current_accelerator()
        )

        if output_accum:
            wgrad_accum = torch.randn(
                (G, N, K),
                dtype=torch.float32,
                device=torch.accelerator.current_accelerator(),
            )
        else:
            wgrad_accum = None

        sm_margin = 0
        num_sms = (
            torch.cuda.get_device_properties("cuda").multi_processor_count - sm_margin
        )

        # Poison the CUDA caching allocator by running the same kernel with all
        # experts having tokens, producing a non-zero output buffer of exactly
        # G*N*K elements. When freed, the caching allocator will reuse this
        # dirty block for the next at::empty(G*N*K, ...) call inside the kernel.
        # Zero-token experts then retain stale non-zero values.
        warmup_M = G * 10
        warmup_dy = torch.randn(
            (warmup_M, N),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        warmup_x = torch.randn(
            (warmup_M, K),
            dtype=dtype,
            device=torch.accelerator.current_accelerator(),
        )
        warmup_m_sizes = torch.full(
            (G,), 10, dtype=torch.int64, device=torch.accelerator.current_accelerator()
        )
        warmup_result = torch.ops.mslk.bf16bf16bf16_grouped_wgrad(
            warmup_dy,
            warmup_x,
            warmup_m_sizes,
            output_accum=False,
            num_sms=num_sms,
        )
        assert warmup_result.abs().sum() > 0, "Warmup should produce non-zero output"
        del warmup_result, warmup_dy, warmup_x, warmup_m_sizes

        test_wgrad = torch.ops.mslk.bf16bf16bf16_grouped_wgrad(
            dy_bf16,
            x_bf16,
            m_sizes.to(torch.int64),
            output=wgrad_accum.clone() if output_accum else None,
            output_accum=output_accum,
            num_sms=num_sms,
        )

        self.assertFalse(
            torch.isnan(test_wgrad).any().item(),
            f"NaN found in wgrad (all_zero={all_zero})",
        )

        for idx in zero_experts:
            if output_accum:
                expected = wgrad_accum[idx].to(test_wgrad.dtype)
            else:
                expected = torch.zeros(
                    (N, K),
                    dtype=test_wgrad.dtype,
                    device=torch.accelerator.current_accelerator(),
                )
            torch.testing.assert_close(
                test_wgrad[idx],
                expected,
                atol=1e-4,
                rtol=1e-3,
                msg=f"Expert {idx} (zero tokens, all_zero={all_zero}) has unexpected gradient values",
            )


@skipUnlessCuda()
@skipUnlessCudaCapability(10)
class NVFP4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 256, 2048),  # small
            (250, 512, 2048),  # medium
            (250, 1024, 3584),  # large
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        a_global_scale = global_scale_nvfp4(A)
        b_global_scale = global_scale_nvfp4(B)
        aq, a_scale = triton_quantize_nvfp4(A, a_global_scale)
        bq, b_scale = triton_quantize_nvfp4(B, b_global_scale)
        global_scale = torch.reciprocal(a_global_scale * b_global_scale)

        out_nvfp4 = torch.ops.mslk.f4f4bf16(
            aq, bq, a_scale, b_scale, None, global_scale
        )
        out_bf16 = A @ B.t()

        torch.testing.assert_close(out_nvfp4, out_bf16, atol=5.0e-2, rtol=5.0e-2)

    # NVFP4 grouped GEMM is CUDA-only (TCGen5-swizzled layout + CUTLASS kernel).
    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
        ]
    )
    def test_grouped_gemm_2d_3d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for _ in range(G)
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        offsets = torch.arange(M, G * (M + 1), M, dtype=torch.int32, device=self.device)

        X = torch.cat(XS, dim=0)
        W = torch.stack(WS, dim=0)
        m_sizes = torch.full((G,), M, dtype=torch.int64, device=self.device)
        w_m_sizes = torch.full((G,), N, dtype=torch.int64, device=self.device)
        x_global_scale, _ = calculate_group_max(X, m_sizes)
        w_cat = W.reshape(G * N, K)
        w_global_scale, _ = calculate_group_max(w_cat, w_m_sizes)
        xq, x_scale = nvfp4_quantize_stacked(m_sizes, X, x_global_scale)
        wq, w_scale_2d = nvfp4_quantize_stacked(w_m_sizes, w_cat, w_global_scale)
        wq = wq.view(G, N, K // 2)
        padded_N = triton.cdiv(N, 128) * 128
        w_scale = w_scale_2d[: G * padded_N].view(G, padded_N, -1)
        global_scale = torch.reciprocal(x_global_scale * w_global_scale)

        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets, out_dtype=torch.bfloat16
        )
        out_nvfp4 = torch.ops.mslk.f4f4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets, None, global_scale
        )
        self.assertTrue(out_nvfp4.isfinite().all(), "output contains non-finite values")

        torch.testing.assert_close(out_nvfp4, out_bf16, atol=5.0e-2, rtol=6.0e-2)

    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
            (64, 3500, 6144, 3584),  # large G
        ]
    )
    def test_grouped_gemm_2d_2d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for _ in range(G)
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        offsets = torch.arange(K, G * (K + 1), K, dtype=torch.int32, device=self.device)

        X = torch.cat(XS, dim=1)
        W = torch.cat(WS, dim=1)
        x_stacked = torch.cat(XS, dim=0)
        w_stacked = torch.cat(WS, dim=0)
        x_m_sizes = torch.full((G,), M, dtype=torch.int64, device=self.device)
        w_m_sizes = torch.full((G,), N, dtype=torch.int64, device=self.device)
        x_global_scale, _ = calculate_group_max(x_stacked, x_m_sizes)
        w_global_scale, _ = calculate_group_max(w_stacked, w_m_sizes)
        xq_stacked, x_scale_2d = nvfp4_quantize_stacked(
            x_m_sizes, x_stacked, x_global_scale
        )
        wq_stacked, w_scale_2d = nvfp4_quantize_stacked(
            w_m_sizes, w_stacked, w_global_scale
        )
        xq = xq_stacked.view(G, M, K // 2).transpose(0, 1).reshape(M, G * K // 2)
        wq = wq_stacked.view(G, N, K // 2).transpose(0, 1).reshape(N, G * K // 2)
        padded_M = triton.cdiv(M, 128) * 128
        padded_N = triton.cdiv(N, 128) * 128
        x_scale = x_scale_2d[: G * padded_M].view(G, padded_M, -1)
        w_scale = w_scale_2d[: G * padded_N].view(G, padded_N, -1)
        global_scale = torch.reciprocal(x_global_scale * w_global_scale)

        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets, out_dtype=torch.bfloat16
        )
        out_nvfp4 = torch.ops.mslk.f4f4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets, None, global_scale
        )
        self.assertTrue(out_nvfp4.isfinite().all(), "output contains non-finite values")

        torch.testing.assert_close(out_nvfp4, out_bf16, atol=5.0e-2, rtol=6.0e-2)

    @skipUnlessCudaVersion(13)
    @skipUnlessCudaCapability(10, minor_min=3)
    def test_ultra_grouped_gemm_2d_3d(self) -> None:
        G = 2
        N = 512
        K = 1024
        m_sizes_list = [128, 256]
        m_sizes = torch.tensor(m_sizes_list, dtype=torch.int64, device=self.device)
        offsets = torch.cumsum(m_sizes, dim=0).to(torch.int32)

        M = sum(m_sizes_list)
        X = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        w_cat = W.reshape(G * N, K).contiguous()
        w_m_sizes = torch.full((G,), N, dtype=torch.int64, device=self.device)
        w_global_scale, _ = calculate_group_max(w_cat, w_m_sizes)
        wq, w_scale_2d = nvfp4_quantize_stacked(
            w_m_sizes,
            w_cat,
            w_global_scale,
        )
        wq = wq.view(G, N, K // 2)
        padded_N = triton.cdiv(N, 128) * 128
        w_scale = w_scale_2d[: G * padded_N].view(G, padded_N, -1)
        w_global_scale_inv = torch.reciprocal(w_global_scale)

        xq, x_scale, x_token_scale_inv = nvfp4_quantize_stacked_with_token_scale(
            m_sizes,
            X,
        )

        out_nvfp4 = torch.ops.mslk.f4f4bf16_ultra_grouped_mm(
            xq,
            wq.transpose(-2, -1),
            x_scale,
            w_scale,
            offsets,
            x_token_scale_inv,
            w_global_scale_inv,
        )
        self.assertTrue(out_nvfp4.isfinite().all(), "output contains non-finite values")

        refs = []
        start = 0
        for group_idx, m_size in enumerate(m_sizes_list):
            end = start + m_size
            refs.append(X[start:end] @ W[group_idx].t())
            start = end
        out_bf16 = torch.cat(refs, dim=0).to(torch.bfloat16)

        torch.testing.assert_close(out_nvfp4, out_bf16, atol=5.0e-2, rtol=6.0e-2)

    @skipUnlessCudaVersion(13)
    @skipUnlessCudaCapability(10, minor_min=3)
    def test_ultra_grouped_gemm_meta(self) -> None:
        G = 2
        M = 384
        N = 512
        K = 1024
        xq = torch.empty((M, K // 2), dtype=torch.float4_e2m1fn_x2, device="meta")
        wq = torch.empty((G, K // 2, N), dtype=torch.float4_e2m1fn_x2, device="meta")
        x_scale = torch.empty(
            (M + G * 127, K // 16), dtype=torch.float8_e4m3fn, device="meta"
        )
        w_scale = torch.empty((G, N, K // 16), dtype=torch.float8_e4m3fn, device="meta")
        offsets = torch.empty((G,), dtype=torch.int32, device="meta")
        x_global_scale = torch.empty((M,), dtype=torch.float32, device="meta")
        w_global_scale = torch.empty((G,), dtype=torch.float32, device="meta")

        out = torch.ops.mslk.f4f4bf16_ultra_grouped_mm(
            xq,
            wq,
            x_scale,
            w_scale,
            offsets,
            x_global_scale,
            w_global_scale,
        )

        self.assertEqual(out.shape, (M, N))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.device.type, "meta")


# Shapes that f4f4bf16's tuning table routes to aiter on gfx950, so that the
# op's tests cover aiter's kernel as well as MSLK's.
_F4F4BF16_AITER_SHAPES: tuple[tuple[int, int, int], ...] = (
    (1, 7168, 2048),
    (33, 3072, 1536),
)


@skipUnlessGfxArch("gfx950", "gfx1250")
@skipUnlessCudaCapability(10)
class MXFP4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (*shape, backend)
            for shape in (
                (1, 256, 2048),  # small
                (250, 512, 2048),  # medium
                (250, 1024, 3584),  # large
                (4096, 1024, 2048),  # large M
                # K not a multiple of the kernels' K tiles (128/256): the K tail
                # must be masked rather than read past the end of each row.
                (33, 160, 192),
                (100, 1024, 2080),
                *_F4F4BF16_AITER_SHAPES,
                (1000, 7168, 2048),  # in the tuning table, routed to MSLK
            )
            # "default" uses the op's routing on ROCm, which sends the shapes in
            # its tuning table to aiter or MSLK's kernel; "mslk" forces MSLK's
            # kernel, the fallback, on every shape.
            for backend in ("default", "mslk")
        ]
    )
    def test_gemm(self, M: int, N: int, K: int, backend: str) -> None:
        # On ROCm the reference is the product of the dequantized inputs, which
        # the kernels match up to summation order and BF16 rounding, so the
        # tolerance is tight; unit-scale inputs keep outputs far above atol at
        # every K, so a wrong or partial result fails.
        rocm = torch.version.hip is not None
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device)
        if not rocm:
            A, B = A * 0.1, B * 0.01

        aq, a_scale = triton_quantize_mx4_unpack(A)
        bq, b_scale = triton_quantize_mx4_unpack(B)

        with (
            force_backend(F4F4BF16_OP, backend)
            if backend != "default"
            else contextlib.nullcontext()
        ):
            out_mxfp4 = torch.ops.mslk.f4f4bf16(aq, bq, a_scale, b_scale)

        if rocm:
            ref = dequantize_mx4_unswizzled(aq, a_scale) @ (
                dequantize_mx4_unswizzled(bq, b_scale).T
            )
            torch.testing.assert_close(out_mxfp4.float(), ref, atol=1e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(out_mxfp4, A @ B.t(), atol=8.0e-2, rtol=8.0e-2)
        if (
            backend == "default"
            and (M, N, K) in _F4F4BF16_AITER_SHAPES
            and torch.version.hip is not None
            and gfx_arch_in(["gfx950"])
            and is_aiter_enabled(F4F4BF16_OP)
        ):
            self.assertEqual(
                F4F4BF16_ROUTING.backend_for(aq, bq, a_scale, b_scale),
                "aiter",
                "the tuning table no longer routes this shape to aiter; replace "
                "it in _F4F4BF16_AITER_SHAPES with one it does",
            )

    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
            (64, 3500, 6144, 3584),  # large G
        ]
    )
    def test_grouped_gemm_2d_3d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for _ in range(G)
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        offsets = torch.arange(M, G * (M + 1), M, dtype=torch.int32, device=self.device)

        wqs = []
        xqs = []
        w_scales = []
        x_scales = []

        for x, w in zip(XS, WS):
            xq, x_scale = triton_quantize_mx4_unpack(x)
            wq, w_scale = triton_quantize_mx4_unpack(w)

            xqs.append(xq)
            wqs.append(wq)
            x_scales.append(x_scale)
            w_scales.append(w_scale)

        xq = torch.cat(xqs, dim=0).view(torch.float4_e2m1fn_x2)
        wq = torch.stack(wqs, dim=0).view(torch.float4_e2m1fn_x2)
        x_scale = torch.stack(x_scales, dim=0).view(torch.float8_e8m0fnu)
        w_scale = torch.stack(w_scales, dim=0).view(torch.float8_e8m0fnu)

        X = torch.cat(XS, dim=0)
        W = torch.stack(WS, dim=0)

        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets, out_dtype=torch.bfloat16
        )
        out_mxfp4 = torch.ops.mslk.f4f4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets
        )
        self.assertTrue(out_mxfp4.isfinite().all(), "output contains non-finite values")

        torch.testing.assert_close(out_mxfp4, out_bf16, atol=8.0e-2, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
            (3, None, 512, 2048),  # uneven: m_sizes_list=[64, 232, 600]
        ]
    )
    def test_grouped_stacked_gemm(
        self,
        G: int,
        M,  # int for even case, None for uneven case
        N: int,
        K: int,
    ) -> None:
        """f4f4bf16_grouped_stacked uses per-expert M sizes, not offsets."""
        if M is None:
            m_sizes_list = [64, 232, 600]
            assert len(m_sizes_list) == G
        else:
            m_sizes_list = [M] * G

        XS = [
            torch.randn((m, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for m in m_sizes_list
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        M_sizes = torch.tensor(m_sizes_list, dtype=torch.int64, device=self.device)

        xqs, wqs, x_scales, w_scales = [], [], [], []
        for x, w in zip(XS, WS):
            xq, x_scale = triton_quantize_mx4_unpack(x)
            wq, w_scale = triton_quantize_mx4_unpack(w)
            xqs.append(xq)
            wqs.append(wq)
            x_scales.append(x_scale)
            w_scales.append(w_scale)

        xq = torch.cat(xqs, dim=0).view(torch.float4_e2m1fn_x2)
        wq = torch.stack(wqs, dim=0).view(torch.float4_e2m1fn_x2)
        x_scale = torch.cat(x_scales, dim=0).view(torch.float8_e8m0fnu)
        w_scale = torch.stack(w_scales, dim=0).view(torch.float8_e8m0fnu)

        X = torch.cat(XS, dim=0)
        W = torch.stack(WS, dim=0)
        offsets_for_ref = torch.cumsum(M_sizes, dim=0).to(torch.int32)
        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets_for_ref, out_dtype=torch.bfloat16
        )

        out_mxfp4 = torch.ops.mslk.f4f4bf16_grouped_stacked(
            xq, wq, x_scale, w_scale, M_sizes
        )
        self.assertTrue(out_mxfp4.isfinite().all(), "output contains non-finite values")
        torch.testing.assert_close(out_mxfp4, out_bf16, atol=8.0e-2, rtol=8.0e-2)

    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
        ]
    )
    @skipUnlessCuda()
    def test_grouped_gemm_2d_2d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for _ in range(G)
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        offsets = torch.arange(K, G * (K + 1), K, dtype=torch.int32, device=self.device)

        wqs = []
        xqs = []
        w_scales = []
        x_scales = []

        for x, w in zip(XS, WS):
            xq, x_scale = triton_quantize_mx4_unpack(x)
            wq, w_scale = triton_quantize_mx4_unpack(w)

            xqs.append(xq)
            wqs.append(wq)
            x_scales.append(x_scale)
            w_scales.append(w_scale)

        xq = torch.cat(xqs, dim=1).view(torch.float4_e2m1fn_x2)
        wq = torch.cat(wqs, dim=1).view(torch.float4_e2m1fn_x2)
        x_scale = torch.stack(x_scales, dim=0).view(torch.float8_e8m0fnu)
        w_scale = torch.stack(w_scales, dim=0).view(torch.float8_e8m0fnu)

        X = torch.cat(XS, dim=1)
        W = torch.cat(WS, dim=1)

        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets, out_dtype=torch.bfloat16
        )
        out_mxfp4 = torch.ops.mslk.f4f4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets
        )
        self.assertTrue(out_mxfp4.isfinite().all(), "output contains non-finite values")

        torch.testing.assert_close(out_mxfp4, out_bf16, atol=8.0e-2, rtol=8.0e-2)


@skipUnlessCuda()
@skipUnlessCudaCapability(10)
class MXFP4BlockSize16Tests(unittest.TestCase):
    """
    Tests for MXFP4_16 format: MXFP4 with 1x16 block size
    (16 elements per scale factor).
    This is a hybrid format using MXFP4's E8M0 scale factors with NVFP4's block size.
    """

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 256, 2048),  # small
            (250, 512, 2048),  # medium
            (250, 1024, 3584),  # large
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        # Use group_size=16 for MXFP4_16 (1x16 block size)
        aq, a_scale = triton_quantize_mx4_unpack(A, group_size=16)
        bq, b_scale = triton_quantize_mx4_unpack(B, group_size=16)

        # Call f4f4bf16 with mxfp4_block_size=16 for MXFP4_16 format
        out_mxfp4_16 = torch.ops.mslk.f4f4bf16(aq, bq, a_scale, b_scale, None, None, 16)
        out_bf16 = A @ B.t()

        torch.testing.assert_close(out_mxfp4_16, out_bf16, atol=8.0e-2, rtol=8.0e-2)

    def test_mxfp4_16_vs_mxfp4_32_block_size(self) -> None:
        """
        Test that MXFP4_16 has better accuracy than MXFP4_32 for data with
        fine-grained scale variations within 32-element blocks.

        This test uses values perfectly representable by MXFP4 format:
        - FP4 (E2M1) values: 0, 0.5, 1, 1.5, 2, 3, 4, 6
        - E8M0 scales: powers of 2

        Perfectly representable values = FP4_value × E8M0_scale:
        - High value: 6 × 1024 = 6144
        - Low value: 6 × 128 = 768

        With 16-element blocks (MXFP4_16):
        - Each group can use its own scale, so both values are exact.

        With 32-element blocks (MXFP4_32):
        - A single scale must cover both values, causing quantization error.
        """
        M, N, K = 1, 256, 512

        # Values perfectly representable by MXFP4: FP4_max(6) × E8M0_scale
        high_val = 6.0 * 1024  # 6144, needs scale=1024
        low_val = 6.0 * 128  # 768, needs scale=128

        # Create A matrix with alternating high/low magnitude 16-element groups
        A = torch.zeros((M, K), dtype=torch.bfloat16, device=self.device)
        for i in range(K // 32):
            A[:, i * 32 : i * 32 + 16] = high_val
            A[:, i * 32 + 16 : i * 32 + 32] = low_val

        # Create B matrix with inverse pattern
        B = torch.zeros((N, K), dtype=torch.bfloat16, device=self.device)
        for i in range(K // 32):
            B[:, i * 32 : i * 32 + 16] = low_val
            B[:, i * 32 + 16 : i * 32 + 32] = high_val

        # Compute bf16 reference
        out_bf16 = A @ B.t()

        # --- MXFP4_32 (block_size=32) ---
        # Single scale for 32 elements cannot represent both 6144 and 768 exactly
        aq_32, a_scale_32 = triton_quantize_mx4_unpack(A, group_size=32)
        bq_32, b_scale_32 = triton_quantize_mx4_unpack(B, group_size=32)
        out_mxfp4_32 = torch.ops.mslk.f4f4bf16(
            aq_32, bq_32, a_scale_32, b_scale_32, None, None, 32
        )

        # --- MXFP4_16 (block_size=16) ---
        # Each 16-element group uses its own scale, so values are exact
        aq_16, a_scale_16 = triton_quantize_mx4_unpack(A, group_size=16)
        bq_16, b_scale_16 = triton_quantize_mx4_unpack(B, group_size=16)
        out_mxfp4_16 = torch.ops.mslk.f4f4bf16(
            aq_16, bq_16, a_scale_16, b_scale_16, None, None, 16
        )

        # Calculate errors
        error_mxfp4_32 = (out_mxfp4_32 - out_bf16).abs().mean().item()
        error_mxfp4_16 = (out_mxfp4_16 - out_bf16).abs().mean().item()

        # MXFP4_16 should produce EXACT results (values are perfectly representable)
        self.assertTrue(
            torch.equal(out_mxfp4_16, out_bf16),
            "MXFP4_16 output should be exactly equal to bf16 baseline "
            "when using perfectly representable values",
        )

        # MXFP4_16 should have better accuracy (lower error) than MXFP4_32
        # MXFP4_32 should have significant error due to block size mismatch
        self.assertLess(
            error_mxfp4_16,
            error_mxfp4_32,
            f"MXFP4_16 error ({error_mxfp4_16:.6f}) should be less than "
            f"MXFP4_32 error ({error_mxfp4_32:.6f}) for data with "
            f"fine-grained scale variations within 32-element blocks",
        )

        # Verify outputs are finite
        self.assertTrue(
            out_mxfp4_32.isfinite().all(), "MXFP4_32 output contains non-finite values"
        )
        self.assertTrue(
            out_mxfp4_16.isfinite().all(), "MXFP4_16 output contains non-finite values"
        )

    def test_mxfp4_16_vs_nvfp4_scale_range(self) -> None:
        """
        Test that MXFP4_16 has better accuracy than NVFP4 (with global_scale=1.0)
        for data requiring scales beyond E4M3 range.

        This test uses values perfectly representable by MXFP4:
        - Value: 6 × 2048 = 12288 (FP4_max × E8M0_scale)

        NVFP4 max with global_scale=1.0:
        - Max = FP4_max × E4M3_max = 6 × 448 = 2688
        - Value 12288 > 2688, so NVFP4 will clip and lose precision.

        MXFP4_16 can represent 12288 exactly (scale=2048, FP4=6).
        """
        from mslk.quantize.triton.fp4_quantize import triton_quantize_nvfp4

        M, N, K = 1, 256, 512

        # Value perfectly representable by MXFP4: 6 × 2048 = 12288
        # This exceeds NVFP4 max of 6 × 448 = 2688
        val = 6.0 * 2048  # 12288

        A = torch.full((M, K), val, dtype=torch.bfloat16, device=self.device)
        B = torch.full((N, K), val, dtype=torch.bfloat16, device=self.device)

        # Compute bf16 reference
        out_bf16 = A @ B.t()

        # --- NVFP4 with global_scale=1.0 ---
        # Max representable = 6 × 448 × 1.0 = 2688
        # Value 12288 exceeds this, causing clipping/precision loss
        global_scale = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        aq_nvfp4, a_scale_nvfp4 = triton_quantize_nvfp4(A, global_scale)
        bq_nvfp4, b_scale_nvfp4 = triton_quantize_nvfp4(B, global_scale)
        out_nvfp4 = torch.ops.mslk.f4f4bf16(
            aq_nvfp4, bq_nvfp4, a_scale_nvfp4, b_scale_nvfp4, None, global_scale
        )

        # --- MXFP4_16 (block_size=16) ---
        # E8M0 scale=2048, FP4=6 → value=12288 exactly
        aq_16, a_scale_16 = triton_quantize_mx4_unpack(A, group_size=16)
        bq_16, b_scale_16 = triton_quantize_mx4_unpack(B, group_size=16)
        out_mxfp4_16 = torch.ops.mslk.f4f4bf16(
            aq_16, bq_16, a_scale_16, b_scale_16, None, None, 16
        )

        # Calculate errors
        error_nvfp4 = (out_nvfp4 - out_bf16).abs().mean().item()
        error_mxfp4_16 = (out_mxfp4_16 - out_bf16).abs().mean().item()

        # MXFP4_16 should produce EXACT results (values are perfectly representable)
        self.assertTrue(
            torch.equal(out_mxfp4_16, out_bf16),
            "MXFP4_16 output should be exactly equal to bf16 baseline "
            "when using perfectly representable values",
        )

        # MXFP4_16 should have better accuracy (lower error) than NVFP4
        # NVFP4 should have significant error due to clipping at 2688
        self.assertLess(
            error_mxfp4_16,
            error_nvfp4,
            f"MXFP4_16 error ({error_mxfp4_16:.6f}) should be less than "
            f"NVFP4 error ({error_nvfp4:.6f}) for value 12288 exceeding "
            f"NVFP4 max (6 × 448 = 2688) with global_scale=1.0",
        )

        # Verify outputs are finite
        self.assertTrue(
            out_nvfp4.isfinite().all(), "NVFP4 output contains non-finite values"
        )
        self.assertTrue(
            out_mxfp4_16.isfinite().all(), "MXFP4_16 output contains non-finite values"
        )


@skipUnlessGfxArch("gfx950", "gfx1250")
@skipUnlessCudaCapability(10)
class MX8MX4Tests(unittest.TestCase):
    """Tests for the mixed MX8 x MX4 GEMM kernel (mx8mx4bf16)."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 256, 2048),  # small
            (64, 512, 2048),  # medium
            (256, 1024, 4096),  # large
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        # Quantize A to MX8 with blocked scale layout
        a_scale_raw, aq = to_mxfp8(A)
        a_scale = _to_blocked(a_scale_raw.view(torch.int8).reshape(M, -1)).view(
            torch.uint8
        )

        # Quantize B to MX4
        bq, b_scale = triton_quantize_mx4_unpack(B)
        bq = bq.view(torch.float4_e2m1fn_x2)

        out_mx8mx4 = torch.ops.mslk.mx8mx4bf16(aq, bq, a_scale, b_scale)
        out_bf16 = A @ B.t()

        # No NaN or Inf
        self.assertFalse(out_mx8mx4.isnan().any().item(), "Output contains NaN")
        self.assertFalse(out_mx8mx4.isinf().any().item(), "Output contains Inf")

        # Mixed MX8xMX4 has higher tolerance than MX4xMX4 due to mixed precision
        torch.testing.assert_close(out_mx8mx4, out_bf16, atol=1.0e-1, rtol=1.0e-1)

    @parameterized.expand(
        [
            (1, 256, 256, 2048),  # small
            (4, 500, 1024, 2048),  # medium
            (16, 3500, 6144, 3584),  # large
            (64, 3500, 6144, 3584),  # large G
        ]
    )
    def test_mx8mx4_grouped_gemm_2d_3d(
        self,
        G: int,
        M: int,
        N: int,
        K: int,
    ) -> None:
        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for _ in range(G)
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]
        offsets = torch.arange(
            M,
            G * M + 1,
            M,
            dtype=torch.int32,
            device=self.device,
        )

        xqs = []
        x_scales = []
        wqs = []
        w_scales = []
        for x, w in zip(XS, WS):
            x_scale, xq = to_mxfp8(x)
            x_scale = _to_blocked(
                x_scale.view(torch.int8).reshape(x.shape[0], -1)
            ).view(torch.uint8)
            wq, w_scale = triton_quantize_mx4_unpack(w)

            xqs.append(xq)
            x_scales.append(x_scale)
            wqs.append(wq.view(torch.float4_e2m1fn_x2))
            w_scales.append(w_scale)

        xq = torch.cat(xqs, dim=0).contiguous()
        x_scale = torch.cat(x_scales, dim=0).contiguous().reshape(-1, K // 32)
        wq = torch.stack(wqs, dim=0).contiguous()
        w_scale = torch.stack(w_scales, dim=0).contiguous()

        X = torch.cat(XS, dim=0)
        W = torch.stack(WS, dim=0)

        out_bf16 = torch._grouped_mm(
            X, W.transpose(-2, -1), offs=offsets, out_dtype=torch.bfloat16
        )
        out_mx8mx4 = torch.ops.mslk.mx8mx4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets
        )
        self.assertTrue(out_mx8mx4.isfinite().all(), "output has non-finite values")

        torch.testing.assert_close(out_mx8mx4, out_bf16, atol=6.0e-2, rtol=6.0e-2)

    def test_mx8mx4_grouped_gemm_2d_3d_empty_groups(self) -> None:
        G = 8
        N = 1024
        K = 2048
        m_sizes_list = [0, 1, 4, 0, 32, 0, 8, 16]
        offsets = torch.tensor(
            m_sizes_list, dtype=torch.int32, device=self.device
        ).cumsum(0, dtype=torch.int32)

        XS = [
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
            for M in m_sizes_list
        ]
        WS = [
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01
            for _ in range(G)
        ]

        xqs = []
        x_scales = []
        wqs = []
        w_scales = []
        refs = []
        for x, w in zip(XS, WS):
            if x.numel() > 0:
                x_scale, xq = to_mxfp8(x)
                x_scale = _to_blocked(
                    x_scale.view(torch.int8).reshape(x.shape[0], -1)
                ).view(torch.uint8)
                xqs.append(xq)
                x_scales.append(x_scale)
                refs.append(x @ w.t())
            wq, w_scale = triton_quantize_mx4_unpack(w)
            wqs.append(wq.view(torch.float4_e2m1fn_x2))
            w_scales.append(w_scale)

        xq = torch.cat(xqs, dim=0).contiguous()
        x_scale = torch.cat(x_scales, dim=0).contiguous().reshape(-1, K // 32)
        wq = torch.stack(wqs, dim=0).contiguous()
        w_scale = torch.stack(w_scales, dim=0).contiguous()

        out_bf16 = torch.cat(refs, dim=0).to(torch.bfloat16)
        out_mx8mx4 = torch.ops.mslk.mx8mx4bf16_grouped_mm(
            xq, wq.transpose(-2, -1), x_scale, w_scale, offsets
        )
        self.assertTrue(out_mx8mx4.isfinite().all(), "output has non-finite values")

        torch.testing.assert_close(out_mx8mx4, out_bf16, atol=6.0e-2, rtol=6.0e-2)


@skipUnlessCuda()
@skipUnlessCudaCapability(10)
class MX8MX6Tests(unittest.TestCase):
    """Tests for the mixed MX8 x MX6 CUTLASS GEMM kernel (mx8mx6bf16)."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 256, 2048),  # small
            (64, 512, 2048),  # medium
            (256, 1024, 4096),  # large
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        torch.manual_seed(0)
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        # MX8 activation with blocked scale layout.
        a_scale_raw, aq = to_mxfp8(A)
        a_scale = _to_blocked(a_scale_raw.view(torch.int8).reshape(M, -1)).view(
            torch.uint8
        )

        # MX6 weight: BF16 -> unpacked E2M3 bytes -> bit-packed for the
        # cutlass 6-bit-stream layout. Scale is E8M0 blocked for TMA.
        wq_unpacked, b_scale_raw = quantize_bf16_to_mx6_e2m3(B, block_size=32)
        bq = pack_fp6_e2m3(wq_unpacked)
        b_scale = _to_blocked(b_scale_raw.view(torch.int8).reshape(N, -1)).view(
            torch.uint8
        )

        out_mx8mx6 = torch.ops.mslk.mx8mx6bf16(aq, bq, a_scale, b_scale)
        out_bf16 = A @ B.t()

        self.assertFalse(out_mx8mx6.isnan().any().item(), "Output contains NaN")
        self.assertFalse(out_mx8mx6.isinf().any().item(), "Output contains Inf")
        self.assertEqual(out_mx8mx6.shape, (M, N))
        torch.testing.assert_close(out_mx8mx6, out_bf16, atol=1.0e-1, rtol=1.0e-1)

        ref = out_bf16.float()
        err = out_mx8mx6.float() - ref
        mask = ref != 0
        signal_power = (ref[mask] ** 2).sum()
        noise_power = (err[mask] ** 2).sum().clamp(min=1e-30)
        sqnr_db = (10.0 * torch.log10(signal_power / noise_power)).item()
        self.assertGreater(
            sqnr_db,
            20.0,
            f"mx8mx6 SQNR {sqnr_db:.2f} dB below 20 dB floor (M={M}, N={N}, K={K})",
        )

    def test_unpacked_weight_raises(self) -> None:
        """Feeding 1-byte-per-element (unpacked) bytes to mx8mx6bf16 must
        trip the WQ shape TORCH_CHECK in mx8mx6bf16.cu, not silently produce
        garbage output."""
        M, N, K = 64, 256, 2048
        A = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        a_scale_raw, aq = to_mxfp8(A)
        a_scale = _to_blocked(a_scale_raw.view(torch.int8).reshape(M, -1)).view(
            torch.uint8
        )

        # Unpacked weight: 1 byte per element instead of K*6/8 packed bytes.
        # Exactly what the old test (and any naive caller) would produce.
        wq_unpacked, b_scale_raw = quantize_bf16_to_mx6_e2m3(B, block_size=32)
        b_scale = _to_blocked(b_scale_raw.view(torch.int8).reshape(N, -1)).view(
            torch.uint8
        )
        self.assertEqual(wq_unpacked.shape, (N, K))  # confirm "wrong" shape

        with self.assertRaisesRegex(RuntimeError, "bit-packed 6-bit"):
            torch.ops.mslk.mx8mx6bf16(aq, wq_unpacked, a_scale, b_scale)


@skipUnlessCuda()
@skipUnlessCudaCapability(10)
class MX6MX6Tests(unittest.TestCase):
    """Tests for the symmetric MX6 x MX6 CUTLASS GEMM kernel (mx6mx6bf16)."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 256, 2048),  # small
            (64, 512, 2048),  # medium
            (256, 1024, 4096),  # large
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        # Both A and B are random uint8 bytes packed at 6 bits/element. The
        # mx6mx6bf16 kernel derives K = XQ.size(1) * 4 / 3 from packed bytes,
        # so passing unpacked (M, K)-shape uint8 (e.g. via to_mxfp8(...) & 0x3F
        # like the asymmetric mx8mx6 test) would silently corrupt K. No Python
        # MX6 quantizer is wired up, so this test only validates dispatch +
        # kernel execution (no NaN/Inf, correct shape/dtype).
        A_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device=self.device) * 0.1
        B_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=self.device) * 0.01

        # MX6 packed weights for A and B: K elements at 6 bits each = K*6/8 bytes.
        aq_6 = torch.randint(
            0, 256, (M, K * 6 // 8), dtype=torch.uint8, device=self.device
        )
        bq_6 = torch.randint(
            0, 256, (N, K * 6 // 8), dtype=torch.uint8, device=self.device
        )
        # Reuse MX4 block-scale layout (E8M0, block size 32) for both operands.
        _, a_scale = triton_quantize_mx4_unpack(A_bf16)
        _, b_scale = triton_quantize_mx4_unpack(B_bf16)

        out_mx6mx6 = torch.ops.mslk.mx6mx6bf16(aq_6, bq_6, a_scale, b_scale)

        self.assertFalse(out_mx6mx6.isnan().any().item(), "Output contains NaN")
        self.assertFalse(out_mx6mx6.isinf().any().item(), "Output contains Inf")
        self.assertEqual(out_mx6mx6.shape, torch.Size([M, N]))
        self.assertEqual(out_mx6mx6.dtype, torch.bfloat16)

    @parameterized.expand(
        [
            # K < 32768 so `splits=0` stays on the dense path (the heuristic only
            # auto-routes K>=32768); forcing `splits>0` exercises CUTLASS split-K
            # on the same inputs. K divisible by 32*splits.
            (64, 256, 8192, 4),
            (64, 256, 8192, 8),
            (256, 512, 16384, 4),
        ]
    )
    def test_splitk_matches_dense(self, M: int, N: int, K: int, splits: int) -> None:
        # CUTLASS split-K must match the single-CTA dense path on identical inputs.
        # Random 6-bit-packed bytes as in test_gemm (no Python MX6 quantizer), so
        # this is a dense-vs-split-K self-consistency check. The split-K fp32
        # reduction sums per-chunk partials in a different order than the dense
        # single-pass accumulation, so results agree only to bf16 tolerance.
        aq_6 = torch.randint(
            0, 256, (M, K * 6 // 8), dtype=torch.uint8, device=self.device
        )
        bq_6 = torch.randint(
            0, 256, (N, K * 6 // 8), dtype=torch.uint8, device=self.device
        )
        _, a_scale = triton_quantize_mx4_unpack(
            torch.randn((M, K), dtype=torch.bfloat16, device=self.device)
        )
        _, b_scale = triton_quantize_mx4_unpack(
            torch.randn((N, K), dtype=torch.bfloat16, device=self.device)
        )

        out_dense = torch.ops.mslk.mx6mx6bf16(aq_6, bq_6, a_scale, b_scale, None, 0)
        out_splitk = torch.ops.mslk.mx6mx6bf16(
            aq_6, bq_6, a_scale, b_scale, None, splits
        )

        self.assertFalse(out_splitk.isnan().any().item(), "split-K output has NaN")
        self.assertEqual(out_splitk.shape, torch.Size([M, N]))
        torch.testing.assert_close(out_splitk, out_dense, rtol=1.6e-2, atol=1e-2)


@skipUnlessGfxArch("gfx942", "gfx950", "gfx1250")
@skipUnlessCudaCapability(8)
class RocmInt8GemmTests(unittest.TestCase):
    """Correctness tests for the Triton INT8 GEMM kernel.

    On CUDA the tests verify parity with the existing CUTLASS i8i8bf16 path.
    On ROCm they serve as the primary correctness gate since there is no
    CUTLASS reference — output is compared against a float32 reference computed
    with torch.mm.
    """

    device: torch.device

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda")
        # Import Triton kernels only when the test class is actually instantiated.
        from mslk.gemm.triton.int8_gemm import (  # noqa: F401
            i8i8bf16_dynamic_triton,
            i8i8bf16_triton,
        )

        cls.i8i8bf16_triton = staticmethod(i8i8bf16_triton)
        cls.i8i8bf16_dynamic_triton = staticmethod(i8i8bf16_dynamic_triton)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_int8_pair(
        M: int, N: int, K: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        XQ = torch.randint(-128, 128, (M, K), dtype=torch.int8, device=device)
        WQ = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device)
        return XQ, WQ

    @staticmethod
    def _reference_bf16(
        XQ: torch.Tensor, WQ: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """Float32 reference: cast to float, matmul, scale, cast to bf16."""
        return (XQ.float() @ WQ.float().T * scale).bfloat16()

    # ------------------------------------------------------------------
    # Static-scale variant (i8i8bf16)
    # ------------------------------------------------------------------

    def _run_static(self, M: int, N: int, K: int, scale: float = 0.01) -> None:
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        ref = self._reference_bf16(XQ, WQ, scale)
        out = self.i8i8bf16_triton(XQ, WQ, scale)
        self.assertEqual(out.shape, (M, N))
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=1e-2)

    def test_static_scale_small(self) -> None:
        self._run_static(M=1, N=1024, K=1024)

    def test_static_scale_decode(self) -> None:
        self._run_static(M=128, N=4096, K=1024)

    def test_static_scale_prefill(self) -> None:
        self._run_static(M=256, N=4096, K=8192)

    def test_static_scale_large(self) -> None:
        self._run_static(M=256, N=8192, K=8192)

    def test_static_scale_non_power_of_two_K(self) -> None:
        # K not a multiple of BLOCK_K → boundary masking must be correct.
        self._run_static(M=64, N=512, K=384)

    # ------------------------------------------------------------------
    # Dynamic-scale variant (i8i8bf16_dynamic)
    # ------------------------------------------------------------------

    def _run_dynamic(self, M: int, N: int, K: int, scale: float = 0.01) -> None:
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        scale_tensor = torch.tensor(scale, dtype=torch.float32, device=self.device)
        ref = self._reference_bf16(XQ, WQ, scale)
        out = self.i8i8bf16_dynamic_triton(XQ, WQ, scale_tensor)
        self.assertEqual(out.shape, (M, N))
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=1e-2)

    def test_dynamic_scale_small(self) -> None:
        self._run_dynamic(M=1, N=1024, K=1024)

    def test_dynamic_scale_decode(self) -> None:
        self._run_dynamic(M=128, N=4096, K=1024)

    def test_dynamic_scale_prefill(self) -> None:
        self._run_dynamic(M=256, N=4096, K=8192)

    # ------------------------------------------------------------------
    # Parity with CUDA CUTLASS path (CUDA only)
    # ------------------------------------------------------------------

    @skipUnlessCuda()
    def test_parity_with_cutlass_static(self) -> None:
        M, N, K = 128, 2048, 4096
        scale = 0.01
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        cutlass_out = torch.ops.mslk.i8i8bf16(XQ, WQ, scale, 1)
        triton_out = self.i8i8bf16_triton(XQ, WQ, scale)
        torch.testing.assert_close(cutlass_out, triton_out, atol=1e-2, rtol=1e-2)

    @skipUnlessCuda()
    def test_parity_with_cutlass_dynamic(self) -> None:
        M, N, K = 128, 2048, 4096
        scale = 0.01
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        scale_tensor = torch.tensor(scale, dtype=torch.float32, device=self.device)
        cutlass_out = torch.ops.mslk.i8i8bf16_dynamic(XQ, WQ, scale_tensor, 1)
        triton_out = self.i8i8bf16_dynamic_triton(XQ, WQ, scale_tensor)
        torch.testing.assert_close(cutlass_out, triton_out, atol=1e-2, rtol=1e-2)

    # ------------------------------------------------------------------
    # torch.ops.mslk dispatch on ROCm
    # ------------------------------------------------------------------

    @skipUnlessRocm()
    def test_ops_dispatch_static(self) -> None:
        M, N, K = 128, 1024, 1024
        scale = 0.01
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        out = torch.ops.mslk.i8i8bf16(XQ, WQ, scale, 1)
        ref = self._reference_bf16(XQ, WQ, scale)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=1e-2)

    @skipUnlessRocm()
    def test_ops_dispatch_dynamic(self) -> None:
        M, N, K = 128, 1024, 1024
        scale = 0.01
        XQ, WQ = self._make_int8_pair(M, N, K, self.device)
        scale_tensor = torch.tensor(scale, dtype=torch.float32, device=self.device)
        out = torch.ops.mslk.i8i8bf16_dynamic(XQ, WQ, scale_tensor, 1)
        ref = self._reference_bf16(XQ, WQ, scale)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=1e-2)


@skipUnlessRocm()
@skipUnlessGfxArch("gfx950")
@unittest.skipUnless(
    is_flydsl_version_at_least(),
    f"requires FlyDSL >= {MIN_FLYDSL_VERSION}, found {flydsl_version()}",
)
class FlyDSLPreshuffleGemmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 8192, 1024),
            (32, 1280, 8192),
            (128, 7424, 8192),
            (1024, 8192, 1024),
            (4096, 1280, 8192),
        ]
    )
    def test_gemm(self, M: int, N: int, K: int) -> None:
        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        wq_shuffled = flydsl_preshuffle(wq)

        out = flydsl_preshuffle_gemm(xq, wq_shuffled, x_scale, w_scale)

        ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=0.1)

    def test_empty_input(self) -> None:
        M, N, K = 0, 256, 256
        x = torch.empty(M, K, dtype=torch.bfloat16, device=self.device)
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        wq_shuffled = flydsl_preshuffle(wq)

        out = flydsl_preshuffle_gemm(xq, wq_shuffled, x_scale, w_scale)

        ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(out, ref)

    def test_multidimensional_input(self) -> None:
        M, N, K = 32, 256, 256
        x = torch.randn(3, M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        wq_shuffled = flydsl_preshuffle(wq)

        out = flydsl_preshuffle_gemm(xq, wq_shuffled, x_scale, w_scale)

        ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=0.1)


@skipUnlessRocm()
@skipUnlessGfxArch("gfx950")
@unittest.skipUnless(
    is_flydsl_version_at_least(),
    f"requires FlyDSL >= {MIN_FLYDSL_VERSION}, found {flydsl_version()}",
)
class FlyDSLPreshuffleBatchedGemmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            # small M (decode)
            (16, 1, 1280, 8192),
            (4, 1, 8192, 1024),
            # medium M
            (4, 32, 1280, 8192),
            (8, 64, 8192, 1024),
            (2, 128, 7424, 8192),
            # large M (prefill)
            (2, 1024, 1280, 8192),
            (2, 4096, 8192, 1024),
            # B=1 (degenerate batch)
            (1, 64, 1280, 8192),
        ]
    )
    def test_gemm(self, B: int, M: int, N: int, K: int) -> None:
        x = torch.randn(B, M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(B, N, K, dtype=torch.bfloat16, device=self.device) * 0.01

        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        wq_shuffled = torch.stack([flydsl_preshuffle(wq[i]) for i in range(B)])

        out = flydsl_preshuffle_batched_gemm(xq, wq_shuffled, x_scale, w_scale)

        ref = torch.bmm(x, w.transpose(1, 2)).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.0, rtol=0.1)


_ROWWISE_PRESHUFFLE_ROUTING: dict[str, OpRouting] = {
    "f8f8bf16_rowwise_preshuffle": f8f8bf16_rowwise_preshuffle_dispatch.ROUTING,
    "f8f8f16_rowwise_preshuffle": f8f8f16_rowwise_preshuffle_dispatch.ROUTING,
}

# Shapes that both rowwise preshuffle ops' tuning tables route to aiter on
# gfx950, so that the ops' tests cover aiter's kernels as well as MSLK's: aiter
# serves them with its FlyDSL, CK, CK and CK-tile kernels respectively.
_ROWWISE_PRESHUFFLE_AITER_SHAPES: tuple[tuple[int, int, int], ...] = (
    (1, 7168, 2048),  # decode
    (128, 7168, 8192),
    (1000, 64, 4096),  # narrow N
    (5000, 2304, 16384),  # prefill, large K
)


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942", "gfx950")
@unittest.skipUnless(
    is_flydsl_version_at_least(),
    f"requires FlyDSL >= {MIN_FLYDSL_VERSION}, found {flydsl_version()}",
)
class FlyDSLRowwisePreshuffleTest(unittest.TestCase):
    """Companion of the rowwise_preshuffle mode in ``test_gemm``: the f16 op,
    shapes the wrapper zero-pads to the kernel's tiles, the CK contract, and
    the shapes the ops' tuning tables route to aiter."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    def _quantized(self, M: int, N: int, K: int) -> tuple[torch.Tensor, ...]:
        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01
        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        return xq, wq, x_scale, w_scale

    @staticmethod
    def _reference(
        xq: torch.Tensor, wq: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor
    ) -> torch.Tensor:
        return (xq.float() @ wq.float().T) * x_scale[..., None] * w_scale

    @parameterized.expand(
        [
            (M, N, K, op, dtype, backend)
            for M, N, K in (
                # The first shape fits the kernel's tiles; the next two
                # (N % 64 != 0 and/or K % 128 != 0) are valid for the preshuffle
                # layout and get zero-padded to them.
                (1, 4096, 4096),
                (33, 1040, 4160),
                (16, 4096, 4160),
                (4096, 8192, 8192),  # large M
                *_ROWWISE_PRESHUFFLE_AITER_SHAPES,
                (64, 8192, 8192),  # in the tuning tables, routed to MSLK
            )
            for op, dtype in [
                ("f8f8bf16_rowwise_preshuffle", torch.bfloat16),
                ("f8f8f16_rowwise_preshuffle", torch.float16),
            ]
            # "default" uses the op's routing, which sends the shapes in its
            # tuning table to aiter or MSLK's kernel; "mslk" forces MSLK's
            # kernel, the fallback, on every shape; "aiter" forces aiter on
            # every shape it accepts (MSLK's kernel serves the others), so its
            # path stays tested whatever the tables route.
            for backend in ("default", "mslk", "aiter")
        ]
    )
    def test_gemm(
        self, M: int, N: int, K: int, op: str, dtype: torch.dtype, backend: str
    ) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        if backend == "aiter" and not is_aiter_available():
            self.skipTest("requires the pinned aiter")
        # Checked as the ops' tuning scripts check them. Scaling the weights by
        # 1/sqrt(K) leaves their FP8 values unchanged (the factor goes into
        # w_scale) and makes outputs unit-scale at every K, so atol = 1e-3 and
        # an rtol of one to two output ulps fail a wrong or partial result.
        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device)
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) / sqrt(K)
        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        inputs = (xq, preshuffle_b_mfma(wq), x_scale, w_scale)

        with (
            force_backend(op, backend)
            if backend != "default"
            else contextlib.nullcontext()
        ):
            out = getattr(torch.ops.mslk, op)(*inputs)
            served = _ROWWISE_PRESHUFFLE_ROUTING[op].backend_for(*inputs)

        self.assertEqual(out.dtype, dtype)
        ref = self._reference(xq, wq, x_scale, w_scale)
        rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=rtol)
        if (M, N, K) in _ROWWISE_PRESHUFFLE_AITER_SHAPES:
            if backend == "default" and is_aiter_enabled(op):
                self.assertEqual(
                    served,
                    "aiter",
                    "the tuning table no longer routes this shape to aiter; "
                    "replace it in _ROWWISE_PRESHUFFLE_AITER_SHAPES with one it "
                    "does",
                )
            if backend == "aiter" and is_aiter_available():
                self.assertEqual(served, "aiter")

    def test_padded_weight_follows_inplace_update(self) -> None:
        # The padded weight is cached per weight tensor; an in-place update
        # must not be served the stale copy.
        from mslk.quantize.shuffle import preshuffle_b_mfma

        op = torch.ops.mslk.f8f8bf16_rowwise_preshuffle
        xq, wq, x_scale, w_scale = self._quantized(16, 1040, 4160)
        wq_shuf = preshuffle_b_mfma(wq)
        op(xq, wq_shuf, x_scale, w_scale)
        _, wq2, _, w_scale2 = self._quantized(16, 1040, 4160)
        wq_shuf.copy_(preshuffle_b_mfma(wq2))
        out = op(xq, wq_shuf, x_scale, w_scale2)
        ref = self._reference(xq, wq2, x_scale, w_scale2)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)

    @parameterized.expand(
        [
            (shape, n, op, dtype)
            for shape, n in [
                ((0, 256), 64),
                ((2, 0, 3, 256), 64),
                ((3, 256), 0),
                ((3, 0), 64),
            ]
            for op, dtype in [
                ("f8f8bf16_rowwise_preshuffle", torch.bfloat16),
                ("f8f8f16_rowwise_preshuffle", torch.float16),
            ]
        ]
    )
    def test_empty_dimensions(
        self, shape: tuple[int, ...], n: int, op: str, dtype: torch.dtype
    ) -> None:
        xq = torch.empty(shape, dtype=fp8_e4m3, device=self.device)
        wq = torch.empty((n, shape[-1]), dtype=fp8_e4m3, device=self.device)
        x_scale = torch.ones(shape[:-1], dtype=torch.float32, device=self.device)
        w_scale = torch.ones(n, dtype=torch.float32, device=self.device)

        out = getattr(torch.ops.mslk, op)(xq, wq, x_scale, w_scale)

        self.assertEqual(out.shape, (*shape[:-1], n))
        self.assertEqual(out.dtype, dtype)
        torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)

    @parameterized.expand(
        [
            (leading_shape, N, K, op, dtype)
            for leading_shape, N, K in [
                ((), 80, 192),
                ((2, 3, 5), 80, 192),
                # In the tuning tables and routed to aiter, which gets XQ's
                # rows flattened.
                ((2, 3, 5), 7168, 2048),
            ]
            for op, dtype in [
                ("f8f8bf16_rowwise_preshuffle", torch.bfloat16),
                ("f8f8f16_rowwise_preshuffle", torch.float16),
            ]
        ]
    )
    def test_leading_dimensions(
        self,
        leading_shape: tuple[int, ...],
        N: int,
        K: int,
        op: str,
        dtype: torch.dtype,
    ) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        xq, wq, x_scale, w_scale = self._quantized(prod(leading_shape), N, K)
        xq = xq.view(*leading_shape, K)
        x_scale = x_scale.reshape(leading_shape)
        inputs = (xq, preshuffle_b_mfma(wq), x_scale, w_scale)

        out = getattr(torch.ops.mslk, op)(*inputs)

        self.assertEqual(out.shape, (*leading_shape, N))
        self.assertEqual(out.dtype, dtype)
        ref = self._reference(xq, wq, x_scale, w_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
        torch.library.opcheck(
            getattr(torch.ops.mslk, op), inputs, test_utils=("test_faketensor",)
        )
        if N == 7168 and is_aiter_enabled(op):
            self.assertEqual(
                _ROWWISE_PRESHUFFLE_ROUTING[op].backend_for(*inputs), "aiter"
            )

    @parameterized.expand(
        [("f8f8bf16_rowwise_preshuffle",), ("f8f8f16_rowwise_preshuffle",)]
    )
    @skipUnlessGfxArch("gfx950")
    def test_aiter_declines_what_it_does_not_compute_reliably(self, op: str) -> None:
        # Even forced, aiter does not get: shapes it has no tuned config for,
        # where its default kernel can raise (33 x 1040 x 4160, 1 x 80 x 192,
        # K = 64); a shape its configs give one of its 8-wave FlyDSL kernels,
        # which return wrong elements on some runs (16384 x 3584 x 7168); or
        # non-contiguous scales. It does get an ordinary call.
        if not is_aiter_available():
            self.skipTest("requires the pinned aiter")

        def inputs(M: int, N: int, K: int) -> tuple[torch.Tensor, ...]:
            return (
                torch.zeros(M, K, dtype=fp8_e4m3, device=self.device),
                torch.zeros(N, K, dtype=fp8_e4m3, device=self.device),
                torch.ones(M, dtype=torch.float32, device=self.device),
                torch.ones(N, dtype=torch.float32, device=self.device),
            )

        routing = _ROWWISE_PRESHUFFLE_ROUTING[op]
        xq, wq, x_scale, w_scale = inputs(16, 7168, 2048)
        strided_x_scale = torch.ones(16, 2, device=self.device)[:, 0]
        strided_w_scale = torch.ones(7168, 2, device=self.device)[:, 0]
        with force_backend(op, "aiter"):
            for shape in ((33, 1040, 4160), (1, 80, 192), (16, 256, 64)):
                with self.subTest(shape=shape):
                    self.assertEqual(routing.backend_for(*inputs(*shape)), "mslk")
                    # Served by MSLK's kernel instead of raising.
                    getattr(torch.ops.mslk, op)(*inputs(*shape))
            self.assertEqual(routing.backend_for(*inputs(16384, 3584, 7168)), "mslk")
            self.assertEqual(
                routing.backend_for(xq, wq, strided_x_scale, w_scale), "mslk"
            )
            self.assertEqual(
                routing.backend_for(xq, wq, x_scale, strided_w_scale), "mslk"
            )
            self.assertEqual(routing.backend_for(xq, wq, x_scale, w_scale), "aiter")

    @parameterized.expand(
        [("f8f8bf16_rowwise_preshuffle",), ("f8f8f16_rowwise_preshuffle",)]
    )
    def test_padded_inference_weight_follows_update(self, op: str) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        with torch.inference_mode():
            xq, wq, x_scale, w_scale = self._quantized(16, 80, 192)
            shuffled = preshuffle_b_mfma(wq)
            getattr(torch.ops.mslk, op)(xq, shuffled, x_scale, w_scale)
            updated = torch.ones(wq.shape, dtype=torch.bfloat16, device=self.device).to(
                wq.dtype
            )
            shuffled.copy_(preshuffle_b_mfma(updated))

            out = getattr(torch.ops.mslk, op)(xq, shuffled, x_scale, w_scale)

            ref = self._reference(xq, updated, x_scale, w_scale)
            torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)

    @parameterized.expand(
        [("f8f8bf16_rowwise_preshuffle",), ("f8f8f16_rowwise_preshuffle",)]
    )
    def test_rejects_invalid_input_and_scales(self, op: str) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        xq, wq, x_scale, w_scale = self._quantized(16, 256, 512)
        wq = preshuffle_b_mfma(wq)
        invalid_inputs = [
            (xq, wq, x_scale[:-1], w_scale, "scale"),
            (xq, wq, x_scale, w_scale[:-1], "scale"),
            (xq, wq, x_scale.cpu(), w_scale, "device"),
            (xq, wq, x_scale, w_scale.cpu(), "device"),
            (xq.float(), wq.float(), x_scale, w_scale, "dtype|FP8|float8"),
            (xq.new_empty(()), wq, x_scale, w_scale, "XQ"),
            (xq, wq.reshape(-1), x_scale, w_scale, "WQ"),
            (xq[:, :256].contiguous(), wq, x_scale, w_scale, "K mismatch"),
        ]
        for x, w, xs, ws, error in invalid_inputs:
            with self.subTest(error=error, x_shape=x.shape, w_shape=w.shape):
                with self.assertRaisesRegex(RuntimeError, error):
                    getattr(torch.ops.mslk, op)(x, w, xs, ws)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "requires two AMD GPUs")
    def test_uses_input_device_when_current_device_differs(self) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        xq, wq, x_scale, w_scale = self._quantized(16, 256, 512)
        shuffled = preshuffle_b_mfma(wq)
        other = (xq.device.index + 1) % torch.cuda.device_count()
        with torch.cuda.device(other):
            out = torch.ops.mslk.f8f8bf16_rowwise_preshuffle(
                xq, shuffled, x_scale, w_scale
            )
            self.assertEqual(torch.cuda.current_device(), other)

        self.assertEqual(out.device, xq.device)
        ref = self._reference(xq, wq, x_scale, w_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
        with self.assertRaisesRegex(RuntimeError, "device"):
            torch.ops.mslk.f8f8bf16_rowwise_preshuffle(
                xq, shuffled, x_scale.to(f"cuda:{other}"), w_scale
            )

    def test_rejects_what_ck_rejects(self) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        op = torch.ops.mslk.f8f8bf16_rowwise_preshuffle
        xq, wq, x_scale, w_scale = self._quantized(16, 256, 512)
        wq = preshuffle_b_mfma(wq)
        bias = torch.zeros(256, dtype=torch.bfloat16, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "fused bias"):
            op(xq, wq, x_scale, w_scale, bias)
        with self.assertRaisesRegex(RuntimeError, "use_fast_accum"):
            op(xq, wq, x_scale, w_scale, None, False)
        with self.assertRaisesRegex(RuntimeError, "float32"):
            op(xq, wq, x_scale.bfloat16(), w_scale)
        with self.assertRaisesRegex(RuntimeError, "N % 16"):
            op(xq, wq[:40], x_scale, w_scale[:40])

    def test_rejects_narrow_tile_n(self) -> None:
        # tile_n < 64 launches but leaves most of the output unwritten.
        xq, wq, x_scale, w_scale = self._quantized(16, 1024, 1024)
        with self.assertRaisesRegex(ValueError, "multiple of 64"):
            flydsl_preshuffle_gemm(
                xq, flydsl_preshuffle(wq), x_scale, w_scale, tile_m=16, tile_n=32
            )

    def test_opcheck(self) -> None:
        # Fake kernel vs real output on a 3D input. test_schema is left out: its
        # mutation check multiplies the inputs, which float8_e4m3fn lacks.
        from mslk.quantize.shuffle import preshuffle_b_mfma

        xq, wq, x_scale, w_scale = self._quantized(128, 1024, 1024)
        torch.library.opcheck(
            torch.ops.mslk.f8f8bf16_rowwise_preshuffle,
            (xq.view(2, 64, 1024), preshuffle_b_mfma(wq), x_scale.view(2, 64), w_scale),
            test_utils=("test_faketensor",),
        )


# Shapes that the FP8 rowwise ops' tuning table routes to each aiter backend on
# gfx950, so that the ops' tests cover aiter's kernels as well as MSLK's.
_FP8_ROWWISE_AITER_SHAPES: dict[tuple[int, int, int], str] = {
    (1, 1280, 8192): "aiter_triton",
    (3, 2112, 7168): "aiter_triton",
    (8192, 1280, 8192): "aiter_ck",
}
# The same for f8f8bf16_rowwise_out, which has its own table.
_FP8_ROWWISE_OUT_AITER_SHAPES: dict[tuple[int, int, int], str] = {
    (1, 1280, 8192): "aiter_triton",
    (2, 2112, 7168): "aiter_triton",
}
# The same for f8f8bf16_rowwise_batched, as (B, M, N, K).
_FP8_ROWWISE_BATCHED_AITER_SHAPES: dict[tuple[int, int, int, int], str] = {
    (8, 8192, 96, 5120): "aiter_triton",
}


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942", "gfx950")
@unittest.skipUnless(
    is_flydsl_version_at_least(),
    f"requires FlyDSL >= {MIN_FLYDSL_VERSION}, found {flydsl_version()}",
)
class FlyDSLRowwiseTest(unittest.TestCase):
    """Companion of the rowwise mode in ``test_gemm``: the f16, out and batched
    ops, every shape the CK ops take (any N and K, not only tile multiples),
    and the CK contract."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    def _quantized(self, *shape_x: int, n: int) -> tuple[torch.Tensor, ...]:
        k = shape_x[-1]
        x = torch.randn(*shape_x, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(*shape_x[:-2], n, k, dtype=torch.bfloat16, device=self.device)
        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w * 0.01)
        return xq, wq, x_scale, w_scale

    @staticmethod
    def _reference(
        xq: torch.Tensor, wq: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor
    ) -> torch.Tensor:
        out = xq.float() @ wq.float().transpose(-1, -2)
        return out * x_scale[..., None] * w_scale[..., None, :]

    def _run_routed(
        self,
        op: str,
        backend: str,
        args: tuple[object, ...],
        expected: Optional[str],
        shapes: str,
    ) -> object:
        """Runs ``op`` on ``args`` on ``backend``, or as its routing chooses
        for "default", in which case the routing must choose ``expected``
        (an aiter backend, or None to not check), as listed in ``shapes``."""
        with (
            force_backend(op, backend)
            if backend != "default"
            else contextlib.nullcontext()
        ):
            result = getattr(torch.ops.mslk, op)(*args)
        # The tables cover gfx950 only; elsewhere MSLK's kernel serves every shape.
        if (
            backend == "default"
            and expected
            and device_key(torch.cuda.current_device()) == ("gfx950", 256)
            and is_aiter_enabled(op)
        ):
            self.assertEqual(
                FP8_ROWWISE_ROUTINGS[op].backend_for(*args),
                expected,
                "the tuning table no longer routes this shape to that aiter "
                f"backend; replace it in {shapes} with one it does",
            )
        return result

    @parameterized.expand(
        [
            (op, rank)
            for op in ("f8f8bf16_rowwise", "f8f8f16_rowwise")
            for rank in (0, 1)
        ]
    )
    def test_rejects_malformed_weights(self, op: str, rank: int) -> None:
        xq, wq, x_scale, w_scale = self._quantized(16, 512, n=256)
        wq = wq[0, 0] if rank == 0 else wq.flatten()
        with self.assertRaisesRegex(RuntimeError, "WQ must be"):
            getattr(torch.ops.mslk, op)(xq, wq, x_scale, w_scale)

    @parameterized.expand(
        [
            (M, N, K, op, dtype, backend)
            # All but the first two stop mid-tile in N and/or K; the last four
            # stop mid-load or mid-store too. Then the shapes routed to aiter.
            for M, N, K in [
                (1, 4096, 4096),
                (300, 2048, 7168),
                (33, 1040, 1104),
                (37, 1000, 1000),
                (16, 1028, 514),
                (3, 100, 8),
                (16, 7, 33),
                *_FP8_ROWWISE_AITER_SHAPES,
            ]
            for op, dtype in [
                ("f8f8bf16_rowwise", torch.bfloat16),
                ("f8f8f16_rowwise", torch.float16),
            ]
            # "default" uses the op's routing, which sends the shapes in its
            # tuning table to aiter or MSLK's kernel; "mslk" forces MSLK's
            # kernel, the fallback, on every shape.
            for backend in ("default", "mslk")
        ]
    )
    def test_gemm(
        self, M: int, N: int, K: int, op: str, dtype: torch.dtype, backend: str
    ) -> None:
        xq, wq, x_scale, w_scale = self._quantized(M, K, n=N)
        out = self._run_routed(
            op,
            backend,
            (xq, wq, x_scale, w_scale),
            _FP8_ROWWISE_AITER_SHAPES.get((M, N, K)),
            "_FP8_ROWWISE_AITER_SHAPES",
        )
        self.assertEqual(out.dtype, dtype)
        ref = self._reference(xq, wq, x_scale, w_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)

    @parameterized.expand(
        [
            (M, N, K, backend)
            for M, N, K in [(33, 1040, 1104), *_FP8_ROWWISE_OUT_AITER_SHAPES]
            for backend in ("default", "mslk")
        ]
    )
    def test_out(self, M: int, N: int, K: int, backend: str) -> None:
        op = "f8f8bf16_rowwise_out"
        xq, wq, x_scale, w_scale = self._quantized(M, K, n=N)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device=self.device)
        self._run_routed(
            op,
            backend,
            (xq, wq, x_scale, w_scale, out),
            _FP8_ROWWISE_OUT_AITER_SHAPES.get((M, N, K)),
            "_FP8_ROWWISE_OUT_AITER_SHAPES",
        )
        ref = self._reference(xq, wq, x_scale, w_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)

    def test_out_flattened(self) -> None:
        # As CK, the output's leading dims only have to flatten to XQ's rows.
        xq, wq, x_scale, w_scale = self._quantized(6, 512, n=256)
        out = torch.full(
            (6, 256), float("nan"), dtype=torch.bfloat16, device=self.device
        )
        torch.ops.mslk.f8f8bf16_rowwise_out(
            xq.view(2, 3, 512), wq, x_scale.view(2, 3), w_scale, out
        )
        ref = self._reference(xq, wq, x_scale, w_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
        with self.assertRaisesRegex(RuntimeError, "rows"):
            torch.ops.mslk.f8f8bf16_rowwise_out(xq, wq, x_scale, w_scale, out[:5])

    @parameterized.expand(
        [
            (B, M, N, K, backend)
            for B, M, N, K in [
                (4, 64, 256, 512),
                (3, 1, 1024, 4096),
                (2, 300, 1040, 1104),
                (2, 37, 100, 520),
                *_FP8_ROWWISE_BATCHED_AITER_SHAPES,
            ]
            for backend in ("default", "mslk")
        ]
    )
    def test_batched(self, B: int, M: int, N: int, K: int, backend: str) -> None:
        op = "f8f8bf16_rowwise_batched"
        xq, wq, x_scale, w_scale = self._quantized(B, M, K, n=N)
        ref = self._reference(xq, wq, x_scale, w_scale)
        buf = torch.full(
            (B, M, N), float("nan"), dtype=torch.bfloat16, device=self.device
        )
        expected = _FP8_ROWWISE_BATCHED_AITER_SHAPES.get((B, M, N, K))
        shapes = "_FP8_ROWWISE_BATCHED_AITER_SHAPES"
        out = self._run_routed(
            op, backend, (xq, wq, x_scale, w_scale), expected, shapes
        )
        self._run_routed(
            op, backend, (xq, wq, x_scale, w_scale, None, True, buf), expected, shapes
        )
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(buf.float(), ref, atol=1e-3, rtol=1e-2)

    @parameterized.expand(
        [
            (shape, n, op, dtype)
            for shape, n in [((0, 256), 64), ((2, 0, 3, 256), 64), ((3, 256), 0)]
            for op, dtype in [
                ("f8f8bf16_rowwise", torch.bfloat16),
                ("f8f8f16_rowwise", torch.float16),
            ]
        ]
    )
    def test_empty_dimensions(
        self, shape: tuple[int, ...], n: int, op: str, dtype: torch.dtype
    ) -> None:
        xq = torch.empty(shape, dtype=fp8_e4m3, device=self.device)
        wq = torch.empty((n, shape[-1]), dtype=fp8_e4m3, device=self.device)
        x_scale = torch.ones(shape[:-1], dtype=torch.float32, device=self.device)
        w_scale = torch.ones(n, dtype=torch.float32, device=self.device)

        out = getattr(torch.ops.mslk, op)(xq, wq, x_scale, w_scale)

        self.assertEqual(out.shape, (*shape[:-1], n))
        self.assertEqual(out.dtype, dtype)
        torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)

    @parameterized.expand(
        [
            (leading_shape, op, dtype)
            for leading_shape in [(), (3,), (2, 3, 5)]
            for op, dtype in [
                ("f8f8bf16_rowwise", torch.bfloat16),
                ("f8f8f16_rowwise", torch.float16),
            ]
        ]
    )
    def test_leading_dimensions(
        self, leading_shape: tuple[int, ...], op: str, dtype: torch.dtype
    ) -> None:
        # Any leading dims, as CK takes them; opcheck holds the fake kernel to
        # the same output shape as the real one.
        xq, wq, x_scale, w_scale = self._quantized(prod(leading_shape), 192, n=80)
        inputs = (
            xq.view(*leading_shape, 192),
            wq,
            x_scale.reshape(leading_shape),
            w_scale,
        )

        out = getattr(torch.ops.mslk, op)(*inputs)

        self.assertEqual(out.shape, (*leading_shape, 80))
        self.assertEqual(out.dtype, dtype)
        ref = self._reference(xq, wq, x_scale, w_scale).view(*leading_shape, 80)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
        torch.library.opcheck(
            getattr(torch.ops.mslk, op), inputs, test_utils=("test_faketensor",)
        )

    # The second shape is one the tuning table routes to aiter, so that the
    # routing's acceptance check is held to the same rules as MSLK's kernel.
    @parameterized.expand([((16, 256, 512),), (next(iter(_FP8_ROWWISE_AITER_SHAPES)),)])
    def test_rejects_what_ck_rejects(self, shape: tuple[int, int, int]) -> None:
        M, N, K = shape
        op = torch.ops.mslk.f8f8bf16_rowwise
        xq, wq, x_scale, w_scale = self._quantized(M, K, n=N)
        bias = torch.zeros(N, dtype=torch.bfloat16, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "fused bias"):
            op(xq, wq, x_scale, w_scale, bias)
        with self.assertRaisesRegex(RuntimeError, "fused bias"):
            torch.ops.mslk.f8f8bf16_rowwise_batched(
                xq[None], wq[None], x_scale[None], w_scale[None], bias[None]
            )
        with self.assertRaisesRegex(RuntimeError, "use_fast_accum"):
            op(xq, wq, x_scale, w_scale, None, False)
        with self.assertRaisesRegex(RuntimeError, "float32"):
            op(xq, wq, x_scale.bfloat16(), w_scale)
        with self.assertRaisesRegex(RuntimeError, "scale"):
            op(xq, wq, x_scale[:-1], w_scale)
        with self.assertRaisesRegex(RuntimeError, "float8|dtype"):
            op(xq.float(), wq.float(), x_scale, w_scale)

    @parameterized.expand([((16, 256, 512),), (next(iter(_FP8_ROWWISE_AITER_SHAPES)),)])
    @skipUnlessGfxArch("gfx950")
    def test_fnuz_on_gfx950_names_the_override(
        self, shape: tuple[int, int, int]
    ) -> None:
        # MSLK_ROCM_FORCE_FP8FNUZ_TYPE makes MSLK's quantizers emit fnuz on
        # gfx950, whose kernels read OCP FP8; the error has to say so. The
        # second shape is one the tuning table routes to aiter.
        M, N, K = shape
        xq, wq, x_scale, w_scale = self._quantized(M, K, n=N)
        fnuz = torch.float8_e4m3fnuz
        xq, wq = xq.view(torch.int8).view(fnuz), wq.view(torch.int8).view(fnuz)
        with self.assertRaisesRegex(RuntimeError, "MSLK_ROCM_FORCE_FP8FNUZ_TYPE"):
            torch.ops.mslk.f8f8bf16_rowwise(xq, wq, x_scale, w_scale)

    @parameterized.expand(
        [((2, 16, 256, 512),), (next(iter(_FP8_ROWWISE_BATCHED_AITER_SHAPES)),)]
    )
    @skipUnlessGfxArch("gfx950")
    def test_batched_fnuz_on_gfx950_names_the_override(
        self, shape: tuple[int, int, int, int]
    ) -> None:
        # As above, for the batched op; the second shape is one its tuning
        # table routes to aiter.
        B, M, N, K = shape
        xq, wq, x_scale, w_scale = self._quantized(B, M, K, n=N)
        fnuz = torch.float8_e4m3fnuz
        xq, wq = xq.view(torch.int8).view(fnuz), wq.view(torch.int8).view(fnuz)
        with self.assertRaisesRegex(RuntimeError, "MSLK_ROCM_FORCE_FP8FNUZ_TYPE"):
            torch.ops.mslk.f8f8bf16_rowwise_batched(xq, wq, x_scale, w_scale)

    @parameterized.expand([("x", 0), ("x", 1), ("w", 0), ("w", 1)])
    def test_batched_rejects_malformed_inputs(self, operand: str, rank: int) -> None:
        xq, wq, x_scale, w_scale = self._quantized(2, 16, 512, n=256)
        if operand == "x":
            xq = xq[0, 0, 0] if rank == 0 else xq.flatten()
        else:
            wq = wq[0, 0, 0] if rank == 0 else wq.flatten()
        with self.assertRaisesRegex(RuntimeError, "Inputs must have 3 dimensions"):
            torch.ops.mslk.f8f8bf16_rowwise_batched(xq, wq, x_scale, w_scale)

    @parameterized.expand([(2, 16, 256, 512), (8, 4096, 96, 5120)])
    def test_batched_rejects_flat_output(self, B: int, M: int, N: int, K: int) -> None:
        xq, wq, x_scale, w_scale = self._quantized(B, M, K, n=N)
        output = torch.empty(B * M, N, device=self.device, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "output must be"):
            torch.ops.mslk.f8f8bf16_rowwise_batched(
                xq, wq, x_scale, w_scale, output=output
            )

    @unittest.skipUnless(torch.cuda.device_count() > 1, "requires two AMD GPUs")
    def test_rejects_output_on_another_device(self) -> None:
        xq, wq, x_scale, w_scale = self._quantized(16, 512, n=256)
        other = (xq.device.index + 1) % torch.cuda.device_count()
        out = torch.empty(16, 256, dtype=torch.bfloat16, device=f"cuda:{other}")
        with self.assertRaisesRegex(RuntimeError, "device"):
            torch.ops.mslk.f8f8bf16_rowwise_out(xq, wq, x_scale, w_scale, out)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "requires two AMD GPUs")
    def test_same_shape_on_every_device(self) -> None:
        # A compiled kernel is loaded into one GPU, so one cached per shape
        # alone would fail on every GPU but the first to run that shape. The
        # current device stays the default throughout.
        torch.manual_seed(0)
        x = torch.randn(2, 48, 512, dtype=torch.bfloat16) * 0.1
        w = torch.randn(2, 256, 512, dtype=torch.bfloat16) * 0.01
        for index in range(torch.cuda.device_count()):
            device = torch.device("cuda", index)
            xq, x_scale = quantize_fp8_row(x.to(device))
            wq, w_scale = quantize_fp8_row(w.to(device))
            ref = self._reference(xq, wq, x_scale, w_scale)
            out = torch.ops.mslk.f8f8bf16_rowwise_batched(xq, wq, x_scale, w_scale)
            self.assertEqual(out.device, device)
            torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-2)
            xq, x_scale, wq, w_scale = xq[0], x_scale[0], wq[0], w_scale[0]
            ref = self._reference(xq, wq, x_scale, w_scale)
            out = torch.empty(48, 256, dtype=torch.bfloat16, device=device)
            torch.ops.mslk.f8f8bf16_rowwise_out(xq, wq, x_scale, w_scale, out)
            for y in (
                torch.ops.mslk.f8f8bf16_rowwise(xq, wq, x_scale, w_scale),
                torch.ops.mslk.f8f8f16_rowwise(xq, wq, x_scale, w_scale),
                out,
            ):
                self.assertEqual(y.device, device)
                torch.testing.assert_close(y.float(), ref, atol=1e-3, rtol=1e-2)


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942", "gfx950")
@unittest.skipUnless(
    is_flydsl_version_at_least(),
    f"requires FlyDSL >= {MIN_FLYDSL_VERSION}, found {flydsl_version()}",
)
class FlyDSLBlockwisePreshuffleGemmTest(unittest.TestCase):
    """Companion of the blockwise mode in ``test_gemm``: exercises the
    ``f8f8bf16_blockwise_preshuffle`` op (B pre-swizzled into the MFMA layout)
    against a pure-torch block-scale reference, including M-tail shapes."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.accelerator.current_accelerator()

    @parameterized.expand(
        [
            (1, 512, 256),  # M-tail: single row
            (33, 512, 256),  # M-tail: ragged
            (256, 128, 256),  # small
            (2048, 256, 4096),  # skinny K
            (2048, 2048, 4096),  # medium
            (4096, 4096, 8192),  # large
        ]
    )
    def test_gemm(self, M: int, K: int, N: int) -> None:
        from mslk.quantize.shuffle import preshuffle_b_mfma

        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device) * 0.1
        w = torch.randn(N, K, dtype=torch.bfloat16, device=self.device) * 0.01
        xq, x_scale = quantize_fp8_block(x, 128, 128)
        wq, w_scale = quantize_fp8_block(
            w, 128, 128, output_device=torch.device(self.device)
        )

        out = torch.ops.mslk.f8f8bf16_blockwise_preshuffle(
            xq, preshuffle_b_mfma(wq), x_scale, w_scale, 128, 128, 128
        )
        ref = (x @ w.T).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1.3e-1, rtol=1.3e-1)


if __name__ == "__main__":
    unittest.main()
