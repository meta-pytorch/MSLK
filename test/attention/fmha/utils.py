# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
# pyre-unsafe

import math
import os
from functools import wraps
from typing import List, Optional, Sequence, Tuple, Type, TypeVar

import numpy as np
import pytest
import torch
from mslk.attention import fmha
from mslk.attention.fmha import Inputs
from mslk.attention.fmha.attn_bias import (
    BlockDiagonalCausalWithOffsetPaddedKeysMask,
    PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
)
from mslk.attention.fmha.attn_bias_utils import (
    pack_kv_cache,
    ref_attention,
    ref_attention_bmhk,
)
from mslk.attention.fmha.triton_splitk import InputsFp8
from mslk.utils.triton.fp8_utils import get_fp8_constants

IN_RE_WORKER: bool = os.environ.get("INSIDE_RE_WORKER") is not None

# Whether a test with an unsupported op should pass or skip.
UNSUPPORTED_OP_PASSES = IN_RE_WORKER

# Whether a test with unsupported hardware should be expunged or skipped.
UNSUPPORTED_HARDWARE_EXPUNGE = IN_RE_WORKER
if UNSUPPORTED_HARDWARE_EXPUNGE:

    def wrong_hardware(condition, reason):
        if condition:

            def decorator(func):
                return None
        else:

            def decorator(func):
                return func

        return decorator
else:
    wrong_hardware = pytest.mark.skipif  # type: ignore  # pyre-ignore
cuda_or_mtia_only = wrong_hardware(
    not torch.cuda.is_available() and not torch.mtia.is_available(),
    reason="requires CUDA or MTIA",
)
cuda_only = wrong_hardware(not torch.cuda.is_available(), reason="requires CUDA")
rocm_only = wrong_hardware(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCM"
)
disable_on_rocm = wrong_hardware(
    not not torch.version.hip, reason="could not be done on ROCM"
)
disable_on_mtia = wrong_hardware(
    torch.mtia.is_available(), reason="Not supported yet on MTIA"
)


# We don't want to compare MTIA output against another MTIA output yet for 2 reasons:
#   1. Some kernels may have bugs, and the reference implementation may share some of
#      the same kernels as the mem_eff implementation. We would then end up comparing
#      a faulty output against another faulty output, which could lead to tests passing
#      when they shouldn't.
#   2. We may run on some emulated devices that can be slower than the CPU implementation,
#      and therefore increase the time it takes to run the tests by a lot.
def use_cpu_ref(device: str):
    return device.startswith("mtia")


def maybe_use_cpu_ref(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        new_args = list(args)
        new_kwargs = kwargs.copy()
        original_device = None

        for key in kwargs:
            if isinstance(kwargs[key], torch.Tensor) and use_cpu_ref(
                kwargs[key].device.type
            ):
                assert original_device is None or kwargs[key].device == original_device
                original_device = kwargs[key].device
                new_kwargs[key] = kwargs[key].cpu()

        for index, arg in enumerate(new_args):
            if isinstance(arg, torch.Tensor) and use_cpu_ref(arg.device.type):
                assert original_device is None or arg.device == original_device
                original_device = arg.device
                new_args[index] = arg.cpu()

        output = fn(*new_args, **new_kwargs)

        if isinstance(output, torch.Tensor) and original_device is not None:
            output = output.to(original_device)

        return output

    return wrapped


def disable_tf32(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        cuda, cudnn = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
            False,
            False,
        )
        try:
            return fn(*args, **kwargs)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
                cuda,
                cudnn,
            )

    return wrapped


ref_attention_for_test = disable_tf32(maybe_use_cpu_ref(ref_attention))
ref_attention_bmhk_for_test = disable_tf32(maybe_use_cpu_ref(ref_attention_bmhk))


def assert_allclose(
    out: Optional[torch.Tensor],
    ref: Optional[torch.Tensor],
    msg: str = "failed",
    atol: float = 1e-8,
    rtol: float = 1e-5,
) -> None:
    assert out is not None, f"{msg}: output Tensor is None"
    assert ref is not None, f"{msg}: reference Tensor is None"
    assert out.shape == ref.shape, f"Shape: {out.shape} (expected: {ref.shape})"
    if out.dtype != ref.dtype:
        raise AssertionError(f"out dtype: {out.dtype}, ref dtype: {ref.dtype}")
    if out.numel() == 0:
        return
    flatten_diff = ((out - ref).abs() - atol - ref.abs() * rtol).flatten()
    max_pos = flatten_diff.argmax()
    max_location = np.unravel_index(int(max_pos), out.shape)
    max_diff = flatten_diff[max_pos]
    num_different = flatten_diff.numel() - torch.count_nonzero(flatten_diff <= 0)
    percentage = num_different / flatten_diff.numel()
    del flatten_diff
    assert torch.allclose(out, ref, rtol=rtol, atol=atol), (
        f"{msg}: "
        f"out={out.flatten()[max_pos]} and ref={ref.flatten()[max_pos]} (diff={max_diff} > 0)"
        f" at {max_location} of shape {tuple(out.shape)} / atol={atol}, rtol={rtol}"
        f"/ total failing elements: {num_different} ({percentage * 100:.3}%)"
    )


def construct_fp8_attention_inputs(
    B: int,
    Mkv: int,
    Mq: int,
    Hkv: int,
    Hq: int,
    K: int,
    page_size: int,
    device: torch.device,
    dtype: torch.dtype,
    randomize_lengths: bool = True,
    use_fp32_scales: bool = False,
    use_symmetric: bool = False,
) -> Tuple[InputsFp8, Inputs, InputsFp8, Inputs]:
    """
    Construct inputs for benchmarks and tests of Triton Split-k attention
    with fused row-wise FP8 dequantization.
    Quantization coefficients are packed as int32 tensors where each
    element contains two fp16 numbers - scales and shifts.
    """
    G = Hq // Hkv
    q = torch.randn(1, B * Mq, Hkv, G, K, dtype=dtype, device=device)
    k = torch.randn(1, B * Mkv, Hkv, 1, K, dtype=dtype, device=device)
    v = torch.randn(1, B * Mkv, Hkv, 1, K, dtype=dtype, device=device)

    # Match the fp8 format the decode kernels dequantize with (gfx950 uses e4m3fn,
    # not fnuz); a mismatch reads the packed bytes as the wrong format -> NaN.
    pt_fp8_dtype = get_fp8_constants()[0]

    qfn = quantize_fp8_symmetric if use_symmetric else quantize_fp8_asymmetric

    k_fp8, k_fp8_scales, k_fp8_shifts = qfn(k.view(-1, K), pt_fp8_dtype=pt_fp8_dtype)
    v_fp8, v_fp8_scales, v_fp8_shifts = qfn(v.view(-1, K), pt_fp8_dtype=pt_fp8_dtype)

    k_fp8, v_fp8 = k_fp8.view(torch.int32), v_fp8.view(torch.int32)

    scale_dtype = torch.float32 if use_fp32_scales else torch.float16
    k_fp8_scales = k_fp8_scales.to(scale_dtype)
    v_fp8_scales = v_fp8_scales.to(scale_dtype)
    k_fp8_shifts = k_fp8_shifts.to(scale_dtype)
    v_fp8_shifts = v_fp8_shifts.to(scale_dtype)

    def _to_expanded_shape(x):
        return x.view(1, B * Mkv, Hkv, 1, -1).expand(1, B * Mkv, Hkv, G, -1)

    k_fp8 = _to_expanded_shape(k_fp8)
    v_fp8 = _to_expanded_shape(v_fp8)

    k_fp8_scales_shifts = _combine_scale_shift(
        k_fp8_scales, k_fp8_shifts, use_fp32_scales
    )
    v_fp8_scales_shifts = _combine_scale_shift(
        v_fp8_scales, v_fp8_shifts, use_fp32_scales
    )

    k_fp8_scales_shifts = (
        _to_expanded_shape(k_fp8_scales_shifts).squeeze(-1).contiguous()
    )
    v_fp8_scales_shifts = (
        _to_expanded_shape(v_fp8_scales_shifts).squeeze(-1).contiguous()
    )

    k_fp8_scales = _to_expanded_shape(k_fp8_scales).squeeze(-1).to(scale_dtype)
    v_fp8_scales = _to_expanded_shape(v_fp8_scales).squeeze(-1).to(scale_dtype)
    k_fp8_shifts = _to_expanded_shape(k_fp8_shifts).squeeze(-1).to(scale_dtype)
    v_fp8_shifts = _to_expanded_shape(v_fp8_shifts).squeeze(-1).to(scale_dtype)

    kv_seqlens = (
        torch.randint(0, Mkv, size=(B,)).tolist() if randomize_lengths else [Mkv] * B
    )

    # HIP kernels unpack stored FP16 coefficients to FP32 before dequantizing.
    # Match reference arithmetic to avoid rounding intermediate results to FP16.
    reference_scale_dtype = torch.float32 if torch.version.hip else scale_dtype
    k_deq = dequantize_fp8_asymmetric(
        k_fp8.view(pt_fp8_dtype),
        k_fp8_scales.to(reference_scale_dtype),
        k_fp8_shifts.to(reference_scale_dtype),
    ).to(dtype)
    v_deq = dequantize_fp8_asymmetric(
        v_fp8.view(pt_fp8_dtype),
        v_fp8_scales.to(reference_scale_dtype),
        v_fp8_shifts.to(reference_scale_dtype),
    ).to(dtype)

    k_deq = k_deq[:, :, :, :1, :].contiguous()
    v_deq = v_deq[:, :, :, :1, :].contiguous()

    attn_bias = BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=[1 for _ in range(B)],
        kv_seqlen=kv_seqlens,
        kv_padding=Mkv,
    )
    inp = InputsFp8(
        query=q,
        key=k_fp8,
        value=v_fp8,
        k_fp8_scale_shift=k_fp8_scales_shifts,
        v_fp8_scale_shift=v_fp8_scales_shifts,
        attn_bias=attn_bias,
    )
    inp_ref = Inputs(
        query=q,
        key=_to_expanded_shape(k_deq),
        value=_to_expanded_shape(v_deq),
        attn_bias=attn_bias,
    )

    # Paged K/V cache
    block_tables, packed_cache_k, packed_cache_v = pack_kv_cache(
        k_deq.view(B, Mkv, Hkv, -1),
        v_deq.view(B, Mkv, Hkv, -1),
        kv_seqlens,
        page_size,
    )
    block_tables_orig, packed_cache_k_orig, packed_cache_v_orig = pack_kv_cache(
        k.view(B, Mkv, Hkv, -1),
        v.view(B, Mkv, Hkv, -1),
        kv_seqlens,
        page_size,
    )
    assert (block_tables_orig == block_tables).all()

    (
        packed_cache_k_fp8,
        packed_k_fp8_scales,
        packed_k_fp8_shifts,
    ) = quantize_fp8_asymmetric(
        packed_cache_k_orig.view(-1, K), pt_fp8_dtype=pt_fp8_dtype
    )
    (
        packed_cache_v_fp8,
        packed_v_fp8_scales,
        packed_v_fp8_shifts,
    ) = quantize_fp8_asymmetric(
        packed_cache_v_orig.view(-1, K), pt_fp8_dtype=pt_fp8_dtype
    )

    total_len_rounded = packed_cache_k_fp8.shape[0] // Hkv

    packed_cache_k_fp8 = packed_cache_k_fp8.view(torch.int32).view(
        1, total_len_rounded, Hkv, -1
    )
    packed_cache_v_fp8 = packed_cache_v_fp8.view(torch.int32).view(
        1, total_len_rounded, Hkv, -1
    )

    packed_k_fp8_scales_shifts = _combine_scale_shift(
        packed_k_fp8_scales, packed_k_fp8_shifts
    )
    packed_v_fp8_scales_shifts = _combine_scale_shift(
        packed_v_fp8_scales, packed_v_fp8_shifts
    )

    def _to_packed_expanded_shape(x):
        return x.reshape(1, total_len_rounded, Hkv, 1, -1).expand(
            1, total_len_rounded, Hkv, Hq // Hkv, -1
        )

    packed_k_fp8_scales_shifts = (
        _to_packed_expanded_shape(packed_k_fp8_scales_shifts).squeeze(-1).contiguous()
    )
    packed_v_fp8_scales_shifts = (
        _to_packed_expanded_shape(packed_v_fp8_scales_shifts).squeeze(-1).contiguous()
    )

    attn_bias_paged = attn_bias.make_paged(
        block_tables=block_tables,
        page_size=page_size,
        paged_type=PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
    )
    inp_bf16_paged = Inputs(
        query=q,
        key=_to_packed_expanded_shape(packed_cache_k),
        value=_to_packed_expanded_shape(packed_cache_v),
        attn_bias=attn_bias_paged,
        output_dtype=torch.bfloat16,
    )
    inp_fp8_paged = InputsFp8(
        query=q,
        key=_to_packed_expanded_shape(packed_cache_k_fp8),
        value=_to_packed_expanded_shape(packed_cache_v_fp8),
        attn_bias=attn_bias_paged,
        k_fp8_scale_shift=packed_k_fp8_scales_shifts,
        v_fp8_scale_shift=packed_v_fp8_scales_shifts,
        output_dtype=torch.bfloat16,
    )

    return inp, inp_ref, inp_fp8_paged, inp_bf16_paged


def _combine_scale_shift(
    scale: torch.Tensor, shift: torch.Tensor, use_fp32_scales: bool = False
) -> torch.Tensor:
    scale_dtype = torch.float32 if use_fp32_scales else torch.float16
    packed_dtype = torch.float32 if use_fp32_scales else torch.int32
    if not use_fp32_scales:
        return (
            torch.concat([scale.unsqueeze(-1), shift.unsqueeze(-1)], dim=-1)
            .flatten(-2)
            .to(scale_dtype)
            .view(packed_dtype)
        )
    else:
        return scale.to(scale_dtype).view(packed_dtype)


def quantize_fp8_asymmetric(
    x: torch.Tensor,
    pt_fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_fp8 = torch.finfo(pt_fp8_dtype).max

    shift = x.mean(dim=1)
    x_centered = x - shift[..., None]

    row_max: torch.Tensor = x_centered.abs().max(dim=-1)[0]
    scale = row_max.to(torch.float32) / max_fp8
    scale = torch.nan_to_num(scale, posinf=1)

    x_quant = (x_centered / scale[..., None]).to(pt_fp8_dtype)
    return x_quant, scale, shift


def quantize_fp8_symmetric(
    x: torch.Tensor,
    pt_fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Symmetrically quantize a tensor to FP8 format.

    Args:
        x: Input tensor to quantize
        pt_fp8_dtype: PyTorch FP8 data type to use

    Returns:
        Tuple of (quantized tensor, scale)
    """
    max_fp8 = torch.finfo(pt_fp8_dtype).max

    # Find the maximum absolute value per row
    row_max: torch.Tensor = x.abs().max(dim=-1)[0]
    # Calculate scale factor to map the max value to max_fp8
    scale = row_max.to(torch.float32) / max_fp8
    scale = torch.nan_to_num(scale, posinf=1)

    # Quantize the tensor
    x_quant = x / scale[..., None]
    x_quant = x_quant.to(pt_fp8_dtype)  # .to(torch.bfloat16)

    return x_quant, scale, torch.zeros_like(scale)


def dequantize_fp8_asymmetric(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    return x.to(scale.dtype) * scale[..., None] + shift[..., None]


def add_q_fp8_to_inputs(
    inp: InputsFp8,
) -> InputsFp8:
    """
    Convert regular Inputs to InputsFp8 with query tensor quantized to FP8.

    Args:
        inp: Regular Inputs object
        pt_fp8_dtype: PyTorch FP8 data type to use (defaults to platform-specific FP8 type)

    Returns:
        InputsFp8 object with quantized query tensor
    """
    inp.quantize_qk_to_fp8 = True
    # Match the fp8 format the decode kernels dequantize with (gfx950 uses e4m3fn,
    # not fnuz); a mismatch reads the packed bytes as the wrong format -> NaN.
    pt_fp8_dtype = get_fp8_constants()[0]
    # Get original query tensor
    q = inp.query

    # Get shape information
    orig_shape = q.shape
    K = orig_shape[-1]

    # Quantize query tensor
    q_fp8, q_fp8_scales, _ = quantize_fp8_symmetric(
        q.view(-1, K), pt_fp8_dtype=pt_fp8_dtype
    )
    # k_fp8, k_fp8_scales = quantize_fp8_symmetric(inp.key.view(-1, K), pt_fp8_dtype=pt_fp8_dtype)
    # v_fp8, v_fp8_scales = quantize_fp8_symmetric(inp.value.view(-1, K)  , pt_fp8_dtype=pt_fp8_dtype)
    # Reshape back to original dimensions
    q_fp8 = q_fp8.view(orig_shape)
    q_fp8_scales = q_fp8_scales.view(orig_shape[:-1]).contiguous()

    # Create new InputsFp8 object
    return InputsFp8(
        query=q_fp8,
        key=inp.key,
        value=inp.value,
        k_fp8_scale_shift=inp.k_fp8_scale_shift,
        v_fp8_scale_shift=inp.v_fp8_scale_shift,
        q_fp8_scale_shift=q_fp8_scales,
        attn_bias=inp.attn_bias,
        output_dtype=torch.bfloat16,
        quantize_qk_to_fp8=True,
    )


compute_capability = (0, 0)
gfx_arch = None
if torch.cuda.is_available():
    compute_capability = torch.cuda.get_device_capability("cuda")
    if torch.version.hip:
        gfx_arch = torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0]
sm75_or_better_only = wrong_hardware(
    # pyrefly: ignore [unsupported-operation]
    torch.version.cuda is not None and compute_capability < (7, 5),
    reason="requires sm75+",
)
sm80_or_better_only = wrong_hardware(
    torch.version.cuda is not None and compute_capability < (8, 0),
    reason="requires sm80+",
)
sm90_or_better_only = wrong_hardware(
    compute_capability < (9, 0),
    reason="requires sm90+",
)
sm100_or_better_only = wrong_hardware(
    compute_capability < (10, 0), reason="requires sm100+"
)
sm100_family_only = wrong_hardware(
    not ((10, 0) <= compute_capability <= (11, 0)),
    reason="requires sm100/sm103/sm107/sm110 (tcgen05)",
)
skip_if_sm100_or_better = wrong_hardware(
    compute_capability >= (10, 0), reason="not supported on Blackwell"
)

skip_if_rocm = wrong_hardware(
    torch.version.hip is not None, reason="not supported on ROCm"
)
try:
    import triton

    TRITON_CANNOT_DEQUANT = triton.__version__[:4] < "3.0."
except ImportError:
    TRITON_CANNOT_DEQUANT = True
skip_if_triton_cannot_dequant = wrong_hardware(
    TRITON_CANNOT_DEQUANT, reason="Triton cannot dequantize"
)
_devices = ["cpu"]
_devices += ["cuda"] if torch.cuda.is_available() else []

try:
    import mtia.host_runtime.torch_mtia.dynamic_library  # noqa  # type: ignore

    # torch.mtia.is_available() will not work here, since test collection can be done
    # on a machine without MTIA devices
    _devices.append("mtia")
except (ImportError, OSError):
    # Failed to load MTIA libraries, so just keep going without MTIA devices
    pass

T = TypeVar(
    "T", Type[fmha.common.AttentionFwOpBase], Type[fmha.common.AttentionBwOpBase]
)


def _filter_unsupported_ops(ops: Sequence[T]) -> List[T]:
    return [
        op
        for op in ops
        if (
            "cpu" in op.SUPPORTED_DEVICES
            or "mtia" in op.SUPPORTED_DEVICES
            or (
                op.CUDA_MINIMUM_COMPUTE_CAPABILITY <= compute_capability
                and (
                    (max_cap := op.CUDA_MAXIMUM_COMPUTE_CAPABILITY) is None
                    or max_cap >= compute_capability
                )
                and (
                    gfx_arch is None
                    or (archs := op.get_supported_gfx_archs()) is None
                    or gfx_arch in archs
                )
            )
        )
        and op.is_available()
    ]


def nanify_oob_seqlen(x: torch.Tensor) -> torch.Tensor:
    align_to = 256
    if x.shape[1] % align_to == 0:
        return x
    pad = [0, 0] * x.ndim
    pad[-3] = align_to - (x.shape[1] % align_to)
    x_pad = torch.nn.functional.pad(x, pad, value=math.nan)
    return x_pad[:, : x.shape[1]]


@pytest.fixture(params=[False, True], ids=["default", "deterministic"])
def deterministic_mode(request):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(request.param)
    try:
        yield request.param
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture
def ck_tile_ops(monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm gfx1250")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        pytest.skip("requires gfx1250")
    assert fmha.ck_tile.FwOp.is_available()
    assert fmha.ck_tile.BwOp.is_available()
    monkeypatch.setattr(fmha.dispatch, "justknobs_check", lambda *args, **kwargs: True)

    return fmha.ck_tile.FwOp, fmha.ck_tile.BwOp
