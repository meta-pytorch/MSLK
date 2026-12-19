# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
# pyre-unsafe
# pyre-ignore-all-errors[29]

import logging
import math
import unittest.mock
from contextlib import nullcontext
from dataclasses import replace
from typing import List, Optional, Tuple, Type

import pytest
import torch

try:
    from mtia.re.re_unittest_lib import init_mtia_device  # type: ignore

    init_mtia_device()
except ImportError:
    # Failed to load MTIA libraries, so just keep going without MTIA devices
    pass

from mslk.attention import fmha
from mslk.attention.fmha import ALL_BW_OPS, ALL_FW_OPS, dispatch as fmha_dispatch
from mslk.attention.fmha.attn_bias_utils import pack_kv_cache
from mslk.attention.fmha.common import AttentionFwOpBase, pack_fp8_tensorwise_per_head
from mslk.attention.fmha.dispatch import _dispatch_fw_priority_list, _usage_seen
from mslk.attention.fmha.unbind import get_stack_strides, stack_or_none, unbind
from mslk.attention.fmha.utils.op_common import _get_storage_base
from scipy.stats import binomtest  # type: ignore
from torch.utils.checkpoint import checkpoint

from . import utils
from .case_generation import (
    _generate_op_device_dtype_biasT_B_Mq_Mkv_H_K_Kv,
    create_tensors,
    sample_random_supported_fw,
)
from .utils import (
    _filter_unsupported_ops,
    add_q_fp8_to_inputs,
    assert_allclose,
    compute_capability,
    construct_fp8_attention_inputs,
    cuda_only,
    cuda_or_mtia_only,
    disable_on_mtia,
    disable_on_rocm,
    disable_tf32,
    ref_attention_bmhk_for_test,
    ref_attention_for_test,
    rocm_only,
    skip_if_sm100_or_better,
    skip_if_triton_cannot_dequant,
    sm100_or_better_only,
    sm75_or_better_only,
    sm80_or_better_only,
    sm90_or_better_only,
    TRITON_CANNOT_DEQUANT,
    UNSUPPORTED_OP_PASSES,
)

pytest_plugins = [utils.__name__]

logger = logging.getLogger(__file__)

ALL_FW_OPS = _filter_unsupported_ops(ALL_FW_OPS)
ALL_BW_OPS = _filter_unsupported_ops(ALL_BW_OPS)

parametrize_opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv = pytest.mark.parametrize(
    "opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv",
    **_generate_op_device_dtype_biasT_B_Mq_Mkv_H_K_Kv(ALL_FW_OPS),
)


def _block_diag_reshape_lse(
    lse: torch.Tensor, q_seqinfo: fmha.attn_bias._SeqLenInfo
) -> torch.Tensor:
    """LSE can be padded, let's remove the padding"""
    parts = []
    for slice, (start, end) in zip(lse.unbind(0), q_seqinfo.intervals()):
        parts.append(slice[:, : end - start])
    return torch.cat(parts, dim=1).unsqueeze(0)


@disable_tf32
@parametrize_opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv
def test_logsumexp(opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv):
    (
        op,
        device,
        dtype,
        bias_type,
        batch_size,
        q_len,
        kv_len,
        h,
        k,
        kv,
    ) = opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv

    if op is fmha.ck.FwOp:
        if issubclass(
            bias_type,
            (
                fmha.attn_bias.PagedBlockDiagonalPaddedKeysMask,
                fmha.attn_bias.PagedBlockDiagonalGappyKeysMask,
            ),
        ):
            if UNSUPPORTED_OP_PASSES:
                return
            pytest.skip(
                "With ck.FwOp Paged-KVCache has some problem with forward training!"
            )

    try:
        query, key, value, attn_bias = create_tensors(
            *opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv,
            fmt="BMHK",
        )
    except pytest.skip.Exception as e:
        if UNSUPPORTED_OP_PASSES:
            logger.warning(f"Skipping {opFW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv}: {e}")
            return
        raise

    _out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        query,
        key,
        value,
        op=op,
        attn_bias=attn_bias,
    )
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    attn = (query.float() / k**0.5) @ key.float().transpose(-2, -1)
    if attn_bias is not None:
        if isinstance(
            attn_bias,
            fmha.attn_bias.AttentionBias,
        ):
            bias_shape = (1, 1, query.shape[2], key.shape[2])
            tensor_bias = attn_bias.materialize(
                bias_shape,
                device=query.device,
                dtype=torch.float32,
            )
        else:
            assert type(attn_bias) is torch.Tensor
            tensor_bias = attn_bias
        attn = attn + tensor_bias.float()
    ref_lse = attn.logsumexp(-1)
    if isinstance(attn_bias, fmha.attn_bias.VARLEN_BIASES):
        # Convert to packed format if not already the case
        if not op.VARLEN_LSE_PACKED:
            lse = _block_diag_reshape_lse(lse, attn_bias.q_seqinfo)
    if op is fmha.cutlass.FwOp:
        # CUTLASS kernel pads the last dimension of LSE to 32
        lse = lse[:, :, : ref_lse.shape[2]]
    if op in (fmha.ck.FwOp, fmha.ck_tile.FwOp, fmha.flydsl.FwOp):
        # Large LSE values need a relative tolerance for accumulated rounding error.
        if op is fmha.flydsl.FwOp and kv_len >= 256:
            # At scale=3, the actual KV length >= 256 hits the f16/bf16 LSE floor
            # (see test_forward). Expect ONLY the numerical comparison to fail;
            # re-raise shape/dtype assertions ("total failing elements" is unique to
            # assert_allclose's numerical message) so real regressions surface.
            try:
                assert_allclose(lse, ref_lse, atol=2e-4, rtol=2e-4)
            except AssertionError as e:
                # Only a finite numerical mismatch is the expected precision floor;
                # a NaN/Inf LSE or a shape/dtype error must surface, not be hidden.
                if (
                    "total failing elements" not in str(e)
                    or not torch.isfinite(lse).all()
                ):
                    raise
                pytest.xfail("f16/bf16 LSE precision floor at kv_len>=256, scale=3")
        else:
            assert_allclose(lse, ref_lse, atol=2e-4, rtol=2e-4)
    else:
        assert_allclose(lse, ref_lse, atol=2e-4)


@cuda_or_mtia_only
@pytest.mark.parametrize(
    "op",
    _filter_unsupported_ops(
        [
            fmha.cutlass.FwOp,
            fmha.cutlass_blackwell.FwOp,
            fmha.flash.FwOp,
            fmha.flash_mtia.FwOp,
        ]
    ),
)
def test_logsumexp_mqa(op: Type[AttentionFwOpBase]):
    device = torch._C._get_accelerator().type

    if device not in op.SUPPORTED_DEVICES:
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip(f"{op} is not supported on {device}")

    dtype = torch.float16
    s = 3
    query = torch.randn([1, 1, 32, 128], dtype=dtype, device=device) * s
    key = (torch.randn([1, 16, 1, 128], dtype=dtype, device=device) * s).expand(
        -1, -1, 32, -1
    )
    value = (torch.randn([1, 16, 1, 128], dtype=dtype, device=device) * s).expand(
        -1, -1, 32, -1
    )
    assert key.stride(2) == 0

    _, lse = fmha.memory_efficient_attention_forward_requires_grad(
        query,
        key,
        value,
        op=op,
    )
    query, key, value = [x[0].transpose(0, 1) for x in [query, key, value]]
    attn = (query.float() / query.shape[-1] ** 0.5) @ key.float().transpose(-2, -1)
    ref_lse = attn.logsumexp(-1)
    assert_allclose(lse[0, :, 0], ref_lse[:, 0], atol=2e-4)


def _vec_binom_test(x, n, p):
    """
    vectorized implementation of scipy.stats.binom_test
    this makes our tests much faster
    reference: https://github.com/scipy/scipy/blob/v1.8.0/scipy/stats/_morestats.py#L2609-L2702
    """
    import numpy as np
    from scipy.stats import distributions

    x = np.atleast_1d(x)
    d = distributions.binom.pmf(x, n, p)[:, None]
    rerr = 1 + 1e-7
    # x < p * n case
    i = np.arange(np.ceil(p * n), n + 1)
    y = np.sum(distributions.binom.pmf(i, n, p) <= d * rerr, axis=1)
    pval1 = distributions.binom.cdf(x, n, p) + distributions.binom.sf(n - y, n, p)

    # other case
    i = np.arange(np.floor(p * n) + 1)
    y = np.sum(distributions.binom.pmf(i, n, p) <= d * rerr, axis=1)
    pval2 = distributions.binom.cdf(y - 1, n, p) + distributions.binom.sf(x - 1, n, p)

    pval = np.where(x < p * n, pval1, pval2)
    pval = np.minimum(1.0, pval)
    return pval


def _get_drop_mask(op, batch_size, q_len, kv_len, p, device):
    assert op == fmha.ck.FwOp, f"Op {op.NAME} does not expose dropout mask"
    dev = torch.device(device)
    dev_index = dev.index if dev.index is not None else 0
    # rand_uniform is a uint8 tensor, allocated on the device from dims.
    rand_uniform = torch.ops.xformers._ck_rand_uniform(
        p, batch_size, 1, q_len, kv_len, dev_index
    )
    mask = (rand_uniform <= int((1.0 - p) * 255.0)).to(torch.float32)
    mask = mask.reshape(batch_size, q_len, kv_len)

    return mask


@rocm_only
@pytest.mark.parametrize("attn_bias", [None, fmha.attn_bias.LowerTriangularMask()])
@pytest.mark.parametrize("seed", [42, 124])
@pytest.mark.parametrize("p", [0.3, 0.7])
@pytest.mark.parametrize("k_len", [32])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("kv_len", [3, 15, 32, 33, 65])
@pytest.mark.parametrize("q_len", [2, 33])
def test_dropout_ck(q_len, kv_len, batch_size, k_len, p, seed, attn_bias):
    op = fmha.ck.FwOp
    device = "cuda"
    scale = 3

    dtype = torch.float16

    query = torch.randn((batch_size, q_len, k_len), device=device, dtype=dtype) * scale
    key = torch.randn((batch_size, kv_len, k_len), device=device, dtype=dtype) * scale
    value = torch.randn((batch_size, kv_len, k_len), device=device, dtype=dtype) * scale

    inputs_for_support_check = fmha.Inputs(query, key, value, attn_bias, p, None)
    if not op.supports(inputs_for_support_check):
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip(f"{op.NAME}: unsupported input")

    torch.manual_seed(seed)
    out = fmha.memory_efficient_attention(
        query, key, value, attn_bias, p, op=(op, None)
    )

    torch.manual_seed(seed)
    out2 = fmha.memory_efficient_attention(
        query, key, value, attn_bias, p, op=(op, None)
    )

    assert_allclose(out, out2, "dropout reproducibility")

    torch.manual_seed(seed)
    mask = _get_drop_mask(op, batch_size, q_len, kv_len, p, device)
    ref = ref_attention_for_test(query, key, value, attn_bias, mask, p)

    if dtype is torch.float:
        assert_allclose(out, ref, atol=2e-4)
    else:
        assert_allclose(out.float(), ref, atol=2.8e-2)

    num_trials = 1000
    p_val_tol = 1e-6
    keep_prob = 1 - p
    masks = []
    for _ in range(num_trials):
        mask = _get_drop_mask(op, batch_size, q_len, kv_len, p, device)
        masks.append(mask.clone().cpu())
    masks = torch.stack(masks, dim=0)
    p_value = binomtest(int(masks.sum()), masks.numel(), p=keep_prob).pvalue
    assert p_value > p_val_tol, p_value
    masks = masks.sum(0).flatten()
    p_values = _vec_binom_test(masks, num_trials, p=keep_prob)
    assert all(p_values > p_val_tol)


@rocm_only
@pytest.mark.parametrize("p", [0.000001, 0.3, 0.7])
@pytest.mark.parametrize("k", [16, 64, 128])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("kv_len", [3, 248, 256])
@pytest.mark.parametrize("q_len", [3, 248, 256])
def test_dropout_backward_ck(q_len, kv_len, batch_size, k, p):
    op = fmha.ck.FwOp
    dtype = torch.float16
    if not fmha.ck.BwOp.is_available():
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip()

    scale = 3
    device = "cuda"
    query = torch.randn((batch_size, q_len, k), device=device, dtype=dtype) * scale
    key = torch.randn((batch_size, kv_len, k), device=device, dtype=dtype) * scale
    value = torch.randn((batch_size, kv_len, k), device=device, dtype=dtype) * scale

    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)

    grad_out = torch.ones_like(query)

    assert op.supports(fmha.Inputs(query=query, key=key, value=value, p=p))

    seed = 42
    torch.manual_seed(seed)
    out = fmha.memory_efficient_attention(query, key, value, p=p, op=(op, None))

    out.backward(grad_out)

    grad_q = query.grad
    grad_k = key.grad
    grad_v = value.grad

    query.grad = None
    key.grad = None
    value.grad = None

    torch.manual_seed(seed)
    mask = _get_drop_mask(op, batch_size, q_len, kv_len, p, device)

    ref = ref_attention_for_test(query, key, value, None, mask, p)
    ref.backward(grad_out)

    atol, rtol = (
        fmha.AttentionBwOpBase.ERROR_ATOL[dtype],
        fmha.AttentionBwOpBase.ERROR_RTOL[dtype],
    )
    assert_allclose(
        grad_v,
        value.grad,
        "grad_v",
        atol=atol,
        rtol=rtol,
    )
    # TODO: Investigate why precision is worse
    if dtype in [torch.float16, torch.bfloat16]:
        atol = atol * 2 + 0.15
        rtol = rtol * 2
    assert_allclose(
        grad_q,
        query.grad,
        "grad_q",
        atol=atol,
        rtol=rtol,
    )
    assert_allclose(
        grad_k,
        key.grad,
        "grad_k",
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.parametrize("fmt", ["BMK", "BMHK"])
@pytest.mark.parametrize("op_bw", ALL_BW_OPS)
def test_lowlevel_api_shapes(op_bw, fmt):
    device = torch.accelerator.current_accelerator()
    query = torch.randn([1, 32, 8, 128], dtype=torch.float16, device=device)
    key = torch.randn([1, 32, 8, 128], dtype=torch.float16, device=device)
    value = torch.randn([1, 32, 8, 128], dtype=torch.float16, device=device)
    attn_bias = None

    grad_out = torch.ones_like(query)
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)

    inputs = fmha.Inputs(query=query, key=key, value=value, attn_bias=attn_bias)
    op_fw = sample_random_supported_fw(
        inputs, ALL_FW_OPS, seed=f"{op_bw.NAME}{query.shape}", op_bw=op_bw
    )
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        query, key, value, attn_bias, op=op_fw
    )
    assert out.ndim == query.ndim
    dq, dk, dv = fmha.memory_efficient_attention_backward(
        grad_out, out, lse, query, key, value, attn_bias, op=op_bw
    )
    assert dq.shape == query.shape
    assert dk.shape == key.shape
    assert dv.shape == value.shape


@disable_on_rocm
@cuda_only
@pytest.mark.parametrize("op", ALL_FW_OPS)
def test_cuda_streams(
    op,
):
    dtype = torch.float16
    query = torch.randn([1, 32, 8, 128], dtype=dtype, device="cuda")
    key = torch.randn([1, 32, 8, 128], dtype=dtype, device="cuda")
    value = torch.randn([1, 32, 8, 128], dtype=dtype, device="cuda")

    s_hipri = torch.cuda.Stream(priority=-1)
    s_lopri = torch.cuda.Stream(priority=0)
    torch.cuda.synchronize()
    with torch.cuda.stream(s_lopri):
        torch.cuda._sleep(100_000_000)  # wait 100m cycles
        query *= 2
    s_hipri.wait_stream(s_lopri)
    with torch.cuda.stream(s_hipri):
        # If the kernel is scheduled in the main stream
        # `query * 2` has not been executed yet
        out = fmha.memory_efficient_attention(query, key, value, op=(op, None))
    # Test that `s_lopri` is still sleeping
    # and that `query *= 2` has not been executed yet
    query2_main_stream = query * 2
    torch.cuda.synchronize()
    # TODO: Figure out why this is failing sometimes
    # The sleep timer seems to be high enough already ...
    # assert torch.allclose(query2_main_stream, query), "Need to increase sleep time"
    del query2_main_stream

    ref = ref_attention_for_test(query, key, value)
    assert out.shape == ref.shape, out.shape

    assert_allclose(
        out.float(),
        ref.float(),
        atol=op.ERROR_ATOL[dtype],
        rtol=op.ERROR_RTOL.get(dtype, 1e-5),
    )


@disable_tf32
@pytest.mark.parametrize("op_bw", ALL_BW_OPS)
def test_custom_scale(op_bw):
    p = 0.0
    scale = 0.1

    q_len = kv_len = 32
    k = Kv = 128
    H = 8
    B = 1
    torch.manual_seed(q_len + kv_len + k)
    dtype = torch.float16
    query = torch.randn([8, 32, 128], dtype=dtype, device="cuda")
    key = torch.randn([8, 32, 128], dtype=dtype, device="cuda")
    value = torch.randn([8, 32, 128], dtype=dtype, device="cuda")
    attn_bias = None
    inputs = fmha.Inputs(
        query=query, key=key, value=value, attn_bias=attn_bias, scale=scale
    )
    op_fw = sample_random_supported_fw(
        inputs, ALL_FW_OPS, seed=q_len * k + kv_len * k, op_bw=op_bw
    )
    grad_out = query.new_ones(B * H, q_len, Kv)
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)

    reasons = op_fw.not_supported_reasons(inputs)
    if reasons:
        pytest.fail(f"{op_fw.NAME}: unsupported ({'/'.join(reasons)})")
    reasons = op_bw.not_supported_reasons(inputs)
    if reasons:
        pytest.fail(f"{op_bw.NAME}: unsupported ({'/'.join(reasons)})")

    # NOTE: we still need to scale the inputs to not blowup
    # the pre-softmax values (numerical stability)
    s = k**-0.5
    out = fmha.memory_efficient_attention(
        query * s, key, value, attn_bias, p, scale, op=(op_fw, op_bw)
    )
    out.backward(grad_out)
    grad_q, grad_k, grad_v = query.grad, key.grad, value.grad
    query.grad = key.grad = value.grad = None

    ref = ref_attention_for_test(query * s, key, value, attn_bias, None, p, scale)
    ref.backward(grad_out)
    ref_grad_q, ref_grad_k, ref_grad_v = query.grad, key.grad, value.grad
    query.grad = key.grad = value.grad = None

    atol = op_fw.ERROR_ATOL[dtype]
    rtol = op_fw.ERROR_RTOL[dtype]
    assert_allclose(out.float(), ref.float(), "out", atol=atol, rtol=rtol)
    atol = op_bw.ERROR_ATOL[dtype]
    rtol = op_bw.ERROR_RTOL[dtype]
    assert_allclose(grad_q, ref_grad_q, "grad_q", atol=atol, rtol=rtol)
    assert_allclose(grad_k, ref_grad_k, "grad_k", atol=atol, rtol=rtol)
    assert_allclose(grad_v, ref_grad_v, "grad_v", atol=atol, rtol=rtol)


def apply_attention(query, key, value, attn_bias, op_fw, proj):
    x = fmha.memory_efficient_attention(
        query, key, value, attn_bias=attn_bias, op=(op_fw, None)
    )
    x = proj(x)
    return x


# TODO: Enable this for MTIA
# MTIA doesn't support this yet
@disable_on_mtia
@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize(
    "op",
    [op for op in ALL_FW_OPS if op not in [fmha.triton_splitk.FwOp, fmha.ck.FwOp]],
)
def test_grad_checkpointing(
    op,
    use_reentrant,
):
    fmt = "BMHK"
    dtype = torch.float16
    k = 128
    query = torch.randn([1, 32, 8, k], dtype=dtype, device="cuda")
    key = torch.randn([1, 32, 8, k], dtype=dtype, device="cuda")
    value = torch.randn([1, 32, 8, k], dtype=dtype, device="cuda")
    qkv = None

    if (
        fmt == "BMHK"
        and query.shape[3] == value.shape[3]
        and query.shape[1] == value.shape[1]
    ):
        qkv = torch.stack([query, key, value], 2)
        qkv.requires_grad_(True)
        # bm3hk -> 3 x bmhk
        query, key, value = unbind(qkv, 2)
        assert not query.is_contiguous()

    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)

    proj = torch.nn.Linear(k, k, device="cuda", dtype=dtype)

    x = query
    for _ in range(5):
        x = checkpoint(
            apply_attention,
            x,
            key,
            value,
            None,  # attn_bias
            op,
            proj,
            use_reentrant=use_reentrant,
        )
    x.mean().backward()


@pytest.mark.parametrize("op", ALL_FW_OPS, ids=[op.NAME for op in ALL_FW_OPS])
def test_unsupported_cpu(op: Type[fmha.AttentionFwOpBase]):
    q = torch.empty([1, 1, 1, 32])
    with pytest.raises(ValueError):
        fmha.memory_efficient_attention(q, q, q, op=(op, None))


@cuda_only
@pytest.mark.parametrize("op", ALL_FW_OPS, ids=[op.NAME for op in ALL_FW_OPS])
def test_unsupported_stride_lastdim(op: Type[fmha.AttentionFwOpBase]):
    K = max(op.SUPPORTED_MIN_K, 32)
    q = torch.empty([1, 1, K, 4], device="cuda", dtype=torch.float16).permute(
        0, 3, 1, 2
    )

    try:
        fmha.memory_efficient_attention(q, q, q, op=(op, None))
    except ValueError as e:
        if "Only work on pre-MLIR triton for now" in str(e):
            pytest.skip("Only work on pre-MLIR triton for now")
        q = q.contiguous()
        fmha.memory_efficient_attention(q, q, q, op=(op, None))


@cuda_only
@pytest.mark.parametrize("op", ALL_FW_OPS, ids=[op.NAME for op in ALL_FW_OPS])
def test_unsupported_stride_alignment(op: Type[fmha.AttentionFwOpBase]):
    K = max(op.SUPPORTED_MIN_K, 32)
    q = torch.empty([1, 2, 1, K + 1], device="cuda", dtype=torch.float16)[:, :, :, :K]

    try:
        fmha.memory_efficient_attention(q, q, q, op=(op, None))
    except ValueError as e:
        if "Only work on pre-MLIR triton for now" in str(e):
            pytest.skip("Only work on pre-MLIR triton for now")
        q = q.contiguous()
        fmha.memory_efficient_attention(q, q, q, op=(op, None))


@cuda_only
@pytest.mark.parametrize("misaligned_arg", ["query", "key", "value"])
def test_unsupported_outer_stride_alignment(misaligned_arg: str):
    # stride=(2176, 68, 1088, 1): stride(-2) % 8 == 0, but stride(1) % 8 != 0
    unaligned = torch.empty([2, 2, 16, 68], device="cuda", dtype=torch.float16)[
        ..., :64
    ].transpose(1, 2)
    aligned = torch.empty([2, 16, 2, 64], device="cuda", dtype=torch.float16)
    tensors = {"query": aligned, "key": aligned, "value": aligned}
    tensors[misaligned_arg] = unaligned
    inp = fmha.Inputs(**tensors)

    for op in (fmha.flash.FwOp, fmha.flash.BwOp):
        reasons = op.not_supported_reasons(inp)
        assert any(f"{misaligned_arg}.stride(1) % 8 != 0" in r for r in reasons), (
            reasons
        )


@sm75_or_better_only
@cuda_only
def test_unsupported_dropout_combine_flash_cutlass() -> None:
    q = torch.empty(
        [1, 4, 1, 16], device="cuda", dtype=torch.float16, requires_grad=True
    )
    with pytest.raises(ValueError):
        fmha.memory_efficient_attention(
            q, q, q, p=0.1, op=(fmha.cutlass.FwOp, fmha.flash.BwOp)
        )
    with pytest.raises(ValueError):
        fmha.memory_efficient_attention(
            q, q, q, p=0.1, op=(fmha.flash.FwOp, fmha.cutlass.BwOp)
        )


def test_attn_bias_causal() -> None:
    m = -math.inf
    causal_mask = torch.tensor([[0, m], [0, 0], [0, 0]])
    tensor_bias = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    attn_bias = fmha.attn_bias.LowerTriangularMask()
    assert_allclose(
        attn_bias.materialize(tuple(causal_mask.shape)), causal_mask, "causal"
    )
    attn_bias = attn_bias.add_bias(tensor_bias)
    assert_allclose(
        attn_bias.materialize(tuple(causal_mask.shape)),
        tensor_bias + causal_mask,
        "causal+tensor_bias",
    )


def test_attn_bias_torch_tensor() -> None:
    tensor_bias = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    attn_bias = fmha.attn_bias.LowerTriangularMaskWithTensorBias(tensor_bias)
    m = -math.inf
    causal_bias = torch.tensor([[0, m, m], [0, 0, m]])
    assert_allclose(
        attn_bias.materialize((2, 3)), causal_bias + tensor_bias, "tensor_bias+causal"
    )


def test_attn_bias_blockdiag() -> None:
    queries = [
        torch.randn([1, 3, 1, 8]),
        torch.randn([1, 2, 1, 8]),
        torch.randn([1, 5, 1, 8]),
    ]
    attn_bias, q = fmha.attn_bias.BlockDiagonalMask.from_tensor_list(queries)

    # Verify mask
    as_tensor = attn_bias.materialize((10, 10))
    assert int((as_tensor != -math.inf).sum().item()) == 3 * 3 + 2 * 2 + 5 * 5
    assert_allclose(as_tensor[0:3, 0:3], torch.zeros([3, 3]), "batch0")
    assert_allclose(as_tensor[3:5, 3:5], torch.zeros([2, 2]), "batch1")
    assert_allclose(as_tensor[5:, 5:], torch.zeros([5, 5]), "batch2")

    # Verify we can split it back
    queries2 = attn_bias.split(q)
    assert len(queries) == len(queries2)
    for q1, q2 in zip(queries, queries2):
        assert_allclose(q1, q2)


def test_attn_bias_blockdiag_batched() -> None:
    queries = [
        torch.randn([1, 3, 1, 8]),
        torch.randn([3, 2, 1, 8]),
        torch.randn([1, 5, 1, 8]),
    ]
    attn_bias, q = fmha.attn_bias.BlockDiagonalMask.from_tensor_list(queries)

    # Verify mask
    as_tensor = attn_bias.materialize((14, 14))
    assert int((as_tensor != -math.inf).sum().item()) == 3 * 3 + 3 * 2 * 2 + 5 * 5
    assert_allclose(as_tensor[0:3, 0:3], torch.zeros([3, 3]), "batch0")
    assert_allclose(as_tensor[3:5, 3:5], torch.zeros([2, 2]), "batch1.0")
    assert_allclose(as_tensor[5:7, 5:7], torch.zeros([2, 2]), "batch1.1")
    assert_allclose(as_tensor[7:9, 7:9], torch.zeros([2, 2]), "batch1.2")
    assert_allclose(as_tensor[9:, 9:], torch.zeros([5, 5]), "batch2")

    # Verify we can split it back
    queries2 = attn_bias.split(q)
    assert len(queries) == len(queries2)
    for q1, q2 in zip(queries, queries2):
        assert_allclose(q1, q2)


def test_attn_bias_blockdiag_crossattn_causal() -> None:
    # Q / KV have different seqlen
    list_q = [
        torch.randn([1, 3, 1, 8]),
        torch.randn([2, 1, 1, 8]),
    ]
    list_k = [
        torch.randn([1, 2, 1, 8]),
        torch.randn([2, 3, 1, 8]),
    ]

    attn_bias, q, k, _ = fmha.attn_bias.BlockDiagonalMask.from_tensor_lists_qkv(
        list_q, list_k
    )

    # Verify mask
    as_tensor = attn_bias.materialize((q.shape[1], k.shape[1]))
    assert int((as_tensor != -math.inf).sum().item()) == 3 * 2 + 2 * 3 * 1
    assert_allclose(as_tensor[0:3, 0:2], torch.zeros([3, 2]), "batch0")
    assert_allclose(as_tensor[3:4, 2:5], torch.zeros([1, 3]), "batch1.0")
    assert_allclose(as_tensor[4:, 5:], torch.zeros([1, 3]), "batch1.1")

    # Also test causal version
    as_tensor = attn_bias.make_causal().materialize((q.shape[1], k.shape[1]))
    assert_allclose(
        as_tensor[3:4, 2:5],
        fmha.attn_bias.LowerTriangularMask().materialize((1, 3)),
        "batch1.0[causal]",
    )

    # Verify we can split it back
    list_q2 = attn_bias.split_queries(q)
    assert len(list_q) == len(list_q2)
    for q1, q2 in zip(list_q, list_q2):
        assert_allclose(q1, q2)
    with pytest.raises(ValueError):
        attn_bias.split_queries(k)
    list_k2 = attn_bias.split_kv(k)
    assert len(list_k) == len(list_k2)
    for k1, k2 in zip(list_k, list_k2):
        assert_allclose(k1, k2)


def test_attn_bias_blockdiag_crossattn_causal_with_prefix_qk_cond() -> None:
    list_q = [
        torch.randn([1, 3, 1, 8]),
    ]
    list_k = [
        torch.randn([1, 2, 1, 8]),
    ]
    attn_bias, q, k, _ = fmha.attn_bias.BlockDiagonalMask.from_tensor_lists_qkv(
        list_q, list_k
    )
    with pytest.raises(ValueError):
        attn_bias.make_causal_from_bottomright()


def test_attn_bias_blockdiag_crossattn_causal_with_prefix() -> None:
    # Q / KV have different seqlen
    list_q = [
        torch.randn([1, 2, 1, 8]),
        torch.randn([2, 2, 1, 8]),
    ]
    list_k = [
        torch.randn([1, 2, 1, 8]),
        torch.randn([2, 5, 1, 8]),
    ]

    attn_bias, q, k, _ = fmha.attn_bias.BlockDiagonalMask.from_tensor_lists_qkv(
        list_q, list_k
    )
    as_tensor = attn_bias.make_causal_from_bottomright().materialize(
        (q.shape[1], k.shape[1])
    )
    m = -math.inf
    assert_allclose(
        as_tensor[0:2, 0:2],
        torch.tensor([[0, m], [0, 0]], dtype=torch.float32),
        "batch1.1[causal_with_prefix]",
    )
    assert_allclose(
        as_tensor[2:4, 2:7],
        torch.tensor([[0, 0, 0, 0, m], [0, 0, 0, 0, 0]], dtype=torch.float32),
        "batch2.1[causal_with_prefix]",
    )
    assert_allclose(
        as_tensor[4:6, 7:12],
        torch.tensor([[0, 0, 0, 0, m], [0, 0, 0, 0, 0]], dtype=torch.float32),
        "batch2.2[causal_with_prefix]",
    )


@cuda_only
def test_attn_bias_padded() -> None:
    bsize, n_heads, d, padding = 8, 3, 8, 32
    torch.manual_seed(0)

    # Q / KV have different seqlen
    k = torch.randn((bsize, padding, n_heads, d), device="cuda", dtype=torch.float16)
    k_seqlen = [5, 8, 7, 1, 9, 3, 12, 32]
    other = bsize - 1
    v = torch.randn((bsize, padding, n_heads, d), device="cuda", dtype=torch.float16)
    n_q_first = 4
    q = [
        torch.randn((1, n_q_first, n_heads, d), device="cuda", dtype=torch.float16),
        torch.randn((1, other, n_heads, d), device="cuda", dtype=torch.float16),
    ]
    q_cat = torch.cat([x.view(1, -1, n_heads, d) for x in q], dim=1)
    q_seqlen = [n_q_first] + [1] * other

    attn_bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=q_seqlen,
        kv_seqlen=k_seqlen,
        kv_padding=padding,
    )

    v = v.view(1, -1, n_heads, d)
    k = k.view(1, -1, n_heads, d)

    scores = (q_cat.transpose(1, 2) @ k.transpose(1, 2).transpose(2, 3)).float()
    assert not scores.isnan().any()
    mask = torch.full_like(scores, -float("inf"))
    for i, (slen, qlen) in enumerate(zip(k_seqlen, q_seqlen)):
        kseq_start = i * padding
        qstart = sum(q_seqlen[:i])
        mask[:, :, qstart : qstart + qlen, kseq_start : kseq_start + slen] = torch.triu(
            mask[:, :, qstart : qstart + qlen, kseq_start : kseq_start + slen].float(),
            diagonal=1 + slen - qlen,
        ).float()

    scores += mask
    assert not scores.isnan().any()
    # 1,3,10,8 @ 1,3,8,256 -> 1,3,10,256
    scores = torch.nn.functional.softmax(scores, -1).half()
    # torch.Size([1, 3, 3, 32]) @ torch.Size([1, 3, 32, 8])
    output = scores @ v.transpose(1, 2)  # 1,3,10,256 @ 1,3,256, 8 -> 1,3,10,8
    output = output.transpose(1, 2).contiguous()

    fmha_output = fmha.memory_efficient_attention_forward(
        q_cat, k, v, attn_bias, scale=1.0
    )

    # assert torch.allclose(output, fmha_output)
    assert_allclose(
        output,
        fmha_output,
        atol=fmha.cutlass.FwOp.ERROR_ATOL[torch.float16],
        rtol=fmha.cutlass.FwOp.ERROR_RTOL[torch.float16],
    )


def _kv_heads_label(kv_heads: Optional[int]) -> str:
    if kv_heads is None:
        return ""
    if kv_heads == 1:
        return "mq"
    return f"gqa{kv_heads}"


def _test_decoder(
    op,
    n_heads: int,
    kv_heads: Optional[int],
    padding: int,
    bsz: int,
    dtype: str,
    dequant: bool = False,
    num_queries: int = 1,
    d: int = 128,
) -> None:
    if not op.is_available():
        raise pytest.skip("not available")
    # kv_heads = 1: multiquery
    # kv_heads = None: neither MQA nor GQA
    # kv_heads > 1: BMGHK
    if dtype == "bf16" and torch.version.cuda and compute_capability < (8, 0):
        raise pytest.skip("BF16 is only supported on SM80+")
    dtype_ = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}[dtype]
    torch.manual_seed(1)
    if kv_heads is not None and kv_heads > 1:
        # BMGHK
        k_shape: Tuple[int, ...] = (1, bsz * padding, kv_heads, n_heads, d)
        q_shape: Tuple[int, ...] = (
            1,
            bsz * num_queries,
            kv_heads,
            n_heads,
            d,
        )
        k_shape_folded = [1, bsz * padding, kv_heads, 1, d]
    else:
        # BMHK
        k_shape = (1, bsz * padding, n_heads, d)
        q_shape = (1, bsz * num_queries, n_heads, d)
        k_shape_folded = (
            k_shape if kv_heads is None else (1, bsz * padding, kv_heads, d)
        )

    # for num_groups > 1, we need to make sure that the kv heads are the same in the same group.
    k = torch.randn(
        k_shape_folded, dtype=dtype_, device=torch.accelerator.current_accelerator()
    )
    k_seqlen = torch.randint(num_queries, padding + 1, (bsz,)).tolist()
    v = torch.randn(
        k_shape_folded, dtype=dtype_, device=torch.accelerator.current_accelerator()
    )
    q = torch.randn(q_shape, dtype=dtype_, device="cuda")

    if dequant:
        k_shape = k_shape[:-1] + (d // 8 + op.NUM_GROUPS,)
        k = torch.zeros(k_shape, dtype=torch.int32, device="cuda")
        k.random_()
        k[..., : op.NUM_GROUPS].view(torch.float16).fill_(1.0)
        v = torch.zeros(k_shape, dtype=torch.int32, device="cuda")
        v.random_()
        v[..., : op.NUM_GROUPS].view(torch.float16).fill_(1.0)

    if kv_heads is not None:
        k = k.expand(k_shape)
        v = v.expand(k_shape)

    if skip_reasons := op.not_supported_reasons(fmha.Inputs(q, k, v)):
        pytest.skip("; ".join(skip_reasons))

    attn_bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=[num_queries] * bsz,
        kv_seqlen=k_seqlen,
        kv_padding=padding,
    )

    decoder_output = fmha.memory_efficient_attention_forward(
        q,
        k,
        v,
        attn_bias,
        op=op,
    )

    def dequant_cache(x):
        x = x[..., op.NUM_GROUPS :, None].expand(k_shape[:-1] + (d // 8, 8))
        x = x // (2 ** (4 * torch.arange(8, device="cuda")))
        x = (x % 16).flatten(start_dim=-2)
        return x.to(dtype_) + 1.0

    if dequant:
        k = dequant_cache(k)
        v = dequant_cache(v)

    ref_output = ref_attention_for_test(q, k, v, attn_bias)

    assert_allclose(
        decoder_output.to(ref_output.dtype),
        ref_output,
        atol=op.ERROR_ATOL[dtype_] * 4,
        rtol=op.ERROR_RTOL[dtype_],
    )


@sm80_or_better_only
@pytest.mark.parametrize(
    "op,dtype",
    [
        (fmha.triton_splitk.FwOp_S1, "bf16"),
        (fmha.triton_splitk.FwOp_S2, "f16"),
    ],
)
@pytest.mark.parametrize("kv_heads", [None, 1, 2], ids=_kv_heads_label)
@pytest.mark.parametrize("n_heads", [16])
@pytest.mark.parametrize("padding, bsz", [(32, 8), (4096, 1)])
def test_triton_splitk_decoder(
    op,
    kv_heads: Optional[int],
    n_heads: int,
    padding: int,
    bsz: int,
    dtype: str,
) -> None:
    # We omit dequant with f16: it needs a very high tol
    _test_decoder(
        op,
        kv_heads=kv_heads,
        n_heads=n_heads,
        padding=padding,
        bsz=bsz,
        dtype=dtype,
    )


@skip_if_triton_cannot_dequant
@sm80_or_better_only
@pytest.mark.parametrize(
    "op,dtype",
    [
        (fmha.triton_splitk.FwOp_S2, "bf16"),
        (
            type(
                "S2_8", (fmha.triton_splitk.FwOp_S2,), {"NUM_GROUPS": 8, "NAME": "S2_8"}
            ),
            "bf16",
        ),
    ],
)
@pytest.mark.parametrize("kv_heads", [None, 1, 2], ids=_kv_heads_label)
@pytest.mark.parametrize("n_heads", [16])
@pytest.mark.parametrize("padding, bsz", [(32, 8), (4096, 1)])
def test_triton_splitk_decoder_dequant(
    op,
    kv_heads: Optional[int],
    n_heads: int,
    padding: int,
    bsz: int,
    dtype: str,
) -> None:
    # We omit dequant with f16: it needs a very high tol
    _test_decoder(
        op,
        kv_heads=kv_heads,
        n_heads=n_heads,
        padding=padding,
        bsz=bsz,
        dtype=dtype,
        dequant=True,
    )


@rocm_only
@pytest.mark.parametrize("kv_heads", [None, 1, 2], ids=_kv_heads_label)
@pytest.mark.parametrize("bsz,n_heads", [(1, 1), (1, 16), (1, 32), (8, 1), (4, 8)])
@pytest.mark.parametrize("padding", [32, 4096])
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_decoder_flydsl(
    n_heads: int,
    kv_heads: Optional[int],
    padding: int,
    bsz: int,
    dtype: str,
) -> None:
    _test_decoder(
        fmha.flydsl_decoder.FwOp,
        kv_heads=kv_heads,
        n_heads=n_heads,  # qheads per kv head
        padding=padding,
        bsz=bsz,
        dtype=dtype,
    )


@sm100_or_better_only
@pytest.mark.parametrize("kv_heads", [1, 2, 16], ids=_kv_heads_label)
@pytest.mark.parametrize("n_heads", [1, 4, 16])
@pytest.mark.parametrize("padding, bsz", [(4096, 1), (32, 8), (512, 1024)])
@pytest.mark.parametrize("dtype", ["bf16"])
def test_cutlass_blackwell_decoder(
    kv_heads: Optional[int],
    n_heads: int,
    padding: int,
    bsz: int,
    dtype: str,
) -> None:
    """Test CUTLASS Blackwell decode kernel for single-query decode workloads."""
    _test_decoder(
        fmha.cutlass_blackwell.FwOpDecode,
        kv_heads=kv_heads,
        n_heads=n_heads,  # qheads per kv head
        padding=padding,
        bsz=bsz,
        dtype=dtype,
        dequant=False,
        d=128,  # Blackwell decode only supports d=128
    )


@rocm_only
@pytest.mark.parametrize(
    "op",
    [
        fmha.flydsl_splitk.FwOp_S1,
        fmha.flydsl_splitk.FwOp_S2,
        fmha.flydsl_splitk.FwOp_S4,
    ],
)
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("kv_heads", [None, 1, 2], ids=_kv_heads_label)
@pytest.mark.parametrize("n_heads", [16])
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("padding, bsz", [(32, 8), (4096, 1), (32, 1), (4096, 8)])
def test_flydsl_splitk_decoder(
    op,
    kv_heads: Optional[int],
    n_heads: int,
    padding: int,
    bsz: int,
    dtype: str,
    d: int,
) -> None:
    _test_decoder(
        op,
        kv_heads=kv_heads,
        n_heads=n_heads,
        padding=padding,
        bsz=bsz,
        dtype=dtype,
        d=d,
    )


@pytest.mark.parametrize("num_groups", [1, 8])
def test_flydsl_splitk_decoder_declines_int32_kv(num_groups: int) -> None:
    d = 128
    q = torch.randn(1, 8, 16, d, dtype=torch.float16)
    kv_shape = (1, 8 * 32, 16, d // 8 + num_groups)
    k = torch.zeros(kv_shape, dtype=torch.int32)
    v = torch.zeros(kv_shape, dtype=torch.int32)

    reasons = fmha.flydsl_splitk.FwOp.not_supported_reasons(fmha.Inputs(q, k, v))
    assert "quantized (int32) key/value not supported" in reasons


@rocm_only
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("n_heads", [1, 16])
@pytest.mark.parametrize("kv_heads", [1, 2], ids=lambda x: f"kvh{x}")
@pytest.mark.parametrize("padding, bsz", [(512, 2), (2048, 4), (32, 8)])
@pytest.mark.parametrize("d", [128, 256])
def test_flydsl_fp8_decoder(
    dtype: str,
    n_heads: int,
    kv_heads: int,
    padding: int,
    bsz: int,
    d: int,
) -> None:
    """Correctness of the FlyDSL native-fp8 paged decode kernel.

    Builds a persistent fp8 paged KV cache with precomputed per-token scales via
    ``dense_kv_to_fp8_paged``, then runs ``pa_decode_ps_launch`` directly against it —
    the real fp8-cache usage, not per-call quantization. Covers MQA (kv_heads=1) and
    GQA (kv_heads>1), compared to a full-precision reference within fp8 tolerance.
    """
    from mslk.attention.flydsl.decode.fp8_paged_cache import dense_kv_to_fp8_paged
    from mslk.attention.flydsl.decode.pa_decode_fp8 import pa_decode_ps_launch
    from mslk.attention.flydsl.decode.pa_decode_fp8_dispatch import (
        is_fp8_paged_decode_available,
    )

    if not is_fp8_paged_decode_available():
        pytest.skip("FlyDSL native-fp8 paged decode unavailable (needs gfx950)")
    if d % 16 != 0:
        pytest.skip("fp8 kernel requires head_dim % 16 == 0")
    if kv_heads > 1 and n_heads == 1:
        pytest.skip("GQA needs n_heads (query heads per group) > 1")

    dtype_ = {"f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    torch.manual_seed(1)
    dev = "cuda"
    B, G, Hq, D = bsz, kv_heads, n_heads, d

    # Packed BMGHK for the reference/bias: one KV head per group broadcast to Hq.
    k_folded = (1, B * padding, G, 1, D)
    k_shape = (1, B * padding, G, Hq, D)
    kf = torch.randn(k_folded, dtype=dtype_, device=dev)
    vf = torch.randn(k_folded, dtype=dtype_, device=dev)
    k = kf.expand(k_shape)
    v = vf.expand(k_shape)
    q = torch.randn((1, B, G, Hq, D), dtype=dtype_, device=dev)
    seq = torch.randint(1, padding + 1, (B,), dtype=torch.int32, device=dev)

    # Build the fp8 paged cache ONCE (precomputed scales), then run the kernel over it.
    # Per-batch dense KV [B, padding, G, 1, D] is what the cache builder expects.
    k_dense = kf[0].unflatten(0, (B, padding))
    v_dense = vf[0].unflatten(0, (B, padding))
    key_cache, value_cache, key_scale, value_scale, block_tables = (
        dense_kv_to_fp8_paged(k_dense, v_dense, block_size=16)
    )
    BG = B * G
    context_lengths = seq.view(B, 1).expand(B, G).reshape(BG).contiguous()
    q_flat = q.reshape(BG, Hq, D).contiguous()
    out = torch.zeros(BG, Hq, D, dtype=q.dtype, device=dev)
    pa_decode_ps_launch(
        out,
        q_flat,
        key_cache,
        value_cache,
        context_lengths,
        float(D**-0.5),
        key_scale=key_scale,
        value_scale=value_scale,
        block_tables=block_tables,
        max_context_partition_num=0,
    )

    attn_bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=[1] * B,
        kv_seqlen=seq.tolist(),
        kv_padding=padding,
    )
    ref_output = ref_attention_for_test(q, k, v, attn_bias)
    out = out.reshape(ref_output.shape)

    # fp8 (e4m3fn) has ~2 mantissa bits -> loose tolerance vs the full-precision ref.
    assert_allclose(
        out.to(ref_output.dtype),
        ref_output,
        atol=0.2,
        rtol=0.15,
    )


@sm80_or_better_only
@pytest.mark.parametrize(
    "op",
    [
        fmha.triton_splitk.FwOp_S1,
        fmha.triton_splitk.FwOp_S2,
    ],
    ids=lambda op: f"splitk{op.SPLIT_K}",
)
@pytest.mark.parametrize("multiquery", [True, False], ids=lambda x: "mq" if x else "")
# n_heads=1 => it's ambiguous whether can count as multiquery
@pytest.mark.parametrize("padding, bsz", [(32, 8), (44, 1)])
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("n_heads, num_queries", [(2, 4), (2, 5), (6, 7), (20, 3)])
def test_triton_splitk_decoder_manyqueries(
    op,
    multiquery: bool,
    n_heads: int,
    padding: int,
    bsz: int,
    dtype: str,
    num_queries: int,
) -> None:
    kv_heads = 1 if multiquery else None
    _test_decoder(
        op,
        kv_heads=kv_heads,
        n_heads=n_heads,
        padding=padding,
        bsz=bsz,
        dtype=dtype,
        num_queries=num_queries,
        dequant=False,
    )


def test_attn_bias_from_seqlens() -> None:
    bias = fmha.attn_bias.BlockDiagonalMask.from_seqlens([3, 5, 1])
    out = bias.split(torch.randn([1, 3 + 5 + 1, 16]))
    assert len(out) == 3
    assert tuple(out[0].shape) == (1, 3, 16)


@cuda_only
@disable_on_rocm
def test_attn_bias_blockdiag_doc() -> None:
    """IMPORTANT:
    This is the example in the doc for `BlockDiagonalMask`.
    If this example needs to be updated, please also update the doc
    """
    import torch
    from mslk.attention import fmha

    K = 16
    dtype = torch.float16
    device = "cuda"
    list_x = [
        torch.randn([1, 3, 1, K], dtype=dtype, device=device),
        torch.randn([1, 6, 1, K], dtype=dtype, device=device),
        torch.randn([1, 2, 1, K], dtype=dtype, device=device),
    ]
    attn_bias, x = fmha.attn_bias.BlockDiagonalMask.from_tensor_list(list_x)

    linear = torch.nn.Linear(K, K * 3).to(device=device, dtype=dtype)  # type: ignore

    q, k, v = linear(x).reshape([1, -1, 1, 3, K]).unbind(-2)
    out = fmha.memory_efficient_attention(q, k, v, attn_bias=attn_bias)
    list_out = attn_bias.split(out)
    assert tuple(list_out[0].shape) == (1, 3, 1, K)


@cuda_only
class TestAttnBias:
    @staticmethod
    def create_tensors(
        dtype,
        B: int = 2,
        Mq: int = 32,
        Mkv: int = 32,
        H: int = 3,
        K: int = 16,
        Kv: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.randn([B, Mq, H, K], device="cuda", dtype=dtype) * 3,
            torch.randn([B, Mkv, H, K], device="cuda", dtype=dtype) * 3,
            torch.randn([B, Mkv, H, Kv], device="cuda", dtype=dtype) * 3,
            torch.randn([B, H, Mq, Mkv], device="cuda", dtype=dtype) * 3,
        )

    @staticmethod
    def pad_bias(bias: torch.Tensor) -> torch.Tensor:
        align_to = 16
        if (bias.shape[-1] % align_to) == 0:
            return bias
        pad_count = align_to - (bias.shape[-1] % align_to)
        return torch.nn.functional.pad(bias, [0, pad_count])[:, :, :, : bias.shape[-1]]

    @skip_if_sm100_or_better
    def test_f16_biasf32(self) -> None:
        q, k, v, bias = self.create_tensors(torch.float16)
        fmha.memory_efficient_attention(q, k, v, attn_bias=bias)
        bias = bias.to(torch.float32)
        with pytest.raises((ValueError, RuntimeError)):
            fmha.memory_efficient_attention(q, k, v, attn_bias=bias)

    @skip_if_sm100_or_better
    @disable_on_rocm
    def test_f32_biasf16(self) -> None:
        q, k, v, bias = self.create_tensors(torch.float32)
        fmha.memory_efficient_attention(q, k, v, attn_bias=bias)
        bias = bias.to(torch.float16)
        with pytest.raises((ValueError, RuntimeError)):
            fmha.memory_efficient_attention(q, k, v, attn_bias=bias)

    @skip_if_sm100_or_better
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_wrong_alignment(self, dtype) -> None:
        op = fmha.cutlass.FwOp if torch.version.cuda else fmha.ck.FwOp
        if dtype not in op.SUPPORTED_DTYPES:
            pytest.skip(
                f"{dtype=} is not supported by {op.__module__}.{op.__qualname__}"
            )

        q, k, v, bias = self.create_tensors(dtype, Mq=7, Mkv=5)
        try:
            fmha.memory_efficient_attention(q, k, v, attn_bias=bias, op=(op, None))
            return
        except (ValueError, RuntimeError):
            pass
        # This case is not supported, likely due to padding issues
        # Let's make sure it works with padding
        assert bias.ndim == 4, bias.shape
        bias_padded = self.pad_bias(bias)
        out = fmha.memory_efficient_attention(
            q, k, v, attn_bias=bias_padded, op=(op, None)
        ).float()
        ref_out = ref_attention_bmhk_for_test(q, k, v, bias)
        assert_allclose(
            out, ref_out, atol=op.ERROR_ATOL[dtype], rtol=op.ERROR_RTOL[dtype]
        )

    def test_permuted_attn_bias(self) -> None:
        op = fmha.cutlass.FwOp
        dtype = torch.float16
        q, k, v, bias = self.create_tensors(dtype, Mq=7, Mkv=7)
        bias = bias.transpose(-1, -2)  # now `stride(-1) != 1`
        # Either it works, or it raises an exception
        # but we should never get a CUDA error
        try:
            out = fmha.memory_efficient_attention(
                q, k, v, attn_bias=bias, op=(op, None)
            ).float()
            ref_out = ref_attention_bmhk_for_test(q, k, v, bias)
            assert_allclose(
                out, ref_out, atol=op.ERROR_ATOL[dtype], rtol=op.ERROR_RTOL[dtype]
            )
        except (ValueError, RuntimeError):
            pass


SM_AND_SHMEM_KBYTES = [
    # https://docs.nvidia.com/cuda/cuda-c-programming-guide/#features-and-technical-specifications-technical-specifications-per-compute-capability
    (50, 64),
    (60, 64),
    (70, 96),
    (75, 64),
    (80, 163),
    (86, 99),
    (89, 99),
    # (90, 227),
]


def test_window_size_materialize() -> None:
    seqlens = [4, 6]
    attn_bias = fmha.attn_bias.BlockDiagonalMask.from_seqlens(
        q_seqlen=seqlens,
        kv_seqlen=seqlens,
    ).make_local_attention(2)
    mask = attn_bias.materialize(
        (1, 1, sum(seqlens), sum(seqlens)),
        device="cpu",
        dtype=torch.float32,
    )
    true_mask = torch.log(
        torch.Tensor(
            [
                [
                    [
                        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                    ]
                ]
            ]
        )
    )
    assert torch.all(mask == true_mask)


@cuda_or_mtia_only
@pytest.mark.parametrize("opFW", [op for op in ALL_FW_OPS if op.SUPPORTS_BMGHK])
def test_forward_gqa_one_group(opFW):
    device = torch._C._get_accelerator().type

    dtype = torch.float16
    B, Mq, Mkv, H, K = 3, 13, 16, 5, 128
    q = torch.randn([B, Mq, 1, H, K], dtype=dtype, device=device) * 3
    k = torch.randn([B, Mkv, 1, H, K], dtype=dtype, device=device) * 3
    v = torch.randn([B, Mkv, 1, H, K], dtype=dtype, device=device) * 3

    supported = opFW.supports(fmha.Inputs(q, k, v))
    if not supported:
        supported_bmhk = opFW.supports(fmha.Inputs(q[:, :, 0], k[:, :, 0], v[:, :, 0]))
        assert supported == supported_bmhk
        pytest.skip("not supported")
    out = fmha.memory_efficient_attention_forward(q, k, v, op=opFW)
    ref = ref_attention_for_test(q, k, v)
    assert_allclose(
        out.float(),
        ref,
        atol=opFW.ERROR_ATOL[dtype],
        rtol=opFW.ERROR_RTOL.get(dtype, 1e-5),
    )


@sm80_or_better_only
@disable_on_rocm
def test_flash_gqa_wrong_strides() -> None:
    op = (fmha.flash.FwOp, None)

    device = "cuda"
    B, Mq, Mkv, G, H, K = 3, 1, 512, 2, 8, 128
    q = torch.empty((B, Mq, G, H, K), dtype=torch.float16, device=device)
    kv = torch.empty((B, Mkv, G, H, K), dtype=torch.float16, device=device)
    fmha.memory_efficient_attention(q, kv, kv, op=op)

    kv = torch.empty((B, Mkv, H, G, K), dtype=torch.float16, device=device).permute(
        0, 1, 3, 2, 4
    )
    with pytest.raises(ValueError):
        fmha.memory_efficient_attention(q, kv, kv, op=op)

    kv = torch.empty((B, Mkv, G, 1, K), dtype=torch.float16, device=device)
    with pytest.raises(ValueError):
        fmha.memory_efficient_attention(q, kv, kv, op=op)
    kv = kv.expand(-1, -1, -1, H, K)
    fmha.memory_efficient_attention(q, kv, kv, op=op)

    kv = torch.empty((B, Mkv, G, H, 2 * K), dtype=torch.float16, device=device)[
        :, :, :, :, :K
    ]
    fmha.memory_efficient_attention(q, kv, kv, op=op)


def _dispatches_to_splitK(q, kv):
    return (
        _dispatch_fw_priority_list(fmha.Inputs(q, kv, kv), False)[0]
        is fmha.triton_splitk.FwOp
    )


def _dispatches_to_flash_decoding(q, kv):
    flash = fmha.flash_mtia if torch.mtia.is_available() else fmha.flash
    dispatched = _dispatch_fw_priority_list(fmha.Inputs(q, kv, kv), False)[0]
    return dispatched is flash.FwOp


@disable_on_rocm
def test_dispatch_decoding_bmhk() -> None:
    assert not _dispatches_to_splitK(
        torch.empty([1, 8, 1, 128]), torch.empty([1, 2048, 1, 128])
    ), "Should not use SplitK with 1 head (no tensorcores)"
    assert _dispatches_to_flash_decoding(
        torch.empty([1, 8, 32, 128]),
        torch.empty([1, 2048, 1, 128]).expand(-1, -1, 32, -1),
    ), "Should use Flash-Decoding with BMHK MQA"
    assert not _dispatches_to_splitK(
        torch.empty([1, 8, 32, 128]),
        torch.empty([1, 2048, 32, 128]),
    ), "Should not use SplitK when no TensorCores"
    assert not _dispatches_to_splitK(
        torch.empty([1, 128, 32, 128]),
        torch.empty([1, 2048, 1, 128]).expand(-1, -1, 32, -1),
    ), "Should not use SplitK if q seqlen is long"
    assert not _dispatches_to_splitK(
        torch.empty([128, 8, 32, 128]),
        torch.empty([128, 2048, 1, 128]).expand(-1, -1, 32, -1),
    ), "Should not use SplitK if B is big"


@disable_on_rocm
def test_dispatch_decoding_bmghk() -> None:
    assert not _dispatches_to_splitK(
        torch.empty([1, 8, 1, 1, 128]), torch.empty([1, 2048, 1, 1, 128])
    ), "Should not use SplitK with 1 head (no tensorcores)"
    assert _dispatches_to_flash_decoding(
        torch.empty([1, 8, 1, 32, 128]),
        torch.empty([1, 2048, 1, 1, 128]).expand(-1, -1, -1, 32, -1),
    ), "Should use Flash-Decoding with MQA"
    assert _dispatches_to_flash_decoding(
        torch.empty([1, 8, 4, 32, 128]),
        torch.empty([1, 2048, 4, 1, 128]).expand(-1, -1, -1, 32, -1),
    ), "Should use Flash-Decoding with GQA"
    assert not _dispatches_to_splitK(
        torch.empty([1, 8, 1, 32, 128]),
        torch.empty([1, 2048, 1, 32, 128]),
    ), "Should not use SplitK when no TensorCores"
    assert not _dispatches_to_splitK(
        torch.empty([1, 128, 1, 32, 128]),
        torch.empty([1, 2048, 1, 1, 128]).expand(-1, -1, -1, 32, -1),
    ), "Should not use SplitK if q seqlen is long"
    assert not _dispatches_to_splitK(
        torch.empty([128, 8, 1, 32, 128]),
        torch.empty([128, 2048, 1, 1, 128]).expand(-1, -1, -1, 32, -1),
    ), "Should not use SplitK if B is big"


@cuda_or_mtia_only
@pytest.mark.parametrize(
    "op",
    _filter_unsupported_ops(
        [fmha.triton_splitk.FwOp, fmha.flash.FwOp, fmha.ck.FwOp, fmha.flash_mtia.FwOp]
    ),
    ids=lambda op: getattr(op, "NAME", None),
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize(
    "B_Mkv_H_K",
    [
        (1, 2**16, 3, 128),
        (5, 53, 4, 64),
        (7, 51, 4, 256),
    ],
)
def test_mqa_decoding(op: Type[fmha.AttentionFwOpBase], dtype, B_Mkv_H_K):
    device = torch._C._get_accelerator().type

    B, Mkv, H, K = B_Mkv_H_K
    if K == 256 and 512 <= op.SUPPORTED_MAX_K:
        K = 512
    q = torch.randn([B, 1, H, K], dtype=dtype, device=device) * 3
    k = torch.randn([B, Mkv, 1, K], dtype=dtype, device=device) * 3
    v = torch.randn([B, Mkv, 1, K], dtype=dtype, device=device) * 3
    k = k.expand(-1, -1, H, -1)
    v = v.expand(-1, -1, H, -1)

    if skip_reasons := op.not_supported_reasons(fmha.Inputs(q, k, v)):
        pytest.skip("; ".join(skip_reasons))
    out = fmha.memory_efficient_attention_forward(q, k, v, op=op)
    ref = ref_attention_for_test(q, k, v)
    assert_allclose(
        out.float(),
        ref,
        atol=op.ERROR_ATOL[dtype],
        rtol=op.ERROR_RTOL.get(dtype, 1e-5),
    )


@disable_on_rocm
@cuda_only
@pytest.mark.parametrize("opFW", ALL_FW_OPS)
def test_empty_tensors_empty_query(
    opFW,
):
    query = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    key = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    value = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    query = query[:, :0]
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)
    out = fmha.memory_efficient_attention(query, key, value, op=(opFW, None))
    assert out.shape[1] == 0
    out.backward(out)
    # dK/dV should be all zeros
    assert_allclose(key.grad, torch.zeros_like(key.grad), "key.grad")
    assert_allclose(value.grad, torch.zeros_like(value.grad), "value.grad")


@disable_on_rocm
@cuda_only
@pytest.mark.parametrize("opFW", ALL_FW_OPS)
def test_empty_tensors_empty_kv(
    opFW,
):
    query = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    key = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    value = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    key = key[:, :0]
    value = value[:, :0]
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)
    out = fmha.memory_efficient_attention(query, key, value, op=(opFW, None))
    assert_allclose(out, torch.zeros_like(out), "out")
    out.backward(out)
    # dQ should be all zeros
    assert_allclose(query.grad, torch.zeros_like(query.grad), "query.grad")


@disable_on_rocm
@cuda_only
@pytest.mark.parametrize("opFW", ALL_FW_OPS)
def test_empty_tensors_empty_b(
    opFW,
):
    query = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    key = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    value = torch.randn([1, 32, 8, 128], dtype=torch.float16, device="cuda")
    query, key, value = query[:0], key[:0], value[:0]
    query.requires_grad_(True)
    key.requires_grad_(True)
    value.requires_grad_(True)
    out = fmha.memory_efficient_attention(query, key, value, op=(opFW, None))
    out.backward(out)


def test_local_attn_bias() -> None:
    mask = (
        fmha.attn_bias.LocalAttentionFromBottomRightMask(window_left=1, window_right=2)
        .materialize(shape=(4, 4))
        .exp()
    )

    expected = torch.tensor(
        [[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.float32
    )
    assert (mask == expected).all().item()


@sm80_or_better_only
@pytest.mark.parametrize("B", [1, 5, 128])
@pytest.mark.parametrize("MAX_T", [64, 128, 2048, 4096, 8192])
@pytest.mark.parametrize(
    "op",
    [
        fmha.triton_splitk.FwOp,
        fmha.triton_splitk.FwOp_S8,
        fmha.triton_splitk.FwOp_Map[48],
    ],
    ids=lambda op: getattr(op, "NAME", None),
)
@pytest.mark.parametrize(
    "num_quant_groups", [0] if TRITON_CANNOT_DEQUANT else [0, 1, 8]
)
@pytest.mark.parametrize("page_size", [64, 128, 256])
@pytest.mark.parametrize("gappy", [False, True], ids=lambda x: "gappy" if x else "")
def test_paged_attention(
    B,
    MAX_T: int,
    num_quant_groups: int,
    page_size: int,
    op: Type[AttentionFwOpBase],
    gappy: bool,
):
    msg = "Notional padding should be divisible by the page size"
    if gappy and MAX_T % page_size:
        context = pytest.raises(ValueError, match=msg)
    else:
        context = nullcontext()  # type: ignore[assignment]
    with context:
        paged_attention_run_inner(
            B, MAX_T, num_quant_groups, page_size, op, bench=False, gappy=gappy
        )


@rocm_only
@pytest.mark.parametrize("B", [1, 5, 128])
@pytest.mark.parametrize("MAX_T", [64, 128, 2048, 4096, 8192])
@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("gappy", [False, True], ids=lambda x: "gappy" if x else "")
def test_paged_attention_ck(B, MAX_T: int, page_size: int, gappy: bool):
    op = fmha.ck.FwOp
    num_quant_groups = 0
    msg = "Notional padding should be divisible by the page size"
    if gappy and MAX_T % page_size:
        context = pytest.raises(ValueError, match=msg)
    else:
        context = nullcontext()  # type: ignore[assignment]
    with context:
        paged_attention_run_inner(
            B, MAX_T, num_quant_groups, page_size, op, bench=False, gappy=gappy
        )


@sm80_or_better_only
@disable_on_rocm
@pytest.mark.parametrize("B", [1, 5, 128])
@pytest.mark.parametrize("MAX_T", [64, 128, 2048, 4096, 8192])
@pytest.mark.parametrize("page_size", [256])
def test_paged_attention_flash(B, MAX_T: int, page_size: int):
    # TODO: add smaller page sizes when https://github.com/Dao-AILab/flash-attention/pull/824 is merged
    op = fmha.flash.FwOp
    num_quant_groups = 0
    paged_attention_run_inner(B, MAX_T, num_quant_groups, page_size, op, bench=False)


@skip_if_sm100_or_better
@sm90_or_better_only
@disable_on_rocm
@pytest.mark.parametrize(
    "op", _filter_unsupported_ops([fmha.flash3.FwOp, fmha.flash3.FwOp_KVSplit])
)
@pytest.mark.parametrize("B", [1, 5, 128])
@pytest.mark.parametrize("MAX_T", [64, 128, 2048, 4096, 8192])
@pytest.mark.parametrize("page_size", [256])
def test_paged_attention_flash3(
    op: Type[AttentionFwOpBase], B: int, MAX_T: int, page_size: int
):
    num_quant_groups = 0
    paged_attention_run_inner(B, MAX_T, num_quant_groups, page_size, op, bench=False)


def paged_attention_run_inner(
    B: int,
    MAX_T: int,
    num_quant_groups: int,
    page_size: int,
    op: Type[AttentionFwOpBase],
    bench: bool,
    gappy: bool = False,
) -> None:
    import triton

    torch.manual_seed(10)
    TEST_WARMUP_MS = 500
    TEST_RUN_MS = 5000

    N_H_L = 8
    N_KVH_L = 1
    D_H = 128
    D_H_KV = D_H // 8 + num_quant_groups if num_quant_groups else D_H
    kv_seqlens = torch.randint(low=1, high=MAX_T + 1, size=(B,)).tolist()
    # Paged attention requires k.shape[1] and v.shape[1] to be divisible by page_size, so pad
    padded_per_row_len = ((MAX_T + page_size - 1) // page_size) * page_size

    if gappy:
        make_paged_kwargs = {
            "paged_type": fmha.attn_bias.PagedBlockDiagonalGappyKeysMask,
            "notional_padding": MAX_T,
        }
        attn_bias = fmha.attn_bias.BlockDiagonalGappyKeysMask.from_seqlens(
            q_seqlen=[1] * B,
            kv_seqstarts=list(range(0, MAX_T * (B + 1), MAX_T)),
            kv_seqlen=kv_seqlens,
        )
    else:
        make_paged_kwargs = {
            "paged_type": fmha.attn_bias.PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
        }

        block_type = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask
        attn_bias = block_type.from_seqlens(  # type: ignore
            q_seqlen=[1] * B,
            kv_padding=MAX_T,
            kv_seqlen=kv_seqlens,
        )

    q = torch.randn((B, 1, N_H_L, D_H), dtype=torch.bfloat16, device="cuda")
    if num_quant_groups:
        # Using high=64 below, because with 256 both paged and non-paged paths
        # will produce NaNs - probably some quantization coeffitions are NaNs
        # after the bitwise cast.
        cache_k = torch.randint(
            0, 64, (B, MAX_T, N_KVH_L, D_H_KV * 4), dtype=torch.uint8, device="cuda"
        )
        cache_k = cache_k.view(dtype=torch.int32)
        cache_v = torch.randint(
            0, 64, (B, MAX_T, N_KVH_L, D_H_KV * 4), dtype=torch.uint8, device="cuda"
        )
        cache_v = cache_v.view(dtype=torch.int32)

        op = type(
            f"{op.__name__}_{num_quant_groups}",
            (op,),
            {"NUM_GROUPS": num_quant_groups},
        )
    else:
        cache_k = torch.randn(
            (B, MAX_T, N_KVH_L, D_H), dtype=torch.bfloat16, device="cuda"
        )
        cache_v = torch.randn_like(cache_k)

    axq = q.view(1, B * 1, N_H_L, D_H)
    axk = cache_k.view(1, B * MAX_T, N_KVH_L, D_H_KV).expand(
        1, B * MAX_T, N_H_L, D_H_KV
    )
    axv = cache_v.view(1, B * MAX_T, N_KVH_L, D_H_KV).expand(
        1, B * MAX_T, N_H_L, D_H_KV
    )

    k_cache_size_usual = axk.numel()

    # First, create "wasteful" K/V cache, where every block in logical cache
    # has a physical representation, even if there's nothing stored there

    block_tables = torch.arange(
        B * padded_per_row_len // page_size, device="cuda", dtype=torch.int32
    ).reshape(B, -1)

    shape_padded = (B, padded_per_row_len, N_KVH_L, D_H_KV)
    axk_padded = torch.empty(shape_padded, device=axk.device, dtype=axk.dtype)
    axv_padded = torch.empty(shape_padded, device=axv.device, dtype=axv.dtype)
    axk_padded[:, :MAX_T] = axk.view(B, -1, N_H_L, D_H_KV)[:, :, :1, :]
    axv_padded[:, :MAX_T] = axv.view(B, -1, N_H_L, D_H_KV)[:, :, :1, :]

    axk_padded = axk_padded.view(1, B * padded_per_row_len, N_KVH_L, D_H_KV)
    axv_padded = axv_padded.view(1, B * padded_per_row_len, N_KVH_L, D_H_KV)

    axk_padded = axk_padded.expand(-1, -1, N_H_L, -1)
    axv_padded = axv_padded.expand(-1, -1, N_H_L, -1)

    attn_bias_paged = attn_bias.make_paged(
        block_tables=block_tables,
        page_size=page_size,
        **make_paged_kwargs,  # type: ignore
    )
    if type(attn_bias_paged) not in op.SUPPORTED_ATTN_BIAS_TYPES:
        pytest.skip(f"{type(attn_bias_paged)} not supported")
    if type(attn_bias) not in op.SUPPORTED_ATTN_BIAS_TYPES:
        pytest.skip(f"{type(attn_bias_paged)} not supported")
    y_usual = fmha.memory_efficient_attention_forward(
        axq,
        axk,
        axv,
        attn_bias,
        op=op,
    )
    if bench:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_usual = fmha.memory_efficient_attention_forward(
                axq,
                axk,
                axv,
                attn_bias,
                op=op,
            )
        t_ms = triton.testing.do_bench(
            lambda g=g: g.replay(),
            warmup=TEST_WARMUP_MS,
            rep=TEST_RUN_MS,
        )
        logger.info(f"Non-paged attention took {t_ms * 1e3:.2f}us")

    y_wasteful = fmha.memory_efficient_attention_forward(
        axq,
        axk_padded,
        axv_padded,
        attn_bias_paged,
        op=op,
    )
    if bench:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_wasteful = fmha.memory_efficient_attention_forward(
                axq,
                axk_padded,
                axv_padded,
                attn_bias_paged,
                op=op,
            )
        t_ms = triton.testing.do_bench(
            lambda g=g: g.replay(),
            warmup=TEST_WARMUP_MS,
            rep=TEST_RUN_MS,
        )
        logger.info(f"Paged attention with wasteful K/V-cache took {t_ms * 1e3:.2f}us")

    torch.testing.assert_close(
        y_wasteful,
        y_usual,
        atol=1.0e-2,
        rtol=1.0e-2,
    )

    # Now let's create a "packed" K/V cache, where only meaniningful logical blocks are mapped to physical blocks
    (block_tables, packed_cache_k, packed_cache_v) = pack_kv_cache(
        cache_k,
        cache_v,
        kv_seqlens,
        page_size,
    )
    attn_bias_paged = attn_bias.make_paged(
        block_tables=block_tables,
        page_size=page_size,
        **make_paged_kwargs,  # type: ignore
    )
    axk = packed_cache_k.view(1, -1, N_KVH_L, D_H_KV).expand(1, -1, N_H_L, D_H_KV)
    axv = packed_cache_v.view(1, -1, N_KVH_L, D_H_KV).expand(1, -1, N_H_L, D_H_KV)

    k_cache_size_packed = axk.numel()

    y_packed = fmha.memory_efficient_attention_forward(
        axq,
        axk,
        axv,
        attn_bias_paged,
        op=op,
    )

    logger.info(
        "KV-cache size reduced by "
        f"{(100 * (1 - k_cache_size_packed / k_cache_size_usual)):.2f}%"
    )

    torch.testing.assert_close(y_wasteful, y_packed)

    # Let's swap two blocks, and adjust two corresponding entries in the block table. The result shouldn't change
    i, j = 0, axk.shape[1] // page_size - 1

    axk = axk[:, :, :1, :]
    axv = axv[:, :, :1, :]

    vals_i = axk[:, i * page_size : (i + 1) * page_size, :, :].clone()
    vals_j = axk[:, j * page_size : (j + 1) * page_size, :, :].clone()
    axk[:, i * page_size : (i + 1) * page_size, :, :] = vals_j
    axk[:, j * page_size : (j + 1) * page_size, :, :] = vals_i

    vals_i = axv[:, i * page_size : (i + 1) * page_size, :, :].clone()
    vals_j = axv[:, j * page_size : (j + 1) * page_size, :, :].clone()
    axv[:, i * page_size : (i + 1) * page_size, :, :] = vals_j
    axv[:, j * page_size : (j + 1) * page_size, :, :] = vals_i

    axk = axk.expand(-1, -1, N_H_L, -1)
    axv = axv.expand(-1, -1, N_H_L, -1)

    where_i = block_tables == i
    where_j = block_tables == j
    block_tables.masked_fill_(where_i, j)
    block_tables.masked_fill_(where_j, i)

    y_swapped = fmha.memory_efficient_attention_forward(
        axq,
        axk,
        axv,
        attn_bias_paged,
        op=op,
    )
    if bench:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_swapped = fmha.memory_efficient_attention_forward(
                axq,
                axk,
                axv,
                attn_bias_paged,
                op=op,
            )
        t_ms = triton.testing.do_bench(
            lambda g=g: g.replay(),
            warmup=TEST_WARMUP_MS,
            rep=TEST_RUN_MS,
        )
        logger.info(f"Paged attention with packed K/V-cache took {t_ms * 1e3:.2f}us")

    torch.testing.assert_close(y_swapped, y_packed)


@sm80_or_better_only
@pytest.mark.parametrize(
    "bias_t",
    [None, fmha.attn_bias.LowerTriangularMask, fmha.attn_bias.BlockDiagonalMask],
)
# Note that create_bias_inside_compiled currently wouldn't test anything.
@pytest.mark.parametrize("create_bias_inside_compiled", [False])
@pytest.mark.parametrize(
    "op",
    [
        None,
        (fmha.flash.FwOp, fmha.flash.BwOp),
        (fmha.cutlass_blackwell.FwOp, fmha.cutlass_blackwell.BwOp),
        (fmha.flash3.FwOp, fmha.flash3.BwOp),
    ],
)
def test_memeff_compile(
    bias_t,
    create_bias_inside_compiled: bool,
    op,
    monkeypatch,
) -> None:
    torch.manual_seed(0)
    if op is not None and not op[0].is_available():
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("Op is not available")
    if (not not torch.version.hip) and not fmha.ck.BwOp.is_available():
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("Op is not available")
    torch._dynamo.reset_code_caches()  # avoids hitting recompilation limit
    B, M, H, K = 1, 256, 2, 64
    q, k, v, bias = create_tensors(
        op if op is None else op[0],
        "cuda",
        torch.float16,
        bias_t,
        B,
        M,
        M,
        H,
        K,
        K,
        fmt="BMHK",
    )
    grad = torch.randn_like(q)
    if create_bias_inside_compiled:
        bias = None
        if bias_t is not None:
            pytest.skip("Can't create this mask inside compile")
    if bias is not None:
        bias.to(q.device)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    def fmha_fn(q, k, v, bias):
        if create_bias_inside_compiled and bias_t is not None:
            bias = bias_t()
        return fmha.memory_efficient_attention(q, k, v, attn_bias=bias, op=op)

    # Eager reference
    out_ref = fmha_fn(q, k, v, bias)
    out_ref.backward(grad)
    dq_ref, dk_ref, dv_ref = q.grad, k.grad, v.grad
    q.grad, k.grad, v.grad = None, None, None

    if op is None:
        # Exercise the first auto-dispatch from inside Dynamo. Without the
        # compile guard, dispatch usage reporting traces Python stack
        # introspection and breaks full-graph compilation.
        monkeypatch.setattr(fmha_dispatch, "Sample", object())
        monkeypatch.setattr(fmha_dispatch, "ScubaData", object())
        monkeypatch.setattr(fmha_dispatch, "_usage_seen", set())
        monkeypatch.setattr(fmha_dispatch, "justknobs_check", lambda _: True)

    # Compiled version
    with unittest.mock.patch.dict(_usage_seen, clear=True):
        fmha_c = torch.compile(fmha_fn, fullgraph=True, dynamic=False)
        out = fmha_c(q, k, v, bias)
        out.backward(grad)

    assert_allclose(
        out,
        out_ref,
        "out",
        atol=fmha.flash.FwOp.ERROR_ATOL[q.dtype],
        rtol=fmha.flash.FwOp.ERROR_RTOL[q.dtype],
    )
    atol, rtol = (
        fmha.flash.BwOp.ERROR_ATOL[q.dtype],
        fmha.flash.BwOp.ERROR_RTOL[q.dtype],
    )
    assert_allclose(q.grad, dq_ref, "dq", atol=atol, rtol=rtol)
    assert_allclose(k.grad, dk_ref, "dk", atol=atol, rtol=rtol)
    assert_allclose(v.grad, dv_ref, "dv", atol=atol, rtol=rtol)


@sm90_or_better_only
@pytest.mark.parametrize("B", [1, 16, 64])
@pytest.mark.parametrize("Mkv", [2048, 8192])
@pytest.mark.parametrize("Hkv", [1, 2])
@pytest.mark.parametrize("G", [1, 8])
@pytest.mark.parametrize("page_size", [64, 256])
@torch.no_grad()
def test_triton_splitk_rowwise_fp8(
    B: int,
    Mkv: int,
    Hkv: int,
    G: int,
    page_size: int,
    Mq: int = 1,
    K: int = 128,
) -> None:
    torch.manual_seed(10)

    Hq = Hkv * G

    device = torch.device("cuda")
    dtype = torch.bfloat16

    inp, inp_ref, inp_fp8_paged, inp_bf16_paged = construct_fp8_attention_inputs(
        B, Mkv, Mq, Hkv, Hq, K, page_size, device, dtype
    )

    (
        attn_output_fp8,
        context_fp8,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp, op=fmha.triton_splitk.FwOp
    )

    (
        attn_output_ref,
        context_ref,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_ref, op=fmha.triton_splitk.FwOp
    )

    atol = 5e-3
    if Hkv == 2 and torch.version.hip is not None:
        # XXX why is this needed?
        atol = 1e-2
    torch.testing.assert_close(attn_output_fp8, attn_output_ref, atol=atol, rtol=5e-3)
    assert context_fp8 is not None and context_ref is not None
    torch.testing.assert_close(context_fp8.lse, context_ref.lse, atol=5e-4, rtol=5e-4)

    # Paged K/V cache

    paged_bias = fmha.attn_bias.PagedBlockDiagonalCausalWithOffsetPaddedKeysMask
    if paged_bias not in fmha.triton_splitk.FwOp.SUPPORTED_ATTN_BIAS_TYPES:
        return

    (
        attn_output_fp8_paged,
        context_fp8_paged,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_fp8_paged, op=fmha.triton_splitk.FwOp
    )
    # Compare layouts before BF16 rounding: small accumulation differences can
    # straddle a rounding midpoint and become a full BF16 ULP.
    attn_output_fp8_float32, _ = fmha._memory_efficient_attention_forward_requires_grad(
        replace(inp, output_dtype=torch.float32), op=fmha.triton_splitk.FwOp
    )
    attn_output_fp8_paged_float32, _ = (
        fmha._memory_efficient_attention_forward_requires_grad(
            replace(inp_fp8_paged, output_dtype=torch.float32),
            op=fmha.triton_splitk.FwOp,
        )
    )
    torch.testing.assert_close(
        attn_output_fp8_float32,
        attn_output_fp8_paged_float32,
        atol=2e-3,
        rtol=2e-3,
    )
    torch.testing.assert_close(
        attn_output_fp8_paged,
        attn_output_fp8_paged_float32.to(attn_output_fp8_paged.dtype),
        atol=2e-3,
        rtol=2e-3,
    )
    assert context_fp8_paged is not None
    torch.testing.assert_close(
        context_fp8.lse, context_fp8_paged.lse, atol=1e-4, rtol=1e-4
    )


def fp8_per_head_quantize(
    x: torch.Tensor,
    dtype_fp8: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    MAX_FP8 = torch.finfo(dtype_fp8).max
    EPS = 1e-12
    SCALE_UP = 1200.0
    tensor_max = torch.amax(torch.abs(x), dim=(1, 3), keepdim=False).to(torch.float32)
    clamp_max = torch.clamp(tensor_max, min=EPS, max=SCALE_UP)
    scale: torch.Tensor = MAX_FP8 / clamp_max  # type: ignore  # Shape: [batch, num_heads]
    x_quantized = (x * scale[:, None, :, None]).to(
        dtype_fp8
    )  # Shape: [B, seq_len, num_heads, head_dim]

    return x_quantized, torch.reciprocal(scale)  # Shape: [batch, num_heads]


def check_sqnr(a: torch.Tensor, b: torch.Tensor, threshold: int = 30) -> float:
    def compute_sqnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-30) -> float:
        """Compute SQNR in dB.

        Args:
            x: The reference tensor.
            y: The de-quantized tensor.
            eps: A small value to avoid division by zero.

        Returns:
            SQNR in dB.
        """
        error = x - y
        signal = x * x
        error_power = error * error
        ratio = signal.mean() / (error_power.mean() + eps)
        sqnr_db = 10.0 * torch.log10(ratio).item()
        return round(sqnr_db, 2)

    sqnr = compute_sqnr(a, b)
    assert sqnr >= threshold, f"SQNR should be ≥ {threshold}. Got: {sqnr}"
    print(f"SQNR: {sqnr}")
    return sqnr


@sm90_or_better_only
@pytest.mark.parametrize("B", [1, 16, 64])
@pytest.mark.parametrize("Mkv", [2048, 8192])
@pytest.mark.parametrize("Mq", [1])
@pytest.mark.parametrize("Hkv", [1, 2])
@pytest.mark.parametrize("Hq", [1, 8])
@pytest.mark.parametrize("K", [128, 256])
@torch.no_grad()
def _test_triton_splitk_tokenwise_qkv_fp8(
    B: int,  # Batch size
    Mkv: int,  # Key/Value sequence length
    Mq: int,  # Query sequence length (decode=1)
    Hkv: int,  # Total number of KV heads
    Hq: int,  # Total number of Query heads
    K: int,  # Hidden dimension
) -> None:
    """
    Tests _fwd_kernel_splitK with token-wise quantization.

    Quantization combinations:
    1. Baseline (KV quantization)
    2. QK quantization only
    3. PV quantization only
    4. Both QK and PV quantization with FP32 scales
    """
    if Hkv > Hq:
        # Each query head must have at least one KV head
        return

    PAGE_SIZE = 1  # This test doesn't cover paged KV
    DEVICE = torch.accelerator.current_accelerator()
    assert DEVICE is not None
    DTYPE = torch.bfloat16

    torch.manual_seed(10)
    inp_fp8, inp_ref, _, _ = construct_fp8_attention_inputs(
        B,
        Mkv,
        Mq,
        Hkv,
        Hq,
        K,
        PAGE_SIZE,
        DEVICE,
        DTYPE,
        # use_fp32_scales=False,
        use_symmetric=True,
    )
    # inp_fp8.quantize_pv_to_fp8 = False
    # inp_fp8.use_fp32_scales = False

    # 1. FP8 baseline
    inp_baseline = inp_fp8
    (
        baseline_attn_output_fp8,
        baseline_context_fp8,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_baseline, op=fmha.triton_splitk.FwOp
    )

    # 2. PV quantization
    inp_p_fp8 = inp_fp8
    inp_p_fp8.quantize_pv_to_fp8 = True
    (
        attn_output_pv_fp8,
        context_pv_fp8,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_p_fp8, op=fmha.triton_splitk.FwOp
    )
    check_sqnr(baseline_attn_output_fp8, attn_output_pv_fp8)
    # check_sqnr(baseline_context_fp8, context_pv_fp8)

    # 3. QK quantization
    inp_qk_fp8 = add_q_fp8_to_inputs(inp_fp8)
    inp_qk_fp8.quantize_pv_to_fp8 = False
    (
        attn_output_qk_fp8,
        context_qk_fp8,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_qk_fp8, op=fmha.triton_splitk.FwOp
    )
    check_sqnr(baseline_attn_output_fp8, attn_output_qk_fp8)
    # check_sqnr(baseline_context_fp8, context_qk_fp8, threshold=27)

    # 4. PV quantization + QK quantization + FP32 scales
    torch.manual_seed(10)
    inp_fp8, inp_ref, _, _ = construct_fp8_attention_inputs(
        B,
        Mkv,
        Mq,
        Hkv,
        Hq,
        K,
        PAGE_SIZE,
        DEVICE,
        DTYPE,
        use_fp32_scales=True,
        use_symmetric=True,
    )
    inp_qk_fp8_with_fp32_scales = add_q_fp8_to_inputs(inp_fp8)
    inp_qk_fp8_with_fp32_scales.quantize_pv_to_fp8 = True
    inp_qk_fp8_with_fp32_scales.use_fp32_scales = True
    (
        attn_output_qk_fp8_with_fp32_scales,
        context_qk_fp8_with_fp32_scales,
    ) = fmha._memory_efficient_attention_forward_requires_grad(
        inp_qk_fp8_with_fp32_scales, op=fmha.triton_splitk.FwOp
    )
    check_sqnr(
        baseline_attn_output_fp8, attn_output_qk_fp8_with_fp32_scales, threshold=27
    )
    # check_sqnr(baseline_context_fp8, context_qk_fp8_with_fp32_scales)
    # torch.testing.assert_close(
    #     baseline_attn_output_fp8, attn_output_qk_fp8_with_fp32, atol=0.125, rtol=1e-2
    # )


@disable_on_rocm
@sm90_or_better_only
@pytest.mark.parametrize("dtype_init", [torch.bfloat16])
@pytest.mark.parametrize("deterministic", [True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("B", [4, 8, 16])
@pytest.mark.parametrize("nheads", [6, 16])
@pytest.mark.parametrize("seq_len", [256, 512, 1024])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_fp8_attention(dtype_init, deterministic, causal, B, nheads, seq_len, head_dim):
    op = fmha.flash3.FwOp
    if not op.is_available():
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("FAv3 is not available")
    dtype_fp8 = torch.float8_e4m3fn
    if dtype_fp8 not in op.SUPPORTED_DTYPES:
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("FP8 is not supported")

    q = torch.randn(B, seq_len, nheads, head_dim, device="cuda", dtype=dtype_init)
    k = torch.randn(B, seq_len, nheads, head_dim, device="cuda", dtype=dtype_init)
    v = torch.randn(B, seq_len, nheads, head_dim, device="cuda", dtype=dtype_init)

    q_fp8, descale_q = fp8_per_head_quantize(q, dtype_fp8)
    k_fp8, descale_k = fp8_per_head_quantize(k, dtype_fp8)
    v_fp8, descale_v = fp8_per_head_quantize(v, dtype_fp8)

    q_fp8_packed = pack_fp8_tensorwise_per_head(q_fp8, descale_q, dtype_init)
    k_fp8_packed = pack_fp8_tensorwise_per_head(k_fp8, descale_k, dtype_init)
    v_fp8_packed = pack_fp8_tensorwise_per_head(v_fp8, descale_v, dtype_init)

    q_fp8_fake = q_fp8_packed.dequantize()
    k_fp8_fake = k_fp8_packed.dequantize()
    v_fp8_fake = v_fp8_packed.dequantize()

    out_ref = fmha.memory_efficient_attention_forward(
        q_fp8_fake, k_fp8_fake, v_fp8_fake, None, op=op
    )

    out = fmha.memory_efficient_attention_forward(
        q_fp8_packed,
        k_fp8_packed,
        v_fp8_packed,
        None,
        op=op,
    )

    # NOTE: output dtype of FP8 attention is hard-code to BF16 for now: https://fburl.com/jcfiqmg0
    assert out.dtype == torch.bfloat16, "FP8 output is not BF16"
    torch.testing.assert_close(out, out_ref, atol=3e-2, rtol=1e-4)


def _pack_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache_seqlens: List[int],
    bias_type,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    fmha.attn_bias.BlockDiagonalPaddedKeysMask,
]:
    batch, seq_len_q, head_q, head_d = q.shape
    _, max_len_kv, head_kv, _ = k.shape

    attn_bias = bias_type.from_seqlens(
        q_seqlen=[seq_len_q] * batch,
        kv_seqlen=cache_seqlens,
        kv_padding=max_len_kv,
    )

    q = q.view(1, -1, head_q, head_d)
    k = k.expand(-1, -1, head_q, -1).view(1, -1, head_q, k.shape[-1])
    v = v.expand(-1, -1, head_q, -1).view(1, -1, head_q, v.shape[-1])
    return q, k, v, attn_bias


@disable_on_rocm
@sm90_or_better_only
@pytest.mark.parametrize("dtype_init", [torch.bfloat16])
@pytest.mark.parametrize("deterministic", [True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("B", [4, 8, 16])
@pytest.mark.parametrize("nheads_q", [8, 16])
@pytest.mark.parametrize("seq_len_q", [1, 2, 4, 8])
@pytest.mark.parametrize("seq_len_kv", [256, 512, 1024, 2048])
@pytest.mark.parametrize("max_len_kv", [4096, 8192])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize(
    "bias",
    [
        fmha.attn_bias.BlockDiagonalPaddedKeysMask,
        fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask,
    ],
)
def test_fav3_kvsplit_attn(
    dtype_init,
    deterministic,
    causal,
    B,
    nheads_q,
    seq_len_q,
    seq_len_kv,
    max_len_kv,
    head_dim,
    bias,
):
    op = fmha.flash3.FwOp_KVSplit
    if not op.is_available():
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("FAv3 KVSplit is not available")
    nheads_kv = 1

    q = torch.randn(B, seq_len_q, nheads_q, head_dim, device="cuda", dtype=dtype_init)
    k = torch.randn(B, seq_len_kv, nheads_kv, head_dim, device="cuda", dtype=dtype_init)
    v = torch.randn(B, seq_len_kv, nheads_kv, head_dim, device="cuda", dtype=dtype_init)

    xq, xk, xv, attn_bias = _pack_input(q, k, v, [seq_len_kv] * B, bias)

    out_ref, lse_ref = fmha.memory_efficient_attention_forward_requires_grad(
        xq, xk, xv, attn_bias, op=fmha.flash3.FwOp
    )

    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        xq,
        xk,
        xv,
        attn_bias,
        op=op,
    )

    torch.testing.assert_close(out, out_ref, atol=4e-3, rtol=1e-4)

    torch.testing.assert_close(lse, lse_ref, atol=4e-3, rtol=1e-4)


@sm90_or_better_only
@cuda_only
@pytest.mark.parametrize(
    "op",
    _filter_unsupported_ops(
        (
            [
                fmha.flash.FwOp,
                fmha.cutlass.FwOp,
                fmha.flash3.FwOp,
                fmha.flash3.FwOp_KVSplit,
            ]
            if not torch.version.hip
            else [fmha.ck.FwOp]
        )
        + [fmha.triton_splitk.FwOp]
    ),
)
def test_nans_in_padding(op):
    """
    Create a batch of sequences with variable lengths, stored in padded format,
    and fill the unused positions in K/V with NaNs.
    This shouldn't affect the result, but currently FA3 produces NaNs in the output.
    The reason is probably that some sequences end in the middle of a K/V block,
    and NaNs leak into quantities like per-block maximum of Q@K used in FA algorithm.
    """
    nheads_kv = 1
    nheads_q = 8
    B = 64
    seq_len_q = 15
    max_len_kv = 256
    head_dim = 128
    dtype = torch.bfloat16
    page_size = 64

    padded_per_row_len = ((max_len_kv + page_size - 1) // page_size) * page_size

    assert padded_per_row_len == max_len_kv

    q = torch.randn(B, seq_len_q, nheads_q, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(B, max_len_kv, nheads_kv, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(B, max_len_kv, nheads_kv, head_dim, device="cuda", dtype=dtype)

    xq = q.view(1, -1, nheads_q, head_dim)
    xk = k.view(1, -1, nheads_kv, head_dim).expand(1, -1, nheads_q, -1)
    xv = v.view(1, -1, nheads_kv, head_dim).expand(1, -1, nheads_q, -1)

    # For non-paged FA3, the seqlens need to be a multiple of tile_size (128) since TMA loading V uses fixed tile-size.
    if op in [fmha.flash3.FwOp, fmha.flash3.FwOp_KVSplit]:
        tile_sz = 128
        seqlens = torch.randint(max_len_kv // tile_sz, size=(B,), device="cuda")
        seqlens = seqlens * tile_sz
    else:
        seqlens = torch.randint(max_len_kv, size=(B,), device="cuda")

    attn_bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=[seq_len_q] * B, kv_seqlen=seqlens.tolist(), kv_padding=max_len_kv
    )
    if type(attn_bias) not in op.SUPPORTED_ATTN_BIAS_TYPES:
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip(f"Op {op.NAME} doesn't support {type(attn_bias)}")

    out_ref, lse_ref = fmha.memory_efficient_attention_forward_requires_grad(
        xq, xk, xv, attn_bias, op=op
    )

    # Fill K/V with NaNs at padding positions.
    mask_uninitialized = (
        torch.arange(max_len_kv, device="cuda")[None, :].expand(B, max_len_kv)
        >= seqlens[:, None]
    )
    mask_uninitialized = mask_uninitialized[:, :, None, None]
    k.masked_fill_(mask_uninitialized, float("nan"))
    v.masked_fill_(mask_uninitialized, float("nan"))

    if op in [fmha.flash3.FwOp, fmha.flash3.FwOp_KVSplit]:
        # NOTE: FA3 without paged attention uses TMA to load KV from global memory to shared memory based on a fixed length,
        # which may load NaN elements for variable length cases.
        # So the current FA3 implementation (TMA KV loading) cannot handle NaNs during V loading, which can propagate NaNs to the output.
        # NaNs can occur in pre-allocated KV cache initialized with torch.empty()
        # In these cases, FA3 paged attention should be used instead, which uses cp.async to load KV from global memory to shared memory
        # based on the variable length (see: https://fburl.com/9q0rsyco)
        make_paged_kwargs = {
            "paged_type": fmha.attn_bias.PagedBlockDiagonalCausalWithOffsetPaddedKeysMask,
        }

        block_tables = torch.arange(
            B * padded_per_row_len // page_size, device="cuda", dtype=torch.int32
        ).reshape(B, -1)

        attn_bias_paged = attn_bias.make_paged(
            block_tables=block_tables,
            page_size=page_size,
            **make_paged_kwargs,  # type: ignore
        )
        axq = q.view(1, -1, nheads_q, head_dim)
        axk_padded = k.view(1, -1, nheads_kv, head_dim).expand(
            1, -1, nheads_q, head_dim
        )
        axv_padded = v.view(1, -1, nheads_kv, head_dim).expand(
            1, -1, nheads_q, head_dim
        )

        if type(attn_bias_paged) not in op.SUPPORTED_ATTN_BIAS_TYPES:
            if UNSUPPORTED_OP_PASSES:
                return
            pytest.skip(f"Op {op.NAME} doesn't support {type(attn_bias)}")
        out, lse = fmha.memory_efficient_attention_forward_requires_grad(
            axq,
            axk_padded,
            axv_padded,
            attn_bias_paged,
            op=op,
        )
        torch.testing.assert_close(out, out_ref, atol=4e-3, rtol=1e-4)

        torch.testing.assert_close(lse, lse_ref, atol=4e-3, rtol=1e-4)
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        xq,
        xk,
        xv,
        attn_bias,
        op=op,
    )

    torch.testing.assert_close(out, out_ref, atol=4e-3, rtol=1e-4)

    torch.testing.assert_close(lse, lse_ref, atol=4e-3, rtol=1e-4)


@sm80_or_better_only
def test_triton_splitk_numpy():
    import numpy

    q_seqlen = numpy.array([1])
    kv_seqlen = [1]
    options = {"device": "cuda", "dtype": torch.bfloat16}
    q_shape = [1, 1, 8, 128]
    kv_shape = [1, 4096, 1, 128]
    q = torch.randn(q_shape, **options)
    # force the mqa path to pick triton_splitk
    k = torch.randn(kv_shape, **options).expand(-1, -1, 8, -1)
    v = torch.randn(kv_shape, **options).expand(-1, -1, 8, -1)

    bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=q_seqlen,
        kv_padding=8192,
        kv_seqlen=kv_seqlen,
    )

    for _ in range(3):
        fmha.memory_efficient_attention_forward(
            q,
            k,
            v,
            attn_bias=bias,
            op=fmha.triton_splitk.FwOp,
        )
    torch.cuda.synchronize()


@sm80_or_better_only
def test_block_diagonal_bias_nan():
    xattn_q_seqlen = [3, 5, 3, 2]
    xattn_kv_seqlen = [0, 1028, 0, 1028]
    axq = torch.zeros(1, 13, 8, 1, 32).bfloat16().cuda()
    axk = torch.zeros(1, 2056, 8, 1, 32).bfloat16().cuda()
    axv = torch.zeros(1, 2056, 8, 1, 32).bfloat16().cuda()
    xattn_bias = fmha.attn_bias.BlockDiagonalMask.from_seqlens(
        q_seqlen=xattn_q_seqlen, kv_seqlen=xattn_kv_seqlen
    )
    y = fmha.memory_efficient_attention_forward(
        axq,
        axk,
        axv,
        attn_bias=xattn_bias,
        op=None,
    )
    assert not torch.isnan(y).any()


@pytest.mark.parametrize("scale", [0.0, -0.125, math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ck_tile_capability_guards(request, scale, device):
    if device == "cuda":
        request.getfixturevalue("ck_tile_ops")
    q = torch.randn(1, 64, 2, 64, device=device, dtype=torch.float16)
    bias = torch.zeros(1, 2, 64, 64, device=device, dtype=q.dtype)
    cases = (
        (fmha.Inputs(q, q, q, p=0.1), "dropout > 0.0"),
        (fmha.Inputs(q, q, q, attn_bias=bias), "attn_bias type"),
        (fmha.Inputs(q, q, q, scale=scale), "positive finite scale"),
    )
    for cls in (fmha.ck_tile.FwOp, fmha.ck_tile.BwOp):
        for inp, expected in cases:
            reasons = cls.not_supported_reasons(inp)
            if not any(expected in reason for reason in reasons):
                raise AssertionError(f"expected {expected!r} in {reasons}")
    if device == "cuda":
        with pytest.raises(RuntimeError, match="positive finite scale"):
            fmha.ck_tile.FwOp.OPERATOR(q, q, q, None, None, -1, -1, 0, 0, scale)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "name,shape,step,expected",
    [
        ("query", (1, 64, 2, 12), 1, "head dimensions"),
        ("query", (0, 64, 2, 64), 1, "nonempty sequences"),
        ("query", (1, 0, 2, 64), 1, "nonempty sequences"),
        ("key", (1, 0, 2, 64), 1, "nonempty sequences"),
        ("query", (1, 64, 2, 64), 2, "contiguous head dimensions"),
        ("key", (1, 64, 2, 64), 2, "contiguous head dimensions"),
        ("value", (1, 64, 2, 64), 2, "contiguous head dimensions"),
    ],
)
def test_ck_tile_layout_guards(request, device, name, shape, step, expected):
    if device == "cuda":
        request.getfixturevalue("ck_tile_ops")
    tensors = {
        name: torch.empty(
            shape[0], 64, 2, shape[-1], device=device, dtype=torch.float16
        )
        for name in ("query", "key", "value")
    }
    tensors[name] = torch.empty(
        *shape[:-1], shape[-1] * step, device=device, dtype=torch.float16
    )[..., ::step]
    if name == "key" and shape[1] == 0:
        tensors["value"] = tensors["key"]
    inp = fmha.Inputs(**tensors)
    for cls in (fmha.ck_tile.FwOp, fmha.ck_tile.BwOp):
        reasons = cls.not_supported_reasons(inp)
        assert any(expected in reason for reason in reasons), reasons
    if device == "cuda":
        with pytest.raises(RuntimeError, match=expected):
            fmha.ck_tile.FwOp.OPERATOR(
                inp.query, inp.key, inp.value, None, None, -1, -1, 0, 0, 0.125
            )


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_ck_tile_dispatch_killswitch(monkeypatch, enabled):
    monkeypatch.setattr(torch.version, "cuda", None)
    ops = (fmha.ck_tile.FwOp, fmha.ck_tile.BwOp, fmha.ck.FwOp, fmha.ck.BwOp)
    for op in ops:
        monkeypatch.setattr(op, "SUPPORTED_DEVICES", {"cpu"})
        monkeypatch.setattr(op, "is_available", classmethod(lambda cls: True))
    monkeypatch.setattr(
        fmha.dispatch,
        "justknobs_check",
        lambda name: name == fmha.dispatch._CK_TILE_KNOB and enabled,
    )
    q = torch.empty(1, 64, 2, 64, dtype=torch.float16)
    inp = fmha.Inputs(q, q, q)
    backend = fmha.ck_tile if enabled else fmha.ck
    assert fmha.dispatch._dispatch_fw(inp, needs_gradient=True) is backend.FwOp
    assert fmha.dispatch._dispatch_bw(inp, varlen_lse_packed=False) is backend.BwOp


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("kv_heads", [1, 2], ids=["gqa", "mha"])
@pytest.mark.parametrize("permuted", [False, True], ids=["contiguous", "permuted"])
def test_ck_tile_meta(dtype, kv_heads, permuted):
    if not all(cls.is_available() for cls in (fmha.ck_tile.FwOp, fmha.ck_tile.BwOp)):
        pytest.skip("CK Tile native operators were not built")
    q, k, v = [
        torch.empty(2, heads, length, 128, device="meta", dtype=dtype).transpose(1, 2)
        for length, heads in ((73, 2), (109, kv_heads), (109, kv_heads))
    ]
    if not permuted:
        q, k, v = [x.contiguous() for x in (q, k, v)]
    out, lse = fmha.ck_tile.FwOp.OPERATOR(q, k, v, None, None, -1, -1, 0, 0, 0.125)
    assert out.shape == q.shape
    assert lse.shape == (2, 2, 73) and lse.dtype == torch.float32
    dq, dk, dv = fmha.ck_tile.BwOp.OPERATOR(
        q, q, k, v, out, lse, None, None, -1, -1, 0, 0, 0.125
    )
    for grad, inp in zip((dq, dk, dv), (q, k, v)):
        assert grad.shape == inp.shape
        assert grad.dtype == inp.dtype
        assert grad.device == inp.device
        assert grad.is_contiguous()
        expected = torch.empty_like(inp, memory_format=torch.contiguous_format)
        assert grad.stride() == expected.stride()


@pytest.mark.parametrize("shape", [(2, 2**20, 256, 8), (2, 1, 2**28, 8)])
def test_ck_tile_forward_output_stride_overflow(ck_tile_ops, shape):
    q = torch.empty(2, 1, 1, 8, device="cuda", dtype=torch.float16).expand(shape)
    k = q[:, :1]
    with pytest.raises(RuntimeError, match="CK Tile output strides must fit int32"):
        ck_tile_ops[0].OPERATOR(q, k, k, None, None, -1, -1, 0, 0, 0.125)


@pytest.mark.parametrize("group", [False, True])
def test_ck_tile_backward_gqa_stride_overflow(ck_tile_ops, group):
    batch = 1 if group else 2
    kv_len = 2**21 + 1
    q = torch.empty(batch, 1, 8, 128, device="cuda", dtype=torch.float16)
    k = torch.empty(batch, 1, 1, 128, device="cuda", dtype=q.dtype).expand(
        batch, kv_len, 1, 128
    )
    lse = torch.empty(batch, 8, 1, device="cuda", dtype=torch.float32)
    sq = torch.tensor([0, 1], device="cuda", dtype=torch.int32) if group else None
    sk = torch.tensor([0, kv_len], device="cuda", dtype=torch.int32) if group else None
    reason = "per-head span" if group else "output strides"
    with pytest.raises(RuntimeError, match=f"CK Tile {reason} must fit int32"):
        ck_tile_ops[1].OPERATOR(q, q, k, k, q, lse, sq, sk, 1, kv_len, 0, 0, 0.125)


def test_ck_tile_nondefault_stream_and_graph(ck_tile_ops, deterministic_mode):
    q, k, v = [
        torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.float16) for _ in range(3)
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out, ctx = fmha.ck_tile.FwOp.apply(fmha.Inputs(q, k, v), True)
            fmha.ck_tile.BwOp.apply(ctx, fmha.Inputs(q, k, v), q)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, ctx = fmha.ck_tile.FwOp.apply(fmha.Inputs(q, k, v), True)
            grads = fmha.ck_tile.BwOp.apply(ctx, fmha.Inputs(q, k, v), q)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    expected, ctx = fmha.ck_tile.FwOp.apply(fmha.Inputs(q, k, v), True)
    expected_grads = fmha.ck_tile.BwOp.apply(ctx, fmha.Inputs(q, k, v), q)
    torch.testing.assert_close(out, expected)
    for name in ("dq", "dk", "dv"):
        torch.testing.assert_close(
            getattr(grads, name), getattr(expected_grads, name), atol=0.008, rtol=0.008
        )
    if torch.are_deterministic_algorithms_enabled():
        saved = [getattr(grads, name).clone() for name in ("dq", "dk", "dv")]
        for _ in range(4):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            for name, expected_grad in zip(("dq", "dk", "dv"), saved):
                assert torch.equal(
                    getattr(grads, name).view(torch.int16),
                    expected_grad.view(torch.int16),
                )


@pytest.mark.parametrize("dim", [-1, 0])
def test_unbind_vector_backward(dim: int) -> None:
    x = torch.arange(3.0, requires_grad=True)
    grad = torch.tensor([2.0, 3.0, 5.0])
    tensors = unbind(x, dim)
    torch.autograd.backward(tensors, grad.unbind(dim))
    torch.testing.assert_close(x.grad, grad)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 3, 4)])
def test_stack_or_none_negative_dim(shape) -> None:
    x = torch.randn(shape, requires_grad=True)
    for dim in range(-x.ndim, 0):
        tensors = x.unbind(dim)
        assert get_stack_strides(tensors, dim) == x.stride()
        stacked = stack_or_none(tensors, dim)
        assert stacked is not None
        torch.testing.assert_close(stacked, torch.stack(tensors, dim))
        assert _get_storage_base(stacked) == _get_storage_base(x)
        grad = torch.arange(x.numel(), dtype=x.dtype).reshape(x.shape)
        stacked.backward(grad)
        torch.testing.assert_close(x.grad, grad)
        x.grad = None


@pytest.mark.parametrize("dim", [-2, -1, 0, 1])
def test_stack_or_none_overlapping_views(dim: int) -> None:
    x = torch.arange(4.0).unfold(0, 3, 1).requires_grad_()
    tensors = x.unbind(dim)
    stacked = stack_or_none(tensors, dim)
    assert stacked is not None
    torch.testing.assert_close(stacked, torch.stack(tensors, dim))
    assert _get_storage_base(stacked) == _get_storage_base(x)
    grad = torch.arange(x.numel(), dtype=x.dtype).reshape(x.shape)
    stacked.backward(grad)
    torch.testing.assert_close(x.grad, grad)


def test_get_stack_strides_negative_dim_out_of_range() -> None:
    tensors = torch.arange(4.0).unfold(0, 3, 1).unbind(-1)
    assert get_stack_strides(tensors, -3) is None
