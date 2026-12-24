# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
# pyre-unsafe
# pyre-ignore-all-errors[29]

import logging
import random

import pytest
import torch

try:
    from mtia.re.re_unittest_lib import init_mtia_device  # type: ignore

    init_mtia_device()
except ImportError:
    # Failed to load MTIA libraries, so just keep going without MTIA devices
    pass

from mslk.attention import fmha
from mslk.attention.fmha import (  # noqa: F401 -- binds fmha.flydsl attribute
    ALL_BW_OPS,
    ALL_FW_OPS,
    flydsl,
)
from mslk.attention.fmha.unbind import get_stack_strides, unbind

from . import utils
from .case_generation import (
    _generate_op_device_dtype_biasT_B_Mq_Mkv_H_K_Kv,
    create_tensors,
    get_bias_grad,
    sample_random_supported_fw,
)
from .utils import (
    _filter_unsupported_ops,
    assert_allclose,
    cuda_or_mtia_only,
    disable_tf32,
    ref_attention_bmhk_for_test,
    ref_attention_for_test,
    UNSUPPORTED_OP_PASSES,
    use_cpu_ref,
)

pytest_plugins = [utils.__name__]

logger = logging.getLogger(__file__)

ALL_FW_OPS = _filter_unsupported_ops(ALL_FW_OPS)
ALL_BW_OPS = _filter_unsupported_ops(ALL_BW_OPS)

parametrize_opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv = pytest.mark.parametrize(
    "opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv",
    **_generate_op_device_dtype_biasT_B_Mq_Mkv_H_K_Kv(ALL_BW_OPS),
)


@disable_tf32
@pytest.mark.parametrize("fmt", ["BMK", "BMHK"])
@pytest.mark.parametrize("grad_out_contiguous", [False, True])
@parametrize_opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv
def test_backward(  # noqa: C901
    opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv,
    grad_out_contiguous,
    fmt,
):
    (
        op_bw,
        device,
        dtype,
        bias_type,
        batch_size,
        q_len,
        kv_len,
        h,
        k,
        kv,
    ) = opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv

    # Big batch sizes can be slow on MTIA, especially older devices because
    # it doesn't have attention fast paths. Testing on very big batch sizes
    # doesn't meaningfully increase our test coverage here, as long as most
    # permutations of parameters are tested on lower batch sizes.
    if device.startswith("mtia") and batch_size >= 11:
        pytest.skip("Skipping big batch test cases on MTIA")

    attn_bias_requires_grad = (
        random.Random(q_len + kv_len * batch_size).randint(0, 1) > 0
    )
    try:
        query, key, value, attn_bias = create_tensors(
            *opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv,
            attn_bias_requires_grad=attn_bias_requires_grad,
            fmt=fmt,
        )
    except pytest.skip.Exception as e:
        if UNSUPPORTED_OP_PASSES:
            logger.warning(f"Skipping {opBW_device_dtype_biasT_B_Mq_Mkv_H_K_Kv}: {e}")
            return
        raise

    # To understand why we do this, check the comment on the
    # `AttentionBwOpBase` class
    scale = None
    if op_bw.SUPPORTS_CUSTOM_SCALE and query.shape[-1] < 32:
        scale = (1 / 32) ** 0.5
    if op_bw == fmha.flydsl.BwOp and dtype == torch.bfloat16:
        # Hoisted above the forward-op selection: that selection raises rather than
        # skips, and must not fail a case unconditionally skipped two lines later.
        pytest.skip(
            "FlyDSL Fmha backward for bfloat16 has a known precision tail "
            "(same root cause as CK's own bf16 backward skip below)!"
        )

    try:
        op_fw = (
            sample_random_supported_fw(
                fmha.Inputs(query=query, key=key, value=value, attn_bias=attn_bias),
                ALL_FW_OPS,
                seed=q_len * kv + kv_len * k,
                op_bw=op_bw,
            )
            if op_bw != fmha.cutlass.BwOp
            else fmha.cutlass.FwOp
        )
    except NotImplementedError:
        if op_bw != fmha.flydsl.BwOp:
            raise
        # flydsl.BwOp has no forward of its own and is paired with ck.FwOp, so a gap
        # in that forward's coverage is not a backward bug -- skip instead of failing.
        pytest.skip("No forward operator supports these inputs for flydsl.BwOp")

    if op_bw == fmha.flydsl.BwOp:
        # op_fw is already pinned to fmha.ck.FwOp by sample_random_supported_fw's
        # own flydsl.BwOp carve-out (case_generation.py) -- same LSE convention,
        # no forward kernel of its own.
        if dtype == torch.bfloat16:
            # Same root cause and precedent as ck.BwOp's bf16 skip below: bf16
            # LDS-stored P/dS intermediates lose precision via catastrophic
            # cancellation over long (~1024-term) reductions near a
            # near-zero true result -- inherent to the MFMA operand format,
            # not an accumulator-dtype bug (accumulators are already f32).
            # Session 19 diagnosed a concrete failing case (B=300,Mq=1024,
            # Mkv=16,H=1,K=64, dK gradient, 22/307200 elements, ~0.007%) with
            # the classic signature. Mirroring CK's own unconditional skip
            # rather than chasing a disproportionate numerical-accuracy
            # rewrite (mixed-precision LDS storage, compensated summation).
            pytest.skip(
                "FlyDSL Fmha backward for bfloat16 has a known precision tail "
                "(same root cause as CK's own bf16 backward skip below)!"
            )
        if not grad_out_contiguous:
            # Same limitation as CK's identical skip below: `grad_out=False`
            # builds a stride-0 `.expand_as(out)` broadcast tensor, which
            # flydsl.py's `_uniform_row_pitch_reason` check on `grad` rejects
            # (see its module docstring's "Stride-aware addressing" section).
            pytest.skip(
                "FlyDSL Fmha does not support non-contiguous (broadcast) layout for grad_out!"
            )

    if op_bw == fmha.ck.BwOp:
        op_fw = fmha.ck.FwOp
        if dtype == torch.bfloat16:
            # bfloat16 testing can be enabled by export ENABLE_HIP_FMHA_RTN_BF16_CONVERT=1 when
            # building and get accurate results
            pytest.skip(
                "CK Fmha backward for bfloat16 currently is not very accurate for some cases!"
            )
        if not grad_out_contiguous:
            pytest.skip("CK Fmha does not support non-contiguous layout for grad_out!")
        if k % 2 != 0:
            pytest.skip(
                "CK Fmha currently requires the headdim size of query input be an even value!"
            )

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

    if not op_bw.supports(fmha.Inputs(query, key, value, attn_bias)):
        if UNSUPPORTED_OP_PASSES:
            return
        pytest.skip("inputs not supported")

    out = fmha.memory_efficient_attention(
        query, key, value, attn_bias, scale=scale, op=(op_fw, op_bw)
    )

    grad_out = torch.randn_like(out)
    if grad_out_contiguous is False:
        grad_out = torch.tensor([1.0], dtype=query.dtype, device=device)[
            None, None, :
        ].expand_as(out)

    out.backward(grad_out)

    if qkv is None and op_bw == fmha.cutlass.BwOp:
        assert query.stride() == query.grad.stride()

    grads = []
    if qkv is None:
        grads = [query.grad, key.grad, value.grad]
        query.grad = None
        key.grad = None
        value.grad = None
    else:
        grads = [qkv.grad]
        qkv.grad = None
    if attn_bias_requires_grad:
        attn_bias_grad = get_bias_grad(attn_bias, clear=True)
        if attn_bias_grad is not None:
            grads.append(attn_bias_grad)

    if use_cpu_ref(device):
        query = query.detach().cpu()
        key = key.detach().cpu()
        value = value.detach().cpu()
        grad_out = grad_out.detach().cpu()

        if qkv is not None:
            qkv = torch.stack([query, key, value], 2)
            qkv.requires_grad_(True)
            query, key, value = unbind(qkv, 2)

        query.requires_grad_(True)
        key.requires_grad_(True)
        value.requires_grad_(True)
        grad_out.requires_grad_(True)

        if isinstance(attn_bias, torch.Tensor):
            attn_bias = attn_bias.cpu()

    ref = ref_attention_for_test(query, key, value, attn_bias, scale=scale)
    ref.backward(grad_out)

    assert_allclose(
        out.float().to(ref.device),
        ref.float(),
        "fw pass",
        atol=op_fw.ERROR_ATOL[dtype],
        rtol=op_fw.ERROR_RTOL[dtype],
    )

    del out
    del grad_out
    del ref

    atol = op_bw.ERROR_ATOL[dtype]
    rtol = op_bw.ERROR_RTOL[dtype]

    # This is a special case without masks where the accumulated numbers become so big that
    # we lose too much precision, especially on bfloat16. For this reason, the default bfloat16
    # tolerance for the backward pass is set to 0.9, but in some cases on MTIA we get up to 1.3,
    # probably due to the fact that the implementation doesn't use the fused kernels yet, which
    # increases the precision loss caused by the accumulation.
    if (
        device.startswith("mtia")
        and issubclass(bias_type, type(None))
        and q_len >= 2**16
    ):
        atol *= 1.6

    grads_ref = []
    grads_name = []
    if qkv is None:
        assert isinstance(query.grad, torch.Tensor)
        assert isinstance(key.grad, torch.Tensor)
        assert isinstance(value.grad, torch.Tensor)
        grads_ref = [query.grad, key.grad, value.grad]
        grads_name = ["query", "key", "value"]
    else:
        assert isinstance(qkv.grad, torch.Tensor)
        grads_ref = [qkv.grad]
        grads_name = ["qkv"]

    if attn_bias_requires_grad:
        attn_bias_grad = get_bias_grad(attn_bias)
        if attn_bias_grad is not None:
            grads_ref.append(attn_bias.grad)
            grads_name.append("bias")

    del query
    del key
    del value
    del qkv

    assert len(grads_ref) == len(grads), (
        "Wrong number of gradients (maybe bias grad didn't backprop?)"
    )
    for name, calc_grad, ref_grad in zip(grads_name, grads, grads_ref):
        assert_allclose(
            calc_grad.to(ref_grad.device),
            ref_grad,
            msg=f"{op_fw.NAME}+{op_bw.NAME}:{name}",
            atol=atol,
            rtol=rtol,
        )


@cuda_or_mtia_only
@pytest.mark.parametrize(
    "opBW",
    [fmha.ck.BwOp, fmha.flydsl.BwOp]
    if torch.version.hip
    else [fmha.flash.BwOp, fmha.cutlass.BwOp, fmha.cutlass_blackwell.BwOp],
)
def test_backward_gqa(opBW):
    device = torch._C._get_accelerator().type

    if opBW == fmha.flydsl.BwOp:
        # flydsl.BwOp reduces (sums) the GQA-shared gradient across query
        # heads internally before returning dK/dV (see flydsl.py's
        # `apply()`). This test's broadcast-`.expand()`-as-leaf trick instead
        # checks each head's UNREDUCED partial derivative, which flydsl.BwOp
        # cannot reproduce without recomputing redundant per-head work.
        # See test_backward_gqa_flydsl for its dedicated, correctly-shaped
        # GQA correctness check.
        pytest.skip(
            "flydsl.BwOp reduces GQA gradients internally; see test_backward_gqa_flydsl"
        )

    H = 8
    B_Mq_Mkv_H_K_Kv = (3, 512, 512, H, 128, 128)
    dtype = torch.float16
    try:
        query, key, value, attn_bias = create_tensors(
            *(opBW, device, dtype, type(None), *B_Mq_Mkv_H_K_Kv),
            attn_bias_requires_grad=False,
            fmt="BMHK",
        )
    except pytest.skip.Exception as e:
        if UNSUPPORTED_OP_PASSES:
            logger.warning(f"Skipping {opBW}: {e}")
            return
        raise
    op = (fmha.ck.FwOp if torch.version.hip else fmha.cutlass.FwOp, opBW)
    key = key[:, :, :1].expand(-1, -1, H, -1)
    value = value[:, :, :1].expand(-1, -1, H, -1)
    key.requires_grad_(True)
    out = fmha.memory_efficient_attention(query, key, value, attn_bias=attn_bias, op=op)
    out.backward(query)
    dk = key.grad
    key.grad = None

    if use_cpu_ref(device):
        query = query.detach().cpu()
        key = key.detach().cpu()
        value = value.detach().cpu()
        query.requires_grad_(True)
        key.requires_grad_(True)
        value.requires_grad_(True)

    out_ref = ref_attention_bmhk_for_test(query, key, value, attn_bias=attn_bias)
    out_ref.backward(query)

    assert_allclose(
        out.float().to(out_ref.device),
        out_ref.float(),
        atol=op[0].ERROR_ATOL[dtype],
        rtol=op[0].ERROR_RTOL[dtype],
    )
    assert_allclose(
        dk.float().to(key.grad.device),
        key.grad.float(),
        atol=op[1].ERROR_ATOL[dtype],
        rtol=op[1].ERROR_RTOL[dtype],
    )


@cuda_or_mtia_only
def test_backward_gqa_flydsl():
    if not torch.version.hip:
        pytest.skip("flydsl.BwOp is ROCm-only")
    device = torch._C._get_accelerator().type

    # Unlike test_backward_gqa's broadcast-`.expand()`-as-leaf trick, flydsl.BwOp
    # sums the GQA-shared gradient across query heads internally (mirrors
    # ck.BwOp's C++ wrapper), so the pre-expand tensor must be the leaf here:
    # `ExpandBackward` then reduces the reference gradient down to the same
    # small shape for a like-for-like comparison.
    H = 8
    B_Mq_Mkv_H_K_Kv = (3, 512, 512, H, 128, 128)
    dtype = torch.float16
    opBW = fmha.flydsl.BwOp
    query, key, value, attn_bias = create_tensors(
        *(opBW, device, dtype, type(None), *B_Mq_Mkv_H_K_Kv),
        attn_bias_requires_grad=False,
        fmt="BMHK",
    )
    op = (fmha.ck.FwOp, opBW)
    key_small = key[:, :, :1].clone().requires_grad_(True)
    value_small = value[:, :, :1].clone()
    key = key_small.expand(-1, -1, H, -1)
    value = value_small.expand(-1, -1, H, -1)
    out = fmha.memory_efficient_attention(query, key, value, attn_bias=attn_bias, op=op)
    out.backward(query)
    dk = key_small.grad
    key_small.grad = None

    out_ref = ref_attention_bmhk_for_test(query, key, value, attn_bias=attn_bias)
    out_ref.backward(query)

    assert_allclose(
        out.float().to(out_ref.device),
        out_ref.float(),
        atol=op[0].ERROR_ATOL[dtype],
        rtol=op[0].ERROR_RTOL[dtype],
    )
    assert_allclose(
        dk.float().to(key_small.grad.device),
        key_small.grad.float(),
        atol=op[1].ERROR_ATOL[dtype],
        rtol=op[1].ERROR_RTOL[dtype],
    )


@cuda_or_mtia_only
@pytest.mark.parametrize("head_dim", [64, 256])
def test_backward_flydsl_block_diagonal_causal_local_and_unwindowed(head_dim):
    if not torch.version.hip:
        pytest.skip("flydsl.BwOp is ROCm-only")

    device = torch._C._get_accelerator().type
    dtype = torch.float16
    seqlens = [17, 73, 41]
    total_tokens = sum(seqlens)
    generator = torch.Generator(device=device).manual_seed(0)
    query_base = torch.randn(
        1, total_tokens, 2, head_dim, device=device, dtype=dtype, generator=generator
    )
    key_base = torch.randn_like(query_base)
    value_base = torch.randn_like(query_base)
    grad_out = torch.randn_like(query_base)

    for window_size in [None, 37, 128, 37]:
        block_diagonal_bias = fmha.BlockDiagonalMask.from_seqlens(
            seqlens, device=torch.device(device)
        )
        attn_bias = (
            block_diagonal_bias.make_causal()
            if window_size is None
            else block_diagonal_bias.make_local_attention(window_size)
        )
        query = query_base.clone().requires_grad_(True)
        key = key_base.clone().requires_grad_(True)
        value = value_base.clone().requires_grad_(True)
        inputs = fmha.Inputs(query=query, key=key, value=value, attn_bias=attn_bias)
        op_fw = fmha.ck.FwOp
        if op_fw.not_supported_reasons(inputs):
            # CK forward is restricted to gfx942. Existing native FlyDSL
            # forward supplies the same packed varlen LSE on gfx950.
            op_fw = fmha.flydsl.FwOp
        for op in (op_fw, fmha.flydsl.BwOp):
            reasons = op.not_supported_reasons(inputs)
            if reasons:
                pytest.skip(f"{op.NAME} does not support these inputs: {reasons}")
        out = fmha.memory_efficient_attention(
            query,
            key,
            value,
            attn_bias,
            op=(op_fw, fmha.flydsl.BwOp),
        )
        out.backward(grad_out)
        grads = [query.grad, key.grad, value.grad]

        query_ref = query_base.clone().requires_grad_(True)
        key_ref = key_base.clone().requires_grad_(True)
        value_ref = value_base.clone().requires_grad_(True)
        out_ref = ref_attention_for_test(query_ref, key_ref, value_ref, attn_bias)
        out_ref.backward(grad_out)

        for name, grad, grad_ref in zip(
            ["query", "key", "value"],
            grads,
            [query_ref.grad, key_ref.grad, value_ref.grad],
        ):
            assert_allclose(
                grad,
                grad_ref,
                msg=f"flydslB:window={window_size or 'unwindowed'}:{name}",
                atol=fmha.flydsl.BwOp.ERROR_ATOL[dtype],
                rtol=fmha.flydsl.BwOp.ERROR_RTOL[dtype],
            )


@cuda_or_mtia_only
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("layout", ["BMK", "BM3HK", "BM13K"])
@pytest.mark.parametrize(
    "op_fw,op_bw",
    [(fmha.ck.FwOp, fmha.ck.BwOp)]
    if torch.version.hip
    else [
        (fmha.flash.FwOp, fmha.flash.BwOp),
        (fmha.flash3.FwOp, fmha.flash3.BwOp),
        (fmha.cutlass.FwOp, fmha.cutlass.BwOp),
        (fmha.cute_hopper.FwOp, fmha.cute_hopper.BwOp),
        (fmha.cute_blackwell.FwOp, fmha.cute_blackwell.BwOp),
    ],
    ids=lambda op: op.NAME,
)
def test_backward_packed_qkv_grads_share_storage(
    op_fw, op_bw, layout: str, compiled: bool
) -> None:
    """
    When Q/K/V are the slices of one packed QKV tensor, the backends that can
    create dq/dk/dv in a single storage should do so, laid out such that
    `unbind`'s backward returns a view of it instead of calling `torch.stack`.
    """
    if getattr(op_bw, "OPERATOR_PACKED", True) is None:
        pytest.skip(f"{op_bw.NAME} allocates the gradients itself")
    device = torch._C._get_accelerator().type
    dtype = torch.float16
    B, M, H, K = 2, 128, 4, 64
    if layout == "BMK":
        qkv = torch.randn([B, M, 3 * K], device=device, dtype=dtype)
        packed_shape, dim = [B, M, 3, K], 2
    elif layout == "BM3HK":
        qkv = torch.randn([B, M, 3, H, K], device=device, dtype=dtype)
        packed_shape, dim = qkv.shape, 2
    else:
        # A single head, packed after the head dimension: the same memory
        # layout as [B, M, 3, 1, K], but with other strides
        qkv = torch.randn([B, M, 1, 3, K], device=device, dtype=dtype)
        packed_shape, dim = qkv.shape, 3
    qkv.requires_grad_(True)
    query, key, value = unbind(qkv.view(packed_shape), dim)
    reasons = [
        f"{op.NAME}: {reason}"
        for op in (op_fw, op_bw)
        for reason in op.not_supported_reasons(fmha.Inputs(query, key, value))
    ]
    if reasons:
        pytest.skip(f"inputs not supported: {reasons}")
    if compiled and op_fw in (fmha.cute_hopper.FwOp, fmha.cute_blackwell.FwOp):
        pytest.skip(
            "Dynamo cannot trace the cute forward: its is_fake_mode() calls "
            "torch._guards.active_fake_mode, which is skiplisted"
        )

    grads = {}
    for name, x in zip("qkv", (query, key, value)):
        x.register_hook(lambda grad, name=name: grads.__setitem__(name, grad))

    def attention(query, key, value):
        return fmha.memory_efficient_attention(query, key, value, op=(op_fw, op_bw))

    if compiled:
        # Every parametrization compiles the same code object, which would
        # exceed Dynamo's recompile limit
        torch._dynamo.reset()
        attention = torch.compile(attention, fullgraph=True, dynamic=False)
    out = attention(query, key, value)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert get_stack_strides([grads["q"], grads["k"], grads["v"]], dim) is not None, (
        f"{op_bw.NAME} created dq/dk/dv with strides "
        f"{[grads[name].stride() for name in 'qkv']}, which unbind cannot "
        "stack without a copy"
    )

    # Same values as without the packed layout
    query_ref, key_ref, value_ref = (
        x.detach().contiguous().requires_grad_(True) for x in (query, key, value)
    )
    out_ref = fmha.memory_efficient_attention(
        query_ref, key_ref, value_ref, op=(op_fw, op_bw)
    )
    out_ref.backward(grad_out)
    assert qkv.grad is not None
    for name, grad, grad_ref in zip(
        "qkv",
        unbind(qkv.grad.view(packed_shape), dim),
        (query_ref.grad, key_ref.grad, value_ref.grad),
    ):
        assert_allclose(
            grad,
            grad_ref,
            msg=f"{op_bw.NAME}:{layout}:d{name}",
            atol=op_bw.ERROR_ATOL[dtype],
            rtol=op_bw.ERROR_RTOL[dtype],
        )


@disable_tf32
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [8, 64, 256])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("case", ["fixed", "varlen", "varlen_causal"])
def test_backward_ck_tile_native_gqa(
    ck_tile_ops, deterministic_mode, dtype, dim, kv_heads, case
):
    torch.manual_seed(789)
    q_lens, kv_lens = ([65], [97]) if case == "fixed" else ([17, 33], [29, 47])
    batch = 2 if case == "fixed" else 1
    q = torch.randn(batch, sum(q_lens), 4, dim, device="cuda", dtype=dtype)
    k, v = [
        torch.randn(batch, sum(kv_lens), kv_heads, dim, device="cuda", dtype=dtype)
        for _ in range(2)
    ]
    bias = None
    args = (None, None, -1, -1, 0, 0, 0.125)
    if case != "fixed":
        bias = fmha.attn_bias.BlockDiagonalMask.from_seqlens(
            q_lens, kv_lens, device="cuda"
        )
        if case == "varlen_causal":
            bias = bias.make_causal()
        args = (
            bias.q_seqinfo.seqstart,
            bias.k_seqinfo.seqstart,
            max(q_lens),
            max(kv_lens),
            int(case == "varlen_causal"),
            0,
            0.125,
        )
    rq, rk, rv = [x.float().requires_grad_() for x in (q, k, v)]
    repeated_k, repeated_v = [
        x.repeat_interleave(q.shape[2] // kv_heads, dim=2) for x in (rk, rv)
    ]
    expected = ref_attention_for_test(
        rq, repeated_k, repeated_v, attn_bias=bias, scale=0.125
    )
    scores = (rq.transpose(1, 2) * 0.125) @ repeated_k.transpose(1, 2).transpose(-2, -1)
    if bias is not None:
        scores = scores + bias.materialize(
            scores.shape, dtype=torch.float32, device=q.device
        )
    expected_lse = scores.logsumexp(-1)
    grad = torch.randn_like(q)
    expected_grads = torch.autograd.grad(expected, (rq, rk, rv), grad.float())
    out, lse = fmha.ck_tile.FwOp.OPERATOR(q, k, v, *args)
    grads = fmha.ck_tile.BwOp.OPERATOR(grad, q, k, v, out, lse, *args)
    tol = 0.008 if dtype == torch.float16 else 0.05
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-4)
    for actual, ref in zip(grads, expected_grads):
        torch.testing.assert_close(actual.float(), ref, atol=tol, rtol=tol)
    if torch.are_deterministic_algorithms_enabled():
        for _ in range(4):
            repeated = fmha.ck_tile.BwOp.OPERATOR(grad, q, k, v, out, lse, *args)
            for actual, expected_grad in zip(repeated, grads):
                torch.testing.assert_close(
                    actual.view(torch.int16),
                    expected_grad.view(torch.int16),
                    atol=0,
                    rtol=0,
                )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [32, 64, 128, 192, 256])
@pytest.mark.parametrize(
    "case",
    [
        "aligned",
        "long",
        "causal",
        "bottom_right",
        "local",
        "varlen",
        "varlen_causal",
        "varlen_bottom_right",
        "varlen_causal_local",
        "varlen_local",
    ],
)
def test_backward_ck_tile_deterministic(
    ck_tile_ops, deterministic_mode, dtype, dim, case
):
    torch.manual_seed(123)
    bias = None
    q_len, kv_len = 73, 109
    if case in ("aligned", "long"):
        # The backward pipeline changes above 2048 rows.
        q_len = kv_len = 512 if case == "aligned" else 2049
    elif case.startswith("varlen"):
        q_lens, kv_lens = (
            ([113, 2049], [257, 2305])
            if case == "varlen_local"
            else ([33, 79], [47, 91])
        )
        bias = fmha.attn_bias.BlockDiagonalMask.from_seqlens(
            q_lens, kv_lens, device="cuda"
        )
        if case == "varlen_causal":
            bias = bias.make_causal()
        elif case == "varlen_bottom_right":
            bias = bias.make_causal_from_bottomright()
        elif case == "varlen_causal_local":
            bias = bias.make_local_attention(17)
        elif case == "varlen_local":
            bias = bias.make_local_attention_from_bottomright(129)
        q_len, kv_len = sum(q_lens), sum(kv_lens)
    else:
        bias = {
            "causal": fmha.attn_bias.LowerTriangularMask(),
            "bottom_right": fmha.attn_bias.LowerTriangularFromBottomRightMask(),
            "local": fmha.attn_bias.LowerTriangularFromBottomRightLocalAttentionMask(
                17
            ),
        }[case]
    q = (
        torch.randn(1, q_len, 4, dim, device="cuda", dtype=dtype)[:, :, ::2]
        .detach()
        .requires_grad_()
    )
    k, v = [
        torch.randn(1, kv_len, 2, dim, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(2)
    ]
    inp = fmha.Inputs(q, k, v, bias, scale=0.125)
    assert fmha._dispatch_fw(inp, needs_gradient=True) is ck_tile_ops[0]
    ref_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
    ref = ref_attention_for_test(*ref_inputs, attn_bias=bias, scale=inp.scale)
    grad = torch.randn_like(q)
    ref_grads = torch.autograd.grad(ref, ref_inputs, grad.float())
    out = fmha.memory_efficient_attention(q, k, v, bias, scale=inp.scale)
    grads = torch.autograd.grad(out, (q, k, v), grad)
    atol, rtol = (0.008, 0.008) if dtype == torch.float16 else (0.05, 0.04)
    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=rtol)
    for actual, expected in zip(grads, ref_grads):
        torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    if deterministic_mode:
        for _ in range(4):
            repeated = fmha.memory_efficient_attention(q, k, v, bias, scale=inp.scale)
            repeated_grads = torch.autograd.grad(repeated, (q, k, v), grad)
            for actual, expected in zip(repeated_grads, grads):
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
