# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""AITER fmha rejection and routing tests.

Correctness is covered by the generic fmha test suite (test_forward.py,
test_backward.py) which exercises aiterF/aiterB via ALL_FW_OPS/ALL_BW_OPS.
"""

from unittest import mock

import pytest
import torch
from mslk.aiter import common as aiter_common
from mslk.aiter.routing import force_backend
from mslk.attention import fmha
from mslk.attention.aiter.fmha import aiter_fmha_backward, aiter_fmha_forward
from mslk.attention.dispatch import fmha as routing
from mslk.attention.fmha import dispatch, rocm_aiter as aiter_fmha


def _aiter_available() -> bool:
    try:
        from mslk.aiter.common import is_aiter_available

        return is_aiter_available()
    except Exception:
        return False


def _is_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").startswith("gfx950")


skip_no_aiter_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and _is_gfx950() and _aiter_available()),
    reason="requires AITER on gfx950",
)


@skip_no_aiter_gfx950
class TestAiterFmhaNotSupported:
    """Verify not_supported_reasons gates correctly."""

    def test_fw_rejects_dropout(self):
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q, p=0.1)
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("dropout" in r.lower() for r in reasons)

    def test_fw_rejects_causal_cross_attn(self):
        q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(
            query=q,
            key=k,
            value=v,
            attn_bias=fmha.LowerTriangularMask(),
        )
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("top-left" in r or "Lq != Lkv" in r for r in reasons), reasons

    def test_fw_rejects_packed_varlen(self):
        q = torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(
            query=q,
            key=q,
            value=q,
            attn_bias=fmha.attn_bias.BlockDiagonalCausalMask.from_seqlens([32, 32]),
        )
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("bias type" in r.lower() for r in reasons), reasons

    @pytest.mark.parametrize("backend", ["aiter", "mslk"])
    def test_dispatch_follows_routing(self, backend):
        if backend == "aiter" and not aiter_common.is_aiter_enabled("fmha"):
            pytest.skip("AITER fmha is switched off")
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q)
        with force_backend("fmha", backend):
            fw = dispatch._dispatch_fw_priority_list(inp, needs_gradient=True)
            bw = dispatch._dispatch_bw(inp, varlen_lse_packed=None)
        if backend == "aiter":
            assert fw[0] is aiter_fmha.FwOp and bw is aiter_fmha.BwOp
        else:
            assert aiter_fmha.FwOp not in fw and bw is not aiter_fmha.BwOp

    def test_dispatch_skips_tensor_bias(self):
        from mslk.attention.fmha.attn_bias import LowerTriangularMaskWithTensorBias

        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        bias = LowerTriangularMaskWithTensorBias(
            torch.zeros(1, 4, 32, 32, device="cuda", dtype=torch.bfloat16)
        )
        inp = fmha.Inputs(query=q, key=q, value=q, attn_bias=bias)
        with force_backend("fmha", "aiter"):
            assert aiter_fmha.FwOp not in dispatch._dispatch_fw_priority_list(inp, True)

    def test_dispatch_skips_mqa(self):
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 1, 64, device="cuda", dtype=torch.bfloat16)
        k = k.expand(1, 32, 4, 64)
        inp = fmha.Inputs(query=q, key=k, value=k)
        with force_backend("fmha", "aiter"):
            assert aiter_fmha.FwOp not in dispatch._dispatch_fw_priority_list(inp, True)
            assert (
                dispatch._dispatch_bw(inp, varlen_lse_packed=None)
                is not aiter_fmha.BwOp
            )

    def test_bw_rejects_dropout(self):
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q, p=0.1)
        reasons = aiter_fmha.BwOp.not_supported_reasons(inp)
        assert any("dropout" in r.lower() for r in reasons)


def test_aiter_wrappers_packaged():
    assert callable(aiter_fmha_forward)
    assert callable(aiter_fmha_backward)


def test_fmha_public_exports_defined():
    for name in fmha.__all__:
        assert hasattr(fmha, name), name


def test_routing_table_packaged():
    table = routing._load_table()
    assert (
        table.key_columns
        == routing.KEY_COLUMNS
        == (
            "direction",
            "head_dim",
            "dtype",
            "causal",
            "batch_heads_max",
            "seqlen_q_p2",
        )
    )
    assert table.bucket_column == routing.BUCKET_COLUMN == "seqlen_kv_max"
    assert table.rows


def test_routing_uses_current_device_without_explicit_index():
    with (
        mock.patch.object(aiter_common, "is_aiter_available", return_value=True),
        mock.patch.object(aiter_common, "is_aiter_enabled", return_value=True),
        mock.patch("torch.cuda.current_device", return_value=2),
        mock.patch("mslk.aiter.routing.choose_backend", return_value="aiter") as choose,
    ):
        assert routing.should_use_aiter(
            "fwd", 128, torch.float16, False, 16, 32, 64, torch.device("cuda")
        )
    assert choose.call_args.args[2] == 2
    assert choose.call_args.args[3] == ("fwd", 128, str(torch.float16), 0, 64, 32)
    assert choose.call_args.args[4] == 64


@pytest.mark.parametrize("op", [aiter_fmha.FwOp, aiter_fmha.BwOp])
def test_aiter_rejected_on_non_rocm(op):
    query = torch.empty(1, 2, 1, 8, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query)
    with mock.patch("torch.version.hip", None):
        aiter_common.reset()
        try:
            assert "AITER is not available" in op.not_supported_reasons(inp)
        finally:
            aiter_common.reset()


def test_compiled_rocm_dispatch_without_aiter():
    def step(query: torch.Tensor) -> torch.Tensor:
        inp = fmha.Inputs(query=query, key=query, value=query)
        priority = dispatch._dispatch_fw_priority_list(inp, needs_gradient=True)
        if aiter_fmha.FwOp in priority:
            return query * 2
        return query + 1

    with (
        mock.patch("torch.version.cuda", None),
        mock.patch("torch.version.hip", "7.2"),
        mock.patch.object(
            aiter_common, "AITER_DIST", "mslk-no-such-aiter-distribution"
        ),
        mock.patch.object(dispatch, "_aiter_routing_failed", False),
    ):
        aiter_common.reset()
        try:
            compiled = torch.compile(step, backend="eager", fullgraph=True)
            query = torch.ones(1, 2, 1, 8, dtype=torch.float16)
            torch.testing.assert_close(compiled(query), query + 1)
            torch.testing.assert_close(compiled(query + 1), query + 2)
        finally:
            aiter_common.reset()


@pytest.mark.parametrize("op", [aiter_fmha.FwOp, aiter_fmha.BwOp])
@pytest.mark.parametrize("probe", ["is_aiter_available", "is_aiter_enabled"])
@pytest.mark.parametrize(
    "error",
    [
        OSError("missing library"),
        ValueError("invalid probe"),
        RuntimeError("probe failed"),
    ],
)
def test_availability_probe_errors_reject_operator(op, probe, error):
    query = torch.empty(1, 2, 1, 8, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query)
    with (
        mock.patch.object(aiter_common, "is_aiter_available", return_value=True),
        mock.patch.object(aiter_common, "is_aiter_enabled", return_value=True),
        mock.patch.object(aiter_common, probe, side_effect=error),
    ):
        reasons = op.not_supported_reasons(inp)
        assert f"AITER availability check failed: {error}" in reasons


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("head_dim", [7, 8, 9])
def test_backward_zero_dropout_rng_state(deterministic, head_dim):
    query = torch.randn(1, 2, 1, head_dim)
    grad = torch.randn_like(query)
    out = torch.randn_like(query)
    lse = torch.zeros(1, 1, 2)
    mha = mock.Mock()
    with (
        mock.patch(
            "torch.are_deterministic_algorithms_enabled", return_value=deterministic
        ),
        mock.patch("mslk.aiter.common.import_aiter_module", return_value=mha),
    ):
        gradients = aiter_fmha_backward(grad, query, query, query, out, lse)
    kwargs = mha._flash_attn_backward.call_args.kwargs
    assert kwargs["softmax_lse"] is lse
    assert kwargs["dropout_p"] == 0.0
    assert kwargs["deterministic"] is deterministic
    assert kwargs["q"].shape[-1] == (head_dim + 7) // 8 * 8
    assert kwargs["softmax_scale"] == pytest.approx(head_dim**-0.5)
    assert all(x.shape == query.shape for x in gradients)
    rng_state = kwargs["rng_state"]
    assert rng_state.shape == (2,)
    assert rng_state.dtype == torch.int64
    assert rng_state.device == query.device
    torch.testing.assert_close(rng_state, torch.zeros_like(rng_state))


@pytest.mark.parametrize("op", [aiter_fmha.FwOp, aiter_fmha.BwOp])
@pytest.mark.parametrize(
    "shape,reason",
    [
        ((1, 2, 8), "4D BMHK"),
        ((0, 2, 1, 8), "nonempty"),
        ((1, 0, 1, 8), "nonempty"),
    ],
)
def test_invalid_shapes_rejected(op, shape, reason):
    query = torch.empty(shape, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query)
    assert any(reason in r for r in op.not_supported_reasons(inp))


def test_backward_rejects_partial():
    query = torch.empty(1, 2, 1, 8, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query, is_partial=True)
    assert "Partial attention not supported" in aiter_fmha.BwOp.not_supported_reasons(
        inp
    )


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("missing CSV"),
        ValueError("invalid CSV"),
        RuntimeError("probe failed"),
    ],
)
def test_optional_routing_errors_fall_back(error):
    query = torch.empty(1, 2, 1, 8, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query)
    with (
        mock.patch("torch.version.cuda", None),
        mock.patch.object(dispatch, "_aiter_routing_failed", False),
        mock.patch.object(routing, "should_use_aiter", side_effect=error) as route,
        mock.patch.object(dispatch.logger, "warning") as warning,
        mock.patch.object(
            dispatch, "_run_priority_list", return_value=dispatch.ck.BwOp
        ) as select,
    ):
        for _ in range(3):
            priority = dispatch._dispatch_fw_priority_list(inp, needs_gradient=True)
            assert aiter_fmha.FwOp not in priority
            assert dispatch.ck.FwOp in priority
            assert dispatch.flydsl.FwOp in priority
            assert (
                dispatch._dispatch_bw(inp, varlen_lse_packed=None) is dispatch.ck.BwOp
            )
            assert aiter_fmha.BwOp not in select.call_args.args[1]
        route.assert_called_once()
        warning.assert_called_once()


def test_routing_miss_does_not_disable_later_calls():
    query = torch.empty(1, 2, 1, 8, dtype=torch.float16)
    inp = fmha.Inputs(query=query, key=query, value=query)
    with (
        mock.patch.object(dispatch, "_aiter_routing_failed", False),
        mock.patch.object(routing, "should_use_aiter", side_effect=[False, True]),
        mock.patch.object(dispatch.logger, "warning") as warning,
    ):
        assert not dispatch._should_use_aiter(inp, "fwd")
        assert dispatch._should_use_aiter(inp, "fwd")
        assert not dispatch._aiter_routing_failed
        warning.assert_not_called()


def test_seqlen_q_bucket():
    assert [routing.seqlen_q_p2(n) for n in (1, 16, 17, 32, 33, 224, 2200)] == [
        16,
        16,
        32,
        32,
        64,
        256,
        4096,
    ]


def test_batch_heads_bucket():
    assert [
        routing.batch_heads_max(n)
        for n in (1, 64, 65, 96, 97, 700, 769, 1200, 1537, 9000)
    ] == [64, 64, 96, 96, 128, 768, 1024, 1536, 2048, 12288]


def test_causal_routes_only_within_tuned_lengths():
    def use(causal, seqlen, seqlen_kv):
        return routing.should_use_aiter(
            direction="fwd",
            head_dim=128,
            dtype=torch.bfloat16,
            causal=causal,
            batch_heads=64,
            seqlen=seqlen,
            seqlen_kv=seqlen_kv,
            device=torch.device("cuda", 0),
        )

    with (
        mock.patch.object(aiter_common, "is_aiter_available", return_value=True),
        mock.patch.object(aiter_common, "is_aiter_enabled", return_value=True),
        mock.patch("mslk.aiter.routing.choose_backend", return_value="aiter"),
    ):
        assert use(True, 4096, 4096) and use(True, 3000, 4096)
        assert not use(True, 4096, 100) and not use(True, 100, 4096)
        assert use(False, 4096, 100)
