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

    def test_fw_dispatch_empty_table(self):
        """Empty tuning table: AITER should not appear in auto-dispatch."""
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q)
        priority = dispatch._dispatch_fw_priority_list(inp, needs_gradient=False)
        assert aiter_fmha.FwOp not in priority, (
            "AITER should not be in auto-dispatch with an empty tuning table"
        )

    def test_fw_dispatch_force_backend(self):
        """force_backend routes through AITER even with an empty table."""
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        with force_backend("fmha", "aiter"):
            inp = fmha.Inputs(query=q, key=q, value=q)
            priority = dispatch._dispatch_fw_priority_list(inp, needs_gradient=False)
            assert aiter_fmha.FwOp in priority, (
                "AITER should be in priority list when force_backend is set"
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
    assert table.key_columns == (
        "head_dim",
        "dtype",
        "num_heads",
        "num_kv_heads",
        "causal",
        "seqlen_kv",
    )
    assert table.bucket_column == "seqlen_q_max"


def test_routing_uses_current_device_without_explicit_index():
    with (
        mock.patch.object(aiter_common, "is_aiter_available", return_value=True),
        mock.patch.object(aiter_common, "is_aiter_enabled", return_value=True),
        mock.patch("torch.cuda.current_device", return_value=2),
        mock.patch("mslk.aiter.routing.choose_backend", return_value="aiter") as choose,
    ):
        assert routing.should_use_aiter(
            128, torch.float16, 8, 2, True, 32, 64, torch.device("cuda")
        )
    assert choose.call_args.args[2] == 2
    assert choose.call_args.args[3] == (128, str(torch.float16), 8, 2, 1, 64)
    assert choose.call_args.args[4] == 32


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
        assert not dispatch._should_use_aiter(inp)
        assert dispatch._should_use_aiter(inp)
        assert not dispatch._aiter_routing_failed
        warning.assert_not_called()
