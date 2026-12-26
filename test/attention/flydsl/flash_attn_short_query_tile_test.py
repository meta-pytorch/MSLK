# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import os
from itertools import accumulate
from typing import Any

import pytest
import torch
from mslk.attention.flydsl import flash_attn_interface as interface
from mslk.flydsl.common import require_flydsl


def _require_gfx950() -> None:
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires native ROCm FlyDSL execution")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    require_flydsl()


def _attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float())
    scores *= q.shape[-1] ** -0.5
    if causal:
        rows = torch.arange(q.shape[1], device=q.device)[:, None]
        columns = torch.arange(k.shape[1], device=q.device)[None, :]
        keep = columns <= rows + k.shape[1] - q.shape[1]
        scores = scores.masked_fill(~keep, -float("inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.float())


def _make_inputs(
    q_len: int, varlen: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    torch.manual_seed(0)
    q_lengths = [q_len, max(1, q_len - 1)] if varlen else [q_len, q_len]
    k_lengths = [q_len + 5, q_len + 9] if varlen else [q_len + 17] * 2
    q_shape = (sum(q_lengths), 4, 128) if varlen else (2, q_len, 4, 128)
    k_shape = (sum(k_lengths), 4, 128) if varlen else (2, q_len + 17, 4, 128)
    q = torch.randn(q_shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(k_shape, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    return q, k, v, q_lengths, k_lengths


def _reference_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lengths: list[int],
    k_lengths: list[int],
    varlen: bool,
    causal: bool,
) -> torch.Tensor:
    if not varlen:
        return _attention_reference(q, k, v, causal)
    references = []
    q_start, k_start = 0, 0
    for q_length, k_length in zip(q_lengths, k_lengths):
        q_slice = q[None, q_start : q_start + q_length]
        k_slice = k[None, k_start : k_start + k_length]
        v_slice = v[None, k_start : k_start + k_length]
        references.append(_attention_reference(q_slice, k_slice, v_slice, causal)[0])
        q_start += q_length
        k_start += k_length
    return torch.cat(references)


def _record_builder(
    monkeypatch: pytest.MonkeyPatch, varlen: bool
) -> list[dict[str, Any]]:
    name = "_build_varlen_light" if varlen else "_build_dense"
    builder = getattr(interface, name)
    signature = inspect.signature(builder)
    calls: list[dict[str, Any]] = []

    def recorded(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(dict(bound.arguments))
        return builder(*args, **kwargs)

    monkeypatch.setattr(interface, name, recorded)
    return calls


def _run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lengths: list[int],
    k_lengths: list[int],
    varlen: bool,
    causal: bool,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {"causal": causal}
    if varlen:
        kwargs.update(
            cu_seqlens_q=torch.tensor(
                [0, *accumulate(q_lengths)], device=q.device, dtype=torch.int32
            ),
            cu_seqlens_kv=torch.tensor(
                [0, *accumulate(k_lengths)], device=q.device, dtype=torch.int32
            ),
            max_seqlen_q=max(q_lengths),
            max_seqlen_kv=max(k_lengths),
            cross_seqlen=True,
        )
    return interface.flydsl_flash_attn_func(q, k, v, **kwargs)


@pytest.mark.parametrize("q_len", [1, 31, 32, 33])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_short_query_tile_and_output(
    q_len: int, varlen: bool, causal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_gfx950()
    q, k, v, q_lengths, k_lengths = _make_inputs(q_len, varlen)
    calls = _record_builder(monkeypatch, varlen)
    actual = _run_attention(q, k, v, q_lengths, k_lengths, varlen, causal)
    expected = _reference_output(q, k, v, q_lengths, k_lengths, varlen, causal)
    assert actual.shape == q.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    assert len(calls) == 1, "the selected native builder must execute exactly once"
    expected_tile = 32 if q_len <= 32 else 64
    if os.environ.get("MSLK_VALIDATE_PRE_SHORT_TILE") == "1":
        expected_tile = 64
    assert calls[0].get("block_m", 64) == expected_tile
    assert calls[0].get("flat_work_group_size", 128) == expected_tile * 2
