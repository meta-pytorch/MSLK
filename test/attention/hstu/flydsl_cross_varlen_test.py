# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HSTU cross attention's ``mslk`` backend on MSLK's FlyDSL varlen attention,
against the pure-PyTorch reference: calls it computes must match the output,
``M`` and every gradient; other calls must run the reference. Needs ROCm,
gfx950 and FlyDSL. ``force_backend`` is process-wide: do not run these tests in
parallel threads.
"""

import os
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

import mslk.attention.hstu as hstu
import torch
from mslk.aiter.routing import force_backend, MSLK
from mslk.attention.dispatch import hstu_cross
from mslk.attention.flydsl.hstu import cross_fwd, cross_varlen
from mslk.attention.hstu import _reference_backend, _torch_ref as ref

from .hstu_test_utils import lengths_to_offsets, make_cross_inputs

_CUDA = torch.device("cuda")


def _flydsl_gpu() -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    from mslk.flydsl.common import is_flydsl_available

    return cross_varlen._arch(_CUDA) == "gfx950" and is_flydsl_available()


def _call_args(inputs: Dict[str, Any], **options: Any) -> Dict[str, Any]:
    q = inputs["q"]
    return {
        "max_seq_len": inputs["max_seq_len"],
        "alpha": inputs["alpha"],
        "q": q,
        "k": inputs["k"],
        "v": inputs["v"],
        "seq_offsets": inputs["seq_offsets"],
        "seq_offsets_q": inputs["seq_offsets_q"],
        "max_q_len": inputs["max_q_len"],
        "attn_scale": torch.ones((), device=q.device, dtype=torch.float32),
        "G": inputs["G"],
        "shared_kv": inputs["shared_kv"],
        "num_softmax_heads": options.get("num_softmax_heads", q.shape[1]),
        "truncate_method": options.get("truncate_method", "none"),
        "num_targets": options.get("num_targets"),
        "causal": options.get("causal", False),
    }


def _leaves(inputs: Dict[str, Any], dtype: Optional[torch.dtype] = None) -> Dict:
    """Fresh leaf copies of Q/K/V (V stays K when shared), optionally cast."""
    out = dict(inputs)
    shared = inputs["v"] is inputs["k"]
    for name in ("q", "k") if shared else ("q", "k", "v"):
        t = inputs[name].detach().clone()
        out[name] = (t if dtype is None else t.to(dtype)).requires_grad_(True)
    if shared:
        out["v"] = out["k"]
    return out


def _grads(inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    names = ("q", "k") if inputs["v"] is inputs["k"] else ("q", "k", "v")
    return {name: inputs[name].grad for name in names}


def _assert_close(
    out: torch.Tensor, expected: torch.Tensor, name: str, gradient: bool = False
) -> None:
    """Flash kernels round probabilities to bf16 (as for aiter's backend).
    Gradients take a wider atol, scaled by their magnitude: on query rows that
    see few keys that rounding reaches the gradients nearly undamped (up to
    1.7x the output's tolerance over 40 random upstream gradients)."""
    atol = 4e-3
    if gradient:
        atol = 1e-2 * max(1.0, expected.abs().max().item())
    torch.testing.assert_close(
        out.float(),
        expected.float(),
        atol=atol,
        rtol=1.6e-2,
        msg=lambda m: f"{name}: {m}",
    )


def _inputs(
    q_lens: List[int],
    kv_lens: List[int],
    heads: int = 2,
    G: int = 1,
    head_dim: int = 64,
    hidden_dim: Optional[int] = None,
    shared_kv: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    """Inputs with exact per-sequence lengths (empty ones allowed)."""
    generator = torch.Generator().manual_seed(seed)
    hidden_dim = head_dim if hidden_dim is None else hidden_dim

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(_CUDA, torch.bfloat16)

    total_q, total_kv = sum(q_lens), sum(kv_lens)
    k = randn(total_kv, heads // G, head_dim)
    return {
        "max_seq_len": max(kv_lens),
        "max_q_len": max(q_lens),
        "alpha": head_dim**-0.5,
        "q": randn(total_q, heads, head_dim),
        "k": k,
        "v": k if shared_kv else randn(total_kv, heads // G, hidden_dim),
        "seq_offsets": lengths_to_offsets(torch.tensor(kv_lens), _CUDA),
        "seq_offsets_q": lengths_to_offsets(torch.tensor(q_lens), _CUDA),
        "G": G,
        "shared_kv": shared_kv,
    }


@unittest.skipUnless(_flydsl_gpu(), "requires ROCm, gfx950 and FlyDSL")
class FlydslCrossVarlenTest(unittest.TestCase):
    # Which forward MSLK's backend should run: the FlyDSL varlen kernel here
    # (the dedicated forward turned off); FlydslCrossFwdTest runs every test
    # again on the dedicated one.
    FORWARD: Any = cross_varlen
    FORWARD_ENV: Dict[str, str] = {"MSLK_HSTU_CROSS_FWD": "0"}

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, self.FORWARD_ENV)
        env.start()
        self.addCleanup(env.stop)

    def _check(self, base: Dict[str, Any], **options: Any) -> None:
        """Forward and backward through the op with MSLK's backend forced, on the
        FlyDSL path, against the reference in fp32."""
        mine, theirs = _leaves(base), _leaves(base, torch.float32)
        args = _call_args(mine, **options)
        fwd = mock.patch.object(self.FORWARD, "cross_fwd", wraps=self.FORWARD.cross_fwd)
        bwd = mock.patch.object(cross_varlen, "cross_bwd", wraps=cross_varlen.cross_bwd)
        with force_backend(hstu_cross.OP, MSLK), fwd as fwd_spy, bwd as bwd_spy:
            out, M = hstu.cross_hstu_attention(**args)
            # Seeded: the same upstream gradient in every process and test order.
            gen = torch.Generator(device=out.device).manual_seed(0)
            dout = torch.randn(out.shape, generator=gen, device=out.device)
            dout = dout.to(out.dtype)
            out.backward(dout)
        self.assertEqual((fwd_spy.call_count, bwd_spy.call_count), (1, 1), options)
        ref_out, ref_M = ref.cross_hstu_attention_ref(**_call_args(theirs, **options))
        ref_out.backward(dout.float())
        _assert_close(out, ref_out, "out")
        finite = torch.isfinite(ref_M)
        self.assertTrue(torch.equal(torch.isfinite(M), finite), "M -inf rows (no keys)")
        torch.testing.assert_close(M[finite], ref_M[finite], atol=1e-2, rtol=1e-3)
        expected = _grads(theirs)
        for name, grad in _grads(mine).items():
            _assert_close(grad, expected[name], f"d{name}", gradient=True)

    def test_matches_reference(self) -> None:
        for head_dim in (64, 128, 256):
            for causal in (False, True):
                for shared_kv in (False, True):
                    with self.subTest(
                        head_dim=head_dim, causal=causal, shared_kv=shared_kv
                    ):
                        base = make_cross_inputs(
                            8, 512, 64, 2, 1, head_dim, head_dim, 0.5, device=_CUDA,
                            seed=head_dim, shared_kv=shared_kv,
                        )  # fmt: skip
                        self._check(base, causal=causal)

    def test_gqa(self) -> None:
        for shared_kv in (False, True):
            with self.subTest(shared_kv=shared_kv):
                base = make_cross_inputs(
                    6, 384, 48, 4, 2, 128, 128, 0.5, device=_CUDA, shared_kv=shared_kv
                )
                self._check(base)

    def test_different_value_head_dim(self) -> None:
        for head_dim, hidden_dim in ((64, 128), (128, 256), (128, 64)):
            for causal in (False, True):
                with self.subTest(
                    head_dim=head_dim, hidden_dim=hidden_dim, causal=causal
                ):
                    base = make_cross_inputs(
                        6, 384, 48, 2, 1, head_dim, hidden_dim, 0.5, device=_CUDA
                    )
                    self._check(base, causal=causal)

    def test_empty_sequences(self) -> None:
        # An empty query sequence, and an empty KV sequence (its queries get
        # zero output and M = -inf).
        for causal in (False, True):
            with self.subTest(causal=causal):
                self._check(_inputs([20, 0, 30, 25], [100, 80, 0, 60]), causal=causal)

    def test_long_queries(self) -> None:
        # Queries longer than their KV; causal rows before the KV start see no key.
        for causal in (False, True):
            with self.subTest(causal=causal):
                self._check(_inputs([200, 70], [64, 300]), causal=causal)

    def test_int32_offsets(self) -> None:
        base = _inputs([40, 70, 33], [300, 120, 50])
        base["seq_offsets"] = base["seq_offsets"].to(torch.int32)
        base["seq_offsets_q"] = base["seq_offsets_q"].to(torch.int32)
        self._check(base)

    def test_cuda_graph_replays_new_lengths(self) -> None:
        """Forward and backward captured once read the offsets at replay: no
        host sync, no length baked in."""
        base = _inputs([40, 70, 33], [300, 120, 50], heads=4, G=2)
        args = _call_args(base)
        dout = torch.randn(
            base["q"].shape[0], 4, 64, device=_CUDA, dtype=torch.bfloat16
        )

        def step() -> List[torch.Tensor]:
            out, M = torch.ops.mslk.hstu_cross_fwd(**args)
            grads = torch.ops.mslk.hstu_cross_bwd(
                dout, args["q"], args["k"], args["v"], args["seq_offsets"],
                args["attn_scale"], args["max_seq_len"], args["alpha"],
                args["max_q_len"], args["seq_offsets_q"], None, False, False,
                args["G"], args["num_softmax_heads"], M, None, M.stride(0), "none",
                True, out,
            )  # fmt: skip
            return [out, M, *grads]

        with force_backend(hstu_cross.OP, MSLK):
            step()  # compile before capturing
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = step()
            # Same totals and maxima, different lengths.
            base["seq_offsets_q"].copy_(
                lengths_to_offsets(torch.tensor([33, 70, 40]), _CUDA)
            )
            base["seq_offsets"].copy_(
                lengths_to_offsets(torch.tensor([50, 120, 300]), _CUDA)
            )
            graph.replay()
            torch.cuda.synchronize()
        theirs = _leaves(base, torch.float32)
        ref_out, ref_M = ref.cross_hstu_attention_ref(**_call_args(theirs))
        ref_out.backward(dout.float())
        out, M, dq, dk, dv = captured
        _assert_close(out, ref_out, "out")
        torch.testing.assert_close(M, ref_M, atol=1e-2, rtol=1e-3)
        for name, grad in (("q", dq), ("k", dk), ("v", dv)):
            _assert_close(grad, theirs[name].grad, f"d{name}", gradient=True)

    def test_other_calls_run_the_reference(self) -> None:
        base = _inputs([40, 70, 33], [300, 120, 50])
        targets = torch.ones(3, dtype=torch.int64, device=_CUDA)
        cases = {
            "silu": _call_args(base, num_softmax_heads=0),
            "truncation": _call_args(base, truncate_method="keep_last"),
            "causal targets": _call_args(base, causal=True, num_targets=targets),
            "fp32": _call_args(
                {**base, **{n: base[n].float() for n in ("q", "k", "v")}}
            ),
            "negative alpha": {**_call_args(base), "alpha": -0.1},
            "zero alpha": {**_call_args(base), "alpha": 0.0},
            # A sequence of max_seq_len keys would put K/V past 4 GiB.
            "K/V past 4 GiB": {
                **_call_args(base),
                "max_seq_len": (1 << 32) // base["k"][0].nbytes,
            },
        }
        for name, args in cases.items():
            with self.subTest(name):
                q = args.pop("q")
                self.assertFalse(cross_varlen.supports(q, **args))
                fwd = mock.patch.object(
                    _reference_backend, "cross_fwd", wraps=_reference_backend.cross_fwd
                )
                with force_backend(hstu_cross.OP, MSLK), fwd as spy:
                    hstu.cross_hstu_attention_fwd(q=q, **args)
                self.assertEqual(spy.call_count, 1)

    def test_backward_without_out_or_max_q_len_runs_the_reference(self) -> None:
        base = _inputs([40, 70, 33], [300, 120, 50])
        args = _call_args(base)
        with force_backend(hstu_cross.OP, MSLK):
            out, M = hstu.cross_hstu_attention_fwd(**args)
        bwd = {
            "dout": torch.randn_like(out), "k": args["k"], "v": args["v"],
            "seq_offsets": args["seq_offsets"], "attn_scale": args["attn_scale"],
            "max_seq_len": args["max_seq_len"], "alpha": args["alpha"],
            "max_q_len": args["max_q_len"], "seq_offsets_q": args["seq_offsets_q"],
            "num_targets": None, "causal": False, "shared_kv": False, "G": 1,
            "num_softmax_heads": 2, "M": M, "Delta": None, "stride_mm": 0,
            "truncate_method": "none", "enable_tma": True, "Out": out,
        }  # fmt: skip
        self.assertTrue(cross_varlen.supports(base["q"], **bwd))
        for missing in ("Out", "max_q_len"):
            with self.subTest(missing=missing):
                case = {**bwd, missing: None}
                self.assertFalse(cross_varlen.supports(base["q"], **case))
                spy = mock.patch.object(
                    _reference_backend, "cross_bwd", wraps=_reference_backend.cross_bwd
                )
                with force_backend(hstu_cross.OP, MSLK), spy as ref_bwd:
                    hstu_cross.BWD_ROUTING(base["q"], **case)
                self.assertEqual(ref_bwd.call_count, 1)

    def test_backward_too_large_for_flydsl_goes_to_aiter_or_the_reference(self) -> None:
        """A backward whose fp32 scratch would not fit goes to aiter when it can
        take the call, else to the reference, instead of running out of memory."""
        from mslk.aiter.common import is_aiter_enabled

        base = _inputs([40, 70, 33], [300, 120, 50])
        args = _call_args(base)
        with force_backend(hstu_cross.OP, MSLK):
            out, M = hstu.cross_hstu_attention_fwd(**args)
        bwd = {
            "dout": torch.randn_like(out), "k": args["k"], "v": args["v"],
            "seq_offsets": args["seq_offsets"], "attn_scale": args["attn_scale"],
            "max_seq_len": args["max_seq_len"], "alpha": args["alpha"],
            "max_q_len": args["max_q_len"], "seq_offsets_q": args["seq_offsets_q"],
            "num_targets": None, "causal": False, "shared_kv": False, "G": 1,
            "num_softmax_heads": 2, "M": M, "Delta": None, "stride_mm": 0,
            "truncate_method": "none", "enable_tma": True, "Out": out,
        }  # fmt: skip
        self.assertTrue(cross_varlen.backward_fits(base["q"], **bwd))
        # One KV sequence whose fp32 dK/dV would exceed a 4 GiB buffer
        # descriptor (16M keys x 2 heads x 64 x 4 bytes), whatever the memory.
        long_kv = {**bwd, "max_seq_len": 1 << 24}
        self.assertFalse(cross_varlen.backward_fits(base["q"], **long_kv))
        expected = "aiter" if is_aiter_enabled(hstu_cross.OP) else "reference"
        spies = {
            "flydsl": mock.patch.object(
                cross_varlen, "cross_bwd", wraps=cross_varlen.cross_bwd
            ),
            "reference": mock.patch.object(
                _reference_backend, "cross_bwd", wraps=_reference_backend.cross_bwd
            ),
            "aiter": mock.patch.object(
                hstu_cross, "_aiter_bwd", wraps=hstu_cross._aiter_bwd
            ),
        }
        with (
            mock.patch.object(cross_varlen, "backward_fits", return_value=False),
            force_backend(hstu_cross.OP, MSLK),
            spies["flydsl"] as flydsl,
            spies["reference"] as reference,
            spies["aiter"] as aiter,
        ):
            grads = hstu_cross.BWD_ROUTING(base["q"], **bwd)
        self.assertEqual(flydsl.call_count, 0)
        self.assertEqual(reference.call_count, int(expected == "reference"))
        self.assertEqual(aiter.call_count, int(expected == "aiter"))
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_backward_from_delta_without_out(self) -> None:
        """A backward given M and Delta (rowsum of Out * dout) but no Out runs
        the FlyDSL backward, even where the table picks aiter (which needs Out),
        and matches the reference and the Out-based backward."""
        for shared_kv in (False, True):
            with self.subTest(shared_kv=shared_kv):
                base = _inputs(
                    [40, 70, 0, 33], [300, 120, 50, 0], heads=2, shared_kv=shared_kv
                )
                args = _call_args(base)
                q = args.pop("q")
                with force_backend(hstu_cross.OP, MSLK):
                    out, M = hstu.cross_hstu_attention_fwd(q=q, **args)
                gen = torch.Generator(device="cuda").manual_seed(0)
                dout = torch.randn(
                    out.shape, device=_CUDA, dtype=out.dtype, generator=gen
                )
                delta = (out.float() * dout.float()).sum(-1).contiguous()
                bwd = {
                    "dout": dout,
                    "k": args["k"],
                    "v": args["v"],
                    "seq_offsets": args["seq_offsets"],
                    "attn_scale": args["attn_scale"],
                    "max_seq_len": args["max_seq_len"],
                    "alpha": args["alpha"],
                    "max_q_len": args["max_q_len"],
                    "seq_offsets_q": args["seq_offsets_q"],
                    "num_targets": None,
                    "causal": False,
                    "shared_kv": shared_kv,
                    "G": 1,
                    "num_softmax_heads": 2,
                    "M": M,
                    "Delta": delta,
                    "stride_mm": 0,
                    "truncate_method": "none",
                    "enable_tma": True,
                    "Out": None,
                }
                self.assertTrue(cross_varlen.supports(q, **bwd))
                self.assertFalse(hstu_cross.aiter_accepts(q, **bwd))
                spies = {
                    "flydsl": mock.patch.object(
                        cross_varlen, "cross_bwd", wraps=cross_varlen.cross_bwd
                    ),
                    "reference": mock.patch.object(
                        _reference_backend,
                        "cross_bwd",
                        wraps=_reference_backend.cross_bwd,
                    ),
                }
                # The default routing: tables may pick aiter, which declines.
                with spies["flydsl"] as flydsl, spies["reference"] as reference:
                    grads = hstu_cross.BWD_ROUTING(q, **bwd)
                self.assertEqual((flydsl.call_count, reference.call_count), (1, 0))
                from_out = cross_varlen.cross_bwd(
                    q, **{**bwd, "Delta": None, "Out": out}
                )
                for got, expected in zip(grads, from_out):
                    torch.testing.assert_close(got, expected, atol=2e-3, rtol=1e-2)
                theirs = _leaves(base, torch.float32)
                ref_out, _ = ref.cross_hstu_attention_ref(**_call_args(theirs))
                ref_out.backward(dout.float())
                names = ("q", "k") if shared_kv else ("q", "k", "v")
                expected = _grads(theirs)
                for name, grad in zip(names, grads):
                    _assert_close(grad, expected[name], f"d{name}", gradient=True)

    def test_other_architectures_run_the_reference(self) -> None:
        base = _inputs([40, 70, 33], [300, 120, 50])
        args = _call_args(base)
        q = args.pop("q")
        self.assertTrue(cross_varlen.supports(q, **args))
        self.assertEqual(hstu_cross._fwd_default(q, **args), MSLK)
        with mock.patch.object(cross_varlen, "_arch", return_value="gfx942"):
            self.assertFalse(cross_varlen.supports(q, **args))
            # Uncovered forwards go to aiter there, not to the reference.
            self.assertEqual(hstu_cross._fwd_default(q, **args), hstu_cross.AITER)


class FlydslCrossFwdTest(FlydslCrossVarlenTest):
    """Every test above, with the forward on ``cross_fwd`` (MSLK's dual-wave
    kernel for bf16 at head dims 64/128, its own kernel otherwise), plus the
    cases only it has."""

    FORWARD = cross_fwd
    FORWARD_ENV = {"MSLK_HSTU_CROSS_FWD": "1"}

    def test_fp16(self) -> None:
        for causal in (False, True):
            with self.subTest(causal=causal):
                base = make_cross_inputs(
                    6, 384, 160, 2, 1, 128, 128, 0.5,
                    dtype=torch.float16, device=_CUDA, seed=3,
                )  # fmt: skip
                self._check(base, causal=causal)

    def test_lazy_rescale_large_scores(self) -> None:
        """Scores growing along the KV make the bf16 forward's reference max
        advance many times, and lag the true max by up to its threshold: the
        output and M stay as close to the reference as with exact rescaling."""
        base = _inputs([300, 130, 257], [2000, 700, 1500], heads=2, head_dim=128)
        ramp = torch.linspace(0.2, 4.0, base["k"].shape[0], device=_CUDA)
        base["k"] = (base["k"].float() * ramp[:, None, None]).to(torch.bfloat16)
        args = _call_args(base)
        q = args.pop("q")
        ref_out, ref_M = ref.cross_hstu_attention_ref(
            **_call_args(_leaves(base, torch.float32))
        )
        errors = {}
        for lazy in ("1", "0"):
            env = {
                "MSLK_HSTU_CROSS_FWD_LAZY": lazy,
                "MSLK_HSTU_CROSS_FWD_DUALWAVE": "0",
            }
            with mock.patch.dict(os.environ, env):
                out, M = cross_fwd.cross_fwd(q, **args)
            torch.testing.assert_close(M, ref_M.detach(), atol=1e-2, rtol=1e-3)
            errors[lazy] = (out.float() - ref_out.detach()).norm().item()
        self.assertLess(errors["1"], 1.5 * errors["0"], errors)

    def test_head_dim_256_long_queries(self) -> None:
        """Head dim 256 with queries over 128 rows takes 256-row tiles. Forward
        only: the FlyDSL backward accumulates dQ in a nondeterministic order,
        which at this size puts single dQ elements at the tolerance."""
        for head_dim, hidden_dim in ((128, 256), (256, 256)):
            for causal in (False, True):
                with self.subTest(hidden_dim=hidden_dim, causal=causal):
                    base = _inputs(
                        [300, 129, 0, 257], [700, 300, 80, 200],
                        head_dim=head_dim, hidden_dim=hidden_dim,
                    )  # fmt: skip
                    args = _call_args(base, causal=causal)
                    q = args.pop("q")
                    out, M = self.FORWARD.cross_fwd(q, **args)
                    ref_out, ref_M = ref.cross_hstu_attention_ref(
                        **_call_args(_leaves(base, torch.float32), causal=causal)
                    )
                    _assert_close(out, ref_out.detach(), "out")
                    finite = torch.isfinite(ref_M)
                    self.assertTrue(torch.equal(torch.isfinite(M), finite))
                    torch.testing.assert_close(
                        M[finite], ref_M[finite].detach(), atol=1e-2, rtol=1e-3
                    )

    def test_long_kv(self) -> None:
        self._check(_inputs([70, 129], [5000, 4097], heads=1, head_dim=128))

    def test_matches_varlen_forward(self) -> None:
        """Same output as the FlyDSL varlen forward with exact rescaling."""
        base = _inputs([200, 70, 129], [1000, 300, 520], heads=4, G=2, head_dim=128)
        args = _call_args(base)
        q = args.pop("q")
        env = {"MSLK_HSTU_CROSS_FWD_LAZY": "0", "MSLK_HSTU_CROSS_FWD_DUALWAVE": "0"}
        with mock.patch.dict(os.environ, env):
            out, M = cross_fwd.cross_fwd(q, **args)
        ref_out, ref_M = cross_varlen.cross_fwd(q, **args)
        torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
        torch.testing.assert_close(M, ref_M, atol=1e-4, rtol=0)


class FlydslCrossFwdTiledTest(FlydslCrossFwdTest):
    """Every test above on ``cross_fwd``'s own kernel only (dual-wave off)."""

    FORWARD_ENV = {"MSLK_HSTU_CROSS_FWD": "1", "MSLK_HSTU_CROSS_FWD_DUALWAVE": "0"}


@unittest.skipUnless(_flydsl_gpu(), "requires ROCm, gfx950 and FlyDSL")
class CrossBackendPairsTest(unittest.TestCase):
    """Forward and backward route separately, so every backend's backward must
    take every backend's forward outputs (M and Out), including on query rows
    with no keys."""

    def setUp(self) -> None:
        from mslk.aiter.common import is_aiter_enabled

        if not is_aiter_enabled(hstu_cross.OP):
            self.skipTest("requires the pinned aiter, enabled for the op")

    def test_every_backward_takes_every_forward(self) -> None:
        cases = {
            "plain": (_inputs([40, 70, 33], [300, 120, 50]), False),
            "empty KV sequence": (_inputs([20, 30, 25], [100, 0, 60]), False),
            "causal, queries longer than KV": (_inputs([200, 70], [64, 300]), True),
        }
        for name, (base, causal) in cases.items():
            args = _call_args(base, causal=causal)
            q = args.pop("q")
            generator = torch.Generator().manual_seed(1)
            dout = torch.randn(q.shape[0], q.shape[1], 64, generator=generator)
            dout = dout.to(_CUDA, q.dtype)
            theirs = _leaves(base, torch.float32)
            ref_out, _ = ref.cross_hstu_attention_ref(
                **_call_args(theirs, causal=causal)
            )
            ref_out.backward(dout.float())
            expected = _grads(theirs)
            for fwd_backend, fwd in hstu_cross.FWD_ROUTING.backends.items():
                out, M = fwd(q, **args)
                bwd_args = {
                    **{n: args[n] for n in ("k", "v", "seq_offsets", "attn_scale",
                                            "max_seq_len", "alpha", "max_q_len",
                                            "seq_offsets_q", "num_targets", "causal",
                                            "shared_kv", "G", "num_softmax_heads",
                                            "truncate_method")},
                    "dout": dout, "M": M, "Delta": None, "stride_mm": M.stride(0),
                    "enable_tma": True, "Out": out,
                }  # fmt: skip
                for bwd_backend, bwd in hstu_cross.BWD_ROUTING.backends.items():
                    with self.subTest(name, fwd=fwd_backend, bwd=bwd_backend):
                        dq, dk, dv = bwd(q, **bwd_args)
                        for grad_name, grad in (("q", dq), ("k", dk), ("v", dv)):
                            _assert_close(
                                grad,
                                expected[grad_name],
                                f"d{grad_name}",
                                gradient=True,
                            )


_AOT_COMPILE = """
from mslk.attention.flydsl.hstu import cross_fwd_aot as A
for c in A.AOT_CONFIGS:
    if c["heads"] == 2 and not c["causal"] and c["dtype"] == "bf16" and (
        c["kernel"] == "dualwave" and c["dims"] == (128, 128)
        or c["kernel"] == "dedicated" and c["dims"] == (256, 256)
    ):
        A.compile_aot_config(c, "gfx950")
"""

_AOT_RUN = """
import torch
from mslk.attention.flydsl.hstu import cross_fwd
dev = "cuda"
off_q = torch.tensor([0, 100, 300], device=dev, dtype=torch.int32)
off_kv = torch.tensor([0, 500, 700], device=dev, dtype=torch.int32)
for d, max_q in ((128, 200), (256, 200), (256, 100)):
    q = torch.rand(300, 2, d, device=dev, dtype=torch.bfloat16)
    k = torch.rand(700, 2, d, device=dev, dtype=torch.bfloat16)
    cross_fwd.cross_fwd(
        q, max_seq_len=500, alpha=d**-0.5, k=k, v=k.clone(), seq_offsets=off_kv,
        seq_offsets_q=off_q, max_q_len=max_q,
    )
torch.cuda.synchronize()
"""


@unittest.skipUnless(_flydsl_gpu(), "requires ROCm, gfx950 and FlyDSL")
class CrossFwdAotTest(unittest.TestCase):
    def test_aot_cache_serves_real_calls(self) -> None:
        """Configs pre-compiled under COMPILE_ONLY with CPU placeholders serve
        real forwards on dual-wave attention and on the dedicated kernel (both
        query-length tile configs) with JIT disabled."""
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=cache)
            for name in (
                "FLYDSL_RUNTIME_RUN_ONLY",
                "FLYDSL_RUNTIME_ENABLE_CACHE",
                "MSLK_HSTU_CROSS_FWD",
                "MSLK_HSTU_CROSS_FWD_CONFIG",
                "MSLK_HSTU_CROSS_FWD_DUALWAVE",
                "MSLK_HSTU_CROSS_FWD_LAZY",
                "MSLK_HSTU_CROSS_FWD_XCD_REMAP",
            ):
                env.pop(name, None)
            subprocess.run(
                [sys.executable, "-c", _AOT_COMPILE],
                env=dict(env, COMPILE_ONLY="1"),
                check=True,
            )
            subprocess.run(
                [sys.executable, "-c", _AOT_RUN],
                env=dict(env, FLYDSL_RUNTIME_RUN_ONLY="1"),
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
