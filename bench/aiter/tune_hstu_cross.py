# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tune which backend serves ``mslk::hstu_cross_fwd`` and ``mslk::hstu_cross_bwd``
on ROCm, per shape and direction.

Compares MSLK's backend (FlyDSL varlen attention) with aiter's varlen flash
attention on the shapes in ``bench/aiter/untuned/hstu_cross.csv`` and updates
``mslk/attention/dispatch/tables/hstu_cross_{fwd,bwd}.csv`` (see
:mod:`mslk.aiter.tuning`). Needs the pinned aiter and a gfx950 GPU.

The forward and backward route separately, so each is tuned on its own.

Inputs: up to ``BATCH`` sequences per shape (fewer when K, V or Q would exceed
``MAX_ELEMENTS``), lengths in ``[max / 2, max]``, softmax heads. The batch is
production-sized because it decides the winner: at a few sequences aiter's
forward is faster at every KV length, at hundreds MSLK's is faster at short KV.

Correctness is checked on the first ``CHECK_SEQS`` sequences (fewer when their
reference would exceed ``MAX_SCORES`` scores), against the pure-PyTorch
reference in fp32. Sequences are independent, so their outputs and gradients
are exact references for the full call. Each output must be within
``MAX_REL_L2`` relative L2 error (as the T4 harness checks), and every element
within ``ELEMENT_TOL`` of the output's largest magnitude (``M_TOL`` for ``M``),
which catches localized errors without failing a flash kernel on single
elements rounded through bf16. ``M`` must also be ``-inf`` exactly on the query
rows with no keys. The driver's ``err_ratio`` and ``max_abs_err`` columns are in
units of these limits (1 = at the limit).

- forward: checks the output and ``M``;
- backward: fed ``M`` and ``Out`` from MSLK's forward (any backend's forward
  outputs are valid backward inputs), checks the gradients.

    python bench/aiter/tune_hstu_cross.py                    # both directions
    python bench/aiter/tune_hstu_cross.py --direction bwd    # one direction

Other options go to the shared driver, for each direction.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mslk.attention.hstu  # noqa: F401  (registers the HSTU ops)
import torch
from mslk.aiter import tuning
from mslk.aiter.routing import force_backend, MSLK
from mslk.aiter.tuning import OpTuner, Row
from mslk.attention.dispatch.hstu_cross import BACKENDS, BUCKET_COLUMN, KEY_COLUMNS, OP
from mslk.attention.hstu import _torch_ref

REPO = Path(__file__).resolve().parents[2]
UNTUNED = REPO / "bench" / "aiter" / "untuned" / "hstu_cross.csv"
TABLES = REPO / "mslk" / "attention" / "dispatch" / "tables"
#: The direction one driver run tunes, set for each run (and its workers).
DIRECTION_ENV = "MSLK_TUNE_HSTU_CROSS_DIRECTION"
DIRECTIONS = ("fwd", "bwd")

#: Sequences per timed shape (the low end of production batches).
BATCH: int = 512
#: Elements of K, V or Q per shape that the batch is capped to.
MAX_ELEMENTS: int = 1 << 32
#: Sequences whose outputs and gradients are checked against the reference.
CHECK_SEQS: int = 16
#: Score elements (Lq x Lkv x H) of the checked sequences, for the reference.
MAX_SCORES: int = 1 << 31
#: Relative L2 error per output.
MAX_REL_L2: float = 2e-2
#: Error per element, relative to the output's largest reference magnitude.
ELEMENT_TOL: float = 0.1
#: Error per element of M (base-2 log-sum-exp).
M_TOL: float = 0.05
#: Smallest scale an output is measured against, as a fraction of the call's
#: largest output (RMS for the L2 error, magnitude per element).
SCALE_FLOOR: float = 0.1


def _offsets(lengths: torch.Tensor) -> torch.Tensor:
    offsets = torch.zeros(lengths.numel() + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(lengths, 0)
    return offsets


def _errors(
    pairs: List[Tuple[torch.Tensor, torch.Tensor, float, float]],
) -> torch.Tensor:
    """For each (got, expected, element tolerance, scale floor): the relative L2
    error (against the reference's RMS, at least the floor) and every element's
    error, in units of their limits (<= 1 passes)."""
    parts = []
    for got, expected, tol, floor in pairs:
        got, expected = got.float().flatten(), expected.float().flatten()
        diff = got - expected
        n = max(expected.numel(), 1)
        rms = (expected.norm() / n**0.5).clamp_min(floor)
        rel = diff.norm() / n**0.5 / rms
        parts += [(rel / MAX_REL_L2).reshape(1), diff.abs() / tol]
    return torch.cat(parts)


def _value_pairs(got: List[torch.Tensor], expected: List[torch.Tensor]) -> List:
    """Each output is measured against its own reference scale, but at least
    SCALE_FLOOR of the call's largest: an output that is zero up to rounding
    (dQ and dK with one key per sequence, from a bf16 Out) is judged on the
    call's scale, not its own."""
    largest = [e.abs().max().item() if e.numel() else 0.0 for e in expected]
    rms = [(e.norm() / max(e.numel(), 1) ** 0.5).item() for e in expected]
    top_largest, top_rms = max(largest + [1e-30]), max(rms + [1e-30])
    return [
        (
            g,
            e,
            ELEMENT_TOL * max(lg, SCALE_FLOOR * top_largest),
            SCALE_FLOOR * top_rms,
        )
        for g, e, lg in zip(got, expected, largest)
    ]


class _HstuCrossTuner(OpTuner):
    op = OP
    key_columns = KEY_COLUMNS
    bucket_column = BUCKET_COLUMN
    backends = BACKENDS
    # run() returns errors in units of their limits.
    atol, rtol = 1.0, 0.0

    def make_inputs(self, shape: Row) -> Dict[str, Any]:
        H, D, DV = int(shape["H"]), int(shape["D"]), int(shape["DV"])
        max_kv = int(shape["max_kv_len"])
        max_q = int(shape["max_q_len_p2"])
        shared_kv = shape["shared_kv"] == "1"
        if shared_kv and D != DV:
            raise ValueError("shared K/V needs D == DV")
        per_seq = max(max_kv, max_q) * H * max(D, DV)
        batch = max(1, min(BATCH, MAX_ELEMENTS // per_seq))
        checked = max(1, min(CHECK_SEQS, batch, MAX_SCORES // (max_q * max_kv * H)))
        lengths_kv = torch.randint(max(1, max_kv // 2), max_kv + 1, (batch,))
        lengths_q = torch.randint(max(1, max_q // 2), max_q + 1, (batch,))
        offsets_kv, offsets_q = _offsets(lengths_kv), _offsets(lengths_q)
        total_kv, total_q = int(offsets_kv[-1]), int(offsets_q[-1])
        bf16 = dict(device="cuda", dtype=torch.bfloat16)
        inputs: Dict[str, Any] = {
            "max_seq_len": max_kv,
            "max_q_len": max_q,
            "alpha": D**-0.5,
            "causal": shape["causal"] == "1",
            "num_softmax_heads": H if shape["softmax"] == "1" else 0,
            "shared_kv": shared_kv,
            "q": torch.randn(total_q, H, D, **bf16),
            "k": torch.randn(total_kv, H, D, **bf16),
            "seq_offsets": offsets_kv.to("cuda"),
            "seq_offsets_q": offsets_q.to("cuda"),
            "attn_scale": torch.ones((), device="cuda", dtype=torch.float32),
            "dout": torch.randn(total_q, H, DV, **bf16),
            # The checked prefix: its sequences, query rows and KV rows.
            "checked": checked,
            "checked_q": int(offsets_q[checked]),
            "checked_kv": int(offsets_kv[checked]),
        }
        if not shared_kv:
            inputs["v"] = torch.randn(total_kv, H, DV, **bf16)
        return inputs

    @staticmethod
    def _value(inputs: Dict[str, Any]) -> Any:
        return None if inputs["shared_kv"] else inputs["v"]

    def _reference(self, inputs: Dict[str, Any], grads: bool = True) -> Any:
        """The reference's output, M and (if ``grads``; else None) gradients on
        the checked prefix, in fp32."""
        n, nq, nkv = inputs["checked"], inputs["checked_q"], inputs["checked_kv"]
        shared_kv = inputs["shared_kv"]
        q = inputs["q"][:nq].detach().float().requires_grad_(grads)
        k = inputs["k"][:nkv].detach().float().requires_grad_(grads)
        v = k if shared_kv else inputs["v"][:nkv].detach().float().requires_grad_(grads)
        out, M = _torch_ref.cross_hstu_attention_ref(
            inputs["max_seq_len"],
            inputs["alpha"],
            q,
            k,
            v,
            inputs["seq_offsets"][: n + 1],
            inputs["seq_offsets_q"][: n + 1],
            inputs["max_q_len"],
            inputs["attn_scale"],
            1,
            shared_kv,
            inputs["num_softmax_heads"],
            causal=inputs["causal"],
        )
        if not grads:
            return out.detach(), M.detach(), None
        leaves = [q, k] if shared_kv else [q, k, v]
        dq_dk_dv = torch.autograd.grad(out, leaves, inputs["dout"][:nq].float())
        return out.detach(), M.detach(), list(dq_dk_dv)

    def _forward(self, inputs: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.mslk.hstu_cross_fwd(
            inputs["max_seq_len"],
            inputs["alpha"],
            inputs["q"],
            inputs["k"],
            self._value(inputs),
            inputs["seq_offsets"],
            inputs["seq_offsets_q"],
            inputs["max_q_len"],
            inputs["attn_scale"],
            1,
            inputs["shared_kv"],
            inputs["num_softmax_heads"],
            True,
            "none",
            None,
            inputs["causal"],
        )


class HstuCrossFwdTuner(_HstuCrossTuner):
    """The forward alone: output and M."""

    @staticmethod
    def _forward_errors(out, M, expected_out, expected_M) -> torch.Tensor:
        finite = torch.isfinite(expected_M)
        mismatch = (torch.isfinite(M) != finite).float() * 2  # any mismatch fails
        return torch.cat(
            [
                _errors(_value_pairs([out], [expected_out])),
                _errors([(M[finite], expected_M[finite], M_TOL, 1.0)]),
                mismatch.flatten(),
            ]
        )

    def run(self, inputs: Dict[str, Any]) -> torch.Tensor:
        out, M = self._forward(inputs)
        if torch.cuda.is_current_stream_capturing():
            return out  # timed: the check below runs outside the graph
        nq = inputs["checked_q"]
        return self._forward_errors(out[:nq], M[:nq], *inputs["expected"])

    def reference(self, shape: Row, inputs: Dict[str, Any]) -> torch.Tensor:
        out, M, _ = self._reference(inputs, grads=False)
        # reference() runs before the tuner copies the inputs.
        inputs["expected"] = (out, M)
        return torch.zeros_like(self._forward_errors(out, M, out, M))


class HstuCrossBwdTuner(_HstuCrossTuner):
    """The backward alone, fed MSLK's forward outputs: gradients."""

    def run(self, inputs: Dict[str, Any]) -> torch.Tensor:
        M = inputs["M"]
        grads = torch.ops.mslk.hstu_cross_bwd(
            inputs["dout"],
            inputs["q"],
            inputs["k"],
            self._value(inputs),
            inputs["seq_offsets"],
            inputs["attn_scale"],
            inputs["max_seq_len"],
            inputs["alpha"],
            inputs["max_q_len"],
            inputs["seq_offsets_q"],
            None,
            inputs["causal"],
            inputs["shared_kv"],
            1,
            inputs["num_softmax_heads"],
            M,
            None,
            M.stride(0),
            "none",
            True,
            inputs["Out"],
        )
        if torch.cuda.is_current_stream_capturing():
            return grads[0]  # timed: the check below runs outside the graph
        nq, nkv = inputs["checked_q"], inputs["checked_kv"]
        rows = [nq] + [nkv] * (len(grads) - 1)
        got = [g[:n] for g, n in zip(grads, rows)]
        return _errors(_value_pairs(got, inputs["expected"]))

    def reference(self, shape: Row, inputs: Dict[str, Any]) -> torch.Tensor:
        _, _, grads = self._reference(inputs)
        # reference() runs before the tuner copies the inputs: every backend's
        # backward gets the same forward outputs, for the whole batch.
        with force_backend(OP, MSLK):
            out, M = self._forward(inputs)
        inputs["Out"], inputs["M"] = out, M
        inputs["expected"] = grads
        return torch.zeros_like(_errors(_value_pairs(grads, grads)))


TUNERS = {"fwd": HstuCrossFwdTuner, "bwd": HstuCrossBwdTuner}


def _table(direction: str) -> str:
    return str(TABLES / f"hstu_cross_{direction}.csv")


if __name__ == "__main__":
    direction = os.environ.get(DIRECTION_ENV)
    if direction:  # one direction, through the shared driver
        tuning.main(
            TUNERS[direction](), untune_file=str(UNTUNED), tune_file=_table(direction)
        )
    else:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument(
            "--direction", choices=(*DIRECTIONS, "both"), default="both"
        )
        args, driver_args = parser.parse_known_args()
        if {"-h", "--help"} & set(driver_args):
            print(__doc__)
        for d in DIRECTIONS if args.direction == "both" else (args.direction,):
            subprocess.run(
                [sys.executable, __file__, *driver_args],
                env={**os.environ, DIRECTION_ENV: d},
                check=True,
            )
