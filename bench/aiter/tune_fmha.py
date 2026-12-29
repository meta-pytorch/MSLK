# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tune which backend serves the dense FMHA forward and backward on ROCm, per shape.

Compares MSLK's kernels (the CK/FlyDSL priority list) with AITER's flash
attention on the shapes in ``bench/aiter/untuned/fmha.csv`` and updates
``mslk/attention/dispatch/tables/fmha.csv`` (see :mod:`mslk.aiter.tuning`).
Needs the pinned aiter and a gfx950 GPU.

Each shape is timed at ``seqlen_q_p2`` queries and ``seqlen_kv_max`` keys, BMHK
bf16 with one head, and at several sequence counts across its
``batch_heads_max`` bucket (``BATCH_FRACTIONS`` of the way from its lower end
to its bound). When together they would exceed ``MAX_SCORES`` scores or
``MAX_ELEMENTS`` query and key elements, they are capped but never below the
lower end; shapes too large for even one batch at the lower end are not listed
and stay on MSLK. Both backends' speed jumps with the
batch as their grids fill whole rounds of the GPU, so the bound alone can
misjudge the bucket: a call runs the op once per batch, and the backends are
compared on the total.

Causal rows use ``LowerTriangularMask`` with as many queries as keys,
otherwise the bottom-right mask; a causal row whose query bucket is longer than
its keys is timed with as many queries as keys. A ``fwd`` row times the forward that
keeps the
LSE for training; a ``bwd`` row times only the backward, on the output and LSE
of MSLK's forward. Outputs are compared with an fp32 SDPA after dividing them
by the reference's largest magnitude (one scale for all outputs). The tolerance
allows for the backward reading the bf16 output: with a single key, dQ and dK
are zero in exact arithmetic and the kernels return that rounding.

    python bench/aiter/tune_fmha.py --mp 8
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from mslk.aiter import tuning
from mslk.aiter.tuning import OpTuner, Row
from mslk.attention import fmha
from mslk.attention.dispatch.fmha import BACKENDS, BUCKET_COLUMN, KEY_COLUMNS, OP
from mslk.attention.fmha import flydsl
from mslk.attention.fmha.attn_bias import (
    LowerTriangularFromBottomRightMask,
    LowerTriangularMask,
)

REPO = Path(__file__).resolve().parents[2]

MAX_SCORES: int = 1 << 31
MAX_ELEMENTS: int = 1 << 30
BATCH_FRACTIONS: Tuple[float, ...] = (0.0, 0.5, 1.0)
_BH_BUCKETS: List[int] = sorted(
    {b for p in range(6, 13) for b in (1 << p, 3 << (p - 2)) if 64 <= b <= 4096}
)


def _lengths(shape: Row) -> tuple:
    lq, lkv = int(shape["seqlen_q_p2"]), int(shape[BUCKET_COLUMN])
    if shape["causal"] == "1":
        lq = min(lq, lkv)
    return lq, lkv


def _batches(shape: Row, lq: int, lkv: int) -> List[int]:
    D = int(shape["head_dim"])
    bound = int(shape["batch_heads_max"])
    lower = _BH_BUCKETS[_BH_BUCKETS.index(bound) - 1] + 1 if bound > 64 else 1
    per_batch = max(lq * lkv, (lq + lkv) * D * MAX_SCORES // MAX_ELEMENTS)
    full = sorted({lower + math.ceil(f * (bound - lower)) for f in BATCH_FRACTIONS})
    cap = MAX_SCORES // (per_batch * len(full))
    if cap >= lower:
        return sorted({min(b, cap) for b in full})
    return [lower] if per_batch * lower <= MAX_SCORES else []


def _bias(shape: Row, lq: int, lkv: int):
    if shape["causal"] != "1":
        return None
    return LowerTriangularMask() if lq == lkv else LowerTriangularFromBottomRightMask()


class FmhaTuner(OpTuner):
    op = OP
    key_columns = KEY_COLUMNS
    bucket_column = BUCKET_COLUMN
    backends = BACKENDS
    atol, rtol = 1.6e-2, 1.6e-2

    def make_inputs(self, shape: Row) -> Dict[str, Any]:
        if shape["dtype"] != str(torch.bfloat16):
            raise ValueError("only bf16 is tuned")
        D = int(shape["head_dim"])
        lq, lkv = _lengths(shape)
        bwd = shape["direction"] == "bwd"
        bias = _bias(shape, lq, lkv)
        bf16 = {"device": "cuda", "dtype": torch.bfloat16}
        inputs: Dict[str, Any] = {"bwd": bwd, "bias": bias, "batches": []}
        for i, batch in enumerate(_batches(shape, lq, lkv)):
            q = torch.randn(batch, lq, 1, D, **bf16)
            k = torch.randn(batch, lkv, 1, D, **bf16)
            v = torch.randn(batch, lkv, 1, D, **bf16)
            names = [f"{n}{i}" for n in ("q", "k", "v")]
            inputs.update(zip(names, (q, k, v)))
            if bwd:
                out, lse = fmha.memory_efficient_attention_forward_requires_grad(
                    q, k, v, bias, op=flydsl.FwOp
                )
                inputs.update(
                    {f"out{i}": out, f"lse{i}": lse, f"dout{i}": torch.randn_like(out)}
                )
            inputs["batches"].append(i)
        inputs["scales"] = torch.ones(4, device="cuda")
        return inputs

    def run(self, inputs: Dict[str, Any]) -> torch.Tensor:
        bias, scales = inputs["bias"], inputs["scales"]
        outs = []
        for i in inputs["batches"]:
            q, k, v = inputs[f"q{i}"], inputs[f"k{i}"], inputs[f"v{i}"]
            if not inputs["bwd"]:
                out, _ = fmha.memory_efficient_attention_forward_requires_grad(
                    q, k, v, bias
                )
                outs.append(out.float().flatten() / scales[0])
                continue
            grads = fmha.memory_efficient_attention_backward(
                inputs[f"dout{i}"], inputs[f"out{i}"], inputs[f"lse{i}"], q, k, v, bias
            )
            outs += [(g.float() / scales[j]).flatten() for j, g in enumerate(grads)]
        return torch.cat(outs)

    def reference(self, shape: Row, inputs: Dict[str, Any]) -> torch.Tensor:
        bias = inputs["bias"]
        refs = []
        for i in inputs["batches"]:
            q, k, v = (
                inputs[f"{n}{i}"].detach().float().transpose(1, 2).requires_grad_(True)
                for n in ("q", "k", "v")
            )
            mask = (
                None
                if bias is None
                else bias.materialize(
                    (q.shape[2], k.shape[2]), device=q.device, dtype=torch.float32
                )
            )
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask
            )
            if not inputs["bwd"]:
                refs.append([out.detach().transpose(1, 2)])
                continue
            dout = inputs[f"dout{i}"].float().transpose(1, 2)
            refs.append(
                [g.transpose(1, 2) for g in torch.autograd.grad(out, (q, k, v), dout)]
            )
        # One scale for each output (one for all three gradients): a gradient
        # that is zero in exact arithmetic (dQ and dK with a single key) must not
        # be scaled by its own roundoff.
        scale = torch.stack([t.abs().amax() for r in refs for t in r]).amax()
        inputs["scales"][:] = scale
        return torch.cat([(t / scale).flatten() for r in refs for t in r])

    def flops(self, shape: Row) -> float:
        lq, lkv = _lengths(shape)
        batch = sum(_batches(shape, lq, lkv))
        pairs = batch * (
            lq * lkv - (lq * (lq - 1) // 2 if shape["causal"] == "1" else 0)
        )
        work = 4 * int(shape["head_dim"]) * pairs
        return work * (2.5 if shape["direction"] == "bwd" else 1.0)


if __name__ == "__main__":
    tuning.main(
        FmhaTuner(),
        untune_file=str(REPO / "bench" / "aiter" / "untuned" / "fmha.csv"),
        tune_file=str(REPO / "mslk" / "attention" / "dispatch" / "tables" / "fmha.csv"),
    )
