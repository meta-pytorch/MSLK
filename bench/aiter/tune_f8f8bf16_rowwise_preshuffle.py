# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tune which backend serves ``mslk::f8f8bf16_rowwise_preshuffle`` on ROCm, per
shape.

Compares MSLK's kernel (FlyDSL on gfx950) with aiter's ``gemm_a8w8_bpreshuffle``
on every shape in ``bench/aiter/untuned/f8f8bf16_rowwise_preshuffle.csv`` and
updates ``mslk/gemm/dispatch/tables/f8f8bf16_rowwise_preshuffle.csv``. The
tuning itself (incremental runs, multi-GPU, timing, choosing) is
:mod:`mslk.aiter.tuning`; this file holds only what is specific to the op.
Needs the pinned aiter and a gfx950 GPU. ``tune_f8f8f16_rowwise_preshuffle.py``
reuses it for the FP16 op.

Correctness: the reference is the product of the dequantized inputs in FP32,
which the kernels match up to the GPU's FP8 dot-product accumulation and output
rounding. Weights are scaled by 1/sqrt(K), which leaves their FP8 values as
they are (rowwise quantization moves the factor into ``w_scale``) and makes
the outputs unit-scale at every K, so one tolerance is equally tight at every
shape: atol = 1e-3 and rtol = 1e-2 (one BF16 ulp is up to 2^-7). On gfx950 the
worst element of either kernel uses under 40% of it at K = 256 to 28672, while
dropping one 64-wide block of K moves outputs by ~sqrt(64 / K), over 10x the
tolerance at the largest K. The op allocates its output, so free GPU memory is
filled with NaN before each check: elements a kernel leaves unwritten fail it
instead of reading the previous backend's result.

Shapes: aiter picks its kernel per M from its tuned configs, so the shape
lists put bucket bounds at t - 1 and t for every M = t aiter has a tuned config
at for the (N, K), besides M = 1, 2, 4, ..., 16384: the row at t times aiter's
tuned kernel at t, and the row at t - 1 the kernel the M values below it run.
``--write_shape_lists`` writes both lists from the pinned aiter's configs; run
it again when the pin moves.

Timing: each candidate is timed on a call at each end of its bucket, its bound
``M_max`` and one more than the previous bound (e.g. M = 97 for M_max = 128
after a bound at 96), in the same CUDA graph, and is chosen on their total if
at least 5% faster than MSLK's kernel (the shared default is 3%). The ``us``
columns of the table and the profile are that total.

The aiter backend declines the calls aiter has no tuned config for or would
compute with its unreliable 8-wave FlyDSL kernels (see
``mslk/gemm/dispatch/f8f8bf16_rowwise_preshuffle.py``), which then run MSLK's
kernel. Timing that as aiter at the bound would compare MSLK's kernel with
itself, so a declined call at the bound raises instead: the profile records
aiter as failing on that shape, and the table keeps MSLK. A declined call at
the lower end is timed as MSLK's kernel, which is what serves it.

Example, on four GPUs (run from the repository root):

    HIP_VISIBLE_DEVICES=0,1,2,3 python bench/aiter/tune_f8f8bf16_rowwise_preshuffle.py --mp 4
"""

import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import mslk.gemm  # noqa: F401  (registers mslk::f8f8bf16_rowwise_preshuffle)
import torch
from mslk.aiter import tuning
from mslk.aiter.common import import_aiter_module
from mslk.aiter.routing import choose_backend, OpRouting
from mslk.aiter.tuning import OpTuner, Row
from mslk.gemm.dispatch.f8f8bf16_rowwise_preshuffle import BACKENDS, key, OP, ROUTING
from mslk.quantize.shuffle import preshuffle_b_mfma
from mslk.quantize.triton.fp8_quantize import quantize_fp8_row

REPO = Path(__file__).resolve().parents[2]
UNTUNED = REPO / "bench" / "aiter" / "untuned"

#: (N, K) shapes MSLK's FlyDSL kernel is tuned for, also in the shape lists.
MSLK_TUNED_NK: Tuple[Tuple[int, int], ...] = (
    (1024, 4096),
    (1280, 8192),
    (2048, 7168),
    (4096, 4096),
    (5120, 1024),
    (7168, 2048),
    (7168, 8192),
    (8192, 1024),
    (8192, 3584),
    (8192, 8192),
)
M_LIMIT = 16384


#: Speed-up over MSLK's kernel needed to choose aiter, above the shared
#: default of 3%: closer shapes flip between runs, and a bucket also runs M
#: values its two timed calls do not cover.
MIN_IMPROVEMENT_PCT = 5.0


def lower_end(M: int) -> int:
    """The lower end of a bucket bounded by ``M`` when the bounds are powers of
    two: one more than the power of two below ``M`` (``M`` itself for M <= 2).
    For shapes outside a shape list."""
    return (1 << ((M - 1).bit_length() - 1)) + 1 if M > 2 else M


def shape_list_rows() -> List[Row]:
    """The shapes to tune, from the pinned aiter's tuned configs (see the module
    docstring)."""
    gemm = import_aiter_module("aiter.ops.gemm_op_a8w8")
    tuned: Dict[Tuple[int, int], Set[int]] = {}
    with open(gemm.AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE) as f:
        for r in csv.DictReader(f):
            if (r["gfx"], r["cu_num"]) == ("gfx950", "256"):
                tuned.setdefault((int(r["N"]), int(r["K"])), set()).add(int(r["M"]))
    rows = []
    for N, K in sorted(set(tuned) | set(MSLK_TUNED_NK)):
        bounds = {1 << i for i in range(M_LIMIT.bit_length())}
        for t in tuned.get((N, K), ()):
            if t <= M_LIMIT:
                bounds |= {t, t - 1} - {0}
        rows += [{"N": str(N), "K": str(K), "M_max": str(m)} for m in sorted(bounds)]
    return rows


def write_shape_lists() -> None:
    """Write both rowwise preshuffle ops' shape lists."""
    rows = shape_list_rows()
    for op in ("f8f8bf16_rowwise_preshuffle", "f8f8f16_rowwise_preshuffle"):
        with open(UNTUNED / f"{op}.csv", "w") as f:
            f.write(
                f"# Shapes tuned for mslk::{op}; each row becomes one row of its"
                " tuning table.\n"
                "# M_max is the M bucket's bound (see mslk/aiter/routing.py).\n"
                "# Written by `python bench/aiter/tune_f8f8bf16_rowwise_preshuffle.py"
                " --write_shape_lists`\n"
                "# from the pinned aiter's configs; write it again when the pin"
                " moves. (N, K): the\n"
                "# shapes aiter ships tuned gemm_a8w8_bpreshuffle configs for on"
                " gfx950 (all Llama 3\n"
                "# 70B projections, Llama 3 405B's at 2-, 4- and 8-way tensor"
                " parallelism, DeepSeek\n"
                "# V3, GLM, Kimi, MiniMax and Qwen shapes) and those MSLK's FlyDSL"
                " kernel is tuned\n"
                "# for. M_max: 1, 2, 4, ..., 16384, and t - 1 and t for each M = t"
                " <= 16384 aiter\n"
                "# has a tuned config at for the (N, K).\n"
                "N,K,M_max\n"
            )
            f.writelines(f"{r['N']},{r['K']},{r['M_max']}\n" for r in rows)
    print(f"{len(rows)} shapes -> {UNTUNED}")


def tune(
    tuner: "F8F8BF16RowwisePreshuffleTuner", untune_file: str, tune_file: str
) -> None:
    """The scripts' entry point: :func:`mslk.aiter.tuning.main` with this op's
    default margin and its buckets' lower ends, or ``--write_shape_lists``."""
    if sys.argv[1:] == ["--write_shape_lists"]:
        write_shape_lists()
        return
    # This op's default first, so that an explicit flag wins.
    sys.argv[1:1] = ["--min_improvement_pct", str(MIN_IMPROVEMENT_PCT)]
    args = tuning.build_parser(tuner, untune_file, tune_file).parse_args()
    untuned = tuning.read_csv_rows(args.untune_file)
    tuner.lower_edges = tuning.bucket_lower_edges(untuned, tuner)
    tuning.main(tuner, untune_file=untune_file, tune_file=tune_file)


def unshuffle(WQ: torch.Tensor) -> torch.Tensor:
    """The ``[N, K]`` weight that ``preshuffle_b_mfma`` turned into ``WQ``."""
    N, K = WQ.shape
    blocks = WQ.view(N // 16, K // 64, 4, 16, 16)
    return blocks.permute(0, 3, 1, 2, 4).reshape(N, K)


class F8F8BF16RowwisePreshuffleTuner(OpTuner):
    op = OP
    key_columns = ("N", "K")
    bucket_column = "M_max"
    backends = BACKENDS
    atol = 1e-3
    rtol = 1e-2
    #: The op's output dtype.
    dtype: torch.dtype = torch.bfloat16
    routing: OpRouting = ROUTING
    #: The lower end of each shape's bucket, by (N, K, M_max), from the shape
    #: list (see :func:`tune`); other shapes use :func:`lower_end`.
    lower_edges: Dict[Tuple[str, ...], int] = {}

    def lower_edge(self, shape: Row) -> int:
        M = int(shape["M_max"])
        return self.lower_edges.get(
            (shape["N"], shape["K"], shape["M_max"]), lower_end(M)
        )

    def make_inputs(self, shape: Row) -> Dict[str, Any]:
        M, N, K = int(shape["M_max"]), int(shape["N"]), int(shape["K"])
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        xq, x_scale = quantize_fp8_row(x)
        wq, w_scale = quantize_fp8_row(w)
        inputs = {
            "XQ": xq,
            "WQ": preshuffle_b_mfma(wq),
            "x_scale": x_scale,
            "w_scale": w_scale,
        }
        M_lo = self.lower_edge(shape)
        if M_lo != M:
            inputs["XQ_lo"], inputs["x_scale_lo"] = xq[:M_lo], x_scale[:M_lo]
        return inputs

    def run(self, inputs: Dict[str, Any]) -> torch.Tensor:
        op = getattr(torch.ops.mslk, self.op)
        args = (inputs["XQ"], inputs["WQ"], inputs["x_scale"], inputs["w_scale"])
        XQ, WQ = args[0], args[1]
        if "XQ_lo" in inputs:
            op(inputs["XQ_lo"], WQ, inputs["x_scale_lo"], inputs["w_scale"])
        # Graph capture, which the timing replays, skips these.
        if not torch.cuda.is_current_stream_capturing():
            forced = choose_backend(
                self.op, lambda: self.routing.table, XQ.get_device(), *key(*args)
            )
            if self.routing.backend_for(*args) != forced:
                raise RuntimeError(f"the {forced} backend declines this call")
            # The output will be allocated where this NaN buffer was.
            torch.cuda.empty_cache()
            torch.full(
                (XQ.shape[0], WQ.shape[0]),
                float("nan"),
                device=XQ.device,
                dtype=self.dtype,
            )
        return op(*args)

    def reference(self, shape: Row, inputs: Dict[str, Any]) -> torch.Tensor:
        xq, wq = inputs["XQ"], unshuffle(inputs["WQ"])
        x_scale, w_scale = inputs["x_scale"], inputs["w_scale"]
        return (xq.float() @ wq.float().T) * x_scale[:, None] * w_scale

    def flops(self, shape: Row) -> float:
        N, K = int(shape["N"]), int(shape["K"])
        return sum(2.0 * M * N * K for M in self._timed_ms(shape))

    def bytes_moved(self, shape: Row) -> float:
        N, K = int(shape["N"]), int(shape["K"])
        # FP8 operands, FP32 scales (one per row of each), 16-bit output.
        return sum((M + N) * K + 4 * (M + N) + 2 * M * N for M in self._timed_ms(shape))

    def _timed_ms(self, shape: Row) -> Tuple[int, ...]:
        M, M_lo = int(shape["M_max"]), self.lower_edge(shape)
        return (M,) if M_lo == M else (M, M_lo)


if __name__ == "__main__":
    tune(
        F8F8BF16RowwisePreshuffleTuner(),
        untune_file=str(UNTUNED / "f8f8bf16_rowwise_preshuffle.csv"),
        tune_file=str(
            REPO
            / "mslk"
            / "gemm"
            / "dispatch"
            / "tables"
            / "f8f8bf16_rowwise_preshuffle.csv"
        ),
    )
