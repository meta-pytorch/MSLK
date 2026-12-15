# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""AOT pre-compilation of the HSTU cross-attention forward kernels (see
:mod:`mslk.flydsl.aot`).

Covers what :func:`.cross_fwd.cross_fwd` launches on gfx950 by default, with
K/V heads equal to query heads (1, 2, 4 or 8, which compile in), causal and
not, at ``alpha = Dqk**-0.5`` (the scale compiles in, so other scales JIT on
first use):

- dual-wave attention: bf16, head dims 64 and 128;
- the dedicated kernel: bf16 at Q/K / V head dims 256 / 256 and 128 / 256,
  fp16 at 64, 128 and 256, separate and shared K/V, with the tile configs it
  picks for short and long queries.

Configs compile under ``COMPILE_ONLY`` with CPU placeholder tensors whose
dtypes and ranks match the real calls'.
"""

from typing import Any, Dict, List, Tuple

import torch

from .common import aot_target

AOT_ARCHS: List[str] = ["gfx950"]

_HEADS: Tuple[int, ...] = (1, 2, 4, 8)
_DUALWAVE_DIMS: Tuple[int, ...] = (64, 128)
# (dtype, Q/K head dim, V head dim) on the dedicated kernel.
_KERNEL_DIMS: Tuple[Tuple[str, int, int], ...] = (
    ("bf16", 256, 256),
    ("bf16", 128, 256),
    ("f16", 64, 64),
    ("f16", 128, 128),
    ("f16", 256, 256),
)
# Max query lengths whose tile configs differ.
_Q_LENS: Tuple[int, ...] = (128, 1024)


def _configs() -> List[Dict[str, Any]]:
    from .cross_fwd import _COMPUTE_DIMS, _config

    configs: List[Dict[str, Any]] = [
        {"kernel": "dualwave", "dtype": "bf16", "dims": (d, d), "heads": h,
         "causal": causal}
        for d in _DUALWAVE_DIMS
        for h in _HEADS
        for causal in (False, True)
    ]  # fmt: skip
    seen = set()
    for dtype, d_qk, d_v in _KERNEL_DIMS:
        head_dim = next(d for d in _COMPUTE_DIMS if d >= max(d_qk, d_v))
        for h in _HEADS:
            for causal in (False, True):
                for shared in (False, True) if d_qk == d_v else (False,):
                    for q_len in _Q_LENS:
                        tile = _config(head_dim, q_len)
                        key = (dtype, d_qk, d_v, h, causal, shared, tile)
                        if key in seen:
                            continue
                        seen.add(key)
                        configs.append(
                            {
                                "kernel": "dedicated",
                                "dtype": dtype,
                                "dims": (d_qk, d_v),
                                "heads": h,
                                "causal": causal,
                                "shared_kv": shared,
                                "tile": tile,
                            }
                        )
    return configs


AOT_CONFIGS: List[Dict[str, Any]] = _configs()


def compile_aot_config(config: Dict[str, Any], arch: str) -> None:
    d_qk, d_v = config["dims"]
    h = config["heads"]
    causal = config["causal"]
    dtype = torch.bfloat16 if config["dtype"] == "bf16" else torch.float16
    alpha = float(d_qk**-0.5)
    cpu = torch.device("cpu")
    q = torch.empty(2, h, d_qk, dtype=dtype, device=cpu)
    v = torch.empty(2, h, d_v, dtype=dtype, device=cpu)
    out = torch.empty(2, h, d_v, dtype=dtype, device=cpu)
    M = torch.empty(2, h, dtype=torch.float32, device=cpu)
    cu = torch.empty(2, dtype=torch.int32, device=cpu)

    with aot_target(arch):
        if config["kernel"] == "dualwave":
            from .cross_fwd import _dualwave_launcher

            run = _dualwave_launcher(h, h, d_qk, causal, alpha, True)
            run(
                q, q, q, out, 1, 1,
                cu_seqlens_q=cu, cu_seqlens_kv=cu, seq_len_kv=1, lse=M,
                stream=None,
            )  # fmt: skip
            return

        from .cross_fwd import _COMPUTE_DIMS
        from .cross_fwd_kernel import build_cross_fwd

        shared = config["shared_kv"]
        dtype_str = config["dtype"]
        block_m, waves, wpe = config["tile"]
        # As cross_fwd decides it.
        lazy = dtype_str == "bf16" and not shared and not causal
        run = build_cross_fwd(
            h,
            h,
            next(d for d in _COMPUTE_DIMS if d >= max(d_qk, d_v)),
            d_qk,
            d_v,
            causal,
            dtype_str,
            alpha,
            block_m,
            waves,
            wpe,
            lazy,
            shared,
            True,
        )
        run(q, q, q if shared else v, out, M, cu, cu, 1, 1, 1, None)
