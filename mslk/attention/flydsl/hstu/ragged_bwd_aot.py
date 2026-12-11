# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""AOT pre-compilation of the ragged and grouped HSTU backward kernels (see
:mod:`mslk.flydsl.aot`).

Covers bf16 with equal Q/K and V head dims 64/128/256 on gfx950, at
``alpha = D**-0.5`` (the backward compiles its scale in, so other scales JIT on
first use):

- ragged: lower-triangular masks with the feature combinations of
  :mod:`.ragged_fwd_aot`, SiLU and softmax heads, separate and shared K/V,
  with the tiles :func:`.ragged_bwd.ragged_tiles` picks at short, medium and
  long sequences (and at small windows);
- grouped: SiLU heads with every lower-triangular feature, with and without
  targets, separate and shared K/V, at short and long mean lengths.

Each config compiles the fused kernel and, where the call splits dQ off, the
dQ kernel; softmax configs also compile the D = rowsum(dO * Out) kernel.
Configs compile under ``COMPILE_ONLY`` with CPU placeholder tensors whose
dtypes and ranks match the real calls'.
"""

from typing import Any, Dict, List, Tuple

import torch

from .common import aot_target, LOWER, MaskSpec
from .ragged_fwd_aot import _MASKS

AOT_ARCHS: List[str] = ["gfx950"]

_DIMS: Tuple[int, ...] = (64, 128, 256)
# Max sequence lengths whose tiles differ (gfx950_tile_defaults switches at 128
# and 384 keys, the ragged plan at 1024).
_RAGGED_LENS: Tuple[int, ...] = (100, 256, 1024, 4096)
# Window sizes: small windows (<= 64 keys) take their own tiles.
_WINDOWS: Tuple[int, ...] = (32, 256)
# Mean lengths of grouped calls whose tiles differ.
_GROUPED_LENS: Tuple[int, ...] = (100, 256, 1024)
_FULL_ATTN_SIZE: int = 16


def _ragged_configs() -> List[Dict[str, Any]]:
    from .ragged_bwd import ragged_tiles

    configs = {}
    for d in _DIMS:
        for mask in _MASKS:
            has_window, _, _, has_full_attn = mask
            for softmax in (False, True):
                for n in _RAGGED_LENS:
                    for window in _WINDOWS if has_window else (0,):
                        bm, bn, split = ragged_tiles(
                            d,
                            d,
                            d,
                            n,
                            window,
                            _FULL_ATTN_SIZE if has_full_attn else 0,
                            True,
                            softmax,
                            "gfx950",
                        )
                        for shared in (False, True):
                            config = {
                                "kernel": "ragged",
                                "head_dim": d,
                                "mask": mask,
                                "softmax": softmax,
                                "block_m": bm,
                                "block_n": bn,
                                "split_dq": split,
                                "shared_kv": shared,
                            }
                            configs[tuple(config.values())] = config
    return list(configs.values())


def _grouped_configs() -> List[Dict[str, Any]]:
    from .grouped_bwd import grouped_tiles

    configs = {}
    for d in _DIMS:
        for targets in (False, True):
            for n in _GROUPED_LENS:
                bm, bn, split = grouped_tiles(d, d, d, n, "gfx950")
                for shared in (False, True):
                    config = {
                        "kernel": "grouped",
                        "head_dim": d,
                        "mask": (True, True, targets, True),
                        "softmax": False,
                        "block_m": bm,
                        "block_n": bn,
                        "split_dq": split,
                        "shared_kv": shared,
                    }
                    configs[tuple(config.values())] = config
    return list(configs.values())


AOT_CONFIGS: List[Dict[str, Any]] = _ragged_configs() + _grouped_configs()


def compile_aot_config(config: Dict[str, Any], arch: str) -> None:
    import flydsl.compiler as flyc  # pyre-ignore[21]
    import flydsl.expr as fx  # pyre-ignore[21]

    from .ragged_bwd import build_ragged_bwd

    d = config["head_dim"]
    grouped = config["kernel"] == "grouped"
    softmax = config["softmax"]
    split = config["split_dq"]
    shared = config["shared_kv"]
    has_window, has_contextual, has_targets, has_full_attn = config["mask"]
    spec = MaskSpec(LOWER, has_window, has_contextual, has_targets, has_full_attn)
    alpha = float(d**-0.5)
    cpu = torch.device("cpu")
    i16, f32, i32 = torch.int16, torch.float32, torch.int32
    t, h = 2, 1
    rows = t * h
    stream = fx.Stream(None)

    def empty(*shape, dtype):
        return torch.empty(*shape, dtype=dtype, device=cpu)

    with aot_target(arch):
        # The fused kernel, as launch_bwd calls it (direct dK/dV stores).
        launcher = build_ragged_bwd(
            d,
            d,
            d,
            "bf16",
            config["block_m"],
            config["block_n"],
            alpha,
            spec,
            arch,
            softmax,
            grouped,
            direct=True,
            shared=shared,
            no_dq=split,
        )
        qkv = empty(1, t, h, d, dtype=i16)
        grad = empty(rows, d, dtype=i16)
        dq_f32 = empty(1, dtype=f32) if split else empty(rows, d, dtype=f32)
        row_scale = empty(rows, 1, dtype=f32)
        idx = empty(2, dtype=i32)
        flyc.compile(
            launcher,
            qkv,
            qkv,
            qkv,
            qkv,
            grad,
            grad,
            dq_f32,
            row_scale,
            row_scale,
            1,
            1,
            1,
            h,
            1,
            h,
            h,
            h,
            idx,
            idx,
            t,
            t,
            qkv,
            0,
            0,
            0,
            empty(1, dtype=f32),
            idx,
            0,
            1.0,
            idx,
            0,
            0,
            0,
            stream,
        )

        if split:
            from .ragged_bwd_dq import build_ragged_bwd_dq

            dq_launcher = build_ragged_bwd_dq(
                d, d, "bf16", spec, arch, grouped, softmax
            )
            x = empty(t, h, d, dtype=torch.bfloat16)
            vec = empty(rows, dtype=f32)
            flyc.compile(
                dq_launcher,
                x,
                x,
                x,
                x,
                x,
                vec,
                vec,
                idx,
                idx,
                1,
                h,
                1,
                t,
                alpha,
                0,
                0,
                0,
                stream,
            )

        if softmax:
            from .ragged_bwd import _build_preprocess

            flyc.compile(
                _build_preprocess(d, "bf16"),
                grad,
                grad,
                row_scale,
                rows,
                stream,
            )
