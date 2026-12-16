# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
# pyre-unsafe


import logging
import os
import socket
import sys
import textwrap
import traceback
from collections import deque
from typing import Any, List, Optional, Sequence, Tuple, Type, TypeVar

import torch
from torch._utils_internal import justknobs_check

from . import (
    attn_bias,
    ck,
    ck_tile,
    cutlass,
    flash,
    flash3,
    flash_mtia,
    flydsl,
    rocm_aiter,
    triton_splitk,
)
from .common import AttentionBwOpBase, AttentionFwOpBase, Inputs

T = TypeVar("T", Type[AttentionFwOpBase], Type[AttentionBwOpBase])

logger: logging.Logger = logging.getLogger(__name__)
_aiter_routing_failed: bool = False

# When set to "1" / "true" / "yes", logs the operator selected by
# `_run_priority_list` (e.g. Flash3/Flash/Cutlass/Triton-splitk/CK) so that
# the chosen FMHA kernel can be inspected at runtime for debugging.
_LOG_DISPATCH: bool = os.getenv("MSLK_FMHA_LOG_DISPATCH", "0").lower() in (
    "1",
    "true",
    "yes",
)


try:
    from rfe.scubadata.scubadata_py3 import Sample, ScubaData
except ImportError:
    Sample = None
    ScubaData = None

_USAGE_DATASET = "mslk_fmha_dispatch"
_USAGE_KILLSWITCH = "mslk/fmha:report_dispatch"
_CK_TILE_KNOB = "mslk/fmha:enable_ck_tile"
_USAGE_MAX_EVENTS = 20
_USAGE_STACK_DEPTH = 30
_usage_seen: set[tuple[str, str, str]] = set()


def _add_workload_columns(sample: Any) -> None:
    """Identify the process, since this dataset has no scheduler-provided columns."""
    sample.addNormalValue("hostname", socket.gethostname())
    sample.addNormalValue("binary", sys.argv[0] if sys.argv else "")
    sample.addNormalValue("tw_job_name", os.environ.get("TW_JOB_NAME", ""))
    sample.addNormalValue("mast_job_name", os.environ.get("MAST_HPC_JOB_NAME", ""))


def _add_device_columns(sample: Any, device: torch.device) -> None:
    sample.addNormalValue("device_type", device.type)
    if device.type != "cuda":
        return
    props = torch.cuda.get_device_properties(device)
    sample.addNormalValue("device_name", props.name)
    sample.addNormalValue("gcn_arch", getattr(props, "gcnArchName", ""))
    sample.addNormalValue("compute_capability", f"{props.major}.{props.minor}")
    sample.addNormalValue("hip_version", torch.version.hip or "")
    sample.addNormalValue("cuda_version", torch.version.cuda or "")


def _report_dispatch(name: str, op: Any, inp: Inputs) -> None:
    """Report an auto-dispatched operator.

    Outside Meta infrastructure `rfe.scubadata` is absent, so the first guard
    below returns before any work is done.

    Callers that pin `op=` never reach `_run_priority_list`, so only genuine
    dispatch is reported.
    """
    if torch.compiler.is_compiling():
        return
    if Sample is None or ScubaData is None or len(_usage_seen) >= _USAGE_MAX_EVENTS:
        return
    try:
        bias = type(inp.attn_bias).__name__
        key = (name, op.NAME, bias)
        if key in _usage_seen:
            return
        _usage_seen.add(key)
        if not justknobs_check(_USAGE_KILLSWITCH):
            return
        frames = traceback.extract_stack(limit=_USAGE_STACK_DEPTH)[:-2]
        sample = Sample()
        sample.setTimeColumnNow()
        sample.addNormalValue("op", op.NAME)
        sample.addNormalValue("phase", name)
        sample.addNormalValue("attn_bias", bias)
        sample.addNormalValue("dtype", str(inp.query.dtype))
        sample.addNormalValue("torch_version", torch.__version__)
        sample.addNormalValue(
            "caller", "\n".join(f"{f.filename}:{f.lineno} {f.name}" for f in frames)
        )
        sample.addIntValue("head_dim", inp.query.shape[-1])
        sample.addIntValue("head_dim_v", inp.value.shape[-1])
        sample.addIntValue("ndim", inp.query.ndim)
        sample.addIntValue("dropout", int(inp.p > 0.0))
        sample.addIntValue("is_partial", int(inp.is_partial))
        _add_workload_columns(sample)
        _add_device_columns(sample, inp.device)
        with ScubaData(_USAGE_DATASET) as scuba:
            scuba.addSample(sample)
    except Exception:
        logger.debug("MSLK dispatch usage report failed", exc_info=True)


try:
    import mtia.host_runtime.torch_mtia.dynamic_library  # noqa  # type: ignore

    # Use MTIA flash attention if the MTIA libraries are available
    _USE_MTIA_FLASH_ATTENTION = True
except (ImportError, OSError):
    # Failed to load MTIA libraries, so don't use MTIA flash attention
    _USE_MTIA_FLASH_ATTENTION = False


try:
    import ai_codesign.gen_ai.flash_attention_v2.hopper.flash_attn_interface  # noqa: F401,E501  # type: ignore

    # fbcode: FA3 off by default
    _USE_FLASH_ATTENTION_3 = False
except ImportError:
    # OSS: FA3 on by default
    _USE_FLASH_ATTENTION_3 = True


def _set_use_fa3(use_flash_attention3: bool) -> None:
    global _USE_FLASH_ATTENTION_3
    _USE_FLASH_ATTENTION_3 = use_flash_attention3


def _get_use_fa3() -> bool:
    return _USE_FLASH_ATTENTION_3


def fa3_available() -> bool:
    has_cuda = torch.version.cuda is not None
    is_supported = has_cuda and (8, 0) <= torch.cuda.get_device_capability() <= (9, 0)
    has_valid_flash3 = flash3._C_flashattention3 is not None  # pyre-ignore[16]
    return is_supported and has_valid_flash3


def _format_inputs_description(inp: Inputs) -> str:
    return f"""query       : shape={tuple(inp.query.shape)} ({inp.query.dtype})
key         : shape={tuple(inp.key.shape)} ({inp.key.dtype})
value       : shape={tuple(inp.value.shape)} ({inp.value.dtype})
attn_bias   : {type(inp.attn_bias)}
p           : {inp.p}"""


def _ensure_op_supports_or_raise(exc_type, name: str, op, inp: Inputs) -> None:
    reasons = op.not_supported_reasons(inp)
    if not reasons:
        return
    raise exc_type(
        f"""Operator `{name}` does not support inputs:
{textwrap.indent(_format_inputs_description(inp), "     ")}
{_format_not_supported_reasons(op, reasons)}"""
    )


def _format_not_supported_reasons(op, reasons: List[str]) -> str:
    return f"`{op.NAME}` is not supported because:\n    " + "\n    ".join(reasons)


def _run_priority_list(
    name: str,
    priority_list: Sequence[T],
    inp: Inputs,
    extra_op_reasons: Optional[List[Tuple[Any, List[str]]]] = None,
) -> T:
    not_supported_reasons: List[List[str]] = []
    for op in priority_list:
        not_supported = op.not_supported_reasons(inp)
        if not not_supported:
            if _LOG_DISPATCH:
                logger.debug("MSLK dispatch (%s): selected op=%s", name, op.NAME)
            _report_dispatch(name, op, inp)
            return op
        not_supported_reasons.append(not_supported)

    # Let's write a nice message explaining what we tried and why it's not supported
    msg = f"""No operator found for `{name}` with inputs:
{textwrap.indent(_format_inputs_description(inp), "     ")}"""
    for op, not_supported in zip(priority_list, not_supported_reasons):
        msg += "\n" + _format_not_supported_reasons(op, not_supported)
    if extra_op_reasons is not None:
        for op, not_supported in extra_op_reasons:
            msg += "\n" + _format_not_supported_reasons(op, not_supported)
    raise NotImplementedError(msg)


def _should_use_aiter(inp: Inputs) -> bool:
    """Check the AITER tuning table for this shape."""
    global _aiter_routing_failed
    if _aiter_routing_failed:
        return False
    try:
        from mslk.attention.dispatch.fmha import should_use_aiter

        causal = inp.attn_bias is not None and type(inp.attn_bias).__name__ in (
            "LowerTriangularMask",
            "LowerTriangularFromBottomRightMask",
        )
        return should_use_aiter(
            head_dim=inp.query.shape[-1],
            dtype=inp.query.dtype,
            num_heads=inp.query.shape[-2] if inp.query.ndim == 4 else 1,
            num_kv_heads=inp.key.shape[-2] if inp.key.ndim == 4 else 1,
            causal=causal,
            seqlen=inp.query.shape[1],
            seqlen_kv=inp.key.shape[1],
            device=inp.device,
        )
    except ImportError:
        return False
    except (OSError, ValueError, RuntimeError):
        if not _aiter_routing_failed:
            _aiter_routing_failed = True
            logger.warning(
                "AITER FMHA routing failed; using MSLK backends for this process",
                exc_info=True,
            )
        return False


def _dispatch_fw_priority_list(
    inp: Inputs, needs_gradient: bool
) -> Sequence[Type[AttentionFwOpBase]]:
    if torch.version.cuda:
        flash3_op = [flash3.FwOp] if _get_use_fa3() else []
        priority_list_ops = deque(
            flash3_op
            + [
                flash.FwOp,
                cutlass.FwOp,
            ]
        )
    else:
        priority_list_ops = deque(
            [
                ck.FwOp,
                flydsl.FwOp,
            ]
        )
        if ck_tile.FwOp.is_available() and justknobs_check(_CK_TILE_KNOB):
            priority_list_ops.appendleft(ck_tile.FwOp)
        if _should_use_aiter(inp):
            priority_list_ops.appendleft(rocm_aiter.FwOp)
    # pyrefly: ignore [bad-argument-type]
    priority_list_ops.append(triton_splitk.FwOp)
    if not needs_gradient:
        mqa_or_gqa = (
            inp.key.ndim > 3 and inp.key.stride(-2) == 0 and inp.key.shape[-2] > 1
        )
        # Split-KV is useful with MQA
        # for short Q-seqlen / long K-seqlen
        if mqa_or_gqa and inp.query.shape[1] <= 32 and inp.key.shape[1] >= 256:
            parallelism_BH = 0  # BMK
            if inp.query.ndim == 3:
                parallelism_BH = inp.query.shape[0]
            elif inp.query.ndim == 4:  # BMHK
                parallelism_BH = inp.query.shape[0] * inp.query.shape[2]
            elif inp.query.ndim == 5:  # BMGHK
                parallelism_BH = inp.query.shape[0] * inp.query.shape[2]
            if (
                parallelism_BH > 0
                and parallelism_BH < 64
                and not torch.mtia.is_available()
            ):
                # pyrefly: ignore [bad-argument-type]
                priority_list_ops.remove(triton_splitk.FwOp)
                # pyrefly: ignore [bad-argument-type]
                priority_list_ops.appendleft(triton_splitk.FwOp)
                # Without variable seqlen flash is fastest
                if torch.version.cuda and not isinstance(
                    inp.attn_bias, attn_bias.BlockDiagonalMask
                ):
                    if _get_use_fa3():
                        # pyrefly: ignore [bad-argument-type]
                        priority_list_ops.remove(flash3.FwOp)
                    # pyrefly: ignore [bad-argument-type]
                    priority_list_ops.remove(flash.FwOp)
                    # pyrefly: ignore [bad-argument-type]
                    priority_list_ops.appendleft(flash.FwOp)

    # torch.mtia.is_available() cannot be called here because it isn't supported
    # when tracing with PT2, so we simply add flash_mtia to the end if the MTIA
    # dynamic library can be loaded
    if _USE_MTIA_FLASH_ATTENTION:
        # pyrefly: ignore [bad-argument-type]
        priority_list_ops.append(flash_mtia.FwOp)

    return priority_list_ops


def _dispatch_fw(inp: Inputs, needs_gradient: bool) -> Type[AttentionFwOpBase]:
    """Computes the best operator for forward

    Raises:
        NotImplementedError: if not operator was found

    Returns:
        AttentionOp: The best operator for the configuration
    """
    priority_list_ops = _dispatch_fw_priority_list(inp, needs_gradient)
    extra_op_reasons = []
    # flydsl's fp8 kernel returns no LSE. pack_fp8_tensorwise_per_head's tensors do
    # not require grad, so flydsl.FwOp.not_supported_reasons cannot see that a
    # gradient is needed.
    if (
        needs_gradient
        and inp.query.dtype == torch.float8_e4m3fn
        and flydsl.FwOp in priority_list_ops
    ):
        # pyrefly: ignore [bad-argument-type]
        priority_list_ops.remove(flydsl.FwOp)
        extra_op_reasons.append(
            (flydsl.FwOp, ["fp8 is inference-only (returns no LSE for a backward)"])
        )
    return _run_priority_list(
        "memory_efficient_attention_forward",
        priority_list_ops,
        inp,
        extra_op_reasons,
    )


def _dispatch_bw(
    inp: Inputs, varlen_lse_packed: Optional[bool]
) -> Type[AttentionBwOpBase]:
    if torch.version.cuda:
        priority_list_ops: List[Type[AttentionBwOpBase]] = [
            flash.BwOp,
            cutlass.BwOp,
        ]
        if _get_use_fa3():
            priority_list_ops = [flash3.BwOp] + priority_list_ops
    else:
        # Order is a preference: ck.BwOp declines archs it has no device image
        # for (SUPPORTED_GFX_ARCHS), which is when flydsl.BwOp is reached.
        priority_list_ops: List[Type[AttentionBwOpBase]] = [
            ck.BwOp,
            flydsl.BwOp,
        ]
        if ck_tile.BwOp.is_available() and justknobs_check(_CK_TILE_KNOB):
            priority_list_ops.insert(0, ck_tile.BwOp)
        if _should_use_aiter(inp):
            priority_list_ops.insert(0, rocm_aiter.BwOp)

    # NOTE: If we have a variable seqlen `attn_bias`, we need to get a BW pass
    # that supports the LSE format
    # *unless* we are in the case where both formats are the same (bs=1)
    extra_op_reasons = []
    if (
        isinstance(inp.attn_bias, attn_bias.VARLEN_BIASES)
        and inp.attn_bias.q_seqinfo.seqstart.shape[0] > 2
    ):
        assert varlen_lse_packed is not None
        for op in priority_list_ops:
            if op.VARLEN_LSE_PACKED != varlen_lse_packed:
                extra_op_reasons.append(
                    (
                        op,
                        [
                            "LSE is in "
                            f"{'packed' if varlen_lse_packed else 'padded'}"
                            " format"
                        ],
                    )
                )
        priority_list_ops = [
            op for op in priority_list_ops if op.VARLEN_LSE_PACKED == varlen_lse_packed
        ]
    # torch.mtia.is_available() cannot be called here because it isn't supported
    # when tracing with PT2, so we simply add flash_mtia to the end if the MTIA
    # dynamic library can be loaded
    if _USE_MTIA_FLASH_ATTENTION:
        priority_list_ops.append(flash_mtia.BwOp)

    return _run_priority_list(
        "memory_efficient_attention_backward", priority_list_ops, inp
    )
