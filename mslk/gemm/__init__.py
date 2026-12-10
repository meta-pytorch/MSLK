# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import importlib
import os
from collections.abc import Callable
from types import ModuleType
from typing import Any, Optional

from mslk.utils.torch.library import load_library_buck

load_library_buck("//mslk/csrc/gemm:gemm_ops")

gemm_ops = [
    "//mslk/csrc/gemm/cutlass:cutlass_bf16bf16bf16_grouped_grad",
    "//mslk/csrc/gemm/cutlass:cutlass_bf16bf16bf16_grouped_wgrad",
]
for op in gemm_ops:
    load_library_buck(op)

# Bypass set_python_module checks for internal; this check is disabled
# by default in OSS PyTorch.
import torch._utils_internal  # noqa: E402

# pyrefly: ignore [missing-attribute]
torch._utils_internal.REQUIRES_SET_PYTHON_MODULE = False

import torch  # noqa: E402
from mslk.utils.device import gfx_arch_in, supports_float8_fnuz  # noqa: E402

from . import _meta  # noqa: F401, E402


@functools.lru_cache(maxsize=None)
def _rowwise_impl(module: str, op: str, device_index: int) -> Callable[..., Any]:
    with torch.cuda.device(device_index):
        mod = _flydsl_gemm_module(module)
        if mod is not None and mod.is_supported():
            return getattr(mod, f"matmul_{op}")
    return getattr(torch.ops.mslk, f"_{op}_ck")


# Ops served per call by mslk/gemm/dispatch/<op>.py, which chooses between
# MSLK's kernel (_rowwise_impl) and aiter.
_ROUTED_ROWWISE_OPS = ("f8f8bf16_rowwise_preshuffle", "f8f8f16_rowwise_preshuffle")


@functools.lru_cache(maxsize=None)
def _rowwise_routing(op: str) -> Callable[..., Any]:
    # Imported on first call, like the backends it chooses between.
    return importlib.import_module(f"mslk.gemm.dispatch.{op}").ROUTING


@functools.lru_cache(maxsize=None)
def _rowwise_rocm(module: str, op: str) -> Callable[..., Any]:
    """Set MSLK_DISABLE_FLYDSL_ROWWISE=1 to route plain rowwise ops to CK."""

    def _impl(XQ: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        device_index = XQ.get_device()
        with torch.cuda.device(device_index):
            if module == "fp8_rowwise_gemm" and (
                os.environ.get("MSLK_DISABLE_FLYDSL_ROWWISE", "0") == "1"
                or not torch._utils_internal.justknobs_check(
                    "mslk/flydsl_rowwise:enable_flydsl_rowwise"
                )
            ):
                return getattr(torch.ops.mslk, f"_{op}_ck")(XQ, *args, **kwargs)
            if op in _ROUTED_ROWWISE_OPS:
                return _rowwise_routing(op)(XQ, *args, **kwargs)
            return _rowwise_impl(module, op, device_index)(XQ, *args, **kwargs)

    return _impl


if torch.version.hip is not None:
    # Register Triton implementations for ROCm.  Each import triggers the
    # @torch.library.impl("mslk::...", "CUDA") decoration in the respective
    # module, which overrides the default (non-existent) CUDA impl so that
    # torch.ops.mslk.* dispatches to the Triton kernel on AMD.
    from .triton import (  # noqa: F401
        f8i4bf16_rowwise_gemm as _f8i4bf16_rowwise_gemm,
        fp8_groupwise_gemm,
        fp8_groupwise_grouped_gemm,
        grouped_gemm as _grouped_gemm,
        int4_gemm as _int4_gemm,
        int4_grouped_gemm as _int4_grouped_gemm,
        mx8mx4_gemm,
        mx8mx8_gemm,
    )

    @torch.library.impl("mslk::bf16bf16bf16_grouped_grad", "CUDA")
    def _bf16_grouped_grad_impl(
        X: torch.Tensor,
        W: torch.Tensor,
        M_sizes: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        num_sms: Optional[int] = None,
    ) -> torch.Tensor:
        from mslk.gemm.dispatch.bf16bf16bf16_grouped_grad import ROUTING

        return ROUTING(X, W, M_sizes, out, num_sms)

    # FlyDSL is an opt-in backend: this package deliberately does NOT depend on
    # //mslk/mslk/gemm:flydsl_ops. That dependency drags the FlyDSL wheel into
    # the binary of everything that reaches mslk.gemm transitively (torchao
    # does), and its mere presence is enough to break the process: FlyDSL ships
    # its own MLIR/LLVM 23, so any consumer that gates a module-scope import on
    # `importlib.util.find_spec("flydsl")` -- torchao's
    # prototype/moe_training/kernels/mxfp8/flydsl_utils.py does -- will load it
    # next to Triton's copy, the two interpose, and the process dies on SIGSEGV
    # inside mlirRegisterAllDialects. No `except` can catch that.
    #
    # Targets that want the FlyDSL kernels depend on flydsl_ops themselves; the
    # lazy imports below then resolve, and Triton serves everyone else.
    def _min_flydsl() -> str:
        """The oldest FlyDSL the kernels run on, for error messages."""
        from mslk.flydsl.common import MIN_FLYDSL_VERSION

        return MIN_FLYDSL_VERSION

    @functools.lru_cache(maxsize=8)
    def _flydsl_gemm_module(name: str) -> ModuleType | None:
        """A FlyDSL gemm module by name, or None when it is not opted into.

        Resolved through ``importlib`` rather than a static ``from .flydsl
        import ...``: this package deliberately does not depend on
        ``//mslk/mslk/gemm:flydsl_ops``, so the module is genuinely absent
        unless the caller opted in, and a static import would not resolve.

        An installed FlyDSL older than ``MIN_FLYDSL_VERSION`` counts as absent:
        it imports cleanly and then fails inside kernel compilation, so the op
        has to fall back before it gets that far.
        """
        try:
            from mslk.flydsl.common import is_flydsl_version_at_least

            if not is_flydsl_version_at_least():
                return None
            return importlib.import_module(f"mslk.gemm.flydsl.{name}")
        except ImportError:
            return None

    def _groupwise_grouped_gfx1250(
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        M_sizes: torch.Tensor,
        *,
        b_preshuffled: bool = False,
    ) -> torch.Tensor:
        """Use the existing Triton kernel with the grouped block-scale contract."""
        assert XQ.ndim == 2, f"XQ must be [TotalM, K], got {XQ.shape}"
        assert WQ.ndim == 3, f"WQ must be [G, N, K], got {WQ.shape}"
        assert M_sizes.ndim == 1, f"M_sizes must be [G], got {M_sizes.shape}"
        total_m, k = XQ.shape
        groups, n, weight_k = WQ.shape
        assert weight_k == k, f"K mismatch: XQ K={k}, WQ K={weight_k}"
        assert M_sizes.shape[0] == groups, (
            f"M_sizes length {M_sizes.shape[0]} must equal G={groups}"
        )
        expected_fp8 = (
            torch.float8_e4m3fnuz if supports_float8_fnuz() else torch.float8_e4m3fn
        )
        assert XQ.dtype == expected_fp8, f"XQ must be {expected_fp8}, got {XQ.dtype}"
        assert WQ.dtype == expected_fp8, f"WQ must be {expected_fp8}, got {WQ.dtype}"
        assert M_sizes.dtype == torch.int64, (
            f"M_sizes must be int64, got {M_sizes.dtype}"
        )
        if total_m == 0 or n == 0 or k == 0 or groups == 0:
            return torch.zeros((total_m, n), dtype=torch.bfloat16, device=XQ.device)
        # Keep the original block-scaled API's rejection of partial scale blocks.
        if k % 128:
            raise ValueError(f"scale_block_k=128 must divide K={k}")
        if n % 128:
            raise ValueError(f"scale_block_n=128 must divide N={n}")
        if b_preshuffled:
            # Invert preshuffle_b_mfma's N0,K0,KLane,NLane,KPack layout.
            WQ = (
                WQ.reshape(groups, n // 16, k // 64, 4, 16, 16)
                .permute(0, 1, 4, 2, 3, 5)
                .contiguous()
                .reshape(groups, n, k)
            )
        from .triton.fp8_groupwise_grouped_gemm import matmul_f8f8bf16_groupwise_grouped

        # x_scale remains in quantize_fp8_group's packed per-group block layout.
        return matmul_f8f8bf16_groupwise_grouped(XQ, WQ, x_scale, w_scale, M_sizes)

    if hasattr(torch.ops, "mslk") and hasattr(torch.ops.mslk, "f8f8bf16_groupwise"):
        # Arbitrated the same way as the grouped op below: FlyDSL where it is
        # opted into, Triton otherwise.
        @functools.lru_cache(maxsize=1)
        def _groupwise_impl() -> Callable[..., torch.Tensor]:
            # Both conditions matter: FlyDSL reports itself available on the
            # RDNA parts, where this op's kernels cannot run, so the module is
            # asked whether it can serve this GPU rather than merely imported.
            if gfx_arch_in(("gfx1250",)):
                from .triton.fp8_groupwise_gemm import matmul_f8f8bf16_groupwise

                return matmul_f8f8bf16_groupwise
            mod = _flydsl_gemm_module("fp8_groupwise_gemm")
            if mod is not None and mod.is_supported():
                return mod.matmul_f8f8bf16_groupwise
            from .triton.fp8_groupwise_gemm import matmul_f8f8bf16_groupwise as _impl

            return _impl

        try:

            @torch.library.impl("mslk::f8f8bf16_groupwise", "CUDA")
            def _f8f8bf16_groupwise_rocm(
                XQ: torch.Tensor,
                WQ: torch.Tensor,
                x_scale: torch.Tensor,
                w_scale: torch.Tensor,
            ) -> torch.Tensor:
                return _groupwise_impl()(XQ, WQ, x_scale, w_scale)

        except RuntimeError:
            pass  # already registered (e.g. module imported more than once)

    if hasattr(torch.ops, "mslk") and hasattr(
        torch.ops.mslk, "f8f8bf16_groupwise_grouped"
    ):
        # FlyDSL owns this op wherever it is opted into and Triton is the
        # fallback, but only one CUDA implementation can win, so neither kernel
        # module registers it and the choice is arbitrated here, on first call.
        @functools.lru_cache(maxsize=1)
        def _groupwise_grouped_impl() -> Callable[..., torch.Tensor]:
            mod = _flydsl_gemm_module("fp8_groupwise_grouped_gemm")
            if mod is not None:
                return mod.matmul_f8f8bf16_groupwise_grouped
            from .triton.fp8_groupwise_grouped_gemm import (
                matmul_f8f8bf16_groupwise_grouped as _impl,
            )

            return _impl

        try:

            @torch.library.impl("mslk::f8f8bf16_groupwise_grouped", "CUDA")
            def _f8f8bf16_groupwise_grouped_rocm(
                XQ: torch.Tensor,
                WQ: torch.Tensor,
                x_scale: torch.Tensor,
                w_scale: torch.Tensor,
                M_sizes: torch.Tensor,
            ) -> torch.Tensor:
                if gfx_arch_in(("gfx1250",)):
                    return _groupwise_grouped_gfx1250(XQ, WQ, x_scale, w_scale, M_sizes)
                return _groupwise_grouped_impl()(XQ, WQ, x_scale, w_scale, M_sizes)

        except RuntimeError:
            pass  # already registered (e.g. module imported more than once)

    if hasattr(torch.ops, "mslk") and hasattr(
        torch.ops.mslk, "f8f8bf16_groupwise_grouped_preshuffle"
    ):
        # ROCm-only, and FlyDSL is its only implementation, so there is nothing
        # to arbitrate -- but registering still must not import FlyDSL, hence
        # the same first-call resolution. Calling it without having opted into
        # flydsl_ops raises rather than silently doing something else.
        try:

            @torch.library.impl("mslk::f8f8bf16_groupwise_grouped_preshuffle", "CUDA")
            def _f8f8bf16_groupwise_grouped_preshuffle_rocm(
                XQ: torch.Tensor,
                WQ: torch.Tensor,
                x_scale: torch.Tensor,
                w_scale: torch.Tensor,
                M_sizes: torch.Tensor,
            ) -> torch.Tensor:
                if gfx_arch_in(("gfx1250",)):
                    return _groupwise_grouped_gfx1250(
                        XQ, WQ, x_scale, w_scale, M_sizes, b_preshuffled=True
                    )
                mod = _flydsl_gemm_module("fp8_groupwise_grouped_gemm")
                if mod is None:
                    raise RuntimeError(
                        "mslk::f8f8bf16_groupwise_grouped_preshuffle requires the "
                        f"FlyDSL backend, version {_min_flydsl()} or newer. Add "
                        "//mslk/mslk/gemm:flydsl_ops to your target's deps."
                    )
                return mod.matmul_f8f8bf16_groupwise_grouped_preshuffle(
                    XQ, WQ, x_scale, w_scale, M_sizes
                )

        except RuntimeError:
            pass  # already registered (e.g. module imported more than once)

    if hasattr(torch.ops, "mslk") and hasattr(
        torch.ops.mslk, "bf16bf16bf16_grouped_stacked"
    ):

        @functools.lru_cache(maxsize=None)
        def _bf16bf16bf16_grouped_stacked_impl(
            device_index: int,
        ) -> Callable[..., torch.Tensor]:
            with torch.cuda.device(device_index):
                mod = _flydsl_gemm_module("bf16_grouped_gemm")
                if mod is not None and mod.is_supported():
                    return mod.matmul_bf16bf16bf16_grouped_stacked
            return torch.ops.mslk._bf16bf16bf16_grouped_stacked_ck

        def _bf16bf16bf16_grouped_stacked_rocm(
            X: torch.Tensor,
            W: torch.Tensor,
            M_sizes: torch.Tensor,
            out: Optional[torch.Tensor] = None,
            num_sms: Optional[int] = None,
        ) -> torch.Tensor:
            assert X.ndim == 2, f"X must be [total_M, K], got {X.shape}"
            assert W.ndim == 3, f"W must be [G, N, K], got {W.shape}"
            assert M_sizes.ndim == 1, f"M_sizes must be [G], got {M_sizes.shape}"
            assert X.is_cuda, "X must be a CUDA tensor"
            device = X.device
            assert W.device == device, f"W must be on {device}, got {W.device}"
            assert M_sizes.device == device, (
                f"M_sizes must be on {device}, got {M_sizes.device}"
            )
            total_m, k = X.shape
            groups, n, weight_k = W.shape
            assert weight_k == k, f"K mismatch: X K={k}, W K={weight_k}"
            assert M_sizes.shape[0] == groups, (
                f"M_sizes length {M_sizes.shape[0]} must equal G={groups}"
            )
            assert X.dtype == torch.bfloat16, f"X must be bfloat16, got {X.dtype}"
            assert W.dtype == torch.bfloat16, f"W must be bfloat16, got {W.dtype}"
            assert M_sizes.dtype == torch.int64, (
                f"M_sizes must be int64, got {M_sizes.dtype}"
            )
            assert X.is_contiguous(), "X must be contiguous"
            assert W.is_contiguous(), "W must be contiguous"
            assert M_sizes.is_contiguous(), "M_sizes must be contiguous"
            if out is not None:
                assert out.device == device, (
                    f"out must be on {device}, got {out.device}"
                )
                assert out.dtype == torch.bfloat16, (
                    f"out must be bfloat16, got {out.dtype}"
                )
                assert out.numel() == total_m * n, (
                    f"out must hold {total_m * n} elements, got {out.numel()}"
                )
                assert out.is_contiguous(), "out must be contiguous"
            # Imported on first call, like the backends it chooses between.
            from mslk.gemm.dispatch.bf16bf16bf16_grouped_stacked import (
                ROUTING as _grouped_stacked_routing,
                warn_if_not_autotuned,
            )

            warn_if_not_autotuned()
            with torch.cuda.device(X.get_device()):
                return _grouped_stacked_routing(X, W, M_sizes, out, num_sms)

        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "mslk::bf16bf16bf16_grouped_stacked", "CUDA"
        ):
            torch.library.impl("mslk::bf16bf16bf16_grouped_stacked", "CUDA")(
                _bf16bf16bf16_grouped_stacked_rocm
            )

    # The FP8 rowwise ops, preshuffled and plain, are bound to CK in C++ only
    # under private ``_<op>_ck`` names. Each public op is served by the named
    # FlyDSL module where it is opted into and supports the GPU the inputs are
    # on, and by that CK op otherwise. The plain ops are routed per shape
    # between that choice (the routing's MSLK backend) and aiter; see
    # mslk/gemm/dispatch/fp8_rowwise.py.
    _ROUTED_FP8_ROWWISE_OPS = (
        "f8f8bf16_rowwise",
        "f8f8bf16_rowwise_out",
        "f8f8f16_rowwise",
        "f8f8bf16_rowwise_batched",
    )

    def _rowwise_routed(op: str) -> Callable[..., Any]:
        def _impl(XQ: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            # Imported on first call, like the backends it chooses between.
            from mslk.gemm.dispatch.fp8_rowwise import route

            with torch.cuda.device(XQ.get_device()):
                return route(op, XQ, *args, **kwargs)

        return _impl

    for _module, _ops in (
        (
            "preshuffle_gemm",
            ("f8f8bf16_rowwise_preshuffle", "f8f8f16_rowwise_preshuffle"),
        ),
        (
            "fp8_rowwise_gemm",
            (
                "f8f8bf16_rowwise",
                "f8f8bf16_rowwise_out",
                "f8f8f16_rowwise",
                "f8f8bf16_rowwise_batched",
            ),
        ),
    ):
        for _op in _ops:
            if (
                hasattr(torch.ops, "mslk")
                and hasattr(torch.ops.mslk, f"_{_op}_ck")
                and not torch._C._dispatch_has_kernel_for_dispatch_key(
                    f"mslk::{_op}", "CUDA"
                )
            ):
                torch.library.impl(f"mslk::{_op}", "CUDA")(
                    _rowwise_routed(_op)
                    if _op in _ROUTED_FP8_ROWWISE_OPS
                    else _rowwise_rocm(_module, _op)
                )

    if hasattr(torch.ops, "mslk") and hasattr(torch.ops.mslk, "f8f8bf16_blockwise"):

        @functools.lru_cache(maxsize=1)
        def _blockwise_impl() -> Callable[..., torch.Tensor]:
            mod = _flydsl_gemm_module("fp8_blockwise_gemm")
            if mod is not None and mod.is_supported():
                return mod.matmul_f8f8bf16_blockwise
            from .triton.fp8_gemm import matmul_fp8_block as _impl

            return _impl

        try:

            @torch.library.impl("mslk::f8f8bf16_blockwise", "CUDA")
            def _f8f8bf16_blockwise_rocm(
                XQ: torch.Tensor,
                WQ: torch.Tensor,
                x_scale: torch.Tensor,
                w_scale: torch.Tensor,
                block_m: int = 128,
                block_n: int = 128,
                block_k: int = 128,
            ) -> torch.Tensor:
                return _blockwise_impl()(
                    XQ, WQ, x_scale, w_scale, block_m, block_n, block_k
                )

        except RuntimeError:
            pass  # already registered (e.g. module imported more than once)

        if hasattr(torch.ops.mslk, "f8f8bf16_blockwise_preshuffle"):
            try:

                @torch.library.impl("mslk::f8f8bf16_blockwise_preshuffle", "CUDA")
                def _f8f8bf16_blockwise_preshuffle_rocm(
                    XQ: torch.Tensor,
                    WQ: torch.Tensor,
                    x_scale: torch.Tensor,
                    w_scale: torch.Tensor,
                    block_m: int = 128,
                    block_n: int = 128,
                    block_k: int = 128,
                ) -> torch.Tensor:
                    mod = _flydsl_gemm_module("fp8_blockwise_gemm")
                    if mod is None or not mod.is_supported():
                        raise RuntimeError(
                            "mslk::f8f8bf16_blockwise_preshuffle requires the "
                            f"FlyDSL backend, version {_min_flydsl()} or newer, on "
                            "a gfx942 or gfx950 device and has no Triton "
                            "fallback. Add //mslk/mslk/gemm:flydsl_ops to your "
                            "target's deps."
                        )
                    return mod.matmul_f8f8bf16_blockwise_preshuffle(
                        XQ, WQ, x_scale, w_scale, block_m, block_n, block_k
                    )

            except RuntimeError:
                pass  # already registered (e.g. module imported more than once)

    @functools.lru_cache(maxsize=1)
    def _flydsl_rowwise_grouped_module() -> ModuleType | None:
        """The FlyDSL rowwise grouped module, or None when not opted into.

        Resolved the same way as the groupwise one above, and for the same
        reasons: this package must not depend on
        ``//mslk/mslk/gemm:flydsl_ops``, and an out-of-date FlyDSL is absent.
        """
        try:
            from mslk.flydsl.common import is_flydsl_version_at_least

            if not is_flydsl_version_at_least():
                return None
            return importlib.import_module("mslk.gemm.flydsl.fp8_rowwise_grouped_gemm")
        except ImportError:
            return None

    def _rowwise_grouped_impl(op: str, fn: str) -> Callable[..., torch.Tensor]:
        """Bind one rowwise grouped op to its FlyDSL entry point, lazily.

        gemm_ops.cpp leaves these slots free on ROCm, so FlyDSL is the only
        implementation and there is nothing to arbitrate. Resolution is still
        deferred to the first call so that registering does not import FlyDSL;
        calling without having opted into flydsl_ops raises rather than
        silently doing something else.
        """

        def _impl(*args: object) -> torch.Tensor:
            mod = _flydsl_rowwise_grouped_module()
            if mod is None:
                raise RuntimeError(
                    f"mslk::{op} requires the FlyDSL backend, version "
                    f"{_min_flydsl()} or newer. Add //mslk/mslk/gemm:flydsl_ops "
                    "to your target's deps."
                )
            return getattr(mod, fn)(*args)

        return _impl

    for _op, _fn in (
        ("f8f8bf16_rowwise_grouped_stacked", "matmul_f8f8bf16_rowwise_grouped_stacked"),
        (
            "f8f8bf16_rowwise_grouped_stacked_preshuffle",
            "matmul_f8f8bf16_rowwise_grouped_stacked_preshuffle",
        ),
        ("f8f8bf16_rowwise_grouped_dynamic", "matmul_f8f8bf16_rowwise_grouped_dynamic"),
        (
            "f8f8bf16_rowwise_grouped_dynamic_preshuffle",
            "matmul_f8f8bf16_rowwise_grouped_dynamic_preshuffle",
        ),
        ("f8f8bf16_rowwise_grouped_mm", "matmul_f8f8bf16_rowwise_grouped_mm"),
        (
            "f8f8bf16_rowwise_grouped_mm_preshuffle",
            "matmul_f8f8bf16_rowwise_grouped_mm_preshuffle",
        ),
    ):
        if gfx_arch_in(("gfx1250",)) and _op == "f8f8bf16_rowwise_grouped_mm":
            continue
        if not hasattr(torch.ops.mslk, _op):
            continue  # schema absent, as in a python-only build
        try:
            torch.library.impl(f"mslk::{_op}", "CUDA")(_rowwise_grouped_impl(_op, _fn))
        except RuntimeError:
            pass  # already registered (e.g. module imported more than once)
