# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from mslk.flydsl.common import require_flydsl

try:
    # Load Triton before any kernel module here loads FlyDSL, and with it the
    # ROCm SDK's LLVM: under TheRock, Triton crashes when it loads after that
    # LLVM, as it does whenever ``torch._dynamo`` (e.g. ``mslk.attention.fmha``)
    # is first imported after a FlyDSL kernel has compiled.
    import triton  # noqa: F401
except ImportError:
    pass

__all__ = ["flydsl_flash_attn_func"]


def flydsl_flash_attn_func(*args: Any, **kwargs: Any) -> Any:
    """Run the bundled FlyDSL flash-attention forward kernel."""
    require_flydsl()
    from .flash_attn_interface import flydsl_flash_attn_func as _impl

    return _impl(*args, **kwargs)
