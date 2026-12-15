# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The ``MSLK_AUTOTUNE_ENABLE`` switch, shared by every MSLK backend.

Unset or blank values preserve each backend's default: Triton autotunes,
while FlyDSL and CUTLASS/CK GEMMs use their fixed or heuristic config.
``1``/``true``/``yes``/``on`` enable tuning and
``0``/``false``/``no``/``off`` disable it. Other values are errors.

The C++ GEMMs read the variable the same way (``mslk::autotune_enabled`` in
``include/mslk/utils/tuning_cache.cuh``).
"""

import functools
import logging
import os

logger: logging.Logger = logging.getLogger(__name__)

AUTOTUNE_ENV = "MSLK_AUTOTUNE_ENABLE"

_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


def autotune_enabled(*, default: bool = False) -> bool:
    """Read the switch, preserving the caller's default when unset or blank."""
    value = os.environ.get(AUTOTUNE_ENV, "").strip().lower()
    if not value:
        return default
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ValueError(
        f"{AUTOTUNE_ENV}={os.environ[AUTOTUNE_ENV]!r}: set it to 1 to autotune "
        "or 0 not to"
    )


@functools.cache
def log_not_autotuned(kernel: str) -> None:
    """Note once per kernel, at debug level, that it runs a fixed config."""
    logger.debug(
        "%s runs a fixed config without autotuning; set %s=1 for best performance.",
        kernel,
        AUTOTUNE_ENV,
    )
