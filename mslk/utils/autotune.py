# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The ``MSLK_AUTOTUNE_ENABLE`` switch, shared by every MSLK backend.

``MSLK_AUTOTUNE_ENABLE=1`` turns autotuning on and ``MSLK_AUTOTUNE_ENABLE=0``
turns it off. Unset (or empty), each backend keeps its own default: Triton
kernels autotune, while FlyDSL and the CUTLASS/CK GEMMs in ``csrc`` use a fixed
config. ``true``/``yes``/``on`` and ``false``/``no``/``off`` are accepted as
well; any other value is an error rather than being guessed at.

The C++ GEMMs read the variable the same way (``mslk::autotune_enabled`` in
``include/mslk/utils/tuning_cache.cuh``).
"""

import functools
import logging
import os
from typing import Optional

logger: logging.Logger = logging.getLogger(__name__)

AUTOTUNE_ENV = "MSLK_AUTOTUNE_ENABLE"

_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


def autotune_setting() -> Optional[bool]:
    """True or False when ``MSLK_AUTOTUNE_ENABLE`` turns autotuning on or off,
    None when it is unset or empty."""
    value = os.environ.get(AUTOTUNE_ENV, "").strip().lower()
    if not value:
        return None
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ValueError(
        f"{AUTOTUNE_ENV}={os.environ[AUTOTUNE_ENV]!r}: set it to 1 to autotune "
        "or 0 not to"
    )


def autotune_enabled(default: bool) -> bool:
    """Whether to autotune, for a backend that autotunes by ``default`` when
    ``MSLK_AUTOTUNE_ENABLE`` is unset."""
    setting = autotune_setting()
    return default if setting is None else setting


@functools.cache
def log_not_autotuned(kernel: str) -> None:
    """Note once per kernel, at debug level, that it runs a fixed config."""
    logger.debug(
        "%s runs a fixed config without autotuning; set %s=1 for best performance.",
        kernel,
        AUTOTUNE_ENV,
    )
