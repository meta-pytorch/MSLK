# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The ``MSLK_AUTOTUNE_ENABLE`` switch, shared by every MSLK backend.

Every backend autotunes by default (``MSLK_AUTOTUNE_ENABLE`` unset, empty or
``1``). ``MSLK_AUTOTUNE_ENABLE=0`` turns it off: Triton kernels then run the
first config their pruning keeps, FlyDSL kernels their default config, and the
CUTLASS/CK GEMMs in ``csrc`` the kernel their heuristic picks.
``true``/``yes``/``on`` and ``false``/``no``/``off`` are accepted as well; any
other value is an error rather than being guessed at.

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


def autotune_enabled() -> bool:
    """Whether to autotune: yes unless ``MSLK_AUTOTUNE_ENABLE`` turns it off."""
    value = os.environ.get(AUTOTUNE_ENV, "").strip().lower()
    if not value or value in _ON:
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
        "%s runs a fixed config without autotuning; unset %s for best performance.",
        kernel,
        AUTOTUNE_ENV,
    )
