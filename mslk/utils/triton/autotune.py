# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""``triton.autotune`` that can be switched off with ``MSLK_AUTOTUNE_ENABLE=0``.

MSLK's Triton kernels autotune by default (``MSLK_AUTOTUNE_ENABLE`` unset or
``1``). With ``MSLK_AUTOTUNE_ENABLE=0``, each autotuned kernel keeps the configs
its own pruning keeps for a call and then only the first of them: one compile
per tuning key and no benchmarking. Tests still run every kernel, on one valid
config instead of the fastest; use it where compile time matters more than the
chosen config (PR CI). The variable is read when a kernel first sees a tuning
key, so it can be changed after the kernels are imported.
"""

from typing import Any, Callable, Dict, List, Optional

import triton
from mslk.utils.autotune import autotune_enabled, log_not_autotuned


def autotune(
    configs: List[triton.Config],
    key: List[str],
    prune_configs_by: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Callable[..., Any]:
    """``triton.autotune``; with autotuning switched off, the configs that the
    kernel's ``early_config_prune`` (if any) keeps are cut to the first."""
    prune = dict(prune_configs_by or {})
    early = prune.get("early_config_prune")

    def decorate(fn: Any) -> Any:
        # triton.heuristics and other wrappers keep the kernel in ``fn``.
        inner = fn
        while not hasattr(inner, "__name__") and hasattr(inner, "fn"):
            inner = inner.fn
        name = getattr(inner, "__name__", repr(fn))

        def prune_configs(
            configs: List[triton.Config], named_args: Dict[str, Any], **call: Any
        ) -> List[triton.Config]:
            kept = list(early(configs, named_args, **call) if early else configs)
            if autotune_enabled(default=True):
                return kept
            log_not_autotuned(name)
            return kept[:1]

        return triton.autotune(
            configs=configs,
            key=key,
            prune_configs_by={**prune, "early_config_prune": prune_configs},
            **kwargs,
        )(fn)

    return decorate
