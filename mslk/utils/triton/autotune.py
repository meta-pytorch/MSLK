# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""``triton.autotune`` with an opt-in single-config mode for CI.

MSLK's Triton kernels autotune by default. With ``MSLK_TRITON_SINGLE_CONFIG=1``
set before they are imported, each autotuned kernel keeps the configs its own
pruning keeps for a call and then only the first of them: one compile per
tuning key and no benchmarking. Tests still run every kernel, on one valid
config instead of the fastest; use it where compile time matters more than the
chosen config (PR CI), and keep full tuning elsewhere.
"""

import os
from typing import Any, Callable, Dict, List, Optional

import triton

SINGLE_CONFIG_ENV = "MSLK_TRITON_SINGLE_CONFIG"


def single_config_mode() -> bool:
    """True when every autotuned kernel uses one config, without tuning."""
    return os.environ.get(SINGLE_CONFIG_ENV, "0") == "1"


def autotune(
    configs: List[triton.Config],
    key: List[str],
    prune_configs_by: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Callable[..., Any]:
    """``triton.autotune``; in single-config mode the configs that the
    kernel's ``early_config_prune`` (if any) keeps are cut to the first."""
    if single_config_mode():
        prune = dict(prune_configs_by or {})
        early = prune.get("early_config_prune")

        def first_config(
            configs: List[triton.Config], named_args: Dict[str, Any], **call: Any
        ) -> List[triton.Config]:
            kept = early(configs, named_args, **call) if early else configs
            return list(kept)[:1]

        prune["early_config_prune"] = first_config
        prune_configs_by = prune
    return triton.autotune(
        configs=configs, key=key, prune_configs_by=prune_configs_by, **kwargs
    )
