# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from typing import Optional
from unittest import mock

import triton
import triton.language as tl
from mslk.utils.autotune import AUTOTUNE_ENV, log_not_autotuned
from mslk.utils.triton import autotune as at


@triton.jit
def _kernel(x_ptr, BLOCK: tl.constexpr) -> None:
    pass


CONFIGS = [triton.Config({"BLOCK": b}) for b in (16, 32, 64, 128)]


def _drop_small(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["BLOCK"] >= 64]


def _pruned(env: Optional[str], prune=None):
    tuner = at.autotune(configs=CONFIGS, key=[], prune_configs_by=prune)(_kernel)
    with mock.patch.dict(os.environ):
        os.environ.pop(AUTOTUNE_ENV, None)
        if env is not None:
            os.environ[AUTOTUNE_ENV] = env
        return tuner.early_config_prune(tuner.configs, {})


class AutotuneTest(unittest.TestCase):
    def test_tunes_by_default(self) -> None:
        for env in (None, "", "1"):
            self.assertEqual(_pruned(env), CONFIGS)
            prune = {"early_config_prune": _drop_small}
            self.assertEqual(_pruned(env, prune), CONFIGS[2:])

    def test_disabled_keeps_the_first_config(self) -> None:
        self.assertEqual(_pruned("0"), CONFIGS[:1])

    def test_disabled_applies_the_kernels_pruning_first(self) -> None:
        # Shape constraints still hold: the first config the kernel's own
        # pruning keeps, not the first config overall.
        prune = {"early_config_prune": _drop_small}
        self.assertEqual(_pruned("0", prune), CONFIGS[2:3])

    def test_reads_the_switch_when_pruning(self) -> None:
        # The variable can be changed after the kernel is decorated.
        tuner = at.autotune(configs=CONFIGS, key=[])(_kernel)
        with mock.patch.dict(os.environ, {AUTOTUNE_ENV: "0"}):
            self.assertEqual(tuner.early_config_prune(tuner.configs, {}), CONFIGS[:1])
        with mock.patch.dict(os.environ, {AUTOTUNE_ENV: "1"}):
            self.assertEqual(tuner.early_config_prune(tuner.configs, {}), CONFIGS)

    def test_disabled_says_how_to_enable_once(self) -> None:
        log_not_autotuned.cache_clear()
        with self.assertLogs("mslk.utils.autotune", level="DEBUG") as logs:
            _pruned("0")
            _pruned("0")
        self.assertEqual(len(logs.output), 1)
        self.assertIn(f"{AUTOTUNE_ENV}=1", logs.output[0])


if __name__ == "__main__":
    unittest.main()
