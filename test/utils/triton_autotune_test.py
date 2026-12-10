# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest import mock

import triton
import triton.language as tl
from mslk.utils.triton import autotune as at


@triton.jit
def _kernel(x_ptr, BLOCK: tl.constexpr) -> None:
    pass


CONFIGS = [triton.Config({"BLOCK": b}) for b in (16, 32, 64, 128)]


def _drop_small(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["BLOCK"] >= 64]


def _pruned(single: bool, prune=None):
    with mock.patch.dict("os.environ", {at.SINGLE_CONFIG_ENV: "1" if single else "0"}):
        tuner = at.autotune(configs=CONFIGS, key=[], prune_configs_by=prune)(_kernel)
    if tuner.early_config_prune is None:
        return tuner.configs
    return tuner.early_config_prune(tuner.configs, {})


class AutotuneTest(unittest.TestCase):
    def test_tunes_by_default(self) -> None:
        self.assertEqual(_pruned(False), CONFIGS)
        prune = {"early_config_prune": _drop_small}
        self.assertEqual(_pruned(False, prune), CONFIGS[2:])

    def test_single_config_keeps_the_first_config(self) -> None:
        self.assertEqual(_pruned(True), CONFIGS[:1])

    def test_single_config_applies_the_kernels_pruning_first(self) -> None:
        # Shape constraints still hold: the first config the kernel's own
        # pruning keeps, not the first config overall.
        prune = {"early_config_prune": _drop_small}
        self.assertEqual(_pruned(True, prune), CONFIGS[2:3])


if __name__ == "__main__":
    unittest.main()
