# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from typing import Optional
from unittest import mock

import torch
import triton
import triton.language as tl
from mslk.utils.autotune import AUTOTUNE_ENV, log_not_autotuned
from mslk.utils.triton import autotune as at


@triton.jit
def _kernel(x_ptr, BLOCK: tl.constexpr) -> None:
    pass


CONFIGS = [triton.Config({"BLOCK": b}) for b in (16, 32, 64)]


def _drop_small(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["BLOCK"] >= 32]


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
            self.assertEqual(_pruned(env, prune), CONFIGS[1:])

    def test_disabled_keeps_the_first_config(self) -> None:
        self.assertEqual(_pruned("0"), CONFIGS[:1])

    def test_disabled_applies_the_kernels_pruning_first(self) -> None:
        # Shape constraints still hold: the first config the kernel's own
        # pruning keeps, not the first config overall.
        prune = {"early_config_prune": _drop_small}
        self.assertEqual(_pruned("0", prune), CONFIGS[1:2])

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
        self.assertIn(AUTOTUNE_ENV, logs.output[0])


@triton.jit
def _add_one(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x_ptr + offsets, offsets < n, other=0)
    tl.store(out_ptr + offsets, values + 1, offsets < n)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA or ROCm GPU")
class AutotuneGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        self.saved_env = os.environ.get(AUTOTUNE_ENV)
        self.addCleanup(self.restore_env)
        self.tuner = at.autotune(
            configs=[triton.Config({"BLOCK": b}) for b in (16, 32, 64)],
            key=["n"],
            prune_configs_by={"early_config_prune": _drop_small},
        )(_add_one)

    def restore_env(self) -> None:
        if self.saved_env is None:
            os.environ.pop(AUTOTUNE_ENV, None)
        else:
            os.environ[AUTOTUNE_ENV] = self.saved_env

    def launch(self, x, out) -> None:
        self.tuner[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK"]),)](
            x, out, x.numel()
        )

    def test_disabled_pruning_and_graph_replay(self) -> None:
        os.environ[AUTOTUNE_ENV] = "0"
        x = torch.arange(97, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        with mock.patch.object(
            self.tuner, "_bench", side_effect=AssertionError("benchmark forbidden")
        ):
            self.launch(x, out)
            torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
            self.assertEqual(self.tuner.best_config.kwargs["BLOCK"], 32)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.launch(x, out)
            x.fill_(7)
            out.fill_(-99)
            graph.replay()
            torch.testing.assert_close(out, torch.full_like(out, 8), rtol=0, atol=0)

    def test_new_key_reads_enabled_switch_and_old_key_stays_cached(self) -> None:
        x = torch.arange(97, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        os.environ[AUTOTUNE_ENV] = "0"
        with mock.patch.object(
            self.tuner, "_bench", side_effect=AssertionError("benchmark forbidden")
        ):
            self.launch(x, out)
        torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
        self.assertEqual(self.tuner.best_config.kwargs["BLOCK"], 32)
        os.environ[AUTOTUNE_ENV] = "1"
        new_x = torch.arange(131, device="cuda", dtype=torch.float32)
        new_out = torch.empty_like(new_x)
        with mock.patch.object(self.tuner, "_bench", wraps=self.tuner._bench) as bench:
            self.launch(new_x, new_out)
            self.assertGreater(bench.call_count, 0)
            torch.testing.assert_close(new_out, new_x + 1, rtol=0, atol=0)
            bench.reset_mock()
            self.launch(x, out)
            bench.assert_not_called()
            torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
