# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Importing MSLK, including its aiter backends, must not import aiter.

This test owns its own target so that nothing else in the process can import
aiter first and mask a regression.
"""

import importlib
import sys
import unittest


class LazyAiterImportTest(unittest.TestCase):
    def test_importing_mslk_does_not_import_aiter(self) -> None:
        self.assertNotIn("aiter", sys.modules, "aiter imported before the test ran")

        for module in (
            "mslk.gemm",
            "mslk.aiter.common",
            "mslk.aiter.routing",
            "mslk.gemm.aiter.f4f4bf16",
            "mslk.gemm.dispatch.f4f4bf16",
            "mslk.gemm.aiter.f8f8bf16_rowwise_preshuffle",
            "mslk.gemm.dispatch.f8f8bf16_rowwise_preshuffle",
            "mslk.gemm.aiter.f8f8f16_rowwise_preshuffle",
            "mslk.gemm.dispatch.f8f8f16_rowwise_preshuffle",
            "mslk.attention.aiter.paged_attention_decode_fp8",
            "mslk.attention.dispatch.paged_attention_decode_fp8",
            "mslk.attention.flydsl.decode.pa_decode_fp8_dispatch",
            "mslk.quantize",
            "mslk.quantize.triton.fp8_quantize",
            "mslk.quantize.aiter.quantize_fp8_tensor",
            "mslk.quantize.dispatch.quantize_fp8_tensor",
            "mslk.attention.fmha",
            "mslk.attention.aiter.fmha",
            "mslk.attention.dispatch.fmha",
            "mslk.gemm.aiter.fp8_rowwise",
            "mslk.gemm.dispatch.fp8_rowwise",
            "mslk.gemm.aiter.bf16bf16bf16_grouped_stacked",
            "mslk.gemm.dispatch.bf16bf16bf16_grouped_stacked",
            "mslk.gemm.aiter.bf16bf16bf16_grouped_grad",
            "mslk.gemm.dispatch.bf16bf16bf16_grouped_grad",
        ):
            imported = importlib.import_module(module)
            if module == "mslk.attention.dispatch.paged_attention_decode_fp8":
                self.assertTrue(imported.ROUTING.table.rows)

        for op in ("f8f8bf16_rowwise_preshuffle", "f8f8f16_rowwise_preshuffle"):
            routing = importlib.import_module(f"mslk.gemm.dispatch.{op}").ROUTING
            self.assertTrue(routing.table.rows)

        routing = importlib.import_module(
            "mslk.quantize.dispatch.quantize_fp8_tensor"
        ).ROUTING
        self.assertTrue(routing.table.rows)
        self.assertNotIn("aiter", sys.modules)


if __name__ == "__main__":
    unittest.main()
