# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

gpu_unavailable = (
    not torch.cuda.is_available(),
    "CUDA is not available or no GPUs detected",
)


@unittest.skipIf(*gpu_unavailable)
@unittest.skipIf(torch.version.hip is None, "Native FlyDSL reduction requires HIP")
class NativeDecodeReductionTest(unittest.TestCase):
    def setUp(self) -> None:
        from mslk.flydsl.common import require_flydsl

        require_flydsl()

    def test_wave_geometry(self) -> None:
        from flydsl.runtime.device import get_rocm_arch, get_warp_size
        from mslk.flydsl.kernels.common.kernels_common import (
            get_warp_size as mslk_warp_size,
        )

        arch = get_rocm_arch()
        self.assertEqual(mslk_warp_size(arch), get_warp_size(arch), arch)

    def _check(
        self,
        parts: int,
        head: int = 64,
        dtype: torch.dtype = torch.float32,
        inactive: bool = False,
    ) -> None:
        from mslk.attention.flydsl.decode.pa_decode_reduce import pa_decode_reduce

        # Fixed seed; positive partition sums and bounded logits avoid overflow.
        generator = torch.Generator(device="cuda").manual_seed(173)
        shape = (2, 1, parts, 2)
        pm = torch.randn(shape, generator=generator, device="cuda", dtype=torch.float32)
        ps = (
            torch.rand(shape, generator=generator, device="cuda", dtype=torch.float32)
            + 0.5
        )
        po = torch.randn(
            (*shape, head), generator=generator, device="cuda", dtype=torch.float32
        )
        if inactive:
            pm.fill_(-float("inf"))
            ps.zero_()
            po.zero_()
        maximum = pm.amax(dim=2, keepdim=True)
        maximum = torch.where(torch.isneginf(maximum), -3e38, maximum)
        weights = torch.exp(pm - maximum)
        denominator = (weights * ps).sum(dim=2)
        denominator = torch.where(denominator > 0, denominator, 1)
        expected = (po * weights.unsqueeze(-1)).sum(dim=2) / denominator.unsqueeze(-1)
        output = torch.full((2, 1, 2, head), float("nan"), device="cuda", dtype=dtype)
        pa_decode_reduce(po, pm, ps, output)
        torch.cuda.synchronize()
        tolerance = {torch.float32: 2e-5, torch.float16: 2e-3, torch.bfloat16: 2e-2}[
            dtype
        ]
        torch.testing.assert_close(
            output, expected.to(dtype), atol=tolerance, rtol=tolerance
        )

    def test_fast_partitions(self) -> None:
        for parts in (1, 2, 4, 32):
            with self.subTest(parts=parts):
                self._check(parts)

    def test_wave_boundary(self) -> None:
        for parts in (33, 64):
            with self.subTest(parts=parts):
                self._check(parts)

    def test_slow_partitions(self) -> None:
        for parts in (65, 128, 256):
            with self.subTest(parts=parts):
                self._check(parts)

    def test_output_dtypes_and_head_sizes(self) -> None:
        for head in (128, 256):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(head=head, dtype=dtype):
                    self._check(8, head, dtype)

    def test_all_inactive_partitions(self) -> None:
        self._check(33, inactive=True)


if __name__ == "__main__":
    unittest.main()
