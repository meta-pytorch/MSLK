# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host contracts of grouped aiter routing; no GPU or aiter import required."""

import types
import unittest
from unittest import mock

import torch
from mslk.gemm.aiter import (
    bf16bf16bf16_grouped_grad as grad_backend,
    bf16bf16bf16_grouped_stacked as stacked_backend,
)
from mslk.gemm.dispatch import (
    bf16bf16bf16_grouped_grad as grad_dispatch,
    bf16bf16bf16_grouped_stacked as stacked_dispatch,
)


class GroupedAiterContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.x = torch.empty((5, 8), dtype=torch.bfloat16)
        self.w = torch.empty((2, 8, 3), dtype=torch.bfloat16).transpose(1, 2)
        self.sizes = torch.tensor([0, 5], dtype=torch.int64)
        self.out = torch.empty(15, dtype=torch.bfloat16)

    def test_grad_accepts_expected_layout(self) -> None:
        self.assertTrue(
            grad_dispatch._aiter_accepts(self.x, self.w, self.sizes, self.out)
        )

    def test_grad_rejects_square_weight(self) -> None:
        w = torch.empty((2, 8, 8), dtype=torch.bfloat16).transpose(1, 2)
        self.assertFalse(grad_dispatch._aiter_accepts(self.x, w, self.sizes))

    def test_grad_rejects_fp16(self) -> None:
        self.assertFalse(
            grad_dispatch._aiter_accepts(self.x.half(), self.w.half(), self.sizes)
        )

    def test_grad_rejects_empty_input(self) -> None:
        self.assertFalse(grad_dispatch._aiter_accepts(self.x[:0], self.w, self.sizes))

    def test_grad_rejects_row_major_weight(self) -> None:
        self.assertFalse(
            grad_dispatch._aiter_accepts(self.x, self.w.contiguous(), self.sizes)
        )

    def test_grad_checks_exact_strides_of_size_one_dimensions(self) -> None:
        w = torch.empty((2, 1, 8), dtype=torch.bfloat16)
        self.assertTrue(w.is_contiguous())
        self.assertFalse(grad_dispatch._aiter_accepts(self.x, w, self.sizes))

    def test_grad_rejects_noncontiguous_activation(self) -> None:
        x = torch.empty((5, 16), dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(grad_dispatch._aiter_accepts(x, self.w, self.sizes))

    def test_grad_rejects_wrong_group_count(self) -> None:
        self.assertFalse(grad_dispatch._aiter_accepts(self.x, self.w, self.sizes[:1]))

    def test_grad_rejects_group_count_dtype(self) -> None:
        self.assertFalse(grad_dispatch._aiter_accepts(self.x, self.w, self.sizes.int()))

    def test_grad_rejects_group_count_device(self) -> None:
        self.assertFalse(
            grad_dispatch._aiter_accepts(self.x, self.w, self.sizes.to("meta"))
        )

    def test_grad_rejects_weight_device(self) -> None:
        self.assertFalse(
            grad_dispatch._aiter_accepts(self.x, self.w.to("meta"), self.sizes)
        )

    def test_grad_rejects_output_device(self) -> None:
        self.assertFalse(
            grad_dispatch._aiter_accepts(
                self.x, self.w, self.sizes, self.out.to("meta")
            )
        )

    def test_grad_rejects_output_dtype_and_size(self) -> None:
        for out in (
            self.out.float(),
            self.out[:14],
            torch.empty((3, 5), dtype=torch.bfloat16).T,
        ):
            with self.subTest(shape=out.shape, dtype=out.dtype):
                self.assertFalse(
                    grad_dispatch._aiter_accepts(self.x, self.w, self.sizes, out)
                )

    def test_rejected_grad_uses_mslk_even_when_aiter_was_selected(self) -> None:
        fallback = mock.Mock(return_value="fallback")
        accelerated = mock.Mock()
        with (
            mock.patch("mslk.aiter.routing.choose_backend", return_value="aiter"),
            mock.patch.dict(
                grad_dispatch.ROUTING.backends, {"mslk": fallback, "aiter": accelerated}
            ),
        ):
            result = grad_dispatch.ROUTING(
                self.x, self.w, self.sizes, self.out.to("meta")
            )
        self.assertEqual(result, "fallback")
        fallback.assert_called_once()
        accelerated.assert_not_called()

    def test_stacked_checks_exact_strides_of_size_one_dimensions(self) -> None:
        x = torch.empty((1, 8), dtype=torch.bfloat16).as_strided((1, 8), (16, 1))
        w = torch.empty((2, 3, 8), dtype=torch.bfloat16)
        self.assertTrue(x.is_contiguous())
        self.assertFalse(stacked_dispatch._aiter_accepts(x, w, self.sizes))

    def _check_wrapper(self, module, function, weight, rhs) -> None:
        calls = []

        def gmm(*args, **kwargs):
            calls.append((args, kwargs))
            return kwargs["existing_out"]

        with mock.patch.object(
            module, "import_aiter_module", return_value=types.SimpleNamespace(gmm=gmm)
        ):
            actual = function(self.x, weight, self.sizes, self.out, 7)
        args, kwargs = calls[0]
        self.assertIs(args[0], self.x)
        self.assertIs(args[2], self.sizes)
        self.assertEqual(args[1].shape, rhs.shape)
        self.assertEqual(args[1].stride(), rhs.stride())
        self.assertEqual(args[1].data_ptr(), rhs.data_ptr())
        self.assertEqual(kwargs["grid_dim"], 7)
        self.assertEqual(kwargs["preferred_element_type"], torch.bfloat16)
        self.assertEqual(actual.shape, (5, 3))
        self.assertEqual(actual.data_ptr(), self.out.data_ptr())

    def test_grad_wrapper_preserves_views_output_and_grid(self) -> None:
        self._check_wrapper(
            grad_backend,
            grad_backend.bf16bf16bf16_grouped_grad,
            self.w,
            self.w.transpose(1, 2),
        )

    def test_stacked_wrapper_preserves_views_output_and_grid(self) -> None:
        w = self.w.contiguous()
        self._check_wrapper(
            stacked_backend,
            stacked_backend.bf16bf16bf16_grouped_stacked,
            w,
            w.transpose(1, 2),
        )
