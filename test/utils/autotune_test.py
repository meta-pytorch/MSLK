# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import unittest
from unittest import mock

from mslk.flydsl.autotune import tunable
from mslk.utils.autotune import autotune_enabled, AUTOTUNE_ENV


class AutotuneTest(unittest.TestCase):
    def setUp(self) -> None:
        self.saved_env = os.environ.get(AUTOTUNE_ENV)
        self.addCleanup(self.restore_env)

    def restore_env(self) -> None:
        self.set_env(self.saved_env)

    def set_env(self, value: str | None) -> None:
        if value is None:
            os.environ.pop(AUTOTUNE_ENV, None)
        else:
            os.environ[AUTOTUNE_ENV] = value

    def test_backend_defaults(self) -> None:
        for value in (None, "", " ", "\t\n\r\v\f"):
            with self.subTest(value=value):
                self.set_env(value)
                self.assertFalse(autotune_enabled())
                self.assertFalse(autotune_enabled(default=False))
                self.assertTrue(autotune_enabled(default=True))

    def test_explicit_values_override_both_defaults(self) -> None:
        for expected, values in (
            (True, ("1", "true", "yes", "on")),
            (False, ("0", "false", "no", "off")),
        ):
            for value in values:
                for spelling in (value, value.upper(), f" \t{value.title()}\n "):
                    with self.subTest(value=spelling):
                        self.set_env(spelling)
                        for default in (False, True):
                            self.assertEqual(
                                autotune_enabled(default=default), expected
                            )

    def test_invalid_values(self) -> None:
        for value in ("2", "-1", "enabled", "true false", "1.0"):
            with self.subTest(value=value):
                self.set_env(value)
                for default in (False, True):
                    with self.assertRaisesRegex(ValueError, AUTOTUNE_ENV):
                        autotune_enabled(default=default)

    def test_rereads_environment(self) -> None:
        for value, expected in (("1", True), ("0", False), ("yes", True)):
            self.set_env(value)
            self.assertEqual(autotune_enabled(), expected)
        self.set_env(None)
        self.assertFalse(autotune_enabled())

    def test_flydsl_fixed_path_does_not_import_tuner(self) -> None:
        sentinel = object()
        selected_tiles = []

        @tunable(
            configs=({"tile": 16}, {"tile": 32}),
            default={"tile": 32},
            key=["n"],
        )
        def launch(out, n, *, tile):
            selected_tiles.append(tile)
            return out

        with mock.patch.dict(sys.modules, {"flydsl.autotune": None}):
            for value in (None, "", " \t", "0", "false", "off"):
                with self.subTest(value=value):
                    self.set_env(value)
                    self.assertIs(launch(sentinel, 97), sentinel)
                    self.assertEqual(selected_tiles[-1], 32)
