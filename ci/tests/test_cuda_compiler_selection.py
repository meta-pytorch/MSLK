# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import tempfile
import unittest
from importlib import resources
from pathlib import Path


DRIVER = r"""
source "$TEST_SCRIPT"
env_name=fixture
env_prefix='-n fixture'
BUILD_CUDA_VERSION=13.0.2
conda() {
    local operation="$1"
    shift
    if [[ "$operation" == run ]]; then
        shift 2
        case "$1:${2:-}" in
            printenv:CONDA_PREFIX) printf '%s\n' "$TEST_PREFIX" ;;
            printenv:CXX)
                [[ -n "${TEST_SELECTED_CXX:-}" ]] || return 1
                printf '%s\n' "$TEST_SELECTED_CXX"
                ;;
            printenv:NVCC_PREPEND_FLAGS) cat "$TEST_FLAGS" ;;
            which:*) command -v "$2" ;;
            *) "$@" ;;
        esac
    elif [[ "$operation" == env ]]; then
        local argument
        for argument in "$@"; do
            if [[ "$argument" == NVCC_PREPEND_FLAGS=* ]]; then
                printf '%s' "${argument#*=}" > "$TEST_FLAGS"
            fi
        done
    else
        return 1
    fi
}
if [[ "$TEST_INSTALL" == 1 ]]; then
    test_network_connection() { return 0; }
    conda_cleanup() { return 0; }
    exec_with_retries() { return 0; }
    __set_cuda_symlinks_envvars() { return 0; }
    __print_cuda_info() { echo CUDA_INFO_CALLED; }
    install_cuda fixture 13.0.2
else
    __set_nvcc_prepend_flags
fi
"""


class CudaCompilerSelectionTest(unittest.TestCase):
    def _copy_scripts(self, scripts: Path) -> None:
        scripts.mkdir()
        for name in ("utils_base.bash", "utils_cuda.bash"):
            if __package__:
                content = resources.files(__package__).joinpath(name).read_text()
            else:
                content = (
                    Path(__file__)
                    .resolve()
                    .parents[1]
                    .joinpath("scripts", name)
                    .read_text()
                )
            scripts.joinpath(name).write_text(content)

    def _write_compilers(
        self, root: Path, prefix: Path, compiler: str
    ) -> tuple[Path, Path]:
        bin_dir = prefix / "bin"
        bin_dir.mkdir(parents=True)
        activation = prefix / "etc" / "conda" / "activate.d"
        activation.mkdir(parents=True)
        activation.joinpath("~cuda-nvcc_activate.sh").write_text(
            "export NVCC_PREPEND_FLAGS=-ccbin=CXX\n"
        )
        host_bin = root / "host"
        host_bin.mkdir()
        for name, version in (
            ("gcc", "g++ (Conda) 11.4.0"),
            ("clang", "clang version 16.0.6"),
            ("system-clang", "clang version 23.1.3"),
        ):
            path = root / name
            path.write_text(f"#!/bin/bash\nprintf '%s\\n' '{version}'\n")
            path.chmod(0o755)
        for name in ("cc", "gcc", "c++", "g++"):
            bin_dir.joinpath(name).symlink_to(root / "gcc")
        for name in ("clang", "clang++"):
            host_bin.joinpath(name).symlink_to(root / "system-clang")
            if compiler == "clang":
                bin_dir.joinpath(name).symlink_to(root / "clang")
        return bin_dir, host_bin

    def _exercise(
        self, compiler: str, install: bool = False
    ) -> tuple[subprocess.CompletedProcess[str], str, str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts"
            self._copy_scripts(scripts)
            prefix = root / "conda"
            bin_dir, host_bin = self._write_compilers(root, prefix, compiler)
            flags = root / "flags"
            env = os.environ.copy()
            env.update(
                TEST_SCRIPT=str(scripts / "utils_cuda.bash"),
                TEST_PREFIX=str(prefix),
                TEST_FLAGS=str(flags),
                TEST_INSTALL="1" if install else "0",
                PATH=f"{bin_dir}:{host_bin}:{env['PATH']}",
                TEST_SELECTED_CXX="" if compiler == "unset" else str(root / compiler),
            )
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-c", DRIVER],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            return (
                result,
                bin_dir.joinpath("c++").resolve().name,
                flags.read_text() if flags.exists() else "",
            )

    def test_gcc_is_preserved_when_system_clang_is_available(self) -> None:
        result, compiler, flags = self._exercise("gcc")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(compiler, "gcc")
        self.assertNotIn("-stdlib=libstdc++", flags)

    def test_explicit_clang_is_restored_after_cuda_resets_aliases(self) -> None:
        result, compiler, flags = self._exercise("clang")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(compiler, "clang")
        self.assertIn("-stdlib=libstdc++", flags)
        self.assertIn("-ccbin", flags)

    def test_unset_cxx_uses_current_compiler(self) -> None:
        result, compiler, flags = self._exercise("unset")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(compiler, "gcc")
        self.assertNotIn("-stdlib=libstdc++", flags)

    def test_unusable_selected_compiler_fails(self) -> None:
        result, _, _ = self._exercise("missing-compiler")
        self.assertNotEqual(result.returncode, 0)

    def test_install_cuda_propagates_compiler_failure(self) -> None:
        result, _, _ = self._exercise("missing-compiler", install=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("CUDA_INFO_CALLED", result.stdout)
