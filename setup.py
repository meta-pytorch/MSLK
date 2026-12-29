# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# @licenselint-loose-mode

import argparse
import logging
import os
import pprint
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from datetime import date
from typing import List, Optional

import setuptools
from setuptools.command.install import install as PipInstall

_PYTHON_ONLY = os.environ.get("MSLK_PYTHON_ONLY", "0") == "1"


def _read_pin(path: str) -> str:
    """A version pin file's contents with all whitespace removed, exactly as CI
    reads it (``tr -d '[:space:]'``), so that both always agree on the pin."""
    with open(path, encoding="utf-8") as f:
        version = "".join(f.read().split())
    if not version:
        raise ValueError(f"{path} holds no version")
    return version


# Single source of truth for the FlyDSL pin, shared with CI.
_FLYDSL_VERSION_FILE = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "ci", "flydsl_version.txt"
)


def _flydsl_version() -> str:
    return _read_pin(_FLYDSL_VERSION_FILE)


# The one aiter build MSLK is tested against, shared with CI. It lives inside
# the package because the runtime reads it too.
_AITER_VERSION_FILE = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "mslk", "aiter", "aiter_version.txt"
)


def _aiter_version() -> str:
    return _read_pin(_AITER_VERSION_FILE)


if _PYTHON_ONLY:
    _setup_fn = setuptools.setup
else:
    import setuptools_git_versioning as gitversion
    import torch
    from skbuild import setup as _setup_fn
    from tabulate import tabulate

logging.basicConfig(level=logging.INFO)


def _detect_build_variant() -> str:
    """Auto-detect the build variant (cpu/cuda/rocm).

    Uses CU_VERSION when set (the CI signal), otherwise introspects the
    installed PyTorch. Torch is imported lazily so this also works in
    python-only source installs, where torch is present in the environment
    but not imported at module load; it degrades to cpu when torch is absent.
    """
    cu_version = os.environ.get("CU_VERSION", "")
    if cu_version.startswith("rocm"):
        return "rocm"
    if cu_version.startswith("cu"):
        return "cuda"
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.version.hip is not None:
        return "rocm"
    if torch.version.cuda is not None:
        return "cuda"
    return "cpu"


# Conservative host-RAM budget per parallel NVCC job, in GiB.
_BUILD_GB_PER_NVCC_JOB = 4
# Absolute cap on default build parallelism: beyond this, extra jobs add
# little for these huge translation units while risking OOM.
_BUILD_MAX_PARALLEL_JOBS = 16


def _available_memory_gb() -> Optional[float]:
    """Best-effort host available memory in GiB, or None if unknown."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _default_build_parallel_jobs() -> int:
    """Default ninja parallelism, bounded by CPU count and host memory."""
    jobs = (os.cpu_count() or 4) // 2
    mem_gb = _available_memory_gb()
    if mem_gb is not None:
        jobs = min(jobs, int(mem_gb // _BUILD_GB_PER_NVCC_JOB))
    return max(1, min(jobs, _BUILD_MAX_PARALLEL_JOBS))


def _build_parallel_level(jobs: Optional[int] = None) -> str:
    """Resolve CMAKE_BUILD_PARALLEL_LEVEL honoring explicit overrides first.

    Precedence: `setup.py -j N` > CMAKE_BUILD_PARALLEL_LEVEL > MAX_JOBS
    (PyTorch convention) > BUILD_PARALLELISM (MSLK CI scripts) > memory-aware
    default.
    """
    if jobs is not None:
        return str(jobs)
    for var in ("CMAKE_BUILD_PARALLEL_LEVEL", "MAX_JOBS", "BUILD_PARALLELISM"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return str(_default_build_parallel_jobs())


@dataclass(frozen=True)
class MSLKBuild:
    args: argparse.Namespace
    other_args: List[str]

    """MSLK Package Build Configuration"""

    @classmethod
    def from_args(cls, argv: List[str]):
        parser = argparse.ArgumentParser(description="MSLK Build Setup")
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="Print verbose logs during the build.",
        )
        parser.add_argument(
            "--debug",
            type=str,
            choices=["0", "1", "2"],
            default="0",
            help="Enable DEBUG features in compilation such as PyTorch device-side assertions.",
        )
        parser.add_argument(
            "--dryrun",
            action="store_true",
            help="Print build information only.",
        )
        parser.add_argument(
            "--build-target",
            type=str,
            choices=["default"],
            default="default",
            help="The MSLK build target to build.",
        )
        parser.add_argument(
            "--build-variant",
            type=str,
            choices=["cpu", "cuda", "rocm"],
            default=_detect_build_variant(),
            help="The MSLK build variant to build.",
        )
        parser.add_argument(
            "--package_channel",
            type=str,
            default="nightly",
            choices=["nightly", "test", "release"],
            help="The target package release channel that the output wheel is intended for.",
        )
        parser.add_argument(
            "--nvml_lib_path",
            type=str,
            default=None,
            help="Certain build targets require NVML (libnvidia-ml.so). If you installed"
            " this in a custom location (through cudatoolkit-dev), provide the path here.",
        )
        parser.add_argument(
            "--nccl_lib_path",
            type=str,
            default=None,
            help="NCCL (libnccl.so.2) filepath. This is required for building certain targets.",
        )
        parser.add_argument(
            "--build_fb_code",
            action="store_true",
            help="Build FB-only operators.",
        )
        parser.add_argument(
            "-j",
            dest="jobs",
            type=int,
            default=None,
            help="Number of parallel build jobs (sets CMAKE_BUILD_PARALLEL_LEVEL).",
        )
        parser.add_argument(
            "--cxxprefix",
            type=str,
            default=None,
            help="Explicit compiler path.",
        )

        setup_py_args, other_args = parser.parse_known_args(argv)

        # Allow env var to enable FB code build (useful when build system
        # cannot pass CLI flags, e.g. uv / pip with no-build-isolation).
        if os.environ.get("MSLK_BUILD_FB_CODE", "0") == "1":
            setup_py_args.build_fb_code = True

        print(f"[SETUP.PY] Parsed setup.py arguments: {setup_py_args}")
        print(f"[SETUP.PY] Other arguments: {other_args}")
        return MSLKBuild(setup_py_args, other_args)

    def is_fbpkg_build(self) -> bool:
        # FB_INTERNAL_BUILD is set in build scripts for internal FBPKG build
        # environments
        return any(
            os.environ.get(key) is not None
            for key in ("FB_INTERNAL_BUILD", "UNIFIED_FBPKG_NAME")
        )

    def nova_flag(self) -> Optional[int]:
        if "BUILD_FROM_NOVA" not in os.environ:
            return None
        return 0 if os.getenv("BUILD_FROM_NOVA") == "0" else 1

    def debug_level(self) -> int:
        return int(self.args.debug)

    def nova_non_prebuild_step(self) -> bool:
        # When running in Nova workflow context, the actual package build is run
        # in the Nova CI's "pre-script" step, as denoted by the `BUILD_FROM_NOVA`
        # flag.  As such, we skip building in the clean and build wheel steps.
        return self.nova_flag() == 1

    def target(self) -> str:
        return self.args.build_target

    def variant(self) -> str:
        return self.args.build_variant

    def package_channel(self) -> str:
        return self.args.package_channel

    def package_name(self) -> str:
        if self.target() == "default":
            pkg_name: str = "mslk"
        else:
            pkg_name: str = f"mslk-{self.target()}"

        # Allow overriding the package name via env var for local workspace
        # builds (e.g. uv) where the name must match the dependency exactly.
        env_name = os.environ.get("MSLK_PACKAGE_NAME")
        if env_name:
            return env_name

        if self.nova_flag() is None:
            if self.package_channel() != "release":
                pkg_name += f"-{self.variant()}-{self.package_channel()}"
            else:
                pkg_name += f"-{self.variant()}"

        return pkg_name

    def variant_version(self) -> str:
        pkg_vver: str = ""

        if "egg_info" in self.other_args:
            # If build is invoked through `python -m build` instead of
            # `python setup.py`, this script is invoked twice, once as
            # `setup.py egg_info`, and once as `setup.py bdist_wheel`.
            # Ignore determining the variant_version for the first case.
            logging.debug(
                "[SETUP.PY] Script was invoked as `setup.py egg_info`, ignoring variant_version"
            )
            return ""

        elif self.nova_flag() is None:
            # If not running in a Nova workflow, ignore the variant version and
            # use the `MSLK-<variant>` package naming convention instead,
            # since PyPI does not accept version+xx in the naming convention.
            logging.debug(
                "[SETUP.PY] Not running under Nova workflow context; ignoring variant_version"
            )
            return ""

        if self.variant() == "cuda":
            if torch.version.cuda is not None:
                cuda_version = torch.version.cuda.split(".")
                pkg_vver = f"+cu{cuda_version[0]}{cuda_version[1]}"
            else:
                sys.exit(
                    "[SETUP.PY] The installed PyTorch variant is not CUDA; cannot determine the CUDA version!"
                )

        elif self.variant() == "rocm":
            if torch.version.hip is not None:
                rocm_version = torch.version.hip.split(".")
                # NOTE: Unlike CUDA-based releases, which ignores the minor patch version,
                # ROCm-based releases may use the full version string.
                # See https://download.pytorch.org/whl/nightly/torch/ for examples.
                if len(rocm_version) > 2:
                    pkg_vver = (
                        f"+rocm{rocm_version[0]}.{rocm_version[1]}.{rocm_version[2]}"
                    )
                else:
                    pkg_vver = f"+rocm{rocm_version[0]}.{rocm_version[1]}"
            else:
                sys.exit(
                    "[SETUP.PY] The installed PyTorch variant is not ROCm; cannot determine the ROCm version!"
                )

        else:
            pkg_vver = "+cpu"

        return pkg_vver

    def package_version(self):
        pkg_vver = self.variant_version()

        logging.debug("[SETUP.PY] Extracting the package version ...")
        logging.debug(
            f"[SETUP.PY] TAG: {gitversion.get_tag()}, BRANCH: {gitversion.get_branch()}, SHA: {gitversion.get_sha()}"
        )

        if self.package_channel() == "nightly":
            # Use date stamp for nightly versions unless overridden
            version_override = os.environ.get("MSLK_VERSION_OVERRIDE", "")
            if version_override:
                logging.debug(
                    f"[SETUP.PY] Using MSLK_VERSION_OVERRIDE={version_override}"
                )
                pkg_version = version_override
            else:
                logging.debug(
                    "[SETUP.PY] Package is for NIGHTLY; using timestamp for the versioning"
                )
                today = date.today()
                pkg_version = f"{today.year}.{today.month}.{today.day}"

        elif self.nova_flag() is not None:
            # For Nova workflow contexts, we want to strip out the `rcN` suffix
            # from the git-tagged version strings, regardless of test or release
            # channels.  This is done to comply with PyTorch PIP package naming
            # conventions
            #
            # See docs in https://packaging.pypa.io/en/stable/version.html
            #
            # E.g. 0.4.0rc0.post0+git.6a63116c.dirty => 0.4.0
            pkg_version = gitversion.version_from_git().base_version

        else:
            # For non-Nova workflow contexts, i.e. PyPI, we want to maintain the
            # `rcN` suffix in the version string

            # Remove post0 (keep postN for N > 0) (e.g. 0.4.0rc0.post0 => 0.4.0rc0)
            pkg_version = re.sub(
                r"\.post0$",
                "",
                # Remove the local version identifier, if any (e.g. 0.4.0rc0.post0+git.6a63116c.dirty => 0.4.0rc0.post0)
                gitversion.version_from_git().public,
            )

        full_version_string = f"{pkg_version}{pkg_vver}"
        logging.debug(
            f"[SETUP.PY] Setting the full package version string: {full_version_string}"
        )
        return full_version_string

    def cmake_args(self) -> List[str]:
        def _get_cxx11_abi():
            try:
                value = int(torch._C._GLIBCXX_USE_CXX11_ABI)
            except ImportError:
                value = 0
            # NOTE: The correct spelling for the flag is
            # `_GLIBCXX_USE_CXX11_ABI`, not `GLIBCXX_USE_CXX11_ABI`
            return f"-D_GLIBCXX_USE_CXX11_ABI={value}"

        torch_root = os.path.dirname(torch.__file__)
        os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = _build_parallel_level(self.args.jobs)
        print(
            "[SETUP.PY] CMAKE_BUILD_PARALLEL_LEVEL="
            f"{os.environ['CMAKE_BUILD_PARALLEL_LEVEL']}"
        )

        cmake_args = [
            f"-DCMAKE_PREFIX_PATH={torch_root}",
            _get_cxx11_abi(),
        ]

        cxx_flags = []

        if self.args.verbose:
            # Enable verbose logging in CMake
            cmake_args.extend(
                ["-DCMAKE_VERBOSE_MAKEFILE=ON", "-DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE"]
            )

        if self.debug_level() >= 1:
            # Enable torch device-side assertions for CUDA and HIP
            # https://stackoverflow.com/questions/44284275/passing-compiler-options-in-cmake-command-line
            cxx_flags.extend(["-DTORCH_USE_CUDA_DSA", "-DTORCH_USE_HIP_DSA"])

        if self.debug_level() >= 2:
            # Enable keeping debug symbols
            cxx_flags.extend(["-g", "-O0"])
            cmake_args.extend(["-DCMAKE_BUILD_TYPE=Debug", "-DCMAKE_STRIP=:"])

        print(f"[SETUP.PY] Setting the MSLK build target: {self.target()} ...")
        cmake_args.append(f"-DMSLK_BUILD_TARGET={self.target()}")

        print(f"[SETUP.PY] Setting the MSLK build variant: {self.variant()} ...")
        cmake_args.append(f"-DMSLK_BUILD_VARIANT={self.variant()}")

        if self.args.nvml_lib_path:
            cmake_args.append(f"-DNVML_LIB_PATH={self.args.nvml_lib_path}")

        if self.args.nccl_lib_path:
            nccl_root = os.path.dirname(os.path.dirname(self.args.nccl_lib_path))
            cxx_flags.extend([f"-L{nccl_root}/lib"])
            cmake_args.extend(
                [
                    f"-DNCCL_INCLUDE_DIRS={nccl_root}/include",
                    f"-DNCCL_LIBRARIES={self.args.nccl_lib_path}",
                ]
            )

        if self.args.build_fb_code:
            # Include FB-internal code into the build
            print("[SETUP.PY] Include FB-internal code into the build ...")
            cmake_args.append("-DBUILD_FB_CODE=ON")

        if self.is_fbpkg_build():
            # NOTE: Some FB-internal code explicitly require an FB-internal
            # environment to build, such as code that depends on NCCLX
            print("[SETUP.PY] Currently inside FBPKG build ...")
            cmake_args.append("-DMSLK_FBPKG_BUILD=1")
        else:
            print("[SETUP.PY] Currently NOT inside FBPKG build ...")
            cmake_args.append("-DMSLK_FBPKG_BUILD=0")

        if self.args.cxxprefix:
            logging.debug("[SETUP.PY] Setting CMake flags ...")
            path = self.args.cxxprefix

            cxx_flags.extend(
                [
                    "-stdlib=libstdc++",
                    f"-I{path}/include",
                ]
                + (
                    # Starting from ROCm 6.4, HIP clang complains about
                    # -fopenmp=libgomp being an invalid fopenmp-target
                    [] if self.variant() == "rocm" else ["-fopenmp=libgomp"]
                )
            )

            cmake_args.extend(
                [
                    f"-DCMAKE_C_COMPILER={path}/bin/cc",
                    f"-DCMAKE_CXX_COMPILER={path}/bin/c++",
                ]
            )

        if self.variant() == "rocm":
            cxx_flags.extend(
                [
                    f"-DROCM_VERSION={RocmUtils.version_int()}",
                ]
            )

        extra_flags: dict[str, list[str]] = {
            "-DCMAKE_C_FLAGS": [],
            "-DCMAKE_CXX_FLAGS": [],
        }
        extra_cmake_args: list[str] = []
        # Pass CMake args attached to the setup.py call over to the CMake invocation,
        # merging caller -DCMAKE_C_FLAGS= / -DCMAKE_CXX_FLAGS= into our base flags
        # so -DROCM_VERSION and debug defines are not clobbered by a duplicate -D.
        for arg in self.other_args:
            key, sep, val = arg.partition("=")
            base_key = key.split(":", 1)[0]
            if sep and base_key in extra_flags:
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1].strip()
                if val:
                    extra_flags[base_key].append(val)
            elif arg.startswith("-D"):
                extra_cmake_args.append(arg)

        merged_c = " ".join(cxx_flags + extra_flags["-DCMAKE_C_FLAGS"])
        merged_cxx = " ".join(cxx_flags + extra_flags["-DCMAKE_CXX_FLAGS"])
        cmake_args.extend(
            [
                f"-DCMAKE_C_FLAGS='{merged_c}'",
                f"-DCMAKE_CXX_FLAGS='{merged_cxx}'",
            ]
        )
        cmake_args.extend(extra_cmake_args)

        print(f"[SETUP.PY] Passing CMake arguments: {cmake_args}")
        return cmake_args


class RocmUtils:
    """ROCm Utilities"""

    @classmethod
    def version_int(cls) -> int:
        version_string = (
            os.environ.get("BUILD_ROCM_VERSION")
            or getattr(torch.version, "rocm", None)
            or torch.version.hip
        )
        if not version_string:
            raise ValueError(
                "BUILD_ROCM_VERSION is not set in the environment and "
                "torch.version.rocm / torch.version.hip are not available!"
            )

        version_arr = version_string.split(".")
        if len(version_arr) < 2 or not (
            version_arr[0].isdigit() and version_arr[1].isdigit()
        ):
            raise ValueError(
                f"ROCm version '{version_string}' is not in numeric X.Y[.Z] format!"
            )

        major = int(version_arr[0])
        minor = int(version_arr[1])
        if minor >= 100:
            raise ValueError(
                f"ROCm minor version out of range (< 100) in '{version_string}'!"
            )
        patch = 0
        if len(version_arr) >= 3 and version_arr[2].isdigit():
            parsed_patch = int(version_arr[2])
            if parsed_patch < 100:
                patch = parsed_patch
        return major * 10000 + minor * 100 + patch


class CudaUtils:
    """CUDA Utilities"""

    @classmethod
    def nvcc_ok(cls, cuda_home: Optional[str], major: int, minor: int) -> bool:
        if not cuda_home:
            return False

        nvcc_path = f"{cuda_home}/bin/nvcc"
        if not os.path.exists(nvcc_path):
            return False

        try:
            # Extract version from version string - inspired my NVIDIA/apex
            output = subprocess.check_output([nvcc_path, "-V"], text=True)
            fragments = output.split()
            version = fragments[fragments.index("release") + 1]
            version_fragments = version.split(".")
            major_nvcc = int(version_fragments[0])
            minor_nvcc = int(version_fragments[1].split(",")[0])
            result = major == major_nvcc and minor == minor_nvcc

        except Exception:
            result = False

        return result

    @classmethod
    def find_cuda(cls, major: int, minor: int) -> Optional[str]:
        cuda_home = os.environ.get("CUDA_BIN_PATH")
        if cls.nvcc_ok(cuda_home, major, minor):
            return cuda_home

        cuda_nvcc = os.environ.get("CUDACXX")

        if cuda_nvcc and os.path.exists(cuda_nvcc):
            cuda_home = os.path.dirname(os.path.dirname(cuda_nvcc))
            if cls.nvcc_ok(cuda_home, major, minor):
                return cuda_home

        # Search standard installation location with version first
        cuda_home = f"/usr/local/cuda-{major}.{minor}"
        if cls.nvcc_ok(cuda_home, major, minor):
            return cuda_home

        cuda_home = "/usr/local/cuda"
        if cls.nvcc_ok(cuda_home, major, minor):
            return cuda_home

        try:
            # Try to find nvcc with which
            with open(os.devnull, "w") as devnull:
                nvcc = (
                    subprocess.check_output(["which", "nvcc"], stderr=devnull)
                    .decode()
                    .rstrip("\r\n")
                )
                cuda_home = os.path.dirname(os.path.dirname(nvcc))

        except Exception:
            cuda_home = None

        if cls.nvcc_ok(cuda_home, major, minor):
            return cuda_home

        return None

    @classmethod
    def set_cuda_environment_variables(cls) -> None:
        cub_include_path = os.getenv("CUB_DIR", None)
        if cub_include_path is None:
            print(
                "[SETUP.PY] CUDA CUB directory environment variable not set.  Using default CUB location."
            )
            if torch.version.cuda is not None:
                cuda_version = torch.version.cuda.split(".")
                cuda_home = cls.find_cuda(int(cuda_version[0]), int(cuda_version[1]))
            else:
                cuda_home = None

            if cuda_home:
                print(f"[SETUP.PY] Using CUDA = {cuda_home}")
                os.environ["CUDA_BIN_PATH"] = cuda_home
                os.environ["CUDACXX"] = f"{cuda_home}/bin/nvcc"


class MSLKInstall(PipInstall):
    """MSLK PIP Install Routines"""

    def print_versions(self) -> None:
        table = [
            ["", "Version"],
            ["PyTorch", torch.__version__],
        ]

        if torch.version.cuda is not None:
            cuda_version = torch.version.cuda.split(".")
            cuda_home = CudaUtils.find_cuda(int(cuda_version[0]), int(cuda_version[1]))

            actual_cuda_version = (
                subprocess.run(
                    [f"{cuda_home}/bin/nvcc", "--version"],
                    stdout=subprocess.PIPE,
                )
                .stdout.decode("utf-8")
                .strip()
            )

            table.extend(
                [
                    ["CUDA (Declared by PyTorch)", torch.version.cuda],
                    ["CUDA (Actual)", actual_cuda_version],
                ]
            )

        print(tabulate(table, headers="firstrow", tablefmt="fancy_grid"))

    def run(self):
        PipInstall.run(self)
        self.print_versions()


def _write_version_file(version: str, target: str, variant: str) -> None:
    with open("mslk/version.py", "w") as f:
        print(f"[SETUP.PY] Generating version file at: {os.path.realpath(f.name)}")
        f.write(
            textwrap.dedent(f"""\
            #!/usr/bin/env python3
            # Copyright (c) Meta Platforms, Inc. and affiliates.
            # All rights reserved.
            #
            # This source code is licensed under the BSD-style license found in the
            # LICENSE file in the root directory of this source tree.

            __version__: str = "{version}"
            __target__: str = "{target}"
            __variant__: str = "{variant}"
        """)
        )


def _description() -> str:
    current_dir = os.path.dirname(os.path.realpath(__file__))
    with open(os.path.join(current_dir, "README.md"), encoding="utf-8") as f:
        return f.read()


def main(argv: List[str]) -> None:
    extra_kwargs = {}

    if _PYTHON_ONLY:
        print("[SETUP.PY] MSLK_PYTHON_ONLY=1 — skipping C++/CUDA build")

        if str(os.environ.get("BUILD_FROM_NOVA", "")) == "1":
            print(
                "[SETUP.PY] Running under Nova workflow context"
                " (non-prebuild step) ... exiting"
            )
            sys.exit(0)

        package_name = os.environ.get("MSLK_PACKAGE_NAME", "mslk")

        channel = os.environ.get("CHANNEL", "")
        version_override = os.environ.get("MSLK_VERSION_OVERRIDE", "")

        if version_override:
            pkg_version = version_override
        elif channel == "nightly":
            today = date.today()
            pkg_version = f"{today.year}.{today.month}.{today.day}"
        elif channel in ("test", "release"):
            import setuptools_git_versioning as gitversion

            pkg_version = gitversion.version_from_git().base_version
        else:
            pkg_version = "0.0.0"

        cu_version = os.environ.get("CU_VERSION", "")
        if cu_version:
            pkg_vver = f"+{cu_version}"
        else:
            pkg_vver = ""

        package_version = f"{pkg_version}{pkg_vver}"
        _write_version_file(package_version, "default", "python_only")

        python_only_plat = os.environ.get("MSLK_PYTHON_ONLY_PLAT", "")
        if python_only_plat:
            try:
                # setuptools >= 70.1 vendors bdist_wheel; prefer it so we
                # avoid the legacy ``wheel`` module, which imports
                # ``pkg_resources`` at load time (removed in setuptools >= 81).
                from setuptools.command.bdist_wheel import bdist_wheel as _BdistWheel
            except ImportError:
                from wheel.bdist_wheel import bdist_wheel as _BdistWheel

            class _PlatBdistWheel(_BdistWheel):
                def get_tag(self):
                    python, abi, _ = super().get_tag()
                    return python, abi, python_only_plat

            extra_kwargs["cmdclass"] = {"bdist_wheel": _PlatBdistWheel}

    else:
        # Handle command line args before passing to main setup() method.
        build = MSLKBuild.from_args(argv)
        # Repair command line args for setup() method. The -D arguments go to
        # CMake through `cmake_args` (see MSLKBuild.cmake_args), so leave them
        # out: since scikit-build 1.0, setup() no longer removes them from
        # sys.argv, and setuptools rejects them ("option -D not recognized").
        sys.argv = [sys.argv[0]] + [
            arg for arg in build.other_args if not arg.startswith("-D")
        ]

        # Skip the build step if running under Nova non-prebuild step
        if build.nova_non_prebuild_step():
            print(
                "[SETUP.PY] Running under Nova workflow context"
                " (clean or build wheel step) ... exiting"
            )
            sys.exit(0)

        # Set the CUDA environment variables if needed
        if build.variant() == "cuda":
            CudaUtils.set_cuda_environment_variables()

        # Print the environment variables
        print(f"[SETUP.PY] Environment variables: {pprint.pformat(dict(os.environ))}")

        package_name = build.package_name()
        package_version = build.package_version()

        print(
            "[SETUP.PY] Determined the package name and variant+version:"
            f" ({package_name} : {package_version})\n"
        )
        if build.args.dryrun:
            sys.exit(0)

        _write_version_file(package_version, build.target(), build.variant())

        extra_kwargs = {
            "cmake_args": build.cmake_args(),
            "cmdclass": {"install": MSLKInstall},
        }

    # Flash Attention 3 package is optional.
    # Install with:
    # pip install mslk[flash3] --extra-index-url https://download.pytorch.org/whl/cu126
    # where cu126 changes to match the cuda version..
    extras_require = {
        "flash3": ["flash-attn-3"],
    }

    is_rocm = (
        build.variant() if not _PYTHON_ONLY else _detect_build_variant()
    ) == "rocm"

    # aiter is optional and ROCm-only; ops fall back to MSLK's own kernels
    # without it. Its builds are published per commit outside PyPI, so install
    # with:
    # pip install mslk[aiter] ... --find-links https://rocm.frameworks-nightlies.amd.com/whl-staging/gfx942-gfx950/
    # aiter pins FlyDSL exactly, so ci/flydsl_version.txt must match the FlyDSL
    # version this aiter build requires.
    # "==" is exact here because the pin has a local label (+g<sha>...). Do not
    # use "===": followed by the extra's marker it makes the whole package's
    # metadata unparsable for pip < 24.1, even when the extra is not requested.
    if is_rocm:
        extras_require["aiter"] = [f"amd-aiter=={_aiter_version()}"]

    packages = setuptools.find_packages()

    # When building with FB code in python-only mode, include fb/ packages
    # under the mslk.fb namespace so they are importable as mslk.fb.*.
    # In cmake mode, the CMake install(DIRECTORY ...) handles this instead.
    if _PYTHON_ONLY and os.environ.get("MSLK_BUILD_FB_CODE", "0") == "1":
        fb_pkgs = setuptools.find_namespace_packages(where="fb")
        packages.extend(["mslk.fb"] + [f"mslk.fb.{p}" for p in fb_pkgs])
        extra_kwargs["package_dir"] = {"mslk.fb": "fb"}

    _setup_fn(
        name=package_name,
        version=package_version,
        author="MSLK Team",
        author_email="packages@pytorch.org",
        long_description=_description(),
        long_description_content_type="text/markdown",
        url="https://github.com/pytorch/MSLK",
        license="BSD-3",
        keywords=[
            "PyTorch",
            "Generative AI",
            "High Performance Computing",
            "GPU",
            "CUDA",
            "ROCm",
        ],
        packages=packages,
        # Ship the prebuilt FlyDSL AOT cache (populated at build time) so it
        # is available at runtime; absent when AOT is not run. FlyDSL keeps
        # each kernel's entries in its own directory, which package_data
        # patterns must not match (scikit-build copies every match as a file).
        package_data={
            "mslk.flydsl": ["aot_artifacts/*/*.pkl"],
            "mslk.aiter": ["aiter_version.txt"],
            "mslk.gemm.dispatch": ["tables/*.csv"],
            "mslk.attention.dispatch": ["tables/*.csv"],
            "mslk.quantize.dispatch": ["tables/*.csv"],
        },
        install_requires=[
            # Only specify numpy, as specifying torch will auto-install the
            # release version of torch, which is not what we want for the
            # nightly and test packages
            "numpy",
        ]
        # FlyDSL is a mandatory ROCm-only backend. The pin uses "===" because
        # "==" also accepts local builds such as 0.4.0+20261016.5ce3fbe: the
        # folder aiter is installed from (see the aiter extra) also holds FlyDSL
        # nightlies versioned that way, and pip would prefer the newest one over
        # the release MSLK is tested with and builds its AOT cache for.
        + ([f"flydsl==={_flydsl_version()}"] if is_rocm else []),
        extras_require=extras_require,
        # PyPI package information
        classifiers=[
            "Development Status :: 4 - Beta",
            "Intended Audience :: Developers",
            "Intended Audience :: Science/Research",
            "License :: OSI Approved :: BSD License",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
        ]
        + [
            f"Programming Language :: Python :: {x}"
            for x in ["3", "3.9", "3.10", "3.11", "3.12", "3.13"]
        ],
        **extra_kwargs,
    )


if __name__ == "__main__":
    print(f"[SETUP.PY] ARGV: {sys.argv}")
    main(sys.argv[1:])
