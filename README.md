![MSLK Logo](./assets/logo_small.png)

# MSLK Library


MSLK (Meta Superintelligence Labs Kernels, formerly known as **[FBGEMM GenAI](https://github.com/pytorch/FBGEMM/tree/main/fbgemm_gpu/experimental/gen_ai)**)
is a collection of high-performance kernels and optimizations built on top of PyTorch
primitives for GenAI training and inference.

## **Installation**

```bash
# Install MSLK for CUDA
pip install mslk --index-url https://download.pytorch.org/whl/cu130
# Install MSLK for ROCm
pip install mslk --index-url https://download.pytorch.org/whl/rocm7.1/ --extra-index-url https://pypi.org/simple
# Install a nightly CUDA version
pip install --pre mslk --index-url https://download.pytorch.org/whl/nightly/cu130
# Install a nightly ROCm version
pip install --pre mslk --index-url https://download.pytorch.org/whl/nightly/rocm7.1/ --extra-index-url https://pypi.org/simple
```

### Optional: aiter on ROCm

Installing [aiter](https://github.com/ROCm/aiter), AMD's kernel library,
alongside MSLK on ROCm gives better performance on some ops: for the shapes
where an aiter kernel is measurably faster than MSLK's own, MSLK serves those
calls from aiter. aiter is optional: without it, every op uses MSLK's own
kernels.

MSLK is tested against one aiter build, which aiter publishes outside PyPI, so
add its download location when installing the `aiter` extra:

```bash
pip install --pre "mslk[aiter]" --index-url https://download.pytorch.org/whl/nightly/rocm7.1/ --extra-index-url https://pypi.org/simple \
  --find-links https://rocm.frameworks-nightlies.amd.com/whl-staging/gfx942-gfx950/
```

The machine needs a ROCm installation with `hipcc`: the first `import aiter`
builds aiter's core module (once, taking some seconds). aiter kernels that MSLK
does not ship precompiled in its bundled kernel cache are compiled the first
time they are used, and cached.

## Release Compatibility Table

MSLK is released in accordance to the PyTorch release schedule, and each
release has no guarantee to work in conjunction with PyTorch releases that are
older than the one that the MSLK release corresponds to.

| MSLK Release | Corresponding PyTorch Release | Supported Python Versions | Supported CUDA Versions | Supported CUDA Architectures | Supported ROCm Versions | Supported ROCm Architectures |
|---------|---------|---------|---------|----------|-------------|-------------|
| 1.4.0 | 2.15.x | 3.11, 3.12, 3.13, 3.14, 3.15 | 13.0, 13.2, 13.4 | 8.0, 9.0a, 10.0a, 12.0a | 7.14, 7.15 | gfx942 |
| 1.3.0 | 2.13.x | 3.10, 3.11, 3.12, 3.13, 3.14 | 13.0, 13.2 | 8.0, 9.0a, 10.0a, 12.0a | 7.1, 7.2 | gfx942 |
| 1.2.0 | 2.12.x | 3.10, 3.11, 3.12, 3.13, 3.14 | 13.0, 13.2 | 8.0, 9.0a, 10.0a, 12.0a | 7.1, 7.2 | gfx942 |
| 1.1.0 | 2.11.x | 3.10, 3.11, 3.12, 3.13, 3.14 | 12.6, 12.8, 12.9, 13.0 | 8.0, 9.0a, 10.0a, 12.0a | 7.0, 7.1 | gfx908, gfx90a, gfx942, gfx950 |
| 1.0.0 | 2.10.x | 3.10, 3.11, 3.12, 3.13, 3.14 | 12.6, 12.8, 12.9, 13.0 | 8.0, 9.0a, 10.0a, 12.0a | 7.1, 7.2 | gfx908, gfx90a, gfx942, gfx950 |

Note that the supported CUDA/ROCm Architectures refer to compiled C++ kernels. In addition, some kernels (e.g. CUTLASS/CK) would be specific to certain architectures. Python JIT DSL based kernels (e.g. Triton) would potentially work on wider variety of architectures.

## **Running Benchmarks**
```bash
python bench/gemm/gemm_bench.py --M 4096 --N 4096 --K 4096
python bench/quantize/quantize_bench.py --M 4096 --K 4096
python bench/conv/conv_bench.py
```

## **Running Tests**
```bash
pytest test/gemm/gemm_test.py
pytest test/quantize/fp8_quantize_correctness_test.py
pytest test/conv/conv_test.py
```

## **Build From Source**
We only support building on Linux. See the release compatibility table above for supported versions of Python, CUDA, ROCm.

First clone the repo and its submodules (shared by all variants):
```bash
git clone https://github.com/meta-pytorch/MSLK
cd MSLK
git submodule sync
git submodule update --init --recursive
```
Then build for your target variant (**CUDA/ROCm**) using one of the sections below.

### **CUDA Build**
```bash
# Creates a conda environment and installs dependencies.
# The conda env will look something like: build-py3.14-torchnightly-cuda13.0.2
./ci/integration/mslk_oss_build.bash
# After the initial setup, activate the env and iterate faster:
conda activate build-py3.14-torchnightly-cuda13.0.2
python setup.py install
```

### **ROCm Build**
```bash
# Creates a conda environment and installs dependencies (ROCm variant).
# BUILD_ROCM_VERSION must match torch.version.rocm (torch.version.hip on older PyTorch).
BUILD_VARIANT=rocm BUILD_ROCM_VERSION=7.1 ./ci/integration/mslk_oss_build.bash
# After the initial setup, activate the env and iterate faster
# (gfx942 = MI300, gfx950 = MI350; comma-separate lists for multiple archs):
conda activate build-py3.14-torchnightly-rocm7.1
PYTORCH_ROCM_ARCH=gfx942 BUILD_ROCM_VERSION=7.1 \
  python setup.py install --build-variant=rocm -DAMDGPU_TARGETS=gfx942 -DHIP_ROOT_DIR=/opt/rocm
```
The OSS script installs ROCm and breaks if a different ROCm is already present (build directly with `setup.py` instead).

### **Python-Only Build**
If you don't need the C++/CUDA kernels (e.g. for testing Python only changes), you can install MSLK in Python-only mode by setting the `MSLK_PYTHON_ONLY` environment variable. This skips the C++/CUDA compilation entirely.
```bash
MSLK_PYTHON_ONLY=1 pip install -e .
```

## Join the MSLK community

For questions, support, news updates, or feature requests, please feel free to:

* File a ticket in [GitHub Issues](https://github.com/meta-pytorch/MSLK/issues)

For contributions, please see the [`CONTRIBUTING`](./CONTRIBUTING.md) file for
ways to help out.

## License

MSLK is BSD licensed, as found in the [`LICENSE`](./LICENSE) file.
