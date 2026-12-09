#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

## Set MSLK_REPO path for other scripts to use
MSLK_DIR="/__w/MSLK/MSLK"
export MSLK_REPO="${MSLK_DIR}/${REPOSITORY}"

################################################################################
# Because we have a custom setup.py with extra flags, we have to do clean /
# build_wheel during the pre-script stage, since we have no control over the
# invocation of setup.py in the Nova build stage.
#
# As such, set the flag here so that setup.py will skip these steps in Nova
# workflow in the build stage.
################################################################################
export BUILD_FROM_NOVA=1

if [[ "$CU_VERSION" == "cu"* ]]; then
    echo "Current TORCH_CUDA_ARCH_LIST value: ${TORCH_CUDA_ARCH_LIST}"
elif [[ "$CU_VERSION" == "rocm"* ]]; then
    echo "Current PYTORCH_ROCM_ARCH value: ${PYTORCH_ROCM_ARCH}"
fi

## Overwrite existing ENV VAR in Nova
if [[ "$CONDA_ENV" != "" ]]; then export CONDA_RUN="conda run --no-capture-output -p ${CONDA_ENV}" && echo "$CONDA_RUN"; fi

# The CUTLASS kernels need the arch-specific targets (9.0a, 10.0a): built for
# plain 9.0/10.0 they compile without wgmma/tcgen05 and trap at runtime.
if [[ "$CU_VERSION" == "cu134" ]] ||
     [[ "$CU_VERSION" == "cu132" ]] ||
     [[ "$CU_VERSION" == "cu130" ]] ||
     [[ "$CU_VERSION" == "cu129" ]] ||
     [[ "$CU_VERSION" == "cu128" ]]; then
    export TORCH_CUDA_ARCH_LIST="8.0;9.0a;10.0a;12.0a"
    echo "[NOVA] Set TORCH_CUDA_ARCH_LIST to: ${TORCH_CUDA_ARCH_LIST}"

elif [[ "$CU_VERSION" == "cu126" ]] ||
     [[ "$CU_VERSION" == "cu124" ]] ||
     [[ "$CU_VERSION" == "cu121" ]] ||
     [[ "$CU_VERSION" == "cu118" ]]; then
    export TORCH_CUDA_ARCH_LIST="8.0;9.0a"
    echo "[NOVA] Set TORCH_CUDA_ARCH_LIST to: ${TORCH_CUDA_ARCH_LIST}"

elif [[ "$CU_VERSION" == "cu"* ]]; then
    echo "################################################################################"
    echo "[NOVA] Currently building the CUDA variant, but the supplied CU_VERSION is"
    echo "[NOVA] unknown or not supported in MSLK: ${CU_VERSION}"
    echo ""
    echo "[NOVA] Will default to the TORCH_CUDA_ARCH_LIST supplied by the environment!!!"
    echo "################################################################################"


elif [[ "$CU_VERSION" == "rocm"* ]]; then
    # The Nova CI runner is resource-constrained, so limit to gfx942 only
    export PYTORCH_ROCM_ARCH="gfx942"
    echo "[NOVA] Set PYTORCH_ROCM_ARCH to: ${PYTORCH_ROCM_ARCH}"
fi
