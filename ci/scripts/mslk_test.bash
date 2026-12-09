#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


# shellcheck disable=SC1091,SC2128
. "$( dirname -- "$BASH_SOURCE"; )/utils_base.bash"
# shellcheck disable=SC1091,SC2128
. "$( dirname -- "$BASH_SOURCE"; )/utils_pytorch.bash"

################################################################################
# MSLK Test Helper Functions
################################################################################

install_mslk_deps () {
  local env_name="$1"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env"
    return 1
  else
    echo "################################################################################"
    echo "# Install MSLK PIP dependencies"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  echo "[BUILD] Installing PIP dependencies ..."
  # shellcheck disable=SC2086
  (exec_with_retries 3 conda run --no-capture-output ${env_prefix} python -m pip install -r requirements.txt) || return 1

  # shellcheck disable=SC2086
  (test_python_import_package "${env_name}" einops) || return 1
  # shellcheck disable=SC2086
  (test_python_import_package "${env_name}" numpy) || return 1
}

run_python_test () {
  local env_name="$1"
  local python_test_file="$2"
  if [ "$python_test_file" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME PYTHON_TEST_FILE"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env quantize_ops_test.py"
    return 1
  else
    echo "################################################################################"
    echo "# [$(date --utc +%FT%T.%3NZ)] Run Python Test Suite:"
    echo "#   ${python_test_file}"
    echo "################################################################################"
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")
  # shellcheck disable=SC2155
  local start=$(date +%s)

  # shellcheck disable=SC2086
  if print_exec conda run --no-capture-output ${env_prefix} python -m pytest "${pytest_args[@]}" --cache-clear  "${python_test_file}"; then
    echo "[TEST] Python test suite PASSED: ${python_test_file}"
    local test_time=$(($(date +%s)-start))
    echo "[TEST] Python test time for ${python_test_file}: ${test_time} seconds"
    echo ""
    echo ""
    echo ""
    return 0
  fi

  echo "[TEST] Some tests FAILED.  Re-attempting only FAILED tests: ${python_test_file}"
  echo ""
  echo ""

  # NOTE: Running large test suites may result in OOM error that will cause the
  # process to be prematurely killed.  To work around this, when we re-run test
  # suites, we only run tests that have failed in the previous round.  This is
  # enabled by using the pytest cache and the --lf flag.

  # shellcheck disable=SC2086
  if exec_with_retries 2 conda run --no-capture-output ${env_prefix} python -m pytest "${pytest_args[@]}" --lf --last-failed-no-failures none "${python_test_file}"; then
    echo "[TEST] Python test suite PASSED with retries: ${python_test_file}"
    local test_time=$(($(date +%s)-start))
    echo "[TEST] Python test time with retries for ${python_test_file}: ${test_time} seconds"
    echo ""
    echo ""
    echo ""
  else
    echo "[TEST] Python test suite FAILED for some or all tests despite multiple retries: ${python_test_file}"
    echo ""
    echo ""
    echo ""
    return 1
  fi
}

__configure_mslk_test_cuda () {
  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")
  echo "[TEST] Set environment variables for CUDA testing ..."

  # Disabled by default; enable for debugging
  # shellcheck disable=SC2086
  # print_exec conda env config vars set ${env_prefix} CUDA_LAUNCH_BLOCKING=1

  # Remove CUDA device specificity when running CUDA tests
  # shellcheck disable=SC2086
  print_exec conda env config vars unset ${env_prefix} CUDA_VISIBLE_DEVICES

  export ignored_tests=(
    ./attention/*_test.py
    ./gemm/triton/*.py
    ./moe/*.py
  )
  export explicitly_enabled_tests=()
  export no_aiter_tests=()
}

__configure_mslk_test_rocm () {
  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")
  echo "[TEST] Set environment variables for ROCm testing ..."

  # shellcheck disable=SC2086
  print_exec conda env config vars set ${env_prefix} MSLK_TEST_WITH_ROCM=1
  # Disabled by default; enable for debugging
  # shellcheck disable=SC2086
  print_exec conda env config vars set ${env_prefix} HIP_LAUNCH_BLOCKING=1

  # AMD GPUs need to be explicitly made visible to PyTorch for use
  # shellcheck disable=SC2155,SC2126
  local num_gpus=$(rocm-smi --showproductname | grep GUID | wc -l)
  # shellcheck disable=SC2155
  local gpu_indices=$(seq 0 $((num_gpus - 1)) | paste -sd, -)
  # shellcheck disable=SC2086
  print_exec conda env config vars set ${env_prefix} HIP_VISIBLE_DEVICES="${gpu_indices}"

  # Starting from MI250 AMD GPUs support per process XNACK mode change
  # shellcheck disable=SC2155
  local rocm_version=$(awk -F'[.-]' '{print $1 * 10000 + $2 * 100 + $3}' /opt/rocm/.info/version-dev)
  if [ "$rocm_version" -ge 50700 ]; then
    # shellcheck disable=SC2086
    print_exec conda env config vars set ${env_prefix} HSA_XNACK=1
  fi

  export ignored_tests=(
    ./attention/*_test.py
    ./comm/*.py
    # Requires an environment without FlyDSL, which CI always installs
    ./gemm/bf16_grouped_fallback_test.py
    ./moe/*.py
    ./quantize/fp8_quantize_test.py
  )
  export explicitly_enabled_tests=(
    ./attention/fmha/flydsl_backward_gfx950_test.py
    ./attention/fmha/aiter_fmha_test.py
    ./attention/flydsl/pa_decode_fp8_test.py
    ./attention/dispatch_test.py
    ./attention/fmha/flydsl_backward_graph_test.py
    ./attention/fmha/flydsl_backward_large_test.py
    ./attention/fmha/flydsl_forward_short_query_test.py
    ./attention/hstu/aiter_backend_test.py
    ./attention/hstu/api_test.py
    ./attention/hstu/dispatch_test.py
    ./attention/hstu/flydsl_common_test.py
    ./attention/hstu/flydsl_cross_varlen_test.py
    ./attention/hstu/flydsl_grouped_bwd_test.py
    ./attention/hstu/flydsl_grouped_test.py
    ./attention/hstu/flydsl_ragged_bwd_test.py
    ./attention/hstu/flydsl_ragged_fwd_test.py
    ./attention/hstu/lazy_import_test.py
    ./attention/hstu/mslk_backend_test.py
    ./attention/hstu/reference_test.py
    ./attention/sdpa/sdpa_test.py
  )
  # aiter is optional: run the ops that route to it once more with it switched
  # off, so MSLK's own paths are tested as users without aiter get them.
  export no_aiter_tests=(
    ./aiter/routing_test.py
    ./attention/fmha/aiter_fmha_test.py
    ./attention/hstu/*_test.py
    ./attention/sdpa/sdpa_test.py
  )
}

__set_feature_flags () {
  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  # NOTE: The full list of feature flags is defined (without the `MSLK_`
  # prefix) in:
  #   mslk/include/config/feature_gates.h
  local feature_flags=(
  )

  echo "[TEST] Setting feature flags ..."
  for flag in "${feature_flags[@]}"; do
    # shellcheck disable=SC2086
    print_exec conda env config vars set ${env_prefix} ${flag}=1
  done
}

__setup_mslk_test () {
  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  # Configure the environment for ignored test suites for each MSLK
  # variant
  if [ "$mslk_build_variant" == "rocm" ]; then
    echo "[TEST] Configuring for ROCm-based testing ..."
    __configure_mslk_test_rocm

  else
    echo "[TEST] MSLK variant is ${mslk_build_variant}; configuring for CUDA-based testing ..."
    __configure_mslk_test_cuda
  fi

  echo "[TEST] Explicitly enabled test files:"
  if [ "${#explicitly_enabled_tests[@]}" -eq 0 ]; then
    echo "[TEST]   (none)"
  else
    printf '[TEST]   %s\n' "${explicitly_enabled_tests[@]}"
  fi

  if [[ $MACHINE_NAME == 'aarch64' ]]; then
    # NOTE: Setting KMP_DUPLICATE_LIB_OK silences the error about multiple
    # OpenMP being linked when MSLK is compiled under Clang on aarch64
    # machines:
    #   https://stackoverflow.com/questions/53014306/error-15-initializing-libiomp5-dylib-but-found-libiomp5-dylib-already-initial
    echo "[TEST] Platform is aarch64; will set KMP_DUPLICATE_LIB_OK ..."
    # shellcheck disable=SC2086
    print_exec conda env config vars set ${env_prefix} KMP_DUPLICATE_LIB_OK=1
  fi

  # shellcheck disable=SC2086
  print_exec conda env config vars set ${env_prefix} TORCH_SHOW_CPP_STACKTRACES=1

  # Set the feature flags to enable experimental features as needed
  __set_feature_flags

  # Configure the PyTest args
  pytest_args=(
    -v
    -rsx
    -s
    -W ignore::pytest.PytestCollectionWarning
  )

  # shellcheck disable=SC2145
  echo "[TEST] Set PyTest args:  ${pytest_args[@]}"
}

################################################################################
# MSLK Test Functions
################################################################################

__run_mslk_tests_in_directory () {
  echo "################################################################################"
  # shellcheck disable=SC2154
  echo "# Run MSLK Tests: ${pwd}"
  echo "#"
  echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
  echo "################################################################################"
  echo ""

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  echo "[TEST] Enumerating ALL test files ..."
  # shellcheck disable=SC2155
  local all_test_files=$(find . -type f -name '*_test.py' -print | sort)
  for f in $all_test_files; do echo "$f"; done
  echo ""

  echo "[TEST] Enumerating IGNORED test files ..."
  shopt -s nullglob  # Avoid printing pattern if no matches
  for pattern in "${ignored_tests[@]}"; do
    for f in $pattern; do   # unquoted $pattern to trigger glob expansion
      if [[ -e "$f" ]]; then
        echo "$f"
      fi
    done
  done
  echo ""

  for test_file in $all_test_files; do
    # Check if test_file matches any ignored glob pattern
    skip=false
    explicitly_enabled=false
    for enabled_test in "${explicitly_enabled_tests[@]}"; do
      if [[ "$test_file" == "$enabled_test" ]]; then
        explicitly_enabled=true
        break
      fi
    done
    for pattern in "${ignored_tests[@]}"; do
      if [[ "$explicitly_enabled" == true ]]; then
        break
      fi
      # shellcheck disable=SC2053
      if [[ "$test_file" == $pattern ]]; then
        skip=true
        break
      fi
    done

    if [[ "$skip" == true ]]; then
      echo "[TEST] Skipping test file: ${test_file}"
      echo ""
      continue
    fi

    # Otherwise, run the test
    if run_python_test "${env_name}" "${test_file}"; then
      echo ""
    else
      return 1
    fi

    for pattern in "${no_aiter_tests[@]}"; do
      # shellcheck disable=SC2053
      if [[ "$test_file" == $pattern ]]; then
        echo "[TEST] Running again with aiter switched off: ${test_file}"
        if (export MSLK_DISABLE_AITER=1; run_python_test "${env_name}" "${test_file}"); then
          echo ""
        else
          return 1
        fi
        break
      fi
    done
  done
}

__determine_test_directories () {
  target_directories+=(
    test
  )

  echo "[TEST] Determined the test directories:"
  for test_dir in "${target_directories[@]}"; do
    echo "$test_dir"
  done
  echo ""
}

mslk_testing_setup () {
  env_name="$1"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env        # Run test setup for FBGEMM_GPU"
    return 1
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  # Move to another directory, to avoid Python package import confusion, since
  # there exists a mslk/ subdirectory in the MSLK repo
  print_exec mkdir -p _tmp_dir_mslk || return 1
  print_exec pushd _tmp_dir_mslk    || return 1

  # Determine the MSLK build target and variant
  # shellcheck disable=SC2086
  mslk_build_target=$(conda run ${env_prefix} python -c "import mslk; print(mslk.__target__)")
  # shellcheck disable=SC2086
  mslk_build_variant=$(conda run ${env_prefix} python -c "import mslk; print(mslk.__variant__)")

  echo "[TEST] Checking imports ..."
  (test_python_import_package "${env_name}" torch) || return 1

  echo "[TEST] Determined MSLK (target : variant) from installation: (${mslk_build_target} : ${mslk_build_variant})"
  echo "[TEST] Will be running tests specific to this target and variant ..."

  echo "[TEST] Installing PyTest ..."
  # shellcheck disable=SC2086
  (exec_with_retries 3 conda install ${env_prefix} -c conda-forge --override-channels -y \
    pytest \
    expecttest)                     || return 1

  # Set the ignored tests and PyTest args
  __setup_mslk_test                 || return 1

  # Verify that the GPUs are visible
  __verify_pytorch_gpu_integration  || return 1

  # Go to the repo root directory
  print_exec popd                   || return 1
}

test_all_mslk_modules () {
  env_name="$1"
  local repo="$2"
  if [ "$env_name" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env        # Test all MSLK modules applicable to to the installed variant"
    return 1
  else
    echo "################################################################################"
    echo "# Test All MSLK Modules"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  if [ "$repo" == "" ]; then
    echo "[TEST]: repo argument not provided, defaulting to current directory"
    repo=$(pwd)
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  mslk_testing_setup "$env_name"                || return 1

  # Go to the repo root directory
  print_exec pushd "${repo}"                    || return 1

  # Determine the test directories to include for testing
  __determine_test_directories                  || return 1

  # Iterate through the test directories and run bulk tests
  for test_dir in "${target_directories[@]}"; do
    print_exec pushd "${test_dir}"              || return 1
    __run_mslk_tests_in_directory "${env_name}" || return 1
    print_exec popd                             || return 1
  done

  print_exec popd || return 1
  echo "[TEST] Successfully executed all MSLK tests"
}

test_single_mslk_module () {
  env_name="$1"
  test_file="$2"
  local repo="$3"
  if [ "$test_file" == "" ]; then
    echo "Usage: ${FUNCNAME[0]} ENV_NAME TEST_FILE"
    echo "Example(s):"
    echo "    ${FUNCNAME[0]} build_env tbe/training/forward_test.py       # Run all MSLK tests in tbe/training/forward_test.py"
    return 1
  else
    echo "################################################################################"
    echo "# Test Single MSLK Module"
    echo "#"
    echo "# [$(date --utc +%FT%T.%3NZ)] + ${FUNCNAME[0]} ${*}"
    echo "################################################################################"
    echo ""
  fi

  # shellcheck disable=SC2155
  local env_prefix=$(env_name_or_prefix "${env_name}")

  if [ "$repo" == "" ]; then
    echo "[TEST]: repo argument not provided, defaulting to current directory"
    repo=$(pwd)
  fi

  mslk_testing_setup "$env_name"                || return 1

  # Go to the repo root directory
  print_exec pushd "${repo}"                    || return 1
  run_python_test "${env_name}" "${test_file}"  || return 1
  print_exec popd                               || return 1

  echo "[TEST] Successfully executed MSLK test module: ${test_file}"
}
