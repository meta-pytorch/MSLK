# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

################################################################################
# ROCm and HIPify Setup
################################################################################

if(MSLK_BUILD_VARIANT STREQUAL BUILD_VARIANT_ROCM)
  # Load CMake modules
  list(APPEND CMAKE_MODULE_PATH
    "${PROJECT_SOURCE_DIR}/cmake"
    "${THIRDPARTY}/hipify_torch/cmake")
  include(Hip)
  include(Hipify)

  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_link_options(-fuse-ld=${ROCM_PATH}/llvm/bin/ld.lld)
  else()
    # GCC doesn't support -fuse-ld= with full paths. Use -B to add the
    # ROCm LLVM directory to GCC's tool search path.
    add_link_options(-B${ROCM_PATH}/llvm/bin/ -fuse-ld=lld)
  endif()

  # Configure compiler for HIP.
  # MSLK_HIP_NATIVE_FINDHIP (set in Hip.cmake) distinguishes TheRock's native
  # FindHIP (target_compile_options() needs SHELL: prefixes so CMake keeps
  # -mllvm pairs adjacent and quotes around flags containing '#') from legacy
  # hipcc-script FindHIP (which expands HIPCC_OPTIONS inside a generated script).
  list(APPEND HIP_HCC_FLAGS
    -fclang-abi-compat=17
    -Wno-cuda-compat
    -Wno-deprecated-declarations
    -Wno-format
    -Wno-ignored-attributes
    -Wno-unused-result
    -fhip-new-launch-api)
  if(MSLK_HIP_NATIVE_FINDHIP)
    list(APPEND HIP_HCC_FLAGS
      "-Wno-#pragma-messages"
      "-Wno-#warnings"
      # Below flags are required for strong CK performance
      # on certain kernel instances
      # Reduce register spillage on certain kernels
      "SHELL:-mllvm -enable-post-misched=0"
      "SHELL:-mllvm -greedy-reverse-local-assignment=1")
  else()
    list(APPEND HIP_HCC_FLAGS
      " \"-Wno-#pragma-messages\" "
      " \"-Wno-#warnings\" "
      # Below flags are required for strong CK performance
      # on certain kernel instances
      # Reduce register spillage on certain kernels
      -mllvm -enable-post-misched=0
      -mllvm -greedy-reverse-local-assignment=1)
  endif()

  # is this hipify v2?
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "from torch.utils.hipify import __version__; print(__version__)"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _tempvar
    RESULT_VARIABLE _resvar
    ERROR_VARIABLE _errvar)
  if(NOT "${_resvar}" EQUAL "0")
    message(WARNING "Failed to execute Python (${Python_EXECUTABLE})\n"
      "Result: ${_resvar}\n"
      "Error: ${_errvar}\n")
  endif()
  string(FIND "${_tempvar}" "2" found_pos)
  if(found_pos GREATER_EQUAL 0)
    list(APPEND HIP_HCC_FLAGS -DHIPIFY_V2)
  endif()

  BLOCK_PRINT(
    "HIP found: ${HIP_FOUND}"
    "HIPCC compiler flags:"
    ""
    "${HIP_HCC_FLAGS}"
  )
endif()
