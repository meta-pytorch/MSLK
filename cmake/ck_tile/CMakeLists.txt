# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set(CK_ROOT "${THIRDPARTY}/composable_kernel")
if(NOT EXISTS "${CK_ROOT}/example/ck_tile/01_fmha/generate.py")
  message(FATAL_ERROR "gfx1250 FMHA requires: git submodule update --init external/composable_kernel")
endif()
message(STATUS "Building CK Tile FMHA forward/backward for gfx1250")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(CheckCXXCompilerFlag)
include(CheckCompilerFlag)
set(CMAKE_HIP_ARCHITECTURES gfx1250)
enable_language(HIP)
set(CMAKE_HIP_STANDARD 20)
check_compiler_flag(HIP "-mllvm -amdgpu-sched-strategy=max-ilp"
  MSLK_CK_TILE_HIP_HAS_MAX_ILP)
check_compiler_flag(HIP "-mllvm -enable-post-misched=1"
  MSLK_CK_TILE_HIP_HAS_POST_MISCHED)
# CK probes CXX, which can be GCC in MSLK; use HIP results even with an old cache.
set(HAS_FMHA_BWD_MAX_ILP "${MSLK_CK_TILE_HIP_HAS_MAX_ILP}")
set(HAS_ENABLE_POST_MISCHED_ON "${MSLK_CK_TILE_HIP_HAS_POST_MISCHED}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(SUPPORTED_GPU_TARGETS gfx1250)
set(GPU_TARGETS gfx1250)
set(BUILD_TESTING OFF)
set(FMHA_FWD_ENABLE_APIS fwd)
set(FMHA_FWD_CODEGEN_RECEIPT 4)
# Receipt 2 includes deterministic and non-deterministic backward instances.
set(FMHA_BWD_CODEGEN_RECEIPT 2)
# Match the public operator contract: no tensor bias, dropout, or sinks.
set(FMHA_FWD_INSTANCE_FILTER "*_nbias_*_lse_ndropout*_nsink")
set(FMHA_BWD_INSTANCE_FILTER "*@*@*_nbias_*_ndropout_*")
foreach(dtype FP16 BF16 FP32 FP64 FP8 BF8 INT8)
  set(CK_ENABLE_${dtype} ON)
endforeach()
set(CK_USE_WMMA ON)
set(CK_USE_OCP_FP8 ON)
configure_file("${CK_ROOT}/include/ck/config.h.in" "${CMAKE_CURRENT_BINARY_DIR}/include/ck/config.h")
include_directories("${CK_ROOT}/include" "${CK_ROOT}/library/include"
  "${CMAKE_CURRENT_BINARY_DIR}/include")
add_compile_definitions(CK_CMAKE_GPU_TARGET_IDS=0x1250 USE_NEW_UNIFIED_FRAMEWORK=0
  CK_USE_GFX1250=1 CK_TILE_USE_WMMA=1 CK_TILE_USE_OCP_FP8)
# CK inline assembly operands require constant folding, including in Debug builds.
# CK's top-level CMakeLists sets full AMDGPU inlining (required for gfx1250
# qr_tdm_sched kernels); mirror it here since 01_fmha is added directly.
add_compile_options(-O3 -fbracket-depth=1024 -Wno-undefined-func-template
  "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-early-inline-all=true>"
  "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-function-calls=false>")
add_subdirectory("${CK_ROOT}/example/ck_tile/01_fmha" "instances")

set(bridge_sources
  "${MSLK_SRC_DIR}/csrc/attention/ck/ck_tile/attention.cpp"
  "${MSLK_SRC_DIR}/csrc/attention/ck/ck_tile/forward.cpp"
  "${MSLK_SRC_DIR}/csrc/attention/ck/ck_tile/backward.cpp")
get_hipified_list("${bridge_sources}" bridge_source)
set_source_files_properties(${bridge_source} PROPERTIES LANGUAGE HIP)
add_library(mslk_ck_tile STATIC ${bridge_source}
  $<TARGET_OBJECTS:tile_fmha_fwd_instances>
  $<TARGET_OBJECTS:tile_fmha_bwd_instances>)
target_include_directories(mslk_ck_tile PRIVATE ${TORCH_INCLUDE_DIRS}
  "${CK_ROOT}/example/ck_tile/01_fmha")
separate_arguments(_torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(mslk_ck_tile PRIVATE ${_torch_cxx_flags})
target_compile_definitions(mslk_ck_tile PRIVATE USE_ROCM)
set_target_properties(mslk_ck_tile PROPERTIES HIP_ARCHITECTURES gfx1250)
