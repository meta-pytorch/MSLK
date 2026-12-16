/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "common.cuh"
#include "fmha_fwd.hpp"

namespace mslk::ck_tile_bridge {
std::tuple<at::Tensor, at::Tensor> forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const OptionalTensor& sq,
    const OptionalTensor& sk,
    int64_t mq,
    int64_t mk,
    int64_t mask,
    int64_t window,
    double scale) {
  check_inputs(q, k, v, sq, sk, mq, mk, mask, window, scale);
  check_output_strides(q, q.size(2), sq, mq);
  const c10::cuda::CUDAGuard guard(q.device());
  auto o = at::empty({q.size(0), q.size(1), q.size(2), v.size(3)}, q.options());
  auto lse = at::empty(
      {q.size(0), q.size(2), q.size(1)}, q.options().dtype(at::kFloat));
  fmha_fwd_args a{};
  set_common(a, q, k, v, o, sq, sk, mq, mask, window);
  a.scale_s = scale;
  a.lse_ptr = lse.data_ptr();
  a.nhead_stride_lse = lse.stride(1);
  a.batch_stride_lse = sq ? 0 : lse.stride(0);
  fmha_fwd_traits t{};
  t.hdim_q = a.hdim_q;
  t.hdim_v = a.hdim_v;
  t.data_type = q.scalar_type() == at::kHalf ? "fp16" : "bf16";
  t.is_group_mode = sq.has_value();
  t.is_v_rowmajor = true;
  t.mask_type = static_cast<mask_enum>(mask);
  t.has_lse = true;
  const ck_tile::stream_config stream{
      c10::cuda::getCurrentCUDAStream(q.get_device()).stream(), false};
  TORCH_CHECK(
      fmha_fwd(t, a, stream) >= 0,
      "No CK Tile gfx1250 forward instance supports these inputs");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o, lse};
}

} // namespace mslk::ck_tile_bridge
