/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "common.cuh"
#include "fmha_bwd.hpp"

namespace mslk::ck_tile_bridge {
std::tuple<at::Tensor, at::Tensor, at::Tensor> backward(
    const at::Tensor& grad,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    const at::Tensor& lse,
    const OptionalTensor& sq,
    const OptionalTensor& sk,
    int64_t mq,
    int64_t mk,
    int64_t mask,
    int64_t window,
    double scale) {
  check_inputs(q, k, v, sq, sk, mq, mk, mask, window, scale);
  check_tensor(o, q);
  check_tensor(grad, q);
  TORCH_CHECK(o.sizes() == q.sizes() && grad.sizes() == o.sizes());
  check_matrix_span(sq ? mq : q.size(1), o.stride(1), o.size(3));
  check_matrix_span(sq ? mq : q.size(1), grad.stride(1), grad.size(3));
  TORCH_CHECK(
      lse.device() == q.device() && lse.scalar_type() == at::kFloat &&
      lse.is_contiguous() &&
      lse.sizes() == at::IntArrayRef({q.size(0), q.size(2), q.size(1)}));
  check_output_strides(q, q.size(2), sq, mq);
  check_output_strides(k, q.size(2), sk, mk);
  const c10::cuda::CUDAGuard guard(q.device());
  auto dq = at::empty(q.sizes(), q.options());
  // CK produces dK/dV per query head; reduce them for shared KV heads.
  auto dk =
      at::empty({k.size(0), k.size(1), q.size(2), k.size(3)}, k.options());
  auto dv =
      at::empty({v.size(0), v.size(1), q.size(2), v.size(3)}, v.options());
  auto d = at::empty_like(lse);
  fmha_bwd_args a{};
  set_common(a, q, k, v, o, sq, sk, mq, mask, window);
  a.max_seqlen_k = sk ? mk : k.size(1);
  a.scale = scale;
  a.p_undrop = 1.0f;
  a.lse_ptr = lse.data_ptr();
  a.d_ptr = d.data_ptr();
  a.do_ptr = grad.data_ptr();
  a.dq_ptr = dq.data_ptr();
  a.dk_ptr = dk.data_ptr();
  a.dv_ptr = dv.data_ptr();
  SET_STRIDES(do, grad);
  SET_STRIDES(dq, dq);
  SET_STRIDES(dk, dk);
  SET_STRIDES(dv, dv);
#undef SET_STRIDES
  a.nhead_stride_lsed = lse.stride(1);
  a.batch_stride_lsed = sq ? 0 : lse.stride(0);
  fmha_bwd_traits t{};
  t.seqlen_q = a.seqlen_q;
  t.seqlen_k = a.seqlen_k;
  t.batch = a.batch;
  t.max_seqlen_q = a.max_seqlen_q;
  t.max_seqlen_k = a.max_seqlen_k;
  t.hdim_q = a.hdim_q;
  t.hdim_v = a.hdim_v;
  t.nhead_q = a.nhead_q;
  t.nhead_k = a.nhead_k;
  t.data_type = q.scalar_type() == at::kHalf ? "fp16" : "bf16";
  t.is_group_mode = sq.has_value();
  t.is_deterministic = at::globalContext().deterministicAlgorithms();
  t.mask_type = static_cast<mask_enum>(mask);
  fmha_bwd_launcher launcher(t);
  auto workspace = at::empty(
      {static_cast<int64_t>(launcher.workspace_size)},
      q.options().dtype(at::kByte));
  a.workspace_ptr = workspace.data_ptr();
  const ck_tile::stream_config stream{
      c10::cuda::getCurrentCUDAStream(q.get_device()).stream(), false};
  launcher.prepare_workspace_async(
      a.workspace_ptr,
      sq ? sq->data_ptr<int>() : nullptr,
      sk ? sk->data_ptr<int>() : nullptr,
      stream);
  TORCH_CHECK(
      launcher(a, stream) >= 0,
      "No CK Tile gfx1250 backward instance supports these inputs");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (q.size(2) != k.size(2)) {
    dk = dk.view({k.size(0),
                  k.size(1),
                  k.size(2),
                  q.size(2) / k.size(2),
                  k.size(3)})
             .sum(3);
    dv = dv.view({v.size(0),
                  v.size(1),
                  v.size(2),
                  q.size(2) / v.size(2),
                  v.size(3)})
             .sum(3);
  }
  return {dq, dk, dv};
}

} // namespace mslk::ck_tile_bridge
