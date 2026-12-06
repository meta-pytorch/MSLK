/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <limits>

namespace mslk::ck_tile_bridge {
using OptionalTensor = std::optional<at::Tensor>;

inline void check_matrix_span(int64_t rows, int64_t row_stride, int64_t dim) {
  const auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(row_stride == 0 || rows - 1 <= (limit - dim) / row_stride,
              "CK Tile per-head span must fit int32");
}

inline void check_output_strides(const at::Tensor& x, int64_t heads,
                                  const OptionalTensor& seqstart,
                                  int64_t max_seqlen) {
  const auto limit = std::numeric_limits<int>::max();
  const auto dim = x.size(3);
  TORCH_CHECK(heads <= limit / dim,
              "CK Tile output strides must fit int32");
  const auto row_stride = heads * dim;
  TORCH_CHECK(seqstart || x.size(1) <= limit / row_stride,
              "CK Tile output strides must fit int32");
  check_matrix_span(seqstart ? max_seqlen : x.size(1), row_stride, dim);
}

inline void check_tensor(const at::Tensor& x, const at::Tensor& q) {
  TORCH_CHECK(x.is_cuda() && x.device() == q.device(),
              "CK Tile tensors must be on the same GPU");
  TORCH_CHECK(x.scalar_type() == q.scalar_type(),
              "CK Tile tensor dtype mismatch");
  TORCH_CHECK(x.dim() == 4 && x.stride(3) == 1,
              "CK Tile expects BMHK tensors with contiguous head dimensions");
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(x.size(i) <= std::numeric_limits<int>::max() &&
                    x.stride(i) >= 0 &&
                    x.stride(i) <= std::numeric_limits<int>::max(),
                "CK Tile dimensions and strides must fit int32");
  }
}

inline void check_inputs(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, const OptionalTensor& sq,
                         const OptionalTensor& sk, int64_t mq, int64_t mk,
                         int64_t mask, int64_t window, double scale) {
  TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
              "CK Tile supports fp16 and bf16");
  check_tensor(q, q);
  check_tensor(k, q);
  check_tensor(v, q);
  TORCH_CHECK(q.size(0) == k.size(0) && k.size(0) == v.size(0));
  TORCH_CHECK(k.size(1) == v.size(1) && k.size(2) == v.size(2));
  TORCH_CHECK(k.size(2) > 0 && q.size(2) > 0 && q.size(2) % k.size(2) == 0);
  TORCH_CHECK(q.size(3) == k.size(3) && q.size(3) == v.size(3));
  TORCH_CHECK(
      q.size(3) > 0 && q.size(3) <= 256 && q.size(3) % 8 == 0,
      "CK Tile requires equal head dimensions, multiples of 8 up to 256");
  TORCH_CHECK(q.size(0) > 0 && q.size(1) > 0 && k.size(1) > 0,
              "CK Tile requires nonempty sequences");
  TORCH_CHECK(mask >= 0 && mask <= 2 && window >= 0 &&
              window <= std::numeric_limits<int>::max());
  TORCH_CHECK(std::isfinite(scale) && scale > 0,
              "CK Tile requires a positive finite scale");
  TORCH_CHECK(sq.has_value() == sk.has_value());
  if (sq) {
    TORCH_CHECK(q.size(0) == 1 && mq > 0 && mk > 0 && mq <= q.size(1) &&
                mk <= k.size(1));
    for (const auto& s : {*sq, *sk}) {
      TORCH_CHECK(s.device() == q.device() && s.scalar_type() == at::kInt &&
                      s.dim() == 1 && s.is_contiguous() && s.numel() >= 2,
                  "CK Tile seqstart must be contiguous GPU int32 vectors");
    }
    TORCH_CHECK(sq->numel() == sk->numel());
  }
  check_matrix_span(sq ? mq : q.size(1), q.stride(1), q.size(3));
  check_matrix_span(sk ? mk : k.size(1), k.stride(1), k.size(3));
  check_matrix_span(sk ? mk : v.size(1), v.stride(1), v.size(3));
}

template <class Args>
void set_common(Args& a, const at::Tensor& q, const at::Tensor& k,
                const at::Tensor& v, const at::Tensor& o,
                const OptionalTensor& sq, const OptionalTensor& sk, int64_t mq,
                int64_t mask, int64_t window) {
  a.q_ptr = q.data_ptr();
  a.k_ptr = k.data_ptr();
  a.v_ptr = v.data_ptr();
  a.o_ptr = o.data_ptr();
  a.seqstart_q_ptr = sq ? sq->data_ptr() : nullptr;
  a.seqstart_k_ptr = sk ? sk->data_ptr() : nullptr;
  a.seqlen_q = q.size(1);
  a.seqlen_k = k.size(1);
  a.batch = sq ? sq->numel() - 1 : q.size(0);
  a.max_seqlen_q = sq ? mq : q.size(1);
  a.hdim_q = q.size(3);
  a.hdim_v = v.size(3);
  a.nhead_q = q.size(2);
  a.nhead_k = k.size(2);
#define SET_STRIDES(name, tensor)           \
  a.stride_##name = tensor.stride(1);       \
  a.nhead_stride_##name = tensor.stride(2); \
  a.batch_stride_##name = sq ? 0 : tensor.stride(0)
  SET_STRIDES(q, q);
  SET_STRIDES(k, k);
  SET_STRIDES(v, v);
  SET_STRIDES(o, o);
  a.mask_type = mask;
  a.window_size_left = window > 0 ? window - 1 : -1;
  a.window_size_right = mask == 0 ? -1 : 0;
}

}  // namespace mslk::ck_tile_bridge
