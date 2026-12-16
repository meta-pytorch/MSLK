/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <ATen/ATen.h>
#include <torch/library.h>

namespace mslk::ck_tile_bridge {
using OptionalTensor = std::optional<at::Tensor>;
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
    double scale);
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
    double scale);

std::tuple<at::Tensor, at::Tensor> forward_meta(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const OptionalTensor&,
    const OptionalTensor&,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    double) {
  return {
      at::empty_symint(
          {q.sym_size(0), q.sym_size(1), q.sym_size(2), v.sym_size(3)},
          q.options()),
      at::empty_symint(
          {q.sym_size(0), q.sym_size(2), q.sym_size(1)},
          q.options().dtype(at::kFloat))};
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> backward_meta(
    const at::Tensor&,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor&,
    const at::Tensor&,
    const OptionalTensor&,
    const OptionalTensor&,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    double) {
  return {
      at::empty_symint(q.sym_sizes(), q.options()),
      at::empty_symint(k.sym_sizes(), k.options()),
      at::empty_symint(v.sym_sizes(), v.options())};
}
} // namespace mslk::ck_tile_bridge

using namespace mslk::ck_tile_bridge;

TORCH_LIBRARY_FRAGMENT(mslk, m) {
  m.def(
      "ck_tile_forward(Tensor q, Tensor k, Tensor v, Tensor? seqstart_q, "
      "Tensor? seqstart_k, int max_seqlen_q, int max_seqlen_k, int mask, int "
      "window, float scale) -> (Tensor, Tensor)");
  m.def(
      "ck_tile_backward(Tensor grad, Tensor q, Tensor k, Tensor v, Tensor "
      "output, Tensor lse, Tensor? seqstart_q, Tensor? seqstart_k, int "
      "max_seqlen_q, int max_seqlen_k, int mask, int window, float scale) -> "
      "(Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(mslk, CUDA, m) {
  m.impl("ck_tile_forward", TORCH_FN(forward));
  m.impl("ck_tile_backward", TORCH_FN(backward));
}
TORCH_LIBRARY_IMPL(mslk, Meta, m) {
  m.impl("ck_tile_forward", TORCH_FN(forward_meta));
  m.impl("ck_tile_backward", TORCH_FN(backward_meta));
}
