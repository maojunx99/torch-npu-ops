/* Copyright 2026 The xLLM Authors.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

constexpr int32_t kExperts = 48;
constexpr int32_t kMaskTile = 1024;
constexpr int32_t kStatisticsTile = 64;
constexpr int32_t kMapTile = 256;
constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr int64_t kMaxTokenRows = kMaxIndex / kExperts - 4096;

int32_t check_ep_size(int64_t ep_size) {
  TORCH_CHECK(ep_size > 0 && kExperts % ep_size == 0,
              "ep_size must be a positive divisor of 48");
  return static_cast<int32_t>(ep_size);
}

void check_tensor(const torch::Tensor& tensor,
                  const torch::Device& device,
                  torch::ScalarType dtype,
                  const char* name) {
  TORCH_CHECK(tensor.defined() && tensor.device() == device &&
                  tensor.scalar_type() == dtype && tensor.is_contiguous(),
              name,
              " must be contiguous on the routing input device with ",
              "dtype ",
              dtype);
}

int32_t routing_rows(const torch::Tensor& matrix, int64_t expert_axis) {
  TORCH_CHECK(matrix.defined() &&
                  matrix.device().type() == c10::DeviceType::PrivateUse1 &&
                  matrix.scalar_type() == torch::kFloat32 &&
                  matrix.is_contiguous() && matrix.dim() == 2 &&
                  matrix.size(expert_axis) == kExperts,
              "EC routing requires a contiguous FP32 NPU matrix with 48 ",
              "experts on axis ",
              expert_axis);
  const auto rows = matrix.size(1 - expert_axis);
  TORCH_CHECK(rows <= kMaxTokenRows,
              "EC token count exceeds the indexing limit");
  return static_cast<int32_t>(rows);
}

void check_local_window(int64_t first_token, int64_t local_tokens) {
  TORCH_CHECK(first_token >= 0 && first_token <= kMaxIndex - kStatisticsTile &&
                  local_tokens >= 0 &&
                  local_tokens <= kMaxIndex - kStatisticsTile - first_token,
              "EC local token window is outside the kernel's indexing range");
}

int32_t check_columns(const torch::Tensor& kept_columns,
                      const torch::Device& device,
                      int32_t rows) {
  check_tensor(kept_columns, device, torch::kInt64, "kept_columns");
  TORCH_CHECK(kept_columns.dim() == 1 && kept_columns.numel() <= rows,
              "kept_columns must be a vector of at most T column indices");
  return static_cast<int32_t>(kept_columns.numel());
}

template <std::size_t N, typename... Scalars>
void launch_ec(const char* kernel_name,
               std::array<torch::Tensor, N> tensors,
               int32_t grid_x,
               int32_t grid_y,
               int32_t ep_size,
               Scalars... scalars) {
  const auto device = tensors.front().device();
  const c10::DeviceGuard guard(device);
  const char* soc = aclrtGetSocName();
  TORCH_CHECK(soc && std::string_view(soc) == "Ascend910_9382",
              "Fused EC routing currently supports Ascend910_9382");
  const auto stream = c10_npu::getCurrentNPUStream(device.index()).stream();
  at_npu::native::OpCommand::RunOpApiV2(kernel_name, [=]() -> int {
    auto& op = OperationFactory::instance().joyo_v2(kernel_name);
    const auto status =
        op.execute(stream, grid_x, grid_y, 1, [&](ArgsBuilder& args) {
          for (const auto& tensor : tensors) {
            args.add_aligned<void*>(tensor.data_ptr(), 8);
          }
          args.constructArgs(scalars..., ep_size, kExperts / ep_size);
        });
    TORCH_CHECK(status == RT_ERROR_NONE,
                "Triton launch failed for ",
                kernel_name,
                " with status ",
                status);
    return status;
  });
}

}  // namespace

EcOwnerMaskThresholds npu_ec_owner_mask_thresholds(
    const torch::Tensor& sorted_scores,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& kept_columns,
    const torch::Tensor& segment_starts,
    const torch::Tensor& segment_ends,
    int64_t first_token,
    int64_t local_tokens,
    int64_t ep_size) {
  const auto rows = routing_rows(sorted_scores, 0);
  const auto ep = check_ep_size(ep_size);
  check_local_window(first_token, local_tokens);
  const auto device = sorted_scores.device();
  const auto capacity = check_columns(kept_columns, device, rows);
  check_tensor(sorted_token_ids, device, torch::kInt64, "sorted_token_ids");
  check_tensor(segment_starts, device, torch::kInt32, "segment_starts");
  check_tensor(segment_ends, device, torch::kInt32, "segment_ends");
  TORCH_CHECK(sorted_token_ids.sizes() == sorted_scores.sizes(),
              "sorted_token_ids must have the sorted_scores shape");
  TORCH_CHECK(segment_starts.dim() == 1 && segment_starts.size(0) == 2 &&
                  segment_ends.sizes() == segment_starts.sizes(),
              "EC routing requires two segment starts and ends");

  const auto options = sorted_scores.options();
  const auto tie_options = options.dtype(torch::kInt32);
  auto mask = torch::empty({kExperts * capacity}, options.dtype(torch::kBool));
  if (rows == 0) {
    return {mask,
            torch::full(
                {2, kExperts}, std::numeric_limits<float>::infinity(), options),
            torch::zeros({2, kExperts}, tie_options)};
  }
  auto thresholds = torch::empty({2, kExperts}, options);
  auto tie = torch::empty({2, kExperts}, tie_options);
  const auto blocks = std::max(1, (capacity + kMaskTile - 1) / kMaskTile);
  launch_ec("joyo_ec_owner_mask_thresholds_f32_rt_c48",
            std::array{sorted_scores,
                       sorted_token_ids,
                       kept_columns,
                       segment_starts,
                       segment_ends,
                       mask,
                       thresholds,
                       tie},
            kExperts,
            blocks,
            ep,
            static_cast<int32_t>(first_token),
            rows,
            static_cast<int32_t>(local_tokens),
            capacity);
  return {mask, thresholds, tie};
}

EcOwnerStatistics npu_ec_owner_statistics(const torch::Tensor& gate,
                                          const torch::Tensor& thresholds,
                                          const torch::Tensor& tie_token_ids,
                                          const torch::Tensor& segment_ids,
                                          int64_t first_token,
                                          int64_t local_tokens,
                                          int64_t ep_size) {
  const auto rows = routing_rows(gate, 1);
  const auto ep = check_ep_size(ep_size);
  check_local_window(first_token, local_tokens);
  const auto device = gate.device();
  check_tensor(thresholds, device, torch::kFloat32, "thresholds");
  check_tensor(tie_token_ids, device, torch::kInt32, "tie_token_ids");
  TORCH_CHECK(thresholds.dim() == 2 && thresholds.size(0) == 2 &&
                  thresholds.size(1) == kExperts &&
                  tie_token_ids.sizes() == thresholds.sizes(),
              "thresholds and tie_token_ids must have shape [2, 48]");
  TORCH_CHECK(
      segment_ids.defined() && segment_ids.device() == device &&
          (segment_ids.scalar_type() == torch::kInt32 ||
           segment_ids.scalar_type() == torch::kInt64) &&
          segment_ids.is_contiguous() && segment_ids.dim() == 1 &&
          segment_ids.size(0) == rows,
      "segment_ids must be a contiguous int32 or int64 vector of length T");

  if (local_tokens == 0 || first_token >= rows) {
    return {torch::zeros({local_tokens}, gate.options()),
            torch::zeros({local_tokens}, gate.options())};
  }
  auto sums = torch::empty({local_tokens}, gate.options());
  auto counts = torch::empty_like(sums);
  const auto ids = segment_ids.scalar_type() == torch::kInt64
                       ? segment_ids.to(torch::kInt32)
                       : segment_ids;
  const auto local = static_cast<int32_t>(local_tokens);
  const auto blocks = (local + kStatisticsTile - 1) / kStatisticsTile;
  launch_ec("joyo_ec_owner_statistics_f32_b64_rt_c48",
            std::array{gate, thresholds, tie_token_ids, ids, sums, counts},
            blocks,
            1,
            ep,
            local,
            static_cast<int32_t>(first_token),
            rows);
  return {sums, counts};
}

EcOwnerMap npu_ec_owner_map(const torch::Tensor& gate,
                            const torch::Tensor& sorted_token_ids,
                            const torch::Tensor& kept_columns,
                            const torch::Tensor& selected_positions,
                            int64_t first_token,
                            int64_t ep_size) {
  const auto rows = routing_rows(gate, 1);
  const auto ep = check_ep_size(ep_size);
  check_local_window(first_token, 0);
  const auto device = gate.device();
  const auto capacity = check_columns(kept_columns, device, rows);
  check_tensor(sorted_token_ids, device, torch::kInt64, "sorted_token_ids");
  check_tensor(selected_positions, device, torch::kInt64, "selected_positions");
  TORCH_CHECK(sorted_token_ids.dim() == 2 &&
                  sorted_token_ids.size(0) == kExperts &&
                  sorted_token_ids.size(1) == rows,
              "sorted_token_ids must have shape [48, T]");
  TORCH_CHECK(
      selected_positions.dim() == 1 &&
          selected_positions.numel() <= kExperts * capacity &&
          selected_positions.numel() <= kMaxIndex / 2 - kMapTile,
      "selected_positions must be a vector within the routing capacity");
  const auto elements = static_cast<int32_t>(selected_positions.numel());
  const auto blocks = (elements + kMapTile - 1) / kMapTile;
  auto local_ids = torch::empty_like(selected_positions);
  auto raw_weights = torch::empty({elements}, gate.options());
  auto expert_slots = torch::empty({elements, 2}, selected_positions.options());
  auto block_counts =
      torch::empty({ep, blocks}, gate.options().dtype(torch::kInt32));
  if (elements > 0) {
    launch_ec("joyo_ec_owner_map_f32_b256_rt_c48",
              std::array{gate,
                         sorted_token_ids,
                         kept_columns,
                         selected_positions,
                         local_ids,
                         raw_weights,
                         expert_slots,
                         block_counts},
              blocks,
              1,
              ep,
              static_cast<int32_t>(first_token),
              elements,
              rows,
              capacity,
              blocks);
  }
  return {local_ids, raw_weights, expert_slots, block_counts};
}

}  // namespace xllm::kernel::npu
