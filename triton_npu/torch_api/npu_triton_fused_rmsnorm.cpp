/* Copyright 2026 The xLLM Authors.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kHiddenSize = 6144;
constexpr int32_t kMaxBlocks = 48;

void check_bf16(const torch::Tensor& value,
                const torch::Tensor& input,
                const char* name) {
  TORCH_CHECK(value.defined() && value.device() == input.device() &&
                  value.scalar_type() == torch::kBFloat16,
              name,
              " must be BF16 on the input device");
}

void check_weight(const torch::Tensor& weight, const torch::Tensor& input) {
  check_bf16(weight, input, "RMSNorm weight");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == kHiddenSize &&
                  weight.is_contiguous(),
              "RMSNorm weight must be contiguous with shape [6144]");
}

int32_t table_stride(const torch::Tensor& table, const torch::Tensor& input) {
  check_bf16(table, input, "Modulation table");
  TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 &&
                  table.size(1) == kHiddenSize && table.stride(1) == 1 &&
                  table.stride(0) >= kHiddenSize &&
                  table.stride(0) <= std::numeric_limits<int32_t>::max(),
              "Modulation table must have shape [N, 6144] and contiguous rows");
  return static_cast<int32_t>(table.stride(0));
}

std::pair<torch::Tensor, torch::Tensor> run_fused_rmsnorm(
    const char* kernel_name,
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    const torch::Tensor& next_weight,
    const torch::Tensor& first,
    const torch::Tensor& second,
    const torch::Tensor& third,
    const torch::Tensor& row_ids,
    double eps,
    bool two_outputs) {
  TORCH_CHECK(input.defined() &&
                  input.device().type() == c10::DeviceType::PrivateUse1 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  (input.dim() == 2 || input.dim() == 3) &&
                  input.size(-1) == kHiddenSize && input.is_contiguous(),
              "Fused RMSNorm requires a contiguous BF16 NPU input with ",
              "shape [T, 6144] or [B, T, 6144]");
  TORCH_CHECK(static_cast<float>(eps) == 1e-6f,
              "The fused RMSNorm specialization requires eps=1e-6");
  TORCH_CHECK(input.numel() <= std::numeric_limits<int32_t>::max() -
                                   kMaxBlocks * kHiddenSize,
              "Fused RMSNorm input exceeds the kernel's indexing limit");
  check_weight(weight, input);
  check_weight(next_weight, input);
  check_bf16(residual, input, "Residual");
  TORCH_CHECK(residual.sizes() == input.sizes() && residual.is_contiguous(),
              "Residual must be contiguous and match the input shape");

  const auto rows = static_cast<int32_t>(input.numel() / kHiddenSize);
  int32_t first_stride = 0;
  int32_t second_stride = 0;
  int32_t third_stride = 0;
  if (row_ids.defined()) {
    TORCH_CHECK(row_ids.device() == input.device() &&
                    row_ids.scalar_type() == torch::kInt64 &&
                    row_ids.dim() == 1 && row_ids.size(0) == rows &&
                    row_ids.is_contiguous(),
                "row_ids must contain one contiguous int64 index per row");
    first_stride = table_stride(first, input);
    second_stride = table_stride(second, input);
    third_stride = table_stride(third, input);
  }

  const c10::DeviceGuard guard(input.device());
  const char* soc = aclrtGetSocName();
  TORCH_CHECK(soc && std::string_view(soc) == "Ascend910_9382",
              "Fused RMSNorm currently supports Ascend910_9382");
  auto output = torch::empty_like(input);
  auto hidden = two_outputs ? torch::empty_like(input) : output;
  if (rows == 0) {
    return {hidden, output};
  }

  const auto blocks = std::min(rows, kMaxBlocks);
  const auto stream =
      c10_npu::getCurrentNPUStream(input.device().index()).stream();
  const std::array<torch::Tensor, 10> operands{input,
                                               residual,
                                               weight,
                                               next_weight,
                                               first,
                                               second,
                                               third,
                                               row_ids,
                                               hidden,
                                               output};
  at_npu::native::OpCommand::RunOpApiV2(kernel_name, [=]() -> int {
    auto& op = OperationFactory::instance().joyo_v2(kernel_name);
    const auto status =
        op.execute(stream, blocks, 1, 1, [&](ArgsBuilder& args) {
          for (const auto& operand : operands) {
            args.add_aligned<void*>(
                operand.defined() ? operand.data_ptr() : nullptr, 8);
          }
          args.constructArgs(
              rows, first_stride, second_stride, third_stride, blocks);
        });
    TORCH_CHECK(status == RT_ERROR_NONE,
                "Triton launch failed for ",
                kernel_name,
                " with status ",
                status);
    return status;
  });
  return {hidden, output};
}

}  // namespace

torch::Tensor npu_indexed_rmsnorm_modulate(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           const torch::Tensor& scale,
                                           const torch::Tensor& shift,
                                           const torch::Tensor& row_ids,
                                           double eps) {
  TORCH_CHECK(row_ids.defined(), "Indexed RMSNorm requires row_ids");
  return run_fused_rmsnorm("joyo_rms_modulate_d6144",
                           input,
                           input,
                           weight,
                           weight,
                           scale,
                           shift,
                           scale,
                           row_ids,
                           eps,
                           false)
      .second;
}

torch::Tensor npu_rmsnorm_add(const torch::Tensor& input,
                              const torch::Tensor& weight,
                              const torch::Tensor& residual,
                              double eps) {
  return run_fused_rmsnorm("joyo_rms_residual_d6144",
                           input,
                           residual,
                           weight,
                           weight,
                           {},
                           {},
                           {},
                           {},
                           eps,
                           false)
      .second;
}

torch::Tensor npu_indexed_rmsnorm_gate_add(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           const torch::Tensor& gate,
                                           const torch::Tensor& residual,
                                           const torch::Tensor& row_ids,
                                           double eps) {
  TORCH_CHECK(row_ids.defined(), "Indexed RMSNorm requires row_ids");
  return run_fused_rmsnorm("joyo_rms_gate_residual_d6144",
                           input,
                           residual,
                           weight,
                           weight,
                           gate,
                           gate,
                           gate,
                           row_ids,
                           eps,
                           false)
      .second;
}

std::pair<torch::Tensor, torch::Tensor> npu_rmsnorm_add_rmsnorm(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& residual,
    const torch::Tensor& next_weight,
    double eps) {
  return run_fused_rmsnorm("joyo_rms_residual_rms_d6144",
                           input,
                           residual,
                           weight,
                           next_weight,
                           {},
                           {},
                           {},
                           {},
                           eps,
                           true);
}

std::pair<torch::Tensor, torch::Tensor>
npu_indexed_rmsnorm_gate_add_rmsnorm_modulate(const torch::Tensor& input,
                                              const torch::Tensor& weight,
                                              const torch::Tensor& gate,
                                              const torch::Tensor& residual,
                                              const torch::Tensor& next_weight,
                                              const torch::Tensor& scale,
                                              const torch::Tensor& shift,
                                              const torch::Tensor& row_ids,
                                              double eps) {
  TORCH_CHECK(row_ids.defined(), "Indexed RMSNorm requires row_ids");
  return run_fused_rmsnorm("joyo_rms_sandwich_d6144",
                           input,
                           residual,
                           weight,
                           next_weight,
                           gate,
                           scale,
                           shift,
                           row_ids,
                           eps,
                           true);
}

}  // namespace xllm::kernel::npu
