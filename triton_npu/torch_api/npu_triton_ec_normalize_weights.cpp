/* Copyright 2026 The xLLM Authors.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <limits>
#include <string_view>

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {

torch::Tensor npu_ec_normalize_weights(const torch::Tensor& token_ids,
                                       const torch::Tensor& raw_weights,
                                       const torch::Tensor& weight_sums,
                                       const torch::Tensor& assignment_counts,
                                       const torch::Tensor& sqrt_count) {
  TORCH_CHECK(token_ids.defined() &&
                  token_ids.device().type() == c10::DeviceType::PrivateUse1 &&
                  token_ids.scalar_type() == torch::kInt64 &&
                  token_ids.is_contiguous(),
              "token_ids must be a contiguous int64 NPU tensor");
  for (const auto* operand :
       {&raw_weights, &weight_sums, &assignment_counts, &sqrt_count}) {
    TORCH_CHECK(operand->defined() && operand->device() == token_ids.device() &&
                    operand->scalar_type() == torch::kFloat32 &&
                    operand->is_contiguous(),
                "Weights, statistics and lookup table must be contiguous FP32 ",
                "tensors on the token_ids device");
  }
  TORCH_CHECK(raw_weights.sizes() == token_ids.sizes(),
              "raw_weights and token_ids must have the same shape");
  TORCH_CHECK(weight_sums.dim() == 1 &&
                  weight_sums.sizes() == assignment_counts.sizes(),
              "weight_sums and assignment_counts must be matching vectors");
  TORCH_CHECK(sqrt_count.dim() == 1 && sqrt_count.numel() > 0,
              "sqrt_count must be a nonempty vector");
  TORCH_CHECK(token_ids.numel() == 0 || weight_sums.numel() > 0,
              "Per-token statistics must be nonempty for nonempty assignments");
  TORCH_CHECK(token_ids.numel() <= std::numeric_limits<int32_t>::max() - 4096 &&
                  weight_sums.numel() <= std::numeric_limits<int32_t>::max() &&
                  sqrt_count.numel() <= std::numeric_limits<int32_t>::max(),
              "EC normalization input exceeds the kernel's indexing limit");

  const c10::DeviceGuard guard(token_ids.device());
  const char* soc = aclrtGetSocName();
  TORCH_CHECK(soc && std::string_view(soc) == "Ascend910_9382",
              "Fused EC normalization currently supports Ascend910_9382");
  auto output = torch::empty_like(raw_weights);
  const auto elements = static_cast<int32_t>(token_ids.numel());
  if (elements == 0) {
    return output;
  }

  constexpr const char* kKernelName = "joyo_ec_normalize_f32_b1024_c48";
  constexpr int32_t kBlocks = 48;
  const auto stream =
      c10_npu::getCurrentNPUStream(token_ids.device().index()).stream();
  at_npu::native::OpCommand::RunOpApiV2(kKernelName, [=]() -> int {
    auto& op = OperationFactory::instance().joyo_v2(kKernelName);
    const auto status =
        op.execute(stream, kBlocks, 1, 1, [&](ArgsBuilder& args) {
          args.constructArgs(token_ids.data_ptr(),
                             raw_weights.data_ptr(),
                             weight_sums.data_ptr(),
                             assignment_counts.data_ptr(),
                             sqrt_count.data_ptr(),
                             output.data_ptr(),
                             elements);
        });
    TORCH_CHECK(status == RT_ERROR_NONE,
                "Triton launch failed for ",
                kKernelName,
                " with status ",
                status);
    return status;
  });
  return output;
}

}  // namespace xllm::kernel::npu
