/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#pragma once

#include <torch/torch.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace xllm::kernel::npu {

torch::Tensor npu_l2norm_last_dim(torch::Tensor& x, double eps = 1e-6);

// Chunk gated delta rule pipeline operators
torch::Tensor npu_chunk_local_cumsum(
    const torch::Tensor& g,
    int64_t chunk_size,
    const std::optional<torch::Tensor>& cu_seqlens);

torch::Tensor npu_chunk_scaled_dot_kkt_fwd(
    const torch::Tensor& k,
    const torch::Tensor& beta,
    const torch::Tensor& g_cumsum,
    int64_t chunk_size,
    const std::optional<torch::Tensor>& cu_seqlens);

torch::Tensor npu_solve_tril(const torch::Tensor& A,
                             int64_t chunk_size,
                             const std::optional<torch::Tensor>& cu_seqlens,
                             torch::ScalarType output_dtype);

std::pair<torch::Tensor, torch::Tensor> npu_recompute_w_u_fwd(
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& beta,
    const torch::Tensor& g_cumsum,
    const torch::Tensor& A,
    const std::optional<torch::Tensor>& cu_seqlens);

torch::Tensor npu_chunk_fwd_o(const torch::Tensor& q,
                              const torch::Tensor& k,
                              const torch::Tensor& v,
                              const torch::Tensor& h,
                              const torch::Tensor& g_cumsum,
                              float scale,
                              int64_t chunk_size,
                              const std::optional<torch::Tensor>& cu_seqlens);

void rope_inplace(torch::Tensor& x,
                  torch::Tensor& sin,
                  torch::Tensor& cos,
                  uint32_t rope_dim = 64);

std::pair<torch::Tensor, torch::Tensor> npu_fused_gdn_gating(
    torch::Tensor& A_log,
    torch::Tensor& a,
    torch::Tensor& b,
    torch::Tensor& dt_bias,
    float beta = 1.0f,
    float threshold = 20.0f);

std::pair<torch::Tensor, torch::Tensor> npu_fused_recurrent_gated_delta_rule(
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& g,
    const std::optional<torch::Tensor>& beta = std::nullopt,
    const std::optional<float>& scale = std::nullopt,
    const std::optional<torch::Tensor>& initial_state = std::nullopt,
    bool inplace_final_state = true,
    const std::optional<torch::Tensor>& cu_seqlens = std::nullopt,
    const std::optional<torch::Tensor>& ssm_state_indices = std::nullopt,
    const std::optional<torch::Tensor>& num_accepted_tokens = std::nullopt,
    bool use_qk_l2norm_in_kernel = false);

torch::Tensor npu_fused_sigmoid_gating_delta_rule_update(
    torch::Tensor& A_log,
    torch::Tensor& a,
    torch::Tensor& dt_bias,
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& b,
    torch::Tensor& initial_state_source,
    torch::Tensor& initial_state_indices,
    torch::Tensor& cu_seqlens,
    const std::optional<float>& scale = std::nullopt,
    bool use_qk_l2norm_in_kernel = false,
    float softplus_beta = 1.0f,
    float softplus_threshold = 20.0f);

std::pair<torch::Tensor, torch::Tensor> npu_chunk_gated_delta_rule(
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& v,
    torch::Tensor& g,
    torch::Tensor& beta,
    const std::optional<float>& scale = std::nullopt,
    const std::optional<torch::Tensor>& initial_state = std::nullopt,
    bool output_final_state = false,
    const std::optional<torch::Tensor>& cu_seqlens = std::nullopt,
    bool head_first = false,
    bool use_qk_l2norm_in_kernel = false);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
npu_chunk_gated_delta_rule_fwd_h(
    torch::Tensor& k,
    torch::Tensor& w,
    torch::Tensor& u,
    const std::optional<torch::Tensor>& g = std::nullopt,
    const std::optional<torch::Tensor>& initial_state = std::nullopt,
    bool output_final_state = false,
    int64_t chunk_size = 64,
    bool save_new_value = true,
    const std::optional<torch::Tensor>& cu_seqlens = std::nullopt,
    const std::optional<torch::Tensor>& chunk_offsets = std::nullopt);

torch::Tensor layer_norm_fwd(
    torch::Tensor& x,
    torch::Tensor& weight,
    torch::Tensor& bias,
    double eps,
    const std::optional<torch::Tensor>& z = std::nullopt,
    int64_t group_size = -1,
    bool norm_before_gate = true,
    bool is_rms_norm = false);

// Fused BF16 RMSNorm on contiguous NPU inputs with shape [T, 6144] or
// [B, T, 6144]. The current specialization is Ascend910_9382 with eps=1e-6.
// Indexed coefficients are [N, 6144] tables. row_ids is contiguous int64
// with one valid table index per flattened input row.
// Modulation applies normalized * (1 + scale[row_id]) + shift[row_id].
torch::Tensor npu_indexed_rmsnorm_modulate(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           const torch::Tensor& scale,
                                           const torch::Tensor& shift,
                                           const torch::Tensor& row_ids,
                                           double eps = 1e-6);

torch::Tensor npu_rmsnorm_add(const torch::Tensor& input,
                              const torch::Tensor& weight,
                              const torch::Tensor& residual,
                              double eps = 1e-6);

torch::Tensor npu_indexed_rmsnorm_gate_add(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           const torch::Tensor& gate,
                                           const torch::Tensor& residual,
                                           const torch::Tensor& row_ids,
                                           double eps = 1e-6);

// Both two-norm variants return {post-add residual, final output}.
std::pair<torch::Tensor, torch::Tensor> npu_rmsnorm_add_rmsnorm(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& residual,
    const torch::Tensor& next_weight,
    double eps = 1e-6);

std::pair<torch::Tensor, torch::Tensor>
npu_indexed_rmsnorm_gate_add_rmsnorm_modulate(const torch::Tensor& input,
                                              const torch::Tensor& weight,
                                              const torch::Tensor& gate,
                                              const torch::Tensor& residual,
                                              const torch::Tensor& next_weight,
                                              const torch::Tensor& scale,
                                              const torch::Tensor& shift,
                                              const torch::Tensor& row_ids,
                                              double eps = 1e-6);

// For each assignment, return raw_weight / max(weight_sum[token], 1e-9)
// multiplied by sqrt_count[assignment_count[token]]. The tensors are
// contiguous on the same Ascend910_9382 device. token_ids is int64, and
// the remaining tensors are FP32. IDs must index the per-token vectors,
// and counts must be nonnegative integers within the sqrt_count table.
// The caller can reuse the lookup table across layers or requests.
torch::Tensor npu_ec_normalize_weights(const torch::Tensor& token_ids,
                                       const torch::Tensor& raw_weights,
                                       const torch::Tensor& weight_sums,
                                       const torch::Tensor& assignment_counts,
                                       const torch::Tensor& sqrt_count);

struct EcOwnerMaskThresholds {
  torch::Tensor owner_mask;
  torch::Tensor thresholds;
  torch::Tensor tie_token_ids;
};

struct EcOwnerStatistics {
  torch::Tensor weight_sums;
  torch::Tensor assignment_counts;
};

struct EcOwnerMap {
  torch::Tensor local_token_ids;
  torch::Tensor raw_weights;
  torch::Tensor expert_slots;
  torch::Tensor block_counts;
};

// EC routing for 48 experts split evenly in contiguous groups over ep_size
// ranks, and two token segments on Ascend910_9382. Inputs are contiguous NPU
// tensors on the same device. Tensor contents must satisfy the index ranges
// below. Callers can reuse the routing metadata without a host readback.
// The sorted [48, T] FP32 scores and int64 token IDs come from sorting
// gate[token, expert] - 2 * segment_id in descending order with token-order
// tie breaks. kept_columns holds int64 indices into the sorted columns.
// segment_starts and segment_ends are two-element int32 vectors of half-open
// kept ranges inside [0, T]. Returns a flat expert-major mask and [2, 48]
// FP32 thresholds and int32 tie token IDs.
EcOwnerMaskThresholds npu_ec_owner_mask_thresholds(
    const torch::Tensor& sorted_scores,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& kept_columns,
    const torch::Tensor& segment_starts,
    const torch::Tensor& segment_ends,
    int64_t first_token,
    int64_t local_tokens,
    int64_t ep_size);

// gate is the unadjusted [T, 48] FP32 tensor. segment_ids is an int32 or int64
// vector of length T with values in {0, 1}. Int64 IDs are converted to int32
// before launch. The FP32 outputs have local_tokens elements, with zero
// statistics for padded rows outside T.
EcOwnerStatistics npu_ec_owner_statistics(const torch::Tensor& gate,
                                          const torch::Tensor& thresholds,
                                          const torch::Tensor& tie_token_ids,
                                          const torch::Tensor& segment_ids,
                                          int64_t first_token,
                                          int64_t local_tokens,
                                          int64_t ep_size);

// selected_positions is a flat int64 vector of true indices in owner_mask.
// Returns local token IDs, raw gate weights, int64 [local_expert, slot] pairs
// and int32 counts with shape [ep_size, ceil(selected_positions.numel()/256)].
EcOwnerMap npu_ec_owner_map(const torch::Tensor& gate,
                            const torch::Tensor& sorted_token_ids,
                            const torch::Tensor& kept_columns,
                            const torch::Tensor& selected_positions,
                            int64_t first_token,
                            int64_t ep_size);

torch::Tensor npu_causal_conv1d_update(
    torch::Tensor& x,
    torch::Tensor& conv_state,
    torch::Tensor& weight,
    bool activation = true,
    const std::optional<torch::Tensor>& bias = std::nullopt,
    const std::optional<torch::Tensor>& cache_seqlens = std::nullopt,
    const std::optional<torch::Tensor>& conv_state_indices = std::nullopt,
    const std::optional<torch::Tensor>& num_accepted_tokens = std::nullopt,
    const std::optional<torch::Tensor>& query_start_loc = std::nullopt,
    int32_t max_query_len = -1,
    const std::optional<torch::Tensor>& intermediate_conv_window = std::nullopt,
    int32_t pad_slot_id = -1,
    bool validate_data = false);

torch::Tensor npu_causal_conv1d_update_v2(
    torch::Tensor& x,
    torch::Tensor& conv_state,
    torch::Tensor& weight,
    bool activation = true,
    const std::optional<torch::Tensor>& bias = std::nullopt,
    const std::optional<torch::Tensor>& conv_state_indices = std::nullopt,
    const std::optional<torch::Tensor>& query_start_loc = std::nullopt,
    int32_t max_query_len = -1,
    int32_t pad_slot_id = -1,
    const std::optional<torch::Tensor>& block_idx_last_scheduled_token =
        std::nullopt,
    const std::optional<torch::Tensor>& initial_state_idx = std::nullopt,
    bool validate_data = false,
    const std::optional<torch::Tensor>& num_accepted_tokens = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
npu_fused_qkvzba_split_reshape_cat(torch::Tensor& mixed_qkvz,
                                   torch::Tensor& mixed_ba,
                                   int32_t num_heads_qk,
                                   int32_t num_heads_v,
                                   int32_t head_qk,
                                   int32_t head_v);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
npu_split_rmsnorm_rope(torch::Tensor& input,
                       torch::Tensor& sin,
                       torch::Tensor& cos,
                       torch::Tensor& q_weight,
                       torch::Tensor& k_weight,
                       int64_t q_hidden_size,
                       int64_t kv_hidden_size,
                       int64_t head_dim,
                       double eps,
                       const std::optional<torch::Tensor>& q_bias = std::nullopt,
                       const std::optional<torch::Tensor>& k_bias = std::nullopt,
                       bool bias = false);

}  // namespace xllm::kernel::npu
