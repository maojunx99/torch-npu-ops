# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Compile the Joyo kernels through the standard Triton AOT test run."""

import pytest
import torch
import torch_npu  # noqa: F401

import joyo_v2 as joyo


def test_joyo_rms():
    rows, width, cores = 7, 6144, 4
    x = torch.ones((rows, width), device="npu", dtype=torch.bfloat16)
    residual = torch.full_like(x, 0.5)
    weight = torch.ones_like(x[0])
    table = torch.full((2, width), 0.5, device=x.device, dtype=x.dtype)
    shift = torch.full_like(table, 0.25)
    sample = torch.arange(rows, device=x.device, dtype=torch.int64) % 2
    hidden, output = torch.empty_like(x), torch.empty_like(x)

    for kernel, second, expected, expected_hidden, multibuffer in (
        (joyo.joyo_rms_modulate_d6144, shift, 1.75, None, False),
        (joyo.joyo_rms_gate_residual_d6144, table, 1.0, None, False),
        (joyo.joyo_rms_sandwich_d6144, table, 1.75, 1.0, False),
        (joyo.joyo_rms_residual_d6144, table, 1.5, None, True),
        (joyo.joyo_rms_residual_rms_d6144, table, 1.0, 1.5, True),
    ):
        kernel[(cores,)](
            x, residual, weight, weight, table, second, shift, sample,
            hidden, output, rows, width, width, width, cores,
            enable_fp_fusion=False, multibuffer=multibuffer,
        )
        assert torch.all(output == expected).item()
        if expected_hidden is not None:
            assert torch.all(hidden == expected_hidden).item()


@pytest.mark.parametrize("owners", [8, 16, 24, 48])
def test_joyo_ec_routing(owners):
    rows, local_rows, experts, first, capacity = 32, 16, 48, 3, 8
    local_experts = experts // owners
    ep_args = (owners, local_experts)

    values = torch.zeros((experts, rows), device="npu", dtype=torch.float32)
    device = values.device
    indices = torch.arange(rows, device=device, dtype=torch.int64).repeat(experts, 1)
    columns = torch.arange(first, first + capacity, device=device, dtype=torch.int64)
    starts = torch.tensor([0, 16], device=device, dtype=torch.int32)
    ends = torch.tensor([16, rows], device=device, dtype=torch.int32)
    mask = torch.empty(experts * capacity, device=device, dtype=torch.bool)
    threshold = torch.empty((2, experts), device=device, dtype=torch.float32)
    tie = torch.empty((2, experts), device=device, dtype=torch.int32)
    joyo.joyo_ec_owner_mask_thresholds_f32_rt_c48[(experts, 1)](
        values, indices, columns, starts, ends, mask, threshold, tie,
        first, rows, local_rows, capacity, *ep_args, enable_fp_fusion=True,
    )
    assert torch.all(mask).item()

    gate = torch.full((rows, experts), 0.25, device=device, dtype=torch.float32)
    sample = torch.zeros(rows, device=device, dtype=torch.int32)
    sums = torch.empty(local_rows, device=device, dtype=torch.float32)
    counts = torch.empty_like(sums)
    joyo.joyo_ec_owner_statistics_f32_b64_rt_c48[(1,)](
        gate, threshold, tie, sample, sums, counts, local_rows, first, rows,
        *ep_args, enable_fp_fusion=True,
    )
    assert torch.all(sums == 12.0).item()
    assert torch.all(counts == experts).item()

    elements = experts * capacity
    blocks = (elements + 255) // 256
    positions = torch.arange(elements, device=device, dtype=torch.int64)
    local_ids = torch.empty_like(positions)
    raw = torch.empty(elements, device=device, dtype=torch.float32)
    metadata = torch.empty((elements, 2), device=device, dtype=torch.int64)
    block_counts = torch.empty((owners, blocks), device=device, dtype=torch.int32)
    joyo.joyo_ec_owner_map_f32_b256_rt_c48[(blocks,)](
        gate, indices, columns, positions, local_ids, raw, metadata, block_counts,
        first, elements, rows, capacity, blocks, *ep_args,
        enable_fp_fusion=True,
    )
    assert torch.equal(local_ids, positions % capacity)
    assert torch.equal(metadata[:, 0], positions // capacity % local_experts)
    assert torch.equal(metadata[:, 1], positions % capacity)
    assert torch.all(raw == 0.25).item()
    assert torch.all(block_counts.sum(dim=1) == local_experts * capacity).item()


def test_joyo_ec_normalize():
    rows, elements = 13, 129
    ids = torch.arange(elements, device="npu", dtype=torch.int64) % rows
    sums = torch.full((rows,), 2.0, device="npu", dtype=torch.float32)
    counts = torch.full_like(sums, 4.0)
    raw = torch.full((elements,), 0.25, device="npu", dtype=torch.float32)
    sqrt_counts = torch.arange(49, device="npu", dtype=torch.float32).sqrt()
    output = torch.empty_like(raw)
    joyo.joyo_ec_normalize_f32_b1024_c48[(48,)](
        ids, raw, sums, counts, sqrt_counts, output, elements,
        enable_fp_fusion=False, multibuffer=False,
    )
    assert torch.equal(output, raw)
