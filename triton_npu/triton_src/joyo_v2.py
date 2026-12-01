# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Triton fused RMSNorm and expert-choice routing for Ascend910_9382.

Keep staged BF16 rounding, FP32 reduction order and runtime scalar ABI.
"""
from functools import lru_cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl


__all__ = [
    "supports_device",
    "indexed_rmsnorm_modulate",
    "rmsnorm_add",
    "indexed_rmsnorm_gate_add",
    "rmsnorm_add_rmsnorm",
    "indexed_rmsnorm_gate_add_rmsnorm_modulate",
    "ec_normalize_weights",
    "ec_owner_mask_thresholds",
    "ec_owner_statistics",
    "ec_owner_map",
]


@triton.jit
def _inverse(a: tl.tensor, b: tl.tensor, c: tl.tensor) -> tl.tensor:
    total = tl.sum(a * a + c * c + b * b, axis=1)
    return tl.rsqrt(total * (1.0 / 6144) + 1e-06)


@triton.jit
def _normalized(value: tl.tensor, weight: tl.tensor, inverse: tl.tensor) -> tl.tensor:
    return (
        (value * inverse[:, None] * weight[None, :].to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )


@triton.jit
def _affine_chunk(
    value: tl.tensor,
    weight: tl.tensor,
    inverse: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    sample: tl.tensor,
    column: tl.tensor,
    active: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
) -> tl.tensor:
    normalized = _normalized(value, weight, inverse)
    scale = tl.load(
        FIRST + sample[:, None] * first_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    shift = tl.load(
        SECOND + sample[:, None] * second_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    product = (normalized * factor).to(tl.bfloat16).to(tl.float32)
    return (product + shift).to(tl.bfloat16)


@triton.jit
def _gate_chunk(
    value: tl.tensor,
    weight: tl.tensor,
    inverse: tl.tensor,
    FIRST: tl.tensor,
    RESIDUAL: tl.tensor,
    sample: tl.tensor,
    position: tl.tensor,
    column: tl.tensor,
    active: tl.tensor,
    first_stride: tl.tensor,
) -> tl.tensor:
    normalized = _normalized(value, weight, inverse)
    gate = tl.load(
        FIRST + sample[:, None] * first_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    residual = tl.load(RESIDUAL + position, mask=active, other=0).to(tl.float32)
    product = (normalized * gate).to(tl.bfloat16).to(tl.float32)
    return (residual + product).to(tl.bfloat16).to(tl.float32)


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def _rms_indexed_tiled(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
    KIND: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    column = tl.arange(0, 2048)
    local_rows = tl.arange(0, TILE)
    rows_per_core = tl.cdiv(rows, cores)
    start = tl.program_id(0) * rows_per_core
    w0 = tl.load(W + column)
    w1 = tl.load(W + column + 2048)
    w2 = tl.load(W + column + 4096)
    for iteration in range(tl.cdiv(rows_per_core, TILE)):
        row = start + iteration * TILE + local_rows
        active_row = (row < rows) & (row < start + rows_per_core)
        active = active_row[:, None]
        position = row[:, None] * 6144 + column[None, :]
        sample = tl.load(IDS + row, mask=active_row, other=0)
        a = tl.load(X + position, mask=active, other=0).to(tl.float32)
        b = tl.load(X + position + 2048, mask=active, other=0).to(tl.float32)
        c = tl.load(X + position + 4096, mask=active, other=0).to(tl.float32)
        inverse = _inverse(a, b, c)
        if KIND == 0:
            tl.store(
                Y + position,
                _affine_chunk(
                    a,
                    w0,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
            tl.store(
                Y + position + 2048,
                _affine_chunk(
                    b,
                    w1,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column + 2048,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
            tl.store(
                Y + position + 4096,
                _affine_chunk(
                    c,
                    w2,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column + 4096,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
        else:
            ha = _gate_chunk(
                a,
                w0,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position,
                column,
                active,
                first_stride,
            )
            hb = _gate_chunk(
                b,
                w1,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position + 2048,
                column + 2048,
                active,
                first_stride,
            )
            hc = _gate_chunk(
                c,
                w2,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position + 4096,
                column + 4096,
                active,
                first_stride,
            )
            if KIND == 1:
                tl.store(Y + position, ha, mask=active)
                tl.store(Y + position + 2048, hb, mask=active)
                tl.store(Y + position + 4096, hc, mask=active)
            else:
                tl.store(H + position, ha, mask=active)
                tl.store(H + position + 2048, hb, mask=active)
                tl.store(H + position + 4096, hc, mask=active)
                next_inverse = _inverse(ha, hb, hc)
                n0 = tl.load(NEXT_W + column)
                n1 = tl.load(NEXT_W + column + 2048)
                n2 = tl.load(NEXT_W + column + 4096)
                tl.store(
                    Y + position,
                    _affine_chunk(
                        ha,
                        n0,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )
                tl.store(
                    Y + position + 2048,
                    _affine_chunk(
                        hb,
                        n1,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column + 2048,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )
                tl.store(
                    Y + position + 4096,
                    _affine_chunk(
                        hc,
                        n2,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column + 4096,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def joyo_rms_modulate_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        0,
        1,
    )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def joyo_rms_gate_residual_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        1,
        1,
    )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def joyo_rms_sandwich_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        2,
        1,
    )


@triton.jit(
    do_not_specialize=["elements"],
    do_not_specialize_on_alignment=["IDS", "RAW_WEIGHTS"],
)
def joyo_ec_normalize_f32_b1024_c48(
    IDS: tl.tensor,
    RAW_WEIGHTS: tl.tensor,
    SUMS: tl.tensor,
    COUNTS: tl.tensor,
    SQRT_COUNTS: tl.tensor,
    OUTPUT: tl.tensor,
    elements: tl.tensor,
) -> None:
    per_core = tl.cdiv(elements, 48)
    start = tl.program_id(0) * per_core
    lane = tl.arange(0, 1024)
    for iteration in range(tl.cdiv(per_core, 1024)):
        position = start + iteration * 1024 + lane
        active = (position < elements) & (position < start + per_core)
        token = tl.load(IDS + position, mask=active, other=0).to(tl.int32)
        raw = tl.load(RAW_WEIGHTS + position, mask=active, other=0)
        denominator = tl.load(SUMS + token, mask=active, other=1)
        denominator = tl.maximum(denominator, 1.0e-9)
        count = tl.load(COUNTS + token, mask=active, other=0).to(tl.int32)
        factor = tl.load(SQRT_COUNTS + count)
        # Keep FP32 division and multiplication separate. The factor table is
        # produced once with the same native pow(0.5) as the reference chain.
        normalized = raw / denominator
        normalized = normalized * factor
        tl.store(OUTPUT + position, normalized, mask=active)


@triton.jit(do_not_specialize=["rows", "cores"])
def _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores,
                     KIND: tl.constexpr):
    # Preserve the qualified 6144-wide FP32 reduction and staged BF16 casts.
    column = tl.arange(0, 2048)
    rows_per_core = tl.cdiv(rows, cores)
    start = tl.program_id(0) * rows_per_core
    w0 = tl.load(W + column)
    w1 = tl.load(W + column + 2048)
    w2 = tl.load(W + column + 4096)
    for offset in range(rows_per_core):
        row = start + offset
        active = row < rows
        position = row.to(tl.int64) * 6144 + column
        a = tl.load(X + position, mask=active, other=0).to(tl.float32)[None, :]
        b = tl.load(X + position + 2048, mask=active, other=0).to(tl.float32)[None, :]
        c = tl.load(X + position + 4096, mask=active, other=0).to(tl.float32)[None, :]
        inverse = _inverse(a, b, c)
        a = _normalized(a, w0, inverse)
        b = _normalized(b, w1, inverse)
        c = _normalized(c, w2, inverse)
        a = (a + tl.load(RESIDUAL + position, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        b = (b + tl.load(RESIDUAL + position + 2048, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        c = (c + tl.load(RESIDUAL + position + 4096, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        if KIND == 2:
            tl.store(H + position, tl.reshape(a, (2048,)), mask=active)
            tl.store(H + position + 2048, tl.reshape(b, (2048,)), mask=active)
            tl.store(H + position + 4096, tl.reshape(c, (2048,)), mask=active)
            inverse = _inverse(a, b, c)
            a = _normalized(a, tl.load(NEXT_W + column), inverse)
            b = _normalized(b, tl.load(NEXT_W + column + 2048), inverse)
            c = _normalized(c, tl.load(NEXT_W + column + 4096), inverse)
        tl.store(Y + position, tl.reshape(a, (2048,)), mask=active)
        tl.store(Y + position + 2048, tl.reshape(b, (2048,)), mask=active)
        tl.store(Y + position + 4096, tl.reshape(c, (2048,)), mask=active)


@triton.jit(do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"])
def joyo_rms_residual_d6144(X: tl.tensor, RESIDUAL: tl.tensor, W: tl.tensor, NEXT_W: tl.tensor,
    FIRST: tl.tensor, SECOND: tl.tensor, THIRD: tl.tensor, IDS: tl.tensor,
    H: tl.tensor, Y: tl.tensor, rows: tl.tensor, first_stride: tl.tensor,
    second_stride: tl.tensor, third_stride: tl.tensor, cores: tl.tensor) -> None:
    _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores, 1)


@triton.jit(do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"])
def joyo_rms_residual_rms_d6144(X: tl.tensor, RESIDUAL: tl.tensor, W: tl.tensor, NEXT_W: tl.tensor,
    FIRST: tl.tensor, SECOND: tl.tensor, THIRD: tl.tensor, IDS: tl.tensor,
    H: tl.tensor, Y: tl.tensor, rows: tl.tensor, first_stride: tl.tensor,
    second_stride: tl.tensor, third_stride: tl.tensor, cores: tl.tensor) -> None:
    _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores, 2)


# Runtime-EP variants: owners/local_experts are appended as the last two int32
# scalars. kMask/kStatistics do not consume them but keep the same ABI as kMap.
@triton.jit(do_not_specialize=['first', 'rows', 'local_rows', 'capacity',
                               'owners', 'local_experts'])
def joyo_ec_owner_mask_thresholds_f32_rt_c48(VALUES, IDS, KEPT, START, END, MASK,
                                             TAU, TIE, first, rows, local_rows,
                                             capacity, owners, local_experts):
    expert = tl.program_id(0)
    tile = tl.program_id(1)
    column = tile * 1024 + tl.arange(0, 1024)
    valid = column < capacity
    source = tl.load(KEPT + column, valid, other=0).to(tl.int32)
    token = tl.load(IDS + expert * rows + source, valid, other=-1).to(tl.int32)
    owned = (token >= first) & (token < tl.minimum(first + local_rows, rows))
    tl.store(MASK + expert * capacity + column, owned, valid)
    if tile == 0:
        for segment in range(2):
            start = tl.load(START + segment)
            end = tl.load(END + segment)
            cutoff = tl.load(VALUES + expert * rows + tl.maximum(end - 1, 0))
            next_column = tl.minimum(end, rows - 1)
            next_value = tl.load(VALUES + expert * rows + next_column)
            next_token = tl.load(IDS + expert * rows + next_column).to(tl.int32)
            cutoff_token = tl.where((next_value == cutoff) & (end < rows),
                                    next_token, 2147483647)
            tl.store(TAU + segment * 48 + expert,
                     tl.where(end > start, cutoff, float('inf')))
            tl.store(TIE + segment * 48 + expert,
                     tl.where(end > start, cutoff_token, 0))


@triton.jit(do_not_specialize=['first', 'elements', 'rows', 'capacity', 'BLOCKS',
                               'owners', 'local_experts'])
def joyo_ec_owner_map_f32_b256_rt_c48(GATE, IDS, KEPT, POSITIONS, LOCAL_IDS, RAW,
                                      METADATA, BLOCK_COUNTS, first, elements, rows,
                                      capacity, BLOCKS, owners, local_experts):
    block = tl.program_id(0)
    position = block * 256 + tl.arange(0, 256)
    active = position < elements
    origin = tl.load(POSITIONS + position, active, other=0).to(tl.int32)
    expert = origin // capacity
    slot = origin % capacity
    column = tl.load(KEPT + slot, active, other=0).to(tl.int32)
    token = tl.load(IDS + expert * rows + column, active, other=0).to(tl.int32)
    raw = tl.load(GATE + token * 48 + expert, active, other=0.0)
    tl.store(LOCAL_IDS + position, (token - first).to(tl.int64), active)
    tl.store(RAW + position, raw, active)
    tl.store(METADATA + position * 2,
             (expert % local_experts).to(tl.int64), active)
    tl.store(METADATA + position * 2 + 1, slot.to(tl.int64), active)
    destination = expert // local_experts
    for rank in range(0, owners):
        count = tl.sum((active & (destination == rank)).to(tl.int32), 0)
        tl.store(BLOCK_COUNTS + rank * BLOCKS + block, count)


@triton.jit(do_not_specialize=['rows', 'first', 'valid', 'owners',
                               'local_experts'])
def joyo_ec_owner_statistics_f32_b64_rt_c48(GATE, TAU, TIE, SID, SUMS, COUNTS,
                                            rows, first, valid, owners,
                                            local_experts):
    token = tl.program_id(0) * 64 + tl.arange(0, 64)
    active = (token < rows) & (first + token < valid)
    global_token = first + token
    sample = tl.load(SID + global_token, active, other=0)
    total = tl.full((64,), 0.0, tl.float32)
    count = tl.full((64,), 0.0, tl.float32)
    for expert in range(48):
        gate = tl.load(GATE + global_token * 48 + expert, active, other=0.0)
        tau = tl.load(TAU + sample * 48 + expert, active, other=float('inf'))
        tie = tl.load(TIE + sample * 48 + expert, active, other=0)
        key = gate - sample.to(tl.float32) * 2.0
        selected = (key > tau) | ((key == tau) & (global_token < tie))
        total = total + tl.where(selected & active, gate, 0.0)
        count = count + (selected & active).to(tl.float32)
    tl.store(SUMS + token, total, token < rows)
    tl.store(COUNTS + token, count, token < rows)


@lru_cache(maxsize=None)
def _supported_npu(device_index):
    return torch.npu.get_device_name(device_index) == "Ascend910_9382"


def supports_device(device):
    """Whether the compiled specializations support this torch device."""
    return device.type == "npu" and _supported_npu(
        torch.npu.current_device() if device.index is None else device.index
    )


def _require_tensor(tensor, reference, dtype, name, *, contiguous=True):
    if tensor.device != reference.device or tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype} on {reference.device}")
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _run_rms(kernel, value, weight, residual, next_weight, eps, *, tables=None, row_ids=None, two_outputs=False):
    if not supports_device(value.device) or value.dtype != torch.bfloat16:
        raise ValueError("Fused RMSNorm requires BF16 Ascend910_9382 input")
    if value.ndim not in (2, 3) or value.shape[-1] != 6144 or not value.is_contiguous():
        raise ValueError("Fused RMSNorm requires contiguous [T, 6144] or [B, T, 6144] input")
    if eps != 1e-6 or value.numel() > (2**31 - 1) - 48 * 6144:
        raise ValueError("Fused RMSNorm requires eps=1e-6 and int32 indexing")
    for name, tensor in (("weight", weight), ("next_weight", next_weight)):
        _require_tensor(tensor, value, torch.bfloat16, name)
        if tensor.shape != (6144,):
            raise ValueError(f"{name} must have shape [6144]")
    _require_tensor(residual, value, torch.bfloat16, "residual")
    if residual.shape != value.shape:
        raise ValueError("residual must match the input shape")

    rows = value.numel() // 6144
    strides = (0, 0, 0)
    if tables is not None:
        _require_tensor(row_ids, value, torch.int64, "row_ids")
        if row_ids.shape != (rows,):
            raise ValueError("row_ids must have one index per input row")
        for table in tables:
            _require_tensor(table, value, torch.bfloat16, "modulation table", contiguous=False)
            if (table.ndim != 2 or table.shape[0] == 0 or table.shape[1] != 6144
                    or table.stride(1) != 1 or not 6144 <= table.stride(0) < 2**31):
                raise ValueError("modulation table must have shape [N, 6144] and contiguous rows")
        strides = tuple(table.stride(0) for table in tables)

    output = torch.empty_like(value)
    hidden = torch.empty_like(value) if two_outputs else output
    if rows:
        blocks = min(rows, 48)
        kernel[(blocks,)](
            value, residual, weight, next_weight, *(tables or (None, None, None)), row_ids,
            hidden, output, rows, *strides, blocks, enable_fp_fusion=False,
            multibuffer=tables is None,
        )
    return hidden, output


def indexed_rmsnorm_modulate(value, weight, scale, shift, row_ids, eps=1e-6):
    """RMSNorm followed by indexed scale and shift. IDs index the table rows."""
    return _run_rms(joyo_rms_modulate_d6144, value, weight, value, weight, eps,
                    tables=(scale, shift, scale), row_ids=row_ids)[1]


def rmsnorm_add(value, weight, residual, eps=1e-6):
    return _run_rms(joyo_rms_residual_d6144, value, weight, residual, weight, eps)[1]


def indexed_rmsnorm_gate_add(value, weight, gate, residual, row_ids, eps=1e-6):
    return _run_rms(joyo_rms_gate_residual_d6144, value, weight, residual, weight, eps,
                    tables=(gate, gate, gate), row_ids=row_ids)[1]


def rmsnorm_add_rmsnorm(value, weight, residual, next_weight, eps=1e-6):
    """Return the residual sum and its subsequent RMSNorm output."""
    return _run_rms(joyo_rms_residual_rms_d6144, value, weight, residual, next_weight, eps,
                    two_outputs=True)


def indexed_rmsnorm_gate_add_rmsnorm_modulate(
    value, weight, gate, residual, next_weight, scale, shift, row_ids, eps=1e-6,
):
    """Return the gated residual sum and the next RMSNorm with modulation."""
    return _run_rms(joyo_rms_sandwich_d6144, value, weight, residual, next_weight, eps,
                    tables=(gate, scale, shift), row_ids=row_ids, two_outputs=True)


class EcOwnerMaskThresholds(NamedTuple):
    owner_mask: torch.Tensor
    thresholds: torch.Tensor
    tie_token_ids: torch.Tensor


class EcOwnerStatistics(NamedTuple):
    weight_sums: torch.Tensor
    assignment_counts: torch.Tensor


class EcOwnerMap(NamedTuple):
    local_token_ids: torch.Tensor
    raw_weights: torch.Tensor
    expert_slots: torch.Tensor
    block_counts: torch.Tensor


def _ec_rows(scores, expert_axis):
    if (not supports_device(scores.device) or scores.dtype != torch.float32
            or scores.ndim != 2 or scores.shape[expert_axis] != 48 or not scores.is_contiguous()):
        raise ValueError("EC routing requires a contiguous FP32 Ascend910_9382 matrix with 48 experts")
    rows = scores.shape[1 - expert_axis]
    if rows > (2**31 - 1) // 48 - 4096:
        raise ValueError("EC token rows exceed the int32 indexing range")
    return rows


def _ec_ep_args(ep_size):
    if ep_size <= 0 or 48 % ep_size:
        raise ValueError("ep_size must be a positive divisor of 48")
    return ep_size, 48 // ep_size


def _ec_check_window(first_token, local_tokens=0):
    if min(first_token, local_tokens) < 0 or first_token + local_tokens > (2**31 - 1) - 64:
        raise ValueError("EC local token window exceeds the int32 indexing range")


def _ec_capacity(kept_columns, reference, rows):
    _require_tensor(kept_columns, reference, torch.int64, "kept_columns")
    if kept_columns.ndim != 1 or kept_columns.numel() > rows:
        raise ValueError("kept_columns must be a vector of at most T sorted column indices")
    return kept_columns.numel()


def ec_owner_mask_thresholds(
    sorted_scores, sorted_token_ids, kept_columns, segment_starts, segment_ends,
    first_token, local_tokens, ep_size,
):
    """Mask owned tokens and find thresholds for two sorted score segments.

    Scores have shape [48, T] and include the -2 * segment_id offset. Sort
    descending with token-order tie breaks. Token IDs and kept column indices
    are int64 in [0, T). Segment bounds are int32 half-open ranges in [0, T].
    """
    rows = _ec_rows(sorted_scores, 0)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token, local_tokens)
    capacity = _ec_capacity(kept_columns, sorted_scores, rows)
    _require_tensor(sorted_token_ids, sorted_scores, torch.int64, "sorted_token_ids")
    if sorted_token_ids.shape != sorted_scores.shape:
        raise ValueError("sorted_token_ids must match sorted_scores")
    for bounds in (segment_starts, segment_ends):
        _require_tensor(bounds, sorted_scores, torch.int32, "segment bounds")
        if bounds.shape != (2,):
            raise ValueError("EC routing requires two segment starts and ends")

    mask = sorted_scores.new_empty((48 * capacity,), dtype=torch.bool)
    if rows == 0:
        return EcOwnerMaskThresholds(mask, sorted_scores.new_full((2, 48), float("inf")),
                                     sorted_scores.new_zeros((2, 48), dtype=torch.int32))
    thresholds = sorted_scores.new_empty((2, 48))
    tie = sorted_scores.new_empty((2, 48), dtype=torch.int32)
    joyo_ec_owner_mask_thresholds_f32_rt_c48[(48, max(1, triton.cdiv(capacity, 1024)))](
        sorted_scores, sorted_token_ids, kept_columns, segment_starts, segment_ends,
        mask, thresholds, tie, first_token, rows, local_tokens, capacity, *ep_args,
        enable_fp_fusion=True,
    )
    return EcOwnerMaskThresholds(mask, thresholds, tie)


def ec_owner_statistics(gate, thresholds, tie_token_ids, segment_ids, first_token, local_tokens, ep_size):
    """Return local FP32 weight sums and counts, zero-padding rows outside T.

    Gate is unadjusted [T, 48] and segment_ids is a vector of T values in {0, 1}.
    """
    rows = _ec_rows(gate, 1)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token, local_tokens)
    _require_tensor(thresholds, gate, torch.float32, "thresholds")
    _require_tensor(tie_token_ids, gate, torch.int32, "tie_token_ids")
    if thresholds.shape != (2, 48) or tie_token_ids.shape != thresholds.shape:
        raise ValueError("thresholds and tie_token_ids must have shape [2, 48]")
    if segment_ids.dtype not in (torch.int32, torch.int64) or segment_ids.shape != (rows,):
        raise ValueError("segment_ids must be an int32 or int64 vector of length T")
    _require_tensor(segment_ids, gate, segment_ids.dtype, "segment_ids")
    if local_tokens == 0 or first_token >= rows:
        return EcOwnerStatistics(gate.new_zeros((local_tokens,)), gate.new_zeros((local_tokens,)))
    sums = gate.new_empty((local_tokens,))
    counts = torch.empty_like(sums)
    joyo_ec_owner_statistics_f32_b64_rt_c48[(triton.cdiv(local_tokens, 64),)](
        gate, thresholds, tie_token_ids, segment_ids.to(torch.int32), sums, counts,
        local_tokens, first_token, rows, *ep_args, enable_fp_fusion=True,
    )
    return EcOwnerStatistics(sums, counts)


def ec_owner_map(gate, sorted_token_ids, kept_columns, selected_positions, first_token, ep_size):
    """Map flat owned mask indices to local tokens, weights and expert slots.

    Keep the indices in expert-major order. Counts are [ep_size, blocks];
    each block covers 256 selected positions.
    """
    rows = _ec_rows(gate, 1)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token)
    capacity = _ec_capacity(kept_columns, gate, rows)
    _require_tensor(sorted_token_ids, gate, torch.int64, "sorted_token_ids")
    _require_tensor(selected_positions, gate, torch.int64, "selected_positions")
    if sorted_token_ids.shape != (48, rows):
        raise ValueError("sorted_token_ids must have shape [48, T]")
    elements = selected_positions.numel()
    if selected_positions.ndim != 1 or elements > min(48 * capacity, (2**31 - 1) // 2 - 256):
        raise ValueError("selected_positions must be a vector within the routing capacity")
    blocks = triton.cdiv(elements, 256)
    local_ids = torch.empty_like(selected_positions)
    weights = gate.new_empty((elements,))
    slots = selected_positions.new_empty((elements, 2))
    counts = gate.new_empty((ep_size, blocks), dtype=torch.int32)
    if elements:
        joyo_ec_owner_map_f32_b256_rt_c48[(blocks,)](
            gate, sorted_token_ids, kept_columns, selected_positions, local_ids, weights,
            slots, counts, first_token, elements, rows, capacity, blocks, *ep_args,
            enable_fp_fusion=True,
        )
    return EcOwnerMap(local_ids, weights, slots, counts)


def ec_normalize_weights(token_ids, raw_weights, weight_sums, assignment_counts, sqrt_count):
    """Return raw / max(sum, 1e-9) * sqrt_count[count] for each assignment.

    The int64 IDs index the FP32 per-token statistics. Counts must be
    nonnegative integers in the range of the reusable FP32 lookup table.
    """
    if not supports_device(token_ids.device) or token_ids.dtype != torch.int64 or not token_ids.is_contiguous():
        raise ValueError("token_ids must be a contiguous int64 Ascend910_9382 tensor")
    for tensor, name in ((raw_weights, "raw_weights"), (weight_sums, "weight_sums"),
                         (assignment_counts, "assignment_counts"), (sqrt_count, "sqrt_count")):
        _require_tensor(tensor, token_ids, torch.float32, name)
    if raw_weights.shape != token_ids.shape or weight_sums.ndim != 1 or assignment_counts.shape != weight_sums.shape:
        raise ValueError("raw_weights must match token_ids and both statistics must be matching vectors")
    elements = token_ids.numel()
    if sqrt_count.ndim != 1 or not sqrt_count.numel() or (elements and not weight_sums.numel()):
        raise ValueError("EC normalization requires valid statistics and square-root lookup vectors")
    if elements > (2**31 - 1) - 4096 or max(weight_sums.numel(), sqrt_count.numel()) >= 2**31:
        raise ValueError("EC normalization inputs exceed the int32 indexing range")
    output = torch.empty_like(raw_weights)
    if elements:
        joyo_ec_normalize_f32_b1024_c48[(48,)](
            token_ids, raw_weights, weight_sums, assignment_counts, sqrt_count, output, elements,
            enable_fp_fusion=False, multibuffer=False,
        )
    return output
