import os
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "triton_src"))
import joyo_v2 as jv  # noqa: E402


def build_inputs(rows=32, local_rows=16, first=0, capacity=8):
    dev = "npu"
    torch.manual_seed(20261112)
    values = torch.randn(48, rows, device=dev, dtype=torch.float32)
    ids = torch.randint(0, rows, (48, rows), device=dev, dtype=torch.int64)
    kept = torch.arange(capacity, device=dev, dtype=torch.int64)
    start = torch.tensor([0, 16], device=dev, dtype=torch.int32)
    end = torch.tensor([16, rows], device=dev, dtype=torch.int32)
    mask = torch.empty(48 * capacity, device=dev, dtype=torch.bool)
    tau = torch.empty(2, 48, device=dev, dtype=torch.float32)
    tie = torch.empty(2, 48, device=dev, dtype=torch.int32)
    gate = torch.randn(rows, 48, device=dev, dtype=torch.float32)
    sid = torch.tensor([0] * 16 + [1] * (rows - 16), device=dev, dtype=torch.int64)
    return dict(rows=rows, local_rows=local_rows, first=first, capacity=capacity,
                values=values, ids=ids, kept=kept, start=start, end=end,
                mask=mask, tau=tau, tie=tie, gate=gate, sid=sid)


def run_mask(inp, owners, local_experts, rt):
    fn = (jv.joyo_ec_owner_mask_thresholds_f32_rt_c48 if rt
          else jv.joyo_ec_owner_mask_thresholds_f32_c48)
    grid = (48, (inp["capacity"] + 1023) // 1024)
    args = [inp["values"], inp["ids"], inp["kept"], inp["start"], inp["end"],
            inp["mask"], inp["tau"], inp["tie"], inp["first"], inp["rows"],
            inp["local_rows"], inp["capacity"]]
    if rt:
        args += [owners, local_experts]
    fn[grid](*args)


def run_stats(inp, owners, local_experts, rt, sums, counts):
    fn = (jv.joyo_ec_owner_statistics_f32_b64_rt_c48 if rt
          else jv.joyo_ec_owner_statistics_f32_b64_c48)
    grid = ((inp["local_rows"] + 63) // 64,)
    # The runtime-EP AOT entry takes the model's int32 sample IDs.
    sample_ids = inp["sid"].to(torch.int32) if rt else inp["sid"]
    args = [inp["gate"], inp["tau"], inp["tie"], sample_ids, sums, counts,
            inp["local_rows"], inp["first"], inp["rows"]]
    if rt:
        args += [owners, local_experts]
    fn[grid](*args)


def run_map(inp, owners, local_experts, rt, positions, local_ids, raw,
            metadata, block_counts, blocks):
    fn = (jv.joyo_ec_owner_map_f32_b256_rt_c48 if rt
          else jv.joyo_ec_owner_map_f32_b256_c48)
    grid = (blocks,)
    args = [inp["gate"], inp["ids"], inp["kept"], positions, local_ids, raw,
            metadata, block_counts, inp["first"], positions.numel(),
            inp["rows"], inp["capacity"], blocks]
    if rt:
        args += [owners, local_experts]
    fn[grid](*args)


def reference(inp, owners, local_experts):
    rows, cap, first, local = (inp["rows"], inp["capacity"], inp["first"],
                               inp["local_rows"])
    values = inp["values"].cpu()
    ids = inp["ids"].cpu()
    kept = inp["kept"].cpu()
    start = inp["start"].cpu()
    end = inp["end"].cpu()
    gate = inp["gate"].cpu()
    sid = inp["sid"].cpu()
    mask = torch.zeros(48 * cap, dtype=torch.bool)
    tau = torch.empty(2, 48, dtype=torch.float32)
    tie = torch.empty(2, 48, dtype=torch.int32)
    int_max = 2147483647
    for e in range(48):
        for column in range(cap):
            source = int(kept[column])
            token = int(ids[e, source])
            mask[e * cap + column] = (token >= first and
                                      token < min(first + local, rows))
        for s in range(2):
            st, en = int(start[s]), int(end[s])
            cutoff = float(values[e, max(en - 1, 0)])
            next_column = min(en, rows - 1)
            next_value = float(values[e, next_column])
            next_token = int(ids[e, next_column])
            cutoff_token = next_token if (next_value == cutoff and en < rows) else int_max
            tau[s, e] = cutoff if en > st else float("inf")
            tie[s, e] = cutoff_token if en > st else 0
    sums = torch.zeros(local, dtype=torch.float32)
    counts = torch.zeros(local, dtype=torch.float32)
    for token in range(local):
        global_token = first + token
        sample = int(sid[global_token])
        total = 0.0
        count = 0.0
        for e in range(48):
            g = float(gate[global_token, e])
            key = g - sample * 2.0
            selected = (key > float(tau[sample, e]) or
                        (key == float(tau[sample, e]) and global_token < int(tie[sample, e])))
            if selected:
                total += g
                count += 1.0
        sums[token] = total
        counts[token] = count
    positions = torch.nonzero(mask).reshape(-1)
    elements = positions.numel()
    blocks = (elements + 255) // 256
    local_ids = torch.empty(elements, dtype=torch.int64)
    raw = torch.empty(elements, dtype=torch.float32)
    metadata = torch.empty(elements, 2, dtype=torch.int64)
    block_counts = torch.zeros(owners, blocks, dtype=torch.int32)
    for i in range(elements):
        origin = int(positions[i])
        expert = origin // cap
        slot = origin % cap
        column = int(kept[slot])
        token = int(ids[expert, column])
        local_ids[i] = token - first
        raw[i] = gate[token, expert]
        metadata[i, 0] = expert % local_experts
        metadata[i, 1] = slot
        block_counts[expert // local_experts, i // 256] += 1
    return dict(mask=mask, tau=tau, tie=tie, sums=sums, counts=counts,
                positions=positions, local_ids=local_ids, raw=raw,
                metadata=metadata, block_counts=block_counts, blocks=blocks)


def check(name, got, ref, float_tol=0.0):
    if got.dtype == torch.bool or got.dtype in (torch.int32, torch.int64):
        ok = torch.equal(got.cpu(), ref)
        print(f"{name}: equal={ok}")
        if not ok:
            diff = (got.cpu() != ref).nonzero().reshape(-1)[:8]
            print("  first_diff", diff.tolist())
    else:
        a = got.cpu().float()
        b = ref.float()
        ok = torch.allclose(a, b, atol=float_tol, rtol=0.0, equal_nan=True)
        max_diff = (a - b).abs().max().item()
        print(f"{name}: allclose={ok} max_abs_diff={max_diff}")
    assert ok, name


def run_case(owners, local_experts, rows=32, local=16, first=0, cap=8):
    print(f"==== EP{owners} local={local_experts} rows={rows} local_rows={local} first={first} cap={cap}")
    inp = build_inputs(rows=rows, local_rows=local, first=first, capacity=cap)
    if owners == 16 and local_experts == 3:
        run_mask(inp, owners, local_experts, rt=False)
        sums = torch.empty(inp["local_rows"], device="npu", dtype=torch.float32)
        counts = torch.empty_like(sums)
        run_stats(inp, owners, local_experts, rt=False, sums=sums, counts=counts)
        positions = torch.nonzero(inp["mask"]).reshape(-1)
        elements = positions.numel()
        blocks = (elements + 255) // 256
        local_ids = torch.empty(elements, device="npu", dtype=torch.int64)
        raw = torch.empty(elements, device="npu", dtype=torch.float32)
        metadata = torch.empty(elements, 2, device="npu", dtype=torch.int64)
        block_counts = torch.zeros(owners, blocks, device="npu", dtype=torch.int32)
        if elements:
            run_map(inp, owners, local_experts, rt=False, positions=positions,
                    local_ids=local_ids, raw=raw, metadata=metadata,
                    block_counts=block_counts, blocks=blocks)
        legacy = dict(mask=inp["mask"].clone(), tau=inp["tau"].clone(),
                      tie=inp["tie"].clone(), sums=sums.clone(),
                      counts=counts.clone(), local_ids=local_ids.clone(),
                      raw=raw.clone(), metadata=metadata.clone(),
                      block_counts=block_counts.clone())
    inp = build_inputs(rows=rows, local_rows=local, first=first, capacity=cap)
    run_mask(inp, owners, local_experts, rt=True)
    sums = torch.empty(inp["local_rows"], device="npu", dtype=torch.float32)
    counts = torch.empty_like(sums)
    run_stats(inp, owners, local_experts, rt=True, sums=sums, counts=counts)
    positions = torch.nonzero(inp["mask"]).reshape(-1)
    elements = positions.numel()
    blocks = (elements + 255) // 256
    local_ids = torch.empty(elements, device="npu", dtype=torch.int64)
    raw = torch.empty(elements, device="npu", dtype=torch.float32)
    metadata = torch.empty(elements, 2, device="npu", dtype=torch.int64)
    block_counts = torch.zeros(owners, blocks, device="npu", dtype=torch.int32)
    if elements:
        run_map(inp, owners, local_experts, rt=True, positions=positions,
                local_ids=local_ids, raw=raw, metadata=metadata,
                block_counts=block_counts, blocks=blocks)
    torch.npu.synchronize()
    ref = reference(inp, owners, local_experts)
    check("mask", inp["mask"], ref["mask"])
    check("tau", inp["tau"], ref["tau"])
    check("tie", inp["tie"], ref["tie"])
    check("sums", sums, ref["sums"], float_tol=1e-5)
    check("counts", counts, ref["counts"], float_tol=1e-6)
    check("local_ids", local_ids, ref["local_ids"])
    check("raw", raw, ref["raw"])
    check("metadata", metadata, ref["metadata"])
    check("block_counts", block_counts, ref["block_counts"])
    if owners == 16 and local_experts == 3:
        check("legacy_vs_rt_mask", legacy["mask"], inp["mask"].cpu())
        check("legacy_vs_rt_tau", legacy["tau"], inp["tau"].cpu())
        check("legacy_vs_rt_tie", legacy["tie"], inp["tie"].cpu())
        check("legacy_vs_rt_sums", legacy["sums"], sums.cpu())
        check("legacy_vs_rt_counts", legacy["counts"], counts.cpu())
        check("legacy_vs_rt_local_ids", legacy["local_ids"], local_ids.cpu())
        check("legacy_vs_rt_raw", legacy["raw"], raw.cpu())
        check("legacy_vs_rt_metadata", legacy["metadata"], metadata.cpu())
        check("legacy_vs_rt_block_counts", legacy["block_counts"], block_counts.cpu())


def test_joyo_routing():
    torch.npu.set_device(0)
    for owners, local in ((16, 3), (24, 2), (48, 1)):
        run_case(owners, local, rows=32, local=16, first=0, cap=8)
        run_case(owners, local, rows=32, local=8, first=8, cap=8)
    print("ALL_ROUTING_TESTS_PASSED")


if __name__ == "__main__":
    test_joyo_routing()

