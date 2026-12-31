#!/usr/bin/env python3
"""W2-A Gate 1 standalone accuracy & micro-benchmark for MXFP4 3-Query Union GBSA.

Covers Qwen4-35B-A3B pure-D Verify geometry:
  - PA_BNBD original MXFP4 KV layout (P-node untouched, zero KKVV-NZ)
  - B=112, q=3, num_q_heads=16, num_kv_heads=2, head_dim=256, blockShapeY=4, pageSize=128, topK=512
  - Exact elementwise comparison against baseline blockShapeX=1, mask_mode=1, residual_block_mode=1
  - Per-layer NPUGraph P50/P99 latency comparison (target <= 450 us vs baseline ~1,037 us)
"""

from __future__ import annotations

import argparse
import os
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention


def _build_synthetic_case(
    batch: int,
    q_len: int,
    seq_len: int,
    overlap_ratio: float,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    topk: int = 512,
    page_size: int = 128,
    device: str = "npu",
    seed: int = 42,
    qk_scale: float = 0.5,
    keep_bf16: bool = False,
):
    torch.manual_seed(seed)
    total_q = batch * q_len
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = batch * pages_per_req + 4

    # Quantize synthetic BF16 Q/K/V into MXFP4 (FP4_E2M1_X2 packed uint8 + E8M0 scales)
    q_bf16 = torch.randn((total_q, num_q_heads, head_dim), dtype=torch.bfloat16, device=device) * qk_scale
    q_fp4, q_scale = torch_npu.npu_dynamic_mx_quant(
        q_bf16, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2
    )
    q_fp4 = q_fp4.view(torch.uint8).contiguous()
    q_scale = q_scale.view(torch.float8_e8m0fnu).contiguous()
    q_ref = q_bf16.float() if keep_bf16 else None
    del q_bf16

    k_bf16 = torch.randn((num_pages, num_kv_heads, page_size, head_dim), dtype=torch.bfloat16, device=device) * qk_scale
    k_fp4, k_scale = torch_npu.npu_dynamic_mx_quant(
        k_bf16, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2
    )
    k_fp4 = k_fp4.view(torch.uint8).contiguous()
    k_scale = k_scale.view(torch.float8_e8m0fnu).contiguous()
    k_ref = k_bf16.float() if keep_bf16 else None
    del k_bf16

    v_bf16 = torch.randn((num_pages, num_kv_heads, page_size, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    # V is quantized along token axis (axis=-2) per 32 tokens, stored as [num_pages, num_kv_heads, page_size/64, head_dim, 2]
    _, v_scale = torch_npu.npu_dynamic_mx_quant(
        v_bf16.transpose(-1, -2).contiguous(), axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2
    )
    # Reshape back to PA_BNBD MXFP4 contract: V [P, H_kv, S, D/2], V_scale [P, H_kv, S/64, D, 2]
    v_fp4 = torch_npu.npu_dynamic_mx_quant(
        v_bf16, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2
    )[0]
    v_fp4 = v_fp4.view(torch.uint8).contiguous()
    v_scale = v_scale.permute(0, 1, 3, 2, 4).contiguous().view(torch.float8_e8m0fnu)
    v_ref = v_bf16.float() if keep_bf16 else None
    del v_bf16

    block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=device).view(batch, pages_per_req)
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    query_start_loc = torch.arange(0, total_q + 1, q_len, dtype=torch.int64, device=device)
    token_to_req = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(q_len)

    # Logical positions for each request's q_len speculative tokens: [seq_len - q_len, ..., seq_len - 1]
    base_pos = seq_len - q_len
    logical_positions = (
        torch.arange(q_len, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, q_len).reshape(-1) + base_pos
    ).contiguous()

    # Build compact_indices [total_q, topk + 3] with controlled overlap across the q_len tokens of each request.
    # Guarantee strictly unique block IDs within each row (matches LI-v2 contract).
    compact = torch.full((total_q, topk + 3), -1, dtype=torch.int32, device="cpu")
    shared_k = int(topk * overlap_ratio)
    diff_k = topk - shared_k
    for b in range(batch):
        max_full_blk_0 = max((base_pos + 1) // 4, 0)
        if max_full_blk_0 > 0:
            perm0 = torch.randperm(max_full_blk_0, dtype=torch.int32)
            actual_shared = min(shared_k, max_full_blk_0)
            shared_blks = perm0[:actual_shared]
            rem_pool_0 = perm0[actual_shared:]
        else:
            shared_blks = torch.empty((0,), dtype=torch.int32)
            rem_pool_0 = torch.empty((0,), dtype=torch.int32)
        for s in range(q_len):
            row = b * q_len + s
            vis = min(max(base_pos + s + 1, 0), seq_len)
            full_blks = vis // 4
            rem = vis % 4
            if full_blks > 0:
                if full_blks <= topk:
                    blks = torch.arange(full_blks, dtype=torch.int32)
                else:
                    if full_blks > max_full_blk_0:
                        new_blks = torch.arange(max_full_blk_0, full_blks, dtype=torch.int32)
                        cand = torch.cat([rem_pool_0, new_blks])
                    else:
                        cand = rem_pool_0
                    pick = torch.randperm(cand.numel(), dtype=torch.int64)[:diff_k]
                    blks = torch.cat([shared_blks, cand[pick]])[:topk]
                compact[row, : blks.numel()] = blks
            for r in range(rem):
                compact[row, topk + r] = full_blks * 4 + r

    return dict(
        query=q_fp4,
        key_cache=k_fp4,
        value_cache=v_fp4,
        compact_indices=compact.to(device),
        block_table=block_table,
        token_to_req=token_to_req,
        logical_positions=logical_positions,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        max_query_len=q_len,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        q_ref=q_ref,
        k_ref=k_ref,
        v_ref=v_ref,
    )


def _call_gbsa(case, out):
    qsa_gbsa_attention(
        case["query"],
        case["key_cache"],
        case["value_cache"],
        case["compact_indices"],
        case["block_table"],
        case["token_to_req"],
        case["logical_positions"],
        case["seq_lens"],
        out,
        None,
        query_start_loc=case["query_start_loc"],
        max_query_len=case["max_query_len"],
        q_scale=case["q_scale"],
        k_scale=case["k_scale"],
        v_scale=case["v_scale"],
    )




def _verify_dedup_and_fp32_ref(seq_len: int = 16387, overlap_ratio: float = 0.85, qk_scale: float = 0.5):
    from vllm_ascend.ops.triton.qwen4_exp.gbsa_union_dedup import prepare_qsa_mxfp4_union_inputs

    case = _build_synthetic_case(
        batch=1, q_len=3, seq_len=seq_len, overlap_ratio=overlap_ratio, qk_scale=qk_scale, keep_bf16=True
    )
    out_base = torch.empty((3, 16, 256), dtype=torch.bfloat16, device="npu")
    out_union = torch.full_like(out_base, 123.0)
    os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = "0"
    _call_gbsa(case, out_base)
    os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = "1"
    _call_gbsa(case, out_union)
    u_idx, u_cnt, u_msk, _ = prepare_qsa_mxfp4_union_inputs(
        case["compact_indices"], case["logical_positions"], case["seq_lens"], 2, 3, case["q_scale"]
    )
    torch.npu.synchronize()

    # CPU bit-exact verification of dedup + exact_mask
    ci = case["compact_indices"].cpu()
    lp = case["logical_positions"].cpu()
    sl = int(case["seq_lens"][0].item())
    blk_to_mask = {}
    vis_list = []
    for s in range(3):
        pos = int(lp[s].item())
        cur_vis = min(max(pos + 1, 0), sl)
        tail = [int(x) for x in ci[s, 512:].tolist() if 0 <= int(x) < sl]
        vis = max(tail) + 1 if tail else (cur_vis // 4) * 4
        vis_list.append(vis)
        fb = vis // 4
        for g in ci[s, :512].tolist():
            if 0 <= g < fb:
                blk_to_mask[g] = blk_to_mask.get(g, 0) | (1 << s)
        if vis % 4 > 0:
            blk_to_mask[fb] = blk_to_mask.get(fb, 0) | (1 << s)
    ref_blks = sorted(blk_to_mask.keys())
    got_cnt = int(u_cnt[0, 0].item())
    got_blks = u_idx[0, 0, :got_cnt].cpu().tolist()
    assert got_blks == ref_blks, f"Dedup block mismatch: len {len(got_blks)} vs {len(ref_blks)}"
    got_msk = u_msk[0, 0, : got_cnt * 4].cpu().tolist()
    ref_msk = []
    for blk in ref_blks:
        bm = blk_to_mask[blk]
        for lane in range(4):
            tok = blk * 4 + lane
            m = 0
            for s in range(3):
                if (bm & (1 << s)) and tok < vis_list[s]:
                    m |= 1 << s
            ref_msk.append(m)
    assert got_msk == ref_msk, "Dedup exact_mask mismatch!"
    print(f"[DEDUP_CHECK] B=1,q=3,S={seq_len},ov={overlap_ratio}: BIT-EXACT (u_cnt={got_cnt})")

    # Compute exact FP32 attention reference on CPU/NPU using unquantized BF16 Q/K/V
    q_ref = case["q_ref"]  # [3, 16, 256]
    k_flat = case["k_ref"].permute(1, 0, 2, 3).reshape(2, -1, 256)  # [2, P*128, 256]
    v_flat = case["v_ref"].permute(1, 0, 2, 3).reshape(2, -1, 256)
    out_fp32 = torch.empty((3, 16, 256), dtype=torch.float32, device="npu")
    scale = 256.0 ** -0.5
    for s in range(3):
        toks = [blk * 4 + lane for blk in ref_blks for lane in range(4) if (blk_to_mask[blk] & (1 << s)) and blk * 4 + lane < vis_list[s]]
        idx_t = torch.tensor(toks, dtype=torch.long, device="npu")
        for h in range(2):
            qs = q_ref[s, h * 8 : (h + 1) * 8]  # [8, 256]
            ks = k_flat[h, idx_t]               # [T, 256]
            vs = v_flat[h, idx_t]               # [T, 256]
            logits = (qs @ ks.t()) * scale
            probs = torch.softmax(logits, dim=-1)
            out_fp32[s, h * 8 : (h + 1) * 8] = probs @ vs

    a = out_base.float().reshape(-1)
    b = out_union.float().reshape(-1)
    r = out_fp32.reshape(-1)
    cos_br = float(torch.nn.functional.cosine_similarity(a, r, dim=0).item())
    cos_ur = float(torch.nn.functional.cosine_similarity(b, r, dim=0).item())
    cos_bu = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
    mae_br = float((a - r).abs().mean().item())
    mae_ur = float((b - r).abs().mean().item())
    print(
        f"[FP32_REF] qk_scale={qk_scale}: cos(base,fp32)={cos_br:.6f} (mae={mae_br:.6f}), "
        f"cos(union,fp32)={cos_ur:.6f} (mae={mae_ur:.6f}), cos(base,union)={cos_bu:.6f}"
    )
    del case, out_base, out_union, out_fp32, k_flat, v_flat
    torch.npu.empty_cache()
    assert cos_ur >= cos_br - 0.005, f"Union worse than baseline vs FP32: {cos_ur} < {cos_br}"

def _run_accuracy_case(name: str, batch: int, q_len: int, seq_len: int, overlap_ratio: float, qk_scale: float = 1.5):
    case = _build_synthetic_case(batch=batch, q_len=q_len, seq_len=seq_len, overlap_ratio=overlap_ratio, qk_scale=qk_scale)
    out_base = torch.empty((batch * q_len, 16, 256), dtype=torch.bfloat16, device="npu")
    out_union = torch.full_like(out_base, 123.0)

    os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = "0"
    _call_gbsa(case, out_base)

    os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = "1"
    _call_gbsa(case, out_union)
    torch.npu.synchronize()

    a = out_base.float()
    b = out_union.float()
    diff = (a - b).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())
    has_nan = bool(torch.isnan(b).any().item() or torch.isinf(b).any().item())
    base_nonfinite = int((~torch.isfinite(a)).sum().item())
    union_nonfinite = int((~torch.isfinite(b)).sum().item())
    print(f"[ACC] {name}: max_abs={max_abs:.6f}, mean_abs={mean_abs:.6f}, cos={cos:.6f}, nan_or_inf={has_nan} (base_nf={base_nonfinite}, union_nf={union_nonfinite}/{b.numel()})")
    if has_nan or max_abs > 0.05 or cos < 0.999:
        from vllm_ascend.ops.triton.qwen4_exp.gbsa_union_dedup import prepare_qsa_mxfp4_union_inputs
        u_idx, u_cnt, u_msk, u_qs = prepare_qsa_mxfp4_union_inputs(
            case["compact_indices"], case["logical_positions"], case["seq_lens"], 2, q_len, case["q_scale"]
        )
        torch.npu.synchronize()
        nf = (~torch.isfinite(b)).view(batch, q_len, 2, 8, 256)
        by_slot = [int(nf[:, s].sum().item()) for s in range(q_len)]
        by_kvh = [int(nf[:, :, h].sum().item()) for h in range(2)]
        # Union row layout per (batch, kv_head): rows = [slot, head_in_group] -> total q_len*8 rows, bank0=[0:rows0], bank1=[rows0:]
        nf_rows = nf.permute(0, 2, 1, 3, 4).reshape(batch, 2, q_len * 8, 256)
        rows0 = (q_len * 8 + 1) // 2
        b0_nf = int(nf_rows[:, :, :rows0].sum().item())
        b1_nf = int(nf_rows[:, :, rows0:].sum().item())
        by_row = [int(nf_rows[:, :, r].sum().item()) for r in range(q_len * 8)]
        qs_u8 = u_qs.view(torch.uint8)
        m_bit = [int(((u_msk & (1 << s)) != 0).sum().item()) for s in range(q_len)]
        print(f"[DIAG] {name}: by_slot={by_slot}, by_kvhead={by_kvh}, bank0={b0_nf}, bank1={b1_nf}")
        print(f"[DIAG] {name}: by_union_row={by_row}")
        print(f"[DIAG] {name}: u_cnt min/max={int(u_cnt.min())}/{int(u_cnt.max())}, u_idx_used_min={int(u_idx[..., :int(u_cnt.min())].min()) if int(u_cnt.min())>0 else -999}, mask_bits={m_bit}, qs_u8 min/max={int(qs_u8.min())}/{int(qs_u8.max())} (0xff={int((qs_u8==255).sum())})")
        # Also print finite subset error if any finite elements exist
        fin = torch.isfinite(a) & torch.isfinite(b)
        if fin.any():
            fdiff = (a[fin] - b[fin]).abs()
            fcos = float(torch.nn.functional.cosine_similarity(a[fin], b[fin], dim=0).item())
            sent_cnt = int((b == 123.0).sum().item())
            zero_cnt = int((b == 0.0).sum().item())
            b_absmax = float(b[fin].abs().max().item())
            print(f"[DIAG] {name}: sentinel={sent_cnt}, zeros={zero_cnt}/{b.numel()}, b_fin_absmax={b_absmax:.6f}, finite_cnt={int(fin.sum())}/{b.numel()}, finite_max_abs={float(fdiff.max()):.6f}, finite_cos={fcos:.6f}")
        av = a.view(batch, q_len, 2, 8, 256)
        bv = b.view(batch, q_len, 2, 8, 256)
        parts = []
        for s in range(q_len):
            for h in range(2):
                aa, bb = av[:, s, h].reshape(-1), bv[:, s, h].reshape(-1)
                fn = torch.isfinite(aa) & torch.isfinite(bb)
                nf_n = int((~torch.isfinite(bb)).sum().item())
                if fn.any():
                    cc = float(torch.nn.functional.cosine_similarity(aa[fn], bb[fn], dim=0).item())
                    mx = float((aa[fn] - bb[fn]).abs().max().item())
                else:
                    cc, mx = float("nan"), float("nan")
                parts.append(f"s{s}h{h}(nf={nf_n},max={mx:.4f},cos={cc:.4f})")
        print(f"[DIAG] {name}: " + " ".join(parts))
        b_cos = [
            float(torch.nn.functional.cosine_similarity(av[bi].reshape(-1), bv[bi].reshape(-1), dim=0).item())
            for bi in range(batch)
        ]
        print(f"[DIAG] {name}: by_batch_cos={[round(x, 4) for x in b_cos]}")

    ok = (not has_nan) and (max_abs <= 0.05) and (cos >= 0.999)
    del case, out_base, out_union, a, b, diff
    torch.npu.empty_cache()
    return ok


def _bench_case(
    batch: int,
    q_len: int,
    seq_len: int,
    overlap_ratio: float,
    warmup: int = 10,
    iters: int = 30,
    graph_reps: int = 20,
):
    case = _build_synthetic_case(batch=batch, q_len=q_len, seq_len=seq_len, overlap_ratio=overlap_ratio)
    out = torch.empty((batch * q_len, 16, 256), dtype=torch.bfloat16, device="npu")
    results = {}
    for mode_name, env_val in (("baseline_X1", "0"), ("union_X3", "1")):
        os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = env_val
        for _ in range(warmup):
            _call_gbsa(case, out)
        torch.npu.synchronize()

        # Capture into NPUGraph (matches FULL_DECODE_ONLY ACLGraph production path)
        used_graph = False
        g = None
        try:
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                for _ in range(graph_reps):
                    _call_gbsa(case, out)
            torch.npu.synchronize()
            for _ in range(3):
                g.replay()
            torch.npu.synchronize()
            used_graph = True
        except Exception as exc:
            print(f"[WARN] {mode_name}: NPUGraph capture failed ({exc}); falling back to batched event timing")
            g = None

        times_us = []
        for _ in range(iters):
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            if used_graph:
                g.replay()
            else:
                for _ in range(graph_reps):
                    _call_gbsa(case, out)
            e.record()
            torch.npu.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0 / graph_reps)
        times_us.sort()
        p50 = statistics.median(times_us)
        p99 = times_us[min(int(len(times_us) * 0.99), len(times_us) - 1)]
        results[mode_name] = (p50, p99)
        tag = f"NPUGraph({graph_reps}x)" if used_graph else f"BatchEvent({graph_reps}x)"
        print(
            f"[BENCH] B={batch}, q={q_len}, S={seq_len}, overlap={overlap_ratio:.2f} | "
            f"{mode_name} [{tag}]: P50={p50:.2f} us, P99={p99:.2f} us"
        )
        del g
        torch.npu.empty_cache()

    speedup = results["baseline_X1"][0] / results["union_X3"][0]
    print(f"[SUMMARY] Speedup={speedup:.2f}x ({results['baseline_X1'][0]:.2f} -> {results['union_X3'][0]:.2f} us)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=112)
    parser.add_argument("--seq-len", type=int, default=16387)
    parser.add_argument("--overlap", type=float, default=0.85)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--graph-reps", type=int, default=20)
    args = parser.parse_args()

    _verify_dedup_and_fp32_ref(seq_len=16387, overlap_ratio=0.85, qk_scale=0.5)
    _verify_dedup_and_fp32_ref(seq_len=16387, overlap_ratio=0.85, qk_scale=1.5)
    results = [
        _run_accuracy_case("diag_B1_q3_S16387_ov85", batch=1, q_len=3, seq_len=16387, overlap_ratio=0.85),
        _run_accuracy_case("qwen4_d_verify_B16_S16387_ov85", batch=16, q_len=3, seq_len=16387, overlap_ratio=0.85),
        _run_accuracy_case("diag_B1_q3_S16387_ov100_multi_tile", batch=1, q_len=3, seq_len=16387, overlap_ratio=1.0),
        _run_accuracy_case("qwen4_d_verify_B8_S4098_ov0_worst", batch=8, q_len=3, seq_len=4098, overlap_ratio=0.0),
        _run_accuracy_case("qwen4_d_verify_B8_q2_S8193", batch=8, q_len=2, seq_len=8193, overlap_ratio=0.85),
        _run_accuracy_case("diag_B1_q3_S16_ov100_single_tile", batch=1, q_len=3, seq_len=16, overlap_ratio=1.0),
        _run_accuracy_case("qwen4_d_verify_B8_S15_short", batch=8, q_len=3, seq_len=15, overlap_ratio=0.5),
    ]
    _bench_case(
        batch=args.batch,
        q_len=3,
        seq_len=args.seq_len,
        overlap_ratio=args.overlap,
        iters=args.iters,
        graph_reps=args.graph_reps,
    )
    assert all(results), f"Accuracy failed: {sum(results)}/{len(results)} passed"


if __name__ == "__main__":
    main()
