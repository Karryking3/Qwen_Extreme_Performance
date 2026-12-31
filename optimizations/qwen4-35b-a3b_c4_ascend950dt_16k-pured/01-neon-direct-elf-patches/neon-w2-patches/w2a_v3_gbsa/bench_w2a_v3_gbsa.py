#!/usr/bin/env python3
"""Gate 1 verification & real-shuffled-block-table NPUGraph benchmark for W2-A v3."""

from __future__ import annotations

import os
import statistics
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention
from vllm_ascend.ops.gbsa import GBSAQuantMode, generic_block_sparse_attention_metadata
from vllm_ascend.ops.triton.qwen4_exp.gbsa_union_dedup import prepare_qsa_mxfp4_union_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item() / denom.item())


def _build_case(
    batch: int,
    u_q: int,
    seq_len: int,
    overlap: float,
    shuffle_block_table: bool,
    device: torch.device,
    seed: int = 42,
):
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 256
    groups = 512
    num_pages_per_req = (seq_len + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    total_pages = batch * num_pages_per_req + 8

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    tokens = batch * u_q
    q = torch.randint(0, 256, (tokens, num_q_heads, head_dim // 2), dtype=torch.uint8, device=device)
    k_cache = torch.randint(0, 256, (total_pages, GBSA_PAGE_SIZE, num_kv_heads, head_dim // 2), dtype=torch.uint8, device=device)
    v_cache = torch.randint(0, 256, (total_pages, GBSA_PAGE_SIZE, num_kv_heads, head_dim // 2), dtype=torch.uint8, device=device)
    q_scale = torch.randint(120, 134, (tokens, num_q_heads, head_dim // 64, 2), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    k_scale = torch.randint(120, 134, (total_pages, GBSA_PAGE_SIZE, num_kv_heads, head_dim // 64, 2), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    v_scale = torch.randint(120, 134, (total_pages, 2, num_kv_heads, head_dim, 2), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)

    if shuffle_block_table:
        perm = torch.randperm(total_pages - 1, generator=g, device=device, dtype=torch.int32) + 1
        block_table = perm[: batch * num_pages_per_req].view(batch, num_pages_per_req).contiguous()
    else:
        block_table = (
            torch.arange(1, batch * num_pages_per_req + 1, device=device, dtype=torch.int32)
            .view(batch, num_pages_per_req)
            .contiguous()
        )

    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    token_to_req = torch.arange(batch, device=device, dtype=torch.int32).repeat_interleave(u_q)
    base_pos = seq_len - u_q
    logical_positions = (
        torch.arange(u_q, device=device, dtype=torch.int32).repeat(batch) + base_pos
    )
    cu_q = torch.arange(0, tokens + 1, u_q, dtype=torch.int64, device=device)

    # Build compact_indices with target overlap across the u_q queries per request
    max_full_blks = seq_len // GBSA_COMPRESS_RATIO
    shared_k = int(groups * overlap)
    compact = torch.full((tokens, groups + GBSA_RESIDUAL_TOKENS), -1, dtype=torch.int32, device=device)
    cpu_g = torch.Generator()
    cpu_g.manual_seed(seed + 7)
    for b in range(batch):
        perm_blks = torch.randperm(max_full_blks, generator=cpu_g, dtype=torch.int32)
        shared = perm_blks[:shared_k]
        cursor = shared_k
        for s in range(u_q):
            row = b * u_q + s
            uniq_k = groups - shared_k
            uniq = perm_blks[cursor : cursor + uniq_k]
            cursor += uniq_k
            sel = torch.cat([shared, uniq], dim=0)
            sel, _ = torch.sort(sel)
            compact[row, :groups] = sel.to(device)
            pos = base_pos + s
            vis = min(pos + 1, seq_len)
            tail_start = (vis // GBSA_COMPRESS_RATIO) * GBSA_COMPRESS_RATIO
            rem = vis - tail_start
            for r_i in range(rem):
                compact[row, groups + r_i] = tail_start + r_i

    return dict(
        q=q, k_cache=k_cache, v_cache=v_cache,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
        compact=compact, block_table=block_table,
        token_to_req=token_to_req, logical_positions=logical_positions,
        seq_lens=seq_lens, cu_q=cu_q,
        num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
    )


def _prepare_real_x1_metadata(case: dict, u_q: int) -> torch.Tensor:
    """Build step-level shared X1 prepared_metadata matching input_adapter._prepare_gbsa."""
    B = case["seq_lens"].shape[0]
    kv_heads = case["num_kv_heads"]
    device = case["q"].device
    dummy_idx = torch.zeros((kv_heads, B * u_q, 512), dtype=torch.int32, device=device)
    dummy_cnt = torch.full((kv_heads, B * u_q), 512, dtype=torch.int32, device=device)
    used_q = case["seq_lens"].clamp_max(u_q)
    return generic_block_sparse_attention_metadata(
        dummy_idx,
        dummy_cnt,
        case["num_q_heads"],
        kv_heads,
        case["head_dim"],
        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=u_q,
        max_seqlen_kv=int(case["block_table"].shape[1] * GBSA_PAGE_SIZE),
        seqused_q=used_q,
        cu_seqlens_q=case["cu_q"],
        seqused_kv=case["seq_lens"],
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=GBSAQuantMode.FP4_E2M1_DYNAMIC_CX,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )


def test_phys_order_dedup_exact(device: torch.device) -> None:
    print("\n=== [TEST 1] Shuffled block_table physical-order dedup & exactMask verification ===")
    case = _build_case(batch=4, u_q=3, seq_len=16387, overlap=0.85, shuffle_block_table=True, device=device, seed=11)
    # Remap block_table IDs into [50000, 80000) to explicitly exceed the old 43,000-page cap & live 78,138 pages!
    case["block_table"] = case["block_table"] + 60000
    u_idx, u_cnt, e_mask, _ = prepare_qsa_mxfp4_union_inputs(
        case["compact"], case["logical_positions"], case["seq_lens"],
        case["block_table"], case["num_kv_heads"], 3, case["q_scale"], use_phys_order=True,
    )
    torch.npu.synchronize()

    bt_cpu = case["block_table"].cpu().tolist()
    compact_cpu = case["compact"].cpu().tolist()
    pos_cpu = case["logical_positions"].cpu().tolist()
    u_idx_cpu = u_idx[0].cpu().tolist()
    u_cnt_cpu = u_cnt[0].cpu().tolist()
    e_mask_cpu = e_mask[0].cpu().tolist()

    total_rev_phys = 0
    total_rev_orig = 0
    for b in range(4):
        cnt = u_cnt_cpu[b]
        blks = u_idx_cpu[b][:cnt]
        phys_blks = [(bt_cpu[b][blk >> 5] << 5) | (blk & 31) for blk in blks]
        for i in range(1, cnt):
            if phys_blks[i] <= phys_blks[i - 1]:
                total_rev_phys += 1
        # Compare against logical-order reverse count
        log_sorted = sorted(blks)
        log_phys = [(bt_cpu[b][blk >> 5] << 5) | (blk & 31) for blk in log_sorted]
        for i in range(1, cnt):
            if log_phys[i] < log_phys[i - 1]:
                total_rev_orig += 1

        # Verify exact set and causal mask match CPU reference
        ref_map: dict[int, int] = {}
        vis_list = []
        for s in range(3):
            vis = min(pos_cpu[b * 3 + s] + 1, 16387)
            vis_list.append(vis)
            full_b = vis // 4
            for grp in compact_cpu[b * 3 + s][:512]:
                if 0 <= grp < full_b:
                    ref_map[grp] = ref_map.get(grp, 0) | (1 << s)
            if vis % 4 > 0:
                ref_map[full_b] = ref_map.get(full_b, 0) | (1 << s)
        assert cnt == len(ref_map), f"req {b}: cnt={cnt} != ref={len(ref_map)}"
        for i, blk in enumerate(blks):
            assert blk in ref_map, f"req {b}: unexpected blk {blk}"
            for k in range(4):
                tok = blk * 4 + k
                cm = 0
                for s in range(3):
                    if tok < vis_list[s]:
                        cm |= (1 << s)
                exp = ref_map[blk] & cm
                got = e_mask_cpu[b][i * 4 + k]
                assert got == exp, f"req {b} blk {blk} k={k}: got={got} exp={exp}"

    assert total_rev_phys == 0, f"Physical-order reverse pairs = {total_rev_phys} != 0!"
    print(f"  [PASS] BIT-EXACT dedup + exactMask! reverse_pairs: logical_order={total_rev_orig} -> phys_order={total_rev_phys}")


def test_shuffled_benchmark(device: torch.device) -> None:
    print("\n=== [TEST 2] B=112, q=3, S=16387, ov=0.85 NPUGraph(20x) — Real X1 (shared meta) vs W2-A v3 ===")
    for shuffled in (False, True):
        tag = "SHUFFLED_BT (~50% rev)" if shuffled else "MONOTONIC_BT (0% rev)"
        case = _build_case(batch=112, u_q=3, seq_len=16387, overlap=0.85, shuffle_block_table=shuffled, device=device, seed=99)
        x1_meta = _prepare_real_x1_metadata(case, 3)
        out_buf = torch.empty((112 * 3, 16, 256), dtype=torch.bfloat16, device=device)

        def _run_mode(union_en: str, phys_en: str) -> float:
            os.environ["VLLM_ASCEND_QSA_MXFP4_UNION"] = union_en
            os.environ["VLLM_ASCEND_QSA_MXFP4_UNION_PHYS_ORDER"] = phys_en
            meta_arg = None if union_en == "1" else x1_meta

            def _call():
                qsa_gbsa_attention(
                    case["q"], case["k_cache"], case["v_cache"],
                    case["compact"], case["block_table"],
                    case["token_to_req"], case["logical_positions"],
                    case["seq_lens"], out_buf,
                    prepared_metadata=meta_arg,
                    query_start_loc=case["cu_q"],
                    max_query_len=3,
                    q_scale=case["q_scale"],
                    k_scale=case["k_scale"],
                    v_scale=case["v_scale"],
                )

            _call()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                for _ in range(20):
                    _call()
            torch.npu.synchronize()
            for _ in range(5):
                g.replay()
            torch.npu.synchronize()
            ts = []
            for _ in range(30):
                s_ev = torch.npu.Event(enable_timing=True)
                e_ev = torch.npu.Event(enable_timing=True)
                s_ev.record()
                g.replay()
                e_ev.record()
                torch.npu.synchronize()
                ts.append(s_ev.elapsed_time(e_ev) * 1000.0 / 20.0)
            assert torch.isfinite(out_buf).all(), f'Non-finite output in union={union_en} phys={phys_en}!'
            return statistics.median(ts)

        t_x1 = _run_mode("0", "0")
        t_v2_log = _run_mode("1", "0")
        t_v2_phys = _run_mode("1", "1")
        print(f"  [{tag}]")
        print(f"    Real X1 (shared meta)     : {t_x1:7.2f} us/L  (10L = {t_x1*10/1000:.2f} ms/step)")
        print(f"    W2-A v3 (logical order)   : {t_v2_log:7.2f} us/L  (10L = {t_v2_log*10/1000:.2f} ms/step, save={(t_x1-t_v2_log)*10/1000:+.2f} ms/step)")
        print(f"    W2-A v3 (PHYS order)      : {t_v2_phys:7.2f} us/L  (10L = {t_v2_phys*10/1000:.2f} ms/step, save={(t_x1-t_v2_phys)*10/1000:+.2f} ms/step)")


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    test_phys_order_dedup_exact(device)
    test_shuffled_benchmark(device)
    print("\nW2-A V3 GATE 1 COMPLETE!")


if __name__ == "__main__":
    main()
