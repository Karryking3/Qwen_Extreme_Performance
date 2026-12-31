#!/usr/bin/env python3
"""Gate 1 accuracy (Top-512 recall vs CANN quant_lightning_indexer) + NPUGraph P50 benchmark for N-6."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from n6_qli_runtime import try_run_qli_n6_elf
from qli_mxfp4_elf import build_qli_n6_elf


def _bench_graph_us(fn, iters: int = 40, repeats: int = 9) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(iters):
            fn()
    torch.npu.synchronize()
    times = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--seq-k", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--elf-dir", type=str, default="/tmp/n6_qli_elf_v1")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, L, HQ, D = args.batch, 3, 16, 128
    T = B * L
    SK = args.seq_k
    PAGES_PER_REQ = (SK + 63) // 64
    NUM_PAGES = B * PAGES_PER_REQ + 16

    elf_path = build_qli_n6_elf(args.elf_dir)

    import cann_ops_transformer  # noqa: F401
    from vllm_ascend.models.qwen4_exp.lightning_indexer import quantize_indexer_rows

    g = torch.Generator(device=device)
    g.manual_seed(20261229)
    q_bf16 = torch.randn((T, HQ, D), device=device, dtype=torch.bfloat16, generator=g)
    q_bf16.mul_(0.5)
    k_bf16 = torch.randn((NUM_PAGES * 64, 1, D), device=device, dtype=torch.bfloat16, generator=g)
    k_bf16.mul_(0.5)

    q_in, q_scale = quantize_indexer_rows(q_bf16, quant_mode=5)
    k_flat, ks_flat = quantize_indexer_rows(k_bf16, quant_mode=5)
    k_cache = k_flat.view(NUM_PAGES, 64, 1, 64).contiguous()
    k_scale = ks_flat.view(NUM_PAGES, 64, 1, 2, 2).contiguous()
    weights = torch.ones((T, HQ), device=device, dtype=torch.float32)

    perm = torch.randperm(NUM_PAGES, device=device, dtype=torch.int32, generator=g)
    block_table = perm[: B * PAGES_PER_REQ].view(B, PAGES_PER_REQ).contiguous()
    cu_q = torch.arange(0, T + 1, L, device=device, dtype=torch.int32)
    seqused_k = torch.full((B,), SK, device=device, dtype=torch.int32)
    cmp_res_k = torch.full((B,), 2, device=device, dtype=torch.int32)

    # Baseline CANN QuantLightningIndexerV2
    ops = torch.ops.cann_ops_transformer
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_res_k,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
    )
    meta = ops.quant_lightning_indexer_metadata(HQ, 1, D, args.topk, batch_size=B, quant_mode=5, **common)
    ref_groups, _ = ops.quant_lightning_indexer(
        q_in, k_cache, weights, q_scale, k_scale, args.topk,
        quant_mode=5, block_table=block_table, metadata=meta, return_value=0, **common,
    )
    torch.npu.synchronize()

    got_groups = try_run_qli_n6_elf(
        q_in, q_scale, k_cache, k_scale, weights, block_table, cu_q, seqused_k, cmp_res_k,
        args.topk, elf_path=str(elf_path),
    )
    assert got_groups is not None, "try_run_qli_n6_elf returned None!"
    torch.npu.synchronize()

    # Exact Top-512 set overlap recall across all 336 query rows
    ref_cpu = ref_groups.squeeze(1).cpu().tolist()
    got_cpu = got_groups.squeeze(1).cpu().tolist()
    recalls = []
    for r_row, g_row in zip(ref_cpu, got_cpu):
        rs = set(x for x in r_row if x >= 0)
        gs = set(x for x in g_row if x >= 0)
        recalls.append(len(rs & gs) / max(len(rs), 1))
    print(
        f"[ACC] Top-{args.topk} Set Recall (336 rows): mean={sum(recalls)/len(recalls):.6f}  min={min(recalls):.6f}",
        flush=True,
    )

    us_base = _bench_graph_us(
        lambda: ops.quant_lightning_indexer(
            q_in, k_cache, weights, q_scale, k_scale, args.topk,
            quant_mode=5, block_table=block_table, metadata=meta, return_value=0, **common,
        )
    )
    us_n6 = _bench_graph_us(
        lambda: try_run_qli_n6_elf(
            q_in, q_scale, k_cache, k_scale, weights, block_table, cu_q, seqused_k, cmp_res_k,
            args.topk, elf_path=str(elf_path),
        )
    )
    print(f"[PERF] Baseline QLI V2 (mode 5) : {us_base:.2f} us/layer", flush=True)
    print(f"[PERF] N-6 MXFP4 Direct-ELF+TopK: {us_n6:.2f} us/layer (speedup={us_base/us_n6:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
