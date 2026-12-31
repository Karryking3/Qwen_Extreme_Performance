#!/usr/bin/env python3
"""Gate 1 accuracy + NPUGraph P50 benchmark for N-4A (Fused GDN Prepare + CausalConv1d, 4342 non-contig pages)."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gdn_prepare_conv1d_elf import BA_WIDTH, CONV_W, D_DIM, build_gdn_n4_conv1d_elf
from n4_gdn_conv1d_runtime import try_run_gdn_prepare_conv1d_elf


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    rf = ref.double().reshape(-1)
    gf = got.double().reshape(-1)
    max_abs = (rf - gf).abs().max().item()
    cos = F.cosine_similarity(rf.unsqueeze(0), gf.unsqueeze(0)).item()
    print(f"[ACC] {name:14s} max_abs={max_abs:.6f}  cos_sim={cos:.8f}", flush=True)


def _bench_graph_us(fn, iters: int = 80, repeats: int = 11) -> float:
    for _ in range(5):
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


def fp32_ref(mixed_qkvz, mixed_ba, conv_state, weight_t, conv_idx, num_acc, off, null_id=0):
    B = conv_idx.numel()
    T = mixed_qkvz.shape[0]
    out_qkv = torch.zeros((T, D_DIM), dtype=torch.bfloat16, device=mixed_qkvz.device)
    out_b = mixed_ba[:, :BA_WIDTH].clone()
    out_a = mixed_ba[:, BA_WIDTH:].clone()
    cs_out = conv_state.clone()
    wf = weight_t.float()
    for b in range(B):
        qs = int(off[b].item())
        qe = int(off[b + 1].item())
        seg = qe - qs
        pg = int(conv_idx[b].item())
        if pg == null_id or pg < 0 or seg <= 0:
            continue
        ao = int(num_acc[b].item()) - 1
        s0 = conv_state[pg, ao + 0].float()
        s1 = conv_state[pg, ao + 1].float()
        s2 = conv_state[pg, ao + 2].float()
        xs = [mixed_qkvz[qs + p, :D_DIM].float() for p in range(seg)]
        if seg >= 1:
            out_qkv[qs + 0] = F.silu(s0 * wf[0] + s1 * wf[1] + s2 * wf[2] + xs[0] * wf[3]).to(torch.bfloat16)
        if seg >= 2:
            out_qkv[qs + 1] = F.silu(s1 * wf[0] + s2 * wf[1] + xs[0] * wf[2] + xs[1] * wf[3]).to(torch.bfloat16)
        if seg >= 3:
            out_qkv[qs + 2] = F.silu(s2 * wf[0] + xs[0] * wf[1] + xs[1] * wf[2] + xs[2] * wf[3]).to(torch.bfloat16)
        cs_out[pg, 0] = conv_state[pg, ao + 1]
        cs_out[pg, 1] = conv_state[pg, ao + 2]
        for p in range(seg):
            cs_out[pg, 2 + p] = mixed_qkvz[qs + p, :D_DIM]
    return out_qkv, out_b, out_a, cs_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--pages", type=int, default=4342)
    ap.add_argument("--elf-dir", type=str, default="/tmp/n4_gdn_conv1d_elf_v1")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, L, PAGES = args.batch, 3, args.pages
    T = B * L

    elf_path = build_gdn_n4_conv1d_elf(args.elf_dir, has_bias=False, use_silu=True)

    g = torch.Generator(device=device)
    g.manual_seed(20261229)
    mixed_qkvz = torch.randn((T, 12288), device=device, dtype=torch.bfloat16, generator=g)
    mixed_qkvz.mul_(0.25)
    mixed_ba = torch.randn((T, 2 * BA_WIDTH), device=device, dtype=torch.bfloat16, generator=g)
    mixed_ba.mul_(0.25)
    weight_t = torch.randn((CONV_W, D_DIM), device=device, dtype=torch.bfloat16, generator=g)
    weight_t.mul_(0.1)

    # Non-contiguous unified-pool conv_state (4342 pages, stride0=65536 > 5*8192=40960, in-place init to avoid OOM)
    cs_pool = torch.randn((PAGES, 65536), device=device, dtype=torch.bfloat16, generator=g)
    cs_pool.mul_(0.25)
    conv_state = cs_pool[:, : 5 * D_DIM].view(PAGES, 5, D_DIM)
    assert not conv_state.is_contiguous()

    p_start = max(1, PAGES - B - 10)
    conv_idx = torch.arange(p_start, p_start + B, device=device, dtype=torch.int32)
    num_acc = torch.tensor([(i % 3) + 1 for i in range(B)], device=device, dtype=torch.int32)
    off = torch.arange(0, T + 1, L, device=device, dtype=torch.int32)

    cs_act_init = conv_state[p_start : p_start + B].cpu().clone()

    # Reference on active slice
    ref_qkv, ref_b, ref_a, _ = fp32_ref(mixed_qkvz, mixed_ba, conv_state, weight_t, conv_idx, num_acc, off)
    # Build expected active conv_state via fp32_ref directly on small clone
    cs_small = cs_act_init.to(device)
    idx_small = torch.arange(0, B, device=device, dtype=torch.int32)
    _, _, _, cs_small_ref = fp32_ref(mixed_qkvz, mixed_ba, cs_small, weight_t, idx_small, num_acc, off, null_id=-1)
    cs_act_ref = cs_small_ref.cpu()

    out_qkv = torch.empty((T, D_DIM), device=device, dtype=torch.bfloat16)
    out_b = torch.empty((T, BA_WIDTH), device=device, dtype=torch.bfloat16)
    out_a = torch.empty((T, BA_WIDTH), device=device, dtype=torch.bfloat16)

    hit = try_run_gdn_prepare_conv1d_elf(
        mixed_qkvz, conv_state, weight_t,
        conv_state_indices=conv_idx, num_accepted_tokens=num_acc, query_start_loc=off,
        max_query_len=L, out_qkv=out_qkv, mixed_ba=mixed_ba, out_b=out_b, out_a=out_a,
        elf_path=str(elf_path),
    )
    assert hit, "try_run_gdn_prepare_conv1d_elf returned False!"
    torch.npu.synchronize()

    print(f"=== Gate 1 N-4A (Non-contig conv_st0={conv_state.stride(0)}, pages={PAGES}, mixed_qkvz=12288) ===", flush=True)
    _metrics("OutQKV", ref_qkv.cpu(), out_qkv.cpu())
    _metrics("OutB", ref_b.cpu(), out_b.cpu())
    _metrics("OutA", ref_a.cpu(), out_a.cpu())
    _metrics("ConvState_act", cs_act_ref, conv_state[p_start : p_start + B].cpu())

    # Benchmark vs baseline (fused_gdn_prepare + fla_npu causal_conv1d_update)
    us_n4 = _bench_graph_us(
        lambda: try_run_gdn_prepare_conv1d_elf(
            mixed_qkvz, conv_state, weight_t,
            conv_state_indices=conv_idx, num_accepted_tokens=num_acc, query_start_loc=off,
            max_query_len=L, out_qkv=out_qkv, mixed_ba=mixed_ba, out_b=out_b, out_a=out_a,
            elf_path=str(elf_path),
        )
    )
    print(f"[PERF] N-4A Fused Prepare+Conv1d : {us_n4:.2f} us/layer", flush=True)

    try:
        from fla_npu.ops.ascendc import causal_conv1d_update
        from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare

        core_out = torch.empty((T, BA_WIDTH, 128), device=device, dtype=torch.bfloat16)
        out_base = torch.empty((T, D_DIM), device=device, dtype=torch.bfloat16)
        def run_base():
            mq, _z, _b, _a, _ = fused_gdn_prepare(mixed_qkvz, mixed_ba, D_DIM, BA_WIDTH, 128, core_attn_out=core_out)
            causal_conv1d_update(
                mq, conv_state, weight_t, bias=None, activation="silu",
                conv_state_indices=conv_idx, num_accepted_tokens=num_acc,
                query_start_loc=off, max_query_len=L, null_block_id=0, out=out_base,
            )
        us_base = _bench_graph_us(run_base)
        print(f"[PERF] Baseline Prepare+Conv1d   : {us_base:.2f} us/layer (speedup={us_base/us_n4:.2f}x)", flush=True)
    except Exception as exc:
        print(f"[WARN] Baseline Prepare+Conv1d unavailable: {exc}", flush=True)


if __name__ == "__main__":
    main()
