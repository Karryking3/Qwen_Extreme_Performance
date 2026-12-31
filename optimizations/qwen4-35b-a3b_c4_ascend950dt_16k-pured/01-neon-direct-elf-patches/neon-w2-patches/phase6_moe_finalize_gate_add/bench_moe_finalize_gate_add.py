#!/usr/bin/env python3
"""Gate 1 CPU-FP64 + Online Unfused Accuracy & 42-Layer NPUGraph P50 Benchmark for Path C."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from moe_finalize_gate_add_elf import H_DIM, TOP_K, build_moe_finalize_gate_add_elf
from moe_finalize_gate_add_runtime import try_run_moe_finalize_gate_add_elf


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    rf = ref.detach().cpu().double().reshape(-1)
    gf = got.detach().cpu().double().reshape(-1)
    max_abs = float((rf - gf).abs().max().item())
    denom = rf.norm() * gf.norm()
    cos = 1.0 if denom.item() == 0.0 else float(torch.dot(rf, gf).item() / denom.item())
    exact_pct = float((ref.detach().cpu() == got.detach().cpu()).float().mean().item() * 100.0)
    print(f"  [ACC] {name:28s} max_abs={max_abs:.6e}  cos={cos:.8f}  bit_exact={exact_pct:.2f}%", flush=True)
    return max_abs, cos


def _ref_cpu_fp64(perm: torch.Tensor, idx: torch.Tensor, probs: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    m = shared.shape[0]
    pf = perm.detach().cpu().double()
    idx_m = idx.detach().cpu().long().view(m, TOP_K)
    wf = probs.detach().cpu().to(torch.bfloat16).double()
    sf = shared.detach().cpu().double()
    gf = gate.detach().cpu().double().view(m, 1)
    routed = (pf[idx_m] * wf.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16).double()
    scale = torch.sigmoid(gf).to(torch.bfloat16).double()
    gated = (sf * scale).to(torch.bfloat16).double()
    return (gated + routed).to(torch.bfloat16)


def _bench_graph_us(fn, warmup: int = 15, iters: int = 80, inner: int = 42) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(inner):
            fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / inner)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=336)
    ap.add_argument("--elf-dir", type=str, default="/tmp/moe_finalize_gate_add_elf")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    elf_path = str(build_moe_finalize_gate_add_elf(args.elf_dir))

    from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add

    g = torch.Generator(device=device)
    g.manual_seed(42)

    for m in (1, 7, 112, args.tokens):
        perm = (torch.randn((m * TOP_K, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
        idx = torch.randperm(m * TOP_K, device=device, dtype=torch.int32, generator=g)
        probs = torch.softmax(torch.randn((m, TOP_K), device=device, dtype=torch.float32, generator=g), dim=-1).to(torch.bfloat16)
        shared = (torch.randn((m, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
        gate = (torch.randn((m, 1), device=device, dtype=torch.float32, generator=g) * 1.5).to(torch.bfloat16)

        routed_npu = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=perm,
            sorted_indices=idx,
            probs=probs,
        )
        ref_online = shared_expert_gate_add(shared, gate, routed_npu)
        ref_fp64 = _ref_cpu_fp64(perm, idx, probs, shared, gate)
        out_got = torch.empty((m, H_DIM), device=device, dtype=torch.bfloat16)
        res = try_run_moe_finalize_gate_add_elf(perm, idx, probs, shared, gate, out=out_got, elf_path=elf_path)
        assert res is not None, f"Fused ELF fell back at M={m}"
        torch.npu.synchronize()

        print(f"=== Gate 1 M={m} (H={H_DIM}, top_k={TOP_K}) ===", flush=True)
        _metrics("Fused_vs_CPU_FP64", ref_fp64, out_got)
        _metrics("Fused_vs_OnlineUnfused", ref_online, out_got)

    m = args.tokens
    perm = (torch.randn((m * TOP_K, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
    idx = torch.randperm(m * TOP_K, device=device, dtype=torch.int32, generator=g)
    probs = torch.softmax(torch.randn((m, TOP_K), device=device, dtype=torch.float32, generator=g), dim=-1).to(torch.bfloat16)
    shared = (torch.randn((m, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
    gate = (torch.randn((m, 1), device=device, dtype=torch.float32, generator=g) * 1.5).to(torch.bfloat16)
    out_buf = torch.empty((m, H_DIM), device=device, dtype=torch.bfloat16)

    def _run_unfused():
        r = torch_npu.npu_moe_token_unpermute(permuted_tokens=perm, sorted_indices=idx, probs=probs)
        return shared_expert_gate_add(shared, gate, r)

    def _run_fused():
        return try_run_moe_finalize_gate_add_elf(perm, idx, probs, shared, gate, out=out_buf, elf_path=elf_path)

    us_unfused = _bench_graph_us(_run_unfused)
    us_fused = _bench_graph_us(_run_fused)
    print(
        f"[PERF M={m}, 42L] Unfused={us_unfused:.2f} us/L ({us_unfused*42/1000:.3f} ms/step)  |  "
        f"Fused={us_fused:.2f} us/L ({us_fused*42/1000:.3f} ms/step)  |  "
        f"Saved={(us_unfused - us_fused)*42/1000:.3f} ms/step ({us_unfused/us_fused:.2f}x)",
        flush=True,
    )


if __name__ == "__main__":
    main()
