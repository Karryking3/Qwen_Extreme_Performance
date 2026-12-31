#!/usr/bin/env python3
"""Gate 1 bit-exact accuracy & NPUGraph P50 ablation benchmark for GDN N-1 v4 (v3 vs v4a vs v4b)."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for cand in [
    THIS_DIR.parent / "phase4_n1_gdn_verify_norm",
    Path("/tmp/phase4_n1_gdn_verify_norm"),
    Path("/vllm-workspace/vllm-ascend/vllm_ascend/ops/tilelang/gdn_recoverssm"),
]:
    if cand.is_dir():
        sys.path.insert(0, str(cand))

from gdn_lazy_verify_norm_v4_elf import HEAD_DIM, REPLAY_DIM, build_n1_elf
from n1_gdn_runtime import try_run_gdn_n1_elf


def _check_exact(name: str, ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    rf = ref.detach().cpu().double().reshape(-1)
    gf = got.detach().cpu().double().reshape(-1)
    diff = (rf - gf).abs()
    max_abs = float(diff.max().item())
    exact = float((diff == 0.0).double().mean().item()) * 100.0
    print(f"  [ACC] {name:24s} max_abs={max_abs:.6e}  exact={exact:.4f}%", flush=True)
    return max_abs, exact


def _bench_graph_us(fn, warmup: int = 10, iters: int = 60, inner: int = 20) -> float:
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
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--pages", type=int, default=4342)
    ap.add_argument("--elf-dir", type=str, default="/tmp/n1_gdn_elf_v4_gate1")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, L, HK, HV = args.batch, args.window, 16, 32
    TOKENS = B * L
    PAGES = args.pages
    BLOCKS = 28

    elf_v3 = str(
        build_n1_elf(
            args.elf_dir,
            has_gated_norm=True,
            blocks=BLOCKS,
            v4_aic_prefetch=False,
            v4_aiv_early_mte2=False,
            tag_suffix="_v3",
        )
    )
    elf_v4a = str(
        build_n1_elf(
            args.elf_dir,
            has_gated_norm=True,
            blocks=BLOCKS,
            v4_aic_prefetch=True,
            v4_aiv_early_mte2=False,
            tag_suffix="_v4a_aic_pf",
        )
    )
    elf_v4b = str(
        build_n1_elf(
            args.elf_dir,
            has_gated_norm=True,
            blocks=BLOCKS,
            v4_aic_prefetch=True,
            v4_aiv_early_mte2=True,
            tag_suffix="_v4b_aic_aiv",
        )
    )

    g = torch.Generator(device=device)
    g.manual_seed(42)
    A_log = torch.randn((HV,), device=device, dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_bias = (torch.randn((HV,), device=device, dtype=torch.float32, generator=g) * 0.2).to(torch.bfloat16)
    a = torch.randn((TOKENS, HV), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    b = torch.randn((TOKENS, HV), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    mixed_qkv = torch.randn((TOKENS, 8192), device=device, dtype=torch.bfloat16, generator=g) * 0.3
    q_strided = mixed_qkv[:, 0:2048].view(1, TOKENS, HK, HEAD_DIM)
    k_strided = mixed_qkv[:, 2048:4096].view(1, TOKENS, HK, HEAD_DIM)
    v_strided = mixed_qkv[:, 4096:8192].view(1, TOKENS, HV, HEAD_DIM)
    z_in = torch.randn((TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.8
    norm_w = (torch.randn((HEAD_DIM,), device=device, dtype=torch.float32, generator=g) * 0.3 + 1.0).to(torch.bfloat16)

    s_elems = HV * HEAD_DIM * HEAD_DIM
    s_pad = 65536
    S_pool = torch.randn((PAGES, s_elems + s_pad), device=device, dtype=torch.bfloat16, generator=g)
    S_pool.mul_(0.2)
    S0 = S_pool[:, :s_elems].view(PAGES, HV, HEAD_DIM, HEAD_DIM)
    r_elems = HV * L * REPLAY_DIM
    r_pad = 4096
    R_pool = torch.randn((PAGES, r_elems + r_pad), device=device, dtype=torch.float32, generator=g)
    R_pool.mul_(0.1)
    R0 = R_pool[:, :r_elems].view(PAGES, HV, L, REPLAY_DIM)
    R0[..., 256] = torch.rand((PAGES, HV, L), device=device, dtype=torch.float32, generator=g) * 0.45 + 0.5
    Off = torch.arange(0, TOKENS + 1, L, device=device, dtype=torch.int32)
    p_start = max(1, PAGES - B - 10)
    PageIds_mat = torch.zeros((B, 3), device=device, dtype=torch.int32)
    PageIds_mat[:, 0] = torch.arange(p_start, p_start + B, device=device, dtype=torch.int32)
    PageIds = PageIds_mat[:, 0]

    PendingMix = torch.zeros((PAGES,), device=device, dtype=torch.int32)
    PendingMix[p_start : p_start + B] = torch.tensor([(i % 4) for i in range(B)], device=device, dtype=torch.int32)
    PendingFull = torch.full((PAGES,), L, device=device, dtype=torch.int32)
    PendingFull[0] = 0

    S_init = S0[p_start : p_start + B].cpu().clone()
    R_init = R0[p_start : p_start + B].cpu().clone()

    def _run_once(elf_p: str, pend: torch.Tensor):
        S0[p_start : p_start + B].copy_(S_init.to(device))
        R0[p_start : p_start + B].copy_(R_init.to(device))
        out_buf = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)
        fused_flag = [False]
        res = try_run_gdn_n1_elf(
            A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
            checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
            state_indices=PageIds, spec_query_len=L, pending_commit_lens=pend,
            out=out_buf, elf_path=elf_p,
            z=z_in, norm_weight=norm_w, norm_eps=1e-6, fused_norm_out=fused_flag,
        )
        assert res is not None and fused_flag[0], f"Kernel did not hit: {elf_p}"
        torch.npu.synchronize()
        return out_buf.cpu().clone(), S0[p_start : p_start + B].cpu().clone(), R0[p_start : p_start + B].cpu().clone()

    print("=== Gate 1 Bit-Exact Accuracy (PendingMix 0..3) ===", flush=True)
    o_v3, s_v3, r_v3 = _run_once(elf_v3, PendingMix)
    for tag, elf_p in [("v4a_aic_pf", elf_v4a), ("v4b_aic_aiv", elf_v4b)]:
        o_g, s_g, r_g = _run_once(elf_p, PendingMix)
        print(f"--- {tag} vs v3 ---", flush=True)
        m_o, _ = _check_exact(f"{tag}_Out", o_v3, o_g)
        m_s, _ = _check_exact(f"{tag}_State", s_v3, s_g)
        m_r, _ = _check_exact(f"{tag}_Replay", r_v3, r_g)
        assert m_o == 0.0 and m_s == 0.0 and m_r == 0.0, f"{tag} NOT bit-exact!"

    print("=== Gate 1 NPUGraph P50 Benchmark (B=112, L=3, 30 GDN layers) ===", flush=True)
    out_bench = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)
    for mode_name, pend in [("PendingFull(prev=3)", PendingFull), ("PendingMix(0..3)", PendingMix)]:
        us_v3 = _bench_graph_us(
            lambda: try_run_gdn_n1_elf(
                A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
                checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
                state_indices=PageIds, spec_query_len=L, pending_commit_lens=pend,
                out=out_bench, elf_path=elf_v3,
                z=z_in, norm_weight=norm_w, norm_eps=1e-6,
            )
        )
        us_v4a = _bench_graph_us(
            lambda: try_run_gdn_n1_elf(
                A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
                checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
                state_indices=PageIds, spec_query_len=L, pending_commit_lens=pend,
                out=out_bench, elf_path=elf_v4a,
                z=z_in, norm_weight=norm_w, norm_eps=1e-6,
            )
        )
        us_v4b = _bench_graph_us(
            lambda: try_run_gdn_n1_elf(
                A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
                checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
                state_indices=PageIds, spec_query_len=L, pending_commit_lens=pend,
                out=out_bench, elf_path=elf_v4b,
                z=z_in, norm_weight=norm_w, norm_eps=1e-6,
            )
        )
        d_v4a = us_v4a - us_v3
        d_v4b = us_v4b - us_v3
        print(
            f"[PERF {mode_name:19s}] v3={us_v3:.2f} us | v4a={us_v4a:.2f} us ({d_v4a:+.2f} us, 30L={d_v4a*30/1000:+.3f} ms) "
            f"| v4b={us_v4b:.2f} us ({d_v4b:+.2f} us, 30L={d_v4b*30/1000:+.3f} ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
