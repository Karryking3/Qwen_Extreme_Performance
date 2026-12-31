#!/usr/bin/env python3
"""Gate 1 accuracy (2-step cold->steady FP8 lifecycle) & NPUGraph P50 benchmark for GDN N-1 v5 FP8."""

import argparse
import ctypes
import json
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
for cand in [
    THIS_DIR,
    THIS_DIR.parent / "phase4_n1_gdn_verify_norm",
    Path("/tmp/phase11_n11_gdn_v5_fp8"),
    Path("/tmp/phase4_n1_gdn_verify_norm"),
]:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from gdn_lazy_verify_norm_elf import build_n1_elf
from gdn_lazy_verify_norm_v5_fp8_elf import HEAD_DIM, REPLAY_DIM, build_n1_v5_fp8_elf
from gdn_v5_quant_qk_elf import build_quant_qk_elf
from n1_gdn_runtime import N1ElfLauncher, try_run_gdn_n1_elf


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    rf = ref.detach().cpu().double().reshape(-1)
    gf = got.detach().cpu().double().reshape(-1)
    max_abs = float((rf - gf).abs().max().item())
    denom = rf.norm() * gf.norm()
    cos = 1.0 if denom.item() == 0.0 else float(torch.dot(rf, gf).item() / denom.item())
    print(f"  [ACC] {name:28s} max_abs={max_abs:.6e}  cos={cos:.8f}", flush=True)
    return max_abs, cos


def _dequant_fp8_state_cpu(S_bf16_pages: torch.Tensor) -> torch.Tensor:
    """Dequantize in-place 16.5 KB/head Per-Row FP8-E4M3FN state back to float32 [B, 32, 128, 128]."""
    raw_u8 = S_bf16_pages.detach().cpu().contiguous().view(torch.uint8)
    B, HV = S_bf16_pages.shape[0], S_bf16_pages.shape[1]
    raw_u8 = raw_u8.reshape(B, HV, 32768)
    fp8_bytes = raw_u8[:, :, :16384].reshape(B, HV, 128, 128).to(torch.int32)
    sc_f32 = raw_u8[:, :, 16384:16896].contiguous().view(torch.float32).reshape(B, HV, 128, 1)

    sgn = ((fp8_bytes & 0x80) != 0)
    exp = (fp8_bytes >> 3) & 0x0F
    man = fp8_bytes & 0x07
    val = torch.where(
        exp == 0,
        man.float() * (2.0 ** -9),
        torch.ldexp(1.0 + man.float() / 8.0, exp - 7),
    )
    val = torch.where(sgn, -val, val)
    return val * sc_f32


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
    ap.add_argument("--elf-dir", type=str, default="/tmp/n1_gdn_elf_v5_fp8")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, L, HK, HV = args.batch, args.window, 16, 32
    TOKENS = B * L
    PAGES = args.pages
    BLOCKS = 28

    elf_v3 = str(build_n1_elf(args.elf_dir, has_gated_norm=True, blocks=BLOCKS))
    elf_qk = Path(build_quant_qk_elf(args.elf_dir, hk=HK, max_tokens=512, progs=56))
    elf_v5 = Path(build_n1_v5_fp8_elf(args.elf_dir, has_gated_norm=True, blocks=BLOCKS))

    kern_qk = N1ElfLauncher(elf_qk)
    kern_v5 = N1ElfLauncher(elf_v5)

    g = torch.Generator(device=device)
    g.manual_seed(42)
    A_log = torch.randn((HV,), device=device, dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_bias = (torch.randn((HV,), device=device, dtype=torch.float32, generator=g) * 0.2).to(torch.float32)
    dt_bias_bf16 = dt_bias.to(torch.bfloat16)
    a = torch.randn((TOKENS, HV), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    b = torch.randn((TOKENS, HV), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    mixed_qkv = torch.randn((TOKENS, 8192), device=device, dtype=torch.bfloat16, generator=g) * 0.3
    q_strided = mixed_qkv[:, 0:2048].view(1, TOKENS, HK, HEAD_DIM)
    k_strided = mixed_qkv[:, 2048:4096].view(1, TOKENS, HK, HEAD_DIM)
    v_strided = mixed_qkv[:, 4096:8192].view(1, TOKENS, HV, HEAD_DIM)
    z_in = torch.randn((TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.8
    norm_w = (torch.randn((HEAD_DIM,), device=device, dtype=torch.float32, generator=g) * 0.3 + 1.0)
    norm_w_bf16 = norm_w.to(torch.bfloat16)

    s_elems = HV * HEAD_DIM * HEAD_DIM
    s_pad = 65536
    S_pool_v3 = torch.randn((PAGES, s_elems + s_pad), device=device, dtype=torch.bfloat16, generator=g)
    S_pool_v3.mul_(0.2)
    S_v3 = S_pool_v3[:, :s_elems].view(PAGES, HV, HEAD_DIM, HEAD_DIM)

    S_pool_v5 = S_pool_v3.clone()
    S_v5 = S_pool_v5[:, :s_elems].view(PAGES, HV, HEAD_DIM, HEAD_DIM)

    r_elems = HV * L * REPLAY_DIM
    r_pad = 4096
    R_pool_v3 = torch.randn((PAGES, r_elems + r_pad), device=device, dtype=torch.float32, generator=g)
    R_pool_v3.mul_(0.1)
    R_v3 = R_pool_v3[:, :r_elems].view(PAGES, HV, L, REPLAY_DIM)
    R_v3[..., 256] = torch.rand((PAGES, HV, L), device=device, dtype=torch.float32, generator=g) * 0.45 + 0.5
    R_pool_v5 = R_pool_v3.clone()
    R_v5 = R_pool_v5[:, :r_elems].view(PAGES, HV, L, REPLAY_DIM)

    Off = torch.arange(0, TOKENS + 1, L, device=device, dtype=torch.int32)
    p_start = max(1, PAGES - B - 10)
    PageIds_mat = torch.zeros((B, 3), device=device, dtype=torch.int32)
    PageIds_mat[:, 0] = torch.arange(p_start, p_start + B, device=device, dtype=torch.int32)
    PageIds = PageIds_mat[:, 0]
    PageIds_c = PageIds.contiguous()

    # Static v5 Q/K FP8 workspace (1.4 MB, L2-hot)
    Q_fp8 = torch.empty((512, HK, HEAD_DIM), device=device, dtype=torch.uint8)
    K_fp8 = torch.empty((512, HK, HEAD_DIM), device=device, dtype=torch.uint8)
    Q_sc = torch.empty((512, HK), device=device, dtype=torch.float32)
    K_sc = torch.empty((512, HK), device=device, dtype=torch.float32)
    out_v3 = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)
    out_v5 = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)

    q_st = q_strided.stride(1)
    k_st = k_strided.stride(1)
    v_st = v_strided.stride(1)
    g_st = a.stride(0)
    b_st = b.stride(0)
    o_st = out_v5.stride(1)
    s_st0 = S_v5.stride(0)
    r_st0 = R_v5.stride(0)
    z_st = z_in.stride(0)

    qk_params = torch.tensor([TOKENS, q_st // HEAD_DIM, k_st // HEAD_DIM, 0], device=device, dtype=torch.int64)
    v5_params = torch.tensor([B, PAGES, q_st, k_st, v_st, g_st, b_st, o_st, s_st0, r_st0, z_st], device=device, dtype=torch.int64)

    def _launch_qk():
        stream = torch.npu.current_stream().npu_stream
        kern_qk.launch(
            {
                "Q": q_strided.data_ptr(),
                "K": k_strided.data_ptr(),
                "Q_fp8": Q_fp8.data_ptr(),
                "K_fp8": K_fp8.data_ptr(),
                "Q_sc": Q_sc.data_ptr(),
                "K_sc": K_sc.data_ptr(),
                "Params": qk_params.data_ptr(),
            },
            stream,
        )

    def _launch_v5(pend: torch.Tensor):
        stream = torch.npu.current_stream().npu_stream
        kern_v5.launch(
            {
                "A": A_log.data_ptr(),
                "G": a.data_ptr(),
                "B": b.data_ptr(),
                "Bias": dt_bias.data_ptr(),
                "Q": q_strided.data_ptr(),
                "K": k_strided.data_ptr(),
                "V": v_strided.data_ptr(),
                "Q_fp8": Q_fp8.data_ptr(),
                "K_fp8": K_fp8.data_ptr(),
                "Q_sc": Q_sc.data_ptr(),
                "K_sc": K_sc.data_ptr(),
                "S_bf16": S_v5.data_ptr(),
                "S_fp8": S_v5.data_ptr(),
                "S_sc": S_v5.data_ptr(),
                "R": R_v5.data_ptr(),
                "Off": Off.data_ptr(),
                "PageIds": PageIds_c.data_ptr(),
                "PendingLens": pend.data_ptr(),
                "Z": z_in.data_ptr(),
                "NormW": norm_w.data_ptr(),
                "Out": out_v5.data_ptr(),
                "Params": v5_params.data_ptr(),
            },
            stream,
        )

    # === Step 0: Cold first step (PendingLens == 0): exact BF16 verify + in-place BF16->FP8 conversion ===
    PendingZero = torch.zeros((PAGES,), device=device, dtype=torch.int32)
    try_run_gdn_n1_elf(
        A_log, a, b, dt_bias_bf16, q_strided, k_strided, v_strided,
        checkpoint_state=S_v3, replay_cache=R_v3, query_start_loc=Off,
        state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingZero,
        out=out_v3, elf_path=elf_v3, z=z_in, norm_weight=norm_w_bf16, norm_eps=1e-6,
    )
    _launch_qk()
    _launch_v5(PendingZero)
    torch.npu.synchronize()

    print("=== Gate 1 Step 0 (Cold prev=0: BF16 verify + in-place FP8 convert) ===", flush=True)
    m_o0, c_o0 = _metrics("Step0_Out_v5_vs_v3", out_v3, out_v5)
    m_r0, c_r0 = _metrics("Step0_Replay_v5_vs_v3", R_v3[p_start : p_start + B], R_v5[p_start : p_start + B])
    S_v5_deq0 = _dequant_fp8_state_cpu(S_v5[p_start : p_start + B])
    _, c_s0 = _metrics("Step0_State_FP8_deq_vs_BF16", S_v3[p_start : p_start + B], S_v5_deq0)
    assert c_o0 > 0.99999 and c_s0 > 0.998, f"Step 0 failed: c_o0={c_o0}, c_s0={c_s0}"

    # === Step 1: Steady-state FP8 step (PendingLens == 3): FP8 Cube GEMM + FP8 lazy recur! ===
    PendingFull = torch.full((PAGES,), L, device=device, dtype=torch.int32)
    PendingFull[0] = 0
    try_run_gdn_n1_elf(
        A_log, a, b, dt_bias_bf16, q_strided, k_strided, v_strided,
        checkpoint_state=S_v3, replay_cache=R_v3, query_start_loc=Off,
        state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingFull,
        out=out_v3, elf_path=elf_v3, z=z_in, norm_weight=norm_w_bf16, norm_eps=1e-6,
    )
    _launch_qk()
    _launch_v5(PendingFull)
    torch.npu.synchronize()

    print("=== Gate 1 Step 1 (Steady prev=3: FP8 GEMM + FP8 lazy recur) ===", flush=True)
    _, c_o1 = _metrics("Step1_Out_FP8_vs_BF16", out_v3, out_v5)
    _, c_r1 = _metrics("Step1_Replay_FP8_vs_BF16", R_v3[p_start : p_start + B], R_v5[p_start : p_start + B])
    S_v5_deq1 = _dequant_fp8_state_cpu(S_v5[p_start : p_start + B])
    _, c_s1 = _metrics("Step1_State_FP8_deq_vs_BF16", S_v3[p_start : p_start + B], S_v5_deq1)
    step1_ok = (c_o1 > 0.997 and c_s1 > 0.997)
    if not step1_ok:
        print(f"  [WARN] Step 1 FP8 accuracy below 0.997: c_o1={c_o1:.8f}, c_s1={c_s1:.8f} (continuing to P50)", flush=True)

    # === Performance Benchmark (NPUGraph P50, B=112, L=3, 30 GDN layers) ===
    print("=== Gate 1 NPUGraph P50 Benchmark (B=112, L=3, 30 GDN layers) ===", flush=True)
    us_v3_full = _bench_graph_us(
        lambda: try_run_gdn_n1_elf(
            A_log, a, b, dt_bias_bf16, q_strided, k_strided, v_strided,
            checkpoint_state=S_v3, replay_cache=R_v3, query_start_loc=Off,
            state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingFull,
            out=out_v3, elf_path=elf_v3, z=z_in, norm_weight=norm_w_bf16, norm_eps=1e-6,
        )
    )
    us_qk = _bench_graph_us(_launch_qk)
    us_v5_only = _bench_graph_us(lambda: _launch_v5(PendingFull))
    us_v5_full = _bench_graph_us(lambda: (_launch_qk(), _launch_v5(PendingFull)))
    d_full = us_v5_full - us_v3_full
    print(
        f"[PERF PendingFull(prev=3)] v3={us_v3_full:.2f} us | v5_qk={us_qk:.2f} us | v5_gdn={us_v5_only:.2f} us "
        f"| v5_total={us_v5_full:.2f} us  (delta={d_full:+.2f} us/layer, 30L={d_full*30/1000:+.3f} ms/step)",
        flush=True,
    )


    assert step1_ok, f"Step 1 FP8 accuracy too low: c_o1={c_o1}, c_s1={c_s1}"


if __name__ == "__main__":
    main()
