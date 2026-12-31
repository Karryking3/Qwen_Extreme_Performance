#!/usr/bin/env python3
"""Gate 1 CPU-FP64 + layer_norm_fwd_npu accuracy & 3-way NPUGraph P50 benchmark for N-1 v3.3."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gdn_lazy_verify_norm_elf import HEAD_DIM, REPLAY_DIM, build_n1_elf
from n1_gdn_runtime import try_run_gdn_n1_elf


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    rf = ref.detach().cpu().double().reshape(-1)
    gf = got.detach().cpu().double().reshape(-1)
    max_abs = float((rf - gf).abs().max().item())
    denom = rf.norm() * gf.norm()
    cos = 1.0 if denom.item() == 0.0 else float(torch.dot(rf, gf).item() / denom.item())
    print(f"  [ACC] {name:24s} max_abs={max_abs:.6e}  cos={cos:.8f}", flush=True)
    return max_abs, cos


def _rms_norm_gated_cpu_fp64(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.detach().cpu().double()
    zf = z.detach().cpu().double()
    wf = w.detach().cpu().double()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * rstd * wf) * (zf * torch.sigmoid(zf))
    return y.to(torch.bfloat16)


def _bench_graph_us(fn, warmup: int = 10, iters: int = 50, inner: int = 20) -> float:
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
    ap.add_argument("--elf-dir", type=str, default="/tmp/n1_gdn_elf_v33_norm")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, L, HK, HV = args.batch, args.window, 16, 32
    TOKENS = B * L
    PAGES = args.pages
    BLOCKS = 28

    elf_only = str(build_n1_elf(args.elf_dir, has_gated_norm=False, blocks=BLOCKS))
    elf_norm = str(build_n1_elf(args.elf_dir, has_gated_norm=True, blocks=BLOCKS))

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
    assert (not S0.is_contiguous()) and (not R0.is_contiguous())
    Off = torch.arange(0, TOKENS + 1, L, device=device, dtype=torch.int32)
    p_start = max(1, PAGES - B - 10)
    PageIds_mat = torch.zeros((B, 3), device=device, dtype=torch.int32)
    PageIds_mat[:, 0] = torch.arange(p_start, p_start + B, device=device, dtype=torch.int32)
    PageIds = PageIds_mat[:, 0]
    assert not PageIds.is_contiguous()
    PendingMix = torch.zeros((PAGES,), device=device, dtype=torch.int32)
    PendingMix[p_start : p_start + B] = torch.tensor([(i % 4) for i in range(B)], device=device, dtype=torch.int32)

    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify as tl_verify
    from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

    norm_out_buf = torch.empty((TOKENS * HV, HEAD_DIM), device=device, dtype=torch.bfloat16)
    def _run_triton_norm(x3: torch.Tensor, z3: torch.Tensor) -> torch.Tensor:
        y2 = layer_norm_fwd_npu(
            x3.reshape(-1, HEAD_DIM), norm_w, None, 1e-6,
            z=z3.reshape(-1, HEAD_DIM), out=norm_out_buf, group_size=None,
            norm_before_gate=True, is_rms_norm=True, activation="swish",
        )
        return (y2[0] if isinstance(y2, tuple) else y2).reshape_as(x3)

    S_act_init = S0[p_start : p_start + B].cpu().clone()
    R_act_init = R0[p_start : p_start + B].cpu().clone()

    out_ref_raw = tl_verify(
        A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
        checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
        state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingMix,
    )
    torch.npu.synchronize()
    S_act_ref = S0[p_start : p_start + B].cpu().clone()
    R_act_ref = R0[p_start : p_start + B].cpu().clone()

    S0[p_start : p_start + B].copy_(S_act_init.to(device))
    R0[p_start : p_start + B].copy_(R_act_init.to(device))
    torch.npu.synchronize()

    out_got = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)
    fused_flag = [False]
    res = try_run_gdn_n1_elf(
        A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
        checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
        state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingMix,
        out=out_got, elf_path=elf_norm,
        z=z_in, norm_weight=norm_w, norm_eps=1e-6, fused_norm_out=fused_flag,
    )
    assert res is not None and fused_flag[0], "N-1 v3.3 fused norm did not hit!"
    torch.npu.synchronize()

    print(f"=== Gate 1 N-1 v3.3 (S_st0={S0.stride(0)}, R_st0={R0.stride(0)}, 1D NormW[128]) ===", flush=True)
    out_ref_fp64 = _rms_norm_gated_cpu_fp64(out_ref_raw.squeeze(0), z_in, norm_w, eps=1e-6)
    out_ref_triton = _run_triton_norm(out_ref_raw.squeeze(0), z_in)
    torch.npu.synchronize()
    _metrics("Out_vs_CPU_FP64", out_ref_fp64, out_got.squeeze(0))
    _metrics("Out_vs_TritonNorm", out_ref_triton, out_got.squeeze(0))
    _metrics("Replay_all", R_act_ref, R0[p_start : p_start + B].cpu())
    _metrics("State_all", S_act_ref, S0[p_start : p_start + B].cpu())

    PendingFull = torch.full((PAGES,), L, device=device, dtype=torch.int32)
    PendingFull[0] = 0
    out_buf = torch.empty((1, TOKENS, HV, HEAD_DIM), device=device, dtype=torch.bfloat16)

    us_w2b = _bench_graph_us(
        lambda: _run_triton_norm(
            tl_verify(
                A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
                checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
                state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingFull,
                out=out_buf,
            ).squeeze(0),
            z_in,
        )
    )
    us_v31_sep = _bench_graph_us(
        lambda: _run_triton_norm(
            try_run_gdn_n1_elf(
                A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
                checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
                state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingFull,
                out=out_buf, elf_path=elf_only,
            ).squeeze(0),
            z_in,
        )
    )
    us_v33_fused = _bench_graph_us(
        lambda: try_run_gdn_n1_elf(
            A_log, a, b, dt_bias, q_strided, k_strided, v_strided,
            checkpoint_state=S0, replay_cache=R0, query_start_loc=Off,
            state_indices=PageIds, spec_query_len=L, pending_commit_lens=PendingFull,
            out=out_buf, elf_path=elf_norm,
            z=z_in, norm_weight=norm_w, norm_eps=1e-6,
        )
    )
    print(f"[PERF prev=3]   W2-B+TritonNorm={us_w2b:.2f} us  |  N-1 v3.1+TritonNorm={us_v31_sep:.2f} us  |  N-1 v3.3 Fused={us_v33_fused:.2f} us  (vs v3.1+Norm delta={us_v33_fused - us_v31_sep:+.2f} us)", flush=True)


if __name__ == "__main__":
    main()
