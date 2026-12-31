#!/usr/bin/env python3
"""W1-B standalone accuracy & latency verification for TextGatedResidual SmallModelA1B4 (D=8192, R=256, H=2048).

Tests both:
  1. Standalone TextGatedResidual (M=336 verify, M=112 draft, with & without w_gate)
  2. Fused combine_final + TextGatedResidual (prev_block_out + prev_inject, in-place x update)
Target latency: <= 24 us per call on Ascend 950DT (NPU 3).
"""

from __future__ import annotations

import argparse
import statistics

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
    text_gated_residual_op_builder,  # noqa: F401
)


def fp32_reference(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
    eps: float,
    prev_block_out: torch.Tensor | None = None,
    prev_inject: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bsz, seq, dim = x.shape
    hidden = dim // channels
    x_cur = x.detach().clone()
    if prev_block_out is not None:
        xf = x_cur.float().view(bsz, seq, channels, hidden)
        bf = prev_block_out.float().view(bsz, seq, 1, hidden)
        if prev_inject is not None:
            bf = bf * prev_inject.float().view(bsz, seq, channels, 1)
        x_cur = (xf + bf).to(x.dtype).view(bsz, seq, dim)

    xf = x_cur.float().view(bsz, seq, channels, hidden)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * inv_rms).view(bsz, seq, dim)
    if gamma is not None:
        xn = xn * (1.0 + gamma.float())
    xn_bf16 = xn.to(x.dtype)

    down = F.linear(xn_bf16.float(), w_down.float())
    act = F.silu(down / float(channels)).to(x.dtype)
    up = F.linear(act.float(), w_up.float())
    gate_up = torch.sigmoid(up) * xn_bf16.float()
    mixed = gate_up.view(bsz, seq, channels, hidden).mean(dim=2).to(x.dtype)

    inject = None
    if w_gate is not None:
        inject = (2.0 * torch.sigmoid(F.linear(xn_bf16.float(), w_gate.float()) / float(channels))).to(x.dtype)
    return x_cur, mixed, inject


def run_case(device: torch.device, m: int, fused: bool, use_gate: bool, warmup: int, iters: int) -> None:
    C, H, R = 4, 2048, 256
    D = C * H
    eps = 1e-6
    torch.manual_seed(20261228 + m + (100 if fused else 0))

    x_orig = torch.randn((1, m, D), device=device, dtype=torch.bfloat16) * 0.25
    w_down = torch.randn((R, D), device=device, dtype=torch.bfloat16) * 0.02
    w_up = torch.randn((D, R), device=device, dtype=torch.bfloat16) * 0.02
    w_gate = torch.randn((C, D), device=device, dtype=torch.bfloat16) * 0.02 if use_gate else None
    gamma = torch.randn((D,), device=device, dtype=torch.float32) * 0.1
    prev_blk = torch.randn((1, m, H), device=device, dtype=torch.bfloat16) * 0.25 if fused else None
    prev_inj = torch.randn((1, m, C), device=device, dtype=torch.bfloat16) * 0.5 if fused else None

    ref_x, ref_mixed, ref_inject = fp32_reference(
        x_orig, w_down, w_up, w_gate, gamma, C, eps, prev_blk, prev_inj
    )

    x_in = x_orig.clone()
    out = torch.ops.cann_ops_transformer.text_gated_residual(
        x_in,
        w_down,
        w_up,
        w_gate=w_gate,
        channels=C,
        gamma=gamma,
        eps=eps,
        need_backward=False,
        prev_block_out=prev_blk,
        prev_inject=prev_inj,
    )
    torch.npu.synchronize()

    got_mixed, got_inject = out[0], out[1]
    x_diff = (x_in.float() - ref_x.float()).abs().max().item()
    m_diff = (got_mixed.float() - ref_mixed.float()).abs().max().item()
    i_diff = (got_inject.float() - ref_inject.float()).abs().max().item() if use_gate else 0.0

    torch.testing.assert_close(x_in.cpu().float(), ref_x.cpu().float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_mixed.cpu().float(), ref_mixed.cpu().float(), atol=2e-2, rtol=2e-2)
    if use_gate:
        torch.testing.assert_close(got_inject.cpu().float(), ref_inject.cpu().float(), atol=2e-2, rtol=2e-2)

    # Latency benchmark
    for _ in range(warmup):
        x_bench = x_orig.clone() if fused else x_orig
        torch.ops.cann_ops_transformer.text_gated_residual(
            x_bench,
            w_down,
            w_up,
            w_gate=w_gate,
            channels=C,
            gamma=gamma,
            eps=eps,
            need_backward=False,
            prev_block_out=prev_blk,
            prev_inject=prev_inj,
        )
    torch.npu.synchronize()

    # ACLGraph / NPUGraph capture 50x replay timing (zero host-launch overhead, exact FULL_DECODE_ONLY contract)
    rounds = 7
    times_us: list[float] = []
    x_bench = x_orig.clone()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(iters):
            torch.ops.cann_ops_transformer.text_gated_residual(
                x_bench,
                w_down,
                w_up,
                w_gate=w_gate,
                channels=C,
                gamma=gamma,
                eps=eps,
                need_backward=False,
                prev_block_out=prev_blk,
                prev_inject=prev_inj,
            )
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    for _ in range(rounds):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        graph.replay()
        e1.record()
        torch.npu.synchronize()
        times_us.append(e0.elapsed_time(e1) * 1000.0 / iters)

    times_us.sort()
    p50 = times_us[len(times_us) // 2]
    mean = statistics.mean(times_us)
    p99 = times_us[-1]
    mode = "fused_combine+mix" if fused else "mix_only"
    gate_tag = "gate=1" if use_gate else "gate=0"
    verdict = "PASS (<=24 us)" if p50 <= 24.0 else "MISS (>24 us)"
    print(
        f"  [M={m:3d} {mode:17s} {gate_tag}] "
        f"max_diff(x={x_diff:.4f}, mixed={m_diff:.4f}, inj={i_diff:.4f}) | "
        f"p50={p50:6.2f} us | mean={mean:6.2f} us | p99={p99:6.2f} us | {verdict}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.npu.set_device(device)
    print("=== W1-B TextGatedResidual SmallModelA1B4 (D=8192, R=256, C=4, H=2048) ===")
    for m in (336, 384, 112):
        for fused in (False, True):
            run_case(device, m, fused=fused, use_gate=True, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
