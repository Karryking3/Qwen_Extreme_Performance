#!/usr/bin/env python3
"""10-second feasibility probe for TGR v5b: DynamicMxQuant [336, 2048] NPUGraph P50 + simd_inst.h fp8/vrec scan."""

import argparse
import re
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def _bench_graph_us(fn, warmup: int = 15, iters: int = 60, inner: int = 82) -> float:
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
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    x = torch.randn((336, 2048), device=device, dtype=torch.bfloat16)

    us_fp8 = _bench_graph_us(lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn))
    us_fp4 = _bench_graph_us(lambda: torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round"))
    q8, s8 = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    q4, s4 = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round")
    print(f"[MXQUANT FP8] P50={us_fp8:.2f} us/call (x82={us_fp8*82/1000:.3f} ms/step) q={tuple(q8.shape)}/{q8.dtype} s={tuple(s8.shape)}/{s8.dtype}", flush=True)
    print(f"[MXQUANT FP4] P50={us_fp4:.2f} us/call (x82={us_fp4*82/1000:.3f} ms/step) q={tuple(q4.shape)}/{q4.dtype} s={tuple(s4.shape)}/{s4.dtype}", flush=True)

    # Scan tilelang simd_inst.h for vrec/vdiv/fp8/e4m3 signatures
    import tilelang
    tl_inc = Path(tilelang.__file__).resolve().parent.parent / "src"
    if not (tl_inc / "tl_templates").is_dir():
        tl_inc = Path(tilelang.__file__).resolve().parent / "src"
    simd_h = tl_inc / "tl_templates" / "ascend" / "simd_inst.h"
    if simd_h.is_file():
        txt = simd_h.read_text(encoding="utf-8", errors="ignore")
        pat = re.compile(r"[^\n]*(?:vrec|vrcp|vdiv|e4m3|fp8_e4m3|float8_e4m3)[^\n]*")
        hits = [m.strip() for m in pat.findall(txt) if m.strip()]
        print(f"[SIMD_INST SCAN] {len(hits)} matches in {simd_h}:", flush=True)
        for h in hits[:25]:
            print(f"  {h}", flush=True)
    else:
        print(f"[SIMD_INST SCAN] Not found at {simd_h}", flush=True)


if __name__ == "__main__":
    main()
