#!/usr/bin/env python3
"""Gate 1 accuracy + per-stage & total NPUGraph P50 benchmark for N-2 v2.1 (Weight-Resident 2x14 / 1x28 Direct-ELF)."""

import argparse
import ctypes
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from tgr_m336_2d_elf import (
    BLOCKS,
    C0_BN_MAX,
    C0_MB_PAD,
    C0_M_GROUPS,
    C1_BH_MAX,
    C1_MT,
    C_CH,
    D_DIM,
    H_DIM,
    M_TOTAL,
    R_DIM,
    build_tgr_n2_chain,
)


class N2ElfLauncher:
    def __init__(self, elf_path: Path) -> None:
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self._acl = ctypes.CDLL("libascendcl.so")
        self._bin_handle = ctypes.c_void_p()
        self._func_handle = ctypes.c_void_p()

        load_fn = self._acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        assert load_fn(str(elf_path).encode("utf-8"), None, ctypes.byref(self._bin_handle)) == 0

        get_fn = self._acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int
        cands = [self.symbol, self.symbol + "_kernel", self.symbol[:-7] if self.symbol.endswith("_kernel") else ""]
        matched = None
        for c in cands:
            if c and get_fn(self._bin_handle, c.encode("utf-8"), ctypes.byref(self._func_handle)) == 0:
                matched = c
                break
        assert matched is not None, f"aclrtBinaryGetFunction failed for {cands}"
        self.symbol = matched

        self._launch = self._acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int

    def launch(self, arg_map: dict, stream_ptr: int) -> None:
        arr = (ctypes.c_void_p * len(self.param_order))(
            *(
                ctypes.c_void_p(arg_map[k].data_ptr() if isinstance(arg_map[k], torch.Tensor) else int(arg_map[k]))
                for k in self.param_order
            )
        )
        ret = self._launch(
            self._func_handle,
            ctypes.c_uint32(self.block_dim),
            ctypes.c_void_p(stream_ptr),
            None,
            ctypes.byref(arr),
            ctypes.sizeof(arr),
            None,
            0,
        )
        if ret != 0:
            raise RuntimeError(f"aclrtLaunchKernelWithHostArgs({self.symbol}) failed: {ret}")


def fp32_reference(x, w_down, w_up, w_gate, gamma, channels, eps, prev_block_out, prev_inject):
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
        xn = xn * (1.0 + gamma.float().view(1, 1, dim))
    xn_bf16 = xn.to(x.dtype)

    down = F.linear(xn_bf16.float(), w_down.float()) / float(channels)
    act = F.silu(down).to(x.dtype)
    up = F.linear(act.float(), w_up.float()).view(bsz, seq, channels, hidden)
    mixed = (torch.sigmoid(up) * xn_bf16.float().view(bsz, seq, channels, hidden)).mean(dim=2).to(x.dtype)

    inject = None
    if w_gate is not None:
        g = F.linear(xn_bf16.float(), w_gate.float()) / float(channels)
        inject = (2.0 * torch.sigmoid(g)).to(x.dtype)
    return x_cur, mixed, inject


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    rf = ref.float().reshape(-1)
    gf = got.float().reshape(-1)
    max_abs = (rf - gf).abs().max().item()
    cos = F.cosine_similarity(rf.unsqueeze(0), gf.unsqueeze(0)).item()
    print(f"[ACC] {name:12s} max_abs={max_abs:.6f}  cos_sim={cos:.8f}", flush=True)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--elf-dir", type=str, default="/tmp/n2_tgr_elf_v21")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    e_v0, e_c0, e_c1 = build_tgr_n2_chain(args.elf_dir, has_prev=True, has_gate=True, has_gamma=True)
    r_v0, r_c0, r_c1 = N2ElfLauncher(e_v0), N2ElfLauncher(e_c0), N2ElfLauncher(e_c1)

    torch.manual_seed(20261229)
    x_orig = torch.randn((1, M_TOTAL, D_DIM), device=device, dtype=torch.bfloat16) * 0.25
    w_down = torch.randn((R_DIM, D_DIM), device=device, dtype=torch.bfloat16) * 0.02
    w_up = torch.randn((D_DIM, R_DIM), device=device, dtype=torch.bfloat16) * 0.02
    w_gate = torch.randn((C_CH, D_DIM), device=device, dtype=torch.bfloat16) * 0.02
    w_gate_pad = torch.zeros((16, D_DIM), device=device, dtype=torch.bfloat16)
    w_gate_pad[:C_CH].copy_(w_gate)
    gamma = torch.randn((D_DIM,), device=device, dtype=torch.float32) * 0.1
    prev_blk = torch.randn((1, M_TOTAL, H_DIM), device=device, dtype=torch.bfloat16) * 0.25
    prev_inj = torch.randn((1, M_TOTAL, C_CH), device=device, dtype=torch.bfloat16) * 0.5

    ref_x, ref_mixed, ref_inject = fp32_reference(
        x_orig, w_down, w_up, w_gate, gamma, C_CH, 1e-6, prev_blk, prev_inj
    )

    xn_ws = torch.zeros((C0_M_GROUPS, C0_MB_PAD, D_DIM), device=device, dtype=torch.bfloat16)
    act_ws = torch.zeros((M_TOTAL, R_DIM), device=device, dtype=torch.bfloat16)
    c0_ws = torch.empty((BLOCKS, C0_MB_PAD, C0_BN_MAX), device=device, dtype=torch.float32)
    c1_ws = torch.empty((BLOCKS, 2, C_CH, C1_MT, C1_BH_MAX), device=device, dtype=torch.float32)

    x_got = x_orig.clone()
    mixed_got = torch.empty((1, M_TOTAL, H_DIM), device=device, dtype=torch.bfloat16)
    inject_got = torch.empty((1, M_TOTAL, C_CH), device=device, dtype=torch.bfloat16)

    arg_map = {
        "X": x_got.view(M_TOTAL, C_CH, H_DIM),
        "WDown": w_down,
        "WUp": w_up.view(C_CH, H_DIM, R_DIM),
        "WGate": w_gate_pad,
        "Gamma": gamma.view(C_CH, H_DIM),
        "PrevBlk": prev_blk.view(M_TOTAL, H_DIM),
        "PrevInj": prev_inj.view(M_TOTAL, C_CH),
        "Mixed": mixed_got.view(M_TOTAL, H_DIM),
        "Inject": inject_got.view(M_TOTAL, C_CH),
        "XnWs": xn_ws,
        "ActWs": act_ws,
        "C0Ws": c0_ws,
        "C1Ws": c1_ws,
    }

    def run_chain():
        st = torch.npu.current_stream().npu_stream
        r_v0.launch(arg_map, st)
        r_c0.launch(arg_map, st)
        r_c1.launch(arg_map, st)

    run_chain()
    torch.npu.synchronize()

    print("=== Gate 1 N-2 v2.1 (Weight-Resident 2x14 / 1x28 M=336 vs FP32 ref) ===", flush=True)
    _metrics("X_updated", ref_x, x_got)
    _metrics("Mixed", ref_mixed, mixed_got)
    _metrics("Inject", ref_inject, inject_got)

    try:
        from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
            text_gated_residual_op_builder,  # noqa: F401
        )
        x_base = x_orig.clone()
        us_base = _bench_graph_us(
            lambda: torch.ops.cann_ops_transformer.text_gated_residual(
                x_base, w_down, w_up, w_gate=w_gate, channels=C_CH, gamma=gamma,
                eps=1e-6, need_backward=False, prev_block_out=prev_blk, prev_inject=prev_inj,
            )
        )
        print(f"[PERF] Baseline TGR M=336 (W1-B) : {us_base:.2f} us/call", flush=True)
    except Exception as exc:
        us_base = None
        print(f"[WARN] Baseline TGR unavailable: {exc}", flush=True)

    us_v0 = _bench_graph_us(lambda: r_v0.launch(arg_map, torch.npu.current_stream().npu_stream))
    us_c0 = _bench_graph_us(lambda: r_c0.launch(arg_map, torch.npu.current_stream().npu_stream))
    us_c1 = _bench_graph_us(lambda: r_c1.launch(arg_map, torch.npu.current_stream().npu_stream))
    us_tot = _bench_graph_us(run_chain)
    print(f"[PERF] N-2 v2.1 stages           : V0={us_v0:.2f}  C0={us_c0:.2f}  C1={us_c1:.2f} us", flush=True)
    if us_base:
        print(f"[PERF] N-2 v2.1 Total 2D Chain   : {us_tot:.2f} us/call (speedup={us_base/us_tot:.2f}x)", flush=True)
    else:
        print(f"[PERF] N-2 v2.1 Total 2D Chain   : {us_tot:.2f} us/call", flush=True)


if __name__ == "__main__":
    main()
