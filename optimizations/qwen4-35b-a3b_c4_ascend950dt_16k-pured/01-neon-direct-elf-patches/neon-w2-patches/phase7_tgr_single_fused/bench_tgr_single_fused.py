#!/usr/bin/env python3
"""Gate 1 Accuracy + 84-Call NPUGraph P50 Benchmark for Phase 7 Single-Kernel Fused TextGatedResidual M=336."""

import argparse
import ctypes
import json
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from tgr_m336_single_fused_elf import C_CH, D_DIM, H_DIM, M_TOTAL, R_DIM, build_tgr_single_fused_elf


class ElfLauncher:
    def __init__(self, elf_path: Path) -> None:
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self.acl = ctypes.CDLL("libascendcl.so")
        self._bin = ctypes.c_void_p()
        self._fn = ctypes.c_void_p()

        load_fn = self.acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        assert load_fn(str(elf_path).encode("utf-8"), None, ctypes.byref(self._bin)) == 0

        get_fn = self.acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int
        for c in (self.symbol, self.symbol + "_kernel", self.symbol[:-7] if self.symbol.endswith("_kernel") else ""):
            if c and get_fn(self._bin, c.encode("utf-8"), ctypes.byref(self._fn)) == 0:
                self.symbol = c
                break
        else:
            raise RuntimeError(f"aclrtBinaryGetFunction failed for {self.symbol}")

        self._launch = self.acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int

    def launch(self, arg_map: dict[str, torch.Tensor], stream_ptr: int) -> None:
        arr = (ctypes.c_void_p * len(self.param_order))(
            *(ctypes.c_void_p(arg_map[k].data_ptr()) for k in self.param_order)
        )
        ret = self._launch(
            self._fn, ctypes.c_uint32(self.block_dim), ctypes.c_void_p(stream_ptr),
            None, ctypes.byref(arr), ctypes.sizeof(arr), None, 0,
        )
        assert ret == 0, f"aclrtLaunchKernelWithHostArgs({self.symbol}) failed: {ret}"


def _metrics(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    rf = ref.detach().cpu().double().reshape(-1)
    gf = got.detach().cpu().double().reshape(-1)
    diff = (rf - gf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = rf.norm() * gf.norm()
    cos = 1.0 if denom.item() == 0.0 else float(torch.dot(rf, gf).item() / denom.item())
    print(f"  [ACC] {name:28s} max_abs={max_abs:.6e}  mean_abs={mean_abs:.6e}  cos={cos:.8f}", flush=True)


def _bench_graph_us(fn, warmup: int = 15, iters: int = 60, inner: int = 42) -> float:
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
    ap.add_argument("--elf-dir", type=str, default="/tmp/tgr_single_fused_elf")
    ap.add_argument("--profile-stages", action="store_true")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    elf_path = build_tgr_single_fused_elf(args.elf_dir, has_prev=True, has_gamma=True, has_gate=True)
    launcher = ElfLauncher(elf_path)

    from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual_op_builder  # noqa: F401
    tgr_op = torch.ops.cann_ops_transformer.text_gated_residual

    g = torch.Generator(device=device)
    g.manual_seed(42)
    X_init = (torch.randn((M_TOTAL, D_DIM), device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
    gamma_bf16 = (torch.randn((D_DIM,), device=device, dtype=torch.float32, generator=g) * 0.2 + 1.0).to(torch.bfloat16)
    gamma_f32 = gamma_bf16.float().view(C_CH, H_DIM).contiguous()
    prev_blk = (torch.randn((M_TOTAL, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.3).to(torch.bfloat16)
    prev_inj = (torch.randn((M_TOTAL, C_CH), device=device, dtype=torch.float32, generator=g) * 0.5 + 1.0).to(torch.bfloat16)
    w_down = (torch.randn((R_DIM, D_DIM), device=device, dtype=torch.float32, generator=g) * 0.05).to(torch.bfloat16)
    w_gate = (torch.randn((C_CH, D_DIM), device=device, dtype=torch.float32, generator=g) * 0.05).to(torch.bfloat16)
    w_gate_pad = torch.zeros((32, D_DIM), device=device, dtype=torch.bfloat16)
    w_gate_pad[:C_CH].copy_(w_gate)
    w_up = (torch.randn((D_DIM, R_DIM), device=device, dtype=torch.float32, generator=g) * 0.05).to(torch.bfloat16)
    w_up_3d = w_up.view(C_CH, H_DIM, R_DIM).contiguous()

    # Reference via online Catlass TextGatedResidual (with prev_block_out + prev_inject)
    X_ref = X_init.clone()
    try:
        ref_outs = tgr_op(
            X_ref.unsqueeze(0), w_down, w_up, w_gate=w_gate, channels=C_CH,
            gamma=gamma_f32.view(D_DIM), eps=1e-6, need_backward=False,
            prev_block_out=prev_blk.unsqueeze(0), prev_inject=prev_inj.unsqueeze(0),
        )
        ref_mixed = ref_outs[0].squeeze(0)
        ref_inj = ref_outs[1].squeeze(0)
        has_online_prev = True
    except TypeError:
        # Fallback if container tgr_op doesn't accept prev_block_out kwargs: test combine + tgr_op
        X_ref_c = (X_ref.view(M_TOTAL, C_CH, H_DIM).float() + prev_blk.float().unsqueeze(1) * prev_inj.float().unsqueeze(-1)).to(torch.bfloat16).view(M_TOTAL, D_DIM)
        X_ref = X_ref_c
        ref_outs = tgr_op(
            X_ref.unsqueeze(0), w_down, w_up, w_gate=w_gate, channels=C_CH,
            gamma=gamma_f32.view(D_DIM), eps=1e-6, need_backward=False,
        )
        ref_mixed = ref_outs[0].squeeze(0)
        ref_inj = ref_outs[1].squeeze(0)
        has_online_prev = False
    torch.npu.synchronize()

    X_got = X_init.clone().view(M_TOTAL, C_CH, H_DIM).contiguous()
    xn_ws = torch.empty((M_TOTAL, D_DIM), device=device, dtype=torch.bfloat16)
    act_ws = torch.empty((M_TOTAL, R_DIM), device=device, dtype=torch.bfloat16)
    mixed_got = torch.empty((M_TOTAL, H_DIM), device=device, dtype=torch.bfloat16)
    inj_got = torch.empty((M_TOTAL, C_CH), device=device, dtype=torch.bfloat16)

    arg_map = {
        "X": X_got, "Gamma": gamma_f32, "PrevBlk": prev_blk, "PrevInj": prev_inj,
        "WDown": w_down, "WGate": w_gate_pad, "WUp": w_up_3d,
        "XnWs": xn_ws, "ActWs": act_ws, "Mixed": mixed_got, "Inject": inj_got,
    }
    launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
    torch.npu.synchronize()

    # CPU FP64 Golden Reference (exact TextGatedResidual contract)
    x64 = X_init.detach().cpu().double().view(M_TOTAL, C_CH, H_DIM)
    pb64 = prev_blk.detach().cpu().double()
    pi64 = prev_inj.detach().cpu().double()
    x_upd_64 = (x64 + pb64.unsqueeze(1) * pi64.unsqueeze(-1)).to(torch.bfloat16).double()
    norm64 = (x_upd_64 * torch.rsqrt(x_upd_64.square().mean(-1, keepdim=True) + 1e-6)).reshape(M_TOTAL, D_DIM)
    norm64 = norm64 * (1.0 + gamma_f32.detach().cpu().double().reshape(D_DIM))
    down64 = norm64 @ w_down.detach().cpu().double().T
    up64 = torch.nn.functional.silu(down64 / float(C_CH)) @ w_up.detach().cpu().double().T
    mixed64 = (norm64 * torch.sigmoid(up64)).view(M_TOTAL, C_CH, H_DIM).mean(1)
    inj64 = 2.0 * torch.sigmoid((norm64 @ w_gate.detach().cpu().double().T) / float(C_CH))

    print(f"=== Gate 1 Single-Kernel Fused TGR M={M_TOTAL} (online_prev={has_online_prev}) ===", flush=True)
    _metrics("X_updated (vs Online)", X_ref, X_got.view(M_TOTAL, D_DIM))
    _metrics("Mixed     (vs Online)", ref_mixed, mixed_got)
    _metrics("Inject    (vs Online)", ref_inj, inj_got)
    _metrics("Mixed     (Fused vs FP64)", mixed64, mixed_got)
    _metrics("Mixed     (Online vs FP64)", mixed64, ref_mixed)
    _metrics("Inject    (Fused vs FP64)", inj64, inj_got)
    _metrics("Inject    (Online vs FP64)", inj64, ref_inj)

    # Gate 2 Perf: NPUGraph P50 (inner=42, report per-call and x84 ms/step)
    X_bench = X_init.clone().unsqueeze(0)
    if has_online_prev:
        us_online = _bench_graph_us(
            lambda: tgr_op(
                X_bench, w_down, w_up, w_gate=w_gate, channels=C_CH,
                gamma=gamma_f32.view(D_DIM), eps=1e-6, need_backward=False,
                prev_block_out=prev_blk.unsqueeze(0), prev_inject=prev_inj.unsqueeze(0),
            )
        )
    else:
        us_online = _bench_graph_us(
            lambda: tgr_op(
                X_bench, w_down, w_up, w_gate=w_gate, channels=C_CH,
                gamma=gamma_f32.view(D_DIM), eps=1e-6, need_backward=False,
            )
        )
    us_fused = _bench_graph_us(lambda: launcher.launch(arg_map, torch.npu.current_stream().npu_stream))
    print(
        f"[PERF M={M_TOTAL}, 84 calls/step] Online={us_online:.2f} us/call ({us_online*84/1000:.3f} ms/step)  |  "
        f"SingleFused={us_fused:.2f} us/call ({us_fused*84/1000:.3f} ms/step)  |  "
        f"Saved={(us_online - us_fused)*84/1000:.3f} ms/step ({us_online/us_fused:.2f}x)",
        flush=True,
    )

    if args.profile_stages:
        elf_v0 = build_tgr_single_fused_elf(args.elf_dir, has_prev=True, has_gamma=True, has_gate=True, stage_mask=1)
        elf_v0c0 = build_tgr_single_fused_elf(args.elf_dir, has_prev=True, has_gamma=True, has_gate=True, stage_mask=3)
        l_v0 = ElfLauncher(elf_v0)
        l_v0c0 = ElfLauncher(elf_v0c0)
        us_v0 = _bench_graph_us(lambda: l_v0.launch(arg_map, torch.npu.current_stream().npu_stream))
        us_v0c0 = _bench_graph_us(lambda: l_v0c0.launch(arg_map, torch.npu.current_stream().npu_stream))
        print(
            f"[STAGE BREAKDOWN] V0={us_v0:.2f} us  |  V0+C0={us_v0c0:.2f} us (C0_tail={us_v0c0 - us_v0:.2f} us)  |  "
            f"V0+C0+C1={us_fused:.2f} us (C1={us_fused - us_v0c0:.2f} us)",
            flush=True,
        )


if __name__ == "__main__":
    main()
