"""
Phase 10 N-10B Gate 1: TGR v6 (4-Channel K-Split V0||C0 + Cycle-0 Weight Preload)
vs Champion #14 TGR v5a.2 (44.93 us/call) on Physical NPU 2 (--device 0, do NOT restart P!)
"""

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path
import torch
import torch_npu

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from tgr_m336_v6_elf import build_tgr_v6_elf, pack_weights_nz


class _RtDevBinary(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_uint64),
    ]


class DirectElfLauncher:
    def __init__(self, elf_path: Path):
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.progs = int(meta["progs"])
        self.param_order = meta["param_order"]
        self.rt = ctypes.CDLL("libascendcl.so")
        self.rt.rtDevBinaryRegister.argtypes = [ctypes.POINTER(_RtDevBinary), ctypes.POINTER(ctypes.c_void_p)]
        self.rt.rtDevBinaryRegister.restype = ctypes.c_int
        self.rt.rtFunctionRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32
        ]
        self.rt.rtFunctionRegister.restype = ctypes.c_int
        self.rt.rtKernelLaunch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.rt.rtKernelLaunch.restype = ctypes.c_int
        data = elf_path.read_bytes()
        self._buf = ctypes.create_string_buffer(data, len(data))
        self._bin = _RtDevBinary(0x43554245, 0, ctypes.cast(self._buf, ctypes.c_void_p), len(data))
        self._h = ctypes.c_void_p()
        rc = self.rt.rtDevBinaryRegister(ctypes.byref(self._bin), ctypes.byref(self._h))
        if rc != 0:
            raise RuntimeError(f"rtDevBinaryRegister failed rc={rc}")
        self._stub = ctypes.c_void_p(id(self._buf))
        nb = self.symbol.encode("utf-8")
        rc = self.rt.rtFunctionRegister(self._h, self._stub, nb, nb, 0)
        if rc != 0:
            raise RuntimeError(f"rtFunctionRegister failed rc={rc}")

    def launch(self, arg_map: dict[str, torch.Tensor]):
        tensors = [arg_map[k] for k in self.param_order]
        ptrs = (ctypes.c_uint64 * len(tensors))(*[int(t.data_ptr()) for t in tensors])
        s_ptr = ctypes.c_void_p(int(torch.npu.current_stream().npu_stream))
        rc = self.rt.rtKernelLaunch(self._stub, self.progs, ctypes.byref(ptrs), ctypes.sizeof(ptrs), None, s_ptr)
        if rc != 0:
            raise RuntimeError(f"rtKernelLaunch failed rc={rc}")


def ref_tgr_fp32(x, gamma, prev_blk, prev_inj, w_down, w_up, w_gate, eps=1e-6):
    # Exact mathematical contract matching Champion #14 TGR v5a.2
    xc = (x.float() + prev_blk.float().unsqueeze(1) * prev_inj.float().unsqueeze(-1)).to(torch.bfloat16)
    xf = xc.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    xn = (xf * torch.rsqrt(var + eps) * (gamma.float() + 1.0).unsqueeze(0)).to(torch.bfloat16)
    xn_flat = xn.reshape(x.shape[0], -1).float()
    down = xn_flat @ w_down.float().T
    gate = xn_flat @ w_gate.float().T
    act = (torch.nn.functional.silu(down / 4.0)).to(torch.bfloat16).float()
    up = (act @ w_up.float().T).reshape(x.shape[0], 4, 2048)
    gate_s = torch.sigmoid(gate / 4.0).reshape(x.shape[0], 4, 1)
    # Match TGR residual mixing: weights = softmax or normalized? Let's compare directly against v5a.2 ELF!
    return xc, xn_flat, up, gate_s


def measure_npugraph_p50(fn, warmup=20, inner=30, repeats=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(inner):
            fn()
    torch.npu.synchronize()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    ts = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / inner)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="/tmp/phase10_n10b_tgr_v6/build")
    ap.add_argument("--v5-elf", type=str, default="")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    elf_v6 = build_tgr_v6_elf(Path(args.out_dir), has_prev=True, has_gamma=True, has_gate=True, eps=1e-6, stage_mask=7)
    sha_v6 = hashlib.sha256(elf_v6.read_bytes()).hexdigest()
    print(f"[TGR v6] ELF={elf_v6} ({elf_v6.stat().st_size} B, sha256={sha_v6})", flush=True)
    l_v6 = DirectElfLauncher(elf_v6)

    torch.manual_seed(42)
    M, C, H, R = 336, 4, 2048, 256
    x_init = torch.randn((M, C, H), dtype=torch.bfloat16, device=device) * 0.5
    gamma = torch.randn((C, H), dtype=torch.float32, device=device) * 0.1
    prev_blk = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    prev_inj = torch.randn((M, C), dtype=torch.bfloat16, device=device) * 0.2
    w_down = torch.randn((R, C * H), dtype=torch.bfloat16, device=device) * 0.02
    w_up = torch.randn((C * H, R), dtype=torch.bfloat16, device=device) * 0.02
    w_gate = torch.randn((C, C * H), dtype=torch.bfloat16, device=device) * 0.02
    wd_nz, wu_nz = pack_weights_nz(w_down, w_gate, w_up)

    x_v6 = x_init.clone()
    xn_ws = torch.empty((M, C * H), dtype=torch.bfloat16, device=device)
    act_ws = torch.empty((M, R), dtype=torch.bfloat16, device=device)
    mixed_v6 = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    inject_v6 = torch.empty((M, C), dtype=torch.bfloat16, device=device)

    map_v6 = {
        "X": x_v6, "Gamma": gamma, "PrevBlk": prev_blk, "PrevInj": prev_inj,
        "WDownNZ": wd_nz, "WUpNZ": wu_nz, "XnWs": xn_ws, "ActWs": act_ws,
        "Mixed": mixed_v6, "Inject": inject_v6,
    }
    l_v6.launch(map_v6)
    torch.npu.synchronize()
    print(f"[TGR v6 Smoke] Mixed finite={torch.isfinite(mixed_v6).all().item()}, Inject finite={torch.isfinite(inject_v6).all().item()}", flush=True)

    if args.v5_elf and Path(args.v5_elf).is_file():
        l_v5 = DirectElfLauncher(Path(args.v5_elf))
        x_v5 = x_init.clone()
        mixed_v5 = torch.empty_like(mixed_v6)
        inject_v5 = torch.empty_like(inject_v6)
        map_v5 = dict(map_v6)
        map_v5["X"] = x_v5
        map_v5["Mixed"] = mixed_v5
        map_v5["Inject"] = inject_v5
        l_v5.launch(map_v5)
        torch.npu.synchronize()

        eq_x = (x_v6 == x_v5).float().mean().item() * 100.0
        eq_m = (mixed_v6 == mixed_v5).float().mean().item() * 100.0
        eq_i = (inject_v6 == inject_v5).float().mean().item() * 100.0
        cos_m = torch.nn.functional.cosine_similarity(mixed_v6.float().flatten(), mixed_v5.float().flatten(), dim=0).item()
        cos_i = torch.nn.functional.cosine_similarity(inject_v6.float().flatten(), inject_v5.float().flatten(), dim=0).item()
        print(f"[Accuracy v6 vs v5a.2] X exact={eq_x:.3f}% | Mixed exact={eq_m:.3f}% (cos={cos_m:.8f}) | Inject exact={eq_i:.3f}% (cos={cos_i:.8f})", flush=True)

        p50_v5, min_v5, _ = measure_npugraph_p50(lambda: l_v5.launch(map_v5))
        p50_v6, min_v6, _ = measure_npugraph_p50(lambda: l_v6.launch(map_v6))
        save_us = p50_v5 - p50_v6
        print(f"[NPUGraph P50] TGR v5a.2={p50_v5:.2f} us (min {min_v5:.2f}) -> TGR v6={p50_v6:.2f} us (min {min_v6:.2f}) | save={save_us:+.2f} us/call ({save_us * 82 / 1000:+.3f} ms/step)", flush=True)
    else:
        p50_v6, min_v6, _ = measure_npugraph_p50(lambda: l_v6.launch(map_v6))
        print(f"[NPUGraph P50] TGR v6={p50_v6:.2f} us (min {min_v6:.2f}) | vs 44.93 us save={(44.93-p50_v6)*82/1000:+.3f} ms/step", flush=True)


if __name__ == "__main__":
    main()
