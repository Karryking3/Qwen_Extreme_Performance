#!/usr/bin/env python3
"""Gate 1 Accuracy + 42-Layer NPUGraph P50 Benchmark for Phase 8 Top-1 MoE GatingTopK + InitRouting MXFP4 ELF."""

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
from moe_gating_init_routing_mxfp4_elf import (
    FP4_BYTES,
    H_DIM,
    MAX_M,
    NUM_EXPERTS,
    SCALE_BYTES,
    TOP_K,
    build_moe_init_routing_mxfp4_elf,
)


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
        for cand in (self.symbol, self.symbol + "_kernel", self.symbol[:-7] if self.symbol.endswith("_kernel") else ""):
            if cand and get_fn(self._bin, cand.encode("utf-8"), ctypes.byref(self._fn)) == 0:
                self.symbol = cand
                break
        else:
            raise RuntimeError(f"aclrtBinaryGetFunction failed for {self.symbol}")

        self._launch = self.acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int
        self._arr_type = ctypes.c_void_p * len(self.param_order)

    def launch(self, arg_map: dict[str, torch.Tensor], stream_ptr: int) -> None:
        arr = self._arr_type(*(ctypes.c_void_p(arg_map[k].data_ptr()) for k in self.param_order))
        ret = self._launch(
            self._fn, ctypes.c_uint32(self.block_dim), ctypes.c_void_p(stream_ptr),
            None, ctypes.byref(arr), ctypes.sizeof(arr), None, 0,
        )
        assert ret == 0, f"aclrtLaunchKernelWithHostArgs({self.symbol}) failed: {ret}"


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
    ap.add_argument("--elf-dir", type=str, default="/tmp/moe_init_mxfp4_elf_v1")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    elf_path = build_moe_init_routing_mxfp4_elf(args.elf_dir)
    launcher = ElfLauncher(elf_path)

    for M in (1, 7, 112, 336):
        g = torch.Generator(device=device).manual_seed(2026 + M)
        x = (torch.randn((M, H_DIM), device=device, dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        logits = (torch.randn((M, NUM_EXPERTS), device=device, dtype=torch.float32, generator=g) * 1.5).to(torch.bfloat16)

        # Online reference: npu_moe_gating_top_k + npu_moe_init_routing_v2(quant_mode=9) + .to(int64)
        ref_w, ref_ids, _ = torch_npu.npu_moe_gating_top_k(
            logits, k=TOP_K, k_group=1, group_count=1, group_select_mode=1,
            renorm=1, norm_type=0, out_flag=False, routed_scaling_factor=1.0, eps=1e-20, bias=None,
        )
        ref_sorted, ref_row_idx, ref_counts, ref_scale = torch_npu.npu_moe_init_routing_v2(
            x, ref_ids, scale=None, active_num=M * TOP_K, expert_num=NUM_EXPERTS,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, NUM_EXPERTS], quant_mode=9,
        )
        ref_counts_i64 = ref_counts.to(torch.int64)
        torch.npu.synchronize()

        if M == 336:
            print(
                f"[REF CONTRACT M={M}] ref_sorted={tuple(ref_sorted.shape)}/{ref_sorted.dtype} "
                f"ref_scale={tuple(ref_scale.shape)}/{ref_scale.dtype} "
                f"ref_row_idx={tuple(ref_row_idx.shape)}/{ref_row_idx.dtype} "
                f"ref_counts={tuple(ref_counts_i64.shape)}/{ref_counts_i64.dtype} "
                f"ref_w={tuple(ref_w.shape)}/{ref_w.dtype}",
                flush=True,
            )

        # Prepare padded buffers (max_m=336) for ELF
        x_in = torch.zeros((MAX_M, H_DIM), device=device, dtype=torch.bfloat16)
        x_in[:M].copy_(x)
        log_in = torch.zeros((MAX_M, NUM_EXPERTS), device=device, dtype=torch.bfloat16)
        log_in[:M].copy_(logits)

        sorted_fp4 = torch.empty((MAX_M * TOP_K, FP4_BYTES), device=device, dtype=torch.uint8)
        dyn_scale = torch.empty((MAX_M * TOP_K, SCALE_BYTES), device=device, dtype=torch.uint8)
        exp_row_idx = torch.empty((MAX_M, TOP_K), device=device, dtype=torch.int32)
        exp_tokens = torch.empty((NUM_EXPERTS,), device=device, dtype=torch.int64)
        topk_w = torch.empty((MAX_M, TOP_K), device=device, dtype=torch.float32)
        q_fp4_ws = torch.empty((MAX_M, FP4_BYTES), device=device, dtype=torch.uint8)
        q_sc_ws = torch.empty((MAX_M, SCALE_BYTES), device=device, dtype=torch.uint8)
        topk_ids_ws = torch.empty((MAX_M, TOP_K), device=device, dtype=torch.int32)
        params = torch.tensor([M, 1, 0, 0], device=device, dtype=torch.int64)

        arg_map = {
            "X": x_in, "Logits": log_in, "SortedFp4": sorted_fp4, "DynamicScale": dyn_scale,
            "ExpandedRowIdx": exp_row_idx, "ExpertTokens": exp_tokens, "TopkWeights": topk_w,
            "QuantFp4Ws": q_fp4_ws, "QuantScaleWs": q_sc_ws, "TopkIdsWs": topk_ids_ws, "Params": params,
        }
        launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
        torch.npu.synchronize()

        # Compare outputs (permutation-invariant check via expanded_row_idx)
        w_got = topk_w[:M].to(ref_w.dtype).cpu().double()
        w_ref = ref_w.cpu().double()
        w_max = float((w_got - w_ref).abs().max().item())
        w_cos = float(torch.dot(w_got.reshape(-1), w_ref.reshape(-1)).item() / (w_got.norm() * w_ref.norm()).item())
        ids_eq = int((topk_ids_ws[:M].cpu() == ref_ids.cpu()).all().item())
        cnt_eq = int((exp_tokens.cpu() == ref_counts_i64.cpu()).all().item())

        got_idx = exp_row_idx[:M].cpu().reshape(-1).long()
        ref_idx = ref_row_idx.cpu().reshape(-1).long()
        got_fp4_u8 = sorted_fp4[: M * TOP_K].cpu().view(torch.uint8)[got_idx]
        ref_fp4_u8 = ref_sorted.cpu().view(torch.uint8).reshape(M * TOP_K, -1)[ref_idx]
        got_sc_u8 = dyn_scale[: M * TOP_K].cpu().view(torch.uint8)[got_idx]
        ref_sc_u8 = ref_scale.cpu().view(torch.uint8).reshape(M * TOP_K, -1)[ref_idx]

        fp4_mismatch = int((got_fp4_u8 != ref_fp4_u8).sum().item())
        sc_mismatch = int((got_sc_u8 != ref_sc_u8).sum().item())
        print(
            f"[ACC M={M:3d}] ids_exact={ids_eq}  counts_exact={cnt_eq}  "
            f"weights_max_abs={w_max:.3e} cos={w_cos:.8f}  "
            f"scale_byte_diff={sc_mismatch}/{ref_sc_u8.numel()}  "
            f"fp4_byte_diff={fp4_mismatch}/{ref_fp4_u8.numel()}",
            flush=True,
        )

    # Gate 2 Perf: 42-Layer NPUGraph P50 on M=336
    def run_online():
        rw, rids, _ = torch_npu.npu_moe_gating_top_k(
            logits, k=TOP_K, k_group=1, group_count=1, group_select_mode=1,
            renorm=1, norm_type=0, out_flag=False, routed_scaling_factor=1.0, eps=1e-20, bias=None,
        )
        rs, ridx, rcnt, rsc = torch_npu.npu_moe_init_routing_v2(
            x, rids, scale=None, active_num=MAX_M * TOP_K, expert_num=NUM_EXPERTS,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, NUM_EXPERTS], quant_mode=9,
        )
        return rs, ridx, rcnt.to(torch.int64), rsc, rw

    us_online = _bench_graph_us(run_online, inner=42)
    us_fused = _bench_graph_us(lambda: launcher.launch(arg_map, torch.npu.current_stream().npu_stream), inner=42)
    print(
        f"[PERF M=336, 42 layers/step] Online={us_online:.2f} us/layer ({us_online*42/1000:.3f} ms/step)  |  "
        f"FusedELF={us_fused:.2f} us/layer ({us_fused*42/1000:.3f} ms/step)  |  "
        f"Saved={(us_online - us_fused)*42/1000:.3f} ms/step ({us_online/us_fused:.2f}x)",
        flush=True,
    )
    elf_s1 = build_moe_init_routing_mxfp4_elf(args.elf_dir, stage_mask=1)
    l_s1 = ElfLauncher(elf_s1)
    us_s1 = _bench_graph_us(lambda: l_s1.launch(arg_map, torch.npu.current_stream().npu_stream), inner=42)
    print(
        f"[STAGE BREAKDOWN M=336] Stage1(Quant+TopK+SyncAll)={us_s1:.2f} us  |  "
        f"Stage2(Plan+Scatter)={us_fused - us_s1:.2f} us  |  Total={us_fused:.2f} us",
        flush=True,
    )


if __name__ == "__main__":
    main()
