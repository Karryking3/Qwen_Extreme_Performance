#!/usr/bin/env python3
"""2-second binary split: K_SCALE (const 125) vs K (kv_l1_k) on t=0,15,16,17."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import route_a_runtime as rt
from diag_isolate import _alloc_caches
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4


def probe_split(dev: torch.device, elf: str, n_tok: int, spike_t: int, const_ks: bool) -> None:
    rt._VSCALE_PTR_CACHE.clear()
    _, k_cache, v_cache, ks_cache, vs_raw, vs_view = _alloc_caches(dev, 16, True)
    v_e8m0 = torch.full((512,), 127, dtype=torch.uint8, device=dev)
    v_inv = torch.ones((512,), dtype=torch.float32, device=dev)
    rt.preinit_route_a_for_layer(SimpleNamespace(layer_name="pin", attn=SimpleNamespace(v_cache_scale=v_e8m0)), (k_cache, v_cache, ks_cache, vs_raw))

    k_all = torch.zeros((n_tok, 2, 256), dtype=torch.bfloat16, device=dev)
    v_all = torch.zeros((n_tok, 2, 256), dtype=torch.bfloat16, device=dev)
    q_bf16 = torch.ones((1, 16, 256), dtype=torch.bfloat16, device=dev)
    k_all[spike_t] = 1.0
    v_all[spike_t] = 1.0

    slots = torch.arange(n_tok, dtype=torch.int64, device=dev) + 7 * 128
    rt.store_qsa_mxfp4_kv_block4(k_all, v_all, v_inv, k_cache, v_cache, ks_cache, slots)
    if const_ks:
        ks_cache[7].fill_(125)

    q_u8, q_scale = quantize_qsa_mxfp4(q_bf16)
    n_full = n_tok // 4
    c1 = torch.full((1, 515), -1, dtype=torch.int32, device=dev)
    c1[0, :n_full] = torch.arange(n_full, dtype=torch.int32, device=dev)
    for r in range(n_tok % 4):
        c1[0, 512 + r] = n_full * 4 + r
    lp1 = torch.tensor([n_tok - 1], dtype=torch.int32, device=dev)
    sl1 = torch.tensor([n_tok], dtype=torch.int32, device=dev)
    bt1 = torch.zeros((1, 1024), dtype=torch.int32, device=dev)
    bt1[0, 0] = 7
    cu1 = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    o1 = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=dev)

    rt.run_qsa_block4_elf_decode(q_u8, q_scale, k_cache, v_cache, ks_cache, vs_view, c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf)
    torch.npu.synchronize()
    print(f"[SPLIT] const_ks={int(const_ks)} n_tok={n_tok:3d} t={spike_t:2d} | deltaV_h0_mean={o1[0,0].float().mean().item():.5f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--elf", required=True)
    args = ap.parse_args()
    os.environ["VLLM_ASCEND_QSA_BLOCK4_STAGE2_TRITON"] = "0"
    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    for const_ks in (False, True):
        for t in (0, 15, 16, 17, 63, 64, 79, 80):
            probe_split(dev, args.elf, 128, t, const_ks)


if __name__ == "__main__":
    main()
