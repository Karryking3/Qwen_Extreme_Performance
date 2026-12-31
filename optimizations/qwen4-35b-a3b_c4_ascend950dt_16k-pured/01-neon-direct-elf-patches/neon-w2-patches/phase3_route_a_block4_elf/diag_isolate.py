#!/usr/bin/env python3
"""5-second orthogonal ablation to pinpoint exact root cause of vs_FP4P_THEORY=0.9435."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diag_short_and_stock import _metrics, _ref_attention_from_block4
from route_a_runtime import (
    _get_workspace,
    preinit_route_a_for_layer,
    repack_k_cache_hnd_to_block4_,
    run_qsa_block4_elf_decode,
    store_qsa_mxfp4_kv_block4,
)
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv


def _alloc_caches(device: torch.device, pages: int, interleaved: bool):
    Hkv = 2
    if interleaved:
        ps = 69632
        raw = torch.zeros((pages, ps), dtype=torch.uint8, device=device)
        k = torch.as_strided(raw, (pages, Hkv, 128, 128), (ps, 16384, 128, 1), storage_offset=0)
        v = torch.as_strided(raw, (pages, Hkv, 128, 128), (ps, 16384, 128, 1), storage_offset=32768)
        ks = torch.as_strided(raw, (pages, Hkv, 128, 8), (ps, 1024, 8, 1), storage_offset=65536)
        vs_raw = torch.as_strided(raw, (pages, Hkv, 2, 512), (ps, 1024, 512, 1), storage_offset=67584)
        vs_view = vs_raw.view(torch.float8_e8m0fnu).unflatten(-1, (256, 2))
        return raw, k, v, ks, vs_raw, vs_view
    else:
        k = torch.zeros((pages, Hkv, 128, 128), dtype=torch.uint8, device=device)
        v = torch.zeros((pages, Hkv, 128, 128), dtype=torch.uint8, device=device)
        ks = torch.zeros((pages, Hkv, 128, 8), dtype=torch.uint8, device=device)
        vs_raw = torch.full((pages, Hkv, 2, 512), 127, dtype=torch.uint8, device=device)
        vs_view = vs_raw.view(torch.float8_e8m0fnu).unflatten(-1, (256, 2))
        return None, k, v, ks, vs_raw, vs_view


def run_case(
    label: str,
    device: torch.device,
    elf_path: str,
    *,
    interleaved: bool,
    unit_vscale: bool,
    use_repack: bool,
    n_tok: int,
    ql: int,
    sink: bool,
    use_graph: bool,
    spike_tok: int | None = None,
) -> None:
    PAGES = 16
    Hkv = 2
    phys_pg = 7
    _, k_cache, v_cache, ks_cache, vs_raw, vs_view = _alloc_caches(device, PAGES, interleaved)
    torch.manual_seed(123)
    if unit_vscale:
        v_e8m0_1d = torch.full((Hkv * 256,), 127, dtype=torch.uint8, device=device)
    else:
        v_e8m0_1d = torch.randint(125, 127, (Hkv * 256,), dtype=torch.uint8, device=device)
    vscale_fp32 = torch.bitwise_left_shift(v_e8m0_1d.to(torch.int32), 23).view(torch.float32).reshape(Hkv, 256).contiguous()
    v_inv = (1.0 / vscale_fp32).reshape(-1).contiguous()

    fake_layer = SimpleNamespace(layer_name=f"iso.{label}", attn=SimpleNamespace(v_cache_scale=v_e8m0_1d))
    preinit_route_a_for_layer(fake_layer, (k_cache, v_cache, ks_cache, vs_raw))

    k_all = torch.randn((n_tok, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    v_all = torch.randn((n_tok, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    if sink:
        k_all[0] *= 3.0
    q_bf16 = torch.randn((ql, 16, 256), dtype=torch.bfloat16, device=device) * 0.6
    if spike_tok is not None:
        k_all[spike_tok, 0] = q_bf16[0, 0] * 2.0
        k_all[spike_tok, 1] = q_bf16[0, 8] * 2.0

    slots_all = torch.arange(n_tok, dtype=torch.int64, device=device) + phys_pg * 128
    if use_repack:
        n_p = min(58, n_tok)
        store_qsa_mxfp4_kv(k_all[:n_p], v_all[:n_p], v_inv, k_cache, v_cache, ks_cache, slots_all[:n_p], is_hnd=True)
        repack_k_cache_hnd_to_block4_(k_cache, slots_all[:n_p])
        if n_tok > n_p:
            store_qsa_mxfp4_kv_block4(k_all[n_p:], v_all[n_p:], v_inv, k_cache, v_cache, ks_cache, slots_all[n_p:])
    else:
        store_qsa_mxfp4_kv_block4(k_all, v_all, v_inv, k_cache, v_cache, ks_cache, slots_all)

    q_u8, q_scale = quantize_qsa_mxfp4(q_bf16)
    c1 = torch.full((ql, 515), -1, dtype=torch.int32, device=device)
    lp1 = torch.zeros((ql,), dtype=torch.int32, device=device)
    for qi in range(ql):
        pos = n_tok - ql + qi
        vis = pos + 1
        n_full = vis // 4
        c1[qi, :n_full] = torch.arange(n_full, dtype=torch.int32, device=device)
        rem = vis % 4
        for r in range(rem):
            c1[qi, 512 + r] = n_full * 4 + r
        lp1[qi] = pos
    sl1 = torch.tensor([n_tok], dtype=torch.int32, device=device)
    bt1 = torch.zeros((1, 1024), dtype=torch.int32, device=device)
    bt1[0, 0] = phys_pg
    cu1 = torch.tensor([0, ql], dtype=torch.int64, device=device)
    o1 = torch.full((ql, 16, 256), float("nan"), dtype=torch.bfloat16, device=device)

    if use_graph:
        run_qsa_block4_elf_decode(q_u8, q_scale, k_cache, v_cache, ks_cache, vs_view, c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf_path)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            run_qsa_block4_elf_decode(q_u8, q_scale, k_cache, v_cache, ks_cache, vs_view, c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf_path)
        o1.fill_(float("nan"))
        g.replay()
    else:
        run_qsa_block4_elf_decode(q_u8, q_scale, k_cache, v_cache, ks_cache, vs_view, c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf_path)
    torch.npu.synchronize()

    ref32, ref4 = _ref_attention_from_block4(
        q_u8, q_scale.view(torch.uint8).reshape(ql, 16, 8),
        k_cache, v_cache, ks_cache, vscale_fp32, c1, lp1, n_tok, bt1[0],
    )
    mc4, mean4, ma4, _ = _metrics(o1, ref4)
    mc32, mean32, _, _ = _metrics(o1, ref32)
    # Also check hk=0 (heads 0..7) vs hk=1 (heads 8..15)
    _, mean_hk0, _, _ = _metrics(o1[:, :8], ref4[:, :8])
    _, mean_hk1, _, _ = _metrics(o1[:, 8:], ref4[:, 8:])
    print(
        f"[ISO] {label:32s} | vs_FP4P(min={mc4:.5f}, mean={mean4:.5f}, ma={ma4:.4f}) "
        f"| hk0={mean_hk0:.5f} hk1={mean_hk1:.5f} | vs_FP32={mean32:.5f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--elf", required=True)
    args = ap.parse_args()
    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")

    # Probe 1: bit-exact check repack vs store_block4 on interleaved slab 69632
    _, k1, v1, ks1, _, _ = _alloc_caches(dev, 16, True)
    _, k2, v2, ks2, _, _ = _alloc_caches(dev, 16, True)
    torch.manual_seed(7)
    kp = torch.randn((58, 2, 256), dtype=torch.bfloat16, device=dev) * 0.6
    vp = torch.randn((58, 2, 256), dtype=torch.bfloat16, device=dev) * 0.6
    vinv = torch.ones((512,), dtype=torch.float32, device=dev)
    sp = torch.arange(58, dtype=torch.int64, device=dev) + 7 * 128
    store_qsa_mxfp4_kv(kp, vp, vinv, k1, v1, ks1, sp, is_hnd=True)
    repack_k_cache_hnd_to_block4_(k1, sp)
    store_qsa_mxfp4_kv_block4(kp, vp, vinv, k2, v2, ks2, sp)
    torch.npu.synchronize()
    print(
        f"[PROBE 1] repack vs store_block4 (69632B): "
        f"k_diff={(k1[7] != k2[7]).sum().item()}, v_diff={(v1[7] != v2[7]).sum().item()}, ks_diff={(ks1[7] != ks2[7]).sum().item()}",
        flush=True,
    )

    # Probe 2..4: Orthogonal ablations
    run_case("base_eager_contig_N128_q1_u1", dev, args.elf, interleaved=False, unit_vscale=True,  use_repack=False, n_tok=128, ql=1, sink=False, use_graph=False)
    run_case("eager_contig_N61_q1_u1",       dev, args.elf, interleaved=False, unit_vscale=True,  use_repack=False, n_tok=61,  ql=1, sink=False, use_graph=False)
    run_case("eager_contig_N61_q1_u1_sink",  dev, args.elf, interleaved=False, unit_vscale=True,  use_repack=False, n_tok=61,  ql=1, sink=True,  use_graph=False)
    run_case("eager_interl_N61_q1_u1_sink",  dev, args.elf, interleaved=True,  unit_vscale=True,  use_repack=False, n_tok=61,  ql=1, sink=True,  use_graph=False)
    run_case("eager_interl_N61_q1_vs_sink",  dev, args.elf, interleaved=True,  unit_vscale=False, use_repack=False, n_tok=61,  ql=1, sink=True,  use_graph=False)
    run_case("eager_interl_N61_q3_vs_sink",  dev, args.elf, interleaved=True,  unit_vscale=False, use_repack=True,  n_tok=61,  ql=3, sink=True,  use_graph=False)
    run_case("graph_interl_N61_q3_vs_sink",  dev, args.elf, interleaved=True,  unit_vscale=False, use_repack=True,  n_tok=61,  ql=3, sink=True,  use_graph=True)
    for st in (0, 17, 57, 58, 60):
        run_case(f"spike_t{st}_interl_N61_q1", dev, args.elf, interleaved=True, unit_vscale=False, use_repack=True, n_tok=61, ql=1, sink=False, use_graph=False, spike_tok=st)


if __name__ == "__main__":
    main()
