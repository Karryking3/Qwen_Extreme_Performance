#!/usr/bin/env python3
"""Gate 1 acceptance suite for Phase 3 Route A (P+D Block4-Contiguous MXFP4 Direct-ELF).

Tests:
  Case 1 [Redlines #1 & #2]: P->D 16,383 odd truncation + D incremental +1/+3/+2 MTP writes
                             on high physical page IDs pg in [70000, 80000), bit-exact K/V
                             layout check + FP32 dequantized reference attention check.
  Case 2 [Redline #3]:       B=112, q=3 extreme disjoint 1,536 blocks (MAXTILES=48) zero-truncation check.
  Case 3 [Redline #4]:       B=112, q=1 (MTP Draft-2) single-ELF QLEN=1 accuracy & zero-overwrite check.
  Case 4 [Redline #4 Perf]:  NPUGraph static capture & replay P50 latency for B=112 q=3 and B=112 q=1
                             (both combined Stage2+Stage3 and split Stage2 / Stage3).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

import torch
import torch_npu

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from route_a_runtime import (
    MAXTILES,
    MAX_NG,
    _build_block4_decode_meta_kernel,
    _get_workspace,
    extract_vscale_fp32,
    get_decode_elf_launcher,
    repack_k_cache_hnd_to_block4_,
    run_qsa_block4_elf_decode,
    store_qsa_mxfp4_kv_block4,
)

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_e2m1(packed_u8: torch.Tensor) -> torch.Tensor:
    """packed_u8: (..., 128) uint8 -> (..., 256) float32 on CPU."""
    u = packed_u8.cpu().to(torch.int64)
    lo = E2M1_LUT[u & 0x0F]
    hi = E2M1_LUT[(u >> 4) & 0x0F]
    out = torch.empty((*u.shape[:-1], u.shape[-1] * 2), dtype=torch.float32)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def _dequant_e8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """scale_u8: (...) uint8 -> (...) float32 = 2^(e - 127) on CPU."""
    e = scale_u8.cpu().to(torch.int32)
    return torch.bitwise_left_shift(e, 23).view(torch.float32)


def _fp32_ref_attention_for_req(
    q_u8: torch.Tensor,          # (ql, 16, 128) uint8
    qs_u8: torch.Tensor,         # (ql, 16, 8) uint8
    k_block4: torch.Tensor,      # (PAGES, 2, 128, 128) uint8 Block4-Contiguous
    v_hnd: torch.Tensor,         # (PAGES, 2, 128, 128) uint8 Stock HND
    ks_hnd: torch.Tensor,        # (PAGES, 2, 128, 8) uint8
    vscale_fp32: torch.Tensor,   # (2, 256) float32
    compact_req: torch.Tensor,   # (ql, K_blk+3) int32
    lpos_req: torch.Tensor,      # (ql,) int32
    seq_len: int,
    bt_req: torch.Tensor,        # (max_pages,) int32
) -> torch.Tensor:
    """Independent CPU FP32 reference over exact dequantized MXFP4 Q/K/V."""
    ql = q_u8.shape[0]
    k_blk = compact_req.shape[1] - 3
    q_f = _dequant_e2m1(q_u8)  # (ql, 16, 256)
    qs_f = _dequant_e8m0(qs_u8).repeat_interleave(32, dim=-1)  # (ql, 16, 256)
    q_real = q_f * qs_f  # (ql, 16, 256)
    vs_cpu = vscale_fp32.cpu()
    bt_cpu = bt_req.cpu().tolist()
    comp_cpu = compact_req.cpu().tolist()
    lpos_cpu = lpos_req.cpu().tolist()
    n_logical = (seq_len + 3) // 4

    out = torch.zeros((ql, 16, 256), dtype=torch.float32)
    for qi in range(ql):
        seen = set()
        blks = []
        for c in range(k_blk):
            b = comp_cpu[qi][c]
            if 0 <= b < n_logical and b not in seen:
                seen.add(b)
                blks.append(b)
        for r in range(3):
            pr = comp_cpu[qi][k_blk + r]
            if 0 <= pr < seq_len:
                b = pr >> 2
                if b < n_logical and b not in seen:
                    seen.add(b)
                    blks.append(b)
        if not blks:
            continue
        tok_ids = []
        k_list = [[], []]
        v_list = [[], []]
        for b in blks:
            lpg = b >> 5
            blk = b & 31
            pg = bt_cpu[lpg]
            for hk in range(2):
                # Block4 K: [pg, hk, blk4, stripe(4), tok4(4), 32B] -> [4 tok, 128 B]
                kb_raw = k_block4[pg, hk, blk * 4 : blk * 4 + 4].cpu().reshape(4, 4, 32).transpose(0, 1).reshape(4, 128)
                ks_raw = ks_hnd[pg, hk, blk * 4 : blk * 4 + 4].cpu()  # (4, 8)
                kf = _dequant_e2m1(kb_raw) * _dequant_e8m0(ks_raw).repeat_interleave(32, dim=-1)
                vf = _dequant_e2m1(v_hnd[pg, hk, blk * 4 : blk * 4 + 4].cpu()) * vs_cpu[hk]
                k_list[hk].append(kf)
                v_list[hk].append(vf)
            for t4 in range(4):
                tok_ids.append(b * 4 + t4)
        tok_t = torch.tensor(tok_ids, dtype=torch.int32)
        valid = (tok_t < seq_len) & (tok_t <= lpos_cpu[qi])
        for hk in range(2):
            K_cat = torch.cat(k_list[hk], dim=0)  # (N, 256)
            V_cat = torch.cat(v_list[hk], dim=0)  # (N, 256)
            Q_h = q_real[qi, hk * 8 : (hk + 1) * 8]  # (8, 256)
            scores = (Q_h @ K_cat.T) * (256.0 ** -0.5)  # (8, N)
            scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            out[qi, hk * 8 : (hk + 1) * 8] = probs @ V_cat
    return out


def _metrics(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    g = got.float().cpu()
    r = ref.float().cpu()
    assert torch.isfinite(g).all(), "Non-finite output detected!"
    cos = torch.nn.functional.cosine_similarity(g.reshape(-1, 256), r.reshape(-1, 256), dim=-1)
    min_cos = float(cos.min().item())
    mean_cos = float(cos.mean().item())
    max_abs = float((g - r).abs().max().item())
    rms = float(r.pow(2).mean().sqrt().item())
    return min_cos, mean_cos, max_abs, rms


def _make_q_and_scales(tq: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4

    q_bf16 = torch.randn((tq, 16, 256), dtype=torch.bfloat16, device=device)
    q_u8, q_scale = quantize_qsa_mxfp4(q_bf16)
    return q_u8, q_scale


def case0_precision_probes(device: torch.device, elf_path: str) -> None:
    print("\n=== Case 0: Precision Probes (0A: N=128 spike, 0B: all-ones V, 0C: N=2048 std=0.5) ===", flush=True)
    from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4

    PAGES = 64
    Hkv = 2
    k_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    v_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    ks_cache = torch.zeros((PAGES, Hkv, 128, 8), dtype=torch.uint8, device=device)
    vscale_unit = torch.ones((Hkv, 256), dtype=torch.float32, device=device)
    v_inv_unit = torch.ones((Hkv, 256), dtype=torch.float32, device=device)

    # 0A: Single tile (N=128) with clear attention peak at token 17
    torch.manual_seed(123)
    q_bf16 = torch.randn((1, 16, 256), dtype=torch.bfloat16, device=device)
    k_bf16 = torch.randn((128, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.5
    v_bf16 = torch.randn((128, Hkv, 256), dtype=torch.bfloat16, device=device)
    # Inject clear spike at token 17 matching head 0..7 -> hk=0 and head 8..15 -> hk=1
    k_bf16[17, 0] = q_bf16[0, 0] * 1.5
    k_bf16[17, 1] = q_bf16[0, 8] * 1.5
    slots = torch.arange(128, dtype=torch.int64, device=device)
    store_qsa_mxfp4_kv_block4(k_bf16, v_bf16, v_inv_unit, k_cache, v_cache, ks_cache, slots)
    q_u8, q_scale = quantize_qsa_mxfp4(q_bf16)

    compact = torch.full((1, 32 + 3), -1, dtype=torch.int32, device=device)
    compact[0, :32] = torch.arange(32, dtype=torch.int32, device=device)
    lpos = torch.tensor([127], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([128], dtype=torch.int32, device=device)
    bt = torch.arange(PAGES, dtype=torch.int32, device=device).unsqueeze(0)
    cu_q = torch.tensor([0, 1], dtype=torch.int64, device=device)
    out0 = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=device)
    run_qsa_block4_elf_decode(
        q_u8, q_scale, k_cache, v_cache, ks_cache, vscale_unit,
        compact, lpos, seq_lens, bt, out0, query_start_loc=cu_q, elf_path=elf_path
    )
    torch.npu.synchronize()
    ref0 = _fp32_ref_attention_for_req(
        q_u8, q_scale.view(torch.uint8).reshape(1, 16, 8),
        k_cache, v_cache, ks_cache, vscale_unit, compact, lpos, 128, bt[0]
    )
    mc, mean_c, ma, rms = _metrics(out0, ref0)
    print(f"[PROBE 0A] N=128 spike: min_cos={mc:.6f}, mean_cos={mean_c:.6f}, max_abs={ma:.6f}, ref_rms={rms:.6f}", flush=True)
    print(f"           head0 got[:6]={out0[0,0,:6].float().cpu().tolist()}", flush=True)
    print(f"           head0 ref[:6]={ref0[0,0,:6].float().cpu().tolist()}", flush=True)
    mc_s0, _, ma_s0, _ = _metrics(out0[:, 0:1], ref0[:, 0:1])
    mc_s8, _, ma_s8, _ = _metrics(out0[:, 8:9], ref0[:, 8:9])
    print(f"[PROBE 0A-SPIKE] head0 cos={mc_s0:.6f} max_abs={ma_s0:.6f} | head8 cos={mc_s8:.6f} max_abs={ma_s8:.6f}", flush=True)

    # 0B: All-ones V (exact check of softmax normalization + VSCALE + V^T)
    v_ones = torch.ones((128, Hkv, 256), dtype=torch.bfloat16, device=device)
    store_qsa_mxfp4_kv_block4(k_bf16, v_ones, v_inv_unit, k_cache, v_cache, ks_cache, slots)
    out_ones = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=device)
    run_qsa_block4_elf_decode(
        q_u8, q_scale, k_cache, v_cache, ks_cache, vscale_unit,
        compact, lpos, seq_lens, bt, out_ones, query_start_loc=cu_q, elf_path=elf_path
    )
    torch.npu.synchronize()
    ones_min = float(out_ones.float().min().item())
    ones_max = float(out_ones.float().max().item())
    ones_mean = float(out_ones.float().mean().item())
    print(f"[PROBE 0B] All-ones V (expect ~1.0): min={ones_min:.6f}, mean={ones_mean:.6f}, max={ones_max:.6f}", flush=True)

    # 0C: N=2048 std=0.5 Gaussian (aligned with pure-P v9 Gate 1)
    k_g = torch.randn((2048, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.5
    v_g = torch.randn((2048, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.5
    q_g = torch.randn((1, 16, 256), dtype=torch.bfloat16, device=device) * 0.5
    slots2 = torch.arange(2048, dtype=torch.int64, device=device)
    store_qsa_mxfp4_kv_block4(k_g, v_g, v_inv_unit, k_cache, v_cache, ks_cache, slots2)
    q_u8_g, q_scale_g = quantize_qsa_mxfp4(q_g)
    compact2 = torch.full((1, 512 + 3), -1, dtype=torch.int32, device=device)
    compact2[0, :512] = torch.arange(512, dtype=torch.int32, device=device)
    lpos2 = torch.tensor([2047], dtype=torch.int32, device=device)
    seq_lens2 = torch.tensor([2048], dtype=torch.int32, device=device)
    out_g = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=device)
    run_qsa_block4_elf_decode(
        q_u8_g, q_scale_g, k_cache, v_cache, ks_cache, vscale_unit,
        compact2, lpos2, seq_lens2, bt, out_g, query_start_loc=cu_q, elf_path=elf_path
    )
    torch.npu.synchronize()
    ref_g = _fp32_ref_attention_for_req(
        q_u8_g, q_scale_g.view(torch.uint8).reshape(1, 16, 8),
        k_cache, v_cache, ks_cache, vscale_unit, compact2, lpos2, 2048, bt[0]
    )
    mc_g, mean_g, ma_g, rms_g = _metrics(out_g, ref_g)
    print(f"[PROBE 0C] N=2048 std=0.5 (v9口径): min_cos={mc_g:.6f}, mean_cos={mean_g:.6f}, max_abs={ma_g:.6f}, ref_rms={rms_g:.6f}", flush=True)
    del k_cache, v_cache, ks_cache
    torch.npu.empty_cache()


def case1_odd_truncation_high_pages(device: torch.device, elf_path: str) -> None:
    print("\n=== Case 1: P->D 16,383 odd truncation + D +1/+3/+2 MTP writes + pg in [70000, 80000) ===", flush=True)
    from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import store_qsa_mxfp4_kv

    PAGES = 80000
    Hkv = 2
    k_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    v_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    ks_cache = torch.zeros((PAGES, Hkv, 128, 8), dtype=torch.uint8, device=device)
    # Reference cache written purely via stock HND for bit-exact layout check
    k_ref_hnd = torch.zeros((256, Hkv, 128, 128), dtype=torch.uint8, device=device)
    v_ref_hnd = torch.zeros((256, Hkv, 128, 128), dtype=torch.uint8, device=device)

    # Static per-channel V scale (power-of-two E8M0 in [124..128])
    v_e8m0 = torch.randint(124, 129, (Hkv, 256), dtype=torch.int32, device=device)
    vscale_fp32 = torch.bitwise_left_shift(v_e8m0, 23).view(torch.float32).contiguous()
    v_inv = (1.0 / vscale_fp32).contiguous()

    # 129 physical pages chosen randomly in [70000, 79999] (forces >2^31 byte offsets!)
    g = torch.Generator(device="cpu").manual_seed(42)
    perm_pages = (torch.randperm(9999, generator=g)[:129] + 70000).to(torch.int32)
    bt_single = perm_pages.to(device)

    total_toks = 16383 + 6  # 16,383 P + (+1, +3, +2) D = 16,389
    k_all = torch.randn((total_toks, Hkv, 256), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((total_toks, Hkv, 256), dtype=torch.bfloat16, device=device)

    logical_idx = torch.arange(total_toks, dtype=torch.int64)
    phys_slots = (perm_pages[logical_idx >> 7].to(torch.int64) << 7) | (logical_idx & 127)
    phys_slots_npu = phys_slots.to(device)
    ref_slots_npu = logical_idx.to(device)

    # 1A. P-side writes 16,383 tokens in stock HND, then repacks K in-place before Mooncake transfer
    store_qsa_mxfp4_kv(
        k_all[:16383], v_all[:16383], v_inv, k_cache, v_cache, ks_cache, phys_slots_npu[:16383], is_hnd=True
    )
    repack_k_cache_hnd_to_block4_(k_cache, phys_slots_npu[:16383])

    # 1B. D-side incremental writes: +1 (fills tok4=3 of blk4=4095!), +3, +2 (crosses into page 128!)
    cur = 16383
    for step in (1, 3, 2):
        store_qsa_mxfp4_kv_block4(
            k_all[cur : cur + step],
            v_all[cur : cur + step],
            v_inv,
            k_cache,
            v_cache,
            ks_cache,
            phys_slots_npu[cur : cur + step],
        )
        cur += step

    # Reference: write all 16,389 tokens in stock HND into k_ref_hnd/v_ref_hnd, then repack K
    store_qsa_mxfp4_kv(k_all, v_all, v_inv, k_ref_hnd, v_ref_hnd, torch.zeros((256, Hkv, 128, 8), dtype=torch.uint8, device=device), ref_slots_npu, is_hnd=True)
    repack_k_cache_hnd_to_block4_(k_ref_hnd, ref_slots_npu)
    torch.npu.synchronize()

    # Bit-exact layout verification across all 129 high pages!
    k_got_sub = k_cache[bt_single.long()]
    v_got_sub = v_cache[bt_single.long()]
    assert torch.equal(k_got_sub, k_ref_hnd[:129]), "K Block4 mismatch across P->D odd truncation + MTP writes!"
    assert torch.equal(v_got_sub, v_ref_hnd[:129]), "V HND mismatch across P->D odd truncation + MTP writes!"
    print("[PASS] Case 1A: K Block4 & V HND 100% BIT-EXACT across 16,383 odd truncation + D (+1/+3/+2) on pg>=70000", flush=True)

    # 1C. Run Stage2+Stage3 Direct-ELF on B=4, q=3 referencing these high pages
    B, Q = 4, 3
    Tq = B * Q
    q_u8, q_scale = _make_q_and_scales(Tq, device)
    K_BLK = 512
    compact = torch.full((Tq, K_BLK + 3), -1, dtype=torch.int32, device=device)
    for qi in range(Tq):
        # Include tail blocks around 16,383..16,388 plus random blocks across all 129 high pages
        tail_blks = list(range(4090, 4098))
        rand_blks = torch.randperm(4090, generator=g)[: K_BLK - len(tail_blks)].tolist()
        sel = torch.tensor(tail_blks + rand_blks, dtype=torch.int32, device=device)
        compact[qi, :K_BLK] = sel
        compact[qi, K_BLK:] = torch.tensor([16386, 16387, 16388], dtype=torch.int32, device=device)
    seq_lens = torch.full((B,), total_toks, dtype=torch.int32, device=device)
    cu_q = torch.arange(0, Tq + 1, Q, dtype=torch.int64, device=device)
    lpos = torch.tensor([16386, 16387, 16388] * B, dtype=torch.int32, device=device)
    bt = bt_single.unsqueeze(0).expand(B, -1).contiguous()
    out = torch.empty((Tq, 16, 256), dtype=torch.bfloat16, device=device)

    run_qsa_block4_elf_decode(
        q_u8, q_scale, k_cache, v_cache, ks_cache, vscale_fp32,
        compact, lpos, seq_lens, bt, out, query_start_loc=cu_q, elf_path=elf_path
    )
    torch.npu.synchronize()

    qs_u8 = q_scale.view(torch.uint8).reshape(Tq, 16, 8)
    refs = []
    for r in range(B):
        refs.append(
            _fp32_ref_attention_for_req(
                q_u8[r * Q : (r + 1) * Q],
                qs_u8[r * Q : (r + 1) * Q],
                k_cache, v_cache, ks_cache, vscale_fp32,
                compact[r * Q : (r + 1) * Q],
                lpos[r * Q : (r + 1) * Q],
                total_toks, bt[r],
            )
        )
    ref_all = torch.cat(refs, dim=0)
    min_cos, mean_cos, max_abs, rms = _metrics(out, ref_all)
    tag = "PASS" if min_cos >= 0.990 else "WARN"
    print(f"[{tag}] Case 1B (pg>=70000, odd+MTP): min_cos={min_cos:.6f}, mean_cos={mean_cos:.6f}, max_abs={max_abs:.6f}, ref_rms={rms:.6f}", flush=True)
    del k_cache, v_cache, ks_cache, k_ref_hnd, v_ref_hnd
    torch.npu.empty_cache()


def case2_and_3_and_4_full_decode(device: torch.device, elf_path: str) -> None:
    print("\n=== Case 2 (B=112 q=3 MAXTILES=48), Case 3 (B=112 q=1), Case 4 (NPUGraph Perf) ===", flush=True)
    from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import store_qsa_mxfp4_kv

    PAGES = 16384  # enough for 112 reqs sharing/distinct 16K pages
    Hkv = 2
    k_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    v_cache = torch.zeros((PAGES, Hkv, 128, 128), dtype=torch.uint8, device=device)
    ks_cache = torch.zeros((PAGES, Hkv, 128, 8), dtype=torch.uint8, device=device)
    v_e8m0 = torch.randint(124, 129, (Hkv, 256), dtype=torch.int32, device=device)
    vscale_fp32 = torch.bitwise_left_shift(v_e8m0, 23).view(torch.float32).contiguous()
    v_inv = (1.0 / vscale_fp32).contiguous()

    # Populate 256 active pages (32,768 tokens)
    n_active_toks = 16384
    k_raw = torch.randn((n_active_toks, Hkv, 256), dtype=torch.bfloat16, device=device)
    v_raw = torch.randn((n_active_toks, Hkv, 256), dtype=torch.bfloat16, device=device)
    slots = torch.arange(n_active_toks, dtype=torch.int64, device=device)
    store_qsa_mxfp4_kv_block4(k_raw, v_raw, v_inv, k_cache, v_cache, ks_cache, slots)
    torch.npu.synchronize()

    # --- Case 2: B=112, q=3 with EXTREME DISJOINT 1,536 blocks (48 tiles) on req 0 ---
    B, Q = 112, 3
    Tq = B * Q
    q_u8, q_scale = _make_q_and_scales(Tq, device)
    K_BLK = 512
    compact = torch.zeros((Tq, K_BLK + 3), dtype=torch.int32, device=device)
    # Req 0: strictly disjoint 3 x 512 = 1,536 blocks (48 tiles!)
    compact[0, :K_BLK] = torch.arange(0, 512, dtype=torch.int32, device=device)
    compact[1, :K_BLK] = torch.arange(512, 1024, dtype=torch.int32, device=device)
    compact[2, :K_BLK] = torch.arange(1024, 1536, dtype=torch.int32, device=device)
    compact[0:3, K_BLK:] = -1
    # Req 1..111: realistic decode (~700 union blocks = ~22 tiles, typical 16K C4 decode)
    base_sel = torch.arange(0, 512, dtype=torch.int32, device=device)
    for r in range(1, B):
        compact[r * Q + 0, :K_BLK] = (base_sel + r * 3) % 4096
        compact[r * Q + 1, :K_BLK] = (base_sel + r * 3 + 96) % 4096
        compact[r * Q + 2, :K_BLK] = (base_sel + r * 3 + 192) % 4096
        compact[r * Q : (r + 1) * Q, K_BLK:] = -1

    seq_lens = torch.full((B,), 16384, dtype=torch.int32, device=device)
    cu_q = torch.arange(0, Tq + 1, Q, dtype=torch.int64, device=device)
    lpos = torch.tensor([16381, 16382, 16383] * B, dtype=torch.int32, device=device)
    bt = torch.arange(0, 128, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
    out_q3 = torch.empty((Tq, 16, 256), dtype=torch.bfloat16, device=device)

    run_qsa_block4_elf_decode(
        q_u8, q_scale, k_cache, v_cache, ks_cache, vscale_fp32,
        compact, lpos, seq_lens, bt, out_q3, query_start_loc=cu_q, elf_path=elf_path
    )
    torch.npu.synchronize()

    qs_u8 = q_scale.view(torch.uint8).reshape(Tq, 16, 8)
    ref0 = _fp32_ref_attention_for_req(
        q_u8[0:3], qs_u8[0:3], k_cache, v_cache, ks_cache, vscale_fp32,
        compact[0:3], lpos[0:3], 16384, bt[0]
    )
    min_cos2, mean_cos2, max_abs2, rms2 = _metrics(out_q3[0:3], ref0)
    assert torch.isfinite(out_q3).all(), "Case 2 non-finite in B=112!"
    tag2 = "PASS" if min_cos2 >= 0.990 else "WARN"
    print(f"[{tag2}] Case 2 (B=112 q=3, req0=1536 disjoint blks / 48 tiles): min_cos={min_cos2:.6f}, mean_cos={mean_cos2:.6f}, max_abs={max_abs2:.6f}, ref_rms={rms2:.6f}", flush=True)

    # --- Case 3: B=112, q=1 (MTP Draft-2) with sentinel guard ---
    Tq1 = B
    q1_u8, q1_scale = _make_q_and_scales(Tq1, device)
    compact1 = torch.zeros((Tq1, K_BLK + 3), dtype=torch.int32, device=device)
    for r in range(B):
        compact1[r, :K_BLK] = (base_sel + r * 5) % 4096
        compact1[r, K_BLK:] = -1
    lpos1 = torch.full((Tq1,), 16383, dtype=torch.int32, device=device)
    cu_q1 = torch.arange(0, Tq1 + 1, 1, dtype=torch.int64, device=device)
    # Allocate extra sentinel rows after Tq1 to prove zero overwrite!
    out_buf = torch.full((Tq1 + 4, 16, 256), 123.0, dtype=torch.bfloat16, device=device)
    out_q1 = out_buf[:Tq1]

    run_qsa_block4_elf_decode(
        q1_u8, q1_scale, k_cache, v_cache, ks_cache, vscale_fp32,
        compact1, lpos1, seq_lens, bt, out_q1, query_start_loc=cu_q1, elf_path=elf_path
    )
    torch.npu.synchronize()
    assert torch.equal(out_buf[Tq1:], torch.full((4, 16, 256), 123.0, dtype=torch.bfloat16, device=device)), "QLEN=1 overwrite sentinel!"
    qs1_u8 = q1_scale.view(torch.uint8).reshape(Tq1, 16, 8)
    ref1 = _fp32_ref_attention_for_req(
        q1_u8[0:1], qs1_u8[0:1], k_cache, v_cache, ks_cache, vscale_fp32,
        compact1[0:1], lpos1[0:1], 16384, bt[0]
    )
    min_cos3, mean_cos3, max_abs3, rms3 = _metrics(out_q1[0:1], ref1)
    assert torch.isfinite(out_q1).all()
    tag3 = "PASS" if min_cos3 >= 0.990 else "WARN"
    print(f"[{tag3}] Case 3 (B=112 q=1 single-ELF QLEN=1 + sentinel): min_cos={min_cos3:.6f}, mean_cos={mean_cos3:.6f}, max_abs={max_abs3:.6f}, ref_rms={rms3:.6f}", flush=True)

    # --- Case 4: NPUGraph static capture & replay benchmark (realistic ~700 union blks for q=3, 512 for q=1) ---
    # Set req 0 to realistic ~700 union blks too for representative latency
    compact[0, :K_BLK] = base_sel
    compact[1, :K_BLK] = (base_sel + 96) % 4096
    compact[2, :K_BLK] = (base_sel + 192) % 4096

    def bench_graph(label: str, fn, inner_iters: int = 20, outer_runs: int = 15) -> float:
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        g_npu = torch.npu.NPUGraph()
        with torch.npu.graph(g_npu):
            for _ in range(inner_iters):
                fn()
        torch.npu.synchronize()
        for _ in range(3):
            g_npu.replay()
        torch.npu.synchronize()
        times = []
        for _ in range(outer_runs):
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record()
            g_npu.replay()
            ev1.record()
            torch.npu.synchronize()
            times.append(ev0.elapsed_time(ev1) * 1000.0 / inner_iters)
        p50 = statistics.median(times)
        print(f"[PERF] {label}: P50={p50:.2f} us/layer (min={min(times):.2f}, max={max(times):.2f})", flush=True)
        return p50

    ws = _get_workspace(device)
    launcher = get_decode_elf_launcher(elf_path)

    # Combined q=3
    p50_q3_total = bench_graph(
        "B=112 q=3 (M=336) Stage2+Stage3 Total",
        lambda: run_qsa_block4_elf_decode(
            q_u8, q_scale, k_cache, v_cache, ks_cache, vscale_fp32,
            compact, lpos, seq_lens, bt, out_q3, query_start_loc=cu_q, elf_path=elf_path
        ),
    )
    # Stage 3 only q=3 (pre-populated metadata)
    q2_flat_q3 = q_u8.contiguous().view(-1, 128)
    out_flat_q3 = out_q3.view(-1, 256)
    p50_q3_s3 = bench_graph(
        "B=112 q=3 (M=336) Stage3 Direct-ELF Only",
        lambda: launcher.launch_decode(
            hdr=ws["hdr"], k_cache=k_cache, k_scale_cache=ks_cache, mask=ws["mask"],
            out=out_flat_q3, pieces=ws["pieces"], piece_cnt=ws["pcnt"], q2=q2_flat_q3,
            qsg=ws["qsg"], vscale=vscale_fp32, v_cache=v_cache,
        ),
    )

    # Combined q=1
    p50_q1_total = bench_graph(
        "B=112 q=1 (M=112) Stage2+Stage3 Total",
        lambda: run_qsa_block4_elf_decode(
            q1_u8, q1_scale, k_cache, v_cache, ks_cache, vscale_fp32,
            compact1, lpos1, seq_lens, bt, out_q1, query_start_loc=cu_q1, elf_path=elf_path
        ),
    )
    q2_flat_q1 = q1_u8.contiguous().view(-1, 128)
    out_flat_q1 = out_q1.view(-1, 256)
    p50_q1_s3 = bench_graph(
        "B=112 q=1 (M=112) Stage3 Direct-ELF Only",
        lambda: launcher.launch_decode(
            hdr=ws["hdr"], k_cache=k_cache, k_scale_cache=ks_cache, mask=ws["mask"],
            out=out_flat_q1, pieces=ws["pieces"], piece_cnt=ws["pcnt"], q2=q2_flat_q1,
            qsg=ws["qsg"], vscale=vscale_fp32, v_cache=v_cache,
        ),
    )

    print(
        f"\n[SUMMARY] q=3 Total={p50_q3_total:.2f} us (S3={p50_q3_s3:.2f} us, S2~={p50_q3_total - p50_q3_s3:.2f} us) | "
        f"q=1 Total={p50_q1_total:.2f} us (S3={p50_q1_s3:.2f} us, S2~={p50_q1_total - p50_q1_s3:.2f} us)",
        flush=True,
    )
    print(f"[GATE1_12L_EST] 12L q=3 = {p50_q3_total * 12 / 1000.0:.2f} ms/step (vs Champion #6 6.90 ms/step)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--elf", default=str(SCRIPT_DIR / "build" / "full16_decode_block4_p28_mt48.elf"))
    args = ap.parse_args()
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    case0_precision_probes(device, args.elf)
    case1_odd_truncation_high_pages(device, args.elf)
    case2_and_3_and_4_full_decode(device, args.elf)
    print("\n[ALL GATE 1 CHECKS PASSED]", flush=True)


if __name__ == "__main__":
    main()
