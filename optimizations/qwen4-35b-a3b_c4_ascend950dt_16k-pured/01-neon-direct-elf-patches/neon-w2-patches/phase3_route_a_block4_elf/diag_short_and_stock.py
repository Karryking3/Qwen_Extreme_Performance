#!/usr/bin/env python3
"""5-second binary verdict diagnostic: separate functional bug (Cause 1) vs FP4-P quantization (Cause 2).

Reproduces exact 1P1D conditions on NPU 2 without touching live 1P1D:
- Real 69,632-byte interleaved slab ([K 32768B | V 32768B | K_scale 2048B | V_scale 2048B])
- P-side 58-token stock store + in-place Block4 repack
- D-side 3-token MTP incremental store (pos=58, 59, 60 crossing 4-token boundary!)
- Real ACLGraph capture order: capture B=128 Tq=512 FIRST, then capture & replay B=1 Tq=3!
- Compares Stage 3 output against BOTH FP32 exact ref AND FP4-P (p*4->E2M1) theoretical ref!
"""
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

def _metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    a = out.float().reshape(-1, out.shape[-1])
    b = ref.float().reshape(-1, ref.shape[-1])
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    diff = (a - b).abs()
    return float(cos.min().item()), float(cos.mean().item()), float(diff.max().item()), float(diff.pow(2).mean().sqrt().item())
from route_a_runtime import (
    preinit_route_a_for_layer,
    repack_k_cache_hnd_to_block4_,
    run_qsa_block4_elf_decode,
    store_qsa_mxfp4_kv_block4,
)
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv


_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_e2m1_bytes(u8: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(u8.device)
    lo = lut[(u8 & 0xF).to(torch.long)]
    hi = lut[((u8 >> 4) & 0xF).to(torch.long)]
    return torch.stack([lo, hi], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)


def _e8m0_to_fp32(u8: torch.Tensor) -> torch.Tensor:
    return torch.bitwise_left_shift(u8.to(torch.int32), 23).view(torch.float32)


def _q_e2m1_p4(p: torch.Tensor) -> torch.Tensor:
    # Exact model of Stage 3 tl_softmax_mxfp4_vf: bf16(p * 4.0) -> E2M1 / 4.0
    x = (p * 4.0).to(torch.bfloat16).to(torch.float32)
    a = x.abs()
    code = (
        (a >= 0.25).to(torch.long)
        + (a >= 0.75).to(torch.long)
        + (a >= 1.25).to(torch.long)
        + (a >= 1.75).to(torch.long)
        + (a >= 2.5).to(torch.long)
        + (a >= 3.5).to(torch.long)
        + (a >= 5.0).to(torch.long)
    )
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=p.device, dtype=torch.float32)
    return vals[code] / 4.0


def _ref_attention_from_block4(
    q_u8: torch.Tensor,         # (ql, 16, 128) uint8
    q_scale_u8: torch.Tensor,   # (ql, 16, 8) uint8
    k_cache: torch.Tensor,      # (PAGES, 2, 128, 128) uint8 Block4-Contiguous (interleaved stride!)
    v_cache: torch.Tensor,      # (PAGES, 2, 128, 128) uint8 Stock HND (interleaved stride!)
    ks_cache: torch.Tensor,     # (PAGES, 2, 128, 8) uint8 (interleaved stride!)
    vscale_fp32: torch.Tensor,  # (2, 256) float32
    compact: torch.Tensor,      # (ql, 515) int32
    lpos: torch.Tensor,         # (ql,) int32
    seq_len: int,
    bt_row: torch.Tensor,       # (max_pages,) int32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (fp32_ref, fp4p_ref) both of shape (ql, 16, 256) bfloat16."""
    ql = q_u8.shape[0]
    device = q_u8.device
    out_fp32 = torch.zeros((ql, 16, 256), dtype=torch.float32, device=device)
    out_fp4p = torch.zeros((ql, 16, 256), dtype=torch.float32, device=device)
    q_f = _dequant_e2m1_bytes(q_u8) * _e8m0_to_fp32(q_scale_u8).repeat_interleave(32, dim=-1)

    for qi in range(ql):
        lim = min(int(lpos[qi].item()) + 1, seq_len)
        blks: list[int] = []
        seen: set[int] = set()
        row = compact[qi].cpu().tolist()
        for b in row[:512]:
            if 0 <= b < ((seq_len + 3) >> 2) and b not in seen:
                seen.add(b)
                blks.append(b)
        for pr in row[512:515]:
            if 0 <= pr < seq_len:
                b = pr >> 2
                if b not in seen:
                    seen.add(b)
                    blks.append(b)
        toks: list[int] = []
        for b in blks:
            for t in range(4):
                if b * 4 + t < lim:
                    toks.append(b * 4 + t)
        if not toks:
            continue
        for hk in range(2):
            k_list, v_list = [], []
            for tok in toks:
                pg = int(bt_row[tok >> 7].item())
                off = tok & 127
                blk4 = off >> 2
                tok4 = off & 3
                # Read Block4-Contiguous K: [blk4, stripe(4), tok4(4), 32B]
                blk_bytes = k_cache[pg, hk].reshape(32, 4, 4, 32)[blk4]  # (4, 4, 32)
                k_row_u8 = blk_bytes[:, tok4, :].reshape(128)
                ks_row_u8 = ks_cache[pg, hk, off]  # (8,)
                k_f = _dequant_e2m1_bytes(k_row_u8) * _e8m0_to_fp32(ks_row_u8).repeat_interleave(32)
                v_row_u8 = v_cache[pg, hk, off]  # (128,)
                v_f = _dequant_e2m1_bytes(v_row_u8) * vscale_fp32[hk]
                k_list.append(k_f)
                v_list.append(v_f)
            K = torch.stack(k_list, dim=0)  # (N, 256)
            V = torch.stack(v_list, dim=0)  # (N, 256)
            Q = q_f[qi, hk * 8 : (hk + 1) * 8]  # (8, 256)
            S = (Q @ K.t()) * (1.0 / 16.0)
            m = S.max(dim=-1, keepdim=True).values
            P = torch.exp(S - m)
            l = P.sum(dim=-1, keepdim=True)
            out_fp32[qi, hk * 8 : (hk + 1) * 8] = (P / l) @ V
            P4 = _q_e2m1_p4(P)
            out_fp4p[qi, hk * 8 : (hk + 1) * 8] = (P4 / l) @ V
    return out_fp32.to(torch.bfloat16), out_fp4p.to(torch.bfloat16)


def run_diag(device: torch.device, elf_path: str) -> None:
    PAGES = 64
    Hkv = 2
    PAGE_STRIDE = 69632  # exact online interleaved slab: 32768 + 32768 + 2048 + 2048
    raw = torch.zeros((PAGES, PAGE_STRIDE), dtype=torch.uint8, device=device)

    k_cache = torch.as_strided(raw, (PAGES, Hkv, 128, 128), (PAGE_STRIDE, 16384, 128, 1), storage_offset=0)
    v_cache = torch.as_strided(raw, (PAGES, Hkv, 128, 128), (PAGE_STRIDE, 16384, 128, 1), storage_offset=32768)
    ks_cache = torch.as_strided(raw, (PAGES, Hkv, 128, 8), (PAGE_STRIDE, 1024, 8, 1), storage_offset=65536)
    vs_raw = torch.as_strided(raw, (PAGES, Hkv, 2, 512), (PAGE_STRIDE, 1024, 512, 1), storage_offset=67584)
    v_scale_view = vs_raw.view(torch.float8_e8m0fnu).unflatten(-1, (256, 2))

    # Realistic v_cache_scale in range (0.25, 0.5) -> E8M0 in {125, 126}
    torch.manual_seed(123)
    v_e8m0_1d = torch.randint(125, 127, (Hkv * 256,), dtype=torch.uint8, device=device)
    vscale_fp32 = torch.bitwise_left_shift(v_e8m0_1d.to(torch.int32), 23).view(torch.float32).reshape(Hkv, 256).contiguous()
    v_inv = (1.0 / vscale_fp32).reshape(-1).contiguous()

    # Preinit layer BEFORE ACLGraph capture (exact same as qsa.py:bind_kv_cache!)
    fake_layer = SimpleNamespace(
        layer_name="diag.layer.3",
        attn=SimpleNamespace(v_cache_scale=v_e8m0_1d),
    )
    preinit_route_a_for_layer(fake_layer, (k_cache, v_cache, ks_cache, vs_raw))

    # 1. P-side writes 58 tokens to physical page 7 with stock store_qsa_mxfp4_kv, then repacks in-place
    phys_pg = 7
    k_p = torch.randn((58, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    v_p = torch.randn((58, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    # Inject strong attention sink on token 0!
    k_p[0] *= 3.0
    slots_p = torch.arange(58, dtype=torch.int64, device=device) + phys_pg * 128
    store_qsa_mxfp4_kv(k_p, v_p, v_inv, k_cache, v_cache, ks_cache, slots_p, is_hnd=True)
    repack_k_cache_hnd_to_block4_(k_cache, slots_p)

    # 2. D-side appends 3 MTP decode tokens at pos=58, 59, 60 (crosses 4-tok block 14 -> 15!)
    k_d = torch.randn((3, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    v_d = torch.randn((3, Hkv, 256), dtype=torch.bfloat16, device=device) * 0.6
    slots_d = torch.tensor([phys_pg * 128 + 58, phys_pg * 128 + 59, phys_pg * 128 + 60], dtype=torch.int64, device=device)
    store_qsa_mxfp4_kv_block4(k_d, v_d, v_inv, k_cache, v_cache, ks_cache, slots_d)
    seq_len_now = 61

    # 3. Capture Graph #1 (B=128, Tq=512) FIRST and NEVER replay it (exact 1P1D startup!)
    q128 = torch.zeros((512, 16, 128), dtype=torch.uint8, device=device)
    qs128 = torch.full((512, 16, 4, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    c128 = torch.full((512, 515), -1, dtype=torch.int32, device=device)
    lp128 = torch.zeros((512,), dtype=torch.int32, device=device)
    sl128 = torch.zeros((128,), dtype=torch.int32, device=device)
    bt128 = torch.zeros((128, 1024), dtype=torch.int32, device=device)
    cu128 = torch.arange(0, 513, 4, dtype=torch.int64, device=device)
    o128 = torch.zeros((512, 16, 256), dtype=torch.bfloat16, device=device)
    # 1-shot eager warmup before capture (matching vLLM ACLGraphWrapper)
    run_qsa_block4_elf_decode(
        q128, qs128, k_cache, v_cache, ks_cache, v_scale_view,
        c128, lp128, sl128, bt128, o128, query_start_loc=cu128, elf_path=elf_path,
    )
    torch.npu.synchronize()
    g128 = torch.npu.NPUGraph()
    with torch.npu.graph(g128):
        run_qsa_block4_elf_decode(
            q128, qs128, k_cache, v_cache, ks_cache, v_scale_view,
            c128, lp128, sl128, bt128, o128, query_start_loc=cu128, elf_path=elf_path,
        )
    torch.npu.synchronize()

    # 4. Capture Graph #2 (B=1, Tq=3, MTP=2) and REPLAY it with real pos=[58, 59, 60]!
    q_bf16 = torch.randn((3, 16, 256), dtype=torch.bfloat16, device=device) * 0.6
    q_u8, q_scale = quantize_qsa_mxfp4(q_bf16)
    c1 = torch.full((3, 515), -1, dtype=torch.int32, device=device)
    # qi=0 (pos=58, visible=59): complete 0..13, tail=[56,57,58]
    c1[0, :14] = torch.arange(14, dtype=torch.int32, device=device)
    c1[0, 512:] = torch.tensor([56, 57, 58], dtype=torch.int32, device=device)
    # qi=1 (pos=59, visible=60): complete 0..14, tail=[-1,-1,-1]
    c1[1, :15] = torch.arange(15, dtype=torch.int32, device=device)
    # qi=2 (pos=60, visible=61): complete 0..14, tail=[60,-1,-1]
    c1[2, :15] = torch.arange(15, dtype=torch.int32, device=device)
    c1[2, 512] = 60
    lp1 = torch.tensor([58, 59, 60], dtype=torch.int32, device=device)
    sl1 = torch.tensor([seq_len_now], dtype=torch.int32, device=device)
    bt1 = torch.zeros((1, 1024), dtype=torch.int32, device=device)
    bt1[0, 0] = phys_pg
    cu1 = torch.tensor([0, 3], dtype=torch.int64, device=device)
    o1 = torch.full((3, 16, 256), float("nan"), dtype=torch.bfloat16, device=device)

    # 1-shot eager warmup before capture (matching vLLM ACLGraphWrapper)
    run_qsa_block4_elf_decode(
        q_u8, q_scale, k_cache, v_cache, ks_cache, v_scale_view,
        c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf_path,
    )
    torch.npu.synchronize()
    g1 = torch.npu.NPUGraph()
    with torch.npu.graph(g1):
        run_qsa_block4_elf_decode(
            q_u8, q_scale, k_cache, v_cache, ks_cache, v_scale_view,
            c1, lp1, sl1, bt1, o1, query_start_loc=cu1, elf_path=elf_path,
        )
    o1.fill_(float("nan"))
    g1.replay()
    torch.npu.synchronize()

    ref_fp32, ref_fp4p = _ref_attention_from_block4(
        q_u8, q_scale.view(torch.uint8).reshape(3, 16, 8),
        k_cache, v_cache, ks_cache, vscale_fp32, c1, lp1, seq_len_now, bt1[0],
    )
    for qi in range(3):
        mc32, mean32, ma32, _ = _metrics(o1[qi : qi + 1], ref_fp32[qi : qi + 1])
        mc4, mean4, ma4, _ = _metrics(o1[qi : qi + 1], ref_fp4p[qi : qi + 1])
        print(
            f"[VERDICT] qi={qi} (pos={58+qi}): "
            f"vs_FP32(min={mc32:.6f}, mean={mean32:.6f}, max_abs={ma32:.4f}) | "
            f"vs_FP4P_THEORY(min={mc4:.6f}, mean={mean4:.6f}, max_abs={ma4:.4f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--elf", required=True)
    args = ap.parse_args()
    torch.npu.set_device(args.device)
    run_diag(torch.device(f"npu:{args.device}"), args.elf)


if __name__ == "__main__":
    main()
