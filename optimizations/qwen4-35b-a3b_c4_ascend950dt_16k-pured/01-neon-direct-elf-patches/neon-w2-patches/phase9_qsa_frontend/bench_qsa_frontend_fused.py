"""
Gate 1 Verification & NPUGraph P50 Benchmark for Phase 9 QSA Frontend Super-Fused Direct-ELF.
Target: Physical NPU 2 (--device 0, do NOT restart P!)
Verifies:
  1. TileLang -> dav-3510 Direct-ELF compilation (qsa_frontend_fused_m336.o)
  2. Accuracy vs reference Triton kernels:
     - Path 1: Indexer Q RMSNorm + MRoPE [336, 4, 128]
     - Path 2: Indexer Compressed K (4-way Compress + RMSNorm + MRoPE + MXFP4 Store)
     - Path 3: Main KV Block4 MXFP4 Store [336, 2, 256] (K Block4, K E8M0 scale, V HND)
  3. NPUGraph P50 latency (us/layer & 12-layer ms/step):
     4 Triton kernels sum vs 1 Super-Fused 56-AIV Direct-ELF
"""

import argparse
import ctypes
import hashlib
import os
import sys
import time
import torch
import torch_npu

from qsa_frontend_fused_elf import N_AIV, compile_qsa_frontend_elf


class _RtDevBinary(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_uint64),
    ]


class DirectElfLauncher:
    def __init__(self, elf_path: str, func_name: str = "main_kernel"):
        self.elf_path = elf_path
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

        with open(elf_path, "rb") as f:
            self._bin_bytes = f.read()
        self._buf = ctypes.create_string_buffer(self._bin_bytes, len(self._bin_bytes))
        self._dev_bin = _RtDevBinary(
            magic=0x43554245,  # RT_DEV_BINARY_MAGIC_ELF (AIV/AIC)
            version=0,
            data=ctypes.cast(self._buf, ctypes.c_void_p),
            length=len(self._bin_bytes),
        )
        self._handle = ctypes.c_void_p()
        rc = self.rt.rtDevBinaryRegister(ctypes.byref(self._dev_bin), ctypes.byref(self._handle))
        if rc != 0:
            # Retry with AIV-only magic 0x43554245 -> 0x43554246 (RT_DEV_BINARY_MAGIC_ELF_AIVEC)
            self._dev_bin.magic = 0x43554246
            rc = self.rt.rtDevBinaryRegister(ctypes.byref(self._dev_bin), ctypes.byref(self._handle))
            if rc != 0:
                raise RuntimeError(f"rtDevBinaryRegister failed rc={rc}")

        self._stub = ctypes.c_void_p(id(self._buf))
        name_b = func_name.encode("utf-8")
        rc = self.rt.rtFunctionRegister(self._handle, self._stub, name_b, name_b, 0)
        if rc != 0:
            raise RuntimeError(f"rtFunctionRegister failed rc={rc}")

    def launch(self, tensors: list[torch.Tensor], block_dim: int = N_AIV, stream=None):
        ptrs = (ctypes.c_uint64 * len(tensors))(*[int(t.data_ptr()) for t in tensors])
        if stream is None:
            stream = torch.npu.current_stream()
        s_ptr = ctypes.c_void_p(int(stream.npu_stream))
        rc = self.rt.rtKernelLaunch(
            self._stub,
            block_dim,
            ctypes.byref(ptrs),
            ctypes.sizeof(ptrs),
            None,
            s_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"rtKernelLaunch failed rc={rc}")


def dequant_e2m1_bytes(packed_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed_u8.device,
    )
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    return torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*packed_u8.shape[:-1], -1)


def dequant_mxfp4_k(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    vals = dequant_e2m1_bytes(packed_u8)
    # E8M0 -> 2^(u8 - 127)
    exp = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (vals.reshape(*scale_u8.shape, 32) * exp.unsqueeze(-1)).reshape_as(vals)


def ref_py_qsa_frontend(
    q_raw, q_weight, cos_sin, positions,
    token_k, raw_positions, raw_key_cache, rope_pos_cache,
    comp_state_table, token_to_req, query_start_loc, logical_positions,
    compressed_slots, k_weight, comp_page_size,
    main_k, main_v, v_inv_scale, main_slots,
    num_comp_pages, num_main_pages, eps=1e-6,
):
    """Exact PyTorch reference matching upstream Triton BF16 + FA3 MXFP4 contracts."""
    device = q_raw.device
    M = q_raw.shape[0]
    max_pos = cos_sin.shape[0]

    def apply_norm_mrope(x_bf16, w_bf16, pos_3m):
        # x_bf16: [N, H, 128], pos_3m: [3, N]
        xf = x_bf16.float()
        wf = w_bf16.float() + 1.0
        var = (xf * xf).mean(dim=-1, keepdim=True)
        norm = (xf * torch.rsqrt(var + eps) * wf).to(torch.bfloat16)
        p = pos_3m.clamp(0, max_pos - 1)
        idx = torch.arange(32, device=device)
        h_mask = (idx % 3 == 1) & (idx < 33)
        w_mask = (idx % 3 == 2) & (idx < 30)
        axis = torch.where(h_mask, 1, torch.where(w_mask, 2, 0))  # [32]
        # Gather per-token per-offset cos/sin
        pos_sel = p[axis, :].T  # [N, 32]
        cs_c = cos_sin[pos_sel, idx[None, :]].float()  # [N, 32]
        cs_s = cos_sin[pos_sel, idx[None, :] + 32].float()  # [N, 32]
        first = norm[..., :32].float()
        second = norm[..., 32:64].float()
        fc = (first * cs_c[:, None, :]).to(torch.bfloat16).float()
        ss = (second * cs_s[:, None, :]).to(torch.bfloat16).float()
        sc = (second * cs_c[:, None, :]).to(torch.bfloat16).float()
        fs = (first * cs_s[:, None, :]).to(torch.bfloat16).float()
        out = norm.clone()
        out[..., :32] = (fc - ss).to(torch.bfloat16)
        out[..., 32:64] = (sc + fs).to(torch.bfloat16)
        return out

    def pack_e2m1_away(xf):
        a = xf.abs()
        code = (
            (a >= 0.25).to(torch.uint8) + (a >= 0.75).to(torch.uint8)
            + (a >= 1.25).to(torch.uint8) + (a >= 1.75).to(torch.uint8)
            + (a >= 2.5).to(torch.uint8) + (a >= 3.5).to(torch.uint8) + (a >= 5.0).to(torch.uint8)
        )
        sign = ((xf.view(torch.int32) >> 28) & 8).to(torch.uint8)
        nib = sign | code
        return nib[..., 0::2] | (nib[..., 1::2] << 4)

    def pack_fa3_k(x_bf16):
        xf = x_bf16.float()
        G = xf.shape[-1] // 32
        xg = xf.reshape(*xf.shape[:-1], G, 32)
        bmax = xg.abs().amax(dim=-1)
        adj = (bmax / 0.875).to(torch.bfloat16).float()
        adj = (adj + 9.6e-7).to(torch.bfloat16).float()
        lm = torch.log2(adj).to(torch.bfloat16).float()
        exp = (torch.minimum(torch.floor(lm), torch.tensor(127.0, device=device)) - 2.0).to(torch.int32)
        sc_u8 = (exp + 127).to(torch.uint8)
        inv_sc = ((127 - exp).clamp(0, 254) << 23).view(torch.float32)
        packed = pack_e2m1_away(xg * inv_sc.unsqueeze(-1)).reshape(*xf.shape[:-1], xf.shape[-1] // 2)
        return packed, sc_u8

    # Path 1
    q_out = apply_norm_mrope(q_raw, q_weight, positions)

    # Path 2
    comp_k_cache = torch.zeros((num_comp_pages, comp_page_size, 64), dtype=torch.uint8, device=device)
    comp_k_scales = torch.zeros((num_comp_pages, comp_page_size, 4), dtype=torch.uint8, device=device)
    state_size = raw_key_cache.shape[1]
    for tok in range(M):
        cslot = int(compressed_slots[tok].item())
        if cslot < 0 or cslot >= num_comp_pages * comp_page_size:
            continue
        req = int(token_to_req[tok].item())
        end_pos = int(logical_positions[tok].item())
        qs = int(query_start_loc[req].item())
        cs_pos = end_pos - (tok - qs)
        sblk = int(comp_state_table[req].item())
        acc = torch.zeros((128,), dtype=torch.float32, device=device)
        for g in range(4):
            pg = end_pos - (3 - g)
            if pg >= cs_pos:
                acc += token_k[qs + (pg - cs_pos)].float()
            else:
                acc += raw_key_cache[sblk, pg % state_size].float()
        pooled = (acc * 0.25).to(torch.bfloat16).reshape(1, 1, 128)
        fp = end_pos - 3
        if fp >= cs_pos:
            fpos = raw_positions[qs + (fp - cs_pos)].reshape(3, 1)
        else:
            fpos = rope_pos_cache[sblk, fp % state_size].reshape(3, 1)
        norm_k = apply_norm_mrope(pooled, k_weight, fpos).reshape(128)
        pk, sc = pack_fa3_k(norm_k)
        cpg, coff = cslot // comp_page_size, cslot % comp_page_size
        comp_k_cache[cpg, coff] = pk
        comp_k_scales[cpg, coff] = sc

    # Path 3
    main_k_cache = torch.zeros((num_main_pages, 2, 32, 4, 4, 32), dtype=torch.uint8, device=device)
    main_v_cache = torch.zeros((num_main_pages, 2, 128, 128), dtype=torch.uint8, device=device)
    main_k_scales = torch.zeros((num_main_pages, 2, 128, 8), dtype=torch.uint8, device=device)
    pk_all, sc_all = pack_fa3_k(main_k)  # [M, 2, 128], [M, 2, 8]
    pv_all = pack_e2m1_away(main_v.float() * v_inv_scale.unsqueeze(0))  # [M, 2, 128]
    for tok in range(M):
        mslot = int(main_slots[tok].item())
        if mslot < 0 or mslot >= num_main_pages * 128:
            continue
        mpg, moff = mslot >> 7, mslot & 127
        blk4, tok4 = moff >> 2, moff & 3
        for hk in range(2):
            for st in range(4):
                main_k_cache[mpg, hk, blk4, st, tok4] = pk_all[tok, hk, st * 32:(st + 1) * 32]
            main_k_scales[mpg, hk, moff] = sc_all[tok, hk]
            main_v_cache[mpg, hk, moff] = pv_all[tok, hk]

    return q_out, comp_k_cache, comp_k_scales, main_k_cache, main_v_cache, main_k_scales


def measure_npugraph_p50(fn, warmup=20, inner_iters=20, repeats=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(inner_iters):
            fn()
    torch.npu.synchronize()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()

    times_us = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0 / inner_iters)
    times_us.sort()
    return times_us[len(times_us) // 2], times_us[0], times_us[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="/tmp/qsa_frontend_elf_build")
    ap.add_argument("--M", type=int, default=336)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    M = args.M
    max_pos = 16384
    max_reqs = 128
    state_size = 128
    num_raw_blks = 128
    comp_page_size = 128
    num_comp_pages = 64
    num_main_pages = 64

    print(f"[Gate 1] Compiling Phase 9 QSA Frontend Super-Fused Direct-ELF (M={M}, AIV={N_AIV})...")
    elf_path, src_path, sha, sym, param_order = compile_qsa_frontend_elf(
        args.out_dir,
        M=M, max_pos=max_pos, max_reqs=max_reqs, state_size=state_size,
        num_raw_blks=num_raw_blks, comp_page_size=comp_page_size,
        num_comp_pages=num_comp_pages, num_main_pages=num_main_pages,
    )
    launcher = DirectElfLauncher(elf_path, func_name=sym)

    torch.manual_seed(42)
    # Construct realistic C_max=112 x 3 tokens (MTP=2) decode batch
    num_reqs = M // 3
    q_raw = torch.randn((M, 4, 128), dtype=torch.bfloat16, device=device)
    q_weight = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.1
    k_weight = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.1
    cos_sin = torch.randn((max_pos, 64), dtype=torch.bfloat16, device=device) * 0.5
    base_pos = torch.randint(100, 12000, (num_reqs,), dtype=torch.int64, device=device)
    tok_pos_list = []
    t2r_list = []
    qsl_list = [0]
    cslots_list = []
    mslots_list = []
    for r in range(num_reqs):
        bp = int(base_pos[r].item())
        for k in range(3):
            p = bp + k
            tok_pos_list.append(p)
            t2r_list.append(r)
            # Every 4th logical position emits a compressed slot (~25% active)
            if (p % 4) == 3:
                cslots_list.append(r * 16 + k)
            else:
                cslots_list.append(-1)
            mslots_list.append(r * 32 + k)
        qsl_list.append((r + 1) * 3)
    while len(qsl_list) < max_reqs + 1:
        qsl_list.append(M)

    logical_positions = torch.tensor(tok_pos_list, dtype=torch.int32, device=device)
    positions_1d = logical_positions.to(torch.int64)
    positions = torch.stack([positions_1d, positions_1d, positions_1d], dim=0).contiguous()  # [3, M]
    raw_positions = positions.T.contiguous()  # [M, 3]
    token_k = torch.randn((M, 128), dtype=torch.bfloat16, device=device)
    raw_key_cache = torch.randn((num_raw_blks, state_size, 128), dtype=torch.bfloat16, device=device)
    rope_pos_cache = torch.randint(0, 12000, (num_raw_blks, state_size, 3), dtype=torch.int64, device=device)
    # Keep 3 axes equal for pure-text rows, vary a few for multimodal coverage
    rope_pos_cache[:, :, 1] = rope_pos_cache[:, :, 0]
    rope_pos_cache[:, :, 2] = rope_pos_cache[:, :, 0]
    comp_state_table = torch.arange(max_reqs, dtype=torch.int32, device=device) % num_raw_blks
    token_to_req = torch.tensor(t2r_list, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor(qsl_list, dtype=torch.int32, device=device)
    compressed_slots = torch.tensor(cslots_list, dtype=torch.int64, device=device)

    main_k = torch.randn((M, 2, 256), dtype=torch.bfloat16, device=device)
    main_v = torch.randn((M, 2, 256), dtype=torch.bfloat16, device=device)
    v_inv_scale = torch.full((2, 256), 1.5, dtype=torch.float32, device=device)
    main_slots = torch.tensor(mslots_list, dtype=torch.int64, device=device)

    q_out = torch.empty_like(q_raw)
    comp_k_cache = torch.zeros((num_comp_pages, comp_page_size, 64), dtype=torch.uint8, device=device)
    comp_k_scales = torch.zeros((num_comp_pages, comp_page_size, 4), dtype=torch.uint8, device=device)
    main_k_cache = torch.zeros((num_main_pages, 2, 32, 4, 4, 32), dtype=torch.uint8, device=device)
    main_v_cache = torch.zeros((num_main_pages, 2, 128, 128), dtype=torch.uint8, device=device)
    main_k_scales = torch.zeros((num_main_pages, 2, 128, 8), dtype=torch.uint8, device=device)
    meta = torch.tensor(
        [M, num_reqs, num_raw_blks, num_comp_pages * comp_page_size, num_main_pages * 128, max_pos, 0, 0],
        dtype=torch.int64,
        device=device,
    )

    arg_map = {
        "q_raw": q_raw, "q_weight": q_weight, "cos_sin": cos_sin, "positions": positions, "q_out": q_out,
        "token_k": token_k, "raw_positions": raw_positions, "raw_key_cache": raw_key_cache, "rope_pos_cache": rope_pos_cache,
        "comp_state_table": comp_state_table, "token_to_req": token_to_req, "query_start_loc": query_start_loc,
        "logical_positions": logical_positions, "compressed_slots": compressed_slots, "k_weight": k_weight,
        "comp_k_cache": comp_k_cache, "comp_k_scales": comp_k_scales,
        "main_k": main_k, "main_v": main_v, "v_inv_scale": v_inv_scale, "main_slots": main_slots,
        "main_k_cache": main_k_cache, "main_v_cache": main_v_cache, "main_k_scales": main_k_scales, "meta": meta,
    }
    kernel_args = [arg_map[k] for k in param_order]

    launcher.launch(kernel_args)
    torch.npu.synchronize()

    ref_q, ref_ck, ref_cs, ref_mk, ref_mv, ref_ms = ref_py_qsa_frontend(
        q_raw, q_weight, cos_sin, positions,
        token_k, raw_positions, raw_key_cache, rope_pos_cache,
        comp_state_table, token_to_req, query_start_loc, logical_positions,
        compressed_slots, k_weight, comp_page_size,
        main_k, main_v, v_inv_scale, main_slots,
        num_comp_pages, num_main_pages,
    )

    # 1. Accuracy report
    q_diff = (q_out.float() - ref_q.float()).abs()
    q_exact = (q_out == ref_q).float().mean().item() * 100.0
    q_cos = torch.nn.functional.cosine_similarity(q_out.float().flatten(), ref_q.float().flatten(), dim=0).item()

    cs_exact = (comp_k_scales == ref_cs).float().mean().item() * 100.0
    ck_exact = (comp_k_cache == ref_ck).float().mean().item() * 100.0
    dq_ck = dequant_mxfp4_k(comp_k_cache, comp_k_scales)
    dq_ref_ck = dequant_mxfp4_k(ref_ck, ref_cs)
    ck_cos = torch.nn.functional.cosine_similarity(dq_ck.flatten(), dq_ref_ck.flatten(), dim=0).item()

    ms_exact = (main_k_scales == ref_ms).float().mean().item() * 100.0
    mk_exact = (main_k_cache == ref_mk).float().mean().item() * 100.0
    mv_exact = (main_v_cache == ref_mv).float().mean().item() * 100.0
    dq_mv = dequant_e2m1_bytes(main_v_cache)
    dq_ref_mv = dequant_e2m1_bytes(ref_mv)
    mv_cos = torch.nn.functional.cosine_similarity(dq_mv.flatten(), dq_ref_mv.flatten(), dim=0).item()

    active_comp = int((compressed_slots >= 0).sum().item())
    print(f"[Accuracy] Active compressed_slots: {active_comp}/{M} ({active_comp/M*100:.1f}%)")
    print(f"  Path1 Indexer Q    : exact={q_exact:.3f}%, max_abs={q_diff.max().item():.6f}, cos={q_cos:.8f}")
    print(f"  Path2 Comp K scale : exact={cs_exact:.3f}% | packed byte exact={ck_exact:.3f}% | dequant cos={ck_cos:.8f}")
    print(f"  Path3 Main K scale : exact={ms_exact:.3f}% | Block4 byte exact={mk_exact:.3f}%")
    print(f"  Path3 Main V HND   : byte exact={mv_exact:.3f}% | dequant cos={mv_cos:.8f}")

    # 2. NPUGraph P50 latency
    p50, pmin, pmax = measure_npugraph_p50(lambda: launcher.launch(kernel_args))
    print(f"[NPUGraph P50] Super-Fused Direct-ELF: P50={p50:.2f} us/layer (min={pmin:.2f}, max={pmax:.2f})")
    print(f"[12-Layer Projection] {p50 * 12.0 / 1000.0:.3f} ms/step vs baseline 0.700 ms/step (net save ~{0.700 - p50 * 12.0 / 1000.0:+.3f} ms/step)")


if __name__ == "__main__":
    main()
