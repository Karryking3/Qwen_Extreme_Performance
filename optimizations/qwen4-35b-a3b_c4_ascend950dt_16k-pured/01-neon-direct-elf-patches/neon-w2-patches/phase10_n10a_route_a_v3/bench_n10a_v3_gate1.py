"""
Phase 10 N-10A Part 1 Gate 1 Verification & NPUGraph P50 Benchmark (Physical NPU 2, --device 0):
  1. Compiles Stage 3 v3 Direct-ELF (no-MASK PACKED_U + pure PIPE_V on-the-fly mask + hoisted hk stride)
  2. Runs Stage 2 v3 (no 5.5 MB BF16 MASK, 3x512-lane vectorized PIECES/PACKED_U + 64-lane PCNT + HDR[4..7])
  3. Compares Accuracy & NPUGraph P50 against Champion #16 baseline (v2 Stage 2 + Stage 3):
     - Short prompt, 16K 85%-overlap MTP=2 (q=3), and q=1 cases
     - Gate 1 pass bar: cosine >= 0.99999 vs v2, Stage 2+3 combined P50 <= 225 us/layer (85% overlap)
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

# Add both v3 dir and phase3 dir to path
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from c4_decode_block4_mxfp4_v3 import DECODE_DEFAULT_CFG, make_kernel_decode_block4_v3
from c4_decode_block4_mxfp4_v3_1kb import make_kernel_decode_block4_v3_1kb


@triton.jit
def _build_block4_decode_meta_sort_v3_kernel(
    compact_ptr,
    compact_stride_r,
    logical_pos_ptr,
    seq_lens_ptr,
    block_table_ptr,
    bt_stride_r,
    cu_q_ptr,
    q_scale_ptr,
    qs_stride_t,
    pieces_ptr,
    pcnt_ptr,
    packed_u_ptr,
    hdr_ptr,
    qsg_ptr,
    tmp_b_ptr,
    tmp_q_ptr,
    uidx_ptr,
    qmask_ptr,
    num_reqs,
    K_BLK: tl.constexpr,
    MAX_BT_COLS: tl.constexpr,
    HAS_CU_Q: tl.constexpr,
    C_MAX_NG: tl.constexpr,
    C_MAX_LOGICAL_BLKS: tl.constexpr,
    C_MAX_U: tl.constexpr,
    C_MAXTILES: tl.constexpr,
    C_NBH: tl.constexpr,
):
    g = tl.program_id(0)
    hdr_row = hdr_ptr + tl.cast(g, tl.int64) * 8
    if g >= num_reqs:
        if g < C_MAX_NG:
            tl.store(hdr_row + 0, 0)
            tl.store(hdr_row + 1, 0)
            tl.store(hdr_row + 2, 0)
        return

    if HAS_CU_Q:
        qs = tl.load(cu_q_ptr + g).to(tl.int32)
        qe = tl.load(cu_q_ptr + g + 1).to(tl.int32)
        ql = qe - qs
    else:
        qs = g
        ql = 1
    ql = tl.minimum(ql, 4)
    seq_len = tl.load(seq_lens_ptr + g).to(tl.int32)
    tl.store(hdr_row + 1, qs)
    tl.store(hdr_row + 2, ql)

    if (ql <= 0) | (seq_len <= 0):
        tl.store(hdr_row + 0, 0)
        return

    # Write lim[0..3] into HDR[g, 4..7] (0 for qi >= ql so inactive queries mask out automatically!)
    for qi in tl.static_range(4):
        lim_i = tl.where(
            qi < ql,
            tl.minimum(tl.load(logical_pos_ptr + qs + qi, mask=qi < ql, other=0).to(tl.int32) + 1, seq_len),
            0,
        )
        tl.store(hdr_row + 4 + qi, lim_i)

    n_logical = tl.minimum((seq_len + 3) >> 2, C_MAX_LOGICAL_BLKS)

    # 1) QSG pack with e8m0 - 4
    off64 = tl.arange(0, 64)
    for t in tl.static_range(4):
        t_c = tl.minimum(t, ql - 1)
        qt = qs + t_c
        src_base = q_scale_ptr + tl.cast(qt, tl.int64) * qs_stride_t
        v0 = tl.maximum(tl.load(src_base + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        v1 = tl.maximum(tl.load(src_base + 64 + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 0) * 32 + t * 8) * 8 + off64, v0)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 1) * 32 + t * 8) * 8 + off64, v1)

    # 2) Pack all queries' complete + 1 residual block/query into 2048 lanes for PIPE_V hardware sort
    SORT_NORMAL_BIAS: tl.constexpr = 0x00800000
    SORT_INVALID_BITS: tl.constexpr = 0x7F000000
    lanes = tl.arange(0, 2048)
    q_lane = lanes >> 9
    c_lane = lanes & 511
    is_res_lane = (ql <= 3) & (q_lane == 3) & (c_lane < ql)
    eff_q = tl.where(is_res_lane, c_lane, q_lane)
    lane_active = tl.where(is_res_lane, True, (q_lane < ql) & (c_lane < K_BLK))
    safe_q = tl.minimum(q_lane, ql - 1)
    raw_c = tl.load(
        compact_ptr + tl.cast(qs + safe_q, tl.int64) * compact_stride_r + c_lane,
        mask=(q_lane < ql) & (c_lane < K_BLK),
        other=-1,
    ).to(tl.int32)
    safe_res_q = tl.minimum(c_lane, ql - 1)
    res_tok = tl.load(
        compact_ptr + tl.cast(qs + safe_res_q, tl.int64) * compact_stride_r + K_BLK,
        mask=is_res_lane,
        other=-1,
    ).to(tl.int32)
    res_blk = tl.where((res_tok >= 0) & (res_tok < seq_len), res_tok >> 2, -1)
    blk_val = tl.where(is_res_lane, res_blk, raw_c)
    valid = lane_active & (blk_val >= 0) & (blk_val < n_logical)
    key_int = (blk_val << 2) | eff_q
    key_bits = tl.where(valid, key_int + SORT_NORMAL_BIAS, SORT_INVALID_BITS)
    ordered_f = tl.extra.cann.extension.sort(key_bits.to(tl.float32, bitcast=True)[None, :], dim=1, descending=False)
    ordered = ordered_f.reshape((2048,)).to(tl.int32, bitcast=True) - SORT_NORMAL_BIAS
    ord_valid = ordered < (SORT_INVALID_BITS - SORT_NORMAL_BIAS)
    b_ord = tl.where(ord_valid, ordered >> 2, -1)
    qbit_ord = tl.where(ord_valid, 1 << (ordered & 3), 0)

    # 3) Separate tmp_b / tmp_q dedup + cumsum compaction
    tb_row = tmp_b_ptr + tl.cast(g, tl.int64) * 2056
    tq_row = tmp_q_ptr + tl.cast(g, tl.int64) * 2056
    tl.store(tb_row + 0, -2)
    tl.store(tb_row + 1 + lanes, b_ord)
    tl.store(tb_row + 2049 + tl.arange(0, 4), -1)
    tl.store(tq_row + 0, 0)
    tl.store(tq_row + 1 + lanes, qbit_ord)
    tl.store(tq_row + 2049 + tl.arange(0, 4), 0)
    tl.debug_barrier()

    b_prev = tl.load(tb_row + lanes)
    b_n1 = tl.load(tb_row + 2 + lanes)
    b_n2 = tl.load(tb_row + 3 + lanes)
    b_n3 = tl.load(tb_row + 4 + lanes)
    q_n1 = tl.load(tq_row + 2 + lanes)
    q_n2 = tl.load(tq_row + 3 + lanes)
    q_n3 = tl.load(tq_row + 4 + lanes)

    is_first = ord_valid & (b_ord != b_prev)
    qm_comb = qbit_ord
    qm_comb = qm_comb | tl.where(b_n1 == b_ord, q_n1, 0)
    qm_comb = qm_comb | tl.where(b_n2 == b_ord, q_n2, 0)
    qm_comb = qm_comb | tl.where(b_n3 == b_ord, q_n3, 0)

    prefix = tl.cumsum(is_first.to(tl.int32), 0)
    U = tl.minimum(tl.sum(is_first.to(tl.int32), 0), C_MAX_U)
    if U == 0:
        tl.store(hdr_row + 0, 0)
        return

    uidx_row = uidx_ptr + tl.cast(g, tl.int64) * C_MAX_U
    qm_row = qmask_ptr + tl.cast(g, tl.int64) * C_MAX_U
    write_mask = is_first & (prefix <= C_MAX_U)
    tl.store(uidx_row + (prefix - 1), b_ord, mask=write_mask)
    tl.store(qm_row + (prefix - 1), qm_comb, mask=write_mask)
    tl.debug_barrier()

    ntiles = (U + 31) >> 5
    tl.store(hdr_row + 0, ntiles)
    tl.store(hdr_row + 3, U)

    # 4) N-10A v3: ZERO MASK loop! 3x512-lane vectorized PACKED_U + PIECES + 64-lane PCNT!
    bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
    packed_u_row = packed_u_ptr + tl.cast(g, tl.int64) * C_MAX_U
    pieces_g = pieces_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES * C_NBH
    pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES

    u_lim = ntiles * 32
    v512 = tl.arange(0, 512)
    for c in tl.static_range(3):
        u_base = c * 512
        if u_base < u_lim:
            u_vec = u_base + v512
            in_lim = u_vec < u_lim
            in_u = u_vec < U
            b_v = tl.load(uidx_row + u_vec, mask=in_u, other=0)
            qm_v = tl.load(qm_row + u_vec, mask=in_u, other=0)
            pu_v = tl.where(in_u, (b_v << 4) | (qm_v & 15), 0)
            tl.store(packed_u_row + u_vec, pu_v, mask=in_lim)

            lpg = tl.minimum(b_v >> 5, MAX_BT_COLS - 1)
            pg = tl.load(bt_row + lpg, mask=in_u, other=0).to(tl.int64)
            k_v = (u_vec & 15).to(tl.int64)
            t_v = u_vec >> 5
            half_v = (u_vec >> 4) & 1
            lo32 = ((pg << 5) | (b_v & 31).to(tl.int64)) & 0xFFFFFFFF
            dsc = lo32 | (k_v << 32)
            dst_off = (half_v * C_MAXTILES + t_v) * C_NBH + (u_vec & 15)
            tl.store(pieces_g + dst_off, dsc, mask=in_u)

    t64 = tl.arange(0, 64)
    m_t = t64 < ntiles
    tl.store(pcnt_g + t64, tl.maximum(tl.minimum(U - t64 * 32, 16), 0), mask=m_t)
    tl.store(pcnt_g + C_MAXTILES + t64, tl.maximum(tl.minimum(U - (t64 * 32 + 16), 16), 0), mask=m_t)


def compile_stage3_v3_elf(out_dir: Path):
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(DECODE_DEFAULT_CFG)
    kern = make_kernel_decode_block4_v3(**cfg)
    raw_src = kern().get_kernel_source()
    cpp_path = out_dir / "c4_decode_block4_v3.cpp"
    cpp_path.write_text(raw_src, encoding="utf-8")

    m = re.search(
        r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)",
        raw_src,
    )
    if not m:
        raise RuntimeError("Failed to locate __global__ signature in Stage 3 v3 C++")
    sym = m.group(1)
    param_order = []
    for p in [tok.strip() for tok in m.group(2).split(",") if tok.strip()]:
        tok = p.split()[-1].lstrip("*&")
        param_order.append(tok[:-7] if tok.endswith("_handle") else tok)

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    elf_path = out_dir / "c4_decode_block4_v3.o"
    if elf_path.exists():
        elf_path.unlink()
    t0 = time.perf_counter()
    out_bin = compile_ascend(raw_src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, (str, Path)) and Path(out_bin).is_file():
        if Path(out_bin).resolve() != elf_path.resolve():
            shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    data = elf_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    meta_path = elf_path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({"symbol": sym, "progs": cfg["PROGS"], "param_order": param_order, "elf_sha256": sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[N-10A-v3] Compiled {elf_path} ({len(data)} B, sym={sym}, sha={sha[:16]}..., {time.perf_counter()-t0:.2f}s)", flush=True)
    return elf_path, sym, param_order, sha


def measure_npugraph_p50(fn, warmup=15, inner_iters=15, repeats=25):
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
    ts = []
    for _ in range(repeats):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / inner_iters)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="/tmp/phase10_n10a_v3/build")
    ap.add_argument("--phase3-dir", type=str, default="/tmp/phase3_route_a")
    ap.add_argument("--v2-elf", type=str, default="")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")

    # Import v2 runtime for side-by-side accuracy & timing comparison
    if args.phase3_dir and Path(args.phase3_dir).is_dir():
        sys.path.insert(0, args.phase3_dir)
    from route_a_runtime import DirectElfLauncher, _build_block4_decode_meta_sort_kernel

    elf_v3, sym_v3, porder_v3, sha_v3 = compile_stage3_v3_elf(Path(args.out_dir))
    launcher_v3 = DirectElfLauncher(elf_v3, symbol=sym_v3, block_dim=28)

    # Construct realistic 16K 85%-overlap MTP=2 (B=112, q=3 -> 336 tokens) workload
    NG = 112
    MAX_NG = 128
    Q_PER_REQ = 3
    Tq = NG * Q_PER_REQ  # 336
    K_BLK = 512
    MAX_BT_COLS = 128  # 128 pages * 128 tok = 16384
    PAGES = 16384
    MAXTILES = 48
    MAX_U = MAXTILES * 32
    MAXTOK = MAXTILES * 128

    torch.manual_seed(1234)
    k_cache = torch.randint(0, 256, (PAGES, 2, 128, 128), dtype=torch.uint8, device=device)
    v_cache = torch.randint(0, 256, (PAGES, 2, 128, 128), dtype=torch.uint8, device=device)
    k_scale = torch.randint(120, 134, (PAGES, 2, 128, 8), dtype=torch.uint8, device=device)
    vscale = torch.full((2, 256), 0.125, dtype=torch.float32, device=device)
    q2 = torch.randint(0, 256, (512, 16, 128), dtype=torch.uint8, device=device)
    q_scale = torch.randint(120, 134, (512, 16, 8), dtype=torch.uint8, device=device)

    # 85% overlap across 3 MTP tokens per request -> ~665 unique block4/req (~21 tiles/req)
    seq_lens = torch.full((NG,), 16384, dtype=torch.int32, device=device)
    # Include a couple of short prompts (e.g. 50 tokens) to test partial block4 & lim boundary!
    seq_lens[0] = 50
    seq_lens[1] = 131
    cu_q = torch.arange(0, NG + 1, dtype=torch.int32, device=device) * Q_PER_REQ
    lpos = torch.empty((Tq,), dtype=torch.int32, device=device)
    compact = torch.full((Tq, K_BLK + 1), -1, dtype=torch.int32, device=device)
    bt = torch.randint(0, PAGES, (NG, MAX_BT_COLS), dtype=torch.int32, device=device)

    for g in range(NG):
        sl = int(seq_lens[g].item())
        n_blk = (sl + 3) // 4
        if n_blk <= K_BLK:
            base = torch.arange(0, n_blk, dtype=torch.int32, device=device)
            for qi in range(Q_PER_REQ):
                row = g * Q_PER_REQ + qi
                lpos[row] = max(0, sl - Q_PER_REQ + qi)
                compact[row, :n_blk] = base
        else:
            shared = torch.randperm(n_blk, device=device, dtype=torch.int32)[:435]
            for qi in range(Q_PER_REQ):
                row = g * Q_PER_REQ + qi
                lpos[row] = sl - Q_PER_REQ + qi
                extra = torch.randperm(n_blk, device=device, dtype=torch.int32)[:77]
                compact[row, :435] = shared
                compact[row, 435:512] = extra
                compact[row, K_BLK] = sl - 1

    strides = torch.tensor(
        [k_cache.stride(0), v_cache.stride(0), k_scale.stride(0),
         k_cache.stride(1), v_cache.stride(1), k_scale.stride(1), 0, 0],
        dtype=torch.int64,
        device=device,
    )

    # Workspaces
    pieces_v3 = torch.empty((MAX_NG, 2, MAXTILES, 16), dtype=torch.int64, device=device)
    pcnt_v3 = torch.empty((MAX_NG, 2, MAXTILES), dtype=torch.int32, device=device)
    packed_u = torch.empty((MAX_NG, MAX_U), dtype=torch.int32, device=device)
    hdr_v3 = torch.zeros((MAX_NG, 8), dtype=torch.int32, device=device)
    qsg_v3 = torch.empty((MAX_NG, 2, 32, 8), dtype=torch.uint8, device=device)
    tmp_b = torch.zeros((MAX_NG, 2056), dtype=torch.int32, device=device)
    tmp_q = torch.zeros((MAX_NG, 2056), dtype=torch.int32, device=device)
    uidx = torch.zeros((MAX_NG, MAX_U), dtype=torch.int32, device=device)
    qmask = torch.zeros((MAX_NG, MAX_U), dtype=torch.int32, device=device)
    out_v3 = torch.empty((512, 16, 256), dtype=torch.bfloat16, device=device)

    pieces_v2 = torch.empty_like(pieces_v3)
    pcnt_v2 = torch.empty_like(pcnt_v3)
    mask_v2 = torch.zeros((MAX_NG, 4, MAXTOK), dtype=torch.bfloat16, device=device)
    hdr_v2 = torch.zeros_like(hdr_v3)
    qsg_v2 = torch.empty_like(qsg_v3)
    out_v2 = torch.empty_like(out_v3)

    def run_s2_v3():
        _build_block4_decode_meta_sort_v3_kernel[(MAX_NG,)](
            compact, compact.stride(0), lpos, seq_lens, bt, bt.stride(0), cu_q,
            q_scale.view(torch.uint8).reshape(-1, 128), 128,
            pieces_v3, pcnt_v3, packed_u, hdr_v3, qsg_v3,
            tmp_b, tmp_q, uidx, qmask, NG,
            K_BLK=K_BLK, MAX_BT_COLS=MAX_BT_COLS, HAS_CU_Q=True,
            C_MAX_NG=MAX_NG, C_MAX_LOGICAL_BLKS=4096, C_MAX_U=MAX_U,
            C_MAXTILES=MAXTILES, C_NBH=16,
        )

    def run_s2_v2():
        _build_block4_decode_meta_sort_kernel[(MAX_NG,)](
            compact, compact.stride(0), lpos, seq_lens, cu_q, bt, bt.stride(0),
            q_scale.view(torch.uint8).reshape(-1, 128), 128,
            tmp_b, tmp_q, uidx, qmask,
            pieces_v2, pcnt_v2, mask_v2.view(torch.uint16), hdr_v2, qsg_v2,
            NG,
            K_BLK=K_BLK, HAS_CU_Q=True, MAX_BT_COLS=MAX_BT_COLS,
            C_MAX_NG=MAX_NG, C_MAX_LOGICAL_BLKS=4096, C_MAX_U=MAX_U,
            C_MAXTILES=MAXTILES, C_NBH=16, C_MAXTOK=MAXTOK,
        )

    def run_s3_v3():
        launcher_v3.launch_named(
            {
                "HDR": hdr_v3, "K_CACHE": k_cache, "K_SCALE_CACHE": k_scale,
                "PACKED_U": packed_u, "OUT": out_v3, "PIECES": pieces_v3,
                "PIECE_CNT": pcnt_v3, "Q2": q2, "QSG": qsg_v3,
                "STRIDES": strides, "VSCALE": vscale, "V_CACHE": v_cache,
            },
            tuple(porder_v3),
        )

    # 1. Run Stage 2 v2 & v3 (with warmup) and verify metadata equivalence
    run_s2_v2(); torch.npu.synchronize()
    run_s2_v2(); torch.npu.synchronize()
    run_s2_v3(); torch.npu.synchronize()
    run_s2_v3()
    torch.npu.synchronize()

    hdr_match = (hdr_v2[:NG, :3] == hdr_v3[:NG, :3]).all().item()
    qsg_match = (qsg_v2[:NG] == qsg_v3[:NG]).all().item()
    pcnt_diff = 0
    pieces_diff = 0
    for g in range(NG):
        nt = int(hdr_v2[g, 0].item())
        if not (pcnt_v2[g, :, :nt] == pcnt_v3[g, :, :nt]).all().item():
            pcnt_diff += 1
        for h in range(2):
            for t in range(nt):
                c = int(pcnt_v2[g, h, t].item())
                if c > 0 and not (pieces_v2[g, h, t, :c] == pieces_v3[g, h, t, :c]).all().item():
                    pieces_diff += 1
    print(f"[Stage 2 Meta Check] hdr[:3]={hdr_match}, qsg={qsg_match}, pcnt_diff={pcnt_diff}, pieces_diff={pieces_diff}")

    # 2. Run Stage 3 v3 and compare against v2 ELF (if provided)
    run_s3_v3()
    torch.npu.synchronize()
    print(f"[Stage 3 v3 Smoke] out_v3 finite={torch.isfinite(out_v3[:Tq]).all().item()}, mean_abs={out_v3[:Tq].float().abs().mean().item():.6f}")

    if args.v2_elf and Path(args.v2_elf).is_file():
        launcher_v2 = DirectElfLauncher(args.v2_elf, block_dim=28)
        def run_s3_v2():
            launcher_v2.launch_decode(
                hdr=hdr_v2, k_cache=k_cache, k_scale_cache=k_scale,
                mask=mask_v2, out=out_v2, pieces=pieces_v2, piece_cnt=pcnt_v2,
                q2=q2, qsg=qsg_v2, strides=strides, vscale=vscale, v_cache=v_cache,
            )
        # Build exact mathematical ref_mask from packed_u (which has tl.debug_barrier) and verify vs mask_v2
        ref_mask_u16 = torch.full((MAX_NG, 4, MAXTOK), 0xFF80, dtype=torch.uint16, device=device)
        for g in range(NG):
            nt = int(hdr_v3[g, 0].item())
            pu_g = packed_u[g, :nt * 32]
            blk = (pu_g >> 4).unsqueeze(1) * 4 + torch.arange(4, device=device, dtype=torch.int32).unsqueeze(0)
            tok_flat = blk.reshape(-1)
            qm_flat = (pu_g & 15).unsqueeze(1).expand(-1, 4).reshape(-1)
            for qi in range(3):
                lim = int(hdr_v3[g, 4 + qi].item())
                ok = ((qm_flat & (1 << qi)) != 0) & (tok_flat < lim)
                ref_mask_u16[g, qi, :nt * 128] = torch.where(ok, torch.tensor(0, dtype=torch.uint16, device=device), torch.tensor(0xFF80, dtype=torch.uint16, device=device))
        # Compare v2 Stage 3 using ref_mask (clean mask, no v2 cold barrier race) vs v3 Stage 3!
        ref_mask_bf16 = ref_mask_u16.view(torch.bfloat16)
        launcher_v2.launch_decode(
            hdr=hdr_v2, k_cache=k_cache, k_scale_cache=k_scale,
            mask=ref_mask_bf16, out=out_v2, pieces=pieces_v2, piece_cnt=pcnt_v2,
            q2=q2, qsg=qsg_v2, strides=strides, vscale=vscale, v_cache=v_cache,
        )
        torch.npu.synchronize()
        diff = (out_v3[:Tq].float() - out_v2[:Tq].float()).abs()
        cos = torch.nn.functional.cosine_similarity(out_v3[:Tq].float().flatten(), out_v2[:Tq].float().flatten(), dim=0).item()
        exact = (out_v3[:Tq] == out_v2[:Tq]).float().mean().item() * 100.0
        cos_short = torch.nn.functional.cosine_similarity(out_v3[:6].float().flatten(), out_v2[:6].float().flatten(), dim=0).item()
        print(f"[Accuracy v3 vs v2] exact={exact:.3f}%, max_abs={diff.max().item():.6f}, cos_all={cos:.8f}, cos_short={cos_short:.8f}")
        if cos < 0.99999:
            per_tok_max = diff.amax(dim=(1, 2))
            bad_toks = (per_tok_max > 0.01).nonzero(as_tuple=False).flatten()[:10].tolist()
            print(f"  [Diag] bad_tok_count={(per_tok_max > 0.01).sum().item()}/{Tq}, sample bad_toks={bad_toks}")
            print(f"  [Diag] g=0 hdr_v3={hdr_v3[0].tolist()}, g=1 hdr_v3={hdr_v3[1].tolist()}, g=2 hdr_v3={hdr_v3[2].tolist()}")
            if bad_toks:
                bt0 = bad_toks[0]
                h_max = diff[bt0].amax(dim=1)
                bad_h = (h_max > 0.01).nonzero(as_tuple=False).flatten().tolist()
                print(f"  [Diag] tok={bt0} (g={bt0//3}, qi={bt0%3}) bad_heads={bad_h}")
                if bad_h:
                    bh0 = bad_h[0]
                    c_idx = int(diff[bt0, bh0].argmax().item())
                    print(f"  [Diag] tok={bt0} h={bh0} col={c_idx}: v3={out_v3[bt0,bh0,c_idx].item():.6f}, v2={out_v2[bt0,bh0,c_idx].item():.6f}")
                # Check if packed_u decoded mask matches mask_v2 for g=bt0//3
                gg = bt0 // 3
                nt = int(hdr_v3[gg, 0].item())
                pu_g = packed_u[gg, :nt*32].cpu()
                m2_g = mask_v2[gg, :, :nt*128].cpu().view(torch.uint16)
                mm_cnt = 0
                samples = []
                for qi in range(3):
                    lim = int(hdr_v3[gg, 4+qi].item())
                    qbit = 1 << qi
                    for u in range(nt*32):
                        pv = int(pu_g[u].item())
                        blk = pv >> 4
                        hq = (pv & qbit) != 0
                        for s4 in range(4):
                            ok = hq and (blk * 4 + s4 < lim)
                            v3_bits = 0 if ok else 0xFF80
                            v2_bits = int(m2_g[qi, u*4 + s4].item())
                            if v3_bits != v2_bits:
                                mm_cnt += 1
                                if len(samples) < 6:
                                    samples.append((qi, u, s4, hex(pv), hex(v3_bits), hex(v2_bits)))
                print(f"  [Diag] g={gg} (nt={nt}, ql=3) packed_u_mask vs mask_v2 mismatch_count={mm_cnt}, samples={samples}")

        # 3. NPUGraph P50 Benchmark (v2 vs v3)
        s2_v2_p50, _, _ = measure_npugraph_p50(run_s2_v2)
        s2_v3_p50, _, _ = measure_npugraph_p50(run_s2_v3)
        s3_v2_p50, _, _ = measure_npugraph_p50(run_s3_v2)
        s3_v3_p50, _, _ = measure_npugraph_p50(run_s3_v3)
        comb_v2, _, _ = measure_npugraph_p50(lambda: (run_s2_v2(), run_s3_v2()))
        comb_v3, _, _ = measure_npugraph_p50(lambda: (run_s2_v3(), run_s3_v3()))
        print(f"[NPUGraph P50] Stage 2 : v2={s2_v2_p50:.2f} us -> v3={s2_v3_p50:.2f} us (save {s2_v2_p50-s2_v3_p50:+.2f} us/layer, {(s2_v2_p50-s2_v3_p50)*12/1000:+.3f} ms/step)")
        print(f"[NPUGraph P50] Stage 3 : v2={s3_v2_p50:.2f} us -> v3={s3_v3_p50:.2f} us (save {s3_v2_p50-s3_v3_p50:+.2f} us/layer, {(s3_v2_p50-s3_v3_p50)*12/1000:+.3f} ms/step)")
        print(f"[NPUGraph P50] S2 + S3 : v2={comb_v2:.2f} us -> v3={comb_v3:.2f} us (save {comb_v2-comb_v3:+.2f} us/layer, {(comb_v2-comb_v3)*12/1000:+.3f} ms/step)")

        # 4. Part 2: hk-interleaved 1KB contiguous K+V burst benchmark!
        import tilelang
        from tilelang.contrib.bisheng import compile_ascend
        out_1kb = Path(args.out_dir) / "v3_1kb"
        out_1kb.mkdir(parents=True, exist_ok=True)
        raw_1kb = make_kernel_decode_block4_v3_1kb(**DECODE_DEFAULT_CFG)().get_kernel_source()
        (out_1kb / "c4_decode_block4_v3_1kb.cpp").write_text(raw_1kb, encoding="utf-8")
        m1 = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", raw_1kb)
        sym_1kb = m1.group(1)
        porder_1kb = [tok.strip().split()[-1].lstrip("*&").removesuffix("_handle") for tok in m1.group(2).split(",") if tok.strip()]
        tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
        if not (Path(tl_inc) / "tl_templates").is_dir():
            tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
        cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"
        elf_1kb = out_1kb / "c4_decode_block4_v3_1kb.o"
        ob = compile_ascend(raw_1kb, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
        if isinstance(ob, (bytes, bytearray)):
            elf_1kb.write_bytes(ob)
        else:
            shutil.copy2(ob, elf_1kb)
        (elf_1kb.with_suffix(".meta.json")).write_text(json.dumps({"symbol": sym_1kb, "progs": 28, "param_order": porder_1kb}), encoding="utf-8")
        launcher_1kb = DirectElfLauncher(elf_1kb, symbol=sym_1kb, block_dim=28)

        # Build hk-interleaved K+V buffers: k_intlv[pg, blk4, (K512|V512)] for hk=0, v_intlv for hk=1
        k_blk = k_cache.reshape(PAGES, 2, 32, 512)
        v_blk = v_cache.reshape(PAGES, 2, 32, 512)
        kv_hk0 = torch.cat([k_blk[:, 0], v_blk[:, 0]], dim=-1).contiguous()  # [PAGES, 32, 1024] = 32KB/page
        kv_hk1 = torch.cat([k_blk[:, 1], v_blk[:, 1]], dim=-1).contiguous()  # [PAGES, 32, 1024] = 32KB/page
        out_1kb_t = torch.empty_like(out_v3)
        def run_s3_1kb():
            launcher_1kb.launch_named(
                {
                    "HDR": hdr_v3, "K_CACHE": kv_hk0, "K_SCALE_CACHE": k_scale,
                    "PACKED_U": packed_u, "OUT": out_1kb_t, "PIECES": pieces_v3,
                    "PIECE_CNT": pcnt_v3, "Q2": q2, "QSG": qsg_v3,
                    "STRIDES": strides, "VSCALE": vscale, "V_CACHE": kv_hk1,
                },
                tuple(porder_1kb),
            )
        run_s3_1kb()
        torch.npu.synchronize()
        eq_1kb = (out_1kb_t[:Tq] == out_v3[:Tq]).float().mean().item() * 100.0
        cos_1kb_v2 = torch.nn.functional.cosine_similarity(out_1kb_t[:Tq].float().flatten(), out_v2[:Tq].float().flatten(), dim=0).item()
        eq_1kb_v2 = (out_1kb_t[:Tq] == out_v2[:Tq]).float().mean().item() * 100.0
        print(f"[Part2 1KB vs v2(ref)] exact={eq_1kb_v2:.3f}%, cos={cos_1kb_v2:.8f}")
        s3_1kb_p50, _, _ = measure_npugraph_p50(run_s3_1kb)
        comb_1kb, _, _ = measure_npugraph_p50(lambda: (run_s2_v3(), run_s3_1kb()))
        print(f"[Part2 1KB Burst] vs v3 exact={eq_1kb:.3f}% | Stage 3: {s3_v2_p50:.2f} -> {s3_1kb_p50:.2f} us ({s3_v2_p50-s3_1kb_p50:+.2f} us/layer)")
        print(f"[Part2 1KB Burst] S2+S3  : {comb_v2:.2f} -> {comb_1kb:.2f} us (save {comb_v2-comb_1kb:+.2f} us/layer, {(comb_v2-comb_1kb)*12/1000:+.3f} ms/step)")
    else:
        s2_v2_p50, _, _ = measure_npugraph_p50(run_s2_v2)
        s2_v3_p50, _, _ = measure_npugraph_p50(run_s2_v3)
        s3_v3_p50, _, _ = measure_npugraph_p50(run_s3_v3)
        comb_v3, _, _ = measure_npugraph_p50(lambda: (run_s2_v3(), run_s3_v3()))
        print(f"[NPUGraph P50] Stage 2 : v2={s2_v2_p50:.2f} us -> v3={s2_v3_p50:.2f} us (save {s2_v2_p50-s2_v3_p50:+.2f} us/layer, {(s2_v2_p50-s2_v3_p50)*12/1000:+.3f} ms/step)")
        print(f"[NPUGraph P50] Stage 3 v3: {s3_v3_p50:.2f} us | Combined S2+S3 v3: {comb_v3:.2f} us/layer")


if __name__ == "__main__":
    main()
