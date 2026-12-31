#!/usr/bin/env python3
"""Gate 1 bit-exact accuracy & 4-way NPUGraph P50 benchmark for Stage 2 Triton sort v2 (zero-spill fused)."""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

THIS_DIR = Path(__file__).resolve().parent
for cand in [
    THIS_DIR,
    THIS_DIR.parent / "phase3_route_a_block4_elf",
    Path("/tmp/phase10_n10c_stage2_elf"),
    Path("/tmp/phase3_route_a_block4_elf"),
]:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from route_a_runtime import (
    MAX_LOGICAL_BLKS,
    MAX_NG,
    MAX_U,
    MAXTILES,
    MAXTOK,
    NBH,
    _build_block4_decode_meta_sort_kernel,
)


@triton.jit
def _stage2_sort_v2a_kernel(
    compact_ptr,
    compact_stride_r,
    logical_pos_ptr,
    seq_lens_ptr,
    cu_q_ptr,
    block_table_ptr,
    bt_stride_r,
    q_scale_ptr,
    qs_stride_t,
    tmp_b_ptr,
    tmp_q_ptr,
    uidx_ptr,
    qmask_ptr,
    pieces_ptr,
    pcnt_ptr,
    mask_ptr,
    hdr_ptr,
    qsg_ptr,
    num_reqs,
    K_BLK: tl.constexpr,
    HAS_CU_Q: tl.constexpr,
    MAX_BT_COLS: tl.constexpr,
    C_MAX_NG: tl.constexpr,
    C_MAX_LOGICAL_BLKS: tl.constexpr,
    C_MAX_U: tl.constexpr,
    C_MAXTILES: tl.constexpr,
    C_NBH: tl.constexpr,
    C_MAXTOK: tl.constexpr,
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

    n_logical = tl.minimum((seq_len + 3) >> 2, C_MAX_LOGICAL_BLKS)

    # 1) QSG pack with e8m0 - 4
    off64 = tl.arange(0, 64)
    for t in range(4):
        t_c = tl.minimum(t, ql - 1)
        qt = qs + t_c
        src_base = q_scale_ptr + tl.cast(qt, tl.int64) * qs_stride_t
        v0 = tl.maximum(tl.load(src_base + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        v1 = tl.maximum(tl.load(src_base + 64 + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 0) * 32 + t * 8) * 8 + off64, v0)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 1) * 32 + t * 8) * 8 + off64, v1)

    # 2) PIPE_V hardware sort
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

    # 3) Dedup + compaction (skip b_n3/q_n3 when ql <= 3!)
    tb_row = tmp_b_ptr + tl.cast(g, tl.int64) * 2056
    tq_row = tmp_q_ptr + tl.cast(g, tl.int64) * 2056
    tl.store(tb_row + 0, -2)
    tl.store(tb_row + 1 + lanes, b_ord)
    tl.store(tb_row + 2049 + tl.arange(0, 4), -1)
    tl.store(tq_row + 0, 0)
    tl.store(tq_row + 1 + lanes, qbit_ord)
    tl.store(tq_row + 2049 + tl.arange(0, 4), 0)

    b_prev = tl.load(tb_row + lanes)
    b_n1 = tl.load(tb_row + 2 + lanes)
    b_n2 = tl.load(tb_row + 3 + lanes)
    q_n1 = tl.load(tq_row + 2 + lanes)
    q_n2 = tl.load(tq_row + 3 + lanes)

    is_first = ord_valid & (b_ord != b_prev)
    qm_comb = qbit_ord
    qm_comb = qm_comb | tl.where(b_n1 == b_ord, q_n1, 0)
    qm_comb = qm_comb | tl.where(b_n2 == b_ord, q_n2, 0)
    if ql > 3:
        b_n3 = tl.load(tb_row + 4 + lanes)
        q_n3 = tl.load(tq_row + 4 + lanes)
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

    ntiles = (U + 31) >> 5
    tl.store(hdr_row + 0, ntiles)

    # 4) Fused single-pass tile loop: 1x load uidx/qm -> emit MASK for all qi + PIECES for both halves!
    bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
    mask_g = mask_ptr + tl.cast(g, tl.int64) * 4 * C_MAXTOK
    pieces_g = pieces_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES * C_NBH
    pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES

    lim0 = tl.minimum(tl.load(logical_pos_ptr + qs + 0).to(tl.int32) + 1, seq_len)
    lim1 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(1, ql - 1)).to(tl.int32) + 1, seq_len)
    lim2 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(2, ql - 1)).to(tl.int32) + 1, seq_len)
    lim3 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(3, ql - 1)).to(tl.int32) + 1, seq_len)

    u32 = tl.arange(0, 32)
    sub4 = tl.arange(0, 4)
    k16 = tl.arange(0, 16)
    for t in range(ntiles):
        t_base = t * 32
        u_off = t_base + u32
        in_u = u_off < U
        b_t = tl.load(uidx_row + u_off, mask=in_u, other=0)
        qm_t = tl.load(qm_row + u_off, mask=in_u, other=0)
        tok = (b_t[:, None] << 2) + sub4[None, :]
        m_off = t * 128 + u32[:, None] * 4 + sub4[None, :]

        m0 = tl.where(in_u[:, None] & ((qm_t[:, None] & 1) != 0) & (tok < lim0), 0, 0xFF80).to(tl.uint16)
        tl.store(mask_g + m_off, m0)
        if ql >= 2:
            m1 = tl.where(in_u[:, None] & ((qm_t[:, None] & 2) != 0) & (tok < lim1), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + C_MAXTOK + m_off, m1)
        if ql >= 3:
            m2 = tl.where(in_u[:, None] & ((qm_t[:, None] & 4) != 0) & (tok < lim2), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + 2 * C_MAXTOK + m_off, m2)
        if ql >= 4:
            m3 = tl.where(in_u[:, None] & ((qm_t[:, None] & 8) != 0) & (tok < lim3), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + 3 * C_MAXTOK + m_off, m3)

        # PIECES from already-loaded b_t (zero extra uidx HBM load!)
        lpg = tl.minimum(b_t >> 5, MAX_BT_COLS - 1)
        pg = tl.load(bt_row + lpg, mask=in_u, other=0).to(tl.int64)
        lo32 = ((pg << 5) | (b_t & 31).to(tl.int64)) & 0xFFFFFFFF
        k_in_h = (u32 & 15).to(tl.int64)
        dsc = lo32 | (k_in_h << 32)

        h0_cnt = tl.maximum(tl.minimum(U - t_base, 16), 0)
        h1_cnt = tl.maximum(tl.minimum(U - (t_base + 16), 16), 0)
        tl.store(pcnt_g + t, h0_cnt)
        tl.store(pcnt_g + C_MAXTILES + t, h1_cnt)

        # Store 32 descriptors split into half 0 and half 1
        half_idx = u32 >> 4
        p_off = (half_idx * C_MAXTILES + t) * C_NBH + (u32 & 15)
        tl.store(pieces_g + p_off, dsc, mask=in_u)


@triton.jit
def _stage2_sort_v2b_kernel(
    compact_ptr,
    compact_stride_r,
    logical_pos_ptr,
    seq_lens_ptr,
    cu_q_ptr,
    block_table_ptr,
    bt_stride_r,
    q_scale_ptr,
    qs_stride_t,
    tmp_b_ptr,
    tmp_q_ptr,
    uidx_ptr,
    qmask_ptr,
    pieces_ptr,
    pcnt_ptr,
    mask_ptr,
    hdr_ptr,
    qsg_ptr,
    num_reqs,
    K_BLK: tl.constexpr,
    HAS_CU_Q: tl.constexpr,
    MAX_BT_COLS: tl.constexpr,
    C_MAX_NG: tl.constexpr,
    C_MAX_LOGICAL_BLKS: tl.constexpr,
    C_MAX_U: tl.constexpr,
    C_MAXTILES: tl.constexpr,
    C_NBH: tl.constexpr,
    C_MAXTOK: tl.constexpr,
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

    n_logical = tl.minimum((seq_len + 3) >> 2, C_MAX_LOGICAL_BLKS)

    off64 = tl.arange(0, 64)
    for t in range(4):
        t_c = tl.minimum(t, ql - 1)
        qt = qs + t_c
        src_base = q_scale_ptr + tl.cast(qt, tl.int64) * qs_stride_t
        v0 = tl.maximum(tl.load(src_base + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        v1 = tl.maximum(tl.load(src_base + 64 + off64).to(tl.int32) - 4, 0).to(tl.uint8)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 0) * 32 + t * 8) * 8 + off64, v0)
        tl.store(qsg_ptr + ((tl.cast(g, tl.int64) * 2 + 1) * 32 + t * 8) * 8 + off64, v1)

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

    tb_row = tmp_b_ptr + tl.cast(g, tl.int64) * 2056
    tq_row = tmp_q_ptr + tl.cast(g, tl.int64) * 2056
    tl.store(tb_row + 0, -2)
    tl.store(tb_row + 1 + lanes, b_ord)
    tl.store(tb_row + 2049 + tl.arange(0, 4), -1)
    tl.store(tq_row + 0, 0)
    tl.store(tq_row + 1 + lanes, qbit_ord)
    tl.store(tq_row + 2049 + tl.arange(0, 4), 0)

    b_prev = tl.load(tb_row + lanes)
    b_n1 = tl.load(tb_row + 2 + lanes)
    b_n2 = tl.load(tb_row + 3 + lanes)
    q_n1 = tl.load(tq_row + 2 + lanes)
    q_n2 = tl.load(tq_row + 3 + lanes)

    is_first = ord_valid & (b_ord != b_prev)
    qm_comb = qbit_ord
    qm_comb = qm_comb | tl.where(b_n1 == b_ord, q_n1, 0)
    qm_comb = qm_comb | tl.where(b_n2 == b_ord, q_n2, 0)
    if ql > 3:
        b_n3 = tl.load(tb_row + 4 + lanes)
        q_n3 = tl.load(tq_row + 4 + lanes)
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

    ntiles = (U + 31) >> 5
    tl.store(hdr_row + 0, ntiles)

    bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
    mask_g = mask_ptr + tl.cast(g, tl.int64) * 4 * C_MAXTOK
    pieces_g = pieces_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES * C_NBH
    pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES

    lim0 = tl.minimum(tl.load(logical_pos_ptr + qs + 0).to(tl.int32) + 1, seq_len)
    lim1 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(1, ql - 1)).to(tl.int32) + 1, seq_len)
    lim2 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(2, ql - 1)).to(tl.int32) + 1, seq_len)
    lim3 = tl.minimum(tl.load(logical_pos_ptr + qs + tl.minimum(3, ql - 1)).to(tl.int32) + 1, seq_len)

    # 64-lane (2 tiles/iter): halves loop iterations with tiny UB footprint
    u64 = tl.arange(0, 64)
    sub4 = tl.arange(0, 4)
    n2 = (ntiles + 1) >> 1
    for t2 in range(n2):
        t0 = t2 * 2
        t_base = t0 * 32
        u_off = t_base + u64
        in_u = u_off < U
        b_t = tl.load(uidx_row + u_off, mask=in_u, other=0)
        qm_t = tl.load(qm_row + u_off, mask=in_u, other=0)
        tok = (b_t[:, None] << 2) + sub4[None, :]
        m_off = t0 * 128 + u64[:, None] * 4 + sub4[None, :]
        m_in = m_off < (ntiles * 128)

        m0 = tl.where(in_u[:, None] & ((qm_t[:, None] & 1) != 0) & (tok < lim0), 0, 0xFF80).to(tl.uint16)
        tl.store(mask_g + m_off, m0, mask=m_in)
        if ql >= 2:
            m1 = tl.where(in_u[:, None] & ((qm_t[:, None] & 2) != 0) & (tok < lim1), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + C_MAXTOK + m_off, m1, mask=m_in)
        if ql >= 3:
            m2 = tl.where(in_u[:, None] & ((qm_t[:, None] & 4) != 0) & (tok < lim2), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + 2 * C_MAXTOK + m_off, m2, mask=m_in)
        if ql >= 4:
            m3 = tl.where(in_u[:, None] & ((qm_t[:, None] & 8) != 0) & (tok < lim3), 0, 0xFF80).to(tl.uint16)
            tl.store(mask_g + 3 * C_MAXTOK + m_off, m3, mask=m_in)

        lpg = tl.minimum(b_t >> 5, MAX_BT_COLS - 1)
        pg = tl.load(bt_row + lpg, mask=in_u, other=0).to(tl.int64)
        lo32 = ((pg << 5) | (b_t & 31).to(tl.int64)) & 0xFFFFFFFF
        k_in_h = (u64 & 15).to(tl.int64)
        dsc = lo32 | (k_in_h << 32)

        tile_idx = t0 + (u64 >> 5)
        half_idx = (u64 >> 4) & 1
        p_off = (half_idx * C_MAXTILES + tile_idx) * C_NBH + (u64 & 15)
        tl.store(pieces_g + p_off, dsc, mask=in_u)

        tl.store(pcnt_g + t0, tl.maximum(tl.minimum(U - t_base, 16), 0))
        tl.store(pcnt_g + C_MAXTILES + t0, tl.maximum(tl.minimum(U - (t_base + 16), 16), 0))
        if t0 + 1 < ntiles:
            tl.store(pcnt_g + (t0 + 1), tl.maximum(tl.minimum(U - (t_base + 32), 16), 0))
            tl.store(pcnt_g + C_MAXTILES + (t0 + 1), tl.maximum(tl.minimum(U - (t_base + 48), 16), 0))


def _bench_graph_us(fn, warmup: int = 10, iters: int = 80, inner: int = 20) -> float:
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
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--ql", type=int, default=3)
    ap.add_argument("--k-blk", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=16384)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, QL, K_BLK, SEQ_LEN = args.batch, args.ql, args.k_blk, args.seq_len
    TQ = B * QL
    MAX_BT_COLS = 160

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    n_log = SEQ_LEN // 4
    base_idx = torch.randint(0, n_log - 4, (B, K_BLK), device=device, dtype=torch.int32, generator=gen)
    compact = torch.full((TQ, K_BLK + 3), -1, device=device, dtype=torch.int32)
    for g_i in range(B):
        for qi in range(QL):
            row = g_i * QL + qi
            if qi == 0:
                compact[row, :K_BLK] = base_idx[g_i]
            else:
                keep = torch.rand((K_BLK,), device=device, generator=gen) < 0.7
                alt = torch.randint(0, n_log - 4, (K_BLK,), device=device, dtype=torch.int32, generator=gen)
                compact[row, :K_BLK] = torch.where(keep, base_idx[g_i], alt)
            compact[row, K_BLK] = SEQ_LEN - QL + qi

    seq_lens = torch.full((B,), SEQ_LEN, device=device, dtype=torch.int32)
    cu_q = torch.arange(0, TQ + 1, QL, device=device, dtype=torch.int64)
    lpos = torch.empty((TQ,), device=device, dtype=torch.int32)
    for g_i in range(B):
        for qi in range(QL):
            lpos[g_i * QL + qi] = SEQ_LEN - QL + qi
    bt = torch.randint(1, 4000, (B, MAX_BT_COLS), device=device, dtype=torch.int32, generator=gen)
    q_scale = torch.randint(0, 256, (TQ, 16, 8), device=device, dtype=torch.uint8, generator=gen)

    def _alloc():
        return {
            "tmp_b": torch.zeros((MAX_NG, 2056), device=device, dtype=torch.int32),
            "tmp_q": torch.zeros((MAX_NG, 2056), device=device, dtype=torch.int32),
            "uidx": torch.zeros((MAX_NG, MAX_U), device=device, dtype=torch.int32),
            "qmask": torch.zeros((MAX_NG, MAX_U), device=device, dtype=torch.int32),
            "pieces": torch.zeros((MAX_NG, 2, MAXTILES, NBH), device=device, dtype=torch.int64),
            "pcnt": torch.zeros((MAX_NG, 2, MAXTILES), device=device, dtype=torch.int32),
            "mask": torch.zeros((MAX_NG, 4, MAXTOK), device=device, dtype=torch.uint16),
            "hdr": torch.zeros((MAX_NG, 8), device=device, dtype=torch.int32),
            "qsg": torch.zeros((MAX_NG, 2, 32, 8), device=device, dtype=torch.uint8),
        }

    def _launch(kern, ws, grid_n):
        kern[(grid_n,)](
            compact, compact.stride(0), lpos, seq_lens, cu_q, bt, bt.stride(0),
            q_scale, q_scale.stride(0),
            ws["tmp_b"], ws["tmp_q"], ws["uidx"], ws["qmask"],
            ws["pieces"], ws["pcnt"], ws["mask"], ws["hdr"], ws["qsg"],
            B, K_BLK=K_BLK, HAS_CU_Q=True, MAX_BT_COLS=MAX_BT_COLS,
            C_MAX_NG=MAX_NG, C_MAX_LOGICAL_BLKS=MAX_LOGICAL_BLKS,
            C_MAX_U=MAX_U, C_MAXTILES=MAXTILES, C_NBH=NBH, C_MAXTOK=MAXTOK,
        )

    ws_ref = _alloc()
    _launch(_build_block4_decode_meta_sort_kernel, ws_ref, MAX_NG)
    torch.npu.synchronize()

    variants = [
        ("v2a_u32_g128", _stage2_sort_v2a_kernel, MAX_NG),
        ("v2b_u64_g128", _stage2_sort_v2b_kernel, MAX_NG),
        ("v2b_u64_g112", _stage2_sort_v2b_kernel, B),
    ]
    print("=== Gate 1 Bit-Exact Accuracy (Stage 2 Triton v2 vs Baseline) ===", flush=True)
    ws_map = {}
    for name, kern, gn in variants:
        ws = _alloc()
        _launch(kern, ws, gn)
        torch.npu.synchronize()
        ws_map[name] = (kern, ws, gn)
        hdr_eq = bool(torch.equal(ws_ref["hdr"][:B, :3].cpu(), ws["hdr"][:B, :3].cpu()))
        qsg_eq = bool(torch.equal(ws_ref["qsg"][:B].cpu(), ws["qsg"][:B].cpu()))
        m_mis = 0
        p_mis = 0
        pc_mis = 0
        for g_i in range(B):
            nt = int(ws_ref["hdr"][g_i, 0].item())
            m_mis += int((ws_ref["mask"][g_i, :QL, : nt * 128] != ws["mask"][g_i, :QL, : nt * 128]).sum().item())
            pc_mis += int((ws_ref["pcnt"][g_i, :, :nt] != ws["pcnt"][g_i, :, :nt]).sum().item())
            for t in range(nt):
                for h in range(2):
                    cnt = int(ws_ref["pcnt"][g_i, h, t].item())
                    if cnt > 0:
                        p_mis += int((ws_ref["pieces"][g_i, h, t, :cnt] != ws["pieces"][g_i, h, t, :cnt]).sum().item())
        print(f"  [ACC {name:14s}] hdr={hdr_eq} qsg={qsg_eq} mask_mis={m_mis} pcnt_mis={pc_mis} pieces_mis={p_mis}", flush=True)
        assert hdr_eq and qsg_eq and m_mis == 0 and pc_mis == 0 and p_mis == 0, f"{name} mismatch!"

    print("=== Gate 1 NPUGraph P50 Benchmark (B=112 QL=3 SEQ=16384, 12 QSA layers) ===", flush=True)
    us_ref = _bench_graph_us(lambda: _launch(_build_block4_decode_meta_sort_kernel, ws_ref, MAX_NG))
    print(f"  [PERF baseline_g128 ] {us_ref:.2f} us/layer", flush=True)
    for name, (kern, ws, gn) in ws_map.items():
        us = _bench_graph_us(lambda k=kern, w=ws, g_n=gn: _launch(k, w, g_n))
        d = us - us_ref
        print(f"  [PERF {name:14s}] {us:.2f} us/layer  (delta={d:+.2f} us/layer, 12L={d*12/1000:+.3f} ms/step)", flush=True)


if __name__ == "__main__":
    main()
