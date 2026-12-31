# SPDX-License-Identifier: Apache-2.0
"""Phase 3 Route A runtime: Block4-Contiguous MXFP4 repack, store, Stage 2 meta, and Direct-ELF launcher.

Zero-change MooncakeConnectorV2 contract:
- k_cache: (PAGES, Hkv=2, 128, 128) uint8 -> internal [pg, hk, blk4(32), stripe(4), tok4(4), 32B]
- v_cache: (PAGES, Hkv=2, 128, 128) uint8 -> stock HND [pg, hk, tok(128), 128B] (zero repack!)
- k_scale: (PAGES, Hkv=2, 128, 8)   uint8 -> stock HND [pg, hk, tok(128), 8B]
- v_scale: static per-channel FP32 (Hkv=2, 256) cached once per layer
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import torch

try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl

try:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
except ImportError:
    def init_device_properties_triton() -> None:
        return None

    def get_vectorcore_num() -> int:
        return 56


MAX_NG = 128
MAXTILES = 48
NBH = 16
MAX_U = MAXTILES * 32  # 1,536 4-token blocks
MAXTOK = MAXTILES * 128  # 6,144 tokens
MAX_LOGICAL_BLKS = 16384  # supports up to 65,536 context length
GBSA_PAGE_SIZE = 128
_CHANNELS_PER_SCALE = tl.constexpr(32)
_VALUES_PER_BYTE = tl.constexpr(2)
_E2M1_BITS = tl.constexpr(4)


def _grid(n: int) -> tuple[int]:
    init_device_properties_triton()
    return (min(max(n, 1), get_vectorcore_num()),)


# ---------------------------------------------------------------------------
# 1. P-side lightweight in-place K repack: stock HND -> Block4-Contiguous
#    Per 512 B block4: [tok4=4, stripe=4, 32B] -> [stripe=4, tok4=4, 32B]
# ---------------------------------------------------------------------------
@triton.jit
def _repack_k_hnd_to_block4_kernel(
    k_cache_ptr,
    blk4_ids_ptr,
    num_blks,
    k_page_stride,
    k_head_stride,
    Hkv: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    t_idx = tl.arange(0, 4)[:, None, None]   # [4, 1, 1]
    s_idx = tl.arange(0, 4)[None, :, None]   # [1, 4, 1]
    b_idx = tl.arange(0, 32)[None, None, :]  # [1, 1, 32]
    src_off = t_idx * 128 + s_idx * 32 + b_idx  # [4 tok4, 4 stripe, 32B]
    dst_off = s_idx * 128 + t_idx * 32 + b_idx  # [4 stripe, 4 tok4, 32B]

    total = num_blks * Hkv
    for idx in range(pid, total, nprog):
        b_i = idx // Hkv
        hk = idx % Hkv
        gblk = tl.load(blk4_ids_ptr + b_i).to(tl.int64)
        pg = gblk >> 5
        blk = gblk & 31
        base = pg * k_page_stride + tl.cast(hk, tl.int64) * k_head_stride + (blk << 9)
        vals = tl.load(k_cache_ptr + base + src_off)
        tl.store(k_cache_ptr + base + dst_off, vals)


@triton.jit
def _flip_k_pages_hnd_block4_kernel(
    k_cache_ptr,
    page_ids_ptr,
    num_pages,
    k_page_stride,
    k_head_stride,
    Hkv: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    t_idx = tl.arange(0, 4)[:, None, None]   # [4, 1, 1]
    s_idx = tl.arange(0, 4)[None, :, None]   # [1, 4, 1]
    b_idx = tl.arange(0, 32)[None, None, :]  # [1, 1, 32]
    src_off = t_idx * 128 + s_idx * 32 + b_idx
    dst_off = s_idx * 128 + t_idx * 32 + b_idx

    total = num_pages * 32 * Hkv
    for idx in range(pid, total, nprog):
        pg_i = idx // (32 * Hkv)
        rem = idx % (32 * Hkv)
        hk = rem // 32
        blk = rem % 32
        pg = tl.load(page_ids_ptr + pg_i).to(tl.int64)
        base = pg * k_page_stride + tl.cast(hk, tl.int64) * k_head_stride + (tl.cast(blk, tl.int64) << 9)
        vals = tl.load(k_cache_ptr + base + src_off)
        tl.store(k_cache_ptr + base + dst_off, vals)


_P_PAGE_IS_BLOCK4: dict[int, torch.Tensor] = {}


def _get_p_page_state(k_cache: torch.Tensor) -> torch.Tensor:
    key = int(k_cache.data_ptr())
    st = _P_PAGE_IS_BLOCK4.get(key)
    if st is None or st.shape[0] != k_cache.shape[0] or st.device != k_cache.device:
        st = torch.zeros((int(k_cache.shape[0]),), dtype=torch.bool, device=k_cache.device)
        _P_PAGE_IS_BLOCK4[key] = st
    return st


def ensure_p_k_cache_layout_(
    k_cache: torch.Tensor,
    block_table: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    *,
    target_block4: bool,
) -> int:
    """Bidirectional per-page HND <-> Block4 involution for P-side prefix-caching safety.

    - target_block4=False (before P KV write & P Attention read): flips any Block4 pages back to HND.
    - target_block4=True  (before Mooncake save): flips all HND pages (both prefix-hit & newly written) to Block4.
    Returns the number of physical pages flipped.
    """
    if k_cache.ndim != 4 or k_cache.shape[2:] != (GBSA_PAGE_SIZE, 128) or k_cache.dtype != torch.uint8:
        return 0
    total_pages = int(k_cache.shape[0])
    hkv = int(k_cache.shape[1])
    if total_pages == 0:
        return 0
    parts: list[torch.Tensor] = []
    if block_table is not None and block_table.numel() > 0:
        bt = block_table.reshape(-1)
        bt_v = bt[(bt >= 0) & (bt < total_pages)]
        if bt_v.numel() > 0:
            parts.append(bt_v.to(torch.int64))
    if slot_mapping is not None and slot_mapping.numel() > 0:
        sm = slot_mapping.reshape(-1)
        sm_v = sm[sm >= 0]
        if sm_v.numel() > 0:
            sp = sm_v.to(torch.int64) >> 7
            sp = sp[sp < total_pages]
            if sp.numel() > 0:
                parts.append(sp)
    if not parts:
        return 0
    cand = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    state = _get_p_page_state(k_cache)
    mask = (~state[cand]) if target_block4 else state[cand]
    need = cand[mask]
    if need.numel() == 0:
        return 0
    uniq_pages = torch.unique(need)
    num_pages = int(uniq_pages.numel())
    if num_pages == 0:
        return 0
    _flip_k_pages_hnd_block4_kernel[_grid(num_pages * 32 * hkv)](
        k_cache,
        uniq_pages,
        num_pages,
        int(k_cache.stride(0)),
        int(k_cache.stride(1)),
        Hkv=hkv,
    )
    state[uniq_pages] = target_block4
    return num_pages


def repack_k_cache_hnd_to_block4_(k_cache: torch.Tensor, slots: torch.Tensor) -> None:
    """In-place convert newly written HND k_cache blocks into Block4-Contiguous before Mooncake save."""
    if k_cache.ndim != 4 or k_cache.shape[2:] != (GBSA_PAGE_SIZE, 128) or k_cache.dtype != torch.uint8:
        return
    hkv = int(k_cache.shape[1])
    flat_slots = slots.reshape(-1)
    valid = flat_slots[flat_slots >= 0]
    if valid.numel() == 0:
        return
    unique_blk4 = torch.unique(valid.to(torch.int64) >> 2)
    num_blks = int(unique_blk4.numel())
    if num_blks == 0:
        return
    _repack_k_hnd_to_block4_kernel[_grid(num_blks * hkv)](
        k_cache,
        unique_blk4,
        num_blks,
        int(k_cache.stride(0)),
        int(k_cache.stride(1)),
        Hkv=hkv,
    )


# ---------------------------------------------------------------------------
# 2. D-side native Block4-Contiguous incremental write kernel
#    - k_cache: [pg, hk, blk4, stripe, tok4, 32B] (atomic per-token write, safe for odd truncation & MTP)
#    - v_cache: stock HND [pg, hk, tok, 128B] (zero repack!)
#    - k_scale: stock HND [pg, hk, tok, 8B]
# ---------------------------------------------------------------------------
@triton.jit
def _e2m1_round_away(x):
    a = tl.abs(x)
    code = (a >= 0.25).to(tl.uint8) + (a >= 0.75).to(tl.uint8)
    code += (a >= 1.25).to(tl.uint8) + (a >= 1.75).to(tl.uint8)
    code += (a >= 2.5).to(tl.uint8) + (a >= 3.5).to(tl.uint8) + (a >= 5.0).to(tl.uint8)
    sign = ((x.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    return sign | code


@triton.jit
def _pack_k_row_block4(
    input_ptr,
    k_blk_base_ptr,
    scales_ptr,
    tok4,
    input_stride,
    scale_stride,
):
    # D=256: 8 MX groups of 32 elements = 4 stripes of 32 bytes (2 groups per stripe)
    group = tl.arange(0, 8)
    byte_in_grp = tl.arange(0, 16)
    even = group[:, None] * 32 + byte_in_grp[None, :] * 2
    x_even = tl.load(input_ptr + even * input_stride).to(tl.float32)
    x_odd = tl.load(input_ptr + (even + 1) * input_stride).to(tl.float32)
    block_max = tl.max(tl.maximum(tl.abs(x_even), tl.abs(x_odd)), axis=1)

    source_dtype: tl.constexpr = input_ptr.dtype.element_ty
    adjusted = tl.div_rn(block_max, 0.875).to(source_dtype).to(tl.float32)
    adjusted = (adjusted + 9.6e-7).to(source_dtype).to(tl.float32)
    if source_dtype == tl.float16:
        adjusted = tl.minimum(adjusted, 65536.0)
    log_max = tl.log2(adjusted).to(source_dtype).to(tl.float32)
    exponent = (tl.minimum(tl.floor(log_max), 127.0) - 2.0).to(tl.int32)
    inverse_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    lo = _e2m1_round_away(x_even * inverse_scale[:, None])
    hi = _e2m1_round_away(x_odd * inverse_scale[:, None])
    packed = lo | (hi << 4)

    # Map (group 0..7, byte_in_grp 0..15) -> stripe = group >> 1, byte_in_stripe = (group & 1)*16 + byte_in_grp
    # Block4 destination: stripe * 128 + tok4 * 32 + byte_in_stripe
    stripe = group[:, None] >> 1
    byte_in_stripe = ((group[:, None] & 1) << 4) + byte_in_grp[None, :]
    dst_off = stripe * 128 + tok4 * 32 + byte_in_stripe
    tl.store(k_blk_base_ptr + dst_off, packed)
    tl.store(scales_ptr + group * scale_stride, (exponent + 127).to(tl.uint8))


@triton.jit
def _pack_v_row_hnd(channels, inv, packed_ptr, channel_stride, packed_stride):
    pair = tl.arange(0, 128)
    even = pair * 2
    x_even = tl.load(channels + even * channel_stride).to(tl.float32)
    x_odd = tl.load(channels + (even + 1) * channel_stride).to(tl.float32)
    lo = _e2m1_round_away(x_even * tl.load(inv + even).to(tl.float32))
    hi = _e2m1_round_away(x_odd * tl.load(inv + even + 1).to(tl.float32))
    tl.store(packed_ptr + pair * packed_stride, lo | (hi << 4))


@triton.jit(do_not_specialize=("num_rows",))
def _store_mxfp4_kv_block4_kernel(
    key,
    value,
    inverse_scale,
    k_cache,
    v_cache,
    scales,
    slots,
    num_rows,
    capacity,
    slot_stride,
    key_token,
    key_head,
    key_channel,
    value_token,
    value_head,
    value_channel,
    k_page_stride,
    k_head_stride,
    v_page_stride,
    v_head_stride,
    s_page_stride,
    s_head_stride,
    HEADS: tl.constexpr,
):
    for idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = tl.cast(idx, tl.int64)
        token, head = row // HEADS, row % HEADS
        slot = tl.load(slots + token * slot_stride).to(tl.int64)
        if (slot >= 0) & (slot < capacity):
            pg = slot >> 7
            offset = slot & 127
            blk4 = offset >> 2
            tok4 = offset & 3
            k_blk_base = pg * k_page_stride + head * k_head_stride + (blk4 << 9)
            v_row_base = pg * v_page_stride + head * v_head_stride + (offset << 7)
            s_row_base = pg * s_page_stride + head * s_head_stride + (offset << 3)
            _pack_k_row_block4(
                key + token * key_token + head * key_head,
                k_cache + k_blk_base,
                scales + s_row_base,
                tok4,
                key_channel,
                1,
            )
            _pack_v_row_hnd(
                value + token * value_token + head * value_head,
                inverse_scale + head * 256,
                v_cache + v_row_base,
                value_channel,
                1,
            )


def store_qsa_mxfp4_kv_block4(
    key: torch.Tensor,
    value: torch.Tensor,
    inverse_scale: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """D-side native Block4-Contiguous incremental write for D=256 HND MXFP4 KV cache."""
    tokens, heads, dim = key.shape
    if dim != 256:
        raise ValueError(f"Block4-Contiguous store requires D=256, got {dim}")
    pages = int(key_cache.shape[0])
    flat_slots = slots.reshape(-1)
    rows = int(flat_slots.numel()) * heads
    if rows == 0 or pages == 0:
        return
    _store_mxfp4_kv_block4_kernel[_grid(rows)](
        key,
        value,
        inverse_scale.contiguous(),
        key_cache,
        value_cache,
        scale_cache,
        flat_slots,
        rows,
        pages * GBSA_PAGE_SIZE,
        flat_slots.stride(0),
        *key.stride(),
        *value.stride(),
        int(key_cache.stride(0)),
        int(key_cache.stride(1)),
        int(value_cache.stride(0)),
        int(value_cache.stride(1)),
        int(scale_cache.stride(0)),
        int(scale_cache.stride(1)),
        HEADS=heads,
    )


# ---------------------------------------------------------------------------
# 3. Stage 2 fused Triton metadata builder (100% static NPUGraph capture)
#    Builds: PIECES[NG, 2, 48, 16], PIECE_CNT[NG, 2, 48], MASK[NG, 4, 6144],
#            NTILES_T[NG], QSTART[NG], QLEN[NG], QSG[NG, 2, 32, 4]
# ---------------------------------------------------------------------------
@triton.jit
def _build_block4_decode_meta_kernel(
    compact_ptr,
    compact_stride_r,
    logical_pos_ptr,
    seq_lens_ptr,
    cu_q_ptr,
    block_table_ptr,
    bt_stride_r,
    q_scale_ptr,          # uint8 [Tq, Hq, 8]
    qs_stride_t,
    seen_ptr,             # int32 [NG, MAX_LOGICAL_BLKS], zero-initialized & self-cleaning
    uidx_ptr,             # int32 [NG, MAX_U]
    phys_ptr,             # int64 [NG, MAX_U] scratch for coalescing
    pieces_ptr,           # int64 [NG, 2, MAXTILES, 16]
    pcnt_ptr,             # int32 [NG, 2, MAXTILES]
    mask_ptr,             # uint16 (bf16 bits) [NG, 4, MAXTOK]
    ntiles_ptr,           # int32 [NG]
    qstart_ptr,           # int32 [NG]
    qlen_ptr,             # int32 [NG]
    qsg_ptr,              # uint8 [NG, 2, 32, 8]
    num_reqs,
    K_BLK: tl.constexpr,
    K_PAD: tl.constexpr,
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
    if g >= num_reqs:
        if g < C_MAX_NG:
            tl.store(ntiles_ptr + g, 0)
            tl.store(qstart_ptr + g, 0)
            tl.store(qlen_ptr + g, 0)
    else:
        if HAS_CU_Q:
            qs = tl.load(cu_q_ptr + g).to(tl.int32)
            qe = tl.load(cu_q_ptr + g + 1).to(tl.int32)
            ql = qe - qs
        else:
            qs = g
            ql = 1
        ql = tl.minimum(ql, 4)
        seq_len = tl.load(seq_lens_ptr + g).to(tl.int32)
        tl.store(qstart_ptr + g, qs)
        tl.store(qlen_ptr + g, ql)

        if (ql <= 0) | (seq_len <= 0):
            tl.store(ntiles_ptr + g, 0)
        else:
            n_logical = tl.minimum((seq_len + 3) >> 2, C_MAX_LOGICAL_BLKS)
            seen_row = seen_ptr + tl.cast(g, tl.int64) * C_MAX_LOGICAL_BLKS
            uidx_row = uidx_ptr + tl.cast(g, tl.int64) * C_MAX_U
            phys_row = phys_ptr + tl.cast(g, tl.int64) * C_MAX_U

            # 3A. Vectorized QSG pack with e8m0 - 4 (absorbs softmax_scale = 2^-4)
            h_idx = tl.arange(0, 8)[:, None]
            b_idx = tl.arange(0, 8)[None, :]
            for t in range(4):
                t_c = tl.minimum(t, ql - 1)
                qt = qs + t_c
                for hk in range(2):
                    src_q = q_scale_ptr + tl.cast(qt, tl.int64) * qs_stride_t + (hk * 8 + h_idx) * 8 + b_idx
                    v = tl.load(src_q).to(tl.int32)
                    v = tl.maximum(v - 4, 0).to(tl.uint8)
                    dst_q = qsg_ptr + ((tl.cast(g, tl.int64) * 2 + hk) * 32 + t * 8 + h_idx) * 8 + b_idx
                    tl.store(dst_q, v)

            # 3B. Vectorized K_PAD-lane block dedup via tl.cumsum (replaces 1,536 scalar HBM loads!)
            c_idx = tl.arange(0, K_PAD)
            c_in = c_idx < K_BLK
            U = 0
            for q_i in range(4):
                if q_i < ql:
                    qbit = 1 << q_i
                    row_base = compact_ptr + tl.cast(qs + q_i, tl.int64) * compact_stride_r
                    b_vec = tl.load(row_base + c_idx, mask=c_in, other=-1).to(tl.int32)
                    valid = c_in & (b_vec >= 0) & (b_vec < n_logical)
                    safe_b = tl.where(valid, b_vec, 0)
                    prev = tl.load(seen_row + safe_b, mask=valid, other=1)
                    is_new = valid & (prev == 0)
                    tl.store(seen_row + safe_b, prev | qbit, mask=valid)
                    is_new_i = is_new.to(tl.int32)
                    n_new = tl.sum(is_new_i, axis=0)
                    dst_u = U + tl.cumsum(is_new_i, axis=0) - 1
                    tl.store(uidx_row + dst_u, b_vec, mask=is_new & (dst_u < C_MAX_U))
                    U = tl.minimum(U + n_new, C_MAX_U)
                    # Last 3 columns: residual token positions
                    for r in range(3):
                        pos_r = tl.load(row_base + K_BLK + r).to(tl.int32)
                        if (pos_r >= 0) & (pos_r < seq_len):
                            blk_id = pos_r >> 2
                            if blk_id < n_logical:
                                p_r = tl.load(seen_row + blk_id)
                                if p_r == 0:
                                    if U < C_MAX_U:
                                        tl.store(uidx_row + U, blk_id)
                                        U += 1
                                        tl.store(seen_row + blk_id, qbit)
                                else:
                                    tl.store(seen_row + blk_id, p_r | qbit)

            if U == 0:
                tl.store(ntiles_ptr + g, 0)
            else:
                ntiles = (U + 31) >> 5
                tl.store(ntiles_ptr + g, ntiles)

                pos0 = tl.load(logical_pos_ptr + qs).to(tl.int32)
                pos1 = tl.load(logical_pos_ptr + qs + tl.minimum(1, ql - 1)).to(tl.int32)
                pos2 = tl.load(logical_pos_ptr + qs + tl.minimum(2, ql - 1)).to(tl.int32)
                pos3 = tl.load(logical_pos_ptr + qs + tl.minimum(3, ql - 1)).to(tl.int32)

                bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
                pieces_g = pieces_ptr + tl.cast(g, tl.int64) * (2 * C_MAXTILES * C_NBH)
                pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * (2 * C_MAXTILES)
                mask_g = mask_ptr + tl.cast(g, tl.int64) * (4 * C_MAXTOK)

                u32 = tl.arange(0, 32)
                t4 = tl.arange(0, 4)
                t128 = tl.arange(0, 128)
                neginf_128 = tl.full((128,), 0xFF80, dtype=tl.uint16)
                zero_128 = tl.full((128,), 0x0000, dtype=tl.uint16)

                # 3C. Vectorized per-tile (32 blocks = 128 tokens) MASK, seen cleanup, and phys gather
                for tile in range(ntiles):
                    u_idx = tile * 32 + u32
                    u_valid = u_idx < U
                    b_vec = tl.load(uidx_row + u_idx, mask=u_valid, other=0).to(tl.int32)
                    qm_vec = tl.load(seen_row + b_vec, mask=u_valid, other=0)
                    tl.store(seen_row + b_vec, 0, mask=u_valid)  # vectorized self-clean!

                    # Emit 4 x 128-token bf16 MASK vectors (includes tail -inf padding!)
                    tok128 = tl.reshape(b_vec[:, None] * 4 + t4[None, :], (128,))
                    qm128 = tl.reshape(tl.broadcast_to(qm_vec[:, None], (32, 4)), (128,))
                    uv128 = tl.reshape(tl.broadcast_to(u_valid[:, None], (32, 4)), (128,))
                    in_seq = uv128 & (tok128 < seq_len)

                    m0 = ((qm128 & 1) != 0) & in_seq & (tok128 <= pos0) & (0 < ql)
                    m1 = ((qm128 & 2) != 0) & in_seq & (tok128 <= pos1) & (1 < ql)
                    m2 = ((qm128 & 4) != 0) & in_seq & (tok128 <= pos2) & (2 < ql)
                    m3 = ((qm128 & 8) != 0) & in_seq & (tok128 <= pos3) & (3 < ql)

                    dst_m = tile * 128 + t128
                    tl.store(mask_g + 0 * C_MAXTOK + dst_m, tl.where(m0, zero_128, neginf_128))
                    tl.store(mask_g + 1 * C_MAXTOK + dst_m, tl.where(m1, zero_128, neginf_128))
                    tl.store(mask_g + 2 * C_MAXTOK + dst_m, tl.where(m2, zero_128, neginf_128))
                    tl.store(mask_g + 3 * C_MAXTOK + dst_m, tl.where(m3, zero_128, neginf_128))

                    # Pure vectorized 16-lane PIECES emit per half-tile (ZERO scalar loops!)
                    u16 = tl.arange(0, 16)
                    for half in range(2):
                        h_base = tile * 32 + half * 16
                        h_idx_u = h_base + u16
                        h_valid = h_idx_u < U
                        hb = tl.load(uidx_row + h_idx_u, mask=h_valid, other=0).to(tl.int32)
                        hlpg = tl.minimum(hb >> 5, MAX_BT_COLS - 1)
                        hpg = tl.load(bt_row + hlpg, mask=h_valid, other=0).to(tl.int64)
                        lo32 = ((hpg << 5) | (hb & 31).to(tl.int64)) & 0xFFFFFFFF
                        dsc16 = lo32 | (u16.to(tl.int64) << 32)
                        tl.store(pieces_g + (half * C_MAXTILES + tile) * C_NBH + u16, dsc16, mask=h_valid)
                        h_cnt = tl.minimum(tl.maximum(U - h_base, 0), 16)
                        tl.store(pcnt_g + half * C_MAXTILES + tile, h_cnt)


@triton.jit
def _build_block4_decode_meta_sort_kernel(
    compact_ptr,
    compact_stride_r,
    logical_pos_ptr,
    seq_lens_ptr,
    cu_q_ptr,
    block_table_ptr,
    bt_stride_r,
    q_scale_ptr,          # uint8 [Tq, Hq, 8]
    qs_stride_t,
    tmp_b_ptr,            # int32 [NG, 2056]
    tmp_q_ptr,            # int32 [NG, 2056]
    uidx_ptr,             # int32 [NG, MAX_U]
    qmask_ptr,            # int32 [NG, MAX_U]
    pieces_ptr,           # int64 [NG, 2, MAXTILES, 16]
    pcnt_ptr,             # int32 [NG, 2, MAXTILES]
    mask_ptr,             # uint16 (bf16 bits) [NG, 4, MAXTOK]
    hdr_ptr,              # int32 [NG, 8]
    qsg_ptr,              # uint8 [NG, 2, 32, 8]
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

    ntiles = (U + 31) >> 5
    tl.store(hdr_row + 0, ntiles)

    # 4) Small-UB separate MASK and PIECES loops (v1 zero-spill layout)
    bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
    mask_g = mask_ptr + tl.cast(g, tl.int64) * 4 * C_MAXTOK
    pieces_g = pieces_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES * C_NBH
    pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES

    u32 = tl.arange(0, 32)
    sub4 = tl.arange(0, 4)
    for qi in range(4):
        if qi < ql:
            lim = tl.minimum(tl.load(logical_pos_ptr + qs + qi).to(tl.int32) + 1, seq_len)
            qbit = 1 << qi
            m_q = mask_g + tl.cast(qi, tl.int64) * C_MAXTOK
            for t in range(ntiles):
                u_off = t * 32 + u32
                in_u = u_off < U
                b_t = tl.load(uidx_row + u_off, mask=in_u, other=0)
                qm_t = tl.load(qm_row + u_off, mask=in_u, other=0)
                tok = (b_t[:, None] << 2) + sub4[None, :]
                m_off = t * 128 + u32[:, None] * 4 + sub4[None, :]
                m_val = tl.where(in_u[:, None] & ((qm_t[:, None] & qbit) != 0) & (tok < lim), 0, 0xFF80).to(tl.uint16)
                tl.store(m_q + m_off, m_val)

    k16 = tl.arange(0, 16)
    for t in range(ntiles):
        for half in tl.static_range(2):
            h_base = t * 32 + half * 16
            h_cnt = tl.maximum(tl.minimum(U - h_base, 16), 0)
            tl.store(pcnt_g + half * C_MAXTILES + t, h_cnt)
            u_h = h_base + k16
            in_h = u_h < U
            b_h = tl.load(uidx_row + u_h, mask=in_h, other=0)
            lpg = tl.minimum(b_h >> 5, MAX_BT_COLS - 1)
            pg = tl.load(bt_row + lpg, mask=in_h, other=0).to(tl.int64)
            lo32 = ((pg << 5) | (b_h & 31).to(tl.int64)) & 0xFFFFFFFF
            dsc = lo32 | (k16.to(tl.int64) << 32)
            tl.store(pieces_g + (half * C_MAXTILES + t) * C_NBH + k16, dsc, mask=in_h)


# ---------------------------------------------------------------------------
# 4. Direct-ELF AscendCL ctypes launcher (NPUGraph capture-safe, zero sync)
# ---------------------------------------------------------------------------
class DirectElfLauncher:
    """Loads an Ascend aibin ELF via libascendcl.so and launches on current NPU stream."""

    def __init__(self, elf_path: str | Path, symbol: str | None = None, block_dim: int = 28) -> None:
        self.elf_path = Path(elf_path)
        self.block_dim = int(block_dim)
        if not self.elf_path.is_file():
            raise FileNotFoundError(f"Direct-ELF not found: {self.elf_path}")

        meta_path = self.elf_path.with_suffix(".meta.json")
        self.param_order: list[str] = []
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if symbol is None:
                symbol = meta.get("symbol")
            self.block_dim = int(meta.get("progs", self.block_dim))
            self.param_order = list(meta.get("param_order", []))
        self.symbol = symbol or "kern_c4_decode_block4_kernel"

        self._acl = ctypes.CDLL("libascendcl.so")
        self._bin_handle = ctypes.c_void_p()
        self._func_handle = ctypes.c_void_p()

        load_fn = self._acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        ret = load_fn(str(self.elf_path).encode("utf-8"), None, ctypes.byref(self._bin_handle))
        if ret != 0:
            # Fallback 2-arg signature (older CANN)
            load_fn2 = self._acl.aclrtBinaryLoadFromFile
            load_fn2.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            load_fn2.restype = ctypes.c_int
            ret = load_fn2(str(self.elf_path).encode("utf-8"), ctypes.byref(self._bin_handle))
        if ret != 0:
            raise RuntimeError(f"aclrtBinaryLoadFromFile failed (ret={ret}) for {self.elf_path}")

        get_fn = self._acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int

        # For Ascend MIX AIC/AIV aibin ELFs, readelf lists *_mix_aic / *_mix_aiv,
        # while aclrtBinaryGetFunction registers the base kernel name without _mix_aic/_mix_aiv.
        base = self.symbol
        for suf in ("_mix_aic", "_mix_aiv"):
            if base.endswith(suf):
                base = base[: -len(suf)]
        cands = []
        for c in (
            base,
            base[:-7] if base.endswith("_kernel") else base + "_kernel",
            self.symbol,
            "kern_c4_decode_block4_kernel",
            "kern_c4_decode_block4",
        ):
            if c and c not in cands:
                cands.append(c)

        errs = {}
        matched = None
        for cand in cands:
            ret = get_fn(self._bin_handle, cand.encode("utf-8"), ctypes.byref(self._func_handle))
            if ret == 0:
                matched = cand
                break
            errs[cand] = ret
        if matched is None:
            raise RuntimeError(f"aclrtBinaryGetFunction failed for all candidates {errs}")
        self.symbol = matched

        self._use_host_args = hasattr(self._acl, "aclrtLaunchKernelWithHostArgs")
        if self._use_host_args:
            self._launch = self._acl.aclrtLaunchKernelWithHostArgs
            self._launch.argtypes = [
                ctypes.c_void_p,  # funcHandle
                ctypes.c_uint32,  # blockDim
                ctypes.c_void_p,  # stream
                ctypes.c_void_p,  # cfg
                ctypes.c_void_p,  # hostArgs
                ctypes.c_size_t,  # argsSize
                ctypes.c_void_p,  # placeHolderList
                ctypes.c_size_t,  # placeHolderNum
            ]
            self._launch.restype = ctypes.c_int
        else:
            self._launch = self._acl.aclrtLaunchKernel
            self._launch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self._launch.restype = ctypes.c_int

    def launch(self, tensors: tuple[torch.Tensor | int, ...], stream: Any | None = None) -> None:
        if stream is None:
            stream = torch.npu.current_stream()
        stream_ptr = ctypes.c_void_p(int(getattr(stream, "npu_stream", stream)))
        arr = (ctypes.c_void_p * len(tensors))(
            *(ctypes.c_void_p(t if isinstance(t, int) else int(t.data_ptr())) for t in tensors)
        )
        if self._use_host_args:
            ret = self._launch(
                self._func_handle,
                self.block_dim,
                stream_ptr,
                None,
                ctypes.cast(arr, ctypes.c_void_p),
                ctypes.sizeof(arr),
                None,
                0,
            )
        else:
            ret = self._launch(
                self._func_handle,
                self.block_dim,
                ctypes.cast(arr, ctypes.c_void_p),
                ctypes.sizeof(arr),
                None,
                stream_ptr,
            )
        if ret != 0:
            raise RuntimeError(f"aclrtLaunchKernel failed (ret={ret}) for {self.symbol}")

    def launch_named(
        self,
        mapping: dict[str, torch.Tensor | int],
        default_order: tuple[str, ...],
        stream: Any | None = None,
    ) -> None:
        order = tuple(self.param_order) if self.param_order else default_order
        tensors = tuple(mapping[k] for k in order)
        self.launch(tensors, stream=stream)

    def launch_decode(
        self,
        *,
        hdr: torch.Tensor,
        k_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        mask: torch.Tensor,
        out: torch.Tensor,
        pieces: torch.Tensor,
        piece_cnt: torch.Tensor,
        q2: torch.Tensor,
        qsg: torch.Tensor,
        strides: torch.Tensor | int,
        vscale: torch.Tensor | int,
        v_cache: torch.Tensor,
        stream: Any | None = None,
    ) -> None:
        self.launch_named(
            {
                "HDR": hdr,
                "K_CACHE": k_cache,
                "K_SCALE_CACHE": k_scale_cache,
                "MASK": mask,
                "OUT": out,
                "PIECES": pieces,
                "PIECE_CNT": piece_cnt,
                "Q2": q2,
                "QSG": qsg,
                "STRIDES": strides,
                "VSCALE": vscale,
                "V_CACHE": v_cache,
            },
            _STAGE3_DEFAULT_ORDER,
            stream=stream,
        )


# ---------------------------------------------------------------------------
# 5. ACLGraph-safe persistent constant HBM uploader + static workspace pool
#    + end-to-end Decode Block4 Direct-ELF entry
# ---------------------------------------------------------------------------
_ACL_LIB: ctypes.CDLL | None = None
_WORKSPACE_POOL: dict[int, dict[str, torch.Tensor]] = {}
_VSCALE_PTR_CACHE: dict[int, int] = {}
_LAUNCHER_CACHE: dict[str, DirectElfLauncher] = {}
_STAGE2_PARAMS_PTR_CACHE: dict[tuple[int, ...], int] = {}
_STATIC_CU_Q_PTR_CACHE: dict[tuple[int, int, int], int] = {}
_STAGE3_STRIDES_PTR_CACHE: dict[tuple[int, ...], int] = {}
_PREINIT_LOGGED = False
_STAGE2_DEFAULT_ORDER = (
    "BT", "COMPACT", "CU_Q", "HDR", "LPOS", "MASK", "PARAMS",
    "PIECES", "PIECE_CNT", "QSG", "Q_SCALE", "SEQ_LENS",
)
_STAGE3_DEFAULT_ORDER = (
    "HDR", "K_CACHE", "K_SCALE_CACHE", "MASK", "OUT", "PIECES",
    "PIECE_CNT", "Q2", "QSG", "STRIDES", "VSCALE", "V_CACHE",
)


def _get_acl_lib() -> ctypes.CDLL:
    global _ACL_LIB
    if _ACL_LIB is None:
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        lib.aclrtMalloc.restype = ctypes.c_int
        lib.aclrtMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.aclrtMemcpy.restype = ctypes.c_int
        _ACL_LIB = lib
    return _ACL_LIB


def _alloc_const_npu_ptr(raw_bytes: bytes) -> int:
    """Allocate permanent HBM outside PyTorch/ACLGraph pools and synchronously copy host bytes."""
    acl = _get_acl_lib()
    nbytes = len(raw_bytes)
    alloc_bytes = max(((nbytes + 63) // 64) * 64, 64)
    dev_ptr = ctypes.c_void_p()
    # ACL_MEM_MALLOC_HUGE_FIRST = 0
    ret = acl.aclrtMalloc(ctypes.byref(dev_ptr), alloc_bytes, 0)
    if ret != 0 or not dev_ptr.value:
        raise RuntimeError(f"aclrtMalloc({alloc_bytes}) failed with ret={ret}")
    host_buf = ctypes.create_string_buffer(raw_bytes, nbytes)
    # ACL_MEMCPY_HOST_TO_DEVICE = 1 (synchronous, bypasses any capturing NPU stream!)
    ret = acl.aclrtMemcpy(dev_ptr, alloc_bytes, host_buf, nbytes, 1)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy(H2D, {nbytes}B) failed with ret={ret}")
    return int(dev_ptr.value)


def _is_capturing() -> bool:
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(fn()) if fn is not None else False


def _get_stage2_params_ptr(
    device: torch.device,
    num_reqs: int,
    k_blk: int,
    c_stride: int,
    bt_cols: int,
    has_cu_q: int,
    qs_stride_t: int,
) -> int:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, num_reqs, k_blk, c_stride, bt_cols, has_cu_q, qs_stride_t)
    ptr = _STAGE2_PARAMS_PTR_CACHE.get(key)
    if ptr is None:
        raw = struct.pack("<8i", num_reqs, k_blk, c_stride, bt_cols, has_cu_q, qs_stride_t, 0, 0)
        ptr = _alloc_const_npu_ptr(raw)
        _STAGE2_PARAMS_PTR_CACHE[key] = ptr
    return ptr


def _get_stage3_strides_ptr(
    device: torch.device,
    k_page: int,
    v_page: int,
    ks_page: int,
    k_head: int,
    v_head: int,
    ks_head: int,
) -> int:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, k_page, v_page, ks_page, k_head, v_head, ks_head)
    ptr = _STAGE3_STRIDES_PTR_CACHE.get(key)
    if ptr is None:
        raw = struct.pack("<8q", k_page, v_page, ks_page, k_head, v_head, ks_head, 0, 0)
        ptr = _alloc_const_npu_ptr(raw)
        _STAGE3_STRIDES_PTR_CACHE[key] = ptr
    return ptr


def _get_static_cu_q_ptr(device: torch.device, num_reqs: int, step: int) -> int:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, num_reqs, step)
    ptr = _STATIC_CU_Q_PTR_CACHE.get(key)
    if ptr is None:
        vals = [i * step for i in range(num_reqs + 1)]
        raw = struct.pack(f"<{len(vals)}q", *vals)
        ptr = _alloc_const_npu_ptr(raw)
        _STATIC_CU_Q_PTR_CACHE[key] = ptr
    return ptr


def get_stage2_elf_launcher(stage3_elf_path: str | None = None) -> DirectElfLauncher | None:
    if os.environ.get("VLLM_ASCEND_QSA_BLOCK4_STAGE2_TRITON", "0") == "1":
        return None
    env_p = os.environ.get("VLLM_ASCEND_QSA_BLOCK4_STAGE2_ELF_PATH")
    if env_p and os.path.isfile(env_p):
        cand = env_p
    else:
        s3 = Path(
            stage3_elf_path
            or os.environ.get(
                "VLLM_ASCEND_QSA_BLOCK4_ELF_PATH",
                str(Path(__file__).resolve().parent / "build" / "full16_decode_block4_p28_mt48.elf"),
            )
        )
        cand_p = s3.parent / "stage2_decode_block4_p28_mt48.elf"
        if not cand_p.is_file():
            return None
        cand = str(cand_p)
    launcher = _LAUNCHER_CACHE.get(cand)
    if launcher is None:
        launcher = DirectElfLauncher(cand)
        _LAUNCHER_CACHE[cand] = launcher
    return launcher


def _get_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    ws = _WORKSPACE_POOL.get(dev_idx)
    if ws is None:
        if _is_capturing():
            raise RuntimeError(
                "Route A workspace was not pre-initialized before ACLGraph capture! "
                "Ensure preinit_route_a_for_layer() runs during bind_kv_cache()."
            )
        ws = dict(
            seen=torch.zeros((MAX_NG, MAX_LOGICAL_BLKS), dtype=torch.int32, device=device),
            uidx=torch.empty((MAX_NG, MAX_U), dtype=torch.int32, device=device),
            qmask=torch.empty((MAX_NG, MAX_U), dtype=torch.int32, device=device),
            tmp_b=torch.empty((MAX_NG, 2056), dtype=torch.int32, device=device),
            tmp_q=torch.empty((MAX_NG, 2056), dtype=torch.int32, device=device),
            cu_q_steps={st: torch.arange(0, (MAX_NG + 1) * st, st, dtype=torch.int64, device=device) for st in (1, 2, 3, 4)},
            phys=torch.empty((MAX_NG, MAX_U), dtype=torch.int64, device=device),
            pieces=torch.empty((MAX_NG, 2, MAXTILES, NBH), dtype=torch.int64, device=device),
            pcnt=torch.zeros((MAX_NG, 2, MAXTILES), dtype=torch.int32, device=device),
            mask=torch.empty((MAX_NG, 4, MAXTOK), dtype=torch.bfloat16, device=device),
            hdr=torch.zeros((MAX_NG, 8), dtype=torch.int32, device=device),
            ntiles=torch.zeros((MAX_NG,), dtype=torch.int32, device=device),
            qstart=torch.zeros((MAX_NG,), dtype=torch.int32, device=device),
            qlen=torch.zeros((MAX_NG,), dtype=torch.int32, device=device),
            qsg=torch.empty((MAX_NG, 2, 32, 4), dtype=torch.uint16, device=device),
        )
        _WORKSPACE_POOL[dev_idx] = ws
    return ws


def _e8m0_cpu_to_fp32_bytes(e8m0_u8: torch.Tensor) -> tuple[bytes, float, float]:
    e8m0 = e8m0_u8.detach().to(device="cpu", dtype=torch.int32).reshape(2, 256)
    e8m0 = torch.where(e8m0 == 0, torch.full_like(e8m0, 127), e8m0)
    fp32 = torch.bitwise_left_shift(e8m0, 23).view(torch.float32).contiguous()
    return fp32.numpy().tobytes(), float(fp32.min().item()), float(fp32.max().item())


def preinit_route_a_for_layer(layer: Any, kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> None:
    """Eagerly pre-allocate workspace, per-layer VSCALE, and STRIDES before ACLGraph capture."""
    global _PREINIT_LOGGED
    if not isinstance(kv_cache, (tuple, list)) or len(kv_cache) < 4:
        return
    k_cache, v_cache, k_scale, v_scale_cache = kv_cache[0], kv_cache[1], kv_cache[2], kv_cache[3]
    device = k_cache.device
    # 1. Pre-allocate shared scratch workspace in default NPU pool (outside any graph pool)
    _get_workspace(device)
    # 2. Pre-upload permanent STRIDES[8] via aclrtMalloc + sync H2D
    ks_u8 = k_scale.view(torch.uint8).flatten(-2) if k_scale.ndim > 4 else k_scale.view(torch.uint8)
    s_ptr = _get_stage3_strides_ptr(
        device,
        int(k_cache.stride(0)),
        int(v_cache.stride(0)),
        int(ks_u8.stride(0)),
        int(k_cache.stride(1)),
        int(v_cache.stride(1)),
        int(ks_u8.stride(1)),
    )
    # 3. Pre-upload permanent per-layer VSCALE (2, 256) fp32 from 1D layer.attn.v_cache_scale
    v_ptr_key = int(v_scale_cache.data_ptr())
    v_min = v_max = 0.0
    if v_ptr_key not in _VSCALE_PTR_CACHE:
        attn_mod = getattr(layer, "attn", None)
        v_scale_1d = getattr(attn_mod, "v_cache_scale", None) if attn_mod is not None else None
        if v_scale_1d is not None and v_scale_1d.numel() == 512:
            raw_bytes, v_min, v_max = _e8m0_cpu_to_fp32_bytes(v_scale_1d)
            _VSCALE_PTR_CACHE[v_ptr_key] = _alloc_const_npu_ptr(raw_bytes)
    if not _PREINIT_LOGGED:
        _PREINIT_LOGGED = True
        print(
            f"[ROUTE_A_BLOCK4_ELF] PREINIT layer={getattr(layer, 'layer_name', '?')} "
            f"k_stride=({k_cache.stride(0)},{k_cache.stride(1)}) "
            f"v_stride=({v_cache.stride(0)},{v_cache.stride(1)}) "
            f"ks_stride=({ks_u8.stride(0)},{ks_u8.stride(1)}) "
            f"vscale_range=({v_min:.6g},{v_max:.6g}) strides_ptr={hex(s_ptr)} "
            f"vscale_ptr={hex(_VSCALE_PTR_CACHE.get(v_ptr_key, 0))}",
            file=sys.stderr,
            flush=True,
        )


def extract_vscale_fp32_ptr(v_scale: torch.Tensor) -> int:
    """Return permanent HBM pointer to (Hkv=2, D=256) float32 v_scale, keyed by data_ptr()."""
    key = int(v_scale.data_ptr())
    cached = _VSCALE_PTR_CACHE.get(key)
    if cached is not None:
        return cached
    if _is_capturing():
        raise RuntimeError(
            f"Route A VSCALE cache miss for data_ptr={hex(key)} during ACLGraph capture! "
            "Ensure preinit_route_a_for_layer() ran during bind_kv_cache()."
        )
    if v_scale.dtype == torch.float32 and v_scale.shape == (2, 256):
        raw_bytes = v_scale.detach().to(device="cpu").contiguous().numpy().tobytes()
    else:
        raw = v_scale.view(torch.uint8)
        n_scan = min(int(raw.shape[0]), 64)
        if raw.ndim == 5:
            # (PAGES, Hkv, 2, D, 2)
            e8m0 = raw[:n_scan, :, 0, :, 0].amax(dim=0)
        elif raw.ndim == 4 and raw.shape[-1] == 512:
            e8m0 = raw[:n_scan, :, 0, 0::2].amax(dim=0)
        else:
            e8m0 = raw[:n_scan].reshape(n_scan, 2, 256).amax(dim=0)
        raw_bytes, _, _ = _e8m0_cpu_to_fp32_bytes(e8m0)
    ptr = _alloc_const_npu_ptr(raw_bytes)
    _VSCALE_PTR_CACHE[key] = ptr
    return ptr


def get_decode_elf_launcher(elf_path: str | None = None) -> DirectElfLauncher:
    path = elf_path or os.environ.get(
        "VLLM_ASCEND_QSA_BLOCK4_ELF_PATH",
        str(Path(__file__).resolve().parent / "build" / "full16_decode_block4_p28_mt48.elf"),
    )
    launcher = _LAUNCHER_CACHE.get(path)
    if launcher is None:
        launcher = DirectElfLauncher(path)
        _LAUNCHER_CACHE[path] = launcher
    return launcher


def run_qsa_block4_elf_decode(
    query: torch.Tensor,            # (Tq, 16, 128) uint8
    q_scale: torch.Tensor,          # (Tq, 16, 4, 2) float8_e8m0fnu / uint8
    key_cache: torch.Tensor,        # (PAGES, 2, 128, 128) uint8 (Block4-Contiguous)
    value_cache: torch.Tensor,      # (PAGES, 2, 128, 128) uint8 (Stock HND)
    k_scale_cache: torch.Tensor,    # (PAGES, 2, 128, 8) uint8
    v_scale: torch.Tensor,          # static per-channel v_scale
    compact_indices: torch.Tensor,  # (Tq, K_blk + 3) int32
    logical_positions: torch.Tensor,# (Tq,) int32 / int64
    seq_lens: torch.Tensor,         # (B,) int32
    block_table: torch.Tensor,      # (B, max_pages) int32
    output: torch.Tensor,           # (Tq, 16, 256) bfloat16
    *,
    query_start_loc: torch.Tensor | None = None,
    elf_path: str | None = None,
) -> torch.Tensor:
    """End-to-end Stage 2 (Pure-AIV Direct-ELF) + Stage 3 (MIX Direct-ELF) Decode attention (ACLGraph-safe)."""
    device = query.device
    ws = _get_workspace(device)
    num_reqs = int(block_table.shape[0])
    k_blk = int(compact_indices.shape[1]) - 3
    q_scale_u8 = q_scale.view(torch.uint8).reshape(query.shape[0], 16, 8)
    tq_actual = int(query.shape[0])
    cu_q_arg: torch.Tensor | int
    if query_start_loc is not None:
        has_cu_q = True
        cu_q_arg = query_start_loc if query_start_loc.dtype == torch.int64 else query_start_loc.to(torch.int64)
    elif num_reqs > 0 and tq_actual > num_reqs and (tq_actual % num_reqs == 0):
        # MTP Draft reuse_selection=True passes query_start_loc=None with uniform q_per_req > 1
        step = tq_actual // num_reqs
        cu_q_arg = _get_static_cu_q_ptr(device, num_reqs, step)
        has_cu_q = True
    else:
        has_cu_q = False
        cu_q_arg = seq_lens  # unused dummy when HAS_CU_Q=False

    use_s2_sort = os.environ.get("VLLM_ASCEND_QSA_BLOCK4_STAGE2_SORT", "0") == "1"
    s2_launcher = None if use_s2_sort else get_stage2_elf_launcher(elf_path)
    if use_s2_sort:
        if isinstance(cu_q_arg, torch.Tensor):
            cu_q_tensor = cu_q_arg
        else:
            step = tq_actual // num_reqs
            cu_q_tensor = ws["cu_q_steps"][step][: num_reqs + 1]
        _build_block4_decode_meta_sort_kernel[(MAX_NG,)](
            compact_indices,
            compact_indices.stride(0),
            logical_positions,
            seq_lens,
            cu_q_tensor,
            block_table,
            block_table.stride(0),
            q_scale_u8,
            q_scale_u8.stride(0),
            ws["tmp_b"],
            ws["tmp_q"],
            ws["uidx"],
            ws["qmask"],
            ws["pieces"],
            ws["pcnt"],
            ws["mask"].view(torch.uint16),
            ws["hdr"],
            ws["qsg"].view(torch.uint8),
            num_reqs,
            K_BLK=k_blk,
            HAS_CU_Q=has_cu_q,
            MAX_BT_COLS=int(block_table.shape[1]),
            C_MAX_NG=MAX_NG,
            C_MAX_LOGICAL_BLKS=MAX_LOGICAL_BLKS,
            C_MAX_U=MAX_U,
            C_MAXTILES=MAXTILES,
            C_NBH=NBH,
            C_MAXTOK=MAXTOK,
        )
    elif s2_launcher is not None:
        params_ptr = _get_stage2_params_ptr(
            device,
            num_reqs,
            k_blk,
            int(compact_indices.stride(0)),
            int(block_table.stride(0)),
            1 if has_cu_q else 0,
            int(q_scale_u8.stride(0)),
        )
        lpos_i32 = logical_positions if logical_positions.dtype == torch.int32 else logical_positions.to(torch.int32)
        s2_launcher.launch_named(
            {
                "PARAMS": params_ptr,
                "COMPACT": compact_indices,
                "LPOS": lpos_i32,
                "SEQ_LENS": seq_lens,
                "CU_Q": cu_q_arg,
                "BT": block_table,
                "Q_SCALE": q_scale_u8,
                "PIECES": ws["pieces"],
                "PIECE_CNT": ws["pcnt"],
                "MASK": ws["mask"].view(torch.uint16),
                "HDR": ws["hdr"],
                "QSG": ws["qsg"].view(torch.uint8),
            },
            _STAGE2_DEFAULT_ORDER,
        )
    else:
        cu_q_tensor = (
            cu_q_arg
            if isinstance(cu_q_arg, torch.Tensor)
            else torch.arange(0, tq_actual + 1, tq_actual // num_reqs, dtype=torch.int64, device=device)
        )
        _build_block4_decode_meta_kernel[(MAX_NG,)](
            compact_indices,
            compact_indices.stride(0),
            logical_positions,
            seq_lens,
            cu_q_tensor,
            block_table,
            block_table.stride(0),
            q_scale_u8,
            q_scale_u8.stride(0),
            ws["seen"],
            ws["uidx"],
            ws["phys"],
            ws["pieces"],
            ws["pcnt"],
            ws["mask"].view(torch.uint16),
            ws["ntiles"],
            ws["qstart"],
            ws["qlen"],
            ws["qsg"].view(torch.uint8),
            num_reqs,
            K_BLK=k_blk,
            K_PAD=triton.next_power_of_2(max(k_blk, 16)),
            HAS_CU_Q=has_cu_q,
            MAX_BT_COLS=int(block_table.shape[1]),
            C_MAX_NG=MAX_NG,
            C_MAX_LOGICAL_BLKS=MAX_LOGICAL_BLKS,
            C_MAX_U=MAX_U,
            C_MAXTILES=MAXTILES,
            C_NBH=NBH,
            C_MAXTOK=MAXTOK,
        )
        ws["hdr"][:, 0].copy_(ws["ntiles"])
        ws["hdr"][:, 1].copy_(ws["qstart"])
        ws["hdr"][:, 2].copy_(ws["qlen"])

    vscale_ptr = extract_vscale_fp32_ptr(v_scale)
    strides_ptr = _get_stage3_strides_ptr(
        device,
        int(key_cache.stride(0)),
        int(value_cache.stride(0)),
        int(k_scale_cache.stride(0)),
        int(key_cache.stride(1)),
        int(value_cache.stride(1)),
        int(k_scale_cache.stride(1)),
    )
    launcher = get_decode_elf_launcher(elf_path)
    q2_flat = query.contiguous().view(-1, 128)
    out_flat = output.view(-1, 256)
    launcher.launch_decode(
        hdr=ws["hdr"],
        k_cache=key_cache,
        k_scale_cache=k_scale_cache,
        mask=ws["mask"],
        out=out_flat,
        pieces=ws["pieces"],
        piece_cnt=ws["pcnt"],
        q2=q2_flat,
        qsg=ws["qsg"],
        strides=strides_ptr,
        vscale=vscale_ptr,
        v_cache=value_cache,
    )
    return output
