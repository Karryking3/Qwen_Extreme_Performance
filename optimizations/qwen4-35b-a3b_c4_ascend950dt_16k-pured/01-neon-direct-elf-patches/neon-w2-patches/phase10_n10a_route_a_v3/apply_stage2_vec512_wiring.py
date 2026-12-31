"""
Phase 10 Champion #17 Patch: Stage 2 Pure Vectorized 512-lane PIECES + 256-lane Bulk MASK
Target: <isolated-tree>/vllm_ascend/ops/triton/qwen4_exp/route_a_runtime.py (or models/qwen4_exp/route_a_runtime.py)

Replaces the 80x 32-lane MASK loops + 40x 16-lane PIECES loops in _build_block4_decode_meta_sort_kernel
with:
  1. 3x 512-lane vectorized PIECES gather/store + 1x 64-lane PCNT store
  2. 6x 256-lane (1024 BF16 = 2 KB burst) vectorized MASK store (zero UB spill, 8x fewer iterations!)
  3. Zero Stage 3 changes, zero P-side changes, 100% bit-exact MASK/PIECES/PCNT contract!
"""

import argparse
import ast
from pathlib import Path

MARKER = "# [PHASE10_STAGE2_VEC512_WIRED]"

ANCHOR_OLD = """    # 4) Small-UB separate MASK and PIECES loops (v1 zero-spill layout)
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
            tl.store(pieces_g + (half * C_MAXTILES + t) * C_NBH + k16, dsc, mask=in_h)"""

PATCH_NEW = """    # [PHASE10_STAGE2_VEC512_WIRED] 256-lane bulk MASK (2KB bursts) + 3x512-lane PIECES + 64-lane PCNT
    bt_row = block_table_ptr + tl.cast(g, tl.int64) * bt_stride_r
    mask_g = mask_ptr + tl.cast(g, tl.int64) * 4 * C_MAXTOK
    pieces_g = pieces_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES * C_NBH
    pcnt_g = pcnt_ptr + tl.cast(g, tl.int64) * 2 * C_MAXTILES

    u_lim = ntiles * 32
    u256 = tl.arange(0, 256)
    sub4 = tl.arange(0, 4)
    for c in tl.static_range(6):
        u_base = c * 256
        if u_base < u_lim:
            u_vec = u_base + u256
            in_lim = u_vec < u_lim
            in_u = u_vec < U
            b_v = tl.load(uidx_row + u_vec, mask=in_u, other=0)
            qm_v = tl.load(qm_row + u_vec, mask=in_u, other=0)
            tok = (b_v[:, None] << 2) + sub4[None, :]
            m_off = u_base * 4 + u256[:, None] * 4 + sub4[None, :]
            m_store = in_lim[:, None]
            for qi in tl.static_range(4):
                if qi < ql:
                    lim = tl.minimum(tl.load(logical_pos_ptr + qs + qi).to(tl.int32) + 1, seq_len)
                    qbit = 1 << qi
                    m_q = mask_g + tl.cast(qi, tl.int64) * C_MAXTOK
                    m_val = tl.where(in_u[:, None] & ((qm_v[:, None] & qbit) != 0) & (tok < lim), 0, 0xFF80).to(tl.uint16)
                    tl.store(m_q + m_off, m_val, mask=m_store)

    v512 = tl.arange(0, 512)
    for c in tl.static_range(3):
        u_base = c * 512
        if u_base < u_lim:
            u_vec = u_base + v512
            in_u = u_vec < U
            b_v = tl.load(uidx_row + u_vec, mask=in_u, other=0)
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
    tl.store(pcnt_g + C_MAXTILES + t64, tl.maximum(tl.minimum(U - (t64 * 32 + 16), 16), 0), mask=m_t)"""


def find_route_a_runtime(tree: Path) -> Path:
    for rel in (
        "vllm_ascend/ops/triton/qwen4_exp/route_a_runtime.py",
        "vllm_ascend/models/qwen4_exp/route_a_runtime.py",
    ):
        cand = tree / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"route_a_runtime.py not found under {tree}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="Path to isolated vllm_ascend tree")
    args = ap.parse_args()
    target = find_route_a_runtime(Path(args.tree))
    src = target.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"[apply_stage2_vec512] Already patched: {target}")
        ast.parse(src)
        return
    cnt = src.count(ANCHOR_OLD)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 match for Stage 2 anchor in {target}, found {cnt}")
    new_src = src.replace(ANCHOR_OLD, PATCH_NEW, 1)
    ast.parse(new_src)
    target.write_text(new_src, encoding="utf-8")
    print(f"[apply_stage2_vec512] Successfully patched {target} (AST verified)")


if __name__ == "__main__":
    main()
