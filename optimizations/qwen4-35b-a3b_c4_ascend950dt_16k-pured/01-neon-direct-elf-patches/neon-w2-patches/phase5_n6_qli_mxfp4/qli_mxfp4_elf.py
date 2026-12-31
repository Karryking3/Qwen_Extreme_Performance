"""Phase 5 Task N-6: 28-AIC / 56-AIV MXFP4 QuantLightningIndexerV2 Direct-ELF (quant_mode=5, D=128).

Reuses 100% verified Stage 3 MXFP4 Cube primitives (ascend_blockscaled_gemm_l1<64,128,128> + T.dual_copy L0C->UB):
  - Zero QLIV2Metadata overhead; zero AIV K/KScale reads (AIC loads 2x64-state pages = 128 keys directly into L1 NZ).
  - M=64 rows: q=0 (rows 0..15) + q=1 (rows 16..31) -> AIV sid=0; q=2 (rows 32..47) -> AIV sid=1.
  - Zero cross-AIV reduction: each AIV computes sum_{h=0..15} w[q,h] * max(S[q,h,k], 0.0) + mask_mode=3 causal mask
    and writes compact FP32/BF16 Scores [336, max_k] for fast torch.topk(512).
"""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

BLOCKS = 28
M_CUBE = 64
ROWS_AIV = 32
D_DIM = 128
NT = 128              # 2 paired pages x 64 states = 128 compressed keys per Cube tile
PAGE_STATES = 64      # paired MXFP4 indexer page size (mode 5)
SF = 2                # 128 / 64 = 2 uint16 (= 4 E8M0 scales) per token
HQ = 16
MAX_Q = 3
MAX_BATCH = 128
MAX_PAGES = 16384     # covers 16K ctx x 112 reqs = 7168 paired pages with >2x headroom
MAX_BT_COLS = 128     # up to 128 paired pages = 8192 compressed keys = 32K tokens
MAX_SCORES_K = 4096   # 16K ctx / 4 = 4096 compressed keys

_N6_CPP_HEADER = r'''
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>

#ifndef TL_FP4_T
#define TL_FP4_T float4_e2m1x2_t
#endif

// Load [64, 2] uint16 (= 64 rows x 4 E8M0 scales = 256 B) from GM into L1 NZ (512 B fractal layout)
__aicore__ inline void n6_load_scale_64(__cbuf__ void* dst_base, int32_t dst_off_bytes, __gm__ void* src_gm, int64_t src_bytes) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(2), 0);
  asc_copy_gm2l1_dn2nz((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)dst_base + dst_off_bytes),
                       (__gm__ uint16_t*)((__gm__ uint8_t*)src_gm + src_bytes),
                       4U, static_cast<asc_load_l2_cache_mode>(0), 2U, 64U, 0, 0);
}

// Load [16, 2] uint16 (= 16 query heads x 4 E8M0 scales = 64 B) from GM into L1 NZ (128 B fractal)
__aicore__ inline void n6_load_qscale_16(__cbuf__ void* dst_base, int32_t q_slot, __gm__ void* src_gm, int64_t src_bytes) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(2), 0);
  asc_copy_gm2l1_dn2nz((__cbuf__ uint16_t*)((__cbuf__ uint8_t*)dst_base + q_slot * 128),
                       (__gm__ uint16_t*)((__gm__ uint8_t*)src_gm + src_bytes),
                       4U, static_cast<asc_load_l2_cache_mode>(0), 2U, 16U, 0, 0);
}

// Verified Stage 3 MXFP4 Cube GEMM: [64, 128] x [128, 128]^T -> [64, 128] FP32 in L0C
__aicore__ inline void n6_qk_gemm_mxfp4(__cc__ void* cc, __cbuf__ void* a, __cbuf__ void* kb,
                                        __cbuf__ void* sfa, __cbuf__ void* ksb, int32_t kslot) {
  ascend_blockscaled_gemm_l1<64, 128, 128, 128, true, 2, TL_FP4_T, uint16_t, float>(
      (__cc__ float*)cc,
      (__cbuf__ TL_FP4_T*)a,
      (__cbuf__ TL_FP4_T*)kb,
      (__cbuf__ uint16_t*)sfa,
      ((__cbuf__ uint16_t*)ksb) + kslot * (128 * 2),
      1, 0, 0, 0);
}

// High-event-id (6/7) Cube syncs (0-ECC verified!)
__aicore__ inline void n6_mte2_mte1_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n6_mte2_mte1_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n6_mte1_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n6_mte1_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n6_cube_m_mte1() {
  asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
}
__aicore__ inline void n6_cube_m_fix() {
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
}
__aicore__ inline void n6_cube_fix_m() {
  asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
  asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
}

// Intra-block AIC <-> AIV sync for T.dual_copy S_ub[2] ping-pong
__aicore__ inline void n6_aic_arrive_s(int32_t s) {
  if (s == 0) { asc_sync_intra_arrive(PIPE_FIX, 9);  asc_sync_intra_arrive(PIPE_FIX, 25); }
  else        { asc_sync_intra_arrive(PIPE_FIX, 12); asc_sync_intra_arrive(PIPE_FIX, 28); }
}
__aicore__ inline void n6_aiv_wait_s(int32_t s) {
  if (s == 0) asc_sync_intra_wait(PIPE_V, 9);
  else        asc_sync_intra_wait(PIPE_V, 12);
}
__aicore__ inline void n6_aiv_arrive_sfree(int32_t s) {
  if (s == 0) asc_sync_intra_arrive(PIPE_V, 11);
  else        asc_sync_intra_arrive(PIPE_V, 13);
}
__aicore__ inline void n6_aic_wait_sfree(int32_t s) {
  if (s == 0) { asc_sync_intra_wait(PIPE_FIX, 11); asc_sync_intra_wait(PIPE_FIX, 27); }
  else        { asc_sync_intra_wait(PIPE_FIX, 13); asc_sync_intra_wait(PIPE_FIX, 29); }
}

__aicore__ inline void n6_v_mte3() { asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4)); asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4)); }
__aicore__ inline void n6_mte3_v() { asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4)); asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4)); }
__aicore__ inline void n6_mte2_v() { asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(4)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(4)); }

// Reduce 16 heads of one query: score[k] = sum_{h=0..15} w[h] * max(S[h, k], 0.0) for k in [0..127]
// and mask k >= valid_lim to -inf (-3.4e38f).
__simd_vf__ inline void n6_reduce_1q_128_vf(
    __ubuf__ void* s_v,     // [16, 128] float32 (starting at q's 16 rows in S_ub)
    __ubuf__ void* w_v,     // [16] float32 weights for this query
    __ubuf__ void* out_v,   // [128] float32 output score tile
    int32_t k_base,
    int32_t valid_lim) {
  __ubuf__ float* Sf = (__ubuf__ float*)s_v;
  __ubuf__ float* Wf = (__ubuf__ float*)w_v;
  __ubuf__ float* Of = (__ubuf__ float*)out_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto acc0 = zero;
  auto acc1 = zero;

  for (int32_t h = 0; h < 16; ++h) {
    auto wh = simd_inst::vlds_brc_elem<float>(Wf + h, 0);
    auto r0 = simd_inst::vmax(simd_inst::vlds_norm<float>(Sf + h * 128 + 0, 0), zero, all32, MODE_ZEROING);
    auto r1 = simd_inst::vmax(simd_inst::vlds_norm<float>(Sf + h * 128 + 64, 0), zero, all32, MODE_ZEROING);
    acc0 = simd_inst::vadd(acc0, simd_inst::vmul(r0, wh, all32, MODE_ZEROING), all32, MODE_ZEROING);
    acc1 = simd_inst::vadd(acc1, simd_inst::vmul(r1, wh, all32, MODE_ZEROING), all32, MODE_ZEROING);
  }
  simd_inst::vsts_norm(acc0, Of + 0, 0, all32);
  simd_inst::vsts_norm(acc1, Of + 64, 0, all32);
}

__aicore__ inline void n6_mask_tail_s(__ubuf__ void* out_v, int32_t k_base, int32_t valid_lim) {
  __ubuf__ float* Of = (__ubuf__ float*)out_v;
  int32_t start = valid_lim - k_base;
  if (start < 0) start = 0;
  if (start < 128) {
    for (int32_t j = start; j < 128; ++j) {
      Of[j] = -1.0e30f;
    }
  }
}

__aicore__ inline void n6_v_s() { asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(5)); asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(5)); }
__aicore__ inline void n6_s_mte3() { asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(5)); asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(5)); }
'''


def make_qli_mxfp4_kernel() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def qli_n6_mxfp4_scores_kernel(
            Q: T.Tensor((512 * HQ, D_DIM // 2), "uint8"),           # [T*16, 64B] MXFP4
            QScale: T.Tensor((512 * HQ, SF), "uint16"),             # [T*16, 2 uint16] E8M0
            KCache: T.Tensor((MAX_PAGES * PAGE_STATES, D_DIM // 2), "uint8"),  # [P*64, 64B] MXFP4
            KScale: T.Tensor((MAX_PAGES * PAGE_STATES, SF), "uint16"),         # [P*64, 2 uint16] E8M0
            Weights: T.Tensor((512, HQ), "float32"),                # [T, 16] FP32
            BlockTable: T.Tensor((MAX_BATCH * MAX_BT_COLS,), "int32"),
            CuQ: T.Tensor((MAX_BATCH + 1,), "int32"),
            SeqUsedK: T.Tensor((MAX_BATCH,), "int32"),
            CmpResK: T.Tensor((MAX_BATCH,), "int32"),
            Scores: T.Tensor((512, MAX_SCORES_K), "float32"),       # [T, max_k] FP32
            Params: T.Tensor((4,), "int64"),                        # [batch, pages, bt_cols, max_k_pad]
        ) -> None:
            with T.Kernel(BLOCKS) as block:
                T.import_source(_N6_CPP_HEADER)
                batch = T.Cast("int32", Params[0])
                pages = T.Cast("int32", Params[1])
                bt_cols = T.Cast("int32", Params[2])

                q_l1 = T.alloc_l1((M_CUBE, D_DIM // 2), "uint8")       # 4 KB
                qs_l1 = T.alloc_l1((M_CUBE, SF), "uint16")             # 512 B (4x128 B NZ)
                k_l1_0 = T.alloc_l1((NT, D_DIM // 2), "uint8")         # 8 KB
                k_l1_1 = T.alloc_l1((NT, D_DIM // 2), "uint8")         # 8 KB
                ks_l1 = T.alloc_l1((2, NT, SF), "uint16")              # 2 KB
                qk_l0c = T.alloc_l0c((M_CUBE, NT), "float32")          # 32 KB

                S_ub0 = T.alloc_shared((ROWS_AIV, NT), "float32")      # 16 KB
                S_ub1 = T.alloc_shared((ROWS_AIV, NT), "float32")      # 16 KB
                w_ub = T.alloc_shared((MAX_Q, HQ), "float32")          # 192 B
                out_ub = T.alloc_shared((2, NT), "float32")            # 1 KB

                n_iters = (batch + BLOCKS - 1) // BLOCKS

                with T.Cube():
                    for it in T.serial(n_iters):
                        b = it * BLOCKS + block
                        if b < batch:
                            qs = CuQ[b]
                            qe = CuQ[b + 1]
                            ql = T.min(T.max(qe - qs, 0), MAX_Q)
                            sk = T.min(T.max(SeqUsedK[b], 0), MAX_SCORES_K)
                            ntiles = (sk + NT - 1) // NT
                            if ql > 0 and ntiles > 0:
                                # Load Q (4x16=64 rows, clamping unused q slots to qs+ql-1 so all 64 rows are valid)
                                for qi in T.unroll(4):
                                    q_row = qs + T.min(qi, ql - 1)
                                    T.copy(Q[q_row * HQ : q_row * HQ + HQ, 0 : D_DIM // 2],
                                           q_l1[qi * HQ : (qi + 1) * HQ, 0 : D_DIM // 2])
                                    T.evaluate(T.call_extern("handle", "n6_load_qscale_16",
                                                             T.access_ptr(qs_l1[0, 0], "w"), qi,
                                                             T.access_ptr(QScale[0, 0], "r"),
                                                             T.Cast("int64", q_row * HQ * SF * 2)))
                                # Prologue: load tile 0 into slot 0
                                pg0_0 = T.min(T.max(BlockTable[b * bt_cols + 0], 0), pages - 1)
                                pg1_0 = T.if_then_else(1 < bt_cols, T.min(T.max(BlockTable[b * bt_cols + 1], 0), pages - 1), 0)
                                T.copy(KCache[pg0_0 * PAGE_STATES : pg0_0 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                       k_l1_0[0:PAGE_STATES, 0 : D_DIM // 2])
                                T.copy(KCache[pg1_0 * PAGE_STATES : pg1_0 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                       k_l1_0[PAGE_STATES:NT, 0 : D_DIM // 2])
                                T.evaluate(T.call_extern("handle", "n6_load_scale_64",
                                                         T.access_ptr(ks_l1[0, 0, 0], "w"), 0,
                                                         T.access_ptr(KScale[0, 0], "r"),
                                                         T.Cast("int64", pg0_0 * PAGE_STATES * SF * 2)))
                                T.evaluate(T.call_extern("handle", "n6_load_scale_64",
                                                         T.access_ptr(ks_l1[0, 0, 0], "w"), 512,
                                                         T.access_ptr(KScale[0, 0], "r"),
                                                         T.Cast("int64", pg1_0 * PAGE_STATES * SF * 2)))
                                T.evaluate(T.call_extern("handle", "n6_mte2_mte1_set", 0))

                                for ti in T.serial(ntiles):
                                    cs = ti % 2
                                    ns = (ti + 1) % 2
                                    if ti + 1 < ntiles:
                                        if ti >= 1:
                                            T.evaluate(T.call_extern("handle", "n6_mte1_mte2_wait", ns))
                                        p0_idx = (ti + 1) * 2
                                        p1_idx = p0_idx + 1
                                        n_pg0 = T.if_then_else(p0_idx < bt_cols, T.min(T.max(BlockTable[b * bt_cols + p0_idx], 0), pages - 1), 0)
                                        n_pg1 = T.if_then_else(p1_idx < bt_cols, T.min(T.max(BlockTable[b * bt_cols + p1_idx], 0), pages - 1), 0)
                                        if ns == 0:
                                            T.copy(KCache[n_pg0 * PAGE_STATES : n_pg0 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                                   k_l1_0[0:PAGE_STATES, 0 : D_DIM // 2])
                                            T.copy(KCache[n_pg1 * PAGE_STATES : n_pg1 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                                   k_l1_0[PAGE_STATES:NT, 0 : D_DIM // 2])
                                        else:
                                            T.copy(KCache[n_pg0 * PAGE_STATES : n_pg0 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                                   k_l1_1[0:PAGE_STATES, 0 : D_DIM // 2])
                                            T.copy(KCache[n_pg1 * PAGE_STATES : n_pg1 * PAGE_STATES + PAGE_STATES, 0 : D_DIM // 2],
                                                   k_l1_1[PAGE_STATES:NT, 0 : D_DIM // 2])
                                        T.evaluate(T.call_extern("handle", "n6_load_scale_64",
                                                                 T.access_ptr(ks_l1[0, 0, 0], "w"), ns * 1024 + 0,
                                                                 T.access_ptr(KScale[0, 0], "r"),
                                                                 T.Cast("int64", n_pg0 * PAGE_STATES * SF * 2)))
                                        T.evaluate(T.call_extern("handle", "n6_load_scale_64",
                                                                 T.access_ptr(ks_l1[0, 0, 0], "w"), ns * 1024 + 512,
                                                                 T.access_ptr(KScale[0, 0], "r"),
                                                                 T.Cast("int64", n_pg1 * PAGE_STATES * SF * 2)))
                                        T.evaluate(T.call_extern("handle", "n6_mte2_mte1_set", ns))

                                    T.evaluate(T.call_extern("handle", "n6_mte2_mte1_wait", cs))
                                    if cs == 0:
                                        T.evaluate(T.call_extern("handle", "n6_qk_gemm_mxfp4",
                                                                 T.access_ptr(qk_l0c, "w"), T.access_ptr(q_l1, "r"),
                                                                 T.access_ptr(k_l1_0, "r"),
                                                                 T.access_ptr(qs_l1, "r"), T.access_ptr(ks_l1, "r"), 0))
                                    else:
                                        T.evaluate(T.call_extern("handle", "n6_qk_gemm_mxfp4",
                                                                 T.access_ptr(qk_l0c, "w"), T.access_ptr(q_l1, "r"),
                                                                 T.access_ptr(k_l1_1, "r"),
                                                                 T.access_ptr(qs_l1, "r"), T.access_ptr(ks_l1, "r"), 1))
                                    T.evaluate(T.call_extern("handle", "n6_cube_m_fix"))
                                    T.evaluate(T.call_extern("handle", "n6_cube_m_mte1"))
                                    if ti + 2 < ntiles:
                                        T.evaluate(T.call_extern("handle", "n6_mte1_mte2_set", cs))
                                    if ti >= 2:
                                        T.evaluate(T.call_extern("handle", "n6_aic_wait_sfree", cs))
                                    if cs == 0:
                                        T.dual_copy(qk_l0c, S_ub0)
                                    else:
                                        T.dual_copy(qk_l0c, S_ub1)
                                    T.evaluate(T.call_extern("handle", "n6_cube_fix_m"))
                                    T.evaluate(T.call_extern("handle", "n6_aic_arrive_s", cs))

                                # Drain last 2 slots before next request overwrites S_ub
                                if ntiles >= 1:
                                    T.evaluate(T.call_extern("handle", "n6_aic_wait_sfree", (ntiles - 1) % 2))
                                if ntiles >= 2:
                                    T.evaluate(T.call_extern("handle", "n6_aic_wait_sfree", (ntiles - 2) % 2))

                with T.Vector(2) as sid:
                    for it in T.serial(n_iters):
                        b = it * BLOCKS + block
                        if b < batch:
                            qs = CuQ[b]
                            qe = CuQ[b + 1]
                            ql = T.min(T.max(qe - qs, 0), MAX_Q)
                            sk = T.min(T.max(SeqUsedK[b], 0), MAX_SCORES_K)
                            resk = CmpResK[b]
                            seq_len = sk * 4 + resk
                            ntiles = (sk + NT - 1) // NT
                            if ql > 0 and ntiles > 0:
                                for qi in T.unroll(MAX_Q):
                                    if qi < ql:
                                        T.copy(Weights[qs + qi, 0:HQ], w_ub[qi, 0:HQ])
                                T.evaluate(T.call_extern("handle", "n6_mte2_v"))

                                # Causal valid compressed-key limit per query under mask_mode=3, cmp_ratio=4
                                lim0 = (seq_len - ql + 1) // 4
                                lim1 = (seq_len - ql + 2) // 4
                                lim2 = (seq_len - ql + 3) // 4

                                for ti in T.serial(ntiles):
                                    cs = ti % 2
                                    k_base = ti * NT
                                    T.evaluate(T.call_extern("handle", "n6_aiv_wait_s", cs))
                                    if sid == 0:
                                        if cs == 0:
                                            T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                     T.access_ptr(S_ub0[0, 0], "r"),
                                                                     T.access_ptr(w_ub[0, 0], "r"),
                                                                     T.access_ptr(out_ub[0, 0], "w"), k_base, lim0))
                                            if ql >= 2:
                                                T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                         T.access_ptr(S_ub0[16, 0], "r"),
                                                                         T.access_ptr(w_ub[1, 0], "r"),
                                                                         T.access_ptr(out_ub[1, 0], "w"), k_base, lim1))
                                        else:
                                            T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                     T.access_ptr(S_ub1[0, 0], "r"),
                                                                     T.access_ptr(w_ub[0, 0], "r"),
                                                                     T.access_ptr(out_ub[0, 0], "w"), k_base, lim0))
                                            if ql >= 2:
                                                T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                         T.access_ptr(S_ub1[16, 0], "r"),
                                                                         T.access_ptr(w_ub[1, 0], "r"),
                                                                         T.access_ptr(out_ub[1, 0], "w"), k_base, lim1))
                                        T.evaluate(T.call_extern("handle", "n6_aiv_arrive_sfree", cs))
                                        if k_base + NT > lim0 or (ql >= 2 and k_base + NT > lim1):
                                            T.evaluate(T.call_extern("handle", "n6_v_s"))
                                            T.evaluate(T.call_extern("handle", "n6_mask_tail_s", T.access_ptr(out_ub[0, 0], "rw"), k_base, lim0))
                                            if ql >= 2:
                                                T.evaluate(T.call_extern("handle", "n6_mask_tail_s", T.access_ptr(out_ub[1, 0], "rw"), k_base, lim1))
                                            T.evaluate(T.call_extern("handle", "n6_s_mte3"))
                                        else:
                                            T.evaluate(T.call_extern("handle", "n6_v_mte3"))
                                        T.copy(out_ub[0, 0:NT], Scores[qs + 0, k_base : k_base + NT])
                                        if ql >= 2:
                                            T.copy(out_ub[1, 0:NT], Scores[qs + 1, k_base : k_base + NT])
                                        T.evaluate(T.call_extern("handle", "n6_mte3_v"))
                                    else:
                                        if ql >= 3:
                                            if cs == 0:
                                                T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                         T.access_ptr(S_ub0[0, 0], "r"),
                                                                         T.access_ptr(w_ub[2, 0], "r"),
                                                                         T.access_ptr(out_ub[0, 0], "w"), k_base, lim2))
                                            else:
                                                T.evaluate(T.call_extern("handle", "n6_reduce_1q_128_vf",
                                                                         T.access_ptr(S_ub1[0, 0], "r"),
                                                                         T.access_ptr(w_ub[2, 0], "r"),
                                                                         T.access_ptr(out_ub[0, 0], "w"), k_base, lim2))
                                            T.evaluate(T.call_extern("handle", "n6_aiv_arrive_sfree", cs))
                                            if k_base + NT > lim2:
                                                T.evaluate(T.call_extern("handle", "n6_v_s"))
                                                T.evaluate(T.call_extern("handle", "n6_mask_tail_s", T.access_ptr(out_ub[0, 0], "rw"), k_base, lim2))
                                                T.evaluate(T.call_extern("handle", "n6_s_mte3"))
                                            else:
                                                T.evaluate(T.call_extern("handle", "n6_v_mte3"))
                                            T.copy(out_ub[0, 0:NT], Scores[qs + 2, k_base : k_base + NT])
                                            T.evaluate(T.call_extern("handle", "n6_mte3_v"))
                                        else:
                                            T.evaluate(T.call_extern("handle", "n6_aiv_arrive_sfree", cs))

        return qli_n6_mxfp4_scores_kernel

    return mk


def build_qli_n6_elf(out_dir: str | Path) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "qli_n6_mxfp4_scores"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_qli_mxfp4_kernel()().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")
    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, f"Failed to parse signature for {tag}"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*") for tok in m.group(2).split(",") if tok.strip()]
    print(f"[N6-EXPORT] {tag} ({len(src)} B) sym={sym} progs={BLOCKS} params={len(param_order)} in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, str) and os.path.isfile(out_bin):
        shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps({"symbol": sym, "progs": BLOCKS, "param_order": param_order, "sha256": sha}, indent=2), encoding="utf-8")
    print(f"[N6-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time() - t1:.2f}s", flush=True)
    return elf_path
