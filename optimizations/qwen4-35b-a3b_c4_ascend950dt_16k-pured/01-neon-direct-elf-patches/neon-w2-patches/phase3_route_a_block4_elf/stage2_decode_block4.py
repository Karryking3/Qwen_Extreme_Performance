"""Pure-AIV Direct-ELF Stage 2 metadata builder for Phase 6 Route A (v6: 1-bit uint64 Bitmap + ctzll + Pure-SIMD QSG & MASK).

v6 upgrades over v5 (138.95 us -> target <= 85 us/layer):
  - 4-plane 1-bit uint64_t bitmap (only 64 words/plane @ 16K ctx vs 512 words x 8-lane byte scan) with
    __builtin_ctzll + m &= (m - 1ULL) exact active-block pop (zero wasted lane iterations).
  - Pure PIPE_V SIMD QSG pack (s2_pack_qsg_vf: 4-byte-in-uint32 saturating sub 4 via verified vand/vcmps_lt/vsel/vadd/vor),
    eliminating 2,048 scalar UB byte ops across 2 waves.
  - Keeps v5 verified pure-SIMD MASK emission (s2_emit_mask_vf) and single-pass same-page nblk RLE coalescing.
  - 100% ABI-compatible with Stage 3 ELF (84238236...) and route_a_runtime.py (VLLM_ASCEND_QSA_BLOCK4_STAGE2_SORT=0).
"""

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

STAGE2_HELPER = r'''
#include <tl_templates/ascend/simd_inst.h>

// Zero 4 bitmap planes (each 2048 B max -> 4 * 512 uint32 = 2048 uint32; at 16K only 4 * 128 = 512 uint32!)
__simd_vf__ inline void s2_init_bmap_vf(__ubuf__ void* bmap_v, int32_t clear_u32) {
  __ubuf__ uint32_t* bm = (__ubuf__ uint32_t*)bmap_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto z32 = simd_inst::vdup<uint32_t>(0u, all32, MODE_ZEROING);
  for (int32_t i = 0; i < clear_u32; i += 64) {
    simd_inst::vsts_norm(z32, bm + i, 0, all32);
  }
}

// Pure PIPE_V SIMD QSG saturating (byte - 4) on 512 B (128 uint32 = 2 vector iters!)
// Input qsc_in_ub[4, 128B] (t=0..3, clamped to ql-1 during MTE2) -> Output qsg_ub[2, 32, 8B]
__simd_vf__ inline void s2_pack_qsg_vf(__ubuf__ void* qsc_in_v, __ubuf__ void* qsg_out_v) {
  __ubuf__ uint32_t* src = (__ubuf__ uint32_t*)qsc_in_v;
  __ubuf__ uint32_t* dst = (__ubuf__ uint32_t*)qsg_out_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto m0 = simd_inst::vdup<uint32_t>(0x000000FFu, all32, MODE_ZEROING);
  auto m1 = simd_inst::vdup<uint32_t>(0x0000FF00u, all32, MODE_ZEROING);
  auto m2 = simd_inst::vdup<uint32_t>(0x00FF0000u, all32, MODE_ZEROING);
  auto m3 = simd_inst::vdup<uint32_t>(0xFF000000u, all32, MODE_ZEROING);
  auto z32 = simd_inst::vdup<uint32_t>(0u, all32, MODE_ZEROING);
  auto n4_0 = simd_inst::vdup<uint32_t>(0xFFFFFFFCu, all32, MODE_ZEROING);
  auto n4_1 = simd_inst::vdup<uint32_t>(0xFFFFFC00u, all32, MODE_ZEROING);
  auto n4_2 = simd_inst::vdup<uint32_t>(0xFFFC0000u, all32, MODE_ZEROING);
  auto n4_3 = simd_inst::vdup<uint32_t>(0xFC000000u, all32, MODE_ZEROING);

  for (int32_t blk = 0; blk < 128; blk += 64) {
    auto v = simd_inst::vlds_norm<uint32_t>(src + blk, 0);
    auto b0 = simd_inst::vand(v, m0, all32, MODE_ZEROING);
    auto b1 = simd_inst::vand(v, m1, all32, MODE_ZEROING);
    auto b2 = simd_inst::vand(v, m2, all32, MODE_ZEROING);
    auto b3 = simd_inst::vand(v, m3, all32, MODE_ZEROING);

    auto r0 = simd_inst::vsel(z32, simd_inst::vadd(b0, n4_0, all32, MODE_ZEROING), simd_inst::vcmps_lt(b0, static_cast<uint32_t>(0x00000004u), all32));
    auto r1 = simd_inst::vsel(z32, simd_inst::vadd(b1, n4_1, all32, MODE_ZEROING), simd_inst::vcmps_lt(b1, static_cast<uint32_t>(0x00000400u), all32));
    auto r2 = simd_inst::vsel(z32, simd_inst::vadd(b2, n4_2, all32, MODE_ZEROING), simd_inst::vcmps_lt(b2, static_cast<uint32_t>(0x00040000u), all32));
    auto r3 = simd_inst::vsel(z32, simd_inst::vadd(b3, n4_3, all32, MODE_ZEROING), simd_inst::vcmps_lt(b3, static_cast<uint32_t>(0x04000000u), all32));
    auto res = simd_inst::vor(simd_inst::vor(r0, r1, all32, MODE_ZEROING), simd_inst::vor(r2, r3, all32, MODE_ZEROING), all32, MODE_ZEROING);
    simd_inst::vsts_norm(res, dst + blk, 0, all32);
  }
}

// Pure PIPE_V SIMD MASK emission: processes 64 blocks (= 256 bf16 tokens = 512 B) per vector iter!
__simd_vf__ inline void s2_emit_mask_vf(
    __ubuf__ void* qm_v,
    __ubuf__ void* mask_v,
    int32_t ntiles,
    int32_t ql) {
  __ubuf__ uint32_t* qm = (__ubuf__ uint32_t*)qm_v;
  __ubuf__ uint32_t* m32 = (__ubuf__ uint32_t*)mask_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero32 = simd_inst::vdup<uint32_t>(0u, all32, MODE_ZEROING);
  auto ninf32 = simd_inst::vdup<uint32_t>(0xFF80FF80u, all32, MODE_ZEROING);
  int32_t total_u = ((ntiles * 32 + 63) & ~63);

  for (int32_t q_i = 0; q_i < ql; ++q_i) {
    auto qbit_v = simd_inst::vdup<uint32_t>(1u << q_i, all32, MODE_ZEROING);
    __ubuf__ uint32_t* dst_q = m32 + q_i * 3072;
    for (int32_t u = 0; u < total_u; u += 64) {
      auto qv = simd_inst::vlds_norm<uint32_t>(qm + u, 0);
      auto bv = simd_inst::vand(qv, qbit_v, all32, MODE_ZEROING);
      auto is_zero = simd_inst::vcmps_lt(bv, static_cast<uint32_t>(1u), all32);
      auto m_pair = simd_inst::vsel(ninf32, zero32, is_zero);
      auto dup = simd_inst::vintlv(m_pair, m_pair);
      simd_inst::vsts_norm(dup.v0, dst_q + (u << 1), 0, all32);
      simd_inst::vsts_norm(dup.v1, dst_q + (u << 1) + 64, 0, all32);
    }
  }
}

__aicore__ inline void s2_prep_header(
    int32_t g,
    __gm__ int32_t* params,          // [0]=num_reqs, [1]=k_blk, [2]=compact_stride, [3]=bt_cols, [4]=has_cu_q, [5]=qs_stride_t
    __gm__ int32_t* seq_lens_gm,
    __gm__ int64_t* cu_q_gm,
    __ubuf__ int32_t* hdr_ub         // [0]=ntiles(out), [1]=qs, [2]=ql, [3]=n_logical, [4]=plane_u64, [5]=seq_len, [6]=U
) {
  constexpr int32_t MAX_LOGICAL = 16384;
  int32_t num_reqs = params[0];
  if (g >= num_reqs) {
    hdr_ub[0] = 0; hdr_ub[1] = 0; hdr_ub[2] = 0; hdr_ub[3] = 0; hdr_ub[4] = 0; hdr_ub[5] = 0; hdr_ub[6] = 0;
    return;
  }
  int32_t has_cu_q = params[4];
  int32_t qs = (has_cu_q != 0) ? (int32_t)cu_q_gm[g] : g;
  int32_t qe = (has_cu_q != 0) ? (int32_t)cu_q_gm[g + 1] : (g + 1);
  int32_t ql = qe - qs;
  if (ql > 4) ql = 4;
  int32_t seq_len = seq_lens_gm[g];
  hdr_ub[1] = qs;
  hdr_ub[2] = ql;
  if (ql <= 0 || seq_len <= 0) {
    hdr_ub[0] = 0; hdr_ub[3] = 0; hdr_ub[4] = 0; hdr_ub[5] = 0; hdr_ub[6] = 0;
    return;
  }
  int32_t n_logical = (seq_len + 3) >> 2;
  if (n_logical > MAX_LOGICAL) n_logical = MAX_LOGICAL;
  // Number of uint64 words per plane (16K -> 64 words = 512 B; max 64K -> 256 words = 2048 B)
  int32_t plane_u64 = (n_logical + 63) >> 6;
  hdr_ub[3] = n_logical;
  hdr_ub[4] = plane_u64;
  hdr_ub[5] = seq_len;
  hdr_ub[6] = 0;
}

__aicore__ inline void s2_dedup_sort_and_pieces(
    int32_t g,
    __gm__ int32_t* params,
    __gm__ int32_t* compact_gm,
    __gm__ int32_t* bt_gm,
    __gm__ uint8_t* q_scale_gm,
    __ubuf__ int32_t* hdr_ub,
    __ubuf__ uint64_t* bmap_ub,      // [4, 260] uint64_t (plane 0..3, word 256 = sentinel!)
    __ubuf__ int32_t* uidx_ub,       // 1600 int32
    __ubuf__ uint32_t* qm_ub,        // 1600 uint32
    __ubuf__ int32_t* compact_ub,    // 4 * 528 int32
    __ubuf__ int32_t* bt_ub,         // 528 int32
    __ubuf__ uint8_t* qsc_in_ub,     // 2 * 32 * 8 B = 512 B (pre-ordered [hk, t*8+hh, 8B] directly via MTE2!)
    __ubuf__ int64_t* pieces_ub,     // 2 * 48 * 16 int64
    __ubuf__ int32_t* pcnt_ub        // 2 * 48 int32
) {
  constexpr int32_t MAX_U = 1536;
  constexpr int32_t MAXTILES = 48;
  constexpr int32_t NBH = 16;
  constexpr int32_t PLANE_STRIDE = 260;
  constexpr uint32_t SENTINEL_BIT = 256u * 64u;  // word 256 (outside 0..255)

  int32_t qs = hdr_ub[1];
  int32_t ql = hdr_ub[2];
  int32_t n_logical = hdr_ub[3];
  int32_t plane_u64 = hdr_ub[4];
  int32_t seq_len = hdr_ub[5];
  int32_t k_blk = params[1];
  int32_t c_stride = params[2];
  int32_t bt_cols = params[3];
  int32_t qs_stride_t = params[5];
  int32_t bt_load = (bt_cols < 512) ? bt_cols : 512;
  int32_t row_elems = k_blk + 3;
  if (row_elems > 520) row_elems = 520;

  // 1) 32B-aligned GM->UB burst loads (directly lay out qsc_in_ub as [hk=0..1, t=0..3, 64B] for zero-permute SIMD QSG!)
  int32_t c_pad[4];
  for (int32_t q_i = 0; q_i < ql; ++q_i) {
    int64_t raw_off = (int64_t)(qs + q_i) * c_stride;
    int32_t pad = (int32_t)(raw_off & 7LL);
    c_pad[q_i] = pad;
    int32_t bytes = ((row_elems + pad) * 4 + 31) & ~31;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)(compact_ub + q_i * 528),
                         (__gm__ uint8_t*)(compact_gm + (raw_off - pad)),
                         1U, (uint32_t)bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  }
  for (int32_t t = 0; t < 4; ++t) {
    int32_t tc = (t < ql) ? t : (ql - 1);
    __gm__ uint8_t* qsrc = q_scale_gm + (int64_t)(qs + tc) * qs_stride_t;
    asc_copy_gm2ub_align(qsc_in_ub + (0 * 4 + t) * 64, qsrc + 0,  1U, 64U, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
    asc_copy_gm2ub_align(qsc_in_ub + (1 * 4 + t) * 64, qsrc + 64, 1U, 64U, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  }
  int64_t bt_raw = (int64_t)g * bt_cols;
  int32_t bt_pad = (int32_t)(bt_raw & 7LL);
  int32_t bt_bytes = ((bt_load + bt_pad) * 4 + 31) & ~31;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)bt_ub,
                       (__gm__ uint8_t*)(bt_gm + (bt_raw - bt_pad)),
                       1U, (uint32_t)bt_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));

  // 2) 1-bit uint64_t bitmap mark (4x unrolled, 4 separate planes)
  uint32_t u_nlog = (uint32_t)n_logical;
  uint32_t u_seq = (uint32_t)seq_len;
  for (int32_t q_i = 0; q_i < ql; ++q_i) {
    __ubuf__ uint64_t* plane = bmap_ub + q_i * PLANE_STRIDE;
    __ubuf__ int32_t* crow = compact_ub + q_i * 528 + c_pad[q_i];
    int32_t c = 0;
    for (; c + 3 < k_blk; c += 4) {
      uint32_t i0 = (uint32_t)crow[c + 0]; i0 = (i0 < u_nlog) ? i0 : SENTINEL_BIT;
      uint32_t i1 = (uint32_t)crow[c + 1]; i1 = (i1 < u_nlog) ? i1 : SENTINEL_BIT;
      uint32_t i2 = (uint32_t)crow[c + 2]; i2 = (i2 < u_nlog) ? i2 : SENTINEL_BIT;
      uint32_t i3 = (uint32_t)crow[c + 3]; i3 = (i3 < u_nlog) ? i3 : SENTINEL_BIT;
      plane[i0 >> 6] |= (1ULL << (i0 & 63u));
      plane[i1 >> 6] |= (1ULL << (i1 & 63u));
      plane[i2 >> 6] |= (1ULL << (i2 & 63u));
      plane[i3 >> 6] |= (1ULL << (i3 & 63u));
    }
    for (; c < k_blk; ++c) {
      uint32_t idx = (uint32_t)crow[c]; idx = (idx < u_nlog) ? idx : SENTINEL_BIT;
      plane[idx >> 6] |= (1ULL << (idx & 63u));
    }
    for (int32_t r = 0; r < 3; ++r) {
      uint32_t pr = (uint32_t)crow[k_blk + r];
      uint32_t idx = (pr < u_seq) ? (pr >> 2) : SENTINEL_BIT;
      idx = (idx < u_nlog) ? idx : SENTINEL_BIT;
      plane[idx >> 6] |= (1ULL << (idx & 63u));
    }
  }

  // 3) 64-word (at 16K!) ctzll + m &= (m - 1) exact pop fused with same-page nblk RLE PIECES!
  __ubuf__ int32_t* bt_aligned = bt_ub + bt_pad;
  __ubuf__ uint64_t* sq0 = bmap_ub + 0 * PLANE_STRIDE;
  __ubuf__ uint64_t* sq1 = bmap_ub + 1 * PLANE_STRIDE;
  __ubuf__ uint64_t* sq2 = bmap_ub + 2 * PLANE_STRIDE;
  __ubuf__ uint64_t* sq3 = bmap_ub + 3 * PLANE_STRIDE;

  int32_t U = 0;
  int32_t cur_tile = 0;
  int32_t cur_half = 0;
  int32_t cur_k = 0;
  int32_t run_b0 = -2;
  int32_t run_dst = 0;
  int32_t run_len = 0;
  int32_t pc_out = 0;
  __ubuf__ int64_t* pout = pieces_ub;

  for (int32_t wi = 0; wi < plane_u64; ++wi) {
    uint64_t m0 = sq0[wi];
    uint64_t m1 = (ql >= 2) ? sq1[wi] : 0ULL;
    uint64_t m2 = (ql >= 3) ? sq2[wi] : 0ULL;
    uint64_t m3 = (ql >= 4) ? sq3[wi] : 0ULL;
    uint64_t m = m0 | m1 | m2 | m3;
    int32_t base_b = wi << 6;
    while (m != 0ULL) {
      int32_t bit = __builtin_ctzll(m);
      m &= (m - 1ULL);
      int32_t b = base_b + bit;
      if (b >= n_logical || U >= MAX_U) break;
      uint32_t qm = ((uint32_t)((m0 >> bit) & 1ULL))
                  | (((uint32_t)((m1 >> bit) & 1ULL)) << 1)
                  | (((uint32_t)((m2 >> bit) & 1ULL)) << 2)
                  | (((uint32_t)((m3 >> bit) & 1ULL)) << 3);
      uidx_ub[U] = b;
      qm_ub[U] = qm;
      U += 1;

      if (run_len == 0) {
        run_b0 = b;
        run_dst = cur_k;
        run_len = 1;
      } else if (b == run_b0 + run_len && (b & 31) != 0) {
        run_len += 1;
      } else {
        int32_t lpg = run_b0 >> 5;
        if (lpg >= bt_load) lpg = bt_load - 1;
        int64_t pg = (int64_t)bt_aligned[lpg];
        int64_t lo32 = ((pg << 5) | (int64_t)(run_b0 & 31)) & 0xffffffffLL;
        pout[pc_out++] = lo32 | ((int64_t)run_dst << 32) | ((int64_t)(run_len - 1) << 48);
        run_b0 = b;
        run_dst = cur_k;
        run_len = 1;
      }

      cur_k += 1;
      if (cur_k == 16) {
        int32_t lpg = run_b0 >> 5;
        if (lpg >= bt_load) lpg = bt_load - 1;
        int64_t pg = (int64_t)bt_aligned[lpg];
        int64_t lo32 = ((pg << 5) | (int64_t)(run_b0 & 31)) & 0xffffffffLL;
        pout[pc_out++] = lo32 | ((int64_t)run_dst << 32) | ((int64_t)(run_len - 1) << 48);
        pcnt_ub[cur_half * MAXTILES + cur_tile] = pc_out;
        cur_k = 0;
        run_len = 0;
        pc_out = 0;
        cur_half ^= 1;
        if (cur_half == 0) cur_tile += 1;
        pout = pieces_ub + (cur_half * MAXTILES + cur_tile) * NBH;
      }
    }
    if (U >= MAX_U) break;
  }

  if (U == 0) {
    hdr_ub[0] = 0;
    hdr_ub[6] = 0;
    return;
  }

  if (cur_k > 0) {
    int32_t lpg = run_b0 >> 5;
    if (lpg >= bt_load) lpg = bt_load - 1;
    int64_t pg = (int64_t)bt_aligned[lpg];
    int64_t lo32 = ((pg << 5) | (int64_t)(run_b0 & 31)) & 0xffffffffLL;
    pout[pc_out++] = lo32 | ((int64_t)run_dst << 32) | ((int64_t)(run_len - 1) << 48);
    pcnt_ub[cur_half * MAXTILES + cur_tile] = pc_out;
    if (cur_half == 0) {
      pcnt_ub[1 * MAXTILES + cur_tile] = 0;
    }
  } else if (cur_half == 1) {
    pcnt_ub[1 * MAXTILES + cur_tile] = 0;
  }

  int32_t ntiles = (U + 31) >> 5;
  int32_t pad_end = (ntiles * 32 + 63) & ~63;
  for (int32_t u = U; u < pad_end; ++u) {
    qm_ub[u] = 0u;
  }
  hdr_ub[0] = ntiles;
  hdr_ub[6] = U;
}

__aicore__ inline void s2_patch_mask_boundary_s(
    __gm__ int32_t* lpos_gm,
    __ubuf__ int32_t* hdr_ub,
    __ubuf__ int32_t* uidx_ub,
    __ubuf__ uint32_t* qm_ub,
    __ubuf__ uint16_t* mask_ub
) {
  constexpr int32_t MAXTOK = 6144;
  int32_t qs = hdr_ub[1];
  int32_t ql = hdr_ub[2];
  int32_t seq_len = hdr_ub[5];
  int32_t U = hdr_ub[6];

  int32_t lim[4];
  int32_t lim_min = seq_len;
  for (int32_t q_i = 0; q_i < ql; ++q_i) {
    int32_t qp = lpos_gm[qs + q_i];
    int32_t l = (qp + 1 < seq_len) ? (qp + 1) : seq_len;
    lim[q_i] = l;
    if (l < lim_min) lim_min = l;
  }
  int32_t safe_blk = lim_min >> 2;

  for (int32_t u = U - 1; u >= 0; --u) {
    int32_t b = uidx_ub[u];
    if (b < safe_blk) break;
    uint32_t qm = qm_ub[u];
    int32_t tok0 = b << 2;
    for (int32_t q_i = 0; q_i < ql; ++q_i) {
      int32_t q_lim = lim[q_i];
      __ubuf__ uint16_t* mrow = mask_ub + q_i * MAXTOK + (u << 2);
      if (((qm >> q_i) & 1u) == 0u || tok0 >= q_lim) {
        mrow[0] = 0xFF80u; mrow[1] = 0xFF80u; mrow[2] = 0xFF80u; mrow[3] = 0xFF80u;
      } else if (tok0 + 4 > q_lim) {
        mrow[0] = (tok0 + 0 < q_lim) ? 0x0000u : 0xFF80u;
        mrow[1] = (tok0 + 1 < q_lim) ? 0x0000u : 0xFF80u;
        mrow[2] = (tok0 + 2 < q_lim) ? 0x0000u : 0xFF80u;
        mrow[3] = (tok0 + 3 < q_lim) ? 0x0000u : 0xFF80u;
      }
    }
  }
}
'''


def make_stage2_kernel(
    NG: int = 128,
    MAXTILES: int = 48,
    NBH: int = 16,
    MAXTOK: int = 6144,
    PROGS: int = 56,
):
    assert tilelang is not None and T is not None, "tilelang is required to build Stage 2 Direct-ELF"
    WAVES = (NG + PROGS - 1) // PROGS

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def kern_stage2_decode_block4(
            PARAMS: T.Tensor((8,), "int32"),
            COMPACT: T.Tensor((NG * 4 * 528,), "int32"),
            LPOS: T.Tensor((NG * 4,), "int32"),
            SEQ_LENS: T.Tensor((NG,), "int32"),
            CU_Q: T.Tensor((NG + 1,), "int64"),
            BT: T.Tensor((NG * 512,), "int32"),
            Q_SCALE: T.Tensor((NG * 4 * 128,), "uint8"),
            PIECES: T.Tensor((NG, 2, MAXTILES, NBH), "int64"),
            PIECE_CNT: T.Tensor((NG, 2, MAXTILES), "int32"),
            MASK: T.Tensor((NG, 4, MAXTOK), "uint16"),
            HDR: T.Tensor((NG, 8), "int32"),
            QSG: T.Tensor((NG, 2, 32, 8), "uint8"),
        ) -> None:
            with T.Kernel(PROGS) as bx:
                T.import_source(STAGE2_HELPER)
                bmap_ub = T.alloc_shared((4 * 260,), "uint64")    # 8.32 KB (4 planes x 260 uint64)
                uidx_ub = T.alloc_shared((1600,), "int32")
                qm_ub = T.alloc_shared((1600,), "uint32")
                compact_ub = T.alloc_shared((4 * 528,), "int32")
                bt_ub = T.alloc_shared((528,), "int32")
                qsc_in_ub = T.alloc_shared((512,), "uint8")
                qsg_ub = T.alloc_shared((2, 32, 8), "uint8")
                pieces_ub = T.alloc_shared((2, MAXTILES, NBH), "int64")
                pcnt_ub = T.alloc_shared((2, MAXTILES), "int32")
                mask_ub = T.alloc_shared((4, MAXTOK), "uint16")
                hdr_ub = T.alloc_shared((8,), "int32")

                for wave in T.serial(WAVES):
                    g = wave * PROGS + bx
                    if g < NG:
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "s2_prep_header",
                                g,
                                T.access_ptr(PARAMS, "r"),
                                T.access_ptr(SEQ_LENS, "r"),
                                T.access_ptr(CU_Q, "r"),
                                T.access_ptr(hdr_ub, "w"),
                            )
                        )
                        plane_u64 = hdr_ub[4]
                        if plane_u64 > 0:
                            # Zero all 4 * 260 * 2 = 2080 uint32 (= 8.32 KB, only 33 vector ops = 0.2 us)
                            T.ascend_set_flag("S_V", 0)
                            T.ascend_wait_flag("S_V", 0)
                            T.evaluate(T.call_extern("handle", "s2_init_bmap_vf", T.access_ptr(bmap_ub, "w"), 2112))
                            T.ascend_set_flag("V_S", 0)
                            T.ascend_wait_flag("V_S", 0)
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "s2_dedup_sort_and_pieces",
                                    g,
                                    T.access_ptr(PARAMS, "r"),
                                    T.access_ptr(COMPACT, "r"),
                                    T.access_ptr(BT, "r"),
                                    T.access_ptr(Q_SCALE, "r"),
                                    T.access_ptr(hdr_ub, "rw"),
                                    T.access_ptr(bmap_ub, "rw"),
                                    T.access_ptr(uidx_ub, "w"),
                                    T.access_ptr(qm_ub, "w"),
                                    T.access_ptr(compact_ub, "rw"),
                                    T.access_ptr(bt_ub, "rw"),
                                    T.access_ptr(qsc_in_ub, "rw"),
                                    T.access_ptr(pieces_ub, "w"),
                                    T.access_ptr(pcnt_ub, "w"),
                                )
                            )
                            nt = hdr_ub[0]
                            if nt > 0:
                                ql = hdr_ub[2]
                                T.ascend_set_flag("S_V", 0)
                                T.ascend_wait_flag("S_V", 0)
                                T.evaluate(T.call_extern("handle", "s2_pack_qsg_vf", T.access_ptr(qsc_in_ub, "r"), T.access_ptr(qsg_ub, "w")))
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "s2_emit_mask_vf",
                                        T.access_ptr(qm_ub, "r"),
                                        T.access_ptr(mask_ub, "w"),
                                        nt,
                                        ql,
                                    )
                                )
                                T.ascend_set_flag("V_S", 0)
                                T.ascend_wait_flag("V_S", 0)
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "s2_patch_mask_boundary_s",
                                        T.access_ptr(LPOS, "r"),
                                        T.access_ptr(hdr_ub, "r"),
                                        T.access_ptr(uidx_ub, "r"),
                                        T.access_ptr(qm_ub, "r"),
                                        T.access_ptr(mask_ub, "rw"),
                                    )
                                )
                                T.ascend_set_flag("S_MTE3", 0)
                                T.ascend_wait_flag("S_MTE3", 0)
                                T.copy(hdr_ub, HDR[g, 0:8])
                                T.copy(qsg_ub, QSG[g, 0:2, 0:32, 0:8])
                                T.copy(pcnt_ub, PIECE_CNT[g, 0:2, 0:MAXTILES])
                                n_c16 = (nt + 15) // 16
                                for half in T.unroll(2):
                                    for c16 in T.serial(n_c16):
                                        T.copy(
                                            pieces_ub[half, c16 * 16 : (c16 + 1) * 16, 0:NBH],
                                            PIECES[g, half, c16 * 16 : (c16 + 1) * 16, 0:NBH],
                                        )
                                for q_i in T.serial(ql):
                                    for c16 in T.serial(n_c16):
                                        T.copy(
                                            mask_ub[q_i, c16 * 2048 : (c16 + 1) * 2048],
                                            MASK[g, q_i, c16 * 2048 : (c16 + 1) * 2048],
                                        )
                            else:
                                T.ascend_set_flag("S_MTE3", 0)
                                T.ascend_wait_flag("S_MTE3", 0)
                                T.copy(hdr_ub, HDR[g, 0:8])
                        else:
                            T.ascend_set_flag("S_MTE3", 0)
                            T.ascend_wait_flag("S_MTE3", 0)
                            T.copy(hdr_ub, HDR[g, 0:8])
                        T.ascend_set_flag("MTE3_S", 0)
                        T.ascend_wait_flag("MTE3_S", 0)
        return kern_stage2_decode_block4
    return mk


make_kernel_stage2_decode = make_stage2_kernel
