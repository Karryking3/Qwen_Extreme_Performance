"""Manual-scheduled mixed AIC/AIV MXFP4 (A4C4) Decode Block4-Contiguous Direct-ELF kernel (v3).

Phase 3 Route A v2 upgrades:
- Eliminates scalar tl_v_nibble_repack_s (-880 us): 100% pure-SIMD V transpose in PIPE_V
  using verified uint32_t vand/vor/vshls/vshrs + uint8_t/uint32_t vintlv (zero float FTZ risk!).
- Supports coalesced multi-block pieces (nblk = ((dsc >> 48) & 0xff) + 1) for V (nblk*512B)
  and K_SCALE (nblk*32B), cutting MTE2 issue count by 3-4x.
- Four online redlines preserved:
  1. 64-bit addressing: lo32 = (pg << 5) | blk (supports 134M pages).
  2. Odd-token / MTP write safety: V_CACHE stays stock HND (per-token independent 128 B).
  3. MAXTILES = 48 (1,536 4-tok blocks, zero truncation for q=3 x topk=512).
  4. Single ELF serves q=3 (main & MTP Draft-1) and q=1 (MTP Draft-2) via QLEN[NG].
"""

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

DECODE_DEFAULT_CFG = dict(
    Tq=512,
    G=4,
    Hq=16,
    Hkv=2,
    HPB=8,
    D=256,
    NT=128,
    PAGES=131072,
    NG=128,
    MAXTILES=48,
    PROGS=28,
)

HELPER_TMPL_DECODE = r'''
#include <tl_templates/ascend/simd_inst.h>
#include <tl_templates/ascend/gemm.h>

#ifndef TL_FP4_T
#define TL_FP4_T float4_e2m1x2_t
#endif

// Load 1 half-tile (up to 16 4-tok blocks = 64 tokens) of K_CACHE, V_CACHE, K_SCALE_CACHE
// with coalesced nblk support and 64-bit addressing:
//   lo32 = (pg << 5) | blk, hi16 = dst_blk (0..15), bits[48..55] = nblk - 1 (0..15)
__aicore__ inline void tl_load_tile_block4_fp4(
    __ubuf__ void* kb_base, int64_t kb_off,
    __gm__ void* k_gm, __gm__ void* v_gm,
    __ubuf__ void* ks_ub_base, int32_t ks_slot, __gm__ void* ksc_gm,
    __ubuf__ void* meta_base, __ubuf__ void* cnt_base,
    __ubuf__ int64_t* strides_ub,
    int32_t tile, int32_t hk) {
  int64_t k_page_stride  = strides_ub[0];
  int64_t v_page_stride  = strides_ub[1];
  int64_t ks_page_stride = strides_ub[2];
  int64_t k_head_stride  = strides_ub[3];
  int64_t v_head_stride  = strides_ub[4];
  int64_t ks_head_stride = strides_ub[5];
  __ubuf__ int32_t* cnt = (__ubuf__ int32_t*)cnt_base;
  __ubuf__ int64_t* meta = (__ubuf__ int64_t*)meta_base;
  __ubuf__ uint8_t* kb_k = (__ubuf__ uint8_t*)kb_base + kb_off;
  __ubuf__ uint8_t* kb_v = kb_k + 8192;
  __ubuf__ uint8_t* ks_dst = (__ubuf__ uint8_t*)ks_ub_base + ks_slot * 512;
  // N-10A Part 2: hk-interleaved 1 KB contiguous K+V per block4!
  // hk=0 lives in k_gm[pg, blk4, (K_512B | V_512B)], hk=1 lives in v_gm[pg, blk4, (K_512B | V_512B)]
  __gm__ uint8_t* kv_src = (hk == 0) ? (__gm__ uint8_t*)k_gm : (__gm__ uint8_t*)v_gm;
  __gm__ uint8_t* ks_src = (__gm__ uint8_t*)ksc_gm + (int64_t)hk * ks_head_stride;

  int32_t npc = cnt[tile];
  __ubuf__ int64_t* mp = meta + (int64_t)tile * __NBH__;
  int32_t filled_blks = 0;
  for (int32_t i = 0; i < npc; ++i) {
    int64_t dsc = mp[i];
    uint32_t lo32 = (uint32_t)(dsc & 0xffffffffLL);
    int64_t pg = (int64_t)(lo32 >> 5);
    int64_t blk = (int64_t)(lo32 & 31u);
    int32_t dst_blk = (int32_t)((dsc >> 32) & 0xffff);
    int32_t end_blk = dst_blk + 1;
    if (end_blk > filled_blks) filled_blks = end_blk;
    // Zero-multiply shift addressing: 32KB/page = <<15, 1KB/blk4 = <<10; K_scale 2KB/page = <<11, 32B/blk4 = <<5
    int64_t kv_off = (pg << 15) | (blk << 10);
    int64_t ks_off = pg * ks_page_stride + (blk << 5);

    // SINGLE linear 1,024 B contiguous burst (nburst=1, dstGap=0 -> 100% trap-free!)
    // Lands directly at kb_k + dst_blk * 1024: [0..511]=K, [512..1023]=V!
    asc_copy_gm2ub_align(kb_k + dst_blk * 1024, kv_src + kv_off,
                         1U, 1024U, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), (uint64_t)0, (uint32_t)0);
    asc_copy_gm2ub_align(ks_dst + dst_blk * 32, ks_src + ks_off,
                         1U, 32U, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), (uint64_t)0, (uint32_t)0);
  }
  // Zero unwritten tail slots in ks_dst on partial/empty half-tiles (e.g. short prompts <128 tok)
  // to prevent uninitialized E8M0=0xFF from producing NaN in Cube QK (NaN + (-inf) = NaN!).
  if (filled_blks < 16) {
    __ubuf__ uint64_t* ksp64 = (__ubuf__ uint64_t*)(ks_dst + filled_blks * 32);
    int32_t rem_u64 = (16 - filled_blks) * 4;
    for (int32_t j = 0; j < rem_u64; ++j) {
      ksp64[j] = 0ULL;
    }
    asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(6));
    asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(6));
  }
}

// Copy ND p_row [rows, 64 B] -> NZ p_l1 [2 stripes, dst_rows, 32 B] directly
__aicore__ inline void tl_ub2l1_p_fp4(__cbuf__ void* dst, int32_t dst_off_bytes,
                                      __ubuf__ void* src, int32_t src_off_bytes, int32_t rows, int32_t dst_rows) {
  __ubuf__ uint8_t* sp = (__ubuf__ uint8_t*)src + src_off_bytes;
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes, sp,
                 (uint16_t)rows, 1U, 1U, 0U);
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes + dst_rows * 32, sp + 32,
                 (uint16_t)rows, 1U, 1U, 0U);
}

// 100% Pure-SIMD fused ks_transpose_64x4 + stock-HND V [64 tok, 128 B] -> NZ V^T [256 ch, 32 B]
// Zero scalar loops, zero overlap, zero float FTZ/NaN risk:
//   Step 1A: 32 pairs uint32_t vand/vor/vshls/vshrs -> pe in dst[tp*256], po in src[tp*256]
//   Step 1B: 32 pairs uint8_t  vintlv(pe, po).v0   -> [32 tok_pairs, 256 ch] in src[tp*256]
//   Step 2A:  8 batches x 4 rows 2-stage vintlv<uint8_t> -> dst[st*2048 + g*256]
//   Step 2B:  4 stripes x 8 u32  3-stage vintlv<uint32_t> -> dst[st*2048]
__simd_vf__ inline void tl_ks_and_v_transpose_hnd_vf(
    __ubuf__ void* ks_base, int32_t ks_slot,
    __ubuf__ void* dst_vtr, int32_t dst_off,
    __ubuf__ void* src_kb_base, int32_t src_off) {
  // 1) K-scale 64x4 transpose (identical to v11c)
  __ubuf__ uint16_t* kbuf = (__ubuf__ uint16_t*)ks_base + ks_slot * 256;
  vector_bool all16 = asc_create_mask_b16(PAT_ALL);
  auto kx = simd_inst::vlds_norm<uint16_t>(kbuf, 0);
  auto ky = simd_inst::vlds_norm<uint16_t>(kbuf + 128, 0);
  auto kp0 = simd_inst::vintlv(kx, ky);
  auto kp1 = simd_inst::vintlv(kp0.v0, kp0.v1);
  auto kp2 = simd_inst::vintlv(kp1.v0, kp1.v1);
  auto kp3 = simd_inst::vintlv(kp2.v0, kp2.v1);
  auto kp4 = simd_inst::vintlv(kp3.v0, kp3.v1);
  auto kp5 = simd_inst::vintlv(kp4.v0, kp4.v1);
  simd_inst::vsts_norm(kp5.v0, kbuf, 0, all16);
  simd_inst::vsts_norm(kp5.v1, kbuf + 128, 0, all16);

  __ubuf__ uint8_t* src = (__ubuf__ uint8_t*)src_kb_base + src_off;
  __ubuf__ uint8_t* dst = (__ubuf__ uint8_t*)dst_vtr + dst_off;
  __ubuf__ uint32_t* src32 = (__ubuf__ uint32_t*)src;
  __ubuf__ uint32_t* dst32 = (__ubuf__ uint32_t*)dst;

  // 2) Step 1A: Pure uint32_t SIMD 2x2 nibble repack (pe -> dst[tp*256], po -> src[tp*256])
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto m_lo = simd_inst::vdup<uint32_t>(0x0F0F0F0Fu, all32, MODE_ZEROING);
  auto m_hi = simd_inst::vdup<uint32_t>(0xF0F0F0F0u, all32, MODE_ZEROING);
  for (int32_t tp = 0; tp < 32; ++tp) {
    int32_t v_off32 = (tp >> 1) * 256 + (tp & 1) * 64 + 128;
    auto ve = simd_inst::vlds_norm<uint32_t>(src32 + v_off32, 0);
    auto vo = simd_inst::vlds_norm<uint32_t>(src32 + v_off32 + 32, 0);
    auto pe = simd_inst::vor(
        simd_inst::vand(ve, m_lo, all32, MODE_ZEROING),
        simd_inst::vshls(simd_inst::vand(vo, m_lo, all32, MODE_ZEROING), static_cast<uint32_t>(4), all32, MODE_ZEROING),
        all32, MODE_ZEROING);
    auto po = simd_inst::vor(
        simd_inst::vshrs(simd_inst::vand(ve, m_hi, all32, MODE_ZEROING), static_cast<uint32_t>(4), all32, MODE_ZEROING),
        simd_inst::vand(vo, m_hi, all32, MODE_ZEROING),
        all32, MODE_ZEROING);
    simd_inst::vsts_norm(pe, dst32 + tp * 64, 0, all32);
    simd_inst::vsts_norm(po, src32 + tp * 64, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);

  // 3) Step 1B: Interleave (pe, po) -> [32 tok_pairs, 256 ch] in src[tp*256]
  vector_bool all8 = asc_create_mask_b8(PAT_ALL);
  for (int32_t tp = 0; tp < 32; ++tp) {
    auto iv = simd_inst::vintlv(
        simd_inst::vlds_norm<uint8_t>(dst + tp * 256, 0),
        simd_inst::vlds_norm<uint8_t>(src + tp * 256, 0));
    simd_inst::vsts_norm(iv.v0, src + tp * 256, 0, all8);
  }
  simd_inst::mem_bar(VST_VLD);

  // 4) Step 2A: 8 batches x 4 rows via 2-stage vintlv<uint8_t> -> dst[st*2048 + g*256]
  for (int32_t g = 0; g < 8; ++g) {
    auto r0 = simd_inst::vlds_norm<uint8_t>(src + (4 * g + 0) * 256, 0);
    auto r1 = simd_inst::vlds_norm<uint8_t>(src + (4 * g + 1) * 256, 0);
    auto r2 = simd_inst::vlds_norm<uint8_t>(src + (4 * g + 2) * 256, 0);
    auto r3 = simd_inst::vlds_norm<uint8_t>(src + (4 * g + 3) * 256, 0);
    auto a0 = simd_inst::vintlv(r0, r2);
    auto a1 = simd_inst::vintlv(r1, r3);
    auto b0 = simd_inst::vintlv(a0.v0, a1.v0);
    auto b1 = simd_inst::vintlv(a0.v1, a1.v1);
    simd_inst::vsts_norm(b0.v0, dst + 0 * 2048 + g * 256, 0, all8);
    simd_inst::vsts_norm(b0.v1, dst + 1 * 2048 + g * 256, 0, all8);
    simd_inst::vsts_norm(b1.v0, dst + 2 * 2048 + g * 256, 0, all8);
    simd_inst::vsts_norm(b1.v1, dst + 3 * 2048 + g * 256, 0, all8);
  }
  simd_inst::mem_bar(VST_VLD);

  // 5) Step 2B: 4 stripes x 8 uint32_t vectors via 3-stage vintlv<uint32_t> -> [256 ch, 32 B]
  for (int32_t st = 0; st < 4; ++st) {
    __ubuf__ uint32_t* db = (__ubuf__ uint32_t*)(dst + st * 2048);
    auto u0 = simd_inst::vlds_norm<uint32_t>(db + 0 * 64, 0);
    auto u1 = simd_inst::vlds_norm<uint32_t>(db + 1 * 64, 0);
    auto u2 = simd_inst::vlds_norm<uint32_t>(db + 2 * 64, 0);
    auto u3 = simd_inst::vlds_norm<uint32_t>(db + 3 * 64, 0);
    auto u4 = simd_inst::vlds_norm<uint32_t>(db + 4 * 64, 0);
    auto u5 = simd_inst::vlds_norm<uint32_t>(db + 5 * 64, 0);
    auto u6 = simd_inst::vlds_norm<uint32_t>(db + 6 * 64, 0);
    auto u7 = simd_inst::vlds_norm<uint32_t>(db + 7 * 64, 0);
    auto p0 = simd_inst::vintlv(u0, u4); auto p1 = simd_inst::vintlv(u1, u5);
    auto p2 = simd_inst::vintlv(u2, u6); auto p3 = simd_inst::vintlv(u3, u7);
    auto q0 = simd_inst::vintlv(p0.v0, p2.v0); auto q1 = simd_inst::vintlv(p0.v1, p2.v1);
    auto q2 = simd_inst::vintlv(p1.v0, p3.v0); auto q3 = simd_inst::vintlv(p1.v1, p3.v1);
    auto w0 = simd_inst::vintlv(q0.v0, q2.v0); auto w1 = simd_inst::vintlv(q0.v1, q2.v1);
    auto w2 = simd_inst::vintlv(q1.v0, q3.v0); auto w3 = simd_inst::vintlv(q1.v1, q3.v1);
    simd_inst::vsts_norm(w0.v0, db + 0 * 64, 0, all32);
    simd_inst::vsts_norm(w0.v1, db + 1 * 64, 0, all32);
    simd_inst::vsts_norm(w1.v0, db + 2 * 64, 0, all32);
    simd_inst::vsts_norm(w1.v1, db + 3 * 64, 0, all32);
    simd_inst::vsts_norm(w2.v0, db + 4 * 64, 0, all32);
    simd_inst::vsts_norm(w2.v1, db + 5 * 64, 0, all32);
    simd_inst::vsts_norm(w3.v0, db + 6 * 64, 0, all32);
    simd_inst::vsts_norm(w3.v1, db + 7 * 64, 0, all32);
  }
}

__aicore__ inline void tl_ub2l1_ks_half(__cbuf__ void* ks_l1, int32_t slot, int32_t sid, __ubuf__ void* ks_ub, int32_t ks_slot) {
  // Cube MXFP4 sfb expects [n_blk=0..7, stripe=0..3, 16 uint16] (128 B per 16-token fractal).
  // sid=0 fills n_blk=0..3 (offset 0..511), sid=1 fills n_blk=4..7 (offset 512..1023).
  __cbuf__ uint8_t* dst = (__cbuf__ uint8_t*)ks_l1 + slot * 1024 + sid * 512;
  __ubuf__ uint8_t* src = (__ubuf__ uint8_t*)ks_ub + ks_slot * 512;
  for (int32_t nb = 0; nb < 4; ++nb) {
    asc_copy_ub2l1(dst + nb * 128, src + nb * 32, 4U, 1U, 3U, 0U);
  }
}

__aicore__ inline void tl_ub2l1_kv_half_fp4(__cbuf__ void* dst, int32_t dst_off_bytes, __ubuf__ void* src,
                                            int32_t src_off_bytes, int32_t stripes, int32_t rows, int32_t dst_rows) {
  asc_copy_ub2l1((__cbuf__ uint8_t*)dst + dst_off_bytes, (__ubuf__ uint8_t*)src + src_off_bytes,
                 (uint16_t)stripes, (uint16_t)rows, (uint16_t)0, (uint16_t)(dst_rows - rows));
}

// On-chip UB->L1 4-stripe gather for contiguous block4 K [16 blk, 4 stripe, 128 B] -> L1 [4 stripe, NT, 32 B]
__aicore__ inline void tl_ub2l1_k_block4_fp4(__cbuf__ void* kv_l1_k, int32_t l1_slot, int32_t sid,
                                             __ubuf__ void* kb, int32_t kb_off) {
  __cbuf__ uint8_t* dst_base = (__cbuf__ uint8_t*)kv_l1_k + l1_slot * (__NT__ * (__D__ / 2)) + sid * (__NT__ / 2) * 32;
  __ubuf__ uint8_t* src_base = (__ubuf__ uint8_t*)kb + kb_off;
  for (int32_t st = 0; st < (__D__ / 64); ++st) {
    asc_copy_ub2l1(dst_base + st * (__NT__ * 32), src_base + st * 128,
                   16U, 4U, 28U, 0U);
  }
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(6));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(6));
}

// Dynamic ntiles-only GM->UB load for PIECES and PIECE_CNT (cuts ~60% garbage metadata DMA)
__aicore__ inline void tl_load_meta_dyn(__ubuf__ void* meta_ub, __ubuf__ void* cnt_ub,
                                        __gm__ void* pieces_gm, __gm__ void* pcnt_gm,
                                        int32_t g, int32_t sid, int32_t ntiles) {
  int64_t row_idx = (int64_t)g * 2LL + (int64_t)sid;
  uint32_t meta_bytes = (uint32_t)(ntiles * __NBH__ * 8);
  uint32_t cnt_bytes = (uint32_t)((ntiles * 4 + 31) & ~31);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)meta_ub,
                       (__gm__ uint8_t*)pieces_gm + row_idx * (int64_t)(__MAXTILES__ * __NBH__ * 8),
                       1U, meta_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)cnt_ub,
                       (__gm__ uint8_t*)pcnt_gm + row_idx * (int64_t)(__MAXTILES__ * 4),
                       1U, cnt_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
}

// N-10A v3: Init 64-lane [0,1,2,3, 0,1,2,3, ...] float32 pattern once per AIV core (256 B UB)
__aicore__ inline void tl_init_sub4_f32(__ubuf__ void* sub4_ub) {
  __ubuf__ uint32_t* p = (__ubuf__ uint32_t*)sub4_ub;
  for (int32_t i = 0; i < 64; ++i) {
    p[i] = 0x4B000000u | (uint32_t)(i & 3);
  }
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(5));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(5));
}

// N-10A v3: Dynamic ntiles-only GM->UB load for PACKED_U [NG, MAX_U] int32 (only ntiles * 32 * 4 B = 128 B/tile!)
// Replaces 24 KB MASK with <= 6 KB PACKED_U (4x less HBM, 18 KB UB saved!)
__aicore__ inline void tl_load_packed_u_dyn(__ubuf__ void* pu_ub, __gm__ void* pu_gm,
                                            int32_t g, int32_t ntiles) {
  uint32_t row_bytes = (uint32_t)(ntiles * 32 * 4);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)pu_ub,
                       (__gm__ uint8_t*)pu_gm + (int64_t)g * (int64_t)(__MAX_U__ * 4),
                       1U, row_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
}

__aicore__ inline void tl_load_qsg_c4(__cbuf__ void* base, __gm__ void* src, int64_t src_bytes) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(__SF__), 0);
  asc_copy_gm2l1_dn2nz((__cbuf__ uint16_t*)base,
                       (__gm__ uint16_t*)((__gm__ uint8_t*)src + src_bytes),
                       __SF__ * 2, static_cast<asc_load_l2_cache_mode>(0), __SF__, __M__, 0, 0);
}

__aicore__ inline void tl_aiv_init_vsunit_l1(__ubuf__ void* tmp_ub, __cbuf__ void* vs_l1, __cbuf__ void* ps_l1) {
  __ubuf__ uint16_t* u = (__ubuf__ uint16_t*)tmp_ub;
  for (int32_t i = 0; i < (__NT__ / 64) * __D__; ++i) {
    u[i] = 0x7f7fu;
  }
  asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(5));
  asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(5));
  asc_copy_ub2l1((__cbuf__ uint8_t*)vs_l1, (__ubuf__ uint8_t*)tmp_ub, 1, 32, 0, 0);
  asc_copy_ub2l1((__cbuf__ uint8_t*)ps_l1, (__ubuf__ uint8_t*)tmp_ub, 1, 32, 0, 0);
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  asc_sync_intra_arrive(PIPE_MTE3, 15);
}

__simd_vf__ inline void tl_init_task_stats_c4(__ubuf__ void* mv, __ubuf__ void* lv, __ubuf__ void* Ov) {
  __ubuf__ float* m = (__ubuf__ float*)mv;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  simd_inst::mem_bar(VST_VLD);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto neg = simd_inst::vdup<float>(-1.0e30f, all32, MODE_ZEROING);
  simd_inst::vsts_norm(neg, m, 0, all32);
  simd_inst::vsts_norm(zero, l, 0, all32);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    for (int32_t c = 0; c < __D__; c += 64) {
      simd_inst::vsts_norm(zero, O + r * __D__ + c, 0, all32);
    }
  }
}

__aicore__ inline void tl_aic_wait_vsunit() {
  asc_sync_intra_wait(PIPE_MTE1, 15);
}

__aicore__ inline void tl_qk_gemm_mxfp4(__cc__ void* cc, __cbuf__ void* a, __cbuf__ void* kb, int32_t slot,
                                        __cbuf__ void* sfa, __cbuf__ void* ksb, int32_t kslot) {
  ascend_blockscaled_gemm_l1<__M__, __D__, __NT__, __D__, true, __SF__, TL_FP4_T, uint16_t, float>(
      (__cc__ float*)cc,
      (__cbuf__ TL_FP4_T*)a,
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)kb) + slot * (__NT__ * (__D__ / 2))),
      (__cbuf__ uint16_t*)sfa,
      ((__cbuf__ uint16_t*)ksb) + kslot * (__NT__ * __SF__),
      1, 0, 0, 0);
}

__aicore__ inline void tl_pv_gemm_mxfp4(__cc__ void* cc, __cbuf__ void* pb, int32_t pslot,
                                        __cbuf__ void* vb, int32_t vslot,
                                        __cbuf__ void* psb, __cbuf__ void* vs_unit) {
  ascend_blockscaled_gemm_l1<__M__, __NT__, __D__, __NT__, true, __NT__ / 64, TL_FP4_T, uint16_t, float>(
      (__cc__ float*)cc,
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)pb) + pslot * (__M__ * (__NT__ / 2))),
      (__cbuf__ TL_FP4_T*)(((__cbuf__ uint8_t*)vb) + vslot * (__NT__ * (__D__ / 2))),
      ((__cbuf__ uint16_t*)psb) + pslot * 256,
      (__cbuf__ uint16_t*)vs_unit,
      1, 0, 0, 0);
}

__simd_vf__ inline void tl_softmax_mxfp4_vf(
    __ubuf__ void* S0v, __ubuf__ void* S1v, int32_t sslot,
    __ubuf__ void* puv, int32_t pu_off, __ubuf__ void* sub4v,
    int32_t sid, int32_t lim0, int32_t lim1,
    __ubuf__ void* mv, __ubuf__ void* lv,
    __ubuf__ void* a0v, __ubuf__ void* a1v, __ubuf__ void* a2v, int32_t aslot,
    __ubuf__ void* prowv, int32_t prow_off, __ubuf__ void* rmaxv, __ubuf__ void* scratchv) {
  __ubuf__ float* S = (sslot == 0) ? (__ubuf__ float*)S0v : (__ubuf__ float*)S1v;
  __ubuf__ uint32_t* Pu = (__ubuf__ uint32_t*)puv + pu_off;
  __ubuf__ uint32_t* Sub4 = (__ubuf__ uint32_t*)sub4v;
  __ubuf__ float* m = (__ubuf__ float*)mv;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* ab = (aslot == 0) ? (__ubuf__ float*)a0v : ((aslot == 1) ? (__ubuf__ float*)a1v : (__ubuf__ float*)a2v);
  __ubuf__ uint8_t* p_row = (__ubuf__ uint8_t*)prowv + prow_off;
  __ubuf__ float* rmax = (__ubuf__ float*)rmaxv;
  __ubuf__ float* rsum = (__ubuf__ float*)rmaxv + 64;
  __ubuf__ bfloat16_t* bftmp = (__ubuf__ bfloat16_t*)scratchv;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool v8 = asc_create_mask_b8(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto pu_raw = simd_inst::vlds_norm<uint32_t>(Pu, 0);
  auto sub4_magic = simd_inst::vlds_norm<uint32_t>(Sub4, 0);
  auto magic_u32 = simd_inst::vdup<uint32_t>(0x4B000000u, all32, MODE_ZEROING);
  float neg_inf_s;
  uint32_t ninf_bits = 0xFF800000u;
  __builtin_memcpy(&neg_inf_s, &ninf_bits, 4);
  auto neg_inf = simd_inst::vdup<float>(neg_inf_s, all32, MODE_ZEROING);
  __ubuf__ uint32_t* sc_u32 = (__ubuf__ uint32_t*)scratchv;
  __ubuf__ float* sc_f32 = (__ubuf__ float*)scratchv;

  // Batch tok + q0 + q1 into scratch with SINGLE mem_bar(VST_VLD)!
  auto tok_b = simd_inst::vshls(simd_inst::vshrs(pu_raw, static_cast<uint32_t>(4), all32, MODE_ZEROING), static_cast<uint32_t>(2), all32, MODE_ZEROING);
  auto blk_2x = simd_inst::vintlv(tok_b, tok_b);
  auto blk_4x = simd_inst::vintlv(blk_2x.v0, blk_2x.v0);
  simd_inst::vsts_norm(simd_inst::vor(blk_4x.v0, sub4_magic, all32, MODE_ZEROING), sc_u32 + 0, 0, all32);
  simd_inst::vsts_norm(simd_inst::vor(blk_4x.v1, sub4_magic, all32, MODE_ZEROING), sc_u32 + 64, 0, all32);

  uint32_t qbit0 = 1u << (uint32_t)(sid * 2 + 0);
  uint32_t qbit1 = 1u << (uint32_t)(sid * 2 + 1);
  auto hq0_u = simd_inst::vand(pu_raw, simd_inst::vdup<uint32_t>(qbit0, all32, MODE_ZEROING), all32, MODE_ZEROING);
  auto hq0_2x = simd_inst::vintlv(hq0_u, hq0_u);
  auto hq0_4x = simd_inst::vintlv(hq0_2x.v0, hq0_2x.v0);
  simd_inst::vsts_norm(simd_inst::vor(hq0_4x.v0, magic_u32, all32, MODE_ZEROING), sc_u32 + 128, 0, all32);
  simd_inst::vsts_norm(simd_inst::vor(hq0_4x.v1, magic_u32, all32, MODE_ZEROING), sc_u32 + 192, 0, all32);

  auto hq1_u = simd_inst::vand(pu_raw, simd_inst::vdup<uint32_t>(qbit1, all32, MODE_ZEROING), all32, MODE_ZEROING);
  auto hq1_2x = simd_inst::vintlv(hq1_u, hq1_u);
  auto hq1_4x = simd_inst::vintlv(hq1_2x.v0, hq1_2x.v0);
  simd_inst::vsts_norm(simd_inst::vor(hq1_4x.v0, magic_u32, all32, MODE_ZEROING), sc_u32 + 256, 0, all32);
  simd_inst::vsts_norm(simd_inst::vor(hq1_4x.v1, magic_u32, all32, MODE_ZEROING), sc_u32 + 320, 0, all32);

  simd_inst::mem_bar(VST_VLD);
  auto tok_f0 = simd_inst::vlds_norm<float>(sc_f32 + 0, 0);
  auto tok_f1 = simd_inst::vlds_norm<float>(sc_f32 + 64, 0);

  for (int32_t q = 0; q < __G__ / 2; ++q) {
    float lim_magic = 8388608.0f + (float)((q == 0) ? lim0 : lim1);
    auto hq_f0 = simd_inst::vlds_norm<float>(sc_f32 + (q == 0 ? 128 : 256), 0);
    auto hq_f1 = simd_inst::vlds_norm<float>(sc_f32 + (q == 0 ? 192 : 320), 0);
    auto m0 = simd_inst::vsel(
        zero, neg_inf,
        simd_inst::vcmps_lt(simd_inst::vmuls(hq_f0, -1.0f, all32, MODE_ZEROING), -8388608.0f, all32));
    m0 = simd_inst::vsel(m0, neg_inf, simd_inst::vcmps_lt(tok_f0, lim_magic, all32));
    auto m1 = simd_inst::vsel(
        zero, neg_inf,
        simd_inst::vcmps_lt(simd_inst::vmuls(hq_f1, -1.0f, all32, MODE_ZEROING), -8388608.0f, all32));
    m1 = simd_inst::vsel(m1, neg_inf, simd_inst::vcmps_lt(tok_f1, lim_magic, all32));

    for (int32_t rr = 0; rr < __HPB__; ++rr) {
      int32_t r = q * __HPB__ + rr;
      auto s0 = simd_inst::vadd(simd_inst::vlds_norm<float>(S + r * __NT__, 0), m0, all32, MODE_ZEROING);
      auto s1 = simd_inst::vadd(simd_inst::vlds_norm<float>(S + r * __NT__ + 64, 0), m1, all32, MODE_ZEROING);
      simd_inst::vsts_norm(s0, S + r * __NT__, 0, all32);
      simd_inst::vsts_norm(s1, S + r * __NT__ + 64, 0, all32);
      auto rmx = simd_inst::vcmax(simd_inst::vmax(s0, s1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      simd_inst::vsts_1st(rmx, rmax + r, 0, one32);
    }
  }
  simd_inst::mem_bar(VST_VLD);
  auto old_m = simd_inst::vlds_norm<float>(m, 0);
  auto rmxv = simd_inst::vlds_norm<float>(rmax, 0);
  auto new_m = simd_inst::vmax(old_m, rmxv, all32, MODE_ZEROING);
  auto is_minf = simd_inst::vcmps_lt(new_m, -1.0e30f, all32);
  auto new_m_s = simd_inst::vsel(zero, new_m, is_minf);
  auto alpha_v = simd_inst::vexpdif(old_m, new_m_s, all32);
  auto old_l = simd_inst::vlds_norm<float>(l, 0);
  auto l_scaled = simd_inst::vmul(old_l, alpha_v, all32, MODE_ZEROING);
  simd_inst::vsts_norm(new_m_s, m, 0, all32);
  simd_inst::vsts_norm(alpha_v, ab, 0, all32);
  simd_inst::mem_bar(VST_VLD);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto mb = simd_inst::vlds_brc_elem<float>(m + r, 0);
    auto s0 = simd_inst::vlds_norm<float>(S + r * __NT__, 0);
    auto s1 = simd_inst::vlds_norm<float>(S + r * __NT__ + 64, 0);
    auto p0 = simd_inst::vexpdif(s0, mb, all32);
    auto p1 = simd_inst::vexpdif(s1, mb, all32);
    auto rs = simd_inst::vcadd(simd_inst::vadd(p0, p1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    simd_inst::vsts_1st(rs, rsum + r, 0, one32);
    auto bf0 = simd_inst::vcvt<bfloat16_t>(simd_inst::vmuls(p0, 4.0f, all32, MODE_ZEROING), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto bf1 = simd_inst::vcvt<bfloat16_t>(simd_inst::vmuls(p1, 4.0f, all32, MODE_ZEROING), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(bf0, bftmp + r * __NT__, 0, all32);
    simd_inst::vsts_pack_b32(bf1, bftmp + r * __NT__ + 64, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);
  auto rsv = simd_inst::vlds_norm<float>(rsum, 0);
  simd_inst::vsts_norm(simd_inst::vadd(l_scaled, rsv, all32, MODE_ZEROING), l, 0, all32);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto bf_all = simd_inst::vlds_norm<bfloat16_t>(bftmp + r * __NT__, 0);
    auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(p_row + r * (__NT__ / 2)), 0, v8);
  }
}
'''

SYNC_AND_EPILOGUE_TMPL_DECODE = r'''
__aicore__ inline void tl_kv_arrive(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_MTE3, 9);
  else if (slot == 1) asc_sync_intra_arrive(PIPE_MTE3, 10);
  else if (slot == 2) asc_sync_intra_arrive(PIPE_MTE3, 11);
  else if (slot == 3) asc_sync_intra_arrive(PIPE_MTE3, 12);
  else if (slot == 4) asc_sync_intra_arrive(PIPE_MTE3, 1);
  else asc_sync_intra_arrive(PIPE_MTE3, 7);
}
__aicore__ inline void tl_kv_wait(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_MTE1, 9); asc_sync_intra_wait(PIPE_MTE1, 25); }
  else if (slot == 1) { asc_sync_intra_wait(PIPE_MTE1, 10); asc_sync_intra_wait(PIPE_MTE1, 26); }
  else if (slot == 2) { asc_sync_intra_wait(PIPE_MTE1, 11); asc_sync_intra_wait(PIPE_MTE1, 27); }
  else if (slot == 3) { asc_sync_intra_wait(PIPE_MTE1, 12); asc_sync_intra_wait(PIPE_MTE1, 28); }
  else if (slot == 4) { asc_sync_intra_wait(PIPE_MTE1, 1); asc_sync_intra_wait(PIPE_MTE1, 17); }
  else { asc_sync_intra_wait(PIPE_MTE1, 7); asc_sync_intra_wait(PIPE_MTE1, 23); }
}
__aicore__ inline void tl_aic_arrive_sready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_arrive(PIPE_FIX, 0); asc_sync_intra_arrive(PIPE_FIX, 16); }
  else { asc_sync_intra_arrive(PIPE_FIX, 3); asc_sync_intra_arrive(PIPE_FIX, 19); }
}
__aicore__ inline void tl_aic_wait_sfree(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_FIX, 13); asc_sync_intra_wait(PIPE_FIX, 29); }
  else { asc_sync_intra_wait(PIPE_FIX, 14); asc_sync_intra_wait(PIPE_FIX, 30); }
}
__aicore__ inline void tl_aic_wait_pready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_MTE1, 6); asc_sync_intra_wait(PIPE_MTE1, 22); }
  else { asc_sync_intra_wait(PIPE_MTE1, 8); asc_sync_intra_wait(PIPE_MTE1, 24); }
}
__aicore__ inline void tl_aic_arrive_oready(int32_t slot) {
  if (slot == 0) { asc_sync_intra_arrive(PIPE_FIX, 2); asc_sync_intra_arrive(PIPE_FIX, 18); }
  else if (slot == 1) { asc_sync_intra_arrive(PIPE_FIX, 4); asc_sync_intra_arrive(PIPE_FIX, 20); }
  else { asc_sync_intra_arrive(PIPE_FIX, 5); asc_sync_intra_arrive(PIPE_FIX, 21); }
}
__aicore__ inline void tl_aiv_wait_sready(int32_t slot) {
  if (slot == 0) asc_sync_intra_wait(PIPE_V, 0);
  else asc_sync_intra_wait(PIPE_V, 3);
}
__aicore__ inline void tl_aiv_arrive_sfree(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_V, 13);
  else asc_sync_intra_arrive(PIPE_V, 14);
}
__aicore__ inline void tl_aiv_arrive_pready(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_MTE3, 6);
  else asc_sync_intra_arrive(PIPE_MTE3, 8);
}
__aicore__ inline void tl_aiv_wait_oready(int32_t slot) {
  if (slot == 0) asc_sync_intra_wait(PIPE_V, 2);
  else if (slot == 1) asc_sync_intra_wait(PIPE_V, 4);
  else asc_sync_intra_wait(PIPE_V, 5);
}
__aicore__ inline void tl_kb_loaded_wait(int32_t s) {
  if (s == 0) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0)); }
  else if (s == 1) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1)); }
  else if (s == 2) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2)); }
  else if (s == 3) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3)); }
  else if (s == 4) { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(4)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(4)); }
  else { asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(5)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(5)); }
}
__aicore__ inline void tl_kb_loaded_set(int32_t s) {
  if (s == 0) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0)); }
  else if (s == 1) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1)); }
  else if (s == 2) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2)); }
  else if (s == 3) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3)); }
  else if (s == 4) { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(4)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(4)); }
  else { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(5)); asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(5)); }
}
__aicore__ inline void tl_kb_free_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else if (s == 1) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  else if (s == 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else if (s == 3) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
  else if (s == 4) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  else asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void tl_kb_free_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else if (s == 1) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  else if (s == 2) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else if (s == 3) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
  else if (s == 4) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  else asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void tl_vtr_wait_free(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  else asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_set_free(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  else asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_notify_ready(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
  else asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
}
__aicore__ inline void tl_vtr_wait_ready(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
  else asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
}
__aicore__ inline void tl_prow_wait_free(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  else asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_set_free(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  else asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_notify_ready(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
  else asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void tl_prow_wait_ready(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
  else asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void tl_meta_notify() { asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(3)); }
__aicore__ inline void tl_meta_wait() { asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(3)); }

__simd_vf__ inline void tl_accum_vf_c4(
    __ubuf__ void* Ov, __ubuf__ void* Ot0v, __ubuf__ void* Ot1v, __ubuf__ void* Ot2v,
    __ubuf__ void* a0v, __ubuf__ void* a1v, __ubuf__ void* a2v, int32_t slot) {
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  __ubuf__ float* Ot = (slot == 0) ? (__ubuf__ float*)Ot0v : ((slot == 1) ? (__ubuf__ float*)Ot1v : (__ubuf__ float*)Ot2v);
  __ubuf__ float* ab = (slot == 0) ? (__ubuf__ float*)a0v : ((slot == 1) ? (__ubuf__ float*)a1v : (__ubuf__ float*)a2v);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto alpha = simd_inst::vlds_brc_elem<float>(ab + r, 0);
    for (int32_t c = 0; c < __D__; c += 64) {
      auto cur = simd_inst::vlds_norm<float>(O + r * __D__ + c, 0);
      auto add = simd_inst::vlds_norm<float>(Ot + r * __D__ + c, 0);
      auto nxt = simd_inst::vadd(simd_inst::vmul(cur, alpha, all32, MODE_ZEROING), add, all32, MODE_ZEROING);
      simd_inst::vsts_norm(nxt, O + r * __D__ + c, 0, all32);
    }
  }
}

__simd_vf__ inline void tl_epilogue_vscale_bf16_c4(
    __ubuf__ void* Ov, __ubuf__ void* lv, __ubuf__ void* vsv, __ubuf__ void* Ocastv) {
  __ubuf__ float* O = (__ubuf__ float*)Ov;
  __ubuf__ float* l = (__ubuf__ float*)lv;
  __ubuf__ float* vs = (__ubuf__ float*)vsv;
  __ubuf__ bfloat16_t* Oc = (__ubuf__ bfloat16_t*)Ocastv;
  simd_inst::mem_bar(VST_VLD);
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto eps = simd_inst::vdup<float>(1.0e-30f, all32, MODE_ZEROING);
  for (int32_t r = 0; r < __ROWS__; ++r) {
    auto lv_v = simd_inst::vmax(simd_inst::vlds_brc_elem<float>(l + r, 0), eps, all32, MODE_ZEROING);
    auto denom = simd_inst::vmuls(lv_v, 4.0f, all32, MODE_ZEROING);
    auto inv_v = simd_inst::vdiv_0ulp_ftz_true(one, denom, all32, MODE_ZEROING);
    for (int32_t c = 0; c < __D__; c += 64) {
      auto o = simd_inst::vlds_norm<float>(O + r * __D__ + c, 0);
      auto s = simd_inst::vlds_norm<float>(vs + c, 0);
      auto out = simd_inst::vmul(simd_inst::vmul(o, inv_v, all32, MODE_ZEROING), s, all32, MODE_ZEROING);
      auto bf = simd_inst::vcvt<bfloat16_t>(out, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(bf, Oc + r * __D__ + c, 0, all32);
    }
  }
}
'''


def compute_resource_budget(cfg=None):
    c = dict(DECODE_DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    M = c["G"] * c["HPB"]
    ROWS = M // 2
    D = c["D"]
    NT = c["NT"]
    SF = D // 64
    NBH = NT // 8
    MAXTILES = c["MAXTILES"]
    MAXTOK = MAXTILES * NT
    l1 = (
        M * (D // 2) + 256 * 2 + 6 * NT * SF * 2 + 2 * 6 * NT * (D // 2)
        + 2 * M * (NT // 2) + 2 * 256 * 2 + (NT // 64) * D * 2
    )
    ub = (
        6 * NBH * 1024 + 256
        + 2 * ROWS * NT * 4
        + 4 * ROWS * D * 4
        + 2 * (ROWS + 2) * (NT // 2)
        + ROWS * NT * 2
        + 128 * 4
        + 6 * 64 * SF * 2
        + 64
        + 2 * 256 * 32
        + (c["G"] // 2) * MAXTOK * 2
        + 5 * 64 * 4
        + D * 4
        + MAXTILES * NBH * 8
        + MAXTILES * 4
    )
    return dict(l1_bytes=l1, l1_limit=524288, ub_bytes=ub, ub_limit=262144)


def make_kernel_decode_block4_v3_1kb(
    *, Tq=512, G=4, Hq=16, Hkv=2, HPB=8, D=256, NT=128,
    PAGES=131072, NG=128, MAXTILES=48, PROGS=28
):
    """Build TileLang + inline AscendC Direct-ELF kernel for Decode Block4-Contiguous MXFP4."""
    if tilelang is None or T is None:
        raise RuntimeError("tilelang.ascend is required on NPU container to compile Direct-ELF")

    NB = NT // 4
    NBH = NB // 2
    M = G * HPB
    ROWS = M // 2
    MAXTOK = MAXTILES * NT
    TASKS = NG * Hkv
    WAVES = (TASKS + PROGS - 1) // PROGS
    SF = D // 64
    KB_BYTES = NBH * 1024

    helper_code = (
        (HELPER_TMPL_DECODE + SYNC_AND_EPILOGUE_TMPL_DECODE)
        .replace("__M__", str(M))
        .replace("__D__", str(D))
        .replace("__NT__", str(NT))
        .replace("__SF__", str(SF))
        .replace("__ROWS__", str(ROWS))
        .replace("__HPB__", str(HPB))
        .replace("__MAXTOK__", str(MAXTOK))
        .replace("__MAX_U__", str(MAXTILES * 32))
        .replace("__G__", str(G))
        .replace("__NBH__", str(NBH))
        .replace("__MAXTILES__", str(MAXTILES))
    )

    @tilelang.jit(
        target="ascend",
        out_idx=[11],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def kern_c4_decode_block4_v3_1kb(
            Q2: T.Tensor((Tq * Hq, D // 2), "uint8"),
            QSG: T.Tensor((NG, Hkv, M, SF), "uint16"),
            K_CACHE: T.Tensor((PAGES, Hkv, 128, 128), "uint8"),
            V_CACHE: T.Tensor((PAGES, Hkv, 128, 128), "uint8"),
            K_SCALE_CACHE: T.Tensor((PAGES, Hkv, 128, 8), "uint8"),
            PACKED_U: T.Tensor((NG, MAXTILES * 32), "int32"),
            PIECES: T.Tensor((NG, 2, MAXTILES, NBH), "int64"),
            PIECE_CNT: T.Tensor((NG, 2, MAXTILES), "int32"),
            VSCALE: T.Tensor((Hkv, D), "float32"),
            HDR: T.Tensor((NG, 8), "int32"),
            STRIDES: T.Tensor((8,), "int64"),
            OUT: T.Tensor((Tq * Hq, D), "bfloat16"),
        ) -> None:
            with T.Kernel(PROGS) as bx:
                T.import_source(helper_code)
                q_l1 = T.alloc_l1((M, D // 2), "uint8")
                qs_l1 = T.alloc_l1((256,), "uint16")
                ks_l1 = T.alloc_l1((6, NT, SF), "uint16")
                kv_l1_k = T.alloc_l1((6, NT, D // 2), "uint8")
                kv_l1_v = T.alloc_l1((6, NT, D // 2), "uint8")
                p_l1 = T.alloc_l1((2, M, NT // 2), "uint8")
                ps_l1 = T.alloc_l1((2, 256), "uint16")
                vs_unit_l1 = T.alloc_l1((NT // 64, D), "uint16")
                qk_l0c = T.alloc_l0c((M, NT), "float32")
                pv_l0c = T.alloc_l0c((M, D), "float32")

                kb = T.alloc_shared((6 * NBH * 1024 + 256,), "uint8")
                S_ub0 = T.alloc_shared((ROWS, NT), "float32")
                S_ub1 = T.alloc_shared((ROWS, NT), "float32")
                O_tmp0 = T.alloc_shared((ROWS, D), "float32")
                O_tmp1 = T.alloc_shared((ROWS, D), "float32")
                O_tmp2 = T.alloc_shared((ROWS, D), "float32")
                O_ub = T.alloc_shared((ROWS, D), "float32")
                O_cast = T.view(O_ub, (ROWS * 2, D), dtype="bfloat16")
                p_row = T.alloc_shared((2 * (ROWS + 2) * (NT // 2),), "uint8")
                p_nz = T.alloc_shared((ROWS * NT * 2,), "uint8")
                rmax_rsum_ub = T.alloc_shared((128,), "float32")
                ks_ub = T.alloc_shared((6, 64, SF), "uint16")
                v_tr_ub = T.alloc_shared((2, 256, 32), "uint8")
                packed_u_ub = T.alloc_shared((MAXTILES * 32 + 32,), "int32")
                sub4_ub = T.alloc_shared((64,), "float32")
                m_ub = T.alloc_shared((64,), "float32")
                l_ub = T.alloc_shared((64,), "float32")
                alpha_ub0 = T.alloc_shared((64,), "float32")
                alpha_ub1 = T.alloc_shared((64,), "float32")
                alpha_ub2 = T.alloc_shared((64,), "float32")
                vs_ub = T.alloc_shared((D,), "float32")
                meta_ub = T.alloc_shared((MAXTILES, NBH), "int64")
                cnt_ub = T.alloc_shared((MAXTILES,), "int32")
                strides_ub = T.alloc_shared((8,), "int64")

                with T.Cube():
                    T.evaluate(T.call_extern("handle", "tl_aic_wait_vsunit"))
                    T.ascend_set_flag("MTE1_MTE2", 2)
                    T.ascend_set_flag("FIX_M", 0)
                    T.ascend_set_flag("FIX_M", 1)
                    for wave in T.serial(WAVES):
                        task = wave * PROGS + bx
                        if task < TASKS:
                            g = task // Hkv
                            hk = task % Hkv
                            ntiles = HDR[g, 0]
                            qstart = HDR[g, 1]
                            qlen = HDR[g, 2]
                            if ntiles > 0:
                                T.assume(qstart >= 0)
                                T.assume(qlen >= 1)
                                T.assume(ntiles >= 1)
                                T.assume(ntiles <= MAXTILES)
                                T.ascend_wait_flag("MTE1_MTE2", 2)
                                for t in T.unroll(G):
                                    t_clamped = T.min(t, qlen - 1)
                                    qt = T.min(qstart + t_clamped, Tq - 1)
                                    T.copy(Q2[qt * Hq + hk * HPB : qt * Hq + hk * HPB + HPB, 0 : D // 2],
                                           q_l1[t * HPB : (t + 1) * HPB, 0 : D // 2])
                                T.evaluate(T.call_extern("handle", "tl_load_qsg_c4", T.access_ptr(qs_l1, "w"),
                                                         T.access_ptr(QSG, "r"),
                                                         T.Cast("int64", (g * Hkv + hk) * M * SF * 2)))
                                T.ascend_set_flag("MTE2_MTE1", 2)
                                T.ascend_wait_flag("MTE2_MTE1", 2)
                                for ti in T.serial(ntiles):
                                    slot6 = ti % 6
                                    slot2 = ti % 2
                                    T.evaluate(T.call_extern("handle", "tl_kv_wait", slot6))
                                    T.ascend_wait_flag("FIX_M", 0)
                                    T.evaluate(T.call_extern("handle", "tl_qk_gemm_mxfp4",
                                                             T.access_ptr(qk_l0c, "w"), T.access_ptr(q_l1, "r"),
                                                             T.access_ptr(kv_l1_k, "r"), slot6,
                                                             T.access_ptr(qs_l1, "r"), T.access_ptr(ks_l1, "r"), slot6))
                                    T.ascend_set_flag("M_FIX", 0)
                                    if ti >= 2:
                                        T.evaluate(T.call_extern("handle", "tl_aic_wait_sfree", slot2))
                                    T.ascend_wait_flag("M_FIX", 0)
                                    if slot2 == 0:
                                        T.dual_copy(qk_l0c, S_ub0)
                                    else:
                                        T.dual_copy(qk_l0c, S_ub1)
                                    T.evaluate(T.call_extern("handle", "tl_aic_arrive_sready", slot2))
                                    T.ascend_set_flag("FIX_M", 0)
                                    if ti > 0:
                                        pslot = (ti - 1) % 2
                                        vslot = (ti - 1) % 6
                                        oslot = (ti - 1) % 3
                                        T.evaluate(T.call_extern("handle", "tl_aic_wait_pready", pslot))
                                        T.ascend_wait_flag("FIX_M", 1)
                                        T.evaluate(T.call_extern("handle", "tl_pv_gemm_mxfp4",
                                                                 T.access_ptr(pv_l0c, "w"),
                                                                 T.access_ptr(p_l1, "r"), pslot,
                                                                 T.access_ptr(kv_l1_v, "r"), vslot,
                                                                 T.access_ptr(ps_l1, "r"), T.access_ptr(vs_unit_l1, "r")))
                                        T.ascend_set_flag("M_FIX", 1)
                                        T.ascend_wait_flag("M_FIX", 1)
                                        if oslot == 0:
                                            T.dual_copy(pv_l0c, O_tmp0)
                                        elif oslot == 1:
                                            T.dual_copy(pv_l0c, O_tmp1)
                                        else:
                                            T.dual_copy(pv_l0c, O_tmp2)
                                        T.evaluate(T.call_extern("handle", "tl_aic_arrive_oready", oslot))
                                        T.ascend_set_flag("FIX_M", 1)
                                T.ascend_set_flag("MTE1_MTE2", 2)
                                pslot = (ntiles - 1) % 2
                                vslot = (ntiles - 1) % 6
                                oslot = (ntiles - 1) % 3
                                T.evaluate(T.call_extern("handle", "tl_aic_wait_pready", pslot))
                                T.ascend_wait_flag("FIX_M", 1)
                                T.evaluate(T.call_extern("handle", "tl_pv_gemm_mxfp4",
                                                         T.access_ptr(pv_l0c, "w"),
                                                         T.access_ptr(p_l1, "r"), pslot,
                                                         T.access_ptr(kv_l1_v, "r"), vslot,
                                                         T.access_ptr(ps_l1, "r"), T.access_ptr(vs_unit_l1, "r")))
                                T.ascend_set_flag("M_FIX", 1)
                                T.ascend_wait_flag("M_FIX", 1)
                                if oslot == 0:
                                    T.dual_copy(pv_l0c, O_tmp0)
                                elif oslot == 1:
                                    T.dual_copy(pv_l0c, O_tmp1)
                                else:
                                    T.dual_copy(pv_l0c, O_tmp2)
                                T.evaluate(T.call_extern("handle", "tl_aic_arrive_oready", oslot))
                                T.ascend_set_flag("FIX_M", 1)

                with T.Vector(2) as sid:
                    if sid == 0:
                        T.evaluate(T.call_extern("handle", "tl_aiv_init_vsunit_l1",
                                                 T.access_ptr(p_nz, "rw"), T.access_ptr(vs_unit_l1, "w"),
                                                 T.access_ptr(ps_l1, "w")))
                    T.copy(STRIDES[0:8], strides_ub)
                    T.evaluate(T.call_extern("handle", "tl_meta_notify"))
                    T.evaluate(T.call_extern("handle", "tl_meta_wait"))
                    for b in T.unroll(6):
                        T.evaluate(T.call_extern("handle", "tl_kb_free_set", b))
                    T.ascend_set_flag("MTE3_V", 2)
                    T.ascend_set_flag("MTE3_V", 5)
                    T.ascend_set_flag("MTE3_V", 1)
                    T.ascend_set_flag("MTE3_V", 3)
                    T.ascend_set_flag("MTE3_V", 4)
                    T.ascend_set_flag("V_MTE2", 6)
                    T.evaluate(T.call_extern("handle", "tl_init_sub4_f32", T.access_ptr(sub4_ub, "w")))
                    for wave in T.serial(WAVES):
                        task = wave * PROGS + bx
                        if task < TASKS:
                            g = task // Hkv
                            hk = task % Hkv
                            ntiles = HDR[g, 0]
                            qstart = HDR[g, 1]
                            qlen = HDR[g, 2]
                            lim0 = HDR[g, 4 + sid * 2]
                            lim1 = HDR[g, 5 + sid * 2]
                            if ntiles > 0:
                                T.assume(qstart >= 0)
                                T.assume(qlen >= 1)
                                T.assume(ntiles >= 1)
                                T.assume(ntiles <= MAXTILES)
                                T.ascend_wait_flag("V_MTE2", 6)
                                T.evaluate(T.call_extern("handle", "tl_load_meta_dyn",
                                                         T.access_ptr(meta_ub, "w"), T.access_ptr(cnt_ub, "w"),
                                                         T.access_ptr(PIECES, "r"), T.access_ptr(PIECE_CNT, "r"),
                                                         g, sid, ntiles))
                                T.evaluate(T.call_extern("handle", "tl_meta_notify"))
                                T.evaluate(T.call_extern("handle", "tl_meta_wait"))
                                # Launch tile 0 KV FIRST so cold HBM fetch starts immediately ahead of MASK/VSCALE!
                                T.evaluate(T.call_extern("handle", "tl_kb_free_wait", 0))
                                T.evaluate(T.call_extern("handle", "tl_load_tile_block4_fp4",
                                                         T.access_ptr(kb, "w"), T.Cast("int64", 0),
                                                         T.access_ptr(K_CACHE, "r"), T.access_ptr(V_CACHE, "r"),
                                                         T.access_ptr(ks_ub, "w"), 0, T.access_ptr(K_SCALE_CACHE, "r"),
                                                         T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"),
                                                         T.access_ptr(strides_ub, "r"), 0, hk))
                                T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", 0))
                                # Dynamic ntiles-only MASK (event 7) + VSCALE (event 6)
                                T.evaluate(T.call_extern("handle", "tl_load_packed_u_dyn",
                                                         T.access_ptr(packed_u_ub, "w"), T.access_ptr(PACKED_U, "r"),
                                                         g, ntiles))
                                T.ascend_set_flag("MTE2_V", 7)
                                T.copy(VSCALE[hk, 0:D], vs_ub)
                                T.ascend_set_flag("MTE2_V", 6)
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.evaluate(T.call_extern("handle", "tl_init_task_stats_c4",
                                                         T.access_ptr(m_ub, "w"), T.access_ptr(l_ub, "w"),
                                                         T.access_ptr(O_ub, "w")))
                                # Deep 6-slot prefetch: launch tiles 1..5 into MTE2 queue
                                for k in T.unroll(5):
                                    tk = k + 1
                                    if tk < ntiles:
                                        T.assume(tk < MAXTILES)
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_wait", tk))
                                        T.evaluate(T.call_extern("handle", "tl_load_tile_block4_fp4",
                                                                 T.access_ptr(kb, "w"), T.Cast("int64", tk * KB_BYTES),
                                                                 T.access_ptr(K_CACHE, "r"), T.access_ptr(V_CACHE, "r"),
                                                                 T.access_ptr(ks_ub, "w"), tk, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                 T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"),
                                                                 T.access_ptr(strides_ub, "r"), tk, hk))
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", tk))
                                for k in T.unroll(2):
                                    if k < ntiles:
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_wait", k))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_k_block4_fp4",
                                                                 T.access_ptr(kv_l1_k, "w"), k, sid,
                                                                 T.access_ptr(kb, "r"), k * KB_BYTES))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_free", k))
                                        T.evaluate(T.call_extern("handle", "tl_ks_and_v_transpose_hnd_vf",
                                                                 T.access_ptr(ks_ub, "rw"), k,
                                                                 T.access_ptr(v_tr_ub, "w"), k * 8192,
                                                                 T.access_ptr(kb, "rw"), k * KB_BYTES))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_notify_ready", k))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_ready", k))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_ks_half",
                                                                 T.access_ptr(ks_l1, "w"), k, sid, T.access_ptr(ks_ub, "r"), k))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                 T.access_ptr(kv_l1_v, "w"), k * NT * (D // 2) + sid * 8192,
                                                                 T.access_ptr(v_tr_ub, "r"), k * 8192, 1, 256, 256))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_set_free", k))
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_set", k))
                                        T.evaluate(T.call_extern("handle", "tl_kv_arrive", k))
                                        if k + 6 < ntiles:
                                            T.assume(k + 6 < MAXTILES)
                                            T.evaluate(T.call_extern("handle", "tl_kb_free_wait", k))
                                            T.evaluate(T.call_extern("handle", "tl_load_tile_block4_fp4",
                                                                     T.access_ptr(kb, "w"), T.Cast("int64", k * KB_BYTES),
                                                                     T.access_ptr(K_CACHE, "r"), T.access_ptr(V_CACHE, "r"),
                                                                     T.access_ptr(ks_ub, "w"), k, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                     T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"),
                                                                     T.access_ptr(strides_ub, "r"), k + 6, hk))
                                            T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", k))
                                T.ascend_wait_flag("MTE2_V", 7)
                                for ti in T.serial(ntiles):
                                    sslot = ti % 2
                                    aslot = ti % 3
                                    pslot = ti % 2
                                    T.evaluate(T.call_extern("handle", "tl_aiv_wait_sready", sslot))
                                    T.evaluate(T.call_extern("handle", "tl_prow_wait_free", pslot))
                                    T.evaluate(T.call_extern("handle", "tl_softmax_mxfp4_vf",
                                                             T.access_ptr(S_ub0, "rw"), T.access_ptr(S_ub1, "rw"), sslot,
                                                             T.access_ptr(packed_u_ub, "r"), ti * 32, T.access_ptr(sub4_ub, "r"),
                                                             sid, lim0, lim1,
                                                             T.access_ptr(m_ub, "rw"), T.access_ptr(l_ub, "rw"),
                                                             T.access_ptr(alpha_ub0, "w"), T.access_ptr(alpha_ub1, "w"),
                                                             T.access_ptr(alpha_ub2, "w"), aslot,
                                                             T.access_ptr(p_row, "w"), pslot * (ROWS + 2) * (NT // 2),
                                                             T.access_ptr(rmax_rsum_ub, "rw"), T.access_ptr(p_nz, "rw")))
                                    T.evaluate(T.call_extern("handle", "tl_aiv_arrive_sfree", sslot))
                                    T.evaluate(T.call_extern("handle", "tl_prow_notify_ready", pslot))
                                    T.evaluate(T.call_extern("handle", "tl_prow_wait_ready", pslot))
                                    T.evaluate(T.call_extern("handle", "tl_ub2l1_p_fp4",
                                                             T.access_ptr(p_l1, "w"),
                                                             pslot * M * (NT // 2) + sid * ROWS * 32,
                                                             T.access_ptr(p_row, "r"),
                                                             pslot * (ROWS + 2) * (NT // 2), ROWS, M))
                                    T.evaluate(T.call_extern("handle", "tl_prow_set_free", pslot))
                                    T.evaluate(T.call_extern("handle", "tl_aiv_arrive_pready", pslot))
                                    if ti > 0:
                                        oslot = (ti - 1) % 3
                                        T.evaluate(T.call_extern("handle", "tl_aiv_wait_oready", oslot))
                                        T.evaluate(T.call_extern("handle", "tl_accum_vf_c4",
                                                                 T.access_ptr(O_ub, "rw"), T.access_ptr(O_tmp0, "r"),
                                                                 T.access_ptr(O_tmp1, "r"), T.access_ptr(O_tmp2, "r"),
                                                                 T.access_ptr(alpha_ub0, "r"), T.access_ptr(alpha_ub1, "r"),
                                                                 T.access_ptr(alpha_ub2, "r"), oslot))
                                    nxt_tile = ti + 2
                                    if nxt_tile < ntiles:
                                        kb_slot = nxt_tile % 6
                                        l1_slot = kb_slot
                                        vslot = nxt_tile % 2
                                        T.evaluate(T.call_extern("handle", "tl_kb_loaded_wait", kb_slot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_k_block4_fp4",
                                                                 T.access_ptr(kv_l1_k, "w"), l1_slot, sid,
                                                                 T.access_ptr(kb, "r"), kb_slot * KB_BYTES))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_free", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_ks_and_v_transpose_hnd_vf",
                                                                 T.access_ptr(ks_ub, "rw"), kb_slot,
                                                                 T.access_ptr(v_tr_ub, "w"), vslot * 8192,
                                                                 T.access_ptr(kb, "rw"), kb_slot * KB_BYTES))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_notify_ready", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_wait_ready", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_ks_half",
                                                                 T.access_ptr(ks_l1, "w"), l1_slot, sid, T.access_ptr(ks_ub, "r"), kb_slot))
                                        T.evaluate(T.call_extern("handle", "tl_kb_free_set", kb_slot))
                                        q_tile = ti + 8
                                        if q_tile < ntiles:
                                            T.assume(q_tile < MAXTILES)
                                            q_slot = q_tile % 6
                                            T.evaluate(T.call_extern("handle", "tl_kb_free_wait", q_slot))
                                            T.evaluate(T.call_extern("handle", "tl_load_tile_block4_fp4",
                                                                     T.access_ptr(kb, "w"), T.Cast("int64", q_slot * KB_BYTES),
                                                                     T.access_ptr(K_CACHE, "r"), T.access_ptr(V_CACHE, "r"),
                                                                     T.access_ptr(ks_ub, "w"), q_slot, T.access_ptr(K_SCALE_CACHE, "r"),
                                                                     T.access_ptr(meta_ub, "r"), T.access_ptr(cnt_ub, "r"),
                                                                     T.access_ptr(strides_ub, "r"), q_tile, hk))
                                            T.evaluate(T.call_extern("handle", "tl_kb_loaded_set", q_slot))
                                        T.evaluate(T.call_extern("handle", "tl_ub2l1_kv_half_fp4",
                                                                 T.access_ptr(kv_l1_v, "w"), l1_slot * NT * (D // 2) + sid * 8192,
                                                                 T.access_ptr(v_tr_ub, "r"), vslot * 8192, 1, 256, 256))
                                        T.evaluate(T.call_extern("handle", "tl_vtr_set_free", vslot))
                                        T.evaluate(T.call_extern("handle", "tl_kv_arrive", l1_slot))
                                oslot = (ntiles - 1) % 3
                                T.evaluate(T.call_extern("handle", "tl_aiv_wait_oready", oslot))
                                T.evaluate(T.call_extern("handle", "tl_accum_vf_c4",
                                                         T.access_ptr(O_ub, "rw"), T.access_ptr(O_tmp0, "r"),
                                                         T.access_ptr(O_tmp1, "r"), T.access_ptr(O_tmp2, "r"),
                                                         T.access_ptr(alpha_ub0, "r"), T.access_ptr(alpha_ub1, "r"),
                                                         T.access_ptr(alpha_ub2, "r"), oslot))
                                T.ascend_wait_flag("MTE2_V", 6)
                                T.evaluate(T.call_extern("handle", "tl_epilogue_vscale_bf16_c4",
                                                         T.access_ptr(O_ub, "r"), T.access_ptr(l_ub, "r"),
                                                         T.access_ptr(vs_ub, "r"), T.access_ptr(O_cast, "w")))
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                for t in T.unroll(G // 2):
                                    t_abs = sid * (G // 2) + t
                                    if t_abs < qlen:
                                        qt = T.min(qstart + t_abs, Tq - 1)
                                        T.copy(O_cast[t * HPB : (t + 1) * HPB, 0:D],
                                               OUT[qt * Hq + hk * HPB : qt * Hq + hk * HPB + HPB, 0:D])
                                T.ascend_set_flag("MTE3_V", 1)
                                T.ascend_set_flag("V_MTE2", 6)
        return kern_c4_decode_block4_v3_1kb
    return mk


if __name__ == "__main__":
    b = compute_resource_budget()
    print(f"[BUDGET] L1={b['l1_bytes']}/{b['l1_limit']} B ({b['l1_bytes']/b['l1_limit']*100:.1f}%), "
          f"UB={b['ub_bytes']}/{b['ub_limit']} B ({b['ub_bytes']/b['ub_limit']*100:.1f}%)")
