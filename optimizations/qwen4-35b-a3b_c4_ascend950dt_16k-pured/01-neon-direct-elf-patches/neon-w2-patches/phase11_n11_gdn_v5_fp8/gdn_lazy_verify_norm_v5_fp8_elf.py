"""Phase 4 Task N-1 (v1.2): GDN Lazy Verify + GroupRMSNorm MIX Direct-ELF.

Architecture (Ascend 950DT / dav-3510, 28 AIC + 56 AIV):
  - Cube (28 AIC): double-buffered S[256, 128] + probes[8, 128] -> Gram + Proj via T.gemm(..., clear_accum=True).
  - Vector (56 AIV, 1 V-head per subcore):
      1. Zero SimtVF, zero libm calls: decay/beta computed in native simd_inst VF (vexpdif + Horner log1p);
         inv_norm/rstd computed via bit-level initial + 3x Newton-Raphson (0.5 ULP FP32).
      2. Pre-folded single-pass write-through lazy_recur_tile (1*vmul + c*(vmul+vadd)).
      3. Cross-wave 3-stage full-duplex pipeline (tile0 MTE2 before Cube wait; tile1 MTE3 overlaps wave+1).
      4. Optional fused GroupRMSNorm (norm_before_gate=True, silu) in the same kernel.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

HEAD_DIM = 128
REPLAY_KEY_OFFSET = 128
REPLAY_DECAY_OFFSET = 256
REPLAY_DIM = 257
REPLAY_UB_STRIDE = 264  # 32B-aligned fp32 stride (>= 257)
PROBE_CAP = 4
PROBE_STRIDE = 8
PROBE_ROWS = 16
LAZY_TILE = 64
NORM_EPS_K = 1e-6

_N1_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

__aicore__ inline void n1_aic_arrive_proj(int32_t slot) {
  if (slot == 0) { asc_sync_intra_arrive(PIPE_FIX, 11); asc_sync_intra_arrive(PIPE_FIX, 27); }
  else           { asc_sync_intra_arrive(PIPE_FIX, 12); asc_sync_intra_arrive(PIPE_FIX, 28); }
}
__aicore__ inline void n1_aiv_wait_proj(int32_t slot) {
  if (slot == 0) asc_sync_intra_wait(PIPE_S, 11);
  else           asc_sync_intra_wait(PIPE_S, 12);
}
__aicore__ inline void n1_aiv_arrive_free(int32_t slot) {
  if (slot == 0) asc_sync_intra_arrive(PIPE_V, 13);
  else           asc_sync_intra_arrive(PIPE_V, 14);
}
__aicore__ inline void n1_aic_wait_free(int32_t slot) {
  if (slot == 0) { asc_sync_intra_wait(PIPE_FIX, 13); asc_sync_intra_wait(PIPE_FIX, 29); }
  else           { asc_sync_intra_wait(PIPE_FIX, 14); asc_sync_intra_wait(PIPE_FIX, 30); }
}
__aicore__ inline void n1_mte2_s_set(int32_t id) {
  if (id == 0) asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(4));
  else         asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(5));
}
__aicore__ inline void n1_mte2_s_wait(int32_t id) {
  if (id == 0) asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(4));
  else         asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(5));
}
__aicore__ inline void n1_s_v_sync(int32_t id) {
  if (id == 0) { asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(4)); asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(4)); }
  else         { asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(5)); asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(5)); }
}
__aicore__ inline void n1_v_s_sync() {
  asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(4));
  asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(4));
}
__aicore__ inline void n1_v_s_set() {
  asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(4));
}
__aicore__ inline void n1_v_s_wait() {
  asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(4));
}
__aicore__ inline void n1_s_v_set(int32_t id) {
  if (id == 0) asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(4));
  else         asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n1_s_v_wait(int32_t id) {
  if (id == 0) asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(4));
  else         asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n1_mte2_v_set_z(int32_t slot) {
  if (slot == 0) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  else           asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
}
__aicore__ inline void n1_mte2_v_wait_z(int32_t slot) {
  if (slot == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  else           asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
}
__aicore__ inline void n1_v_mte2_set_z(int32_t slot) {
  if (slot == 0) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  else           asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}
__aicore__ inline void n1_v_mte2_wait_z(int32_t slot) {
  if (slot == 0) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  else           asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}

// Cube high-ID (6/7) split set/wait for 2-slot L1 + 0-ECC GEMM
__aicore__ inline void n1_cube_mte1_mte2_set(int32_t slot) {
  if (slot == 0) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else           asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n1_cube_mte1_mte2_wait(int32_t slot) {
  if (slot == 0) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else           asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n1_cube_mte2_mte1_sync(int32_t slot) {
  if (slot == 0) { asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6)); }
  else           { asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7)); asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7)); }
}
__aicore__ inline void n1_cube_m_fix_sync(int32_t id) {
  if (id == 0) { asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6)); asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6)); }
  else         { asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(7)); asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(7)); }
}
__aicore__ inline void n1_cube_m_mte1_sync() {
  asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
}
__aicore__ inline void n1_cube_fix_m_set(int32_t id) {
  if (id == 0) asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
  else         asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
}
__aicore__ inline void n1_cube_fix_m_wait(int32_t id) {
  if (id == 0) asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
  else         asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(7));
}

// Vector high-ID (4..7) split set/wait for true cross-wave 3-stage full-duplex pipeline
__aicore__ inline void n1_mte2_v_set(int32_t id) {
  if (id == 4) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  else if (id == 5) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(5));
  else if (id == 6) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(6));
  else asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(7));
}
__aicore__ inline void n1_mte2_v_wait(int32_t id) {
  if (id == 4) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  else if (id == 5) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(5));
  else if (id == 6) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(6));
  else asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(7));
}
__aicore__ inline void n1_v_mte3_set(int32_t id) {
  if (id == 4) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else if (id == 5) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
  else if (id == 6) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6));
  else asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(7));
}
__aicore__ inline void n1_v_mte3_wait(int32_t id) {
  if (id == 4) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else if (id == 5) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
  else if (id == 6) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6));
  else asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(7));
}
__aicore__ inline void n1_mte3_mte2_set(int32_t id) {
  if (id == 6) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(6));
  else         asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n1_mte3_mte2_wait(int32_t id) {
  if (id == 6) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(6));
  else         asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n1_v_mte2_set(int32_t id) {
  if (id == 4) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(4));
  else         asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void n1_v_mte2_wait(int32_t id) {
  if (id == 4) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(4));
  else         asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void n1_mte3_v_set(int32_t id) {
  if (id == 4) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else         asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n1_mte3_v_wait(int32_t id) {
  if (id == 4) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else         asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}

// 0.5-ULP FP32 rsqrt without libm (bit-level initial + 3 Newton-Raphson iterations)
__aicore__ inline float n1_fast_rsqrt_f32(float x) {
  union { float f; uint32_t u; } v;
  v.f = x;
  v.u = 0x5f375a86u - (v.u >> 1);
  float y = v.f;
  float hx = 0.5f * x;
  y = y * (1.5f - hx * y * y);
  y = y * (1.5f - hx * y * y);
  y = y * (1.5f - hx * y * y);
  return y;
}

__aicore__ inline void n1_compute_inv_norms_s(
    __ubuf__ void* gram_v, __ubuf__ void* gate_v, int32_t seg_len, int32_t valid_page) {
  __ubuf__ float* gram = (__ubuf__ float*)gram_v;
  __ubuf__ float* gates = (__ubuf__ float*)gate_v;
  for (int32_t pos = 0; pos < 3; ++pos) {
    if (valid_page && pos < seg_len) {
      gates[8 + pos] = n1_fast_rsqrt_f32(gram[pos * 16 + pos] + 1.0e-6f);
      gates[12 + pos] = n1_fast_rsqrt_f32(gram[(4 + pos) * 16 + (4 + pos)] + 1.0e-6f);
    } else {
      gates[8 + pos] = 1.0f;
      gates[12 + pos] = 1.0f;
    }
  }
}

__aicore__ inline void n1_compute_rstd_s(__ubuf__ void* sqsum_v, int32_t seg_len, float norm_eps) {
  __ubuf__ float* sqs = (__ubuf__ float*)sqsum_v;
  for (int32_t pos = 0; pos < 3; ++pos) {
    if (pos < seg_len) {
      sqs[pos] = n1_fast_rsqrt_f32(sqs[pos] * (1.0f / 128.0f) + norm_eps);
    }
  }
}

// Helper: load 128 contiguous bf16 from UB -> two sequential 64-fp32 vectors (v0=[0..63], v1=[64..127])
#define LOAD_BF16_128_F32(ptr, out0, out1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _ev = simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING); \
    auto _od = simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING); \
    auto _pr = simd_inst::vintlv(_ev, _od); \
    (out0) = _pr.v0; \
    (out1) = _pr.v1; \
  } while (0)

// Helper: store two sequential 64-fp32 vectors -> 128 contiguous bf16 in UB (ROUND_R)
#define STORE_F32_128_BF16(in0, in1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((in0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((in1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

// Vectorized gate computation (decay & beta for all 32 heads x 3 tokens, zero libm!)
__simd_vf__ inline void n1_compute_gates_vf(
    __ubuf__ void* a_log_v,   // float[64] (first 32 valid)
    __ubuf__ void* bias_v,    // float[64] (first 32 valid)
    __ubuf__ void* g_tok_v,   // bf16[3, 128] (first 32 cols valid per row)
    __ubuf__ void* b_tok_v,   // bf16[3, 128] (first 32 cols valid per row)
    __ubuf__ void* dec_out_v, // float[3, 64]
    __ubuf__ void* bet_out_v, // float[3, 64]
    int32_t seg_len) {
  __ubuf__ float* a_log = (__ubuf__ float*)a_log_v;
  __ubuf__ float* bias = (__ubuf__ float*)bias_v;
  __ubuf__ bfloat16_t* Gtok = (__ubuf__ bfloat16_t*)g_tok_v;
  __ubuf__ bfloat16_t* Btok = (__ubuf__ bfloat16_t*)b_tok_v;
  __ubuf__ float* dec_out = (__ubuf__ float*)dec_out_v;
  __ubuf__ float* bet_out = (__ubuf__ float*)bet_out_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto two = simd_inst::vdup<float>(2.0f, all32, MODE_ZEROING);
  auto c3 = simd_inst::vdup<float>(1.0f / 3.0f, all32, MODE_ZEROING);
  auto c5 = simd_inst::vdup<float>(1.0f / 5.0f, all32, MODE_ZEROING);
  auto c7 = simd_inst::vdup<float>(1.0f / 7.0f, all32, MODE_ZEROING);
  auto c9 = simd_inst::vdup<float>(1.0f / 9.0f, all32, MODE_ZEROING);
  auto c11 = simd_inst::vdup<float>(1.0f / 11.0f, all32, MODE_ZEROING);

  auto exp_a = simd_inst::vexpdif(simd_inst::vlds_norm<float>(a_log, 0), zero, all32);
  auto bv = simd_inst::vlds_norm<float>(bias, 0);

  for (int32_t pos = 0; pos < 3; ++pos) {
    if (pos < seg_len) {
      decltype(zero) gf, gf_hi, bf, bf_hi;
      LOAD_BF16_128_F32(Gtok + pos * 128, gf, gf_hi);
      LOAD_BF16_128_F32(Btok + pos * 128, bf, bf_hi);

      // softplus(x) = max(x, 0) + log1p(exp(-|x|)) via Horner on t = u/(2+u), err < 1e-7
      auto x = simd_inst::vadd(gf, bv, all32, MODE_ZEROING);
      auto ax = simd_inst::vmax(x, simd_inst::vmuls(x, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto u = simd_inst::vexpdif(simd_inst::vmuls(ax, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto t = simd_inst::vdiv_0ulp_ftz_true(u, simd_inst::vadd(u, two, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto t2 = simd_inst::vmul(t, t, all32, MODE_ZEROING);
      auto p = simd_inst::vadd(c9, simd_inst::vmul(t2, c11, all32, MODE_ZEROING), all32, MODE_ZEROING);
      p = simd_inst::vadd(c7, simd_inst::vmul(t2, p, all32, MODE_ZEROING), all32, MODE_ZEROING);
      p = simd_inst::vadd(c5, simd_inst::vmul(t2, p, all32, MODE_ZEROING), all32, MODE_ZEROING);
      p = simd_inst::vadd(c3, simd_inst::vmul(t2, p, all32, MODE_ZEROING), all32, MODE_ZEROING);
      p = simd_inst::vadd(one, simd_inst::vmul(t2, p, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto ln1p = simd_inst::vmuls(simd_inst::vmul(t, p, all32, MODE_ZEROING), 2.0f, all32, MODE_ZEROING);
      auto sp = simd_inst::vadd(simd_inst::vmax(x, zero, all32, MODE_ZEROING), ln1p, all32, MODE_ZEROING);
      auto dec = simd_inst::vexpdif(simd_inst::vmuls(simd_inst::vmul(exp_a, sp, all32, MODE_ZEROING), -1.0f, all32, MODE_ZEROING), zero, all32);

      // sigmoid(bf) overflow-safe
      auto ab = simd_inst::vmax(bf, simd_inst::vmuls(bf, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto eb = simd_inst::vexpdif(simd_inst::vmuls(ab, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto neg_b = simd_inst::vcmps_lt(bf, 0.0f, all32);
      auto num_b = simd_inst::vsel(eb, one, neg_b);
      auto bet = simd_inst::vdiv_0ulp_ftz_true(num_b, simd_inst::vadd(eb, one, all32, MODE_ZEROING), all32, MODE_ZEROING);

      simd_inst::vsts_norm(dec, dec_out + pos * 64, 0, all32);
      simd_inst::vsts_norm(bet, bet_out + pos * 64, 0, all32);
    }
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void n1_verify_head_vf(
    __ubuf__ void* proj_v,      // float[PROBE_STRIDE, 128]
    __ubuf__ void* gram_v,      // float[PROBE_STRIDE, PROBE_STRIDE]
    __ubuf__ void* v_v,         // bf16[L, 128]
    __ubuf__ void* k_v,         // bf16[L, 128]
    __ubuf__ void* q_v,         // bf16[L, 128]
    __ubuf__ void* prev_r_v,    // float[L, REPLAY_UB_STRIDE]
    __ubuf__ void* dec_all_v,   // float[L, 64]
    __ubuf__ void* bet_all_v,   // float[L, 64]
    __ubuf__ void* gate_v,      // float[16]: [8..11]=kinv, [12..15]=qinv
    __ubuf__ void* out_bf16_v,  // bf16[L, 128]
    __ubuf__ void* out_f32_v,   // float[L, 128] (used when has_norm != 0)
    __ubuf__ void* sqsum_v,     // float[8] (sq_sum[0..L-1] when has_norm != 0)
    __ubuf__ void* replay_v,    // float[L, REPLAY_UB_STRIDE]
    int32_t h_v,
    int32_t valid_page,
    int32_t prev_count,
    int32_t seg_len,
    float scale,
    int32_t has_lazy,
    int32_t has_norm) {
  __ubuf__ float* proj = (__ubuf__ float*)proj_v;
  __ubuf__ float* gram = (__ubuf__ float*)gram_v;
  __ubuf__ bfloat16_t* Vb = (__ubuf__ bfloat16_t*)v_v;
  __ubuf__ bfloat16_t* Kb = (__ubuf__ bfloat16_t*)k_v;
  __ubuf__ bfloat16_t* Qb = (__ubuf__ bfloat16_t*)q_v;
  __ubuf__ float* prev_r = (__ubuf__ float*)prev_r_v;
  __ubuf__ float* dec_all = (__ubuf__ float*)dec_all_v;
  __ubuf__ float* bet_all = (__ubuf__ float*)bet_all_v;
  __ubuf__ float* gates = (__ubuf__ float*)gate_v;
  __ubuf__ bfloat16_t* Ob = (__ubuf__ bfloat16_t*)out_bf16_v;
  __ubuf__ float* Of = (__ubuf__ float*)out_f32_v;
  __ubuf__ float* sqs = (__ubuf__ float*)sqsum_v;
  __ubuf__ float* rep = (__ubuf__ float*)replay_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);

  if (!valid_page) {
    for (int32_t t = 0; t < 3; ++t) {
      if (t < seg_len) {
        STORE_F32_128_BF16(zero, zero, Ob + t * 128);
      }
    }
    return;
  }

  auto pk0_0 = simd_inst::vlds_norm<float>(proj + 0 * 128, 0);
  auto pk0_1 = simd_inst::vlds_norm<float>(proj + 0 * 128 + 64, 0);
  auto pk1_0 = simd_inst::vlds_norm<float>(proj + 1 * 128, 0);
  auto pk1_1 = simd_inst::vlds_norm<float>(proj + 1 * 128 + 64, 0);
  auto pk2_0 = simd_inst::vlds_norm<float>(proj + 2 * 128, 0);
  auto pk2_1 = simd_inst::vlds_norm<float>(proj + 2 * 128 + 64, 0);

  auto pq0_0 = simd_inst::vlds_norm<float>(proj + 4 * 128, 0);
  auto pq0_1 = simd_inst::vlds_norm<float>(proj + 4 * 128 + 64, 0);
  auto pq1_0 = simd_inst::vlds_norm<float>(proj + 5 * 128, 0);
  auto pq1_1 = simd_inst::vlds_norm<float>(proj + 5 * 128 + 64, 0);
  auto pq2_0 = simd_inst::vlds_norm<float>(proj + 6 * 128, 0);
  auto pq2_1 = simd_inst::vlds_norm<float>(proj + 6 * 128 + 64, 0);

  if (has_lazy && prev_count > 0) {
    for (int32_t p = 0; p < 3; ++p) {
      if (p < prev_count) {
        __ubuf__ float* rp = prev_r + p * 264;
        auto d_old = simd_inst::vlds_brc_elem<float>(rp + 256, 0);
        auto de0 = simd_inst::vlds_norm<float>(rp + 0, 0);
        auto de1 = simd_inst::vlds_norm<float>(rp + 64, 0);
        auto rk0 = simd_inst::vlds_norm<float>(rp + 128, 0);
        auto rk1 = simd_inst::vlds_norm<float>(rp + 192, 0);

        if (0 < seg_len) {
          decltype(zero) k0, k1, q0, q1;
          LOAD_BF16_128_F32(Kb + 0 * 128, k0, k1);
          auto dk0 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, k0, all32, MODE_ZEROING), simd_inst::vmul(rk1, k1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dk0, sqs + 0, 0, one32);
          LOAD_BF16_128_F32(Qb + 0 * 128, q0, q1);
          auto dq0 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, q0, all32, MODE_ZEROING), simd_inst::vmul(rk1, q1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dq0, sqs + 1, 0, one32);
        }
        if (1 < seg_len) {
          decltype(zero) k0, k1, q0, q1;
          LOAD_BF16_128_F32(Kb + 1 * 128, k0, k1);
          auto dk1 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, k0, all32, MODE_ZEROING), simd_inst::vmul(rk1, k1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dk1, sqs + 2, 0, one32);
          LOAD_BF16_128_F32(Qb + 1 * 128, q0, q1);
          auto dq1 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, q0, all32, MODE_ZEROING), simd_inst::vmul(rk1, q1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dq1, sqs + 3, 0, one32);
        }
        if (2 < seg_len) {
          decltype(zero) k0, k1, q0, q1;
          LOAD_BF16_128_F32(Kb + 2 * 128, k0, k1);
          auto dk2 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, k0, all32, MODE_ZEROING), simd_inst::vmul(rk1, k1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dk2, sqs + 4, 0, one32);
          LOAD_BF16_128_F32(Qb + 2 * 128, q0, q1);
          auto dq2 = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(rk0, q0, all32, MODE_ZEROING), simd_inst::vmul(rk1, q1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING);
          simd_inst::vsts_1st(dq2, sqs + 5, 0, one32);
        }
        // Single mem_bar per p (3 total instead of 18!)
        simd_inst::mem_bar(VST_VLD);
        if (0 < seg_len) {
          auto dkv = simd_inst::vlds_brc_elem<float>(sqs + 0, 0);
          auto dqv = simd_inst::vlds_brc_elem<float>(sqs + 1, 0);
          pk0_0 = simd_inst::vadd(simd_inst::vmul(pk0_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pk0_1 = simd_inst::vadd(simd_inst::vmul(pk0_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq0_0 = simd_inst::vadd(simd_inst::vmul(pq0_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq0_1 = simd_inst::vadd(simd_inst::vmul(pq0_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
        }
        if (1 < seg_len) {
          auto dkv = simd_inst::vlds_brc_elem<float>(sqs + 2, 0);
          auto dqv = simd_inst::vlds_brc_elem<float>(sqs + 3, 0);
          pk1_0 = simd_inst::vadd(simd_inst::vmul(pk1_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pk1_1 = simd_inst::vadd(simd_inst::vmul(pk1_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq1_0 = simd_inst::vadd(simd_inst::vmul(pq1_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq1_1 = simd_inst::vadd(simd_inst::vmul(pq1_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
        }
        if (2 < seg_len) {
          auto dkv = simd_inst::vlds_brc_elem<float>(sqs + 4, 0);
          auto dqv = simd_inst::vlds_brc_elem<float>(sqs + 5, 0);
          pk2_0 = simd_inst::vadd(simd_inst::vmul(pk2_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pk2_1 = simd_inst::vadd(simd_inst::vmul(pk2_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dkv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq2_0 = simd_inst::vadd(simd_inst::vmul(pq2_0, d_old, all32, MODE_ZEROING), simd_inst::vmul(de0, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
          pq2_1 = simd_inst::vadd(simd_inst::vmul(pq2_1, d_old, all32, MODE_ZEROING), simd_inst::vmul(de1, dqv, all32, MODE_ZEROING), all32, MODE_ZEROING);
        }
      }
    }
  }

  auto cum_d = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto uw0_0 = zero, uw0_1 = zero;
  auto uw1_0 = zero, uw1_1 = zero;
  auto uw2_0 = zero, uw2_1 = zero;

  for (int32_t t = 0; t < 3; ++t) {
    if (t < seg_len) {
      auto dec = simd_inst::vlds_brc_elem<float>(dec_all + t * 64 + h_v, 0);
      auto bet = simd_inst::vlds_brc_elem<float>(bet_all + t * 64 + h_v, 0);
      auto kinv = simd_inst::vlds_brc_elem<float>(gates + 8 + t, 0);
      auto qinv = simd_inst::vlds_brc_elem<float>(gates + 12 + t, 0);
      cum_d = simd_inst::vmul(cum_d, dec, all32, MODE_ZEROING);

      auto pr0 = simd_inst::vmul(cum_d, (t == 0 ? pk0_0 : (t == 1 ? pk1_0 : pk2_0)), all32, MODE_ZEROING);
      auto pr1 = simd_inst::vmul(cum_d, (t == 0 ? pk0_1 : (t == 1 ? pk1_1 : pk2_1)), all32, MODE_ZEROING);
      auto ou0 = simd_inst::vmul(cum_d, (t == 0 ? pq0_0 : (t == 1 ? pq1_0 : pq2_0)), all32, MODE_ZEROING);
      auto ou1 = simd_inst::vmul(cum_d, (t == 0 ? pq0_1 : (t == 1 ? pq1_1 : pq2_1)), all32, MODE_ZEROING);

      if (t >= 1) {
        uw0_0 = simd_inst::vmul(uw0_0, dec, all32, MODE_ZEROING);
        uw0_1 = simd_inst::vmul(uw0_1, dec, all32, MODE_ZEROING);
        auto g0t = simd_inst::vlds_brc_elem<float>(gram + 0 * 16 + t, 0);
        auto g0q = simd_inst::vlds_brc_elem<float>(gram + 0 * 16 + 4 + t, 0);
        pr0 = simd_inst::vadd(pr0, simd_inst::vmul(uw0_0, g0t, all32, MODE_ZEROING), all32, MODE_ZEROING);
        pr1 = simd_inst::vadd(pr1, simd_inst::vmul(uw0_1, g0t, all32, MODE_ZEROING), all32, MODE_ZEROING);
        ou0 = simd_inst::vadd(ou0, simd_inst::vmul(uw0_0, g0q, all32, MODE_ZEROING), all32, MODE_ZEROING);
        ou1 = simd_inst::vadd(ou1, simd_inst::vmul(uw0_1, g0q, all32, MODE_ZEROING), all32, MODE_ZEROING);
      }
      if (t >= 2) {
        uw1_0 = simd_inst::vmul(uw1_0, dec, all32, MODE_ZEROING);
        uw1_1 = simd_inst::vmul(uw1_1, dec, all32, MODE_ZEROING);
        auto g1t = simd_inst::vlds_brc_elem<float>(gram + 1 * 16 + t, 0);
        auto g1q = simd_inst::vlds_brc_elem<float>(gram + 1 * 16 + 4 + t, 0);
        pr0 = simd_inst::vadd(pr0, simd_inst::vmul(uw1_0, g1t, all32, MODE_ZEROING), all32, MODE_ZEROING);
        pr1 = simd_inst::vadd(pr1, simd_inst::vmul(uw1_1, g1t, all32, MODE_ZEROING), all32, MODE_ZEROING);
        ou0 = simd_inst::vadd(ou0, simd_inst::vmul(uw1_0, g1q, all32, MODE_ZEROING), all32, MODE_ZEROING);
        ou1 = simd_inst::vadd(ou1, simd_inst::vmul(uw1_1, g1q, all32, MODE_ZEROING), all32, MODE_ZEROING);
      }

      decltype(zero) v0, v1;
      LOAD_BF16_128_F32(Vb + t * 128, v0, v1);
      auto c0 = simd_inst::vmul(simd_inst::vadd(v0, simd_inst::vmuls(simd_inst::vmul(pr0, kinv, all32, MODE_ZEROING), -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), bet, all32, MODE_ZEROING);
      auto c1 = simd_inst::vmul(simd_inst::vadd(v1, simd_inst::vmuls(simd_inst::vmul(pr1, kinv, all32, MODE_ZEROING), -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), bet, all32, MODE_ZEROING);
      auto u0 = simd_inst::vmul(c0, kinv, all32, MODE_ZEROING);
      auto u1 = simd_inst::vmul(c1, kinv, all32, MODE_ZEROING);
      if (t == 0) { uw0_0 = u0; uw0_1 = u1; }
      else if (t == 1) { uw1_0 = u0; uw1_1 = u1; }
      else { uw2_0 = u0; uw2_1 = u1; }

      auto gtq = simd_inst::vlds_brc_elem<float>(gram + t * 16 + 4 + t, 0);
      auto f0 = simd_inst::vmuls(simd_inst::vmul(simd_inst::vadd(ou0, simd_inst::vmul(u0, gtq, all32, MODE_ZEROING), all32, MODE_ZEROING), qinv, all32, MODE_ZEROING), scale, all32, MODE_ZEROING);
      auto f1 = simd_inst::vmuls(simd_inst::vmul(simd_inst::vadd(ou1, simd_inst::vmul(u1, gtq, all32, MODE_ZEROING), all32, MODE_ZEROING), qinv, all32, MODE_ZEROING), scale, all32, MODE_ZEROING);

      if (has_norm) {
        simd_inst::vsts_norm(f0, Of + t * 128, 0, all32);
        simd_inst::vsts_norm(f1, Of + t * 128 + 64, 0, all32);
        auto sq = simd_inst::vcadd(simd_inst::vadd(simd_inst::vmul(f0, f0, all32, MODE_ZEROING),
                                                   simd_inst::vmul(f1, f1, all32, MODE_ZEROING), all32, MODE_ZEROING),
                                   all32, MODE_ZEROING);
        simd_inst::vsts_1st(sq, sqs + t, 0, one32);
      } else {
        STORE_F32_128_BF16(f0, f1, Ob + t * 128);
      }

      __ubuf__ float* rt = rep + t * 264;
      simd_inst::vsts_norm(c0, rt + 0, 0, all32);
      simd_inst::vsts_norm(c1, rt + 64, 0, all32);
      decltype(zero) k0, k1;
      LOAD_BF16_128_F32(Kb + t * 128, k0, k1);
      simd_inst::vsts_norm(simd_inst::vmul(k0, kinv, all32, MODE_ZEROING), rt + 128, 0, all32);
      simd_inst::vsts_norm(simd_inst::vmul(k1, kinv, all32, MODE_ZEROING), rt + 192, 0, all32);
      simd_inst::vsts_1st(dec, rt + 256, 0, one32);
    }
  }
}

__simd_vf__ inline void n1_gated_rmsnorm_vf(
    __ubuf__ void* out_f32_v,
    __ubuf__ void* z_v,
    __ubuf__ void* norm_w_v,
    __ubuf__ void* rstd_v,
    __ubuf__ void* out_bf16_v,
    int32_t seg_len) {
  __ubuf__ float* Of = (__ubuf__ float*)out_f32_v;
  __ubuf__ bfloat16_t* Zb = (__ubuf__ bfloat16_t*)z_v;
  __ubuf__ float* Nw = (__ubuf__ float*)norm_w_v;
  __ubuf__ float* rstd = (__ubuf__ float*)rstd_v;
  __ubuf__ bfloat16_t* Ob = (__ubuf__ bfloat16_t*)out_bf16_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto w0 = simd_inst::vlds_norm<float>(Nw + 0, 0);
  auto w1 = simd_inst::vlds_norm<float>(Nw + 64, 0);

  for (int32_t t = 0; t < 3; ++t) {
    if (t < seg_len) {
      auto rs = simd_inst::vlds_brc_elem<float>(rstd + t, 0);
      auto x0 = simd_inst::vmul(simd_inst::vmul(simd_inst::vlds_norm<float>(Of + t * 128, 0), rs, all32, MODE_ZEROING), w0, all32, MODE_ZEROING);
      auto x1 = simd_inst::vmul(simd_inst::vmul(simd_inst::vlds_norm<float>(Of + t * 128 + 64, 0), rs, all32, MODE_ZEROING), w1, all32, MODE_ZEROING);

      decltype(zero) z0, z1;
      LOAD_BF16_128_F32(Zb + t * 128, z0, z1);

      auto nz0 = simd_inst::vmuls(z0, -1.0f, all32, MODE_ZEROING);
      auto az0 = simd_inst::vmax(z0, nz0, all32, MODE_ZEROING);
      auto e0 = simd_inst::vexpdif(simd_inst::vmuls(az0, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto neg_m0 = simd_inst::vcmps_lt(z0, 0.0f, all32);
      auto num0 = simd_inst::vsel(simd_inst::vmul(z0, e0, all32, MODE_ZEROING), z0, neg_m0);
      auto silu0 = simd_inst::vdiv_0ulp_ftz_true(num0, simd_inst::vadd(e0, one, all32, MODE_ZEROING), all32, MODE_ZEROING);

      auto nz1 = simd_inst::vmuls(z1, -1.0f, all32, MODE_ZEROING);
      auto az1 = simd_inst::vmax(z1, nz1, all32, MODE_ZEROING);
      auto e1 = simd_inst::vexpdif(simd_inst::vmuls(az1, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto neg_m1 = simd_inst::vcmps_lt(z1, 0.0f, all32);
      auto num1 = simd_inst::vsel(simd_inst::vmul(z1, e1, all32, MODE_ZEROING), z1, neg_m1);
      auto silu1 = simd_inst::vdiv_0ulp_ftz_true(num1, simd_inst::vadd(e1, one, all32, MODE_ZEROING), all32, MODE_ZEROING);

      auto y0 = simd_inst::vmul(x0, silu0, all32, MODE_ZEROING);
      auto y1 = simd_inst::vmul(x1, silu1, all32, MODE_ZEROING);
      STORE_F32_128_BF16(y0, y1, Ob + t * 128);
    }
  }
}

__simd_vf__ inline void n1_lazy_recur_prefold_vf(
    __ubuf__ void* state_v,
    __ubuf__ void* prev_r_v,
    int32_t prev_count,
    int32_t vbase) {
  __ubuf__ bfloat16_t* Sb = (__ubuf__ bfloat16_t*)state_v;
  __ubuf__ float* pr = (__ubuf__ float*)prev_r_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto d0 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + 256, 0);
  auto k0_0 = simd_inst::vlds_norm<float>(pr + 0 * 264 + 128, 0);
  auto k0_1 = simd_inst::vlds_norm<float>(pr + 0 * 264 + 192, 0);

  if (prev_count == 1) {
    for (int32_t r = 0; r < 64; r += 2) {
      auto raw0 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 0) * 128, 0);
      auto raw1 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 1) * 128, 0);
      auto p0 = simd_inst::vintlv(simd_inst::vcvt<float>(raw0, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw0, bf16mask, PART_ODD, MODE_ZEROING));
      auto p1 = simd_inst::vintlv(simd_inst::vcvt<float>(raw1, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw1, bf16mask, PART_ODD, MODE_ZEROING));
      auto de0 = simd_inst::vlds_brc_elem<float>(pr + vbase + r + 0, 0);
      auto de1 = simd_inst::vlds_brc_elem<float>(pr + vbase + r + 1, 0);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vmul(p0.v0, d0, all32, MODE_ZEROING), simd_inst::vmul(de0, k0_0, all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vmul(p0.v1, d0, all32, MODE_ZEROING), simd_inst::vmul(de0, k0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 0) * 128);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vmul(p1.v0, d0, all32, MODE_ZEROING), simd_inst::vmul(de1, k0_0, all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vmul(p1.v1, d0, all32, MODE_ZEROING), simd_inst::vmul(de1, k0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 1) * 128);
    }
  } else if (prev_count == 2) {
    auto d1 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + 256, 0);
    auto a_bar = simd_inst::vmul(d0, d1, all32, MODE_ZEROING);
    auto ek0_0 = simd_inst::vmul(k0_0, d1, all32, MODE_ZEROING);
    auto ek0_1 = simd_inst::vmul(k0_1, d1, all32, MODE_ZEROING);
    auto k1_0 = simd_inst::vlds_norm<float>(pr + 1 * 264 + 128, 0);
    auto k1_1 = simd_inst::vlds_norm<float>(pr + 1 * 264 + 192, 0);
    for (int32_t r = 0; r < 64; r += 2) {
      auto raw0 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 0) * 128, 0);
      auto raw1 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 1) * 128, 0);
      auto p0 = simd_inst::vintlv(simd_inst::vcvt<float>(raw0, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw0, bf16mask, PART_ODD, MODE_ZEROING));
      auto p1 = simd_inst::vintlv(simd_inst::vcvt<float>(raw1, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw1, bf16mask, PART_ODD, MODE_ZEROING));
      auto a0 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 0, 0);
      auto a1 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 1, 0);
      auto b0 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 0, 0);
      auto b1 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 1, 0);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p0.v0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vmul(b0, k1_0, all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p0.v1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vmul(b0, k1_1, all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 0) * 128);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p1.v0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vmul(b1, k1_0, all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p1.v1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vmul(b1, k1_1, all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 1) * 128);
    }
  } else {
    auto d1 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + 256, 0);
    auto d2 = simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + 256, 0);
    auto d12 = simd_inst::vmul(d1, d2, all32, MODE_ZEROING);
    auto a_bar = simd_inst::vmul(d0, d12, all32, MODE_ZEROING);
    auto ek0_0 = simd_inst::vmul(k0_0, d12, all32, MODE_ZEROING);
    auto ek0_1 = simd_inst::vmul(k0_1, d12, all32, MODE_ZEROING);
    auto ek1_0 = simd_inst::vmul(simd_inst::vlds_norm<float>(pr + 1 * 264 + 128, 0), d2, all32, MODE_ZEROING);
    auto ek1_1 = simd_inst::vmul(simd_inst::vlds_norm<float>(pr + 1 * 264 + 192, 0), d2, all32, MODE_ZEROING);
    auto k2_0 = simd_inst::vlds_norm<float>(pr + 2 * 264 + 128, 0);
    auto k2_1 = simd_inst::vlds_norm<float>(pr + 2 * 264 + 192, 0);
    for (int32_t r = 0; r < 64; r += 2) {
      auto raw0 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 0) * 128, 0);
      auto raw1 = simd_inst::vlds_norm<bfloat16_t>(Sb + (r + 1) * 128, 0);
      auto p0 = simd_inst::vintlv(simd_inst::vcvt<float>(raw0, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw0, bf16mask, PART_ODD, MODE_ZEROING));
      auto p1 = simd_inst::vintlv(simd_inst::vcvt<float>(raw1, bf16mask, PART_EVEN, MODE_ZEROING), simd_inst::vcvt<float>(raw1, bf16mask, PART_ODD, MODE_ZEROING));
      auto a0 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 0, 0);
      auto a1 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 1, 0);
      auto b0 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 0, 0);
      auto b1 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 1, 0);
      auto c0 = simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + vbase + r + 0, 0);
      auto c1 = simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + vbase + r + 1, 0);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p0.v0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vadd(simd_inst::vmul(b0, ek1_0, all32, MODE_ZEROING), simd_inst::vmul(c0, k2_0, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p0.v1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vadd(simd_inst::vmul(b0, ek1_1, all32, MODE_ZEROING), simd_inst::vmul(c0, k2_1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 0) * 128);
      STORE_F32_128_BF16(simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p1.v0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vadd(simd_inst::vmul(b1, ek1_0, all32, MODE_ZEROING), simd_inst::vmul(c1, k2_0, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING),
                         simd_inst::vadd(simd_inst::vadd(simd_inst::vmul(p1.v1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING), simd_inst::vadd(simd_inst::vmul(b1, ek1_1, all32, MODE_ZEROING), simd_inst::vmul(c1, k2_1, all32, MODE_ZEROING), all32, MODE_ZEROING), all32, MODE_ZEROING), Sb + (r + 1) * 128);
    }
  }
}

// =========================================================================
// GDN N-1 v5: In-place Per-Row FP8-E4M3FN state helpers (verified whitelist)
// =========================================================================

// Rescale proj_dc[0..2*PROBE_CAP-1, proj_col0..proj_col0+127] in-place by probe_sc[p] * s_scale[v]
__simd_vf__ inline void n1_v5_rescale_proj_vf(
    __ubuf__ void* proj_v,
    __ubuf__ void* probe_sc_v,
    __ubuf__ void* s_scale_v,
    int32_t seg_len) {
  __ubuf__ float* P = (__ubuf__ float*)proj_v;
  __ubuf__ float* psc = (__ubuf__ float*)probe_sc_v;
  __ubuf__ float* ssc = (__ubuf__ float*)s_scale_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto s0 = simd_inst::vlds_norm<float>(ssc + 0, 0);
  auto s1 = simd_inst::vlds_norm<float>(ssc + 64, 0);

  // K rows: p = 0..seg_len-1; Q rows: p = 4..4+seg_len-1 (PROBE_CAP=4, proj row stride = 128)
  for (int32_t pos = 0; pos < seg_len; ++pos) {
    auto ks = simd_inst::vlds_brc_elem<float>(psc + pos, 0);
    auto k0 = simd_inst::vmul(s0, ks, all32, MODE_ZEROING);
    auto k1 = simd_inst::vmul(s1, ks, all32, MODE_ZEROING);
    __ubuf__ float* pk = P + pos * 128;
    simd_inst::vsts_norm(simd_inst::vmul(simd_inst::vlds_norm<float>(pk + 0, 0), k0, all32, MODE_ZEROING), pk + 0, 0, all32);
    simd_inst::vsts_norm(simd_inst::vmul(simd_inst::vlds_norm<float>(pk + 64, 0), k1, all32, MODE_ZEROING), pk + 64, 0, all32);

    auto qs = simd_inst::vlds_brc_elem<float>(psc + 4 + pos, 0);
    auto q0 = simd_inst::vmul(s0, qs, all32, MODE_ZEROING);
    auto q1 = simd_inst::vmul(s1, qs, all32, MODE_ZEROING);
    __ubuf__ float* pq = P + (4 + pos) * 128;
    simd_inst::vsts_norm(simd_inst::vmul(simd_inst::vlds_norm<float>(pq + 0, 0), q0, all32, MODE_ZEROING), pq + 0, 0, all32);
    simd_inst::vsts_norm(simd_inst::vmul(simd_inst::vlds_norm<float>(pq + 64, 0), q1, all32, MODE_ZEROING), pq + 64, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);
}

// v5.1 Pure-Hardware FP8-E4M3FN tile64 recur (0 PIPE_S, 0 V_S/S_V, 8-row batched vdiv!)
__simd_vf__ inline void n1_v51_lazy_recur_fp8_tile64_vf(
    __ubuf__ void* state_fp8_v,
    __ubuf__ void* s_scale_v,
    __ubuf__ void* prev_r_v,
    __ubuf__ void* tmp_f32_v,
    __ubuf__ void* rcp_v,
    int32_t prev_count,
    int32_t vbase) {
  __ubuf__ fp8_e4_t* Sfp8 = (__ubuf__ fp8_e4_t*)state_fp8_v;
  __ubuf__ float* Ssc = (__ubuf__ float*)s_scale_v;
  __ubuf__ float* pr = (__ubuf__ float*)prev_r_v;
  __ubuf__ float* tmp = (__ubuf__ float*)tmp_f32_v;
  __ubuf__ float* rcp = (__ubuf__ float*)rcp_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool m8 = asc_create_mask_b8(PAT_ALL);
  auto eps_v = simd_inst::vdup<float>(1.0e-12f, all32, MODE_ZEROING);
  auto inv448 = simd_inst::vdup<float>(1.0f / 448.0f, all32, MODE_ZEROING);
  auto one_v = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  auto d0 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + 256, 0);
  auto k0_0 = simd_inst::vlds_norm<float>(pr + 0 * 264 + 128, 0);
  auto k0_1 = simd_inst::vlds_norm<float>(pr + 0 * 264 + 192, 0);

  auto d1 = (prev_count >= 2) ? simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + 256, 0) : d0;
  auto d2 = (prev_count >= 3) ? simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + 256, 0) : d0;
  auto d12 = simd_inst::vmul(d1, d2, all32, MODE_ZEROING);
  auto a_bar = (prev_count == 1) ? d0 : ((prev_count == 2) ? simd_inst::vmul(d0, d1, all32, MODE_ZEROING) : simd_inst::vmul(d0, d12, all32, MODE_ZEROING));
  auto ek0_0 = (prev_count == 1) ? k0_0 : ((prev_count == 2) ? simd_inst::vmul(k0_0, d1, all32, MODE_ZEROING) : simd_inst::vmul(k0_0, d12, all32, MODE_ZEROING));
  auto ek0_1 = (prev_count == 1) ? k0_1 : ((prev_count == 2) ? simd_inst::vmul(k0_1, d1, all32, MODE_ZEROING) : simd_inst::vmul(k0_1, d12, all32, MODE_ZEROING));
  auto k1_0 = (prev_count >= 2) ? simd_inst::vlds_norm<float>(pr + 1 * 264 + 128, 0) : k0_0;
  auto k1_1 = (prev_count >= 2) ? simd_inst::vlds_norm<float>(pr + 1 * 264 + 192, 0) : k0_1;
  auto ek1_0 = (prev_count >= 3) ? simd_inst::vmul(k1_0, d2, all32, MODE_ZEROING) : k1_0;
  auto ek1_1 = (prev_count >= 3) ? simd_inst::vmul(k1_1, d2, all32, MODE_ZEROING) : k1_1;
  auto k2_0 = (prev_count >= 3) ? simd_inst::vlds_norm<float>(pr + 2 * 264 + 128, 0) : k0_0;
  auto k2_1 = (prev_count >= 3) ? simd_inst::vlds_norm<float>(pr + 2 * 264 + 192, 0) : k0_1;

  for (int32_t r0 = 0; r0 < 64; r0 += 8) {
    // Pass 1 (8 rows): hardware 1-cycle E4M3 -> FP32 + recur + peak scale (ZERO mem_bar inside!)
    for (int32_t dr = 0; dr < 8; dr += 2) {
      int32_t r = r0 + dr;
      auto raw = simd_inst::vlds_norm<fp8_e4_t>(Sfp8 + r * 128, 0);
      auto q0 = simd_inst::vcvt<float>(raw, m8, PART_P0, MODE_ZEROING);
      auto q1 = simd_inst::vcvt<float>(raw, m8, PART_P1, MODE_ZEROING);
      auto q2 = simd_inst::vcvt<float>(raw, m8, PART_P2, MODE_ZEROING);
      auto q3 = simd_inst::vcvt<float>(raw, m8, PART_P3, MODE_ZEROING);
      auto e02 = simd_inst::vintlv(q0, q2);
      auto o13 = simd_inst::vintlv(q1, q3);
      auto row0 = simd_inst::vintlv(e02.v0, o13.v0);
      auto row1 = simd_inst::vintlv(e02.v1, o13.v1);

      auto sc0 = simd_inst::vlds_brc_elem<float>(Ssc + vbase + r + 0, 0);
      auto sc1 = simd_inst::vlds_brc_elem<float>(Ssc + vbase + r + 1, 0);
      auto p0_0 = simd_inst::vmul(row0.v0, sc0, all32, MODE_ZEROING);
      auto p0_1 = simd_inst::vmul(row0.v1, sc0, all32, MODE_ZEROING);
      auto p1_0 = simd_inst::vmul(row1.v0, sc1, all32, MODE_ZEROING);
      auto p1_1 = simd_inst::vmul(row1.v1, sc1, all32, MODE_ZEROING);

      auto a0 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 0, 0);
      auto a1 = simd_inst::vlds_brc_elem<float>(pr + 0 * 264 + vbase + r + 1, 0);
      auto n0_0 = simd_inst::vadd(simd_inst::vmul(p0_0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto n0_1 = simd_inst::vadd(simd_inst::vmul(p0_1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a0, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto n1_0 = simd_inst::vadd(simd_inst::vmul(p1_0, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto n1_1 = simd_inst::vadd(simd_inst::vmul(p1_1, a_bar, all32, MODE_ZEROING), simd_inst::vmul(a1, ek0_1, all32, MODE_ZEROING), all32, MODE_ZEROING);

      if (prev_count >= 2) {
        auto b0 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 0, 0);
        auto b1 = simd_inst::vlds_brc_elem<float>(pr + 1 * 264 + vbase + r + 1, 0);
        n0_0 = simd_inst::vadd(n0_0, simd_inst::vmul(b0, ek1_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n0_1 = simd_inst::vadd(n0_1, simd_inst::vmul(b0, ek1_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n1_0 = simd_inst::vadd(n1_0, simd_inst::vmul(b1, ek1_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n1_1 = simd_inst::vadd(n1_1, simd_inst::vmul(b1, ek1_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      }
      if (prev_count >= 3) {
        auto c0 = simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + vbase + r + 0, 0);
        auto c1 = simd_inst::vlds_brc_elem<float>(pr + 2 * 264 + vbase + r + 1, 0);
        n0_0 = simd_inst::vadd(n0_0, simd_inst::vmul(c0, k2_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n0_1 = simd_inst::vadd(n0_1, simd_inst::vmul(c0, k2_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n1_0 = simd_inst::vadd(n1_0, simd_inst::vmul(c1, k2_0, all32, MODE_ZEROING), all32, MODE_ZEROING);
        n1_1 = simd_inst::vadd(n1_1, simd_inst::vmul(c1, k2_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      }

      simd_inst::vsts_norm(n0_0, tmp + (dr + 0) * 128 + 0,  0, all32);
      simd_inst::vsts_norm(n0_1, tmp + (dr + 0) * 128 + 64, 0, all32);
      simd_inst::vsts_norm(n1_0, tmp + (dr + 1) * 128 + 0,  0, all32);
      simd_inst::vsts_norm(n1_1, tmp + (dr + 1) * 128 + 64, 0, all32);

      auto am0 = simd_inst::vmax(simd_inst::vabs(n0_0, all32, MODE_ZEROING), simd_inst::vabs(n0_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto am1 = simd_inst::vmax(simd_inst::vabs(n1_0, all32, MODE_ZEROING), simd_inst::vabs(n1_1, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto pk0 = simd_inst::vmax(simd_inst::vcmax(am0, all32, MODE_ZEROING), eps_v, all32, MODE_ZEROING);
      auto pk1 = simd_inst::vmax(simd_inst::vcmax(am1, all32, MODE_ZEROING), eps_v, all32, MODE_ZEROING);
      simd_inst::vsts_1st(simd_inst::vmul(pk0, inv448, all32, MODE_ZEROING), Ssc + vbase + r + 0, 0, one32);
      simd_inst::vsts_1st(simd_inst::vmul(pk1, inv448, all32, MODE_ZEROING), Ssc + vbase + r + 1, 0, one32);
    }
    simd_inst::mem_bar(VST_VLD);

    // Single vectorized reciprocal for all 8 scales!
    auto sc8 = simd_inst::vlds_norm<float>(Ssc + vbase + r0, 0);
    auto rcp8 = simd_inst::vdiv(one_v, sc8, all32, MODE_ZEROING);
    simd_inst::vsts_norm(rcp8, rcp, 0, all32);
    simd_inst::mem_bar(VST_VLD);

    // Pass 2 (8 rows): hardware 1-cycle FP32 -> E4M3 + vsts_pack_quarter directly to Sfp8!
    for (int32_t dr = 0; dr < 8; ++dr) {
      int32_t r = r0 + dr;
      auto rb = simd_inst::vlds_brc_elem<float>(rcp + dr, 0);
      auto y0 = simd_inst::vmul(simd_inst::vlds_norm<float>(tmp + dr * 128 + 0, 0), rb, all32, MODE_ZEROING);
      auto y1 = simd_inst::vmul(simd_inst::vlds_norm<float>(tmp + dr * 128 + 64, 0), rb, all32, MODE_ZEROING);
      auto fq0 = simd_inst::vcvt<fp8_e4_t>(y0, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
      auto fq1 = simd_inst::vcvt<fp8_e4_t>(y1, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
      simd_inst::vsts_pack_quarter(fq0, Sfp8 + r * 128 + 0,  0, m8);
      simd_inst::vsts_pack_quarter(fq1, Sfp8 + r * 128 + 64, 0, m8);
    }
  }
}

// v5.1 Pure-Hardware Cold-step BF16 -> FP8 tile64 conversion (0 PIPE_S, 0 V_S/S_V!)
__simd_vf__ inline void n1_v51_cold_bf16_to_fp8_tile64_vf(
    __ubuf__ void* state_bf16_v,
    __ubuf__ void* state_fp8_v,
    __ubuf__ void* s_scale_v,
    __ubuf__ void* rcp_v,
    int32_t vbase) {
  __ubuf__ bfloat16_t* Sb = (__ubuf__ bfloat16_t*)state_bf16_v;
  __ubuf__ fp8_e4_t* Sfp8 = (__ubuf__ fp8_e4_t*)state_fp8_v;
  __ubuf__ float* Ssc = (__ubuf__ float*)s_scale_v;
  __ubuf__ float* rcp = (__ubuf__ float*)rcp_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool m8 = asc_create_mask_b8(PAT_ALL);
  auto eps_v = simd_inst::vdup<float>(1.0e-12f, all32, MODE_ZEROING);
  auto inv448 = simd_inst::vdup<float>(1.0f / 448.0f, all32, MODE_ZEROING);
  auto one_v = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t r = 0; r < 64; ++r) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(Sb + r * 128, 0);
    auto pr = simd_inst::vintlv(
        simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING),
        simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING));
    auto am = simd_inst::vmax(simd_inst::vabs(pr.v0, all32, MODE_ZEROING), simd_inst::vabs(pr.v1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto pk = simd_inst::vmax(simd_inst::vcmax(am, all32, MODE_ZEROING), eps_v, all32, MODE_ZEROING);
    simd_inst::vsts_1st(simd_inst::vmul(pk, inv448, all32, MODE_ZEROING), Ssc + vbase + r, 0, one32);
  }
  simd_inst::mem_bar(VST_VLD);

  auto sc64 = simd_inst::vlds_norm<float>(Ssc + vbase, 0);
  auto rcp64 = simd_inst::vdiv(one_v, sc64, all32, MODE_ZEROING);
  simd_inst::vsts_norm(rcp64, rcp, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  for (int32_t r = 0; r < 64; ++r) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(Sb + r * 128, 0);
    auto pr = simd_inst::vintlv(
        simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING),
        simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING));
    auto rb = simd_inst::vlds_brc_elem<float>(rcp + r, 0);
    auto y0 = simd_inst::vmul(pr.v0, rb, all32, MODE_ZEROING);
    auto y1 = simd_inst::vmul(pr.v1, rb, all32, MODE_ZEROING);
    auto fq0 = simd_inst::vcvt<fp8_e4_t>(y0, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
    auto fq1 = simd_inst::vcvt<fp8_e4_t>(y1, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(fq0, Sfp8 + r * 128 + 0,  0, m8);
    simd_inst::vsts_pack_quarter(fq1, Sfp8 + r * 128 + 64, 0, m8);
  }
}

'''



def make_gdn_n1_v5_fp8_kernel(
    *,
    hk: int = 16,
    hv: int = 32,
    window: int = 3,
    blocks: int = 28,
    max_tokens: int = 512,
    max_pages: int = 8192,
    has_lazy: bool = True,
    has_gated_norm: bool = True,
    norm_eps: float = 1e-6,
    scale: float = 128.0 ** -0.5,
) -> Any:
    """Build GDN N-1 v5 MIX (28 AIC + 56 AIV) kernel with in-place Per-Row FP8-E4M3FN state (16.5 KB/head)."""
    import tilelang
    import tilelang.ascend.language as T

    ratio = hv // hk
    assert ratio == 2, f"N-1 expects hv//hk == 2 (got {hv}/{hk})"
    height = ratio * HEAD_DIM  # 256
    dma_slots = 2
    max_qkv_rows = max_tokens * 128
    max_gb_rows = max_tokens * 4
    max_state_rows = max_pages * 16384
    max_state_fp8_rows = max_pages * 32768
    max_replay_elems = max_pages * 131072

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def gdn_n1_v5_fp8_kernel(
            A: T.Tensor((hv,), "float32"),
            G: T.Tensor((max_gb_rows, hv), "bfloat16"),
            B: T.Tensor((max_gb_rows, hv), "bfloat16"),
            Bias: T.Tensor((hv,), "float32"),
            Q: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            K: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            V: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            Q_fp8: T.Tensor((max_tokens, hk, HEAD_DIM), "float8_e4m3fn"),
            K_fp8: T.Tensor((max_tokens, hk, HEAD_DIM), "float8_e4m3fn"),
            Q_sc: T.Tensor((max_tokens, hk), "float32"),
            K_sc: T.Tensor((max_tokens, hk), "float32"),
            S_bf16: T.Tensor((max_state_rows, HEAD_DIM), "bfloat16"),
            S_fp8: T.Tensor((max_state_fp8_rows, HEAD_DIM), "float8_e4m3fn"),
            S_sc: T.Tensor((max_state_rows, LAZY_TILE), "float32"),
            R: T.Tensor((max_replay_elems,), "float32"),
            Off: T.Tensor((max_tokens + 1,), "int32"),
            PageIds: T.Tensor((max_tokens,), "int32"),
            PendingLens: T.Tensor((max_pages,), "int32"),
            Z: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            NormW: T.Tensor((HEAD_DIM,), "float32"),
            Out: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            Params: T.Tensor((11,), "int64"),
        ) -> None:
            with T.Kernel(blocks) as block:
                T.import_source(_N1_CPP_HEADER)

                rows = T.Cast("int32", Params[0])
                pages = T.Cast("int32", Params[1])
                q_rst = T.Cast("int32", Params[2]) // HEAD_DIM
                k_rst = T.Cast("int32", Params[3]) // HEAD_DIM
                v_rst = T.Cast("int32", Params[4]) // HEAD_DIM
                g_rst = T.Cast("int32", Params[5]) // hv
                b_rst = T.Cast("int32", Params[6]) // hv
                o_rst = T.Cast("int32", Params[7]) // HEAD_DIM
                s_page_rows = T.Cast("int32", Params[8] // HEAD_DIM)
                s_page_fp8_rows = s_page_rows * 2
                r_page_stride = T.Cast("int32", Params[9])
                z_rst = T.Cast("int32", Params[10]) // HEAD_DIM
                total_tasks = rows * hk
                waves = (total_tasks + blocks - 1) // blocks

                # AIC L1 / L0C (strict 2-slot double-buffered zero-based h0/h1, 216 KB << 512 KB L1)
                state_bf16_h0_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "bfloat16")
                state_bf16_h1_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "bfloat16")
                state_bf16_h0_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "bfloat16")
                state_bf16_h1_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "bfloat16")
                state_fp8_h0_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float8_e4m3fn")
                state_fp8_h1_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float8_e4m3fn")
                state_fp8_h0_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float8_e4m3fn")
                state_fp8_h1_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float8_e4m3fn")
                probes_bf16_l1_0 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "bfloat16")
                probes_bf16_l1_1 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "bfloat16")
                probes_fp8_l1_0 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float8_e4m3fn")
                probes_fp8_l1_1 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float8_e4m3fn")
                gram_l0c = T.alloc_l0c((PROBE_ROWS, PROBE_ROWS), "float32")
                proj_h0_l0c = T.alloc_l0c((PROBE_ROWS, HEAD_DIM), "float32")
                proj_h1_l0c = T.alloc_l0c((PROBE_ROWS, HEAD_DIM), "float32")

                # Dual-copy & AIV UB (zero-based h0/h1)
                proj_dc_h0_0 = T.alloc_shared((PROBE_STRIDE, HEAD_DIM), "float32")
                proj_dc_h1_0 = T.alloc_shared((PROBE_STRIDE, HEAD_DIM), "float32")
                proj_dc_h0_1 = T.alloc_shared((PROBE_STRIDE, HEAD_DIM), "float32")
                proj_dc_h1_1 = T.alloc_shared((PROBE_STRIDE, HEAD_DIM), "float32")
                gram_dc_0 = T.alloc_shared((PROBE_STRIDE, PROBE_ROWS), "float32")
                gram_dc_1 = T.alloc_shared((PROBE_STRIDE, PROBE_ROWS), "float32")
                v_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                k_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                q_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                z_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                out_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                out_f32_ub = T.alloc_shared((window, HEAD_DIM), "float32")
                replay_ub = T.alloc_shared((dma_slots, window, REPLAY_UB_STRIDE), "float32")
                prev_replay_ub = T.alloc_shared((dma_slots, window, REPLAY_UB_STRIDE), "float32")
                state_fp8_ub = T.alloc_shared((dma_slots, LAZY_TILE, HEAD_DIM), "float8_e4m3fn")
                state_bf16_cold_ub = T.alloc_shared((LAZY_TILE, HEAD_DIM), "bfloat16")
                tmp_f32_ub = T.alloc_shared((8, HEAD_DIM), "float32")
                rcp_f32_ub = T.alloc_shared((64,), "float32")
                s_scale_ub = T.alloc_shared((dma_slots, 2, LAZY_TILE), "float32")
                probe_sc_ub = T.alloc_shared((dma_slots, 16), "float32")
                a_log_ub = T.alloc_shared((64,), "float32")
                bias_ub = T.alloc_shared((64,), "float32")
                norm_w_ub = T.alloc_shared((HEAD_DIM,), "float32")
                gate_ub = T.alloc_shared((dma_slots, 16), "float32")
                sqsum_ub = T.alloc_shared((8,), "float32")
                dec_all_ub = T.alloc_shared((window, 64), "float32")
                bet_all_ub = T.alloc_shared((window, 64), "float32")
                g_tok_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")
                b_tok_ub = T.alloc_shared((dma_slots, window, HEAD_DIM), "bfloat16")

                with T.Cube():
                    T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_set", 0))
                    T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_set", 1))
                    T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 0))
                    T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 1))
                    for wave in T.serial(waves):
                        slot = wave % dma_slots
                        task = wave * blocks + block
                        active = task < total_tasks
                        safe_task = T.min(task, T.max(total_tasks - 1, 0))
                        row = safe_task // hk
                        head = safe_task % hk
                        raw_page = T.Cast("int32", PageIds[row])
                        valid_page = active and raw_page > 0 and raw_page < pages
                        page = T.if_then_else(valid_page, raw_page, 0)
                        raw_prev = T.if_then_else(has_lazy and valid_page, PendingLens[page], 0)
                        is_fp8 = valid_page and raw_prev > 0
                        begin = Off[row]
                        end = Off[row + 1]
                        seg_len = T.if_then_else(
                            active and begin >= 0 and begin <= end and end - begin <= window,
                            end - begin,
                            0,
                        )
                        T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_wait", slot))

                        if slot == 0:
                            for cp in T.unroll(2):
                                for pos in T.unroll(PROBE_CAP):
                                    tok = T.if_then_else(pos < seg_len, begin + pos, 0)
                                    k_row = tok * k_rst + head
                                    q_row = tok * q_rst + head
                                    T.copy(K[k_row, 0:HEAD_DIM], probes_bf16_l1_0[cp * PROBE_STRIDE + pos, 0:HEAD_DIM])
                                    T.copy(Q[q_row, 0:HEAD_DIM], probes_bf16_l1_0[cp * PROBE_STRIDE + PROBE_CAP + pos, 0:HEAD_DIM])
                            if is_fp8:
                                s0_fp8 = page * s_page_fp8_rows + (head * 2 + 0) * 256
                                s1_fp8 = page * s_page_fp8_rows + (head * 2 + 1) * 256
                                for cp in T.unroll(2):
                                    for pos in T.unroll(PROBE_CAP):
                                        tok = T.if_then_else(pos < seg_len, begin + pos, 0)
                                        T.copy(K_fp8[tok, head, 0:HEAD_DIM], probes_fp8_l1_0[cp * PROBE_STRIDE + pos, 0:HEAD_DIM])
                                        T.copy(Q_fp8[tok, head, 0:HEAD_DIM], probes_fp8_l1_0[cp * PROBE_STRIDE + PROBE_CAP + pos, 0:HEAD_DIM])
                                T.copy(S_fp8[s0_fp8 : s0_fp8 + HEAD_DIM, 0:HEAD_DIM], state_fp8_h0_l1_0[0:HEAD_DIM, 0:HEAD_DIM])
                                T.copy(S_fp8[s1_fp8 : s1_fp8 + HEAD_DIM, 0:HEAD_DIM], state_fp8_h1_l1_0[0:HEAD_DIM, 0:HEAD_DIM])
                                T.evaluate(T.call_extern("handle", "n1_cube_mte2_mte1_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 0))
                                T.gemm(probes_bf16_l1_0, probes_bf16_l1_0, gram_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_fix_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 1))
                                T.gemm(probes_fp8_l1_0, state_fp8_h0_l1_0, proj_h0_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.gemm(probes_fp8_l1_0, state_fp8_h1_l1_0, proj_h1_l0c, transpose_B=True, clear_accum=True)
                            else:
                                s_base = page * s_page_rows + head * height
                                T.copy(S_bf16[s_base : s_base + HEAD_DIM, 0:HEAD_DIM], state_bf16_h0_l1_0[0:HEAD_DIM, 0:HEAD_DIM])
                                T.copy(S_bf16[s_base + HEAD_DIM : s_base + height, 0:HEAD_DIM], state_bf16_h1_l1_0[0:HEAD_DIM, 0:HEAD_DIM])
                                T.evaluate(T.call_extern("handle", "n1_cube_mte2_mte1_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 0))
                                T.gemm(probes_bf16_l1_0, probes_bf16_l1_0, gram_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_fix_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 1))
                                T.gemm(probes_bf16_l1_0, state_bf16_h0_l1_0, proj_h0_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.gemm(probes_bf16_l1_0, state_bf16_h1_l1_0, proj_h1_l0c, transpose_B=True, clear_accum=True)
                        else:
                            for cp in T.unroll(2):
                                for pos in T.unroll(PROBE_CAP):
                                    tok = T.if_then_else(pos < seg_len, begin + pos, 0)
                                    k_row = tok * k_rst + head
                                    q_row = tok * q_rst + head
                                    T.copy(K[k_row, 0:HEAD_DIM], probes_bf16_l1_1[cp * PROBE_STRIDE + pos, 0:HEAD_DIM])
                                    T.copy(Q[q_row, 0:HEAD_DIM], probes_bf16_l1_1[cp * PROBE_STRIDE + PROBE_CAP + pos, 0:HEAD_DIM])
                            if is_fp8:
                                s0_fp8 = page * s_page_fp8_rows + (head * 2 + 0) * 256
                                s1_fp8 = page * s_page_fp8_rows + (head * 2 + 1) * 256
                                for cp in T.unroll(2):
                                    for pos in T.unroll(PROBE_CAP):
                                        tok = T.if_then_else(pos < seg_len, begin + pos, 0)
                                        T.copy(K_fp8[tok, head, 0:HEAD_DIM], probes_fp8_l1_1[cp * PROBE_STRIDE + pos, 0:HEAD_DIM])
                                        T.copy(Q_fp8[tok, head, 0:HEAD_DIM], probes_fp8_l1_1[cp * PROBE_STRIDE + PROBE_CAP + pos, 0:HEAD_DIM])
                                T.copy(S_fp8[s0_fp8 : s0_fp8 + HEAD_DIM, 0:HEAD_DIM], state_fp8_h0_l1_1[0:HEAD_DIM, 0:HEAD_DIM])
                                T.copy(S_fp8[s1_fp8 : s1_fp8 + HEAD_DIM, 0:HEAD_DIM], state_fp8_h1_l1_1[0:HEAD_DIM, 0:HEAD_DIM])
                                T.evaluate(T.call_extern("handle", "n1_cube_mte2_mte1_sync", 1))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 0))
                                T.gemm(probes_bf16_l1_1, probes_bf16_l1_1, gram_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_fix_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 1))
                                T.gemm(probes_fp8_l1_1, state_fp8_h0_l1_1, proj_h0_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.gemm(probes_fp8_l1_1, state_fp8_h1_l1_1, proj_h1_l0c, transpose_B=True, clear_accum=True)
                            else:
                                s_base = page * s_page_rows + head * height
                                T.copy(S_bf16[s_base : s_base + HEAD_DIM, 0:HEAD_DIM], state_bf16_h0_l1_1[0:HEAD_DIM, 0:HEAD_DIM])
                                T.copy(S_bf16[s_base + HEAD_DIM : s_base + height, 0:HEAD_DIM], state_bf16_h1_l1_1[0:HEAD_DIM, 0:HEAD_DIM])
                                T.evaluate(T.call_extern("handle", "n1_cube_mte2_mte1_sync", 1))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 0))
                                T.gemm(probes_bf16_l1_1, probes_bf16_l1_1, gram_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_fix_sync", 0))
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 1))
                                T.gemm(probes_bf16_l1_1, state_bf16_h0_l1_1, proj_h0_l0c, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                                T.gemm(probes_bf16_l1_1, state_bf16_h1_l1_1, proj_h1_l0c, transpose_B=True, clear_accum=True)

                        T.evaluate(T.call_extern("handle", "n1_cube_m_fix_sync", 1))
                        T.evaluate(T.call_extern("handle", "n1_cube_m_mte1_sync"))
                        T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_set", slot))
                        if wave >= dma_slots:
                            T.evaluate(T.call_extern("handle", "n1_aic_wait_free", slot))
                        if slot == 0:
                            T.dual_copy(gram_l0c, gram_dc_0)
                            T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 0))
                            T.dual_copy(proj_h0_l0c, proj_dc_h0_0)
                            T.dual_copy(proj_h1_l0c, proj_dc_h1_0)
                            T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 1))
                        else:
                            T.dual_copy(gram_l0c, gram_dc_1)
                            T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 0))
                            T.dual_copy(proj_h0_l0c, proj_dc_h0_1)
                            T.dual_copy(proj_h1_l0c, proj_dc_h1_1)
                            T.evaluate(T.call_extern("handle", "n1_cube_fix_m_set", 1))
                        T.evaluate(T.call_extern("handle", "n1_aic_arrive_proj", slot))

                    T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_wait", 0))
                    T.evaluate(T.call_extern("handle", "n1_cube_mte1_mte2_wait", 1))
                    T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 0))
                    T.evaluate(T.call_extern("handle", "n1_cube_fix_m_wait", 1))

                with T.Vector(2) as sid:
                    T.copy(A[0:hv], a_log_ub[0:hv])
                    T.copy(Bias[0:hv], bias_ub[0:hv])
                    if has_gated_norm:
                        T.copy(NormW[0:HEAD_DIM], norm_w_ub[0:HEAD_DIM])
                    T.evaluate(T.call_extern("handle", "n1_mte2_v_set", 7))
                    T.evaluate(T.call_extern("handle", "n1_mte2_v_wait", 7))

                    for slot in T.unroll(dma_slots):
                        T.evaluate(T.call_extern("handle", "n1_v_mte2_set", 4 + slot))
                        T.evaluate(T.call_extern("handle", "n1_mte3_v_set", 4 + slot))
                        if has_gated_norm:
                            T.evaluate(T.call_extern("handle", "n1_v_mte2_set_z", slot))
                    if has_lazy:
                        T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 6))
                        T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 7))

                    for wave in T.serial(waves):
                        slot = wave % dma_slots
                        task = wave * blocks + block
                        active = task < total_tasks
                        safe_task = T.min(task, T.max(total_tasks - 1, 0))
                        row = safe_task // hk
                        head = safe_task % hk
                        h_v = head * ratio + sid
                        proj_col0 = sid * HEAD_DIM
                        raw_page = T.Cast("int32", PageIds[row])
                        valid_page = active and raw_page > 0 and raw_page < pages
                        page = T.if_then_else(valid_page, raw_page, 0)
                        begin = Off[row]
                        end = Off[row + 1]
                        seg_len = T.if_then_else(
                            active and begin >= 0 and begin <= end and end - begin <= window,
                            end - begin,
                            0,
                        )
                        raw_prev = T.if_then_else(has_lazy and valid_page, PendingLens[page], 0)
                        prev_count = T.min(T.max(raw_prev, 0), window)
                        is_fp8 = valid_page and prev_count > 0
                        s_row0 = page * s_page_rows + h_v * HEAD_DIM
                        s_fp8_row0 = page * s_page_fp8_rows + h_v * 256
                        s_sc_row0 = page * s_page_rows + h_v * HEAD_DIM + LAZY_TILE

                        T.evaluate(T.call_extern("handle", "n1_aiv_wait_proj", slot))
                        T.evaluate(T.call_extern("handle", "n1_v_mte2_wait", 4 + slot))

                        if active and seg_len > 0:
                            for pos in T.unroll(window):
                                if pos < seg_len:
                                    tok = begin + pos
                                    v_row = tok * v_rst + h_v
                                    k_row = tok * k_rst + head
                                    g_row = tok * g_rst
                                    b_row = tok * b_rst
                                    T.copy(V[v_row, 0:HEAD_DIM], v_ub[slot, pos, 0:HEAD_DIM])
                                    T.copy(K[k_row, 0:HEAD_DIM], k_ub[slot, pos, 0:HEAD_DIM])
                                    T.copy(G[g_row, 0:hv], g_tok_ub[slot, pos, 0:hv])
                                    T.copy(B[b_row, 0:hv], b_tok_ub[slot, pos, 0:hv])
                                    if is_fp8:
                                        q_row = tok * q_rst + head
                                        T.copy(Q[q_row, 0:HEAD_DIM], q_ub[slot, pos, 0:HEAD_DIM])

                        if is_fp8:
                            for pos in T.unroll(window):
                                if pos < prev_count:
                                    r_off = page * r_page_stride + (h_v * window + pos) * REPLAY_DIM
                                    T.copy(R[r_off : r_off + REPLAY_DIM], prev_replay_ub[slot, pos, 0:REPLAY_DIM])
                            # Load 512 B per-row S_scale (for both proj rescale and recur dequant!)
                            T.copy(S_sc[s_sc_row0 : s_sc_row0 + 2, 0:LAZY_TILE], s_scale_ub[slot, 0:2, 0:LAZY_TILE])
                        T.evaluate(T.call_extern("handle", "n1_mte2_v_set", 4 + slot))

                        if is_fp8:
                            # Load ONLY 8 KB S_fp8 tile0 (half of v3 16 KB!)
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 6))
                            T.copy(S_fp8[s_fp8_row0 : s_fp8_row0 + LAZY_TILE, 0:HEAD_DIM], state_fp8_ub[0, 0:LAZY_TILE, 0:HEAD_DIM])
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_set", 6))

                        if has_gated_norm:
                            T.evaluate(T.call_extern("handle", "n1_v_mte2_wait_z", slot))
                            if active and seg_len > 0:
                                for pos in T.unroll(window):
                                    if pos < seg_len:
                                        tok = begin + pos
                                        z_row = tok * z_rst + h_v
                                        T.copy(Z[z_row, 0:HEAD_DIM], z_ub[slot, pos, 0:HEAD_DIM])
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_set_z", slot))

                        if is_fp8 and active and seg_len > 0:
                            for pos in T.unroll(window):
                                if pos < seg_len:
                                    tok = begin + pos
                                    probe_sc_ub[slot, pos] = K_sc[tok, head]
                                    probe_sc_ub[slot, 4 + pos] = Q_sc[tok, head]

                        if slot == 0:
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "n1_compute_inv_norms_s",
                                    T.access_ptr(gram_dc_0[0, 0], "r"),
                                    T.access_ptr(gate_ub[0, 0], "w"),
                                    seg_len,
                                    T.if_then_else(valid_page, 1, 0),
                                )
                            )
                        else:
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "n1_compute_inv_norms_s",
                                    T.access_ptr(gram_dc_1[0, 0], "r"),
                                    T.access_ptr(gate_ub[1, 0], "w"),
                                    seg_len,
                                    T.if_then_else(valid_page, 1, 0),
                                )
                            )

                        if is_fp8:
                            # Prefetch ONLY 8 KB S_fp8 tile1 overlapping with verify VF + tile0 recur!
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 7))
                            T.copy(S_fp8[s_fp8_row0 + LAZY_TILE : s_fp8_row0 + HEAD_DIM, 0:HEAD_DIM], state_fp8_ub[1, 0:LAZY_TILE, 0:HEAD_DIM])
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_set", 7))

                        T.evaluate(T.call_extern("handle", "n1_mte2_v_wait", 4 + slot))
                        T.evaluate(T.call_extern("handle", "n1_s_v_sync", 0))
                        T.evaluate(T.call_extern("handle", "n1_mte3_v_wait", 4 + slot))

                        if active and seg_len > 0:
                            if is_fp8:
                                if slot == 0:
                                    if sid == 0:
                                        T.evaluate(T.call_extern("handle", "n1_v5_rescale_proj_vf", T.access_ptr(proj_dc_h0_0[0, 0], "rw"), T.access_ptr(probe_sc_ub[slot, 0], "r"), T.access_ptr(s_scale_ub[slot, 0, 0], "r"), seg_len))
                                    else:
                                        T.evaluate(T.call_extern("handle", "n1_v5_rescale_proj_vf", T.access_ptr(proj_dc_h1_0[0, 0], "rw"), T.access_ptr(probe_sc_ub[slot, 0], "r"), T.access_ptr(s_scale_ub[slot, 0, 0], "r"), seg_len))
                                else:
                                    if sid == 0:
                                        T.evaluate(T.call_extern("handle", "n1_v5_rescale_proj_vf", T.access_ptr(proj_dc_h0_1[0, 0], "rw"), T.access_ptr(probe_sc_ub[slot, 0], "r"), T.access_ptr(s_scale_ub[slot, 0, 0], "r"), seg_len))
                                    else:
                                        T.evaluate(T.call_extern("handle", "n1_v5_rescale_proj_vf", T.access_ptr(proj_dc_h1_1[0, 0], "rw"), T.access_ptr(probe_sc_ub[slot, 0], "r"), T.access_ptr(s_scale_ub[slot, 0, 0], "r"), seg_len))
                            if valid_page:
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "n1_compute_gates_vf",
                                        T.access_ptr(a_log_ub[0], "r"),
                                        T.access_ptr(bias_ub[0], "r"),
                                        T.access_ptr(g_tok_ub[slot, 0, 0], "r"),
                                        T.access_ptr(b_tok_ub[slot, 0, 0], "r"),
                                        T.access_ptr(dec_all_ub[0, 0], "w"),
                                        T.access_ptr(bet_all_ub[0, 0], "w"),
                                        seg_len,
                                    )
                                )
                            if slot == 0:
                                if sid == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "n1_verify_head_vf",
                                            T.access_ptr(proj_dc_h0_0[0, 0], "r"),
                                            T.access_ptr(gram_dc_0[0, 0], "r"),
                                            T.access_ptr(v_ub[0, 0, 0], "r"),
                                            T.access_ptr(k_ub[0, 0, 0], "r"),
                                            T.access_ptr(q_ub[0, 0, 0], "r"),
                                            T.access_ptr(prev_replay_ub[0, 0, 0], "r"),
                                            T.access_ptr(dec_all_ub[0, 0], "r"),
                                            T.access_ptr(bet_all_ub[0, 0], "r"),
                                            T.access_ptr(gate_ub[0, 0], "r"),
                                            T.access_ptr(out_ub[0, 0, 0], "w"),
                                            T.access_ptr(out_f32_ub[0, 0], "w"),
                                            T.access_ptr(sqsum_ub[0], "w"),
                                            T.access_ptr(replay_ub[0, 0, 0], "w"),
                                            h_v,
                                            T.if_then_else(valid_page, 1, 0),
                                            prev_count,
                                            seg_len,
                                            T.Cast("float32", scale),
                                            1 if has_lazy else 0,
                                            1 if has_gated_norm else 0,
                                        )
                                    )
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "n1_verify_head_vf",
                                            T.access_ptr(proj_dc_h1_0[0, 0], "r"),
                                            T.access_ptr(gram_dc_0[0, 0], "r"),
                                            T.access_ptr(v_ub[0, 0, 0], "r"),
                                            T.access_ptr(k_ub[0, 0, 0], "r"),
                                            T.access_ptr(q_ub[0, 0, 0], "r"),
                                            T.access_ptr(prev_replay_ub[0, 0, 0], "r"),
                                            T.access_ptr(dec_all_ub[0, 0], "r"),
                                            T.access_ptr(bet_all_ub[0, 0], "r"),
                                            T.access_ptr(gate_ub[0, 0], "r"),
                                            T.access_ptr(out_ub[0, 0, 0], "w"),
                                            T.access_ptr(out_f32_ub[0, 0], "w"),
                                            T.access_ptr(sqsum_ub[0], "w"),
                                            T.access_ptr(replay_ub[0, 0, 0], "w"),
                                            h_v,
                                            T.if_then_else(valid_page, 1, 0),
                                            prev_count,
                                            seg_len,
                                            T.Cast("float32", scale),
                                            1 if has_lazy else 0,
                                            1 if has_gated_norm else 0,
                                        )
                                    )
                            else:
                                if sid == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "n1_verify_head_vf",
                                            T.access_ptr(proj_dc_h0_1[0, 0], "r"),
                                            T.access_ptr(gram_dc_1[0, 0], "r"),
                                            T.access_ptr(v_ub[1, 0, 0], "r"),
                                            T.access_ptr(k_ub[1, 0, 0], "r"),
                                            T.access_ptr(q_ub[1, 0, 0], "r"),
                                            T.access_ptr(prev_replay_ub[1, 0, 0], "r"),
                                            T.access_ptr(dec_all_ub[0, 0], "r"),
                                            T.access_ptr(bet_all_ub[0, 0], "r"),
                                            T.access_ptr(gate_ub[1, 0], "r"),
                                            T.access_ptr(out_ub[1, 0, 0], "w"),
                                            T.access_ptr(out_f32_ub[0, 0], "w"),
                                            T.access_ptr(sqsum_ub[0], "w"),
                                            T.access_ptr(replay_ub[1, 0, 0], "w"),
                                            h_v,
                                            T.if_then_else(valid_page, 1, 0),
                                            prev_count,
                                            seg_len,
                                            T.Cast("float32", scale),
                                            1 if has_lazy else 0,
                                            1 if has_gated_norm else 0,
                                        )
                                    )
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "n1_verify_head_vf",
                                            T.access_ptr(proj_dc_h1_1[0, 0], "r"),
                                            T.access_ptr(gram_dc_1[0, 0], "r"),
                                            T.access_ptr(v_ub[1, 0, 0], "r"),
                                            T.access_ptr(k_ub[1, 0, 0], "r"),
                                            T.access_ptr(q_ub[1, 0, 0], "r"),
                                            T.access_ptr(prev_replay_ub[1, 0, 0], "r"),
                                            T.access_ptr(dec_all_ub[0, 0], "r"),
                                            T.access_ptr(bet_all_ub[0, 0], "r"),
                                            T.access_ptr(gate_ub[1, 0], "r"),
                                            T.access_ptr(out_ub[1, 0, 0], "w"),
                                            T.access_ptr(out_f32_ub[0, 0], "w"),
                                            T.access_ptr(sqsum_ub[0], "w"),
                                            T.access_ptr(replay_ub[1, 0, 0], "w"),
                                            h_v,
                                            T.if_then_else(valid_page, 1, 0),
                                            prev_count,
                                            seg_len,
                                            T.Cast("float32", scale),
                                            1 if has_lazy else 0,
                                            1 if has_gated_norm else 0,
                                        )
                                    )
                            if wave + dma_slots < waves:
                                T.evaluate(T.call_extern("handle", "n1_aiv_arrive_free", slot))
                            if has_gated_norm and valid_page:
                                T.evaluate(T.call_extern("handle", "n1_v_s_set"))
                        elif wave + dma_slots < waves:
                            T.evaluate(T.call_extern("handle", "n1_aiv_arrive_free", slot))

                        # Tile0 FP8 recur + writeback (v5.1 pure PIPE_V: 0 PIPE_S, 0 V_S/S_V!)
                        if is_fp8:
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_wait", 6))
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "n1_v51_lazy_recur_fp8_tile64_vf",
                                    T.access_ptr(state_fp8_ub[0, 0, 0], "rw"),
                                    T.access_ptr(s_scale_ub[slot, 0, 0], "rw"),
                                    T.access_ptr(prev_replay_ub[slot, 0, 0], "r"),
                                    T.access_ptr(tmp_f32_ub[0, 0], "w"),
                                    T.access_ptr(rcp_f32_ub[0], "w"),
                                    prev_count,
                                    0,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n1_v_mte3_set", 6))
                            T.evaluate(T.call_extern("handle", "n1_v_mte3_wait", 6))
                            T.copy(state_fp8_ub[0, 0:LAZY_TILE, 0:HEAD_DIM], S_fp8[s_fp8_row0 : s_fp8_row0 + LAZY_TILE, 0:HEAD_DIM])
                            T.copy(s_scale_ub[slot, 0, 0:LAZY_TILE], S_sc[s_sc_row0, 0:LAZY_TILE])
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 6))

                        if has_gated_norm:
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_wait_z", slot))
                            if active and seg_len > 0 and valid_page:
                                T.evaluate(T.call_extern("handle", "n1_v_s_wait"))
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "n1_compute_rstd_s",
                                        T.access_ptr(sqsum_ub[0], "rw"),
                                        seg_len,
                                        T.Cast("float32", norm_eps),
                                    )
                                )
                                T.evaluate(T.call_extern("handle", "n1_s_v_set", 1))
                                T.evaluate(T.call_extern("handle", "n1_s_v_wait", 1))
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "n1_gated_rmsnorm_vf",
                                        T.access_ptr(out_f32_ub[0, 0], "r"),
                                        T.access_ptr(z_ub[slot, 0, 0], "r"),
                                        T.access_ptr(norm_w_ub[0], "r"),
                                        T.access_ptr(sqsum_ub[0], "r"),
                                        T.access_ptr(out_ub[slot, 0, 0], "w"),
                                        seg_len,
                                    )
                                )
                            T.evaluate(T.call_extern("handle", "n1_v_mte2_set_z", slot))

                        T.evaluate(T.call_extern("handle", "n1_v_mte3_set", 4 + slot))
                        T.evaluate(T.call_extern("handle", "n1_v_mte3_wait", 4 + slot))
                        if active and seg_len > 0:
                            for pos in T.unroll(window):
                                if pos < seg_len:
                                    tok = begin + pos
                                    o_row = tok * o_rst + h_v
                                    T.copy(out_ub[slot, pos, 0:HEAD_DIM], Out[o_row, 0:HEAD_DIM])
                                    if valid_page:
                                        r_off = page * r_page_stride + (h_v * window + pos) * REPLAY_DIM
                                        T.copy(replay_ub[slot, pos, 0:REPLAY_DIM], R[r_off : r_off + REPLAY_DIM])
                        T.evaluate(T.call_extern("handle", "n1_mte3_v_set", 4 + slot))

                        # Tile1 FP8 recur + writeback (v5.1 pure PIPE_V: 0 PIPE_S, 0 V_S/S_V!)
                        if is_fp8:
                            T.evaluate(T.call_extern("handle", "n1_mte2_v_wait", 7))
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "n1_v51_lazy_recur_fp8_tile64_vf",
                                    T.access_ptr(state_fp8_ub[1, 0, 0], "rw"),
                                    T.access_ptr(s_scale_ub[slot, 0, 0], "rw"),
                                    T.access_ptr(prev_replay_ub[slot, 0, 0], "r"),
                                    T.access_ptr(tmp_f32_ub[0, 0], "w"),
                                    T.access_ptr(rcp_f32_ub[0], "w"),
                                    prev_count,
                                    LAZY_TILE,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n1_v_mte3_set", 7))
                            T.evaluate(T.call_extern("handle", "n1_v_mte3_wait", 7))
                            T.copy(state_fp8_ub[1, 0:LAZY_TILE, 0:HEAD_DIM], S_fp8[s_fp8_row0 + LAZY_TILE : s_fp8_row0 + HEAD_DIM, 0:HEAD_DIM])
                            T.copy(s_scale_ub[slot, 1, 0:LAZY_TILE], S_sc[s_sc_row0 + 1, 0:LAZY_TILE])
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 7))
                        elif has_lazy and valid_page:
                            # Cold first step from P (PendingLens == 0): v5.1 pure PIPE_V BF16->FP8!
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 6))
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 7))
                            for t_id in T.serial(2):
                                t_base = t_id * LAZY_TILE
                                T.copy(S_bf16[s_row0 + t_base : s_row0 + t_base + LAZY_TILE, 0:HEAD_DIM], state_bf16_cold_ub[0:LAZY_TILE, 0:HEAD_DIM])
                                T.ascend_set_flag("MTE2_V", 2)
                                T.ascend_wait_flag("MTE2_V", 2)
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "n1_v51_cold_bf16_to_fp8_tile64_vf",
                                        T.access_ptr(state_bf16_cold_ub[0, 0], "r"),
                                        T.access_ptr(state_fp8_ub[t_id, 0, 0], "w"),
                                        T.access_ptr(s_scale_ub[slot, 0, 0], "w"),
                                        T.access_ptr(rcp_f32_ub[0], "w"),
                                        t_base,
                                    )
                                )
                                T.ascend_set_flag("V_MTE3", 2)
                                T.ascend_wait_flag("V_MTE3", 2)
                                T.copy(state_fp8_ub[t_id, 0:LAZY_TILE, 0:HEAD_DIM], S_fp8[s_fp8_row0 + t_base : s_fp8_row0 + t_base + LAZY_TILE, 0:HEAD_DIM])
                                T.ascend_set_flag("MTE3_MTE2", 2)
                                T.ascend_wait_flag("MTE3_MTE2", 2)
                            T.copy(s_scale_ub[slot, 0:2, 0:LAZY_TILE], S_sc[s_sc_row0 : s_sc_row0 + 2, 0:LAZY_TILE])
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 6))
                            T.evaluate(T.call_extern("handle", "n1_mte3_mte2_set", 7))

                        T.evaluate(T.call_extern("handle", "n1_v_mte2_set", 4 + slot))

                    for slot in T.unroll(dma_slots):
                        T.evaluate(T.call_extern("handle", "n1_v_mte2_wait", 4 + slot))
                        T.evaluate(T.call_extern("handle", "n1_mte3_v_wait", 4 + slot))
                        if has_gated_norm:
                            T.evaluate(T.call_extern("handle", "n1_v_mte2_wait_z", slot))
                    if has_lazy:
                        T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 6))
                        T.evaluate(T.call_extern("handle", "n1_mte3_mte2_wait", 7))

        return gdn_n1_v5_fp8_kernel

    return mk


def build_n1_v5_fp8_elf(
    out_dir: str | Path,
    *,
    has_gated_norm: bool = True,
    max_tokens: int = 512,
    max_pages: int = 8192,
    blocks: int = 28,
) -> Path:
    import re
    import shutil
    import time
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "gdn_n1_v5_fp8_norm" if has_gated_norm else "gdn_n1_v5_fp8_only"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_inc = str(tl_root / "src") if (tl_root / "src").is_dir() else str(tl_root.parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_gdn_n1_v5_fp8_kernel(
        has_gated_norm=has_gated_norm,
        max_tokens=max_tokens,
        max_pages=max_pages,
        blocks=blocks,
    )().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")

    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, "Failed to parse v5 kernel signature"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*&") for tok in m.group(2).split(",") if tok.strip()]
    print(f"[N1-V5-EXPORT] {cpp_path} ({len(src)} B) sym={sym} params={len(param_order)} in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    else:
        shutil.copy2(out_bin, elf_path)
    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(
        json.dumps({"symbol": sym, "progs": blocks, "param_order": param_order, "sha256": sha}, indent=2),
        encoding="utf-8",
    )
    print(f"[N1-V5-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time() - t1:.2f}s", flush=True)
    return elf_path
