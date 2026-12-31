"""
Phase 9 v2: 12-Layer QSA Frontend Super-Fused Pure 56-AIV Direct-ELF (dav-3510)

v2 Key Optimizations (cutting 40.77 us/layer -> ~12-16 us/layer):
  1. Contiguous 6-token-per-AIV tiling (tok = aid*6 + t, t=0..5):
     - Bulk 6KB MTE2 burst for q_raw[6,4,128], main_k[6,2,256], main_v[6,2,256]
     - Bulk MTE2 burst for positions/cslots/mslots/t2r/lpos (eliminates ~40 serial HBM scalar reads!)
     - Bulk 6KB MTE3 burst for q_out[6,4,128]
  2. Batched C++ PIPE_V kernels (eliminates ~250 PIPE_ALL full-pipeline stalls -> ~15 fine-grained syncs!):
     - qf_q4_norm_rope_vf: all 4 heads of a token in one C++ call with VST_VLD only
     - qf_main_kv_batch_pack_vf: all valid tokens' Main K + Main V (up to 12 K + 12 V rows) packed in UB
       before issuing asynchronous back-to-back MTE3 writes!
  3. Zero AIC usage, < 35 KB / 256 KB UB footprint.
"""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

N_AIV = 56

QSA_FRONTEND_CPP_HEADER = r'''
#include <stdint.h>
#include <tl_templates/ascend/simd_inst.h>

__aicore__ inline void qf_barrier_all() {
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void qf_mte2_v() {
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void qf_mte2_s() {
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline void qf_v_mte3() {
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

__aicore__ inline void qf_mte3_v() {
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

__aicore__ inline void qf_v_mte2() {
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void qf_v_s() {
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ inline void qf_s_v() {
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

__aicore__ inline void qf_s_mte3() {
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
}

#define QF_LOAD_BF16_128(ptr, out0, out1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _ev = simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING); \
    auto _od = simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING); \
    auto _pr = simd_inst::vintlv(_ev, _od); \
    (out0) = _pr.v0; \
    (out1) = _pr.v1; \
  } while (0)

#define QF_STORE_BF16_128(in0, in1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((in0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((in1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

__aicore__ inline float qf_round_bf16_s(float x) {
  uint32_t u;
  __builtin_memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1U;
  u = (u + 0x7FFFU + lsb) & 0xFFFF0000U;
  float r;
  __builtin_memcpy(&r, &u, sizeof(r));
  return r;
}

__aicore__ inline float qf_log2_f32_s(float x) {
  uint32_t u;
  __builtin_memcpy(&u, &x, sizeof(u));
  int32_t e = (int32_t)((u >> 23) & 0xFFU) - 127;
  uint32_t mu = (u & 0x007FFFFFU) | 0x3F800000U;
  float m;
  __builtin_memcpy(&m, &mu, sizeof(m));
  float t = (m - 1.0f) / (m + 1.0f);
  float t2 = t * t;
  float poly = t * (1.0f + t2 * (0.333333343f + t2 * (0.200000003f + t2 * 0.142857149f)));
  return (float)e + 2.8853900817779268f * poly;
}

__aicore__ inline int32_t qf_floor_i32_s(float x) {
  int32_t i = (int32_t)x;
  return (x < (float)i) ? (i - 1) : i;
}

__aicore__ inline float qf_rsqrt_f32_s(float x) {
  uint32_t i;
  __builtin_memcpy(&i, &x, sizeof(i));
  i = 0x5f375a86U - (i >> 1);
  float y;
  __builtin_memcpy(&y, &i, sizeof(y));
  float x2 = 0.5f * x;
  y = y * (1.5f - x2 * y * y);
  y = y * (1.5f - x2 * y * y);
  y = y * (1.5f - x2 * y * y);
  y = y * (1.5f - x2 * y * y);
  return y;
}

__simd_vf__ inline void qf_load_weight128_plus1_vf(__ubuf__ void* w_bf16_v, __ubuf__ void* w_f32_v) {
  __ubuf__ bfloat16_t* Wb = (__ubuf__ bfloat16_t*)w_bf16_v;
  __ubuf__ float* Wf = (__ubuf__ float*)w_f32_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto w0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto w1 = w0;
  QF_LOAD_BF16_128(Wb, w0, w1);
  simd_inst::vsts_norm(simd_inst::vadds(w0, 1.0f, all32, MODE_ZEROING), Wf, 0, all32);
  simd_inst::vsts_norm(simd_inst::vadds(w1, 1.0f, all32, MODE_ZEROING), Wf + 64, 0, all32);
}

__simd_vf__ inline void qf_unpack_cossin64_vf(
    __ubuf__ void* cs_bf16_v, __ubuf__ void* cos_f32_v, __ubuf__ void* sin_f32_v) {
  __ubuf__ bfloat16_t* Cs = (__ubuf__ bfloat16_t*)cs_bf16_v;
  __ubuf__ float* Co = (__ubuf__ float*)cos_f32_v;
  __ubuf__ float* Si = (__ubuf__ float*)sin_f32_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto c0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto c1 = c0;
  QF_LOAD_BF16_128(Cs, c0, c1);
  simd_inst::vsts_norm(c0, Co, 0, all32);
  simd_inst::mem_bar(VST_VLD);
  auto s_v = simd_inst::vlds_norm<float>(Co + 32, 0);
  simd_inst::vsts_norm(s_v, Si, 0, m32);
}

// Batched Q: step 1 — compute sqsum for all 4 heads of token t_idx into sq_v[0..3]
// Also unpacks q_raw[t_idx, 0..3, 0..127] into x_f32[0..511]
__simd_vf__ inline void qf_q4_sqsum_vf(
    __ubuf__ void* q_blk_bf16_v, int32_t t_idx, __ubuf__ void* x_f32_v, __ubuf__ void* sq_v) {
  __ubuf__ bfloat16_t* Qb = ((__ubuf__ bfloat16_t*)q_blk_bf16_v) + t_idx * 512;
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Sq = (__ubuf__ float*)sq_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  for (int32_t h = 0; h < 4; ++h) {
    auto x0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto x1 = x0;
    QF_LOAD_BF16_128(Qb + h * 128, x0, x1);
    simd_inst::vsts_norm(x0, Xf + h * 128, 0, all32);
    simd_inst::vsts_norm(x1, Xf + h * 128 + 64, 0, all32);
    auto s0 = simd_inst::vmul(x0, x0, all32, MODE_ZEROING);
    auto s1 = simd_inst::vmul(x1, x1, all32, MODE_ZEROING);
    auto tot = simd_inst::vcadd(simd_inst::vadd(s0, s1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    simd_inst::vsts_1st(tot, Sq + h, 0, one32);
  }
}

__aicore__ inline void qf_rstd_batch_s(__ubuf__ void* sq_v, int32_t n) {
  __ubuf__ float* Sq = (__ubuf__ float*)sq_v;
  for (int32_t i = 0; i < n; ++i) {
    float v = Sq[i] * 0.0078125f + __QF_EPS_F__;
    Sq[i] = qf_rsqrt_f32_s(v);
  }
}

// Batched Q: step 2 — norm + BF16 truncate + RoPE(64) for all 4 heads in-place into q_blk_bf16[t_idx]
__simd_vf__ inline void qf_q4_norm_rope_vf(
    __ubuf__ void* x_f32_v, __ubuf__ void* w_f32_v, __ubuf__ void* rstd_v,
    __ubuf__ void* cos_f32_v, __ubuf__ void* sin_f32_v,
    __ubuf__ void* tmp_bf16_v, __ubuf__ void* scratch_f32_v,
    __ubuf__ void* q_blk_bf16_v, int32_t t_idx) {
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Wf = (__ubuf__ float*)w_f32_v;
  __ubuf__ float* Rstd = (__ubuf__ float*)rstd_v;
  __ubuf__ float* Co = (__ubuf__ float*)cos_f32_v;
  __ubuf__ float* Si = (__ubuf__ float*)sin_f32_v;
  __ubuf__ bfloat16_t* Tmp = (__ubuf__ bfloat16_t*)tmp_bf16_v;
  __ubuf__ float* Sc = (__ubuf__ float*)scratch_f32_v;
  __ubuf__ bfloat16_t* Qout = ((__ubuf__ bfloat16_t*)q_blk_bf16_v) + t_idx * 512;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto w0 = simd_inst::vlds_norm<float>(Wf, 0);
  auto w1 = simd_inst::vlds_norm<float>(Wf + 64, 0);
  auto cos_v = simd_inst::vlds_norm<float>(Co, 0);
  auto sin_v = simd_inst::vlds_norm<float>(Si, 0);

  for (int32_t h = 0; h < 4; ++h) {
    __ubuf__ bfloat16_t* Out = Qout + h * 128;
    auto ir = simd_inst::vlds_brc_elem<float>(Rstd + h, 0);
    auto x0 = simd_inst::vlds_norm<float>(Xf + h * 128, 0);
    auto x1 = simd_inst::vlds_norm<float>(Xf + h * 128 + 64, 0);

    auto n0 = simd_inst::vmul(simd_inst::vmul(x0, ir, all32, MODE_ZEROING), w0, all32, MODE_ZEROING);
    auto n1 = simd_inst::vmul(simd_inst::vmul(x1, ir, all32, MODE_ZEROING), w1, all32, MODE_ZEROING);
    QF_STORE_BF16_128(n0, n1, Out);
    simd_inst::mem_bar(VST_VLD);

    auto nf0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto nf1 = nf0;
    QF_LOAD_BF16_128(Out, nf0, nf1);
    simd_inst::vsts_norm(nf0, Sc, 0, all32);
    simd_inst::mem_bar(VST_VLD);

    auto first = simd_inst::vlds_norm<float>(Sc, 0);
    auto second = simd_inst::vlds_norm<float>(Sc + 32, 0);

    auto b_fc = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(first, cos_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto b_ss = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(second, sin_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto b_sc = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(second, cos_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto b_fs = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(first, sin_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);

    simd_inst::vsts_pack_b32(b_fc, Tmp, 0, m32);
    simd_inst::vsts_pack_b32(b_ss, Tmp + 32, 0, m32);
    simd_inst::vsts_pack_b32(b_sc, Tmp + 64, 0, m32);
    simd_inst::vsts_pack_b32(b_fs, Tmp + 96, 0, m32);
    simd_inst::mem_bar(VST_VLD);

    auto r0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto r1 = r0;
    QF_LOAD_BF16_128(Tmp, r0, r1);
    simd_inst::vsts_norm(r0, Sc, 0, all32);
    simd_inst::vsts_norm(r1, Sc + 64, 0, all32);
    simd_inst::mem_bar(VST_VLD);

    auto fc_f = simd_inst::vlds_norm<float>(Sc, 0);
    auto ss_f = simd_inst::vlds_norm<float>(Sc + 32, 0);
    auto sc_f = simd_inst::vlds_norm<float>(Sc + 64, 0);
    auto fs_f = simd_inst::vlds_norm<float>(Sc + 96, 0);

    auto b_r0 = simd_inst::vcvt<bfloat16_t>(simd_inst::vsub(fc_f, ss_f, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto b_r1 = simd_inst::vcvt<bfloat16_t>(simd_inst::vadd(sc_f, fs_f, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b_r0, Out, 0, m32);
    simd_inst::vsts_pack_b32(b_r1, Out + 32, 0, m32);
  }
}

// Single-head (Path 2 Compressed K): pool4 -> sqsum128 in one VF call!
__simd_vf__ inline void qf_pool4_sqsum128_vf(
    __ubuf__ void* raw4_bf16_v, __ubuf__ void* tmp_bf16_v, __ubuf__ void* x_f32_v, __ubuf__ void* sq_v) {
  __ubuf__ bfloat16_t* R = (__ubuf__ bfloat16_t*)raw4_bf16_v;
  __ubuf__ bfloat16_t* Tmp = (__ubuf__ bfloat16_t*)tmp_bf16_v;
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Sq = (__ubuf__ float*)sq_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto a0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto a1 = a0;
  for (int32_t g = 0; g < 4; ++g) {
    auto x0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto x1 = x0;
    QF_LOAD_BF16_128(R + g * 128, x0, x1);
    a0 = simd_inst::vadd(a0, x0, all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, x1, all32, MODE_ZEROING);
  }
  a0 = simd_inst::vmuls(a0, 0.25f, all32, MODE_ZEROING);
  a1 = simd_inst::vmuls(a1, 0.25f, all32, MODE_ZEROING);
  QF_STORE_BF16_128(a0, a1, Tmp);
  simd_inst::mem_bar(VST_VLD);

  auto p0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto p1 = p0;
  QF_LOAD_BF16_128(Tmp, p0, p1);
  simd_inst::vsts_norm(p0, Xf, 0, all32);
  simd_inst::vsts_norm(p1, Xf + 64, 0, all32);
  auto tot = simd_inst::vcadd(
      simd_inst::vadd(simd_inst::vmul(p0, p0, all32, MODE_ZEROING), simd_inst::vmul(p1, p1, all32, MODE_ZEROING), all32, MODE_ZEROING),
      all32, MODE_ZEROING);
  simd_inst::vsts_1st(tot, Sq, 0, one32);
}

// Path 2: Norm + RoPE(64) + blockmax(4 groups) in ONE VF call!
__simd_vf__ inline void qf_compk_norm_rope_bmax_vf(
    __ubuf__ void* x_f32_v, __ubuf__ void* w_f32_v, __ubuf__ void* rstd_v,
    __ubuf__ void* cos_f32_v, __ubuf__ void* sin_f32_v,
    __ubuf__ void* tmp_bf16_v, __ubuf__ void* out_bf16_v,
    __ubuf__ void* abs_f32_v, __ubuf__ void* bmax_v) {
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Wf = (__ubuf__ float*)w_f32_v;
  __ubuf__ float* Rstd = (__ubuf__ float*)rstd_v;
  __ubuf__ float* Co = (__ubuf__ float*)cos_f32_v;
  __ubuf__ float* Si = (__ubuf__ float*)sin_f32_v;
  __ubuf__ bfloat16_t* Tmp = (__ubuf__ bfloat16_t*)tmp_bf16_v;
  __ubuf__ bfloat16_t* Out = (__ubuf__ bfloat16_t*)out_bf16_v;
  __ubuf__ float* Af = (__ubuf__ float*)abs_f32_v;
  __ubuf__ float* Bm = (__ubuf__ float*)bmax_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto ir = simd_inst::vlds_brc_elem<float>(Rstd, 0);
  auto n0 = simd_inst::vmul(simd_inst::vmul(simd_inst::vlds_norm<float>(Xf, 0), ir, all32, MODE_ZEROING), simd_inst::vlds_norm<float>(Wf, 0), all32, MODE_ZEROING);
  auto n1 = simd_inst::vmul(simd_inst::vmul(simd_inst::vlds_norm<float>(Xf + 64, 0), ir, all32, MODE_ZEROING), simd_inst::vlds_norm<float>(Wf + 64, 0), all32, MODE_ZEROING);
  QF_STORE_BF16_128(n0, n1, Out);
  simd_inst::mem_bar(VST_VLD);

  auto nf0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto nf1 = nf0;
  QF_LOAD_BF16_128(Out, nf0, nf1);
  simd_inst::vsts_norm(nf0, Xf, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  auto first = simd_inst::vlds_norm<float>(Xf, 0);
  auto second = simd_inst::vlds_norm<float>(Xf + 32, 0);
  auto cos_v = simd_inst::vlds_norm<float>(Co, 0);
  auto sin_v = simd_inst::vlds_norm<float>(Si, 0);

  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(first, cos_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Tmp, 0, m32);
  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(second, sin_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Tmp + 32, 0, m32);
  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(second, cos_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Tmp + 64, 0, m32);
  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(first, sin_v, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Tmp + 96, 0, m32);
  simd_inst::mem_bar(VST_VLD);

  auto r0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto r1 = r0;
  QF_LOAD_BF16_128(Tmp, r0, r1);
  simd_inst::vsts_norm(r0, Xf, 0, all32);
  simd_inst::vsts_norm(r1, Xf + 64, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vsub(simd_inst::vlds_norm<float>(Xf, 0), simd_inst::vlds_norm<float>(Xf + 32, 0), m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Out, 0, m32);
  simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(simd_inst::vadd(simd_inst::vlds_norm<float>(Xf + 64, 0), simd_inst::vlds_norm<float>(Xf + 96, 0), m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), Out + 32, 0, m32);
  simd_inst::mem_bar(VST_VLD);

  // Now reload final rotated Out[0..127] -> Xf[0..127] + blockmax[0..3]
  auto k0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto k1 = k0;
  QF_LOAD_BF16_128(Out, k0, k1);
  simd_inst::vsts_norm(k0, Xf, 0, all32);
  simd_inst::vsts_norm(k1, Xf + 64, 0, all32);
  simd_inst::vsts_norm(simd_inst::vmax(k0, simd_inst::vmuls(k0, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), Af, 0, all32);
  simd_inst::vsts_norm(simd_inst::vmax(k1, simd_inst::vmuls(k1, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), Af + 64, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  for (int32_t g = 0; g < 4; ++g) {
    auto mx = simd_inst::vcmax(simd_inst::vlds_norm<float>(Af + g * 32, 0), m32, MODE_ZEROING);
    simd_inst::vsts_1st(mx, Bm + g, 0, one32);
  }
}

__aicore__ inline void qf_fa3_scales_s(
    __ubuf__ void* bmax_v, __ubuf__ void* sc_u8_v, __ubuf__ void* inv_f32_v,
    int32_t n_rows, int32_t grp_per_row, int32_t sc_row_stride) {
  __ubuf__ float* Bm = (__ubuf__ float*)bmax_v;
  __ubuf__ uint8_t* Sc = (__ubuf__ uint8_t*)sc_u8_v;
  __ubuf__ uint32_t* InvU = (__ubuf__ uint32_t*)inv_f32_v;
  for (int32_t r = 0; r < n_rows; ++r) {
    for (int32_t g = 0; g < grp_per_row; ++g) {
      int32_t idx = r * grp_per_row + g;
      float bm = Bm[idx];
      float adj = qf_round_bf16_s(bm / 0.875f);
      adj = qf_round_bf16_s(adj + 9.6e-7f);
      float lm = qf_round_bf16_s(qf_log2_f32_s(adj));
      int32_t fl = qf_floor_i32_s(lm);
      if (fl > 127) fl = 127;
      int32_t exp_i = fl - 2;
      Sc[r * sc_row_stride + g] = (uint8_t)(exp_i + 127);
      int32_t inv_exp = 127 - exp_i;
      if (inv_exp < 0) inv_exp = 0;
      if (inv_exp > 254) inv_exp = 254;
      InvU[idx] = ((uint32_t)inv_exp) << 23;
    }
  }
}

__simd_vf__ inline void qf_k_hw_pack_vf(
    __ubuf__ void* x_f32_v, __ubuf__ void* inv_sc_v, __ubuf__ void* bf_tmp_v,
    __ubuf__ void* out_u8_v, int32_t dim) {
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Inv = (__ubuf__ float*)inv_sc_v;
  __ubuf__ bfloat16_t* Bf = (__ubuf__ bfloat16_t*)bf_tmp_v;
  __ubuf__ uint8_t* Out = (__ubuf__ uint8_t*)out_u8_v;
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool v8 = asc_create_mask_b8(PAT_ALL);

  int32_t n_grp = dim >> 5;
  for (int32_t g = 0; g < n_grp; ++g) {
    int32_t base = g * 32;
    auto x = simd_inst::vlds_norm<float>(Xf + base, 0);
    auto inv = simd_inst::vlds_brc_elem<float>(Inv + g, 0);
    auto bv = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(x, inv, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(bv, Bf + base, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
  for (int32_t off = 0; off < dim; off += 128) {
    auto bf_all = simd_inst::vlds_norm<bfloat16_t>(Bf + off, 0);
    auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(Out + (off >> 1)), 0, v8);
  }
}

// Batched Main K Step 1: compute blockmax for ALL 12 rows (6 tokens x 2 heads x 8 groups = 96 groups) in ONE VF call!
__simd_vf__ inline void qf_maink_batch_bmax_vf(
    __ubuf__ void* mk_blk_bf16_v, __ubuf__ void* abs_f32_v, __ubuf__ void* bmax96_v, int32_t n_rows) {
  __ubuf__ bfloat16_t* Mk = (__ubuf__ bfloat16_t*)mk_blk_bf16_v;
  __ubuf__ float* Af = (__ubuf__ float*)abs_f32_v;
  __ubuf__ float* Bm = (__ubuf__ float*)bmax96_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t r = 0; r < n_rows; ++r) {
    __ubuf__ bfloat16_t* Xb = Mk + r * 256;
    for (int32_t off = 0; off < 256; off += 128) {
      auto x0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
      auto x1 = x0;
      QF_LOAD_BF16_128(Xb + off, x0, x1);
      simd_inst::vsts_norm(simd_inst::vmax(x0, simd_inst::vmuls(x0, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), Af + off, 0, all32);
      simd_inst::vsts_norm(simd_inst::vmax(x1, simd_inst::vmuls(x1, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING), Af + off + 64, 0, all32);
    }
    simd_inst::mem_bar(VST_VLD);
    for (int32_t g = 0; g < 8; ++g) {
      auto mx = simd_inst::vcmax(simd_inst::vlds_norm<float>(Af + g * 32, 0), m32, MODE_ZEROING);
      simd_inst::vsts_1st(mx, Bm + r * 8 + g, 0, one32);
    }
  }
}

// Batched Main K Step 2 + Main V: pack ALL 12 K rows + ALL 12 V rows into UB output buffers in ONE VF call!
__simd_vf__ inline void qf_mainkv_batch_pack_vf(
    __ubuf__ void* mk_blk_bf16_v, __ubuf__ void* inv_sc96_v,
    __ubuf__ void* mv_blk_bf16_v, __ubuf__ void* vinv_f32_v,
    __ubuf__ void* x_f32_v, __ubuf__ void* bf_tmp_v,
    __ubuf__ void* mk_out_u8_v, __ubuf__ void* mv_out_u8_v, int32_t n_rows) {
  __ubuf__ bfloat16_t* Mk = (__ubuf__ bfloat16_t*)mk_blk_bf16_v;
  __ubuf__ float* Inv = (__ubuf__ float*)inv_sc96_v;
  __ubuf__ bfloat16_t* Mv = (__ubuf__ bfloat16_t*)mv_blk_bf16_v;
  __ubuf__ float* Vinv = (__ubuf__ float*)vinv_f32_v;
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ bfloat16_t* Bf = (__ubuf__ bfloat16_t*)bf_tmp_v;
  __ubuf__ uint8_t* MkOut = (__ubuf__ uint8_t*)mk_out_u8_v;
  __ubuf__ uint8_t* MvOut = (__ubuf__ uint8_t*)mv_out_u8_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m32 = asc_create_mask_b32(PAT_VL32);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool v8 = asc_create_mask_b8(PAT_ALL);

  // Pack all n_rows of Main K
  for (int32_t r = 0; r < n_rows; ++r) {
    __ubuf__ bfloat16_t* Xb = Mk + r * 256;
    for (int32_t off = 0; off < 256; off += 128) {
      auto x0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
      auto x1 = x0;
      QF_LOAD_BF16_128(Xb + off, x0, x1);
      simd_inst::vsts_norm(x0, Xf + off, 0, all32);
      simd_inst::vsts_norm(x1, Xf + off + 64, 0, all32);
    }
    simd_inst::mem_bar(VST_VLD);
    for (int32_t g = 0; g < 8; ++g) {
      int32_t base = g * 32;
      auto x = simd_inst::vlds_norm<float>(Xf + base, 0);
      auto inv = simd_inst::vlds_brc_elem<float>(Inv + r * 8 + g, 0);
      auto bv = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(x, inv, m32, MODE_ZEROING), m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(bv, Bf + base, 0, m32);
    }
    simd_inst::mem_bar(VST_VLD);
    __ubuf__ uint8_t* Out = MkOut + r * 128;
    for (int32_t off = 0; off < 256; off += 128) {
      auto bf_all = simd_inst::vlds_norm<bfloat16_t>(Bf + off, 0);
      auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
      simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(Out + (off >> 1)), 0, v8);
    }
  }

  // Pack all n_rows of Main V
  for (int32_t r = 0; r < n_rows; ++r) {
    int32_t hk = r & 1;
    __ubuf__ bfloat16_t* Vb = Mv + r * 256;
    __ubuf__ float* Vi = Vinv + hk * 256;
    for (int32_t off = 0; off < 256; off += 128) {
      auto x0 = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
      auto x1 = x0;
      QF_LOAD_BF16_128(Vb + off, x0, x1);
      auto s0 = simd_inst::vlds_norm<float>(Vi + off, 0);
      auto s1 = simd_inst::vlds_norm<float>(Vi + off + 64, 0);
      QF_STORE_BF16_128(simd_inst::vmul(x0, s0, all32, MODE_ZEROING), simd_inst::vmul(x1, s1, all32, MODE_ZEROING), Bf + off);
    }
    simd_inst::mem_bar(VST_VLD);
    __ubuf__ uint8_t* Out = MvOut + r * 128;
    for (int32_t off = 0; off < 256; off += 128) {
      auto bf_all = simd_inst::vlds_norm<bfloat16_t>(Bf + off, 0);
      auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
      simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(Out + (off >> 1)), 0, v8);
    }
  }
}

__aicore__ inline void qf_mrope_mux64_s(__ubuf__ void* cs3_bf16_v, __ubuf__ void* cs_out_v) {
  __ubuf__ uint16_t* In = (__ubuf__ uint16_t*)cs3_bf16_v;
  __ubuf__ uint16_t* Out = (__ubuf__ uint16_t*)cs_out_v;
  for (int32_t i = 0; i < 32; ++i) {
    int32_t ax = 0;
    int32_t r = i % 3;
    if (r == 1 && i < 33) ax = 1;
    else if (r == 2 && i < 30) ax = 2;
    Out[i] = In[ax * 64 + i];
    Out[32 + i] = In[ax * 64 + 32 + i];
  }
}
'''


def build_qsa_frontend_fused_kernel(
    M: int = 336,
    max_pos: int = 65536,
    max_reqs: int = 128,
    state_size: int = 128,
    num_raw_blks: int = 256,
    comp_page_size: int = 128,
    num_comp_pages: int = 512,
    num_main_pages: int = 512,
    eps: float = 1e-6,
    pos_dtype: str = "int64",
    raw_pos_dtype: str = "int64",
    cslot_dtype: str = "int64",
    mslot_dtype: str = "int64",
    lpos_dtype: str = "int32",
    table_cols: int = 1,
    pos_is_1d: bool = False,
    static_run_flags: int = 0,
    pos_stride0: int = 0,
    q_stride0: int = 512,
    tk_stride0: int = 128,
    rpos_stride0: int = 3,
    rpos_stride2: int = 1,
    mk_stride0: int = 512,
    mv_stride0: int = 512,
):
    import tilelang
    import tilelang.ascend.language as T

    assert M % N_AIV == 0, f"M={M} must be divisible by N_AIV={N_AIV}"
    T_PER_AIV = M // N_AIV  # 6 for M=336
    KV_ROWS = T_PER_AIV * 2  # 12 for M=336
    cpp_header = QSA_FRONTEND_CPP_HEADER.replace("__QF_EPS_F__", f"{eps:.8e}f")
    eff_pos_s0 = pos_stride0 if pos_stride0 > 0 else M
    eff_rpos_span = max(M * rpos_stride0 + 2 * rpos_stride2 + 1, M * 3)

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def qsa_frontend_fused_kernel(
            q_raw: T.Tensor((M, q_stride0), "bfloat16"),
            q_weight: T.Tensor((128,), "bfloat16"),
            cos_sin: T.Tensor((max_pos, 64), "bfloat16"),
            positions: T.Tensor((M,) if pos_is_1d else (3, eff_pos_s0), pos_dtype),
            q_out: T.Tensor((M, 4, 128), "bfloat16"),
            token_k: T.Tensor((M, tk_stride0), "bfloat16"),
            raw_positions: T.Tensor((eff_rpos_span,), raw_pos_dtype),
            raw_key_cache: T.Tensor((num_raw_blks, state_size, 128), "bfloat16"),
            rope_pos_cache: T.Tensor((num_raw_blks, state_size, 3), raw_pos_dtype),
            comp_state_table: T.Tensor((max_reqs, table_cols), "int32"),
            token_to_req: T.Tensor((M,), "int32"),
            query_start_loc: T.Tensor((max_reqs + 1,), "int32"),
            logical_positions: T.Tensor((M,), lpos_dtype),
            compressed_slots: T.Tensor((M,), cslot_dtype),
            k_weight: T.Tensor((128,), "bfloat16"),
            comp_k_cache: T.Tensor((num_comp_pages, comp_page_size, 64), "uint8"),
            comp_k_scales: T.Tensor((num_comp_pages, comp_page_size, 4), "uint8"),
            main_k: T.Tensor((M, mk_stride0), "bfloat16"),
            main_v: T.Tensor((M, mv_stride0), "bfloat16"),
            v_inv_scale: T.Tensor((2, 256), "float32"),
            main_slots: T.Tensor((M,), mslot_dtype),
            main_k_cache: T.Tensor((num_main_pages, 2, 32, 4, 4, 32), "uint8"),
            main_v_cache: T.Tensor((num_main_pages, 2, 128, 128), "uint8"),
            main_k_scales: T.Tensor((num_main_pages, 2, 128, 8), "uint8"),
            meta: T.Tensor((8,), "int64"),
        ) -> None:
            with T.Kernel(N_AIV) as aid:
                T.import_source(cpp_header)

                tok0 = aid * T_PER_AIV
                z64 = T.Cast("int64", 0)

                # --- Bulk UB buffers (~34 KB / 256 KB) ---
                meta_ub = T.alloc_shared((8,), "int64")
                pos_ub = T.alloc_shared((3, 8), pos_dtype)
                cslot_ub = T.alloc_shared((T_PER_AIV,), cslot_dtype)
                mslot_ub = T.alloc_shared((T_PER_AIV,), mslot_dtype)
                t2r_ub = T.alloc_shared((T_PER_AIV,), "int32")
                lpos_ub = T.alloc_shared((T_PER_AIV,), lpos_dtype)

                qw_bf16 = T.alloc_shared((128,), "bfloat16")
                kw_bf16 = T.alloc_shared((128,), "bfloat16")
                qw_f32 = T.alloc_shared((128,), "float32")
                kw_f32 = T.alloc_shared((128,), "float32")
                vinv_ub = T.alloc_shared((2, 256), "float32")

                # Bulk 6-token input/output buffers
                q_blk_bf16 = T.alloc_shared((T_PER_AIV, 4, 128), "bfloat16")    # 6 KB (in-place out!)
                mk_blk_bf16 = T.alloc_shared((T_PER_AIV, 2, 256), "bfloat16")   # 6 KB
                mv_blk_bf16 = T.alloc_shared((T_PER_AIV, 2, 256), "bfloat16")   # 6 KB
                mk_out_u8 = T.alloc_shared((T_PER_AIV, 2, 128), "uint8")        # 1.5 KB
                mv_out_u8 = T.alloc_shared((T_PER_AIV, 2, 128), "uint8")        # 1.5 KB
                ms_out_u8 = T.alloc_shared((T_PER_AIV, 2, 32), "uint8")         # 384 B (32B aligned!)

                # Working scratch buffers
                x_f32 = T.alloc_shared((512,), "float32")
                scratch_f32 = T.alloc_shared((256,), "float32")
                raw4_bf16 = T.alloc_shared((4, 128), "bfloat16")
                tmp_bf16 = T.alloc_shared((256,), "bfloat16")
                out_bf16 = T.alloc_shared((128,), "bfloat16")
                cs_bf16 = T.alloc_shared((64,), "bfloat16")
                cs3_bf16 = T.alloc_shared((3, 64), "bfloat16")
                cos_f32 = T.alloc_shared((64,), "float32")
                sin_f32 = T.alloc_shared((64,), "float32")
                sq_f32 = T.alloc_shared((16,), "float32")
                bmax_f32 = T.alloc_shared((KV_ROWS * 8,), "float32")
                inv_sc_f32 = T.alloc_shared((KV_ROWS * 8,), "float32")
                ck_sc_u8 = T.alloc_shared((32,), "uint8")
                ck_out_u8 = T.alloc_shared((64,), "uint8")
                fp_ub = T.alloc_shared((4,), "int64")

                # ============================================================
                # 0. ONE-SHOT BULK MTE2 BURST: weights + metadata + Q + Main KV
                # ============================================================
                if static_run_flags == 0:
                    T.copy(meta[0:8], meta_ub[0:8])
                if pos_is_1d:
                    T.copy(positions[tok0:tok0 + T_PER_AIV], pos_ub[0, 0:T_PER_AIV])
                else:
                    T.copy(positions[0, tok0:tok0 + T_PER_AIV], pos_ub[0, 0:T_PER_AIV])
                    T.copy(positions[1, tok0:tok0 + T_PER_AIV], pos_ub[1, 0:T_PER_AIV])
                    T.copy(positions[2, tok0:tok0 + T_PER_AIV], pos_ub[2, 0:T_PER_AIV])
                T.copy(compressed_slots[tok0:tok0 + T_PER_AIV], cslot_ub[0:T_PER_AIV])
                T.copy(main_slots[tok0:tok0 + T_PER_AIV], mslot_ub[0:T_PER_AIV])
                T.copy(token_to_req[tok0:tok0 + T_PER_AIV], t2r_ub[0:T_PER_AIV])
                T.copy(logical_positions[tok0:tok0 + T_PER_AIV], lpos_ub[0:T_PER_AIV])

                T.copy(q_weight[0:128], qw_bf16[0:128])
                T.copy(k_weight[0:128], kw_bf16[0:128])
                T.copy(v_inv_scale[0:2, 0:256], vinv_ub[0:2, 0:256])

                if (static_run_flags == 0) or ((static_run_flags & 1) != 0):
                    if q_stride0 == 512:
                        T.copy(q_raw[tok0:tok0 + T_PER_AIV, 0:512], q_blk_bf16[0:T_PER_AIV, 0:4, 0:128])
                    else:
                        for t_cp in T.serial(T_PER_AIV):
                            T.copy(q_raw[tok0 + t_cp, 0:512], q_blk_bf16[t_cp, 0:4, 0:128])
                if mk_stride0 == 512:
                    T.copy(main_k[tok0:tok0 + T_PER_AIV, 0:512], mk_blk_bf16[0:T_PER_AIV, 0:2, 0:256])
                else:
                    for t_cp in T.serial(T_PER_AIV):
                        T.copy(main_k[tok0 + t_cp, 0:512], mk_blk_bf16[t_cp, 0:2, 0:256])
                if mv_stride0 == 512:
                    T.copy(main_v[tok0:tok0 + T_PER_AIV, 0:512], mv_blk_bf16[0:T_PER_AIV, 0:2, 0:256])
                else:
                    for t_cp in T.serial(T_PER_AIV):
                        T.copy(main_v[tok0 + t_cp, 0:512], mv_blk_bf16[t_cp, 0:2, 0:256])
                T.evaluate(T.call_extern("handle", "qf_barrier_all"))

                if static_run_flags > 0:
                    num_tokens = T.Cast("int32", M)
                    num_reqs = T.Cast("int32", max_reqs)
                    n_raw_blks = T.Cast("int32", num_raw_blks)
                    comp_cap = T.Cast("int64", num_comp_pages * comp_page_size)
                    main_cap = T.Cast("int64", num_main_pages * 128)
                    max_pos_m1 = T.Cast("int64", max_pos - 1)
                    run_flags = T.Cast("int32", static_run_flags)
                else:
                    num_tokens = T.Cast("int32", meta_ub[0])
                    num_reqs = T.Cast("int32", meta_ub[1])
                    n_raw_blks = T.Cast("int32", meta_ub[2])
                    comp_cap = meta_ub[3]
                    main_cap = meta_ub[4]
                    max_pos_m1 = meta_ub[5] - T.Cast("int64", 1)
                    run_flags_raw = T.Cast("int32", meta_ub[6])
                    run_flags = T.if_then_else(run_flags_raw == 0, 7, run_flags_raw)

                T.evaluate(
                    T.call_extern(
                        "handle", "qf_load_weight128_plus1_vf",
                        T.access_ptr(qw_bf16[0], "r"),
                        T.access_ptr(qw_f32[0], "w"),
                    )
                )
                T.evaluate(
                    T.call_extern(
                        "handle", "qf_load_weight128_plus1_vf",
                        T.access_ptr(kw_bf16[0], "r"),
                        T.access_ptr(kw_f32[0], "w"),
                    )
                )

                # ============================================================
                # PATH 3 FIRST (bit2=4: Main KV Block4 MXFP4 Store)
                #   Batch all 12 K rows + 12 V rows in UB, then fire async MTE3!
                # ============================================================
                T.evaluate(
                    T.call_extern(
                        "handle", "qf_maink_batch_bmax_vf",
                        T.access_ptr(mk_blk_bf16[0, 0, 0], "r"),
                        T.access_ptr(scratch_f32[0], "w"),
                        T.access_ptr(bmax_f32[0], "w"),
                        KV_ROWS,
                    )
                )
                T.evaluate(T.call_extern("handle", "qf_v_s"))
                T.evaluate(
                    T.call_extern(
                        "handle", "qf_fa3_scales_s",
                        T.access_ptr(bmax_f32[0], "r"),
                        T.access_ptr(ms_out_u8[0, 0, 0], "w"),
                        T.access_ptr(inv_sc_f32[0], "w"),
                        KV_ROWS,
                        8,
                        32,
                    )
                )
                T.evaluate(T.call_extern("handle", "qf_s_v"))
                T.evaluate(T.call_extern("handle", "qf_s_mte3"))
                T.evaluate(
                    T.call_extern(
                        "handle", "qf_mainkv_batch_pack_vf",
                        T.access_ptr(mk_blk_bf16[0, 0, 0], "r"),
                        T.access_ptr(inv_sc_f32[0], "r"),
                        T.access_ptr(mv_blk_bf16[0, 0, 0], "r"),
                        T.access_ptr(vinv_ub[0, 0], "r"),
                        T.access_ptr(x_f32[0], "w"),
                        T.access_ptr(tmp_bf16[0], "w"),
                        T.access_ptr(mk_out_u8[0, 0, 0], "w"),
                        T.access_ptr(mv_out_u8[0, 0, 0], "w"),
                        KV_ROWS,
                    )
                )
                T.evaluate(T.call_extern("handle", "qf_v_mte3"))

                # Fire all Main KV MTE3 writes asynchronously (overlaps with Path 1!)
                if (run_flags & 4) != 0:
                    for t in T.serial(T_PER_AIV):
                        tok = tok0 + t
                        if tok < num_tokens:
                            mslot = T.Cast("int64", mslot_ub[t])
                            if (mslot >= z64) and (mslot < main_cap):
                                m_pg = mslot >> T.Cast("int64", 7)
                                m_off = mslot & T.Cast("int64", 127)
                                blk4 = m_off >> T.Cast("int64", 2)
                                tok4 = m_off & T.Cast("int64", 3)
                                for hk in T.serial(2):
                                    T.copy(mk_out_u8[t, hk, 0:32], main_k_cache[m_pg, hk, blk4, 0, tok4, 0:32])
                                    T.copy(mk_out_u8[t, hk, 32:64], main_k_cache[m_pg, hk, blk4, 1, tok4, 0:32])
                                    T.copy(mk_out_u8[t, hk, 64:96], main_k_cache[m_pg, hk, blk4, 2, tok4, 0:32])
                                    T.copy(mk_out_u8[t, hk, 96:128], main_k_cache[m_pg, hk, blk4, 3, tok4, 0:32])
                                    T.copy(ms_out_u8[t, hk, 0:8], main_k_scales[m_pg, hk, m_off, 0:8])
                                    T.copy(mv_out_u8[t, hk, 0:128], main_v_cache[m_pg, hk, m_off, 0:128])

                # ============================================================
                # PATH 1: Indexer Q RMSNorm + MRoPE (bit0=1)
                # ============================================================
                if (run_flags & 1) != 0:
                    for t in T.serial(T_PER_AIV):
                        tok = tok0 + t
                        if tok < num_tokens:
                            p0_raw = T.Cast("int64", pos_ub[0, t])
                            p1_raw = p0_raw if pos_is_1d else T.Cast("int64", pos_ub[1, t])
                            p2_raw = p0_raw if pos_is_1d else T.Cast("int64", pos_ub[2, t])
                            p0 = T.if_then_else(p0_raw < z64, z64, T.if_then_else(p0_raw > max_pos_m1, max_pos_m1, p0_raw))
                            p1 = T.if_then_else(p1_raw < z64, z64, T.if_then_else(p1_raw > max_pos_m1, max_pos_m1, p1_raw))
                            p2 = T.if_then_else(p2_raw < z64, z64, T.if_then_else(p2_raw > max_pos_m1, max_pos_m1, p2_raw))

                            if (p0 == p1) and (p0 == p2):
                                T.copy(cos_sin[p0, 0:64], cs_bf16[0:64])
                                T.evaluate(T.call_extern("handle", "qf_mte2_v"))
                            else:
                                T.copy(cos_sin[p0, 0:64], cs3_bf16[0, 0:64])
                                T.copy(cos_sin[p1, 0:64], cs3_bf16[1, 0:64])
                                T.copy(cos_sin[p2, 0:64], cs3_bf16[2, 0:64])
                                T.evaluate(T.call_extern("handle", "qf_mte2_s"))
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "qf_mrope_mux64_s",
                                        T.access_ptr(cs3_bf16[0, 0], "r"),
                                        T.access_ptr(cs_bf16[0], "w"),
                                    )
                                )
                                T.evaluate(T.call_extern("handle", "qf_s_v"))

                            T.evaluate(
                                T.call_extern(
                                    "handle", "qf_unpack_cossin64_vf",
                                    T.access_ptr(cs_bf16[0], "r"),
                                    T.access_ptr(cos_f32[0], "w"),
                                    T.access_ptr(sin_f32[0], "w"),
                                )
                            )
                            T.evaluate(
                                T.call_extern(
                                    "handle", "qf_q4_sqsum_vf",
                                    T.access_ptr(q_blk_bf16[0, 0, 0], "r"),
                                    t,
                                    T.access_ptr(x_f32[0], "w"),
                                    T.access_ptr(sq_f32[0], "w"),
                                )
                            )
                            T.evaluate(T.call_extern("handle", "qf_v_s"))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "qf_rstd_batch_s",
                                    T.access_ptr(sq_f32[0], "rw"),
                                    4,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "qf_s_v"))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "qf_q4_norm_rope_vf",
                                    T.access_ptr(x_f32[0], "r"),
                                    T.access_ptr(qw_f32[0], "r"),
                                    T.access_ptr(sq_f32[0], "r"),
                                    T.access_ptr(cos_f32[0], "r"),
                                    T.access_ptr(sin_f32[0], "r"),
                                    T.access_ptr(tmp_bf16[0], "rw"),
                                    T.access_ptr(scratch_f32[0], "rw"),
                                    T.access_ptr(q_blk_bf16[0, 0, 0], "w"),
                                    t,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "qf_v_mte2"))

                if (run_flags & 1) != 0:
                    T.evaluate(T.call_extern("handle", "qf_v_mte3"))
                    if tok0 + T_PER_AIV <= num_tokens:
                        T.copy(q_blk_bf16[0:T_PER_AIV, 0:4, 0:128], q_out[tok0:tok0 + T_PER_AIV, 0:4, 0:128])
                    else:
                        for t in T.serial(T_PER_AIV):
                            if tok0 + t < num_tokens:
                                T.copy(q_blk_bf16[t, 0:4, 0:128], q_out[tok0 + t, 0:4, 0:128])

                    # ============================================================
                # PATH 2: Indexer Compressed K (only ~1.5 active tokens/AIV!)
                # ============================================================
                if (run_flags & 2) != 0:
                    for t in T.serial(T_PER_AIV):
                        tok = tok0 + t
                        if tok < num_tokens:
                            cslot = T.Cast("int64", cslot_ub[t])
                            if (cslot >= z64) and (cslot < comp_cap):
                                req = t2r_ub[t]
                                end_pos = T.Cast("int32", lpos_ub[t])
                                if (req >= 0) and (req < num_reqs) and (end_pos >= 3):
                                    q_start = query_start_loc[req]
                                    q_end = query_start_loc[req + 1]
                                    if (tok >= q_start) and (tok < q_end):
                                        chunk_start_pos = end_pos - (tok - q_start)
                                        state_blk = comp_state_table[req, 0]
                                        for g in T.serial(4):
                                            pos_g = end_pos - (3 - g)
                                            if pos_g >= chunk_start_pos:
                                                r_row = q_start + (pos_g - chunk_start_pos)
                                                T.copy(token_k[r_row, 0:128], raw4_bf16[g, 0:128])
                                            else:
                                                if (state_blk >= 0) and (state_blk < n_raw_blks):
                                                    T.copy(
                                                        raw_key_cache[state_blk, pos_g % state_size, 0:128],
                                                        raw4_bf16[g, 0:128],
                                                    )

                                        first_pos = end_pos - 3
                                        fp_ub[0] = z64
                                        fp_ub[1] = z64
                                        fp_ub[2] = z64
                                        if first_pos >= chunk_start_pos:
                                            rf_row = q_start + (first_pos - chunk_start_pos)
                                            fp_ub[0] = T.Cast("int64", raw_positions[rf_row * rpos_stride0])
                                            fp_ub[1] = T.Cast("int64", raw_positions[rf_row * rpos_stride0 + rpos_stride2])
                                            fp_ub[2] = T.Cast("int64", raw_positions[rf_row * rpos_stride0 + 2 * rpos_stride2])
                                        else:
                                            if (state_blk >= 0) and (state_blk < n_raw_blks):
                                                fp_slot = first_pos % state_size
                                                fp_ub[0] = T.Cast("int64", rope_pos_cache[state_blk, fp_slot, 0])
                                                fp_ub[1] = T.Cast("int64", rope_pos_cache[state_blk, fp_slot, 1])
                                                fp_ub[2] = T.Cast("int64", rope_pos_cache[state_blk, fp_slot, 2])
                                        fp0_raw = fp_ub[0]
                                        fp1_raw = fp_ub[1]
                                        fp2_raw = fp_ub[2]
                                        fp0 = T.if_then_else(fp0_raw < z64, z64, T.if_then_else(fp0_raw > max_pos_m1, max_pos_m1, fp0_raw))
                                        fp1 = T.if_then_else(fp1_raw < z64, z64, T.if_then_else(fp1_raw > max_pos_m1, max_pos_m1, fp1_raw))
                                        fp2 = T.if_then_else(fp2_raw < z64, z64, T.if_then_else(fp2_raw > max_pos_m1, max_pos_m1, fp2_raw))

                                        if (fp0 == fp1) and (fp0 == fp2):
                                            T.copy(cos_sin[fp0, 0:64], cs_bf16[0:64])
                                            T.evaluate(T.call_extern("handle", "qf_mte2_v"))
                                        else:
                                            T.copy(cos_sin[fp0, 0:64], cs3_bf16[0, 0:64])
                                            T.copy(cos_sin[fp1, 0:64], cs3_bf16[1, 0:64])
                                            T.copy(cos_sin[fp2, 0:64], cs3_bf16[2, 0:64])
                                            T.evaluate(T.call_extern("handle", "qf_mte2_s"))
                                            T.evaluate(
                                                T.call_extern(
                                                    "handle", "qf_mrope_mux64_s",
                                                    T.access_ptr(cs3_bf16[0, 0], "r"),
                                                    T.access_ptr(cs_bf16[0], "w"),
                                                )
                                            )
                                            T.evaluate(T.call_extern("handle", "qf_s_v"))

                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_unpack_cossin64_vf",
                                                T.access_ptr(cs_bf16[0], "r"),
                                                T.access_ptr(cos_f32[0], "w"),
                                                T.access_ptr(sin_f32[0], "w"),
                                            )
                                        )
                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_pool4_sqsum128_vf",
                                                T.access_ptr(raw4_bf16[0, 0], "r"),
                                                T.access_ptr(tmp_bf16[0], "rw"),
                                                T.access_ptr(x_f32[0], "w"),
                                                T.access_ptr(sq_f32[0], "w"),
                                            )
                                        )
                                        T.evaluate(T.call_extern("handle", "qf_v_s"))
                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_rstd_batch_s",
                                                T.access_ptr(sq_f32[0], "rw"),
                                                1,
                                            )
                                        )
                                        T.evaluate(T.call_extern("handle", "qf_s_v"))
                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_compk_norm_rope_bmax_vf",
                                                T.access_ptr(x_f32[0], "rw"),
                                                T.access_ptr(kw_f32[0], "r"),
                                                T.access_ptr(sq_f32[0], "r"),
                                                T.access_ptr(cos_f32[0], "r"),
                                                T.access_ptr(sin_f32[0], "r"),
                                                T.access_ptr(tmp_bf16[0], "rw"),
                                                T.access_ptr(out_bf16[0], "rw"),
                                                T.access_ptr(scratch_f32[0], "w"),
                                                T.access_ptr(bmax_f32[0], "w"),
                                            )
                                        )
                                        T.evaluate(T.call_extern("handle", "qf_v_s"))
                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_fa3_scales_s",
                                                T.access_ptr(bmax_f32[0], "r"),
                                                T.access_ptr(ck_sc_u8[0], "w"),
                                                T.access_ptr(inv_sc_f32[0], "w"),
                                                1,
                                                4,
                                                32,
                                            )
                                        )
                                        T.evaluate(T.call_extern("handle", "qf_s_v"))
                                        T.evaluate(T.call_extern("handle", "qf_s_mte3"))
                                        T.evaluate(
                                            T.call_extern(
                                                "handle", "qf_k_hw_pack_vf",
                                                T.access_ptr(x_f32[0], "r"),
                                                T.access_ptr(inv_sc_f32[0], "r"),
                                                T.access_ptr(tmp_bf16[0], "rw"),
                                                T.access_ptr(ck_out_u8[0], "w"),
                                                128,
                                            )
                                        )
                                        T.evaluate(T.call_extern("handle", "qf_v_mte3"))

                                        c_pg = cslot // T.Cast("int64", comp_page_size)
                                        c_off = cslot % T.Cast("int64", comp_page_size)
                                        T.copy(ck_out_u8[0:64], comp_k_cache[c_pg, c_off, 0:64])
                                        T.copy(ck_sc_u8[0:4], comp_k_scales[c_pg, c_off, 0:4])
                                        T.evaluate(T.call_extern("handle", "qf_mte3_v"))
                                        T.evaluate(T.call_extern("handle", "qf_v_mte2"))

        return qsa_frontend_fused_kernel

    return mk


def compile_qsa_frontend_elf(
    out_dir: str,
    M: int = 336,
    max_pos: int = 65536,
    max_reqs: int = 128,
    state_size: int = 128,
    num_raw_blks: int = 256,
    comp_page_size: int = 128,
    num_comp_pages: int = 512,
    num_main_pages: int = 512,
    eps: float = 1e-6,
    pos_dtype: str = "int64",
    raw_pos_dtype: str = "int64",
    cslot_dtype: str = "int64",
    mslot_dtype: str = "int64",
    lpos_dtype: str = "int32",
    table_cols: int = 1,
    pos_is_1d: bool = False,
    static_run_flags: int = 0,
    pos_stride0: int = 0,
    q_stride0: int = 512,
    tk_stride0: int = 128,
    rpos_stride0: int = 3,
    rpos_stride2: int = 1,
    mk_stride0: int = 512,
    mv_stride0: int = 512,
):
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    kern = build_qsa_frontend_fused_kernel(
        M=M, max_pos=max_pos, max_reqs=max_reqs, state_size=state_size,
        num_raw_blks=num_raw_blks, comp_page_size=comp_page_size,
        num_comp_pages=num_comp_pages, num_main_pages=num_main_pages, eps=eps,
        pos_dtype=pos_dtype, raw_pos_dtype=raw_pos_dtype, cslot_dtype=cslot_dtype, mslot_dtype=mslot_dtype, lpos_dtype=lpos_dtype,
        table_cols=table_cols, pos_is_1d=pos_is_1d, static_run_flags=static_run_flags,
        pos_stride0=pos_stride0, q_stride0=q_stride0, tk_stride0=tk_stride0,
        rpos_stride0=rpos_stride0, rpos_stride2=rpos_stride2, mk_stride0=mk_stride0, mv_stride0=mv_stride0,
    )
    src = kern().get_kernel_source()
    src_path = out_p / "qsa_frontend_fused_m336.cpp"
    src_path.write_text(src, encoding="utf-8")

    m = re.search(
        r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)",
        src,
    )
    if not m:
        raise RuntimeError("Failed to locate __global__ kernel signature in generated C++")
    sym = m.group(1)
    param_order = []
    for p in [tok.strip() for tok in m.group(2).split(",") if tok.strip()]:
        tok = p.split()[-1].lstrip("*&")
        param_order.append(tok[:-7] if tok.endswith("_handle") else tok)

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    final_elf = out_p / "qsa_frontend_fused_m336.o"
    if final_elf.exists():
        final_elf.unlink()

    out_bin = compile_ascend(
        src,
        target_format="aibin",
        options=[f"-I{tl_inc}", f"-I{cann_inc}"],
    )
    if isinstance(out_bin, (bytes, bytearray)):
        final_elf.write_bytes(out_bin)
    elif isinstance(out_bin, (str, Path)) and Path(out_bin).is_file():
        if Path(out_bin).resolve() != final_elf.resolve():
            shutil.copy2(out_bin, final_elf)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    data = final_elf.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    meta_path = out_p / "qsa_frontend_fused_m336.json"
    meta_path.write_text(
        json.dumps({"symbol": sym, "progs": N_AIV, "param_order": param_order, "elf_sha256": sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[QSA-Frontend-ELF] Compiled {final_elf} ({len(data)} bytes, sym={sym}, sha256={sha[:16]})")
    return str(final_elf), str(src_path), sha, sym, param_order


if __name__ == "__main__":
    out_dir = os.environ.get("QSA_FE_ELF_OUT", "/tmp/qsa_frontend_elf_build")
    compile_qsa_frontend_elf(out_dir)
