"""Phase 8 TGR v5a: 7x4 Geometry + Pre-packed FRACTAL_NZ Weights (Linear gm2l1) for TextGatedResidual M=336.

Targets <= 42~44 us/call (vs Champion #12 v4 54.76 us/call -> another -0.9 ~ -1.1 ms/step):
  1. C0 geometry changed from 3x9 (27 AIC) -> 7 M-Groups (48 rows) x 4 N-Cores (80 cols) = 28 AICs (100% full):
     - Cuts XnWs repeated dn2nz reads by 2.25x: 9x (49.55 MB) -> 4x (22.02 MB), saving 27.53 MB dn2nz!
     - nc=0..2 compute WDown[0..191]; nc=3 computes WDown[192..255] + WGate[0..3] in rows 64..67 (zero Gate core!).
     - V0 stays 3x112 full-bandwidth (12.97 us); mg=0,1 start after Chunk 0, mg=2,3 after Chunk 1, mg=4..6 after Chunk 2.
  2. Pre-packed FRACTAL_NZ weights WDownNZ [4, 16, 32, 80, 16] and WUpNZ [28, 4, 16, 80, 16]:
     - Loaded via linear GM->L1 DMA (bypassing asc_copy_gm2l1_dn2nz 2.84 TB/s bottleneck -> ~5.2 TB/s!).
  3. Static L1 = 464 KB < 512 KB, Static UB = 224 KB < 256 KB, ZERO spill.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

M_TOTAL = 336
C_CH = 4
H_DIM = 2048
D_DIM = 8192
R_DIM = 256
PINJ_PAD_M = 352

BLOCKS = 28
V0_CHUNKS = 3
V0_CHUNK_ROWS = 112     # 3 * 112 = 336 exact, 56 AIV x 2 rows/chunk

C0_M_GROUPS = 7
C0_N_CORES = 4
C0_MB = 48              # 7 * 48 = 336 exact (3 * 16, zero pad!)
C0_NB = 80              # 64 Down cols (+ 4 Gate cols on nc==3, zero pad)
C0_BK = 512             # 16 K-steps
C0_K_STEPS = D_DIM // C0_BK  # 16

C1_MT = 48              # 7 * 48 = 336 exact
C1_M_ROUNDS = M_TOTAL // C1_MT  # 7
C1_BH_MAX = 80

_TGR_V5_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

__TGR_SYNC_ALL_IMPL__

__TGR_GM2L1_LINEAR_IMPL__

// Intra-block AIC <-> 2xAIV sync
__aicore__ inline void n2_aiv_arrive_aic_mte3(int32_t ch) {
  if (ch == 11) asc_sync_intra_arrive(PIPE_MTE3, 11);
  else          asc_sync_intra_arrive(PIPE_MTE3, 13);
}
__aicore__ inline void n2_aiv_arrive_aic_v(int32_t ch) {
  if (ch == 10) asc_sync_intra_arrive(PIPE_V, 10);
  else          asc_sync_intra_arrive(PIPE_V, 12);
}
__aicore__ inline void n2_aic_wait_aiv_mte2(int32_t ch) {
  if (ch == 11) { asc_sync_intra_wait(PIPE_MTE2, 11); asc_sync_intra_wait(PIPE_MTE2, 27); }
  else          { asc_sync_intra_wait(PIPE_MTE2, 13); asc_sync_intra_wait(PIPE_MTE2, 29); }
}
__aicore__ inline void n2_aic_wait_aiv_fix(int32_t ch) {
  if (ch == 10) { asc_sync_intra_wait(PIPE_FIX, 10); asc_sync_intra_wait(PIPE_FIX, 26); }
  else          { asc_sync_intra_wait(PIPE_FIX, 12); asc_sync_intra_wait(PIPE_FIX, 28); }
}
__aicore__ inline void n2_aic_arrive_aiv_fix(int32_t ch) {
  if (ch == 9)  { asc_sync_intra_arrive(PIPE_FIX, 9);  asc_sync_intra_arrive(PIPE_FIX, 25); }
  else          { asc_sync_intra_arrive(PIPE_FIX, 14); asc_sync_intra_arrive(PIPE_FIX, 30); }
}
__aicore__ inline void n2_aiv_wait_aic_v(int32_t ch) {
  if (ch == 9)  asc_sync_intra_wait(PIPE_V, 9);
  else          asc_sync_intra_wait(PIPE_V, 14);
}

// Cube L1 double-buffer syncs
__aicore__ inline void n2_mte2_mte1_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte2_mte1_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_cube_m_fix() {
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
}
__aicore__ inline void n2_cube_m_fix_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_m_fix_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_fix_m_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_fix_m_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
}

// Vector ping-pong syncs
__aicore__ inline void n2_mte3_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
}
__aicore__ inline void n2_mte3_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  else asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
}
__aicore__ inline void n2_mte2_v_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
}
__aicore__ inline void n2_mte2_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte3_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_v_mte3_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte2_v() {
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n2_v_mte3() {
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
}
__aicore__ inline void n2_mte3_v() {
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n2_v_s() {
  asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void n2_s_v() {
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
}

__aicore__ inline float n2_fast_rsqrt_f32(float x) {
  union { float f; uint32_t i; } u;
  u.f = x;
  u.i = 0x5f3759dfu - (u.i >> 1);
  float y = u.f;
  float xh = 0.5f * x;
  y = y * (1.5f - xh * y * y);
  y = y * (1.5f - xh * y * y);
  y = y * (1.5f - xh * y * y);
  return y;
}

__aicore__ inline void n2_compute_inv_rms_4ch_s(__ubuf__ void* sq_v, float eps) {
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  sq[0] = n2_fast_rsqrt_f32(sq[0] * (1.0f / 2048.0f) + eps);
  sq[1] = n2_fast_rsqrt_f32(sq[1] * (1.0f / 2048.0f) + eps);
  sq[2] = n2_fast_rsqrt_f32(sq[2] * (1.0f / 2048.0f) + eps);
  sq[3] = n2_fast_rsqrt_f32(sq[3] * (1.0f / 2048.0f) + eps);
}

#define N2_LOAD_BF16_128(ptr, out0, out1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _ev = simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING); \
    auto _od = simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING); \
    auto _pr = simd_inst::vintlv(_ev, _od); \
    (out0) = _pr.v0; \
    (out1) = _pr.v1; \
  } while (0)

#define N2_STORE_BF16_128(in0, in1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((in0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((in1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

__simd_vf__ inline void n2_add_one_f32_vf(__ubuf__ void* buf_v, int32_t total_n) {
  __ubuf__ float* Buf = (__ubuf__ float*)buf_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  for (int32_t off = 0; off < total_n; off += 64) {
    auto v = simd_inst::vlds_norm<float>(Buf + off, 0);
    auto r = simd_inst::vadds(v, 1.0f, all32, MODE_ZEROING);
    simd_inst::vsts_norm(r, Buf + off, 0, all32);
  }
}

__simd_vf__ inline void n2_bf16_to_f32_vf(__ubuf__ void* in_v, __ubuf__ void* out_v, int32_t total_n) {
  __ubuf__ bfloat16_t* In = (__ubuf__ bfloat16_t*)in_v;
  __ubuf__ float* Out = (__ubuf__ float*)out_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  for (int32_t off = 0; off < total_n; off += 128) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(In + off, 0);
    auto ev = simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING);
    auto od = simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING);
    auto pr = simd_inst::vintlv(ev, od);
    simd_inst::vsts_norm(pr.v0, Out + off, 0, all32);
    simd_inst::vsts_norm(pr.v1, Out + off + 64, 0, all32);
  }
}

__simd_vf__ inline void n2_v0_combine_sqsum_1ch_vf(
    __ubuf__ void* x_1ch_v, __ubuf__ void* pblk_v, __ubuf__ void* pinj_1ch_f32_v,
    __ubuf__ void* sq_v, int32_t has_prev) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_1ch_v;
  __ubuf__ bfloat16_t* Pb = (__ubuf__ bfloat16_t*)pblk_v;
  __ubuf__ float* Pinj = (__ubuf__ float*)pinj_1ch_f32_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto acc = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto inj_v = simd_inst::vlds_brc_elem<float>(Pinj, 0);
  for (int32_t off = 0; off < 2048; off += 128) {
    decltype(acc) x0, x1;
    N2_LOAD_BF16_128(Xb + off, x0, x1);
    if (has_prev) {
      decltype(acc) p0, p1;
      N2_LOAD_BF16_128(Pb + off, p0, p1);
      auto c0 = simd_inst::vadd(x0, simd_inst::vmul(p0, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto c1 = simd_inst::vadd(x1, simd_inst::vmul(p1, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto cb0 = simd_inst::vcvt<bfloat16_t>(c0, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      auto cb1 = simd_inst::vcvt<bfloat16_t>(c1, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(cb0, Xb + off, 0, all32);
      simd_inst::vsts_pack_b32(cb1, Xb + off + 64, 0, all32);
      x0 = simd_inst::vcvt<float>(cb0, bf16mask, PART_EVEN, MODE_ZEROING);
      x1 = simd_inst::vcvt<float>(cb1, bf16mask, PART_EVEN, MODE_ZEROING);
    }
    acc = simd_inst::vadd(acc, simd_inst::vmul(x0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
    acc = simd_inst::vadd(acc, simd_inst::vmul(x1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
  }
  auto total = simd_inst::vcadd(acc, all32, MODE_ZEROING);
  simd_inst::vsts_1st(total, sq, 0, one32);
}

__aicore__ inline void n2_compute_inv_rms_1ch_s(__ubuf__ void* sq_v, float eps) {
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  float mean = sq[0] * (1.0f / 2048.0f) + eps;
  uint32_t i;
  __builtin_memcpy(&i, &mean, sizeof(i));
  i = 0x5f375a86u - (i >> 1);
  float y;
  __builtin_memcpy(&y, &i, sizeof(y));
  float half = 0.5f * mean;
  y = y * (1.5f - half * y * y);
  y = y * (1.5f - half * y * y);
  y = y * (1.5f - half * y * y);
  y = y * (1.5f - half * y * y);
  sq[0] = y;
}

__simd_vf__ inline void n2_v0_norm_scale_1ch_vf(
    __ubuf__ void* x_1ch_v, __ubuf__ void* gam_1ch_v, __ubuf__ void* sq_v,
    __ubuf__ void* xn_1ch_v, int32_t has_gamma) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_1ch_v;
  __ubuf__ float* Gam = (__ubuf__ float*)gam_1ch_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_1ch_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto irms = simd_inst::vlds_brc_elem<float>(sq, 0);
  for (int32_t off = 0; off < 2048; off += 128) {
    decltype(irms) x0, x1;
    N2_LOAD_BF16_128(Xb + off, x0, x1);
    auto n0 = simd_inst::vmul(x0, irms, all32, MODE_ZEROING);
    auto n1 = simd_inst::vmul(x1, irms, all32, MODE_ZEROING);
    if (has_gamma) {
      auto g0 = simd_inst::vlds_norm<float>(Gam + off, 0);
      auto g1 = simd_inst::vlds_norm<float>(Gam + off + 64, 0);
      n0 = simd_inst::vmul(n0, g0, all32, MODE_ZEROING);
      n1 = simd_inst::vmul(n1, g1, all32, MODE_ZEROING);
    }
    N2_STORE_BF16_128(n0, n1, Xnb + off);
  }
}

__simd_vf__ inline void n2_v0_combine_sqsum_row_vf(
    __ubuf__ void* x_row_v, __ubuf__ void* pblk_v, __ubuf__ void* pinj_row_f32_v,
    __ubuf__ void* sq_v, int32_t has_prev) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_row_v;
  __ubuf__ bfloat16_t* Pb = (__ubuf__ bfloat16_t*)pblk_v;
  __ubuf__ float* Pinj = (__ubuf__ float*)pinj_row_f32_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t c = 0; c < 4; ++c) {
    auto acc = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto inj_v = simd_inst::vlds_brc_elem<float>(Pinj + c, 0);
    __ubuf__ bfloat16_t* Xc = Xb + c * 2048;
    for (int32_t off = 0; off < 2048; off += 128) {
      decltype(acc) x0, x1;
      N2_LOAD_BF16_128(Xc + off, x0, x1);
      if (has_prev) {
        decltype(acc) p0, p1;
        N2_LOAD_BF16_128(Pb + off, p0, p1);
        auto c0 = simd_inst::vadd(x0, simd_inst::vmul(p0, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
        auto c1 = simd_inst::vadd(x1, simd_inst::vmul(p1, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
        auto cb0 = simd_inst::vcvt<bfloat16_t>(c0, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        auto cb1 = simd_inst::vcvt<bfloat16_t>(c1, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        simd_inst::vsts_pack_b32(cb0, Xc + off, 0, all32);
        simd_inst::vsts_pack_b32(cb1, Xc + off + 64, 0, all32);
        x0 = simd_inst::vcvt<float>(cb0, bf16mask, PART_EVEN, MODE_ZEROING);
        x1 = simd_inst::vcvt<float>(cb1, bf16mask, PART_EVEN, MODE_ZEROING);
      }
      acc = simd_inst::vadd(acc, simd_inst::vmul(x0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      acc = simd_inst::vadd(acc, simd_inst::vmul(x1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    }
    auto total = simd_inst::vcadd(acc, all32, MODE_ZEROING);
    simd_inst::vsts_1st(total, sq + c, 0, one32);
  }
}

__simd_vf__ inline void n2_v0_norm_scale_row_vf(
    __ubuf__ void* x_row_v, __ubuf__ void* gam_v, __ubuf__ void* sq_v,
    __ubuf__ void* xn_row_v, int32_t has_gamma) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_row_v;
  __ubuf__ float* Gam = (__ubuf__ float*)gam_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_row_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t c = 0; c < 4; ++c) {
    auto irms = simd_inst::vlds_brc_elem<float>(sq + c, 0);
    __ubuf__ bfloat16_t* Xc = Xb + c * 2048;
    __ubuf__ float* Gc = Gam + c * 2048;
    __ubuf__ bfloat16_t* Xnc = Xnb + c * 2048;
    for (int32_t off = 0; off < 2048; off += 128) {
      decltype(irms) x0, x1;
      N2_LOAD_BF16_128(Xc + off, x0, x1);
      auto n0 = simd_inst::vmul(x0, irms, all32, MODE_ZEROING);
      auto n1 = simd_inst::vmul(x1, irms, all32, MODE_ZEROING);
      if (has_gamma) {
        auto g0 = simd_inst::vlds_norm<float>(Gc + off, 0);
        auto g1 = simd_inst::vlds_norm<float>(Gc + off + 64, 0);
        n0 = simd_inst::vmul(n0, g0, all32, MODE_ZEROING);
        n1 = simd_inst::vmul(n1, g1, all32, MODE_ZEROING);
      }
      N2_STORE_BF16_128(n0, n1, Xnc + off);
    }
  }
}

// C0 Epilogue for 24 rows x 80 cols: silu(in[r, 0:64] * 0.25) -> act64[24, 64]
__simd_vf__ inline void n2_c0_silu_64_of_80_vf(__ubuf__ void* in80_v, __ubuf__ void* out64_v, int32_t rows) {
  __ubuf__ float* In = (__ubuf__ float*)in80_v;
  __ubuf__ bfloat16_t* Out = (__ubuf__ bfloat16_t*)out64_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  for (int32_t r = 0; r < rows; ++r) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(In + r * 80, 0), 0.25f, all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto y = simd_inst::vdiv(z, simd_inst::vadds(e, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto b = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b, Out + r * 64, 0, all32);
  }
}

// C0 Epilogue for nc==3 gate cols: 2 * sigmoid(in[0..1919] * 0.25) -> tmp80[24, 80] (then T.copy cols 64:68!)
__simd_vf__ inline void n2_c0_gate_all80_vf(__ubuf__ void* in80_v, __ubuf__ void* out80_v, int32_t total_n) {
  __ubuf__ float* In = (__ubuf__ float*)in80_v;
  __ubuf__ bfloat16_t* Out = (__ubuf__ bfloat16_t*)out80_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto two = simd_inst::vdup<float>(2.0f, all32, MODE_ZEROING);
  for (int32_t off = 0; off < total_n; off += 64) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(In + off, 0), 0.25f, all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto y = simd_inst::vdiv(two, simd_inst::vadds(e, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto b = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b, Out + off, 0, all32);
  }
}

__simd_vf__ inline void n2_c1_mix_n_vf(
    __ubuf__ void* up0_v, __ubuf__ void* up1_v, __ubuf__ void* up2_v, __ubuf__ void* up3_v,
    __ubuf__ void* xn_v, __ubuf__ void* mix_v, int32_t n_elems) {
  __ubuf__ float* Ups[4] = {
      (__ubuf__ float*)up0_v, (__ubuf__ float*)up1_v, (__ubuf__ float*)up2_v, (__ubuf__ float*)up3_v
  };
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_v;
  __ubuf__ bfloat16_t* Mb = (__ubuf__ bfloat16_t*)mix_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < n_elems; off += 128) {
    auto acc0 = zero;
    auto acc1 = zero;
    for (int32_t c = 0; c < 4; ++c) {
      auto u0 = simd_inst::vlds_norm<float>(Ups[c] + off, 0);
      auto u1 = simd_inst::vlds_norm<float>(Ups[c] + off + 64, 0);
      auto eu0 = simd_inst::vexpdif(simd_inst::vmuls(u0, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto eu1 = simd_inst::vexpdif(simd_inst::vmuls(u1, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto s0 = simd_inst::vdiv(one, simd_inst::vadds(eu0, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto s1 = simd_inst::vdiv(one, simd_inst::vadds(eu1, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      decltype(zero) x0, x1;
      N2_LOAD_BF16_128(Xnb + c * n_elems + off, x0, x1);
      acc0 = simd_inst::vadd(acc0, simd_inst::vmul(s0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      acc1 = simd_inst::vadd(acc1, simd_inst::vmul(s1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    }
    acc0 = simd_inst::vmuls(acc0, 0.25f, all32, MODE_ZEROING);
    acc1 = simd_inst::vmuls(acc1, 0.25f, all32, MODE_ZEROING);
    N2_STORE_BF16_128(acc0, acc1, Mb + off);
  }
}
'''


def _detect_sync_and_gm2l1(tl_inc: str, cann_inc: str) -> tuple[str, str]:
    found_sync_all = False
    found_wait_flag_dev_pipe = False
    gm2l1_sigs: list[str] = []
    search_roots = [
        Path(tl_inc) / "tl_templates" / "ascend",
        Path(cann_inc),
        Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "compiler" / "tikcpp",
    ]
    pat_g2l = re.compile(r"[^\n]*asc_copy_gm2l1[^\n]*")
    for root in search_roots:
        if not root.is_dir():
            continue
        for hdr in root.rglob("*.h"):
            try:
                txt = hdr.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "asc_sync_all(" in txt:
                found_sync_all = True
            if "wait_flag_dev_pipe" in txt:
                found_wait_flag_dev_pipe = True
            if "asc_copy_gm2l1" in txt:
                for m in pat_g2l.findall(txt):
                    line = m.strip()
                    if line and len(gm2l1_sigs) < 20:
                        gm2l1_sigs.append(f"{hdr.name}: {line}")

    if gm2l1_sigs:
        print("[tgr_v6] Detected asc_copy_gm2l1* signatures:", flush=True)
        for s in gm2l1_sigs[:15]:
            print(f"  {s}", flush=True)

    if found_sync_all:
        sync_impl = "__aicore__ inline void n2_aiv_sync_all() { asc_sync_all(); pipe_barrier(PIPE_ALL); }"
    elif found_wait_flag_dev_pipe:
        sync_impl = (
            "__aicore__ inline void n2_aiv_sync_all() {\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "  ffts_cross_core_sync(PIPE_MTE3, (static_cast<uint64_t>(14u) << 8) | 1u);\n"
            "  wait_flag_dev_pipe(PIPE_V, 14);\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "}"
        )
    else:
        sync_impl = (
            "__aicore__ inline void n2_aiv_sync_all() {\n"
            "  asc_sync_inter_arrive(PIPE_MTE3, 14);\n"
            "  asc_sync_inter_wait(PIPE_V, 14);\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "}"
        )

    # dav-3510 native linear GM->L1 DMA (symmetric to verified 10-arg asc_copy_gm2ub_align)
    gm2l1_impl = (
        "__aicore__ inline void n2_gm2l1_linear(__cbuf__ void* dst, __gm__ void* src, int32_t bytes) {\n"
        "  asc_copy_gm2l1_align((__cbuf__ uint8_t*)dst, (__gm__ uint8_t*)src,\n"
        "                       1U, static_cast<uint32_t>(bytes), 0, 0, true,\n"
        "                       static_cast<asc_load_l2_cache_mode>(0), static_cast<uint64_t>(0), static_cast<uint32_t>(0));\n"
        "}"
    )
    return sync_impl, gm2l1_impl


def pack_weights_nz(w_down, w_gate, w_up):
    """Pre-pack bf16 weights into exact FRACTAL_NZ blocks for linear GM->L1 DMA.

    Returns:
      w_down_nz: [4, 16, 32, 80, 16] bf16  (nc, kt, k_stripe, n_row, 16)
      w_up_nz:   [28, 4, 16, 80, 16] bf16  (block, ch, r_stripe, h_row, 16)
    """
    import torch

    device = w_down.device
    wd_padded = torch.zeros((C0_N_CORES, C0_NB, D_DIM), device=device, dtype=torch.bfloat16)
    for nc in range(C0_N_CORES):
        wd_padded[nc, :64, :].copy_(w_down[nc * 64 : (nc + 1) * 64, :])
    wd_padded[3, 64 : 64 + C_CH, :].copy_(w_gate[:C_CH, :])
    # [4, 80, 16, 32, 16] -> [4, 16, 32, 80, 16]
    w_down_nz = (
        wd_padded.view(C0_N_CORES, C0_NB, C0_K_STEPS, C0_BK // 16, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )

    wu_3d = w_up.view(C_CH, H_DIM, R_DIM)
    wu_blk = torch.zeros((BLOCKS, C_CH, C1_BH_MAX, R_DIM), device=device, dtype=torch.bfloat16)
    for blk in range(BLOCKS):
        if blk < 16:
            h0 = blk * 80
            wu_blk[blk, :, :80, :].copy_(wu_3d[:, h0 : h0 + 80, :])
        else:
            h0 = 1280 + (blk - 16) * 64
            wu_blk[blk, :, :64, :].copy_(wu_3d[:, h0 : h0 + 64, :])
    # [28, 4, 80, 16, 16] -> [28, 4, 16, 80, 16]
    w_up_nz = (
        wu_blk.view(BLOCKS, C_CH, C1_BH_MAX, R_DIM // 16, 16)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
    )
    return w_down_nz, w_up_nz


def _make_tgr_v6_prim(
    *,
    cpp_header: str,
    has_prev: bool = True,
    has_gamma: bool = True,
    has_gate: bool = True,
    eps: float = 1e-6,
    stage_mask: int = 7,
) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def tgr_m336_v6_kernel(
            X: T.Tensor((M_TOTAL, C_CH, H_DIM), "bfloat16"),
            Gamma: T.Tensor((C_CH, H_DIM), "float32"),
            PrevBlk: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            PrevInj: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
            WDownNZ: T.Tensor((C0_N_CORES, C0_K_STEPS, C0_BK // 16, C0_NB, 16), "bfloat16"),
            WUpNZ: T.Tensor((BLOCKS, C_CH, R_DIM // 16, C1_BH_MAX, 16), "bfloat16"),
            XnWs: T.Tensor((M_TOTAL, D_DIM), "bfloat16"),
            ActWs: T.Tensor((M_TOTAL, R_DIM), "bfloat16"),
            Mixed: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            Inject: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
        ) -> None:
            with T.Kernel(BLOCKS) as block:
                T.import_source(cpp_header)

                # --- C0 geometry: 7 M-Groups (48 rows) x 4 N-Cores (80 cols) = 28 AICs (100% full!) ---
                mg = block // C0_N_CORES
                nc = block % C0_N_CORES
                is_gate_core = nc == 3
                m0_c0 = mg * C0_MB
                n0_c0 = nc * 64
                need_chk = (mg * C0_MB + C0_MB - 1) // V0_CHUNK_ROWS + 1

                # --- C1 geometry: 1 M-Group x 28 N-Cores (16x80 + 12x64 = 2048 exact) ---
                is_wide_c1 = block < 16
                h0_c1 = T.if_then_else(block < 16, block * 80, 1280 + (block - 16) * 64)

                # --- Cube L1 & L0C allocations (Static Total L1 = 464 KB < 512 KB, L0C = 45 KB < 128 KB) ---
                xn_l1_0 = T.alloc_l1((C0_MB, C0_BK), "bfloat16")         #  48 KB
                xn_l1_1 = T.alloc_l1((C0_MB, C0_BK), "bfloat16")         #  48 KB
                wd80_l1_0 = T.alloc_l1((C0_NB, C0_BK), "bfloat16")       #  80 KB (linear NZ!)
                wd80_l1_1 = T.alloc_l1((C0_NB, C0_BK), "bfloat16")       #  80 KB (linear NZ!)
                c0_l0c_80 = T.alloc_l0c((C0_MB, C0_NB), "float32")       #  15 KB

                wu80_0 = T.alloc_l1((C1_BH_MAX, R_DIM), "bfloat16")      #  40 KB (linear NZ!)
                wu80_1 = T.alloc_l1((C1_BH_MAX, R_DIM), "bfloat16")      #  40 KB
                wu80_2 = T.alloc_l1((C1_BH_MAX, R_DIM), "bfloat16")      #  40 KB
                wu80_3 = T.alloc_l1((C1_BH_MAX, R_DIM), "bfloat16")      #  40 KB
                act_l1_0 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")        #  24 KB
                act_l1_1 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")        #  24 KB
                c1_l0c_80_0 = T.alloc_l0c((C1_MT, 80), "float32")        #  15 KB
                c1_l0c_80_1 = T.alloc_l0c((C1_MT, 80), "float32")        #  15 KB

                # --- Vector UB allocations (Static Total = 224.8 KB < 256 KB, ZERO spill!) ---
                x_ub = T.alloc_shared((2, H_DIM), "bfloat16")            #  8.0 KB (1-ch!)
                xn_ub = T.alloc_shared((2, H_DIM), "bfloat16")           #  8.0 KB (1-ch!)
                pblk_ub = T.alloc_shared((6, H_DIM), "bfloat16")         # 24.0 KB (6 rows resident!)
                pinj_all_ub = T.alloc_shared((PINJ_PAD_M, C_CH), "bfloat16")  # 2.8 KB
                pinj_f32_ub = T.alloc_shared((PINJ_PAD_M, C_CH), "float32")   # 5.6 KB
                gam_ub = T.alloc_shared((C_CH, H_DIM), "float32")        # 32.0 KB
                sq_ub = T.alloc_shared((64,), "float32")                 #  0.25 KB

                c0_dc80_ub = T.alloc_shared((C0_MB // 2, C0_NB), "float32")   #  7.7 KB
                act64_ub = T.alloc_shared((C0_MB // 2, 64), "bfloat16")       #  3.1 KB
                gate80_ub = T.alloc_shared((C0_MB // 2, C0_NB), "bfloat16")   #  3.8 KB

                up80_dc0_c0 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c1 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c2 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c3 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c0 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c1 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c2 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c3 = T.alloc_shared((C1_MT // 2, 80), "float32")
                xn80_ub = T.alloc_shared((2, C_CH, C1_MT // 2, 80), "bfloat16")  # 30.7 KB
                mix80_ub = T.alloc_shared((2, C1_MT // 2, 80), "bfloat16")       #  7.7 KB

                # =========================================================================
                # CUBE (28 AIC): Overlapped 7x4 C0 (Linear NZ WDown) -> Linear NZ WUp -> C1
                # =========================================================================
                with T.Cube():
                    # TGR v6.1: Cycle-0 preload ONLY WDownNZ[0] (80 KB); keep WUpNZ[0..3] hidden in C0 Epilogue!
                    if (stage_mask & 2) != 0:
                        T.evaluate(
                            T.call_extern(
                                "handle", "n2_gm2l1_linear",
                                T.access_ptr(wd80_l1_0[0, 0], "w"),
                                T.access_ptr(WDownNZ[nc, 0, 0, 0, 0], "r"),
                                C0_NB * C0_BK * 2,
                            )
                        )

                    if (stage_mask & 2) != 0:
                        # Wait ONLY for V0 ch=0 (~3.3 us)! All 28 AICs start C0 simultaneously!
                        T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))
                        T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, 0:C0_BK], xn_l1_0[0:C0_MB, 0:C0_BK])
                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", 0))

                        for kt in T.serial(C0_K_STEPS):
                            cur_s = kt % 2
                            nxt_s = (kt + 1) % 2
                            if kt + 1 < C0_K_STEPS:
                                k_nxt = (kt + 1) * C0_BK
                                if kt >= 1:
                                    T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                                # When crossing into ch=1, 2, 3 (kt+1 = 4, 8, 12), wait for V0 ch (already done!)
                                if ((kt + 1) % 4) == 0:
                                    T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))
                                if nxt_s == 0:
                                    T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, k_nxt : k_nxt + C0_BK], xn_l1_0[0:C0_MB, 0:C0_BK])
                                    T.evaluate(
                                        T.call_extern(
                                            "handle", "n2_gm2l1_linear",
                                            T.access_ptr(wd80_l1_0[0, 0], "w"),
                                            T.access_ptr(WDownNZ[nc, kt + 1, 0, 0, 0], "r"),
                                            C0_NB * C0_BK * 2,
                                        )
                                    )
                                else:
                                    T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, k_nxt : k_nxt + C0_BK], xn_l1_1[0:C0_MB, 0:C0_BK])
                                    T.evaluate(
                                        T.call_extern(
                                            "handle", "n2_gm2l1_linear",
                                            T.access_ptr(wd80_l1_1[0, 0], "w"),
                                            T.access_ptr(WDownNZ[nc, kt + 1, 0, 0, 0], "r"),
                                            C0_NB * C0_BK * 2,
                                        )
                                    )
                                T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                            if cur_s == 0:
                                T.gemm(xn_l1_0, wd80_l1_0, c0_l0c_80, transpose_B=True, clear_accum=(kt == 0))
                            else:
                                T.gemm(xn_l1_1, wd80_l1_1, c0_l0c_80, transpose_B=True, clear_accum=(kt == 0))

                            if kt + 2 < C0_K_STEPS:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_set", cur_s))

                        T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                        T.dual_copy(c0_l0c_80, c0_dc80_ub)
                        T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv_fix", 9))
                    else:
                        for w_all in T.serial(C_CH):
                            T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))

                    if (stage_mask & 4) != 0:
                        T.evaluate(T.call_extern("handle", "n2_gm2l1_linear", T.access_ptr(wu80_0[0, 0], "w"), T.access_ptr(WUpNZ[block, 0, 0, 0, 0], "r"), C1_BH_MAX * R_DIM * 2))
                        T.evaluate(T.call_extern("handle", "n2_gm2l1_linear", T.access_ptr(wu80_1[0, 0], "w"), T.access_ptr(WUpNZ[block, 1, 0, 0, 0], "r"), C1_BH_MAX * R_DIM * 2))
                        T.evaluate(T.call_extern("handle", "n2_gm2l1_linear", T.access_ptr(wu80_2[0, 0], "w"), T.access_ptr(WUpNZ[block, 2, 0, 0, 0], "r"), C1_BH_MAX * R_DIM * 2))
                        T.evaluate(T.call_extern("handle", "n2_gm2l1_linear", T.access_ptr(wu80_3[0, 0], "w"), T.access_ptr(WUpNZ[block, 3, 0, 0, 0], "r"), C1_BH_MAX * R_DIM * 2))

                    if (stage_mask & 2) != 0:
                        T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 13))

                    # --- C1: 7 M-rounds x 48 rows, WUp pinned in L1, true DB L0C + DB UB! ---
                    if (stage_mask & 4) != 0:
                        T.copy(ActWs[0:C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", 0))

                        for mr in T.serial(C1_M_ROUNDS):
                            cur_s = mr % 2
                            nxt_s = (mr + 1) % 2
                            if mr + 1 < C1_M_ROUNDS:
                                m_nxt = (mr + 1) * C1_MT
                                if mr >= 1:
                                    T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                                if nxt_s == 0:
                                    T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                                else:
                                    T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_1[0:C1_MT, 0:R_DIM])
                                T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                            if mr >= 2:
                                T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_fix", 10 if cur_s == 0 else 12))

                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_0, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.gemm(act_l1_0, wu80_1, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc0_c0)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.gemm(act_l1_0, wu80_2, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc0_c1)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                                T.gemm(act_l1_0, wu80_3, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc0_c2)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc0_c3)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                            else:
                                T.gemm(act_l1_1, wu80_0, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.gemm(act_l1_1, wu80_1, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc1_c0)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.gemm(act_l1_1, wu80_2, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc1_c1)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                                T.gemm(act_l1_1, wu80_3, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc1_c2)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc1_c3)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))

                            T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv_fix", 9 if cur_s == 0 else 14))
                            if mr + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_set", cur_s))

                # =========================================================================
                # VECTOR (56 AIV): V0 (3x112 chunks) -> 7x4 C0 Epilogue -> C1 DB Epilogue
                # =========================================================================
                with T.Vector(2) as sid:
                    aid = block * 2 + sid
                    if has_gamma:
                        T.copy(Gamma[0, 0:H_DIM], gam_ub[0, 0:H_DIM])
                    if has_prev:
                        T.copy(PrevInj[0:M_TOTAL, 0:C_CH], pinj_all_ub[0:M_TOTAL, 0:C_CH])
                    T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                    if has_gamma:
                        T.evaluate(T.call_extern("handle", "n2_add_one_f32_vf", T.access_ptr(gam_ub[0, 0], "rw"), H_DIM))
                    if has_prev:
                        T.evaluate(
                            T.call_extern(
                                "handle", "n2_bf16_to_f32_vf",
                                T.access_ptr(pinj_all_ub[0, 0], "r"),
                                T.access_ptr(pinj_f32_ub[0, 0], "w"),
                                PINJ_PAD_M * C_CH,
                            )
                        )

                    # --- Stage 1 (TGR v6): 4-Channel K-Split V0 (6 rows/AIV, PrevBlk pinned in UB!) ---
                    m_aiv_base = aid * 6
                    if has_prev:
                        T.copy(PrevBlk[m_aiv_base : m_aiv_base + 6, 0:H_DIM], pblk_ub[0:6, 0:H_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v"))

                    for ch in T.serial(C_CH):
                        if has_gamma and (ch > 0):
                            T.copy(Gamma[ch, 0:H_DIM], gam_ub[ch, 0:H_DIM])
                            T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                            T.evaluate(T.call_extern("handle", "n2_add_one_f32_vf", T.access_ptr(gam_ub[ch, 0], "rw"), H_DIM))
                        T.copy(X[m_aiv_base, ch, 0:H_DIM], x_ub[0, 0:H_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v_set", 0))

                        for r in T.serial(6):
                            cur_s = r % 2
                            nxt_s = (r + 1) % 2
                            m_glb = m_aiv_base + r
                            if r + 1 < 6:
                                if r >= 1:
                                    T.evaluate(T.call_extern("handle", "n2_mte3_mte2_wait", nxt_s))
                                T.copy(X[m_glb + 1, ch, 0:H_DIM], x_ub[nxt_s, 0:H_DIM])
                                T.evaluate(T.call_extern("handle", "n2_mte2_v_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_v_wait", cur_s))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_v0_combine_sqsum_1ch_vf",
                                    T.access_ptr(x_ub[cur_s, 0], "rw"),
                                    T.access_ptr(pblk_ub[r, 0], "r"),
                                    T.access_ptr(pinj_f32_ub[m_glb, ch], "r"),
                                    T.access_ptr(sq_ub[0], "w"),
                                    1 if has_prev else 0,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_s"))
                            T.evaluate(T.call_extern("handle", "n2_compute_inv_rms_1ch_s", T.access_ptr(sq_ub[0], "rw"), T.Cast("float32", eps)))
                            T.evaluate(T.call_extern("handle", "n2_s_v"))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_v0_norm_scale_1ch_vf",
                                    T.access_ptr(x_ub[cur_s, 0], "r"),
                                    T.access_ptr(gam_ub[ch, 0], "r"),
                                    T.access_ptr(sq_ub[0], "r"),
                                    T.access_ptr(xn_ub[cur_s, 0], "w"),
                                    1 if has_gamma else 0,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_set", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_wait", cur_s))

                            if has_prev:
                                T.copy(x_ub[cur_s, 0:H_DIM], X[m_glb, ch, 0:H_DIM])
                            T.copy(xn_ub[cur_s, 0:H_DIM], XnWs[m_glb, ch * H_DIM : (ch + 1) * H_DIM])
                            if r + 2 < 6:
                                T.evaluate(T.call_extern("handle", "n2_mte3_mte2_set", cur_s))

                        T.evaluate(T.call_extern("handle", "n2_aiv_sync_all"))
                        T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_mte3", 11))

                    # --- Stage 2: 7x4 C0 Epilogue (all 56 AIVs active!) ---
                    if (stage_mask & 2) != 0:
                        T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic_v", 9))
                        r0_sub = sid * (C0_MB // 2)
                        T.evaluate(
                            T.call_extern(
                                "handle", "n2_c0_silu_64_of_80_vf",
                                T.access_ptr(c0_dc80_ub[0, 0], "r"),
                                T.access_ptr(act64_ub[0, 0], "w"),
                                C0_MB // 2,
                            )
                        )
                        if is_gate_core and has_gate:
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_c0_gate_all80_vf",
                                    T.access_ptr(c0_dc80_ub[0, 0], "r"),
                                    T.access_ptr(gate80_ub[0, 0], "w"),
                                    (C0_MB // 2) * C0_NB,
                                )
                            )
                        T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                        T.copy(act64_ub[0 : C0_MB // 2, 0:64], ActWs[m0_c0 + r0_sub : m0_c0 + r0_sub + C0_MB // 2, n0_c0 : n0_c0 + 64])
                        if is_gate_core and has_gate:
                            T.copy(gate80_ub[0 : C0_MB // 2, 64 : 64 + C_CH], Inject[m0_c0 + r0_sub : m0_c0 + r0_sub + C0_MB // 2, 0:C_CH])
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))

                        T.evaluate(T.call_extern("handle", "n2_aiv_sync_all"))
                        T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_mte3", 13))

                    # --- Stage 3: C1 Epilogue (7 M-rounds, full 3-pipe ping-pong) ---
                    if (stage_mask & 4) != 0:
                        T.evaluate(T.call_extern("handle", "n2_v_mte2_set", 1))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_set", 0))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_set", 1))
                        m_sub0 = sid * (C1_MT // 2)
                        if is_wide_c1:
                            for c in T.unroll(C_CH):
                                T.copy(XnWs[m_sub0 : m_sub0 + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 80], xn80_ub[0, c, 0 : C1_MT // 2, 0:80])
                        else:
                            for c in T.unroll(C_CH):
                                T.copy(XnWs[m_sub0 : m_sub0 + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 64], xn80_ub[0, c, 0 : C1_MT // 2, 0:64])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v_set", 0))

                        for mr in T.serial(C1_M_ROUNDS):
                            cur_s = mr % 2
                            nxt_s = (mr + 1) % 2
                            m_sub = mr * C1_MT + sid * (C1_MT // 2)
                            if mr + 1 < C1_M_ROUNDS:
                                m_nxt = (mr + 1) * C1_MT + sid * (C1_MT // 2)
                                T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", nxt_s))
                                if is_wide_c1:
                                    for c in T.unroll(C_CH):
                                        T.copy(XnWs[m_nxt : m_nxt + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 80], xn80_ub[nxt_s, c, 0 : C1_MT // 2, 0:80])
                                else:
                                    for c in T.unroll(C_CH):
                                        T.copy(XnWs[m_nxt : m_nxt + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 64], xn80_ub[nxt_s, c, 0 : C1_MT // 2, 0:64])
                                T.evaluate(T.call_extern("handle", "n2_mte2_v_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_v_wait", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic_v", 9 if cur_s == 0 else 14))

                            if cur_s == 0:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c1_mix_n_vf",
                                        T.access_ptr(up80_dc0_c0[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c1[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c2[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c3[0, 0], "r"),
                                        T.access_ptr(xn80_ub[0, 0, 0, 0], "r"),
                                        T.access_ptr(mix80_ub[0, 0, 0], "w"),
                                        (C1_MT // 2) * 80,
                                    )
                                )
                            else:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c1_mix_n_vf",
                                        T.access_ptr(up80_dc1_c0[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c1[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c2[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c3[0, 0], "r"),
                                        T.access_ptr(xn80_ub[1, 0, 0, 0], "r"),
                                        T.access_ptr(mix80_ub[1, 0, 0], "w"),
                                        (C1_MT // 2) * 80,
                                    )
                                )
                            T.evaluate(T.call_extern("handle", "n2_v_mte2_set", cur_s))
                            if mr + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_v", 10 if cur_s == 0 else 12))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_set", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_wait", cur_s))
                            if is_wide_c1:
                                T.copy(mix80_ub[cur_s, 0 : C1_MT // 2, 0:80], Mixed[m_sub : m_sub + C1_MT // 2, h0_c1 : h0_c1 + 80])
                            else:
                                T.copy(mix80_ub[cur_s, 0 : C1_MT // 2, 0:64], Mixed[m_sub : m_sub + C1_MT // 2, h0_c1 : h0_c1 + 64])
                            T.evaluate(T.call_extern("handle", "n2_mte3_v_set", cur_s))

                        T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", 0))
                        T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", 1))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", 0))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", 1))

        return tgr_m336_v6_kernel

    return mk


def build_tgr_v6_elf(
    out_dir: str | Path,
    *,
    has_prev: bool = True,
    has_gamma: bool = True,
    has_gate: bool = True,
    eps: float = 1e-6,
    stage_mask: int = 7,
) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"tgr_m336_v6_p{int(has_prev)}_g{int(has_gamma)}_gt{int(has_gate)}_m{int(stage_mask)}"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    sync_impl, gm2l1_impl = _detect_sync_and_gm2l1(tl_inc, cann_inc)
    cpp_header = (
        _TGR_V5_CPP_HEADER
        .replace("__TGR_SYNC_ALL_IMPL__", sync_impl)
        .replace("__TGR_GM2L1_LINEAR_IMPL__", gm2l1_impl)
    )

    t0 = time.perf_counter()
    prim_fn = _make_tgr_v6_prim(
        cpp_header=cpp_header,
        has_prev=has_prev,
        has_gamma=has_gamma,
        has_gate=has_gate,
        eps=eps,
        stage_mask=stage_mask,
    )
    raw_src = prim_fn().get_kernel_source()
    cpp_path.write_text(raw_src, encoding="utf-8")

    m = re.search(
        r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)",
        raw_src,
    )
    if not m:
        raise RuntimeError(f"Failed to locate global kernel signature ({tag})")
    sym = m.group(1)
    param_order = []
    for p in [tok.strip() for tok in m.group(2).split(",") if tok.strip()]:
        tok = p.split()[-1].lstrip("*&")
        param_order.append(tok[:-7] if tok.endswith("_handle") else tok)

    if elf_path.exists():
        elf_path.unlink()

    out_bin = compile_ascend(raw_src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, (str, Path)) and Path(out_bin).is_file():
        if Path(out_bin).resolve() != elf_path.resolve():
            shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    elf_sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta = {
        "symbol": sym,
        "progs": BLOCKS,
        "param_order": param_order,
        "M": M_TOTAL,
        "C": C_CH,
        "H": H_DIM,
        "D": D_DIM,
        "R": R_DIM,
        "has_prev": has_prev,
        "has_gamma": has_gamma,
        "has_gate": has_gate,
        "eps": eps,
        "stage_mask": stage_mask,
        "elf_sha256": elf_sha,
        "build_s": round(time.perf_counter() - t0, 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[tgr_v6] Built {elf_path.name} ({elf_path.stat().st_size} B, sha={elf_sha[:16]}..., {meta['build_s']}s)", flush=True)
    return elf_path
